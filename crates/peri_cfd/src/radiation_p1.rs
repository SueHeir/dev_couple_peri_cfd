//! Volumetric P1 (Eddington) radiative heat transfer for optically thin-to-thick
//! porous media on [`StructuredMesh`].
//!
//! Solves the gray P1 Helmholtz equation
//! `-∇·((1 / (3 β_rad)) ∇G) + κ_a G = 4 κ_a σ T_s⁴`
//! with Marshak radiative boundary conditions and MPI halo exchange, returning
//! the volumetric radiative heating source `q_rad = κ_a (G - 4 σ T_s⁴)` [W/m³]
//! to solid energy.

use std::marker::PhantomData;
use std::sync::Arc;

use field_core::{BoundarySide, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh, Vec3};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource};

use crate::closure_2d::PorousClosureBundle2D;
use crate::deposit::{effective_cylinder_diameter, PorosityField};
#[cfg(feature = "mpi-routing")]
use crate::mpi_util::{halo_sendrecv_batch, SendRecvOpsStore};
use crate::porous_species::detect_physical_sides;

/// Stefan–Boltzmann constant `σ` [W/(m²·K⁴)] (CODATA 2018 exact).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

const DEFAULT_BETA_MIN: f64 = 1e-6;
const DEFAULT_RTOL: f64 = 1e-12;
const DEFAULT_ATOL: f64 = 1e-30;
const DEFAULT_MAX_ITERS: usize = 10_000;

/// Dimensionless Marshak boundary factor `h_M = ε_w / (2 (2 - ε_w))` for wall emissivity `ε_w ∈ (0, 1]`.
///
/// # Panics
/// Panics if `emissivity` is not finite or outside `(0, 1]`.
#[inline]
pub fn marshak_factor(emissivity: f64) -> f64 {
    assert!(
        emissivity.is_finite() && emissivity > 0.0 && emissivity <= 1.0,
        "emissivity must be in (0, 1], got {emissivity}"
    );
    emissivity / (2.0 * (2.0 - emissivity))
}

/// Rosseland radiative conductivity `k_rad = 16 σ T³ / (3 β_rad)` [W/(m·K)].
///
/// # Panics
/// Panics if `beta_rad <= 0` or `temperature < 0`.
#[inline]
pub fn rosseland_conductivity(beta_rad: f64, temperature: f64) -> f64 {
    assert!(beta_rad > 0.0 && beta_rad.is_finite(), "beta_rad must be > 0");
    assert!(temperature >= 0.0 && temperature.is_finite(), "temperature must be >= 0");
    16.0 * STEFAN_BOLTZMANN * temperature.powi(3) / (3.0 * beta_rad)
}

/// One-dimensional Rosseland diffusion flux `q_r = -k_rad(T) dT/dx` [W/m²].
#[inline]
pub fn rosseland_flux_1d(beta_rad: f64, temperature: f64, dt_dx: f64) -> f64 {
    -rosseland_conductivity(beta_rad, temperature) * dt_dx
}

/// Radiative optical property pair `(β_rad, κ_a)` [1/m] for a porous cell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalProperties {
    /// Transport-corrected extinction coefficient `β_rad = κ_a + (1 - g) σ_s` [1/m].
    pub beta_rad: f64,
    /// Absorption coefficient `κ_a` [1/m].
    pub kappa_a: f64,
}

/// Fibrous porous medium optical closure scaling with projected specific surface area `S_v = 4 φ / d_f`.
///
/// For randomly oriented cylindrical fibers of diameter `d_f` and solid volume
/// fraction `φ`, the mean projected cross-sectional area per unit bulk volume is
/// `S_v / 4 = φ / d_f`. Extinction and absorption coefficients scale as:
/// - `β_rad = (Q_a + (1 - g)(Q_e - Q_a)) (S_v / 4) + β_gas`
/// - `κ_a   = Q_a (S_v / 4) + κ_gas`
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FibrousOpticalClosure {
    /// Extinction efficiency factor `Q_e > 0` on a projected-area basis (`S_v / 4`).
    pub q_ext: f64,
    /// Absorption efficiency factor `Q_a` (`0 <= Q_a <= Q_e`).
    pub q_abs: f64,
    /// Scattering asymmetry factor `g ∈ (-1, 1)` (`0` for isotropic scattering).
    pub asymmetry_g: f64,
    /// Background gas extinction floor `β_gas >= 0` [1/m] as `φ -> 0`.
    pub beta_gas: f64,
    /// Background gas absorption coefficient `κ_gas >= 0` [1/m].
    pub kappa_gas: f64,
}

impl FibrousOpticalClosure {
    /// Construct a fibrous optical closure with efficiencies `(q_ext, q_abs)` and asymmetry `asymmetry_g`.
    ///
    /// # Panics
    /// Panics if `q_ext <= 0`, `q_abs` is outside `[0, q_ext]`, or `asymmetry_g` is outside `(-1, 1)`.
    pub fn new(q_ext: f64, q_abs: f64, asymmetry_g: f64) -> Self {
        assert!(q_ext > 0.0 && q_ext.is_finite(), "q_ext must be > 0");
        assert!(
            q_abs >= 0.0 && q_abs <= q_ext && q_abs.is_finite(),
            "q_abs must be in [0, q_ext]"
        );
        assert!(
            asymmetry_g > -1.0 && asymmetry_g < 1.0 && asymmetry_g.is_finite(),
            "asymmetry_g must be in (-1, 1)"
        );
        Self {
            q_ext,
            q_abs,
            asymmetry_g,
            beta_gas: 0.0,
            kappa_gas: 0.0,
        }
    }

    /// Opaque-fiber geometric-optics closure (`Q_e = 1`, `Q_a = emissivity`, `g = 0`).
    pub fn opaque_isotropic(emissivity: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&emissivity),
            "emissivity must be in [0, 1]"
        );
        Self::new(1.0, emissivity, 0.0)
    }

    /// Set optional background gas optical coefficients `(β_gas, κ_gas)` [1/m].
    pub fn with_gas_floor(mut self, beta_gas: f64, kappa_gas: f64) -> Self {
        assert!(beta_gas >= 0.0 && beta_gas.is_finite(), "beta_gas must be >= 0");
        assert!(
            kappa_gas >= 0.0 && kappa_gas.is_finite(),
            "kappa_gas must be >= 0"
        );
        self.beta_gas = beta_gas;
        self.kappa_gas = kappa_gas;
        self
    }

    /// Specific surface area `S_v = 4 φ / d_f` [1/m] of cylindrical fibers.
    ///
    /// # Panics
    /// Panics if `d_f <= 0` or either input is non-finite.
    #[inline]
    pub fn specific_surface_area(phi: f64, d_f: f64) -> f64 {
        assert!(d_f > 0.0 && d_f.is_finite(), "d_f must be > 0");
        assert!(phi.is_finite(), "phi must be finite");
        if phi <= 0.0 {
            0.0
        } else {
            4.0 * phi / d_f
        }
    }

    /// Transport-corrected extinction coefficient `β_rad(φ, d_f)` [1/m].
    #[inline]
    pub fn beta_rad(&self, phi: f64, d_f: f64) -> f64 {
        self.eval(phi, d_f).beta_rad
    }

    /// Absorption coefficient `κ_a(φ, d_f)` [1/m].
    #[inline]
    pub fn kappa_a(&self, phi: f64, d_f: f64) -> f64 {
        self.eval(phi, d_f).kappa_a
    }

    /// Evaluate `(β_rad, κ_a)` from solid volume fraction `φ` and fiber diameter `d_f` \[m\].
    #[inline]
    pub fn eval(&self, phi: f64, d_f: f64) -> OpticalProperties {
        let s_v = Self::specific_surface_area(phi, d_f);
        self.eval_from_sv(s_v)
    }

    /// Evaluate `(β_rad, κ_a)` directly from projected specific surface area `S_v` [1/m].
    #[inline]
    pub fn eval_from_sv(&self, s_v: f64) -> OpticalProperties {
        let s_v_pos = s_v.max(0.0);
        let a_proj = 0.25 * s_v_pos;
        let q_scat = (self.q_ext - self.q_abs).max(0.0);
        let q_tr = self.q_abs + (1.0 - self.asymmetry_g) * q_scat;
        OpticalProperties {
            beta_rad: q_tr * a_proj + self.beta_gas,
            kappa_a: self.q_abs * a_proj + self.kappa_gas,
        }
    }

    /// Characteristic P1 radiative penetration depth `δ_r = 1 / sqrt(3 β_rad κ_a)` \[m\].
    #[inline]
    pub fn penetration_depth(&self, phi: f64, d_f: f64) -> f64 {
        let props = self.eval(phi, d_f);
        let prod = 3.0 * props.beta_rad * props.kappa_a;
        if prod <= 0.0 {
            f64::INFINITY
        } else {
            1.0 / prod.sqrt()
        }
    }

    /// Rosseland radiative conductivity `k_rad(φ, d_f, T)` [W/(m·K)].
    #[inline]
    pub fn rosseland_conductivity(&self, phi: f64, d_f: f64, temperature: f64) -> f64 {
        rosseland_conductivity(self.beta_rad(phi, d_f), temperature)
    }
}

/// Cellwise optical property closure model for [`RadiationP1Config`].
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalClosure {
    /// Uniform constant `(β_rad, κ_a)` [1/m] across the domain.
    Constant {
        /// Transport extinction coefficient `β_rad` [1/m].
        beta_rad: f64,
        /// Absorption coefficient `κ_a` [1/m].
        kappa_a: f64,
    },
    /// Fibrous porous closure with uniform nominal fiber diameter `d_f` \[m\].
    Fibrous {
        /// Fibrous optical closure parameters.
        closure: FibrousOpticalClosure,
        /// Fiber diameter `d_f` \[m\].
        fiber_diameter: f64,
    },
    /// Fibrous porous closure evaluated from cellwise `specific_surface_area` `S_v` [1/m],
    /// falling back to `4 φ / fallback_diameter` where `S_v` is empty.
    FibrousFromSpecificArea {
        /// Fibrous optical closure parameters.
        closure: FibrousOpticalClosure,
        /// Fallback fiber diameter `d_f` \[m\] when `specific_surface_area` is not populated.
        fallback_diameter: f64,
    },
    /// Unified 2-D `(φ, d_f)` tabulated optical closure from a [`PorousClosureBundle2D`].
    ///
    /// Uses cellwise `d_f = 4 φ / S_v` when `specific_surface_area` is populated, falling back to `fallback_diameter`.
    Tabulated2D {
        /// Shared 2-D closure bundle supplying `(β_rad, κ_a)`.
        bundle: Arc<PorousClosureBundle2D>,
        /// Fallback characteristic diameter `d_f` \[m\] (`> 0`).
        fallback_diameter: f64,
    },
}

/// Physical boundary condition for the P1 incident radiation field `G` [W/m²].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RadiationBc {
    /// Marshak diffuse-gray wall at `temperature` \[K\] and `emissivity ∈ (0, 1]`.
    MarshakTemperature {
        /// Wall temperature `T_w` \[K\].
        temperature: f64,
        /// Wall emissivity `ε_w ∈ (0, 1]`.
        emissivity: f64,
    },
    /// Marshak boundary with prescribed inward radiative flux `incident_flux` [W/m²] and `emissivity ∈ (0, 1]`.
    MarshakIncidentFlux {
        /// Prescribed inward incident radiative flux `q_inc` [W/m²] (`G_inc = 4 q_inc`).
        incident_flux: f64,
        /// Effective boundary emissivity `ε_w ∈ (0, 1]`.
        emissivity: f64,
    },
    /// Prescribed incident radiation `G = g_wall` [W/m²] on the boundary face.
    Dirichlet(f64),
    /// Zero normal radiative heat flux (`∂G/∂n = 0`).
    Symmetry,
    /// Periodic across opposite domain faces (handled by mesh halo exchange).
    Periodic,
}

impl RadiationBc {
    /// Return `(h_M, G_inc)` for Marshak BCs, or `None` for non-Marshak BCs.
    #[inline]
    fn marshak_params(self) -> Option<(f64, f64)> {
        match self {
            RadiationBc::MarshakTemperature {
                temperature,
                emissivity,
            } => {
                assert!(
                    temperature >= 0.0 && temperature.is_finite(),
                    "wall temperature must be >= 0"
                );
                let h_m = marshak_factor(emissivity);
                let g_inc = 4.0 * STEFAN_BOLTZMANN * temperature.powi(4);
                Some((h_m, g_inc))
            }
            RadiationBc::MarshakIncidentFlux {
                incident_flux,
                emissivity,
            } => {
                assert!(
                    incident_flux.is_finite(),
                    "incident_flux must be finite"
                );
                let h_m = marshak_factor(emissivity);
                let g_inc = 4.0 * incident_flux;
                Some((h_m, g_inc))
            }
            _ => None,
        }
    }
}

/// Configuration for the volumetric P1 radiative heat transfer solver.
#[derive(Clone, Debug, PartialEq)]
pub struct RadiationP1Config {
    /// Optical property closure for `(β_rad, κ_a)`.
    pub closure: OpticalClosure,
    /// Boundary conditions indexed by `[XLo, XHi, YLo, YHi, ZLo, ZHi]`.
    pub boundaries: [RadiationBc; 6],
    /// Minimum extinction coefficient floor `β_min > 0` [1/m] for diffusivity stability.
    pub beta_min: f64,
    /// Relative PCG stopping tolerance `‖r‖₂ <= atol + rtol * ‖b‖₂`.
    pub rtol: f64,
    /// Absolute PCG stopping tolerance.
    pub atol: f64,
    /// Maximum PCG iterations.
    pub max_iters: usize,
}

impl RadiationP1Config {
    /// Create a P1 configuration with all boundaries defaulting to [`RadiationBc::Symmetry`].
    pub fn new(closure: OpticalClosure) -> Self {
        Self {
            closure,
            boundaries: [RadiationBc::Symmetry; 6],
            beta_min: DEFAULT_BETA_MIN,
            rtol: DEFAULT_RTOL,
            atol: DEFAULT_ATOL,
            max_iters: DEFAULT_MAX_ITERS,
        }
    }

    /// Create a P1 configuration backed by a 2-D `(φ, d_f)` [`PorousClosureBundle2D`].
    ///
    /// # Panics
    /// Panics if `fallback_diameter` is non-finite or `<= 0`.
    pub fn from_closure_bundle(
        bundle: Arc<PorousClosureBundle2D>,
        fallback_diameter: f64,
    ) -> Self {
        assert!(
            fallback_diameter.is_finite() && fallback_diameter > 0.0,
            "fallback_diameter must be finite and > 0"
        );
        Self::new(OpticalClosure::Tabulated2D {
            bundle,
            fallback_diameter,
        })
    }

    /// Set the boundary condition on a specific [`BoundarySide`].
    pub fn with_boundary(mut self, side: BoundarySide, bc: RadiationBc) -> Self {
        self.boundaries[side_index(side)] = bc;
        self
    }

    /// Set the minimum extinction coefficient floor `β_min > 0` [1/m].
    pub fn with_beta_min(mut self, beta_min: f64) -> Self {
        assert!(beta_min > 0.0 && beta_min.is_finite(), "beta_min must be > 0");
        self.beta_min = beta_min;
        self
    }

    /// Set PCG relative and absolute residual tolerances.
    pub fn with_tolerances(mut self, rtol: f64, atol: f64) -> Self {
        assert!(rtol >= 0.0 && rtol.is_finite(), "rtol must be >= 0");
        assert!(atol >= 0.0 && atol.is_finite(), "atol must be >= 0");
        self.rtol = rtol;
        self.atol = atol;
        self
    }

    /// Set the maximum number of PCG iterations.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        assert!(max_iters > 0, "max_iters must be > 0");
        self.max_iters = max_iters;
        self
    }
}

/// Convergence report returned by [`solve_radiation_p1`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RadiationP1Report {
    /// Number of PCG iterations executed.
    pub iterations: usize,
    /// Final global L2 residual norm `‖b - A G‖₂`.
    pub residual_norm: f64,
    /// Global L2 RHS norm `‖b‖₂`.
    pub rhs_norm: f64,
    /// Relative residual `‖r‖₂ / max(‖b‖₂, 1e-30)`.
    pub relative_residual: f64,
    /// Whether the stopping criterion was satisfied.
    pub converged: bool,
}

/// Cell-centered P1 radiation fields and reusable PCG scratch buffers.
#[derive(Clone, Debug, Default)]
pub struct RadiationP1State {
    /// Total cells on this rank (owned + ghosts).
    pub n_cells: usize,
    /// Incident radiation `G` [W/m²] per cell.
    pub g: Vec<f64>,
    /// Volumetric radiative heating source `q_rad = κ_a (G - 4 σ T_s⁴)` [W/m³] to solid energy.
    pub q_rad: Vec<f64>,
    /// Cell-centered solid temperature `T_s` \[K\].
    pub temp_solid: Vec<f64>,
    /// Cell-centered transport extinction coefficient `β_rad` [1/m].
    pub beta_rad: Vec<f64>,
    /// Cell-centered absorption coefficient `κ_a` [1/m].
    pub kappa_a: Vec<f64>,
    /// Optional cell-centered projected specific surface area `S_v` [1/m].
    pub specific_surface_area: Vec<f64>,
    /// Convergence report from the most recent solve.
    pub last_report: RadiationP1Report,

    d_rad: Vec<f64>,
    diag: Vec<f64>,
    rhs: Vec<f64>,
    t_xm: Vec<f64>,
    t_xp: Vec<f64>,
    t_ym: Vec<f64>,
    t_yp: Vec<f64>,
    t_zm: Vec<f64>,
    t_zp: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_send_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_recv_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_ops: SendRecvOpsStore,
}

impl RadiationP1State {
    /// Allocate state arrays for `n_cells` total cells.
    pub fn new(n_cells: usize) -> Self {
        let mut st = Self::default();
        st.resize(n_cells);
        st
    }

    /// Resize all state and scratch arrays to `n_cells` (preserving existing `g` capacity).
    pub fn resize(&mut self, n_cells: usize) {
        self.n_cells = n_cells;
        self.g.resize(n_cells, 0.0);
        self.q_rad.resize(n_cells, 0.0);
        self.temp_solid.resize(n_cells, 300.0);
        self.beta_rad.resize(n_cells, 1.0);
        self.kappa_a.resize(n_cells, 1.0);
        self.d_rad.resize(n_cells, 0.0);
        self.diag.resize(n_cells, 0.0);
        self.rhs.resize(n_cells, 0.0);
        self.t_xm.resize(n_cells, 0.0);
        self.t_xp.resize(n_cells, 0.0);
        self.t_ym.resize(n_cells, 0.0);
        self.t_yp.resize(n_cells, 0.0);
        self.t_zm.resize(n_cells, 0.0);
        self.t_zp.resize(n_cells, 0.0);
        self.r.resize(n_cells, 0.0);
        self.z.resize(n_cells, 0.0);
        self.p.resize(n_cells, 0.0);
        self.ap.resize(n_cells, 0.0);
    }

    /// Initialize uniform solid temperature `t_solid` \[K\] and blackbody equilibrium `G = 4 σ T_s⁴`.
    pub fn init_uniform_temperature(&mut self, t_solid: f64) {
        assert!(t_solid >= 0.0 && t_solid.is_finite(), "t_solid must be >= 0");
        self.temp_solid.fill(t_solid);
        self.g.fill(4.0 * STEFAN_BOLTZMANN * t_solid.powi(4));
        self.q_rad.fill(0.0);
    }

    /// Populate `beta_rad` and `kappa_a` on all cells from [`PorosityField`] and [`OpticalClosure`].
    pub fn populate_optical_properties(&mut self, por: &PorosityField, closure: OpticalClosure) {
        let nc = self.n_cells;
        assert_eq!(por.phi.len(), nc, "PorosityField size mismatch");
        match closure {
            OpticalClosure::Constant { beta_rad, kappa_a } => {
                assert!(beta_rad >= 0.0 && beta_rad.is_finite(), "beta_rad must be >= 0");
                assert!(kappa_a >= 0.0 && kappa_a.is_finite(), "kappa_a must be >= 0");
                self.beta_rad.fill(beta_rad);
                self.kappa_a.fill(kappa_a);
            }
            OpticalClosure::Fibrous {
                closure: fib,
                fiber_diameter,
            } => {
                for c in 0..nc {
                    let props = fib.eval(por.phi[c], fiber_diameter);
                    self.beta_rad[c] = props.beta_rad;
                    self.kappa_a[c] = props.kappa_a;
                }
            }
            OpticalClosure::FibrousFromSpecificArea {
                closure: fib,
                fallback_diameter,
            } => {
                let has_sv = self.specific_surface_area.len() == nc;
                for c in 0..nc {
                    let props = if has_sv {
                        fib.eval_from_sv(self.specific_surface_area[c])
                    } else {
                        fib.eval(por.phi[c], fallback_diameter)
                    };
                    self.beta_rad[c] = props.beta_rad;
                    self.kappa_a[c] = props.kappa_a;
                }
            }
            OpticalClosure::Tabulated2D {
                bundle,
                fallback_diameter,
            } => {
                let has_sv = self.specific_surface_area.len() == nc;
                for c in 0..nc {
                    let phi = por.phi[c];
                    let d_f = if has_sv {
                        effective_cylinder_diameter(phi, self.specific_surface_area[c])
                            .unwrap_or(fallback_diameter)
                    } else {
                        fallback_diameter
                    };
                    let props = bundle.eval_optical(phi, d_f);
                    self.beta_rad[c] = props.beta_rad;
                    self.kappa_a[c] = props.kappa_a;
                }
            }
        }
    }
}

#[inline]
fn side_index(side: BoundarySide) -> usize {
    match side {
        BoundarySide::XLo => 0,
        BoundarySide::XHi => 1,
        BoundarySide::YLo => 2,
        BoundarySide::YHi => 3,
        BoundarySide::ZLo => 4,
        BoundarySide::ZHi => 5,
    }
}

#[inline]
fn harmonic_mean(a: f64, b: f64) -> f64 {
    let denom = a + b;
    if denom > 0.0 {
        2.0 * a * b / denom
    } else {
        0.0
    }
}

#[inline]
fn boundary_conductance_and_ginc(bc: RadiationBc, d_cell: f64, dx_half: f64) -> (f64, f64) {
    match bc {
        RadiationBc::Symmetry | RadiationBc::Periodic => (0.0, 0.0),
        RadiationBc::Dirichlet(g_wall) => (d_cell / dx_half, g_wall),
        RadiationBc::MarshakTemperature { .. } | RadiationBc::MarshakIncidentFlux { .. } => {
            let (h_m, g_inc) = bc.marshak_params().unwrap();
            let c_b = (h_m * d_cell) / (d_cell + h_m * dx_half);
            (c_b, g_inc)
        }
    }
}

/// Exchange a single cell-centered scalar field across periodic local copies and MPI halo links.
pub fn exchange_scalar_halo<M: StructuredMesh>(
    mesh: &M,
    field: &mut [f64],
    #[cfg(feature = "mpi-routing")] send_buf: &mut Vec<f64>,
    #[cfg(feature = "mpi-routing")] recv_buf: &mut Vec<f64>,
    #[cfg(feature = "mpi-routing")] ops_store: &mut SendRecvOpsStore,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    let plan = mesh.halo_plan();
    for copy in &plan.local_copies {
        for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
            field[dst] = field[src];
        }
    }

    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm {
        if !plan.is_serial() && !plan.links.is_empty() {
            let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
            let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
            send_buf.resize(total_send, 0.0);
            recv_buf.resize(total_recv, 0.0);

            let mut cursor = 0usize;
            for link in &plan.links {
                for &c in &link.send_cells {
                    send_buf[cursor] = field[c];
                    cursor += 1;
                }
            }

            halo_sendrecv_batch(comm, &plan.links, ops_store, 1, send_buf, recv_buf);

            let mut rcursor = 0usize;
            for link in &plan.links {
                for &c in &link.recv_cells {
                    field[c] = recv_buf[rcursor];
                    rcursor += 1;
                }
            }
        }
    }
}

#[inline]
fn global_sum(
    local: f64,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm {
        return comm.all_reduce_sum_f64(local);
    }
    local
}

/// Assemble the discrete symmetric P1 operator `A` and right-hand side `b` on owned cells.
fn assemble_p1_system<M: StructuredMesh>(
    mesh: &M,
    state: &mut RadiationP1State,
    cfg: &RadiationP1Config,
    phys_sides: [bool; 6],
    ext_source: Option<&[f64]>,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let nc = mesh.n_cells_total();

    for c in 0..nc {
        let beta = state.beta_rad[c].max(cfg.beta_min);
        state.d_rad[c] = 1.0 / (3.0 * beta);
    }

    exchange_scalar_halo(
        mesh,
        &mut state.d_rad,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_send_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_recv_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_ops,
        #[cfg(feature = "mpi-routing")]
        comm,
    );

    let dims = [ni, nj, nk];
    let lo_sides = [BoundarySide::XLo, BoundarySide::YLo, BoundarySide::ZLo];
    let hi_sides = [BoundarySide::XHi, BoundarySide::YHi, BoundarySide::ZHi];

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vol = mesh.cell_volume(c);
                let kappa = state.kappa_a[c].max(0.0);
                let eb = 4.0 * STEFAN_BOLTZMANN * state.temp_solid[c].powi(4);
                let s_ext = ext_source.map_or(0.0, |s| s[c]);

                state.diag[c] = kappa * vol;
                state.rhs[c] = vol * (kappa * eb + s_ext);
                state.t_xm[c] = 0.0;
                state.t_xp[c] = 0.0;
                state.t_ym[c] = 0.0;
                state.t_yp[c] = 0.0;
                state.t_zm[c] = 0.0;
                state.t_zp[c] = 0.0;
            }
        }
    }

    for axis in 0..3 {
        let n_ax = dims[axis];
        let ax1 = (axis + 1) % 3;
        let ax2 = (axis + 2) % 3;
        let n1 = dims[ax1];
        let n2 = dims[ax2];
        let phys_lo = phys_sides[side_index(lo_sides[axis])];
        let phys_hi = phys_sides[side_index(hi_sides[axis])];
        let bc_lo = cfg.boundaries[side_index(lo_sides[axis])];
        let bc_hi = cfg.boundaries[side_index(hi_sides[axis])];

        for i2 in 0..n2 {
            let h2 = mesh.spacing(ax2, i2);
            for i1 in 0..n1 {
                let area = mesh.spacing(ax1, i1) * h2;
                for ia in 0..=n_ax {
                    let lo_owned = ia > 0;
                    let hi_owned = ia < n_ax;
                    let is_phys_lo = ia == 0 && phys_lo && !matches!(bc_lo, RadiationBc::Periodic);
                    let is_phys_hi =
                        ia == n_ax && phys_hi && !matches!(bc_hi, RadiationBc::Periodic);

                    let mut raw_lo = [0usize; 3];
                    let mut raw_hi = [0usize; 3];
                    raw_lo[axis] = ng + ia - 1;
                    raw_lo[ax1] = ng + i1;
                    raw_lo[ax2] = ng + i2;
                    raw_hi[axis] = ng + ia;
                    raw_hi[ax1] = ng + i1;
                    raw_hi[ax2] = ng + i2;

                    if is_phys_lo {
                        let c = mesh.idx_raw(raw_hi[0], raw_hi[1], raw_hi[2]);
                        let dx_half = 0.5 * mesh.spacing(axis, 0);
                        let (c_b, g_inc) =
                            boundary_conductance_and_ginc(bc_lo, state.d_rad[c], dx_half);
                        let cond = area * c_b;
                        state.diag[c] += cond;
                        state.rhs[c] += cond * g_inc;
                    } else if is_phys_hi {
                        let c = mesh.idx_raw(raw_lo[0], raw_lo[1], raw_lo[2]);
                        let dx_half = 0.5 * mesh.spacing(axis, n_ax - 1);
                        let (c_b, g_inc) =
                            boundary_conductance_and_ginc(bc_hi, state.d_rad[c], dx_half);
                        let cond = area * c_b;
                        state.diag[c] += cond;
                        state.rhs[c] += cond * g_inc;
                    } else {
                        let c_lo = mesh.idx_raw(raw_lo[0], raw_lo[1], raw_lo[2]);
                        let c_hi = mesh.idx_raw(raw_hi[0], raw_hi[1], raw_hi[2]);
                        let x_lo = mesh.cell_centroid(c_lo)[axis];
                        let x_hi = mesh.cell_centroid(c_hi)[axis];
                        let dist = (x_hi - x_lo).abs().max(1e-30);
                        let d_f = harmonic_mean(state.d_rad[c_lo], state.d_rad[c_hi]);
                        let t_f = area * d_f / dist;

                        if lo_owned {
                            state.diag[c_lo] += t_f;
                            match axis {
                                0 => state.t_xp[c_lo] = t_f,
                                1 => state.t_yp[c_lo] = t_f,
                                _ => state.t_zp[c_lo] = t_f,
                            }
                        }
                        if hi_owned {
                            state.diag[c_hi] += t_f;
                            match axis {
                                0 => state.t_xm[c_hi] = t_f,
                                1 => state.t_ym[c_hi] = t_f,
                                _ => state.t_zm[c_hi] = t_f,
                            }
                        }
                    }
                }
            }
        }
    }
}

struct P1Operator<'a> {
    diag: &'a [f64],
    t_xm: &'a [f64],
    t_xp: &'a [f64],
    t_ym: &'a [f64],
    t_yp: &'a [f64],
    t_zm: &'a [f64],
    t_zp: &'a [f64],
}

/// Apply the assembled discrete P1 operator `out = A * x` on owned cells (after halo exchange on `x`).
fn apply_p1_operator<M: StructuredMesh>(mesh: &M, op: &P1Operator<'_>, x: &[f64], out: &mut [f64]) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    for k in 0..nk {
        let rk = k + ng;
        for j in 0..nj {
            let rj = j + ng;
            for i in 0..ni {
                let ri = i + ng;
                let c = mesh.idx_raw(ri, rj, rk);
                let mut val = op.diag[c] * x[c];
                let txm = op.t_xm[c];
                if txm != 0.0 {
                    val -= txm * x[mesh.idx_raw(ri - 1, rj, rk)];
                }
                let txp = op.t_xp[c];
                if txp != 0.0 {
                    val -= txp * x[mesh.idx_raw(ri + 1, rj, rk)];
                }
                let tym = op.t_ym[c];
                if tym != 0.0 {
                    val -= tym * x[mesh.idx_raw(ri, rj - 1, rk)];
                }
                let typ = op.t_yp[c];
                if typ != 0.0 {
                    val -= typ * x[mesh.idx_raw(ri, rj + 1, rk)];
                }
                let tzm = op.t_zm[c];
                if tzm != 0.0 {
                    val -= tzm * x[mesh.idx_raw(ri, rj, rk - 1)];
                }
                let tzp = op.t_zp[c];
                if tzp != 0.0 {
                    val -= tzp * x[mesh.idx_raw(ri, rj, rk + 1)];
                }
                out[c] = val;
            }
        }
    }
}

/// Solve `-∇·((1/(3 β_rad)) ∇G) + κ_a G = 4 κ_a σ T_s⁴ + S_ext` using Jacobi-preconditioned CG
/// and populate `state.q_rad = κ_a (G - 4 σ T_s⁴)` on all owned cells.
///
/// # Panics
/// Panics if `state.n_cells != mesh.n_cells_total()` or `ext_source` length does not match.
pub fn solve_radiation_p1<M: StructuredMesh>(
    mesh: &M,
    state: &mut RadiationP1State,
    cfg: &RadiationP1Config,
    ext_source: Option<&[f64]>,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> RadiationP1Report {
    let nc = mesh.n_cells_total();
    assert_eq!(state.n_cells, nc, "RadiationP1State cell count mismatch");
    if let Some(s) = ext_source {
        assert_eq!(s.len(), nc, "ext_source length mismatch");
    }

    let phys_sides = detect_physical_sides(mesh);
    assemble_p1_system(
        mesh,
        state,
        cfg,
        phys_sides,
        ext_source,
        #[cfg(feature = "mpi-routing")]
        comm,
    );

    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    let mut rhs_sq_local = 0.0;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                rhs_sq_local += state.rhs[c] * state.rhs[c];
            }
        }
    }
    let rhs_norm = global_sum(
        rhs_sq_local,
        #[cfg(feature = "mpi-routing")]
        comm,
    )
    .sqrt();
    let tol = cfg.atol + cfg.rtol * rhs_norm;

    exchange_scalar_halo(
        mesh,
        &mut state.g,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_send_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_recv_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_ops,
        #[cfg(feature = "mpi-routing")]
        comm,
    );

    let op = P1Operator {
        diag: &state.diag,
        t_xm: &state.t_xm,
        t_xp: &state.t_xp,
        t_ym: &state.t_ym,
        t_yp: &state.t_yp,
        t_zm: &state.t_zm,
        t_zp: &state.t_zp,
    };
    apply_p1_operator(mesh, &op, &state.g, &mut state.ap);

    let mut r_sq_local = 0.0;
    let mut rz_local = 0.0;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let rc = state.rhs[c] - state.ap[c];
                state.r[c] = rc;
                let inv_d = if state.diag[c] > 0.0 {
                    1.0 / state.diag[c]
                } else {
                    0.0
                };
                let zc = inv_d * rc;
                state.z[c] = zc;
                state.p[c] = zc;
                r_sq_local += rc * rc;
                rz_local += rc * zc;
            }
        }
    }

    let mut res_norm = global_sum(
        r_sq_local,
        #[cfg(feature = "mpi-routing")]
        comm,
    )
    .sqrt();
    let mut rz = global_sum(
        rz_local,
        #[cfg(feature = "mpi-routing")]
        comm,
    );

    let mut iters = 0usize;
    let mut converged = res_norm <= tol;

    while !converged && iters < cfg.max_iters {
        exchange_scalar_halo(
            mesh,
            &mut state.p,
            #[cfg(feature = "mpi-routing")]
            &mut state.halo_send_buf,
            #[cfg(feature = "mpi-routing")]
            &mut state.halo_recv_buf,
            #[cfg(feature = "mpi-routing")]
            &mut state.halo_ops,
            #[cfg(feature = "mpi-routing")]
            comm,
        );

        let op = P1Operator {
            diag: &state.diag,
            t_xm: &state.t_xm,
            t_xp: &state.t_xp,
            t_ym: &state.t_ym,
            t_yp: &state.t_yp,
            t_zm: &state.t_zm,
            t_zp: &state.t_zp,
        };
        apply_p1_operator(mesh, &op, &state.p, &mut state.ap);

        let mut p_ap_local = 0.0;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    p_ap_local += state.p[c] * state.ap[c];
                }
            }
        }
        let p_ap = global_sum(
            p_ap_local,
            #[cfg(feature = "mpi-routing")]
            comm,
        );
        if p_ap <= 0.0 || !p_ap.is_finite() {
            break;
        }
        let alpha = rz / p_ap;

        let mut r_sq_new_local = 0.0;
        let mut rz_new_local = 0.0;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    state.g[c] += alpha * state.p[c];
                    let rc = state.r[c] - alpha * state.ap[c];
                    state.r[c] = rc;
                    let inv_d = if state.diag[c] > 0.0 {
                        1.0 / state.diag[c]
                    } else {
                        0.0
                    };
                    let zc = inv_d * rc;
                    state.z[c] = zc;
                    r_sq_new_local += rc * rc;
                    rz_new_local += rc * zc;
                }
            }
        }

        iters += 1;
        res_norm = global_sum(
            r_sq_new_local,
            #[cfg(feature = "mpi-routing")]
            comm,
        )
        .sqrt();
        if res_norm <= tol {
            converged = true;
            break;
        }

        let rz_new = global_sum(
            rz_new_local,
            #[cfg(feature = "mpi-routing")]
            comm,
        );
        if rz.abs() <= 1e-300 {
            break;
        }
        let beta_cg = rz_new / rz;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    state.p[c] = state.z[c] + beta_cg * state.p[c];
                }
            }
        }
        rz = rz_new;
    }

    exchange_scalar_halo(
        mesh,
        &mut state.g,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_send_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_recv_buf,
        #[cfg(feature = "mpi-routing")]
        &mut state.halo_ops,
        #[cfg(feature = "mpi-routing")]
        comm,
    );

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let eb = 4.0 * STEFAN_BOLTZMANN * state.temp_solid[c].powi(4);
                state.q_rad[c] = state.kappa_a[c].max(0.0) * (state.g[c] - eb);
            }
        }
    }

    let report = RadiationP1Report {
        iterations: iters,
        residual_norm: res_norm,
        rhs_norm,
        relative_residual: res_norm / rhs_norm.max(1e-30),
        converged,
    };
    state.last_report = report;
    report
}

/// Integrated volumetric radiative heating `∫_Ω q_rad dV` \[W\] over owned cells (globally summed if MPI).
pub fn total_volumetric_radiative_heating<M: StructuredMesh>(
    mesh: &M,
    state: &RadiationP1State,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut sum = 0.0;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                sum += mesh.cell_volume(c) * state.q_rad[c];
            }
        }
    }
    global_sum(
        sum,
        #[cfg(feature = "mpi-routing")]
        comm,
    )
}

/// Integrated outward radiative power `∮_{∂Ω} q_r · n dA` \[W\] across all physical boundaries.
pub fn net_boundary_radiative_power<M: StructuredMesh>(
    mesh: &M,
    state: &RadiationP1State,
    cfg: &RadiationP1Config,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let dims = [ni, nj, nk];
    let phys_sides = detect_physical_sides(mesh);
    let lo_sides = [BoundarySide::XLo, BoundarySide::YLo, BoundarySide::ZLo];
    let hi_sides = [BoundarySide::XHi, BoundarySide::YHi, BoundarySide::ZHi];

    let mut power = 0.0;
    for axis in 0..3 {
        let n_ax = dims[axis];
        let ax1 = (axis + 1) % 3;
        let ax2 = (axis + 2) % 3;
        let n1 = dims[ax1];
        let n2 = dims[ax2];

        let phys_lo = phys_sides[side_index(lo_sides[axis])];
        let bc_lo = cfg.boundaries[side_index(lo_sides[axis])];
        if phys_lo && !matches!(bc_lo, RadiationBc::Periodic | RadiationBc::Symmetry) {
            let dx_half = 0.5 * mesh.spacing(axis, 0);
            for i2 in 0..n2 {
                let h2 = mesh.spacing(ax2, i2);
                for i1 in 0..n1 {
                    let area = mesh.spacing(ax1, i1) * h2;
                    let mut raw = [0usize; 3];
                    raw[axis] = ng;
                    raw[ax1] = ng + i1;
                    raw[ax2] = ng + i2;
                    let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                    let d_c = 1.0 / (3.0 * state.beta_rad[c].max(cfg.beta_min));
                    let (c_b, g_inc) = boundary_conductance_and_ginc(bc_lo, d_c, dx_half);
                    power += area * c_b * (state.g[c] - g_inc);
                }
            }
        }

        let phys_hi = phys_sides[side_index(hi_sides[axis])];
        let bc_hi = cfg.boundaries[side_index(hi_sides[axis])];
        if phys_hi && !matches!(bc_hi, RadiationBc::Periodic | RadiationBc::Symmetry) {
            let dx_half = 0.5 * mesh.spacing(axis, n_ax - 1);
            for i2 in 0..n2 {
                let h2 = mesh.spacing(ax2, i2);
                for i1 in 0..n1 {
                    let area = mesh.spacing(ax1, i1) * h2;
                    let mut raw = [0usize; 3];
                    raw[axis] = ng + n_ax - 1;
                    raw[ax1] = ng + i1;
                    raw[ax2] = ng + i2;
                    let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                    let d_c = 1.0 / (3.0 * state.beta_rad[c].max(cfg.beta_min));
                    let (c_b, g_inc) = boundary_conductance_and_ginc(bc_hi, d_c, dx_half);
                    power += area * c_b * (state.g[c] - g_inc);
                }
            }
        }
    }

    global_sum(
        power,
        #[cfg(feature = "mpi-routing")]
        comm,
    )
}

/// Evaluate cell-centered radiative heat flux `q_r = -(1/(3 β_rad)) ∇G` [W/m²] at owned cell `(i, j, k)`.
pub fn cell_radiative_flux<M: StructuredMesh>(
    mesh: &M,
    state: &RadiationP1State,
    cfg: &RadiationP1Config,
    i: usize,
    j: usize,
    k: usize,
) -> Vec3 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let dims = [ni, nj, nk];
    let idx = [i, j, k];
    let phys_sides = detect_physical_sides(mesh);
    let lo_sides = [BoundarySide::XLo, BoundarySide::YLo, BoundarySide::ZLo];
    let hi_sides = [BoundarySide::XHi, BoundarySide::YHi, BoundarySide::ZHi];
    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
    let d_c = 1.0 / (3.0 * state.beta_rad[c].max(cfg.beta_min));

    let mut q = [0.0; 3];
    for axis in 0..3 {
        let ia = idx[axis];
        let n_ax = dims[axis];
        let phys_lo = phys_sides[side_index(lo_sides[axis])];
        let phys_hi = phys_sides[side_index(hi_sides[axis])];
        let bc_lo = cfg.boundaries[side_index(lo_sides[axis])];
        let bc_hi = cfg.boundaries[side_index(hi_sides[axis])];

        // Compute left and right face fluxes along this axis and average them.
        let q_lo = if ia == 0 && phys_lo && !matches!(bc_lo, RadiationBc::Periodic) {
            let dx_half = 0.5 * mesh.spacing(axis, 0);
            let (c_b, g_inc) = boundary_conductance_and_ginc(bc_lo, d_c, dx_half);
            // Outward normal on lo face is -e_axis, so q_r · e_axis = -c_b (G_c - G_inc).
            -c_b * (state.g[c] - g_inc)
        } else {
            let mut raw_l = [i + ng, j + ng, k + ng];
            raw_l[axis] -= 1;
            let c_l = mesh.idx_raw(raw_l[0], raw_l[1], raw_l[2]);
            let d_l = 1.0 / (3.0 * state.beta_rad[c_l].max(cfg.beta_min));
            let dist = (mesh.cell_centroid(c)[axis] - mesh.cell_centroid(c_l)[axis])
                .abs()
                .max(1e-30);
            -harmonic_mean(d_l, d_c) * (state.g[c] - state.g[c_l]) / dist
        };

        let q_hi = if ia + 1 == n_ax && phys_hi && !matches!(bc_hi, RadiationBc::Periodic) {
            let dx_half = 0.5 * mesh.spacing(axis, n_ax - 1);
            let (c_b, g_inc) = boundary_conductance_and_ginc(bc_hi, d_c, dx_half);
            c_b * (state.g[c] - g_inc)
        } else {
            let mut raw_r = [i + ng, j + ng, k + ng];
            raw_r[axis] += 1;
            let c_r = mesh.idx_raw(raw_r[0], raw_r[1], raw_r[2]);
            let d_r = 1.0 / (3.0 * state.beta_rad[c_r].max(cfg.beta_min));
            let dist = (mesh.cell_centroid(c_r)[axis] - mesh.cell_centroid(c)[axis])
                .abs()
                .max(1e-30);
            -harmonic_mean(d_c, d_r) * (state.g[c_r] - state.g[c]) / dist
        };

        q[axis] = 0.5 * (q_lo + q_hi);
    }
    q
}

/// Exact 1-D analytical P1 incident radiation `G(x)` [W/m²] for a uniform isothermal slab `x ∈ [0, L]`.
///
/// Supports Marshak, Dirichlet, and Symmetry boundary conditions on both ends, covering both
/// `κ_a == 0` (radiative equilibrium / pure scattering) and `κ_a > 0` (absorbing-emitting).
///
/// # Panics
/// Panics if `length <= 0`, `beta_rad <= 0`, `kappa_a < 0`, or the 2×2 boundary system is singular.
pub fn analytical_1d_slab_p1(
    x: f64,
    length: f64,
    beta_rad: f64,
    kappa_a: f64,
    t_solid: f64,
    bc_lo: RadiationBc,
    bc_hi: RadiationBc,
) -> f64 {
    assert!(length > 0.0 && length.is_finite(), "length must be > 0");
    assert!(beta_rad > 0.0 && beta_rad.is_finite(), "beta_rad must be > 0");
    assert!(kappa_a >= 0.0 && kappa_a.is_finite(), "kappa_a must be >= 0");
    let d_r = 1.0 / (3.0 * beta_rad);
    let eb = 4.0 * STEFAN_BOLTZMANN * t_solid.powi(4);

    // Robin representation at x=0: a0 * G(0) - b0 * G'(0) = r0
    // Robin representation at x=L: a1 * G(L) + b1 * G'(L) = r1
    let bc_coeffs = |bc: RadiationBc| -> (f64, f64, f64) {
        match bc {
            RadiationBc::Dirichlet(g_w) => (1.0, 0.0, g_w),
            RadiationBc::Symmetry => (0.0, d_r, 0.0),
            RadiationBc::MarshakTemperature { .. } | RadiationBc::MarshakIncidentFlux { .. } => {
                let (h_m, g_inc) = bc.marshak_params().unwrap();
                (h_m, d_r, h_m * g_inc)
            }
            RadiationBc::Periodic => panic!("Periodic BC is not supported in analytical_1d_slab_p1"),
        }
    };
    let (a0, b0, r0) = bc_coeffs(bc_lo);
    let (a1, b1, r1) = bc_coeffs(bc_hi);

    if kappa_a == 0.0 {
        // G(x) = c0 + c1 * x
        let m00 = a0;
        let m01 = -b0;
        let m10 = a1;
        let m11 = a1 * length + b1;
        let det = m00 * m11 - m01 * m10;
        assert!(det.abs() > 1e-30, "singular 1-D P1 boundary system");
        let c0 = (r0 * m11 - m01 * r1) / det;
        let c1 = (m00 * r1 - r0 * m10) / det;
        return c0 + c1 * x;
    }

    // G(x) = eb + c1 * exp(-lam * x) + c2 * exp(-lam * (L - x))
    // Use decaying exponentials on [0, L] to avoid overflow at large optical thickness.
    let lam = (kappa_a / d_r).sqrt();
    let e_l = (-lam * length).exp();
    let rhs0 = r0 - a0 * eb;
    let rhs1 = r1 - a1 * eb;

    let m00 = a0 + b0 * lam;
    let m01 = (a0 - b0 * lam) * e_l;
    let m10 = (a1 - b1 * lam) * e_l;
    let m11 = a1 + b1 * lam;
    let det = m00 * m11 - m01 * m10;
    assert!(det.abs() > 1e-30, "singular 1-D P1 boundary system");
    let c1 = (rhs0 * m11 - m01 * rhs1) / det;
    let c2 = (m00 * rhs1 - rhs0 * m10) / det;
    eb + c1 * (-lam * x).exp() + c2 * (-lam * (length - x)).exp()
}

/// Setup system initializing [`RadiationP1State`] on `M` from [`RadiationP1Config`] and [`PorosityField`].
pub fn init_radiation_p1_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    cfg: Res<RadiationP1Config>,
    mut state: ResMut<RadiationP1State>,
) {
    let nc = mesh.n_cells_total();
    state.resize(nc);
    state.init_uniform_temperature(300.0);
    if let Some(por) = reg.get::<PorosityField>() {
        if por.phi.len() == state.n_cells {
            state.populate_optical_properties(&por, cfg.closure.clone());
        }
    }
}

/// `MeshScheduleSet::PostUpdate` system updating optical properties from [`PorosityField`] and
/// solving the P1 radiative transfer equation for `G` and `q_rad`.
pub fn radiation_p1_solve_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    cfg: Res<RadiationP1Config>,
    mut state: ResMut<RadiationP1State>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if state.n_cells != mesh.n_cells_total() {
        state.resize(mesh.n_cells_total());
    }
    if let Some(por) = reg.get::<PorosityField>() {
        if por.phi.len() == state.n_cells {
            state.populate_optical_properties(&por, cfg.closure.clone());
        }
    }
    solve_radiation_p1(
        &*mesh,
        &mut state,
        &cfg,
        None,
        #[cfg(feature = "mpi-routing")]
        comm.as_deref().map(|c| c.0.as_ref()),
    );
}

/// Plugin registering [`RadiationP1Config`], [`RadiationP1State`], and P1 radiative transfer systems.
pub struct RadiationP1Plugin<M: StructuredMesh = UniformMesh> {
    /// P1 radiative transfer configuration.
    pub config: RadiationP1Config,
    _marker: PhantomData<fn() -> M>,
}

impl<M: StructuredMesh> RadiationP1Plugin<M> {
    /// Construct the plugin with an explicit [`RadiationP1Config`].
    pub fn new(config: RadiationP1Config) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }
}

impl<M: StructuredMesh> Plugin for RadiationP1Plugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["radiation_p1"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(self.config.clone());
        app.add_resource(RadiationP1State::default());
        app.add_setup_system(
            init_radiation_p1_system::<M>,
            grass_app::ScheduleSetupSet::Setup,
        );
        app.add_update_system(radiation_p1_solve_system::<M>, MeshScheduleSet::PostUpdate);
    }
}
