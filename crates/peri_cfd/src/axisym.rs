//! 2-D axisymmetric `(x = axial, r = y >= 0)` compressible inviscid geometric
//! source and volume-averaged Navier–Stokes viscous/conductive operator for
//! porous-overlap CFD on structured meshes.
//!
//! ## Governing equations
//!
//! On a 2-D axisymmetric domain with axial coordinate `x` (axis 0), radial
//! coordinate `r = y >= 0` (axis 1), and single slab along `z` (axis 2), the
//! volume-averaged compressible Navier–Stokes equations for void fraction
//! `ε(x, r) = 1 - φ(x, r)` (`0 < ε ≤ 1`) are:
//!
//! 1. **Inviscid cylindrical geometric source** ([`axisym_inviscid_source_system`]):
//!    ```text
//!    S_axisym = -(1/r) * (ε ρ u_r, ε ρ u_x u_r, ε ρ u_r², 0, ε (ρ E + p) u_r)
//!    ```
//!    Added on top of the Cartesian volume-averaged flux divergence
//!    (`-∂F_x/∂x - ∂F_r/∂r + p ∇ε`), this reproduces exact cylindrical radial
//!    advection `-(1/r) ∂(r F_r)/∂r` while cancelling the hoop pressure term in
//!    radial momentum. It vanishes identically for any uniform axial free stream
//!    (`u_r = 0`) regardless of spatial variations in `ε(x, r)`.
//!
//! 2. **Volume-averaged cylindrical viscous & conductive operator**
//!    ([`axisym_porous_viscous_system`]):
//!    ```text
//!    RHS_visc = ∂(f_ε F_x)/∂x + (1/r) ∂(r f_ε F_r)/∂r - (0, 0, f_ε(ε, ε) τ_θθ / r, 0, 0)
//!    ```
//!    where `f_ε(ε_lo, ε_hi)` is evaluated via [`face_viscous_factor`] (supporting
//!    [`ViscousPorosityScaling::InterfaceAware`], `FaceEps`, and `Intrinsic`),
//!    radial face fluxes use exact cylindrical finite-volume weighting
//!    `(r_+ F_{r,+} - r_- F_{r,-}) / (r_m Δr)` (vanishing identically at
//!    `r_- = 0`), and `τ_θθ = 2 μ (u_r / r) - (2/3) μ (∇·u)` is the cylindrical
//!    hoop stress.
//!
//! ## MPI invariance & GPU-aware design
//!
//! - **1st-ghost-ring centred gradients (`ng >= 2`)**: centred velocity
//!   derivatives `(∂u_x/∂x, ∂u_r/∂x, ∂u_x/∂r, ∂u_r/∂r)` are computed on all
//!   owned cells *and* the first ghost ring using the second ghost ring as the
//!   outer stencil point. Tangential velocity derivatives at faces straddling
//!   MPI subdomain cuts therefore match the serial 1-rank oracle to machine
//!   precision (enable `HaloTopology::Full26` on `UniformMeshPlugin` for
//!   2-D `Px × Py` decompositions so diagonal corner ghosts across interior
//!   rank cuts are also exchanged).
//! - **Allocation-free SoA layout**: all per-cell scratch columns live in
//!   [`AxisymPorousSoaBuffers`], which is resized once and reused with zero
//!   heap allocations on every subsequent RK stage.
//! - **No `f64` atomics**: each owned cell writes exclusively to its own
//!   `state.rhs[c]` entry.

use std::marker::PhantomData;

use cfd_eos::{thermal_conductivity_pr, Eos, EosResource, IdealGas, Prandtl, Viscosity};
use cfd_state::{CfdState, ConsVar, SolidMask};
use field_core::{FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

use crate::deposit::PorosityField;
use crate::viscous_porous::{
    face_viscous_factor, volume_averaged_cfl_system, ViscousPorosityScaling,
    VolumeAveragedViscousConfig,
};

/// Floor applied to cell void fraction `ε` when recovering intrinsic gas states.
const EPS_FLOOR: f64 = 1e-12;

/// Floor applied to volume-averaged gas density `ε ρ` before dividing to get velocity.
const RHO_FLOOR: f64 = 1e-30;

/// Floor applied to intrinsic gas temperature `T` [K] before transport evaluation.
const TEMP_FLOOR: f64 = 1e-6;

/// Configuration resource for [`axisym_porous_viscous_system`] and
/// [`AxisymPorousPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct AxisymPorousViscousConfig {
    /// Face porosity scaling applied to viscous stress and Fourier heat conduction.
    pub scaling: ViscousPorosityScaling,
    /// Whether [`AxisymPorousPlugin`] also installs [`axisym_inviscid_source_system`].
    pub include_inviscid_source: bool,
}

impl Default for AxisymPorousViscousConfig {
    fn default() -> Self {
        Self {
            scaling: ViscousPorosityScaling::InterfaceAware,
            include_inviscid_source: true,
        }
    }
}

impl AxisymPorousViscousConfig {
    /// Create a configuration with an explicit [`ViscousPorosityScaling`] and
    /// the axisymmetric inviscid geometric source enabled.
    pub fn new(scaling: ViscousPorosityScaling) -> Self {
        Self {
            scaling,
            include_inviscid_source: true,
        }
    }

    /// Construct with [`ViscousPorosityScaling::InterfaceAware`].
    pub fn interface_aware() -> Self {
        Self::new(ViscousPorosityScaling::InterfaceAware)
    }

    /// Construct with [`ViscousPorosityScaling::FaceEps`].
    pub fn face_eps() -> Self {
        Self::new(ViscousPorosityScaling::FaceEps)
    }

    /// Enable or disable installation of [`axisym_inviscid_source_system`] in
    /// [`AxisymPorousPlugin`].
    pub fn with_inviscid_source(mut self, enabled: bool) -> Self {
        self.include_inviscid_source = enabled;
        self
    }
}

/// Reusable Structure-of-Arrays (SoA) scratch workspace for
/// [`axisym_porous_viscous_system`] and [`assemble_axisym_porous_viscous`].
///
/// Once resized to `mesh.n_cells_total()` and `mesh.total_dims()[0..2]` on the
/// first call, all subsequent Runge–Kutta stages reuse existing capacity with
/// zero heap allocations and no atomic operations.
#[derive(Clone, Debug, Default)]
pub struct AxisymPorousSoaBuffers {
    /// Intrinsic axial velocity `u_x` [m/s] per cell (owned + ghost).
    pub ux: Vec<f64>,
    /// Intrinsic radial velocity `u_r` [m/s] per cell (owned + ghost).
    pub ur: Vec<f64>,
    /// Intrinsic gas temperature `T` \[K\] per cell (owned + ghost).
    pub temp: Vec<f64>,
    /// Dynamic viscosity `μ(T)` [Pa·s] per cell (owned + ghost).
    pub mu: Vec<f64>,
    /// Thermal conductivity `k(T)` [W/(m·K)] per cell (owned + ghost).
    pub kappa: Vec<f64>,
    /// Clamped void fraction `ε` per cell (owned + ghost).
    pub eps: Vec<f64>,
    /// Cell-centre radial coordinate `r` \[m\] per cell (owned + ghost).
    pub r_c: Vec<f64>,
    /// Centred axial derivative `∂u_x/∂x` [1/s] (owned + 1st ghost ring when `ng >= 2`).
    pub dux_dx: Vec<f64>,
    /// Centred radial derivative `∂u_x/∂r` [1/s] (owned + 1st ghost ring when `ng >= 2`).
    pub dux_dr: Vec<f64>,
    /// Centred axial derivative `∂u_r/∂x` [1/s] (owned + 1st ghost ring when `ng >= 2`).
    pub dur_dx: Vec<f64>,
    /// Centred radial derivative `∂u_r/∂r` [1/s] (owned + 1st ghost ring when `ng >= 2`).
    pub dur_dr: Vec<f64>,
    /// Validity flag (`1` = centred gradient populated, `0` = unavailable).
    pub has_grad: Vec<u8>,
    /// Cached cell-centre axial coordinates `x` for `0..nx_tot`.
    pub coord_x: Vec<f64>,
    /// Cached cell-centre radial coordinates `r` for `0..ny_tot`.
    pub coord_y: Vec<f64>,
}

impl AxisymPorousSoaBuffers {
    /// Pre-allocate all SoA columns for a mesh with `n_tot` total cells and
    /// `(nx_tot, ny_tot)` total cells along `(x, r)` including ghosts.
    pub fn with_capacity(n_tot: usize, nx_tot: usize, ny_tot: usize) -> Self {
        let mut bufs = Self::default();
        bufs.ensure_size(n_tot, nx_tot, ny_tot);
        bufs
    }

    /// Resize all SoA columns without reallocating if capacity is already
    /// sufficient.
    pub fn ensure_size(&mut self, n_tot: usize, nx_tot: usize, ny_tot: usize) {
        if self.ux.len() != n_tot {
            self.ux.resize(n_tot, 0.0);
            self.ur.resize(n_tot, 0.0);
            self.temp.resize(n_tot, 300.0);
            self.mu.resize(n_tot, 0.0);
            self.kappa.resize(n_tot, 0.0);
            self.eps.resize(n_tot, 1.0);
            self.r_c.resize(n_tot, 0.0);
            self.dux_dx.resize(n_tot, 0.0);
            self.dux_dr.resize(n_tot, 0.0);
            self.dur_dx.resize(n_tot, 0.0);
            self.dur_dr.resize(n_tot, 0.0);
            self.has_grad.resize(n_tot, 0);
        }
        if self.coord_x.len() != nx_tot {
            self.coord_x.resize(nx_tot, 0.0);
        }
        if self.coord_y.len() != ny_tot {
            self.coord_y.resize(ny_tot, 0.0);
        }
    }

    /// Number of cells currently sized in the SoA buffers.
    pub fn len(&self) -> usize {
        self.ux.len()
    }

    /// Returns `true` if no cells have been sized yet.
    pub fn is_empty(&self) -> bool {
        self.ux.is_empty()
    }

    /// Populate `coord_x` and `coord_y` in place for all owned and ghost
    /// indices along axes 0 (`x`) and 1 (`r`) with zero heap allocations.
    pub fn populate_axis_coords<M: StructuredMesh>(&mut self, mesh: &M) {
        let [ni, nj, _] = mesh.dims();
        let ng = mesh.n_ghost();
        let nx_tot = ni + 2 * ng;
        let ny_tot = nj + 2 * ng;
        if self.coord_x.len() != nx_tot {
            self.coord_x.resize(nx_tot, 0.0);
        }
        if self.coord_y.len() != ny_tot {
            self.coord_y.resize(ny_tot, 0.0);
        }

        for i in 0..ni {
            self.coord_x[i + ng] = mesh.cell_centroid(mesh.idx(i, 0, 0))[0];
        }
        let dx_lo = mesh.spacing(0, 0);
        let dx_hi = mesh.spacing(0, ni - 1);
        for g in 1..=ng {
            self.coord_x[ng - g] = self.coord_x[ng] - (g as f64) * dx_lo;
            self.coord_x[ng + ni - 1 + g] = self.coord_x[ng + ni - 1] + (g as f64) * dx_hi;
        }

        for j in 0..nj {
            self.coord_y[j + ng] = mesh.cell_centroid(mesh.idx(0, j, 0))[1];
        }
        let dy_lo = mesh.spacing(1, 0);
        let dy_hi = mesh.spacing(1, nj - 1);
        for g in 1..=ng {
            self.coord_y[ng - g] = self.coord_y[ng] - (g as f64) * dy_lo;
            self.coord_y[ng + nj - 1 + g] = self.coord_y[ng + nj - 1] + (g as f64) * dy_hi;
        }
    }
}

/// Plugin registering [`AxisymPorousViscousConfig`], [`AxisymPorousSoaBuffers`],
/// [`axisym_inviscid_source_system`] (when enabled), and
/// [`axisym_porous_viscous_system`] in `MeshScheduleSet::Flux`, plus an optional
/// [`volume_averaged_cfl_system`] in `MeshScheduleSet::Setup`.
///
/// Add this plugin **after** [`cfd_solver::SolverPlugin`] with
/// `SolverConfig { viscous: false, .. }` so that the 3-D Cartesian viscous
/// operator is disabled while the axisymmetric porous operators supply the
/// cylindrical inviscid source and viscous/conductive fluxes.
pub struct AxisymPorousPlugin<M: StructuredMesh = UniformMesh> {
    /// Configuration for the axisymmetric viscous scaling and inviscid source.
    pub config: AxisymPorousViscousConfig,
    /// Optional diffusive CFL configuration; when `Some`, registers
    /// [`VolumeAveragedViscousConfig`] and [`volume_averaged_cfl_system`].
    pub cfl_config: Option<VolumeAveragedViscousConfig>,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh> Default for AxisymPorousPlugin<M> {
    fn default() -> Self {
        Self::new(AxisymPorousViscousConfig::default())
    }
}

impl<M: StructuredMesh> AxisymPorousPlugin<M> {
    /// Construct the plugin with an explicit [`AxisymPorousViscousConfig`].
    pub fn new(config: AxisymPorousViscousConfig) -> Self {
        Self {
            config,
            cfl_config: None,
            _marker: PhantomData,
        }
    }

    /// Construct with [`ViscousPorosityScaling::InterfaceAware`] and the
    /// axisymmetric inviscid geometric source enabled.
    pub fn interface_aware() -> Self {
        Self::new(AxisymPorousViscousConfig::interface_aware())
    }

    /// Construct with [`ViscousPorosityScaling::FaceEps`] and the axisymmetric
    /// inviscid geometric source enabled.
    pub fn face_eps() -> Self {
        Self::new(AxisymPorousViscousConfig::face_eps())
    }

    /// Enable or disable registration of [`axisym_inviscid_source_system`].
    pub fn with_inviscid_source(mut self, enabled: bool) -> Self {
        self.config.include_inviscid_source = enabled;
        self
    }

    /// Also register [`VolumeAveragedViscousConfig`] and
    /// [`volume_averaged_cfl_system`] in `MeshScheduleSet::Setup`.
    pub fn with_cfl_config(mut self, cfl_config: VolumeAveragedViscousConfig) -> Self {
        self.cfl_config = Some(cfl_config);
        self
    }
}

impl<M: StructuredMesh> Plugin for AxisymPorousPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        if app.get_resource_ref::<AxisymPorousSoaBuffers>().is_none() {
            app.add_resource(AxisymPorousSoaBuffers::default());
        }
        if self.config.include_inviscid_source {
            app.add_update_system(axisym_inviscid_source_system::<M>, MeshScheduleSet::Flux);
        }
        app.add_update_system(axisym_porous_viscous_system::<M>, MeshScheduleSet::Flux);
        if let Some(vcfg) = &self.cfl_config {
            app.add_resource(vcfg.clone());
            app.add_update_system(volume_averaged_cfl_system::<M>, MeshScheduleSet::Setup);
        }
    }
}

/// Pure-reference core of [`axisym_inviscid_source_system`]: accumulates the
/// exact 2-D axisymmetric inviscid geometric source
/// `S_axisym = -(1/r) * (ε ρ u_r, ε ρ u_x u_r, ε ρ u_r², 0, ε (ρ E + p) u_r)`
/// into `state.rhs` on every non-solid owned cell with `r > 0`.
///
/// Allocation-free and atomic-free (each cell writes only to `state.rhs[c]`).
/// Vanishes identically when `u_r == 0`.
pub fn assemble_axisym_inviscid_source<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
) {
    let [ni, nj, nk] = mesh.dims();
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, k);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let r = mesh.cell_centroid(c)[1];
                if r <= 0.0 {
                    continue;
                }
                let u = state.u[c];
                if u.rho <= RHO_FLOOR {
                    continue;
                }
                let eps = por.map_or(1.0, |p| p.eps[c].max(EPS_FLOOR));
                let u_intr = u * (1.0 / eps);
                let p = eos.pressure(&u_intr);
                let inv_r = 1.0 / r;
                let vr = u.rho_v / u.rho;
                state.rhs[c].rho -= u.rho_v * inv_r;
                state.rhs[c].rho_u -= u.rho_u * vr * inv_r;
                state.rhs[c].rho_v -= u.rho_v * vr * inv_r;
                state.rhs[c].rho_e -= (u.rho_e + eps * p) * vr * inv_r;
            }
        }
    }
}

/// `MeshScheduleSet::Flux` system: adds the exact 2-D axisymmetric inviscid
/// geometric source term for volume-averaged (or pure-fluid) flow in
/// `(x = axial, y = r >= 0)`:
/// `S_axisym = -(1/r) * (ε ρ u_r, ε ρ u_x u_r, ε ρ u_r², 0, ε (ρ E + p) u_r)`.
///
/// Vanishes identically for uniform axial free streams (`u_r = 0`). Respects
/// optional [`PorosityField`] (defaulting to `ε = 1`) and optional
/// [`SolidMask`] (skipping solid cells).
pub fn axisym_inviscid_source_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    assemble_axisym_inviscid_source(
        &*mesh,
        &mut state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
    );
}

/// Pure-reference core of [`axisym_porous_viscous_system`]: accumulates the
/// 2-D axisymmetric `(x = axial, y = r >= 0)` volume-averaged Navier–Stokes
/// viscous stress divergence, shear work, Fourier heat conduction, and
/// cylindrical hoop-stress source into `state.rhs`.
///
/// Uses:
/// - Allocation-free SoA scratch columns in `bufs` (resized once, reused
///   without heap allocation on every subsequent call).
/// - 1st-ghost-ring centred velocity gradients when `mesh.n_ghost() >= 2`,
///   making tangential velocity derivatives machine-exact across MPI subdomain
///   cuts.
/// - Exact cylindrical finite-volume radial weighting
///   `(r_+ F_{r,+} - r_- F_{r,-}) / (r_m Δr)` (vanishing identically at
///   `r_- = 0`) and hoop stress `-f_ε(ε, ε) τ_θθ / r_m`.
/// - Zero `f64` atomics (each owned cell writes exclusively to `state.rhs[c]`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_axisym_porous_viscous<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    gas: &IdealGas,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
    bufs: &mut AxisymPorousSoaBuffers,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let n_tot = mesh.n_cells_total();
    let nx_tot = ni + 2 * ng;
    let ny_tot = nj + 2 * ng;

    bufs.ensure_size(n_tot, nx_tot, ny_tot);
    bufs.populate_axis_coords(mesh);

    let pad = ng.min(2);
    let gpad = if ng >= 2 { 1 } else { 0 };

    for k in 0..nk {
        let kr = k + ng;

        // Clear gradient validity flags on the active 2-D slab (no allocation).
        for jr in (ng - pad)..(ng + nj + pad) {
            for ir in (ng - pad)..(ng + ni + pad) {
                let c = mesh.idx_raw(ir, jr, kr);
                bufs.has_grad[c] = 0;
            }
        }

        // 1. Populate intrinsic primitives and transport properties on all
        //    owned cells + up to 2 ghost rings in flat SoA columns.
        for jr in (ng - pad)..(ng + nj + pad) {
            let r_c = bufs.coord_y[jr];
            for ir in (ng - pad)..(ng + ni + pad) {
                let c = mesh.idx_raw(ir, jr, kr);
                let e = por.map_or(1.0, |p| p.eps[c].max(EPS_FLOOR));
                let u_intr = state.u[c] * (1.0 / e);
                let prm = gas.cons_to_prim(&u_intr);
                let t = prm.t.max(TEMP_FLOOR);
                let mu = visc.mu(t);
                let kappa = thermal_conductivity_pr(mu, gas.gamma, gas.r_gas, pr);
                bufs.ux[c] = prm.u;
                bufs.ur[c] = prm.v;
                bufs.temp[c] = t;
                bufs.mu[c] = mu;
                bufs.kappa[c] = kappa;
                bufs.eps[c] = e;
                bufs.r_c[c] = r_c;
            }
        }

        // 2. Centred velocity gradients on owned cells AND 1st ghost ring
        //    (when ng >= 2), so tangential velocity derivatives are machine-exact
        //    across MPI subdomain cuts.
        for jr in (ng - gpad)..(ng + nj + gpad) {
            let inv_span_r = 1.0 / (bufs.coord_y[jr + 1] - bufs.coord_y[jr - 1]);
            for ir in (ng - gpad)..(ng + ni + gpad) {
                let inv_span_x = 1.0 / (bufs.coord_x[ir + 1] - bufs.coord_x[ir - 1]);
                let c = mesh.idx_raw(ir, jr, kr);
                let cmx = mesh.idx_raw(ir - 1, jr, kr);
                let cpx = mesh.idx_raw(ir + 1, jr, kr);
                let cmy = mesh.idx_raw(ir, jr - 1, kr);
                let cpy = mesh.idx_raw(ir, jr + 1, kr);
                bufs.dux_dx[c] = (bufs.ux[cpx] - bufs.ux[cmx]) * inv_span_x;
                bufs.dur_dx[c] = (bufs.ur[cpx] - bufs.ur[cmx]) * inv_span_x;
                bufs.dux_dr[c] = (bufs.ux[cpy] - bufs.ux[cmy]) * inv_span_r;
                bufs.dur_dr[c] = (bufs.ur[cpy] - bufs.ur[cmy]) * inv_span_r;
                bufs.has_grad[c] = 1;
            }
        }

        let ux = &bufs.ux;
        let ur = &bufs.ur;
        let temp = &bufs.temp;
        let mu_v = &bufs.mu;
        let k_v = &bufs.kappa;
        let eps_v = &bufs.eps;
        let r_v = &bufs.r_c;
        let dux_dx = &bufs.dux_dx;
        let dux_dr = &bufs.dux_dr;
        let dur_dx = &bufs.dur_dx;
        let dur_dr = &bufs.dur_dr;
        let has_grad = &bufs.has_grad;
        let coord_x = &bufs.coord_x;
        let coord_y = &bufs.coord_y;

        let avg_tan = |c0: usize, c1: usize, g: &[f64]| -> f64 {
            match (has_grad[c0] != 0, has_grad[c1] != 0) {
                (true, true) => 0.5 * (g[c0] + g[c1]),
                (true, false) => g[c0],
                (false, true) => g[c1],
                (false, false) => 0.0,
            }
        };

        // Axial face flux: F_x = f_eps * (0, tau_xx, tau_xr, 0, tau_xx*ux + tau_xr*ur - q_x)
        let axial_flux = |cl: usize, cr: usize, dx_f: f64| -> ConsVar {
            let f_eps = face_viscous_factor(eps_v[cl], eps_v[cr], scaling);
            let mu = 0.5 * (mu_v[cl] + mu_v[cr]);
            let k_th = 0.5 * (k_v[cl] + k_v[cr]);
            let ux_f = 0.5 * (ux[cl] + ux[cr]);
            let ur_f = 0.5 * (ur[cl] + ur[cr]);
            let r_f = 0.5 * (r_v[cl] + r_v[cr]);
            let inv_dx_f = 1.0 / dx_f;

            let dux_dx_f = (ux[cr] - ux[cl]) * inv_dx_f;
            let dur_dx_f = (ur[cr] - ur[cl]) * inv_dx_f;
            let dt_dx_f = (temp[cr] - temp[cl]) * inv_dx_f;
            let dux_dr_f = avg_tan(cl, cr, dux_dr);
            let dur_dr_f = avg_tan(cl, cr, dur_dr);
            let ur_over_r = if r_f > 1e-12 { ur_f / r_f } else { dur_dr_f };
            let div_u = dux_dx_f + dur_dr_f + ur_over_r;

            let tau_xx = 2.0 * mu * dux_dx_f - (2.0 / 3.0) * mu * div_u;
            let tau_xr = mu * (dux_dr_f + dur_dx_f);
            let q_x = -k_th * dt_dx_f;
            let g_x = tau_xx * ux_f + tau_xr * ur_f - q_x;

            ConsVar {
                rho: 0.0,
                rho_u: f_eps * tau_xx,
                rho_v: f_eps * tau_xr,
                rho_w: 0.0,
                rho_e: f_eps * g_x,
            }
        };

        // Radial face flux: F_r = f_eps * (0, tau_rx, tau_rr, 0, tau_rx*ux + tau_rr*ur - q_r)
        let radial_flux = |cb: usize, ct: usize, r_face: f64, dy_f: f64| -> ConsVar {
            if r_face <= 1e-15 {
                return ConsVar::ZERO;
            }
            let f_eps = face_viscous_factor(eps_v[cb], eps_v[ct], scaling);
            let mu = 0.5 * (mu_v[cb] + mu_v[ct]);
            let k_th = 0.5 * (k_v[cb] + k_v[ct]);
            let ux_f = 0.5 * (ux[cb] + ux[ct]);
            let ur_f = 0.5 * (ur[cb] + ur[ct]);
            let inv_dy_f = 1.0 / dy_f;

            let dux_dr_f = (ux[ct] - ux[cb]) * inv_dy_f;
            let dur_dr_f = (ur[ct] - ur[cb]) * inv_dy_f;
            let dt_dr_f = (temp[ct] - temp[cb]) * inv_dy_f;
            let dux_dx_f = avg_tan(cb, ct, dux_dx);
            let dur_dx_f = avg_tan(cb, ct, dur_dx);
            let ur_over_r = ur_f / r_face;
            let div_u = dux_dx_f + dur_dr_f + ur_over_r;

            let tau_rr = 2.0 * mu * dur_dr_f - (2.0 / 3.0) * mu * div_u;
            let tau_rx = mu * (dux_dr_f + dur_dx_f);
            let q_r = -k_th * dt_dr_f;
            let g_r = tau_rx * ux_f + tau_rr * ur_f - q_r;

            ConsVar {
                rho: 0.0,
                rho_u: f_eps * tau_rx,
                rho_v: f_eps * tau_rr,
                rho_w: 0.0,
                rho_e: f_eps * g_r,
            }
        };

        // 3. Assemble RHS on owned cells (cell-centric, zero atomics).
        for j in 0..nj {
            let jr = j + ng;
            let dy_j = mesh.spacing(1, j);
            let r_m = coord_y[jr];
            let r_lo = (r_m - 0.5 * dy_j).max(0.0);
            let r_hi = r_m + 0.5 * dy_j;
            let dy_lo = coord_y[jr] - coord_y[jr - 1];
            let dy_hi = coord_y[jr + 1] - coord_y[jr];
            let inv_rdy = 1.0 / (r_m * dy_j);

            for i in 0..ni {
                let ir = i + ng;
                let dx_i = mesh.spacing(0, i);
                let dx_lo = coord_x[ir] - coord_x[ir - 1];
                let dx_hi = coord_x[ir + 1] - coord_x[ir];
                let inv_dx = 1.0 / dx_i;

                let c = mesh.idx_raw(ir, jr, kr);
                let cmx = mesh.idx_raw(ir - 1, jr, kr);
                let cpx = mesh.idx_raw(ir + 1, jr, kr);
                let cmy = mesh.idx_raw(ir, jr - 1, kr);
                let cpy = mesh.idx_raw(ir, jr + 1, kr);

                let fx_lo = axial_flux(cmx, c, dx_lo);
                let fx_hi = axial_flux(c, cpx, dx_hi);
                let fr_lo = radial_flux(cmy, c, r_lo, dy_lo);
                let fr_hi = radial_flux(c, cpy, r_hi, dy_hi);

                state.rhs[c].rho_u += (fx_hi.rho_u - fx_lo.rho_u) * inv_dx
                    + (r_hi * fr_hi.rho_u - r_lo * fr_lo.rho_u) * inv_rdy;
                state.rhs[c].rho_v += (fx_hi.rho_v - fx_lo.rho_v) * inv_dx
                    + (r_hi * fr_hi.rho_v - r_lo * fr_lo.rho_v) * inv_rdy;
                state.rhs[c].rho_e += (fx_hi.rho_e - fx_lo.rho_e) * inv_dx
                    + (r_hi * fr_hi.rho_e - r_lo * fr_lo.rho_e) * inv_rdy;

                // Cylindrical hoop-stress source: -f_eps(eps, eps) * tau_tt / r_m
                if r_m > 1e-15 {
                    let ur_over_r = ur[c] / r_m;
                    let div_u = dux_dx[c] + dur_dr[c] + ur_over_r;
                    let tau_tt = 2.0 * mu_v[c] * ur_over_r - (2.0 / 3.0) * mu_v[c] * div_u;
                    let f_eps_cell = face_viscous_factor(eps_v[c], eps_v[c], scaling);
                    state.rhs[c].rho_v -= f_eps_cell * tau_tt / r_m;
                }
            }
        }
    }
}

/// `MeshScheduleSet::Flux` system: accumulates the 2-D axisymmetric
/// `(x = axial, y = r >= 0)` volume-averaged Navier–Stokes viscous stress,
/// shear work, Fourier heat conduction, and hoop-stress source into
/// `CfdState.rhs`.
///
/// Reads [`CfdState`] and optional [`PorosityField`] (defaulting to `ε = 1`)
/// from [`FieldRegistry`], gas and transport properties from [`IdealGas`],
/// [`Viscosity`], and optional [`Prandtl`] (defaulting to [`Prandtl::AIR`]),
/// scaling mode from [`AxisymPorousViscousConfig`], and reuses
/// [`AxisymPorousSoaBuffers`] with zero per-step heap allocations.
pub fn axisym_porous_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    cfg: Res<AxisymPorousViscousConfig>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    assemble_axisym_porous_viscous(
        &*mesh,
        &mut state,
        por.as_deref(),
        &gas,
        &visc,
        pr,
        cfg.scaling,
        &mut bufs,
    );
}
