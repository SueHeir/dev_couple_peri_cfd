//! 2-D axisymmetric `(x = axial, r = y >= 0)` compressible inviscid geometric
//! source and volume-averaged / pure-fluid Navier–Stokes viscous/conductive
//! operator for porous-overlap and immersed-boundary CFD on structured meshes.
//!
//! Supports any [`cfd_eos::Eos`] registered via [`cfd_eos::EosResource`]
//! (calorically perfect [`cfd_eos::IdealGas`], NASA-9 [`cfd_eos::ThermallyPerfectGas`],
//! equilibrium air, or custom equations of state) paired with variable
//! [`Viscosity`] (including [`Viscosity::Sutherland`]) and [`Prandtl`]
//! conductivity `k(T) = μ(T) c_p(T) / Pr`.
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
//! 2. **Cylindrical viscous & conductive operator**
//!    ([`axisym_porous_viscous_system`] and [`axisym_tp_viscous_system`]):
//!    ```text
//!    RHS_visc = ∂(f_ε F_x)/∂x + (1/r) ∂(r f_ε F_r)/∂r - (0, 0, f_ε(ε, ε) τ_θθ / r, 0, 0)
//!    ```
//!    where `f_ε(ε_lo, ε_hi)` is evaluated via [`face_viscous_factor`] (supporting
//!    [`ViscousPorosityScaling::InterfaceAware`], `FaceEps`, and `Intrinsic`, or
//!    `f_ε = 1` when `scaling = None` for sharp-wall pure-fluid solves respecting
//!    [`SolidMask`]), radial face fluxes use exact cylindrical finite-volume
//!    weighting `(r_+ F_{r,+} - r_- F_{r,-}) / (r_m Δr)` (vanishing identically
//!    at `r_- = 0`), and `τ_θθ = 2 μ (u_r / r) - (2/3) μ (∇·u)` is the
//!    cylindrical hoop stress.
//!
//! 3. **Thermally-perfect diffusive CFL limiter**
//!    ([`axisym_tp_viscous_cfl_system`]): enforces the explicit viscous/thermal
//!    diffusive stability limit using local `μ(T)`, `γ(T)`, `Pr`, and local cell
//!    spacing `min(Δx_i, Δr_j)` with MPI global-minimum reduction when
//!    `feature = "mpi-routing"` is enabled.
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

use cfd_eos::{thermal_conductivity_cp, Eos, EosResource, Prandtl, Viscosity};
use cfd_solver::{RkStage, SolverConfig, SolverState};
use cfd_state::{CfdState, ConsVar, SolidMask};
use field_core::{FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

use crate::deposit::PorosityField;
use crate::drag::PermeabilityLaw;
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

/// Floor applied to intrinsic gas density `ρ` in diffusive CFL evaluation.
const RHO_FLOOR_CFL: f64 = 1e-12;

/// Configuration resource for the 2-D axisymmetric thermally-perfect
/// viscous/conductive operator ([`axisym_tp_viscous_system`]) and its
/// diffusive CFL limiter ([`axisym_tp_viscous_cfl_system`]).
///
/// Supports both volume-fraction porous flow (`scaling = Some(...)`) and
/// pure-fluid / sharp-wall immersed-boundary flow (`scaling = None`,
/// respecting [`SolidMask`]).
#[derive(Clone, Debug)]
pub struct AxisymViscousConfig {
    /// Porous viscous scaling (`Some(...)` for volume-fraction porous solver,
    /// `None` for pure-fluid / sharp-wall immersed-boundary solves).
    pub scaling: Option<ViscousPorosityScaling>,
    /// Diffusive CFL safety factor used by [`axisym_tp_viscous_cfl_system`].
    pub cfl: f64,
    /// Porous permeability law stored alongside the viscous configuration for
    /// coupled porous-flow drivers.
    pub perm_law: PermeabilityLaw,
}

impl Default for AxisymViscousConfig {
    fn default() -> Self {
        Self {
            scaling: Some(ViscousPorosityScaling::InterfaceAware),
            cfl: 0.4,
            perm_law: PermeabilityLaw::Zero,
        }
    }
}

impl AxisymViscousConfig {
    /// Construct a volume-fraction porous configuration with an explicit
    /// [`ViscousPorosityScaling`] and diffusive CFL factor.
    pub fn porous(scaling: ViscousPorosityScaling, cfl: f64) -> Self {
        Self {
            scaling: Some(scaling),
            cfl,
            perm_law: PermeabilityLaw::Zero,
        }
    }

    /// Construct a pure-fluid / sharp-wall configuration (`scaling = None`,
    /// respecting [`SolidMask`]) with the given diffusive CFL factor.
    pub fn pure_fluid(cfl: f64) -> Self {
        Self {
            scaling: None,
            cfl,
            perm_law: PermeabilityLaw::Zero,
        }
    }

    /// Attach a [`PermeabilityLaw`] to this configuration.
    pub fn with_perm_law(mut self, perm_law: PermeabilityLaw) -> Self {
        self.perm_law = perm_law;
        self
    }
}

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

/// Plugin registering [`AxisymPorousSoaBuffers`],
/// [`axisym_inviscid_source_system`] (when enabled), and either:
///
/// - **Porous / general-EOS mode** (default): [`AxisymPorousViscousConfig`]
///   and [`axisym_porous_viscous_system`] in `MeshScheduleSet::Flux` (using
///   [`EosResource`]), plus optional [`volume_averaged_cfl_system`] when
///   [`Self::with_cfl_config`] is set; or
/// - **Thermally-perfect viscous + diffusive CFL mode**
///   ([`Self::thermally_perfect`] or [`Self::with_tp_viscous`]):
///   [`AxisymViscousConfig`], [`axisym_tp_viscous_system`] in
///   `MeshScheduleSet::Flux`, and [`axisym_tp_viscous_cfl_system`] in
///   `MeshScheduleSet::Setup`.
///
/// Add this plugin **after** [`cfd_solver::SolverPlugin`] with
/// `SolverConfig { viscous: false, .. }` so that the 3-D Cartesian viscous
/// operator is disabled while the axisymmetric operators supply the cylindrical
/// inviscid source and viscous/conductive fluxes.
pub struct AxisymPorousPlugin<M: StructuredMesh = UniformMesh> {
    /// Configuration for the axisymmetric viscous scaling and inviscid source.
    pub config: AxisymPorousViscousConfig,
    /// Optional diffusive CFL configuration; when `Some` (and `tp_viscous` is
    /// `None`), registers [`VolumeAveragedViscousConfig`] and
    /// [`volume_averaged_cfl_system`].
    pub cfl_config: Option<VolumeAveragedViscousConfig>,
    /// Optional thermally-perfect viscous & diffusive CFL configuration. When
    /// `Some`, registers [`AxisymViscousConfig`], [`axisym_tp_viscous_system`],
    /// and [`axisym_tp_viscous_cfl_system`] instead of
    /// [`axisym_porous_viscous_system`].
    pub tp_viscous: Option<AxisymViscousConfig>,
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
            tp_viscous: None,
            _marker: PhantomData,
        }
    }

    /// Construct the plugin in thermally-perfect mode with an explicit
    /// [`AxisymViscousConfig`], registering [`axisym_inviscid_source_system`],
    /// [`axisym_tp_viscous_system`], and [`axisym_tp_viscous_cfl_system`].
    pub fn thermally_perfect(tp_config: AxisymViscousConfig) -> Self {
        let scaling = tp_config
            .scaling
            .unwrap_or(ViscousPorosityScaling::Intrinsic);
        Self {
            config: AxisymPorousViscousConfig::new(scaling),
            cfl_config: None,
            tp_viscous: Some(tp_config),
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

    /// Switch the plugin to thermally-perfect viscous + diffusive CFL mode
    /// using [`AxisymViscousConfig`], [`axisym_tp_viscous_system`], and
    /// [`axisym_tp_viscous_cfl_system`].
    pub fn with_tp_viscous(mut self, tp_config: AxisymViscousConfig) -> Self {
        self.tp_viscous = Some(tp_config);
        self
    }
}

impl<M: StructuredMesh> Plugin for AxisymPorousPlugin<M> {
    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<AxisymPorousSoaBuffers>().is_none() {
            app.add_resource(AxisymPorousSoaBuffers::default());
        }
        if self.config.include_inviscid_source {
            app.add_update_system(axisym_inviscid_source_system::<M>, MeshScheduleSet::Flux);
        }
        if let Some(tp_cfg) = &self.tp_viscous {
            app.add_resource(tp_cfg.clone());
            app.add_update_system(axisym_tp_viscous_system::<M>, MeshScheduleSet::Flux);
            app.add_update_system(axisym_tp_viscous_cfl_system::<M>, MeshScheduleSet::Setup);
        } else {
            app.add_resource(self.config);
            app.add_update_system(axisym_porous_viscous_system::<M>, MeshScheduleSet::Flux);
            if let Some(vcfg) = &self.cfl_config {
                app.add_resource(vcfg.clone());
                app.add_update_system(volume_averaged_cfl_system::<M>, MeshScheduleSet::Setup);
            }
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

/// Pure-reference core of [`axisym_tp_viscous_system`] and
/// [`axisym_porous_viscous_system`]: accumulates the 2-D axisymmetric
/// `(x = axial, y = r >= 0)` Navier–Stokes viscous stress divergence, shear
/// work, Fourier heat conduction (`k(T) = μ(T) c_p(T) / Pr`), and cylindrical
/// hoop-stress source into `state.rhs` for any [`Eos`].
///
/// Supports both:
/// - **Volume-fraction porous flow** (`scaling = Some(sc)`): face fluxes and
///   hoop stress are weighted by [`face_viscous_factor`]`(ε_lo, ε_hi, sc)`.
/// - **Pure-fluid / sharp-wall immersed-boundary flow** (`scaling = None`):
///   unit face weight (`f_ε = 1`), skipping owned cells flagged by `mask`.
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
pub fn assemble_axisym_tp_viscous<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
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

    let face_scale = |el: f64, er: f64| -> f64 {
        match scaling {
            Some(sc) => face_viscous_factor(el, er, sc),
            None => 1.0,
        }
    };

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
                if u_intr.rho <= RHO_FLOOR {
                    let mu = visc.mu(TEMP_FLOOR);
                    let kappa = thermal_conductivity_cp(mu, eos.cp(TEMP_FLOOR), pr);
                    bufs.ux[c] = 0.0;
                    bufs.ur[c] = 0.0;
                    bufs.temp[c] = TEMP_FLOOR;
                    bufs.mu[c] = mu;
                    bufs.kappa[c] = kappa;
                    bufs.eps[c] = e;
                    bufs.r_c[c] = r_c;
                } else {
                    let prm = eos.cons_to_prim(&u_intr);
                    let t = prm.t.max(TEMP_FLOOR);
                    let mu = visc.mu(t);
                    let kappa = thermal_conductivity_cp(mu, eos.cp_state(&u_intr), pr);
                    bufs.ux[c] = prm.u;
                    bufs.ur[c] = prm.v;
                    bufs.temp[c] = t;
                    bufs.mu[c] = mu;
                    bufs.kappa[c] = kappa;
                    bufs.eps[c] = e;
                    bufs.r_c[c] = r_c;
                }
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
            let f_eps = face_scale(eps_v[cl], eps_v[cr]);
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
            let f_eps = face_scale(eps_v[cb], eps_v[ct]);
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
                let c = mesh.idx_raw(ir, jr, kr);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let dx_i = mesh.spacing(0, i);
                let dx_lo = coord_x[ir] - coord_x[ir - 1];
                let dx_hi = coord_x[ir + 1] - coord_x[ir];
                let inv_dx = 1.0 / dx_i;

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
                    let f_eps_cell = face_scale(eps_v[c], eps_v[c]);
                    state.rhs[c].rho_v -= f_eps_cell * tau_tt / r_m;
                }
            }
        }
    }
}

/// Convenience wrapper around [`assemble_axisym_tp_viscous`] for
/// volume-averaged porous viscous/conductive assembly with any [`Eos`].
#[allow(clippy::too_many_arguments)]
pub fn assemble_axisym_porous_viscous<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
    bufs: &mut AxisymPorousSoaBuffers,
) {
    assemble_axisym_tp_viscous(
        mesh,
        state,
        por,
        None,
        eos,
        visc,
        pr,
        Some(scaling),
        bufs,
    );
}

/// `MeshScheduleSet::Flux` system: accumulates the 2-D axisymmetric
/// `(x = axial, y = r >= 0)` volume-averaged Navier–Stokes viscous stress,
/// shear work, Fourier heat conduction, and hoop-stress source into
/// `CfdState.rhs` using [`EosResource`].
///
/// Reads [`CfdState`], optional [`PorosityField`] (defaulting to `ε = 1`), and
/// optional [`SolidMask`] from [`FieldRegistry`], equation of state and
/// transport properties from [`EosResource`], [`Viscosity`], and optional
/// [`Prandtl`] (defaulting to [`Prandtl::AIR`]), scaling mode from
/// [`AxisymPorousViscousConfig`], and reuses [`AxisymPorousSoaBuffers`] with
/// zero per-step heap allocations.
pub fn axisym_porous_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    cfg: Res<AxisymPorousViscousConfig>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    assemble_axisym_tp_viscous(
        &*mesh,
        &mut state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
        &visc,
        pr,
        Some(cfg.scaling),
        &mut bufs,
    );
}

/// `MeshScheduleSet::Flux` system: 2-D axisymmetric `(x = axial, y = r >= 0)`
/// thermally-perfect Navier–Stokes viscous stress and Fourier heat-conduction
/// operator using [`EosResource`] and variable transport
/// `k(T) = μ(T) c_p(T) / Pr`.
///
/// Serves both volume-fraction porous solves (`cfg.scaling = Some(...)`) and
/// pure-fluid / sharp-wall immersed-boundary solves (`cfg.scaling = None`,
/// respecting [`SolidMask`]). Reuses [`AxisymPorousSoaBuffers`] with zero
/// per-stage heap allocations when registered (automatically ensured by
/// [`AxisymPorousPlugin`]).
#[allow(clippy::too_many_arguments)]
pub fn axisym_tp_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    cfg: Res<AxisymViscousConfig>,
    mut bufs: Option<ResMut<AxisymPorousSoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    if let Some(ref mut shared_bufs) = bufs {
        assemble_axisym_tp_viscous(
            &*mesh,
            &mut state,
            por.as_deref(),
            mask.as_deref(),
            eos.0.as_ref(),
            &visc,
            pr,
            cfg.scaling,
            shared_bufs,
        );
    } else {
        let mut local_bufs = AxisymPorousSoaBuffers::default();
        assemble_axisym_tp_viscous(
            &*mesh,
            &mut state,
            por.as_deref(),
            mask.as_deref(),
            eos.0.as_ref(),
            &visc,
            pr,
            cfg.scaling,
            &mut local_bufs,
        );
    }
}

/// Pure-reference core of [`axisym_tp_viscous_cfl_system`]: computes the local
/// explicit viscous/thermal diffusive timestep limit across all non-solid owned
/// cells using local `μ(T)`, `γ(T)`, `Pr`, and local cell spacing
/// `h = min(Δx_i, Δr_j)`.
///
/// Allocation-free and atomic-free. Returns `f64::MAX` if no owned fluid cell
/// has positive effective diffusivity.
#[allow(clippy::too_many_arguments)]
pub fn axisym_tp_viscous_cfl_dt<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    cfg: &AxisymViscousConfig,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let mut dt_diff = f64::MAX;
    for k in 0..nk {
        for j in 0..nj {
            let dy_j = mesh.spacing(1, j);
            for i in 0..ni {
                let c = mesh.idx(i, j, k);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let e = por.map_or(1.0, |p| p.eps[c].max(EPS_FLOOR));
                let u_intr = state.u[c] * (1.0 / e);
                if u_intr.rho <= RHO_FLOOR {
                    continue;
                }
                let prm = eos.cons_to_prim(&u_intr);
                let t = prm.t.max(TEMP_FLOOR);
                let mu = visc.mu(t);
                let gamma = eos.gamma_state(&u_intr);
                let scale_e = match cfg.scaling {
                    Some(ViscousPorosityScaling::InterfaceAware) => (1.0 / e).min(4.0),
                    _ => 1.0,
                };
                let nu_eff =
                    scale_e * (mu / prm.rho.max(RHO_FLOOR_CFL)) * (gamma / pr.0).max(4.0 / 3.0);
                if nu_eff > 1e-30 {
                    let dx_i = mesh.spacing(0, i);
                    let h2 = dx_i.min(dy_j).powi(2);
                    dt_diff = dt_diff.min(cfg.cfl * 0.25 * h2 / nu_eff);
                }
            }
        }
    }
    dt_diff
}

/// `MeshScheduleSet::Setup` system: diffusive CFL timestep limiter paired with
/// [`axisym_tp_viscous_system`].
///
/// Runs on `RkStage::First` whenever `SolverConfig::fixed_dt` is `None`,
/// clamping `SolverState::dt` to the global minimum diffusive timestep across
/// all MPI ranks (when `feature = "mpi-routing"` is enabled and a multi-rank
/// `grass_mpi::CommResource` is registered).
#[allow(clippy::too_many_arguments)]
pub fn axisym_tp_viscous_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Option<Res<SolverConfig>>,
    cfg: Res<AxisymViscousConfig>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut solver: ResMut<SolverState>,
) {
    if solver.rk_stage != RkStage::First {
        return;
    }
    if let Some(scfg) = solver_cfg.as_deref() {
        if scfg.fixed_dt.is_some() {
            return;
        }
    }

    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);

    #[allow(unused_mut)]
    let mut dt_diff = axisym_tp_viscous_cfl_dt(
        &*mesh,
        &state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
        &visc,
        pr,
        &cfg,
    );

    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            dt_diff = comm_res.0.all_reduce_min_f64(dt_diff);
        }
    }

    if dt_diff.is_finite()
        && dt_diff < f64::MAX
        && dt_diff > 0.0
        && (solver.dt <= 0.0 || dt_diff < solver.dt)
    {
        solver.dt = dt_diff;
    }
}
