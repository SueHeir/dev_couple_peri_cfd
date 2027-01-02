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
//! 4. **Opt-in local time-stepping (LTS) / pseudo-time steady-state acceleration**
//!    ([`AxisymLtsConfig`], [`axisym_lts_cfl_system`], [`axisym_lts_pre_update_system`]):
//!    computes a cell-local combined inviscid + face-weighted cylindrical diffusive
//!    stability limit `Δτ_c` on `RkStage::First` in `MeshScheduleSet::PreFlux`
//!    (after halo exchange and boundary fill) and scales `state.rhs[c]` by the
//!    strictly positive multiplier `s_c = clamp(Δτ_c / Δτ_min, 1.0, max_dt_ratio)`
//!    in `MeshScheduleSet::PreUpdate`. Preserves the exact discrete steady-state
//!    fixed point `R(U*) == 0`, uniform free-stream states, and 1/2/4-rank MPI
//!    invariance while eliminating the global `dt ~ h_min^2 / ν_max` bottleneck
//!    on stretched meshes and in low-porosity / impermeable-limit regions.
//!
//! ## MPI invariance & GPU-aware design
//!
//! - **1st-ghost-ring centred gradients (`ng >= 2`) & diagonal corner-ghost BCs**:
//!   centred velocity derivatives `(∂u_x/∂x, ∂u_r/∂x, ∂u_x/∂r, ∂u_r/∂r)` are
//!   computed on all owned cells *and* the first ghost ring using the second
//!   ghost ring as the outer stencil point. [`AxisymPorousPlugin`] automatically
//!   registers [`fill_axisym_corner_ghost_bcs_system`] in
//!   `MeshScheduleSet::PreFlux` (after `Halo` and `Boundary`, before `Flux`) to
//!   populate the four 1st-ring diagonal corner ghosts in `CfdState` (and
//!   optional `PorosityField`). Paired with `HaloTopology::Full26` on
//!   `UniformMeshPlugin` for 2-D `Px × Py` decompositions, tangential velocity
//!   derivatives at faces straddling MPI subdomain cuts — including corners
//!   intersecting physical boundaries — match the serial 1-rank oracle to
//!   machine precision.
//! - **Allocation-free SoA layout**: all per-cell scratch columns live in
//!   [`AxisymPorousSoaBuffers`], which is resized once and reused with zero
//!   heap allocations on every subsequent RK stage.
//! - **No `f64` atomics**: each owned cell writes exclusively to its own
//!   `state.rhs[c]` entry.

use std::marker::PhantomData;

use cfd_boundary::BoundaryRegistry;
use cfd_eos::{thermal_conductivity_cp, Eos, EosResource, Prandtl, Viscosity};
use cfd_solver::{RkStage, SolverConfig, SolverState};
use cfd_state::{CfdState, ConsVar, SolidMask, SolidWallThermal, WallFaceTemperatures};
use field_core::{BoundarySide, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::{Local, Res, ResMut, SystemExt};

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

use crate::deposit::PorosityField;
use crate::drag::PermeabilityLaw;
use crate::quasi_steady::QuasiSteadySoaBuffers;
use crate::viscous_porous::{
    add_volume_averaged_cfl, face_viscous_factor, wall_transport, InterfaceDiffusiveClosure,
    ViscousPorosityScaling, VolumeAveragedViscousConfig,
};

/// Floor applied to cell void fraction `ε` when recovering intrinsic gas states.
const EPS_FLOOR: f64 = 1e-12;

/// Floor applied to volume-averaged gas density `ε ρ` before dividing to get velocity.
const RHO_FLOOR: f64 = 1e-30;

/// Floor applied to intrinsic gas temperature `T` [K] before transport evaluation.
const TEMP_FLOOR: f64 = 1e-6;

/// Floor applied to intrinsic gas density `ρ` in diffusive CFL evaluation.
const RHO_FLOOR_CFL: f64 = 1e-12;

/// Schedule label for [`fill_axisym_corner_ghost_bcs_system`] in
/// `MeshScheduleSet::PreFlux`.
pub const AXISYM_CORNER_GHOST_BCS_LABEL: &str = "peri_cfd::axisym_corner_ghost_bcs";

/// Schedule label for [`axisym_lts_cfl_system`] in `MeshScheduleSet::PreFlux`.
pub const AXISYM_LTS_CFL_LABEL: &str = "peri_cfd::axisym_lts_cfl";

/// Schedule label for [`axisym_lts_clamp_porous_system`] in
/// `MeshScheduleSet::PreUpdate` (registered strictly before
/// [`AXISYM_LTS_PRE_UPDATE_LABEL`]).
pub const AXISYM_LTS_CLAMP_POROUS_LABEL: &str = "peri_cfd::axisym_lts_clamp_porous";

/// Schedule label for [`axisym_lts_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
pub const AXISYM_LTS_PRE_UPDATE_LABEL: &str = "peri_cfd::axisym_lts_pre_update";

/// Conservative half-cell / subcell interface diffusive closure for
/// volume-fraction interfaces in [`crate::axisym`].
///
/// Under [`ViscousPorosityScaling::InterfaceAware`], the parallel-path face
/// factor `f_ε = 2 ε_max - ε_min = 1 + φ_solid` only approaches the sharp-wall
/// half-cell factor `2.0` (`d_eff = 0.5 w_fluid`) as `φ_solid → 1` (`ε_solid → 0`)
/// on uniform sharp grids. For impermeable-limit porous bodies with arbitrary
/// bulk solid volume fraction `φ_bulk ∈ (0, 1]` (e.g. high-porosity media
/// driven to `K → 0` and stiff LTNE), or on stretched grids and smeared
/// deposition stencils, `f_ε = 1 + φ_bulk < 2` leaves an `O(Δx)` full-cell
/// wall-conduction deficit relative to sharp-wall isothermal IBM
/// (`SolidWallThermal::Isothermal`).
///
/// When attached to [`AxisymViscousConfig`], [`AxisymPorousViscousConfig`], or
/// [`AxisymLtsConfig`]:
/// - On faces straddling the solid-fraction isosurface
///   `φ = 1 - ε = phi_threshold`, reconstructs the normalized subcell wall
///   distance `d_eff = d_frac * w_fluid` where
///   `f_geom(φ) = (1 - φ / phi_bulk).clamp(0, 1)` and
///   `d_frac = (f_geom_lo + f_geom_hi - 0.5).clamp(min_subcell_frac, 1.5)`,
///   evaluates wall-normal velocity and temperature gradients using `1 / d_eff`,
///   applies optional 2-D geometric staircase normal projection
///   `|n_axis| / (|n_x| + |n_r|)` (exact `1.0` on axis-aligned walls), uses the
///   solid-side velocity for viscous shear work, and takes tangential velocity
///   gradients one-sided from the fluid cell.
/// - On gas-side faces adjacent to a solid cell (`φ < phi_threshold` on both
///   sides, at least one side bordering `φ >= phi_threshold`), unthrottles
///   kernel tails (`f_ε = 1.0`).
/// - In bulk fluid and bulk porous interiors, reduces to `0.5 * (ε_lo + ε_hi)`.
///
/// Preserves exact cylindrical conservation (`Σ r_m Δx Δr RHS` telescopes to
/// machine precision), uniform free-stream invariance, zero per-stage heap
/// allocations, zero `f64` atomics, and 1/2/4-rank MPI invariance (`ng >= 2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisymInterfaceClosure {
    /// Solid-fraction isosurface threshold `φ_th = 1 - ε_th ∈ (0, 1)`
    /// separating fluid-dominated (`φ < φ_th`) and solid-dominated
    /// (`φ >= φ_th`) cells.
    pub phi_threshold: f64,
    /// Reference bulk solid volume fraction `φ_bulk ∈ (0, 1]` used to normalize
    /// geometric fluid fraction `f_geom(φ) = (1 - φ / φ_bulk).clamp(0, 1)`.
    pub phi_bulk: f64,
    /// Lower clamp on the subcell wall-distance fraction `d_frac = d_eff / w_fluid`
    /// (default `0.25`, bounding wall-normal gradient amplification to `4×`).
    pub min_subcell_frac: f64,
    /// Apply 2-D geometric staircase normal projection `|n_axis| / (|n_x| + |n_r|)`
    /// on straddling faces (default `true`; identically `1.0` on axis-aligned walls).
    pub normal_projection: bool,
}

impl Default for AxisymInterfaceClosure {
    fn default() -> Self {
        Self::IMPERMEABLE_DEFAULT
    }
}

impl AxisymInterfaceClosure {
    /// Recommended default for dense impermeable volume-fraction bodies
    /// (`phi_threshold = 0.5`, `phi_bulk = 1.0`, `min_subcell_frac = 0.25`,
    /// `normal_projection = true`), matching
    /// [`InterfaceDiffusiveClosure::SUBCELL_DEFAULT`] on uniform grids.
    pub const IMPERMEABLE_DEFAULT: Self = Self {
        phi_threshold: 0.5,
        phi_bulk: 1.0,
        min_subcell_frac: 0.25,
        normal_projection: true,
    };

    /// Construct a half-cell interface closure for a body with bulk solid
    /// volume fraction `phi_bulk ∈ (0, 1]` and midpoint isosurface threshold
    /// `phi_threshold = 0.5 * phi_bulk`.
    pub fn for_bulk_solid_fraction(phi_bulk: f64) -> Self {
        let pb = phi_bulk.clamp(1e-6, 1.0);
        Self {
            phi_threshold: 0.5 * pb,
            phi_bulk: pb,
            min_subcell_frac: 0.25,
            normal_projection: true,
        }
    }

    /// Construct with explicit isosurface threshold `phi_threshold` and bulk
    /// solid volume fraction `phi_bulk`.
    pub fn new(phi_threshold: f64, phi_bulk: f64) -> Self {
        let pb = phi_bulk.clamp(1e-6, 1.0);
        Self {
            phi_threshold: phi_threshold.clamp(1e-9, 1.0),
            phi_bulk: pb,
            min_subcell_frac: 0.25,
            normal_projection: true,
        }
    }

    /// Convert a 3-D [`InterfaceDiffusiveClosure`] into an
    /// [`AxisymInterfaceClosure`] (returning `None` for `Arithmetic` and
    /// `Harmonic`).
    pub fn from_diffusive_closure(closure: InterfaceDiffusiveClosure) -> Option<Self> {
        match closure {
            InterfaceDiffusiveClosure::InterfaceAwareSubcell {
                phi_threshold,
                min_subcell_frac,
            } => Some(Self {
                phi_threshold: phi_threshold.clamp(1e-9, 1.0),
                phi_bulk: (2.0 * phi_threshold).clamp(1e-6, 1.0),
                min_subcell_frac: min_subcell_frac.clamp(0.05, 1.0),
                normal_projection: true,
            }),
            InterfaceDiffusiveClosure::Arithmetic | InterfaceDiffusiveClosure::Harmonic => None,
        }
    }

    /// Override the lower clamp `min_subcell_frac` on `d_eff / w_fluid`.
    pub fn with_min_subcell_frac(mut self, min_subcell_frac: f64) -> Self {
        self.min_subcell_frac = min_subcell_frac.clamp(0.05, 1.0);
        self
    }

    /// Enable or disable 2-D geometric staircase normal projection on
    /// straddling faces.
    pub fn with_normal_projection(mut self, enabled: bool) -> Self {
        self.normal_projection = enabled;
        self
    }

    /// Normalized subcell wall-distance fraction `d_frac = d_eff / w_fluid`
    /// on a face straddling `φ = phi_threshold`.
    ///
    /// Returns `0.5` identically for any sharp interface (`φ_fl = 0`,
    /// `φ_sol >= phi_bulk`), reproducing the exact sharp-wall half-cell
    /// distance `0.5 * w_fluid`.
    #[inline]
    pub fn subcell_distance_frac(&self, eps_lo: f64, eps_hi: f64) -> f64 {
        let pb = self.phi_bulk.clamp(1e-6, 1.0);
        let f_lo = (1.0 - (1.0 - eps_lo) / pb).clamp(0.0, 1.0);
        let f_hi = (1.0 - (1.0 - eps_hi) / pb).clamp(0.0, 1.0);
        let min_f = self.min_subcell_frac.clamp(0.05, 1.0);
        (f_lo + f_hi - 0.5).clamp(min_f, 1.5)
    }
}

/// Opt-in configuration for cell-local pseudo-time stepping (LTS) steady-state
/// acceleration paired with [`AxisymPorousPlugin`].
///
/// When enabled, each non-solid owned cell advances at its own combined
/// inviscid + axisymmetric viscous/conductive stability limit `Δτ_c` (capped
/// at `max_dt_ratio * Δτ_min`) by multiplying `CfdState.rhs[c]` by the
/// strictly positive scalar `s_c = clamp(Δτ_c / Δτ_min, 1.0, max_dt_ratio)`
/// in `MeshScheduleSet::PreUpdate`. Because `s_c >= 1 > 0`, the discrete
/// steady-state fixed point `R(U*) == 0` and uniform free-stream states are
/// preserved identically while eliminating the global `dt ~ h_min^2 / ν_max`
/// bottleneck on stretched grids and in low-porosity / impermeable-limit
/// regions.
///
/// Intended for steady-state convergence only (not time-accurate transients).
/// Requires `SolverConfig::fixed_dt == None`.
#[derive(Clone, Copy, Debug)]
pub struct AxisymLtsConfig {
    /// Enable cell-local pseudo-time scaling. When `false`, cells advance with
    /// uniform `s_c = 1.0` at the global minimum combined CFL timestep.
    pub enabled: bool,
    /// Inviscid (convective + acoustic) CFL number used for per-cell `Δτ_c`.
    /// When `None`, inherits [`SolverConfig::cfl`] (defaulting to `0.4`).
    pub cfl_inv: Option<f64>,
    /// Viscous/thermal diffusive CFL number used for per-cell `Δτ_c`.
    /// When `None`, inherits [`AxisymViscousConfig::cfl`] if registered,
    /// otherwise `0.4`.
    pub cfl_visc: Option<f64>,
    /// Maximum allowed local-to-global pseudo-timestep ratio
    /// `max_c (Δτ_c / Δτ_min) >= 1.0`.
    pub max_dt_ratio: f64,
    /// Optional linear CFL ramp duration in RK steps (`0` disables ramping).
    /// When `> 0`, both `cfl_inv` and `cfl_visc` are scaled linearly from
    /// `cfl_ramp_start` at step `0` to `1.0` at step `cfl_ramp_steps`.
    pub cfl_ramp_steps: usize,
    /// Initial multiplier in `(0, 1]` at step `0` when `cfl_ramp_steps > 0`.
    pub cfl_ramp_start: f64,
    /// Porous viscous scaling used in the per-cell diffusive stability rate.
    /// Automatically populated by [`AxisymPorousPlugin::with_lts`] from the
    /// plugin's viscous mode (`Some(scaling)` for porous runs, `None` for
    /// pure-fluid `SolidMask` runs) unless explicitly set.
    pub scaling: Option<ViscousPorosityScaling>,
    /// Optional half-cell / subcell interface diffusive closure used in the
    /// per-cell diffusive stability rate. Automatically inherited by
    /// [`AxisymPorousPlugin::with_lts`] from [`AxisymViscousConfig`] or
    /// [`AxisymPorousViscousConfig`] when `None`.
    pub interface_closure: Option<AxisymInterfaceClosure>,
    /// When `true`, clamp `AxisymPorousSoaBuffers::lts_scale[c]` to `1.0` in
    /// every owned porous cell whose solid volume fraction exceeds
    /// [`Self::porous_phi_threshold`] before [`axisym_lts_pre_update_system`]
    /// scales `CfdState.rhs`.
    ///
    /// Keeps porous cells at the global minimum timestep `dt_min` so stiff
    /// point-implicit interphase operators (such as
    /// [`crate::drag::DragIntegration::CellExactPointImplicit`] and
    /// [`crate::heat::PointImplicitLtnePlugin`], which stabilize against
    /// `SolverState::dt`) never overshoot, while pure-fluid cells
    /// (`φ <= porous_phi_threshold`) still march at full local CFL.
    ///
    /// Defaults to `false` (opt-in; zero behavior change for existing callers).
    pub clamp_porous_cells: bool,
    /// Solid volume fraction threshold `φ_thresh >= 0.0` above which a cell is
    /// clamped to `lts_scale[c] = 1.0` when [`Self::clamp_porous_cells`] is
    /// `true`. Defaults to `0.0` (every `φ > 0` cell is clamped).
    pub porous_phi_threshold: f64,
    /// Number of pure-fluid cell rings (`0..=mesh.n_ghost()`) immediately
    /// bordering porous cells (`φ > porous_phi_threshold`) also clamped to
    /// `lts_scale[c] = 1.0` when [`Self::clamp_porous_cells`] is `true`.
    ///
    /// Eliminates the discontinuous `lts_scale` cliff right at the porous-fluid
    /// interface on stretched hypersonic meshes while preserving zero-allocation
    /// SoA loops and exact 1/2/4-rank MPI invariance (reads owned + ghost
    /// [`PorosityField`] directly with zero extra MPI communication).
    /// Defaults to `0` (opt-in; zero behavior change for existing callers).
    pub porous_interface_rings: usize,
    /// Optional maximum allowed cell-to-cell `lts_scale` jump ratio `r > 1.0`
    /// across orthogonal `(x, r)` neighbors (e.g., `Some(1.25)` or `Some(1.5)`).
    ///
    /// Applied once on `RkStage::First` after porous/interface clamping using
    /// the 1st ghost ring (when `ng >= 2`) and reusable SoA scratch buffer
    /// [`AxisymPorousSoaBuffers::lts_scale_scratch`] with zero heap allocations,
    /// zero `f64` atomics, and exact 1/2/4-rank MPI invariance.
    /// Defaults to `None` (opt-in; zero behavior change for existing callers).
    pub max_neighbor_ratio: Option<f64>,
    /// Zero-based RK step at which to begin linearly tapering the effective
    /// `max_dt_ratio` down to `1.0` (uniform global `dt`) when
    /// [`Self::lts_taper_steps`] `> 0`. Defaults to `0`.
    pub lts_taper_start_step: usize,
    /// Number of RK steps over which to linearly taper the effective
    /// `max_dt_ratio` from [`Self::max_dt_ratio`] down to `1.0` starting at
    /// [`Self::lts_taper_start_step`]. Defaults to `0` (taper disabled).
    ///
    /// Allows fast LTS shock-layer establishment followed by a smooth transition
    /// to uniform global `dt` (`s_c = 1.0`) for exact steady-state polishing on
    /// stiff porous-overlap hypersonic meshes.
    pub lts_taper_steps: usize,
}

impl Default for AxisymLtsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            cfl_inv: None,
            cfl_visc: None,
            max_dt_ratio: 100.0,
            cfl_ramp_steps: 0,
            cfl_ramp_start: 0.25,
            scaling: None,
            interface_closure: None,
            clamp_porous_cells: false,
            porous_phi_threshold: 0.0,
            porous_interface_rings: 0,
            max_neighbor_ratio: None,
            lts_taper_start_step: 0,
            lts_taper_steps: 0,
        }
    }
}

impl AxisymLtsConfig {
    /// Construct an enabled LTS configuration with the given maximum
    /// local-to-global pseudo-timestep ratio (`>= 1.0`).
    pub fn new(max_dt_ratio: f64) -> Self {
        Self {
            max_dt_ratio: max_dt_ratio.max(1.0),
            ..Self::default()
        }
    }

    /// Construct a disabled LTS configuration (uniform global combined CFL
    /// timestep with `s_c = 1.0`, while still recording unscaled PDE residual
    /// norms).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Enable or disable local pseudo-time scaling.
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Set an explicit inviscid CFL number for per-cell `Δτ_c`.
    pub fn with_cfl_inv(mut self, cfl_inv: f64) -> Self {
        self.cfl_inv = Some(cfl_inv);
        self
    }

    /// Set an explicit diffusive CFL number for per-cell `Δτ_c`.
    pub fn with_cfl_visc(mut self, cfl_visc: f64) -> Self {
        self.cfl_visc = Some(cfl_visc);
        self
    }

    /// Set the maximum local-to-global pseudo-timestep ratio (`>= 1.0`).
    pub fn with_max_dt_ratio(mut self, max_dt_ratio: f64) -> Self {
        self.max_dt_ratio = max_dt_ratio.max(1.0);
        self
    }

    /// Configure a linear startup CFL ramp over `steps` RK steps starting from
    /// `start_factor` in `(0, 1]`.
    pub fn with_cfl_ramp(mut self, steps: usize, start_factor: f64) -> Self {
        self.cfl_ramp_steps = steps;
        self.cfl_ramp_start = start_factor.clamp(1e-3, 1.0);
        self
    }

    /// Set the porous viscous scaling used in the per-cell diffusive rate
    /// (`Some(scaling)` for porous runs, `None` for pure-fluid `SolidMask` runs).
    pub fn with_scaling(mut self, scaling: Option<ViscousPorosityScaling>) -> Self {
        self.scaling = scaling;
        self
    }

    /// Set an explicit [`AxisymInterfaceClosure`] for the per-cell diffusive
    /// stability rate.
    pub fn with_interface_closure(mut self, closure: Option<AxisymInterfaceClosure>) -> Self {
        self.interface_closure = closure;
        self
    }

    /// Enable or disable clamping `lts_scale[c] = 1.0` in porous cells
    /// (`φ > porous_phi_threshold`) before [`axisym_lts_pre_update_system`].
    pub fn with_clamp_porous_cells(mut self, clamp: bool) -> Self {
        self.clamp_porous_cells = clamp;
        self
    }

    /// Set the solid volume fraction threshold `φ_thresh >= 0.0` used when
    /// [`Self::clamp_porous_cells`] is `true`.
    pub fn with_porous_phi_threshold(mut self, threshold: f64) -> Self {
        self.porous_phi_threshold = threshold.max(0.0);
        self
    }

    /// Enable porous-cell `lts_scale` clamping with an explicit solid volume
    /// fraction threshold `φ_thresh >= 0.0`.
    pub fn with_clamp_porous_above(mut self, threshold: f64) -> Self {
        self.clamp_porous_cells = true;
        self.porous_phi_threshold = threshold.max(0.0);
        self
    }

    /// Set the number of pure-fluid cell rings bordering porous cells also
    /// clamped to `lts_scale[c] = 1.0` when [`Self::clamp_porous_cells`] is
    /// `true`.
    pub fn with_porous_interface_rings(mut self, rings: usize) -> Self {
        self.porous_interface_rings = rings;
        self
    }

    /// Enable porous-cell clamping together with `rings` pure-fluid interface
    /// buffer rings clamped to `lts_scale[c] = 1.0`.
    pub fn with_clamp_porous_interface(mut self, rings: usize) -> Self {
        self.clamp_porous_cells = true;
        self.porous_interface_rings = rings;
        self
    }

    /// Set the maximum allowed cell-to-cell `lts_scale` jump ratio `ratio > 1.0`
    /// across orthogonal `(x, r)` neighbors (values `<= 1.0` or non-finite
    /// disable neighbor smoothing).
    pub fn with_max_neighbor_ratio(mut self, ratio: f64) -> Self {
        self.max_neighbor_ratio = if ratio > 1.0 && ratio.is_finite() {
            Some(ratio)
        } else {
            None
        };
        self
    }

    /// Configure a linear taper of the effective `max_dt_ratio` from
    /// [`Self::max_dt_ratio`] down to `1.0` over `taper_steps` RK steps
    /// starting at `start_step`.
    pub fn with_lts_taper(mut self, start_step: usize, taper_steps: usize) -> Self {
        self.lts_taper_start_step = start_step;
        self.lts_taper_steps = taper_steps;
        self
    }

    /// Effective `max_dt_ratio >= 1.0` for the given zero-based RK step after
    /// applying any configured [`Self::lts_taper_steps`].
    #[inline]
    pub fn effective_max_dt_ratio(&self, step: usize) -> f64 {
        let cap = self.max_dt_ratio.max(1.0);
        if self.lts_taper_steps == 0 || step <= self.lts_taper_start_step {
            cap
        } else if step >= self.lts_taper_start_step.saturating_add(self.lts_taper_steps) {
            1.0
        } else {
            let frac = (step - self.lts_taper_start_step) as f64 / self.lts_taper_steps as f64;
            (cap + (1.0 - cap) * frac).max(1.0)
        }
    }

    /// Linear CFL ramp multiplier in `(0, 1]` for the given zero-based RK step.
    #[inline]
    pub fn ramp_factor(&self, step: usize) -> f64 {
        if self.cfl_ramp_steps == 0 || step >= self.cfl_ramp_steps {
            1.0
        } else {
            let start = self.cfl_ramp_start.clamp(1e-3, 1.0);
            start + (1.0 - start) * (step as f64 / self.cfl_ramp_steps as f64)
        }
    }
}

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
    /// Optional half-cell / subcell interface diffusive closure for
    /// volume-fraction impermeable-limit interfaces. Defaults to `None`
    /// (preserving legacy [`ViscousPorosityScaling`] behavior bit-for-bit).
    pub interface_closure: Option<AxisymInterfaceClosure>,
}

impl Default for AxisymViscousConfig {
    fn default() -> Self {
        Self {
            scaling: Some(ViscousPorosityScaling::InterfaceAware),
            cfl: 0.4,
            perm_law: PermeabilityLaw::Zero,
            interface_closure: None,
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
            interface_closure: None,
        }
    }

    /// Construct a pure-fluid / sharp-wall configuration (`scaling = None`,
    /// respecting [`SolidMask`]) with the given diffusive CFL factor.
    pub fn pure_fluid(cfl: f64) -> Self {
        Self {
            scaling: None,
            cfl,
            perm_law: PermeabilityLaw::Zero,
            interface_closure: None,
        }
    }

    /// Attach a [`PermeabilityLaw`] to this configuration.
    pub fn with_perm_law(mut self, perm_law: PermeabilityLaw) -> Self {
        self.perm_law = perm_law;
        self
    }

    /// Attach a conservative half-cell / subcell [`AxisymInterfaceClosure`]
    /// for volume-fraction interfaces.
    pub fn with_interface_closure(mut self, closure: AxisymInterfaceClosure) -> Self {
        self.interface_closure = Some(closure);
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
    /// Optional half-cell / subcell interface diffusive closure for
    /// volume-fraction impermeable-limit interfaces. Defaults to `None`.
    pub interface_closure: Option<AxisymInterfaceClosure>,
}

impl Default for AxisymPorousViscousConfig {
    fn default() -> Self {
        Self {
            scaling: ViscousPorosityScaling::InterfaceAware,
            include_inviscid_source: true,
            interface_closure: None,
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
            interface_closure: None,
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

    /// Attach a conservative half-cell / subcell [`AxisymInterfaceClosure`]
    /// for volume-fraction interfaces.
    pub fn with_interface_closure(mut self, closure: AxisymInterfaceClosure) -> Self {
        self.interface_closure = Some(closure);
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
    /// Cached axial cell widths `Δx` for `0..nx_tot` (owned + 1st ghost ring).
    pub width_x: Vec<f64>,
    /// Cached radial cell widths `Δr` for `0..ny_tot` (owned + 1st ghost ring).
    pub width_y: Vec<f64>,
    /// Centred axial porosity derivative `∂ε/∂x` [1/m] (owned + 1st ghost ring when `ng >= 2`).
    pub grad_eps_x: Vec<f64>,
    /// Centred radial porosity derivative `∂ε/∂r` [1/m] (owned + 1st ghost ring when `ng >= 2`).
    pub grad_eps_r: Vec<f64>,
    /// Solid-adjacent fluid-cell flag (`1` if `φ < φ_th` and an orthogonal neighbor has `φ >= φ_th`).
    pub adj_solid: Vec<u8>,
    /// Mass source `-ε ρ u_r / r` [kg/(m³·s)] per cell that [`axisym_inviscid_source_system`] added in
    /// the latest stage; empty before.
    pub mass_source: Vec<f64>,
    /// Per-cell local pseudo-timestep multiplier
    /// `s_c = clamp(Δτ_c / Δτ_min, 1.0, max_dt_ratio)` populated by
    /// [`axisym_lts_cfl_system`] (resized once, zero per-step allocations).
    pub lts_scale: Vec<f64>,
    /// Reusable SoA scratch column for allocation-free neighbor-ratio LTS
    /// smoothing ([`smooth_axisym_lts_scales`]).
    pub lts_scale_scratch: Vec<f64>,
    /// Global minimum local pseudo-timestep `Δτ_min` \[s\] from the latest step.
    pub lts_dt_min: f64,
    /// Global maximum local pseudo-timestep `Δτ_max` \[s\] from the latest step.
    pub lts_dt_max: f64,
    /// Maximum local-to-global multiplier applied in the latest step.
    pub lts_max_ratio: f64,
    /// Unscaled discrete PDE residual L2 norm recorded on `RkStage::First`
    /// before LTS scaling.
    pub lts_rhs_l2: f64,
    /// Unscaled discrete PDE residual L∞ norm recorded on `RkStage::First`
    /// before LTS scaling.
    pub lts_rhs_linf: f64,
    /// Unscaled discrete PDE residual L2 norm over owned porous cells
    /// (`φ > porous_phi_threshold`) recorded on `RkStage::First` before LTS
    /// scaling.
    pub lts_porous_rhs_l2: f64,
    /// Unscaled discrete PDE residual L∞ norm over owned porous cells
    /// (`φ > porous_phi_threshold`) recorded on `RkStage::First` before LTS
    /// scaling.
    pub lts_porous_rhs_linf: f64,
    /// Number of RK steps completed by [`axisym_lts_cfl_system`].
    pub lts_step_count: usize,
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
            self.grad_eps_x.resize(n_tot, 0.0);
            self.grad_eps_r.resize(n_tot, 0.0);
            self.adj_solid.resize(n_tot, 0);
            self.lts_scale.resize(n_tot, 1.0);
            self.lts_scale_scratch.resize(n_tot, 1.0);
        } else {
            if self.lts_scale.len() != n_tot {
                self.lts_scale.resize(n_tot, 1.0);
            }
            if self.lts_scale_scratch.len() != n_tot {
                self.lts_scale_scratch.resize(n_tot, 1.0);
            }
            if self.grad_eps_x.len() != n_tot {
                self.grad_eps_x.resize(n_tot, 0.0);
                self.grad_eps_r.resize(n_tot, 0.0);
                self.adj_solid.resize(n_tot, 0);
            }
        }
        if self.coord_x.len() != nx_tot {
            self.coord_x.resize(nx_tot, 0.0);
        }
        if self.coord_y.len() != ny_tot {
            self.coord_y.resize(ny_tot, 0.0);
        }
        if self.width_x.len() != nx_tot {
            self.width_x.resize(nx_tot, 0.0);
        }
        if self.width_y.len() != ny_tot {
            self.width_y.resize(ny_tot, 0.0);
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
    /// indices along axes 0 (`x`) and 1 (`r`) directly from `mesh.cell_centroid`
    /// with zero heap allocations, preserving partition-invariant ghost
    /// coordinates across MPI rank cuts on both uniform and stretched meshes.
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
        if self.width_x.len() != nx_tot {
            self.width_x.resize(nx_tot, 0.0);
        }
        if self.width_y.len() != ny_tot {
            self.width_y.resize(ny_tot, 0.0);
        }

        for (ir, cx) in self.coord_x.iter_mut().enumerate().take(nx_tot) {
            *cx = mesh.cell_centroid(mesh.idx_raw(ir, ng, ng))[0];
        }
        for (jr, cy) in self.coord_y.iter_mut().enumerate().take(ny_tot) {
            *cy = mesh.cell_centroid(mesh.idx_raw(ng, jr, ng))[1];
        }
        for i in 0..ni {
            self.width_x[i + ng] = mesh.spacing(0, i);
        }
        for j in 0..nj {
            self.width_y[j + ng] = mesh.spacing(1, j);
        }
        if ng >= 1 && ni >= 1 {
            let w_lo = (2.0 * (self.coord_x[ng] - self.coord_x[ng - 1]) - self.width_x[ng])
                .max(1e-30);
            let w_hi = (2.0 * (self.coord_x[ng + ni] - self.coord_x[ng + ni - 1])
                - self.width_x[ng + ni - 1])
                .max(1e-30);
            self.width_x[ng - 1] = w_lo;
            self.width_x[ng + ni] = w_hi;
            if ng >= 2 {
                self.width_x[ng - 2] =
                    (2.0 * (self.coord_x[ng - 1] - self.coord_x[ng - 2]) - w_lo).max(1e-30);
                self.width_x[ng + ni + 1] =
                    (2.0 * (self.coord_x[ng + ni + 1] - self.coord_x[ng + ni]) - w_hi).max(1e-30);
            }
        }
        if ng >= 1 && nj >= 1 {
            let w_lo = (2.0 * (self.coord_y[ng] - self.coord_y[ng - 1]) - self.width_y[ng])
                .max(1e-30);
            let w_hi = (2.0 * (self.coord_y[ng + nj] - self.coord_y[ng + nj - 1])
                - self.width_y[ng + nj - 1])
                .max(1e-30);
            self.width_y[ng - 1] = w_lo;
            self.width_y[ng + nj] = w_hi;
            if ng >= 2 {
                self.width_y[ng - 2] =
                    (2.0 * (self.coord_y[ng - 1] - self.coord_y[ng - 2]) - w_lo).max(1e-30);
                self.width_y[ng + nj + 1] =
                    (2.0 * (self.coord_y[ng + nj + 1] - self.coord_y[ng + nj]) - w_hi).max(1e-30);
            }
        }
    }

    /// Populate `grad_eps_x`, `grad_eps_r`, and `adj_solid` on owned cells and
    /// the 1st ghost ring (when `ng >= 2`) in place with zero heap allocations.
    pub fn populate_interface_geometry<M: StructuredMesh>(
        &mut self,
        mesh: &M,
        por: &PorosityField,
        closure: AxisymInterfaceClosure,
    ) {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let pad = ng.min(2);
        let gpad = usize::from(ng >= 2);
        let th = closure.phi_threshold;

        for k in 0..nk {
            let kr = k + ng;
            for jr in (ng - pad)..(ng + nj + pad) {
                for ir in (ng - pad)..(ng + ni + pad) {
                    let c = mesh.idx_raw(ir, jr, kr);
                    self.grad_eps_x[c] = 0.0;
                    self.grad_eps_r[c] = 0.0;
                    self.adj_solid[c] = 0;
                }
            }
            for jr in (ng - gpad)..(ng + nj + gpad) {
                let inv_span_r = 1.0 / (self.coord_y[jr + 1] - self.coord_y[jr - 1]);
                for ir in (ng - gpad)..(ng + ni + gpad) {
                    let inv_span_x = 1.0 / (self.coord_x[ir + 1] - self.coord_x[ir - 1]);
                    let c = mesh.idx_raw(ir, jr, kr);
                    let cmx = mesh.idx_raw(ir - 1, jr, kr);
                    let cpx = mesh.idx_raw(ir + 1, jr, kr);
                    let cmy = mesh.idx_raw(ir, jr - 1, kr);
                    let cpy = mesh.idx_raw(ir, jr + 1, kr);

                    let ec = por.eps[c].max(EPS_FLOOR);
                    let emx = por.eps[cmx].max(EPS_FLOOR);
                    let epx = por.eps[cpx].max(EPS_FLOOR);
                    let emy = por.eps[cmy].max(EPS_FLOOR);
                    let epy = por.eps[cpy].max(EPS_FLOOR);

                    self.grad_eps_x[c] = (epx - emx) * inv_span_x;
                    self.grad_eps_r[c] = (epy - emy) * inv_span_r;

                    if 1.0 - ec < th
                        && (1.0 - emx >= th
                            || 1.0 - epx >= th
                            || 1.0 - emy >= th
                            || 1.0 - epy >= th)
                    {
                        self.adj_solid[c] = 1;
                    }
                }
            }
        }
    }

    /// 2-D geometric staircase normal projection `|n_axis| / (|n_x| + |n_r|)`
    /// across face `(c_lo, c_hi)` along `axis` (`0` = axial `x`, `1` = radial `r`).
    ///
    /// Symmetric in `(c_lo, c_hi)`, equals `1.0` identically on axis-aligned
    /// walls, and eliminates the `√2`–`2×` staircase over-conduction bias on
    /// curved axisymmetric bodies.
    #[inline]
    pub fn face_normal_proj(&self, c_lo: usize, c_hi: usize, axis: usize) -> f64 {
        let gx = (0.5 * (self.grad_eps_x[c_lo] + self.grad_eps_x[c_hi])).abs();
        let gr = (0.5 * (self.grad_eps_r[c_lo] + self.grad_eps_r[c_hi])).abs();
        let l1 = gx + gr;
        if l1 <= 1e-14 {
            return 1.0;
        }
        let ga = if axis == 0 { gx } else { gr };
        (ga / l1).clamp(0.1, 1.0)
    }
}

/// Plugin registering [`AxisymPorousSoaBuffers`],
/// [`axisym_inviscid_source_system`] (when enabled), and either:
///
/// - **Porous / general-EOS mode** (default): [`AxisymPorousViscousConfig`]
///   and [`axisym_porous_viscous_system`] in `MeshScheduleSet::Flux` (using
///   [`EosResource`]), plus optional [`volume_averaged_cfl_system`](crate::viscous_porous::volume_averaged_cfl_system) when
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
    /// [`volume_averaged_cfl_system`](crate::viscous_porous::volume_averaged_cfl_system).
    pub cfl_config: Option<VolumeAveragedViscousConfig>,
    /// Optional thermally-perfect viscous & diffusive CFL configuration. When
    /// `Some`, registers [`AxisymViscousConfig`], [`axisym_tp_viscous_system`],
    /// and [`axisym_tp_viscous_cfl_system`] instead of
    /// [`axisym_porous_viscous_system`].
    pub tp_viscous: Option<AxisymViscousConfig>,
    /// Optional opt-in local time-stepping (LTS) pseudo-time acceleration
    /// configuration. When `Some`, registers [`AxisymLtsConfig`],
    /// [`axisym_lts_cfl_system`] in `MeshScheduleSet::PreFlux`, and
    /// [`axisym_lts_pre_update_system`] in `MeshScheduleSet::PreUpdate`.
    pub lts: Option<AxisymLtsConfig>,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh> Default for AxisymPorousPlugin<M> {
    fn default() -> Self {
        Self::new(AxisymPorousViscousConfig::default())
    }
}

impl<M: StructuredMesh> AxisymPorousPlugin<M> {
    /// Construct the plugin with an explicit [`AxisymPorousViscousConfig`].
    ///
    /// Viscosity and conduction do not limit the time step then, also not with preconditioning. Add
    /// [`Self::with_cfl_config`] or [`Self::with_lts`] if they can: such a run becomes unstable.
    pub fn new(config: AxisymPorousViscousConfig) -> Self {
        Self {
            config,
            cfl_config: None,
            tp_viscous: None,
            lts: None,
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
            lts: None,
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
    /// [`volume_averaged_cfl_system`](crate::viscous_porous::volume_averaged_cfl_system) in `MeshScheduleSet::Setup`.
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

    /// Opt in to cell-local pseudo-time stepping (LTS) steady-state
    /// acceleration by registering [`AxisymLtsConfig`],
    /// [`axisym_lts_cfl_system`] in `MeshScheduleSet::PreFlux`, and
    /// [`axisym_lts_pre_update_system`] in `MeshScheduleSet::PreUpdate`. Not for runs with
    /// [`LowMachPrecond::WeissSmith`](crate::quasi_steady::LowMachPrecond::WeissSmith), which has its own local steps.
    pub fn with_lts(mut self, lts_config: AxisymLtsConfig) -> Self {
        self.lts = Some(lts_config);
        self
    }
}

impl<M: StructuredMesh> Plugin for AxisymPorousPlugin<M> {
    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<AxisymPorousSoaBuffers>().is_none() {
            app.add_resource(AxisymPorousSoaBuffers::default());
        }
        app.add_update_system(
            fill_axisym_corner_ghost_bcs_system::<M>.label(AXISYM_CORNER_GHOST_BCS_LABEL),
            MeshScheduleSet::PreFlux,
        );
        if self.config.include_inviscid_source {
            app.add_update_system(axisym_inviscid_source_system::<M>, MeshScheduleSet::Flux);
        }
        if let Some(tp_cfg) = &self.tp_viscous {
            app.add_resource(tp_cfg.clone());
            app.add_update_system(axisym_tp_viscous_system::<M>, MeshScheduleSet::Flux);
            if self.lts.is_none() {
                app.add_update_system(axisym_tp_viscous_cfl_system::<M>, MeshScheduleSet::Setup);
            }
        } else {
            app.add_resource(self.config);
            app.add_update_system(axisym_porous_viscous_system::<M>, MeshScheduleSet::Flux);
            if self.lts.is_none() {
                if let Some(vcfg) = &self.cfl_config {
                    app.add_resource(vcfg.clone());
                    add_volume_averaged_cfl::<M>(app);
                }
            }
        }
        if let Some(mut lts_cfg) = self.lts {
            if lts_cfg.scaling.is_none() {
                lts_cfg.scaling = if let Some(tp_cfg) = &self.tp_viscous {
                    tp_cfg.scaling
                } else {
                    Some(self.config.scaling)
                };
            }
            if lts_cfg.interface_closure.is_none() {
                lts_cfg.interface_closure = if let Some(tp_cfg) = &self.tp_viscous {
                    tp_cfg.interface_closure
                } else {
                    self.config.interface_closure
                };
            }
            if lts_cfg.cfl_visc.is_none() {
                if let Some(tp_cfg) = &self.tp_viscous {
                    lts_cfg.cfl_visc = Some(tp_cfg.cfl);
                }
            }
            app.add_resource(lts_cfg);
            app.add_update_system(
                axisym_lts_cfl_system::<M>
                    .label(AXISYM_LTS_CFL_LABEL)
                    .after(AXISYM_CORNER_GHOST_BCS_LABEL),
                MeshScheduleSet::PreFlux,
            );
            app.add_update_system(
                axisym_lts_clamp_porous_system::<M>
                    .label(AXISYM_LTS_CLAMP_POROUS_LABEL)
                    .before(AXISYM_LTS_PRE_UPDATE_LABEL),
                MeshScheduleSet::PreUpdate,
            );
            app.add_update_system(
                axisym_lts_pre_update_system::<M>.label(AXISYM_LTS_PRE_UPDATE_LABEL),
                MeshScheduleSet::PreUpdate,
            );
        }
    }
}

/// Detect which of the four 2-D `(x, r)` subdomain sides (`[XLo, XHi, YLo, YHi]`)
/// are physical domain boundaries (as opposed to MPI subdomain seams or periodic
/// halo wraps) from `FvMesh::for_each_face` patch tags.
#[inline]
fn detect_axisym_physical_sides<M: StructuredMesh>(mesh: &M) -> [bool; 4] {
    let mut phys = [false; 4];
    mesh.for_each_face(&mut |f| {
        if let Some(patch) = f.patch {
            match BoundarySide::from_index(patch) {
                Some(BoundarySide::XLo) => phys[0] = true,
                Some(BoundarySide::XHi) => phys[1] = true,
                Some(BoundarySide::YLo) => phys[2] = true,
                Some(BoundarySide::YHi) => phys[3] = true,
                _ => {}
            }
        }
    });
    phys
}

fn fill_axisym_corner_ghost_bcs_with_sides<M: StructuredMesh>(
    mesh: &M,
    phys_sides: [bool; 4],
    state: &mut CfdState,
    mut por: Option<&mut PorosityField>,
    eos: &dyn Eos,
    bcs: Option<&BoundaryRegistry>,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    if ng == 0 || ni == 0 || nj == 0 || nk == 0 {
        return;
    }

    let [phys_xlo, phys_xhi, phys_ylo, phys_yhi] = phys_sides;
    let has_diag_halo = mesh.halo_plan().covers_diagonals();

    let corners = [
        (
            ng - 1,
            ng,
            phys_xlo,
            BoundarySide::XLo,
            ng - 1,
            ng,
            phys_ylo,
            BoundarySide::YLo,
        ),
        (
            ng + ni,
            ng + ni - 1,
            phys_xhi,
            BoundarySide::XHi,
            ng - 1,
            ng,
            phys_ylo,
            BoundarySide::YLo,
        ),
        (
            ng - 1,
            ng,
            phys_xlo,
            BoundarySide::XLo,
            ng + nj,
            ng + nj - 1,
            phys_yhi,
            BoundarySide::YHi,
        ),
        (
            ng + ni,
            ng + ni - 1,
            phys_xhi,
            BoundarySide::XHi,
            ng + nj,
            ng + nj - 1,
            phys_yhi,
            BoundarySide::YHi,
        ),
    ];

    let dy0 = mesh.spacing(1, 0);
    for k in 0..nk {
        let kr = k + ng;
        for &(ir_gh, ir_in, x_phys, x_side, jr_gh, jr_in, y_phys, y_side) in &corners {
            let c_gh = mesh.idx_raw(ir_gh, jr_gh, kr);
            if !x_phys && !y_phys {
                if !has_diag_halo {
                    let c_ax_x = mesh.idx_raw(ir_gh, jr_in, kr);
                    let c_ax_y = mesh.idx_raw(ir_in, jr_gh, kr);
                    if let Some(p) = por.as_deref_mut() {
                        p.eps[c_gh] = 0.5 * (p.eps[c_ax_x] + p.eps[c_ax_y]);
                        p.phi[c_gh] = 0.5 * (p.phi[c_ax_x] + p.phi[c_ax_y]);
                    }
                    state.u[c_gh] = (state.u[c_ax_x] + state.u[c_ax_y]) * 0.5;
                }
            } else {
                let (c_src, side) = if y_phys {
                    (mesh.idx_raw(ir_gh, jr_in, kr), y_side)
                } else {
                    (mesh.idx_raw(ir_in, jr_gh, kr), x_side)
                };
                let e_src = por.as_deref().map_or(1.0, |p| p.eps[c_src].max(EPS_FLOOR));
                if let Some(p) = por.as_deref_mut() {
                    p.eps[c_gh] = p.eps[c_src];
                    p.phi[c_gh] = p.phi[c_src];
                }
                if let Some(bcs_ref) = bcs {
                    let u_intr = state.u[c_src] * (1.0 / e_src);
                    let ghost_intr = bcs_ref.get(side).ghost(&u_intr, side, eos);
                    state.u[c_gh] = ghost_intr * e_src;
                } else if y_phys
                    && y_side == BoundarySide::YLo
                    && mesh.cell_centroid(mesh.idx_raw(ng, ng, kr))[1] < dy0
                {
                    let mut u_gh = state.u[c_src];
                    u_gh.rho_v = -u_gh.rho_v;
                    state.u[c_gh] = u_gh;
                }
            }
        }
    }
}

/// Pure-reference core of [`fill_axisym_corner_ghost_bcs_system`]: populates
/// the four 1st-ring diagonal corner ghosts in [`CfdState`] (and optional
/// [`PorosityField`]) on 2-D axisymmetric `(x, r)` structured meshes.
///
/// - Interior 2×2 MPI corners (`!x_phys && !y_phys`): preserved untouched when
///   `mesh.halo_plan().covers_diagonals()` (`HaloTopology::Full26`); otherwise
///   guarded by averaging the two adjacent axis-ghost neighbors.
/// - Physical-edge / MPI-seam corners and outer domain corners: populated from
///   [`BoundaryRegistry`] using the same intrinsic ghost operator as
///   [`crate::boundary::volume_averaged_boundary_system`] (with `YLo`
///   symmetry-axis reflection fallback when `bcs` is `None`).
///
/// Allocation-free and atomic-free (writes only the four 1st-ring corner ghost
/// cells on each `k` slab).
pub fn fill_axisym_corner_ghost_bcs<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&mut PorosityField>,
    eos: &dyn Eos,
    bcs: Option<&BoundaryRegistry>,
) {
    let phys_sides = detect_axisym_physical_sides(mesh);
    fill_axisym_corner_ghost_bcs_with_sides(mesh, phys_sides, state, por, eos, bcs);
}

/// `MeshScheduleSet::PreFlux` system: populates the four 1st-ring diagonal
/// corner ghosts in [`CfdState`] (and optional [`PorosityField`]) on 2-D
/// axisymmetric `(x, r)` structured meshes after `Halo` and `Boundary` and
/// before `Flux`.
///
/// Automatically registered by [`AxisymPorousPlugin`] under
/// [`AXISYM_CORNER_GHOST_BCS_LABEL`]. Paired with
/// `UniformMeshPlugin::new(cfg).with_halo_topology(HaloTopology::Full26)`,
/// this closes viscous cross-derivative stencil mismatches across 2-D
/// `Px × Py` MPI seams intersecting physical boundaries (`XLo`, `XHi`, `YLo`,
/// `YHi`) on uniform and stretched meshes, both for volume-averaged porous
/// solves (`PorosityField` present) and pure-fluid / immersed-boundary solves
/// (`PorosityField` absent).
///
/// Allocation-free and atomic-free (caches physical-side flags once per mesh
/// and writes only the four 1st-ring corner ghost cells on each `k` slab).
pub fn fill_axisym_corner_ghost_bcs_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    bcs: Option<Res<BoundaryRegistry>>,
    mut phys_sides_cache: Local<Option<[bool; 4]>>,
) {
    let phys_sides = *phys_sides_cache.get_or_insert_with(|| detect_axisym_physical_sides(&*mesh));
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let mut por = reg.get_mut::<PorosityField>();
    fill_axisym_corner_ghost_bcs_with_sides(
        &*mesh,
        phys_sides,
        &mut state,
        por.as_deref_mut(),
        &*eos.0,
        bcs.as_deref(),
    );
}

/// Pure-reference core of [`axisym_inviscid_source_system`]: accumulates the
/// exact 2-D axisymmetric inviscid geometric source
/// `S_axisym = -(1/r) * (ε ρ u_r, ε ρ u_x u_r, ε ρ u_r², 0, ε (ρ E + p) u_r)`
/// into `state.rhs` on every non-solid owned cell with `r > 0`.
///
/// Allocation-free and atomic-free (each cell writes only to `state.rhs[c]`).
/// Vanishes identically when `u_r == 0`.
///
/// Species of [`PorousSpeciesPlugin`](crate::porous_species::PorousSpeciesPlugin) do not take part in
/// a source that an app adds with this function.
pub fn assemble_axisym_inviscid_source<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
) {
    add_inviscid_source(mesh, state, por, mask, eos, |_, _| ());
}

/// [`assemble_axisym_inviscid_source`], which also tells `store` the mass source of each cell.
fn add_inviscid_source<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    mut store: impl FnMut(usize, f64),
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
                store(c, -u.rho_v * inv_r);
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
///
/// Species of [`PorousSpeciesPlugin`](crate::porous_species::PorousSpeciesPlugin) take part in this source
/// and diffuse radially only if [`AxisymPorousPlugin`] is in the app.
pub fn axisym_inviscid_source_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    mut bufs: Option<ResMut<AxisymPorousSoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let mut mass_source = bufs.as_deref_mut().map(|bufs| &mut bufs.mass_source);
    if let Some(mass_source) = &mut mass_source {
        mass_source.clear();
        mass_source.resize(mesh.n_cells_total(), 0.0);
    }
    add_inviscid_source(
        &*mesh,
        &mut state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
        |c, rate| {
            if let Some(mass_source) = &mut mass_source {
                mass_source[c] = rate;
            }
        },
    );
}

/// Pure-reference core of [`axisym_tp_viscous_system`] and
/// [`axisym_porous_viscous_system`] with explicit [`SolidWallThermal`] wall
/// policy: accumulates the 2-D axisymmetric `(x = axial, y = r >= 0)`
/// Navier–Stokes viscous stress divergence, shear work, Fourier heat
/// conduction (`k(T) = μ(T) c_p(T) / Pr`), and cylindrical hoop-stress source
/// into `state.rhs` for any [`Eos`].
///
/// Supports both:
/// - **Volume-fraction porous flow** (`scaling = Some(sc)`): face fluxes and
///   hoop stress are weighted by [`face_viscous_factor`]`(ε_lo, ε_hi, sc)`. With an
///   `interface_closure`, both have the porosity as weight in a uniform body, whatever `sc` is.
/// - **Pure-fluid / sharp-wall immersed-boundary flow** (`scaling = None`):
///   unit face weight (`f_ε = 1`), skipping owned cells flagged by `mask`.
///
/// ## Immersed-boundary thermal wall policy (`solid_thermal`)
///
/// When `solid_thermal` is `Some(st)` and a fluid cell borders a cell with
/// `mask.solid[c_nb] == true`:
/// - [`SolidWallThermal::Isothermal`] / [`SolidWallThermal::Field`]: applies a
///   2nd-order face-centered wall-gradient mirror directly in the face flux,
///   `∂T/∂n = ±2 (T_fluid - T_wall) / w_fluid`, which is exact on both uniform
///   and stretched meshes without writing a mirrored ghost temperature into
///   `state.u[c_nb]` (safe even when `T_fluid >> 2 T_wall`, with zero
///   ghost-temperature underflow). Wall-side transport properties `(μ_w, k_w)`
///   are evaluated at `T_wall` (`k_w = μ(T_wall) c_p(T_wall) / Pr`) and
///   averaged with the fluid cell (`0.5 (μ_fluid + μ_w)`,
///   `0.5 (k_fluid + k_w)`), matching `cfd_solver::assemble_viscous_pr_thermal`.
///   Velocity is read from the solid ghost cell (e.g., no-slip mirrored
///   velocity) and tangential velocity gradients are taken one-sided from the
///   fluid cell.
/// - [`SolidWallThermal::Adiabatic`]: stationary no-slip (`u_nb = 0`) and zero
///   wall-normal conductive flux (`∂T/∂n = 0`), using fluid-cell transport and
///   one-sided tangential velocity gradients.
/// - [`SolidWallThermal::MovingAdiabatic`]: keeps the solid ghost cell's
///   mirrored velocity with zero wall-normal conductive flux (`∂T/∂n = 0`).
/// - [`SolidWallThermal::RadiativeEquilibrium`]: reads the solid ghost cell's
///   velocity, temperature, and transport properties with one-sided tangential
///   velocity gradients.
/// - `None`: preserves legacy direct neighbor evaluation bit-for-bit.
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
///
/// When `interface_closure` is `Some(ic)`, applies the conservative half-cell /
/// subcell volume-fraction interface closure [`AxisymInterfaceClosure`] on
/// faces straddling `φ = 1 - ε = ic.phi_threshold`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_axisym_tp_viscous_closure<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    solid_thermal: Option<&SolidWallThermal>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
    interface_closure: Option<AxisymInterfaceClosure>,
    bufs: &mut AxisymPorousSoaBuffers,
) {
    assemble_axisym_viscous_with_walls(
        mesh,
        state,
        por,
        mask,
        solid_thermal,
        eos,
        visc,
        pr,
        scaling,
        interface_closure,
        None,
        bufs,
    );
}

/// [`assemble_axisym_tp_viscous_closure`] with the temperatures of the domain walls.
#[allow(clippy::too_many_arguments)]
fn assemble_axisym_viscous_with_walls<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    solid_thermal: Option<&SolidWallThermal>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
    interface_closure: Option<AxisymInterfaceClosure>,
    walls: Option<&WallFaceTemperatures>,
    bufs: &mut AxisymPorousSoaBuffers,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let n_tot = mesh.n_cells_total();
    let nx_tot = ni + 2 * ng;
    let ny_tot = nj + 2 * ng;

    bufs.ensure_size(n_tot, nx_tot, ny_tot);
    bufs.populate_axis_coords(mesh);
    if let (Some(ic), Some(p)) = (interface_closure, por) {
        bufs.populate_interface_geometry(mesh, p, ic);
    }

    let pad = ng.min(2);
    let gpad = if ng >= 2 { 1 } else { 0 };

    let is_solid = |c: usize| mask.is_some_and(|m| m.solid[c]);

    let uniform_wall_transport = match solid_thermal {
        Some(SolidWallThermal::Isothermal(t_wall)) => {
            assert!(
                *t_wall > 0.0 && t_wall.is_finite(),
                "SolidWallThermal::Isothermal temperature must be positive and finite, got {t_wall}"
            );
            let mu_w = visc.mu(*t_wall);
            let kappa_w = thermal_conductivity_cp(mu_w, eos.cp(*t_wall), pr);
            Some((*t_wall, mu_w, kappa_w))
        }
        _ => None,
    };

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
        let width_x = &bufs.width_x;
        let width_y = &bufs.width_y;
        let adj_solid = &bufs.adj_solid;

        let avg_tan = |c0: usize, c1: usize, g: &[f64]| -> f64 {
            match (has_grad[c0] != 0, has_grad[c1] != 0) {
                (true, true) => 0.5 * (g[c0] + g[c1]),
                (true, false) => g[c0],
                (false, true) => g[c1],
                (false, false) => 0.0,
            }
        };

        // Resolve solid-neighbour effective (ux_nb, ur_nb, mu_nb, k_nb, dt_dn_f)
        // when `solid_thermal` is `Some(st)` and `c_nb` is solid.
        let resolve_solid_nb = |c_fl: usize,
                                c_nb: usize,
                                st: &SolidWallThermal,
                                inv_h_face: f64,
                                w_fluid: f64,
                                nb_is_lo: bool|
         -> (f64, f64, f64, f64, f64) {
            match st {
                SolidWallThermal::Adiabatic => (0.0, 0.0, mu_v[c_fl], k_v[c_fl], 0.0),
                SolidWallThermal::MovingAdiabatic => (ux[c_nb], ur[c_nb], mu_v[c_fl], k_v[c_fl], 0.0),
                SolidWallThermal::Isothermal(_) | SolidWallThermal::Field(_) => {
                    let (t_wall, mu_w, k_w) = if let Some(pair) = uniform_wall_transport {
                        pair
                    } else {
                        let tw = st.wall_temperature(c_nb).unwrap();
                        assert!(
                            tw > 0.0 && tw.is_finite(),
                            "SolidWallThermal::Field temperature at cell {c_nb} must be positive and finite, got {tw}"
                        );
                        let mw = visc.mu(tw);
                        let kw = thermal_conductivity_cp(mw, eos.cp(tw), pr);
                        (tw, mw, kw)
                    };
                    // 2nd-order face-centered wall-gradient mirror:
                    //   T_face = T_wall at distance 0.5 * w_fluid from c_fl.
                    // Safe for arbitrary T_fluid / T_wall >> 2 without forming
                    // or storing a negative ghost temperature.
                    let dt_dn = if nb_is_lo {
                        2.0 * (temp[c_fl] - t_wall) / w_fluid
                    } else {
                        2.0 * (t_wall - temp[c_fl]) / w_fluid
                    };
                    (ux[c_nb], ur[c_nb], mu_w, k_w, dt_dn)
                }
                SolidWallThermal::RadiativeEquilibrium { .. } => {
                    let dt_dn = if nb_is_lo {
                        (temp[c_fl] - temp[c_nb]) * inv_h_face
                    } else {
                        (temp[c_nb] - temp[c_fl]) * inv_h_face
                    };
                    (ux[c_nb], ur[c_nb], mu_v[c_nb], k_v[c_nb], dt_dn)
                }
            }
        };

        // Temperature, viscosity and conductivity that cell `nb` has in the flux through the
        // face that it shares with cell `c`, at distance `h` from centre to centre.
        let domain_side = |c: usize, nb: usize, at_edge: bool, h: f64, width: f64| -> [f64; 3] {
            let t_wall = walls.filter(|_| at_edge).and_then(|w| w.get(c, nb, &state.u[nb]));
            match t_wall {
                Some(tw) => {
                    let (mu, kappa) = wall_transport(eos, visc, pr, tw);
                    [temp[c] - (2.0 * h / width) * (temp[c] - tw), mu, kappa]
                }
                None => [temp[nb], mu_v[nb], k_v[nb]],
            }
        };

        // Axial face flux: F_x = f_eps * (0, tau_xx, tau_xr, 0, tau_xx*ux + tau_xr*ur - q_x)
        let axial_flux = |cl: usize,
                          cr: usize,
                          dx_f: f64,
                          w_lo: f64,
                          w_hi: f64,
                          nb_is_lo: bool,
                          [t_nb, mu_nb, k_nb]: [f64; 3]|
         -> ConsVar {
            let inv_dx_f = 1.0 / dx_f;
            let r_f = 0.5 * (r_v[cl] + r_v[cr]);

            let c_nb = if nb_is_lo { cl } else { cr };
            let c_fl = if nb_is_lo { cr } else { cl };
            let w_fluid = if nb_is_lo { w_hi } else { w_lo };
            let (t_lo, t_hi) = if nb_is_lo { (t_nb, temp[c_fl]) } else { (temp[c_fl], t_nb) };

            let (f_eps, mu, k_th, ux_f, ur_f, dux_dx_f, dur_dx_f, dt_dx_f, dux_dr_f, dur_dr_f) =
                if let Some(st) = solid_thermal.filter(|_| is_solid(c_nb)) {
                    let (ux_nb, ur_nb, mu_nb, k_nb, dt_dx) =
                        resolve_solid_nb(c_fl, c_nb, st, inv_dx_f, w_fluid, nb_is_lo);
                    let (ux_l, ux_r) = if nb_is_lo {
                        (ux_nb, ux[c_fl])
                    } else {
                        (ux[c_fl], ux_nb)
                    };
                    let (ur_l, ur_r) = if nb_is_lo {
                        (ur_nb, ur[c_fl])
                    } else {
                        (ur[c_fl], ur_nb)
                    };
                    let (g_ux_dr, g_ur_dr) = if has_grad[c_fl] != 0 {
                        (dux_dr[c_fl], dur_dr[c_fl])
                    } else {
                        (0.0, 0.0)
                    };
                    (
                        face_scale(eps_v[cl], eps_v[cr]),
                        0.5 * (mu_v[c_fl] + mu_nb),
                        0.5 * (k_v[c_fl] + k_nb),
                        0.5 * (ux_l + ux_r),
                        0.5 * (ur_l + ur_r),
                        (ux_r - ux_l) * inv_dx_f,
                        (ur_r - ur_l) * inv_dx_f,
                        dt_dx,
                        g_ux_dr,
                        g_ur_dr,
                    )
                } else if let Some(ic) = interface_closure {
                    let lo_solid = (1.0 - eps_v[cl]) >= ic.phi_threshold;
                    let hi_solid = (1.0 - eps_v[cr]) >= ic.phi_threshold;
                    if lo_solid != hi_solid {
                        let (c_s, c_f, wf) = if lo_solid {
                            (cl, cr, w_hi)
                        } else {
                            (cr, cl, w_lo)
                        };
                        let d_frac = ic.subcell_distance_frac(eps_v[cl], eps_v[cr]);
                        let inv_d_eff = 1.0 / (d_frac * wf);
                        let np = if ic.normal_projection {
                            bufs.face_normal_proj(cl, cr, 0)
                        } else {
                            1.0
                        };
                        let (g_ux_dr, g_ur_dr) = if has_grad[c_f] != 0 {
                            (dux_dr[c_f], dur_dr[c_f])
                        } else {
                            (0.0, 0.0)
                        };
                        (
                            np,
                            0.5 * (mu_v[c_fl] + mu_nb),
                            0.5 * (k_v[c_fl] + k_nb),
                            ux[c_s],
                            ur[c_s],
                            (ux[cr] - ux[cl]) * inv_d_eff,
                            (ur[cr] - ur[cl]) * inv_d_eff,
                            (t_hi - t_lo) * inv_d_eff,
                            g_ux_dr,
                            g_ur_dr,
                        )
                    } else {
                        let fe = if !lo_solid && (adj_solid[cl] != 0 || adj_solid[cr] != 0) {
                            1.0
                        } else {
                            0.5 * (eps_v[cl] + eps_v[cr])
                        };
                        (
                            fe,
                            0.5 * (mu_v[c_fl] + mu_nb),
                            0.5 * (k_v[c_fl] + k_nb),
                            0.5 * (ux[cl] + ux[cr]),
                            0.5 * (ur[cl] + ur[cr]),
                            (ux[cr] - ux[cl]) * inv_dx_f,
                            (ur[cr] - ur[cl]) * inv_dx_f,
                            (t_hi - t_lo) * inv_dx_f,
                            avg_tan(cl, cr, dux_dr),
                            avg_tan(cl, cr, dur_dr),
                        )
                    }
                } else {
                    (
                        face_scale(eps_v[cl], eps_v[cr]),
                        0.5 * (mu_v[c_fl] + mu_nb),
                        0.5 * (k_v[c_fl] + k_nb),
                        0.5 * (ux[cl] + ux[cr]),
                        0.5 * (ur[cl] + ur[cr]),
                        (ux[cr] - ux[cl]) * inv_dx_f,
                        (ur[cr] - ur[cl]) * inv_dx_f,
                        (t_hi - t_lo) * inv_dx_f,
                        avg_tan(cl, cr, dux_dr),
                        avg_tan(cl, cr, dur_dr),
                    )
                };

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
        let radial_flux = |cb: usize,
                           ct: usize,
                           r_face: f64,
                           dy_f: f64,
                           w_lo: f64,
                           w_hi: f64,
                           nb_is_lo: bool,
                           [t_nb, mu_nb, k_nb]: [f64; 3]|
         -> ConsVar {
            if r_face <= 1e-15 {
                return ConsVar::ZERO;
            }
            let inv_dy_f = 1.0 / dy_f;

            let c_nb = if nb_is_lo { cb } else { ct };
            let c_fl = if nb_is_lo { ct } else { cb };
            let w_fluid = if nb_is_lo { w_hi } else { w_lo };
            let (t_lo, t_hi) = if nb_is_lo { (t_nb, temp[c_fl]) } else { (temp[c_fl], t_nb) };

            let (f_eps, mu, k_th, ux_f, ur_f, dux_dr_f, dur_dr_f, dt_dr_f, dux_dx_f, dur_dx_f) =
                if let Some(st) = solid_thermal.filter(|_| is_solid(c_nb)) {
                    let (ux_nb, ur_nb, mu_nb, k_nb, dt_dr) =
                        resolve_solid_nb(c_fl, c_nb, st, inv_dy_f, w_fluid, nb_is_lo);
                    let (ux_b, ux_t) = if nb_is_lo {
                        (ux_nb, ux[c_fl])
                    } else {
                        (ux[c_fl], ux_nb)
                    };
                    let (ur_b, ur_t) = if nb_is_lo {
                        (ur_nb, ur[c_fl])
                    } else {
                        (ur[c_fl], ur_nb)
                    };
                    let (g_ux_dx, g_ur_dx) = if has_grad[c_fl] != 0 {
                        (dux_dx[c_fl], dur_dx[c_fl])
                    } else {
                        (0.0, 0.0)
                    };
                    (
                        face_scale(eps_v[cb], eps_v[ct]),
                        0.5 * (mu_v[c_fl] + mu_nb),
                        0.5 * (k_v[c_fl] + k_nb),
                        0.5 * (ux_b + ux_t),
                        0.5 * (ur_b + ur_t),
                        (ux_t - ux_b) * inv_dy_f,
                        (ur_t - ur_b) * inv_dy_f,
                        dt_dr,
                        g_ux_dx,
                        g_ur_dx,
                    )
                } else if let Some(ic) = interface_closure {
                    let lo_solid = (1.0 - eps_v[cb]) >= ic.phi_threshold;
                    let hi_solid = (1.0 - eps_v[ct]) >= ic.phi_threshold;
                    if lo_solid != hi_solid {
                        let (c_s, c_f, wf) = if lo_solid {
                            (cb, ct, w_hi)
                        } else {
                            (ct, cb, w_lo)
                        };
                        let d_frac = ic.subcell_distance_frac(eps_v[cb], eps_v[ct]);
                        let inv_d_eff = 1.0 / (d_frac * wf);
                        let np = if ic.normal_projection {
                            bufs.face_normal_proj(cb, ct, 1)
                        } else {
                            1.0
                        };
                        let (g_ux_dx, g_ur_dx) = if has_grad[c_f] != 0 {
                            (dux_dx[c_f], dur_dx[c_f])
                        } else {
                            (0.0, 0.0)
                        };
                        (
                            np,
                            0.5 * (mu_v[c_fl] + mu_nb),
                            0.5 * (k_v[c_fl] + k_nb),
                            ux[c_s],
                            ur[c_s],
                            (ux[ct] - ux[cb]) * inv_d_eff,
                            (ur[ct] - ur[cb]) * inv_d_eff,
                            (t_hi - t_lo) * inv_d_eff,
                            g_ux_dx,
                            g_ur_dx,
                        )
                    } else {
                        let fe = if !lo_solid && (adj_solid[cb] != 0 || adj_solid[ct] != 0) {
                            1.0
                        } else {
                            0.5 * (eps_v[cb] + eps_v[ct])
                        };
                        (
                            fe,
                            0.5 * (mu_v[c_fl] + mu_nb),
                            0.5 * (k_v[c_fl] + k_nb),
                            0.5 * (ux[cb] + ux[ct]),
                            0.5 * (ur[cb] + ur[ct]),
                            (ux[ct] - ux[cb]) * inv_dy_f,
                            (ur[ct] - ur[cb]) * inv_dy_f,
                            (t_hi - t_lo) * inv_dy_f,
                            avg_tan(cb, ct, dux_dx),
                            avg_tan(cb, ct, dur_dx),
                        )
                    }
                } else {
                    (
                        face_scale(eps_v[cb], eps_v[ct]),
                        0.5 * (mu_v[c_fl] + mu_nb),
                        0.5 * (k_v[c_fl] + k_nb),
                        0.5 * (ux[cb] + ux[ct]),
                        0.5 * (ur[cb] + ur[ct]),
                        (ux[ct] - ux[cb]) * inv_dy_f,
                        (ur[ct] - ur[cb]) * inv_dy_f,
                        (t_hi - t_lo) * inv_dy_f,
                        avg_tan(cb, ct, dux_dx),
                        avg_tan(cb, ct, dur_dx),
                    )
                };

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
            let dy_lo_w = width_y[jr - 1];
            let dy_hi_w = width_y[jr + 1];
            let r_m = coord_y[jr];
            let r_lo = (r_m - 0.5 * dy_j).max(0.0);
            let r_hi = r_m + 0.5 * dy_j;
            let dy_lo = coord_y[jr] - coord_y[jr - 1];
            let dy_hi = coord_y[jr + 1] - coord_y[jr];
            let inv_rdy = 1.0 / (r_m * dy_j);

            for i in 0..ni {
                let ir = i + ng;
                let c = mesh.idx_raw(ir, jr, kr);
                if is_solid(c) {
                    continue;
                }
                let dx_i = mesh.spacing(0, i);
                let dx_lo_w = width_x[ir - 1];
                let dx_hi_w = width_x[ir + 1];
                let dx_lo = coord_x[ir] - coord_x[ir - 1];
                let dx_hi = coord_x[ir + 1] - coord_x[ir];
                let inv_dx = 1.0 / dx_i;

                let cmx = mesh.idx_raw(ir - 1, jr, kr);
                let cpx = mesh.idx_raw(ir + 1, jr, kr);
                let cmy = mesh.idx_raw(ir, jr - 1, kr);
                let cpy = mesh.idx_raw(ir, jr + 1, kr);

                let side_x_lo = domain_side(c, cmx, i == 0, dx_lo, dx_i);
                let side_x_hi = domain_side(c, cpx, i + 1 == ni, dx_hi, dx_i);
                let side_r_lo = domain_side(c, cmy, j == 0, dy_lo, dy_j);
                let side_r_hi = domain_side(c, cpy, j + 1 == nj, dy_hi, dy_j);
                let fx_lo = axial_flux(cmx, c, dx_lo, dx_lo_w, dx_i, true, side_x_lo);
                let fx_hi = axial_flux(c, cpx, dx_hi, dx_i, dx_hi_w, false, side_x_hi);
                let fr_lo = radial_flux(cmy, c, r_lo, dy_lo, dy_lo_w, dy_j, true, side_r_lo);
                let fr_hi = radial_flux(c, cpy, r_hi, dy_hi, dy_j, dy_hi_w, false, side_r_hi);

                state.rhs[c].rho_u += (fx_hi.rho_u - fx_lo.rho_u) * inv_dx
                    + (r_hi * fr_hi.rho_u - r_lo * fr_lo.rho_u) * inv_rdy;
                state.rhs[c].rho_v += (fx_hi.rho_v - fx_lo.rho_v) * inv_dx
                    + (r_hi * fr_hi.rho_v - r_lo * fr_lo.rho_v) * inv_rdy;
                state.rhs[c].rho_e += (fx_hi.rho_e - fx_lo.rho_e) * inv_dx
                    + (r_hi * fr_hi.rho_e - r_lo * fr_lo.rho_e) * inv_rdy;

                // Cylindrical hoop-stress source: -f_eps * tau_tt / r_m, with f_eps as at the faces of a uniform body.
                if r_m > 1e-15 {
                    let ur_over_r = ur[c] / r_m;
                    let div_u = dux_dx[c] + dur_dr[c] + ur_over_r;
                    let tau_tt = 2.0 * mu_v[c] * ur_over_r - (2.0 / 3.0) * mu_v[c] * div_u;
                    let f_eps_cell = match interface_closure {
                        Some(_) => eps_v[c],
                        None => face_scale(eps_v[c], eps_v[c]),
                    };
                    state.rhs[c].rho_v -= f_eps_cell * tau_tt / r_m;
                }
            }
        }
    }
}

/// Pure-reference core of [`axisym_tp_viscous_system`] and
/// [`axisym_porous_viscous_system`] with explicit [`SolidWallThermal`] wall
/// policy (delegates to [`assemble_axisym_tp_viscous_closure`] with
/// `interface_closure = None`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_axisym_tp_viscous_thermal<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    solid_thermal: Option<&SolidWallThermal>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
    bufs: &mut AxisymPorousSoaBuffers,
) {
    assemble_axisym_tp_viscous_closure(
        mesh,
        state,
        por,
        mask,
        solid_thermal,
        eos,
        visc,
        pr,
        scaling,
        None,
        bufs,
    );
}

/// Pure-reference core of [`axisym_tp_viscous_system`] and
/// [`axisym_porous_viscous_system`] without an explicit [`SolidWallThermal`]
/// override (delegates to [`assemble_axisym_tp_viscous_thermal`] with
/// `solid_thermal = None`).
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
    assemble_axisym_tp_viscous_thermal(
        mesh, state, por, mask, None, eos, visc, pr, scaling, bufs,
    );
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
/// optional [`SolidMask`] from [`FieldRegistry`], optional [`SolidWallThermal`]
/// resource for immersed-boundary wall faces, equation of state and
/// transport properties from [`EosResource`], [`Viscosity`], and optional
/// [`Prandtl`] (defaulting to [`Prandtl::AIR`]), scaling mode from
/// [`AxisymPorousViscousConfig`], and reuses [`AxisymPorousSoaBuffers`] with
/// zero per-step heap allocations.
///
/// The flux at a domain wall with a temperature in [`WallFaceTemperatures`] follows from
/// that temperature instead of the ghost cell.
#[allow(clippy::too_many_arguments)]
pub fn axisym_porous_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solid_thermal: Option<Res<SolidWallThermal>>,
    cfg: Res<AxisymPorousViscousConfig>,
    mut walls: Option<ResMut<WallFaceTemperatures>>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    if let Some(walls) = walls.as_deref_mut() {
        walls.apply(&state.u);
    }
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    assemble_axisym_viscous_with_walls(
        &*mesh,
        &mut state,
        por.as_deref(),
        mask.as_deref(),
        solid_thermal.as_deref(),
        eos.0.as_ref(),
        &visc,
        pr,
        Some(cfg.scaling),
        cfg.interface_closure,
        walls.as_deref(),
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
/// respecting [`SolidMask`] and optional [`SolidWallThermal`]). Reuses
/// [`AxisymPorousSoaBuffers`] with zero per-stage heap allocations when
/// registered (automatically ensured by [`AxisymPorousPlugin`]).
///
/// The flux at a domain wall with a temperature in [`WallFaceTemperatures`] follows from
/// that temperature instead of the ghost cell.
#[allow(clippy::too_many_arguments)]
pub fn axisym_tp_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solid_thermal: Option<Res<SolidWallThermal>>,
    cfg: Res<AxisymViscousConfig>,
    mut walls: Option<ResMut<WallFaceTemperatures>>,
    mut bufs: Option<ResMut<AxisymPorousSoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    if let Some(walls) = walls.as_deref_mut() {
        walls.apply(&state.u);
    }
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    if let Some(ref mut shared_bufs) = bufs {
        assemble_axisym_viscous_with_walls(
            &*mesh,
            &mut state,
            por.as_deref(),
            mask.as_deref(),
            solid_thermal.as_deref(),
            eos.0.as_ref(),
            &visc,
            pr,
            cfg.scaling,
            cfg.interface_closure,
            walls.as_deref(),
            shared_bufs,
        );
    } else {
        let mut local_bufs = AxisymPorousSoaBuffers::default();
        assemble_axisym_viscous_with_walls(
            &*mesh,
            &mut state,
            por.as_deref(),
            mask.as_deref(),
            solid_thermal.as_deref(),
            eos.0.as_ref(),
            &visc,
            pr,
            cfg.scaling,
            cfg.interface_closure,
            walls.as_deref(),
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
    smallest_viscous_dt(mesh, state, por, mask, eos, visc, pr, cfg, |_, _| ())
}

/// [`axisym_tp_viscous_cfl_dt`], which also tells `store` the limit of each cell.
#[allow(clippy::too_many_arguments)]
fn smallest_viscous_dt<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    cfg: &AxisymViscousConfig,
    mut store: impl FnMut(usize, f64),
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut dt_diff = f64::MAX;
    for k in 0..nk {
        let kr = k + ng;
        for j in 0..nj {
            let jr = j + ng;
            let dy_j = mesh.spacing(1, j);
            for i in 0..ni {
                let ir = i + ng;
                let c = mesh.idx_raw(ir, jr, kr);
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
                let nu_base = (mu / prm.rho.max(RHO_FLOOR_CFL)) * (gamma / pr.0).max(4.0 / 3.0);
                if nu_base <= 1e-30 {
                    continue;
                }
                let dx_i = mesh.spacing(0, i);
                if let (Some(ic), Some(p)) = (cfg.interface_closure, por) {
                    let c_solid = (1.0 - e) >= ic.phi_threshold;
                    let (g_x, g_r) = if ng >= 1 {
                        let c_pos = mesh.cell_centroid(c);
                        let cmx = mesh.idx_raw(ir - 1, jr, kr);
                        let cpx = mesh.idx_raw(ir + 1, jr, kr);
                        let cmy = mesh.idx_raw(ir, jr - 1, kr);
                        let cpy = mesh.idx_raw(ir, jr + 1, kr);
                        let face_g = |c_nb: usize, axis: usize, w_c: f64| -> f64 {
                            let e_nb = p.eps[c_nb].max(EPS_FLOOR);
                            let nb_solid = (1.0 - e_nb) >= ic.phi_threshold;
                            let h_f = (mesh.cell_centroid(c_nb)[axis] - c_pos[axis])
                                .abs()
                                .max(1e-30);
                            if c_solid != nb_solid {
                                let w_nb = (2.0 * h_f - w_c).max(1e-30);
                                let w_fl = if c_solid { w_nb } else { w_c };
                                let d_frac = ic.subcell_distance_frac(e, e_nb);
                                1.0 / (d_frac * w_fl * w_c)
                            } else if c_solid {
                                0.5 * (e + e_nb) / (h_f * w_c)
                            } else {
                                1.0 / (h_f * w_c)
                            }
                        };
                        let gx = face_g(cmx, 0, dx_i) + face_g(cpx, 0, dx_i);
                        let r_m = c_pos[1];
                        let r_lo = (r_m - 0.5 * dy_j).max(0.0);
                        let r_hi = r_m + 0.5 * dy_j;
                        let gr_lo = if r_lo > 1e-15 {
                            face_g(cmy, 1, dy_j)
                        } else {
                            0.0
                        };
                        let gr_hi = face_g(cpy, 1, dy_j);
                        let gr = if r_m > 1e-15 {
                            (r_lo / r_m) * gr_lo + (r_hi / r_m) * gr_hi
                        } else {
                            gr_lo + gr_hi
                        };
                        (gx, gr)
                    } else {
                        (2.0 / (dx_i * dx_i), 2.0 / (dy_j * dy_j))
                    };
                    let diff_rate = (nu_base / e) * (g_x + g_r);
                    if diff_rate > 1e-30 && diff_rate.is_finite() {
                        store(c, cfg.cfl / diff_rate);
                        dt_diff = dt_diff.min(cfg.cfl / diff_rate);
                    }
                } else {
                    let scale_e = match cfg.scaling {
                        Some(ViscousPorosityScaling::InterfaceAware) => (1.0 / e).min(4.0),
                        _ => 1.0,
                    };
                    let nu_eff = scale_e * nu_base;
                    if nu_eff > 1e-30 {
                        let h2 = dx_i.min(dy_j).powi(2);
                        store(c, cfg.cfl * 0.25 * h2 / nu_eff);
                        dt_diff = dt_diff.min(cfg.cfl * 0.25 * h2 / nu_eff);
                    }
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
    mut precond: Option<ResMut<QuasiSteadySoaBuffers>>,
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
    let mut dt_diff = smallest_viscous_dt(
        &*mesh,
        &state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
        &visc,
        pr,
        &cfg,
        |c, dt| {
            if let Some(precond) = precond.as_deref_mut() {
                precond.limit_diffusion(c, dt);
            }
        },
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

/// Pure-reference phase 1 of [`axisym_lts_cfl_system`] with optional
/// [`AxisymInterfaceClosure`]: computes the combined inviscid + face-weighted
/// cylindrical viscous/conductive local pseudo-timestep `Δτ_c` on every
/// non-solid owned cell and stores it in `bufs.lts_scale[c]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_axisym_lts_local_dt_with_closure<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
    interface_closure: Option<AxisymInterfaceClosure>,
    cfl_inv: f64,
    cfl_visc: f64,
    bufs: &mut AxisymPorousSoaBuffers,
) -> (f64, f64) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let n_tot = mesh.n_cells_total();
    let nx_tot = ni + 2 * ng;
    let ny_tot = nj + 2 * ng;

    bufs.ensure_size(n_tot, nx_tot, ny_tot);
    bufs.lts_scale[..n_tot].fill(0.0);
    bufs.populate_axis_coords(mesh);
    if let (Some(ic), Some(p)) = (interface_closure, por) {
        bufs.populate_interface_geometry(mesh, p, ic);
    }

    let inv_cfl_inv = 1.0 / cfl_inv.max(1e-6);
    let inv_cfl_visc = 1.0 / cfl_visc.max(1e-6);
    let face_scale = |el: f64, er: f64| -> f64 {
        match scaling {
            Some(sc) => face_viscous_factor(el, er, sc),
            None => 1.0,
        }
    };

    // Populate local dt on owned cells AND the 1st ghost ring (when ng >= 2)
    // so allocation-free neighbor-ratio LTS smoothing is bit-exact across MPI
    // subdomain cuts without extra halo communication. Global (dt_min, dt_max)
    // reductions still range strictly over owned cells.
    let gpad = usize::from(ng >= 2);
    let mut dt_min = f64::MAX;
    let mut dt_max = 0.0_f64;

    for k in 0..nk {
        let kr = k + ng;
        let inv_dz = if nk > 1 {
            1.0 / mesh.spacing(2, k)
        } else {
            0.0
        };
        for jr in (ng - gpad)..(ng + nj + gpad) {
            let j_owned = jr >= ng && jr < ng + nj;
            let dy_j = bufs.width_y[jr].max(1e-30);
            let inv_dy = 1.0 / dy_j;
            let inv_dy2 = inv_dy * inv_dy;
            let r_m = bufs.coord_y[jr];
            let r_lo = (r_m - 0.5 * dy_j).max(0.0);
            let r_hi = r_m + 0.5 * dy_j;
            for ir in (ng - gpad)..(ng + ni + gpad) {
                let is_owned = j_owned && ir >= ng && ir < ng + ni;
                let c = mesh.idx_raw(ir, jr, kr);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let e = por.map_or(1.0, |p| p.eps[c].max(EPS_FLOOR));
                let u_intr = state.u[c] * (1.0 / e);
                if u_intr.rho <= RHO_FLOOR || !u_intr.rho.is_finite() {
                    continue;
                }

                let prm = eos.cons_to_prim(&u_intr);
                let a = eos.sound_speed(&u_intr).max(0.0);
                let dx_i = bufs.width_x[ir].max(1e-30);
                let inv_dx = 1.0 / dx_i;
                let inv_dx2 = inv_dx * inv_dx;

                let (eps_mx, eps_px, eps_my, eps_py) = if let Some(p) = por {
                    if ng >= 1 {
                        let cmx = mesh.idx_raw(ir - 1, jr, kr);
                        let cpx = mesh.idx_raw(ir + 1, jr, kr);
                        let cmy = mesh.idx_raw(ir, jr - 1, kr);
                        let cpy = mesh.idx_raw(ir, jr + 1, kr);
                        (
                            p.eps[cmx].max(EPS_FLOOR),
                            p.eps[cpx].max(EPS_FLOOR),
                            p.eps[cmy].max(EPS_FLOOR),
                            p.eps[cpy].max(EPS_FLOOR),
                        )
                    } else {
                        (e, e, e, e)
                    }
                } else {
                    (1.0, 1.0, 1.0, 1.0)
                };

                // Weight inviscid CFL rate by face-to-cell porosity ratio so
                // sharp impermeable-limit interfaces (eps_nb >> eps_c) remain
                // strictly stable in the low-porosity interface cell while
                // leaving uniform regions unaffected (ratio == 1).
                let inv_e_x = ((0.5 * (eps_mx + e)).max(0.5 * (e + eps_px)) / e).max(1.0);
                let inv_e_r = ((0.5 * (eps_my + e)).max(0.5 * (e + eps_py)) / e).max(1.0);
                let mut inv_rate =
                    inv_e_x * (prm.u.abs() + a) * inv_dx + inv_e_r * (prm.v.abs() + a) * inv_dy;
                if nk > 1 {
                    inv_rate += (prm.w.abs() + a) * inv_dz;
                }

                let t = prm.t.max(TEMP_FLOOR);
                let mu = visc.mu(t);
                let gamma = eos.gamma_state(&u_intr);
                let nu_eff =
                    (mu / prm.rho.max(RHO_FLOOR_CFL)) * (gamma / pr.0).max(4.0 / 3.0);

                let (g_x, g_r) = if let (Some(ic), Some(_)) = (interface_closure, por) {
                    if ng >= 1 {
                        let cmx = mesh.idx_raw(ir - 1, jr, kr);
                        let cpx = mesh.idx_raw(ir + 1, jr, kr);
                        let cmy = mesh.idx_raw(ir, jr - 1, kr);
                        let cpy = mesh.idx_raw(ir, jr + 1, kr);
                        let closure_g = |cl: usize,
                                         cr: usize,
                                         el: f64,
                                         er: f64,
                                         h_f: f64,
                                         w_lo: f64,
                                         w_hi: f64,
                                         w_c: f64,
                                         axis: usize|
                         -> f64 {
                            let lo_s = (1.0 - el) >= ic.phi_threshold;
                            let hi_s = (1.0 - er) >= ic.phi_threshold;
                            if lo_s != hi_s {
                                let wf = if lo_s { w_hi } else { w_lo };
                                let d_frac = ic.subcell_distance_frac(el, er);
                                let np = if ic.normal_projection {
                                    bufs.face_normal_proj(cl, cr, axis)
                                } else {
                                    1.0
                                };
                                np / (d_frac * wf * w_c)
                            } else {
                                let fe =
                                    if !lo_s && (bufs.adj_solid[cl] != 0 || bufs.adj_solid[cr] != 0)
                                    {
                                        1.0
                                    } else {
                                        0.5 * (el + er)
                                    };
                                fe / (h_f * w_c)
                            }
                        };
                        let dx_lo = bufs.coord_x[ir] - bufs.coord_x[ir - 1];
                        let dx_hi = bufs.coord_x[ir + 1] - bufs.coord_x[ir];
                        let dy_lo = bufs.coord_y[jr] - bufs.coord_y[jr - 1];
                        let dy_hi = bufs.coord_y[jr + 1] - bufs.coord_y[jr];
                        let gx = closure_g(
                            cmx,
                            c,
                            eps_mx,
                            e,
                            dx_lo,
                            bufs.width_x[ir - 1],
                            dx_i,
                            dx_i,
                            0,
                        ) + closure_g(
                            c,
                            cpx,
                            e,
                            eps_px,
                            dx_hi,
                            dx_i,
                            bufs.width_x[ir + 1],
                            dx_i,
                            0,
                        );
                        let gr_lo = if r_lo > 1e-15 {
                            closure_g(
                                cmy,
                                c,
                                eps_my,
                                e,
                                dy_lo,
                                bufs.width_y[jr - 1],
                                dy_j,
                                dy_j,
                                1,
                            )
                        } else {
                            0.0
                        };
                        let gr_hi = closure_g(
                            c,
                            cpy,
                            e,
                            eps_py,
                            dy_hi,
                            dy_j,
                            bufs.width_y[jr + 1],
                            dy_j,
                            1,
                        );
                        let gr = if r_m > 1e-15 {
                            (r_lo / r_m) * gr_lo + (r_hi / r_m) * gr_hi + e / (r_m * r_m)
                        } else {
                            gr_lo + gr_hi
                        };
                        (gx, gr)
                    } else {
                        let f_cell = face_scale(e, e);
                        let gx = 2.0 * f_cell * inv_dx2;
                        let gr = if r_m > 1e-15 {
                            2.0 * f_cell * inv_dy2 + f_cell / (r_m * r_m)
                        } else {
                            2.0 * f_cell * inv_dy2
                        };
                        (gx, gr)
                    }
                } else {
                    let f_x_lo = face_scale(eps_mx, e);
                    let f_x_hi = face_scale(e, eps_px);
                    let f_r_lo = if r_lo > 1e-15 {
                        face_scale(eps_my, e)
                    } else {
                        0.0
                    };
                    let f_r_hi = face_scale(e, eps_py);
                    let f_cell = face_scale(e, e);

                    let gx = (f_x_lo + f_x_hi) * inv_dx2;
                    let gr = if r_m > 1e-15 {
                        ((r_lo / r_m) * f_r_lo + (r_hi / r_m) * f_r_hi) * inv_dy2
                            + f_cell / (r_m * r_m)
                    } else {
                        (f_r_lo + f_r_hi) * inv_dy2
                    };
                    (gx, gr)
                };
                let diff_rate = (nu_eff / e) * (g_x + g_r);

                let total_rate = inv_rate * inv_cfl_inv + diff_rate * inv_cfl_visc;
                if total_rate > 1e-30 && total_rate.is_finite() {
                    let dt_c = 1.0 / total_rate;
                    bufs.lts_scale[c] = dt_c;
                    if is_owned {
                        if dt_c < dt_min {
                            dt_min = dt_c;
                        }
                        if dt_c > dt_max {
                            dt_max = dt_c;
                        }
                    }
                }
            }
        }
    }

    (dt_min, dt_max)
}

/// Pure-reference phase 1 of [`axisym_lts_cfl_system`]: computes the combined
/// inviscid + face-weighted cylindrical viscous/conductive local pseudo-timestep
/// `Δτ_c` on every non-solid owned cell and stores it in `bufs.lts_scale[c]`
/// (delegates to [`compute_axisym_lts_local_dt_with_closure`] with
/// `interface_closure = None`).
#[allow(clippy::too_many_arguments)]
pub fn compute_axisym_lts_local_dt<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: Option<&PorosityField>,
    mask: Option<&SolidMask>,
    eos: &dyn Eos,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: Option<ViscousPorosityScaling>,
    cfl_inv: f64,
    cfl_visc: f64,
    bufs: &mut AxisymPorousSoaBuffers,
) -> (f64, f64) {
    compute_axisym_lts_local_dt_with_closure(
        mesh, state, por, mask, eos, visc, pr, scaling, None, cfl_inv, cfl_visc, bufs,
    )
}

/// Pure-reference phase 2 of [`axisym_lts_cfl_system`]: converts raw per-cell
/// `Δτ_c` values in `bufs.lts_scale` in-place to dimensionless multipliers
/// `s_c = clamp(Δτ_c / dt_min, 1.0, max_dt_ratio)` when `enabled` is `true`,
/// or `1.0` everywhere when `enabled` is `false`.
///
/// Allocation-free and atomic-free. Returns the maximum multiplier applied on
/// this rank.
pub fn finalize_axisym_lts_scales<M: StructuredMesh>(
    mesh: &M,
    dt_min: f64,
    max_dt_ratio: f64,
    enabled: bool,
    bufs: &mut AxisymPorousSoaBuffers,
) -> f64 {
    let n_tot = mesh.n_cells_total();
    if bufs.lts_scale.len() < n_tot {
        bufs.lts_scale.resize(n_tot, 1.0);
    }
    if !enabled || !dt_min.is_finite() || dt_min <= 0.0 || dt_min == f64::MAX {
        bufs.lts_scale[..n_tot].fill(1.0);
        return 1.0;
    }

    let inv_dt_min = 1.0 / dt_min;
    let cap = max_dt_ratio.max(1.0);

    for s in &mut bufs.lts_scale[..n_tot] {
        if *s > 0.0 && s.is_finite() {
            *s = (*s * inv_dt_min).clamp(1.0, cap);
        } else {
            *s = 1.0;
        }
    }

    let [ni, nj, nk] = mesh.dims();
    let mut max_ratio = 1.0_f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let r = bufs.lts_scale[mesh.idx(i, j, k)];
                if r > max_ratio {
                    max_ratio = r;
                }
            }
        }
    }

    max_ratio
}

/// Compute local unscaled discrete PDE residual statistics `(sum_sq, max_abs, n_active)`
/// across all non-solid owned cells before any LTS scaling is applied.
///
/// Allocation-free and atomic-free.
pub fn compute_axisym_rhs_norms<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    mask: Option<&SolidMask>,
) -> (f64, f64, usize) {
    let [ni, nj, nk] = mesh.dims();
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut n_active = 0usize;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, k);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let r = state.rhs[c];
                sum_sq += r.rho * r.rho
                    + r.rho_u * r.rho_u
                    + r.rho_v * r.rho_v
                    + r.rho_w * r.rho_w
                    + r.rho_e * r.rho_e;
                let m = r
                    .rho
                    .abs()
                    .max(r.rho_u.abs())
                    .max(r.rho_v.abs())
                    .max(r.rho_w.abs())
                    .max(r.rho_e.abs());
                if m > max_abs {
                    max_abs = m;
                }
                n_active += 1;
            }
        }
    }

    (sum_sq, max_abs, n_active)
}

/// Pure-reference core of [`axisym_lts_pre_update_system`]: multiplies
/// `state.rhs[c]` by `bufs.lts_scale[c]` on every non-solid owned cell.
///
/// Allocation-free and atomic-free (each owned cell writes exclusively to its
/// own `state.rhs[c]`).
pub fn apply_axisym_lts_rhs_scale<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    mask: Option<&SolidMask>,
    bufs: &AxisymPorousSoaBuffers,
) {
    let n_tot = mesh.n_cells_total();
    if bufs.lts_scale.len() < n_tot {
        return;
    }
    let [ni, nj, nk] = mesh.dims();
    let scale = bufs.lts_scale.as_slice();
    let rhs = state.rhs.as_mut_slice();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, k);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                rhs[c] = rhs[c] * scale[c];
            }
        }
    }
}

/// `MeshScheduleSet::PreFlux` system: computes per-cell combined inviscid +
/// axisymmetric viscous/conductive pseudo-timesteps `Δτ_c` on `RkStage::First`
/// (after `Halo` and `Boundary` so neighbor porosities are MPI-synchronized),
/// sets `SolverState::dt = Δτ_min` (MPI global minimum), and populates
/// `AxisymPorousSoaBuffers::lts_scale` in place with zero per-step heap
/// allocations.
#[allow(clippy::too_many_arguments)]
pub fn axisym_lts_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Option<Res<SolverConfig>>,
    lts_cfg: Res<AxisymLtsConfig>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut solver: ResMut<SolverState>,
) {
    if solver.rk_stage != RkStage::First {
        return;
    }
    if solver_cfg.as_deref().is_some_and(|s| s.fixed_dt.is_some()) {
        let n_tot = mesh.n_cells_total();
        let [ni, nj, _] = mesh.dims();
        let ng = mesh.n_ghost();
        bufs.ensure_size(n_tot, ni + 2 * ng, nj + 2 * ng);
        bufs.lts_scale[..n_tot].fill(1.0);
        bufs.lts_max_ratio = 1.0;
        return;
    }

    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);

    let scaling = lts_cfg.scaling;

    let ramp = lts_cfg.ramp_factor(bufs.lts_step_count);
    let cfl_inv = lts_cfg
        .cfl_inv
        .unwrap_or_else(|| solver_cfg.as_deref().map_or(0.4, |s| s.cfl))
        * ramp;
    let cfl_visc = lts_cfg.cfl_visc.unwrap_or(0.4) * ramp;

    #[allow(unused_mut)]
    let (mut dt_min, mut dt_max) = compute_axisym_lts_local_dt_with_closure(
        &*mesh,
        &state,
        por.as_deref(),
        mask.as_deref(),
        eos.0.as_ref(),
        &visc,
        pr,
        scaling,
        lts_cfg.interface_closure,
        cfl_inv,
        cfl_visc,
        &mut bufs,
    );

    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            dt_min = comm_res.0.all_reduce_min_f64(dt_min);
            dt_max = -comm_res.0.all_reduce_min_f64(-dt_max);
        }
    }

    if dt_min.is_finite() && dt_min < f64::MAX && dt_min > 0.0 {
        solver.dt = dt_min;
    }

    let eff_max_ratio = lts_cfg.effective_max_dt_ratio(bufs.lts_step_count);
    #[allow(unused_mut)]
    let mut max_ratio = finalize_axisym_lts_scales(
        &*mesh,
        dt_min,
        eff_max_ratio,
        lts_cfg.enabled,
        &mut bufs,
    );

    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            max_ratio = -comm_res.0.all_reduce_min_f64(-max_ratio);
        }
    }

    bufs.lts_dt_min = if dt_min < f64::MAX { dt_min } else { 0.0 };
    bufs.lts_dt_max = dt_max;
    bufs.lts_max_ratio = max_ratio;
    bufs.lts_step_count += 1;
}

/// Pure-reference core of [`axisym_lts_clamp_porous_system`]: clamps
/// `bufs.lts_scale[c]` to `1.0` on every non-solid owned cell whose solid
/// volume fraction exceeds `phi_threshold` (`φ_c > phi_threshold`), while
/// leaving pure-fluid cells (`φ_c <= phi_threshold`) untouched.
///
/// Recomputes and returns the post-clamp maximum multiplier across all
/// non-solid owned cells (at least `1.0`).
///
/// Allocation-free and atomic-free (each owned cell writes exclusively to its
/// own `bufs.lts_scale[c]`).
pub fn clamp_axisym_lts_porous_scales<M: StructuredMesh>(
    mesh: &M,
    por: &PorosityField,
    mask: Option<&SolidMask>,
    phi_threshold: f64,
    bufs: &mut AxisymPorousSoaBuffers,
) -> f64 {
    clamp_axisym_lts_porous_interface_scales(mesh, por, mask, phi_threshold, 0, false, bufs)
}

/// Pure-reference porous + interface-ring LTS clamping: clamps
/// `bufs.lts_scale[c] = 1.0` on every non-solid cell with `φ > phi_threshold`
/// and every pure-fluid cell within `interface_rings` Chebyshev cell rings
/// (capped to the available ghost depth) of a cell with `φ > phi_threshold`.
///
/// When `include_first_ghost_ring` is `true` and `mesh.n_ghost() >= 2`, also
/// clamps the 1st ghost ring of `bufs.lts_scale` so a subsequent call to
/// [`smooth_axisym_lts_scales`] is bit-exact across MPI subdomain cuts without
/// extra halo communication.
///
/// Allocation-free and atomic-free. Returns the post-clamp maximum multiplier
/// across all non-solid owned cells (at least `1.0`).
#[allow(clippy::too_many_arguments)]
pub fn clamp_axisym_lts_porous_interface_scales<M: StructuredMesh>(
    mesh: &M,
    por: &PorosityField,
    mask: Option<&SolidMask>,
    phi_threshold: f64,
    interface_rings: usize,
    include_first_ghost_ring: bool,
    bufs: &mut AxisymPorousSoaBuffers,
) -> f64 {
    let n_tot = mesh.n_cells_total();
    if bufs.lts_scale.len() < n_tot {
        return 1.0;
    }
    let thresh = phi_threshold.max(0.0);
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let gpad = usize::from(include_first_ghost_ring && ng >= 2);
    let r_eff = interface_rings.min(ng.saturating_sub(gpad));
    let scale = bufs.lts_scale.as_mut_slice();
    let mut max_ratio = 1.0_f64;

    let cell_is_porous = |c: usize| -> bool {
        let phi_field = por.phi.get(c).copied().unwrap_or(0.0);
        let phi_eps = por.eps.get(c).map_or(0.0, |&e| 1.0 - e);
        phi_field.max(phi_eps) > thresh
    };

    for k in 0..nk {
        let kr = k + ng;
        for jr in (ng - gpad)..(ng + nj + gpad) {
            let j_owned = jr >= ng && jr < ng + nj;
            for ir in (ng - gpad)..(ng + ni + gpad) {
                let is_owned = j_owned && ir >= ng && ir < ng + ni;
                let c = mesh.idx_raw(ir, jr, kr);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let mut should_clamp = cell_is_porous(c);
                if !should_clamp && r_eff > 0 {
                    'ring: for dj in -(r_eff as isize)..=(r_eff as isize) {
                        let jn = (jr as isize + dj) as usize;
                        for di in -(r_eff as isize)..=(r_eff as isize) {
                            if di == 0 && dj == 0 {
                                continue;
                            }
                            let inb = (ir as isize + di) as usize;
                            if cell_is_porous(mesh.idx_raw(inb, jn, kr)) {
                                should_clamp = true;
                                break 'ring;
                            }
                        }
                    }
                }
                if should_clamp {
                    scale[c] = 1.0;
                } else if is_owned && scale[c] > max_ratio {
                    max_ratio = scale[c];
                }
            }
        }
    }

    max_ratio
}

/// Pure-reference allocation-free neighbor-ratio LTS smoother: bounds each
/// owned non-solid cell's `lts_scale[c]` by `max_neighbor_ratio * min_nb`,
/// where `min_nb` is the minimum `lts_scale` across its 4 orthogonal `(x, r)`
/// non-solid neighbors (reading the 1st ghost ring when `mesh.n_ghost() >= 2`
/// for exact 1/2/4-rank MPI invariance with zero extra communication).
///
/// Uses [`AxisymPorousSoaBuffers::lts_scale_scratch`] with zero heap
/// allocations and zero `f64` atomics. Returns the post-smoothing maximum
/// multiplier across all non-solid owned cells (at least `1.0`).
pub fn smooth_axisym_lts_scales<M: StructuredMesh>(
    mesh: &M,
    mask: Option<&SolidMask>,
    max_neighbor_ratio: f64,
    bufs: &mut AxisymPorousSoaBuffers,
) -> f64 {
    let n_tot = mesh.n_cells_total();
    if bufs.lts_scale.len() < n_tot || !(max_neighbor_ratio > 1.0 && max_neighbor_ratio.is_finite())
    {
        return 1.0;
    }
    if bufs.lts_scale_scratch.len() != n_tot {
        bufs.lts_scale_scratch.resize(n_tot, 1.0);
    }
    bufs.lts_scale_scratch[..n_tot].copy_from_slice(&bufs.lts_scale[..n_tot]);

    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let use_ghost = ng >= 2;
    let prev = bufs.lts_scale_scratch.as_slice();
    let scale = bufs.lts_scale.as_mut_slice();
    let mut max_ratio = 1.0_f64;

    for k in 0..nk {
        let kr = k + ng;
        for j in 0..nj {
            let jr = j + ng;
            for i in 0..ni {
                let ir = i + ng;
                let c = mesh.idx_raw(ir, jr, kr);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let mut cap = prev[c];
                if use_ghost || i > 0 {
                    let cnb = mesh.idx_raw(ir - 1, jr, kr);
                    if !mask.is_some_and(|m| m.solid[cnb]) {
                        cap = cap.min(max_neighbor_ratio * prev[cnb]);
                    }
                }
                if use_ghost || i + 1 < ni {
                    let cnb = mesh.idx_raw(ir + 1, jr, kr);
                    if !mask.is_some_and(|m| m.solid[cnb]) {
                        cap = cap.min(max_neighbor_ratio * prev[cnb]);
                    }
                }
                if use_ghost || j > 0 {
                    let cnb = mesh.idx_raw(ir, jr - 1, kr);
                    if !mask.is_some_and(|m| m.solid[cnb]) {
                        cap = cap.min(max_neighbor_ratio * prev[cnb]);
                    }
                }
                if use_ghost || j + 1 < nj {
                    let cnb = mesh.idx_raw(ir, jr + 1, kr);
                    if !mask.is_some_and(|m| m.solid[cnb]) {
                        cap = cap.min(max_neighbor_ratio * prev[cnb]);
                    }
                }
                let s = cap.max(1.0);
                scale[c] = s;
                if s > max_ratio {
                    max_ratio = s;
                }
            }
        }
    }

    max_ratio
}

/// Compute local unscaled discrete PDE residual statistics `(sum_sq, max_abs, n_porous)`
/// restricted to non-solid owned porous cells (`φ > phi_threshold`) before LTS
/// scaling is applied.
///
/// Allocation-free and atomic-free.
pub fn compute_axisym_porous_rhs_norms<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    mask: Option<&SolidMask>,
    phi_threshold: f64,
) -> (f64, f64, usize) {
    let thresh = phi_threshold.max(0.0);
    let [ni, nj, nk] = mesh.dims();
    let mut sum_sq = 0.0_f64;
    let mut max_abs = 0.0_f64;
    let mut n_porous = 0usize;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, k);
                if mask.is_some_and(|m| m.solid[c]) {
                    continue;
                }
                let phi_field = por.phi.get(c).copied().unwrap_or(0.0);
                let phi_eps = por.eps.get(c).map_or(0.0, |&e| 1.0 - e);
                if phi_field.max(phi_eps) <= thresh {
                    continue;
                }
                let r = state.rhs[c];
                sum_sq += r.rho * r.rho
                    + r.rho_u * r.rho_u
                    + r.rho_v * r.rho_v
                    + r.rho_w * r.rho_w
                    + r.rho_e * r.rho_e;
                let m = r
                    .rho
                    .abs()
                    .max(r.rho_u.abs())
                    .max(r.rho_v.abs())
                    .max(r.rho_w.abs())
                    .max(r.rho_e.abs());
                if m > max_abs {
                    max_abs = m;
                }
                n_porous += 1;
            }
        }
    }

    (sum_sq, max_abs, n_porous)
}

/// `MeshScheduleSet::PreUpdate` system (registered strictly before
/// [`AXISYM_LTS_PRE_UPDATE_LABEL`]): when [`AxisymLtsConfig::enabled`] is
/// `true`:
/// - If [`AxisymLtsConfig::clamp_porous_cells`] is `true`, clamps
///   `AxisymPorousSoaBuffers::lts_scale[c] = 1.0` on every owned porous cell
///   (`φ_c > porous_phi_threshold`) plus [`AxisymLtsConfig::porous_interface_rings`]
///   pure-fluid buffer rings so stiff point-implicit interphase operators
///   (such as [`crate::drag::DragIntegration::PointImplicit`],
///   [`crate::drag::DragIntegration::CellExactPointImplicit`], and
///   [`crate::heat::PointImplicitLtnePlugin`]) never overshoot and the
///   porous-fluid interface has no discontinuous LTS cliff.
/// - On `RkStage::First`, if [`AxisymLtsConfig::max_neighbor_ratio`] is
///   `Some(r)` (`r > 1`), applies [`smooth_axisym_lts_scales`] to bound
///   cell-to-cell `lts_scale` jumps across orthogonal neighbors while keeping
///   `lts_scale` frozen across RK stages 1–3.
/// - On `RkStage::First`, updates `AxisymPorousSoaBuffers::lts_max_ratio` to
///   the global post-clamp/post-smooth maximum (with MPI reduction under
///   `feature = "mpi-routing"`).
#[allow(clippy::too_many_arguments)]
pub fn axisym_lts_clamp_porous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    lts_cfg: Res<AxisymLtsConfig>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if !lts_cfg.enabled {
        return;
    }
    let has_smooth = lts_cfg
        .max_neighbor_ratio
        .is_some_and(|r| r > 1.0 && r.is_finite());
    if !lts_cfg.clamp_porous_cells && !has_smooth {
        return;
    }

    let mask = reg.get::<SolidMask>();
    let mut updated_max = false;
    #[allow(unused_mut)]
    let mut max_ratio = bufs.lts_max_ratio;

    if lts_cfg.clamp_porous_cells {
        if let Some(por) = reg.get::<PorosityField>() {
            max_ratio = clamp_axisym_lts_porous_interface_scales(
                &*mesh,
                &por,
                mask.as_deref(),
                lts_cfg.porous_phi_threshold,
                lts_cfg.porous_interface_rings,
                has_smooth,
                &mut bufs,
            );
            updated_max = true;
        }
    }

    if solver.rk_stage == RkStage::First {
        if let Some(r) = lts_cfg.max_neighbor_ratio.filter(|&r| r > 1.0 && r.is_finite()) {
            max_ratio = smooth_axisym_lts_scales(&*mesh, mask.as_deref(), r, &mut bufs);
            updated_max = true;
        }
        if updated_max {
            #[cfg(feature = "mpi-routing")]
            if let Some(comm_res) = comm.as_deref() {
                if comm_res.size() > 1 {
                    max_ratio = -comm_res.0.all_reduce_min_f64(-max_ratio);
                }
            }
            bufs.lts_max_ratio = max_ratio;
        }
    }
}

/// `MeshScheduleSet::PreUpdate` system: records unscaled discrete PDE residual
/// norms (`lts_rhs_l2`, `lts_rhs_linf`, and porous-region `lts_porous_rhs_l2`,
/// `lts_porous_rhs_linf`) on `RkStage::First` and, when
/// [`AxisymLtsConfig::enabled`] is `true`, scales `CfdState.rhs[c]` by the
/// frozen cell-local multiplier `bufs.lts_scale[c]` on every RK stage.
#[allow(clippy::too_many_arguments)]
pub fn axisym_lts_pre_update_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    lts_cfg: Res<AxisymLtsConfig>,
    mut bufs: ResMut<AxisymPorousSoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let mask = reg.get::<SolidMask>();

    if solver.rk_stage == RkStage::First {
        #[allow(unused_mut)]
        let (mut sum_sq, mut max_abs, mut n_active) =
            compute_axisym_rhs_norms(&*mesh, &state, mask.as_deref());

        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm.as_deref() {
            if comm_res.size() > 1 {
                sum_sq = comm_res.0.all_reduce_sum_f64(sum_sq);
                max_abs = -comm_res.0.all_reduce_min_f64(-max_abs);
                n_active = comm_res.0.all_reduce_sum_f64(n_active as f64).round() as usize;
            }
        }

        let denom = (5 * n_active.max(1)) as f64;
        bufs.lts_rhs_l2 = (sum_sq / denom).sqrt();
        bufs.lts_rhs_linf = max_abs;

        if let Some(por) = reg.get::<PorosityField>() {
            #[allow(unused_mut)]
            let (mut p_sum_sq, mut p_max_abs, mut n_por) = compute_axisym_porous_rhs_norms(
                &*mesh,
                &state,
                &por,
                mask.as_deref(),
                lts_cfg.porous_phi_threshold,
            );
            #[cfg(feature = "mpi-routing")]
            if let Some(comm_res) = comm.as_deref() {
                if comm_res.size() > 1 {
                    p_sum_sq = comm_res.0.all_reduce_sum_f64(p_sum_sq);
                    p_max_abs = -comm_res.0.all_reduce_min_f64(-p_max_abs);
                    n_por = comm_res.0.all_reduce_sum_f64(n_por as f64).round() as usize;
                }
            }
            if n_por > 0 {
                let p_denom = (5 * n_por) as f64;
                bufs.lts_porous_rhs_l2 = (p_sum_sq / p_denom).sqrt();
                bufs.lts_porous_rhs_linf = p_max_abs;
            } else {
                bufs.lts_porous_rhs_l2 = 0.0;
                bufs.lts_porous_rhs_linf = 0.0;
            }
        } else {
            bufs.lts_porous_rhs_l2 = 0.0;
            bufs.lts_porous_rhs_linf = 0.0;
        }
    }

    if lts_cfg.enabled {
        apply_axisym_lts_rhs_scale(&*mesh, &mut state, mask.as_deref(), &bufs);
    }
}
