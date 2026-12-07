//! Substepped solid-fraction re-deposition and intrinsic-state preservation for
//! two-way deformable porous-medium CFD coupling.
//!
//! When a deformable porous solid moves between coupling steps, its solid
//! volume fraction `φ = 1 - ε` changes on the Eulerian CFD mesh. Updating
//! [`PorosityField`] without rescaling the volume-averaged conserved state
//! `U_ε = ε U_intr` injects spurious density and pressure spikes wherever the
//! solid advances or retreats. Furthermore, when the solid displaces by
//! multiple CFD cells in a single coupling interval, jumping directly to the
//! new geometry can create steep transient porosity gradients that trigger
//! positivity failures in explicit time integrators.
//!
//! This module provides:
//!
//! - [`rescale_conserved_preserve_intrinsic`]: allocation-free, mesh-generic
//!   rescaling `U_ε ← (ε_new / ε_old) U_ε` on owned cells that preserves the
//!   intrinsic gas state `U_intr = U_ε / ε` (density, velocity, pressure,
//!   temperature) to machine precision.
//! - [`redeposit_and_preserve_intrinsic`]: single-step re-deposition of a new
//!   [`PeriPointSet`] (and optional [`PeriPointThermal`]) onto a CFD [`App`]
//!   with intrinsic-state preservation and conservation/positivity diagnostics
//!   ([`RampedRedepositReport`]).
//! - [`redeposit_and_preserve_intrinsic_ramped`]: multi-substep linear ramping
//!   from the current point positions (and optionally volumes/velocities and
//!   temperatures) to the target configuration across `n_substeps` increments
//!   (with optional adaptive substep count capped by
//!   `max_cell_displacement_per_substep`), running `cfd_steps_per_substep`
//!   full time-integrator steps between intermediate increments. The final
//!   substep deposits the target state identically (`α = 1.0`).
//! - [`RampedRedepositPlugin`]: reusable `grass_app::Plugin` registering
//!   [`RampedRedepositConfig`], reusable scratch buffers
//!   ([`RampedRedepositBuffers`]), and [`RampedRedepositReport`].
//!
//! ## MPI invariance
//!
//! All helpers operate on owned interior cells via
//! [`deposit_solid_fraction_global`] (using [`UniformMeshConfig`] when
//! registered, or [`GlobalUniformGrid::from_serial_mesh`] in serial). Under
//! `--features mpi-routing`:
//!
//! - When both `grass_mpi::CommResource` and `MpiCouplingBuffers`
//!   are registered on the CFD [`App`], distributed rank-local [`PeriPointSet`]
//!   buffers are synchronized across ranks via `MpiCouplingBuffers::sync_points`
//!   before deposition.
//! - Adaptive substep counts and point-count compatibility flags are globally
//!   reduced across ranks so all ranks execute the exact same number of ramp
//!   substeps and intermediate CFD steps without deadlock.
//! - Conservation and positivity diagnostics in [`RampedRedepositReport`] are
//!   globally reduced across ranks when `grass_mpi::CommResource` is present.

use std::any::TypeId;

use cfd_eos::EosResource;
use cfd_solver::TimeIntegratorResource;
use cfd_state::CfdState;
use field_core::{FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig};
use grass_app::prelude::*;

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

use crate::deposit::{
    deposit_solid_fraction_global, DepositionStats, GlobalUniformGrid, PeriPoint, PeriPointSet,
    PorosityConfig, PorosityField,
};
use crate::heat::PeriPointThermal;
#[cfg(feature = "mpi-routing")]
use crate::seam::MpiCouplingBuffers;

/// Configuration for substepped solid-fraction re-deposition and
/// intrinsic-state preservation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RampedRedepositConfig {
    /// Minimum number of linear ramp increments (`>= 1`).
    ///
    /// When `n_substeps == 1` (and `max_cell_displacement_per_substep` does
    /// not require more), the target point set is deposited in a single step
    /// with no intermediate CFD sub-steps.
    pub n_substeps: usize,
    /// Number of full CFD time steps executed between intermediate ramp
    /// increments (`s = 1..n_sub`). Each full CFD step executes
    /// `TimeIntegratorResource::integrator().n_substeps()` RK stages (e.g. 3
    /// for SSP-RK3, 1 for Forward Euler).
    ///
    /// No CFD steps are executed after the final substep (`s == n_sub`,
    /// `α = 1.0`), leaving post-deposition evolution to the caller.
    pub cfd_steps_per_substep: usize,
    /// Optional adaptive upper bound on solid displacement per ramp substep,
    /// expressed in multiples of the minimum cell spacing `Δx_min`.
    ///
    /// When `Some(c_max)` with `c_max > 0.0`, the actual substep count is
    /// `max(n_substeps, ceil(max_point_displacement / (c_max * dx_min)))`.
    pub max_cell_displacement_per_substep: Option<f64>,
    /// Positive floor applied to `ε_old` and `ε_new` when computing the
    /// intrinsic-state rescaling ratio `ε_new / ε_old`.
    pub eps_floor: f64,
    /// Whether to linearly interpolate `PeriPoint::volume` and `PeriPoint::vel`
    /// (in addition to `pos`) during intermediate ramp substeps.
    ///
    /// When solid volumes are constant, this is an exact no-op; when volumes
    /// evolve, interpolating them avoids a step-function jump at substep 1.
    pub interpolate_volume: bool,
    /// Whether to linearly interpolate [`PeriPointThermal::temps`] during
    /// intermediate ramp substeps when thermal payload lengths match.
    pub interpolate_thermal: bool,
}

impl Default for RampedRedepositConfig {
    fn default() -> Self {
        Self {
            n_substeps: 4,
            cfd_steps_per_substep: 25,
            max_cell_displacement_per_substep: None,
            eps_floor: 1e-12,
            interpolate_volume: true,
            interpolate_thermal: true,
        }
    }
}

impl RampedRedepositConfig {
    /// Construct a fixed-substep ramp configuration.
    pub fn new(n_substeps: usize, cfd_steps_per_substep: usize) -> Self {
        Self {
            n_substeps: n_substeps.max(1),
            cfd_steps_per_substep,
            ..Self::default()
        }
    }

    /// Construct a single-step re-deposition configuration (`n_substeps = 1`,
    /// `cfd_steps_per_substep = 0`).
    pub fn single_step() -> Self {
        Self {
            n_substeps: 1,
            cfd_steps_per_substep: 0,
            max_cell_displacement_per_substep: None,
            ..Self::default()
        }
    }

    /// Cap the maximum point displacement per substep to `max_cells * Δx_min`.
    pub fn with_max_cell_displacement(mut self, max_cells: f64) -> Self {
        self.max_cell_displacement_per_substep = if max_cells > 0.0 && max_cells.is_finite() {
            Some(max_cells)
        } else {
            None
        };
        self
    }

    /// Override the positive void-fraction floor used during rescaling.
    pub fn with_eps_floor(mut self, eps_floor: f64) -> Self {
        self.eps_floor = eps_floor.max(1e-30);
        self
    }
}

/// Summary diagnostics returned by [`redeposit_and_preserve_intrinsic`] and
/// [`redeposit_and_preserve_intrinsic_ramped`].
///
/// Under `--features mpi-routing`, global scalars (`max_point_displacement`,
/// `max_eps_change_per_substep`, `gas_mass_*`, `gas_energy_*`,
/// `min_intrinsic_rho`, `min_intrinsic_pressure`, `all_positive`) are reduced
/// across all ranks when `grass_mpi::CommResource` is present on the [`App`].
#[derive(Clone, Copy, Debug, Default)]
pub struct RampedRedepositReport {
    /// Local deposition statistics from the final substep (`α = 1.0`).
    pub deposition: DepositionStats,
    /// Actual number of ramp substeps executed (`>= 1`).
    pub n_substeps_executed: usize,
    /// Total number of full CFD time steps executed between substeps.
    pub cfd_steps_executed: usize,
    /// Maximum Euclidean point displacement `max_p ||x_target - x_old||_2` \[m\].
    pub max_point_displacement: f64,
    /// Maximum per-substep void-fraction change `max_{s,c} |ε_new - ε_old|`
    /// across owned cells.
    pub max_eps_change_per_substep: f64,
    /// Total gas mass `Σ_c V_c (ε ρ)` \[kg\] over owned cells before re-deposition.
    pub gas_mass_before: f64,
    /// Total gas mass `Σ_c V_c (ε ρ)` \[kg\] over owned cells after re-deposition.
    pub gas_mass_after: f64,
    /// Total gas energy `Σ_c V_c (ε ρ E)` \[J\] over owned cells before re-deposition.
    pub gas_energy_before: f64,
    /// Total gas energy `Σ_c V_c (ε ρ E)` \[J\] over owned cells after re-deposition.
    pub gas_energy_after: f64,
    /// Minimum intrinsic gas density `ρ = (ε ρ) / ε` \[kg/m³\] observed over
    /// owned cells across all substeps.
    pub min_intrinsic_rho: f64,
    /// Minimum intrinsic gas pressure `p` \[Pa\] observed over owned cells
    /// across all substeps (`f64::NAN` if no [`EosResource`] is registered).
    pub min_intrinsic_pressure: f64,
    /// `true` iff every owned cell remained finite with `ρ > 0` (and `p > 0`
    /// when [`EosResource`] is registered) across all substeps.
    pub all_positive: bool,
}

/// Reusable scratch storage registered by [`RampedRedepositPlugin`] so
/// repeated coupling iterations avoid per-substep heap allocations.
#[derive(Clone, Debug, Default)]
pub struct RampedRedepositBuffers {
    old_eps: Vec<f64>,
    old_points: Vec<PeriPoint>,
    step_points: Vec<PeriPoint>,
    old_temps: Vec<f64>,
    step_temps: Vec<f64>,
}

/// `grass_app::Plugin` registering [`RampedRedepositConfig`],
/// [`RampedRedepositBuffers`], and [`RampedRedepositReport`] on a CFD [`App`].
///
/// Drivers that add this plugin can invoke
/// [`redeposit_and_preserve_intrinsic_ramped_with_config`] without passing a
/// separate config struct and benefit from allocation-free scratch-buffer reuse
/// across coupling iterations.
#[derive(Clone, Copy, Debug, Default)]
pub struct RampedRedepositPlugin {
    /// Configuration registered as the [`RampedRedepositConfig`] resource.
    pub config: RampedRedepositConfig,
}

impl RampedRedepositPlugin {
    /// Create a plugin with the given [`RampedRedepositConfig`].
    pub fn new(config: RampedRedepositConfig) -> Self {
        Self { config }
    }
}

impl Plugin for RampedRedepositPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        app.add_resource(RampedRedepositBuffers::default());
        app.add_resource(RampedRedepositReport::default());
    }
}

/// Rescale volume-averaged conserved gas states `U_ε` on all owned cells of
/// `mesh` so that the intrinsic gas state `U_intr = U_ε / ε` is preserved when
/// cell void fractions change from `old_eps` to `new_eps`.
///
/// For each owned cell `c`:
/// ```text
///   U_ε,new[c] = U_ε,old[c] * (max(ε_new[c], eps_floor) / max(ε_old[c], eps_floor))
/// ```
///
/// Returns the maximum local `|ε_new - ε_old|` across owned cells.
/// Allocation-free and mesh-generic.
pub fn rescale_conserved_preserve_intrinsic<M: FvMesh>(
    mesh: &M,
    state: &mut CfdState,
    old_eps: &[f64],
    new_eps: &[f64],
    eps_floor: f64,
) -> f64 {
    let floor = eps_floor.max(1e-30);
    let n = mesh
        .n_cells_total()
        .min(state.u.len())
        .min(old_eps.len())
        .min(new_eps.len());
    let mut max_delta = 0.0_f64;
    for c in 0..n {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let e_old = old_eps[c].max(floor);
        let e_new = new_eps[c].max(floor);
        let delta = (e_new - e_old).abs();
        if delta > max_delta {
            max_delta = delta;
        }
        if delta > 0.0 {
            state.u[c] = state.u[c] * (e_new / e_old);
        }
    }
    max_delta
}

/// Neumaier-compensated local gas mass and total energy over owned cells of `mesh`.
fn local_gas_mass_energy(mesh: &UniformMesh, state: &CfdState) -> (f64, f64) {
    let mut m_sum = 0.0_f64;
    let mut m_comp = 0.0_f64;
    let mut e_sum = 0.0_f64;
    let mut e_comp = 0.0_f64;
    let n = mesh.n_cells_total().min(state.u.len());
    for (c, u_c) in state.u.iter().enumerate().take(n) {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let vc = mesh.cell_volume(c);
        let dm = u_c.rho * vc;
        let tm = m_sum + dm;
        if m_sum.abs() >= dm.abs() {
            m_comp += (m_sum - tm) + dm;
        } else {
            m_comp += (dm - tm) + m_sum;
        }
        m_sum = tm;

        let de = u_c.rho_e * vc;
        let te = e_sum + de;
        if e_sum.abs() >= de.abs() {
            e_comp += (e_sum - te) + de;
        } else {
            e_comp += (de - te) + e_sum;
        }
        e_sum = te;
    }
    (m_sum + m_comp, e_sum + e_comp)
}

/// Evaluate local minimum intrinsic density and pressure over owned cells.
fn local_positivity_check(
    app: &App,
    eps_floor: f64,
) -> (f64, f64, bool) {
    let floor = eps_floor.max(1e-30);
    let mesh = app
        .get_resource_ref::<UniformMesh>()
        .expect("UniformMesh not registered on App");
    let reg = app
        .get_resource_ref::<FieldRegistry>()
        .expect("FieldRegistry not registered on App");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let state = reg.expect::<CfdState>("CfdState not registered");
    let eos = app.get_resource_ref::<EosResource>();

    let n = mesh
        .n_cells_total()
        .min(state.u.len())
        .min(por.eps.len());
    let mut min_rho = f64::INFINITY;
    let mut min_p = if eos.is_some() {
        f64::INFINITY
    } else {
        f64::NAN
    };
    let mut ok = true;

    for c in 0..n {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let e = por.eps[c].max(floor);
        let u_intr = state.u[c] * (1.0 / e);
        let rho = u_intr.rho;
        if !rho.is_finite()
            || !u_intr.rho_u.is_finite()
            || !u_intr.rho_v.is_finite()
            || !u_intr.rho_w.is_finite()
            || !u_intr.rho_e.is_finite()
            || rho <= 0.0
        {
            ok = false;
        }
        if rho < min_rho {
            min_rho = rho;
        }
        if let Some(ref eos_res) = eos {
            let p = eos_res.0.pressure(&u_intr);
            if !p.is_finite() || p <= 0.0 {
                ok = false;
            }
            if p < min_p {
                min_p = p;
            }
        }
    }

    (min_rho, min_p, ok)
}

fn app_all_reduce_sum(app: &App, v: f64) -> f64 {
    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = app.get_resource_ref::<CommResource>() {
        return comm.0.all_reduce_sum_f64(v);
    }
    let _ = app;
    v
}

fn app_all_reduce_min(app: &App, v: f64) -> f64 {
    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = app.get_resource_ref::<CommResource>() {
        return comm.0.all_reduce_min_f64(v);
    }
    let _ = app;
    v
}

fn app_all_reduce_max(app: &App, v: f64) -> f64 {
    -app_all_reduce_min(app, -v)
}

fn global_grid_for_app(app: &App, mesh: &UniformMesh) -> GlobalUniformGrid {
    match app.get_resource_ref::<UniformMeshConfig>() {
        Some(cfg) => GlobalUniformGrid::from_mesh_config(&cfg),
        None => GlobalUniformGrid::from_serial_mesh(mesh),
    }
}

fn min_cell_spacing(global: &GlobalUniformGrid) -> f64 {
    let mut dx_min = f64::INFINITY;
    for d in 0..3 {
        if global.dims[d] > 1 {
            let h = global.min_spacing(d);
            if h > 0.0 && h < dx_min {
                dx_min = h;
            }
        }
    }
    if dx_min.is_finite() {
        dx_min
    } else {
        global.min_spacing(0).max(1e-30)
    }
}

fn with_res_mut<T: 'static, R>(app: &mut App, f: impl FnOnce(&mut T) -> R) -> Option<R> {
    let cell = app.get_mut_resource(TypeId::of::<T>())?;
    let mut guard = cell.borrow_mut();
    let r = guard
        .downcast_mut::<T>()
        .expect("resource type mismatch in App");
    Some(f(r))
}

fn set_points_and_thermal(
    app: &mut App,
    points: PeriPointSet,
    thermal: Option<PeriPointThermal>,
) {
    let mut points = Some(points);
    if with_res_mut::<PeriPointSet, _>(app, |p| *p = points.take().expect("points")).is_none() {
        app.add_resource(points.take().expect("points"));
    }
    if let Some(th) = thermal {
        let mut th = Some(th);
        if with_res_mut::<PeriPointThermal, _>(app, |dst| *dst = th.take().expect("thermal"))
            .is_none()
        {
            app.add_resource(th.take().expect("thermal"));
        }
    }
}

/// Internal single-substep deposition + intrinsic-state preservation using a
/// caller-owned `old_eps` scratch buffer.
fn redeposit_single_substep(
    app: &mut App,
    new_points: PeriPointSet,
    new_thermal: Option<PeriPointThermal>,
    eps_floor: f64,
    old_eps: &mut Vec<f64>,
) -> (DepositionStats, f64) {
    // 1. Snapshot current PorosityField::eps before updating points.
    {
        let mesh = app
            .get_resource_ref::<UniformMesh>()
            .expect("UniformMesh not registered on App");
        let n_total = mesh.n_cells_total();
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry not registered on App");
        let por = reg.expect::<PorosityField>("PorosityField not registered");
        old_eps.clear();
        if por.eps.len() == n_total {
            old_eps.extend_from_slice(&por.eps);
        } else {
            old_eps.resize(n_total, 1.0);
        }
    }

    // 2. Publish updated point (and optional thermal) resources on the CFD App.
    set_points_and_thermal(app, new_points, new_thermal);

    // 3. Synchronize MPI coupling buffers if both CommResource and
    //    MpiCouplingBuffers are registered on the CFD App.
    #[cfg(feature = "mpi-routing")]
    let used_mpi_bufs = {
        let has_mpi = app.get_resource_ref::<CommResource>().is_some()
            && app.get_resource_ref::<MpiCouplingBuffers>().is_some();
        if has_mpi {
            let mut mpi_bufs = with_res_mut::<MpiCouplingBuffers, _>(app, std::mem::take)
                .expect("MpiCouplingBuffers checked above");
            {
                let mesh = app
                    .get_resource_ref::<UniformMesh>()
                    .expect("UniformMesh not registered on App");
                let global = global_grid_for_app(app, &mesh);
                let por_cfg = app
                    .get_resource_ref::<PorosityConfig>()
                    .map(|c| *c)
                    .unwrap_or_default();
                let points = app
                    .get_resource_ref::<PeriPointSet>()
                    .expect("PeriPointSet registered above");
                let comm_res = app
                    .get_resource_ref::<CommResource>()
                    .expect("CommResource checked above");
                mpi_bufs.configure_subdomain(&mesh, &global, por_cfg);
                mpi_bufs.sync_points(comm_res.0.as_ref(), &points.points);
                if let Some(th) = app.get_resource_ref::<PeriPointThermal>() {
                    mpi_bufs.sync_thermal(comm_res.0.as_ref(), &th);
                }
            }
            with_res_mut::<MpiCouplingBuffers, _>(app, |dst| *dst = mpi_bufs);
            true
        } else {
            false
        }
    };

    // 4. Re-deposit solid volume fraction onto owned cells and rescale
    //    CfdState::u to preserve the intrinsic gas state.
    let (dep_stats, max_delta) = {
        let mesh = app
            .get_resource_ref::<UniformMesh>()
            .expect("UniformMesh not registered on App");
        let global = global_grid_for_app(app, &mesh);
        let por_cfg = app
            .get_resource_ref::<PorosityConfig>()
            .map(|c| *c)
            .unwrap_or_default();
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry not registered on App");
        let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");

        #[cfg(feature = "mpi-routing")]
        let dep_stats = if used_mpi_bufs {
            let mpi_bufs = app
                .get_resource_ref::<MpiCouplingBuffers>()
                .expect("MpiCouplingBuffers registered");
            deposit_solid_fraction_global(
                &mesh,
                &global,
                mpi_bufs.global_points(),
                &mut por,
                por_cfg,
            )
        } else {
            let points = app
                .get_resource_ref::<PeriPointSet>()
                .expect("PeriPointSet registered above");
            deposit_solid_fraction_global(&mesh, &global, &points.points, &mut por, por_cfg)
        };
        #[cfg(not(feature = "mpi-routing"))]
        let dep_stats = {
            let points = app
                .get_resource_ref::<PeriPointSet>()
                .expect("PeriPointSet registered above");
            deposit_solid_fraction_global(&mesh, &global, &points.points, &mut por, por_cfg)
        };

        let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
        let max_delta = rescale_conserved_preserve_intrinsic(
            &*mesh,
            &mut state,
            old_eps,
            &por.eps,
            eps_floor,
        );
        (dep_stats, max_delta)
    };

    with_res_mut::<DepositionStats, _>(app, |stats_res| *stats_res = dep_stats);

    (dep_stats, max_delta)
}

/// Re-deposit an updated [`PeriPointSet`] (and optional [`PeriPointThermal`])
/// onto a CFD [`App`]'s [`PorosityField`] while preserving the intrinsic gas
/// state `U_intr = U_ε / ε_old → U_ε,new = ε_new U_intr` on every owned cell.
///
/// Equivalent to [`redeposit_and_preserve_intrinsic_ramped`] with
/// [`RampedRedepositConfig::single_step()`].
pub fn redeposit_and_preserve_intrinsic(
    app: &mut App,
    new_points: PeriPointSet,
    new_thermal: Option<PeriPointThermal>,
) -> RampedRedepositReport {
    redeposit_and_preserve_intrinsic_ramped(
        app,
        new_points,
        new_thermal,
        RampedRedepositConfig::single_step(),
    )
}

/// Smoothly ramp [`PeriPointSet`] from its current configuration on `app` to
/// `target_points` across `n_sub` linear increments, running
/// `cfg.cfd_steps_per_substep` full time-integrator steps between intermediate
/// increments so the porous interface advances gradually without triggering
/// positivity failures.
///
/// The final substep (`s == n_sub`, `α = 1.0`) deposits `target_points` (and
/// `target_thermal`, if `Some`) identically and does **not** run additional
/// CFD steps afterwards.
///
/// If the current and target point counts differ on any rank, no prior
/// [`PeriPointSet`] is registered on any rank, or the global target point count
/// is zero, all ranks fall back collectively to a single-step re-deposition
/// (`n_sub = 1`). Ranks owning zero local points still participate in ramping
/// and thermal interpolation whenever the global count is non-zero.
pub fn redeposit_and_preserve_intrinsic_ramped(
    app: &mut App,
    target_points: PeriPointSet,
    target_thermal: Option<PeriPointThermal>,
    cfg: RampedRedepositConfig,
) -> RampedRedepositReport {
    let eps_floor = cfg.eps_floor.max(1e-30);

    // Take reusable scratch buffers from the App if RampedRedepositPlugin was
    // added, otherwise use local buffers.
    let bufs = with_res_mut::<RampedRedepositBuffers, _>(app, std::mem::take);
    let has_buf_res = bufs.is_some();
    let mut bufs = bufs.unwrap_or_default();

    // Snapshot mass & energy before re-deposition.
    let (local_m0, local_e0) = {
        let mesh = app
            .get_resource_ref::<UniformMesh>()
            .expect("UniformMesh not registered on App");
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry not registered on App");
        let state = reg.expect::<CfdState>("CfdState not registered");
        local_gas_mass_energy(&mesh, &state)
    };
    let gas_mass_before = app_all_reduce_sum(app, local_m0);
    let gas_energy_before = app_all_reduce_sum(app, local_e0);

    // Capture old point kinematics and optional old temperatures.
    bufs.old_points.clear();
    let has_old_points = if let Some(p) = app.get_resource_ref::<PeriPointSet>() {
        bufs.old_points.extend_from_slice(&p.points);
        true
    } else {
        false
    };
    bufs.old_temps.clear();
    let has_old_temps = if let Some(th) = app.get_resource_ref::<PeriPointThermal>() {
        bufs.old_temps.extend_from_slice(&th.temps);
        true
    } else {
        false
    };

    let local_can_ramp = has_old_points && bufs.old_points.len() == target_points.points.len();
    let all_ranks_can_ramp =
        app_all_reduce_min(app, if local_can_ramp { 1.0 } else { 0.0 }) > 0.5;
    let global_target_points = app_all_reduce_sum(app, target_points.points.len() as f64);
    let global_can_ramp = all_ranks_can_ramp && global_target_points > 0.5;

    // Compute maximum point displacement across all points (globally reduced).
    let local_max_disp = if global_can_ramp {
        bufs.old_points
            .iter()
            .zip(target_points.points.iter())
            .map(|(p0, p1)| {
                let dx = p1.pos[0] - p0.pos[0];
                let dy = p1.pos[1] - p0.pos[1];
                let dz = p1.pos[2] - p0.pos[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            })
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };
    let max_point_displacement = app_all_reduce_max(app, local_max_disp);

    // Determine effective substep count (globally identical on all ranks).
    let n_sub = if !global_can_ramp {
        1
    } else {
        let mut n = cfg.n_substeps.max(1);
        if let Some(c_max) = cfg.max_cell_displacement_per_substep {
            if c_max > 0.0 && c_max.is_finite() && max_point_displacement > 0.0 {
                let dx_min = {
                    let mesh = app
                        .get_resource_ref::<UniformMesh>()
                        .expect("UniformMesh not registered on App");
                    let global = global_grid_for_app(app, &mesh);
                    min_cell_spacing(&global)
                };
                let needed = (max_point_displacement / (c_max * dx_min)).ceil() as usize;
                if needed > n {
                    n = needed;
                }
            }
        }
        n
    };

    let n_stages = app
        .get_resource_ref::<TimeIntegratorResource>()
        .map(|ti| ti.integrator().n_substeps() as usize)
        .unwrap_or(1)
        .max(1);

    let local_can_interp_thermal = cfg.interpolate_thermal
        && has_old_temps
        && target_thermal
            .as_ref()
            .is_some_and(|th| th.temps.len() == bufs.old_temps.len());
    let all_ranks_can_interp_thermal =
        app_all_reduce_min(app, if local_can_interp_thermal { 1.0 } else { 0.0 }) > 0.5;
    let local_target_temps = target_thermal
        .as_ref()
        .map_or(0.0, |th| th.temps.len() as f64);
    let global_target_temps = app_all_reduce_sum(app, local_target_temps);
    let global_can_interp_thermal = all_ranks_can_interp_thermal && global_target_temps > 0.5;

    let mut final_dep_stats = DepositionStats::default();
    let mut local_max_eps_delta = 0.0_f64;
    let mut local_min_rho = f64::INFINITY;
    let has_eos = app.get_resource_ref::<EosResource>().is_some();
    let mut local_min_p = if has_eos { f64::INFINITY } else { f64::NAN };
    let mut local_all_positive = true;
    let mut cfd_steps_executed = 0usize;

    for s in 1..=n_sub {
        let alpha = (s as f64) / (n_sub as f64);

        let step_pts = if s == n_sub || n_sub == 1 {
            target_points.clone()
        } else {
            bufs.step_points.clear();
            bufs.step_points.extend_from_slice(&target_points.points);
            for (pt, p0) in bufs.step_points.iter_mut().zip(bufs.old_points.iter()) {
                for d in 0..3 {
                    pt.pos[d] = p0.pos[d] + alpha * (pt.pos[d] - p0.pos[d]);
                }
                if cfg.interpolate_volume {
                    pt.volume = p0.volume + alpha * (pt.volume - p0.volume);
                    for d in 0..3 {
                        pt.vel[d] = p0.vel[d] + alpha * (pt.vel[d] - p0.vel[d]);
                    }
                }
            }
            PeriPointSet {
                points: bufs.step_points.clone(),
            }
        };

        let step_th = match &target_thermal {
            None => None,
            Some(th) if s == n_sub || n_sub == 1 || !global_can_interp_thermal => Some(th.clone()),
            Some(th) => {
                bufs.step_temps.clear();
                bufs.step_temps.extend_from_slice(&th.temps);
                for (t, &t0) in bufs.step_temps.iter_mut().zip(bufs.old_temps.iter()) {
                    *t = t0 + alpha * (*t - t0);
                }
                Some(PeriPointThermal {
                    point_indices: th.point_indices.clone(),
                    temps: bufs.step_temps.clone(),
                })
            }
        };

        let (dep_stats, delta) =
            redeposit_single_substep(app, step_pts, step_th, eps_floor, &mut bufs.old_eps);
        final_dep_stats = dep_stats;
        if delta > local_max_eps_delta {
            local_max_eps_delta = delta;
        }

        let (r_min, p_min, ok) = local_positivity_check(app, eps_floor);
        if r_min < local_min_rho {
            local_min_rho = r_min;
        }
        if has_eos && p_min < local_min_p {
            local_min_p = p_min;
        }
        if !ok {
            local_all_positive = false;
        }

        if s < n_sub && cfg.cfd_steps_per_substep > 0 {
            for _ in 0..cfg.cfd_steps_per_substep {
                for _ in 0..n_stages {
                    app.run();
                }
            }
            cfd_steps_executed += cfg.cfd_steps_per_substep;

            let (r_min, p_min, ok) = local_positivity_check(app, eps_floor);
            if r_min < local_min_rho {
                local_min_rho = r_min;
            }
            if has_eos && p_min < local_min_p {
                local_min_p = p_min;
            }
            if !ok {
                local_all_positive = false;
            }
        }
    }

    // Snapshot mass & energy after final substep.
    let (local_m1, local_e1) = {
        let mesh = app
            .get_resource_ref::<UniformMesh>()
            .expect("UniformMesh not registered on App");
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry not registered on App");
        let state = reg.expect::<CfdState>("CfdState not registered");
        local_gas_mass_energy(&mesh, &state)
    };
    let gas_mass_after = app_all_reduce_sum(app, local_m1);
    let gas_energy_after = app_all_reduce_sum(app, local_e1);

    let max_eps_change_per_substep = app_all_reduce_max(app, local_max_eps_delta);
    let min_intrinsic_rho = app_all_reduce_min(app, local_min_rho);
    let min_intrinsic_pressure = if has_eos {
        app_all_reduce_min(app, local_min_p)
    } else {
        f64::NAN
    };
    let all_positive =
        app_all_reduce_min(app, if local_all_positive { 1.0 } else { 0.0 }) > 0.5;

    // Return reusable scratch buffers to the App if RampedRedepositPlugin is installed.
    if has_buf_res {
        with_res_mut::<RampedRedepositBuffers, _>(app, |r| *r = bufs);
    }

    let report = RampedRedepositReport {
        deposition: final_dep_stats,
        n_substeps_executed: n_sub,
        cfd_steps_executed,
        max_point_displacement,
        max_eps_change_per_substep,
        gas_mass_before,
        gas_mass_after,
        gas_energy_before,
        gas_energy_after,
        min_intrinsic_rho,
        min_intrinsic_pressure,
        all_positive,
    };

    with_res_mut::<RampedRedepositReport, _>(app, |rep_res| *rep_res = report);

    report
}

/// Convenience wrapper for [`redeposit_and_preserve_intrinsic_ramped`] that
/// reads [`RampedRedepositConfig`] from `app` (falling back to
/// [`RampedRedepositConfig::default()`] if [`RampedRedepositPlugin`] was not
/// added).
pub fn redeposit_and_preserve_intrinsic_ramped_with_config(
    app: &mut App,
    target_points: PeriPointSet,
    target_thermal: Option<PeriPointThermal>,
) -> RampedRedepositReport {
    let cfg = app
        .get_resource_ref::<RampedRedepositConfig>()
        .map(|c| *c)
        .unwrap_or_default();
    redeposit_and_preserve_intrinsic_ramped(app, target_points, target_thermal, cfg)
}
