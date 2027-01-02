//! `grass_multi` coupling seam joining a peridynamic (`dev_soil_peri` / SOIL)
//! sub-App and a compressible CFD (`dev_field_efvm` / FIELD) sub-App.
//!
//! Follows the exact namespace and four-phase schedule convention of
//! `dev_couple_dem_cfd::seam`:
//!
//! ```text
//!   Export   : PeriNs (Atom + PeriAtom.volume) ──▶ CfdNs (PeriPointSet)
//!   TickCfd  : CfdNs deposits solid fraction, advances gas, interpolates state
//!   Import   : CfdNs (InterpolatedGasField)    ──▶ PeriNs (InterpolatedGasField)
//!   TickPeri : PeriNs advances solid mechanics
//! ```

use std::any::TypeId;

use cfd_eos::EosResource;
use cfd_solver::{RkStage, SolverState};
use cfd_state::CfdState;
use field_core::{FieldRegistry, MeshScheduleSet, UniformMesh, UniformMeshConfig, Vec3};
use grass_app::prelude::*;
use grass_multi::{
    namespace, tick_n_times, MultiAppExt, MultiRes, MultiResMut, SubApps,
};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::PeriAtom;
use soil_core::{Atom, AtomDataRegistry, ParticleStore, Real};

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

/// Resource holding an initial PD point cloud to be inserted into `Atom` and
/// `PeriAtom` during `ScheduleSetupSet::Setup` by [`init_peri_points_system`].
#[derive(Clone, Debug)]
pub struct InitialPeriPoints {
    /// Initial PD points (positions, velocities, volumes).
    pub points: Vec<PeriPoint>,
    /// Solid mass density [kg/m³] used to set `mass = density * volume`.
    pub density: f64,
    /// PD integration timestep `dt` \[s\].
    pub dt: f64,
}

/// Setup system that inserts [`InitialPeriPoints`] into `Atom` + `PeriAtom`
/// via [`push_peri_points`].
pub fn init_peri_points_system(
    mut atoms: ResMut<Atom>,
    reg: Res<AtomDataRegistry>,
    init: Res<InitialPeriPoints>,
) {
    atoms.dt = init.dt as Real;
    push_peri_points(&mut atoms, &reg, &init.points, init.density);
}

/// Build a minimal in-process PD sub-App carrying `Atom` and `AtomDataRegistry`
/// (with [`PeriAtom`] registered and populated synchronously), mirroring
/// `dem_cfd::seam::build_soil_bed`. Callers add their own force systems and
/// integrator plugin (e.g. `VelocityVerletPlugin::new()`).
pub fn build_peri_subapp(points: &[PeriPoint], density: f64, dt: f64) -> App {
    let mut app = App::new();
    let mut atoms = Atom::new();
    atoms.dt = dt as Real;
    let registry = AtomDataRegistry::default();
    app.add_resource(atoms);
    app.add_resource(registry);
    soil_core::register_atom_data!(&mut app, PeriAtom::new());
    // Populate synchronously so points exist before the first parent Export tick.
    let atoms_ptr = app.resource_cell(TypeId::of::<Atom>()).unwrap();
    let reg_ptr = app
        .resource_cell(TypeId::of::<AtomDataRegistry>())
        .unwrap();
    let mut atoms_ref = atoms_ptr.borrow_mut();
    let reg_ref = reg_ptr.borrow();
    push_peri_points(
        atoms_ref.downcast_mut::<Atom>().unwrap(),
        reg_ref.downcast_ref::<AtomDataRegistry>().unwrap(),
        points,
        density,
    );
    drop(atoms_ref);
    drop(reg_ref);
    app
}

use crate::deposit::{
    deposit_solid_fraction_global, DepositionStats, GlobalUniformGrid, PeriPoint, PeriPointSet,
    PorosityConfig, PorosityField,
};
#[cfg(not(feature = "mpi-routing"))]
use crate::drag::darcy_forchheimer_source_system;
use crate::drag::{DragConfig, InterphaseForceField, PointPermeability};
use crate::interp::{interpolate_gas_to_points_global_into, InterpolatedGasField};

/// Specific gas constant of air [J/(kg·K)], matching `IdealGas::air()`.
pub const R_GAS: f64 = 287.058;

namespace!(pub PeriNs = "peri");
namespace!(pub CfdNs = "cfd");

/// Four-phase parent schedule for PD ↔ CFD coupling, matching
/// `dem_cfd::seam::CouplePhase`.
#[derive(ScheduleSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CouplePhase {
    /// Export PD point positions, velocities, and volumes from `PeriNs` to `CfdNs`.
    Export,
    /// Advance the CFD sub-App (deposit volume fraction, evolve gas, interpolate).
    TickCfd,
    /// Import interpolated gas state from `CfdNs` to `PeriNs`.
    Import,
    /// Advance the PD sub-App.
    TickPeri,
}

/// Reference solid volume fraction `φ_0 ∈ (0, 1]` carried by PD points on
/// `PeriNs` when `PeriAtom.volume` stores the bulk peridynamic cell volume
/// `V_bulk = Δx³` (as required by `peri_state`).
///
/// When present on `PeriNs`, [`export_peri_points`] exports physical solid
/// material volume `V_solid = φ_0 * PeriAtom.volume[i]` across the seam so
/// CFD deposition produces the true solid fraction `φ = V_solid / V_cell`
/// (which increases automatically as the PD skeleton compacts). When absent,
/// `φ_0 = 1.0` is used (preserving Rung F1/F2 behavior where `PeriAtom.volume`
/// already stores `V_solid`).
#[derive(Clone, Debug)]
pub struct PeriSolidFraction {
    /// Reference solid volume fraction `φ_0` of the undeformed porous skeleton.
    pub phi0: f64,
    /// Optional per-point solid volume fraction override (indexed identically to
    /// `Atom`). When non-empty, `per_point[i]` is used instead of `phi0` (e.g.,
    /// `0.0` on rigid clamp collar points that do not occupy the flow domain).
    pub per_point: Vec<f64>,
}

impl Default for PeriSolidFraction {
    fn default() -> Self {
        Self {
            phi0: 1.0,
            per_point: Vec::new(),
        }
    }
}

impl PeriSolidFraction {
    /// Uniform reference solid volume fraction `φ_0`.
    pub fn uniform(phi0: f64) -> Self {
        Self {
            phi0,
            per_point: Vec::new(),
        }
    }

    /// Per-point solid volume fraction override.
    pub fn per_point(phi0: f64, per_point: Vec<f64>) -> Self {
        Self { phi0, per_point }
    }

    /// Reference solid fraction for point `i`.
    #[inline]
    pub fn for_point(&self, i: usize) -> f64 {
        self.per_point.get(i).copied().unwrap_or(self.phi0)
    }
}

/// Parent system: read PD points (`Atom` + `PeriAtom.volume`) from `PeriNs` and
/// write [`PeriPointSet`] into `CfdNs`.
#[allow(clippy::unnecessary_cast)]
pub fn export_peri_points(
    atoms: MultiRes<Atom, PeriNs>,
    reg: MultiRes<AtomDataRegistry, PeriNs>,
    solid_frac: MultiRes<PeriSolidFraction, PeriNs>,
    mut out: MultiResMut<PeriPointSet, CfdNs>,
) {
    let n = atoms.nlocal() as usize;
    let peri = reg
        .get::<PeriAtom>()
        .expect("PeriAtom not registered on peri sub-App");
    out.points.clear();
    out.points.reserve(n);
    for i in 0..n {
        out.points.push(PeriPoint {
            id: atoms.tag[i] as u64,
            pos: [
                atoms.pos[i][0] as f64,
                atoms.pos[i][1] as f64,
                atoms.pos[i][2] as f64,
            ],
            vel: [
                atoms.vel[i][0] as f64,
                atoms.vel[i][1] as f64,
                atoms.vel[i][2] as f64,
            ],
            volume: solid_frac.for_point(i) * peri.volume[i],
        });
    }
}

/// Parent system: copy [`InterpolatedGasField`] from `CfdNs` into `PeriNs`.
pub fn import_gas_state(
    src: MultiRes<InterpolatedGasField, CfdNs>,
    mut dst: MultiResMut<InterpolatedGasField, PeriNs>,
) {
    dst.states.clear();
    dst.states.extend_from_slice(&src.states);
}

/// Parent system: copy [`InterphaseForceField`] from `CfdNs` into `PeriNs`.
pub fn import_interphase_forces(
    src: MultiRes<InterphaseForceField, CfdNs>,
    mut dst: MultiResMut<InterphaseForceField, PeriNs>,
) {
    dst.forces.clear();
    dst.forces.extend_from_slice(&src.forces);
    dst.step_forces.clear();
    dst.step_forces.extend_from_slice(&src.step_forces);
    dst.total_cfd_drag_sink = src.total_cfd_drag_sink;
    dst.total_pd_drag_force = src.total_pd_drag_force;
    dst.total_pd_pgrad_force = src.total_pd_pgrad_force;
}

/// PD sub-App system: write the stage-averaged interphase forces
/// (`drag + pressure_grad`) from [`InterphaseForceField::step_forces`] onto
/// `atoms.force` (overwriting any previous force).
#[allow(clippy::unnecessary_cast)]
pub fn apply_interphase_forces_system(
    mut atoms: ResMut<Atom>,
    forces: Res<InterphaseForceField>,
) {
    let n = (atoms.nlocal() as usize).min(forces.step_forces.len());
    for i in 0..n {
        let f = forces.step_forces[i].total();
        atoms.force[i] = [f[0] as Real, f[1] as Real, f[2] as Real];
    }
}

/// PD sub-App system: **add** the stage-averaged interphase forces
/// (`drag + pressure_grad`) from [`InterphaseForceField::step_forces`] onto
/// `atoms.force`, preserving internal peridynamic forces accumulated during
/// `ParticleSimScheduleSet::Force`.
#[allow(clippy::unnecessary_cast)]
pub fn add_interphase_forces_system(
    mut atoms: ResMut<Atom>,
    forces: Res<InterphaseForceField>,
) {
    let n = (atoms.nlocal() as usize).min(forces.step_forces.len());
    for i in 0..n {
        let f = forces.step_forces[i].total();
        atoms.force[i][0] += f[0] as Real;
        atoms.force[i][1] += f[1] as Real;
        atoms.force[i][2] += f[2] as Real;
    }
}

/// PD sub-App system: advance PD point velocities by the exact impulse
/// `dt * step_forces[i].total() / mass[i]` (keeping positions synchronized with
/// the CFD step for exact discrete momentum conservation).
#[allow(clippy::unnecessary_cast)]
pub fn apply_interphase_velocity_kick_system(
    mut atoms: ResMut<Atom>,
    forces: Res<InterphaseForceField>,
) {
    let dt = atoms.dt as f64;
    let n = (atoms.nlocal() as usize).min(forces.step_forces.len());
    for i in 0..n {
        let f = forces.step_forces[i].total();
        let inv_m = atoms.inv_mass[i] as f64;
        atoms.force[i] = [f[0] as Real, f[1] as Real, f[2] as Real];
        atoms.vel[i][0] += (dt * inv_m * f[0]) as Real;
        atoms.vel[i][1] += (dt * inv_m * f[1]) as Real;
        atoms.vel[i][2] += (dt * inv_m * f[2]) as Real;
    }
}

/// Per-cell previous-step void-fraction snapshot used by [`deposit_points_system`]
/// to populate [`PorosityField::deps_dt`] automatically during transient
/// deforming porous-solid runs.
///
/// Uses flat SoA columns (`eps_prev`, `eps_curr`) and an allocation-free hot
/// loop after the first resize for future GPU compatibility.
///
/// Multi-stage integrators (such as TVD-RK3) invoke `PreHalo` once per stage
/// while the exported PD point cloud stays fixed for the step. The tracker
/// rotates snapshots only on `RkStage::First` (or every call when `SolverState`
/// is absent) and re-applies the step's `deps_dt` on subsequent stages so the
/// `-p ∂ε/∂t` compaction work term remains consistent across all RK stages.
#[derive(Clone, Debug, Default)]
pub struct PorosityRateTracker {
    /// Previous-step void-fraction snapshot `ε^{n-1}` (flat SoA column).
    pub eps_prev: Vec<f64>,
    /// Current-step void-fraction snapshot `ε^n` (flat SoA column).
    pub eps_curr: Vec<f64>,
    /// Simulation time \[s\] at which `eps_curr` was recorded.
    pub last_time: f64,
    /// Effective timestep `Δt` \[s\] used for the current step's backward-difference rate.
    pub step_dt: f64,
    /// Optional fallback timestep \[s\] used when `SolverState` is not registered
    /// or its clock has not advanced (e.g., standalone unit tests).
    pub fallback_dt: Option<f64>,
    /// Whether an initial snapshot has been recorded.
    pub initialized: bool,
    /// When `Some(dt_macro)`, lock snapshot rotation to once per macroscopic
    /// multirate/dual-time exchange interval so `por.deps_dt = (ε_curr - ε_prev) / dt_macro`
    /// stays constant across all pseudo-time substeps of the exchange.
    pub macro_step_dt: Option<f64>,
    /// Whether the active macroscopic step has already rotated its snapshot.
    pub macro_step_recorded: bool,
}

impl PorosityRateTracker {
    /// Construct a tracker with a fallback timestep `dt` \[s\] for setups without
    /// `SolverState`.
    pub fn with_fallback_dt(dt: f64) -> Self {
        Self {
            fallback_dt: Some(dt),
            ..Self::default()
        }
    }

    /// Reset snapshot tracking state while retaining allocated vector capacity.
    pub fn reset(&mut self) {
        self.last_time = 0.0;
        self.step_dt = 0.0;
        self.initialized = false;
        self.macro_step_dt = None;
        self.macro_step_recorded = false;
    }

    /// Begin a macroscopic multirate/dual-time exchange interval of duration
    /// `dt_macro` \[s\]. The first `deposit_points_system` call in this interval
    /// rotates `eps_prev <- eps_curr` and computes
    /// `deps_dt = (eps_curr - eps_prev) / dt_macro`, holding it fixed across
    /// all subsequent pseudo-time substeps until [`Self::end_macro_step`].
    pub fn begin_macro_step(&mut self, dt_macro: f64) {
        self.macro_step_dt = if dt_macro > 0.0 { Some(dt_macro) } else { None };
        self.macro_step_recorded = false;
    }

    /// End the active macroscopic multirate/dual-time exchange interval.
    pub fn end_macro_step(&mut self) {
        self.macro_step_dt = None;
        self.macro_step_recorded = false;
    }

    /// Record the freshly deposited `por.eps` snapshot and populate
    /// `por.deps_dt` via [`PorosityField::update_deps_dt`].
    ///
    /// Allocation-free after the first call at a given mesh size `n`.
    pub fn record_and_update(
        &mut self,
        por: &mut PorosityField,
        current_time: f64,
        is_new_step: bool,
    ) {
        let n = por.eps.len();
        if !self.initialized || self.eps_curr.len() != n || self.eps_prev.len() != n {
            self.eps_curr.resize(n, 1.0);
            self.eps_prev.resize(n, 1.0);
            self.eps_curr.copy_from_slice(&por.eps);
            self.eps_prev.copy_from_slice(&por.eps);
            self.last_time = current_time;
            self.step_dt = 0.0;
            self.initialized = true;
            if self.macro_step_dt.is_some() {
                self.macro_step_recorded = true;
            }
            por.deps_dt.resize(n, 0.0);
            por.deps_dt.fill(0.0);
            return;
        }

        if let Some(dt_macro) = self.macro_step_dt {
            if is_new_step && !self.macro_step_recorded {
                std::mem::swap(&mut self.eps_prev, &mut self.eps_curr);
                self.eps_curr.copy_from_slice(&por.eps);
                self.last_time = current_time;
                self.step_dt = dt_macro;
                self.macro_step_recorded = true;
            }
            por.update_deps_dt(&self.eps_prev, self.step_dt);
            return;
        }

        if is_new_step {
            std::mem::swap(&mut self.eps_prev, &mut self.eps_curr);
            self.eps_curr.copy_from_slice(&por.eps);
            let elapsed = current_time - self.last_time;
            let dt = if elapsed > 0.0 {
                elapsed
            } else {
                self.fallback_dt.unwrap_or(0.0)
            };
            self.last_time = current_time;
            self.step_dt = if dt > 0.0 { dt } else { 0.0 };
        }

        por.update_deps_dt(&self.eps_prev, self.step_dt);
    }
}

/// CFD sub-App system (`PreHalo`): conservatively deposit [`PeriPointSet`] into
/// [`PorosityField`], record [`DepositionStats`], and — when
/// [`PorosityRateTracker`] is registered — populate [`PorosityField::deps_dt`]
/// from the previous-step void-fraction snapshot.
///
/// Under `feature = "mpi-routing"`, synchronizes exported local PD points
/// across MPI ranks into `MpiCouplingBuffers` once per coupling step and
/// deposits onto each rank's owned cells using [`GlobalUniformGrid`].
#[allow(clippy::too_many_arguments)]
pub fn deposit_points_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    points: Res<PeriPointSet>,
    cfg: Res<PorosityConfig>,
    solver: Option<Res<SolverState>>,
    mut tracker: Option<ResMut<PorosityRateTracker>>,
    mut stats: ResMut<DepositionStats>,
    mesh_cfg: Option<Res<UniformMeshConfig>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    #[cfg(feature = "mpi-routing")] mut mpi_bufs: Option<ResMut<MpiCouplingBuffers>>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let global = match mesh_cfg.as_deref() {
        Some(c) => GlobalUniformGrid::from_mesh_config(c),
        None => GlobalUniformGrid::from_serial_mesh(&mesh),
    };
    let (current_time, is_new_step) = match solver.as_deref() {
        Some(s) => (s.time, s.rk_stage == RkStage::First),
        None => (0.0, true),
    };

    #[cfg(feature = "mpi-routing")]
    {
        if let (Some(comm_res), Some(bufs)) = (comm.as_deref(), mpi_bufs.as_deref_mut()) {
            bufs.configure_subdomain(&mesh, &global, *cfg);
            if is_new_step || !bufs.points_synced {
                bufs.sync_points(comm_res.0.as_ref(), &points.points);
            }
            *stats =
                deposit_solid_fraction_global(&mesh, &global, bufs.global_points(), &mut por, *cfg);
        } else {
            *stats = deposit_solid_fraction_global(&mesh, &global, &points.points, &mut por, *cfg);
        }
    }
    #[cfg(not(feature = "mpi-routing"))]
    {
        *stats = deposit_solid_fraction_global(&mesh, &global, &points.points, &mut por, *cfg);
    }

    if let Some(tracker) = tracker.as_deref_mut() {
        tracker.record_and_update(&mut por, current_time, is_new_step);
    }
}

/// CFD sub-App system (`Output`): interpolate intrinsic gas state back to each
/// point in [`PeriPointSet`] and publish [`InterpolatedGasField`].
///
/// Under `feature = "mpi-routing"`, reduces partial stencil contributions
/// across MPI ranks and writes this rank's owned point slice into
/// [`InterpolatedGasField::states`].
#[allow(clippy::too_many_arguments)]
pub fn interpolate_gas_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    points: Res<PeriPointSet>,
    cfg: Res<PorosityConfig>,
    mut gas: ResMut<InterpolatedGasField>,
    mesh_cfg: Option<Res<UniformMeshConfig>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    #[cfg(feature = "mpi-routing")] mut mpi_bufs: Option<ResMut<MpiCouplingBuffers>>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let global = match mesh_cfg.as_deref() {
        Some(c) => GlobalUniformGrid::from_mesh_config(c),
        None => GlobalUniformGrid::from_serial_mesh(&mesh),
    };

    #[cfg(feature = "mpi-routing")]
    {
        if let (Some(comm_res), Some(bufs)) = (comm.as_deref(), mpi_bufs.as_deref_mut()) {
            if comm_res.size() > 1 {
                bufs.configure_subdomain(&mesh, &global, *cfg);
                if !bufs.points_synced {
                    bufs.sync_points(comm_res.0.as_ref(), &points.points);
                }
                interpolate_gas_to_points_mpi_into(
                    &mesh,
                    &global,
                    &state,
                    &por,
                    &*eos.0,
                    *cfg,
                    comm_res.0.as_ref(),
                    bufs,
                    &mut gas.states,
                );
                return;
            }
        }
    }

    interpolate_gas_to_points_global_into(
        &mesh,
        &global,
        &state,
        &por,
        &*eos.0,
        &points.points,
        *cfg,
        &mut gas.states,
    );
}

/// Populate a SOIL `Atom` + `PeriAtom` store with the given [`PeriPoint`]s via
/// [`ParticleStore`] (respecting SOIL's store-controlled layout).
#[allow(clippy::unnecessary_cast)]
pub fn push_peri_points(
    atoms: &mut Atom,
    reg: &AtomDataRegistry,
    points: &[PeriPoint],
    density: f64,
) {
    let n = points.len();
    let base = atoms.nlocal() as usize;
    let global = (base + n) as u64;
    {
        let mut store = ParticleStore::new(atoms, reg);
        store.reserve(n);
        for _ in 0..n {
            store
                .push_default_local(global)
                .expect("ParticleStore rejected a PD point row");
        }
    }
    let mut peri = reg.get_mut::<PeriAtom>().expect("PeriAtom not registered");
    for (i, p) in points.iter().enumerate() {
        let idx = base + i;
        atoms.tag[idx] = p.id as u32;
        atoms.pos[idx] = [p.pos[0] as Real, p.pos[1] as Real, p.pos[2] as Real];
        atoms.vel[idx] = [p.vel[0] as Real, p.vel[1] as Real, p.vel[2] as Real];
        let mass = (density * p.volume).max(1e-30);
        atoms.mass[idx] = mass as Real;
        atoms.inv_mass[idx] = (1.0 / mass) as Real;
        peri.ref_pos[idx] = p.pos;
        peri.volume[idx] = p.volume;
    }
}

/// Prepare both coupled sub-Apps (`"peri"` and `"cfd"`) through
/// `grass_multi::SubApps::prepare` so their `Setup` schedules run exactly once
/// before the first `CouplePhase::Export`, and `tick_n_times` sees
/// `ParticipantState::Prepared` without re-running setup.
fn prepare_coupled_subapps(parent: &App) {
    if let Some(cell) = parent.resource_cell(TypeId::of::<SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<SubApps>() {
            subs.prepare("peri");
            subs.prepare("cfd");
        }
    }
}

/// Assemble a `grass_multi` parent [`App`] joining a PD (`peri`) sub-App and a
/// CFD (`cfd`) sub-App with the four-phase [`CouplePhase`] schedule:
/// `Export -> TickCfd -> Import -> TickPeri`.
///
/// Both sub-Apps are configured with the seam resources (`PeriPointSet`,
/// `InterpolatedGasField`, `DepositionStats`, `PorosityConfig`) and the CFD
/// deposition + interpolation systems, then prepared once via
/// `grass_multi::SubApps::prepare` after `parent.prepare()`.
pub fn couple_peri_cfd(mut peri: App, mut cfd: App, cfg: PorosityConfig) -> App {
    peri.add_resource(InterpolatedGasField::default());
    if peri.get_resource_ref::<PeriSolidFraction>().is_none() {
        peri.add_resource(PeriSolidFraction::default());
    }

    cfd.add_resource(cfg);
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    if cfd.get_resource_ref::<PorosityRateTracker>().is_none() {
        cfd.add_resource(PorosityRateTracker::default());
    }
    #[cfg(feature = "mpi-routing")]
    if cfd.get_resource_ref::<MpiCouplingBuffers>().is_none() {
        cfd.add_resource(MpiCouplingBuffers::default());
    }
    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    // Note: do not call `peri.prepare()` / `cfd.prepare()` before
    // `parent.add_subapp_typed` — preparing beforehand causes sub-App `Setup`
    // systems (such as `PeriLatticePlugin::peri_lattice_insert`) to execute twice.
    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points, CouplePhase::Export);
    parent.add_update_system(tick_n_times::<CfdNs>(1), CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();
    prepare_coupled_subapps(&parent);
    parent
}

/// Assemble a `grass_multi` parent [`App`] for two-way Rung F2 momentum
/// coupling (`Export -> TickCfd (cfd_substeps) -> Import -> TickPeri`).
///
/// Wires [`crate::drag::darcy_forchheimer_source_system`] in `MeshScheduleSet::PostFlux` on
/// the CFD sub-App and imports both [`InterpolatedGasField`] and
/// [`InterphaseForceField`] into `PeriNs`. Pass `cfd_substeps = 3` for TVD-RK3
/// (matching `StageWeightScheme::TvdRk3`) or `1` for Forward Euler (matching
/// `StageWeightScheme::ForwardEuler`).
pub fn couple_peri_cfd_momentum(
    mut peri: App,
    mut cfd: App,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    permeability: PointPermeability,
    cfd_substeps: usize,
) -> App {
    peri.add_resource(InterpolatedGasField::default());
    peri.add_resource(InterphaseForceField::default());
    if peri.get_resource_ref::<PeriSolidFraction>().is_none() {
        peri.add_resource(PeriSolidFraction::default());
    }

    cfd.add_resource(porosity_cfg);
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    if cfd.get_resource_ref::<PorosityRateTracker>().is_none() {
        cfd.add_resource(PorosityRateTracker::default());
    }
    cfd.add_resource(drag_cfg);
    cfd.add_resource(permeability);
    cfd.add_resource(InterphaseForceField::default());
    #[cfg(feature = "mpi-routing")]
    if cfd.get_resource_ref::<MpiCouplingBuffers>().is_none() {
        cfd.add_resource(MpiCouplingBuffers::default());
    }
    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    #[cfg(feature = "mpi-routing")]
    {
        cfd.add_update_system(record_drag_sharpening_mpi_system, MeshScheduleSet::PreFlux);
        cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    }
    #[cfg(not(feature = "mpi-routing"))]
    {
        cfd.add_update_system(
            crate::drag::record_drag_viscosity_system,
            MeshScheduleSet::PreFlux,
        );
        cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    }
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    // Note: do not call `peri.prepare()` / `cfd.prepare()` before
    // `parent.add_subapp_typed` — preparing beforehand causes sub-App `Setup`
    // systems (such as `PeriLatticePlugin::peri_lattice_insert`) to execute twice.
    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points, CouplePhase::Export);
    parent.add_update_system(tick_n_times::<CfdNs>(cfd_substeps), CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_interphase_forces, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();
    prepare_coupled_subapps(&parent);
    parent
}

/// Mutate a resource of type `T` on a named sub-App from the driver.
pub fn with_subapp_resource<T: 'static>(parent: &App, sub: &str, f: impl FnOnce(&mut T)) {
    let subs = parent.get_resource_ref::<SubApps>().unwrap();
    let participant = subs.find(sub).unwrap();
    let cell = participant.resource_cell(TypeId::of::<T>()).unwrap();
    f(cell.borrow_mut().downcast_mut::<T>().unwrap());
}

/// Read a `Copy` resource of type `T` from a named sub-App.
pub fn read_subapp_resource<T: Copy + 'static>(parent: &App, sub: &str) -> T {
    let subs = parent.get_resource_ref::<SubApps>().unwrap();
    let participant = subs.find(sub).unwrap();
    let cell = participant
        .resource_cell(TypeId::of::<T>())
        .unwrap()
        .borrow();
    *cell.downcast_ref::<T>().unwrap()
}

/// Read a resource of type `T` by reference from a named sub-App.
pub fn inspect_subapp_resource<T: 'static, R>(
    parent: &App,
    sub: &str,
    f: impl FnOnce(&T) -> R,
) -> R {
    let subs = parent.get_resource_ref::<SubApps>().unwrap();
    let participant = subs.find(sub).unwrap();
    let cell = participant
        .resource_cell(TypeId::of::<T>())
        .unwrap()
        .borrow();
    f(cell.downcast_ref::<T>().unwrap())
}

#[allow(dead_code)]
fn _vec3_shared(_: Vec3) {}

// ─── MPI-routed cross-rank coupling (`feature = "mpi-routing"`) ──────────────

#[cfg(feature = "mpi-routing")]
mod mpi_routing {
    use std::ops::Range;

    use cfd_eos::{Eos, EosResource, Viscosity};
    use cfd_solver::{RkStage, SolverState};
    use cfd_state::CfdState;
    use field_core::{FieldRegistry, FvMesh, StructuredMesh, UniformMesh};
    use grass_mpi::{CommBackend, CommResource, SendRecvOp};

    use crate::mpi_util::SendRecvOpsStore;
    use grass_scheduler::{Res, ResMut};

    use crate::deposit::{
        deposit_solid_fraction_global, DepositionStats, GlobalUniformGrid, PeriPoint, PeriPointSet,
        PorosityConfig, PorosityField,
    };
    use crate::drag::{
        anisotropic_beta_sec, anisotropic_forchheimer_b, coupled_rate_share, eval_cell_drag_mu,
        point_implicit_darcy_forchheimer_at_pressure, safe_predictor_mass_and_vel, solve_spd_3x3,
        sym3_matvec, AnisotropicPermeability, DragConfig, DragExchangeTotals, DragIntegration,
        DragScratchBuffers, DragViscosity, InterphaseForceField, KlinkenbergSlip, PermeabilityLaw,
        PointForce, PointPermeability, PrincipalRotation,
    };
    use crate::heat::{
        ltne_deposition_cap, ltne_deposition_fill_terms, ltne_deposition_mu,
        ltne_deposition_share, CfdEnergySourceField, HeatExchangeConfig, HeatTransferCorrelation,
        InterphaseHeatTransfer, PeriPointThermal,
    };
    use crate::interp::{cell_pressure_gradient, GasStateAtPoint};
    use crate::point_source::{deposit_point_mass_energy_rates_global, PointMassEnergySourceField};
    use crate::viscous_porous::InterfaceSharpeningConfig;

    /// Stride (number of `f64`s) for flat SoA packing of [`PeriPoint`]:
    /// `[id, pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, volume]`.
    const POINT_STRIDE: usize = 8;

    /// Stride (number of `f64`s) for flat SoA reduction of [`GasStateAtPoint`]:
    /// `[rho, u, v, w, p, temp, eps, gp_x, gp_y, gp_z]`.
    const GAS_STATE_STRIDE: usize = 10;

    /// Stride (number of `f64`s) for flat SoA reduction of drag gather state:
    /// `[rho, u, v, w, eps, gp_x, gp_y, gp_z, m_g_pred, u_pred_x, u_pred_y, u_pred_z, p_gas, t_gas]`.
    const DRAG_GATHER_STRIDE: usize = 14;

    /// Stride (number of `f64`s) for forward scatter of drag closure results:
    /// `[f_drag_x, f_drag_y, f_drag_z, drag_work]`.
    const DRAG_SCATTER_STRIDE: usize = 4;

    /// Stride (number of `f64`s) for forward scatter of explicit drag closure
    /// results plus per-point tangent drag conductance:
    /// `[f_drag_x, f_drag_y, f_drag_z, drag_work, v_bulk * B_tan_{xx,yy,zz,xy,xz,yz}]`.
    const DRAG_EXPLICIT_SCATTER_STRIDE: usize = 10;

    /// Stride (number of `f64`s) for forward scatter of cell-exact point-implicit
    /// per-point parameters: `[v_bulk, law_tag, p0..p6, has_rot, r00..r22, b_klink, phi_lo, phi_hi, p_floor, max_slip]`.
    const CELL_EXACT_SCATTER_STRIDE: usize = 24;

    /// Pack a [`PermeabilityLaw`] into 23 `f64`s
    /// (`[tag, p0..p6, has_rot, r00..r22, b_klink, phi_lo, phi_hi, p_floor, max_slip]`)
    /// for allocation-free MPI forward scatter to overlapping CFD ranks.
    #[inline]
    fn pack_cell_exact_law(
        law: &PermeabilityLaw,
        default_law: &PermeabilityLaw,
        eps_p: f64,
    ) -> [f64; 23] {
        let mut out = [0.0f64; 23];
        if let Some(slip) = law.klinkenberg_slip() {
            out[18] = slip.b_klinkenberg;
            out[19] = slip.phi_ramp_lo;
            out[20] = slip.phi_ramp_hi;
            out[21] = slip.p_floor;
            out[22] = slip.max_slip_factor;
        }
        let law = law.base_without_klinkenberg();
        let default_law = default_law.base_without_klinkenberg();
        let base_packed: [f64; 8] = match law {
            PermeabilityLaw::Zero => [0.0; 8],
            PermeabilityLaw::Constant {
                permeability,
                forchheimer,
            } => [1.0, *permeability, *forchheimer, 0.0, 0.0, 0.0, 0.0, 0.0],
            PermeabilityLaw::KozenyCarman {
                k_ref,
                eps_ref,
                forchheimer_ref,
            } => [2.0, *k_ref, *eps_ref, *forchheimer_ref, 0.0, 0.0, 0.0, 0.0],
            PermeabilityLaw::Ergun { diameter } => [3.0, *diameter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            PermeabilityLaw::MacDonald { diameter } => {
                [4.0, *diameter, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            }
            PermeabilityLaw::DaviesFibrous {
                fiber_diameter,
                forchheimer_cf,
            } => [5.0, *fiber_diameter, *forchheimer_cf, 0.0, 0.0, 0.0, 0.0, 0.0],
            PermeabilityLaw::Tabulated(table) => {
                if let PermeabilityLaw::Tabulated(def) = default_law {
                    if std::sync::Arc::ptr_eq(table, def) || table == def {
                        out[0] = 6.0;
                        return out;
                    }
                }
                let (inv_k, beta_f) = law.inv_k_and_beta_f(eps_p);
                [7.0, inv_k, beta_f, 0.0, 0.0, 0.0, 0.0, 0.0]
            }
            PermeabilityLaw::Anisotropic(aniso) => {
                if let Some(rot) = aniso.principal_rotation().filter(|r| !r.is_identity()) {
                    out[8] = 1.0;
                    out[9..18].copy_from_slice(&rot.as_row_major());
                }
                match aniso.unrotated_base() {
                    AnisotropicPermeability::Constant {
                        permeability,
                        forchheimer,
                    } => [
                        8.0,
                        permeability[0],
                        permeability[1],
                        permeability[2],
                        forchheimer[0],
                        forchheimer[1],
                        forchheimer[2],
                        0.0,
                    ],
                    AnisotropicPermeability::KozenyCarman {
                        k_ref,
                        eps_ref,
                        forchheimer_ref,
                    } => [
                        9.0,
                        k_ref[0],
                        k_ref[1],
                        k_ref[2],
                        *eps_ref,
                        forchheimer_ref[0],
                        forchheimer_ref[1],
                        forchheimer_ref[2],
                    ],
                    AnisotropicPermeability::Tabulated(tables) => {
                        let mut matches_default = false;
                        if let PermeabilityLaw::Anisotropic(def_aniso) = default_law {
                            if let AnisotropicPermeability::Tabulated(def) =
                                def_aniso.unrotated_base()
                            {
                                if (std::sync::Arc::ptr_eq(&tables[0], &def[0])
                                    || tables[0] == def[0])
                                    && (std::sync::Arc::ptr_eq(&tables[1], &def[1])
                                        || tables[1] == def[1])
                                    && (std::sync::Arc::ptr_eq(&tables[2], &def[2])
                                        || tables[2] == def[2])
                                {
                                    matches_default = true;
                                }
                            }
                        }
                        if matches_default {
                            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        } else {
                            let (ik, bf) = law.inv_k_and_beta_f_tensor(eps_p);
                            [11.0, ik[0], ik[1], ik[2], bf[0], bf[1], bf[2], 0.0]
                        }
                    }
                    AnisotropicPermeability::Tabulated2D {
                        bundle,
                        fiber_diameter,
                    } => {
                        let mut matches_default = false;
                        if let PermeabilityLaw::Anisotropic(def_aniso) = default_law {
                            if let AnisotropicPermeability::Tabulated2D {
                                bundle: def_bundle,
                                fiber_diameter: def_df,
                            } = def_aniso.unrotated_base()
                            {
                                if (std::sync::Arc::ptr_eq(bundle, def_bundle)
                                    || bundle == def_bundle)
                                    && (*fiber_diameter == *def_df)
                                {
                                    matches_default = true;
                                }
                            }
                        }
                        if matches_default {
                            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        } else {
                            let (ik, bf) = law.inv_k_and_beta_f_tensor(eps_p);
                            [11.0, ik[0], ik[1], ik[2], bf[0], bf[1], bf[2], 0.0]
                        }
                    }
                    AnisotropicPermeability::Rotated { .. } => {
                        unreachable!("unrotated_base peels Rotated")
                    }
                }
            }
            PermeabilityLaw::Klinkenberg(_) => {
                unreachable!("base_without_klinkenberg peels Klinkenberg")
            }
        };
        out[0..8].copy_from_slice(&base_packed);
        out
    }

    /// Evaluate principal-axis `beta_df_principal(ec, rho_c, mu, u_loc)` from
    /// a packed 23-`f64` descriptor with optional Klinkenberg slip at `p_c`,
    /// with zero heap allocations.
    #[inline]
    fn eval_packed_beta_df_principal(
        packed: &[f64],
        default_law: &PermeabilityLaw,
        ec: f64,
        rho_c: f64,
        p_c: f64,
        mu: f64,
        u_loc: [f64; 3],
    ) -> [f64; 3] {
        let inv_slip = if packed[18] > 0.0 {
            let slip = KlinkenbergSlip {
                b_klinkenberg: packed[18],
                phi_ramp_lo: packed[19],
                phi_ramp_hi: packed[20],
                p_floor: packed[21],
                max_slip_factor: packed[22],
            };
            let phi = (1.0 - ec.clamp(1e-6, 1.0)).max(0.0);
            1.0 / slip.slip_factor(phi, p_c)
        } else {
            1.0
        };
        let mu_eff = mu * inv_slip;
        let default_law = default_law.base_without_klinkenberg();
        match packed[0] as u8 {
            0 => [0.0; 3],
            1 => {
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = PermeabilityLaw::Constant {
                    permeability: packed[1],
                    forchheimer: packed[2],
                }
                .beta_df(ec, rho_c, mu_eff, speed);
                [b, b, b]
            }
            2 => {
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = PermeabilityLaw::KozenyCarman {
                    k_ref: packed[1],
                    eps_ref: packed[2],
                    forchheimer_ref: packed[3],
                }
                .beta_df(ec, rho_c, mu_eff, speed);
                [b, b, b]
            }
            3 => {
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = PermeabilityLaw::Ergun {
                    diameter: packed[1],
                }
                .beta_df(ec, rho_c, mu_eff, speed);
                [b, b, b]
            }
            4 => {
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = PermeabilityLaw::MacDonald {
                    diameter: packed[1],
                }
                .beta_df(ec, rho_c, mu_eff, speed);
                [b, b, b]
            }
            5 => {
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = PermeabilityLaw::DaviesFibrous {
                    fiber_diameter: packed[1],
                    forchheimer_cf: packed[2],
                }
                .beta_df(ec, rho_c, mu_eff, speed);
                [b, b, b]
            }
            6 | 10 => default_law.beta_df_principal(ec, rho_c, mu_eff, u_loc),
            7 => {
                let e = ec.clamp(1e-6, 1.0);
                let e2 = e * e;
                let speed = (u_loc[0] * u_loc[0] + u_loc[1] * u_loc[1] + u_loc[2] * u_loc[2]).sqrt();
                let b = e2 * mu_eff * packed[1] + e2 * e * rho_c * packed[2] * speed;
                [b, b, b]
            }
            8 => {
                let e = ec.clamp(1e-6, 1.0);
                let e2 = e * e;
                let e3_rho = e2 * e * rho_c;
                let bd = [
                    e2 * mu_eff / packed[1],
                    e2 * mu_eff / packed[2],
                    e2 * mu_eff / packed[3],
                ];
                let bi = [
                    e3_rho * packed[4],
                    e3_rho * packed[5],
                    e3_rho * packed[6],
                ];
                anisotropic_beta_sec(bd, bi, u_loc)
            }
            9 => {
                let e = ec.clamp(1e-6, 1.0);
                let phi = (1.0 - e).max(0.0);
                let eps_ref = packed[4];
                let phi_ref = (1.0 - eps_ref).max(1e-12);
                let e3 = e * e * e;
                let e_ref3 = eps_ref * eps_ref * eps_ref;
                let k_scale = (e_ref3 / e3) * (phi * phi) / (phi_ref * phi_ref);
                let bf_scale = (phi / phi_ref) * (e_ref3 / e3);
                let e2_mu = e * e * mu_eff;
                let e3_rho = e3 * rho_c;
                let bd = [
                    e2_mu * (k_scale / packed[1]),
                    e2_mu * (k_scale / packed[2]),
                    e2_mu * (k_scale / packed[3]),
                ];
                let bi = [
                    e3_rho * packed[5] * bf_scale,
                    e3_rho * packed[6] * bf_scale,
                    e3_rho * packed[7] * bf_scale,
                ];
                anisotropic_beta_sec(bd, bi, u_loc)
            }
            _ => {
                let e = ec.clamp(1e-6, 1.0);
                let e2 = e * e;
                let e3_rho = e2 * e * rho_c;
                let bd = [
                    e2 * mu_eff * packed[1],
                    e2 * mu_eff * packed[2],
                    e2 * mu_eff * packed[3],
                ];
                let bi = [e3_rho * packed[4], e3_rho * packed[5], e3_rho * packed[6]];
                anisotropic_beta_sec(bd, bi, u_loc)
            }
        }
    }

    /// Evaluate the global 3×3 symmetric secant drag tensor `[xx, yy, zz, xy, xz, yz]`
    /// from a packed 23-`f64` descriptor with zero heap allocations.
    #[inline]
    fn eval_packed_beta_df_tensor_global(
        packed: &[f64],
        default_law: &PermeabilityLaw,
        ec: f64,
        rho_c: f64,
        p_c: f64,
        mu: f64,
        u_rel: [f64; 3],
    ) -> [f64; 6] {
        if packed[8] != 0.0 {
            let rot = PrincipalRotation::from_row_major_unchecked([
                packed[9],
                packed[10],
                packed[11],
                packed[12],
                packed[13],
                packed[14],
                packed[15],
                packed[16],
                packed[17],
            ]);
            let u_loc = rot.to_local(u_rel);
            let beta_loc =
                eval_packed_beta_df_principal(packed, default_law, ec, rho_c, p_c, mu, u_loc);
            rot.rotate_diag_tensor(beta_loc)
        } else {
            let beta =
                eval_packed_beta_df_principal(packed, default_law, ec, rho_c, p_c, mu, u_rel);
            [beta[0], beta[1], beta[2], 0.0, 0.0, 0.0]
        }
    }

    /// Stride (number of `f64`s) for flat SoA reduction of LTNE heat gather state:
    /// `[rho_g, u_g, v_g, w_g, t_g, eps_g, cp_g, dT_g]`, where
    /// `dT_g = Σ_c w_{p,c} (T_{g,c} - T_{s,p})` is the stencil-weighted
    /// gas-to-solid temperature difference accumulated from exact per-cell
    /// differences (see [`compute_interphase_heat_exchange_mpi`]).
    const HEAT_GATHER_STRIDE: usize = 8;
    /// Stride of the per-point closure routed forward to CFD ranks:
    /// `[hv_w, D_p]` with `D_p = dT_g`.
    const HEAT_CLOSURE_STRIDE: usize = 2;
    /// Stride of the per-point sliver-guard reduction `[excess, headroom]`.
    const HEAT_CAP_GATHER_STRIDE: usize = 2;

    /// Neumaier compensated accumulation step.
    #[inline]
    fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
        let t = *sum + term;
        if sum.abs() >= term.abs() {
            *comp += (*sum - t) + term;
        } else {
            *comp += (term - t) + *sum;
        }
        *sum = t;
    }

    /// Cache key for per-rank CFD bounding boxes:
    /// `(comm_size, global_dims, process_grid_dims, local_offset, local_dims)`.
    type BoxesCacheKey = (usize, [usize; 3], [i32; 3], [usize; 3], [usize; 3]);

    /// Deduplicate up to 3 axis rank coordinates on the stack.
    #[inline]
    fn unique_axis_ranks(
        stencil: &[(usize, f64)],
        cell_to_axis_rank: &[usize],
        out: &mut [usize; 3],
    ) -> usize {
        let mut len = 0usize;
        for &(g, _) in stencil {
            let r = cell_to_axis_rank[g];
            let mut seen = false;
            for &prev in &out[..len] {
                if prev == r {
                    seen = true;
                    break;
                }
            }
            if !seen {
                out[len] = r;
                len += 1;
            }
        }
        len
    }

    /// Core allocation-free sparse forward exchange of `stride` `f64`s per owned
    /// PD point along a cached CSR neighborhood routing plan.
    #[allow(clippy::too_many_arguments)]
    fn forward_exchange_slices(
        num_ranks: usize,
        local_rank: usize,
        send_counts: &[usize],
        send_displs: &[usize],
        send_point_indices: &[usize],
        recv_counts: &[usize],
        send_flat: &mut Vec<f64>,
        ops_store: &mut SendRecvOpsStore,
        comm: &dyn CommBackend,
        stride: usize,
        owned_values: &[f64],
        routed_out: &mut [f64],
    ) {
        if stride == 0 {
            return;
        }
        let size = num_ranks.max(1);
        let rank = local_rank;
        let n_routed = routed_out.len() / stride;

        if size <= 1 {
            if n_routed > 0 {
                routed_out.copy_from_slice(&owned_values[..n_routed * stride]);
            }
            return;
        }

        // Pack remote sends contiguously into `send_flat`.
        let total_remote_send: usize = send_counts
            .iter()
            .enumerate()
            .filter(|&(r, _)| r != rank)
            .map(|(_, &c)| c)
            .sum();
        send_flat.resize(total_remote_send * stride, 0.0);
        let mut cursor = 0usize;
        for r in 0..size {
            if r == rank {
                continue;
            }
            let d = send_displs[r];
            let c = send_counts[r];
            for j in 0..c {
                let k = send_point_indices[d + j];
                let src_off = k * stride;
                send_flat[cursor..cursor + stride]
                    .copy_from_slice(&owned_values[src_off..src_off + stride]);
                cursor += stride;
            }
        }

        // Copy self-overlapping points directly and post sparse peer ops on the
        // recycled op list (no per-call heap allocation once warmed).
        let mut ops: Vec<SendRecvOp<'_>> = ops_store.take();
        let mut routed_rest = routed_out;
        let mut send_cursor = 0usize;
        for r in 0..size {
            let rc = recv_counts[r];
            let (seg, tail) = routed_rest.split_at_mut(rc * stride);
            routed_rest = tail;
            if r == rank {
                let d = send_displs[rank];
                let c = send_counts[rank];
                debug_assert_eq!(c, rc);
                for j in 0..c {
                    let k = send_point_indices[d + j];
                    let src_off = k * stride;
                    seg[j * stride..(j + 1) * stride]
                        .copy_from_slice(&owned_values[src_off..src_off + stride]);
                }
                continue;
            }
            let sc = send_counts[r];
            let send_slice = if sc > 0 {
                let s = &send_flat[send_cursor..send_cursor + sc * stride];
                send_cursor += sc * stride;
                s
            } else {
                &[]
            };
            if sc > 0 || rc > 0 {
                ops.push(SendRecvOp {
                    dest: if sc > 0 { r as i32 } else { -1 },
                    send_buf: send_slice,
                    source: if rc > 0 { r as i32 } else { -1 },
                    recv_buf: seg,
                });
            }
        }
        if !ops.is_empty() {
            comm.sendrecv_batch_f64_into(&mut ops);
        }
        ops_store.restore(ops);
    }

    /// Bit-exact, order-independent minimum used by
    /// [`MpiCouplingBuffers::reverse_reduce_min_f64`].
    ///
    /// Orders `-0.0 < +0.0` and propagates NaN (any NaN copy yields NaN), so
    /// for non-NaN inputs the result is a pure function of the multiset of
    /// routed copies and therefore bit-identical under any rank decomposition
    /// (plain `f64::min` may return either signed zero on a tie, and silently
    /// drops NaN).
    #[inline(always)]
    fn min_f64_total(acc: f64, x: f64) -> f64 {
        if acc.is_nan() || x.is_nan() {
            f64::NAN
        } else if x < acc || (x == acc && x.is_sign_negative()) {
            x
        } else {
            acc
        }
    }

    /// Core allocation-free sparse reverse scatter-reduce of `stride` `f64`s
    /// per routed point back to owning PD ranks in deterministic CFD-rank order.
    ///
    /// Every owned slot starts at `identity` and each routed copy is folded in
    /// with `combine(acc, copy)`, visiting source CFD ranks in ascending order
    /// (`identity = 0.0`, `combine = +` reproduces the historical sum exactly).
    #[allow(clippy::too_many_arguments)]
    fn reverse_reduce_slices(
        num_ranks: usize,
        local_rank: usize,
        local_count: usize,
        send_counts: &[usize],
        send_displs: &[usize],
        send_point_indices: &[usize],
        recv_counts: &[usize],
        recv_displs: &[usize],
        recv_flat: &mut Vec<f64>,
        ops_store: &mut SendRecvOpsStore,
        comm: &dyn CommBackend,
        stride: usize,
        routed_partials: &[f64],
        owned_reduced_out: &mut [f64],
        identity: f64,
        combine: impl Fn(f64, f64) -> f64,
    ) {
        if stride == 0 {
            return;
        }
        let size = num_ranks.max(1);
        let rank = local_rank;

        owned_reduced_out.fill(identity);

        if size <= 1 {
            // One rank: every owned point is its own single routed copy, and a
            // reduction over one copy is that copy (bit-for-bit, for any op).
            let n = local_count * stride;
            if n > 0 {
                owned_reduced_out.copy_from_slice(&routed_partials[..n]);
            }
            return;
        }

        let total_send = send_point_indices.len();
        recv_flat.resize(total_send * stride, 0.0);
        {
            let mut ops: Vec<SendRecvOp<'_>> = ops_store.take();
            let mut recv_rest = recv_flat.as_mut_slice();
            for r in 0..size {
                let sc = send_counts[r];
                let rc = recv_counts[r];
                let (seg, tail) = recv_rest.split_at_mut(sc * stride);
                recv_rest = tail;
                let partial_off = recv_displs[r] * stride;
                if r == rank {
                    debug_assert_eq!(sc, rc);
                    if rc > 0 {
                        seg.copy_from_slice(
                            &routed_partials[partial_off..partial_off + rc * stride],
                        );
                    }
                    continue;
                }
                let send_slice = if rc > 0 {
                    &routed_partials[partial_off..partial_off + rc * stride]
                } else {
                    &[]
                };
                if rc > 0 || sc > 0 {
                    ops.push(SendRecvOp {
                        dest: if rc > 0 { r as i32 } else { -1 },
                        send_buf: send_slice,
                        source: if sc > 0 { r as i32 } else { -1 },
                        recv_buf: seg,
                    });
                }
            }
            if !ops.is_empty() {
                comm.sendrecv_batch_f64_into(&mut ops);
            }
            ops_store.restore(ops);
        }

        // Fold contributions from overlapping CFD ranks in deterministic rank order.
        for r in 0..size {
            let d = send_displs[r];
            let c = send_counts[r];
            for j in 0..c {
                let k = send_point_indices[d + j];
                let src_off = (d + j) * stride;
                let dst_off = k * stride;
                for m in 0..stride {
                    owned_reduced_out[dst_off + m] =
                        combine(owned_reduced_out[dst_off + m], recv_flat[src_off + m]);
                }
            }
        }
    }

    /// Reusable Structure-of-Arrays (SoA) cross-rank exchange buffers for
    /// MPI-routed PD ↔ CFD coupling using bounding-box-filtered neighborhood
    /// halo routing.
    ///
    /// Registered automatically on `CfdNs` by [`crate::seam::couple_peri_cfd`],
    /// [`crate::seam::couple_peri_cfd_momentum`],
    /// [`crate::heat::couple_peri_cfd_thermal`], and
    /// [`crate::drag::DarcyForchheimerPlugin`] when `feature = "mpi-routing"`
    /// is enabled.
    ///
    /// Each rank caches the per-rank CFD cell bounding boxes and routes only
    /// those PD points whose deposition/interpolation stencil overlaps each
    /// target CFD rank's bounding box (`O(N_local + N_halo)` compute and
    /// storage per rank instead of `O(N_global)` all-gather/all-reduce).
    /// Interpolated gas states are reduced back only to owning PD ranks, where
    /// nonlinear interphase closures are evaluated once per owned point and
    /// scattered forward only to overlapping CFD ranks.
    ///
    /// All staging, gather, and reduction arrays are contiguous flat `Vec`
    /// buffers reused across timesteps with zero per-step heap allocations once
    /// sized (and zero `f64` atomics or per-point hash maps for future GPU
    /// compatibility).
    #[derive(Clone, Debug, Default)]
    pub struct MpiCouplingBuffers {
        /// Cached global uniform-grid descriptor from `UniformMeshConfig`.
        pub global_grid: Option<GlobalUniformGrid>,
        /// Number of local PD points owned by each rank (`len == comm.size()`).
        pub counts: Vec<usize>,
        /// Prefix displacement of each rank's points in the global point ordering.
        pub displs: Vec<usize>,
        /// This rank's index in `0..num_ranks`.
        pub local_rank: usize,
        /// Total number of ranks observed at the last sync.
        pub num_ranks: usize,
        /// Starting index of this rank's local points in the global point ordering.
        pub local_offset: usize,
        /// Number of this rank's local points.
        pub local_count: usize,
        /// Routed PD points whose deposition/interpolation stencil overlaps this
        /// rank's CFD subdomain (falls back to all points when no CFD subdomain
        /// has been configured).
        pub global_points: Vec<PeriPoint>,
        /// Whether routed points have been synced at least once.
        pub(crate) points_synced: bool,
        /// Per-point permeability laws for this rank's owned PD points (empty
        /// when a uniform law is used).
        pub global_laws: Vec<PermeabilityLaw>,
        /// Whether `global_laws` has been synced for the current step.
        pub(crate) laws_synced: bool,
        /// Per-point solid temperatures \[K\] for this rank's owned PD points.
        pub global_solid_temps: Vec<f64>,
        /// Local `PeriNs` atom indices corresponding to this rank's thermal points.
        pub local_point_indices: Vec<usize>,
        /// Routed per-point mass injection rates [kg/s] overlapping this rank's
        /// CFD subdomain.
        pub global_mdot: Vec<f64>,
        /// Routed per-point energy injection rates \[W\] overlapping this rank's
        /// CFD subdomain.
        pub global_edot: Vec<f64>,

        // ── Bounding-box-filtered neighborhood routing state ─────────────────
        /// Cached local PD points owned by this rank (`len == local_count`).
        local_points: Vec<PeriPoint>,
        /// Whether local CFD subdomain metadata has been configured.
        subdomain_configured: bool,
        local_cfd_offset: [usize; 3],
        local_cfd_dims: [usize; 3],
        process_grid_dims: [i32; 3],
        routed_cfg: Option<PorosityConfig>,

        /// Cached per-rank CFD cell bounding boxes `[i0, i1, j0, j1, k0, k1]`.
        rank_boxes: Vec<[usize; 6]>,
        boxes_cache_key: Option<BoxesCacheKey>,

        /// O(1) Cartesian cell-to-rank lookup tables.
        cartesian_lookup_valid: bool,
        cart_dims: [usize; 3],
        cell_to_px: Vec<usize>,
        cell_to_py: Vec<usize>,
        cell_to_pz: Vec<usize>,
        grid_to_rank: Vec<usize>,

        /// CSR forward routing plan: owned PD point indices routed to each CFD rank.
        send_counts: Vec<usize>,
        send_displs: Vec<usize>,
        send_point_indices: Vec<usize>,
        send_write_cursor: Vec<usize>,

        /// CSR receive counts/displacements of routed PD points arriving from each
        /// owning PD rank into `global_points`.
        recv_counts: Vec<usize>,
        recv_displs: Vec<usize>,

        // Flat SoA staging & reduction buffers (reused across steps).
        meta_send_flat: Vec<f64>,
        meta_recv_flat: Vec<f64>,
        box_recv_flat: Vec<f64>,
        send_flat: Vec<f64>,
        recv_flat: Vec<f64>,
        /// Recycled per-peer op list shared by every sparse peer exchange of
        /// these buffers (forward exchange, reverse reductions, rank-box and
        /// routing-metadata exchanges); only its capacity persists.
        peer_ops: SendRecvOpsStore,
        partial_soa: Vec<f64>,
        owned_reduced_soa: Vec<f64>,
        owned_closure_flat: Vec<f64>,
        routed_closure_flat: Vec<f64>,
        recv_scratch: Vec<f64>,
        drag_rhs_scratch: Vec<[f64; 4]>,
        gamma_cell_scratch: Vec<f64>,
        gamma_cell_scratch_y: Vec<f64>,
        gamma_cell_scratch_z: Vec<f64>,
        gamma_cell_scratch_xy: Vec<f64>,
        gamma_cell_scratch_xz: Vec<f64>,
        gamma_cell_scratch_yz: Vec<f64>,
        gamma_cell_valid: bool,
        stage_forces_scratch: Vec<PointForce>,
        heat_cell_temp: Vec<f64>,
        heat_routed_ts: Vec<f64>,
        heat_routed_hv_d: Vec<f64>,
        heat_routed_mu: Vec<f64>,
        pi_scratch: DragScratchBuffers,
        /// `InterfaceSharpeningConfig::phi_threshold` recorded for the routed
        /// Darcy–Forchheimer drag by [`record_drag_sharpening_mpi_system`]
        /// (`0.0` = sharpening disabled, the default).
        pub(crate) drag_phi_threshold: f64,
        /// Optional [`Viscosity`] recorded by [`record_drag_sharpening_mpi_system`].
        pub(crate) drag_viscosity_law: Option<Viscosity>,
        /// Per routed point, the reciprocal of the globally reduced
        /// solid-dominated stencil weight `1 / W_s,p` used by sharpened drag
        /// stencils, or `0.0` when the point's stencil touches no
        /// solid-dominated cell (serial semantics: keep the raw stencil).
        drag_sharpen_inv_ws: Vec<f64>,
        /// Per routed point, `[mode, scale]` of the sharpened LTNE heat
        /// stencil (see [`sharpened_heat_weight`]); empty when sharpening is
        /// disabled.
        heat_sharpen_mode_scale: Vec<f64>,
        /// Per owned point, the sharpened LTNE heat stencil mode (`3.0` =
        /// deep-interior solid point that exchanges no heat with the gas).
        heat_owned_mode: Vec<f64>,
        /// Per local cell (`n_cells_total`), `1` for a solid-dominated interior
        /// cell with at least one gas-dominated face neighbour (the serial
        /// `is_iface_solid` mask of surface-only heat exchange), else `0`.
        heat_iface_mask: Vec<u8>,
    }

    impl MpiCouplingBuffers {
        /// Record the global uniform grid for subsequent MPI-routed stages.
        #[inline]
        pub fn set_global_grid(&mut self, global: GlobalUniformGrid) {
            self.global_grid = Some(global);
        }

        /// Record this rank's CFD subdomain bounding box and deposition config
        /// so subsequent point syncs use bounding-box-filtered neighborhood
        /// halo routing.
        #[inline]
        pub fn configure_subdomain(
            &mut self,
            mesh: &UniformMesh,
            global: &GlobalUniformGrid,
            cfg: PorosityConfig,
        ) {
            if self.global_grid.as_ref() != Some(global) {
                self.global_grid = Some(global.clone());
            }
            self.local_cfd_offset = global.local_offset(mesh);
            self.local_cfd_dims = mesh.dims();
            self.process_grid_dims = mesh.process_grid().0;
            self.routed_cfg = Some(cfg);
            self.subdomain_configured = true;
        }

        /// Slice of PD points routed to this rank's CFD subdomain (all points
        /// whose deposition/interpolation stencil overlaps this rank's owned
        /// CFD bounding box).
        #[inline]
        pub fn global_points(&self) -> &[PeriPoint] {
            &self.global_points
        }

        /// Read-only slice of PD points routed to this rank's CFD subdomain
        /// (identical to [`Self::global_points`]).
        #[inline]
        pub fn routed_points(&self) -> &[PeriPoint] {
            &self.global_points
        }

        /// Number of PD points routed to this rank's CFD subdomain.
        #[inline]
        pub fn routed_point_count(&self) -> usize {
            self.global_points.len()
        }

        /// Read-only slice of local PD points owned by this rank as of the last
        /// [`Self::sync_points`] call.
        #[inline]
        pub fn local_points(&self) -> &[PeriPoint] {
            &self.local_points
        }

        /// Number of local PD points owned by this rank.
        #[inline]
        pub fn local_point_count(&self) -> usize {
            self.local_count
        }

        /// Index range in the global point ordering owned by this rank.
        #[inline]
        pub fn local_range(&self) -> Range<usize> {
            self.local_offset..(self.local_offset + self.local_count)
        }

        /// Whether [`Self::sync_points`] has populated the routing plan at
        /// least once.
        #[inline]
        pub fn is_points_synced(&self) -> bool {
            self.points_synced
        }

        /// Whether CFD subdomain bounding-box routing has been configured via
        /// [`Self::configure_subdomain`].
        #[inline]
        pub fn is_subdomain_configured(&self) -> bool {
            self.subdomain_configured
        }

        /// Porosity deposition/interpolation configuration used to build the
        /// current bounding-box routing plan, if configured.
        #[inline]
        pub fn routed_porosity_config(&self) -> Option<PorosityConfig> {
            self.routed_cfg
        }

        /// Cached per-rank CFD cell bounding boxes `[i0, i1, j0, j1, k0, k1]`
        /// (half-open global cell index ranges). Empty when subdomain routing
        /// has not been built for multi-rank execution.
        #[inline]
        pub fn rank_boxes(&self) -> &[[usize; 6]] {
            &self.rank_boxes
        }

        /// CSR forward-routing counts: `send_counts()[r]` is the number of
        /// owned PD points on this rank routed to CFD rank `r`.
        #[inline]
        pub fn send_counts(&self) -> &[usize] {
            &self.send_counts
        }

        /// CSR forward-routing displacements into [`Self::send_point_indices`]
        /// for each target CFD rank.
        #[inline]
        pub fn send_displs(&self) -> &[usize] {
            &self.send_displs
        }

        /// Flat CSR array of local owned PD point indices routed to each target
        /// CFD rank, indexed by [`Self::send_displs`] and [`Self::send_counts`].
        #[inline]
        pub fn send_point_indices(&self) -> &[usize] {
            &self.send_point_indices
        }

        /// Read-only slice of owned local PD point indices routed to target CFD
        /// rank `rank` (empty if `rank` is out of bounds or receives no points).
        #[inline]
        pub fn send_indices_for_rank(&self, rank: usize) -> &[usize] {
            if rank >= self.send_counts.len() {
                return &[];
            }
            let d = self.send_displs[rank];
            let c = self.send_counts[rank];
            &self.send_point_indices[d..d + c]
        }

        /// CSR receive counts: `recv_counts()[r]` is the number of routed PD
        /// points in [`Self::routed_points`] arriving from owning PD rank `r`.
        #[inline]
        pub fn recv_counts(&self) -> &[usize] {
            &self.recv_counts
        }

        /// CSR receive displacements into [`Self::routed_points`] for each
        /// owning PD rank.
        #[inline]
        pub fn recv_displs(&self) -> &[usize] {
            &self.recv_displs
        }

        /// Index range within [`Self::routed_points`] (and within any
        /// stride-`k` routed SoA slice) corresponding to points owned by PD
        /// rank `rank` (returns `0..0` if `rank` is out of bounds).
        #[inline]
        pub fn routed_range_for_rank(&self, rank: usize) -> Range<usize> {
            if rank >= self.recv_counts.len() {
                return 0..0;
            }
            let d = self.recv_displs[rank];
            d..(d + self.recv_counts[rank])
        }

        /// Read-only slice of [`Self::routed_points`] originating from owning
        /// PD rank `rank` (empty if `rank` is out of bounds or sends no points).
        #[inline]
        pub fn routed_points_from_rank(&self, rank: usize) -> &[PeriPoint] {
            let range = self.routed_range_for_rank(rank);
            &self.global_points[range]
        }

        /// Exchange per-rank CFD cell bounding boxes `[i0, i1, j0, j1, k0, k1]`
        /// once per mesh/decomposition configuration and build O(1) Cartesian
        /// cell-to-rank lookup tables.
        fn ensure_rank_boxes(&mut self, comm: &dyn CommBackend) {
            let size = comm.size().max(1) as usize;
            let rank = comm.rank().max(0) as usize;
            let global_dims = match self.global_grid.as_ref() {
                Some(g) => g.dims,
                None => return,
            };
            let key = (
                size,
                global_dims,
                self.process_grid_dims,
                self.local_cfd_offset,
                self.local_cfd_dims,
            );
            if self.boxes_cache_key == Some(key) && self.rank_boxes.len() == size {
                return;
            }

            let my_box = [
                self.local_cfd_offset[0],
                self.local_cfd_offset[0] + self.local_cfd_dims[0],
                self.local_cfd_offset[1],
                self.local_cfd_offset[1] + self.local_cfd_dims[1],
                self.local_cfd_offset[2],
                self.local_cfd_offset[2] + self.local_cfd_dims[2],
            ];

            self.rank_boxes.resize(size, [0; 6]);
            self.rank_boxes[rank] = my_box;

            if size > 1 {
                let send_box = [
                    my_box[0] as f64,
                    my_box[1] as f64,
                    my_box[2] as f64,
                    my_box[3] as f64,
                    my_box[4] as f64,
                    my_box[5] as f64,
                ];
                self.box_recv_flat.resize(size * 6, 0.0);
                {
                    let mut ops: Vec<SendRecvOp<'_>> = self.peer_ops.take();
                    let mut rest = self.box_recv_flat.as_mut_slice();
                    for r in 0..size {
                        let (seg, tail) = rest.split_at_mut(6);
                        rest = tail;
                        if r != rank {
                            ops.push(SendRecvOp {
                                dest: r as i32,
                                send_buf: &send_box,
                                source: r as i32,
                                recv_buf: seg,
                            });
                        }
                    }
                    comm.sendrecv_batch_f64_into(&mut ops);
                    self.peer_ops.restore(ops);
                }
                for r in 0..size {
                    if r == rank {
                        continue;
                    }
                    let b = r * 6;
                    self.rank_boxes[r] = [
                        self.box_recv_flat[b] as usize,
                        self.box_recv_flat[b + 1] as usize,
                        self.box_recv_flat[b + 2] as usize,
                        self.box_recv_flat[b + 3] as usize,
                        self.box_recv_flat[b + 4] as usize,
                        self.box_recv_flat[b + 5] as usize,
                    ];
                }
            }

            self.build_cartesian_lookup(global_dims);
            self.boxes_cache_key = Some(key);
        }

        /// Attempt to build O(1) Cartesian cell-to-rank lookup tables from
        /// `self.rank_boxes`. Falls back to O(P) box scanning if non-Cartesian.
        fn build_cartesian_lookup(&mut self, global_dims: [usize; 3]) {
            self.cartesian_lookup_valid = false;
            let size = self.rank_boxes.len();
            if size == 0 {
                return;
            }

            let mut x_cuts: Vec<usize> = self.rank_boxes.iter().map(|b| b[0]).collect();
            let mut y_cuts: Vec<usize> = self.rank_boxes.iter().map(|b| b[2]).collect();
            let mut z_cuts: Vec<usize> = self.rank_boxes.iter().map(|b| b[4]).collect();
            x_cuts.sort_unstable();
            x_cuts.dedup();
            y_cuts.sort_unstable();
            y_cuts.dedup();
            z_cuts.sort_unstable();
            z_cuts.dedup();

            let px = x_cuts.len();
            let py = y_cuts.len();
            let pz = z_cuts.len();
            if px * py * pz != size {
                return;
            }

            self.grid_to_rank.resize(size, usize::MAX);
            self.grid_to_rank.fill(usize::MAX);

            for (r, b) in self.rank_boxes.iter().enumerate() {
                let ix = match x_cuts.binary_search(&b[0]) {
                    Ok(v) => v,
                    Err(_) => return,
                };
                let iy = match y_cuts.binary_search(&b[2]) {
                    Ok(v) => v,
                    Err(_) => return,
                };
                let iz = match z_cuts.binary_search(&b[4]) {
                    Ok(v) => v,
                    Err(_) => return,
                };
                let x_hi = if ix + 1 < px {
                    x_cuts[ix + 1]
                } else {
                    global_dims[0]
                };
                let y_hi = if iy + 1 < py {
                    y_cuts[iy + 1]
                } else {
                    global_dims[1]
                };
                let z_hi = if iz + 1 < pz {
                    z_cuts[iz + 1]
                } else {
                    global_dims[2]
                };
                if b[1] != x_hi || b[3] != y_hi || b[5] != z_hi {
                    return;
                }
                let slot = (ix * py + iy) * pz + iz;
                if self.grid_to_rank[slot] != usize::MAX {
                    return;
                }
                self.grid_to_rank[slot] = r;
            }

            if self.grid_to_rank.contains(&usize::MAX) {
                return;
            }

            self.cell_to_px.resize(global_dims[0], 0);
            for ix in 0..px {
                let lo = x_cuts[ix];
                let hi = if ix + 1 < px {
                    x_cuts[ix + 1]
                } else {
                    global_dims[0]
                };
                for cell in &mut self.cell_to_px[lo..hi] {
                    *cell = ix;
                }
            }
            self.cell_to_py.resize(global_dims[1], 0);
            for iy in 0..py {
                let lo = y_cuts[iy];
                let hi = if iy + 1 < py {
                    y_cuts[iy + 1]
                } else {
                    global_dims[1]
                };
                for cell in &mut self.cell_to_py[lo..hi] {
                    *cell = iy;
                }
            }
            self.cell_to_pz.resize(global_dims[2], 0);
            for iz in 0..pz {
                let lo = z_cuts[iz];
                let hi = if iz + 1 < pz {
                    z_cuts[iz + 1]
                } else {
                    global_dims[2]
                };
                for cell in &mut self.cell_to_pz[lo..hi] {
                    *cell = iz;
                }
            }

            self.cart_dims = [px, py, pz];
            self.cartesian_lookup_valid = true;
        }

        /// Find all distinct CFD ranks whose cell bounding box overlaps the
        /// deposition/interpolation stencil of a point at `pos`.
        #[inline]
        fn overlapping_ranks_for_point(
            &self,
            pos: [f64; 3],
            global: &GlobalUniformGrid,
            cfg: PorosityConfig,
            out: &mut [usize; 27],
        ) -> usize {
            let sx = global.axis_stencil(0, pos[0], cfg.wrap.periodic[0], cfg.kernel);
            let sy = global.axis_stencil(1, pos[1], cfg.wrap.periodic[1], cfg.kernel);
            let sz = global.axis_stencil(2, pos[2], cfg.wrap.periodic[2], cfg.kernel);

            if self.cartesian_lookup_valid {
                let mut rx = [0usize; 3];
                let mut ry = [0usize; 3];
                let mut rz = [0usize; 3];
                let nx = unique_axis_ranks(sx.as_slice(), &self.cell_to_px, &mut rx);
                let ny = unique_axis_ranks(sy.as_slice(), &self.cell_to_py, &mut ry);
                let nz = unique_axis_ranks(sz.as_slice(), &self.cell_to_pz, &mut rz);
                let py = self.cart_dims[1];
                let pz = self.cart_dims[2];
                let mut n_out = 0usize;
                for &ix in &rx[..nx] {
                    for &iy in &ry[..ny] {
                        let base = (ix * py + iy) * pz;
                        for &iz in &rz[..nz] {
                            out[n_out] = self.grid_to_rank[base + iz];
                            n_out += 1;
                        }
                    }
                }
                return n_out;
            }

            // General non-Cartesian fallback: scan rank bounding boxes.
            let mut n_out = 0usize;
            for (r, b) in self.rank_boxes.iter().enumerate() {
                let hit_x = sx.as_slice().iter().any(|&(g, _)| g >= b[0] && g < b[1]);
                if !hit_x {
                    continue;
                }
                let hit_y = sy.as_slice().iter().any(|&(g, _)| g >= b[2] && g < b[3]);
                if !hit_y {
                    continue;
                }
                let hit_z = sz.as_slice().iter().any(|&(g, _)| g >= b[4] && g < b[5]);
                if hit_z {
                    out[n_out] = r;
                    n_out += 1;
                }
            }
            n_out
        }

        /// Ensure the cached sparse routing plan matches `(mesh, global, cfg)`,
        /// re-syncing cached owned points if the mesh decomposition or stencil
        /// configuration changed.
        pub fn ensure_routing_matches(
            &mut self,
            mesh: &UniformMesh,
            global: &GlobalUniformGrid,
            cfg: PorosityConfig,
            comm: &dyn CommBackend,
        ) {
            let offset = global.local_offset(mesh);
            let dims = mesh.dims();
            let pgrid = mesh.process_grid().0;
            let cfg_matches = self
                .routed_cfg
                .map(|c| c.kernel == cfg.kernel && c.wrap == cfg.wrap)
                .unwrap_or(false);
            let matches = self.subdomain_configured
                && self.points_synced
                && cfg_matches
                && self.local_cfd_offset == offset
                && self.local_cfd_dims == dims
                && self.process_grid_dims == pgrid
                && self.global_grid.as_ref() == Some(global);
            if !matches {
                self.configure_subdomain(mesh, global, cfg);
                let local_copy = std::mem::take(&mut self.local_points);
                self.sync_points(comm, &local_copy);
            }
        }

        /// Sparse forward exchange of `stride` `f64`s per owned PD point from
        /// `owned_values` (length `self.local_point_count() * stride`) into
        /// `routed_out` (length `self.routed_point_count() * stride`) along the
        /// cached CSR neighborhood routing plan.
        ///
        /// Reuses internal flat SoA staging buffers with zero per-step heap
        /// allocations once sized.
        ///
        /// # Panics
        ///
        /// Panics if `owned_values.len() != self.local_point_count() * stride`,
        /// `routed_out.len() != self.routed_point_count() * stride`, or the
        /// communicator size does not match the rank count recorded at the last
        /// [`Self::sync_points`].
        pub fn forward_exchange_closure(
            &mut self,
            comm: &dyn CommBackend,
            stride: usize,
            owned_values: &[f64],
            routed_out: &mut [f64],
        ) {
            assert_eq!(
                owned_values.len(),
                self.local_count * stride,
                "owned_values length ({}) must equal local_point_count ({}) * stride ({stride})",
                owned_values.len(),
                self.local_count,
            );
            assert_eq!(
                routed_out.len(),
                self.global_points.len() * stride,
                "routed_out length ({}) must equal routed_point_count ({}) * stride ({stride})",
                routed_out.len(),
                self.global_points.len(),
            );
            if self.points_synced {
                assert_eq!(
                    comm.size().max(1) as usize,
                    self.num_ranks,
                    "communicator size ({}) must match synced rank count ({})",
                    comm.size().max(1),
                    self.num_ranks,
                );
            }
            forward_exchange_slices(
                self.num_ranks,
                self.local_rank,
                &self.send_counts,
                &self.send_displs,
                &self.send_point_indices,
                &self.recv_counts,
                &mut self.send_flat,
                &mut self.peer_ops,
                comm,
                stride,
                owned_values,
                routed_out,
            );
        }

        /// Sparse reverse scatter-reduce of `stride` `f64`s per routed point
        /// from `routed_partials` (CFD side, length
        /// `self.routed_point_count() * stride`) back to owning PD ranks in
        /// `owned_reduced_out` (length `self.local_point_count() * stride`),
        /// summed in deterministic CFD-rank order.
        ///
        /// Reuses internal flat SoA receive buffers with zero per-step heap
        /// allocations once sized.
        ///
        /// # Panics
        ///
        /// Panics if `routed_partials.len() != self.routed_point_count() * stride`,
        /// `owned_reduced_out.len() != self.local_point_count() * stride`, or
        /// the communicator size does not match the rank count recorded at the
        /// last [`Self::sync_points`].
        pub fn reverse_reduce_f64(
            &mut self,
            comm: &dyn CommBackend,
            stride: usize,
            routed_partials: &[f64],
            owned_reduced_out: &mut [f64],
        ) {
            assert_eq!(
                routed_partials.len(),
                self.global_points.len() * stride,
                "routed_partials length ({}) must equal routed_point_count ({}) * stride ({stride})",
                routed_partials.len(),
                self.global_points.len(),
            );
            assert_eq!(
                owned_reduced_out.len(),
                self.local_count * stride,
                "owned_reduced_out length ({}) must equal local_point_count ({}) * stride ({stride})",
                owned_reduced_out.len(),
                self.local_count,
            );
            if self.points_synced {
                assert_eq!(
                    comm.size().max(1) as usize,
                    self.num_ranks,
                    "communicator size ({}) must match synced rank count ({})",
                    comm.size().max(1),
                    self.num_ranks,
                );
            }
            reverse_reduce_slices(
                self.num_ranks,
                self.local_rank,
                self.local_count,
                &self.send_counts,
                &self.send_displs,
                &self.send_point_indices,
                &self.recv_counts,
                &self.recv_displs,
                &mut self.recv_flat,
                &mut self.peer_ops,
                comm,
                stride,
                routed_partials,
                owned_reduced_out,
                0.0,
                |acc, x| acc + x,
            );
        }

        /// Sparse reverse min-reduction of `stride` `f64`s per routed point:
        /// every owning PD rank receives, per owned point and component, the
        /// minimum over all routed copies of that point (one copy per CFD rank
        /// whose subdomain the point's stencil overlaps).
        ///
        /// Same routing, argument layout and panics as
        /// [`Self::reverse_reduce_f64`]; only the combine step differs. This
        /// replaces the "one `(flag, value)` slot pair per rank in a
        /// `2 * n_ranks` stride, then sum" encoding, which costs `O(n_ranks)`
        /// traffic per point, with an `O(1)`-per-point native min.
        ///
        /// Semantics, chosen so the result is **bit-identical under any rank
        /// decomposition** (min is exact and associative; source ranks are
        /// still folded in ascending order):
        /// - `-0.0` is treated as smaller than `+0.0` on a tie;
        /// - any NaN copy makes the result NaN (it is never silently dropped);
        /// - an owned point with no routed copy (possible only with more than
        ///   one rank, when its stencil overlaps no CFD subdomain) yields
        ///   `f64::INFINITY`, the identity of min. With one rank every owned
        ///   point is its own single copy and is returned unchanged.
        ///
        /// Allocation-free once the internal receive buffer and op list have
        /// been sized by a first call (the communicator backend may still
        /// allocate internally).
        ///
        /// # Panics
        ///
        /// Panics if `routed_partials.len() != self.routed_point_count() * stride`,
        /// `owned_min_out.len() != self.local_point_count() * stride`, or the
        /// communicator size does not match the rank count recorded at the last
        /// [`Self::sync_points`].
        pub fn reverse_reduce_min_f64(
            &mut self,
            comm: &dyn CommBackend,
            stride: usize,
            routed_partials: &[f64],
            owned_min_out: &mut [f64],
        ) {
            assert_eq!(
                routed_partials.len(),
                self.global_points.len() * stride,
                "routed_partials length ({}) must equal routed_point_count ({}) * stride ({stride})",
                routed_partials.len(),
                self.global_points.len(),
            );
            assert_eq!(
                owned_min_out.len(),
                self.local_count * stride,
                "owned_min_out length ({}) must equal local_point_count ({}) * stride ({stride})",
                owned_min_out.len(),
                self.local_count,
            );
            if self.points_synced {
                assert_eq!(
                    comm.size().max(1) as usize,
                    self.num_ranks,
                    "communicator size ({}) must match synced rank count ({})",
                    comm.size().max(1),
                    self.num_ranks,
                );
            }
            reverse_reduce_slices(
                self.num_ranks,
                self.local_rank,
                self.local_count,
                &self.send_counts,
                &self.send_displs,
                &self.send_point_indices,
                &self.recv_counts,
                &self.recv_displs,
                &mut self.recv_flat,
                &mut self.peer_ops,
                comm,
                stride,
                routed_partials,
                owned_min_out,
                f64::INFINITY,
                min_f64_total,
            );
        }

        /// Internal forward exchange operating on `self.owned_closure_flat` ->
        /// `self.routed_closure_flat`.
        fn forward_exchange_closure_internal(&mut self, comm: &dyn CommBackend, stride: usize) {
            let n_routed = self.global_points.len();
            self.routed_closure_flat.resize(n_routed * stride, 0.0);
            forward_exchange_slices(
                self.num_ranks,
                self.local_rank,
                &self.send_counts,
                &self.send_displs,
                &self.send_point_indices,
                &self.recv_counts,
                &mut self.send_flat,
                &mut self.peer_ops,
                comm,
                stride,
                &self.owned_closure_flat[..self.local_count * stride],
                &mut self.routed_closure_flat[..n_routed * stride],
            );
        }

        /// Internal reverse reduction operating on `self.partial_soa` ->
        /// `self.owned_reduced_soa`.
        fn reverse_reduce_f64_internal(&mut self, comm: &dyn CommBackend, stride: usize) {
            let n_routed = self.global_points.len();
            self.owned_reduced_soa.resize(self.local_count * stride, 0.0);
            reverse_reduce_slices(
                self.num_ranks,
                self.local_rank,
                self.local_count,
                &self.send_counts,
                &self.send_displs,
                &self.send_point_indices,
                &self.recv_counts,
                &self.recv_displs,
                &mut self.recv_flat,
                &mut self.peer_ops,
                comm,
                stride,
                &self.partial_soa[..n_routed * stride],
                &mut self.owned_reduced_soa[..self.local_count * stride],
                0.0,
                |acc, x| acc + x,
            );
        }

        /// Synchronize each rank's local exported PD points into this rank's
        /// neighborhood-filtered point buffer using bounding-box stencil
        /// overlap and allocation-free flat SoA staging buffers.
        pub fn sync_points(&mut self, comm: &dyn CommBackend, local_points: &[PeriPoint]) {
            let size = comm.size().max(1) as usize;
            let rank = comm.rank().max(0) as usize;
            self.num_ranks = size;
            self.local_rank = rank;
            self.local_count = local_points.len();

            self.local_points.clear();
            self.local_points.extend_from_slice(local_points);

            if size <= 1 {
                self.counts.resize(1, 0);
                self.displs.resize(1, 0);
                self.counts[0] = local_points.len();
                self.displs[0] = 0;
                self.local_offset = 0;
                self.send_counts.resize(1, 0);
                self.send_displs.resize(1, 0);
                self.recv_counts.resize(1, 0);
                self.recv_displs.resize(1, 0);
                self.send_counts[0] = local_points.len();
                self.send_displs[0] = 0;
                self.recv_counts[0] = local_points.len();
                self.recv_displs[0] = 0;
                self.send_point_indices.clear();
                self.send_point_indices.extend(0..local_points.len());
                self.global_points.clear();
                self.global_points.extend_from_slice(local_points);
                self.points_synced = true;
                self.laws_synced = false;
                return;
            }

            let use_bbox_routing =
                self.subdomain_configured && self.global_grid.is_some() && self.routed_cfg.is_some();

            self.send_counts.resize(size, 0);
            self.send_counts.fill(0);
            self.send_displs.resize(size, 0);

            if use_bbox_routing {
                self.ensure_rank_boxes(comm);
                let global = self.global_grid.take().unwrap();
                let cfg = self.routed_cfg.unwrap();
                let mut targets = [0usize; 27];

                // Pass 1: count overlapping target CFD ranks for each owned point.
                for p in local_points {
                    let nt = self.overlapping_ranks_for_point(p.pos, &global, cfg, &mut targets);
                    for &tr in &targets[..nt] {
                        self.send_counts[tr] += 1;
                    }
                }

                let mut total_send = 0usize;
                for r in 0..size {
                    self.send_displs[r] = total_send;
                    total_send += self.send_counts[r];
                }

                // Pass 2: populate CSR `send_point_indices` preserving local index order.
                self.send_point_indices.resize(total_send, 0);
                self.send_write_cursor.resize(size, 0);
                self.send_write_cursor.copy_from_slice(&self.send_displs);
                for (k, p) in local_points.iter().enumerate() {
                    let nt = self.overlapping_ranks_for_point(p.pos, &global, cfg, &mut targets);
                    for &tr in &targets[..nt] {
                        let slot = self.send_write_cursor[tr];
                        self.send_point_indices[slot] = k;
                        self.send_write_cursor[tr] = slot + 1;
                    }
                }
                self.global_grid = Some(global);
            } else {
                // Fallback when `sync_points` is called directly without a
                // configured CFD subdomain: route all local points to all ranks.
                self.send_counts.fill(local_points.len());
                let mut total_send = 0usize;
                for r in 0..size {
                    self.send_displs[r] = total_send;
                    total_send += self.send_counts[r];
                }
                self.send_point_indices.resize(total_send, 0);
                for r in 0..size {
                    let d = self.send_displs[r];
                    for k in 0..local_points.len() {
                        self.send_point_indices[d + k] = k;
                    }
                }
            }

            // Exchange `[send_counts[r], local_count]` across peers in one batch.
            self.meta_send_flat.resize(size * 2, 0.0);
            self.meta_recv_flat.resize(size * 2, 0.0);
            for r in 0..size {
                self.meta_send_flat[2 * r] = self.send_counts[r] as f64;
                self.meta_send_flat[2 * r + 1] = local_points.len() as f64;
            }
            {
                let mut ops: Vec<SendRecvOp<'_>> = self.peer_ops.take();
                let mut recv_rest = self.meta_recv_flat.as_mut_slice();
                for r in 0..size {
                    let (seg, tail) = recv_rest.split_at_mut(2);
                    recv_rest = tail;
                    if r != rank {
                        ops.push(SendRecvOp {
                            dest: r as i32,
                            send_buf: &self.meta_send_flat[2 * r..2 * r + 2],
                            source: r as i32,
                            recv_buf: seg,
                        });
                    }
                }
                comm.sendrecv_batch_f64_into(&mut ops);
                self.peer_ops.restore(ops);
            }

            self.counts.resize(size, 0);
            self.displs.resize(size, 0);
            self.recv_counts.resize(size, 0);
            self.recv_displs.resize(size, 0);
            for r in 0..size {
                if r == rank {
                    self.recv_counts[r] = self.send_counts[r];
                    self.counts[r] = local_points.len();
                } else {
                    self.recv_counts[r] = self.meta_recv_flat[2 * r] as usize;
                    self.counts[r] = self.meta_recv_flat[2 * r + 1] as usize;
                }
            }

            let mut total_global = 0usize;
            let mut n_routed = 0usize;
            for r in 0..size {
                self.displs[r] = total_global;
                total_global += self.counts[r];
                self.recv_displs[r] = n_routed;
                n_routed += self.recv_counts[r];
            }
            self.local_offset = self.displs[rank];

            // Pack owned points into `owned_closure_flat` (stride `POINT_STRIDE`)
            // and run sparse forward exchange into `routed_closure_flat`.
            self.owned_closure_flat
                .resize(local_points.len() * POINT_STRIDE, 0.0);
            for (k, p) in local_points.iter().enumerate() {
                let b = k * POINT_STRIDE;
                self.owned_closure_flat[b] = p.id as f64;
                self.owned_closure_flat[b + 1] = p.pos[0];
                self.owned_closure_flat[b + 2] = p.pos[1];
                self.owned_closure_flat[b + 3] = p.pos[2];
                self.owned_closure_flat[b + 4] = p.vel[0];
                self.owned_closure_flat[b + 5] = p.vel[1];
                self.owned_closure_flat[b + 6] = p.vel[2];
                self.owned_closure_flat[b + 7] = p.volume;
            }

            // Temporarily size `global_points` length target via `n_routed` for
            // `forward_exchange_closure_internal`.
            self.global_points.clear();
            self.global_points.resize(n_routed, PeriPoint::default());
            self.forward_exchange_closure_internal(comm, POINT_STRIDE);

            for (k, dst) in self.global_points.iter_mut().enumerate() {
                let b = k * POINT_STRIDE;
                *dst = PeriPoint {
                    id: self.routed_closure_flat[b] as u64,
                    pos: [
                        self.routed_closure_flat[b + 1],
                        self.routed_closure_flat[b + 2],
                        self.routed_closure_flat[b + 3],
                    ],
                    vel: [
                        self.routed_closure_flat[b + 4],
                        self.routed_closure_flat[b + 5],
                        self.routed_closure_flat[b + 6],
                    ],
                    volume: self.routed_closure_flat[b + 7],
                };
            }
            self.points_synced = true;
            self.laws_synced = false;
        }

        /// Record per-point permeability laws for this rank's owned PD points.
        ///
        /// Because nonlinear drag closures are evaluated on owning PD ranks
        /// after sparse reverse reduction, no cross-rank communication is
        /// required for permeability laws.
        pub fn sync_permeability(&mut self, _comm: &dyn CommBackend, perm: &PointPermeability) {
            if perm.laws.is_empty() {
                self.global_laws.clear();
                self.laws_synced = true;
                return;
            }
            self.global_laws.clear();
            let n_global: usize = self.counts.iter().sum();
            if perm.laws.len() == n_global && self.local_count != n_global {
                let end = (self.local_offset + self.local_count).min(perm.laws.len());
                if self.local_offset < end {
                    self.global_laws
                        .extend_from_slice(&perm.laws[self.local_offset..end]);
                }
            } else {
                self.global_laws.extend_from_slice(&perm.laws);
            }
            self.laws_synced = true;
        }

        /// Record per-point solid temperatures for this rank's owned PD points,
        /// retaining this rank's local `PeriNs` atom index map.
        ///
        /// Because the nonlinear LTNE Nusselt correlation is evaluated on
        /// owning PD ranks after sparse reverse reduction, no cross-rank
        /// communication is required for solid temperatures.
        pub fn sync_thermal(&mut self, _comm: &dyn CommBackend, point_th: &PeriPointThermal) {
            self.local_point_indices.clear();
            self.local_point_indices
                .extend_from_slice(&point_th.point_indices);
            self.global_solid_temps.clear();
            self.global_solid_temps.extend_from_slice(&point_th.temps);
        }

        /// Route per-point mass (`mdot`) and energy (`edot`) injection rates
        /// along the neighborhood halo plan to overlapping CFD ranks.
        pub fn sync_point_sources(
            &mut self,
            comm: &dyn CommBackend,
            mdot_local: &[f64],
            edot_local: &[f64],
        ) {
            assert_eq!(
                mdot_local.len(),
                self.local_count,
                "mdot_local length must match local synced point count"
            );
            assert_eq!(
                edot_local.len(),
                self.local_count,
                "edot_local length must match local synced point count"
            );
            if comm.size() <= 1 {
                self.global_mdot.clear();
                self.global_mdot.extend_from_slice(mdot_local);
                self.global_edot.clear();
                self.global_edot.extend_from_slice(edot_local);
                return;
            }
            self.owned_closure_flat.resize(self.local_count * 2, 0.0);
            for k in 0..self.local_count {
                self.owned_closure_flat[2 * k] = mdot_local[k];
                self.owned_closure_flat[2 * k + 1] = edot_local[k];
            }
            self.forward_exchange_closure_internal(comm, 2);
            let n_routed = self.global_points.len();
            self.global_mdot.resize(n_routed, 0.0);
            self.global_edot.resize(n_routed, 0.0);
            for k in 0..n_routed {
                self.global_mdot[k] = self.routed_closure_flat[2 * k];
                self.global_edot[k] = self.routed_closure_flat[2 * k + 1];
            }
        }

        #[inline]
        fn law_ref_for_local<'a>(
            &'a self,
            local_idx: usize,
            perm: &'a PointPermeability,
        ) -> &'a PermeabilityLaw {
            if !self.global_laws.is_empty() {
                return self
                    .global_laws
                    .get(local_idx)
                    .unwrap_or(&perm.default_law);
            }
            if perm.laws.is_empty() {
                return &perm.default_law;
            }
            let n_global: usize = self.counts.iter().sum();
            if perm.laws.len() == n_global && self.local_count != n_global {
                perm.laws
                    .get(self.local_offset + local_idx)
                    .unwrap_or(&perm.default_law)
            } else {
                perm.law_ref(local_idx)
            }
        }
    }

    // ─── 1. Solid-fraction deposition (MPI-routed) ───────────────────────────

    /// Conservatively deposit each rank's local PD points onto an
    /// MPI-decomposed [`UniformMesh`] using bounding-box-filtered neighborhood
    /// halo routing.
    ///
    /// Returns `(local_stats, global_deposited_volume)` where
    /// `global_deposited_volume = Σ_r stats_r.deposited_volume_local` equals
    /// `Σ_p V_p` to machine round-off across any decomposition.
    pub fn deposit_solid_fraction_mpi(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        local_points: &[PeriPoint],
        porosity: &mut PorosityField,
        cfg: PorosityConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
    ) -> (DepositionStats, f64) {
        bufs.configure_subdomain(mesh, global, cfg);
        bufs.sync_points(comm, local_points);
        let stats =
            deposit_solid_fraction_global(mesh, global, bufs.global_points(), porosity, cfg);
        let global_vol = comm.all_reduce_sum_f64(stats.deposited_volume_local);
        (stats, global_vol)
    }

    // ─── 2. Adjoint gas-state interpolation (MPI-routed) ─────────────────────

    /// Interpolate intrinsic gas state and pressure gradient from an
    /// MPI-decomposed [`UniformMesh`] back to this rank's owned PD points,
    /// routing partial stencil contributions only to owning PD ranks with zero
    /// per-step heap allocations.
    ///
    /// Requires [`MpiCouplingBuffers::sync_points`] to have been called for the
    /// current step. Writes `bufs.local_count` entries into `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn interpolate_gas_to_points_mpi_into(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        cfg: PorosityConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out: &mut Vec<GasStateAtPoint>,
    ) {
        bufs.ensure_routing_matches(mesh, global, cfg, comm);

        let n_routed = bufs.global_points.len();
        bufs.partial_soa.resize(n_routed * GAS_STATE_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);

        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

            let mut acc = [0.0f64; GAS_STATE_STRIDE];
            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let eps = porosity.eps[c];
                        let u_intr = state.u[c] * (1.0 / eps);
                        let prim = eos.cons_to_prim(&u_intr);
                        let gp = cell_pressure_gradient(mesh, state, porosity, eos, li, lj, lk);

                        acc[0] += w * prim.rho;
                        acc[1] += w * prim.u;
                        acc[2] += w * prim.v;
                        acc[3] += w * prim.w;
                        acc[4] += w * prim.p;
                        acc[5] += w * prim.t;
                        acc[6] += w * eps;
                        acc[7] += w * gp[0];
                        acc[8] += w * gp[1];
                        acc[9] += w * gp[2];
                    }
                }
            }
            let b = idx * GAS_STATE_STRIDE;
            bufs.partial_soa[b..b + GAS_STATE_STRIDE].copy_from_slice(&acc);
        }

        bufs.reverse_reduce_f64_internal(comm, GAS_STATE_STRIDE);

        out.clear();
        out.reserve(bufs.local_count);
        for k in 0..bufs.local_count {
            let b = k * GAS_STATE_STRIDE;
            let s = &bufs.owned_reduced_soa[b..b + GAS_STATE_STRIDE];
            out.push(GasStateAtPoint {
                rho: s[0],
                vel: [s[1], s[2], s[3]],
                p: s[4],
                temp: s[5],
                eps: s[6],
                grad_p: [s[7], s[8], s[9]],
            });
        }
    }

    // ─── 3. Darcy–Forchheimer drag + -V grad(p) forces (MPI-routed) ──────────

    /// Sharpened drag stencil weight, operation for operation the serial
    /// `assemble_darcy_forchheimer_exchange_inner` renormalisation: with
    /// `inv_ws == 0` (no solid-dominated cell in the point's global stencil)
    /// the raw weight is kept; otherwise solid-dominated cells get
    /// `w * (1 / W_s,p)` and all other cells `0`.
    #[inline]
    fn sharpened_drag_weight(w: f64, inv_ws: f64, eps_c: f64, phi_threshold: f64) -> f64 {
        if inv_ws == 0.0 {
            w
        } else if 1.0 - eps_c >= phi_threshold {
            w * inv_ws
        } else {
            0.0
        }
    }

    /// Sparse neighborhood-routed Darcy–Forchheimer drag + `-V_p ∇p` interphase
    /// momentum exchange on a decomposed [`UniformMesh`].
    ///
    /// 1. **CFD local gather:** each rank accumulates weighted partial gas
    ///    states (and predictor states for `DragIntegration::PointImplicit`)
    ///    only for PD points routed to its CFD bounding box (`bufs.global_points`).
    /// 2. **Sparse reverse reduction:** partial stencil contributions are
    ///    returned only to owning PD ranks and summed in deterministic rank order.
    /// 3. **Owner-side nonlinear closure:** each PD rank evaluates the exact
    ///    global `F_drag,p`, `F_pgrad,p`, and `drag_work` once per owned point
    ///    and records `out_forces`.
    /// 4. **Sparse forward scatter:** owning PD ranks route `(F_drag, drag_work)`
    ///    back only to overlapping CFD ranks, which scatter
    ///    `-w_{p,c} F_drag,p / V_c` onto their owned cells in `state.rhs`.
    ///
    /// Returns globally reduced [`DragExchangeTotals`] where
    /// `cfd_drag_sink + pd_drag_force == 0` to machine round-off on every rank.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_darcy_forchheimer_exchange_mpi_with_dt(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &mut CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        permeability: &PointPermeability,
        porosity_cfg: PorosityConfig,
        drag_cfg: DragConfig,
        dt: f64,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_forces: &mut Vec<PointForce>,
    ) -> DragExchangeTotals {
        assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt(
            mesh,
            global,
            state,
            porosity,
            eos,
            permeability,
            porosity_cfg,
            drag_cfg,
            dt,
            0.0,
            comm,
            bufs,
            out_forces,
        )
    }

    /// [`assemble_darcy_forchheimer_exchange_mpi_with_dt`] with optional
    /// conservative impermeable-interface stencil sharpening
    /// (`phi_threshold > 0.0`), the MPI counterpart of the serial
    /// `assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch`.
    ///
    /// When sharpening is enabled, a point whose stencil touches at least one
    /// solid-dominated cell (`1 - eps_c >= phi_threshold`) anywhere in the
    /// global mesh keeps only those cells, with weights renormalised by the
    /// global solid stencil weight `W_s,p = Σ_{c solid} w_{p,c}`. Because the
    /// stencil may straddle rank cuts, `W_s,p` is assembled by one extra sparse
    /// reverse reduction (partial `W_s` to the owning PD rank) and one forward
    /// exchange (`1 / W_s,p`, or `0` for "keep the raw stencil", back to the
    /// overlapping CFD ranks) before the gather. As in serial,
    /// `DragIntegration::PointImplicit` is promoted to the cell-exact path
    /// whenever sharpening is enabled. With `phi_threshold == 0.0` the routine
    /// is the unsharpened one, operation for operation, with no extra
    /// communication.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &mut CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        permeability: &PointPermeability,
        porosity_cfg: PorosityConfig,
        drag_cfg: DragConfig,
        dt: f64,
        phi_threshold: f64,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_forces: &mut Vec<PointForce>,
    ) -> DragExchangeTotals {
        assemble_darcy_forchheimer_exchange_mpi_sharpened_with_viscosity(
            mesh,
            global,
            state,
            porosity,
            eos,
            permeability,
            porosity_cfg,
            drag_cfg,
            None,
            dt,
            phi_threshold,
            comm,
            bufs,
            out_forces,
        )
    }

    /// MPI-routed Darcy–Forchheimer exchange with optional sharpening and temperature-dependent [`Viscosity`].
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_darcy_forchheimer_exchange_mpi_sharpened_with_viscosity(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &mut CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        permeability: &PointPermeability,
        porosity_cfg: PorosityConfig,
        drag_cfg: DragConfig,
        viscosity_law: Option<Viscosity>,
        dt: f64,
        phi_threshold: f64,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_forces: &mut Vec<PointForce>,
    ) -> DragExchangeTotals {
        bufs.ensure_routing_matches(mesh, global, porosity_cfg, comm);

        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);
        let sharpen = phi_threshold > 0.0;
        // Mirrors the serial dispatch: a sharpened `PointImplicit` stencil is
        // evaluated on the cell-exact path.
        let use_cell_exact = dt > 0.0
            && (drag_cfg.integration == DragIntegration::CellExactPointImplicit
                || (drag_cfg.integration == DragIntegration::PointImplicit && sharpen));
        let use_point_implicit = dt > 0.0
            && drag_cfg.integration == DragIntegration::PointImplicit
            && !use_cell_exact;
        let n_routed = bufs.global_points.len();

        // Pass 0 (sharpening only): global solid stencil weight per point.
        if sharpen {
            bufs.partial_soa.resize(n_routed, 0.0);
            bufs.partial_soa.fill(0.0);
            for (idx, p) in bufs.global_points.iter().enumerate() {
                let sx = global.axis_stencil(0, p.pos[0], porosity_cfg.wrap.periodic[0], porosity_cfg.kernel);
                let sy = global.axis_stencil(1, p.pos[1], porosity_cfg.wrap.periodic[1], porosity_cfg.kernel);
                let sz = global.axis_stencil(2, p.pos[2], porosity_cfg.wrap.periodic[2], porosity_cfg.kernel);
                let mut ws = 0.0f64;
                for &(gi, wx) in sx.as_slice() {
                    if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                        continue;
                    }
                    let li = gi - offset[0];
                    for &(gj, wy) in sy.as_slice() {
                        if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                            continue;
                        }
                        let lj = gj - offset[1];
                        let wxy = wx * wy;
                        for &(gk, wz) in sz.as_slice() {
                            if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                                continue;
                            }
                            let lk = gk - offset[2];
                            let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            if 1.0 - porosity.eps[c] >= phi_threshold {
                                ws += wxy * wz;
                            }
                        }
                    }
                }
                bufs.partial_soa[idx] = ws;
            }
            bufs.reverse_reduce_f64_internal(comm, 1);
            bufs.owned_closure_flat.resize(bufs.local_count, 0.0);
            for k in 0..bufs.local_count {
                let ws = bufs.owned_reduced_soa[k];
                bufs.owned_closure_flat[k] = if ws > 1.0e-14 { 1.0 / ws } else { 0.0 };
            }
            bufs.forward_exchange_closure_internal(comm, 1);
            bufs.drag_sharpen_inv_ws.clear();
            bufs.drag_sharpen_inv_ws
                .extend_from_slice(&bufs.routed_closure_flat[..n_routed]);
        }

        // Pass 1: local weighted stencil gather over routed points only.
        bufs.partial_soa.resize(n_routed * DRAG_GATHER_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let sx = global.axis_stencil(0, p.pos[0], porosity_cfg.wrap.periodic[0], porosity_cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], porosity_cfg.wrap.periodic[1], porosity_cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], porosity_cfg.wrap.periodic[2], porosity_cfg.kernel);

            let mut acc = [0.0f64; DRAG_GATHER_STRIDE];
            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let w = if sharpen {
                            sharpened_drag_weight(
                                w,
                                bufs.drag_sharpen_inv_ws[idx],
                                porosity.eps[c],
                                phi_threshold,
                            )
                        } else {
                            w
                        };
                        if sharpen && w == 0.0 {
                            continue;
                        }
                        let ec = porosity.eps[c];
                        let u_intr = state.u[c] * (1.0 / ec);
                        let prim = eos.cons_to_prim(&u_intr);
                        let gp = cell_pressure_gradient(mesh, state, porosity, eos, li, lj, lk);

                        acc[0] += w * prim.rho;
                        acc[1] += w * prim.u;
                        acc[2] += w * prim.v;
                        acc[3] += w * prim.w;
                        acc[4] += w * ec;
                        acc[5] += w * gp[0];
                        acc[6] += w * gp[1];
                        acc[7] += w * gp[2];
                        acc[12] += w * prim.p;
                        acc[13] += w * prim.t;

                        if use_point_implicit {
                            let (m_pred_c, u_pred_c) =
                                safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                            acc[8] += w * m_pred_c;
                            acc[9] += w * u_pred_c[0];
                            acc[10] += w * u_pred_c[1];
                            acc[11] += w * u_pred_c[2];
                        }
                    }
                }
            }
            let b = idx * DRAG_GATHER_STRIDE;
            bufs.partial_soa[b..b + DRAG_GATHER_STRIDE].copy_from_slice(&acc);
        }

        // Pass 2: sparse reverse reduction to owning PD ranks.
        bufs.reverse_reduce_f64_internal(comm, DRAG_GATHER_STRIDE);

        if use_cell_exact {
            // Cell-exact point-implicit MPI path:
            // 3. Owner computes `v_bulk`, packs its per-point `PermeabilityLaw`,
            //    and computes `f_pgrad` from globally reduced `eps` and `grad_p`.
            out_forces.clear();
            out_forces.reserve(bufs.local_count);
            bufs.owned_closure_flat
                .resize(bufs.local_count * CELL_EXACT_SCATTER_STRIDE, 0.0);

            let mut local_pd_pgrad_force = [0.0f64; 3];
            for k in 0..bufs.local_count {
                let p = bufs.local_points[k];
                let b = k * DRAG_GATHER_STRIDE;
                let s = &bufs.owned_reduced_soa[b..b + DRAG_GATHER_STRIDE];
                let eps = s[4];
                let grad_p = [s[5], s[6], s[7]];
                let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
                let law = bufs.law_ref_for_local(k, permeability);
                let packed = pack_cell_exact_law(law, &permeability.default_law, eps);
                let ob = k * CELL_EXACT_SCATTER_STRIDE;
                bufs.owned_closure_flat[ob] = p.volume / phi_p;
                bufs.owned_closure_flat[ob + 1..ob + CELL_EXACT_SCATTER_STRIDE]
                    .copy_from_slice(&packed);
                let f_pgrad = if drag_cfg.include_pressure_grad {
                    [
                        -p.volume * grad_p[0],
                        -p.volume * grad_p[1],
                        -p.volume * grad_p[2],
                    ]
                } else {
                    [0.0; 3]
                };
                local_pd_pgrad_force[0] += f_pgrad[0];
                local_pd_pgrad_force[1] += f_pgrad[1];
                local_pd_pgrad_force[2] += f_pgrad[2];
                out_forces.push(PointForce {
                    drag: [0.0; 3],
                    pressure_grad: f_pgrad,
                });
            }

            // 4. Forward-scatter `[v_bulk, law_tag, p0, p1, p2]` to overlapping CFD ranks.
            bufs.forward_exchange_closure_internal(comm, CELL_EXACT_SCATTER_STRIDE);

            // 5a. Accumulate exact cell-local 3×3 symmetric drag conductance `Γ_c`.
            bufs.gamma_cell_scratch.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch.fill(0.0);
            bufs.gamma_cell_scratch_y.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch_y.fill(0.0);
            bufs.gamma_cell_scratch_z.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch_z.fill(0.0);
            bufs.gamma_cell_scratch_xy.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch_xy.fill(0.0);
            bufs.gamma_cell_scratch_xz.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch_xz.fill(0.0);
            bufs.gamma_cell_scratch_yz.resize(state.rhs.len(), 0.0);
            bufs.gamma_cell_scratch_yz.fill(0.0);
            bufs.drag_rhs_scratch.resize(state.rhs.len(), [0.0; 4]);
            bufs.drag_rhs_scratch.fill([0.0; 4]);
            for idx in 0..n_routed {
                let p = bufs.global_points[idx];
                let cb = idx * CELL_EXACT_SCATTER_STRIDE;
                let v_bulk = bufs.routed_closure_flat[cb];
                let packed = &bufs.routed_closure_flat[cb + 1..cb + CELL_EXACT_SCATTER_STRIDE];
                let sx = global.axis_stencil(
                    0,
                    p.pos[0],
                    porosity_cfg.wrap.periodic[0],
                    porosity_cfg.kernel,
                );
                let sy = global.axis_stencil(
                    1,
                    p.pos[1],
                    porosity_cfg.wrap.periodic[1],
                    porosity_cfg.kernel,
                );
                let sz = global.axis_stencil(
                    2,
                    p.pos[2],
                    porosity_cfg.wrap.periodic[2],
                    porosity_cfg.kernel,
                );
                for &(gi, wx) in sx.as_slice() {
                    if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                        continue;
                    }
                    let li = gi - offset[0];
                    for &(gj, wy) in sy.as_slice() {
                        if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                            continue;
                        }
                        let lj = gj - offset[1];
                        let wxy = wx * wy;
                        for &(gk, wz) in sz.as_slice() {
                            if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                                continue;
                            }
                            let lk = gk - offset[2];
                            let w = wxy * wz;
                            if w <= 0.0 {
                                continue;
                            }
                            let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            let w = if sharpen {
                                sharpened_drag_weight(
                                    w,
                                    bufs.drag_sharpen_inv_ws[idx],
                                    porosity.eps[c],
                                    phi_threshold,
                                )
                            } else {
                                w
                            };
                            if w <= 0.0 {
                                continue;
                            }
                            let ec = porosity.eps[c];
                            let rho_c = (state.u[c].rho / ec).max(1e-30);
                            let (_m_pred_c, u_pred_c) =
                                safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                            let ux = u_pred_c[0] - p.vel[0];
                            let uy = u_pred_c[1] - p.vel[1];
                            let uz = u_pred_c[2] - p.vel[2];
                            let p_c = if packed[18] > 0.0 {
                                eos.pressure(&(state.u[c] * (1.0 / ec)))
                            } else {
                                f64::INFINITY
                            };
                            let mu_c = eval_cell_drag_mu(
                                viscosity_law,
                                drag_cfg.viscosity,
                                eos,
                                state.u[c],
                                ec,
                            );
                            let beta_sym = eval_packed_beta_df_tensor_global(
                                packed,
                                &permeability.default_law,
                                ec,
                                rho_c,
                                p_c,
                                mu_c,
                                [ux, uy, uz],
                            );
                            let factor = w * (v_bulk / mesh.cell_volume(c));
                            bufs.gamma_cell_scratch[c] += factor * beta_sym[0];
                            bufs.gamma_cell_scratch_y[c] += factor * beta_sym[1];
                            bufs.gamma_cell_scratch_z[c] += factor * beta_sym[2];
                            bufs.gamma_cell_scratch_xy[c] += factor * beta_sym[3];
                            bufs.gamma_cell_scratch_xz[c] += factor * beta_sym[4];
                            bufs.gamma_cell_scratch_yz[c] += factor * beta_sym[5];
                        }
                    }
                }
            }

            // 5b. Evaluate cell-exact point-implicit drag force per (point, cell) pair.
            bufs.partial_soa.resize(n_routed * 3, 0.0);
            bufs.partial_soa.fill(0.0);
            let mut local_cfd_sink = [0.0f64; 3];
            for idx in 0..n_routed {
                let p = bufs.global_points[idx];
                let cb = idx * CELL_EXACT_SCATTER_STRIDE;
                let v_bulk = bufs.routed_closure_flat[cb];
                let packed = &bufs.routed_closure_flat[cb + 1..cb + CELL_EXACT_SCATTER_STRIDE];
                let sx = global.axis_stencil(
                    0,
                    p.pos[0],
                    porosity_cfg.wrap.periodic[0],
                    porosity_cfg.kernel,
                );
                let sy = global.axis_stencil(
                    1,
                    p.pos[1],
                    porosity_cfg.wrap.periodic[1],
                    porosity_cfg.kernel,
                );
                let sz = global.axis_stencil(
                    2,
                    p.pos[2],
                    porosity_cfg.wrap.periodic[2],
                    porosity_cfg.kernel,
                );
                let mut f_sum = [0.0f64; 3];
                for &(gi, wx) in sx.as_slice() {
                    if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                        continue;
                    }
                    let li = gi - offset[0];
                    for &(gj, wy) in sy.as_slice() {
                        if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                            continue;
                        }
                        let lj = gj - offset[1];
                        let wxy = wx * wy;
                        for &(gk, wz) in sz.as_slice() {
                            if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                                continue;
                            }
                            let lk = gk - offset[2];
                            let w = wxy * wz;
                            if w <= 0.0 {
                                continue;
                            }
                            let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            let w = if sharpen {
                                sharpened_drag_weight(
                                    w,
                                    bufs.drag_sharpen_inv_ws[idx],
                                    porosity.eps[c],
                                    phi_threshold,
                                )
                            } else {
                                w
                            };
                            if w <= 0.0 {
                                continue;
                            }
                            let inv_vc = 1.0 / mesh.cell_volume(c);
                            let ec = porosity.eps[c];
                            let rho_c = (state.u[c].rho / ec).max(1e-30);
                            let (m_pred_c, u_pred_c) =
                                safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                            let inv_m = 1.0 / m_pred_c;
                            let ux = u_pred_c[0] - p.vel[0];
                            let uy = u_pred_c[1] - p.vel[1];
                            let uz = u_pred_c[2] - p.vel[2];
                            let p_c = if packed[18] > 0.0 {
                                eos.pressure(&(state.u[c] * (1.0 / ec)))
                            } else {
                                f64::INFINITY
                            };
                            let mu_c = eval_cell_drag_mu(
                                viscosity_law,
                                drag_cfg.viscosity,
                                eos,
                                state.u[c],
                                ec,
                            );
                            let beta_sym = eval_packed_beta_df_tensor_global(
                                packed,
                                &permeability.default_law,
                                ec,
                                rho_c,
                                p_c,
                                mu_c,
                                [ux, uy, uz],
                            );
                            let w_vb = w * v_bulk;
                            let dt_inv_m = dt * inv_m;
                            let a_sym = [
                                1.0 + dt_inv_m * bufs.gamma_cell_scratch[c],
                                1.0 + dt_inv_m * bufs.gamma_cell_scratch_y[c],
                                1.0 + dt_inv_m * bufs.gamma_cell_scratch_z[c],
                                dt_inv_m * bufs.gamma_cell_scratch_xy[c],
                                dt_inv_m * bufs.gamma_cell_scratch_xz[c],
                                dt_inv_m * bufs.gamma_cell_scratch_yz[c],
                            ];
                            let u_rel_new = solve_spd_3x3(a_sym, [ux, uy, uz]);
                            let f_dens = sym3_matvec(beta_sym, u_rel_new);
                            let [fx, fy, fz] =
                                [w_vb * f_dens[0], w_vb * f_dens[1], w_vb * f_dens[2]];
                            f_sum[0] += fx;
                            f_sum[1] += fy;
                            f_sum[2] += fz;
                            bufs.drag_rhs_scratch[c][0] += fx * inv_vc;
                            bufs.drag_rhs_scratch[c][1] += fy * inv_vc;
                            bufs.drag_rhs_scratch[c][2] += fz * inv_vc;
                            if drag_cfg.include_drag_work {
                                let dw = fx * p.vel[0] + fy * p.vel[1] + fz * p.vel[2];
                                bufs.drag_rhs_scratch[c][3] += dw * inv_vc;
                            }
                            local_cfd_sink[0] -= fx;
                            local_cfd_sink[1] -= fy;
                            local_cfd_sink[2] -= fz;
                        }
                    }
                }
                let b = idx * 3;
                bufs.partial_soa[b] = f_sum[0];
                bufs.partial_soa[b + 1] = f_sum[1];
                bufs.partial_soa[b + 2] = f_sum[2];
            }

            for (rhs, d) in state.rhs.iter_mut().zip(bufs.drag_rhs_scratch.iter()) {
                rhs.rho_u -= d[0];
                rhs.rho_v -= d[1];
                rhs.rho_w -= d[2];
                rhs.rho_e -= d[3];
            }

            // 6. Reverse-reduce per-point drag forces back to owning PD ranks.
            bufs.reverse_reduce_f64_internal(comm, 3);
            let mut local_pd_drag_force = [0.0f64; 3];
            for (k, out_f) in out_forces.iter_mut().enumerate().take(bufs.local_count) {
                let b = k * 3;
                let fd = [
                    bufs.owned_reduced_soa[b],
                    bufs.owned_reduced_soa[b + 1],
                    bufs.owned_reduced_soa[b + 2],
                ];
                out_f.drag = fd;
                local_pd_drag_force[0] += fd[0];
                local_pd_drag_force[1] += fd[1];
                local_pd_drag_force[2] += fd[2];
            }

            let (cfd_drag_sink, pd_drag_force, pd_pgrad_force) = if comm.size() > 1 {
                (
                    [
                        comm.all_reduce_sum_f64(local_cfd_sink[0]),
                        comm.all_reduce_sum_f64(local_cfd_sink[1]),
                        comm.all_reduce_sum_f64(local_cfd_sink[2]),
                    ],
                    [
                        comm.all_reduce_sum_f64(local_pd_drag_force[0]),
                        comm.all_reduce_sum_f64(local_pd_drag_force[1]),
                        comm.all_reduce_sum_f64(local_pd_drag_force[2]),
                    ],
                    [
                        comm.all_reduce_sum_f64(local_pd_pgrad_force[0]),
                        comm.all_reduce_sum_f64(local_pd_pgrad_force[1]),
                        comm.all_reduce_sum_f64(local_pd_pgrad_force[2]),
                    ],
                )
            } else {
                (local_cfd_sink, local_pd_drag_force, local_pd_pgrad_force)
            };

            bufs.gamma_cell_valid = true;

            return DragExchangeTotals {
                cfd_drag_sink,
                pd_drag_force,
                pd_pgrad_force,
            };
        }

        if use_point_implicit {
            bufs.gamma_cell_valid = false;
            return assemble_coupled_point_implicit_drag_mpi(
                mesh,
                global,
                state,
                permeability,
                porosity_cfg,
                drag_cfg,
                viscosity_law,
                dt,
                comm,
                bufs,
                out_forces,
            );
        }

        // Pass 3: evaluate nonlinear Darcy–Forchheimer closure once per owned PD point.
        out_forces.clear();
        out_forces.reserve(bufs.local_count);
        bufs.owned_closure_flat
            .resize(bufs.local_count * DRAG_EXPLICIT_SCATTER_STRIDE, 0.0);

        let mut local_pd_drag_force = [0.0f64; 3];
        let mut local_pd_pgrad_force = [0.0f64; 3];

        for k in 0..bufs.local_count {
            let p = bufs.local_points[k];
            let b = k * DRAG_GATHER_STRIDE;
            let s = &bufs.owned_reduced_soa[b..b + DRAG_GATHER_STRIDE];
            let rho = s[0];
            let u_g = [s[1], s[2], s[3]];
            let eps = s[4];
            let grad_p = [s[5], s[6], s[7]];
            let p_gas = s[12];
            let t_gas = s[13];
            let mu_p = drag_cfg.mu_at(viscosity_law, t_gas);

            let law = bufs.law_ref_for_local(k, permeability);
            let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
            let v_bulk = p.volume / phi_p;
            let u_rel = [u_g[0] - p.vel[0], u_g[1] - p.vel[1], u_g[2] - p.vel[2]];
            let f_drag = if use_point_implicit {
                let m_g_pred = s[8];
                let u_rel_pred = [s[9] - p.vel[0], s[10] - p.vel[1], s[11] - p.vel[2]];
                let pi = point_implicit_darcy_forchheimer_at_pressure(
                    law,
                    eps,
                    rho,
                    p_gas,
                    mu_p,
                    m_g_pred,
                    u_rel_pred,
                    dt,
                );
                [
                    v_bulk * pi.force_density[0],
                    v_bulk * pi.force_density[1],
                    v_bulk * pi.force_density[2],
                ]
            } else if law.has_rotation() {
                let fd = law.drag_force_density_at_pressure(eps, rho, p_gas, mu_p, u_rel);
                [v_bulk * fd[0], v_bulk * fd[1], v_bulk * fd[2]]
            } else {
                let beta = law.beta_df_tensor_at_pressure(eps, rho, p_gas, mu_p, u_rel);
                [
                    v_bulk * beta[0] * u_rel[0],
                    v_bulk * beta[1] * u_rel[1],
                    v_bulk * beta[2] * u_rel[2],
                ]
            };
            let beta_tan = law.beta_df_tangent_tensor_global_at_pressure(
                eps,
                rho,
                p_gas,
                mu_p,
                u_rel,
            );

            let f_pgrad = if drag_cfg.include_pressure_grad {
                [
                    -p.volume * grad_p[0],
                    -p.volume * grad_p[1],
                    -p.volume * grad_p[2],
                ]
            } else {
                [0.0; 3]
            };

            let drag_work = if drag_cfg.include_drag_work {
                f_drag[0] * p.vel[0] + f_drag[1] * p.vel[1] + f_drag[2] * p.vel[2]
            } else {
                0.0
            };

            out_forces.push(PointForce {
                drag: f_drag,
                pressure_grad: f_pgrad,
            });
            local_pd_drag_force[0] += f_drag[0];
            local_pd_drag_force[1] += f_drag[1];
            local_pd_drag_force[2] += f_drag[2];
            local_pd_pgrad_force[0] += f_pgrad[0];
            local_pd_pgrad_force[1] += f_pgrad[1];
            local_pd_pgrad_force[2] += f_pgrad[2];

            let ob = k * DRAG_EXPLICIT_SCATTER_STRIDE;
            bufs.owned_closure_flat[ob] = f_drag[0];
            bufs.owned_closure_flat[ob + 1] = f_drag[1];
            bufs.owned_closure_flat[ob + 2] = f_drag[2];
            bufs.owned_closure_flat[ob + 3] = drag_work;
            bufs.owned_closure_flat[ob + 4] = v_bulk * beta_tan[0];
            bufs.owned_closure_flat[ob + 5] = v_bulk * beta_tan[1];
            bufs.owned_closure_flat[ob + 6] = v_bulk * beta_tan[2];
            bufs.owned_closure_flat[ob + 7] = v_bulk * beta_tan[3];
            bufs.owned_closure_flat[ob + 8] = v_bulk * beta_tan[4];
            bufs.owned_closure_flat[ob + 9] = v_bulk * beta_tan[5];
        }

        // Pass 4: sparse forward exchange of `(f_drag, drag_work, v_bulk * B_tan)`
        // to overlapping CFD ranks in a single MPI round.
        bufs.forward_exchange_closure_internal(comm, DRAG_EXPLICIT_SCATTER_STRIDE);

        // Pass 5: scatter equal-and-opposite drag sink and deposited cell-local
        // tangent drag conductance `gamma_cell*` onto owned CFD cells.
        let n_cells = state.rhs.len();
        bufs.gamma_cell_scratch.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch.fill(0.0);
        bufs.gamma_cell_scratch_y.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch_y.fill(0.0);
        bufs.gamma_cell_scratch_z.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch_z.fill(0.0);
        bufs.gamma_cell_scratch_xy.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch_xy.fill(0.0);
        bufs.gamma_cell_scratch_xz.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch_xz.fill(0.0);
        bufs.gamma_cell_scratch_yz.resize(n_cells, 0.0);
        bufs.gamma_cell_scratch_yz.fill(0.0);
        if use_point_implicit {
            bufs.drag_rhs_scratch.resize(n_cells, [0.0; 4]);
            bufs.drag_rhs_scratch.fill([0.0; 4]);
        }

        let mut local_cfd_sink = [0.0f64; 3];
        for idx in 0..n_routed {
            let p = bufs.global_points[idx];
            let rb = idx * DRAG_EXPLICIT_SCATTER_STRIDE;
            let f_drag = [
                bufs.routed_closure_flat[rb],
                bufs.routed_closure_flat[rb + 1],
                bufs.routed_closure_flat[rb + 2],
            ];
            let drag_work = bufs.routed_closure_flat[rb + 3];
            let vb_tan = [
                bufs.routed_closure_flat[rb + 4],
                bufs.routed_closure_flat[rb + 5],
                bufs.routed_closure_flat[rb + 6],
                bufs.routed_closure_flat[rb + 7],
                bufs.routed_closure_flat[rb + 8],
                bufs.routed_closure_flat[rb + 9],
            ];

            let sx = global.axis_stencil(0, p.pos[0], porosity_cfg.wrap.periodic[0], porosity_cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], porosity_cfg.wrap.periodic[1], porosity_cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], porosity_cfg.wrap.periodic[2], porosity_cfg.kernel);

            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let w = if sharpen {
                            sharpened_drag_weight(
                                w,
                                bufs.drag_sharpen_inv_ws[idx],
                                porosity.eps[c],
                                phi_threshold,
                            )
                        } else {
                            w
                        };
                        if sharpen && w <= 0.0 {
                            continue;
                        }
                        let inv_vc = 1.0 / mesh.cell_volume(c);
                        let w_inv_v = w * inv_vc;
                        bufs.gamma_cell_scratch[c] += w_inv_v * vb_tan[0];
                        bufs.gamma_cell_scratch_y[c] += w_inv_v * vb_tan[1];
                        bufs.gamma_cell_scratch_z[c] += w_inv_v * vb_tan[2];
                        bufs.gamma_cell_scratch_xy[c] += w_inv_v * vb_tan[3];
                        bufs.gamma_cell_scratch_xz[c] += w_inv_v * vb_tan[4];
                        bufs.gamma_cell_scratch_yz[c] += w_inv_v * vb_tan[5];
                        if use_point_implicit {
                            bufs.drag_rhs_scratch[c][0] += f_drag[0] * w_inv_v;
                            bufs.drag_rhs_scratch[c][1] += f_drag[1] * w_inv_v;
                            bufs.drag_rhs_scratch[c][2] += f_drag[2] * w_inv_v;
                            if drag_cfg.include_drag_work {
                                bufs.drag_rhs_scratch[c][3] += drag_work * w_inv_v;
                            }
                        } else {
                            state.rhs[c].rho_u -= f_drag[0] * w_inv_v;
                            state.rhs[c].rho_v -= f_drag[1] * w_inv_v;
                            state.rhs[c].rho_w -= f_drag[2] * w_inv_v;
                            if drag_cfg.include_drag_work {
                                state.rhs[c].rho_e -= drag_work * w_inv_v;
                            }
                        }
                        local_cfd_sink[0] -= w * f_drag[0];
                        local_cfd_sink[1] -= w * f_drag[1];
                        local_cfd_sink[2] -= w * f_drag[2];
                    }
                }
            }
        }
        bufs.gamma_cell_valid = true;

        if use_point_implicit {
            for (rhs, d) in state.rhs.iter_mut().zip(bufs.drag_rhs_scratch.iter()) {
                rhs.rho_u -= d[0];
                rhs.rho_v -= d[1];
                rhs.rho_w -= d[2];
                rhs.rho_e -= d[3];
            }
        }

        let (cfd_drag_sink, pd_drag_force, pd_pgrad_force) = if comm.size() > 1 {
            (
                [
                    comm.all_reduce_sum_f64(local_cfd_sink[0]),
                    comm.all_reduce_sum_f64(local_cfd_sink[1]),
                    comm.all_reduce_sum_f64(local_cfd_sink[2]),
                ],
                [
                    comm.all_reduce_sum_f64(local_pd_drag_force[0]),
                    comm.all_reduce_sum_f64(local_pd_drag_force[1]),
                    comm.all_reduce_sum_f64(local_pd_drag_force[2]),
                ],
                [
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[0]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[1]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[2]),
                ],
            )
        } else {
            (local_cfd_sink, local_pd_drag_force, local_pd_pgrad_force)
        };

        DragExchangeTotals {
            cfd_drag_sink,
            pd_drag_force,
            pd_pgrad_force,
        }
    }

    /// Evaluate the coupled multi-cell point-implicit state across MPI ranks at
    /// `du` (or `du_trial`), updating owner-side forces/tangents and cell-side
    /// residuals and variational objective.
    #[allow(clippy::too_many_arguments)]
    fn eval_coupled_pi_state_mpi(
        bufs: &mut MpiCouplingBuffers,
        pi: &mut DragScratchBuffers,
        comm: &dyn CommBackend,
        use_trial: bool,
        dt: f64,
    ) -> (f64, f64, f64) {
        let n_routed = bufs.global_points.len();
        let n_owned = bufs.local_count;
        bufs.partial_soa.resize(n_routed * 3, 0.0);

        let (du_x, du_y, du_z) = if use_trial {
            (
                pi.cell_du_trial_x.as_slice(),
                pi.cell_du_trial_y.as_slice(),
                pi.cell_du_trial_z.as_slice(),
            )
        } else {
            (
                pi.cell_du_x.as_slice(),
                pi.cell_du_y.as_slice(),
                pi.cell_du_z.as_slice(),
            )
        };
        let u0_x = pi.cell_u0_x.as_slice();
        let u0_y = pi.cell_u0_y.as_slice();
        let u0_z = pi.cell_u0_z.as_slice();
        let offsets = pi.stencil_offsets.as_slice();
        let s_cells = pi.stencil_cells.as_slice();
        let s_weights = pi.stencil_weights.as_slice();

        // 1. Gather partial (W (u0 + du))_p for routed points.
        for idx in 0..n_routed {
            let s0 = offsets[idx];
            let s1 = offsets[idx + 1];
            let mut ugx = 0.0;
            let mut ugy = 0.0;
            let mut ugz = 0.0;
            for s in s0..s1 {
                let c = s_cells[s];
                let w = s_weights[s];
                ugx += w * (u0_x[c] + du_x[c]);
                ugy += w * (u0_y[c] + du_y[c]);
                ugz += w * (u0_z[c] + du_z[c]);
            }
            let b = idx * 3;
            bufs.partial_soa[b] = ugx;
            bufs.partial_soa[b + 1] = ugy;
            bufs.partial_soa[b + 2] = ugz;
        }
        bufs.reverse_reduce_f64_internal(comm, 3);

        // 2. Owner-side nonlinear force & tangent evaluation.
        bufs.owned_closure_flat.resize(n_owned * 3, 0.0);
        let mut j_pts_loc = 0.0f64;
        for k in 0..n_owned {
            let b = k * 3;
            let ugx = bufs.owned_reduced_soa[b];
            let ugy = bufs.owned_reduced_soa[b + 1];
            let ugz = bufs.owned_reduced_soa[b + 2];
            let rx_g = ugx - pi.pt_us_x[k];
            let ry_g = ugy - pi.pt_us_y[k];
            let rz_g = ugz - pi.pt_us_z[k];
            let rotated = pi.pt_rotated[k] != 0;
            let (rx, ry, rz) = if rotated {
                (
                    pi.pt_r00[k] * rx_g + pi.pt_r10[k] * ry_g + pi.pt_r20[k] * rz_g,
                    pi.pt_r01[k] * rx_g + pi.pt_r11[k] * ry_g + pi.pt_r21[k] * rz_g,
                    pi.pt_r02[k] * rx_g + pi.pt_r12[k] * ry_g + pi.pt_r22[k] * rz_g,
                )
            } else {
                (rx_g, ry_g, rz_g)
            };
            let bdx = pi.pt_beta_dx[k];
            let bdy = pi.pt_beta_dy[k];
            let bdz = pi.pt_beta_dz[k];
            let bx = pi.pt_beta_bx[k];
            let by = pi.pt_beta_by[k];
            let bz = pi.pt_beta_bz[k];
            let s_sq = bx * rx * rx + by * ry * ry + bz * rz * rz;
            let s_val = s_sq.sqrt();
            let bsec_x = bdx + s_val * bx;
            let bsec_y = bdy + s_val * by;
            let bsec_z = bdz + s_val * bz;
            let fx_l = bsec_x * rx;
            let fy_l = bsec_y * ry;
            let fz_l = bsec_z * rz;
            let (fx, fy, fz) = if rotated {
                (
                    pi.pt_r00[k] * fx_l + pi.pt_r01[k] * fy_l + pi.pt_r02[k] * fz_l,
                    pi.pt_r10[k] * fx_l + pi.pt_r11[k] * fy_l + pi.pt_r12[k] * fz_l,
                    pi.pt_r20[k] * fx_l + pi.pt_r21[k] * fy_l + pi.pt_r22[k] * fz_l,
                )
            } else {
                (fx_l, fy_l, fz_l)
            };

            pi.pt_f_x[k] = fx;
            pi.pt_f_y[k] = fy;
            pi.pt_f_z[k] = fz;
            pi.pt_beta_sec_x[k] = bsec_x;
            pi.pt_beta_sec_y[k] = bsec_y;
            pi.pt_beta_sec_z[k] = bsec_z;
            pi.pt_beta_tan_extra[k] = s_val;
            if s_val > 1.0e-30 {
                let inv_s = 1.0 / s_val;
                pi.pt_dir_x[k] = bx * rx * inv_s;
                pi.pt_dir_y[k] = by * ry * inv_s;
                pi.pt_dir_z[k] = bz * rz * inv_s;
            } else {
                pi.pt_dir_x[k] = 0.0;
                pi.pt_dir_y[k] = 0.0;
                pi.pt_dir_z[k] = 0.0;
            }
            j_pts_loc += 0.5 * (bdx * rx * rx + bdy * ry * ry + bdz * rz * rz)
                + (1.0 / 3.0) * s_sq * s_val;
            bufs.owned_closure_flat[b] = fx;
            bufs.owned_closure_flat[b + 1] = fy;
            bufs.owned_closure_flat[b + 2] = fz;
        }
        bufs.forward_exchange_closure_internal(comm, 3);

        // 3. Scatter W^T F onto local active cells and form residual.
        let active = pi.active_cells.as_slice();
        for &c in active {
            pi.cell_wt_fx[c] = 0.0;
            pi.cell_wt_fy[c] = 0.0;
            pi.cell_wt_fz[c] = 0.0;
        }
        for idx in 0..n_routed {
            let s0 = offsets[idx];
            let s1 = offsets[idx + 1];
            let rb = idx * 3;
            let fx = bufs.routed_closure_flat[rb];
            let fy = bufs.routed_closure_flat[rb + 1];
            let fz = bufs.routed_closure_flat[rb + 2];
            for s in s0..s1 {
                let c = s_cells[s];
                let w = s_weights[s];
                pi.cell_wt_fx[c] += w * fx;
                pi.cell_wt_fy[c] += w * fy;
                pi.cell_wt_fz[c] += w * fz;
            }
        }

        let inv_dt = 1.0 / dt;
        let mut res_sq_loc = 0.0f64;
        let mut rhs_sq_loc = 0.0f64;
        let mut wtf_sq_loc = 0.0f64;
        let mut j_cell_loc = 0.0f64;
        for &c in active {
            let dux = du_x[c];
            let duy = du_y[c];
            let duz = du_z[c];
            let mv_over_dt = pi.cell_mv[c] * inv_dt;
            let rfx = pi.cell_rhs_fx[c];
            let rfy = pi.cell_rhs_fy[c];
            let rfz = pi.cell_rhs_fz[c];
            let wfx = pi.cell_wt_fx[c];
            let wfy = pi.cell_wt_fy[c];
            let wfz = pi.cell_wt_fz[c];
            let rx = rfx - mv_over_dt * dux - wfx;
            let ry = rfy - mv_over_dt * duy - wfy;
            let rz = rfz - mv_over_dt * duz - wfz;
            pi.cell_res_x[c] = rx;
            pi.cell_res_y[c] = ry;
            pi.cell_res_z[c] = rz;
            res_sq_loc += rx * rx + ry * ry + rz * rz;
            rhs_sq_loc += rfx * rfx + rfy * rfy + rfz * rfz;
            wtf_sq_loc += wfx * wfx + wfy * wfy + wfz * wfz;
            j_cell_loc += 0.5 * mv_over_dt * (dux * dux + duy * duy + duz * duz)
                - (rfx * dux + rfy * duy + rfz * duz);
        }

        let j_loc = j_cell_loc + j_pts_loc;
        let (res_sq, rhs_sq, wtf_sq, j_tot) = if comm.size() > 1 {
            (
                comm.all_reduce_sum_f64(res_sq_loc),
                comm.all_reduce_sum_f64(rhs_sq_loc),
                comm.all_reduce_sum_f64(wtf_sq_loc),
                comm.all_reduce_sum_f64(j_loc),
            )
        } else {
            (res_sq_loc, rhs_sq_loc, wtf_sq_loc, j_loc)
        };
        (res_sq.sqrt(), rhs_sq.max(wtf_sq).sqrt().max(1.0e-30), j_tot)
    }

    /// MPI-routed coupled multi-cell point-implicit Darcy–Forchheimer solver
    /// matching the serial `assemble_coupled_point_implicit_drag` algorithm
    /// 1-to-1 for exact MPI decomposition invariance.
    #[allow(clippy::too_many_arguments)]
    fn assemble_coupled_point_implicit_drag_mpi(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &mut CfdState,
        permeability: &PointPermeability,
        porosity_cfg: PorosityConfig,
        drag_cfg: DragConfig,
        viscosity_law: Option<Viscosity>,
        dt: f64,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_forces: &mut Vec<PointForce>,
    ) -> DragExchangeTotals {
        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);
        let n_cells = state.rhs.len();
        let n_routed = bufs.global_points.len();
        let n_owned = bufs.local_count;
        let multi_rank = comm.size() > 1;

        let mut pi = std::mem::take(&mut bufs.pi_scratch);
        pi.prepare_coupled_pi(n_cells, n_owned);
        pi.stencil_offsets.reserve(n_routed + 1);

        // Cache CSR stencil for routed points and collect local active cells.
        pi.stencil_offsets.push(0);
        for p in &bufs.global_points {
            let sx = global.axis_stencil(
                0,
                p.pos[0],
                porosity_cfg.wrap.periodic[0],
                porosity_cfg.kernel,
            );
            let sy = global.axis_stencil(
                1,
                p.pos[1],
                porosity_cfg.wrap.periodic[1],
                porosity_cfg.kernel,
            );
            let sz = global.axis_stencil(
                2,
                p.pos[2],
                porosity_cfg.wrap.periodic[2],
                porosity_cfg.kernel,
            );
            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        if w == 0.0 {
                            continue;
                        }
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        pi.stencil_cells.push(c);
                        pi.stencil_weights.push(w);
                        if pi.cell_touched[c] == 0 {
                            pi.cell_touched[c] = 1;
                            pi.active_cells.push(c);
                        }
                    }
                }
            }
            pi.stencil_offsets.push(pi.stencil_cells.len());
        }

        // Owner-side fixed parameters, pressure-gradient forces, and scalar PI initial guess.
        out_forces.clear();
        out_forces.reserve(n_owned);
        bufs.owned_closure_flat.resize(n_owned * 3, 0.0);
        let mut local_pd_pgrad_force = [0.0f64; 3];
        let mut local_any_drag = false;

        for k in 0..n_owned {
            let p = bufs.local_points[k];
            let b = k * DRAG_GATHER_STRIDE;
            let s = &bufs.owned_reduced_soa[b..b + DRAG_GATHER_STRIDE];
            let rho = s[0];
            let eps = s[4];
            let grad_p = [s[5], s[6], s[7]];
            let m_g_pred = s[8];
            let u_rel_pred = [s[9] - p.vel[0], s[10] - p.vel[1], s[11] - p.vel[2]];
            let p_gas = s[12];
            let t_gas = s[13];
            let mu_p = drag_cfg.mu_at(viscosity_law, t_gas);

            let law = bufs.law_ref_for_local(k, permeability);
            let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
            let v_bulk = p.volume / phi_p;
            let eps_c = eps.clamp(1e-6, 1.0);
            let (inv_k, beta_f) = law.inv_k_and_beta_f_tensor_at_pressure(eps_c, p_gas);
            let eps2 = eps_c * eps_c;
            let d_scale = v_bulk * eps2 * mu_p;
            let i_scale = v_bulk * eps2 * eps_c * rho;
            let bd = [d_scale * inv_k[0], d_scale * inv_k[1], d_scale * inv_k[2]];
            let bi = [i_scale * beta_f[0], i_scale * beta_f[1], i_scale * beta_f[2]];
            if bd[0] > 0.0
                || bd[1] > 0.0
                || bd[2] > 0.0
                || bi[0] > 0.0
                || bi[1] > 0.0
                || bi[2] > 0.0
            {
                local_any_drag = true;
            }
            let b_forch = anisotropic_forchheimer_b(bi);
            pi.pt_beta_dx[k] = bd[0];
            pi.pt_beta_dy[k] = bd[1];
            pi.pt_beta_dz[k] = bd[2];
            pi.pt_beta_bx[k] = b_forch[0];
            pi.pt_beta_by[k] = b_forch[1];
            pi.pt_beta_bz[k] = b_forch[2];
            pi.pt_us_x[k] = p.vel[0];
            pi.pt_us_y[k] = p.vel[1];
            pi.pt_us_z[k] = p.vel[2];
            if let Some(rot) = law.principal_rotation().filter(|r| !r.is_identity()) {
                let rm = rot.as_row_major();
                pi.pt_rotated[k] = 1;
                pi.pt_r00[k] = rm[0];
                pi.pt_r01[k] = rm[1];
                pi.pt_r02[k] = rm[2];
                pi.pt_r10[k] = rm[3];
                pi.pt_r11[k] = rm[4];
                pi.pt_r12[k] = rm[5];
                pi.pt_r20[k] = rm[6];
                pi.pt_r21[k] = rm[7];
                pi.pt_r22[k] = rm[8];
            } else {
                pi.pt_rotated[k] = 0;
            }

            let pi_sol = point_implicit_darcy_forchheimer_at_pressure(
                law,
                eps,
                rho,
                p_gas,
                mu_p,
                m_g_pred,
                u_rel_pred,
                dt,
            );
            let ob = k * 3;
            bufs.owned_closure_flat[ob] = v_bulk * pi_sol.force_density[0];
            bufs.owned_closure_flat[ob + 1] = v_bulk * pi_sol.force_density[1];
            bufs.owned_closure_flat[ob + 2] = v_bulk * pi_sol.force_density[2];

            let f_pgrad = if drag_cfg.include_pressure_grad {
                [
                    -p.volume * grad_p[0],
                    -p.volume * grad_p[1],
                    -p.volume * grad_p[2],
                ]
            } else {
                [0.0; 3]
            };
            local_pd_pgrad_force[0] += f_pgrad[0];
            local_pd_pgrad_force[1] += f_pgrad[1];
            local_pd_pgrad_force[2] += f_pgrad[2];
            out_forces.push(PointForce {
                drag: [0.0; 3],
                pressure_grad: f_pgrad,
            });
        }

        let any_drag_f = if local_any_drag { 1.0 } else { 0.0 };
        let global_any_drag = if multi_rank {
            comm.all_reduce_sum_f64(any_drag_f) > 0.0
        } else {
            local_any_drag
        };
        let global_n_active = if multi_rank {
            comm.all_reduce_sum_f64(pi.active_cells.len() as f64) as usize
        } else {
            pi.active_cells.len()
        };

        if !global_any_drag || global_n_active == 0 {
            for &c in &pi.active_cells {
                pi.cell_touched[c] = 0;
            }
            bufs.pi_scratch = pi;
            let pd_pgrad_force = if multi_rank {
                [
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[0]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[1]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[2]),
                ]
            } else {
                local_pd_pgrad_force
            };
            return DragExchangeTotals {
                cfd_drag_sink: [0.0; 3],
                pd_drag_force: [0.0; 3],
                pd_pgrad_force,
            };
        }

        // Precompute active-cell bulk masses, pre-drag velocities, and inviscid forces.
        for &c in &pi.active_cells {
            let vc = mesh.cell_volume(c);
            let m_raw = state.u[c].rho;
            let m_c = m_raw.max(1e-30);
            let inv_mc = 1.0 / m_c;
            let ux = state.u[c].rho_u * inv_mc;
            let uy = state.u[c].rho_v * inv_mc;
            let uz = state.u[c].rho_w * inv_mc;

            let m_pred_raw = m_raw + dt * state.rhs[c].rho;
            let m_floor = if m_raw > 0.0 {
                (0.25 * m_raw).max(1e-30)
            } else {
                1e-30
            };
            let m_pred = m_pred_raw.max(m_floor);
            let mv = m_pred * vc;
            pi.cell_mv[c] = mv;
            pi.cell_inv_mv[c] = 1.0 / mv;
            pi.cell_u0_x[c] = ux;
            pi.cell_u0_y[c] = uy;
            pi.cell_u0_z[c] = uz;

            pi.cell_rhs_fx[c] = vc * (state.rhs[c].rho_u - ux * state.rhs[c].rho);
            pi.cell_rhs_fy[c] = vc * (state.rhs[c].rho_v - uy * state.rhs[c].rho);
            pi.cell_rhs_fz[c] = vc * (state.rhs[c].rho_w - uz * state.rhs[c].rho);
            pi.cell_wt_fx[c] = 0.0;
            pi.cell_wt_fy[c] = 0.0;
            pi.cell_wt_fz[c] = 0.0;
        }

        // Build scalar-PI initial guess du_pi via forward scatter of F_pi.
        bufs.forward_exchange_closure_internal(comm, 3);
        for idx in 0..n_routed {
            let s0 = pi.stencil_offsets[idx];
            let s1 = pi.stencil_offsets[idx + 1];
            let rb = idx * 3;
            let fx = bufs.routed_closure_flat[rb];
            let fy = bufs.routed_closure_flat[rb + 1];
            let fz = bufs.routed_closure_flat[rb + 2];
            for s in s0..s1 {
                let c = pi.stencil_cells[s];
                let w = pi.stencil_weights[s];
                pi.cell_wt_fx[c] += w * fx;
                pi.cell_wt_fy[c] += w * fy;
                pi.cell_wt_fz[c] += w * fz;
            }
        }
        for &c in &pi.active_cells {
            let k = dt * pi.cell_inv_mv[c];
            pi.cell_du_trial_x[c] = k * (pi.cell_rhs_fx[c] - pi.cell_wt_fx[c]);
            pi.cell_du_trial_y[c] = k * (pi.cell_rhs_fy[c] - pi.cell_wt_fy[c]);
            pi.cell_du_trial_z[c] = k * (pi.cell_rhs_fz[c] - pi.cell_wt_fz[c]);
        }

        let (res_pi, scale_pi, j_pi) = eval_coupled_pi_state_mpi(bufs, &mut pi, comm, true, dt);
        let mut need_newton = res_pi > 1.0e-13 * scale_pi;
        let (mut res_curr, mut scale_curr, mut j_curr) = (res_pi, scale_pi, j_pi);

        if need_newton {
            for &c in &pi.active_cells {
                pi.cell_du_x[c] = 0.0;
                pi.cell_du_y[c] = 0.0;
                pi.cell_du_z[c] = 0.0;
            }
            let (res_0, scale_0, j_0) = eval_coupled_pi_state_mpi(bufs, &mut pi, comm, false, dt);
            if res_0 <= 1.0e-13 * scale_0 {
                need_newton = false;
            } else if j_pi < j_0 || (j_pi == j_0 && res_pi < res_0) {
                for &c in &pi.active_cells {
                    pi.cell_du_x[c] = pi.cell_du_trial_x[c];
                    pi.cell_du_y[c] = pi.cell_du_trial_y[c];
                    pi.cell_du_z[c] = pi.cell_du_trial_z[c];
                }
                let (r, s, j) = eval_coupled_pi_state_mpi(bufs, &mut pi, comm, false, dt);
                res_curr = r;
                scale_curr = s;
                j_curr = j;
            } else {
                res_curr = res_0;
                scale_curr = scale_0;
                j_curr = j_0;
            }
        }

        if need_newton {
            let max_cg = (global_n_active * 3).clamp(32, 256);
            for _newton in 0..25 {
                if res_curr <= 1.0e-12 * scale_curr {
                    break;
                }

                // dfree = dt * (M V)^{-1} res; b = -dt * W^T (D_tan W dfree) in cg_r.
                for &c in &pi.active_cells {
                    let k = dt * pi.cell_inv_mv[c];
                    pi.cg_dfree_x[c] = k * pi.cell_res_x[c];
                    pi.cg_dfree_y[c] = k * pi.cell_res_y[c];
                    pi.cg_dfree_z[c] = k * pi.cell_res_z[c];
                    pi.cg_r_x[c] = 0.0;
                    pi.cg_r_y[c] = 0.0;
                    pi.cg_r_z[c] = 0.0;
                    pi.cg_z_x[c] = 0.0;
                    pi.cg_z_y[c] = 0.0;
                    pi.cg_z_z[c] = 0.0;
                }
                bufs.partial_soa.resize(n_routed * 3, 0.0);
                for idx in 0..n_routed {
                    let s0 = pi.stencil_offsets[idx];
                    let s1 = pi.stencil_offsets[idx + 1];
                    let mut qx = 0.0;
                    let mut qy = 0.0;
                    let mut qz = 0.0;
                    for s in s0..s1 {
                        let c = pi.stencil_cells[s];
                        let w = pi.stencil_weights[s];
                        qx += w * pi.cg_dfree_x[c];
                        qy += w * pi.cg_dfree_y[c];
                        qz += w * pi.cg_dfree_z[c];
                    }
                    let b = idx * 3;
                    bufs.partial_soa[b] = qx;
                    bufs.partial_soa[b + 1] = qy;
                    bufs.partial_soa[b + 2] = qz;
                }
                bufs.reverse_reduce_f64_internal(comm, 3);
                bufs.owned_closure_flat.resize(n_owned * 3, 0.0);
                for k in 0..n_owned {
                    let b = k * 3;
                    let qx = bufs.owned_reduced_soa[b];
                    let qy = bufs.owned_reduced_soa[b + 1];
                    let qz = bufs.owned_reduced_soa[b + 2];
                    let bsec_x = pi.pt_beta_sec_x[k];
                    let bsec_y = pi.pt_beta_sec_y[k];
                    let bsec_z = pi.pt_beta_sec_z[k];
                    let bext = pi.pt_beta_tan_extra[k];
                    if pi.pt_rotated[k] != 0 {
                        let qlx = pi.pt_r00[k] * qx + pi.pt_r10[k] * qy + pi.pt_r20[k] * qz;
                        let qly = pi.pt_r01[k] * qx + pi.pt_r11[k] * qy + pi.pt_r21[k] * qz;
                        let qlz = pi.pt_r02[k] * qx + pi.pt_r12[k] * qy + pi.pt_r22[k] * qz;
                        let dq =
                            pi.pt_dir_x[k] * qlx + pi.pt_dir_y[k] * qly + pi.pt_dir_z[k] * qlz;
                        let glx = -dt * (bsec_x * qlx + bext * dq * pi.pt_dir_x[k]);
                        let gly = -dt * (bsec_y * qly + bext * dq * pi.pt_dir_y[k]);
                        let glz = -dt * (bsec_z * qlz + bext * dq * pi.pt_dir_z[k]);
                        bufs.owned_closure_flat[b] =
                            pi.pt_r00[k] * glx + pi.pt_r01[k] * gly + pi.pt_r02[k] * glz;
                        bufs.owned_closure_flat[b + 1] =
                            pi.pt_r10[k] * glx + pi.pt_r11[k] * gly + pi.pt_r12[k] * glz;
                        bufs.owned_closure_flat[b + 2] =
                            pi.pt_r20[k] * glx + pi.pt_r21[k] * gly + pi.pt_r22[k] * glz;
                    } else {
                        let dq = pi.pt_dir_x[k] * qx + pi.pt_dir_y[k] * qy + pi.pt_dir_z[k] * qz;
                        bufs.owned_closure_flat[b] =
                            -dt * (bsec_x * qx + bext * dq * pi.pt_dir_x[k]);
                        bufs.owned_closure_flat[b + 1] =
                            -dt * (bsec_y * qy + bext * dq * pi.pt_dir_y[k]);
                        bufs.owned_closure_flat[b + 2] =
                            -dt * (bsec_z * qz + bext * dq * pi.pt_dir_z[k]);
                    }
                }
                bufs.forward_exchange_closure_internal(comm, 3);
                for idx in 0..n_routed {
                    let s0 = pi.stencil_offsets[idx];
                    let s1 = pi.stencil_offsets[idx + 1];
                    let rb = idx * 3;
                    let gx = bufs.routed_closure_flat[rb];
                    let gy = bufs.routed_closure_flat[rb + 1];
                    let gz = bufs.routed_closure_flat[rb + 2];
                    for s in s0..s1 {
                        let c = pi.stencil_cells[s];
                        let w = pi.stencil_weights[s];
                        pi.cg_r_x[c] += w * gx;
                        pi.cg_r_y[c] += w * gy;
                        pi.cg_r_z[c] += w * gz;
                    }
                }

                // Mass-weighted CG.
                let mut rho_loc = 0.0f64;
                for &c in &pi.active_cells {
                    let imv = pi.cell_inv_mv[c];
                    let yx = imv * pi.cg_r_x[c];
                    let yy = imv * pi.cg_r_y[c];
                    let yz = imv * pi.cg_r_z[c];
                    pi.cg_p_x[c] = yx;
                    pi.cg_p_y[c] = yy;
                    pi.cg_p_z[c] = yz;
                    rho_loc += pi.cg_r_x[c] * yx + pi.cg_r_y[c] * yy + pi.cg_r_z[c] * yz;
                }
                let mut rho_cg = if multi_rank {
                    comm.all_reduce_sum_f64(rho_loc)
                } else {
                    rho_loc
                };
                let rho0 = rho_cg;
                if rho0 > 0.0 && rho0.is_finite() {
                    let cg_tol_sq = 1.0e-26 * rho0;
                    for _cg in 0..max_cg {
                        for &c in &pi.active_cells {
                            let mv = pi.cell_mv[c];
                            pi.cg_ap_x[c] = mv * pi.cg_p_x[c];
                            pi.cg_ap_y[c] = mv * pi.cg_p_y[c];
                            pi.cg_ap_z[c] = mv * pi.cg_p_z[c];
                        }
                        for idx in 0..n_routed {
                            let s0 = pi.stencil_offsets[idx];
                            let s1 = pi.stencil_offsets[idx + 1];
                            let mut qx = 0.0;
                            let mut qy = 0.0;
                            let mut qz = 0.0;
                            for s in s0..s1 {
                                let c = pi.stencil_cells[s];
                                let w = pi.stencil_weights[s];
                                qx += w * pi.cg_p_x[c];
                                qy += w * pi.cg_p_y[c];
                                qz += w * pi.cg_p_z[c];
                            }
                            let b = idx * 3;
                            bufs.partial_soa[b] = qx;
                            bufs.partial_soa[b + 1] = qy;
                            bufs.partial_soa[b + 2] = qz;
                        }
                        bufs.reverse_reduce_f64_internal(comm, 3);
                        for k in 0..n_owned {
                            let b = k * 3;
                            let qx = bufs.owned_reduced_soa[b];
                            let qy = bufs.owned_reduced_soa[b + 1];
                            let qz = bufs.owned_reduced_soa[b + 2];
                            let bsec_x = pi.pt_beta_sec_x[k];
                            let bsec_y = pi.pt_beta_sec_y[k];
                            let bsec_z = pi.pt_beta_sec_z[k];
                            let bext = pi.pt_beta_tan_extra[k];
                            if pi.pt_rotated[k] != 0 {
                                let qlx =
                                    pi.pt_r00[k] * qx + pi.pt_r10[k] * qy + pi.pt_r20[k] * qz;
                                let qly =
                                    pi.pt_r01[k] * qx + pi.pt_r11[k] * qy + pi.pt_r21[k] * qz;
                                let qlz =
                                    pi.pt_r02[k] * qx + pi.pt_r12[k] * qy + pi.pt_r22[k] * qz;
                                let dq = pi.pt_dir_x[k] * qlx
                                    + pi.pt_dir_y[k] * qly
                                    + pi.pt_dir_z[k] * qlz;
                                let glx = dt * (bsec_x * qlx + bext * dq * pi.pt_dir_x[k]);
                                let gly = dt * (bsec_y * qly + bext * dq * pi.pt_dir_y[k]);
                                let glz = dt * (bsec_z * qlz + bext * dq * pi.pt_dir_z[k]);
                                bufs.owned_closure_flat[b] =
                                    pi.pt_r00[k] * glx + pi.pt_r01[k] * gly + pi.pt_r02[k] * glz;
                                bufs.owned_closure_flat[b + 1] =
                                    pi.pt_r10[k] * glx + pi.pt_r11[k] * gly + pi.pt_r12[k] * glz;
                                bufs.owned_closure_flat[b + 2] =
                                    pi.pt_r20[k] * glx + pi.pt_r21[k] * gly + pi.pt_r22[k] * glz;
                            } else {
                                let dq = pi.pt_dir_x[k] * qx
                                    + pi.pt_dir_y[k] * qy
                                    + pi.pt_dir_z[k] * qz;
                                bufs.owned_closure_flat[b] =
                                    dt * (bsec_x * qx + bext * dq * pi.pt_dir_x[k]);
                                bufs.owned_closure_flat[b + 1] =
                                    dt * (bsec_y * qy + bext * dq * pi.pt_dir_y[k]);
                                bufs.owned_closure_flat[b + 2] =
                                    dt * (bsec_z * qz + bext * dq * pi.pt_dir_z[k]);
                            }
                        }
                        bufs.forward_exchange_closure_internal(comm, 3);
                        for idx in 0..n_routed {
                            let s0 = pi.stencil_offsets[idx];
                            let s1 = pi.stencil_offsets[idx + 1];
                            let rb = idx * 3;
                            let gx = bufs.routed_closure_flat[rb];
                            let gy = bufs.routed_closure_flat[rb + 1];
                            let gz = bufs.routed_closure_flat[rb + 2];
                            for s in s0..s1 {
                                let c = pi.stencil_cells[s];
                                let w = pi.stencil_weights[s];
                                pi.cg_ap_x[c] += w * gx;
                                pi.cg_ap_y[c] += w * gy;
                                pi.cg_ap_z[c] += w * gz;
                            }
                        }

                        let mut p_ap_loc = 0.0f64;
                        for &c in &pi.active_cells {
                            p_ap_loc += pi.cg_p_x[c] * pi.cg_ap_x[c]
                                + pi.cg_p_y[c] * pi.cg_ap_y[c]
                                + pi.cg_p_z[c] * pi.cg_ap_z[c];
                        }
                        let p_ap = if multi_rank {
                            comm.all_reduce_sum_f64(p_ap_loc)
                        } else {
                            p_ap_loc
                        };
                        if p_ap <= 0.0 || !p_ap.is_finite() {
                            break;
                        }
                        let alpha = rho_cg / p_ap;
                        let mut rho_new_loc = 0.0f64;
                        for &c in &pi.active_cells {
                            pi.cg_z_x[c] += alpha * pi.cg_p_x[c];
                            pi.cg_z_y[c] += alpha * pi.cg_p_y[c];
                            pi.cg_z_z[c] += alpha * pi.cg_p_z[c];
                            pi.cg_r_x[c] -= alpha * pi.cg_ap_x[c];
                            pi.cg_r_y[c] -= alpha * pi.cg_ap_y[c];
                            pi.cg_r_z[c] -= alpha * pi.cg_ap_z[c];
                            let imv = pi.cell_inv_mv[c];
                            rho_new_loc += imv
                                * (pi.cg_r_x[c] * pi.cg_r_x[c]
                                    + pi.cg_r_y[c] * pi.cg_r_y[c]
                                    + pi.cg_r_z[c] * pi.cg_r_z[c]);
                        }
                        let rho_new = if multi_rank {
                            comm.all_reduce_sum_f64(rho_new_loc)
                        } else {
                            rho_new_loc
                        };
                        if rho_new <= cg_tol_sq || !rho_new.is_finite() {
                            break;
                        }
                        let beta_cg = rho_new / rho_cg;
                        for &c in &pi.active_cells {
                            let imv = pi.cell_inv_mv[c];
                            pi.cg_p_x[c] = imv * pi.cg_r_x[c] + beta_cg * pi.cg_p_x[c];
                            pi.cg_p_y[c] = imv * pi.cg_r_y[c] + beta_cg * pi.cg_p_y[c];
                            pi.cg_p_z[c] = imv * pi.cg_r_z[c] + beta_cg * pi.cg_p_z[c];
                        }
                        rho_cg = rho_new;
                    }
                }

                let mut dir_deriv_loc = 0.0f64;
                for &c in &pi.active_cells {
                    let sx = pi.cg_dfree_x[c] + pi.cg_z_x[c];
                    let sy = pi.cg_dfree_y[c] + pi.cg_z_y[c];
                    let sz = pi.cg_dfree_z[c] + pi.cg_z_z[c];
                    pi.cg_z_x[c] = sx;
                    pi.cg_z_y[c] = sy;
                    pi.cg_z_z[c] = sz;
                    dir_deriv_loc -=
                        pi.cell_res_x[c] * sx + pi.cell_res_y[c] * sy + pi.cell_res_z[c] * sz;
                }
                let dir_deriv = if multi_rank {
                    comm.all_reduce_sum_f64(dir_deriv_loc)
                } else {
                    dir_deriv_loc
                };
                if dir_deriv >= 0.0 || !dir_deriv.is_finite() {
                    break;
                }

                let mut lambda = 1.0f64;
                let mut accepted = false;
                for _ls in 0..16 {
                    for &c in &pi.active_cells {
                        pi.cell_du_trial_x[c] = pi.cell_du_x[c] + lambda * pi.cg_z_x[c];
                        pi.cell_du_trial_y[c] = pi.cell_du_y[c] + lambda * pi.cg_z_y[c];
                        pi.cell_du_trial_z[c] = pi.cell_du_z[c] + lambda * pi.cg_z_z[c];
                    }
                    let (res_t, scale_t, j_t) =
                        eval_coupled_pi_state_mpi(bufs, &mut pi, comm, true, dt);
                    if j_t <= j_curr + 1.0e-4 * lambda * dir_deriv || res_t < res_curr {
                        for &c in &pi.active_cells {
                            pi.cell_du_x[c] = pi.cell_du_trial_x[c];
                            pi.cell_du_y[c] = pi.cell_du_trial_y[c];
                            pi.cell_du_z[c] = pi.cell_du_trial_z[c];
                        }
                        res_curr = res_t;
                        scale_curr = scale_t;
                        j_curr = j_t;
                        accepted = true;
                        break;
                    }
                    lambda *= 0.5;
                }
                if !accepted {
                    let _ = eval_coupled_pi_state_mpi(bufs, &mut pi, comm, false, dt);
                    break;
                }
            }
        }

        // Final scatter of (f_drag, drag_work) to overlapping CFD ranks.
        bufs.owned_closure_flat
            .resize(n_owned * DRAG_SCATTER_STRIDE, 0.0);
        let mut local_pd_drag_force = [0.0f64; 3];
        for (k, out_f) in out_forces.iter_mut().enumerate().take(n_owned) {
            let fx = pi.pt_f_x[k];
            let fy = pi.pt_f_y[k];
            let fz = pi.pt_f_z[k];
            let drag_work = if drag_cfg.include_drag_work {
                fx * pi.pt_us_x[k] + fy * pi.pt_us_y[k] + fz * pi.pt_us_z[k]
            } else {
                0.0
            };
            out_f.drag = [fx, fy, fz];
            local_pd_drag_force[0] += fx;
            local_pd_drag_force[1] += fy;
            local_pd_drag_force[2] += fz;
            let ob = k * DRAG_SCATTER_STRIDE;
            bufs.owned_closure_flat[ob] = fx;
            bufs.owned_closure_flat[ob + 1] = fy;
            bufs.owned_closure_flat[ob + 2] = fz;
            bufs.owned_closure_flat[ob + 3] = drag_work;
        }
        bufs.forward_exchange_closure_internal(comm, DRAG_SCATTER_STRIDE);

        for &c in &pi.active_cells {
            pi.drag_rhs_u[c] = 0.0;
            pi.drag_rhs_v[c] = 0.0;
            pi.drag_rhs_w[c] = 0.0;
            pi.drag_rhs_e[c] = 0.0;
        }
        let mut local_cfd_sink = [0.0f64; 3];
        for idx in 0..n_routed {
            let rb = idx * DRAG_SCATTER_STRIDE;
            let fx = bufs.routed_closure_flat[rb];
            let fy = bufs.routed_closure_flat[rb + 1];
            let fz = bufs.routed_closure_flat[rb + 2];
            let drag_work = bufs.routed_closure_flat[rb + 3];
            let s0 = pi.stencil_offsets[idx];
            let s1 = pi.stencil_offsets[idx + 1];
            for s in s0..s1 {
                let c = pi.stencil_cells[s];
                let w = pi.stencil_weights[s];
                let w_inv_v = w / mesh.cell_volume(c);
                pi.drag_rhs_u[c] += fx * w_inv_v;
                pi.drag_rhs_v[c] += fy * w_inv_v;
                pi.drag_rhs_w[c] += fz * w_inv_v;
                if drag_cfg.include_drag_work {
                    pi.drag_rhs_e[c] += drag_work * w_inv_v;
                }
                local_cfd_sink[0] -= w * fx;
                local_cfd_sink[1] -= w * fy;
                local_cfd_sink[2] -= w * fz;
            }
        }
        for &c in &pi.active_cells {
            state.rhs[c].rho_u -= pi.drag_rhs_u[c];
            state.rhs[c].rho_v -= pi.drag_rhs_v[c];
            state.rhs[c].rho_w -= pi.drag_rhs_w[c];
            state.rhs[c].rho_e -= pi.drag_rhs_e[c];
            pi.drag_rhs_u[c] = 0.0;
            pi.drag_rhs_v[c] = 0.0;
            pi.drag_rhs_w[c] = 0.0;
            pi.drag_rhs_e[c] = 0.0;
            pi.cell_touched[c] = 0;
        }
        if let Some(mut cell_rate) = pi.coupled_rate.take() {
            bufs.owned_closure_flat.resize(n_owned * 3, 0.0);
            for (k, to) in bufs.owned_closure_flat.as_chunks_mut::<3>().0.iter_mut().enumerate().take(n_owned) {
                to.copy_from_slice(&pi.coupled_point_rate(k));
            }
            bufs.forward_exchange_closure_internal(comm, 3);
            for (idx, rate) in bufs.routed_closure_flat.as_chunks::<3>().0.iter().enumerate().take(n_routed) {
                for s in pi.stencil_offsets[idx]..pi.stencil_offsets[idx + 1] {
                    let c = pi.stencil_cells[s];
                    let share = coupled_rate_share(pi.stencil_weights[s]) / mesh.cell_volume(c);
                    for axis in 0..3 {
                        cell_rate[c][axis] += share * rate[axis];
                    }
                }
            }
            pi.coupled_rate = Some(cell_rate);
        }
        bufs.pi_scratch = pi;

        let (cfd_drag_sink, pd_drag_force, pd_pgrad_force) = if multi_rank {
            (
                [
                    comm.all_reduce_sum_f64(local_cfd_sink[0]),
                    comm.all_reduce_sum_f64(local_cfd_sink[1]),
                    comm.all_reduce_sum_f64(local_cfd_sink[2]),
                ],
                [
                    comm.all_reduce_sum_f64(local_pd_drag_force[0]),
                    comm.all_reduce_sum_f64(local_pd_drag_force[1]),
                    comm.all_reduce_sum_f64(local_pd_drag_force[2]),
                ],
                [
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[0]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[1]),
                    comm.all_reduce_sum_f64(local_pd_pgrad_force[2]),
                ],
            )
        } else {
            (local_cfd_sink, local_pd_drag_force, local_pd_pgrad_force)
        };

        DragExchangeTotals {
            cfd_drag_sink,
            pd_drag_force,
            pd_pgrad_force,
        }
    }

    /// `PreFlux` system (`feature = "mpi-routing"`): keep the routed points in
    /// [`MpiCouplingBuffers`] equal to [`PeriPointSet`], so that
    /// [`darcy_forchheimer_source_mpi_system`] acts on the same points as the
    /// serial `darcy_forchheimer_source_system`, which reads `PeriPointSet`
    /// directly on every stage.
    ///
    /// The buffers are (re)synced when they have never been synced, or when
    /// `PeriPointSet` differs on any rank from the owned points of the last
    /// sync (exact `PeriPoint` comparison: id, position, velocity, volume).
    /// Whether to sync is agreed collectively (one scalar all-reduce when
    /// `comm.size() > 1`) because `sync_points` is a collective call.
    ///
    /// The global grid is taken from `UniformMeshConfig` when registered
    /// (as `deposit_points_system` does), else from a grid already recorded in
    /// the buffers, else from the (then undecomposed) mesh. Previously it was
    /// built from the rank-local mesh whenever the buffers had no grid yet,
    /// which on a decomposed mesh is this rank's subdomain only.
    ///
    /// In the coupled seam `deposit_points_system` (`PreHalo`) has already
    /// synced the same `PeriPointSet`, so the comparison holds and this system
    /// changes nothing. It matters for CFD sub-Apps that prescribe porosity
    /// and register `DarcyForchheimerPlugin` without a deposit system: before
    /// this system existed the routed drag acted on zero points, and while it
    /// synced only once, a driver that moved the points (prescribed motion)
    /// left the MPI drag on the first step's positions and velocities.
    pub fn sync_unsynced_points_mpi_system(
        mesh: Res<UniformMesh>,
        mesh_cfg: Option<Res<field_core::UniformMeshConfig>>,
        points: Option<Res<PeriPointSet>>,
        porosity_cfg: Res<PorosityConfig>,
        comm: Res<CommResource>,
        mut mpi_bufs: ResMut<MpiCouplingBuffers>,
    ) {
        let Some(points) = points.as_deref() else {
            return;
        };
        resync_points_if_stale(
            &mesh,
            mesh_cfg.as_deref(),
            &points.points,
            *porosity_cfg,
            comm.0.as_ref(),
            &mut mpi_bufs,
        );
    }

    /// Body of [`sync_unsynced_points_mpi_system`], callable without an App:
    /// (re)sync `bufs` to `points` when they have never been synced or when
    /// `points` differs on any rank from the owned points of the last sync.
    /// Returns whether a re-sync happened (the same on every rank).
    ///
    /// Collective when `comm.size() > 1` (one scalar all-reduce, plus the
    /// `sync_points` exchange when stale). On a uniform mesh it makes no heap
    /// allocation once `bufs` has seen the largest routed set of the run.
    pub fn resync_points_if_stale(
        mesh: &UniformMesh,
        mesh_cfg: Option<&field_core::UniformMeshConfig>,
        points: &[PeriPoint],
        porosity_cfg: PorosityConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
    ) -> bool {
        let local_stale = !bufs.points_synced || bufs.local_points.as_slice() != points;
        let stale = if comm.size() > 1 {
            comm.all_reduce_sum_f64(if local_stale { 1.0 } else { 0.0 }) > 0.0
        } else {
            local_stale
        };
        if !stale {
            return false;
        }
        // Global grid as in `deposit_points_system`: from `UniformMeshConfig`
        // when registered. `from_serial_mesh` on a decomposed mesh would
        // describe only this rank's subdomain.
        let global = match (mesh_cfg, bufs.global_grid.as_ref()) {
            (Some(c), _) => GlobalUniformGrid::from_mesh_config(c),
            (None, Some(g)) => g.clone(),
            (None, None) => GlobalUniformGrid::from_serial_mesh(mesh),
        };
        bufs.configure_subdomain(mesh, &global, porosity_cfg);
        bufs.sync_points(comm, points);
        true
    }

    /// `PreFlux` system (`feature = "mpi-routing"`): record
    /// `InterfaceSharpeningConfig::phi_threshold` (or `0.0` when the resource is
    /// absent, as in serial) for [`darcy_forchheimer_source_mpi_system`].
    ///
    /// The serial `darcy_forchheimer_source_system` reads the sharpening
    /// resource directly; the MPI system cannot, because it already has the
    /// maximum of 10 system parameters. Every registration of the MPI drag
    /// system (`DarcyForchheimerPlugin`, `couple_peri_cfd_momentum`,
    /// `couple_peri_cfd_multirate`, the quasi-steady coupled builder) also
    /// registers this system.
    pub fn record_drag_sharpening_mpi_system(
        sharpening: Option<Res<InterfaceSharpeningConfig>>,
        drag_visc: Option<Res<DragViscosity>>,
        mut mpi_bufs: ResMut<MpiCouplingBuffers>,
    ) {
        mpi_bufs.drag_phi_threshold = sharpening.map_or(0.0, |s| s.phi_threshold);
        mpi_bufs.drag_viscosity_law = drag_visc.as_deref().map(|v| v.0);
    }

    /// `PostFlux` system (`feature = "mpi-routing"`): MPI-routed
    /// Darcy–Forchheimer drag + `-V_p ∇p` interphase momentum exchange with
    /// stage-weighted force accumulation into [`InterphaseForceField`].
    #[allow(clippy::too_many_arguments)]
    pub fn darcy_forchheimer_source_mpi_system(
        mesh: Res<UniformMesh>,
        reg: Res<FieldRegistry>,
        eos: Res<EosResource>,
        solver: Res<SolverState>,
        porosity_cfg: Res<PorosityConfig>,
        permeability: Res<PointPermeability>,
        drag_cfg: Res<DragConfig>,
        comm: Res<CommResource>,
        mut mpi_bufs: ResMut<MpiCouplingBuffers>,
        mut forces: ResMut<InterphaseForceField>,
    ) {
        let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
        let por = reg.expect::<PorosityField>("PorosityField not registered");
        let global = mpi_bufs
            .global_grid
            .clone()
            .unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(&mesh));

        if solver.rk_stage == RkStage::First || !mpi_bufs.laws_synced {
            mpi_bufs.sync_permeability(comm.0.as_ref(), &permeability);
        }

        // Temporarily swap out reusable `stage_forces_scratch` to satisfy borrow checker
        // without allocating.
        let mut stage_forces = std::mem::take(&mut mpi_bufs.stage_forces_scratch);
        let phi_threshold = mpi_bufs.drag_phi_threshold;
        let visc_law = mpi_bufs.drag_viscosity_law;
        forces.scratch.before_gas_drag(&state.rhs);
        mpi_bufs.pi_scratch.coupled_rate = forces.scratch.coupled_rate.take();
        let totals = assemble_darcy_forchheimer_exchange_mpi_sharpened_with_viscosity(
            &mesh,
            &global,
            &mut state,
            &por,
            &*eos.0,
            &permeability,
            *porosity_cfg,
            *drag_cfg,
            visc_law,
            solver.dt,
            phi_threshold,
            comm.0.as_ref(),
            &mut mpi_bufs,
            &mut stage_forces,
        );
        forces.scratch.coupled_rate = mpi_bufs.pi_scratch.coupled_rate.take();

        let (w_stage, reset) = drag_cfg.stage_weights.weight_and_reset(solver.rk_stage);
        if reset || forces.step_forces.len() != stage_forces.len() {
            forces.step_forces.clear();
            forces
                .step_forces
                .resize(stage_forces.len(), PointForce::default());
        }
        for (acc, f) in forces.step_forces.iter_mut().zip(stage_forces.iter()) {
            for d in 0..3 {
                acc.drag[d] += w_stage * f.drag[d];
                acc.pressure_grad[d] += w_stage * f.pressure_grad[d];
            }
        }

        forces.forces.clear();
        forces.forces.extend_from_slice(&stage_forces);
        mpi_bufs.stage_forces_scratch = stage_forces;

        if mpi_bufs.gamma_cell_valid {
            forces.copy_gamma_cell_from_slices(
                &mpi_bufs.gamma_cell_scratch,
                &mpi_bufs.gamma_cell_scratch_y,
                &mpi_bufs.gamma_cell_scratch_z,
                &mpi_bufs.gamma_cell_scratch_xy,
                &mpi_bufs.gamma_cell_scratch_xz,
                &mpi_bufs.gamma_cell_scratch_yz,
            );
        } else {
            forces.scratch.gamma_cell_valid = false;
        }
        forces.scratch.after_gas_drag(&state, solver.dt, drag_cfg.integration);

        forces.total_cfd_drag_sink = totals.cfd_drag_sink;
        forces.total_pd_drag_force = totals.pd_drag_force;
        forces.total_pd_pgrad_force = totals.pd_pgrad_force;
    }

    // ─── 4. LTNE heat exchange (MPI-routed) ──────────────────────────────────

    /// Sharpened LTNE heat stencil mode: keep the raw adjoint stencil.
    const HEAT_MODE_RAW: f64 = 0.0;
    /// Sharpened LTNE heat stencil mode: keep solid-dominated cells,
    /// renormalised by the global solid weight `W_s,p`.
    const HEAT_MODE_SOLID: f64 = 1.0;
    /// Sharpened LTNE heat stencil mode (surface-only exchange): keep interface
    /// solid cells, renormalised by the global interface weight `W_i,p`.
    const HEAT_MODE_IFACE: f64 = 2.0;
    /// Sharpened LTNE heat stencil mode (surface-only exchange): deep-interior
    /// solid point, no direct gas ↔ solid heat exchange.
    const HEAT_MODE_SKIP: f64 = 3.0;
    /// Stride of the per-point sharpening reduction `[W_s, W_i, own_iface]`.
    const HEAT_SHARPEN_GATHER_STRIDE: usize = 3;
    /// Stride of the per-point sharpening closure `[mode, scale]`.
    const HEAT_SHARPEN_CLOSURE_STRIDE: usize = 2;

    /// Sharpened LTNE heat stencil weight, operation for operation the serial
    /// `compute_interphase_heat_exchange_global_with_config` renormalisation:
    /// raw `w` ([`HEAT_MODE_RAW`]); `w * (1 / W_s,p)` on solid-dominated cells
    /// and `0` elsewhere ([`HEAT_MODE_SOLID`]); `w * (1 / W_i,p)` on interface
    /// solid cells and `0` elsewhere ([`HEAT_MODE_IFACE`]).
    #[inline]
    fn sharpened_heat_weight(
        w: f64,
        mode: f64,
        scale: f64,
        eps_c: f64,
        phi_threshold: f64,
        iface_c: bool,
    ) -> f64 {
        if mode == HEAT_MODE_RAW {
            w
        } else if mode == HEAT_MODE_SOLID {
            if 1.0 - eps_c >= phi_threshold {
                w * scale
            } else {
                0.0
            }
        } else if mode == HEAT_MODE_IFACE && iface_c {
            w * scale
        } else {
            0.0
        }
    }

    /// Configuration error: surface-only interphase heat exchange
    /// (`InterfaceSharpeningConfig { surface_only_heat_exchange: true,
    /// phi_threshold > 0, .. }`) on an MPI-routed CFD App whose mesh has no
    /// ghost layer.
    ///
    /// The surface-only interface mask of
    /// [`compute_interphase_heat_exchange_mpi_with_config`] classifies each
    /// owned solid cell by its six face neighbours. On a rank cut the neighbour
    /// `i - 1` (or `i + 1`, `j ± 1`, `k ± 1`) of the first (last) owned cell
    /// belongs to the next rank and is read from this rank's ghost band, so
    /// at least one ghost layer is required. The rank decomposition is chosen
    /// in `PreSetup`, after the App is built, so the check is made for every
    /// rank count: the same App must stay valid when run on more ranks.
    ///
    /// Returned by [`check_surface_only_heat_ghost_layers`]; the multirate
    /// builder `couple_peri_cfd_multirate` panics with this message.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SurfaceOnlyGhostLayerError {
        /// Ghost layers the CFD mesh was configured with (`0`).
        pub n_ghost: usize,
    }

    impl std::fmt::Display for SurfaceOnlyGhostLayerError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "surface-only MPI heat exchange needs at least 1 ghost layer to read face \
                 neighbours across rank cuts, but the CFD mesh has n_ghost = {} \
                 (set UniformMeshConfig::ng >= 1, or disable \
                 InterfaceSharpeningConfig::surface_only_heat_exchange)",
                self.n_ghost
            )
        }
    }

    impl std::error::Error for SurfaceOnlyGhostLayerError {}

    /// Build-time guard for [`compute_interphase_heat_exchange_mpi_with_config`]
    /// with surface-only exchange: check that the CFD App's mesh has at least
    /// one ghost layer.
    ///
    /// Reads the `InterfaceSharpeningConfig` resource (absent = sharpening off,
    /// as in the systems) and the ghost count from `UniformMeshConfig::ng`
    /// (registered by `UniformMeshPlugin`), falling back to the `UniformMesh`
    /// resource. Call it after the mesh plugin and the sharpening resource are
    /// registered; `couple_peri_cfd_multirate` does so for the all-stages MPI
    /// heat exchange it wires.
    ///
    /// # Errors
    ///
    /// Returns [`SurfaceOnlyGhostLayerError`] when surface-only exchange is
    /// active (`surface_only_heat_exchange && phi_threshold > 0`) and the mesh
    /// has `ng == 0`. Returns `Ok(())` when surface-only exchange is off, when
    /// `ng >= 1`, or when no mesh resource is registered yet.
    pub fn check_surface_only_heat_ghost_layers(
        cfd: &grass_app::prelude::App,
    ) -> Result<(), SurfaceOnlyGhostLayerError> {
        let surface_only = cfd
            .get_resource_ref::<InterfaceSharpeningConfig>()
            .is_some_and(|s| s.surface_only_heat_exchange && s.phi_threshold > 0.0);
        if !surface_only {
            return Ok(());
        }
        let n_ghost = if let Some(c) = cfd.get_resource_ref::<field_core::UniformMeshConfig>() {
            c.ng
        } else if let Some(m) = cfd.get_resource_ref::<UniformMesh>() {
            m.n_ghost()
        } else {
            return Ok(());
        };
        if n_ghost >= 1 {
            Ok(())
        } else {
            Err(SurfaceOnlyGhostLayerError { n_ghost })
        }
    }

    /// Sparse neighborhood-routed conservative LTNE gas ↔ solid interphase heat
    /// exchange on a decomposed [`UniformMesh`].
    ///
    /// Returns partial stencil gas states `(ρ_g, u_g, T_g, ε_g)` only to owning
    /// PD ranks, evaluates the nonlinear Nusselt correlation once per owned
    /// point, routes `(h_solid * V_p, D_p)` forward to overlapping CFD ranks,
    /// reduces the sliver-guard excess/headroom and routes `μ_p` forward, and
    /// scatters `-hv_w * s_p g_{p,c} * w_{p,c} / V_c` (exactly
    /// `-Q̇_{gs,p} w_{p,c} / V_c` when no stencil cell is capped; see
    /// [`crate::heat`]) and `+hv_w * w_{p,c} / V_c` onto owned cells,
    /// conserving total `Q̇_{gs,p}` across all ranks.
    ///
    /// No interface sharpening; see
    /// [`compute_interphase_heat_exchange_mpi_with_config`].
    #[allow(clippy::too_many_arguments)]
    pub fn compute_interphase_heat_exchange_mpi(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        cfg: PorosityConfig,
        corr: &HeatTransferCorrelation,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_heat: &mut InterphaseHeatTransfer,
        out_cfd_source: &mut CfdEnergySourceField,
    ) {
        compute_interphase_heat_exchange_mpi_with_config(
            mesh,
            global,
            state,
            porosity,
            eos,
            cfg,
            corr,
            InterfaceSharpeningConfig::DISABLED,
            comm,
            bufs,
            out_heat,
            out_cfd_source,
        );
    }

    /// [`compute_interphase_heat_exchange_mpi`] with full
    /// [`InterfaceSharpeningConfig`] control, the MPI counterpart of the serial
    /// `compute_interphase_heat_exchange_global_with_config`.
    ///
    /// With `phi_threshold > 0.0`, a point whose stencil touches at least one
    /// solid-dominated cell (`1 - eps_c >= phi_threshold`) anywhere in the
    /// global mesh keeps only those cells, renormalised by the global solid
    /// stencil weight `W_s,p = Σ_{c solid} w_{p,c}`. With
    /// `surface_only_heat_exchange` as well, such a point exchanges heat only
    /// if its own host cell is an interface solid cell (solid-dominated with
    /// at least one gas-dominated face neighbour inside the global mesh), and
    /// then only through interface solid cells, renormalised by
    /// `W_i,p = Σ_{c iface} w_{p,c}`; otherwise it is a deep-interior point
    /// with `Q̇ = h = 0` and `T_gas = T_s`. Because stencils straddle rank
    /// cuts, `(W_s,p, W_i,p, own_iface)` are assembled by one extra sparse
    /// reverse reduction to the owning PD rank, which decides the stencil
    /// mode and scale and sends them back with one forward exchange.
    ///
    /// The interface mask reads the porosity of face neighbours across rank
    /// cuts from ghost cells, so with `surface_only_heat_exchange` the ghost
    /// `eps` must be halo-current (as it is in `PreFlux`, after
    /// `MeshScheduleSet::Halo`). Neighbours outside the global mesh are not
    /// consulted, on periodic axes too, exactly as in serial.
    ///
    /// With `phi_threshold == 0.0` the routine is the unsharpened one,
    /// operation for operation, with no extra communication. All scratch
    /// lives in `bufs`, so the call is allocation-free after warm-up.
    ///
    /// # Ghost layers
    ///
    /// Surface-only exchange on a decomposed mesh reads the face neighbour
    /// `i - 1` (and `j - 1`, `k - 1`, `+ 1`) of the first/last owned cell, which
    /// lies on the neighbouring rank and is only present as a ghost cell. With
    /// `mesh.n_ghost() == 0` that read leaves the local array (in a release
    /// build the index arithmetic wraps and silently reads a wrong cell), so a
    /// debug build asserts `n_ghost() >= 1` here. Use
    /// [`check_surface_only_heat_ghost_layers`] at app-build time for a
    /// documented error in every build profile; `couple_peri_cfd_multirate`
    /// calls it for you.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_interphase_heat_exchange_mpi_with_config(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        state: &CfdState,
        porosity: &PorosityField,
        eos: &dyn Eos,
        cfg: PorosityConfig,
        corr: &HeatTransferCorrelation,
        sharpening: InterfaceSharpeningConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out_heat: &mut InterphaseHeatTransfer,
        out_cfd_source: &mut CfdEnergySourceField,
    ) {
        debug_assert!(
            !(sharpening.surface_only_heat_exchange && sharpening.phi_threshold > 0.0)
                || mesh.n_ghost() >= 1
                || mesh.dims() == global.dims,
            "{}",
            SurfaceOnlyGhostLayerError {
                n_ghost: mesh.n_ghost()
            }
        );
        bufs.ensure_routing_matches(mesh, global, cfg, comm);

        assert_eq!(
            bufs.global_solid_temps.len(),
            bufs.local_count,
            "sync_thermal must be called before compute_interphase_heat_exchange_mpi"
        );

        let phi_threshold = sharpening.phi_threshold;
        let sharpen = phi_threshold > 0.0;
        let surface_only = sharpening.surface_only_heat_exchange && sharpen;

        let n_routed = bufs.global_points.len();
        let n_total = mesh.n_cells_total();
        out_cfd_source.s_e.resize(n_total, 0.0);
        out_cfd_source.s_e.fill(0.0);
        out_cfd_source.h_v.resize(n_total, 0.0);
        out_cfd_source.h_v.fill(0.0);

        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);
        let need_cp = corr.needs_state_properties();

        // Pass 0: sparse forward exchange of the owned solid temperatures
        // `T_{s,p}` to overlapping CFD ranks, so that Pass 1 can accumulate the
        // gas-to-solid difference `dT_g = Σ_c w_{p,c} (T_{g,c} - T_{s,p})` from
        // the same exact per-cell differences that Pass 5 deposits. Computing
        // `Q̇_p` from `fl(Σ_c w T_{g,c}) - T_{s,p}` instead leaves an absolute
        // rounding error ~eps·T per point that the cell-local deposition does
        // not share, which breaks the round-off heat-pair balance whenever
        // `|T_g - T_s| << T` (e.g. near thermal equilibrium).
        bufs.owned_closure_flat.resize(bufs.local_count, 0.0);
        bufs.owned_closure_flat[..bufs.local_count]
            .copy_from_slice(&bufs.global_solid_temps[..bufs.local_count]);
        bufs.forward_exchange_closure_internal(comm, 1);
        bufs.heat_routed_ts.clear();
        bufs.heat_routed_ts
            .extend_from_slice(&bufs.routed_closure_flat[..n_routed]);

        // Pass S (sharpening only): interface mask, global stencil weights
        // `(W_s,p, W_i,p, own_iface)`, owner-side mode decision, and forward
        // exchange of `[mode, scale]` to every routed copy.
        if sharpen {
            if surface_only {
                bufs.heat_iface_mask.resize(n_total, 0);
                bufs.heat_iface_mask.fill(0);
                let gdims = global.dims;
                for lk in 0..local_dims[2] {
                    for lj in 0..local_dims[1] {
                        for li in 0..local_dims[0] {
                            let (i, j, k) = (li + ng, lj + ng, lk + ng);
                            let c = mesh.idx_raw(i, j, k);
                            if 1.0 - porosity.eps[c] < phi_threshold {
                                continue;
                            }
                            let g = [offset[0] + li, offset[1] + lj, offset[2] + lk];
                            let gas = |n: usize| 1.0 - porosity.eps[n] < phi_threshold;
                            let adj_gas = (g[0] > 0 && gas(mesh.idx_raw(i - 1, j, k)))
                                || (g[0] + 1 < gdims[0] && gas(mesh.idx_raw(i + 1, j, k)))
                                || (g[1] > 0 && gas(mesh.idx_raw(i, j - 1, k)))
                                || (g[1] + 1 < gdims[1] && gas(mesh.idx_raw(i, j + 1, k)))
                                || (g[2] > 0 && gas(mesh.idx_raw(i, j, k - 1)))
                                || (g[2] + 1 < gdims[2] && gas(mesh.idx_raw(i, j, k + 1)));
                            bufs.heat_iface_mask[c] = u8::from(adj_gas);
                        }
                    }
                }
            }

            bufs.partial_soa
                .resize(n_routed * HEAT_SHARPEN_GATHER_STRIDE, 0.0);
            bufs.partial_soa.fill(0.0);
            for (idx, p) in bufs.global_points.iter().enumerate() {
                let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
                let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
                let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);
                let mut ws = 0.0f64;
                let mut wi = 0.0f64;
                for &(gi, wx) in sx.as_slice() {
                    if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                        continue;
                    }
                    let li = gi - offset[0];
                    for &(gj, wy) in sy.as_slice() {
                        if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                            continue;
                        }
                        let lj = gj - offset[1];
                        let wxy = wx * wy;
                        for &(gk, wz) in sz.as_slice() {
                            if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                                continue;
                            }
                            let lk = gk - offset[2];
                            let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            if 1.0 - porosity.eps[c] >= phi_threshold {
                                let w = wxy * wz;
                                ws += w;
                                if surface_only && bufs.heat_iface_mask[c] != 0 {
                                    wi += w;
                                }
                            }
                        }
                    }
                }
                // Host cell of the point (serial `own_is_iface`): lies on
                // exactly one rank.
                let mut own_iface = 0.0f64;
                if surface_only {
                    let mut own_in_local = true;
                    let mut li_own = [0usize; 3];
                    for a in 0..3 {
                        let h = (global.bounds_hi[a] - global.bounds_lo[a]) / global.dims[a] as f64;
                        let g = ((p.pos[a] - global.bounds_lo[a]) / h).floor() as isize;
                        let g_idx = if cfg.wrap.periodic[a] {
                            g.rem_euclid(global.dims[a] as isize) as usize
                        } else {
                            g.clamp(0, (global.dims[a] - 1) as isize) as usize
                        };
                        if g_idx < offset[a] || g_idx >= offset[a] + local_dims[a] {
                            own_in_local = false;
                            break;
                        }
                        li_own[a] = g_idx - offset[a];
                    }
                    if own_in_local
                        && bufs.heat_iface_mask
                            [mesh.idx_raw(li_own[0] + ng, li_own[1] + ng, li_own[2] + ng)]
                            != 0
                    {
                        own_iface = 1.0;
                    }
                }
                let b = idx * HEAT_SHARPEN_GATHER_STRIDE;
                bufs.partial_soa[b] = ws;
                bufs.partial_soa[b + 1] = wi;
                bufs.partial_soa[b + 2] = own_iface;
            }
            bufs.reverse_reduce_f64_internal(comm, HEAT_SHARPEN_GATHER_STRIDE);

            bufs.owned_closure_flat
                .resize(bufs.local_count * HEAT_SHARPEN_CLOSURE_STRIDE, 0.0);
            bufs.heat_owned_mode.resize(bufs.local_count, HEAT_MODE_RAW);
            for k in 0..bufs.local_count {
                let b = k * HEAT_SHARPEN_GATHER_STRIDE;
                let ws = bufs.owned_reduced_soa[b];
                let wi = bufs.owned_reduced_soa[b + 1];
                let own_iface = bufs.owned_reduced_soa[b + 2] > 0.5;
                let (mode, scale) = if surface_only && ws > 1.0e-14 {
                    if own_iface && wi > 1.0e-14 {
                        (HEAT_MODE_IFACE, 1.0 / wi)
                    } else {
                        (HEAT_MODE_SKIP, 0.0)
                    }
                } else if ws > 1.0e-14 {
                    (HEAT_MODE_SOLID, 1.0 / ws)
                } else {
                    (HEAT_MODE_RAW, 0.0)
                };
                bufs.heat_owned_mode[k] = mode;
                let cb = k * HEAT_SHARPEN_CLOSURE_STRIDE;
                bufs.owned_closure_flat[cb] = mode;
                bufs.owned_closure_flat[cb + 1] = scale;
            }
            bufs.forward_exchange_closure_internal(comm, HEAT_SHARPEN_CLOSURE_STRIDE);
            bufs.heat_sharpen_mode_scale.clear();
            bufs.heat_sharpen_mode_scale.extend_from_slice(
                &bufs.routed_closure_flat[..n_routed * HEAT_SHARPEN_CLOSURE_STRIDE],
            );
        }

        // Pass 1: local weighted stencil gather of
        // (rho_g, vel_g[3], t_g, eps_g, cp_g, dT_g) over routed points only,
        // caching each touched cell's intrinsic gas temperature T_{g,c} in the
        // reused flat SoA scratch column `heat_cell_temp` for allocation-free
        // cell-local energy deposition in Pass 5.
        bufs.partial_soa.resize(n_routed * HEAT_GATHER_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);
        bufs.heat_cell_temp.resize(n_total, 0.0);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let (mode, scale) = if sharpen {
                let cb = idx * HEAT_SHARPEN_CLOSURE_STRIDE;
                (
                    bufs.heat_sharpen_mode_scale[cb],
                    bufs.heat_sharpen_mode_scale[cb + 1],
                )
            } else {
                (HEAT_MODE_RAW, 0.0)
            };
            if mode == HEAT_MODE_SKIP {
                continue;
            }
            let t_s_p = bufs.heat_routed_ts[idx];
            let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

            let mut acc = [0.0f64; HEAT_GATHER_STRIDE];
            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let eps = porosity.eps[c];
                        let w = if sharpen {
                            let w = sharpened_heat_weight(
                                w,
                                mode,
                                scale,
                                eps,
                                phi_threshold,
                                surface_only && bufs.heat_iface_mask[c] != 0,
                            );
                            if w == 0.0 {
                                continue;
                            }
                            w
                        } else {
                            w
                        };
                        let u_intr = state.u[c] * (1.0 / eps);
                        let prim = eos.cons_to_prim(&u_intr);
                        bufs.heat_cell_temp[c] = prim.t;
                        acc[0] += w * prim.rho;
                        acc[1] += w * prim.u;
                        acc[2] += w * prim.v;
                        acc[3] += w * prim.w;
                        acc[4] += w * prim.t;
                        acc[5] += w * eps;
                        if need_cp {
                            acc[6] += w * eos.cp_state(&u_intr);
                        }
                        acc[7] += w * (prim.t - t_s_p);
                    }
                }
            }
            let b = idx * HEAT_GATHER_STRIDE;
            bufs.partial_soa[b..b + HEAT_GATHER_STRIDE].copy_from_slice(&acc);
        }

        // Pass 2: sparse reverse reduction to owning PD ranks.
        bufs.reverse_reduce_f64_internal(comm, HEAT_GATHER_STRIDE);

        // Pass 3: evaluate nonlinear Nusselt correlation once per owned PD point.
        out_heat.point_indices.clear();
        out_heat
            .point_indices
            .extend_from_slice(&bufs.local_point_indices);
        out_heat.q_dot_solid.clear();
        out_heat.q_watts.clear();
        out_heat.h_solid.clear();
        out_heat.t_gas.clear();
        out_heat.q_dot_solid.reserve(bufs.local_count);
        out_heat.q_watts.reserve(bufs.local_count);
        out_heat.h_solid.reserve(bufs.local_count);
        out_heat.t_gas.reserve(bufs.local_count);

        bufs.owned_closure_flat
            .resize(bufs.local_count * HEAT_CLOSURE_STRIDE, 0.0);

        let mut q_sum = 0.0f64;
        let mut q_comp = 0.0f64;
        for k in 0..bufs.local_count {
            let cb = k * HEAT_CLOSURE_STRIDE;
            if sharpen && bufs.heat_owned_mode[k] == HEAT_MODE_SKIP {
                // Deep-interior solid point (surface-only exchange): conducts
                // purely through the solid, as in serial.
                out_heat.q_dot_solid.push(0.0);
                out_heat.q_watts.push(0.0);
                out_heat.h_solid.push(0.0);
                out_heat.t_gas.push(bufs.global_solid_temps[k]);
                bufs.owned_closure_flat[cb] = 0.0;
                bufs.owned_closure_flat[cb + 1] = 0.0;
                continue;
            }
            let p = bufs.local_points[k];
            let b = k * HEAT_GATHER_STRIDE;
            let s = &bufs.owned_reduced_soa[b..b + HEAT_GATHER_STRIDE];
            let rho_g = s[0];
            let vel_g = [s[1], s[2], s[3]];
            let t_g = s[4];
            let eps_g = s[5];
            let cp_g = s[6];
            let dt_g = s[7];

            let du = vel_g[0] - p.vel[0];
            let dv = vel_g[1] - p.vel[1];
            let dw = vel_g[2] - p.vel[2];
            let rel_speed = (du * du + dv * dv + dw * dw).sqrt();

            let h_solid = corr.h_per_solid_vol_state(rho_g, rel_speed, eps_g, t_g, cp_g);
            // `dt_g` == t_g - t_s mathematically (Σ_c w_{p,c} = 1), but carries
            // the same per-cell rounding as the Pass 5 deposition.
            let q_dot_solid = h_solid * dt_g;
            let q_w = q_dot_solid * p.volume;
            let hv_w = h_solid * p.volume;

            neumaier_add(&mut q_sum, &mut q_comp, q_w);
            out_heat.q_dot_solid.push(q_dot_solid);
            out_heat.q_watts.push(q_w);
            out_heat.h_solid.push(h_solid);
            out_heat.t_gas.push(t_g);
            bufs.owned_closure_flat[cb] = hv_w;
            bufs.owned_closure_flat[cb + 1] = dt_g;
        }

        // Pass 4: sparse forward exchange of `(hv_w, D_p)` to overlapping CFD
        // ranks (`T_{s,p}` was already routed in Pass 0).
        bufs.forward_exchange_closure_internal(comm, HEAT_CLOSURE_STRIDE);
        bufs.heat_routed_hv_d.clear();
        bufs.heat_routed_hv_d
            .extend_from_slice(&bufs.routed_closure_flat[..n_routed * HEAT_CLOSURE_STRIDE]);

        // Pass 4b: partial sliver-guard water-filling terms
        // `(Σ_c w (|D_p| - κ_{p,c})⁺, Σ_c w (κ_{p,c} - |D_p|)⁺)` over owned
        // stencil cells, reverse-reduced to the owner, which forms
        // `μ_p ∈ [0, 1]` and routes it forward again (Pass 4c).
        bufs.partial_soa
            .resize(n_routed * HEAT_CAP_GATHER_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);
        for idx in 0..n_routed {
            let (mode, scale) = if sharpen {
                let cb = idx * HEAT_SHARPEN_CLOSURE_STRIDE;
                (
                    bufs.heat_sharpen_mode_scale[cb],
                    bufs.heat_sharpen_mode_scale[cb + 1],
                )
            } else {
                (HEAT_MODE_RAW, 0.0)
            };
            if mode == HEAT_MODE_SKIP {
                continue;
            }
            let d = bufs.heat_routed_hv_d[idx * HEAT_CLOSURE_STRIDE + 1];
            // The sliver-guard cap only applies while the point cools the gas.
            if d <= 0.0 {
                continue;
            }
            let sign = 1.0;
            let abs_d = d.abs();
            let t_s = bufs.heat_routed_ts[idx];
            let p = bufs.global_points[idx];
            let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);
            let mut excess = 0.0f64;
            let mut headroom = 0.0f64;
            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let w = if sharpen {
                            sharpened_heat_weight(
                                w,
                                mode,
                                scale,
                                porosity.eps[c],
                                phi_threshold,
                                surface_only && bufs.heat_iface_mask[c] != 0,
                            )
                        } else {
                            w
                        };
                        if w == 0.0 {
                            continue;
                        }
                        let kappa = ltne_deposition_cap(sign, bufs.heat_cell_temp[c], t_s);
                        let (e, h) = ltne_deposition_fill_terms(w, abs_d, kappa);
                        excess += e;
                        headroom += h;
                    }
                }
            }
            let b = idx * HEAT_CAP_GATHER_STRIDE;
            bufs.partial_soa[b] = excess;
            bufs.partial_soa[b + 1] = headroom;
        }
        bufs.reverse_reduce_f64_internal(comm, HEAT_CAP_GATHER_STRIDE);

        // Pass 4c: owner forms μ_p and routes it forward.
        bufs.owned_closure_flat.resize(bufs.local_count, 0.0);
        for k in 0..bufs.local_count {
            let b = k * HEAT_CAP_GATHER_STRIDE;
            bufs.owned_closure_flat[k] =
                ltne_deposition_mu(bufs.owned_reduced_soa[b], bufs.owned_reduced_soa[b + 1]);
        }
        bufs.forward_exchange_closure_internal(comm, 1);
        bufs.heat_routed_mu.clear();
        bufs.heat_routed_mu
            .extend_from_slice(&bufs.routed_closure_flat[..n_routed]);

        // Pass 5: scatter the sliver-guarded adjoint deposition
        // `-hv_w * s_p g_{p,c} * w / V_c` and `+hv_w * w / V_c` onto owned CFD
        // cells.
        for idx in 0..n_routed {
            let (mode, scale) = if sharpen {
                let cb = idx * HEAT_SHARPEN_CLOSURE_STRIDE;
                (
                    bufs.heat_sharpen_mode_scale[cb],
                    bufs.heat_sharpen_mode_scale[cb + 1],
                )
            } else {
                (HEAT_MODE_RAW, 0.0)
            };
            if mode == HEAT_MODE_SKIP {
                continue;
            }
            let p = bufs.global_points[idx];
            let cb = idx * HEAT_CLOSURE_STRIDE;
            let hv_w = bufs.heat_routed_hv_d[cb];
            let d = bufs.heat_routed_hv_d[cb + 1];
            let sign = if d > 0.0 { 1.0 } else { -1.0 };
            let mu = bufs.heat_routed_mu[idx];
            let t_s = bufs.heat_routed_ts[idx];

            let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

            for &(gi, wx) in sx.as_slice() {
                if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                    continue;
                }
                let li = gi - offset[0];
                for &(gj, wy) in sy.as_slice() {
                    if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                        continue;
                    }
                    let lj = gj - offset[1];
                    let wxy = wx * wy;
                    for &(gk, wz) in sz.as_slice() {
                        if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                            continue;
                        }
                        let lk = gk - offset[2];
                        let w = wxy * wz;
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let w = if sharpen {
                            let w = sharpened_heat_weight(
                                w,
                                mode,
                                scale,
                                porosity.eps[c],
                                phi_threshold,
                                surface_only && bufs.heat_iface_mask[c] != 0,
                            );
                            if w == 0.0 {
                                continue;
                            }
                            w
                        } else {
                            w
                        };
                        let t_c = bufs.heat_cell_temp[c];
                        let inv_vc = 1.0 / mesh.cell_volume(c);
                        let kappa = ltne_deposition_cap(sign, t_c, t_s);
                        let q_cell_w = hv_w * ltne_deposition_share(d, kappa, mu);
                        out_cfd_source.s_e[c] -= q_cell_w * w * inv_vc;
                        out_cfd_source.h_v[c] += hv_w * w * inv_vc;
                    }
                }
            }
        }

        let local_q = q_sum + q_comp;
        out_heat.total_q_watts = if comm.size() > 1 {
            comm.all_reduce_sum_f64(local_q)
        } else {
            local_q
        };

        let mut se_sum = 0.0f64;
        let mut se_comp = 0.0f64;
        for k in 0..local_dims[2] {
            for j in 0..local_dims[1] {
                for i in 0..local_dims[0] {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    neumaier_add(
                        &mut se_sum,
                        &mut se_comp,
                        out_cfd_source.s_e[c] * mesh.cell_volume(c),
                    );
                }
            }
        }
        let local_se = se_sum + se_comp;
        out_cfd_source.total_s_e_watts = if comm.size() > 1 {
            comm.all_reduce_sum_f64(local_se)
        } else {
            local_se
        };
    }

    /// CFD sub-App `PreFlux` system (`feature = "mpi-routing"`): record
    /// exported [`PeriPointThermal`] temperatures into [`MpiCouplingBuffers`]
    /// on `RkStage::First` prior to [`compute_heat_exchange_mpi_system`].
    pub fn sync_mpi_thermal_system(
        solver: Res<SolverState>,
        point_th: Res<PeriPointThermal>,
        comm: Res<CommResource>,
        mut mpi_bufs: ResMut<MpiCouplingBuffers>,
    ) {
        if solver.rk_stage != RkStage::First {
            return;
        }
        mpi_bufs.sync_thermal(comm.0.as_ref(), &point_th);
    }

    /// CFD sub-App `PreFlux` system (`feature = "mpi-routing"`): evaluate
    /// MPI-routed conservative LTNE interphase heat exchange on `RkStage::First`.
    ///
    /// Applies no interface sharpening, exactly like its serial twin
    /// `compute_heat_exchange_system` (which calls the unsharpened
    /// `compute_interphase_heat_exchange`). The sharpened all-stages pair is
    /// `compute_heat_exchange_all_stages_system` /
    /// `compute_heat_exchange_all_stages_mpi_system`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_heat_exchange_mpi_system(
        mesh: Res<UniformMesh>,
        reg: Res<FieldRegistry>,
        eos: Res<EosResource>,
        solver: Res<SolverState>,
        por_cfg: Res<PorosityConfig>,
        heat_cfg: Res<HeatExchangeConfig>,
        comm: Res<CommResource>,
        mut mpi_bufs: ResMut<MpiCouplingBuffers>,
        mut out_heat: ResMut<InterphaseHeatTransfer>,
        mut out_cfd_source: ResMut<CfdEnergySourceField>,
    ) {
        if solver.rk_stage != RkStage::First {
            return;
        }
        let state = reg.expect::<CfdState>("CfdState not registered");
        let por = reg.expect::<PorosityField>("PorosityField not registered");
        let global = mpi_bufs
            .global_grid
            .clone()
            .unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(&mesh));
        compute_interphase_heat_exchange_mpi(
            &mesh,
            &global,
            &state,
            &por,
            &*eos.0,
            *por_cfg,
            &heat_cfg.correlation,
            comm.0.as_ref(),
            &mut mpi_bufs,
            &mut out_heat,
            &mut out_cfd_source,
        );
    }

    // ─── 5. Point mass & energy sources (MPI-routed) ─────────────────────────

    /// Conservatively deposit each rank's local per-point mass injection rates
    /// `mdot_pts` [kg/s] and specific injected total energies `e_inj_pts`
    /// [J/kg] onto an MPI-decomposed [`UniformMesh`] using bounding-box-filtered
    /// neighborhood halo routing.
    ///
    /// Returns globally reduced `(total_mdot_kg_s, total_e_watts)` summing
    /// `out.total_mdot_kg_s` and `out.total_e_watts` across all ranks.
    #[allow(clippy::too_many_arguments)]
    pub fn deposit_point_mass_energy_sources_mpi(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        local_points: &[PeriPoint],
        mdot_local: &[f64],
        e_inj_local: &[f64],
        cfg: PorosityConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out: &mut PointMassEnergySourceField,
    ) -> (f64, f64) {
        assert_eq!(
            local_points.len(),
            mdot_local.len(),
            "local_points and mdot_local must have equal length"
        );
        assert_eq!(
            local_points.len(),
            e_inj_local.len(),
            "local_points and e_inj_local must have equal length"
        );
        // Compute local energy rates `mdot * e_inj` in reusable scratch buffer.
        bufs.recv_scratch.resize(local_points.len(), 0.0);
        for (dst, (&m, &e)) in bufs
            .recv_scratch
            .iter_mut()
            .zip(mdot_local.iter().zip(e_inj_local.iter()))
        {
            *dst = m * e;
        }
        let edot_local = std::mem::take(&mut bufs.recv_scratch);
        let totals = deposit_point_mass_energy_rates_mpi(
            mesh,
            global,
            local_points,
            mdot_local,
            &edot_local,
            cfg,
            comm,
            bufs,
            out,
        );
        bufs.recv_scratch = edot_local;
        totals
    }

    /// Conservatively deposit each rank's local per-point mass injection rates
    /// `mdot_local` [kg/s] and energy injection rates `edot_local` \[W\] onto an
    /// MPI-decomposed [`UniformMesh`] using bounding-box-filtered neighborhood
    /// halo routing.
    ///
    /// Returns globally reduced `(total_mdot_kg_s, total_e_watts)` matching
    /// `Σ_p ṁ_p` and `Σ_p Ė_p` to machine round-off across any decomposition.
    #[allow(clippy::too_many_arguments)]
    pub fn deposit_point_mass_energy_rates_mpi(
        mesh: &UniformMesh,
        global: &GlobalUniformGrid,
        local_points: &[PeriPoint],
        mdot_local: &[f64],
        edot_local: &[f64],
        cfg: PorosityConfig,
        comm: &dyn CommBackend,
        bufs: &mut MpiCouplingBuffers,
        out: &mut PointMassEnergySourceField,
    ) -> (f64, f64) {
        bufs.configure_subdomain(mesh, global, cfg);
        bufs.sync_points(comm, local_points);
        bufs.sync_point_sources(comm, mdot_local, edot_local);
        deposit_point_mass_energy_rates_global(
            mesh,
            global,
            &bufs.global_points,
            &bufs.global_mdot,
            &bufs.global_edot,
            cfg,
            out,
        );
        if comm.size() > 1 {
            (
                comm.all_reduce_sum_f64(out.total_mdot_kg_s),
                comm.all_reduce_sum_f64(out.total_e_watts),
            )
        } else {
            (out.total_mdot_kg_s, out.total_e_watts)
        }
    }
}

#[cfg(feature = "mpi-routing")]
pub use mpi_routing::{
    assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt,
    assemble_darcy_forchheimer_exchange_mpi_sharpened_with_viscosity,
    assemble_darcy_forchheimer_exchange_mpi_with_dt, compute_heat_exchange_mpi_system,
    compute_interphase_heat_exchange_mpi, compute_interphase_heat_exchange_mpi_with_config,
    darcy_forchheimer_source_mpi_system,
    deposit_point_mass_energy_rates_mpi, deposit_point_mass_energy_sources_mpi,
    deposit_solid_fraction_mpi, interpolate_gas_to_points_mpi_into,
    check_surface_only_heat_ghost_layers, record_drag_sharpening_mpi_system,
    resync_points_if_stale, sync_mpi_thermal_system, sync_unsynced_points_mpi_system,
    MpiCouplingBuffers, SurfaceOnlyGhostLayerError,
};

#[cfg(all(test, feature = "mpi-routing"))]
mod mpi_routing_unit_tests {
    use field_core::{UniformMesh, UniformMeshConfig};
    use grass_mpi::SingleProcessComm;

    use crate::deposit::{
        BoundaryWrap, DepositionKernel, GlobalUniformGrid, PeriPoint, PorosityConfig,
    };

    use super::MpiCouplingBuffers;

    fn sample_points() -> Vec<PeriPoint> {
        vec![
            PeriPoint {
                id: 10,
                pos: [0.15, 0.25, 0.35],
                vel: [1.0, -0.5, 0.25],
                volume: 1e-4,
            },
            PeriPoint {
                id: 20,
                pos: [0.55, 0.45, 0.65],
                vel: [-0.2, 0.8, 0.1],
                volume: 2e-4,
            },
            PeriPoint {
                id: 30,
                pos: [0.85, 0.75, 0.15],
                vel: [0.3, 0.4, -0.9],
                volume: 1.5e-4,
            },
        ]
    }

    #[test]
    fn public_routing_metadata_and_exchanges_serial() {
        let _mpi = crate::mpi_util::mpi_test_guard();
        let comm = SingleProcessComm::new();
        let cfg_mesh = UniformMeshConfig {
            nx: 8,
            ny: 6,
            nz: 4,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        let mesh = UniformMesh::from_config(&cfg_mesh);
        let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
        let pcfg = PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };

        let mut bufs = MpiCouplingBuffers::default();
        assert!(!bufs.is_points_synced());
        assert!(!bufs.is_subdomain_configured());
        assert!(bufs.routed_porosity_config().is_none());
        assert_eq!(bufs.routed_point_count(), 0);
        assert_eq!(bufs.local_point_count(), 0);
        assert!(bufs.send_indices_for_rank(0).is_empty());
        assert_eq!(bufs.routed_range_for_rank(0), 0..0);
        assert!(bufs.routed_points_from_rank(0).is_empty());

        let pts = sample_points();
        bufs.configure_subdomain(&mesh, &global, pcfg);
        assert!(bufs.is_subdomain_configured());
        let cfg_got = bufs.routed_porosity_config().expect("routed config set");
        assert_eq!(cfg_got.kernel, pcfg.kernel);
        assert_eq!(cfg_got.wrap, pcfg.wrap);

        bufs.sync_points(&comm, &pts);
        assert!(bufs.is_points_synced());
        assert_eq!(bufs.local_point_count(), pts.len());
        assert_eq!(bufs.routed_point_count(), pts.len());
        assert_eq!(bufs.local_points().len(), pts.len());
        assert_eq!(bufs.routed_points().len(), pts.len());
        assert_eq!(bufs.send_counts(), &[pts.len()]);
        assert_eq!(bufs.send_displs(), &[0]);
        assert_eq!(bufs.send_point_indices(), &[0, 1, 2]);
        assert_eq!(bufs.send_indices_for_rank(0), &[0, 1, 2]);
        assert!(bufs.send_indices_for_rank(1).is_empty());
        assert_eq!(bufs.recv_counts(), &[pts.len()]);
        assert_eq!(bufs.recv_displs(), &[0]);
        assert_eq!(bufs.routed_range_for_rank(0), 0..pts.len());
        assert_eq!(bufs.routed_range_for_rank(1), 0..0);
        assert_eq!(bufs.routed_points_from_rank(0).len(), pts.len());
        assert!(bufs.routed_points_from_rank(1).is_empty());

        // Forward exchange (stride 3)
        let owned = [1.5, -2.0, 3.25, 4.0, 5.5, -6.75, 7.25, 8.0, 9.5];
        let mut routed = vec![-999.0; pts.len() * 3];
        bufs.forward_exchange_closure(&comm, 3, &owned, &mut routed);
        assert_eq!(routed, owned);

        // Reverse reduce (stride 2)
        let partials = [10.0, -1.0, 20.0, -2.0, 30.0, -3.0];
        let mut reduced = vec![999.0; pts.len() * 2];
        bufs.reverse_reduce_f64(&comm, 2, &partials, &mut reduced);
        assert_eq!(reduced, partials);

        // Zero-stride no-op
        bufs.forward_exchange_closure(&comm, 0, &[], &mut []);
        bufs.reverse_reduce_f64(&comm, 0, &[], &mut []);
    }

    #[test]
    fn public_routing_empty_points_serial() {
        let _mpi = crate::mpi_util::mpi_test_guard();
        let comm = SingleProcessComm::new();
        let mut bufs = MpiCouplingBuffers::default();
        bufs.sync_points(&comm, &[]);
        assert!(bufs.is_points_synced());
        assert_eq!(bufs.local_point_count(), 0);
        assert_eq!(bufs.routed_point_count(), 0);
        assert!(bufs.send_indices_for_rank(0).is_empty());
        assert_eq!(bufs.routed_range_for_rank(0), 0..0);

        bufs.forward_exchange_closure(&comm, 4, &[], &mut []);
        bufs.reverse_reduce_f64(&comm, 4, &[], &mut []);
    }

    #[test]
    #[should_panic(expected = "owned_values length")]
    fn forward_exchange_rejects_mismatched_owned_len() {
        let _mpi = crate::mpi_util::mpi_test_guard();
        let comm = SingleProcessComm::new();
        let mut bufs = MpiCouplingBuffers::default();
        let pts = sample_points();
        bufs.sync_points(&comm, &pts);
        let mut routed = vec![0.0; pts.len() * 2];
        bufs.forward_exchange_closure(&comm, 2, &[0.0; 3], &mut routed);
    }

    #[test]
    #[should_panic(expected = "routed_partials length")]
    fn reverse_reduce_rejects_mismatched_partials_len() {
        let _mpi = crate::mpi_util::mpi_test_guard();
        let comm = SingleProcessComm::new();
        let mut bufs = MpiCouplingBuffers::default();
        let pts = sample_points();
        bufs.sync_points(&comm, &pts);
        let mut reduced = vec![0.0; pts.len() * 2];
        bufs.reverse_reduce_f64(&comm, 2, &[0.0; 3], &mut reduced);
    }
}
