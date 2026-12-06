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
    /// PD integration timestep `dt` [s].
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
    /// Simulation time [s] at which `eps_curr` was recorded.
    pub last_time: f64,
    /// Effective timestep `Δt` [s] used for the current step's backward-difference rate.
    pub step_dt: f64,
    /// Optional fallback timestep [s] used when `SolverState` is not registered
    /// or its clock has not advanced (e.g., standalone unit tests).
    pub fallback_dt: Option<f64>,
    /// Whether an initial snapshot has been recorded.
    pub initialized: bool,
}

impl PorosityRateTracker {
    /// Construct a tracker with a fallback timestep `dt` [s] for setups without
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
            por.deps_dt.resize(n, 0.0);
            por.deps_dt.fill(0.0);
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
/// across MPI ranks into [`MpiCouplingBuffers`] once per coupling step and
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
            bufs.set_global_grid(global);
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
                bufs.set_global_grid(global);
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

/// Assemble a `grass_multi` parent [`App`] joining a PD (`peri`) sub-App and a
/// CFD (`cfd`) sub-App with the four-phase [`CouplePhase`] schedule:
/// `Export -> TickCfd -> Import -> TickPeri`.
///
/// Both sub-Apps are configured with the seam resources (`PeriPointSet`,
/// `InterpolatedGasField`, `DepositionStats`, `PorosityConfig`) and the CFD
/// deposition + interpolation systems before `parent.prepare()`.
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

    peri.prepare();
    cfd.prepare();

    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points, CouplePhase::Export);
    parent.add_update_system(tick_n_times::<CfdNs>(1), CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();
    parent
}

/// Assemble a `grass_multi` parent [`App`] for two-way Rung F2 momentum
/// coupling (`Export -> TickCfd (cfd_substeps) -> Import -> TickPeri`).
///
/// Wires [`darcy_forchheimer_source_system`] in `MeshScheduleSet::PostFlux` on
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
    cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    #[cfg(not(feature = "mpi-routing"))]
    cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    peri.prepare();
    cfd.prepare();

    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points, CouplePhase::Export);
    parent.add_update_system(tick_n_times::<CfdNs>(cfd_substeps), CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_interphase_forces, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();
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

    use cfd_eos::{Eos, EosResource};
    use cfd_solver::{RkStage, SolverState};
    use cfd_state::CfdState;
    use field_core::{FieldRegistry, FvMesh, StructuredMesh, UniformMesh};
    use grass_mpi::{CommBackend, CommResource};
    use grass_scheduler::{Res, ResMut};

    use crate::deposit::{
        axis_stencil, deposit_solid_fraction_global, DepositionStats, GlobalUniformGrid, PeriPoint,
        PorosityConfig, PorosityField,
    };
    use crate::drag::{
        point_implicit_darcy_forchheimer, DragConfig, DragExchangeTotals, DragIntegration,
        InterphaseForceField, PermeabilityLaw, PointForce, PointPermeability,
    };
    use crate::heat::{
        CfdEnergySourceField, HeatExchangeConfig, HeatTransferCorrelation, InterphaseHeatTransfer,
        PeriPointThermal,
    };
    use crate::interp::{cell_pressure_gradient, GasStateAtPoint};
    use crate::point_source::{deposit_point_mass_energy_rates_global, PointMassEnergySourceField};

    /// Stride (number of `f64`s) for flat SoA packing of [`PeriPoint`]:
    /// `[id, pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, volume]`.
    const POINT_STRIDE: usize = 8;

    /// Stride (number of `f64`s) for flat SoA packing of [`PermeabilityLaw`]:
    /// `[tag, p0, p1, p2]`.
    const LAW_STRIDE: usize = 4;

    /// Stride (number of `f64`s) for flat SoA reduction of [`GasStateAtPoint`]:
    /// `[rho, u, v, w, p, temp, eps, gp_x, gp_y, gp_z]`.
    const GAS_STATE_STRIDE: usize = 10;

    /// Stride (number of `f64`s) for flat SoA reduction of drag gather state:
    /// `[rho, u, v, w, eps, gp_x, gp_y, gp_z, m_g_pred, u_pred_x, u_pred_y, u_pred_z]`.
    const DRAG_GATHER_STRIDE: usize = 12;

    /// Stride (number of `f64`s) for flat SoA reduction of LTNE heat gather state:
    /// `[rho_g, u_g, v_g, w_g, t_g, eps_g]`.
    const HEAT_GATHER_STRIDE: usize = 6;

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

    #[inline]
    fn pack_law(law: PermeabilityLaw) -> [f64; LAW_STRIDE] {
        match law {
            PermeabilityLaw::Zero => [0.0, 0.0, 0.0, 0.0],
            PermeabilityLaw::Constant {
                permeability,
                forchheimer,
            } => [1.0, permeability, forchheimer, 0.0],
            PermeabilityLaw::KozenyCarman {
                k_ref,
                eps_ref,
                forchheimer_ref,
            } => [2.0, k_ref, eps_ref, forchheimer_ref],
            PermeabilityLaw::Ergun { diameter } => [3.0, diameter, 0.0, 0.0],
            PermeabilityLaw::MacDonald { diameter } => [4.0, diameter, 0.0, 0.0],
            PermeabilityLaw::DaviesFibrous {
                fiber_diameter,
                forchheimer_cf,
            } => [5.0, fiber_diameter, forchheimer_cf, 0.0],
        }
    }

    #[inline]
    fn unpack_law(s: &[f64]) -> PermeabilityLaw {
        match s[0] as u8 {
            1 => PermeabilityLaw::Constant {
                permeability: s[1],
                forchheimer: s[2],
            },
            2 => PermeabilityLaw::KozenyCarman {
                k_ref: s[1],
                eps_ref: s[2],
                forchheimer_ref: s[3],
            },
            3 => PermeabilityLaw::Ergun { diameter: s[1] },
            4 => PermeabilityLaw::MacDonald { diameter: s[1] },
            5 => PermeabilityLaw::DaviesFibrous {
                fiber_diameter: s[1],
                forchheimer_cf: s[2],
            },
            _ => PermeabilityLaw::Zero,
        }
    }

    /// Allocation-free exchange of per-rank item counts and prefix displacements.
    fn allgather_counts(
        comm: &dyn CommBackend,
        local_count: usize,
        counts: &mut Vec<usize>,
        displs: &mut Vec<usize>,
    ) -> usize {
        let size = comm.size().max(1) as usize;
        let rank = comm.rank().max(0) as usize;
        counts.resize(size, 0);
        displs.resize(size, 0);
        counts[rank] = local_count;
        if size > 1 {
            let send = [local_count as f64];
            let mut recv = [0.0f64];
            for step in 1..size {
                let dest = ((rank + step) % size) as i32;
                let src = ((rank + size - step) % size) as i32;
                comm.sendrecv_f64_into(dest, &send, src, &mut recv);
                counts[src as usize] = recv[0] as usize;
            }
        }
        let mut total = 0usize;
        for r in 0..size {
            displs[r] = total;
            total += counts[r];
        }
        total
    }

    /// Allocation-free variable-length all-gather of strided `f64` buffers.
    fn allgatherv_f64_into(
        comm: &dyn CommBackend,
        counts: &[usize],
        displs: &[usize],
        stride: usize,
        local_data: &[f64],
        global_out: &mut Vec<f64>,
    ) {
        let size = comm.size().max(1) as usize;
        let rank = comm.rank().max(0) as usize;
        let total_items: usize = counts.iter().sum();
        global_out.resize(total_items * stride, 0.0);

        let own_off = displs[rank] * stride;
        let own_len = counts[rank] * stride;
        debug_assert_eq!(local_data.len(), own_len);
        if own_len > 0 {
            global_out[own_off..own_off + own_len].copy_from_slice(local_data);
        }
        if size <= 1 {
            return;
        }
        for step in 1..size {
            let dest = ((rank + step) % size) as i32;
            let src = ((rank + size - step) % size) as i32;
            let recv_off = displs[src as usize] * stride;
            let recv_len = counts[src as usize] * stride;
            comm.sendrecv_f64_into(
                dest,
                local_data,
                src,
                &mut global_out[recv_off..recv_off + recv_len],
            );
        }
    }

    /// Allocation-free elementwise sum-reduction of a flat `f64` buffer across
    /// all MPI ranks.
    fn allreduce_sum_f64_slice_into(
        comm: &dyn CommBackend,
        local_vals: &[f64],
        out_vals: &mut Vec<f64>,
        recv_tmp: &mut Vec<f64>,
    ) {
        let len = local_vals.len();
        out_vals.resize(len, 0.0);
        out_vals.copy_from_slice(local_vals);
        let size = comm.size().max(1) as usize;
        if size <= 1 || len == 0 {
            return;
        }
        let rank = comm.rank().max(0) as usize;
        recv_tmp.resize(len, 0.0);
        for step in 1..size {
            let dest = ((rank + step) % size) as i32;
            let src = ((rank + size - step) % size) as i32;
            comm.sendrecv_f64_into(dest, local_vals, src, recv_tmp);
            for (acc, &v) in out_vals.iter_mut().zip(recv_tmp.iter()) {
                *acc += v;
            }
        }
    }

    /// Reusable Structure-of-Arrays (SoA) cross-rank exchange buffers for
    /// MPI-routed PD ↔ CFD coupling.
    ///
    /// Registered automatically on `CfdNs` by [`crate::seam::couple_peri_cfd`],
    /// [`crate::seam::couple_peri_cfd_momentum`],
    /// [`crate::heat::couple_peri_cfd_thermal`], and
    /// [`crate::drag::DarcyForchheimerPlugin`] when `feature = "mpi-routing"`
    /// is enabled.
    ///
    /// All staging, gather, and reduction arrays are contiguous `Vec<f64>`
    /// buffers reused across timesteps with zero per-step heap allocations once
    /// sized (and zero `f64` atomics or per-point hash maps for future GPU
    /// compatibility).
    #[derive(Clone, Debug, Default)]
    pub struct MpiCouplingBuffers {
        /// Cached global uniform-grid descriptor from `UniformMeshConfig`.
        pub global_grid: Option<GlobalUniformGrid>,
        /// Number of local PD points owned by each rank (`len == comm.size()`).
        pub counts: Vec<usize>,
        /// Prefix displacement of each rank's points inside `global_points`.
        pub displs: Vec<usize>,
        /// This rank's index in `0..num_ranks`.
        pub local_rank: usize,
        /// Total number of ranks observed at the last sync.
        pub num_ranks: usize,
        /// Starting index of this rank's local points inside `global_points`.
        pub local_offset: usize,
        /// Number of this rank's local points.
        pub local_count: usize,
        /// Global concatenated PD point list across all ranks.
        pub global_points: Vec<PeriPoint>,
        /// Whether `global_points` has been synced at least once.
        pub(crate) points_synced: bool,
        /// Global per-point permeability laws (empty when uniform law is used).
        pub global_laws: Vec<PermeabilityLaw>,
        /// Whether `global_laws` has been synced for the current step.
        pub(crate) laws_synced: bool,
        /// Global per-point solid temperatures [K] for LTNE heat exchange.
        pub global_solid_temps: Vec<f64>,
        /// Local `PeriNs` atom indices corresponding to this rank's thermal points.
        pub local_point_indices: Vec<usize>,
        /// Global per-point mass injection rates [kg/s].
        pub global_mdot: Vec<f64>,
        /// Global per-point energy injection rates [W].
        pub global_edot: Vec<f64>,

        // Flat SoA staging & reduction buffers (reused across steps).
        pts_local_flat: Vec<f64>,
        pts_global_flat: Vec<f64>,
        law_local_flat: Vec<f64>,
        law_global_flat: Vec<f64>,
        partial_soa: Vec<f64>,
        reduced_soa: Vec<f64>,
        recv_scratch: Vec<f64>,
        drag_rhs_scratch: Vec<[f64; 4]>,
        stage_forces_scratch: Vec<PointForce>,
    }

    impl MpiCouplingBuffers {
        /// Record the global uniform grid for subsequent MPI-routed stages.
        #[inline]
        pub fn set_global_grid(&mut self, global: GlobalUniformGrid) {
            self.global_grid = Some(global);
        }

        /// Slice of all globally synchronized PD points across ranks.
        #[inline]
        pub fn global_points(&self) -> &[PeriPoint] {
            &self.global_points
        }

        /// Index range within [`Self::global_points`] owned by this rank.
        #[inline]
        pub fn local_range(&self) -> Range<usize> {
            self.local_offset..(self.local_offset + self.local_count)
        }

        /// Synchronize each rank's local exported PD points into the global
        /// point list using allocation-free flat SoA staging buffers.
        pub fn sync_points(&mut self, comm: &dyn CommBackend, local_points: &[PeriPoint]) {
            let size = comm.size().max(1) as usize;
            let rank = comm.rank().max(0) as usize;
            self.num_ranks = size;
            self.local_rank = rank;
            self.local_count = local_points.len();

            if size <= 1 {
                self.counts.resize(1, 0);
                self.displs.resize(1, 0);
                self.counts[0] = local_points.len();
                self.displs[0] = 0;
                self.local_offset = 0;
                self.global_points.clear();
                self.global_points.extend_from_slice(local_points);
                self.points_synced = true;
                self.laws_synced = false;
                return;
            }

            let n_global = allgather_counts(comm, local_points.len(), &mut self.counts, &mut self.displs);
            self.local_offset = self.displs[rank];

            self.pts_local_flat.resize(local_points.len() * POINT_STRIDE, 0.0);
            for (k, p) in local_points.iter().enumerate() {
                let b = k * POINT_STRIDE;
                self.pts_local_flat[b] = p.id as f64;
                self.pts_local_flat[b + 1] = p.pos[0];
                self.pts_local_flat[b + 2] = p.pos[1];
                self.pts_local_flat[b + 3] = p.pos[2];
                self.pts_local_flat[b + 4] = p.vel[0];
                self.pts_local_flat[b + 5] = p.vel[1];
                self.pts_local_flat[b + 6] = p.vel[2];
                self.pts_local_flat[b + 7] = p.volume;
            }

            allgatherv_f64_into(
                comm,
                &self.counts,
                &self.displs,
                POINT_STRIDE,
                &self.pts_local_flat,
                &mut self.pts_global_flat,
            );

            self.global_points.clear();
            self.global_points.reserve(n_global);
            for k in 0..n_global {
                let b = k * POINT_STRIDE;
                self.global_points.push(PeriPoint {
                    id: self.pts_global_flat[b] as u64,
                    pos: [
                        self.pts_global_flat[b + 1],
                        self.pts_global_flat[b + 2],
                        self.pts_global_flat[b + 3],
                    ],
                    vel: [
                        self.pts_global_flat[b + 4],
                        self.pts_global_flat[b + 5],
                        self.pts_global_flat[b + 6],
                    ],
                    volume: self.pts_global_flat[b + 7],
                });
            }
            self.points_synced = true;
            self.laws_synced = false;
        }

        /// Synchronize per-point permeability laws across ranks when
        /// `perm.laws` is non-empty. Uniform laws (`perm.laws.is_empty()`)
        /// require zero communication.
        pub fn sync_permeability(&mut self, comm: &dyn CommBackend, perm: &PointPermeability) {
            let n_global = self.global_points.len();
            if perm.laws.is_empty() {
                self.global_laws.clear();
                self.laws_synced = true;
                return;
            }
            if comm.size() <= 1 || (perm.laws.len() == n_global && self.local_count != n_global) {
                self.global_laws.clear();
                self.global_laws.extend_from_slice(&perm.laws);
                self.laws_synced = true;
                return;
            }

            self.law_local_flat.resize(self.local_count * LAW_STRIDE, 0.0);
            for k in 0..self.local_count {
                let packed = pack_law(perm.law_for(k));
                let b = k * LAW_STRIDE;
                self.law_local_flat[b..b + LAW_STRIDE].copy_from_slice(&packed);
            }

            allgatherv_f64_into(
                comm,
                &self.counts,
                &self.displs,
                LAW_STRIDE,
                &self.law_local_flat,
                &mut self.law_global_flat,
            );

            self.global_laws.clear();
            self.global_laws.reserve(n_global);
            for k in 0..n_global {
                let b = k * LAW_STRIDE;
                self.global_laws
                    .push(unpack_law(&self.law_global_flat[b..b + LAW_STRIDE]));
            }
            self.laws_synced = true;
        }

        /// Synchronize per-point solid temperatures across ranks for LTNE heat
        /// exchange, retaining this rank's local `PeriNs` atom index map.
        pub fn sync_thermal(&mut self, comm: &dyn CommBackend, point_th: &PeriPointThermal) {
            self.local_point_indices.clear();
            self.local_point_indices
                .extend_from_slice(&point_th.point_indices);
            if comm.size() <= 1 {
                self.global_solid_temps.clear();
                self.global_solid_temps.extend_from_slice(&point_th.temps);
                return;
            }
            allgatherv_f64_into(
                comm,
                &self.counts,
                &self.displs,
                1,
                &point_th.temps,
                &mut self.global_solid_temps,
            );
        }

        /// Synchronize per-point mass (`mdot`) and energy (`edot`) injection
        /// rates across ranks.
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
            allgatherv_f64_into(
                comm,
                &self.counts,
                &self.displs,
                1,
                mdot_local,
                &mut self.global_mdot,
            );
            allgatherv_f64_into(
                comm,
                &self.counts,
                &self.displs,
                1,
                edot_local,
                &mut self.global_edot,
            );
        }

        #[inline]
        fn law_for_global(&self, idx: usize, default_law: PermeabilityLaw) -> PermeabilityLaw {
            self.global_laws.get(idx).copied().unwrap_or(default_law)
        }
    }

    // ─── 1. Solid-fraction deposition (MPI-routed) ───────────────────────────

    /// Conservatively deposit each rank's local PD points onto an
    /// MPI-decomposed [`UniformMesh`] using reusable SoA exchange buffers.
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
        bufs.set_global_grid(*global);
        bufs.sync_points(comm, local_points);
        let stats =
            deposit_solid_fraction_global(mesh, global, bufs.global_points(), porosity, cfg);
        let global_vol = comm.all_reduce_sum_f64(stats.deposited_volume_local);
        (stats, global_vol)
    }

    // ─── 2. Adjoint gas-state interpolation (MPI-routed) ─────────────────────

    /// Interpolate intrinsic gas state and pressure gradient from an
    /// MPI-decomposed [`UniformMesh`] back to this rank's owned PD points,
    /// reducing partial stencil contributions across ranks with zero per-step
    /// heap allocations.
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
        let n_global = bufs.global_points.len();
        bufs.partial_soa.resize(n_global * GAS_STATE_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);

        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let sx = axis_stencil(
                p.pos[0],
                global.bounds_lo[0],
                global.bounds_hi[0],
                global.dims[0],
                cfg.wrap.periodic[0],
                cfg.kernel,
            );
            let sy = axis_stencil(
                p.pos[1],
                global.bounds_lo[1],
                global.bounds_hi[1],
                global.dims[1],
                cfg.wrap.periodic[1],
                cfg.kernel,
            );
            let sz = axis_stencil(
                p.pos[2],
                global.bounds_lo[2],
                global.bounds_hi[2],
                global.dims[2],
                cfg.wrap.periodic[2],
                cfg.kernel,
            );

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

        allreduce_sum_f64_slice_into(
            comm,
            &bufs.partial_soa,
            &mut bufs.reduced_soa,
            &mut bufs.recv_scratch,
        );

        out.clear();
        out.reserve(bufs.local_count);
        for idx in bufs.local_range() {
            let b = idx * GAS_STATE_STRIDE;
            let s = &bufs.reduced_soa[b..b + GAS_STATE_STRIDE];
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

    /// Two-phase MPI-routed Darcy–Forchheimer drag + `-V_p ∇p` interphase
    /// momentum exchange on a decomposed [`UniformMesh`].
    ///
    /// 1. **Local gather:** each rank accumulates weighted partial gas states
    ///    (and predictor states for `DragIntegration::PointImplicit`) for all
    ///    global points into `bufs.partial_soa`.
    /// 2. **Cross-rank reduction:** elementwise sum-reduction produces the exact
    ///    global interpolated gas state at every point, including points whose
    ///    deposition stencil straddles an MPI rank boundary.
    /// 3. **Nonlinear closure & local scatter:** each rank evaluates the exact
    ///    global `F_drag,p` and `F_pgrad,p`, scatters `-w_{p,c} F_drag,p / V_c`
    ///    onto its owned cells in `state.rhs`, and records this rank's owned
    ///    forces (`bufs.local_range()`) into `out_forces`.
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
        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);
        let use_point_implicit =
            drag_cfg.integration == DragIntegration::PointImplicit && dt > 0.0;
        let n_global = bufs.global_points.len();

        // Pass 1: local weighted stencil gather into flat SoA buffer.
        bufs.partial_soa.resize(n_global * DRAG_GATHER_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let sx = axis_stencil(
                p.pos[0],
                global.bounds_lo[0],
                global.bounds_hi[0],
                global.dims[0],
                porosity_cfg.wrap.periodic[0],
                porosity_cfg.kernel,
            );
            let sy = axis_stencil(
                p.pos[1],
                global.bounds_lo[1],
                global.bounds_hi[1],
                global.dims[1],
                porosity_cfg.wrap.periodic[1],
                porosity_cfg.kernel,
            );
            let sz = axis_stencil(
                p.pos[2],
                global.bounds_lo[2],
                global.bounds_hi[2],
                global.dims[2],
                porosity_cfg.wrap.periodic[2],
                porosity_cfg.kernel,
            );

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

                        if use_point_implicit {
                            let m_pred_c = (state.u[c].rho + dt * state.rhs[c].rho).max(1e-30);
                            let inv_m = 1.0 / m_pred_c;
                            acc[8] += w * m_pred_c;
                            acc[9] += w * (state.u[c].rho_u + dt * state.rhs[c].rho_u) * inv_m;
                            acc[10] += w * (state.u[c].rho_v + dt * state.rhs[c].rho_v) * inv_m;
                            acc[11] += w * (state.u[c].rho_w + dt * state.rhs[c].rho_w) * inv_m;
                        }
                    }
                }
            }
            let b = idx * DRAG_GATHER_STRIDE;
            bufs.partial_soa[b..b + DRAG_GATHER_STRIDE].copy_from_slice(&acc);
        }

        // Pass 2: cross-rank sum-reduction so every rank sees the exact global
        // interpolated gas state at every point (including rank-straddling stencils).
        allreduce_sum_f64_slice_into(
            comm,
            &bufs.partial_soa,
            &mut bufs.reduced_soa,
            &mut bufs.recv_scratch,
        );

        // Pass 3: evaluate nonlinear Darcy–Forchheimer closure using exact
        // global state and scatter equal-and-opposite sink onto owned cells.
        if use_point_implicit {
            bufs.drag_rhs_scratch.resize(state.rhs.len(), [0.0; 4]);
            bufs.drag_rhs_scratch.fill([0.0; 4]);
        }

        let local_range = bufs.local_range();
        out_forces.clear();
        out_forces.reserve(bufs.local_count);

        let mut local_cfd_sink = [0.0f64; 3];
        let mut pd_drag_force = [0.0f64; 3];
        let mut pd_pgrad_force = [0.0f64; 3];

        for idx in 0..n_global {
            let p = bufs.global_points[idx];
            let b = idx * DRAG_GATHER_STRIDE;
            let s = &bufs.reduced_soa[b..b + DRAG_GATHER_STRIDE];
            let rho = s[0];
            let u_g = [s[1], s[2], s[3]];
            let eps = s[4];
            let grad_p = [s[5], s[6], s[7]];

            let law = bufs.law_for_global(idx, permeability.default_law);
            let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
            let v_bulk = p.volume / phi_p;
            let f_drag = if use_point_implicit {
                let m_g_pred = s[8];
                let u_rel_pred = [s[9] - p.vel[0], s[10] - p.vel[1], s[11] - p.vel[2]];
                let pi = point_implicit_darcy_forchheimer(
                    law,
                    eps,
                    rho,
                    drag_cfg.viscosity,
                    m_g_pred,
                    u_rel_pred,
                    dt,
                );
                [
                    v_bulk * pi.force_density[0],
                    v_bulk * pi.force_density[1],
                    v_bulk * pi.force_density[2],
                ]
            } else {
                let u_rel = [u_g[0] - p.vel[0], u_g[1] - p.vel[1], u_g[2] - p.vel[2]];
                let rel_speed =
                    (u_rel[0] * u_rel[0] + u_rel[1] * u_rel[1] + u_rel[2] * u_rel[2]).sqrt();
                let beta = law.beta_df(eps, rho, drag_cfg.viscosity, rel_speed);
                let coeff = v_bulk * beta;
                [coeff * u_rel[0], coeff * u_rel[1], coeff * u_rel[2]]
            };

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

            // Scatter equal-and-opposite drag sink onto owned cells.
            let sx = axis_stencil(
                p.pos[0],
                global.bounds_lo[0],
                global.bounds_hi[0],
                global.dims[0],
                porosity_cfg.wrap.periodic[0],
                porosity_cfg.kernel,
            );
            let sy = axis_stencil(
                p.pos[1],
                global.bounds_lo[1],
                global.bounds_hi[1],
                global.dims[1],
                porosity_cfg.wrap.periodic[1],
                porosity_cfg.kernel,
            );
            let sz = axis_stencil(
                p.pos[2],
                global.bounds_lo[2],
                global.bounds_hi[2],
                global.dims[2],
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
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        let inv_vc = 1.0 / mesh.cell_volume(c);
                        let w_inv_v = w * inv_vc;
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

            pd_drag_force[0] += f_drag[0];
            pd_drag_force[1] += f_drag[1];
            pd_drag_force[2] += f_drag[2];
            pd_pgrad_force[0] += f_pgrad[0];
            pd_pgrad_force[1] += f_pgrad[1];
            pd_pgrad_force[2] += f_pgrad[2];

            if local_range.contains(&idx) {
                out_forces.push(PointForce {
                    drag: f_drag,
                    pressure_grad: f_pgrad,
                });
            }
        }

        if use_point_implicit {
            for (rhs, d) in state.rhs.iter_mut().zip(bufs.drag_rhs_scratch.iter()) {
                rhs.rho_u -= d[0];
                rhs.rho_v -= d[1];
                rhs.rho_w -= d[2];
                rhs.rho_e -= d[3];
            }
        }

        let cfd_drag_sink = if comm.size() > 1 {
            [
                comm.all_reduce_sum_f64(local_cfd_sink[0]),
                comm.all_reduce_sum_f64(local_cfd_sink[1]),
                comm.all_reduce_sum_f64(local_cfd_sink[2]),
            ]
        } else {
            local_cfd_sink
        };

        DragExchangeTotals {
            cfd_drag_sink,
            pd_drag_force,
            pd_pgrad_force,
        }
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
            .unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(&mesh));

        if solver.rk_stage == RkStage::First || !mpi_bufs.laws_synced {
            mpi_bufs.sync_permeability(comm.0.as_ref(), &permeability);
        }

        // Temporarily swap out reusable `stage_forces_scratch` to satisfy borrow checker
        // without allocating.
        let mut stage_forces = std::mem::take(&mut mpi_bufs.stage_forces_scratch);
        let totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
            &mesh,
            &global,
            &mut state,
            &por,
            &*eos.0,
            &permeability,
            *porosity_cfg,
            *drag_cfg,
            solver.dt,
            comm.0.as_ref(),
            &mut mpi_bufs,
            &mut stage_forces,
        );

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

        forces.total_cfd_drag_sink = totals.cfd_drag_sink;
        forces.total_pd_drag_force = totals.pd_drag_force;
        forces.total_pd_pgrad_force = totals.pd_pgrad_force;
    }

    // ─── 4. LTNE heat exchange (MPI-routed) ──────────────────────────────────

    /// Two-phase MPI-routed conservative LTNE gas ↔ solid interphase heat
    /// exchange on a decomposed [`UniformMesh`].
    ///
    /// Reduces partial stencil gas states `(ρ_g, u_g, T_g, ε_g)` across ranks
    /// before evaluating the nonlinear Nusselt correlation, scatters
    /// `-Q̇_{gs,p} w_{p,c} / V_c` onto owned cells, and writes this rank's owned
    /// point slice into `out_heat`.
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
        let n_global = bufs.global_points.len();
        assert_eq!(
            bufs.global_solid_temps.len(),
            n_global,
            "sync_thermal must be called before compute_interphase_heat_exchange_mpi"
        );

        let n_total = mesh.n_cells_total();
        out_cfd_source.s_e.resize(n_total, 0.0);
        out_cfd_source.s_e.fill(0.0);

        let local_dims = mesh.dims();
        let ng = mesh.n_ghost();
        let offset = global.local_offset(mesh);

        // Pass 1: local weighted stencil gather of (rho_g, vel_g[3], t_g, eps_g).
        bufs.partial_soa.resize(n_global * HEAT_GATHER_STRIDE, 0.0);
        bufs.partial_soa.fill(0.0);

        for (idx, p) in bufs.global_points.iter().enumerate() {
            let sx = axis_stencil(
                p.pos[0],
                global.bounds_lo[0],
                global.bounds_hi[0],
                global.dims[0],
                cfg.wrap.periodic[0],
                cfg.kernel,
            );
            let sy = axis_stencil(
                p.pos[1],
                global.bounds_lo[1],
                global.bounds_hi[1],
                global.dims[1],
                cfg.wrap.periodic[1],
                cfg.kernel,
            );
            let sz = axis_stencil(
                p.pos[2],
                global.bounds_lo[2],
                global.bounds_hi[2],
                global.dims[2],
                cfg.wrap.periodic[2],
                cfg.kernel,
            );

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
                        let u_intr = state.u[c] * (1.0 / eps);
                        let prim = eos.cons_to_prim(&u_intr);
                        acc[0] += w * prim.rho;
                        acc[1] += w * prim.u;
                        acc[2] += w * prim.v;
                        acc[3] += w * prim.w;
                        acc[4] += w * prim.t;
                        acc[5] += w * eps;
                    }
                }
            }
            let b = idx * HEAT_GATHER_STRIDE;
            bufs.partial_soa[b..b + HEAT_GATHER_STRIDE].copy_from_slice(&acc);
        }

        // Pass 2: cross-rank sum-reduction.
        allreduce_sum_f64_slice_into(
            comm,
            &bufs.partial_soa,
            &mut bufs.reduced_soa,
            &mut bufs.recv_scratch,
        );

        // Pass 3: evaluate nonlinear Nusselt correlation and scatter onto owned cells.
        out_heat.point_indices.clear();
        out_heat
            .point_indices
            .extend_from_slice(&bufs.local_point_indices);
        out_heat.q_dot_solid.clear();
        out_heat.q_watts.clear();
        out_heat.q_dot_solid.reserve(bufs.local_count);
        out_heat.q_watts.reserve(bufs.local_count);

        let local_range = bufs.local_range();
        let mut q_sum = 0.0f64;
        let mut q_comp = 0.0f64;

        for idx in 0..n_global {
            let p = bufs.global_points[idx];
            let b = idx * HEAT_GATHER_STRIDE;
            let s = &bufs.reduced_soa[b..b + HEAT_GATHER_STRIDE];
            let rho_g = s[0];
            let vel_g = [s[1], s[2], s[3]];
            let t_g = s[4];
            let eps_g = s[5];

            let du = vel_g[0] - p.vel[0];
            let dv = vel_g[1] - p.vel[1];
            let dw = vel_g[2] - p.vel[2];
            let rel_speed = (du * du + dv * dv + dw * dw).sqrt();

            let h_solid = corr.h_per_solid_vol(rho_g, rel_speed, eps_g);
            let q_dot_solid = h_solid * (t_g - bufs.global_solid_temps[idx]);
            let q_w = q_dot_solid * p.volume;

            neumaier_add(&mut q_sum, &mut q_comp, q_w);
            if local_range.contains(&idx) {
                out_heat.q_dot_solid.push(q_dot_solid);
                out_heat.q_watts.push(q_w);
            }

            let sx = axis_stencil(
                p.pos[0],
                global.bounds_lo[0],
                global.bounds_hi[0],
                global.dims[0],
                cfg.wrap.periodic[0],
                cfg.kernel,
            );
            let sy = axis_stencil(
                p.pos[1],
                global.bounds_lo[1],
                global.bounds_hi[1],
                global.dims[1],
                cfg.wrap.periodic[1],
                cfg.kernel,
            );
            let sz = axis_stencil(
                p.pos[2],
                global.bounds_lo[2],
                global.bounds_hi[2],
                global.dims[2],
                cfg.wrap.periodic[2],
                cfg.kernel,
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
                        let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                        out_cfd_source.s_e[c] -= q_w * w / mesh.cell_volume(c);
                    }
                }
            }
        }

        out_heat.total_q_watts = q_sum + q_comp;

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

    /// CFD sub-App `PreFlux` system (`feature = "mpi-routing"`): synchronize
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
    /// [J/kg] onto an MPI-decomposed [`UniformMesh`] using reusable SoA
    /// exchange buffers.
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
    /// `mdot_local` [kg/s] and energy injection rates `edot_local` [W] onto an
    /// MPI-decomposed [`UniformMesh`] using reusable SoA exchange buffers.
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
        bufs.set_global_grid(*global);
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
    assemble_darcy_forchheimer_exchange_mpi_with_dt, compute_heat_exchange_mpi_system,
    compute_interphase_heat_exchange_mpi, darcy_forchheimer_source_mpi_system,
    deposit_point_mass_energy_rates_mpi, deposit_point_mass_energy_sources_mpi,
    deposit_solid_fraction_mpi, interpolate_gas_to_points_mpi_into, sync_mpi_thermal_system,
    MpiCouplingBuffers,
};
