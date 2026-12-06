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
use field_core::{FieldRegistry, MeshScheduleSet, UniformMesh, Vec3};
use grass_app::prelude::*;
use grass_multi::{
    namespace, tick_n_times, MultiAppExt, MultiRes, MultiResMut, SubApps,
};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::PeriAtom;
use soil_core::{Atom, AtomDataRegistry, ParticleStore, Real};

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
    deposit_solid_fraction, DepositionStats, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
};
use crate::drag::{
    darcy_forchheimer_source_system, DragConfig, InterphaseForceField, PointPermeability,
};
use crate::interp::{interpolate_gas_to_points_into, InterpolatedGasField};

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
pub fn deposit_points_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    points: Res<PeriPointSet>,
    cfg: Res<PorosityConfig>,
    solver: Option<Res<SolverState>>,
    mut tracker: Option<ResMut<PorosityRateTracker>>,
    mut stats: ResMut<DepositionStats>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    *stats = deposit_solid_fraction(&mesh, &points.points, &mut por, *cfg);
    if let Some(tracker) = tracker.as_deref_mut() {
        let (current_time, is_new_step) = match solver.as_deref() {
            Some(s) => (s.time, s.rk_stage == RkStage::First),
            None => (0.0, true),
        };
        tracker.record_and_update(&mut por, current_time, is_new_step);
    }
}

/// CFD sub-App system (`Output`): interpolate intrinsic gas state back to each
/// point in [`PeriPointSet`] and publish [`InterpolatedGasField`].
pub fn interpolate_gas_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    points: Res<PeriPointSet>,
    cfg: Res<PorosityConfig>,
    mut gas: ResMut<InterpolatedGasField>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    interpolate_gas_to_points_into(
        &mesh,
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
    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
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
