//! The species timestep limits stop or record on every rank when some ranks have a non-finite input.
//!
//! Run on several ranks with:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test species_timestep_fault_tests`

use std::any::TypeId;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, HomogeneousReactionNetwork, IdealGas};
use cfd_ibm::{AxisBox, BoxIbmPlugin, GhostCellIbmPlugin};
use cfd_riemann::Hllc;
use cfd_solver::{
    record_unusable_states, unusable_state, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin,
    SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, StructuredMesh,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_app::ScheduleSetupSet;
use peri_cfd::prelude::*;

const NX: usize = 4;

#[derive(Clone, Copy, Debug)]
enum Fault {
    Velocity,
    Diffusivity,
    ReactionRate,
    Porosity,
    SpeciesMass,
    Temperature,
    Pressure,
}

const FAULTS: [(Fault, &str); 7] = [
    (Fault::Velocity, "velocity"),
    (Fault::Diffusivity, "diffusivity"),
    (Fault::ReactionRate, "reaction rate"),
    (Fault::Porosity, "porosity"),
    (Fault::SpeciesMass, "species mass"),
    (Fault::Temperature, "temperature"),
    (Fault::Pressure, "pressure"),
];

/// Consumes species 0 at a rate that is NaN at the gas temperature `f64::MAX`.
struct RateOfTemperature;

impl HeterogeneousReactionLaw for RateOfTemperature {
    fn evaluate(&self, input: &ReactionInput<'_>, omega: &mut [f64]) -> ReactionRates {
        omega.fill(0.0);
        let rate = (input.t_gas * 10.0 - input.t_gas * 9.0) * 1e-6;
        omega[0] = -rate;
        omega[1] = rate;
        ReactionRates::default()
    }
}

/// Two species that diffuse but do not react.
fn inert_config() -> PorousSpeciesConfig {
    let species = |name| SpeciesProperties::new(name, 0.030, 2.0e-5, 300.0, 101_325.0);
    PorousSpeciesConfig::new(vec![species("A"), species("B")], vec![0.3, 0.7])
}

fn config(fault: Option<Fault>) -> PorousSpeciesConfig {
    let cfg = inert_config();
    if matches!(fault, Some(Fault::Diffusivity)) {
        return cfg;
    }
    cfg.with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_reaction(RateOfTemperature)
}

/// One rank's cells, slower on higher ranks; `fluid` is false for a rank inside the solid.
fn fields(rank: i32, fluid: bool) -> (UniformMesh, PorosityField, PorousSpeciesState) {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: NX,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [0.04, 0.01, 0.01],
        ..Default::default()
    });
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| 0.8);
    let mut state = PorousSpeciesState::new(2, mesh.n_cells_total());
    let u = if fluid { 8.0 / f64::from(rank + 1) } else { 0.0 };
    state.init_uniform(&por, 1.0, [u, 0.0, 0.0], 600.0, 101_325.0, &[0.3, 0.7]);
    if !fluid {
        por.eps.fill(0.0);
        por.phi.fill(1.0);
        state.rho_eps_y.fill(0.0);
    }
    (mesh, por, state)
}

fn poison(fault: Fault, c: usize, nc: usize, por: &mut PorosityField, state: &mut PorousSpeciesState) {
    match fault {
        Fault::Velocity => state.u_darcy[c][1] = f64::NAN,
        Fault::Diffusivity | Fault::ReactionRate => state.temp[c] = f64::MAX,
        Fault::Porosity => por.eps[c] = f64::NAN,
        Fault::SpeciesMass => state.rho_eps_y[nc + c] = f64::NAN,
        Fault::Temperature => state.temp[c] = f64::NAN,
        Fault::Pressure => state.pressure[c] = f64::NAN,
    }
}

/// The limit over all ranks, or the panic message.
fn limit(
    comm: &CommHandle,
    faulty: &[i32],
    fault: Option<Fault>,
    solid: Option<i32>,
) -> Result<f64, String> {
    let rank = comm.rank();
    let (mesh, mut por, mut state) = fields(rank, solid != Some(rank));
    if let (true, Some(fault)) = (faulty.contains(&rank), fault) {
        let ng = mesh.n_ghost();
        let c = mesh.idx_raw(ng + cell_of(rank), ng, ng);
        poison(fault, c, mesh.n_cells_total(), &mut por, &mut state);
    }
    let cfg = config(fault);
    catch_unwind(AssertUnwindSafe(|| {
        species_cfl_dt(
            &mesh,
            &state,
            &por,
            &cfg,
            #[cfg(feature = "mpi-routing")]
            Some(comm.backend()),
        )
    }))
    .map_err(|payload| payload.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// Faulty ranks differ in their cell, so that the message shows whose it reports.
fn cell_of(rank: i32) -> usize {
    (NX - 1) - rank as usize % NX
}

/// The limit of one rank's cells alone.
fn local_limit(rank: i32, solid: Option<i32>) -> f64 {
    let (mesh, por, state) = fields(rank, solid != Some(rank));
    species_cfl_dt(
        &mesh,
        &state,
        &por,
        &config(None),
        #[cfg(feature = "mpi-routing")]
        None,
    )
}

fn every_rank_stops_and_names_the_lowest(comm: &CommHandle) {
    let (rank, size) = (comm.rank(), comm.size());
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    let last = size - 1;
    let mut sets = vec![vec![0], vec![last], vec![0, last], vec![size / 2, last]];
    sets.dedup();
    for (fault, name) in FAULTS {
        for faulty in &sets {
            // A rank inside the solid takes part as well.
            for solid in [None, (size > 1 && faulty[0] != 0).then_some(0)] {
                let owner = faulty.iter().min().unwrap();
                let expected =
                    format!("{name} in species CFL on rank {owner}, cell [{}, 0, 0]", cell_of(*owner));
                let got = limit(comm, faulty, Some(fault), solid);
                let right = got.as_ref().is_err_and(|m| m.contains(&expected));
                assert!(
                    everywhere(right),
                    "{fault:?} on ranks {faulty:?}, solid {solid:?}: rank {rank} got {got:?}"
                );
            }
        }
    }
}

fn finite_ranks_take_the_smallest_limit(comm: &CommHandle) {
    let size = comm.size();
    for solid in [None, (size > 1).then_some(0), (size > 1).then_some(size - 1)] {
        let got = limit(comm, &[], None, solid).unwrap();
        let expected = (0..size).map(|r| local_limit(r, solid)).fold(f64::INFINITY, f64::min);
        assert_eq!(got.to_bits(), expected.to_bits(), "solid {solid:?}: {got:e}, {expected:e}");
    }
}

/// An app without a gas solver, to which `add` gives the gas and the species.
fn bare_app(add: impl FnOnce(&mut App)) -> App {
    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: 8,
            ny: 4,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [0.08, 0.04, 0.01],
            ..Default::default()
        }))
        .add_plugins(PorosityPlugin::prescribed(|_| 0.8));
    add(&mut app);
    app.add_setup_system(
        peri_cfd::euler_porous::init_porosity_system::<UniformMesh>,
        ScheduleSetupSet::Setup,
    );
    app
}

/// The reacting mixture, with a body added before or after it; `empty` cells start without gas.
fn reacting_app(body_first: Option<bool>, empty: fn([f64; 3]) -> bool) -> App {
    let net = Arc::new(HomogeneousReactionNetwork::air_5_species_park());
    let eos = Arc::new(net.eos().clone());
    let y = vec![0.77, 0.23, 0.0, 0.0, 0.0];
    let state = cons_from_primitive_mixture(&eos, 0.25, [120.0, 0.0, 0.0], 1500.0, &y) * 0.8;
    let species = porous_species_config_from_eos(&eos, y, 2.0e-5, 300.0, 101_325.0);
    let coupling = ReactingMultiSpeciesCoupling::with_network(net).with_cfl(0.35);
    let gas = move |x| if empty(x) { ConsVar::ZERO } else { state };
    let add_body = |app: &mut App| {
        let body = AxisBox::new([0.03, 0.01, -1.0], [0.05, 0.03, 1.0]);
        app.add_plugins(IdealGasPlugin)
            .add_plugins(GhostCellIbmPlugin)
            .add_plugins(BoxIbmPlugin::<UniformMesh>::new(body, state));
    };
    bare_app(|app| {
        app.add_plugins(CfdStatePlugin::new(gas));
        if body_first == Some(true) {
            add_body(app);
        }
        app.add_plugins(ReactingMultiSpeciesPlugin::<UniformMesh>::new(species, coupling));
        if body_first == Some(false) {
            add_body(app);
        }
    })
}

/// An app whose only limit is that of the species, or of the reacting mixture.
fn app(reacting: bool, limit: bool) -> App {
    if reacting {
        return reacting_app(None, |_| false);
    }
    let gas = IdealGas::air().prim_to_cons(&PrimVar::new(1.2, 10.0, 0.0, 0.0, 1e5, 290.0));
    bare_app(|app| {
        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(move |_| gas * 0.8))
            .add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(config(None)).with_cfl(limit));
        app.add_resource(SolverState::default());
    })
}

fn with<T: 'static>(app: &mut App, change: impl FnOnce(&mut T)) {
    let cell = app.get_mut_resource(TypeId::of::<T>()).unwrap();
    change(cell.borrow_mut().downcast_mut::<T>().unwrap());
}

fn recording_runs_record_and_carry_on(comm: &CommHandle) {
    let (rank, size) = (comm.rank(), comm.size());
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    for reacting in [false, true] {
        for overflow in [false, true] {
            for record in [false, true] {
                let mut app = app(reacting, true);
                app.prepare();
                if record {
                    record_unusable_states(&mut app);
                }
                if rank == size - 1 {
                    let c = {
                        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
                        mesh.idx_raw(mesh.n_ghost(), mesh.n_ghost(), mesh.n_ghost())
                    };
                    if !overflow {
                        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                        reg.expect_mut::<PorosityField>("por").eps[c] = f64::NAN;
                    } else if reacting {
                        with(&mut app, |t: &mut MixtureThermodynamicState| t.temperature[c] = f64::MAX);
                    } else {
                        with(&mut app, |s: &mut PorousSpeciesState| s.temp[c] = f64::MAX);
                    }
                }
                let case = format!("reacting {reacting}, overflow {overflow}, record {record}");
                let stopped = catch_unwind(AssertUnwindSafe(|| {
                    app.run();
                }))
                .is_err();
                assert!(everywhere(stopped != record), "{case}: rank {rank} stopped: {stopped}");
                if record {
                    let state = unusable_state(&app);
                    assert!(everywhere(state.is_some()), "{case}: rank {rank} recorded nothing");
                    let cell = state.unwrap().cell.is_some();
                    assert!(everywhere(cell == (rank == size - 1)), "{case}: cell on rank {rank}");
                    let dt = app.get_resource_ref::<SolverState>().unwrap().dt;
                    let same = comm.all_reduce_sum(dt) == f64::from(size) * dt;
                    assert!(everywhere(same && dt > 0.0 && dt < 1.0), "{case}: dt = {dt:e}");
                }
            }
        }
    }
}

/// Gas at 10 m/s in slip walls, with a solver; `empty` cells start without gas.
fn solver_app(
    limit: bool,
    body: Option<AxisBox>,
    body_first: bool,
    empty: impl Fn([f64; 3]) -> bool + Send + Sync + 'static,
    porosity: impl Fn([f64; 3]) -> f64 + Send + Sync + 'static,
) -> App {
    let gas = IdealGas::air().prim_to_cons(&PrimVar::new(1.2, 10.0, 0.0, 0.0, 1e5, 290.0));
    let mut walls = BoundaryRegistry::default();
    for side in [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        walls.set(side, SlipWall);
    }
    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: 16,
            ny: 12,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [0.16, 0.12, 0.01],
            ..Default::default()
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| if empty(x) { ConsVar::ZERO } else { gas }));
    // The gas solver sets the step, so the species limit comes after it.
    app.add_plugins(PorosityPlugin::prescribed(porosity))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(walls))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }));
    let species = PorousSpeciesPlugin::<UniformMesh>::new(inert_config()).with_cfl(limit);
    let add_body = |app: &mut App| {
        if let Some(body) = body {
            app.add_plugins(GhostCellIbmPlugin)
                .add_plugins(BoxIbmPlugin::<UniformMesh>::new(body, gas));
        }
    };
    if body_first {
        add_body(&mut app);
    }
    app.add_plugins(species);
    if !body_first {
        add_body(&mut app);
    }
    app
}

/// A recording run carries on without any usable cell, or with none on one rank.
fn recording_runs_carry_on_without_usable_gas(comm: &CommHandle) {
    let (rank, size) = (comm.rank(), comm.size());
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    // With and without the gas solver, whose own limit is infinite here.
    for solver in [false, true] {
        for limit in [false, true] {
            for faulty in [0..size, size - 1..size] {
                let mut app = if solver { solver_app(limit, None, false, |_| false, |_| 1.0) } else { app(false, limit) };
                app.prepare();
                record_unusable_states(&mut app);
                if faulty.contains(&rank) {
                    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                    let nan = ConsVar::new(f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
                    reg.expect_mut::<CfdState>("gas").u.fill(nan);
                }
                let case = format!("solver {solver}, limit {limit}, ranks {faulty:?}");
                let ran = catch_unwind(AssertUnwindSafe(|| {
                    for _ in 0..3 {
                        app.run();
                    }
                }));
                assert!(everywhere(ran.is_ok()), "{case}: rank {rank} stopped");
                let recorded = unusable_state(&app).is_some();
                assert!(everywhere(recorded), "{case}: rank {rank} recorded nothing");
            }
        }
    }
}

/// The message of a refused set-up.
fn refusal(app: &mut App) -> Option<String> {
    let refused = catch_unwind(AssertUnwindSafe(|| {
        app.prepare();
    }));
    refused.err().map(|payload| payload.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// A body whose cells start empty is refused, wherever its plugin is added.
fn empty_bodies_are_refused(comm: &CommHandle) {
    let size = comm.size();
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    let right = |message: Option<String>, plugin: &str| {
        message.is_some_and(|m| {
            m.starts_with(plugin) && m.contains("on rank ") && m.contains("inside immersed bodies")
        })
    };
    let inside = |x: [f64; 3]| x[0] > 0.05 && x[0] < 0.11 && x[1] > 0.04 && x[1] < 0.08;
    let body = AxisBox::new([0.05, 0.04, -1.0], [0.11, 0.08, 1.0]);
    for body_first in [false, true] {
        for limit in [false, true] {
            let message = refusal(&mut solver_app(limit, Some(body), body_first, inside, |_| 1.0));
            let case = format!("body first {body_first}, limit {limit}: {message:?}");
            assert!(everywhere(right(message, "PorousSpeciesPlugin")), "{case}");
        }
        for empty in [false, true] {
            let inside = |x: [f64; 3]| x[0] > 0.03 && x[0] < 0.05 && x[1] > 0.01 && x[1] < 0.03;
            let cells = if empty { inside } else { |_| false };
            let message = refusal(&mut reacting_app(Some(body_first), cells));
            let case = format!("reacting, body first {body_first}, empty {empty}: {message:?}");
            let fits = if empty { right(message, "ReactingMultiSpeciesPlugin") } else { message.is_none() };
            assert!(everywhere(fits), "{case}");
        }
    }
}

/// Every rank refuses one empty cell that only the last rank holds.
fn one_empty_cell_stops_every_rank(comm: &CommHandle) {
    let size = comm.size();
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    let place = format!("on rank {}, cell", size - 1);
    let porous = solver_app(true, None, false, |x| x[0] > 0.15 && x[1] > 0.11, |_| 1.0);
    let reacting = reacting_app(None, |x| x[0] > 0.07 && x[1] > 0.03);
    for (mut app, plugin) in [(porous, "Porous"), (reacting, "ReactingMulti")] {
        let message = refusal(&mut app).unwrap_or_default();
        let right = message.starts_with(&format!("{plugin}SpeciesPlugin")) && message.contains(&place);
        assert!(everywhere(right), "{plugin}, rank {}: {message:?}", comm.rank());
    }
}

/// Uniform mass fractions stay uniform past a body that starts with gas.
fn uniform_species_stay_uniform_past_a_body(comm: &CommHandle) {
    let body = AxisBox::new([0.05, 0.04, -1.0], [0.11, 0.08, 1.0]);
    for body_first in [false, true] {
        for limit in [false, true] {
            let mut app = solver_app(limit, Some(body), body_first, |_| false, |_| 1.0);
            app.prepare();
            for _ in 0..100 {
                app.run();
            }
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
            let ([ni, nj, _], ng, nc) = (mesh.dims(), mesh.n_ghost(), mesh.n_cells_total());
            let mut error = 0.0f64;
            let mut moved = 0.0f64;
            for c in (0..ni * nj).map(|n| mesh.idx_raw(n % ni + ng, n / ni + ng, ng)) {
                let (a, b) = (state.rho_eps_y[c], state.rho_eps_y[nc + c]);
                let off = (a / (a + b) - 0.3).abs();
                error = if off.is_finite() { error.max(off) } else { f64::INFINITY };
                moved = moved.max((state.rho[c] - 1.2).abs());
            }
            let worst = -comm.all_reduce_min(-error);
            assert!(worst < 1e-12, "body first {body_first}, limit {limit}: Y is off by {worst:e}");
            assert!(comm.all_reduce_sum(moved) > 1e-3, "the gas did not move");
        }
    }
}

/// Cells of porosity 0 deep in a body neither stop the run nor set its step, with gas or without.
fn bodies_may_hold_cells_without_pores(comm: &CommHandle) {
    let size = comm.size();
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);
    let deep = |x: [f64; 3]| x[0] > 0.06 && x[0] < 0.10 && x[1] > 0.05 && x[1] < 0.07;
    let body = AxisBox::new([0.05, 0.04, -1.0], [0.11, 0.08, 1.0]);
    let run = |limit: bool, filled: bool, solid: bool| {
        let porosity = move |x| if solid && deep(x) { 0.0 } else { 1.0 };
        let mut app = solver_app(limit, Some(body), false, move |x| !filled && deep(x), porosity);
        let ran = catch_unwind(AssertUnwindSafe(|| {
            app.prepare();
            for _ in 0..50 {
                app.run();
            }
        }));
        let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
        let sound = ran.is_ok() && state.rho_eps_y.iter().all(|m| m.is_finite()) && state.mass_gap < 0.01;
        let sound = sound && state.unmatched_gas.abs() < 0.01;
        let dt = app.get_resource_ref::<SolverState>().unwrap().dt;
        (sound, dt)
    };
    for limit in [false, true] {
        let (_, expected) = run(limit, true, false);
        for filled in [false, true] {
            let (sound, dt) = run(limit, filled, true);
            assert!(everywhere(sound), "limit {limit}, filled {filled}: unusable species");
            assert!(everywhere(dt == expected), "limit {limit}, filled {filled}: dt = {dt:e}");
        }
    }
}

#[test]
fn species_limits_agree_on_every_rank() {
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(comm.size(), launched, "the communicator does not hold every launched process");
    finite_ranks_take_the_smallest_limit(&comm);
    every_rank_stops_and_names_the_lowest(&comm);
    recording_runs_record_and_carry_on(&comm);
    recording_runs_carry_on_without_usable_gas(&comm);
    empty_bodies_are_refused(&comm);
    one_empty_cell_stops_every_rank(&comm);
    uniform_species_stay_uniform_past_a_body(&comm);
    bodies_may_hold_cells_without_pores(&comm);
    comm.barrier();
    comm.finalize();
}
