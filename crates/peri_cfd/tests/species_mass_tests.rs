//! The species of [`PorousSpeciesPlugin`] advance once per time step and keep the gas mass.
//!
//! Run on several ranks with:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test species_mass_tests`

mod common;

use std::any::TypeId;
use std::f64::consts::TAU;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, RkStage, SolverConfig, SolverPlugin,
    SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, StructuredMesh,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_app::ScheduleSetupSet;
use peri_cfd::prelude::*;

const NX: usize = 60;
const LENGTH: f64 = 0.12;
const P: f64 = 1e5;
const T: f64 = 300.0;

#[derive(Clone, Copy)]
struct Flow {
    rk3: bool,
    muscl: bool,
    fixed_dt: Option<f64>,
    /// Pressure difference along x, or walls.
    drop: Option<f64>,
    /// Rate constant of A to B.
    rate: f64,
    species: bool,
    limit: bool,
    /// Every rank holds the whole mesh.
    alone: bool,
}

const FLOW: Flow = Flow {
    rk3: true,
    muscl: false,
    fixed_dt: None,
    drop: None,
    rate: 0.0,
    species: true,
    limit: true,
    alone: false,
};

/// Adds the communicator of all ranks, or of this one only.
fn add_comm(app: &mut App, alone: bool) {
    #[cfg(feature = "mpi-routing")]
    if alone {
        struct Alone;
        impl Plugin for Alone {
            fn provides(&self) -> Vec<&str> {
                vec!["comm"]
            }
            fn build(&self, app: &mut App) {
                let comm = grass_mpi::SingleProcessComm::new();
                app.add_resource(grass_mpi::CommResource(Box::new(comm)));
            }
        }
        app.add_plugins(Alone);
        return;
    }
    let _ = alone;
    app.add_plugins(CommPlugin);
}

/// Gas at rest in a tube with porosity `eps`.
fn app(flow: Flow, eps: impl Fn(f64) -> f64 + Copy + Send + Sync + 'static) -> App {
    let gas = IdealGas::air().prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, P, T));
    let mut sides = BoundaryRegistry::default();
    for side in [BoundarySide::YLo, BoundarySide::YHi, BoundarySide::ZLo, BoundarySide::ZHi] {
        sides.set(side, SlipWall);
    }
    if let Some(drop) = flow.drop {
        sides.set(BoundarySide::XLo, PressureOutlet { p: P + drop });
        sides.set(BoundarySide::XHi, PressureOutlet { p: P });
    } else {
        sides.set(BoundarySide::XLo, SlipWall);
        sides.set(BoundarySide::XHi, SlipWall);
    }
    let mut app = App::new();
    add_comm(&mut app, flow.alone);
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: NX,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [LENGTH, 0.01, 0.01],
            ..Default::default()
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| gas * eps(x[0])))
        .add_plugins(PorosityPlugin::prescribed(move |x| eps(x[0])))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(sides))
        .add_plugins(if flow.rk3 { IntegratorPlugin::rk3() } else { IntegratorPlugin::euler() })
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: flow.fixed_dt,
            viscous: false,
        }))
        .add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());
    if flow.muscl {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    } else {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    }
    if flow.species {
        app.add_plugins(
            PorousSpeciesPlugin::<UniformMesh>::new(species(flow.rate)).with_cfl(flow.limit),
        );
    }
    app
}

fn species(rate: f64) -> PorousSpeciesConfig {
    let kind = |name| SpeciesProperties::constant_diffusivity(name, 0.030, 2e-5);
    PorousSpeciesConfig::new(vec![kind("A"), kind("B")], vec![0.3, 0.7])
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_solid_evolution(1500.0, false)
        .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Dirichlet(vec![0.3, 0.7]))
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient)
        .with_reaction(FirstOrderHeterogeneousReaction::constant_rate(0, 1, rate))
}

/// A block of lower porosity.
fn front(x: f64) -> f64 {
    if x > 0.04 && x < 0.08 {
        0.3
    } else {
        1.0
    }
}

fn solver(app: &App) -> std::cell::Ref<'_, SolverState> {
    app.get_resource_ref::<SolverState>().unwrap()
}

/// Runs the stages of one time step and returns the step they used.
fn step(app: &mut App) -> f64 {
    app.run();
    let dt = solver(app).dt;
    while solver(app).rk_stage != RkStage::First {
        app.run();
        assert_eq!(solver(app).dt.to_bits(), dt.to_bits(), "dt changed inside a time step");
    }
    dt
}

fn owned(app: &App) -> Vec<usize> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let ng = mesh.n_ghost();
    (0..mesh.dims()[0]).map(|i| mesh.idx_raw(i + ng, ng, ng)).collect()
}

/// Largest distance between species and gas mass, relative to the gas mass.
fn mass_error(app: &App) -> f64 {
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let gas = reg.expect::<CfdState>("gas");
    let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let error = |c: usize| {
        let sum = state.rho_eps_y_at(0, c) + state.rho_eps_y_at(1, c);
        (sum / gas.u[c].rho - 1.0).abs()
    };
    owned(app).into_iter().map(error).fold(0.0, |a, b| if b.is_nan() { b } else { a.max(b) })
}

fn mass_gap(app: &App) -> f64 {
    app.get_resource_ref::<PorousSpeciesState>().unwrap().mass_gap
}

/// Largest distance of the mass fraction of A from `y`.
fn fraction_error(app: &App, y: f64) -> f64 {
    let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let error = |c: usize| (state.y_at(0, c) - y).abs();
    owned(app).into_iter().map(error).fold(0.0, |a, b| if b.is_nan() { b } else { a.max(b) })
}

/// A decays as the exact solution says, with one and with three stages per time step.
fn species_advance_once_per_time_step() {
    let porosity = 0.8;
    for rk3 in [false, true] {
        for limit in [false, true] {
            let walls = Flow { rk3, limit, fixed_dt: Some(1e-5), rate: 100.0, ..FLOW };
            let mut app = app(walls, move |_| porosity);
            app.prepare();
            for _ in 0..100 {
                step(&mut app);
            }
            let time = solver(&app).time;
            assert!((time - 1e-3).abs() < 1e-12, "{time:e}");
            // The inflow side of a wall is at rest, so only the reaction acts there.
            let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
            let c = owned(&app)[owned(&app).len() - 1];
            let exact = 0.3 * (-100.0 / porosity * time).exp();
            let got = state.y_at(0, c);
            assert!((got / exact - 1.0).abs() < 1e-6, "rk3 {rk3}, limit {limit}: {got}, {exact}");
        }
    }
}

/// Adds a gas source to the cell in the middle, of which the species do not know.
fn release_gas(app: &App, source: f64) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let middle = 0.5 * LENGTH..0.5 * LENGTH + LENGTH / NX as f64;
    let hit = owned(app).into_iter().find(|&c| middle.contains(&mesh.cell_centroid(c)[0]));
    let cell = app.resource_cell(TypeId::of::<PointMassEnergySourceField>()).unwrap();
    let mut field = cell.borrow_mut();
    let field = field.downcast_mut::<PointMassEnergySourceField>().unwrap();
    field.reset(mesh.n_cells_total());
    if let Some(c) = hit {
        field.s_rho[c] = source;
        field.s_e[c] = source * 1004.5 * T;
    }
}

/// Releases B at `rate` in every cell, for the species only if `matched`.
fn release_everywhere(app: &App, rate: f64, matched: bool) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let n = mesh.n_cells_total();
    let source = app.resource_cell(TypeId::of::<PointMassEnergySourceField>()).unwrap();
    let mut source = source.borrow_mut();
    let source = source.downcast_mut::<PointMassEnergySourceField>().unwrap();
    source.reset(n);
    let state = app.resource_cell(TypeId::of::<PorousSpeciesState>()).unwrap();
    let mut state = state.borrow_mut();
    let state = state.downcast_mut::<PorousSpeciesState>().unwrap();
    for c in owned(app) {
        source.s_rho[c] = rate;
        source.s_e[c] = rate * 1004.5 * T;
        if matched {
            state.rho_eps_y[n + c] += rate * solver(app).dt;
        }
    }
}

/// The share of gas without species is the released share, and only a release has one.
fn gas_without_species_is_noticed(comm: &CommHandle) {
    let share = |app: &App| app.get_resource_ref::<PorousSpeciesState>().unwrap().unmatched_gas;
    for matched in [false, true] {
        let mut app = app(Flow { drop: Some(300.0), ..FLOW }, |_| 0.8);
        app.prepare();
        while solver(&app).time < 0.02 {
            release_everywhere(&app, 60.0, matched);
            step(&mut app);
        }
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let last = *owned(&app).last().unwrap();
        let at_end = comm.rank() + 1 == comm.size();
        let outflow = reg.expect::<CfdState>("gas").u[last].rho_u;
        let outflow = comm.all_reduce_sum(if at_end { outflow } else { 0.0 });
        let released = 60.0 * LENGTH / outflow;
        let expected = if matched { 0.0 } else { released };
        assert!((share(&app) - expected).abs() < 0.02, "{}, not {expected}", share(&app));
        let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
        let y = comm.all_reduce_sum(if at_end { state.y_at(0, last) } else { 0.0 });
        let right = 0.3 * (1.0 - released);
        assert_eq!((y - right).abs() < 0.02, matched, "outlet Y {y}, {right} is right");
    }
    for muscl in [false, true] {
        for (pressure, eps) in [(20_000.0, (|_| 0.8) as fn(f64) -> f64), (3_000.0, front)] {
            let mut app = app(Flow { drop: Some(pressure), muscl, ..FLOW }, eps);
            app.prepare();
            for _ in 0..600 {
                step(&mut app);
                assert!(share(&app).abs() < 5e-3, "{pressure} Pa: {}", share(&app));
            }
        }
    }
}

/// The step of a reacting flow is that of the gas alone, and species and gas mass stay equal.
fn check_step_and_mass(flow: Flow, source: f64, steps: usize) -> f64 {
    let mut runs = [Flow { species: false, ..flow }, flow].map(|flow| {
        let mut app = app(flow, if source > 0.0 { |_| 0.8 } else { front });
        app.prepare();
        if source > 0.0 {
            release_gas(&app, source);
        }
        app
    });
    let mut largest = 0.0f64;
    for n in 0..steps {
        let [alone, dt] = runs.each_mut().map(step);
        assert_eq!(dt.to_bits(), alone.to_bits(), "step {n}: the species set dt = {dt:e}, not {alone:e}");
        let error = mass_error(&runs[1]);
        assert!(error < 1e-12, "step {n}: species and gas mass are {error:e} apart");
        largest = largest.max(mass_gap(&runs[1]));
    }
    largest
}

fn draining_cells_keep_the_gas_mass() {
    let tube = Flow { drop: Some(0.0), rate: 1e3, ..FLOW };
    let gap = check_step_and_mass(tube, 400.0, 2000);
    assert!(gap > 1e-4, "the source opened a gap of only {gap:e}");
    for muscl in [false, true] {
        let flow = Flow { drop: Some(300.0), rate: 1e4, muscl, ..FLOW };
        let gap = check_step_and_mass(flow, 0.0, if muscl { 1000 } else { 2000 });
        assert!(gap < 1e-13, "muscl {muscl}: the front opened a gap of {gap:e}");
    }
}

/// Pores that close and open move gas, not its composition.
fn uniform_species_stay_uniform_with_moving_pores() {
    for rk3 in [false, true] {
        let mut app = app(Flow { rk3, ..FLOW }, |_| 0.8);
        let shape = |x: f64| 0.3 * (-((x - 0.06) / 0.012).powi(2)).exp();
        let turn = TAU / 2e-3;
        app.add_resource(PrescribedPorosityTransient {
            eps: Arc::new(move |x, t| 0.8 - shape(x[0]) * (1.0 - (turn * t).cos())),
            deps_dt: Arc::new(move |x, t| -shape(x[0]) * turn * (turn * t).sin()),
        });
        app.prepare();
        while solver(&app).time < 2.5e-3 {
            step(&mut app);
        }
        let (mass, fraction) = (mass_error(&app), fraction_error(&app, 0.3));
        assert!(mass < 1e-12, "rk3 {rk3}: species and gas mass are {mass:e} apart");
        assert!(fraction < 1e-12, "rk3 {rk3}: uniform fractions are off by {fraction:e}");
    }
}

fn solid(x: f64) -> bool {
    x > 0.04 && x < 0.08
}

/// Gas around cells of porosity 0 that hold the state `inside`, without a gas solver.
fn solid_app(inside: ConsVar) -> App {
    let gas = IdealGas::air().prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, P, T));
    let mut app = App::new();
    add_comm(&mut app, false);
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: NX,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [LENGTH, 0.01, 0.01],
            ..Default::default()
        }))
        .add_plugins(PorosityPlugin::prescribed(move |x| if solid(x[0]) { 0.0 } else { 1.0 }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| if solid(x[0]) { inside } else { gas }))
        .add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(species(0.0)));
    app.add_resource(SolverState::default());
    app.add_setup_system(
        peri_cfd::euler_porous::init_porosity_system::<UniformMesh>,
        ScheduleSetupSet::Setup,
    );
    app
}

/// A state without pores that is not exactly zero is not taken for an empty cell.
fn faulty_gas_without_pores_is_noticed() {
    let nan = f64::NAN;
    let faults = [
        ConsVar::new(nan, 0.0, 0.0, 0.0, 0.0),
        ConsVar::new(0.0, nan, 0.0, 0.0, 0.0),
        ConsVar::new(0.0, 0.0, 0.0, 0.0, nan),
        ConsVar::new(0.0, 0.0, 0.0, 0.0, 1.0),
    ];
    for fault in faults {
        let mut app = solid_app(fault);
        app.prepare();
        let stopped = catch_unwind(AssertUnwindSafe(|| {
            app.run();
        }));
        let message = stopped.err().and_then(|p| p.downcast_ref::<String>().cloned());
        let named = message.as_ref().is_some_and(|m| m.contains("non-finite velocity"));
        assert!(named, "{fault:?}: {message:?}");
    }
}

/// Cells of porosity 0 hold no species and leave their neighbours alone.
fn cells_without_pores_stay_empty() {
    let mut app = solid_app(ConsVar::ZERO);
    app.prepare();
    for _ in 0..50 {
        app.run();
    }
    assert!(solver(&app).dt > 1e-3, "cells of porosity 0 set dt = {:e}", solver(&app).dt);
    assert!(mass_gap(&app) < 1e-12, "gap {:e}", mass_gap(&app));
    assert!(fraction_error(&app, 0.3) < 1e-12, "{:e}", fraction_error(&app, 0.3));
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    for c in owned(&app) {
        let mass = state.rho_eps_y_at(0, c) + state.rho_eps_y_at(1, c);
        let expected = if solid(mesh.cell_centroid(c)[0]) { 0.0 } else { 1.2 };
        assert!((mass - expected).abs() < 1e-12, "cell {c}: {mass}, not {expected}");
    }
}

/// All ranks together get the result of one rank with the whole mesh.
fn results_do_not_depend_on_the_ranks(comm: &CommHandle) {
    for muscl in [false, true] {
        let flow = Flow { drop: Some(300.0), rate: 1e3, muscl, ..FLOW };
        let mut runs = [flow, Flow { alone: true, ..flow }].map(|flow| {
            let mut app = app(flow, front);
            app.prepare();
            app
        });
        for _ in 0..500 {
            let [shared, alone] = runs.each_mut().map(step);
            assert!((shared / alone - 1.0).abs() < 1e-13, "dt {shared:e}, {alone:e}");
            let (shared, alone) = (mass_gap(&runs[0]), mass_gap(&runs[1]));
            assert!((shared - alone).abs() < 1e-12, "gap {shared:e}, {alone:e}");
        }
        let [shared, alone] = [&runs[0], &runs[1]];
        let first = shared.get_resource_ref::<UniformMesh>().unwrap().cell_centroid(owned(shared)[0])[0];
        let offset = (first / LENGTH * NX as f64) as usize;
        let [a, b] = [shared, alone].map(|app| app.get_resource_ref::<PorousSpeciesState>().unwrap());
        let whole = owned(alone);
        let mut error = 0.0f64;
        for (i, c) in owned(shared).into_iter().enumerate() {
            for s in 0..2 {
                error = error.max((a.y_at(s, c) - b.y_at(s, whole[offset + i])).abs());
                error = error.max((a.rho_eps_y_at(s, c) - b.rho_eps_y_at(s, whole[offset + i])).abs());
            }
        }
        assert!(comm.all_reduce_max(error) < 1e-12, "muscl {muscl}: ranks differ by {error:e}");
    }
}

#[test]
fn species_follow_the_gas_mass() {
    let _mpi = mpi_test_guard();
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(comm.size(), launched, "the communicator does not hold every launched process");
    species_advance_once_per_time_step();
    draining_cells_keep_the_gas_mass();
    uniform_species_stay_uniform_with_moving_pores();
    cells_without_pores_stay_empty();
    faulty_gas_without_pores_is_noticed();
    gas_without_species_is_noticed(&comm);
    results_do_not_depend_on_the_ranks(&comm);
    comm.barrier();
    comm.finalize();
}

/// Runs that need a warning; [`runs_warn_once`] reads what they print.
#[cfg(not(feature = "mpi-routing"))]
#[test]
#[ignore = "started by runs_warn_once"]
fn warning_runs() {
    let _mpi = mpi_test_guard();
    let flow = |drop| Flow { drop: Some(drop), ..FLOW };
    let mut app = match std::env::var("SPECIES_MASS_RUN").as_deref() {
        Ok("front") => app(flow(300.0), front),
        Ok("one cell") => app(flow(300.0), |_| 0.8),
        Ok("release" | "matched release") => app(flow(300.0), |_| 0.8),
        Ok("uniform") => app(flow(3000.0), |_| 0.8),
        Ok("axisymmetric") => {
            let mut app = app(flow(0.0), |_| 0.8);
            app.add_resource(peri_cfd::axisym::AxisymPorousSoaBuffers::default());
            app
        }
        other => panic!("{other:?}"),
    };
    app.prepare();
    if std::env::var("SPECIES_MASS_RUN").as_deref() == Ok("one cell") {
        release_gas(&app, 40.0);
    }
    for _ in 0..2000 {
        match std::env::var("SPECIES_MASS_RUN").as_deref() {
            Ok("release") => release_everywhere(&app, 20.0, false),
            Ok("matched release") => release_everywhere(&app, 20.0, true),
            _ => {}
        }
        step(&mut app);
    }
}

/// Released gas prints one warning, fronts, uniform pores and axisymmetric set-ups none.
#[cfg(not(feature = "mpi-routing"))]
#[test]
fn runs_warn_once() {
    let _mpi = mpi_test_guard();
    for (run, warnings, text) in [
        ("front", 0, ""),
        ("one cell", 1, "on rank 0, cell [30, 0, 0]"),
        ("release", 1, "came without its species"),
        ("matched release", 0, ""),
        ("uniform", 0, ""),
        ("axisymmetric", 0, ""),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["warning_runs", "--exact", "--ignored", "--nocapture"])
            .env("SPECIES_MASS_RUN", run)
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{run}: {printed}");
        assert_eq!(printed.matches("warning: ").count(), warnings, "{run}: {printed}");
        assert!(printed.contains(text), "{run}: {printed}");
    }
}
