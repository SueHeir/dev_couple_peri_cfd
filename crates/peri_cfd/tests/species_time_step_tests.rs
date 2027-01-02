//! The time step stays within the limit of the species, whatever else sets it.
//!
//! The gas flows evenly along x. The species diffuse along y between two fixed sides, so the steady
//! mass fractions are linear in y. Along y 2 and 4 ranks cut the mesh:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test species_time_step_tests`

mod common;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, SupersonicInflow};
use cfd_eos::{Eos, IdealGas, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, RkStage, SolverConfig, SolverPlugin,
    SolverState,
};
use cfd_state::PrimVar;
use common::mpi_test_guard;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, StructuredMesh,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const P: f64 = 1e5;
const T: f64 = 300.0;
const SPEED: f64 = 20.0;
const HEIGHT: f64 = 0.008;

/// What sets the time step of the gas.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Steps {
    Plain,
    /// Local time steps of the axisymmetric gas.
    Local,
    /// Viscous limit with a closure at interfaces.
    Interfaces,
}

fn app(steps: Steps, diffusivity: f64, limit: bool) -> App {
    let air = IdealGas::air();
    let rho = P / (air.r_gas * T);
    let gas = air.prim_to_cons(&PrimVar::new(rho, SPEED, 0.0, 0.0, P, T));
    let mut sides = BoundaryRegistry::default();
    for side in 0..6 {
        sides.set(BoundarySide::from_index(side).unwrap(), SlipWall);
    }
    let inflow = SupersonicInflow { rho, u: SPEED, v: 0.0, w: 0.0, p: P };
    sides.set(BoundarySide::XLo, inflow);
    sides.set(BoundarySide::XHi, PressureOutlet { p: P });
    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: 4,
            ny: 24,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, HEIGHT, 0.0],
            bounds_hi: [0.008, 2.0 * HEIGHT, 0.01],
            ..Default::default()
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| gas))
        .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(sides))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    app.add_resource(Viscosity::Constant(1e-9));
    match steps {
        Steps::Plain => {}
        Steps::Local => {
            let gas = AxisymPorousPlugin::<UniformMesh>::new(AxisymPorousViscousConfig::default());
            app.add_plugins(gas.with_lts(AxisymLtsConfig::default()));
        }
        Steps::Interfaces => {
            let config = VolumeAveragedViscousConfig {
                closure: Some(InterfaceDiffusiveClosure::default()),
                ..Default::default()
            };
            app.add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(config));
        }
    }
    let kind = |name| SpeciesProperties::constant_diffusivity(name, 0.03, diffusivity);
    let fixed = |a: f64| SpeciesBoundaryCondition::Dirichlet(vec![a, 1.0 - a]);
    let mut config = PorousSpeciesConfig::new(vec![kind("A"), kind("B")], vec![0.5, 0.5])
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_solid_evolution(1500.0, false);
    config.boundaries.fill(SpeciesBoundaryCondition::Impermeable);
    let config = config
        .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, fixed(0.9))
        .with_boundary(BoundarySide::YHi, fixed(0.1));
    app.add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(config).with_cfl(limit));
    app.prepare();
    app
}

/// Runs one time step and returns its size over the limit of the species.
fn step(app: &mut App) -> f64 {
    app.run();
    while app.get_resource_ref::<SolverState>().unwrap().rk_stage != RkStage::First {
        app.run();
    }
    let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
    let mut config = app.get_resource_ref::<PorousSpeciesConfig>().unwrap().clone();
    config.cfl = 0.3;
    let limit = species_cfl_dt(
        &*app.get_resource_ref::<UniformMesh>().unwrap(),
        &app.get_resource_ref::<PorousSpeciesState>().unwrap(),
        &registry.expect::<PorosityField>("porosity"),
        &config,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    app.get_resource_ref::<SolverState>().unwrap().dt / limit
}

/// Largest distance of the fraction of A from the line between the sides.
fn error(app: &App, comm: &CommHandle) -> f64 {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let ([ni, nj, _], ng) = (mesh.dims(), mesh.n_ghost());
    let errors = (0..ni * nj).map(|n| {
        let c = mesh.idx_raw(n % ni + ng, n / ni + ng, ng);
        let y = mesh.cell_centroid(c)[1] / HEIGHT - 1.0;
        (state.y[c] - (0.9 - 0.8 * y)).abs()
    });
    let bad = |a: f64, b: f64| if b.is_nan() { f64::INFINITY } else { a.max(b) };
    comm.all_reduce_max(errors.fold(0.0, bad))
}

/// With preconditioning the gas is steady from the start, and only the species still move.
fn preconditioned_runs_reach_the_steady_state_of_the_species(comm: &CommHandle) {
    for local_time_stepping in [false, true] {
        let mut app = app(Steps::Plain, 1e-2, true);
        let preconditioning = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            local_time_stepping,
            ..Default::default()
        });
        let config = QuasiSteadyConfig { preconditioning, ..Default::default() };
        let report = advance_porous_flow_quasi_steady(&mut app, 1e-2, &config);
        let error = error(&app, comm);
        let gap = app.get_resource_ref::<PorousSpeciesState>().unwrap().mass_gap;
        assert!(report.converged, "local steps {local_time_stepping}: not converged, error {error:e}");
        assert!(
            error < 1e-5 && gap < 1e-9,
            "local steps {local_time_stepping}: {error:e} off after {} steps, gap {gap:e}",
            report.substeps
        );
    }
}

/// The local steps of the axisymmetric gas would replace the preconditioned time step.
fn preconditioning_refuses_the_local_steps_of_the_axisymmetric_gas() {
    let mut app = app(Steps::Local, 1e-2, true);
    let mut advance = |preconditioning| {
        let config = QuasiSteadyConfig { preconditioning, max_substeps: 5, ..Default::default() };
        let run = || advance_porous_flow_quasi_steady(&mut app, 1e-2, &config).substeps;
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
    };
    for local_time_stepping in [false, true] {
        let config = WeissSmithPrecondConfig { local_time_stepping, ..Default::default() };
        let refused = advance(LowMachPrecond::WeissSmith(config)).expect_err("the pair must be refused");
        let message = refused.downcast_ref::<&str>().map(|m| m.to_string());
        let message = message.or_else(|| refused.downcast_ref::<String>().cloned()).unwrap();
        assert!(message.contains("AxisymPorousPlugin::with_lts"), "{message}");
    }
    assert_eq!(advance(LowMachPrecond::None).unwrap(), 5);
}

/// Other limits than that of the species do not replace it.
fn no_other_limit_replaces_that_of_the_species() {
    for steps in [Steps::Plain, Steps::Local, Steps::Interfaces] {
        let mut app = app(steps, 0.2, true);
        let largest = (0..50).map(|_| step(&mut app)).fold(0.0, f64::max);
        assert!(largest < 1.0 + 1e-9, "{steps:?}: {largest} times the limit");
    }
}

/// Without preconditioning `converged` only describes the gas, and the report says how far the species are.
fn the_report_tells_steady_gas_from_moving_species() {
    let mut app = app(Steps::Plain, 1e-2, true);
    let report = advance_porous_flow_quasi_steady(&mut app, 1e-2, &QuasiSteadyConfig::default());
    assert!(report.converged && report.species_change > 0.1, "{report:?}");
}

/// Runs that need a warning; [`runs_say_what_is_wrong`] reads what they print.
#[cfg(not(feature = "mpi-routing"))]
#[test]
#[ignore = "started by runs_say_what_is_wrong"]
fn warning_runs() {
    let _mpi = mpi_test_guard();
    match std::env::var("SPECIES_STEP_RUN").as_deref() {
        Ok("moving species") => {
            let mut app = app(Steps::Plain, 1e-2, true);
            for _ in 0..3 {
                advance_porous_flow_quasi_steady(&mut app, 1e-2, &QuasiSteadyConfig::default());
            }
        }
        Ok("no limit") => {
            let mut app = app(Steps::Plain, 1.0, false);
            for _ in 0..50 {
                step(&mut app);
            }
        }
        other => panic!("{other:?}"),
    }
}

#[cfg(not(feature = "mpi-routing"))]
#[test]
fn runs_say_what_is_wrong() {
    let _mpi = mpi_test_guard();
    for (run, text) in [
        ("moving species", "the gas is steady, but the species are not"),
        ("no limit", "is too long for the species"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["warning_runs", "--exact", "--ignored", "--nocapture"])
            .env("SPECIES_STEP_RUN", run)
            .output()
            .unwrap();
        let printed = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{run}: {printed}");
        assert_eq!(printed.matches(text).count(), 1, "{run}: {printed}");
    }
}

#[test]
fn species_time_steps() {
    let _mpi = mpi_test_guard();
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(comm.size(), launched, "the communicator does not hold every launched process");
    no_other_limit_replaces_that_of_the_species();
    preconditioned_runs_reach_the_steady_state_of_the_species(&comm);
    the_report_tells_steady_gas_from_moving_species();
    preconditioning_refuses_the_local_steps_of_the_axisymmetric_gas();
    comm.barrier();
    comm.finalize();
}
