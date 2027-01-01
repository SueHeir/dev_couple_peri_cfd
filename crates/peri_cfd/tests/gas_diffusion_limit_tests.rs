//! With preconditioning the pseudo time step stays within the viscous and conductive limit of the gas.
//!
//! The gas between two walls reaches a steady state that is linear in y: its velocity if one wall moves,
//! and its temperature if the walls are not equally warm. Along y 2 and 4 ranks cut the mesh:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test gas_diffusion_limit_tests`

use cfd_boundary::{BoundaryRegistry, IsothermalWall, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const P: f64 = 1e5;
const T: f64 = 300.0;
const HEIGHT: f64 = 0.008;

/// Who adds viscosity and conduction.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Operator {
    Plain,
    /// With a closure at interfaces.
    Interfaces,
    Axisymmetric,
}

#[derive(Clone, Copy, Debug)]
struct Case {
    operator: Operator,
    viscosity: f64,
    prandtl: f64,
    porosity: f64,
    /// Speed and temperature of the upper wall; the lower one rests at [`T`].
    wall: (f64, f64),
    local_steps: bool,
    stretched: bool,
}

const SHEAR: Case = Case {
    operator: Operator::Plain,
    viscosity: 2e-2,
    prandtl: 0.72,
    porosity: 1.0,
    wall: (20.0, T),
    local_steps: true,
    stretched: false,
};

fn app(case: Case) -> App {
    let air = IdealGas::air();
    let state = air.prim_to_cons(&PrimVar::new(P / (air.r_gas * T), 0.0, 0.0, 0.0, P, T));
    let eps = case.porosity;
    let mut sides = BoundaryRegistry::default();
    sides.set(BoundarySide::XLo, Periodic);
    sides.set(BoundarySide::XHi, Periodic);
    sides.set(BoundarySide::ZLo, SlipWall);
    sides.set(BoundarySide::ZHi, SlipWall);
    sides.set(BoundarySide::YLo, IsothermalWall::stationary(T));
    let (speed, t_wall) = case.wall;
    sides.set(BoundarySide::YHi, IsothermalWall { t_wall, wall_velocity: [speed, 0.0, 0.0] });
    // Far from the axis the radius changes little, so the profiles stay almost linear.
    let inner = if case.operator == Operator::Axisymmetric { 1e3 * HEIGHT } else { 0.0 };
    let edges = (0..=12).map(|n| f64::from(n) / 12.0);
    let edges = edges.map(|x| inner + HEIGHT * (0.5 * x + 0.5 * x * x)).collect();
    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(
            UniformMeshPlugin::new(UniformMeshConfig {
                nx: 2,
                ny: 12,
                nz: 1,
                ng: 2,
                bounds_lo: [0.0, inner, 0.0],
                bounds_hi: [0.004, inner + HEIGHT, 0.01],
                y_edges: case.stretched.then_some(edges),
                ..Default::default()
            })
            .with_halo_periodicity(HaloPeriodicity::on([true, false, false])),
        )
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| state * eps))
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(sides))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    app.add_resource(Viscosity::Constant(case.viscosity));
    app.add_resource(Prandtl(case.prandtl));
    if case.operator == Operator::Axisymmetric {
        let config = AxisymViscousConfig::porous(ViscousPorosityScaling::FaceEps, 0.3);
        app.add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(config));
    } else {
        let closure = Some(InterfaceDiffusiveClosure::default());
        let config = VolumeAveragedViscousConfig {
            // Raises conduction by one over the porosity.
            scaling: ViscousPorosityScaling::Intrinsic,
            closure: closure.filter(|_| case.operator == Operator::Interfaces),
            ..Default::default()
        };
        app.add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(config));
    }
    // Added last, preconditioning replaces every limit above.
    app.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    app.prepare();
    app
}

/// Largest distance of velocity and temperature from their lines, relative to the largest difference.
fn errors(app: &App, case: Case, comm: &CommHandle) -> [f64; 2] {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = registry.expect::<CfdState>("gas");
    let ([ni, nj, _], ng) = (mesh.dims(), mesh.n_ghost());
    let inner = if case.operator == Operator::Axisymmetric { 1e3 * HEIGHT } else { 0.0 };
    let (speed, warm) = case.wall;
    let mut worst = [0.0f64; 2];
    for n in 0..ni * nj {
        let c = mesh.idx_raw(n % ni + ng, n / ni + ng, ng);
        let y = (mesh.cell_centroid(c)[1] - inner) / HEIGHT;
        let gas = IdealGas::air().cons_to_prim(&(state.u[c] * (1.0 / case.porosity)));
        let off = [
            (gas.u - speed * y).abs() / speed.max(20.0),
            (gas.t - T - (warm - T) * y).abs() / (warm - T).max(30.0),
        ];
        for (worst, off) in worst.iter_mut().zip(off) {
            *worst = if off.is_nan() { f64::INFINITY } else { worst.max(off) };
        }
    }
    worst.map(|off| comm.all_reduce_max(off))
}

/// Advances towards the steady state with preconditioning, for up to 5000 steps.
fn steady(case: Case) -> (App, QuasiSteadyReport) {
    let mut app = app(case);
    let preconditioning = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
        local_time_stepping: case.local_steps,
        ..Default::default()
    });
    let config = QuasiSteadyConfig { preconditioning, max_substeps: 5000, ..Default::default() };
    let report = advance_porous_flow_quasi_steady(&mut app, 1e-3, &config);
    (app, report)
}

#[test]
fn viscous_and_conducting_gas_gets_steady() {
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(comm.size(), launched, "the communicator does not hold every launched process");
    let heat = Case { viscosity: 2.8e-3, prandtl: 0.1, wall: (0.0, 1.1 * T), ..SHEAR };
    let pores = Case { porosity: 0.4, ..heat };
    for operator in [Operator::Plain, Operator::Interfaces, Operator::Axisymmetric] {
        for (local_steps, stretched) in [(false, false), (true, false), (true, true)] {
            for (case, quantity) in [(SHEAR, 0), (heat, 1), (pores, 1)] {
                let case = Case { operator, local_steps, stretched, ..case };
                let (app, report) = steady(case);
                let error = errors(&app, case, &comm)[quantity];
                assert!(
                    !report.diverged && error < 1e-3,
                    "{case:?}: {error:e} off after {} steps, diverged {}",
                    report.substeps,
                    report.diverged
                );
            }
        }
    }
    comm.barrier();
    comm.finalize();
}
