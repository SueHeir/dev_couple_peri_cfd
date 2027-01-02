//! A preconditioned run of the gas alone has the same bits on any number of ranks, also while the gas still moves.
//!
//! This does not hold with drag from points that average over several cells; see
//! [`WeissSmithPrecondConfig::anderson_depth`].
//!
//! ```bash
//! cargo test -p peri_cfd --features mpi-routing --test preconditioned_rank_tests --no-run
//! mpirun -np 4 <test-bin> --nocapture
//! ```

use cfd_boundary::*;
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::*;
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const P: f64 = 1e5;
const T: f64 = 300.0;
const CFL: f64 = 0.3;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Operator {
    Plain,
    /// Axisymmetric, with its viscous limit.
    Axisymmetric,
}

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

/// Gas at rest between two walls at 300 K, of which the outer one starts to move.
fn app(operator: Operator, alone: bool) -> App {
    let gas = IdealGas::air();
    let start = gas.prim_to_cons(&PrimVar::new(P / (gas.r_gas * T), 0.0, 0.0, 0.0, P, T));
    let y: Vec<f64> = (0..=16)
        .map(|i| f64::from(i) / 16.0)
        .map(|x| 0.002 + 0.008 * (0.5 * x + 0.5 * x * x))
        .collect();
    let mut sides = BoundaryRegistry::default();
    sides.set(BoundarySide::XLo, Periodic);
    sides.set(BoundarySide::XHi, Periodic);
    sides.set(BoundarySide::ZLo, SlipWall);
    sides.set(BoundarySide::ZHi, SlipWall);
    sides.set(BoundarySide::YLo, IsothermalWall::stationary(T));
    sides.set(BoundarySide::YHi, IsothermalWall::moving(T, [20.0, 0.0, 0.0]));
    let mut app = App::new();
    add_comm(&mut app, alone);
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(
            UniformMeshPlugin::new(UniformMeshConfig {
                nx: 8,
                ny: 16,
                nz: 1,
                ng: 2,
                bounds_lo: [0.0, 0.002, 0.0],
                bounds_hi: [0.004, 0.010, 0.01],
                y_edges: Some(y),
                ..Default::default()
            })
            .with_halo_topology(HaloTopology::Full26)
            .with_halo_periodicity(HaloPeriodicity::on([true, false, false])),
        )
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| start))
        .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(sides))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: CFL,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    app.add_resource(Viscosity::Constant(1e-5));
    app.add_resource(Prandtl(0.72));
    match operator {
        Operator::Plain => {
            let config = VolumeAveragedViscousConfig { cfl: Some(CFL), ..Default::default() };
            app.add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(config));
        }
        Operator::Axisymmetric => {
            let limit = VolumeAveragedViscousConfig { cfl: Some(CFL), ..Default::default() };
            let config = AxisymPorousViscousConfig::default();
            app.add_plugins(AxisymPorousPlugin::<UniformMesh>::new(config).with_cfl_config(limit));
        }
    }
    app.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    app.prepare();
    app
}

/// Takes up to 400 steps, with the Anderson acceleration that is on by default.
fn advance(app: &mut App, local_time_stepping: bool) -> QuasiSteadyReport {
    let precond = WeissSmithPrecondConfig { local_time_stepping, ..Default::default() };
    assert!(precond.anderson_depth > 0);
    let config = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(precond),
        max_substeps: 400,
        ..Default::default()
    };
    advance_porous_flow_quasi_steady(app, 1e-3, &config)
}

/// Centre and state of each owned cell.
fn owned(app: &App) -> Vec<(Vec3, [f64; 4])> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = registry.expect::<CfdState>("gas");
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| (mesh.cell_centroid(c), state.u[c]))
        .map(|(x, u)| (x, [u.rho, u.rho_u, u.rho_v, u.rho_e]))
        .collect()
}

#[test]
fn preconditioned_runs_have_the_same_bits_on_any_number_of_ranks() {
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(comm.size(), launched, "the communicator does not hold every launched process");
    for operator in [Operator::Plain, Operator::Axisymmetric] {
        for local in [false, true] {
            let case = format!("{operator:?}, local steps {local}");
            let (mut shared, mut alone) = (app(operator, false), app(operator, true));
            let (report, whole) = (advance(&mut shared, local), advance(&mut alone, local));
            assert!(whole.substeps > 100, "{case}: the gas is steady too early");
            let (cells, all) = (owned(&shared), owned(&alone));
            let mut off = 0.0f64;
            for (x, u) in &cells {
                let same = |(y, _): &&(Vec3, _)| (0..3).all(|a| (x[a] - y[a]).abs() < 1e-9);
                let (_, there) = all.iter().find(same).unwrap();
                for q in 0..4 {
                    let scale = [1.2, 24.0, 24.0, 2.5e5][q];
                    off = off.max((u[q] - there[q]).abs() / scale);
                }
            }
            let off = comm.all_reduce_max(off);
            assert!(off == 0.0, "{case}: the ranks are {off:e} off the result of one rank");
            assert_eq!(report.substeps, whole.substeps, "{case}");
            assert!(comm.size() == 1 || cells.len() < all.len(), "the mesh was not cut");
        }
    }
    comm.barrier();
    comm.finalize();
}
