//! Convergence of a low-Mach porous solve: the pseudo-time preconditioner cutoff and the round-off stop.

mod common;

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, UniformMesh,
    UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const NX: usize = 16;
const LX: f64 = 0.04;
const LYZ: f64 = 0.005;
const X0: f64 = 0.25 * LX;
const X1: f64 = 0.75 * LX;
const P_OUT: f64 = 3000.0;
const P_IN: f64 = 3450.0;
const T_GAS: f64 = 300.0;
const T_SOLID: f64 = 450.0;
const DT_SOLID: f64 = 5.0e-3;

fn slab(phi: f64) -> Vec<PeriPoint> {
    let dx = LX / NX as f64;
    (0..NX)
        .map(|i| (i as f64 + 0.5) * dx)
        .filter(|x| (X0..=X1).contains(x))
        .enumerate()
        .map(|(id, x)| PeriPoint {
            id: id as u64,
            pos: [x, 0.5 * LYZ, 0.5 * LYZ],
            vel: [0.0; 3],
            volume: phi * dx * LYZ * LYZ,
        })
        .collect()
}

fn deposit(app: &App) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let points = app.get_resource_ref::<PeriPointSet>().unwrap();
    let cfg = *app.get_resource_ref::<PorosityConfig>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let mut por = reg.expect_mut::<PorosityField>("PorosityField");
    let grid = GlobalUniformGrid::from_serial_mesh(&mesh);
    deposit_solid_fraction_global(&mesh, &grid, &points.points, &mut por, cfg);
}

/// Pressure-driven gas in a heated slab whose solid fraction has just jumped from 0.15 to 0.22.
fn build(flux: WeissSmithPrecondConfig) -> App {
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: P_IN, t: T_GAS });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: P_OUT });
    for side in [
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        bcs.set(side, SlipWall);
    }
    let points = slab(0.15);
    let n = points.len();

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins {
        mesh: UniformMeshConfig {
            nx: NX,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [LX, LYZ, LYZ],
            ..Default::default()
        },
    })
    .add_plugins(CfdStatePlugin::new(|x| {
        let s = ((x[0] - X0) / (X1 - X0)).clamp(0.0, 1.0);
        let p = P_IN + s * (P_OUT - P_IN);
        let rho = p / (R_GAS * T_GAS);
        IdealGas::air().prim_to_cons(&PrimVar::new(rho, 0.2, 0.0, 0.0, p, T_GAS))
    }))
    .add_plugins(IdealGasPlugin)
    .add_plugins(PorosityPlugin::pure_gas())
    .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
    .add_plugins(IntegratorPlugin::rk3())
    .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
        cfl: 0.4,
        ..Default::default()
    }))
    .add_plugins(
        VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
            .with_low_mach_flux(LowMachFluxMode::WeissSmith(flux)),
    )
    .add_plugins(DarcyForchheimerPlugin::per_point(
        DragConfig {
            viscosity: 1.85e-5,
            integration: DragIntegration::Explicit,
            ..Default::default()
        },
        vec![
            PermeabilityLaw::Constant {
                permeability: 5.0e-10,
                forchheimer: 0.0,
            };
            n
        ],
    ))
    .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
    .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
    .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: 5.0e7,
            a_s: 1.0,
        },
    });
    app.add_resource(PeriPointSet { points });
    app.add_resource(PeriPointThermal {
        point_indices: (0..n).collect(),
        temps: vec![T_SOLID; n],
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.add_update_system(
        compute_heat_exchange_all_stages_system,
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();

    deposit(&app);
    {
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        for (u, eps) in state.u.iter_mut().zip(&por.eps) {
            *u = *u * *eps;
        }
    }
    app.get_mut_resource(TypeId::of::<PeriPointSet>())
        .unwrap()
        .borrow_mut()
        .downcast_mut::<PeriPointSet>()
        .unwrap()
        .points = slab(0.22);
    deposit(&app);
    app
}

/// Preconditioner settings of the low-pressure Weiss–Smith tests.
fn weiss_smith(min_mach: f64, pseudo_min_mach: f64) -> WeissSmithPrecondConfig {
    WeissSmithPrecondConfig {
        min_mach,
        pseudo_min_mach,
        cfl_pseudo: Some(0.8),
        darcy_peclet_cutoff: true,
        darcy_pressure_smoother_cfl: 50.0,
        ..Default::default()
    }
}

/// March at most `max_substeps` pseudo-steps to a residual of `tol` and return the owned cells.
fn solve(
    flux_min_mach: f64,
    preconditioning: LowMachPrecond,
    tol: f64,
    max_substeps: usize,
) -> (QuasiSteadyReport, Vec<ConsVar>) {
    let mut app = build(weiss_smith(flux_min_mach, 0.0));
    let report = advance_porous_flow_quasi_steady(
        &mut app,
        DT_SOLID,
        &QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::DualTime {
                order: DualTimeOrder::Bdf2,
                point_implicit_scale: true,
            },
            preconditioning,
            max_substeps,
            min_substeps: 20,
            check_interval: 20,
            consecutive_checks: 2,
            rel_residual_tol: 1.0,
            abs_residual_tol: tol,
            state_change_tol: 1.0e-6,
            ..Default::default()
        },
    );
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let cells = (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| state.u[c])
        .collect();
    (report, cells)
}

/// Largest density, momentum and energy differences, relative to the largest value of each.
fn difference(a: &[ConsVar], b: &[ConsVar]) -> f64 {
    let columns: [fn(&ConsVar) -> f64; 3] = [|u| u.rho, |u| u.rho_u, |u| u.rho_e];
    columns
        .iter()
        .map(|f| {
            let scale = b.iter().map(|u| f(u).abs()).fold(0.0, f64::max);
            let worst = a.iter().zip(b).map(|(x, y)| (f(x) - f(y)).abs()).fold(0.0, f64::max);
            worst / scale
        })
        .fold(0.0, f64::max)
}

#[test]
fn the_pseudo_time_cutoff_converges_to_the_solution_of_an_unpreconditioned_march() {
    let _mpi = mpi_test_guard();
    let tol = 1.0e-10;
    let (reference_report, reference) =
        solve(1.0e-3, LowMachPrecond::None, 0.01 * tol, 400_000);
    assert!(reference_report.converged, "{reference_report:?}");

    let default_cutoff = WeissSmithPrecondConfig::default().pseudo_min_mach;
    for cutoff in [default_cutoff, 0.2] {
        let precond = LowMachPrecond::WeissSmith(weiss_smith(1.0e-3, cutoff));
        let (report, cells) = solve(1.0e-3, precond, tol, 12_000);
        let change = difference(&cells, &reference);
        println!(
            "cutoff {cutoff}: {} steps, residual {:.2e}, change {change:.2e}",
            report.substeps, report.final_residual_l2
        );
        assert!(report.converged, "cutoff {cutoff}: {report:?}");
        assert!(change < 1.0e-8, "cutoff {cutoff}: solution changed by {change:.3e}");
    }

    let flux_cutoff = LowMachPrecond::WeissSmith(weiss_smith(0.05, 0.05));
    let (report, cells) = solve(0.05, flux_cutoff, tol, 12_000);
    let change = difference(&cells, &reference);
    println!("flux cutoff 0.05: change {change:.2e}");
    assert!(report.converged, "{report:?}");
    assert!(change > 1.0e-2, "the flux cutoff changed the solution by only {change:.3e}");
}

/// A residual tolerance below the round-off level of this solve.
const UNREACHABLE: f64 = 1.0e-14;

#[test]
fn a_solve_at_round_off_is_accepted_at_the_cap_and_its_solution_is_exact() {
    let _mpi = mpi_test_guard();
    let precond = LowMachPrecond::WeissSmith(weiss_smith(1.0e-3, 0.2));
    let cap = 2_000;
    let (report, cells) = solve(1.0e-3, precond, UNREACHABLE, cap);
    assert!(report.converged && report.accepted_at_round_off, "{report:?}");
    assert_eq!(report.substeps, cap, "a reachable tolerance must come first");
    assert!(report.final_residual_l2 > UNREACHABLE, "{report:?}");
    let (_, reference) = solve(1.0e-3, precond, UNREACHABLE, 5 * cap);
    let error = difference(&cells, &reference);
    println!(
        "accepted at residual {:.2e}, solution error {error:.2e}",
        report.final_residual_l2
    );
    assert!(error < 1.0e-10, "solution error {error:.3e}");
}

#[test]
fn an_unconverged_solve_is_refused() {
    let _mpi = mpi_test_guard();
    let (met, reference) = solve(
        1.0e-3,
        LowMachPrecond::WeissSmith(weiss_smith(1.0e-3, 0.2)),
        1.0e-10,
        12_000,
    );
    assert!(met.converged && !met.accepted_at_round_off, "{met:?}");
    for (name, cutoff, cap) in [("stalled", 0.0, 12_000), ("cut short", 0.2, 600)] {
        let precond = LowMachPrecond::WeissSmith(weiss_smith(1.0e-3, cutoff));
        let (report, cells) = solve(1.0e-3, precond, UNREACHABLE, cap);
        let error = difference(&cells, &reference);
        println!(
            "{name}: refused after {} steps at residual {:.2e}, solution error {error:.2e}",
            report.substeps, report.final_residual_l2
        );
        assert!(!report.converged && !report.diverged, "{name}: {report:?}");
        assert!(!report.accepted_at_round_off, "{name}: {report:?}");
        assert!(error > 1.0e-9, "{name}: solution error {error:.3e}");
    }
}
