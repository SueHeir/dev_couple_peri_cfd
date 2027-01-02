//! Serial unit and integration tests for [`peri_cfd::redeposit`]
//! (`rescale_conserved_preserve_intrinsic`, `redeposit_and_preserve_intrinsic`,
//! `redeposit_and_preserve_intrinsic_ramped`, `RampedRedepositPlugin`).
//!
//! Covers:
//! 1. Exact intrinsic-state preservation (`ρ, u, v, w, p, T`) across sharp
//!    porosity transitions (single-step and multi-substep).
//! 2. Mass and total-energy conservation under uniform intrinsic states (static
//!    and ramped with intermediate SSP-RK3 steps) and exact geometric
//!    displacement budget under non-uniform intrinsic states.
//! 3. Positivity (`ρ > 0`, `p > 0`, finite) under large multi-cell solid
//!    displacement and axial compaction in supersonic porous-medium flow, for
//!    both fixed and adaptive (`max_cell_displacement_per_substep`) ramping.
//! 4. `RampedRedepositPlugin` resource registration, volume/thermal
//!    interpolation, and graceful single-step fallback when point count changes.

mod common;

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, SupersonicInflow, SupersonicOutflow};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

#[allow(clippy::too_many_arguments)]
fn build_porous_block_points(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    nx_p: usize,
    ny_p: usize,
    lz: f64,
    target_phi: f64,
) -> PeriPointSet {
    let dx = (x_hi - x_lo) / nx_p as f64;
    let dy = (y_hi - y_lo) / ny_p as f64;
    let total_vol = target_phi * (x_hi - x_lo) * (y_hi - y_lo) * lz;
    let v_p = total_vol / (nx_p * ny_p) as f64;
    let mut points = Vec::with_capacity(nx_p * ny_p);
    let mut id = 0u64;
    for j in 0..ny_p {
        let y = y_lo + (j as f64 + 0.5) * dy;
        for i in 0..nx_p {
            let x = x_lo + (i as f64 + 0.5) * dx;
            points.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0, 0.0, 0.0],
                volume: v_p,
            });
            id += 1;
        }
    }
    PeriPointSet { points }
}

fn build_periodic_cfd_app(
    mesh_cfg: UniformMeshConfig,
    por_cfg: PorosityConfig,
    cfl: f64,
) -> App {
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
        .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(mesh_plugin)
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(|_| ConsVar::default()))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::Minmod,
        ))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));
    app.add_resource(mesh_cfg);
    app.add_resource(por_cfg);
    app.add_resource(DepositionStats::default());
    app.prepare();
    app
}

fn init_cfd_state_intrinsic(
    app: &mut App,
    gas: &IdealGas,
    prim_fn: impl Fn([f64; 3]) -> PrimVar,
) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let mut state = reg.expect_mut::<CfdState>("CfdState");
    for c in 0..mesh.n_cells_total() {
        let xc = mesh.cell_centroid(c);
        let prim = prim_fn(xc);
        let u_intr = gas.prim_to_cons(&prim);
        let eps = if c < por.eps.len() { por.eps[c] } else { 1.0 };
        state.u[c] = u_intr * eps;
    }
}

fn snapshot_intrinsic_states(app: &App) -> Vec<(usize, ConsVar)> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let state = reg.expect::<CfdState>("CfdState");
    let mut out = Vec::new();
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            out.push((c, state.u[c] * (1.0 / por.eps[c])));
        }
    }
    out
}

fn max_cons_rel_err(a: ConsVar, b: ConsVar) -> f64 {
    [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ]
    .into_iter()
    .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
    .fold(0.0_f64, f64::max)
}

#[test]
fn intrinsic_state_preserved_single_and_multi_substep() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 20,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.020, 0.012, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };

    let mut app = build_periodic_cfd_app(mesh_cfg, por_cfg, 0.3);

    // Initial porous block centered around x in [0.004, 0.009], y in [0.003, 0.009] with phi ~ 0.65.
    let pts0 = build_porous_block_points(0.004, 0.009, 0.003, 0.009, 10, 12, 0.001, 0.65);
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts0.points, &mut por, por_cfg);
    }
    app.add_resource(pts0);

    // Spatially non-uniform intrinsic gas state (density, velocity, pressure all vary).
    init_cfd_state_intrinsic(&mut app, &gas, |xc| {
        let rho = 1.2 + 0.35 * (TAU * xc[0] / 0.020).sin() * (TAU * xc[1] / 0.012).cos();
        let u = 80.0 + 35.0 * (TAU * xc[0] / 0.020).cos();
        let v = -15.0 + 12.0 * (TAU * xc[1] / 0.012).sin();
        let p = 110_000.0 + 25_000.0 * (TAU * xc[0] / 0.020).sin();
        let t = p / (rho * gas.r_gas);
        PrimVar::new(rho, u, v, 0.0, p, t)
    });

    let intr_before = snapshot_intrinsic_states(&app);

    // Displace block by +4 cells in X and +2 cells in Y, plus compress axially.
    let pts1 = build_porous_block_points(0.008, 0.012, 0.005, 0.011, 10, 12, 0.001, 0.65);
    let rep1 = redeposit_and_preserve_intrinsic(&mut app, pts1, None);
    assert_eq!(rep1.n_substeps_executed, 1);
    assert_eq!(rep1.cfd_steps_executed, 0);
    assert!(rep1.all_positive);
    assert!(
        rep1.max_eps_change_per_substep > 0.4,
        "expected sharp porosity jump, got {}",
        rep1.max_eps_change_per_substep
    );

    let intr_after_single = snapshot_intrinsic_states(&app);
    let max_err_single = intr_before
        .iter()
        .zip(intr_after_single.iter())
        .map(|((_, a), (_, b))| max_cons_rel_err(*a, *b))
        .fold(0.0_f64, f64::max);
    assert!(
        max_err_single < 1e-13,
        "single-step intrinsic preservation error {max_err_single:.3e} >= 1e-13"
    );

    // Multi-substep ramp with cfd_steps_per_substep = 0 must also preserve U_intr by telescoping.
    let pts2 = build_porous_block_points(0.011, 0.017, 0.002, 0.008, 10, 12, 0.001, 0.65);
    let rep2 = redeposit_and_preserve_intrinsic_ramped(
        &mut app,
        pts2,
        None,
        RampedRedepositConfig::new(5, 0),
    );
    assert_eq!(rep2.n_substeps_executed, 5);
    assert_eq!(rep2.cfd_steps_executed, 0);
    assert!(rep2.all_positive);

    let intr_after_multi = snapshot_intrinsic_states(&app);
    let max_err_multi = intr_before
        .iter()
        .zip(intr_after_multi.iter())
        .map(|((_, a), (_, b))| max_cons_rel_err(*a, *b))
        .fold(0.0_f64, f64::max);
    assert!(
        max_err_multi < 1e-12,
        "multi-substep telescoping intrinsic preservation error {max_err_multi:.3e} >= 1e-12"
    );
}

#[test]
fn uniform_state_mass_and_energy_conservation_static_and_ramped() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 24,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.024, 0.012, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };

    let mut app = build_periodic_cfd_app(mesh_cfg, por_cfg, 0.3);

    // Initial block with phi = 0.55; total solid volume is conserved during translation.
    let pts0 = build_porous_block_points(0.004, 0.010, 0.003, 0.009, 12, 12, 0.001, 0.55);
    let v_solid_expected: f64 = pts0.points.iter().map(|p| p.volume).sum();
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let stats = deposit_solid_fraction(&mesh, &pts0.points, &mut por, por_cfg);
        assert_eq!(stats.clamped_cells, 0);
    }
    app.add_resource(pts0.clone());

    // Uniform quiescent equilibrium state: well-balanced porous Euler preserves
    // uniform (rho, u=0, p) across spatially varying porosity, so both static
    // and ramped re-deposition with intermediate SSP-RK3 steps must conserve
    // total gas mass and total gas energy to machine round-off.
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (gas.r_gas * t0);
    let prim0 = PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0);
    let u_intr0 = gas.prim_to_cons(&prim0);
    init_cfd_state_intrinsic(&mut app, &gas, |_| prim0);

    // 1. Static single-step translation by +4 cells in X and +2 cells in Y.
    let mut pts1 = pts0;
    for p in &mut pts1.points {
        p.pos[0] += 0.004;
        p.pos[1] += 0.002;
    }
    let rep_static = redeposit_and_preserve_intrinsic(&mut app, pts1.clone(), None);
    assert_eq!(rep_static.deposition.clamped_cells, 0);
    let rel_vol =
        relative_volume_error(rep_static.deposition.deposited_volume_local, v_solid_expected);
    let rel_m_static =
        (rep_static.gas_mass_after - rep_static.gas_mass_before).abs() / rep_static.gas_mass_before;
    let rel_e_static = (rep_static.gas_energy_after - rep_static.gas_energy_before).abs()
        / rep_static.gas_energy_before;
    assert!(rel_vol < 1e-13, "solid volume error {rel_vol:.3e}");
    assert!(
        rel_m_static < 1e-13,
        "static gas mass conservation error {rel_m_static:.3e} >= 1e-13"
    );
    assert!(
        rel_e_static < 1e-13,
        "static gas energy conservation error {rel_e_static:.3e} >= 1e-13"
    );

    // 2. Ramped translation by +5 cells in X with 4 substeps and 8 full SSP-RK3 steps between each.
    let mut pts2 = pts1;
    for p in &mut pts2.points {
        p.pos[0] += 0.005;
        p.pos[1] -= 0.0015;
    }
    let rep_ramped = redeposit_and_preserve_intrinsic_ramped(
        &mut app,
        pts2,
        None,
        RampedRedepositConfig::new(4, 8),
    );
    assert_eq!(rep_ramped.n_substeps_executed, 4);
    assert_eq!(rep_ramped.cfd_steps_executed, 24);
    assert_eq!(rep_ramped.deposition.clamped_cells, 0);
    assert!(rep_ramped.all_positive);

    let rel_m_ramped =
        (rep_ramped.gas_mass_after - rep_ramped.gas_mass_before).abs() / rep_ramped.gas_mass_before;
    let rel_e_ramped = (rep_ramped.gas_energy_after - rep_ramped.gas_energy_before).abs()
        / rep_ramped.gas_energy_before;
    assert!(
        rel_m_ramped < 1e-12,
        "ramped gas mass conservation error {rel_m_ramped:.3e} >= 1e-12"
    );
    assert!(
        rel_e_ramped < 1e-12,
        "ramped gas energy conservation error {rel_e_ramped:.3e} >= 1e-12"
    );

    // Free-stream intrinsic state must remain preserved across all owned cells.
    let intr_after = snapshot_intrinsic_states(&app);
    let max_fs_err = intr_after
        .iter()
        .map(|(_, u)| max_cons_rel_err(*u, u_intr0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_fs_err < 1e-11,
        "ramped free-stream preservation error {max_fs_err:.3e} >= 1e-11"
    );
}

#[test]
fn nonuniform_state_exact_geometric_mass_energy_budget() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 10,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.010, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };

    let mut app = build_periodic_cfd_app(mesh_cfg, por_cfg, 0.3);
    let pts0 = build_porous_block_points(0.002, 0.006, 0.002, 0.008, 8, 8, 0.001, 0.5);
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts0.points, &mut por, por_cfg);
    }
    app.add_resource(pts0.clone());

    init_cfd_state_intrinsic(&mut app, &gas, |xc| {
        let rho = 1.0 + 0.8 * (xc[0] / 0.016);
        let p = 90_000.0 + 60_000.0 * (xc[1] / 0.010);
        let t = p / (rho * gas.r_gas);
        PrimVar::new(rho, 40.0, 10.0, 0.0, p, t)
    });

    let old_eps: Vec<f64> = {
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let out = reg.expect::<PorosityField>("PorosityField").eps.clone();
        out
    };
    let intr0 = snapshot_intrinsic_states(&app);

    let mut pts1 = pts0;
    for p in &mut pts1.points {
        p.pos[0] += 0.005;
    }
    let rep = redeposit_and_preserve_intrinsic(&mut app, pts1, None);

    // Exact geometric displacement integral: Σ_c V_c (ε_new - ε_old) U_intr[c].
    let (expected_dm, expected_de) = {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut dm = 0.0;
        let mut de = 0.0;
        for &(c, u_intr) in &intr0 {
            let dv = mesh.cell_volume(c) * (por.eps[c] - old_eps[c]);
            dm += dv * u_intr.rho;
            de += dv * u_intr.rho_e;
        }
        (dm, de)
    };

    let actual_dm = rep.gas_mass_after - rep.gas_mass_before;
    let actual_de = rep.gas_energy_after - rep.gas_energy_before;
    assert!(
        (actual_dm - expected_dm).abs() <= 1e-13 * rep.gas_mass_before,
        "mass displacement budget mismatch: actual={actual_dm:.12e} expected={expected_dm:.12e}"
    );
    assert!(
        (actual_de - expected_de).abs() <= 1e-13 * rep.gas_energy_before,
        "energy displacement budget mismatch: actual={actual_de:.12e} expected={expected_de:.12e}"
    );
}

#[test]
fn positivity_under_large_displacement_high_speed_flow() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let p_inf = 5_000.0;
    let t_inf = 250.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let a_inf = (gas.gamma * gas.r_gas * t_inf).sqrt();
    let u_inf = 3.0 * a_inf; // Mach 3 supersonic inflow
    let prim_inf = PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf);
    let u_cons_inf = gas.prim_to_cons(&prim_inf);

    let mesh_cfg = UniformMeshConfig {
        nx: 32,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.032, 0.008, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-4,
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho_inf,
            u: u_inf,
            v: 0.0,
            w: 0.0,
            p: p_inf,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| u_cons_inf))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.25,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::Minmod,
        ))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(DarcyForchheimerPlugin::uniform(
            DragConfig {
                viscosity: 1.8e-5,
                integration: DragIntegration::PointImplicit,
                ..Default::default()
            },
            PermeabilityLaw::Constant {
                permeability: 1e-9,
                forchheimer: 1e3,
            },
        ));
    app.add_resource(mesh_cfg);
    app.add_resource(por_cfg);
    app.add_resource(DepositionStats::default());

    // Initial porous slab spanning x in [0.010, 0.018] (8 cells wide, phi ~ 0.60).
    let pts0 = build_porous_block_points(0.010, 0.018, 0.0, 0.008, 16, 8, 0.001, 0.60);
    app.add_resource(pts0.clone());
    app.prepare();

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts0.points, &mut por, por_cfg);
    }
    init_cfd_state_intrinsic(&mut app, &gas, |_| prim_inf);

    // Develop a strong bow shock & porous compression front before displacing the solid.
    for _ in 0..40 {
        for _ in 0..3 {
            app.run();
        }
    }

    // Impose a large 6-cell downstream displacement + 20% axial compaction (x in [0.016, 0.0224]).
    let mut pts_deformed = pts0;
    for p in &mut pts_deformed.points {
        let xi = (p.pos[0] - 0.010) / 0.008;
        p.pos[0] = 0.016 + xi * 0.0064;
    }

    let cfg = RampedRedepositConfig::new(2, 10).with_max_cell_displacement(0.75);
    let report = redeposit_and_preserve_intrinsic_ramped(&mut app, pts_deformed, None, cfg);

    // Max displacement is 0.006 m = 6 cells; at 0.75 cells/substep, adaptive count >= 8.
    assert!(
        report.n_substeps_executed >= 8,
        "expected adaptive n_substeps >= 8, got {}",
        report.n_substeps_executed
    );
    assert_eq!(
        report.cfd_steps_executed,
        (report.n_substeps_executed - 1) * 10
    );
    assert!(
        report.all_positive,
        "positivity failed during large-displacement ramp: min_rho={:.3e}, min_p={:.3e}",
        report.min_intrinsic_rho,
        report.min_intrinsic_pressure
    );
    assert!(report.min_intrinsic_rho > 0.0 && report.min_intrinsic_rho.is_finite());
    assert!(report.min_intrinsic_pressure > 0.0 && report.min_intrinsic_pressure.is_finite());

    // Continue advancing 25 full SSP-RK3 steps after the ramp and verify positivity holds.
    for _ in 0..25 {
        for _ in 0..3 {
            app.run();
        }
    }
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let state = reg.expect::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let p = gas.pressure(&u_intr);
            assert!(
                u_intr.rho > 0.0 && u_intr.rho.is_finite() && p > 0.0 && p.is_finite(),
                "post-ramp cell {c} non-positive: rho={}, p={}",
                u_intr.rho,
                p
            );
        }
    }
}

#[test]
fn plugin_config_thermal_volume_and_mismatch_fallback() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.012, 0.008, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };

    let mut app = build_periodic_cfd_app(mesh_cfg, por_cfg, 0.3);
    app.add_plugins(RampedRedepositPlugin::new(RampedRedepositConfig::new(3, 2)));

    let pts0 = build_porous_block_points(0.002, 0.006, 0.002, 0.006, 4, 4, 0.001, 0.4);
    let th0 = PeriPointThermal {
        point_indices: (0..pts0.points.len()).collect(),
        temps: vec![300.0; pts0.points.len()],
    };
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts0.points, &mut por, por_cfg);
    }
    app.add_resource(pts0.clone());
    app.add_resource(th0);
    init_cfd_state_intrinsic(&mut app, &gas, |_| {
        PrimVar::new(1.2, 20.0, 0.0, 0.0, 101_325.0, 294.0)
    });

    // Target with displaced positions, slightly reduced volumes, non-zero velocities, and heated temperatures.
    let mut pts1 = pts0;
    for p in &mut pts1.points {
        p.pos[0] += 0.003;
        p.vel = [1.5, -0.5, 0.0];
        p.volume *= 0.9;
    }
    let th1 = PeriPointThermal {
        point_indices: (0..pts1.points.len()).collect(),
        temps: (0..pts1.points.len())
            .map(|i| 400.0 + 10.0 * i as f64)
            .collect(),
    };

    let rep = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut app,
        pts1.clone(),
        Some(th1.clone()),
    );
    assert_eq!(rep.n_substeps_executed, 3);
    assert_eq!(rep.cfd_steps_executed, 4);
    assert!(rep.all_positive);

    // Verify stored plugin report matches returned report and final points/thermal match targets exactly.
    {
        let stored = *app.get_resource_ref::<RampedRedepositReport>().unwrap();
        assert_eq!(stored.n_substeps_executed, rep.n_substeps_executed);
        assert_eq!(stored.cfd_steps_executed, rep.cfd_steps_executed);
        let cur_pts = app.get_resource_ref::<PeriPointSet>().unwrap();
        assert_eq!(cur_pts.points, pts1.points);
        let cur_th = app.get_resource_ref::<PeriPointThermal>().unwrap();
        assert_eq!(cur_th.temps, th1.temps);
    }

    // Point-count mismatch (e.g. removed points) must gracefully fall back to 1 substep, 0 CFD steps.
    let mut pts_short = pts1;
    pts_short.points.truncate(8);
    let rep_fb = redeposit_and_preserve_intrinsic_ramped_with_config(&mut app, pts_short, None);
    assert_eq!(rep_fb.n_substeps_executed, 1);
    assert_eq!(rep_fb.cfd_steps_executed, 0);
    assert!(rep_fb.all_positive);
}

#[test]
fn rescale_helper_respects_eps_floor() {
    let _mpi = mpi_test_guard();
    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 2,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.004, 0.002, 0.001],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let n = mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![ConsVar::new(1.0, 2.0, 3.0, 4.0, 5.0); n],
        u0: vec![ConsVar::default(); n],
        rhs: vec![ConsVar::default(); n],
    };
    let old_eps = vec![0.5; n];
    let mut new_eps = vec![0.25; n];
    // Force one interior cell below floor to verify clamping.
    let c0 = mesh.idx_raw(1, 1, 1);
    new_eps[c0] = 0.0;

    let max_delta =
        rescale_conserved_preserve_intrinsic(&mesh, &mut state, &old_eps, &new_eps, 1e-6);
    assert!((max_delta - (0.5 - 1e-6)).abs() < 1e-12);

    // Clamped cell rescaled by 1e-6 / 0.5 = 2e-6.
    assert!((state.u[c0].rho - 2e-6).abs() < 1e-18);
    // Other owned cell rescaled by 0.25 / 0.5 = 0.5.
    let c1 = mesh.idx_raw(2, 1, 1);
    assert!((state.u[c1].rho - 0.5).abs() < 1e-15);
    assert!((state.u[c1].rho_e - 2.5).abs() < 1e-15);
    // Ghost cell untouched.
    let c_ghost = mesh.idx_raw(0, 0, 0);
    assert_eq!(state.u[c_ghost].rho, 1.0);
}
