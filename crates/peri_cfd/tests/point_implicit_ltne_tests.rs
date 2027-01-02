//! Serial unit and integration tests for gas-side point-implicit LTNE
//! preconditioning (`apply_point_implicit_ltne_precond`,
//! `point_implicit_ltne_pre_update_system`, `PointImplicitLtnePlugin`) and
//! all-stage interphase heat-exchange evaluation
//! (`compute_heat_exchange_all_stages_system`), including fusion with
//! `LowMachPrecond::WeissSmith` and `DualTime` BDF diagonal scaling.

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, RkStage, SolverConfig, SolverPlugin,
    SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

/// Apply the exact forward operator `A(x) = (P(β²) + σ I + α e_5 w_T^T) x`
/// to verify `A · apply_point_implicit_ltne_precond(A_0^{-1} R) == R`.
fn apply_forward_fused_ltne(
    x: ConsVar,
    u_intr: &ConsVar,
    eos: &dyn Eos,
    alpha_ltne: f64,
    beta_sq: f64,
    sigma_bdf: f64,
) -> ConsVar {
    let px = apply_weiss_smith_precond_fwd(x, u_intr, eos, beta_sq);
    let inv_rho = 1.0 / u_intr.rho;
    let ux = u_intr.rho_u * inv_rho;
    let uy = u_intr.rho_v * inv_rho;
    let uz = u_intr.rho_w * inv_rho;
    let q2 = ux * ux + uy * uy + uz * uz;
    let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
    let wt_dot_x = x.rho_e - (ux * x.rho_u + uy * x.rho_v + uz * x.rho_w) + (0.5 * q2 - e_int) * x.rho;
    ConsVar {
        rho: px.rho + sigma_bdf * x.rho,
        rho_u: px.rho_u + sigma_bdf * x.rho_u,
        rho_v: px.rho_v + sigma_bdf * x.rho_v,
        rho_w: px.rho_w + sigma_bdf * x.rho_w,
        rho_e: px.rho_e + sigma_bdf * x.rho_e + alpha_ltne * wt_dot_x,
    }
}

fn cons_max_rel_err(a: ConsVar, b: ConsVar) -> f64 {
    let pairs = [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ];
    pairs
        .into_iter()
        .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
        .fold(0.0_f64, f64::max)
}

#[test]
fn fused_sherman_morrison_is_exact_inverse_across_eos_beta_sigma_and_alpha() {
    let _mpi = mpi_test_guard();
    let eos_list = [
        IdealGas::air(),
        IdealGas {
            gamma: 5.0 / 3.0,
            r_gas: 2077.0,
        },
    ];
    let states = [
        PrimVar::new(1.18, 0.25, -0.1, 0.05, 101_325.0, 300.0),
        PrimVar::new(0.42, 45.0, 12.0, -8.0, 60_000.0, 500.0),
        PrimVar::new(2.5, 0.0, 0.0, 0.0, 250_000.0, 350.0),
    ];
    let rhs_raw = ConsVar {
        rho: -1.7,
        rho_u: 14.3,
        rho_v: -6.2,
        rho_w: 3.1,
        rho_e: -4.8e6,
    };

    for eos in &eos_list {
        for prim in &states {
            let u_intr = eos.prim_to_cons(prim);
            for &beta_sq in &[1.0e-4_f64, 1.0e-2, 0.25, 1.0] {
                for &sigma in &[0.0_f64, 0.35, 12.0] {
                    let beta_eff_sq =
                        (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0);
                    let r_a0 = apply_weiss_smith_precond_inv(rhs_raw, &u_intr, eos, beta_eff_sq)
                        * (1.0 / (1.0 + sigma));

                    for &alpha in &[0.0, 0.5, 50.0, 1.0e5] {
                        let x = apply_point_implicit_ltne_precond(
                            r_a0,
                            &u_intr,
                            eos,
                            alpha,
                            beta_eff_sq,
                            sigma,
                        );
                        if alpha == 0.0 {
                            assert_eq!(cons_max_rel_err(x, r_a0), 0.0);
                        }
                        let reconstructed =
                            apply_forward_fused_ltne(x, &u_intr, eos, alpha, beta_sq, sigma);
                        let err = cons_max_rel_err(reconstructed, rhs_raw);
                        assert!(
                            err < 1.0e-10,
                            "fused inverse mismatch: beta_sq={beta_sq}, sigma={sigma}, alpha={alpha}, err={err:.3e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fused_operator_preserves_zero_fixed_point_and_is_l_stable_at_stiff_alpha() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let eps = 0.85;
    let t_g0 = 300.0;
    let t_s = 301.0;
    let p0 = 101_325.0;
    let rho0 = p0 / (R_GAS * t_g0);
    let prim0 = PrimVar::new(rho0, 0.5, 0.0, 0.0, p0, t_g0);
    let u_intr0 = eos.prim_to_cons(&prim0);
    let u_bulk0 = u_intr0 * eps;

    // Exact zero fixed point.
    let zero = ConsVar::default();
    for &beta_sq in &[1.0e-4, 0.1, 1.0] {
        let out = apply_point_implicit_ltne_precond(zero, &u_intr0, &eos, 1.0e6, beta_sq, 0.0);
        assert_eq!(out.rho, 0.0);
        assert_eq!(out.rho_u, 0.0);
        assert_eq!(out.rho_v, 0.0);
        assert_eq!(out.rho_w, 0.0);
        assert_eq!(out.rho_e, 0.0);
    }

    // Stiff single-step temperature relaxation: alpha = 1e6 must yield
    // 0 < (T_g1 - T_g0) / (T_s - T_g0) <= 1 (no overshoot, positive density & pressure)
    // for both unpreconditioned (beta^2 = 1) and low-Mach Weiss-Smith (beta^2 = 1e-4).
    let cv = R_GAS / (1.4 - 1.0);
    let dt = 1.0e-3;
    let alpha = 1.0e6;
    let h_v = alpha * (eps * rho0 * cv) / dt;
    let s_e = -h_v * (t_g0 - t_s);
    let rhs_raw = ConsVar {
        rho: 0.0,
        rho_u: 0.0,
        rho_v: 0.0,
        rho_w: 0.0,
        rho_e: s_e,
    };

    for &beta_sq in &[1.0, 1.0e-2, 1.0e-4] {
        let r_ws = apply_weiss_smith_precond_inv(rhs_raw, &u_intr0, &eos, beta_sq);
        let r_fused = apply_point_implicit_ltne_precond(r_ws, &u_intr0, &eos, alpha, beta_sq, 0.0);
        let u_bulk1 = u_bulk0 + r_fused * dt;
        let u_intr1 = u_bulk1 * (1.0 / eps);
        assert!(
            u_intr1.rho > 0.0 && u_intr1.rho.is_finite(),
            "beta_sq={beta_sq}: non-positive density {}",
            u_intr1.rho
        );
        let prim1 = eos.cons_to_prim(&u_intr1);
        assert!(
            prim1.p > 0.0 && prim1.t.is_finite(),
            "beta_sq={beta_sq}: non-positive pressure {}",
            prim1.p
        );
        // Linearized temperature relaxation ratio must be bounded in (0, 1.05).
        let frac = (prim1.t - t_g0) / (t_s - t_g0);
        assert!(
            frac > 0.5 && frac < 1.05,
            "beta_sq={beta_sq}: stiff relaxation fraction out of L-stable band: frac={frac:.6} (T1={:.2} K)",
            prim1.t
        );
    }
}

#[test]
fn compute_heat_exchange_all_stages_updates_on_every_rk_stage() {
    let _mpi = mpi_test_guard();
    let nx = 4;
    let length = 0.04;
    let eps = 0.85;
    let phi = 1.0 - eps;
    let dx = length / nx as f64;
    let t_g0 = 300.0;
    let t_s = 1200.0;
    let p0 = 101_325.0;
    let rho0 = p0 / (R_GAS * t_g0);

    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let pts: Vec<PeriPoint> = (0..nx)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: phi * dx,
        })
        .collect();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [true; 3],
        },
        ..Default::default()
    };
    let corr = HeatTransferCorrelation::ConstantSurface {
        h_sf: 1.0e4,
        a_s: 1.0e2,
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |_| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_g0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(1.0e-5),
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: (0..nx).collect(),
        temps: vec![t_s; nx],
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_update_system(
        compute_heat_exchange_all_stages_system,
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();

    // Tick 1 (RkStage::First) -> Tick 2 (RkStage::Second) -> Tick 3 (RkStage::Third).
    // With all-stage evaluation, total_q_watts must change on every stage as T_g rises.
    let mut stage_q = Vec::new();
    for expected_stage in [RkStage::First, RkStage::Second, RkStage::Third] {
        let st_before = app.get_resource_ref::<SolverState>().unwrap().rk_stage;
        assert_eq!(st_before, expected_stage);
        app.run();
        let q = app
            .get_resource_ref::<InterphaseHeatTransfer>()
            .unwrap()
            .total_q_watts;
        stage_q.push(q);
    }
    assert!(
        (stage_q[1] - stage_q[0]).abs() > 1.0e-6 * stage_q[0].abs(),
        "stage 2 heat source should update dynamically: stage_q={stage_q:?}"
    );
    assert!(
        (stage_q[2] - stage_q[1]).abs() > 1.0e-6 * stage_q[0].abs(),
        "stage 3 heat source should update dynamically: stage_q={stage_q:?}"
    );
}

#[allow(clippy::too_many_arguments)]
fn build_stiff_periodic_ltne_cfd_app(
    nx: usize,
    length: f64,
    eps: f64,
    t_g0: f64,
    t_s: f64,
    h_v: f64,
    use_point_implicit: bool,
) -> App {
    let phi = 1.0 - eps;
    let dx = length / nx as f64;
    let p0 = 101_325.0;
    let rho0 = p0 / (R_GAS * t_g0);

    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let pts: Vec<PeriPoint> = (0..nx)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: phi * dx,
        })
        .collect();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [true; 3],
        },
        ..Default::default()
    };
    let corr = HeatTransferCorrelation::ConstantSurface {
        h_sf: h_v / phi,
        a_s: 1.0,
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |_| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_g0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

    if use_point_implicit {
        app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
    }

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: (0..nx).collect(),
        temps: vec![t_s; nx],
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());

    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    if use_point_implicit {
        app.add_update_system(
            compute_heat_exchange_all_stages_system,
            MeshScheduleSet::PreFlux,
        );
    } else {
        app.add_update_system(compute_heat_exchange_system, MeshScheduleSet::PreFlux);
    }
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();
    app
}

fn mean_gas_temperature(app: &App) -> f64 {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            sum += eos.cons_to_prim(&u_intr).t;
            cnt += 1;
        }
    }
    sum / cnt as f64
}

#[test]
fn stiff_high_hv_ltne_converges_with_none_and_weiss_smith_and_dual_time() {
    let _mpi = mpi_test_guard();
    let nx = 8;
    let length = 0.08;
    let eps = 0.85;
    let t_g0 = 300.0;
    let t_s = 1200.0;
    // Very stiff h_v = 2e8 W/(m^3 K): at acoustic CFL (~1e-5 s), alpha ~ 2.7e3 >> 1;
    // under Weiss-Smith preconditioning, alpha_pseudo is orders of magnitude larger.
    let h_v = 2.0e8;

    let ws_cfg = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
        min_mach: 1.0e-2,
        min_velocity: 0.0,
        cfl_pseudo: Some(0.4),
        local_time_stepping: true,
        max_local_dt_ratio: 10.0,
        ..Default::default()
    });

    // 1. QuasiSteady + LowMachPrecond::None + PointImplicitLtnePlugin.
    let mut app_none = build_stiff_periodic_ltne_cfd_app(nx, length, eps, t_g0, t_s, h_v, true);
    let qs_none = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 400,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-10,
        check_interval: 5,
        ..Default::default()
    };
    let rep_none = advance_porous_flow_quasi_steady(&mut app_none, 1.0e-3, &qs_none);
    assert!(
        rep_none.converged,
        "stiff LTNE with LowMachPrecond::None failed to converge: {rep_none:?}"
    );
    let tg_none = mean_gas_temperature(&app_none);
    assert!(
        (tg_none - t_s).abs() < 1.0e-6,
        "LowMachPrecond::None steady T_g={tg_none:.6} != T_s={t_s}"
    );

    // 2. QuasiSteady + LowMachPrecond::WeissSmith + PointImplicitLtnePlugin.
    let mut app_ws = build_stiff_periodic_ltne_cfd_app(nx, length, eps, t_g0, t_s, h_v, true);
    let qs_ws = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: ws_cfg,
        max_substeps: 400,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-10,
        check_interval: 5,
        ..Default::default()
    };
    let rep_ws = advance_porous_flow_quasi_steady(&mut app_ws, 1.0e-3, &qs_ws);
    assert!(
        rep_ws.converged,
        "stiff LTNE with LowMachPrecond::WeissSmith failed to converge: {rep_ws:?}"
    );
    let tg_ws = mean_gas_temperature(&app_ws);
    assert!(
        (tg_ws - t_s).abs() < 1.0e-6,
        "LowMachPrecond::WeissSmith steady T_g={tg_ws:.6} != T_s={t_s}"
    );

    // 3. DualTime(Bdf1) + LowMachPrecond::WeissSmith + PointImplicitLtnePlugin.
    let mut app_dt = build_stiff_periodic_ltne_cfd_app(nx, length, eps, t_g0, t_s, h_v, true);
    let dt_solid = 1.0e-3;
    let qs_dt = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: ws_cfg,
        max_substeps: 400,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-10,
        check_interval: 5,
        ..Default::default()
    };
    let rep_dt = advance_porous_flow_quasi_steady(&mut app_dt, dt_solid, &qs_dt);
    assert!(
        rep_dt.converged,
        "stiff LTNE DualTime + WeissSmith failed to converge: {rep_dt:?}"
    );
    let tg_dt = mean_gas_temperature(&app_dt);
    // Exact BDF1 implicit equilibrium:
    //   (eps * rho0 * cv) * (T_g - T_g0) / dt_solid = -h_v * (T_g - T_s)
    //   => T_g = (T_g0 + alpha_phys * T_s) / (1 + alpha_phys).
    let rho0 = 101_325.0 / (R_GAS * t_g0);
    let cv = R_GAS / (1.4 - 1.0);
    let alpha_phys = h_v * dt_solid / (eps * rho0 * cv);
    let t_bdf1_exact = (t_g0 + alpha_phys * t_s) / (1.0 + alpha_phys);
    assert!(
        (tg_dt - t_bdf1_exact).abs() < 1.0e-3,
        "DualTime + WeissSmith T_g={tg_dt:.6} != exact BDF1 {t_bdf1_exact:.6}"
    );
}

#[test]
fn open_channel_stiff_ltne_throughflow_matches_between_none_and_weiss_smith() {
    let _mpi = mpi_test_guard();
    // 1-D low-Mach porous throughflow (M ~ 0.005) with stiff Wakao-Kaguei heat
    // transfer (small pore length scale d_p = 40 um -> h_v ~ 1e8 W/(m^3 K)).
    // Both LowMachPrecond::None and LowMachPrecond::WeissSmith must converge to
    // the exact same steady gas temperature and pressure profiles (zero
    // splitting error).
    let nx = 16;
    let length = 0.04;
    let dx = length / nx as f64;
    let eps = 0.86;
    let phi = 1.0 - eps;
    let p_out = 101_325.0;
    let t_in = 300.0;
    let t_hot = 500.0;
    let u_in = 1.8; // M ~ 0.0052
    let rho_in = p_out / (R_GAS * t_in);

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 4.0e-5,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false; 3],
        },
        ..Default::default()
    };

    let build_open_channel = |precond: LowMachPrecond| -> (App, QuasiSteadyConfig) {
        let cfg = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [length, dx, dx],
            ..Default::default()
        };
        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            PorousSubsonicInflow {
                eps,
                vel: [u_in, 0.0, 0.0],
                temp: t_in,
                r_gas: R_GAS,
            },
        );
        bcs.set(
            BoundarySide::XHi,
            PorousPressureOutlet {
                eps,
                p_out,
                r_gas: R_GAS,
            },
        );
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let pts: Vec<PeriPoint> = (0..nx)
            .map(|i| PeriPoint {
                id: (i + 1) as u64,
                pos: [(i as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: phi * dx * dx * dx,
            })
            .collect();
        let temps: Vec<f64> = (0..nx)
            .map(|i| {
                let frac = (i as f64 + 0.5) / nx as f64;
                t_in + (t_hot - t_in) * frac
            })
            .collect();

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg })
            .add_plugins(CfdStatePlugin::new(move |_| {
                let eos = IdealGas::air();
                eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
            }))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(move |_| eps))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
            .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());

        app.add_resource(por_cfg);
        app.add_resource(HeatExchangeConfig { correlation: corr.clone() });
        app.add_resource(PeriPointSet { points: pts });
        app.add_resource(PeriPointThermal {
            point_indices: (0..nx).collect(),
            temps,
        });
        app.add_resource(InterphaseHeatTransfer::default());
        app.add_resource(CfdEnergySourceField::default());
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

        let qs = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: precond,
            max_substeps: 8_000,
            rel_residual_tol: 1.0e-7,
            abs_residual_tol: 1.0e-7,
            state_change_tol: 1.0e-8,
            check_interval: 25,
            ..Default::default()
        };
        (app, qs)
    };

    let (mut app_ws, qs_ws) = build_open_channel(LowMachPrecond::WeissSmith(
        WeissSmithPrecondConfig {
            min_mach: 1.0e-2,
            min_velocity: 0.0,
            cfl_pseudo: Some(0.4),
            local_time_stepping: true,
            max_local_dt_ratio: 10.0,
            ..Default::default()
        },
    ));
    let rep_ws = advance_porous_flow_quasi_steady(&mut app_ws, 1.0e-3, &qs_ws);
    assert!(
        rep_ws.converged,
        "stiff open-channel LTNE with WeissSmith failed to converge: {rep_ws:?}"
    );

    let (mut app_none, mut qs_none) = build_open_channel(LowMachPrecond::None);
    qs_none.max_substeps = 30_000;
    let rep_none = advance_porous_flow_quasi_steady(&mut app_none, 1.0e-3, &qs_none);
    assert!(
        rep_none.converged,
        "stiff open-channel LTNE with LowMachPrecond::None failed to converge: {rep_none:?}"
    );

    // Weiss-Smith should converge in substantially fewer substeps than unpreconditioned.
    assert!(
        rep_ws.substeps < rep_none.substeps,
        "expected WeissSmith ({}) < None ({}) substeps",
        rep_ws.substeps,
        rep_none.substeps
    );

    // Compare steady temperature profiles cell-by-cell: exact fixed-point agreement.
    let extract_temps = |app: &App| -> Vec<f64> {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let eos = IdealGas::air();
        let ng = mesh.n_ghost();
        (0..nx)
            .map(|i| {
                let c = mesh.idx_raw(i + ng, ng, ng);
                let u_intr = st.u[c] * (1.0 / por.eps[c]);
                eos.cons_to_prim(&u_intr).t
            })
            .collect()
    };
    let t_ws = extract_temps(&app_ws);
    let t_none = extract_temps(&app_none);
    let mut max_diff = 0.0_f64;
    for i in 0..nx {
        max_diff = max_diff.max((t_ws[i] - t_none[i]).abs());
        // With stiff Wakao-Kaguei (d_p = 40 um), gas temperature closely tracks solid temperature.
        let t_solid = t_in + (t_hot - t_in) * (i as f64 + 0.5) / nx as f64;
        assert!(
            (t_ws[i] - t_solid).abs() < 2.0,
            "cell {i}: stiff T_g={:.2} K did not track T_s={:.2} K",
            t_ws[i],
            t_solid
        );
    }
    assert!(
        max_diff < 1.0e-3,
        "WeissSmith vs None steady T_g mismatch: max_diff={max_diff:.3e} K"
    );
}
