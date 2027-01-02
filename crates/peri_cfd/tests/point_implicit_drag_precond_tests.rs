//! Serial unit and integration tests for cell-local point-implicit
//! Darcy–Forchheimer momentum preconditioning (`apply_point_implicit_drag_precond`,
//! `point_implicit_drag_pre_update_system`, `DragPrecondLaw`,
//! `PointImplicitDragPrecondPlugin`), including:
//!
//! 1. Exact algebraic properties (identity limit, zero fixed point, exact
//!    preservation of `rhs.rho` and `w_T^T rhs`, and exact composition with
//!    Weiss–Smith + BDF + LTNE preconditioning).
//! 2. Unconditional drag L-stability for linear Darcy and nonlinear
//!    Darcy–Forchheimer laws under uniform and local time stepping (`lts`).
//! 3. `dt_pseudo`-independence of steady-state (`QuasiSteady`) and dual-time
//!    (`DualTime`) fixed points in a 1-D porous-flow channel pairing
//!    `LowMachPrecond::WeissSmith` (with local time stepping) +
//!    `PointImplicitLtnePlugin` + `PointImplicitDragPrecondPlugin` +
//!    `DragIntegration::Explicit` over a multi-cell Quadratic B-spline stencil.

mod common;

use cfd_boundary::{BoundaryRegistry, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn w_t_dot_rhs(u_bulk: &ConsVar, rhs: ConsVar) -> f64 {
    let inv_m = 1.0 / u_bulk.rho;
    let ux = u_bulk.rho_u * inv_m;
    let uy = u_bulk.rho_v * inv_m;
    let uz = u_bulk.rho_w * inv_m;
    let q2 = ux * ux + uy * uy + uz * uz;
    let e_int = u_bulk.rho_e * inv_m - 0.5 * q2;
    rhs.rho_e - (ux * rhs.rho_u + uy * rhs.rho_v + uz * rhs.rho_w) + (0.5 * q2 - e_int) * rhs.rho
}

fn cons_max_rel_err(a: ConsVar, b: ConsVar) -> f64 {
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
fn apply_point_implicit_drag_precond_exact_algebraic_properties() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let eps = 0.85;
    let states = [
        PrimVar::new(1.18, 0.35, -0.15, 0.08, 101_325.0, 300.0),
        PrimVar::new(0.45, 25.0, -9.0, 4.5, 65_000.0, 520.0),
        PrimVar::new(2.2, 0.0, 0.0, 0.0, 220_000.0, 350.0),
    ];
    let rhs_raw = ConsVar {
        rho: -1.4,
        rho_u: 18.5,
        rho_v: -7.3,
        rho_w: 4.1,
        rho_e: -3.2e5,
    };

    for prim in &states {
        let u_intr = eos.prim_to_cons(prim);
        let u_bulk = u_intr * eps;

        // 1. Identity at alpha_drag <= 0 and non-finite alpha_drag.
        for &bad_alpha in &[0.0, -5.0, f64::NAN, f64::INFINITY] {
            let out = apply_point_implicit_drag_precond(rhs_raw, &u_bulk, bad_alpha);
            assert_eq!(cons_max_rel_err(out, rhs_raw), 0.0);
        }

        // 2. Exact zero fixed point across extreme stiffness.
        let zero = ConsVar::default();
        for &alpha in &[0.0, 1.0, 1.0e4, 1.0e9] {
            let out = apply_point_implicit_drag_precond(zero, &u_bulk, alpha);
            assert_eq!(out.rho, 0.0);
            assert_eq!(out.rho_u, 0.0);
            assert_eq!(out.rho_v, 0.0);
            assert_eq!(out.rho_w, 0.0);
            assert_eq!(out.rho_e, 0.0);
        }

        // 3. Exact preservation of rhs.rho and w_T^T rhs for arbitrary alpha_drag.
        let wt_before = w_t_dot_rhs(&u_bulk, rhs_raw);
        for &alpha in &[1.0e-3, 1.0, 50.0, 1.0e6] {
            let out = apply_point_implicit_drag_precond(rhs_raw, &u_bulk, alpha);
            assert_eq!(out.rho, rhs_raw.rho, "continuity residual must be unchanged");
            let wt_after = w_t_dot_rhs(&u_bulk, out);
            let rel_err = (wt_after - wt_before).abs() / wt_before.abs().max(1.0);
            assert!(
                rel_err < 1.0e-13,
                "w_T^T rhs perturbed: alpha={alpha}, before={wt_before:.6e}, after={wt_after:.6e}, rel_err={rel_err:.3e}"
            );
        }

        // 4. Exact composition with Weiss-Smith + BDF + LTNE on the velocity
        //    subspace: pure momentum residual r_v = [0, v, u . v] is an exact
        //    eigenvector of Weiss-Smith and LTNE (eigenvalue 1), so applying
        //    WS + BDF -> LTNE -> Drag yields r_v / ((1 + sigma) * (1 + alpha_drag)).
        let v = [12.0, -5.0, 3.0];
        let r_vel = ConsVar {
            rho: 0.0,
            rho_u: v[0],
            rho_v: v[1],
            rho_w: v[2],
            rho_e: prim.u * v[0] + prim.v * v[1] + prim.w * v[2],
        };
        for &beta_sq in &[1.0e-4_f64, 1.0e-2, 1.0] {
            for &sigma in &[0.0_f64, 0.75, 8.0] {
                let beta_eff_sq =
                    (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0);
                let r1 = apply_weiss_smith_precond_inv(r_vel, &u_intr, &eos, beta_eff_sq)
                    * (1.0 / (1.0 + sigma));
                let r2 = apply_point_implicit_ltne_precond(
                    r1,
                    &u_intr,
                    &eos,
                    1.0e4,
                    beta_eff_sq,
                    sigma,
                );
                let alpha_drag = 250.0 / (1.0 + sigma);
                let r3 = apply_point_implicit_drag_precond(r2, &u_bulk, alpha_drag);
                let expected = r_vel * (1.0 / ((1.0 + sigma) * (1.0 + alpha_drag)));
                let err = cons_max_rel_err(r3, expected);
                assert!(
                    err < 1.0e-11,
                    "composed WS+BDF+LTNE+Drag mismatch on velocity subspace: beta_sq={beta_sq}, sigma={sigma}, err={err:.3e}"
                );
            }
        }
    }
}

#[test]
fn point_implicit_drag_precond_unconditional_l_stability_and_lts() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let eps = 0.85;
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u0 = 2.5;
    let prim0 = PrimVar::new(rho0, u0, -0.8, 0.4, p0, t0);
    let u_intr0 = eos.prim_to_cons(&prim0);
    let u_bulk0 = u_intr0 * eps;
    let m_bulk = u_bulk0.rho;
    let mu = 1.85e-5;
    let dt = 1.0e-2;
    let speed0 = (prim0.u * prim0.u + prim0.v * prim0.v + prim0.w * prim0.w).sqrt();

    // 1. Linear Darcy L-stability: single step at alpha_drag = 1e6 must damp
    //    velocity by exact 1 / (1 + alpha_drag) -> 0 with no sign reversal.
    let k_stiff = 1.0e-13;
    let law_darcy = PermeabilityLaw::Constant {
        permeability: k_stiff,
        forchheimer: 0.0,
    };
    let beta_d = law_darcy.beta_df(eps, rho0, mu, speed0);
    let alpha_darcy = dt * beta_d / m_bulk;
    assert!(
        alpha_darcy > 1.0e5,
        "test must be in stiff regime (alpha={alpha_darcy:.3e})"
    );
    let rhs_darcy = ConsVar {
        rho: 0.0,
        rho_u: -beta_d * prim0.u,
        rho_v: -beta_d * prim0.v,
        rho_w: -beta_d * prim0.w,
        rho_e: 0.0,
    };
    let rhs_prec = apply_point_implicit_drag_precond(rhs_darcy, &u_bulk0, alpha_darcy);
    let u_bulk1 = u_bulk0 + rhs_prec * dt;
    let u1_x = u_bulk1.rho_u / u_bulk1.rho;
    let ratio = u1_x / prim0.u;
    let expected_ratio = 1.0 / (1.0 + alpha_darcy);
    assert!(
        ratio > 0.0 && ratio < 1.0e-4,
        "linear Darcy not L-stable: ratio={ratio:.6e}"
    );
    assert!(
        (ratio - expected_ratio).abs() / expected_ratio < 1.0e-10,
        "linear Darcy amplification {ratio:.6e} != exact {expected_ratio:.6e}"
    );
    let prim1 = eos.cons_to_prim(&(u_bulk1 * (1.0 / eps)));
    assert!(prim1.p > 0.0 && prim1.rho > 0.0 && prim1.t.is_finite());

    // 2. Nonlinear Darcy-Forchheimer L-stability: beta_tan = beta_d + 2 beta_i |u|
    //    guarantees 0 < |u_1| < |u_0| and no sign reversal at arbitrary stiffness.
    let law_df = PermeabilityLaw::Constant {
        permeability: 1.0e-11,
        forchheimer: 1.0e7,
    };
    let (inv_k, beta_f) = law_df.inv_k_and_beta_f(eps);
    let bd = eps * eps * mu * inv_k;
    let bi = eps * eps * eps * rho0 * beta_f;
    let beta_df = bd + bi * speed0;
    let beta_tan = bd + 2.0 * bi * speed0;
    let alpha_df = dt * beta_tan / m_bulk;
    assert!(
        alpha_df > 1.0e4,
        "Forchheimer test must be stiff (alpha={alpha_df:.3e})"
    );
    let rhs_df = ConsVar {
        rho: 0.0,
        rho_u: -beta_df * prim0.u,
        rho_v: -beta_df * prim0.v,
        rho_w: -beta_df * prim0.w,
        rho_e: 0.0,
    };
    let rhs_df_prec = apply_point_implicit_drag_precond(rhs_df, &u_bulk0, alpha_df);
    let u_df1 = u_bulk0 + rhs_df_prec * dt;
    let u_df1_x = u_df1.rho_u / u_df1.rho;
    let ratio_df = u_df1_x / prim0.u;
    assert!(
        ratio_df > 0.0 && ratio_df < 1.0,
        "Darcy-Forchheimer must strictly decay without sign flip: ratio={ratio_df:.6e}"
    );

    // 3. System-level verification under Weiss-Smith + local time stepping (lts
    //    varying 100x across cells) + dual-time BDF diagonal scaling (sigma > 0).
    let nx = 4;
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.01, 0.01],
        ..Default::default()
    };
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_bulk0))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::new(
            law_df.clone(),
        ));
    app.add_resource(SolverState {
        dt,
        ..Default::default()
    });
    app.add_resource(DragConfig {
        viscosity: mu,
        integration: DragIntegration::Explicit,
        ..Default::default()
    });

    let n_total = app
        .get_resource_ref::<UniformMesh>()
        .unwrap()
        .n_cells_total();
    let lts_values = [1.0, 5.0, 25.0, 100.0];
    let dt_solid = 1.0e-1;
    let a0 = 1.5; // BDF2 leading coefficient
    let mut qs_bufs = QuasiSteadySoaBuffers {
        active_precond: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            local_time_stepping: true,
            ..Default::default()
        }),
        active_dt_solid: dt_solid,
        active_point_implicit_scale: true,
        active_alpha: [a0, -2.0, 0.5],
        has_u_n: true,
        u_n_rho: vec![m_bulk; n_total],
        local_dt_scale: vec![1.0; n_total],
        ..Default::default()
    };
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let ng = mesh.n_ghost();
        for (i, &lts) in lts_values.iter().enumerate() {
            let c = mesh.idx_raw(i + ng, ng, ng);
            qs_bufs.local_dt_scale[c] = lts;
        }
    }
    app.add_resource(qs_bufs);
    app.prepare();

    // Seed porosity and pre-drag-precond residuals (already scaled by
    // lts / (1 + sigma) as produced by dual_time_pre_update_system).
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        reg.expect_mut::<PorosityField>("PorosityField")
            .eps
            .fill(eps);
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        let ng = mesh.n_ghost();
        for (i, &lts) in lts_values.iter().enumerate() {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let sigma = a0 * (dt * lts) / dt_solid;
            state.rhs[c] = rhs_df * (lts / (1.0 + sigma));
        }
    }

    app.run();

    // Verify each cell's residual matches the exact cell-local LTS + BDF formula
    // and satisfies L-stability for its own dt_c = dt * lts.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();
        for (i, &lts) in lts_values.iter().enumerate() {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let dt_c = dt * lts;
            let sigma = a0 * dt_c / dt_solid;
            let rhs_in = rhs_df * (lts / (1.0 + sigma));
            let alpha_c = (dt_c * beta_tan / m_bulk) / (1.0 + sigma);
            let expected = apply_point_implicit_drag_precond(rhs_in, &u_bulk0, alpha_c);
            let err = cons_max_rel_err(state.rhs[c], expected);
            assert!(
                err < 1.0e-13,
                "cell {i} (lts={lts}) residual mismatch: err={err:.3e}"
            );
            // Single forward-Euler pseudo-step u_new = u + dt * rhs_prec must
            // strictly decay velocity without sign flip.
            let u_next = u_bulk0 + state.rhs[c] * dt;
            let u_next_x = u_next.rho_u / u_next.rho;
            assert!(
                u_next_x > 0.0 && u_next_x < prim0.u,
                "cell {i} (lts={lts}) violated L-stability: u_next_x={u_next_x:.6e}"
            );
        }
    }
}

#[test]
fn point_implicit_drag_pre_update_operates_standalone_without_qs_buffers() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let eps = 0.85;
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let prim0 = PrimVar::new(rho0, 1.5, 0.0, 0.0, p0, t0);
    let u_bulk0 = eos.prim_to_cons(&prim0) * eps;
    let mu = 1.85e-5;
    let dt = 1.0e-3;
    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-11,
        forchheimer: 0.0,
    };

    let cfg = UniformMeshConfig {
        nx: 2,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.02, 0.01, 0.01],
        ..Default::default()
    };
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_bulk0))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::new(
            law.clone(),
        ));
    app.add_resource(SolverState {
        dt,
        ..Default::default()
    });
    app.add_resource(DragConfig {
        viscosity: mu,
        integration: DragIntegration::Explicit,
        ..Default::default()
    });
    app.prepare();

    let rhs_in = ConsVar {
        rho: 0.0,
        rho_u: -500.0,
        rho_v: 0.0,
        rho_w: 0.0,
        rho_e: 0.0,
    };
    {
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        reg.expect_mut::<PorosityField>("PorosityField")
            .eps
            .fill(eps);
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        state.rhs.fill(rhs_in);
    }

    app.run();

    let beta_d = law.beta_df(eps, rho0, mu, 1.5);
    let alpha = dt * beta_d / u_bulk0.rho;
    let expected = apply_point_implicit_drag_precond(rhs_in, &u_bulk0, alpha);
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let ng = mesh.n_ghost();
    for i in 0..2 {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let err = cons_max_rel_err(state.rhs[c], expected);
        assert!(err < 1.0e-13, "standalone cell {i} mismatch: err={err:.3e}");
    }
}

/// Build a 1-D low-Mach porous throughflow channel with a multi-cell Quadratic
/// B-spline deposition stencil, stiff Darcy–Forchheimer drag, and stiff
/// Wakao–Kaguei LTNE, pairing `LowMachPrecond::WeissSmith` (with local time
/// stepping) + `PointImplicitLtnePlugin` + `PointImplicitDragPrecondPlugin` +
/// `DragIntegration::Explicit`.
fn build_stiff_porous_channel_app(cfl: f64) -> App {
    let nx = 8;
    let length = 0.02;
    let dx = length / nx as f64;
    let eps = 0.86;
    let phi = 1.0 - eps;
    let p_out = 101_325.0;
    let t_in = 300.0;
    let t_hot = 420.0;
    let u_in = 1.2; // M ~ 0.0035
    let rho_in = p_out / (R_GAS * t_in);
    let mu = 1.85e-5;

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
            eps: 1.0,
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        PorousPressureOutlet {
            eps: 1.0,
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    // Porous plug occupies interior cells [2..6] so porous boundaries exercise
    // the multi-cell Quadratic B-spline stencil overlap (W W^T != I).
    let pts: Vec<PeriPoint> = (2..6)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx],
            vel: [0.0; 3],
            volume: phi * dx * dx * dx,
        })
        .collect();
    let n_pts = pts.len();
    let temps: Vec<f64> = (0..n_pts)
        .map(|k| {
            let frac = (k as f64 + 0.5) / n_pts as f64;
            t_in + (t_hot - t_in) * frac
        })
        .collect();

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1.0e-6,
    };
    let perm_law = PermeabilityLaw::DaviesFibrous {
        fiber_diameter: 4.0e-5,
        forchheimer_cf: 0.25,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1.0e-12,
        integration: DragIntegration::Explicit,
    };
    let heat_corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 4.0e-5,
        mu_g: mu,
        k_g: 0.026,
        pr: 0.71,
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |_| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in))
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(DarcyForchheimerPlugin::uniform(drag_cfg, perm_law.clone()))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::new(perm_law));

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig {
        correlation: heat_corr,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: (0..n_pts).collect(),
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

    // Deposit initial porosity and rescale conserved state to preserve uniform
    // intrinsic gas state before marching.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let pts_copy = app.get_resource_ref::<PeriPointSet>().unwrap().points.clone();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts_copy, &mut por, por_cfg);
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            state.u[c] = state.u[c] * por.eps[c];
        }
    }

    app
}

fn sample_channel_profile(app: &App) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let [nx, _, _] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut p = Vec::with_capacity(nx);
    let mut u = Vec::with_capacity(nx);
    let mut t = Vec::with_capacity(nx);
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
        p.push(prim.p);
        u.push(prim.u);
        t.push(prim.t);
    }
    (p, u, t)
}

#[test]
fn steady_porous_flow_with_weiss_smith_ltne_and_drag_precond_is_dt_pseudo_independent() {
    let _mpi = mpi_test_guard();
    let ws = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
        cfl_pseudo: None,
        local_time_stepping: true,
        ..Default::default()
    });
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: ws,
        max_substeps: 12_000,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-11,
        check_interval: 25,
        ..Default::default()
    };

    let mut app_lo = build_stiff_porous_channel_app(0.20);
    let rep_lo = advance_porous_flow_quasi_steady(&mut app_lo, 1.0e-2, &qs_cfg);
    assert!(
        rep_lo.converged && !rep_lo.diverged,
        "steady channel at cfl=0.20 failed to converge: {rep_lo:?}"
    );

    let mut app_hi = build_stiff_porous_channel_app(0.45);
    let rep_hi = advance_porous_flow_quasi_steady(&mut app_hi, 1.0e-2, &qs_cfg);
    assert!(
        rep_hi.converged && !rep_hi.diverged,
        "steady channel at cfl=0.45 failed to converge: {rep_hi:?}"
    );

    let (p_lo, u_lo, t_lo) = sample_channel_profile(&app_lo);
    let (p_hi, u_hi, t_hi) = sample_channel_profile(&app_hi);

    let dp_lo = p_lo[0] - p_lo[p_lo.len() - 1];
    let dp_hi = p_hi[0] - p_hi[p_hi.len() - 1];
    assert!(
        dp_lo > 5.0,
        "expected nontrivial porous pressure drop, got dp={dp_lo:.3e} Pa"
    );
    let dp_rel_err = (dp_hi - dp_lo).abs() / dp_lo.abs();
    let max_u_rel_err = u_lo
        .iter()
        .zip(&u_hi)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0e-6))
        .fold(0.0_f64, f64::max);
    let max_t_rel_err = t_lo
        .iter()
        .zip(&t_hi)
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0_f64, f64::max);

    assert!(
        dp_rel_err < 1.0e-4,
        "steady pressure drop depends on dt_pseudo: dp(cfl=0.18)={dp_lo:.6}, dp(cfl=0.45)={dp_hi:.6}, rel_err={dp_rel_err:.3e}"
    );
    assert!(
        max_u_rel_err < 1.0e-4,
        "steady velocity profile depends on dt_pseudo: max_u_rel_err={max_u_rel_err:.3e}"
    );
    assert!(
        max_t_rel_err < 1.0e-4,
        "steady temperature profile depends on dt_pseudo: max_t_rel_err={max_t_rel_err:.3e}"
    );
}

#[test]
fn dual_time_porous_flow_with_weiss_smith_ltne_and_drag_precond_is_dt_pseudo_independent() {
    let _mpi = mpi_test_guard();
    let ws = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
        cfl_pseudo: None,
        local_time_stepping: true,
        ..Default::default()
    });
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: ws,
        max_substeps: 12_000,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-11,
        check_interval: 25,
        ..Default::default()
    };
    let dt_solid = 5.0e-3;

    let mut app_lo = build_stiff_porous_channel_app(0.20);
    let rep_lo = advance_porous_flow_quasi_steady(&mut app_lo, dt_solid, &qs_cfg);
    assert!(
        rep_lo.converged && !rep_lo.diverged,
        "DualTime channel at cfl=0.20 failed to converge: {rep_lo:?}"
    );

    let mut app_hi = build_stiff_porous_channel_app(0.45);
    let rep_hi = advance_porous_flow_quasi_steady(&mut app_hi, dt_solid, &qs_cfg);
    assert!(
        rep_hi.converged && !rep_hi.diverged,
        "DualTime channel at cfl=0.45 failed to converge: {rep_hi:?}"
    );

    let (p_lo, u_lo, t_lo) = sample_channel_profile(&app_lo);
    let (p_hi, u_hi, t_hi) = sample_channel_profile(&app_hi);

    let max_p_rel_err = p_lo
        .iter()
        .zip(&p_hi)
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0_f64, f64::max);
    let max_u_rel_err = u_lo
        .iter()
        .zip(&u_hi)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0e-6))
        .fold(0.0_f64, f64::max);
    let max_t_rel_err = t_lo
        .iter()
        .zip(&t_hi)
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0_f64, f64::max);

    assert!(
        max_p_rel_err < 1.0e-5,
        "DualTime pressure depends on dt_pseudo: max_p_rel_err={max_p_rel_err:.3e}"
    );
    assert!(
        max_u_rel_err < 1.0e-4,
        "DualTime velocity depends on dt_pseudo: max_u_rel_err={max_u_rel_err:.3e}"
    );
    assert!(
        max_t_rel_err < 1.0e-5,
        "DualTime temperature depends on dt_pseudo: max_t_rel_err={max_t_rel_err:.3e}"
    );
}
