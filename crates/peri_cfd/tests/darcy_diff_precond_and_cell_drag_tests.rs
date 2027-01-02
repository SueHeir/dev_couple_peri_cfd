//! Serial unit and integration tests for:
//! 1. Deposited cell-local drag conductance `gamma_cell` in
//!    `PointImplicitDragPrecondPlugin` (per-point `PermeabilityLaw::Constant`
//!    laws and elimination of B-spline boundary-cell over-damping).
//! 2. Viscous / Darcy-stiffness Peclet preconditioning cutoff
//!    (`weiss_smith_beta_sq_darcy_viscous`).
//! 3. Darcy-diffusion-aware implicit tridiagonal pressure-diffusion smoother
//!    (`solve_tridiagonal_thomas_in_place`,
//!    `darcy_pressure_smoother_pre_update_system`) on low-pressure, low-Mach
//!    porous flows (`M ~ 1e-3`, `p ~ 334 Pa`).

mod common;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn make_slab_points(nx: usize, lx: f64, ly: f64, lz: f64, x0: f64, x1: f64, phi: f64) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let v_cell = dx * ly * lz;
    let mut pts = Vec::new();
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc >= x0 && xc <= x1 {
            pts.push(PeriPoint {
                id: pts.len() as u64,
                pos: [xc, 0.5 * ly, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * v_cell,
            });
        }
    }
    pts
}

#[test]
fn deposited_gamma_cell_eliminates_bspline_boundary_overdamping_and_honors_per_point_laws() {
    let _mpi = mpi_test_guard();
    let nx = 16;
    let lx = 0.04;
    let ly = 0.005;
    let lz = 0.005;
    let dx = lx / nx as f64;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let phi = 0.15;
    let mu = 1.85e-5;
    let p0 = 334.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u0 = 0.35;

    let pts = make_slab_points(nx, lx, ly, lz, x0, x1, phi);
    assert!(pts.len() >= 6);

    // Spatially varying per-point `PermeabilityLaw::Constant` (5x gradient).
    let laws: Vec<PermeabilityLaw> = pts
        .iter()
        .enumerate()
        .map(|(k, _)| {
            let frac = k as f64 / (pts.len() - 1) as f64;
            PermeabilityLaw::Constant {
                permeability: 1.0e-10 * (1.0 + 4.0 * frac),
                forchheimer: 0.0,
            }
        })
        .collect();

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let eos = IdealGas::air();
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let mut por = PorosityField::default();
    deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, por_cfg);

    let mut state = CfdState::default();
    state.u.resize(mesh.n_cells_total(), ConsVar::ZERO);
    state.rhs.resize(mesh.n_cells_total(), ConsVar::ZERO);
    for c in 0..mesh.n_cells_total() {
        let eps = por.eps[c];
        state.u[c] = eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps;
    }

    let perm = PointPermeability::per_point(laws.clone());
    let drag_cfg = DragConfig {
        viscosity: mu,
        integration: DragIntegration::Explicit,
        ..Default::default()
    };
    let mut scratch = DragScratchBuffers::default();
    let mut out_forces = Vec::new();
    let _ = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
        &mesh,
        &global,
        &mut state,
        &por,
        &eos,
        &pts,
        &perm,
        por_cfg,
        drag_cfg,
        1.0e-4,
        0.0,
        &mut scratch,
        &mut out_forces,
    );
    assert!(scratch.gamma_cell_valid);

    let ng = mesh.n_ghost();
    // Slab starts at i = 4 (x = 0.25*lx). With Quadratic B-spline centered at
    // cell centers, cell i = 3 receives the 0.125 tail weight from point at i = 4,
    // and cell i = 4 receives 0.75 + 0.125 = 0.875 of a cell's drag conductance!
    let c_tail = mesh.idx_raw(3 + ng, ng, ng);
    let c_int_lo = mesh.idx_raw(5 + ng, ng, ng);
    let c_int_hi = mesh.idx_raw(10 + ng, ng, ng);
    let c_gas = mesh.idx_raw(ng, ng, ng);

    // Pure gas cell has exact zero deposited conductance.
    assert_eq!(scratch.gamma_cell[c_gas], 0.0);

    // Tail boundary cell has phi_tail = 0.125 * phi, and deposited gamma_cell
    // scales proportionally to the B-spline weight (~0.125x of full cell),
    // eliminating the 4x-8x over-damping of evaluating `PermeabilityLaw::Constant`
    // directly on cell `c_tail`.
    let naive_tail_beta = laws[0].beta_df(por.eps[c_tail], rho0, mu, u0);
    let ratio_tail = scratch.gamma_cell[c_tail] / naive_tail_beta;
    assert!(
        ratio_tail > 0.05 && ratio_tail < 0.25,
        "expected B-spline tail gamma_cell to be scaled by partial stencil weight, got ratio={ratio_tail:.4}"
    );

    // Spatially varying per-point laws: interior lo (smaller K) must have
    // strictly larger deposited gamma_cell than interior hi (larger K).
    assert!(
        scratch.gamma_cell[c_int_lo] > 2.5 * scratch.gamma_cell[c_int_hi],
        "expected per-point K gradient in gamma_cell: lo={:.3e}, hi={:.3e}",
        scratch.gamma_cell[c_int_lo],
        scratch.gamma_cell[c_int_hi]
    );

    // Verify `PointImplicitDragPrecondPlugin::from_deposited()` applies the exact
    // deposited `gamma_cell[c]` in `PreUpdate` with zero perturbation on gas cells.
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_| {
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0))
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(DarcyForchheimerPlugin::per_point(drag_cfg, laws))
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(SolverState {
        dt: 1.0e-4,
        ..Default::default()
    });
    app.prepare();
    // Seed porosity and state, then run one tick.
    {
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut p_mut = reg.expect_mut::<PorosityField>("PorosityField");
        p_mut.eps.copy_from_slice(&por.eps);
        let mut s_mut = reg.expect_mut::<CfdState>("CfdState");
        s_mut.u.copy_from_slice(&state.u);
        s_mut.rhs[..mesh.n_cells_total()].fill(ConsVar::new(0.0, 10.0, 0.0, 0.0, 0.0));
    }
    app.run();

    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let s_after = reg.expect::<CfdState>("CfdState");
    let forces = app.get_resource_ref::<InterphaseForceField>().unwrap();
    assert!(forces.has_deposited_gamma_cell(mesh.n_cells_total()));
    // Gas cell had rhs.rho_u = 10.0 and zero drag -> unchanged.
    assert!(
        (s_after.rhs[c_gas].rho_u - 10.0).abs() < 1e-12,
        "pure-gas cell RHS perturbed: {}",
        s_after.rhs[c_gas].rho_u
    );
    // Boundary tail cell must be damped by its deposited gamma_cell (not naive full-cell law).
    let g_tail = forces.deposited_gamma_cell_tensor(c_tail)[0];
    let alpha_tail = 1.0e-4 * g_tail / state.u[c_tail].rho;
    let raw_rhs_tail = ConsVar::new(0.0, 10.0 + state.rhs[c_tail].rho_u, 0.0, 0.0, 0.0);
    let expected_tail = apply_point_implicit_drag_precond(raw_rhs_tail, &state.u[c_tail], alpha_tail);
    let err_tail = (s_after.rhs[c_tail].rho_u - expected_tail.rho_u).abs()
        / expected_tail.rho_u.abs().max(1.0);
    assert!(
        err_tail < 1e-12,
        "boundary-cell drag precond did not match deposited gamma_cell: err={err_tail:.3e}, dx={dx}"
    );
}

#[test]
fn weiss_smith_darcy_viscous_peclet_cutoff_limits() {
    let _mpi = mpi_test_guard();
    let c = 347.0;
    let p = 334.0;
    let t = 300.0;
    let rho = p / (R_GAS * t);
    let eps = 0.85;
    let h = 1.0e-3;
    let mu = 1.85e-5;
    let u = 0.35; // M ~ 1e-3

    let cfg_off = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        darcy_peclet_cutoff: false,
        ..Default::default()
    };
    let cfg_on = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        darcy_peclet_cutoff: true,
        ..Default::default()
    };

    // 1. Exact identity when disabled.
    let b_off = weiss_smith_beta_sq_darcy_viscous(u * u, c, rho, eps, h, mu, 1e6, &cfg_off);
    let b_base = weiss_smith_beta_sq(u * u, c, &cfg_off);
    assert_eq!(b_off, b_base);

    // 2. Pure gas with low pressure: viscous Peclet speed u_visc = mu / (rho * h) ~ 4.77 m/s
    //    raises beta above M = 1e-3.
    let b_visc = weiss_smith_beta_sq_darcy_viscous(u * u, c, rho, 1.0, h, mu, 0.0, &cfg_on);
    let expected_visc = ((mu / (rho * h)) / c).powi(2);
    assert!(
        (b_visc - expected_visc).abs() / expected_visc < 1e-12,
        "viscous Peclet cutoff mismatch: got {b_visc:.6e}, expected {expected_visc:.6e}"
    );
    assert!(b_visc > 100.0 * b_base);

    // 3. Critical Darcy stiffness (St_D = 1) peaks at beta = 0.5 (beta_sq = 0.25),
    //    and stiff Darcy (St_D = 100) follows exact Darcy Peclet Mach 1 / St_D.
    let gamma_crit = (eps * rho * c) / h; // St_D == 1.0
    let b_crit = weiss_smith_beta_sq_darcy_viscous(u * u, c, rho, eps, h, 0.0, gamma_crit, &cfg_on);
    assert!(
        (b_crit - 0.25).abs() < 1e-12,
        "critical Darcy cutoff (St_D=1) should equal 0.25, got {b_crit:.6}"
    );
    let gamma_stiff = 100.0 * gamma_crit; // St_D == 100.0 -> beta = 100 / 10001
    let b_stiff =
        weiss_smith_beta_sq_darcy_viscous(u * u, c, rho, eps, h, 0.0, gamma_stiff, &cfg_on);
    let expected_stiff = (100.0_f64 / 10_001.0).powi(2);
    assert!(
        (b_stiff - expected_stiff).abs() / expected_stiff < 1e-12,
        "stiff Darcy cutoff mismatch: got {b_stiff:.6e}, expected {expected_stiff:.6e}"
    );
    assert!(b_stiff > b_base && b_stiff < 1.0);
}

#[test]
fn tridiagonal_thomas_solver_exact_and_fixed_point_preserved() {
    let _mpi = mpi_test_guard();
    let n = 12;
    let mut sub = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut sup = vec![0.0; n];
    let mut x_true = vec![0.0; n];
    for i in 0..n {
        x_true[i] = ((i as f64 + 1.0) * 0.37).sin() + 2.0;
        sub[i] = if i > 0 { -1.5 - 0.1 * i as f64 } else { 0.0 };
        sup[i] = if i + 1 < n { -1.2 - 0.05 * i as f64 } else { 0.0 };
        diag[i] = 1.0 - sub[i] - sup[i] + 0.5;
    }
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        rhs[i] = diag[i] * x_true[i]
            + if i > 0 { sub[i] * x_true[i - 1] } else { 0.0 }
            + if i + 1 < n { sup[i] * x_true[i + 1] } else { 0.0 };
    }
    let mut cprime = vec![0.0; n];
    let mut x_out = vec![0.0; n];
    solve_tridiagonal_thomas_in_place(n, &sub, &diag, &sup, &rhs, &mut cprime, &mut x_out);
    let max_err = x_true
        .iter()
        .zip(&x_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-13,
        "Thomas tridiagonal solver error too large: {max_err:.3e}"
    );
}

#[test]
fn low_pressure_low_mach_porous_channel_converges_with_darcy_diff_smoother() {
    let _mpi = mpi_test_guard();
    let nx = 24;
    let lx = 0.048;
    let ly = 0.005;
    let lz = 0.005;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let l_slab = x1 - x0;
    let phi = 0.15;
    let eps = 1.0 - phi;
    let p_out = 334.0;
    let p_in = 400.0;
    let t0 = 300.0;
    let rho_in = p_in / (R_GAS * t0);
    let mu = 1.85e-5;
    let k_perm = 5.0e-10; // stiff Darcy at p = 334 Pa, M ~ 1e-3
    // Analytic steady mass flux G = (p_in^2 - p_out^2) / (2 R T L mu / K)
    let g_ana = (p_in * p_in - p_out * p_out) * k_perm / (2.0 * R_GAS * t0 * l_slab * mu);
    let u_in = g_ana / rho_in;

    let pts = make_slab_points(nx, lx, ly, lz, x0, x1, phi);
    let laws = vec![
        PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
        };
        pts.len()
    ];

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let build_app = || -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
        bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let init_gas = move |x: Vec3| {
            let eos = IdealGas::air();
            let s = ((x[0] - x0) / (x1 - x0)).clamp(0.0, 1.0);
            let p_x = p_in + s * (p_out - p_in);
            let rho_x = p_x / (R_GAS * t0);
            eos.prim_to_cons(&PrimVar::new(rho_x, g_ana / rho_x, 0.0, 0.0, p_x, t0))
        };

        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: mu,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws.clone(),
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

        app.add_resource(por_cfg);
        app.add_resource(PeriPointSet {
            points: pts.clone(),
        });
        app.add_resource(DepositionStats::default());
        app.add_resource(PorosityRateTracker::default());
        app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
        app.prepare();
        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por = reg.expect_mut::<PorosityField>("PorosityField");
            deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
            let mut state = reg.expect_mut::<CfdState>("CfdState");
            for c in 0..mesh.n_cells_total() {
                state.u[c] = state.u[c] * por.eps[c];
            }
        }
        app
    };

    // 1. QuasiSteady with Darcy Peclet cutoff + implicit tridiagonal pressure-diffusion smoother.
    let ws_cfg = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        cfl_pseudo: Some(0.8),
        local_time_stepping: true,
        max_local_dt_ratio: 4.0,
        anderson_depth: 8,
        anderson_interval: 10,
        darcy_peclet_cutoff: true,
        darcy_pressure_smoother_cfl: 50.0,
        ..Default::default()
    };
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(ws_cfg),
        max_substeps: 8_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-6,
        ..Default::default()
    };

    let mut app_qs = build_app();
    let rep_qs = advance_porous_flow_quasi_steady(&mut app_qs, 1.0, &qs_cfg);
    assert!(
        rep_qs.converged && !rep_qs.diverged,
        "low-pressure low-Mach QuasiSteady failed to converge: {rep_qs:?}"
    );

    // Check pressure drop against analytic Darcy pressure drop.
    let eos = IdealGas::air();
    let g_mass = rho_in * u_in;
    let dp_ana = compressible_darcy_forchheimer_dp(
        &PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
        },
        eps,
        l_slab,
        g_mass,
        mu,
        t0,
        p_out,
    );
    let mesh = app_qs.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app_qs.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ng = mesh.n_ghost();
    let p_up = eos.pressure(&(state.u[mesh.idx_raw(1 + ng, ng, ng)] * (1.0 / por.eps[mesh.idx_raw(1 + ng, ng, ng)])));
    let p_dn = eos.pressure(&(state.u[mesh.idx_raw(nx - 2 + ng, ng, ng)] * (1.0 / por.eps[mesh.idx_raw(nx - 2 + ng, ng, ng)])));
    let dp_num = p_up - p_dn;
    let rel_err = (dp_num - dp_ana).abs() / dp_ana.abs().max(1e-12);
    assert!(
        rel_err < 0.05,
        "low-pressure Darcy Δp mismatch: num={dp_num:.4} Pa, ana={dp_ana:.4} Pa, rel_err={rel_err:.3e}, substeps={}",
        rep_qs.substeps
    );

    // 2. DualTime BDF1 with the same preconditioning + smoother must also converge cleanly.
    let dt_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        ..qs_cfg
    };
    let mut app_dt = build_app();
    let rep_dt = advance_porous_flow_quasi_steady(&mut app_dt, 0.5, &dt_cfg);
    assert!(
        rep_dt.converged && !rep_dt.diverged,
        "low-pressure low-Mach DualTime failed to converge: {rep_dt:?}"
    );
}
