//! Regression tests for `DragIntegration::PointImplicit` multi-cell stencil
//! accuracy and `dt_pseudo`-invariance when `W W^T != I` (Quadratic B-spline
//! and Trilinear overlapping compacted planes and porous-to-pure-gas boundaries).
//!
//! Verifies:
//! 1. Zero `O(dt * beta / rho)` steady-state fixed-point bias across 8 decades
//!    of `dt` (`dt * beta / m` up to `> 1e6`) for both linear Darcy and
//!    nonlinear Darcy–Forchheimer laws on overlapping compacted Quadratic
//!    B-spline planes (`W W^T != I`), plus Trilinear overlapping stencils.
//! 2. Exact momentum conservation (`cfd_drag_sink + pd_drag_force == 0`) and
//!    strictly allocation-free SoA scratch reuse after warm-up.
//! 3. Unconditional L-stability and monotone relaxation toward moving solid
//!    velocity `u_s` on overlapping compacted Quadratic B-spline planes at
//!    extreme stiffness (`dt / tau_drag > 1e4`).
//! 4. Full coupled 1-D low-Mach porous-channel steady-state `dt_pseudo`-
//!    invariance using `DragIntegration::PointImplicit` directly under
//!    `LowMachPrecond::WeissSmith` across a 4x spread in `dt_pseudo`, and exact
//!    agreement with the `DragIntegration::Explicit` +
//!    `PointImplicitDragPrecondPlugin` discrete fixed point.

mod common;

use cfd_boundary::{BoundaryRegistry, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn norm3(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Build overlapping compacted PD planes inside cells `[2..6]` of an 8-cell 1-D
/// mesh so multiple compacted planes share cells and overlap porous boundaries
/// (`W W^T != I` everywhere under Quadratic B-spline and Trilinear kernels).
fn build_compacted_planes_1d(dx: f64, phi_target: f64) -> Vec<PeriPoint> {
    let vc = dx * dx * dx;
    // Two compacted planes per porous cell with asymmetric sub-cell offsets
    // (0.22 dx and 0.68 dx) plus an extra compacted plane at x = 3.55 dx.
    let mut pts = Vec::new();
    let mut id = 1u64;
    for i in 2..6 {
        for &(frac, vol_share) in &[(0.22, 0.45), (0.68, 0.55)] {
            pts.push(PeriPoint {
                id,
                pos: [(i as f64 + frac) * dx, 0.5 * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: vol_share * phi_target * vc,
            });
            id += 1;
        }
    }
    // Extra compacted plane creating local solid-fraction pile-up (non-uniform phi).
    pts.push(PeriPoint {
        id,
        pos: [3.55 * dx, 0.5 * dx, 0.5 * dx],
        vel: [0.0; 3],
        volume: 0.25 * phi_target * vc,
    });
    pts
}

#[test]
fn point_implicit_overlapping_bspline_and_trilinear_zero_steady_bias_across_dt() {
    let _mpi = mpi_test_guard();
    let nx = 8;
    let dx = 0.0025;
    let length = nx as f64 * dx;
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, dx, dx],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();
    let mu = 1.85e-5;

    let points = build_compacted_planes_1d(dx, 0.22);

    // Test both Quadratic B-spline and Trilinear, and both pure Darcy (linear)
    // and Darcy-Forchheimer (nonlinear) laws.
    let laws = [
        (
            "linear_darcy",
            PermeabilityLaw::Constant {
                permeability: 2.0e-12,
                forchheimer: 0.0,
            },
        ),
        (
            "nonlinear_davies_forchheimer",
            PermeabilityLaw::DaviesFibrous {
                fiber_diameter: 3.5e-5,
                forchheimer_cf: 0.35,
            },
        ),
    ];

    for kernel in [
        DepositionKernel::QuadraticBSpline,
        DepositionKernel::Trilinear,
    ] {
        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1.0e-6,
        };
        let mut por = PorosityField::default();
        por.reset_pure_gas(mesh.n_cells_total());
        deposit_solid_fraction(&mesh, &points, &mut por, por_cfg);

        // Non-uniform gas velocity and pressure profile so every cell and
        // point experiences distinct states.
        let n_cells = mesh.n_cells_total();
        let ng = mesh.n_ghost();
        let mut base_u = vec![ConsVar::default(); n_cells];
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let s = i as f64 / (nx - 1) as f64;
            let p = 105_000.0 - 4_000.0 * s;
            let t = 320.0 + 40.0 * s;
            let rho = p / (R_GAS * t);
            let ux = 1.8 + 0.6 * (1.0 - s);
            let uy = 0.25 * (s - 0.5);
            let uz = -0.15 * s;
            let u_intr = eos.prim_to_cons(&PrimVar::new(rho, ux, uy, uz, p, t));
            base_u[c] = u_intr * por.eps[c];
        }
        // Populate ghost cells smoothly for pressure gradient calculation.
        for (u_cell, &eps_c) in base_u.iter_mut().zip(por.eps.iter()).take(n_cells) {
            if u_cell.rho == 0.0 {
                let p = 101_325.0;
                let t = 300.0;
                let rho = p / (R_GAS * t);
                let u_intr = eos.prim_to_cons(&PrimVar::new(rho, 1.8, 0.0, 0.0, p, t));
                *u_cell = u_intr * eps_c;
            }
        }

        for (law_name, law) in &laws {
            let perm = PointPermeability::uniform(law.clone());

            // Compute exact explicit steady-state drag forces and matching
            // pre-drag inviscid RHS `R^inv = (1 / V_c) W^T F_explicit`.
            let mut explicit_state = CfdState {
                u: base_u.clone(),
                u0: base_u.clone(),
                rhs: vec![ConsVar::default(); n_cells],
            };
            let explicit_cfg = DragConfig {
                viscosity: mu,
                include_pressure_grad: true,
                include_drag_work: true,
                stage_weights: StageWeightScheme::TvdRk3,
                phi_min: 1.0e-12,
                integration: DragIntegration::Explicit,
            };
            let mut explicit_forces = Vec::new();
            let _ = assemble_darcy_forchheimer_exchange(
                &mesh,
                &mut explicit_state,
                &por,
                &eos,
                &points,
                &perm,
                por_cfg,
                explicit_cfg,
                &mut explicit_forces,
            );

            // R^inv = -explicit_state.rhs (since explicit subtracted S_drag from 0).
            let r_inv: Vec<ConsVar> = explicit_state
                .rhs
                .iter()
                .map(|r| ConsVar {
                    rho: 0.0,
                    rho_u: -r.rho_u,
                    rho_v: -r.rho_v,
                    rho_w: -r.rho_w,
                    rho_e: -r.rho_e,
                })
                .collect();

            let pi_cfg = DragConfig {
                integration: DragIntegration::PointImplicit,
                ..explicit_cfg
            };
            let mut scratch = DragScratchBuffers::default();
            let mut pi_forces = Vec::new();

            // Sweep dt across 8 decades (up to dt * beta / m > 1e6).
            let dts = [1.0e-6, 1.0e-4, 1.0e-2, 1.0, 100.0];
            let mut warmed_caps = None;

            for &dt in &dts {
                let mut state = CfdState {
                    u: base_u.clone(),
                    u0: base_u.clone(),
                    rhs: r_inv.clone(),
                };
                let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                    &mesh,
                    &global,
                    &mut state,
                    &por,
                    &eos,
                    &points,
                    &perm,
                    por_cfg,
                    pi_cfg,
                    dt,
                    0.0,
                    &mut scratch,
                    &mut pi_forces,
                );

                // Check allocation-free scratch reuse after first call.
                let caps = (
                    scratch.drag_rhs_u.capacity(),
                    scratch.coupled_scratch_capacities(),
                );
                if let Some(prev) = warmed_caps {
                    assert_eq!(
                        caps, prev,
                        "DragScratchBuffers reallocated during hot loop ({kernel:?}, {law_name}, dt={dt:.1e})"
                    );
                } else {
                    warmed_caps = Some(caps);
                }

                // 1. Exact momentum conservation.
                let cons_err = norm3([
                    totals.cfd_drag_sink[0] + totals.pd_drag_force[0],
                    totals.cfd_drag_sink[1] + totals.pd_drag_force[1],
                    totals.cfd_drag_sink[2] + totals.pd_drag_force[2],
                ]) / norm3(totals.pd_drag_force).max(1.0e-30);
                assert!(
                    cons_err < 1.0e-13,
                    "momentum conservation violated ({kernel:?}, {law_name}, dt={dt:.1e}): err={cons_err:.3e}"
                );

                // 2. Exact fixed point: per-point drag force matches Explicit
                //    with zero O(dt * beta / rho) bias.
                for (p_idx, (f_pi, f_ex)) in pi_forces.iter().zip(explicit_forces.iter()).enumerate()
                {
                    let f_scale = norm3(f_ex.drag).max(1.0e-12);
                    let f_err = norm3([
                        f_pi.drag[0] - f_ex.drag[0],
                        f_pi.drag[1] - f_ex.drag[1],
                        f_pi.drag[2] - f_ex.drag[2],
                    ]) / f_scale;
                    assert!(
                        f_err < 1.0e-11,
                        "steady fixed-point force bias ({kernel:?}, {law_name}, dt={dt:.1e}, pt={p_idx}): rel_err={f_err:.3e}"
                    );
                }

                // 3. Post-drag cell RHS must vanish identically at steady state.
                let mut max_rhs_err = 0.0f64;
                let mut rhs_scale = 0.0f64;
                for (r_c, rhs_c) in r_inv.iter().zip(state.rhs.iter()).take(n_cells) {
                    rhs_scale = rhs_scale.max(r_c.rho_u.abs());
                    max_rhs_err = max_rhs_err
                        .max(rhs_c.rho_u.abs())
                        .max(rhs_c.rho_v.abs())
                        .max(rhs_c.rho_w.abs());
                }
                let rel_rhs = max_rhs_err / rhs_scale.max(1.0e-30);
                assert!(
                    rel_rhs < 1.0e-11,
                    "steady residual non-zero ({kernel:?}, {law_name}, dt={dt:.1e}): rel_rhs={rel_rhs:.3e}"
                );
            }
        }
    }
}

#[test]
fn point_implicit_overlapping_bspline_unconditional_stiff_stability_moving_solid() {
    let _mpi = mpi_test_guard();
    let nx = 8;
    let dx = 0.0025;
    let length = nx as f64 * dx;
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, dx, dx],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();
    let mu = 1.85e-5;

    let u_solid = [1.5, -0.4, 0.2];
    let mut points = build_compacted_planes_1d(dx, 0.25);
    for p in &mut points {
        p.vel = u_solid;
    }

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1.0e-6,
    };
    let mut por = PorosityField::default();
    por.reset_pure_gas(mesh.n_cells_total());
    deposit_solid_fraction(&mesh, &points, &mut por, por_cfg);

    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-13,
        forchheimer: 1.0e6,
    };
    let perm = PointPermeability::uniform(law);
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: false,
        include_drag_work: true,
        stage_weights: StageWeightScheme::ForwardEuler,
        phi_min: 1.0e-12,
        integration: DragIntegration::PointImplicit,
    };

    let n_cells = mesh.n_cells_total();
    let u_gas_init = [15.0, 4.0, -3.0];
    let prim0 = PrimVar::new(1.2, u_gas_init[0], u_gas_init[1], u_gas_init[2], 101_325.0, 300.0);
    let u_intr0 = eos.prim_to_cons(&prim0);
    let mut state = CfdState {
        u: (0..n_cells).map(|c| u_intr0 * por.eps[c]).collect(),
        u0: vec![ConsVar::default(); n_cells],
        rhs: vec![ConsVar::default(); n_cells],
    };

    let dt = 1.0e-2; // dt / tau_drag >> 1e5
    let mut scratch = DragScratchBuffers::default();
    let mut forces = Vec::new();
    let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
        &mesh,
        &global,
        &mut state,
        &por,
        &eos,
        &points,
        &perm,
        por_cfg,
        drag_cfg,
        dt,
        0.0,
        &mut scratch,
        &mut forces,
    );

    let cons_err = norm3([
        totals.cfd_drag_sink[0] + totals.pd_drag_force[0],
        totals.cfd_drag_sink[1] + totals.pd_drag_force[1],
        totals.cfd_drag_sink[2] + totals.pd_drag_force[2],
    ]) / norm3(totals.pd_drag_force).max(1.0e-30);
    assert!(cons_err < 1.0e-13, "conservation err={cons_err:.3e}");

    // Advance one Forward Euler step and verify strict relative-KE decay and
    // positive pressure in every interior cell.
    let ng = mesh.n_ghost();
    let mut rel_ke_before = 0.0;
    let mut rel_ke_after = 0.0;
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let u_old = state.u[c];
        let u_new = u_old + state.rhs[c] * dt;
        let p_new = eos.cons_to_prim(&(u_new * (1.0 / por.eps[c])));
        assert!(
            p_new.p > 0.0 && p_new.rho > 0.0 && p_new.t.is_finite(),
            "cell {i} non-physical state after stiff step: {p_new:?}"
        );
        let m = u_old.rho;
        let dv0 = [
            u_gas_init[0] - u_solid[0],
            u_gas_init[1] - u_solid[1],
            u_gas_init[2] - u_solid[2],
        ];
        let dv1 = [
            p_new.u - u_solid[0],
            p_new.v - u_solid[1],
            p_new.w - u_solid[2],
        ];
        rel_ke_before += 0.5 * m * (dv0[0] * dv0[0] + dv0[1] * dv0[1] + dv0[2] * dv0[2]);
        rel_ke_after += 0.5 * m * (dv1[0] * dv1[0] + dv1[1] * dv1[1] + dv1[2] * dv1[2]);
    }
    assert!(
        rel_ke_after < 0.75 * rel_ke_before,
        "expected strong relative-KE decay on overlapping B-spline planes: before={rel_ke_before:.3e}, after={rel_ke_after:.3e}"
    );
}

/// Build a 1-D low-Mach porous channel with overlapping compacted Quadratic
/// B-spline planes (`W W^T != I`) and stiff nonlinear Davies–Forchheimer drag.
fn build_overlapping_bspline_channel_app(
    cfl: f64,
    integration: DragIntegration,
    with_drag_precond: bool,
) -> App {
    let nx = 8;
    let dx = 0.0025;
    let length = nx as f64 * dx;
    let p_out = 101_325.0;
    let t_in = 300.0;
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

    let pts = build_compacted_planes_1d(dx, 0.14);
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
        integration,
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
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

    if with_drag_precond {
        app.add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::new(perm_law));
    }

    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.prepare();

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

fn sample_profile(app: &App) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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
fn point_implicit_overlapping_bspline_steady_channel_is_dt_pseudo_invariant_and_matches_explicit() {
    let _mpi = mpi_test_guard();
    let ws = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
        cfl_pseudo: None,
        local_time_stepping: false,
        ..Default::default()
    });
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: ws,
        max_substeps: 15_000,
        rel_residual_tol: 1.0e-10,
        abs_residual_tol: 1.0e-10,
        state_change_tol: 1.0e-11,
        check_interval: 25,
        ..Default::default()
    };

    // 1. PointImplicit directly at cfl = 0.15 vs cfl = 0.60 (4x dt_pseudo ratio).
    let mut app_pi_lo =
        build_overlapping_bspline_channel_app(0.15, DragIntegration::PointImplicit, false);
    let rep_pi_lo = advance_porous_flow_quasi_steady(&mut app_pi_lo, 1.0e-2, &qs_cfg);
    assert!(
        rep_pi_lo.converged && !rep_pi_lo.diverged,
        "PointImplicit at cfl=0.15 failed to converge: {rep_pi_lo:?}"
    );

    let mut app_pi_hi =
        build_overlapping_bspline_channel_app(0.60, DragIntegration::PointImplicit, false);
    let rep_pi_hi = advance_porous_flow_quasi_steady(&mut app_pi_hi, 1.0e-2, &qs_cfg);
    assert!(
        rep_pi_hi.converged && !rep_pi_hi.diverged,
        "PointImplicit at cfl=0.60 failed to converge: {rep_pi_hi:?}"
    );

    // 2. Reference discrete steady state: Explicit + PointImplicitDragPrecondPlugin.
    let mut app_exp =
        build_overlapping_bspline_channel_app(0.35, DragIntegration::Explicit, true);
    let rep_exp = advance_porous_flow_quasi_steady(&mut app_exp, 1.0e-2, &qs_cfg);
    assert!(
        rep_exp.converged && !rep_exp.diverged,
        "Explicit+Precond reference failed to converge: {rep_exp:?}"
    );

    let (p_lo, u_lo, t_lo) = sample_profile(&app_pi_lo);
    let (p_hi, u_hi, t_hi) = sample_profile(&app_pi_hi);
    let (p_ex, u_ex, t_ex) = sample_profile(&app_exp);

    let dp_lo = p_lo[0] - p_lo[p_lo.len() - 1];
    let dp_hi = p_hi[0] - p_hi[p_hi.len() - 1];
    let dp_ex = p_ex[0] - p_ex[p_ex.len() - 1];
    assert!(dp_ex > 10.0, "expected nontrivial pressure drop, got {dp_ex:.3e}");

    let dp_dt_err = (dp_hi - dp_lo).abs() / dp_lo.abs();
    let dp_ex_err = (dp_hi - dp_ex).abs() / dp_ex.abs();
    let u_dt_err = u_lo
        .iter()
        .zip(&u_hi)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0e-6))
        .fold(0.0_f64, f64::max);
    let u_ex_err = u_hi
        .iter()
        .zip(&u_ex)
        .map(|(a, b)| (a - b).abs() / a.abs().max(1.0e-6))
        .fold(0.0_f64, f64::max);
    let t_dt_err = t_lo
        .iter()
        .zip(&t_hi)
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0_f64, f64::max);
    let t_ex_err = t_hi
        .iter()
        .zip(&t_ex)
        .map(|(a, b)| (a - b).abs() / a.abs())
        .fold(0.0_f64, f64::max);

    assert!(
        dp_dt_err < 1.0e-5,
        "PointImplicit steady dp depends on dt_pseudo: dp(0.15)={dp_lo:.6}, dp(0.60)={dp_hi:.6}, rel_err={dp_dt_err:.3e}"
    );
    assert!(
        dp_ex_err < 1.0e-5,
        "PointImplicit steady dp disagrees with Explicit reference: dp(PI)={dp_hi:.6}, dp(Exp)={dp_ex:.6}, rel_err={dp_ex_err:.3e}"
    );
    assert!(
        u_dt_err < 1.0e-5 && u_ex_err < 1.0e-5,
        "PointImplicit steady velocity mismatch: dt_err={u_dt_err:.3e}, ex_err={u_ex_err:.3e}"
    );
    assert!(
        t_dt_err < 1.0e-5 && t_ex_err < 1.0e-5,
        "PointImplicit steady temperature mismatch: dt_err={t_dt_err:.3e}, ex_err={t_ex_err:.3e}"
    );
}
