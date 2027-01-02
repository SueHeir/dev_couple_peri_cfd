//! Serial unit and integration tests for:
//! 1. Opt-in Weiss–Smith low-Mach preconditioned HLLC flux mode
//!    (`LowMachFluxMode`) in `VolumeAveragedMusclPlugin`:
//!    - default `LowMachFluxMode::Standard` preserves bit-identical behavior;
//!    - `LowMachFluxMode::WeissSmithAuto` and `LowMachFluxMode::WeissSmith`
//!      preserve exact well-balancing on non-uniform porosity fields;
//!    - low-Mach porous Darcy flow accuracy and strict positivity.
//! 2. Exact Sherman–Morrison point-implicit LTNE preconditioning
//!    (`apply_point_implicit_ltne_precond`, `PointImplicitLtnePlugin`) coupled
//!    to the Darcy pressure-diffusion smoother `dps_dt_diff` across
//!    intermediate low-pressure porous flows (`p_out = 1000..=10000 Pa`) with
//!    step-1 compaction perturbations (no overshoot, strict positivity, clean
//!    convergence).

mod common;

use std::any::TypeId;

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

fn make_slab_points(
    nx: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    x0: f64,
    x1: f64,
    phi: f64,
) -> Vec<PeriPoint> {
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
fn muscl_weiss_smith_flux_well_balanced_and_opt_in_default() {
    let _mpi = mpi_test_guard();
    let nx = 16;
    let lx = 0.04;
    let ly = 0.005;
    let lz = 0.005;
    let p0 = 3000.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u0 = 0.0; // Quiescent uniform intrinsic state across non-uniform porosity.

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let eps_fn = move |x: Vec3| {
        if x[0] >= 0.25 * lx && x[0] <= 0.75 * lx {
            0.78
        } else {
            1.0
        }
    };

    let ws_cfg = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        ..Default::default()
    };

    let run_rhs = |mode: LowMachFluxMode, active_precond: LowMachPrecond| -> Vec<ConsVar> {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, SlipWall);
        bcs.set(BoundarySide::XHi, SlipWall);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        })
        .add_plugins(CfdStatePlugin::new(move |x| {
            let eos = IdealGas::air();
            let eps = eps_fn(x);
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(
            VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                .with_low_mach_flux(mode),
        );
        app.add_resource(SolverState::default());
        app.add_resource(QuasiSteadySoaBuffers {
            active_precond,
            ..Default::default()
        });
        app.prepare();
        app.run();

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        (0..mesh.n_cells_total())
            .filter(|&c| mesh.is_local_cell(c))
            .map(|c| st.rhs[c])
            .collect()
    };

    // 1. Default Standard and WeissSmithAuto with LowMachPrecond::None are bit-identical.
    let rhs_std = run_rhs(LowMachFluxMode::Standard, LowMachPrecond::None);
    let rhs_auto_off = run_rhs(LowMachFluxMode::WeissSmithAuto, LowMachPrecond::None);
    assert_eq!(rhs_std.len(), nx);
    for (a, b) in rhs_std.iter().zip(&rhs_auto_off) {
        assert_eq!(a.rho, b.rho);
        assert_eq!(a.rho_u, b.rho_u);
        assert_eq!(a.rho_v, b.rho_v);
        assert_eq!(a.rho_w, b.rho_w);
        assert_eq!(a.rho_e, b.rho_e);
    }

    // 2. Both WeissSmithAuto (when WeissSmith active) and explicit WeissSmith
    //    preserve exact well-balancing on the discontinuous porosity jump.
    let rhs_auto_on = run_rhs(
        LowMachFluxMode::WeissSmithAuto,
        LowMachPrecond::WeissSmith(ws_cfg),
    );
    let rhs_explicit = run_rhs(
        LowMachFluxMode::WeissSmith(ws_cfg),
        LowMachPrecond::None,
    );
    let p_scale = p0 / (lx / nx as f64);
    for (a, b) in rhs_auto_on.iter().zip(&rhs_explicit) {
        assert_eq!(a.rho, b.rho);
        assert_eq!(a.rho_u, b.rho_u);
        assert_eq!(a.rho_e, b.rho_e);
        assert!(
            a.rho.abs() < 1e-12
                && a.rho_u.abs() / p_scale < 1e-14
                && a.rho_e.abs() / p_scale < 1e-14,
            "Weiss-Smith MUSCL flux broke well-balancing: rhs={a:?}, p_scale={p_scale:.3e}"
        );
    }
}

#[test]
fn ltne_sherman_morrison_exact_for_amplified_beta_above_unity() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let p = 3000.0;
    let t = 350.0;
    let rho = p / (R_GAS * t);
    let ux = 0.25;
    let uy = -0.1;
    let uz = 0.05;
    let u_intr = eos.prim_to_cons(&PrimVar::new(rho, ux, uy, uz, p, t));

    let inv_rho = 1.0 / rho;
    let q2 = ux * ux + uy * uy + uz * uz;
    let c = eos.sound_speed(&u_intr);
    let c2 = c * c;
    let gamma = c2 * rho / p;
    let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
    let h_total = (u_intr.rho_e + p) * inv_rho;

    let wt_dot = |v: ConsVar| -> f64 {
        v.rho_e - (ux * v.rho_u + uy * v.rho_v + uz * v.rho_w) + (0.5 * q2 - e_int) * v.rho
    };

    // Test both sub-unity Weiss-Smith beta_eff_sq and super-unity beta_eff_sq > 1
    // arising when Darcy smoother dt_diff > dt_c.
    for &beta_eff_sq in &[0.01_f64, 0.25, 1.0, 3.5, 25.0] {
        for &sigma in &[0.0_f64, 0.35] {
            for &alpha in &[0.5_f64, 10.0, 1.0e5] {
                // Exact fixed point: zero residual stays zero.
                let z = apply_point_implicit_ltne_precond(
                    ConsVar::ZERO,
                    &u_intr,
                    &eos,
                    alpha,
                    beta_eff_sq,
                    sigma,
                );
                assert_eq!(z.rho, 0.0);
                assert_eq!(z.rho_u, 0.0);
                assert_eq!(z.rho_e, 0.0);

                // Verify exact Sherman-Morrison inverse on pure LTNE source R = Q e_5:
                // rhs_in = A_dps^{-1} (Q e_5), and M * rhs_out == Q e_5.
                let q_src = 1.0e5;
                let k = (1.0 - beta_eff_sq) * (gamma - 1.0) / c2;
                let inv_1ps = 1.0 / (1.0 + sigma);
                let rhs_in = ConsVar::new(
                    -k * q_src * inv_1ps,
                    -k * ux * q_src * inv_1ps,
                    -k * uy * q_src * inv_1ps,
                    -k * uz * q_src * inv_1ps,
                    (1.0 - k * h_total) * q_src * inv_1ps,
                );
                let rhs_out = apply_point_implicit_ltne_precond(
                    rhs_in,
                    &u_intr,
                    &eos,
                    alpha,
                    beta_eff_sq,
                    sigma,
                );

                // Temperature update factor delta_T / (T_s - T_g) = alpha * (w_T^T rhs_out) / q_src
                // must stay strictly in (0, 1) with zero overshoot even for alpha = 1e5 and beta = 25.
                let gain_t = alpha * wt_dot(rhs_out) / q_src;
                assert!(
                    gain_t > 0.0 && gain_t < 1.0,
                    "LTNE temperature gain out of (0,1): beta_eff_sq={beta_eff_sq}, sigma={sigma}, alpha={alpha}, gain_t={gain_t:.6}"
                );

                // Exact Sherman-Morrison residual check:
                // A_dps * rhs_out + alpha * (w_T^T rhs_out) e_5 == Q e_5.
                let expected_gain = (alpha * (1.0 + (gamma - 1.0) * beta_eff_sq) / (gamma * (1.0 + sigma)))
                    / (1.0 + alpha * (1.0 + (gamma - 1.0) * beta_eff_sq) / (gamma * (1.0 + sigma)));
                assert!(
                    (gain_t - expected_gain).abs() < 1e-9,
                    "Sherman-Morrison temperature gain mismatch: got {gain_t:.12}, expected {expected_gain:.12}"
                );

                // Pure pressure-mode compaction residual R_2 = (R_p / c^2) * [1, u, v, w, H]^T:
                // density response must remain strictly positive and bounded in (0, 1].
                let rp = 500.0;
                let r_comp = ConsVar::new(
                    rp / c2,
                    (rp / c2) * ux,
                    (rp / c2) * uy,
                    (rp / c2) * uz,
                    (rp / c2) * h_total,
                );
                let r_comp_out = apply_point_implicit_ltne_precond(
                    r_comp,
                    &u_intr,
                    &eos,
                    alpha,
                    beta_eff_sq,
                    sigma,
                );
                let rho_ratio = r_comp_out.rho / r_comp.rho;
                let d_exact = 1.0
                    + alpha * (1.0 + (gamma - 1.0) * beta_eff_sq) / (gamma * (1.0 + sigma));
                let expected_rho_ratio = (1.0 + sigma + alpha) / ((1.0 + sigma) * d_exact);
                assert!(
                    (rho_ratio - expected_rho_ratio).abs() < 1e-12
                        && rho_ratio > 0.0
                        && rho_ratio <= gamma + 1e-12,
                    "compaction density ratio mismatch: beta_eff_sq={beta_eff_sq}, alpha={alpha}, rho_ratio={rho_ratio:.6}, expected={expected_rho_ratio:.6}"
                );
                if beta_eff_sq >= 1.0 {
                    assert!(
                        rho_ratio <= 1.0 + 1e-12,
                        "super-unity beta_eff_sq={beta_eff_sq} must damp compaction density: rho_ratio={rho_ratio:.6}"
                    );
                }
            }
        }
    }
}

#[test]
fn muscl_weiss_smith_flux_low_mach_darcy_accuracy_and_positivity() {
    let _mpi = mpi_test_guard();
    let nx = 24;
    let lx = 0.04;
    let ly = 0.005;
    let lz = 0.005;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let l_slab = x1 - x0;
    let phi = 0.15;
    let eps_slab = 1.0 - phi;
    let mu = 1.85e-5;
    let k_perm = 5.0e-10;
    let p_out = 3000.0;
    let t0 = 300.0;
    let g_target = 0.012; // ~0.35 m/s at 3000 Pa (M ~ 1e-3)
    let law = PermeabilityLaw::Constant {
        permeability: k_perm,
        forchheimer: 0.0,
    };
    let dp_exact =
        compressible_darcy_forchheimer_dp(&law, eps_slab, l_slab, g_target, mu, t0, p_out);
    let p_in = p_out + dp_exact;

    let pts = make_slab_points(nx, lx, ly, lz, x0, x1, phi);
    let laws = vec![law.clone(); pts.len()];

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let s = ((x[0] - x0) / l_slab).clamp(0.0, 1.0);
        let p_x = p_in + s * (p_out - p_in);
        let rho_x = p_x / (R_GAS * t0);
        eos.prim_to_cons(&PrimVar::new(rho_x, 0.5 * g_target / rho_x, 0.0, 0.0, p_x, t0))
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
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
        .add_plugins(
            VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                .with_weiss_smith_flux(),
        )
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: mu,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.prepare();

    // Seed porosity and rescale conserved state to preserve intrinsic state.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let por_cfg = *app.get_resource_ref::<PorosityConfig>().unwrap();
        let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let global = GlobalUniformGrid::from_serial_mesh(&mesh);
        deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = st.u[c] * por.eps[c];
        }
    }

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            cfl_pseudo: Some(0.8),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 8,
            anderson_interval: 10,
            darcy_peclet_cutoff: true,
            darcy_pressure_smoother_cfl: 50.0,
            darcy_pressure_smoother_max_eta: 100.0,
            ..Default::default()
        }),
        max_substeps: 12_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 5e-2,
        abs_residual_tol: 1e-1,
        state_change_tol: 1e-6,
        ..Default::default()
    };

    let rep = advance_porous_flow_quasi_steady(&mut app, 1e-2, &qs_cfg);
    assert!(
        rep.converged && !rep.diverged,
        "Weiss-Smith MUSCL Darcy channel failed to converge: {rep:?}"
    );
    assert!(rep.min_pressure > 0.5 * p_out && rep.min_density > 0.0);

    // Check steady pressure drop across the slab against the exact analytical
    // compressible Darcy solution at the converged superficial mass flux.
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let ng = mesh.n_ghost();
    let c_mid = mesh.idx_raw(nx / 2 + ng, ng, ng);
    let c_up = mesh.idx_raw(1 + ng, ng, ng);
    let c_dn = mesh.idx_raw(nx - 2 + ng, ng, ng);
    let g_num = st.u[c_mid].rho_u;
    let p_up = eos.pressure(&(st.u[c_up] * (1.0 / por.eps[c_up])));
    let p_dn = eos.pressure(&(st.u[c_dn] * (1.0 / por.eps[c_dn])));
    let dp_num = p_up - p_dn;
    let dp_ana = compressible_darcy_forchheimer_dp(&law, eps_slab, l_slab, g_num, mu, t0, p_dn);
    let rel_err = (dp_num - dp_ana).abs() / dp_ana.abs().max(1e-12);
    assert!(
        rel_err < 0.07,
        "Weiss-Smith MUSCL Darcy Δp error too large: num={dp_num:.4} Pa, ana={dp_ana:.4} Pa, g_num={g_num:.5e} (rel_err={rel_err:.4})"
    );
}

#[test]
fn intermediate_low_pressure_ltne_compaction_step1_no_overshoot() {
    let _mpi = mpi_test_guard();
    // Sweep intermediate low outlet pressures (1000, 3000, 10000 Pa) where
    // Darcy stiffness St_D is O(1..20) and the Darcy smoother amplifies
    // dt_diff up to 100x dt_base (so beta_dps_sq can exceed 1.0).
    for &p_out in &[1000.0_f64, 3000.0, 10_000.0] {
        let nx = 16;
        let lx = 0.04;
        let ly = 0.005;
        let lz = 0.005;
        let x0 = 0.25 * lx;
        let x1 = 0.75 * lx;
        let l_slab = x1 - x0;
        let phi_init = 0.15;
        let phi_compact = 0.22; // Step-1 compaction jump (+47% solid fraction).
        let mu = 1.85e-5;
        let k_perm = 5.0e-10;
        let t_gas_init = 300.0;
        let t_solid = 450.0; // Strong LTNE heating + compaction simultaneously.
        let h_v_solid = 5.0e7; // Stiff volumetric heat transfer per solid volume [W/(m^3 K)].

        let dp_drive = 0.15 * p_out;
        let p_in = p_out + dp_drive;

        let pts_init = make_slab_points(nx, lx, ly, lz, x0, x1, phi_init);
        let pts_compact = make_slab_points(nx, lx, ly, lz, x0, x1, phi_compact);
        let laws = vec![
            PermeabilityLaw::Constant {
                permeability: k_perm,
                forchheimer: 0.0,
            };
            pts_init.len()
        ];
        let temps = vec![t_solid; pts_init.len()];
        let idxs: Vec<usize> = (0..pts_init.len()).collect();

        let cfg_mesh = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, ly, lz],
            ..Default::default()
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t_gas_init });
        bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let init_gas = move |x: Vec3| {
            let eos = IdealGas::air();
            let s = ((x[0] - x0) / l_slab).clamp(0.0, 1.0);
            let p_x = p_in + s * (p_out - p_in);
            let rho_x = p_x / (R_GAS * t_gas_init);
            eos.prim_to_cons(&PrimVar::new(rho_x, 0.2, 0.0, 0.0, p_x, t_gas_init))
        };

        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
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
            .add_plugins(
                VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                    .with_weiss_smith_flux(),
            )
            .add_plugins(DarcyForchheimerPlugin::per_point(
                DragConfig {
                    viscosity: mu,
                    integration: DragIntegration::Explicit,
                    ..Default::default()
                },
                laws,
            ))
            .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
            .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
            .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

        app.add_resource(por_cfg);
        app.add_resource(HeatExchangeConfig {
            correlation: HeatTransferCorrelation::ConstantSurface {
                h_sf: h_v_solid,
                a_s: 1.0,
            },
        });
        app.add_resource(PeriPointSet { points: pts_init });
        app.add_resource(PeriPointThermal {
            point_indices: idxs,
            temps,
        });
        app.add_resource(InterphaseHeatTransfer::default());
        app.add_resource(CfdEnergySourceField::default());
        app.add_resource(InterpolatedGasField::default());
        app.add_resource(DepositionStats::default());
        app.add_resource(PorosityRateTracker::default());
        // `QS_PHYSICAL=1` audits this ladder with the opt-in physical
        // convergence criterion (see `QuasiSteadyPhysicalConvergence`).
        if std::env::var("QS_PHYSICAL").as_deref() == Ok("1") {
            app.add_resource(QuasiSteadyPhysicalConvergence::through_flow(
                OpenChannelCvSpec::x_span(2, nx - 2),
            ));
        }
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

        // Seed initial porosity and conserved bulk state U_eps = eps * U_intr.
        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por = reg.expect_mut::<PorosityField>("PorosityField");
            let global = GlobalUniformGrid::from_serial_mesh(&mesh);
            deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
            let mut st = reg.expect_mut::<CfdState>("CfdState");
            for c in 0..mesh.n_cells_total() {
                st.u[c] = st.u[c] * por.eps[c];
            }
        }

        // Apply step-1 compaction perturbation before the first advance:
        // solid fraction jumps from 0.15 -> 0.22 while preserving bulk mass/energy
        // (compressing the pore gas adiabatically as a step-1 compaction transient).
        {
            let pts_cell = app
                .get_mut_resource(TypeId::of::<PeriPointSet>())
                .unwrap();
            let mut pts_mut = pts_cell.borrow_mut();
            pts_mut.downcast_mut::<PeriPointSet>().unwrap().points = pts_compact;
        }
        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por = reg.expect_mut::<PorosityField>("PorosityField");
            let global = GlobalUniformGrid::from_serial_mesh(&mesh);
            deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        }

        let qs_cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::DualTime {
                order: DualTimeOrder::Bdf2,
                point_implicit_scale: true,
            },
            preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
                min_mach: 1e-3,
                cfl_pseudo: Some(0.8),
                local_time_stepping: true,
                max_local_dt_ratio: 4.0,
                anderson_depth: 8,
                anderson_interval: 10,
                darcy_peclet_cutoff: true,
                darcy_pressure_smoother_cfl: 50.0,
                darcy_pressure_smoother_max_eta: 100.0,
                ..Default::default()
            }),
            max_substeps: 12_000,
            min_substeps: 20,
            check_interval: 20,
            consecutive_checks: 2,
            rel_residual_tol: 2.5e-4,
            abs_residual_tol: 1e-1,
            state_change_tol: 1e-6,
            ..Default::default()
        };

        let rep = advance_porous_flow_quasi_steady(&mut app, 5e-3, &qs_cfg);
        eprintln!(
            "AUDIT,ws_ltne_step1,p_out={p_out},physical={},converged={},substeps={},max_substeps={},residual_met_at={:?},refusals={},imbalance={:.3e},dp_rel={:.3e},headroom_exceeded={}",
            u8::from(std::env::var("QS_PHYSICAL").as_deref() == Ok("1")),
            rep.converged,
            rep.substeps,
            qs_cfg.max_substeps,
            rep.residual_criterion_met_at,
            rep.physical_refusals,
            rep.mass_flux_rel_imbalance,
            rep.pressure_spread_rel,
            rep.headroom_exceeded,
        );
        assert!(
            rep.converged && !rep.diverged,
            "p_out={p_out} Pa step-1 compaction + LTNE failed to converge: {rep:?}"
        );
        assert!(
            rep.min_pressure > 0.5 * p_out && rep.min_density > 0.0,
            "p_out={p_out} Pa positivity violated: min_p={:.3}, min_rho={:.3e}",
            rep.min_pressure,
            rep.min_density
        );

        // Verify the Darcy pressure smoother was actively engaged (dps_dt_diff > 0)
        // and that all gas temperatures remain physically bounded without overshoot.
        let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
        let max_dt_diff = bufs.dps_dt_diff.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            max_dt_diff > 0.0,
            "p_out={p_out} Pa expected active Darcy smoother (dps_dt_diff > 0), got 0"
        );

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let eos = IdealGas::air();
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = st.u[c] * (1.0 / por.eps[c]);
            let prim = eos.cons_to_prim(&u_intr);
            assert!(
                prim.t.is_finite() && prim.t >= 0.85 * t_gas_init && prim.t <= 1.25 * t_solid,
                "p_out={p_out} Pa cell {c} temperature overshoot: T_g={:.2} K (T_in={t_gas_init}, T_s={t_solid})",
                prim.t
            );
            assert!(
                prim.p.is_finite() && prim.p >= 0.5 * p_out && prim.p <= 2.5 * p_in,
                "p_out={p_out} Pa cell {c} pressure overshoot: p={:.2} Pa",
                prim.p
            );
        }
    }
}
