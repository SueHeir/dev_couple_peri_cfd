//! Integration tests for the quasi-steady and dual-time sub-cycled
//! porous-flow advance driver (`crates/peri_cfd/src/quasi_steady.rs`).

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

/// Serialise every test in this binary.
///
/// Under `--features mpi-routing` these Apps reach MPI. The CFD solver's CFL
/// reduction and SOIL's `CommunicationPlugin` lazily `MPI_Init` through
/// `grass_mpi::get_mpi_world()` and then issue `MPI_Allreduce`. MPI runs at the
/// default thread level, so libtest's parallel threads entering MPI at the
/// same time is undefined behaviour. In practice the binary aborts
/// intermittently with `MPI_ERR_OP` or SIGABRT. This is the same defect the
/// lib-side `mpi_util::mpi_test_guard` fixes, which integration tests cannot
/// reach. Poison-tolerant, so one failing test does not cascade.
fn mpi_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

#[allow(clippy::too_many_arguments)]
fn build_df_slab_parent(
    nx: usize,
    phi: f64,
    law: PermeabilityLaw,
    u_in: f64,
    p_out: f64,
    t0: f64,
    dt_solid: f64,
    qs_cfg: QuasiSteadyConfig,
) -> (App, usize, usize, f64, f64) {
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let eps = 1.0 - phi;
    let rho_in = p_out / (R_GAS * t0);

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
    peri.add_update_system(
        apply_interphase_forces_system,
        ParticleSimScheduleSet::Force,
    );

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
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho_in,
            u: u_in,
            v: 0.0,
            w: 0.0,
            t: t0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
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
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };

    let parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law),
        dt_solid,
        qs_cfg,
    );

    (parent, slab_i0, slab_i1, slab_len, area)
}

#[test]
fn soa_buffers_zero_allocation_and_clock_sync() {
    let _mpi = mpi_test_guard();
    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let dt_solid = 0.25;
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::None,
        max_substeps: 50,
        min_substeps: 4,
        check_interval: 5,
        consecutive_checks: 2,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let (mut parent, _, _, _, _) =
        build_df_slab_parent(24, 0.14, law, 5.0, 101_325.0, 300.0, dt_solid, qs_cfg);

    // First macroscopic step sizes SoA columns once.
    parent.run();
    let (caps_1, ptrs_1, time_1) = inspect_subapp_resource::<QuasiSteadySoaBuffers, _>(
        &parent,
        "cfd",
        |b| {
            let caps = [
                b.prev_rho.capacity(),
                b.u_n_rho.capacity(),
                b.u_nm1_rho.capacity(),
            ];
            let ptrs = [
                b.prev_rho.as_ptr() as usize,
                b.u_n_rho.as_ptr() as usize,
                b.u_nm1_rho.as_ptr() as usize,
            ];
            let t = inspect_subapp_resource::<SolverState, f64>(&parent, "cfd", |s| s.time);
            (caps, ptrs, t)
        },
    );
    assert!((time_1 - dt_solid).abs() < 1e-12, "time_1={time_1}");
    assert!(caps_1[0] > 0 && caps_1[1] > 0 && caps_1[2] > 0);

    // Subsequent 4 macroscopic steps must not reallocate any SoA buffer and must
    // advance the physical clock by exact dt_solid each time while keeping deps_dt == 0.
    for step in 2..=5 {
        parent.run();
        let (caps_k, ptrs_k, time_k, max_deps_dt) =
            inspect_subapp_resource::<QuasiSteadySoaBuffers, _>(&parent, "cfd", |b| {
                let caps = [
                    b.prev_rho.capacity(),
                    b.u_n_rho.capacity(),
                    b.u_nm1_rho.capacity(),
                ];
                let ptrs = [
                    b.prev_rho.as_ptr() as usize,
                    b.u_n_rho.as_ptr() as usize,
                    b.u_nm1_rho.as_ptr() as usize,
                ];
                let t = inspect_subapp_resource::<SolverState, f64>(&parent, "cfd", |s| s.time);
                let max_d = inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
                    let por = reg.expect::<PorosityField>("PorosityField");
                    por.deps_dt
                        .iter()
                        .copied()
                        .fold(0.0f64, |acc, v| acc.max(v.abs()))
                });
                (caps, ptrs, t, max_d)
            });

        assert_eq!(caps_k, caps_1, "SoA buffer capacity changed on step {step}");
        assert_eq!(ptrs_k, ptrs_1, "SoA buffer reallocated on step {step}");
        assert!(
            (time_k - step as f64 * dt_solid).abs() < 1e-11,
            "step {step}: time_k={time_k}, expected {}",
            step as f64 * dt_solid
        );
        assert_eq!(max_deps_dt, 0.0, "deps_dt must stay 0.0 during fixed-solid advance");
    }
}

#[test]
fn quasi_steady_df_slab_accuracy_and_warm_start() {
    let _mpi = mpi_test_guard();
    let phi = 0.14;
    let eps = 1.0 - phi;
    let u_in = 5.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let mu = 1.85e-5;
    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let dt_solid = 0.5; // >> dt_acoustic (~2.8e-5 s)

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 12_000,
        min_substeps: 20,
        check_interval: 25,
        consecutive_checks: 2,
        rel_residual_tol: 5e-4,
        abs_residual_tol: 1e-3,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let (mut parent, slab_i0, slab_i1, slab_len, _area) =
        build_df_slab_parent(40, phi, law.clone(), u_in, p_out, t0, dt_solid, qs_cfg);

    // Cold-start macroscopic advance.
    parent.run();
    let rep1 = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .unwrap()
        .last_report
        .unwrap();
    assert!(rep1.converged, "cold-start did not converge: {rep1:?}");
    assert!(!rep1.diverged);
    assert!(
        rep1.timestep_ratio > 1e4,
        "expected dt_solid/dt_acoustic > 1e4, got {}",
        rep1.timestep_ratio
    );

    let (dp_sim, p_dn, mdot_mid) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64)>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, (f64, f64, f64)>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c_up = mesh.idx_raw(slab_i0 - 3 + ng, ng, ng);
                let c_dn = mesh.idx_raw(slab_i1 + 3 + ng, ng, ng);
                let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                let p_u = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                let p_d = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                (p_u - p_d, p_d, state.u[c_mid].rho_u)
            })
        });

    let dp_analytic = compressible_darcy_forchheimer_dp(law, eps, slab_len, mdot_mid, mu, t0, p_dn);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-12);
    assert!(
        rel_err < 0.02,
        "DF slab dp_sim={dp_sim:.3} vs dp_analytic={dp_analytic:.3} (rel_err={rel_err:.4})"
    );

    // Warm-started second macroscopic advance at unchanged solid state must converge much faster.
    parent.run();
    let rep2 = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .unwrap()
        .last_report
        .unwrap();
    assert!(rep2.converged, "warm-start did not converge: {rep2:?}");
    assert!(
        rep2.substeps * 5 < rep1.substeps,
        "expected warm-start substeps ({}) << cold-start substeps ({})",
        rep2.substeps,
        rep1.substeps
    );
}

#[test]
fn dual_time_bdf1_and_bdf2_temporal_convergence_and_stiff_stability() {
    let _mpi = mpi_test_guard();
    // Spatially uniform periodic porous channel with Darcy-Forchheimer drag:
    // gas velocity relaxes analytically via `darcy_forchheimer_relaxation_analytic`.
    let phi = 0.25;
    let eps = 1.0 - phi;
    let u0 = 8.0;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let mu = 1.85e-5;
    let law = PermeabilityLaw::Constant {
        permeability: 1e-6,
        forchheimer: 10.0,
    };
    let tau = law.relaxation_timescale(eps, rho0, mu, u0);
    let t_end = 1.0 * tau;
    let u_exact = darcy_forchheimer_relaxation_analytic(&law, eps, rho0, mu, u0, t_end);

    let run_dual_time = |order: DualTimeOrder, n_macro: usize, dt_override: Option<f64>| -> (bool, f64) {
        let nx = 4;
        let lx = 0.4;
        let dx = lx / nx as f64;
        let dt_solid = dt_override.unwrap_or(t_end / n_macro as f64);

        let mut pts = Vec::with_capacity(nx);
        for i in 0..nx {
            pts.push(PeriPoint {
                id: (i + 1) as u64,
                pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
                vel: [0.0; 3],
                volume: phi * dx,
            });
        }
        let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
        peri.add_update_system(apply_interphase_forces_system, ParticleSimScheduleSet::Force);

        let cfg_mesh = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, 1.0, 1.0],
            ..Default::default()
        };
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut cfd = App::new();
        cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
                let eos = IdealGas::air();
                eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps
            }))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: Some(1.0e-4),
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::MonotonizedCentral,
            ));

        let porosity_cfg = PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap {
                periodic: [true, false, false],
            },
            eps_min: 1e-6,
        };
        let drag_cfg = DragConfig {
            viscosity: mu,
            include_pressure_grad: true,
            include_drag_work: false,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::Explicit,
        };
        let qs_cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::DualTime {
                order,
                point_implicit_scale: true,
            },
            preconditioning: LowMachPrecond::None,
            max_substeps: 2_000,
            min_substeps: 4,
            check_interval: 5,
            consecutive_checks: 2,
            rel_residual_tol: 1e-10,
            abs_residual_tol: 1e-12,
            state_change_tol: 1e-11,
            sync_physical_clock: true,
            zero_porosity_rate: true,
        };

        let mut parent = couple_peri_cfd_momentum_quasi_steady(
            peri,
            cfd,
            porosity_cfg,
            drag_cfg,
            PointPermeability::uniform(law.clone()),
            dt_solid,
            qs_cfg,
        );

        let mut all_ok = true;
        for _ in 0..n_macro {
            parent.run();
            let rep = parent
                .get_resource_ref::<QuasiSteadyDriverState>()
                .unwrap()
                .last_report
                .unwrap();
            if rep.diverged || !rep.converged {
                all_ok = false;
            }
        }

        let u_end = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c = mesh.idx_raw(ng, ng, ng);
                eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c]))).u
            })
        });
        (all_ok, u_end)
    };

    // 1. BDF1 first-order convergence.
    let (ok1_a, u1_a) = run_dual_time(DualTimeOrder::Bdf1, 8, None);
    let (ok1_b, u1_b) = run_dual_time(DualTimeOrder::Bdf1, 16, None);
    assert!(ok1_a && ok1_b);
    let e1_a = (u1_a - u_exact).abs() / u_exact;
    let e1_b = (u1_b - u_exact).abs() / u_exact;
    let order_bdf1 = (e1_a / e1_b).log2();
    assert!(
        order_bdf1 > 0.90,
        "BDF1 temporal order={order_bdf1:.3} (e1_a={e1_a:.3e}, e1_b={e1_b:.3e})"
    );

    // 2. BDF2 second-order convergence.
    let (ok2_a, u2_a) = run_dual_time(DualTimeOrder::Bdf2, 8, None);
    let (ok2_b, u2_b) = run_dual_time(DualTimeOrder::Bdf2, 16, None);
    assert!(ok2_a && ok2_b);
    let e2_a = (u2_a - u_exact).abs() / u_exact;
    let e2_b = (u2_b - u_exact).abs() / u_exact;
    let order_bdf2 = (e2_a / e2_b).log2();
    assert!(
        order_bdf2 > 1.75,
        "BDF2 temporal order={order_bdf2:.3} (e2_a={e2_a:.3e}, e2_b={e2_b:.3e})"
    );
    assert!(e2_b < 5e-3, "BDF2 finest error too large: {e2_b:.3e}");

    // 3. Stiff dual-time stability when dt_solid < dt_pseudo (0.25 * dt_pseudo).
    let (ok_stiff, u_stiff) = run_dual_time(DualTimeOrder::Bdf2, 4, Some(2.5e-5));
    assert!(ok_stiff && u_stiff.is_finite() && u_stiff > 0.0);
}

#[test]
fn quasi_steady_fixed_point_mass_source_conservation() {
    let _mpi = mpi_test_guard();
    // 1-D porous slab with fixed PointMassEnergySourceField injecting mass mdot_src.
    // At quasi-steady equilibrium, mdot_out - mdot_in == mdot_src.
    let nx = 32;
    let lx = 0.5;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let phi = 0.15;
    let eps = 1.0 - phi;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let u_in = 4.0;
    let rho_in = p_out / (R_GAS * t0);
    let eos = IdealGas::air();
    let e_inj = eos.prim_to_cons(&PrimVar::new(rho_in, 0.0, 0.0, 0.0, p_out, t0)).rho_e / rho_in;

    let mut pts = Vec::with_capacity(nx / 2);
    let i0 = nx / 4;
    let i1 = (3 * nx) / 4;
    for i in i0..i1 {
        pts.push(PeriPoint {
            id: (i - i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }
    let mdot_total = 0.15 * rho_in * u_in * area;
    let mdot_per_pt = vec![mdot_total / pts.len() as f64; pts.len()];
    let e_inj_pts = vec![e_inj; pts.len()];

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
    bcs.set(
        BoundarySide::XLo,
        PorousSubsonicInflow {
            eps,
            vel: [u_in, 0.0, 0.0],
            temp: t0,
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

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(DarcyForchheimerPlugin::uniform(
            DragConfig {
                viscosity: 1.85e-5,
                include_pressure_grad: false,
                include_drag_work: false,
                stage_weights: StageWeightScheme::TvdRk3,
                phi_min: 1e-12,
                integration: DragIntegration::PointImplicit,
            },
            PermeabilityLaw::Constant {
                permeability: 2e-7,
                forchheimer: 100.0,
            },
        ))
        .add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new())
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    cfd.add_resource(PorosityConfig::default());
    cfd.add_resource(PeriPointSet { points: pts.clone() });
    cfd.prepare();

    // Deposit fixed point mass/energy source once before quasi-steady advance.
    {
        let mesh_c = cfd.resource_cell(std::any::TypeId::of::<UniformMesh>()).unwrap();
        let src_c = cfd
            .resource_cell(std::any::TypeId::of::<PointMassEnergySourceField>())
            .unwrap();
        let mesh_r = mesh_c.borrow();
        let mut src_r = src_c.borrow_mut();
        deposit_point_mass_energy_sources(
            mesh_r.downcast_ref::<UniformMesh>().unwrap(),
            &pts,
            &mdot_per_pt,
            &e_inj_pts,
            PorosityConfig::default(),
            src_r.downcast_mut::<PointMassEnergySourceField>().unwrap(),
        );
    }

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 30_000,
        min_substeps: 20,
        check_interval: 25,
        consecutive_checks: 2,
        rel_residual_tol: 1e-7,
        abs_residual_tol: 1e-10,
        state_change_tol: 1e-9,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let rep = advance_porous_flow_quasi_steady(&mut cfd, 0.1, &qs_cfg);
    assert!(rep.converged, "mass-source quasi-steady did not converge: {rep:?}");

    let (mdot_in, mdot_out, sum_v_rhs_rho) = {
        let mesh_c = cfd.resource_cell(std::any::TypeId::of::<UniformMesh>()).unwrap();
        let reg_c = cfd.resource_cell(std::any::TypeId::of::<FieldRegistry>()).unwrap();
        let mesh_r = mesh_c.borrow();
        let reg_r = reg_c.borrow();
        let mesh = mesh_r.downcast_ref::<UniformMesh>().unwrap();
        let reg = reg_r.downcast_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();
        let c_in = mesh.idx_raw(2 + ng, ng, ng);
        let c_out = mesh.idx_raw(nx - 3 + ng, ng, ng);
        let mut sum_r = 0.0f64;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            sum_r += state.rhs[c].rho * (dx * area);
        }
        (state.u[c_in].rho_u * area, state.u[c_out].rho_u * area, sum_r)
    };

    // Discrete finite-volume mass-flux balance: |F_out - F_in - mdot_src| == |sum_c V_c rhs_c.rho|.
    let rel_discrete = sum_v_rhs_rho.abs() / mdot_total;
    assert!(
        rel_discrete < 1e-4,
        "discrete steady mass residual too large: |sum V rhs_rho|={:.3e}, mdot_src={mdot_total:.6e}, rel={rel_discrete:.3e}",
        sum_v_rhs_rho.abs()
    );
    // Cell-center bulk mass-flux jump across the source region.
    let net_flux = mdot_out - mdot_in;
    let rel_bal = (net_flux - mdot_total).abs() / mdot_total;
    assert!(
        rel_bal < 2e-2,
        "steady cell-center mass balance mismatch: net_flux={net_flux:.6e}, mdot_src={mdot_total:.6e}, rel={rel_bal:.3e}"
    );
}

#[test]
fn negative_control_truncated_substeps_reports_unconverged() {
    let _mpi = mpi_test_guard();
    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 5,
        min_substeps: 4,
        check_interval: 5,
        consecutive_checks: 1,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-7,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    let (mut parent, _, _, _, _) =
        build_df_slab_parent(40, 0.14, law, 5.0, 101_325.0, 300.0, 0.5, qs_cfg);

    parent.run();
    let rep = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .unwrap()
        .last_report
        .unwrap();
    assert!(!rep.converged, "truncated 5-step run must not falsely report convergence");
    assert_eq!(rep.substeps, 5);
}

#[test]
fn weiss_smith_precond_operator_identities_and_well_balanced_flux() {
    let _mpi = mpi_test_guard();
    use cfd_state::ConsVar;

    let eos = IdealGas::air();
    let u = eos.prim_to_cons(&PrimVar::new(1.2, 5.0, -2.0, 1.0, 101_325.0, 300.0));
    let r = ConsVar::new(0.15, -12.3, 4.7, -1.9, 8450.0);

    // 1. P * (P^-1 * R) == R and P^-1 * (P * R) == R to machine precision.
    for &beta_sq in &[1.0, 0.25, 1e-2, 4e-4] {
        let r_inv = apply_weiss_smith_precond_inv(r, &u, &eos, beta_sq);
        let r_rt1 = apply_weiss_smith_precond_fwd(r_inv, &u, &eos, beta_sq);
        let r_fwd = apply_weiss_smith_precond_fwd(r, &u, &eos, beta_sq);
        let r_rt2 = apply_weiss_smith_precond_inv(r_fwd, &u, &eos, beta_sq);
        for (a, b) in [
            (r_rt1.rho, r.rho),
            (r_rt1.rho_u, r.rho_u),
            (r_rt1.rho_v, r.rho_v),
            (r_rt1.rho_w, r.rho_w),
            (r_rt1.rho_e, r.rho_e),
            (r_rt2.rho, r.rho),
            (r_rt2.rho_u, r.rho_u),
            (r_rt2.rho_v, r.rho_v),
            (r_rt2.rho_w, r.rho_w),
            (r_rt2.rho_e, r.rho_e),
        ] {
            assert!(
                (a - b).abs() <= 1e-11 * b.abs().max(1.0),
                "beta_sq={beta_sq}: round-trip mismatch {a} vs {b}"
            );
        }
    }

    // 2. Well-balanced flux: F(U, U, n) == F_phys(U) * n and F(U_L, U_R, n) == -F(U_R, U_L, -n).
    let ws = WeissSmithPrecondConfig::default();
    let n = [0.6, 0.8, 0.0];
    let n_neg = [-0.6, -0.8, 0.0];
    let u2 = eos.prim_to_cons(&PrimVar::new(1.18, 5.4, -1.7, 0.8, 100_900.0, 299.0));
    let f_eq = weiss_smith_preconditioned_flux_normal(&u, &u, &eos, n, &ws);
    let un = 5.0 * n[0] + (-2.0) * n[1];
    assert!((f_eq.rho - 1.2 * un).abs() < 1e-12);
    assert!((f_eq.rho_u - (1.2 * 5.0 * un + 101_325.0 * n[0])).abs() < 1e-9);

    let f_lr = weiss_smith_preconditioned_flux_normal(&u, &u2, &eos, n, &ws);
    let f_rl = weiss_smith_preconditioned_flux_normal(&u2, &u, &eos, n_neg, &ws);
    assert!((f_lr.rho + f_rl.rho).abs() < 1e-12);
    assert!((f_lr.rho_u + f_rl.rho_u).abs() < 1e-9);
    assert!((f_lr.rho_v + f_rl.rho_v).abs() < 1e-9);
    assert!((f_lr.rho_w + f_rl.rho_w).abs() < 1e-9);
    assert!((f_lr.rho_e + f_rl.rho_e).abs() < 1e-6);
}

#[test]
fn weiss_smith_precond_cuts_cold_start_substeps_with_unchanged_steady_accuracy() {
    let _mpi = mpi_test_guard();
    let phi = 0.14;
    let eps = 1.0 - phi;
    let u_in = 5.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let mu = 1.85e-5;
    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let dt_solid = 0.5;

    let run_case = |precond: LowMachPrecond, max_substeps: usize| {
        let qs_cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: precond,
            max_substeps,
            min_substeps: 20,
            check_interval: 20,
            consecutive_checks: 2,
            rel_residual_tol: 2.0e-3,
            abs_residual_tol: 2.5e-3,
            state_change_tol: 1e-6,
            sync_physical_clock: true,
            zero_porosity_rate: true,
        };
        let (mut parent, slab_i0, slab_i1, slab_len, _area) =
            build_df_slab_parent(40, phi, law.clone(), u_in, p_out, t0, dt_solid, qs_cfg);
        parent.run();
        let rep = parent
            .get_resource_ref::<QuasiSteadyDriverState>()
            .unwrap()
            .last_report
            .unwrap();
        let (dp_sim, p_dn, mdot_mid, caps_1, ptrs_1) =
            inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                    inspect_subapp_resource::<QuasiSteadySoaBuffers, _>(&parent, "cfd", |b| {
                        let state = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        let c_up = mesh.idx_raw(slab_i0 - 3 + ng, ng, ng);
                        let c_dn = mesh.idx_raw(slab_i1 + 3 + ng, ng, ng);
                        let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                        let p_u = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                        let p_d = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                        let caps = [
                            b.cell_beta_sq.capacity(),
                            b.local_dt_scale.capacity(),
                            b.inv_hx.capacity(),
                        ];
                        let ptrs = [
                            b.cell_beta_sq.as_ptr() as usize,
                            b.local_dt_scale.as_ptr() as usize,
                            b.inv_hx.as_ptr() as usize,
                        ];
                        (p_u - p_d, p_d, state.u[c_mid].rho_u, caps, ptrs)
                    })
                })
            });

        // Verify zero reallocation on a second macroscopic step.
        parent.run();
        let (caps_2, ptrs_2) =
            inspect_subapp_resource::<QuasiSteadySoaBuffers, _>(&parent, "cfd", |b| {
                (
                    [
                        b.cell_beta_sq.capacity(),
                        b.local_dt_scale.capacity(),
                        b.inv_hx.capacity(),
                    ],
                    [
                        b.cell_beta_sq.as_ptr() as usize,
                        b.local_dt_scale.as_ptr() as usize,
                        b.inv_hx.as_ptr() as usize,
                    ],
                )
            });
        assert_eq!(caps_2, caps_1, "SoA precond buffers resized on step 2");
        assert_eq!(ptrs_2, ptrs_1, "SoA precond buffers reallocated on step 2");

        let dp_analytic =
            compressible_darcy_forchheimer_dp(&law, eps, slab_len, mdot_mid, mu, t0, p_dn);
        (rep, dp_sim, dp_analytic)
    };

    let (rep_base, dp_base, dp_ana_base) = run_case(LowMachPrecond::None, 12_000);
    let ws_cfg = WeissSmithPrecondConfig::default();
    let (rep_ws, dp_ws, dp_ana_ws) = run_case(LowMachPrecond::WeissSmith(ws_cfg), 2_000);

    assert!(rep_base.converged, "baseline did not converge: {rep_base:?}");
    assert!(rep_ws.converged, "Weiss-Smith did not converge: {rep_ws:?}");
    assert!(!rep_ws.diverged);
    assert!(
        rep_ws.substeps < 1_000,
        "expected O(10^2) cold-start substeps with Weiss-Smith, got {} (baseline {})",
        rep_ws.substeps,
        rep_base.substeps
    );
    assert!(
        rep_ws.substeps * 10 < rep_base.substeps,
        "expected >=10x cold-start substep reduction: ws={} vs base={}",
        rep_ws.substeps,
        rep_base.substeps
    );
    let dp_diff_rel = (dp_ws - dp_base).abs() / dp_base.abs().max(1e-12);
    let err_ana_ws = (dp_ws - dp_ana_ws).abs() / dp_ana_ws.abs().max(1e-12);
    let err_ana_base = (dp_base - dp_ana_base).abs() / dp_ana_base.abs().max(1e-12);
    assert!(
        dp_diff_rel < 2e-3,
        "steady-state dp changed: ws={dp_ws:.3} vs base={dp_base:.3} (rel={dp_diff_rel:.4e})"
    );
    assert!(
        err_ana_ws < 0.02,
        "Weiss-Smith analytic err too large: {err_ana_ws:.4} (baseline {err_ana_base:.4})"
    );
}

// ─── Setup-once regression tests for quasi-steady couplers ───────────────────

#[derive(Clone, Copy, Debug, Default)]
struct SetupRunCounter {
    setup_runs: usize,
    post_setup_runs: usize,
}

fn count_setup_run(mut c: grass_scheduler::ResMut<SetupRunCounter>) {
    c.setup_runs += 1;
}

fn count_post_setup_run(mut c: grass_scheduler::ResMut<SetupRunCounter>) {
    c.post_setup_runs += 1;
}

fn build_plugin_soil_subapp_4x4(with_thermal: bool) -> App {
    use grass_io::Config;
    use peri_atom::{PeriAtomPlugin, PeriLatticePlugin};
    use peri_thermal::PeriThermalPlugin;
    use soil_core::{CommunicationPlugin, DomainPlugin, GroupPlugin, NeighborPlugin, RunPlugin};

    let toml_cfg = if with_thermal {
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 1.0
y_low = 0.0
y_high = 1.0
z_low = 0.0
z_high = 0.25
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.4
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.3

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [1.0, 1.0, 0.25]
spacing = 0.25
dim = 2

[peri_thermal]
conductivity = 1.0
heat_capacity = 1000.0
initial_temp = 300.0

[run]
steps = 10
dt = 1.0e-5
thermo = 10
"#
    } else {
        r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 1.0
y_low = 0.0
y_high = 1.0
z_low = 0.0
z_high = 0.25
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.4
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.3

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [1.0, 1.0, 0.25]
spacing = 0.25
dim = 2

[run]
steps = 10
dt = 1.0e-5
thermo = 10
"#
    };

    let mut peri = App::new();
    peri.add_resource(Config::from_str(toml_cfg));
    peri.add_resource(SetupRunCounter::default());
    peri.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    if with_thermal {
        peri.add_plugins(PeriThermalPlugin);
    }
    peri.add_setup_system(count_setup_run, ScheduleSetupSet::Setup);
    peri.add_setup_system(count_post_setup_run, ScheduleSetupSet::PostSetup);
    peri
}

fn build_minimal_cfd_subapp_with_setup_counter() -> App {
    use cfd_riemann::Rusanov;

    let cfg_mesh = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 0.25],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_resource(SetupRunCounter::default());
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(|_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, 101_325.0, 300.0))
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(|_| 0.9))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: Some(1.0e-5),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
    cfd.add_setup_system(count_setup_run, ScheduleSetupSet::Setup);
    cfd.add_setup_system(count_post_setup_run, ScheduleSetupSet::PostSetup);
    cfd
}

#[test]
fn couple_peri_cfd_momentum_quasi_steady_prepares_plugin_backed_subapps_exactly_once() {
    let _mpi = mpi_test_guard();
    use soil_core::Atom;

    let peri = build_plugin_soil_subapp_4x4(false);
    let cfd = build_minimal_cfd_subapp_with_setup_counter();
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 4,
        min_substeps: 1,
        check_interval: 2,
        consecutive_checks: 1,
        rel_residual_tol: 1e-3,
        abs_residual_tol: 1e-6,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    let mut parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        PorosityConfig::default(),
        DragConfig::default(),
        PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 1.0e-8,
            forchheimer: 0.0,
        }),
        1.0e-3,
        qs_cfg,
    );

    let peri_counts = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts.setup_runs, 1, "peri Setup ran more than once");
    assert_eq!(
        peri_counts.post_setup_runs, 1,
        "peri PostSetup ran more than once"
    );
    assert_eq!(cfd_counts.setup_runs, 1, "cfd Setup ran more than once");
    assert_eq!(
        cfd_counts.post_setup_runs, 1,
        "cfd PostSetup ran more than once"
    );

    let nlocal_before = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(
        nlocal_before, 16,
        "PeriLatticePlugin should insert 4x4=16 points once, not 32"
    );

    // Ticking the parent must not re-run sub-App Setup schedules.
    parent.run();
    parent.run();

    let peri_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts_after.setup_runs, 1);
    assert_eq!(peri_counts_after.post_setup_runs, 1);
    assert_eq!(cfd_counts_after.setup_runs, 1);
    assert_eq!(cfd_counts_after.post_setup_runs, 1);

    let nlocal_after = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(nlocal_after, 16);
    let exported = inspect_subapp_resource::<PeriPointSet, usize>(&parent, "cfd", |s| {
        s.points.len()
    });
    assert_eq!(exported, 16);
}

#[test]
fn couple_peri_cfd_thermal_quasi_steady_prepares_plugin_backed_subapps_exactly_once() {
    let _mpi = mpi_test_guard();
    use soil_core::Atom;

    let peri = build_plugin_soil_subapp_4x4(true);
    let cfd = build_minimal_cfd_subapp_with_setup_counter();
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 4,
        min_substeps: 1,
        check_interval: 2,
        consecutive_checks: 1,
        rel_residual_tol: 1e-3,
        abs_residual_tol: 1e-6,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    let mut parent = couple_peri_cfd_thermal_quasi_steady(
        peri,
        cfd,
        PorosityConfig::default(),
        HeatTransferCorrelation::WakaoKaguei {
            d_p: 1.0e-3,
            mu_g: 1.85e-5,
            k_g: 0.026,
            pr: 0.71,
        },
        1.0e-3,
        qs_cfg,
        1,
    );

    let peri_counts = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts.setup_runs, 1, "peri Setup ran more than once");
    assert_eq!(
        peri_counts.post_setup_runs, 1,
        "peri PostSetup ran more than once"
    );
    assert_eq!(cfd_counts.setup_runs, 1, "cfd Setup ran more than once");
    assert_eq!(
        cfd_counts.post_setup_runs, 1,
        "cfd PostSetup ran more than once"
    );

    let nlocal_before = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(
        nlocal_before, 16,
        "PeriLatticePlugin should insert 4x4=16 points once, not 32"
    );

    // Ticking the parent must not re-run sub-App Setup schedules.
    parent.run();
    parent.run();

    let peri_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts_after.setup_runs, 1);
    assert_eq!(peri_counts_after.post_setup_runs, 1);
    assert_eq!(cfd_counts_after.setup_runs, 1);
    assert_eq!(cfd_counts_after.post_setup_runs, 1);

    let nlocal_after = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(nlocal_after, 16);
    let exported = inspect_subapp_resource::<PeriPointSet, usize>(&parent, "cfd", |s| {
        s.points.len()
    });
    assert_eq!(exported, 16);
}

#[test]
fn moving_bed_quasi_steady_refresh_preserves_intrinsic_pressure_and_soa_capacity() {
    let _mpi = mpi_test_guard();
    use field_core::FvMesh;
    use grass_multi::SubApps;
    use soil_core::Atom;

    let nx = 24usize;
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let dx = lx / nx as f64;
    let vc = dx * ly * lz;
    let p_amb = 101_325.0;
    let t_amb = 300.0;
    let rho_amb = p_amb / (R_GAS * t_amb);
    let phi_bed = 0.45;
    let eps_bed = 1.0 - phi_bed;

    // Quiescent uniform-pressure periodic box so any Delta p = -(Delta eps / eps) p_amb
    // shock from an unpreserved porosity jump would immediately show up as a ~45-80 kPa
    // acoustic disturbance.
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
    bcs.set(BoundarySide::XLo, cfd_boundary::Periodic);
    bcs.set(BoundarySide::XHi, cfd_boundary::Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let slab_i0 = 6usize;
    let slab_i1 = 12usize;
    let mut initial_pts = Vec::new();
    for i in slab_i0..slab_i1 {
        initial_pts.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi_bed * vc,
        });
    }
    let peri = build_peri_subapp(&initial_pts, 1500.0, 1.0e-3);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 {
            eps_bed
        } else {
            1.0
        };
        eos.prim_to_cons(&PrimVar::new(rho_amb, 0.0, 0.0, 0.0, p_amb, t_amb)) * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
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
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::CellExactPointImplicit,
    };
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 200,
        min_substeps: 4,
        check_interval: 4,
        consecutive_checks: 1,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-9,
        state_change_tol: 1e-9,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let mut parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 1.0e-7,
            forchheimer: 0.0,
        }),
        0.05,
        qs_cfg,
    );

    // Macro-step 1: establishes initial deposited porosity and quiescent equilibrium.
    parent.run();
    let cap_after_step1 = inspect_subapp_resource::<QuasiSteadySoaBuffers, usize>(
        &parent,
        "cfd",
        |b| b.prev_eps.capacity(),
    );
    assert!(cap_after_step1 >= nx);

    // Shift the porous bed by 3 cells (large Delta eps = +/- 0.45 in vacated/newly
    // occupied cells, which without intrinsic preservation would inject a ~83 kPa shock).
    with_subapp_resource::<Atom>(&parent, "peri", |atoms| {
        for i in 0..(atoms.nlocal() as usize) {
            atoms.pos[i][0] += 3.0 * dx;
        }
    });

    // Macro-step 2: export_peri_points updates PeriPointSet, then
    // tick_cfd_quasi_steady_system -> advance_subapp_quasi_steady automatically
    // rescales U_eps *= eps_new / eps_old before marching.
    parent.run();

    let driver = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .expect("QuasiSteadyDriverState");
    let rep2 = driver.last_report.expect("last_report");
    assert!(
        rep2.max_eps_change_rescaled > 0.40,
        "expected large porosity jump (> 0.40), got {:.4}",
        rep2.max_eps_change_rescaled
    );
    assert!(
        rep2.converged,
        "moving-bed refresh should stay at quiescent equilibrium and converge immediately: {rep2:?}"
    );
    assert!(
        rep2.substeps <= qs_cfg.min_substeps + qs_cfg.check_interval,
        "expected immediate convergence with zero shock, took {} substeps",
        rep2.substeps
    );

    let (max_p_err, max_rho_err, max_u, cap_after_step2) =
        inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let mut mp = 0.0f64;
                let mut mr = 0.0f64;
                let mut mu = 0.0f64;
                for c in 0..mesh.n_cells_total() {
                    if !mesh.is_local_cell(c) {
                        continue;
                    }
                    let u_intr = state.u[c] * (1.0 / por.eps[c]);
                    let pr = eos.cons_to_prim(&u_intr);
                    mp = mp.max((pr.p - p_amb).abs() / p_amb);
                    mr = mr.max((pr.rho - rho_amb).abs() / rho_amb);
                    mu = mu.max(pr.u.abs().max(pr.v.abs()).max(pr.w.abs()));
                }
                let cap = inspect_subapp_resource::<QuasiSteadySoaBuffers, usize>(
                    &parent,
                    "cfd",
                    |b| b.prev_eps.capacity(),
                );
                (mp, mr, mu, cap)
            })
        });
    assert!(
        max_p_err < 1.0e-12,
        "artificial pressure shock detected across moving-bed refresh: max rel dp = {max_p_err:.3e}"
    );
    assert!(
        max_rho_err < 1.0e-12,
        "intrinsic density drift across moving-bed refresh: max rel drho = {max_rho_err:.3e}"
    );
    assert!(
        max_u < 1.0e-11,
        "spurious velocity across moving-bed refresh: max |u| = {max_u:.3e}"
    );
    assert_eq!(
        cap_after_step2, cap_after_step1,
        "QuasiSteadySoaBuffers::prev_eps reallocated during moving-bed refresh"
    );

    // Explicit pre-advance helper (`redeposit_subapp_preserve_intrinsic`) followed by
    // `advance_subapp_quasi_steady` must NOT double-rescale.
    with_subapp_resource::<PeriPointSet>(&parent, "cfd", |pts| {
        for p in &mut pts.points {
            p.pos[0] += 2.0 * dx;
        }
    });
    let (pre_delta, rep3) = {
        let cell = parent
            .resource_cell(std::any::TypeId::of::<SubApps>())
            .unwrap();
        let mut br = cell.borrow_mut();
        let subs = br.downcast_mut::<SubApps>().unwrap();
        let d = redeposit_subapp_preserve_intrinsic(subs, "cfd");
        let r = advance_subapp_quasi_steady(subs, "cfd", 0.05, &qs_cfg);
        (d, r)
    };
    assert!(
        pre_delta > 0.40,
        "expected pre-advance redeposit delta > 0.40, got {pre_delta}"
    );
    assert_eq!(
        rep3.max_eps_change_rescaled, 0.0,
        "advance_subapp_quasi_steady must not double-rescale after explicit redeposit"
    );
    assert!(rep3.converged);
    let max_p_err3 = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let mut mp = 0.0f64;
            for c in 0..mesh.n_cells_total() {
                if !mesh.is_local_cell(c) {
                    continue;
                }
                let p = cell_intrinsic_pressure(&state, &por, &eos, c);
                mp = mp.max((p - p_amb).abs() / p_amb);
            }
            mp
        })
    });
    assert!(
        max_p_err3 < 1.0e-12,
        "pressure error after explicit redeposit + advance: {max_p_err3:.3e}"
    );
}

#[test]
fn direct_porosity_update_preserve_intrinsic_helper_avoids_pressure_shock() {
    let _mpi = mpi_test_guard();
    use field_core::FvMesh;
    let nx = 16usize;
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.1, 0.1],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, cfd_boundary::Periodic);
    bcs.set(BoundarySide::XHi, cfd_boundary::Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let p_amb = 101_325.0;
    let t_amb = 300.0;
    let rho_amb = p_amb / (R_GAS * t_amb);
    let eps0 = 0.85;

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_amb, 0.0, 0.0, 0.0, p_amb, t_amb)) * eps0
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps0))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    cfd.prepare();

    let n_total = cfd
        .get_resource_ref::<UniformMesh>()
        .unwrap()
        .n_cells_total();
    let new_eps: Vec<f64> = (0..n_total)
        .map(|c| if c % 2 == 0 { 0.40 } else { 0.95 })
        .collect();
    let max_delta = update_app_porosity_preserve_intrinsic(&mut cfd, &new_eps, 1e-6);
    assert!((max_delta - 0.45).abs() < 1e-12, "max_delta={max_delta}");

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 100,
        min_substeps: 4,
        check_interval: 4,
        consecutive_checks: 1,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-9,
        state_change_tol: 1e-9,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    let rep = advance_porous_flow_quasi_steady(&mut cfd, 0.1, &qs_cfg);
    assert!(
        rep.converged,
        "direct porosity refresh did not converge: {rep:?}"
    );

    let mesh = cfd.get_resource_ref::<UniformMesh>().unwrap();
    let reg = cfd.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let p = cell_intrinsic_pressure(&state, &por, &eos, c);
        assert!(
            (p - p_amb).abs() / p_amb < 1.0e-12,
            "cell {c} pressure deviated after direct porosity refresh: p={p:.6}"
        );
    }
}
