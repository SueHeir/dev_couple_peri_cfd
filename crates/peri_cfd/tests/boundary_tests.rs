//! Unit and integration tests for reusable volume-averaged boundary conditions
//! (`peri_cfd::boundary`), covering constant-`ε` wrapping (`VolumeAveragedBc`),
//! harvested `PorousSubsonicInflow` / `PorousPressureOutlet`, and field-aware
//! `VolumeAveragedBoundaryPlugin` for spatially/temporally varying `ε(x, t)`
//! throughflow drivers (Rungs F4–F6).

use cfd_boundary::{
    BoundaryCondition, BoundaryRegistry, NoSlipWall, Periodic, PressureOutlet, SlipWall,
    StructuredBoundaryPlugin, SupersonicInflow, SupersonicOutflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::{Hllc, HllcTextbook};
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn cons_max_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    let comps = [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ];
    comps
        .into_iter()
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1e-30))
        .fold(0.0f64, f64::max)
}

#[test]
fn volume_averaged_bc_wraps_stock_and_porous_bcs() {
    let eos = IdealGas::air();
    let p_int = 105_000.0;
    let t_int = 320.0;
    let rho_int = p_int / (R_GAS * t_int);
    let u_intr = eos.prim_to_cons(&PrimVar::new(rho_int, 25.0, -4.0, 1.5, p_int, t_int));

    for &eps in &[0.25, 0.5, 0.86, 1.0] {
        let u_eps = u_intr * eps;

        // 1. PorousSubsonicInflow vs VolumeAveragedBc<SubsonicVelocityTempInflow>
        let vel = [18.0, 0.0, 0.0];
        let t_in = 300.0;
        let porous_in = PorousSubsonicInflow {
            eps,
            vel,
            temp: t_in,
            r_gas: R_GAS,
        };
        let wrapped_in = VolumeAveragedBc::new(
            eps,
            SubsonicVelocityTempInflow {
                vel,
                temp: t_in,
                r_gas: R_GAS,
            },
        );
        let g_porous = porous_in.ghost(&u_eps, BoundarySide::XLo, &eos);
        let g_wrapped = wrapped_in.ghost(&u_eps, BoundarySide::XLo, &eos);
        assert!(
            cons_max_rel_diff(g_porous, g_wrapped) < 1e-15,
            "PorousSubsonicInflow mismatch at eps={eps}"
        );
        let prim_in = eos.cons_to_prim(&(g_wrapped * (1.0 / eps)));
        assert!((prim_in.p - p_int).abs() / p_int < 1e-13);
        assert!((prim_in.t - t_in).abs() / t_in < 1e-13);
        assert!((prim_in.u - vel[0]).abs() < 1e-12);
        assert!((prim_in.rho - p_int / (R_GAS * t_in)).abs() / prim_in.rho < 1e-13);
        assert_eq!(porous_in.name(), "PorousSubsonicInflow");
        assert_eq!(wrapped_in.name(), "SubsonicVelocityTempInflow");
        assert!(!wrapped_in.is_periodic());

        // 2. PorousPressureOutlet vs VolumeAveragedBc<BackPressureOutlet> vs PressureOutlet
        let p_out = 101_325.0;
        let porous_out = PorousPressureOutlet {
            eps,
            p_out,
            r_gas: R_GAS,
        };
        let wrapped_out = VolumeAveragedBc::new(eps, BackPressureOutlet { p_out, r_gas: R_GAS });
        let stock_out = VolumeAveragedBc::new(eps, PressureOutlet { p: p_out });
        let g_pout = porous_out.ghost(&u_eps, BoundarySide::XHi, &eos);
        let g_wout = wrapped_out.ghost(&u_eps, BoundarySide::XHi, &eos);
        let g_sout = stock_out.ghost(&u_eps, BoundarySide::XHi, &eos);
        assert_eq!(g_pout, g_wout);
        assert!(cons_max_rel_diff(g_wout, g_sout) < 1e-14);
        let prim_out = eos.cons_to_prim(&(g_wout * (1.0 / eps)));
        assert!((prim_out.p - p_out).abs() / p_out < 1e-13);
        assert!((prim_out.rho - rho_int).abs() / rho_int < 1e-13);
        assert!((prim_out.u - 25.0).abs() < 1e-12);
        assert_eq!(porous_out.name(), "PorousPressureOutlet");

        // 3. PressureInlet (from drag.rs) wrapped for arbitrary eps < 1
        let p_in = 108_000.0;
        let wrapped_pin = VolumeAveragedBc::new(eps, PressureInlet { p: p_in, t: t_in });
        let g_pin = wrapped_pin.ghost(&u_eps, BoundarySide::XLo, &eos);
        let prim_pin = eos.cons_to_prim(&(g_pin * (1.0 / eps)));
        assert!((prim_pin.p - p_in).abs() / p_in < 1e-13);
        assert!((prim_pin.t - t_in).abs() / t_in < 1e-13);
        assert!((prim_pin.u - 25.0).abs() < 1e-12);

        // 4. SupersonicInflow & SupersonicOutflow (Rung F6 high-speed regime)
        let sup_in = VolumeAveragedBc::new(
            eps,
            SupersonicInflow {
                rho: 0.8,
                u: 900.0,
                v: 0.0,
                w: 0.0,
                p: 50_000.0,
            },
        );
        let g_sup = sup_in.ghost(&u_eps, BoundarySide::XLo, &eos);
        let prim_sup = eos.cons_to_prim(&(g_sup * (1.0 / eps)));
        assert!((prim_sup.rho - 0.8).abs() < 1e-12);
        assert!((prim_sup.u - 900.0).abs() < 1e-9);
        assert!((prim_sup.p - 50_000.0).abs() / 50_000.0 < 1e-12);

        let sup_out = VolumeAveragedBc::new(eps, SupersonicOutflow);
        assert!(cons_max_rel_diff(sup_out.ghost(&u_eps, BoundarySide::XHi, &eos), u_eps) < 1e-15);

        // 5. SlipWall & NoSlipWall
        let slip = VolumeAveragedBc::new(eps, SlipWall);
        let g_slip = slip.ghost(&u_eps, BoundarySide::YLo, &eos);
        assert!((g_slip.rho - u_eps.rho).abs() < 1e-15);
        assert!((g_slip.rho_u - u_eps.rho_u).abs() < 1e-15);
        assert!((g_slip.rho_v + u_eps.rho_v).abs() < 1e-15);
        assert!((g_slip.rho_e - u_eps.rho_e).abs() < 1e-12);

        let noslip = VolumeAveragedBc::new(eps, NoSlipWall);
        let g_ns = noslip.ghost(&u_eps, BoundarySide::XHi, &eos);
        assert!((g_ns.rho_u + u_eps.rho_u).abs() < 1e-15);
        assert!((g_ns.rho_v + u_eps.rho_v).abs() < 1e-15);
        assert!((g_ns.rho_w + u_eps.rho_w).abs() < 1e-15);

        // 6. Periodic delegation
        let per = VolumeAveragedBc::new(eps, Periodic);
        assert!(per.is_periodic());
        assert_eq!(per.ghost(&u_eps, BoundarySide::ZLo, &eos), u_eps);
    }
}

#[test]
fn volume_averaged_bc_custom_gas_constant() {
    let r_custom = 415.0;
    let eos = IdealGas {
        gamma: 1.35,
        r_gas: r_custom,
    };
    let eps = 0.65;
    let p_int = 120_000.0;
    let t_int = 600.0;
    let rho_int = p_int / (r_custom * t_int);
    let u_eps = eos.prim_to_cons(&PrimVar::new(rho_int, 15.0, 0.0, 0.0, p_int, t_int)) * eps;

    let inflow = VolumeAveragedBc::new(
        eps,
        SubsonicVelocityTempInflow {
            vel: [12.0, 0.0, 0.0],
            temp: 450.0,
            r_gas: r_custom,
        },
    );
    let g_in = inflow.ghost(&u_eps, BoundarySide::XLo, &eos);
    let prim_in = eos.cons_to_prim(&(g_in * (1.0 / eps)));
    assert!((prim_in.rho - p_int / (r_custom * 450.0)).abs() / prim_in.rho < 1e-13);
    assert!((prim_in.t - 450.0).abs() / 450.0 < 1e-13);

    let outlet = VolumeAveragedBc::new(
        eps,
        BackPressureOutlet {
            p_out: 100_000.0,
            r_gas: r_custom,
        },
    );
    let g_out = outlet.ghost(&u_eps, BoundarySide::XHi, &eos);
    let prim_out = eos.cons_to_prim(&(g_out * (1.0 / eps)));
    assert!((prim_out.p - 100_000.0).abs() / 100_000.0 < 1e-13);
    assert!((prim_out.t - 100_000.0 / (rho_int * r_custom)).abs() / prim_out.t < 1e-13);
}

#[test]
#[should_panic(expected = "VolumeAveragedBc requires 0 < eps <= 1")]
fn volume_averaged_bc_rejects_zero_eps() {
    let _ = VolumeAveragedBc::new(0.0, SlipWall);
}

#[test]
#[should_panic(expected = "VolumeAveragedBc requires 0 < eps <= 1")]
fn volume_averaged_bc_rejects_eps_above_one() {
    let _ = VolumeAveragedBc::new(1.01, SlipWall);
}

#[test]
#[should_panic(expected = "VolumeAveragedBc requires 0 < eps <= 1")]
fn volume_averaged_bc_rejects_nan_eps() {
    let _ = VolumeAveragedBc::new(f64::NAN, SlipWall);
}

#[test]
fn volume_averaged_boundary_plugin_preserves_freestream_across_spatially_varying_eps() {
    let eos = IdealGas::air();
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u0 = 40.0;

    // Spatially varying porosity along the inlet/outlet boundary (y < 0.5: porous; y >= 0.5: pure gas).
    let eps_fn = |x: Vec3| if x[1] < 0.5 { 0.65 } else { 1.0 };

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 0.1],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [u0, 0.0, 0.0],
            temp: t0,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out: p0,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let e = eps_fn(x);
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * e
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    app.prepare();

    for _ in 0..30 {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");

    let mut max_dp = 0.0f64;
    let mut max_du = 0.0f64;
    let mut max_drho = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
        max_dp = max_dp.max((prim.p - p0).abs() / p0);
        max_du = max_du.max((prim.u - u0).abs() + prim.v.abs() + prim.w.abs());
        max_drho = max_drho.max((prim.rho - rho0).abs() / rho0);
    }

    assert!(max_dp < 1e-12, "spurious pressure drift across spatially varying boundary eps: {max_dp:.3e}");
    assert!(max_du < 1e-10, "spurious velocity drift across spatially varying boundary eps: {max_du:.3e}");
    assert!(max_drho < 1e-12, "spurious density drift across spatially varying boundary eps: {max_drho:.3e}");
}

#[test]
fn volume_averaged_boundary_plugin_tracks_time_varying_eps() {
    let eos = IdealGas::air();
    let p0 = 101_325.0;
    let p_out = 100_000.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u0 = 20.0;

    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.1, 0.1, 0.1],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [u0, 0.0, 0.0],
            temp: t0,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let eps_init = 0.86;
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps_init
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps_init))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: Some(1e-6),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    app.prepare();
    app.run();

    // Simulate solid compaction changing boundary void fraction from 0.86 -> 0.62
    // while keeping intrinsic gas state unchanged.
    let eps_new = 0.62;
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            por.eps[c] = eps_new;
            por.phi[c] = 1.0 - eps_new;
            state.u[c] = u_intr * eps_new;
        }
    }
    app.run();

    // Verify ghost cells on XLo and XHi now reflect eps_new and impose the
    // expected intrinsic velocity/temperature (XLo) and back pressure (XHi).
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let state = reg.expect::<CfdState>("CfdState");

    let mut checked_xlo = false;
    let mut checked_xhi = false;
    mesh.for_each_face(&mut |f| {
        if let Some(p) = f.patch {
            let side = BoundarySide::from_index(p).unwrap();
            match side {
                BoundarySide::XLo => {
                    assert!((por.eps[f.other] - eps_new).abs() < 1e-15);
                    let prim = eos.cons_to_prim(&(state.u[f.other] * (1.0 / eps_new)));
                    assert!((prim.u - u0).abs() < 1e-12);
                    assert!((prim.t - t0).abs() / t0 < 1e-12);
                    checked_xlo = true;
                }
                BoundarySide::XHi => {
                    assert!((por.eps[f.other] - eps_new).abs() < 1e-15);
                    let prim = eos.cons_to_prim(&(state.u[f.other] * (1.0 / eps_new)));
                    assert!((prim.p - p_out).abs() / p_out < 1e-12);
                    checked_xhi = true;
                }
                _ => {}
            }
        }
    });
    assert!(checked_xlo && checked_xhi);
}

#[test]
fn volume_averaged_boundary_plugin_matches_porous_bcs_in_1d_throughflow() {
    let eps = 0.72;
    let p_init = 102_000.0;
    let p_out = 100_000.0;
    let t_in = 350.0;
    let u_in = 15.0;
    let rho_init = p_init / (R_GAS * t_in);

    let build_app = |use_plugin: bool| {
        let mesh_cfg = UniformMeshConfig {
            nx: 16,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.1, 1.0, 1.0],
            ..Default::default()
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
                let eos = IdealGas::air();
                eos.prim_to_cons(&PrimVar::new(rho_init, u_in, 0.0, 0.0, p_init, t_in)) * eps
            }))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(move |_| eps));

        if use_plugin {
            let mut bcs = BoundaryRegistry::default();
            bcs.set(
                BoundarySide::XLo,
                SubsonicVelocityTempInflow {
                    vel: [u_in, 0.0, 0.0],
                    temp: t_in,
                    r_gas: R_GAS,
                },
            );
            bcs.set(
                BoundarySide::XHi,
                BackPressureOutlet {
                    p_out,
                    r_gas: R_GAS,
                },
            );
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, Periodic);
            bcs.set(BoundarySide::ZHi, Periodic);
            app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));
        } else {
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
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, Periodic);
            bcs.set(BoundarySide::ZHi, Periodic);
            app.add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs));
        }

        app.add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: Some(2e-6),
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::MonotonizedCentral,
            ));
        app.prepare();
        app
    };

    let mut app_porous = build_app(false);
    let mut app_plugin = build_app(true);
    for _ in 0..40 {
        app_porous.run();
        app_plugin.run();
    }

    let mesh = app_porous.get_resource_ref::<UniformMesh>().unwrap();
    let reg_a = app_porous.get_resource_ref::<FieldRegistry>().unwrap();
    let reg_b = app_plugin.get_resource_ref::<FieldRegistry>().unwrap();
    let state_a = reg_a.expect::<CfdState>("CfdState");
    let state_b = reg_b.expect::<CfdState>("CfdState");

    let mut max_diff = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            max_diff = max_diff.max(cons_max_rel_diff(state_a.u[c], state_b.u[c]));
        }
    }
    assert!(
        max_diff < 1e-13,
        "VolumeAveragedBoundaryPlugin diverged from PorousSubsonicInflow/PorousPressureOutlet: max_diff={max_diff:.3e}"
    );
}

#[test]
fn volume_averaged_boundary_plugin_supersonic_throughflow() {
    let eos = IdealGas::air();
    let eps = 0.80;
    let p0 = 50_000.0;
    let t0 = 250.0;
    let rho0 = p0 / (R_GAS * t0);
    let c0 = (1.4 * R_GAS * t0).sqrt();
    let u0 = 2.5 * c0; // Mach 2.5

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.1, 0.1],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho0,
            u: u0,
            v: 0.0,
            w: 0.0,
            p: p0,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    app.prepare();

    for _ in 0..30 {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");

    let mut max_rel = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
        max_rel = max_rel
            .max((prim.p - p0).abs() / p0)
            .max((prim.u - u0).abs() / u0)
            .max((prim.rho - rho0).abs() / rho0);
    }
    assert!(
        max_rel < 1e-12,
        "Mach 2.5 supersonic porous throughflow drifted: max_rel={max_rel:.3e}"
    );
}

fn isentropic_total_state(p: f64, t: f64, speed: f64, gamma: f64, r_gas: f64) -> (f64, f64) {
    let c = (gamma * r_gas * t).sqrt();
    let m = speed / c;
    let factor = 1.0 + 0.5 * (gamma - 1.0) * m * m;
    let t0 = t * factor;
    let p0 = p * factor.powf(gamma / (gamma - 1.0));
    (p0, t0)
}

#[test]
fn characteristic_subsonic_inflow_preserves_uniform_total_pressure_all_sides() {
    let cases = [
        (1.4, R_GAS, 101_325.0, 300.0, 0.08, [0.0, 0.0]),
        (1.4, R_GAS, 125_000.0, 350.0, 0.35, [12.0, -7.5]),
        (1.32, 415.0, 90_000.0, 520.0, 0.62, [-5.0, 9.0]),
    ];

    let sides = [
        (BoundarySide::XLo, 0usize, 1.0f64),
        (BoundarySide::XHi, 0, -1.0),
        (BoundarySide::YLo, 1, 1.0),
        (BoundarySide::YHi, 1, -1.0),
        (BoundarySide::ZLo, 2, 1.0),
        (BoundarySide::ZHi, 2, -1.0),
    ];

    for &(gamma, r_gas, p_inf, t_inf, mach_n, vt) in &cases {
        let eos = IdealGas { gamma, r_gas };
        let c_inf = (gamma * r_gas * t_inf).sqrt();
        let u_n = mach_n * c_inf;
        let speed = (u_n * u_n + vt[0] * vt[0] + vt[1] * vt[1]).sqrt();
        let (p0, t0) = isentropic_total_state(p_inf, t_inf, speed, gamma, r_gas);
        let rho_inf = p_inf / (r_gas * t_inf);

        let bc = CharacteristicSubsonicInflow::isentropic(p0, t0, gamma, r_gas)
            .with_tangential_vel(vt);
        assert_eq!(bc.name(), "CharacteristicSubsonicInflow");
        assert!(!bc.is_periodic());

        for &(side, axis, in_sign) in &sides {
            let mut vel = [0.0; 3];
            vel[axis] = in_sign * u_n;
            vel[(axis + 1) % 3] = vt[0];
            vel[(axis + 2) % 3] = vt[1];

            let u_intr = eos.prim_to_cons(&PrimVar::new(
                rho_inf, vel[0], vel[1], vel[2], p_inf, t_inf,
            ));
            let ghost = bc.ghost(&u_intr, side, &eos);
            let pg = eos.cons_to_prim(&ghost);
            let speed_g = (pg.u * pg.u + pg.v * pg.v + pg.w * pg.w).sqrt();
            let (p0_g, t0_g) = isentropic_total_state(pg.p, pg.t, speed_g, gamma, r_gas);

            assert!(
                (p0_g - p0).abs() / p0 < 1e-13,
                "total pressure drift on {side:?} (M_n={mach_n}): rel={:.3e}",
                (p0_g - p0).abs() / p0
            );
            assert!(
                (t0_g - t0).abs() / t0 < 1e-13,
                "total temperature drift on {side:?} (M_n={mach_n}): rel={:.3e}",
                (t0_g - t0).abs() / t0
            );
            assert!(
                cons_max_rel_diff(ghost, u_intr) < 1e-13,
                "uniform ghost state mismatch on {side:?} (M_n={mach_n}): diff={:.3e}",
                cons_max_rel_diff(ghost, u_intr)
            );
        }
    }
}

#[test]
fn characteristic_inflow_and_outlet_preserve_uniform_flow_total_pressure_in_1d_euler() {
    let eos = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (R_GAS * t_inf);
    let c_inf = (1.4 * R_GAS * t_inf).sqrt();
    let u_inf = 0.30 * c_inf;
    let (p0, t0) = isentropic_total_state(p_inf, t_inf, u_inf, 1.4, R_GAS);

    for &eps in &[1.0, 0.78] {
        let mesh_cfg = UniformMeshConfig {
            nx: 24,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [1.0, 0.1, 0.1],
            ..Default::default()
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            CharacteristicSubsonicInflow::isentropic_air(p0, t0),
        );
        bcs.set(
            BoundarySide::XHi,
            CharacteristicPressureOutlet::air(p_inf, 0.15),
        );
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, Periodic);
        bcs.set(BoundarySide::ZHi, Periodic);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
                let eos = IdealGas::air();
                eos.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf)) * eps
            }))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(move |_| eps))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::VanAlbada,
            ));
        app.prepare();

        for _ in 0..50 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let mut max_p0_err = 0.0f64;
        let mut max_p_err = 0.0f64;
        let mut max_u_err = 0.0f64;
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
            let speed = (prim.u * prim.u + prim.v * prim.v + prim.w * prim.w).sqrt();
            let (p0_c, _) = isentropic_total_state(prim.p, prim.t, speed, 1.4, R_GAS);
            max_p0_err = max_p0_err.max((p0_c - p0).abs() / p0);
            max_p_err = max_p_err.max((prim.p - p_inf).abs() / p_inf);
            max_u_err = max_u_err.max((prim.u - u_inf).abs() / u_inf);
        }

        assert!(
            max_p0_err < 1e-12,
            "uniform-flow total pressure drifted (eps={eps}): max_p0_err={max_p0_err:.3e}"
        );
        assert!(
            max_p_err < 1e-12,
            "uniform-flow static pressure drifted (eps={eps}): max_p_err={max_p_err:.3e}"
        );
        assert!(
            max_u_err < 1e-12,
            "uniform-flow velocity drifted (eps={eps}): max_u_err={max_u_err:.3e}"
        );
    }
}

#[test]
fn characteristic_pressure_outlet_absorbs_outgoing_acoustic_pulse() {
    let eos = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (R_GAS * t_inf);
    let c_inf = (1.4 * R_GAS * t_inf).sqrt();
    let u_inf = 50.0;
    let (p0, t0) = isentropic_total_state(p_inf, t_inf, u_inf, 1.4, R_GAS);
    let amp = 100.0; // small-amplitude acoustic pulse (dp / p_inf ~ 1e-3)
    let x0 = 0.45;
    let sigma = 0.06;

    // Helper: run a right-running Gaussian acoustic pulse through XHi and return
    // the peak residual |p - p_inf| / amp remaining inside the domain after the
    // pulse has exited (and any reflection has traveled back into the interior).
    let run_pulse = |outlet_alpha: Option<f64>| -> f64 {
        let nx = 128usize;
        let lx = 1.0;
        let dx = lx / nx as f64;
        let dt = 0.30 * dx / (u_inf + c_inf);
        // Time for pulse peak at x0 = 0.45 to reach x = 1.0 (~0.55/(u+c)) plus
        // time for any reflection to travel ~0.40 m back into the domain.
        let t_target = 0.55 / (u_inf + c_inf) + 0.45 / (c_inf - u_inf);
        let n_steps = (t_target / dt).ceil() as usize;

        let mesh_cfg = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, 0.1, 0.1],
            ..Default::default()
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            CharacteristicSubsonicInflow::isentropic_air(p0, t0),
        );
        match outlet_alpha {
            Some(alpha) => {
                bcs.set(
                    BoundarySide::XHi,
                    CharacteristicPressureOutlet::air(p_inf, alpha),
                );
            }
            None => {
                bcs.set(
                    BoundarySide::XHi,
                    BackPressureOutlet {
                        p_out: p_inf,
                        r_gas: R_GAS,
                    },
                );
            }
        }
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, Periodic);
        bcs.set(BoundarySide::ZHi, Periodic);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
                let eos = IdealGas::air();
                let arg = (x[0] - x0) / sigma;
                let dp = amp * (-arg * arg).exp();
                let p = p_inf + dp;
                let rho = rho_inf + dp / (c_inf * c_inf);
                let u = u_inf + dp / (rho_inf * c_inf);
                let t = p / (rho * R_GAS);
                eos.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t))
            }))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: Some(dt),
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                HllcTextbook,
                IntrinsicLimiter::VanAlbada,
            ));
        app.prepare();

        // IntegratorPlugin::rk3() executes one RK3 stage per `app.run()`.
        for _ in 0..(3 * n_steps) {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();
        let mut max_dp = 0.0f64;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let dp = eos.pressure(&state.u[c]) - p_inf;
            max_dp = max_dp.max(dp.abs());
        }
        max_dp / amp
    };

    let refl_hard = run_pulse(None);
    let refl_alpha_005 = run_pulse(Some(0.05));
    let refl_nonrefl = run_pulse(Some(0.0));

    assert!(
        refl_hard > 0.70,
        "hard BackPressureOutlet should reflect most of the acoustic pulse, got {refl_hard:.4}"
    );
    assert!(
        refl_nonrefl < 0.005,
        "CharacteristicPressureOutlet(alpha=0) reflection too large: {refl_nonrefl:.4}"
    );
    assert!(
        refl_alpha_005 < 0.55 * refl_hard && refl_nonrefl < refl_alpha_005,
        "CharacteristicPressureOutlet(alpha=0.05) should strongly damp reflection vs hard outlet: nonrefl={refl_nonrefl:.4}, alpha005={refl_alpha_005:.4}, hard={refl_hard:.4}"
    );
}

#[test]
fn characteristic_velocity_relaxed_and_outlet_steady_equivalence_and_orientation() {
    let eos = IdealGas::air();
    let p_out = 101_325.0;
    let t_in = 300.0;
    let rho_in = p_out / (R_GAS * t_in);
    let u_in = 45.0;

    // At steady state (interior u == u_in, p == p_out), both BCs reduce to
    // exact fixed-state / BackPressureOutlet regardless of alpha.
    let u_steady = eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in));
    for &alpha in &[0.0, 0.25, 0.5, 1.0] {
        let inflow =
            CharacteristicSubsonicInflow::velocity_relaxed(rho_in, [u_in, 0.0, 0.0], t_in, alpha);
        let g_in = inflow.ghost(&u_steady, BoundarySide::XLo, &eos);
        assert!(cons_max_rel_diff(g_in, u_steady) < 1e-14);

        let outlet = CharacteristicPressureOutlet::air(p_out, alpha);
        let g_out = outlet.ghost(&u_steady, BoundarySide::XHi, &eos);
        let g_bp = BackPressureOutlet {
            p_out,
            r_gas: R_GAS,
        }
        .ghost(&u_steady, BoundarySide::XHi, &eos);
        assert!(cons_max_rel_diff(g_out, g_bp) < 1e-14);
    }

    // Check sign symmetry between XHi (+x outward) and XLo (-x outward) for outlet.
    let p_pert = p_out + 500.0;
    let u_pos = eos.prim_to_cons(&PrimVar::new(rho_in, 30.0, 0.0, 0.0, p_pert, t_in));
    let u_neg = eos.prim_to_cons(&PrimVar::new(rho_in, -30.0, 0.0, 0.0, p_pert, t_in));
    let outlet = CharacteristicPressureOutlet::air(p_out, 0.25);
    let g_xhi = eos.cons_to_prim(&outlet.ghost(&u_pos, BoundarySide::XHi, &eos));
    let g_xlo = eos.cons_to_prim(&outlet.ghost(&u_neg, BoundarySide::XLo, &eos));
    assert!((g_xhi.p - g_xlo.p).abs() < 1e-12);
    assert!((g_xhi.u + g_xlo.u).abs() < 1e-12);
    assert!(g_xhi.u > 30.0, "positive dp at XHi accelerates outward +x");
    assert!(g_xlo.u < -30.0, "positive dp at XLo accelerates outward -x");

    // Check VolumeAveragedBc composition at eps = 0.65.
    let eps = 0.65;
    let wrapped = VolumeAveragedBc::new(eps, outlet);
    let g_eps = wrapped.ghost(&(u_pos * eps), BoundarySide::XHi, &eos);
    let g_intr = eos.cons_to_prim(&(g_eps * (1.0 / eps)));
    assert!((g_intr.p - g_xhi.p).abs() / g_xhi.p < 1e-13);
    assert!((g_intr.u - g_xhi.u).abs() / g_xhi.u.abs() < 1e-13);
}

#[test]
#[should_panic(expected = "CharacteristicPressureOutlet requires 0 <= alpha <= 1")]
fn characteristic_pressure_outlet_rejects_invalid_alpha() {
    let _ = CharacteristicPressureOutlet::air(101_325.0, 1.5);
}

#[test]
#[should_panic(expected = "CharacteristicSubsonicInflow requires finite p0 > 0")]
fn characteristic_subsonic_inflow_rejects_nonpositive_p0() {
    let _ = CharacteristicSubsonicInflow::isentropic_air(0.0, 300.0);
}
