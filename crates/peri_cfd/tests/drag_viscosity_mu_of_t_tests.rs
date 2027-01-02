//! Analytical 1-D Darcy pressure-drop tests for constant and temperature-dependent
//! `μ(T_gas)` via [`cfd_eos::Viscosity`] and [`DragViscosity`].

mod common;

use std::sync::Arc;

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas, ThermallyPerfectGas, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
    ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn gauss_legendre_5(a: f64, b: f64, f: impl Fn(f64) -> f64) -> f64 {
    const NODES: [f64; 5] = [
        -0.906_179_845_938_664,
        -0.538_469_310_105_683_1,
        0.0,
        0.538_469_310_105_683_1,
        0.906_179_845_938_664,
    ];
    const WEIGHTS: [f64; 5] = [
        0.236_926_885_056_189_1,
        0.478_628_670_499_366_5,
        0.568_888_888_888_888_9,
        0.478_628_670_499_366_5,
        0.236_926_885_056_189_1,
    ];
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for (&xi, &wi) in NODES.iter().zip(WEIGHTS.iter()) {
        sum += wi * f(mid + half * xi);
    }
    half * sum
}

fn empty_cfd_state(n: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::default(); n],
        u0: vec![ConsVar::default(); n],
        rhs: vec![ConsVar::default(); n],
    }
}

#[test]
fn drag_config_and_drag_viscosity_unit_contract() {
    let _mpi = mpi_test_guard();
    let cfg = DragConfig::default();
    assert_eq!(cfg.mu_at(None, 300.0), 1.85e-5);
    assert_eq!(cfg.mu_at(None, 2000.0), 1.85e-5);
    assert_eq!(cfg.viscosity_law(), Viscosity::Constant(1.85e-5));

    let v_const = DragViscosity::constant(3.2e-5);
    assert_eq!(cfg.mu_at(Some(v_const.0), 2000.0), 3.2e-5);
    assert_eq!(v_const.mu(2000.0), 3.2e-5);

    let v_suth = DragViscosity::sutherland();
    let mu_300 = v_suth.mu(300.0);
    let mu_2000 = v_suth.mu(2000.0);
    assert_eq!(cfg.mu_at(Some(Viscosity::Sutherland), 2000.0), mu_2000);
    assert!((mu_300 - Viscosity::Sutherland.mu(300.0)).abs() < 1e-18);
    assert!(
        mu_2000 / 1.85e-5 > 3.0,
        "Sutherland mu(2000 K)={mu_2000:.3e} should exceed constant 1.85e-5 by > 3x"
    );
    assert_eq!(v_suth.mu(0.0), Viscosity::Sutherland.mu(1.0));
    assert_eq!(DragViscosity::from(Viscosity::Sutherland), v_suth);
}

#[test]
fn darcy_1d_nonisothermal_local_force_and_integral_dp_exact() {
    let _mpi = mpi_test_guard();
    let nx = 40usize;
    let length = 0.04;
    let dx = length / nx as f64;
    let eps = 0.85;
    let phi = 1.0 - eps;
    let k_perm = 1.0e-10;
    let u_sup = 0.1;
    let u_g = u_sup / eps;
    let p0 = 101_325.0;
    let t_cold = 300.0;
    let t_hot = 2000.0;

    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, dx, dx],
        ..Default::default()
    });
    let ng = mesh.n_ghost();
    let v_cell = dx * dx * dx;

    let points: Vec<PeriPoint> = (0..nx)
        .map(|i| PeriPoint {
            id: i as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx],
            vel: [0.0, 0.0, 0.0],
            volume: phi * v_cell,
        })
        .collect();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let mut porosity = PorosityField::default();
    porosity.reset_pure_gas(mesh.n_cells_total());
    deposit_solid_fraction(&mesh, &points, &mut porosity, por_cfg);

    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: k_perm,
        forchheimer: 0.0,
    });

    let eos_list: Vec<(&str, Box<dyn Eos>)> = vec![
        ("IdealGas", Box::new(IdealGas::air())),
        ("ThermallyPerfectGas", Box::new(ThermallyPerfectGas::air())),
    ];
    let visc_cases: [(&str, Option<Viscosity>); 3] = [
        ("const_fallback", None),
        ("const_override", Some(Viscosity::Constant(4.2e-5))),
        ("sutherland", Some(Viscosity::Sutherland)),
    ];
    let integrations = [
        DragIntegration::Explicit,
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ];

    for (eos_name, eos) in &eos_list {
        for &(visc_name, visc_law) in &visc_cases {
            for &integration in &integrations {
                let mut state = empty_cfd_state(mesh.n_cells_total());
                for i in 0..nx {
                    let x = (i as f64 + 0.5) * dx;
                    let t_x = t_cold + (t_hot - t_cold) * (x / length);
                    let rho_x = p0 / (eos.r_gas() * t_x);
                    let u_intr = eos.prim_to_cons(&PrimVar::new(rho_x, u_g, 0.0, 0.0, p0, t_x));
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    state.u[c] = u_intr * eps;
                }
                let drag_cfg = DragConfig {
                    viscosity: 1.85e-5,
                    include_pressure_grad: false,
                    include_drag_work: true,
                    stage_weights: StageWeightScheme::TvdRk3,
                    phi_min: 1e-12,
                    integration,
                };
                let dt = if integration == DragIntegration::Explicit {
                    0.0
                } else {
                    1.0e-9
                };
                let mut forces = Vec::new();
                let totals = assemble_darcy_forchheimer_exchange_with_viscosity(
                    &mesh,
                    &mut state,
                    &porosity,
                    eos.as_ref(),
                    &points,
                    &perm,
                    por_cfg,
                    drag_cfg,
                    visc_law,
                    dt,
                    &mut forces,
                );

                let cons_err = (totals.cfd_drag_sink[0] + totals.pd_drag_force[0]).abs()
                    / totals.pd_drag_force[0].abs().max(1e-30);
                assert!(
                    cons_err < 1e-13,
                    "{eos_name}/{visc_name}/{integration:?}: momentum conservation error {cons_err:.3e}"
                );

                let mut dp_num = 0.0;
                for i in 0..nx {
                    let x = (i as f64 + 0.5) * dx;
                    let t_x = t_cold + (t_hot - t_cold) * (x / length);
                    let rho_x = p0 / (eos.r_gas() * t_x);
                    let mu_x = drag_cfg.mu_at(visc_law, t_x);
                    let c = mesh.idx_raw(i + ng, ng, ng);

                    let beta_d = eps * eps * mu_x / k_perm;
                    let expected_rhs_u = if integration == DragIntegration::Explicit {
                        -beta_d * u_g
                    } else {
                        let m_bulk = eps * rho_x;
                        -beta_d * u_g / (1.0 + dt * beta_d / m_bulk)
                    };
                    let got_rhs_u = state.rhs[c].rho_u;
                    let rel = (got_rhs_u - expected_rhs_u).abs() / expected_rhs_u.abs();
                    assert!(
                        rel < 1e-12,
                        "{eos_name}/{visc_name}/{integration:?} cell {i}: rhs_u={got_rhs_u:.6e}, expected={expected_rhs_u:.6e}, rel={rel:.3e}"
                    );
                    dp_num += (-got_rhs_u / eps) * dx;
                }

                if integration == DragIntegration::Explicit {
                    let dp_exact = (u_sup / k_perm)
                        * gauss_legendre_5(0.0, length, |x| {
                            let t_x = t_cold + (t_hot - t_cold) * (x / length);
                            drag_cfg.mu_at(visc_law, t_x)
                        });
                    let int_rel = (dp_num - dp_exact).abs() / dp_exact;
                    assert!(
                        int_rel < 1e-4,
                        "{eos_name}/{visc_name}: integrated dp={dp_num:.6}, exact={dp_exact:.6}, rel={int_rel:.3e}"
                    );
                }
            }
        }
    }
}

fn run_1d_steady_darcy_slab(
    use_real_gas: bool,
    t0: f64,
    drag_visc: Option<Viscosity>,
    const_mu: f64,
) -> (f64, f64, f64) {
    let nx = 60usize;
    let dx = 1.0e-3;
    let slab_i0 = 15usize;
    let slab_i1 = 45usize;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let eps = 0.85;
    let phi = 1.0 - eps;
    let k_perm = 2.0e-9;
    let p_out = 101_325.0;
    let u_sup = 2.0;

    let eos_arc: Arc<dyn Eos> = if use_real_gas {
        Arc::new(ThermallyPerfectGas::air())
    } else {
        Arc::new(IdealGas::air())
    };
    let r_gas = eos_arc.r_gas();
    let rho_in = p_out / (r_gas * t0);

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [nx as f64 * dx, dx, dx],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho_in,
            u: u_sup,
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
        let in_slab = x[0] >= slab_i0 as f64 * dx && x[0] <= slab_i1 as f64 * dx;
        let e = if in_slab { eps } else { 1.0 };
        let prim = PrimVar::new(rho_in, u_sup / e, 0.0, 0.0, p_out, t0);
        let u_intr = if use_real_gas {
            ThermallyPerfectGas::air().prim_to_cons(&prim)
        } else {
            IdealGas::air().prim_to_cons(&prim)
        };
        u_intr * e
    };

    let v_cell = dx * dx * dx;
    let points: Vec<PeriPoint> = (slab_i0..slab_i1)
        .map(|i| PeriPoint {
            id: (i - slab_i0) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx],
            vel: [0.0, 0.0, 0.0],
            volume: phi * v_cell,
        })
        .collect();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let law = PermeabilityLaw::Constant {
        permeability: k_perm,
        forchheimer: 0.0,
    };
    let drag_cfg = DragConfig {
        viscosity: const_mu,
        include_pressure_grad: false,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let mut drag_plugin = DarcyForchheimerPlugin::uniform(drag_cfg, law.clone());
    if let Some(v) = drag_visc {
        drag_plugin = drag_plugin.with_viscosity(v);
    }

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas));
    if use_real_gas {
        app.add_plugins(ThermallyPerfectGasPlugin::air());
    } else {
        app.add_plugins(IdealGasPlugin);
    }
    app.add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ))
        .add_plugins(drag_plugin);

    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points });
    app.add_resource(DepositionStats::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.prepare();

    for _ in 0..9000 {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ng = mesh.n_ghost();
    let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
    let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
    let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
    let p_up = cell_intrinsic_pressure(&state, &por, eos_arc.as_ref(), c_up);
    let p_dn = cell_intrinsic_pressure(&state, &por, eos_arc.as_ref(), c_dn);
    let mdot = state.u[c_mid].rho_u;
    let u_mid_intr = state.u[c_mid] * (1.0 / por.eps[c_mid]);
    let t_mid = eos_arc.cons_to_prim(&u_mid_intr).t;
    let mu_expected = drag_cfg.mu_at(drag_visc, t_mid);
    let dp_analytic = compressible_darcy_forchheimer_dp(
        &law, eps, slab_len, mdot, mu_expected, t_mid, p_dn,
    );
    (p_up - p_dn, dp_analytic, t_mid)
}

#[test]
fn darcy_1d_steady_slab_constant_vs_sutherland_hot_char_ideal_and_real_gas() {
    let _mpi = mpi_test_guard();
    let t_hot = 2000.0;
    let mu_const = 1.85e-5;

    let (dp_const, dp_const_exact, _) =
        run_1d_steady_darcy_slab(false, t_hot, None, mu_const);
    let err_const = (dp_const - dp_const_exact).abs() / dp_const_exact;
    assert!(
        err_const < 0.02,
        "constant-mu hot-char slab dp={dp_const:.3}, exact={dp_const_exact:.3}, rel={err_const:.4}"
    );

    let (dp_suth_ideal, dp_suth_ideal_exact, t_mid_ideal) =
        run_1d_steady_darcy_slab(false, t_hot, Some(Viscosity::Sutherland), mu_const);
    let err_suth_ideal = (dp_suth_ideal - dp_suth_ideal_exact).abs() / dp_suth_ideal_exact;
    assert!(
        err_suth_ideal < 0.02,
        "Sutherland IdealGas hot-char slab dp={dp_suth_ideal:.3}, exact={dp_suth_ideal_exact:.3}, rel={err_suth_ideal:.4}"
    );

    let expected_ratio = Viscosity::Sutherland.mu(t_mid_ideal) / mu_const;
    let got_ratio = dp_suth_ideal / dp_const;
    assert!(
        (got_ratio - expected_ratio).abs() / expected_ratio < 0.04,
        "hot-char dp ratio: got {got_ratio:.3}, expected {expected_ratio:.3}"
    );

    let (dp_suth_real, dp_suth_real_exact, _) =
        run_1d_steady_darcy_slab(true, t_hot, Some(Viscosity::Sutherland), mu_const);
    let err_suth_real = (dp_suth_real - dp_suth_real_exact).abs() / dp_suth_real_exact;
    assert!(
        err_suth_real < 0.02,
        "Sutherland ThermallyPerfectGas hot-char slab dp={dp_suth_real:.3}, exact={dp_suth_real_exact:.3}, rel={err_suth_real:.4}"
    );
}

#[test]
fn res_viscosity_does_not_override_constant_drag_config() {
    let _mpi = mpi_test_guard();
    let nx = 8usize;
    let dx = 1.0e-3;
    let eps = 0.85;
    let phi = 1.0 - eps;
    let p0 = 101_325.0;
    let t_hot = 2000.0;
    let u_g = 1.0;
    let mu_const = 1.85e-5;
    let k_perm = 1.0e-9;

    let run_one = |add_ns_visc: bool| -> f64 {
        let cfg_mesh = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [nx as f64 * dx, dx, dx],
            ..Default::default()
        };
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let eos = IdealGas::air();
        let rho = p0 / (eos.r_gas() * t_hot);
        let init_gas = move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho, u_g, 0.0, 0.0, p0, t_hot)) * eps
        };
        let v_cell = dx * dx * dx;
        let points: Vec<PeriPoint> = (0..nx)
            .map(|i| PeriPoint {
                id: i as u64,
                pos: [(i as f64 + 0.5) * dx, 0.5 * dx, 0.5 * dx],
                vel: [0.0, 0.0, 0.0],
                volume: phi * v_cell,
            })
            .collect();
        let drag_cfg = DragConfig {
            viscosity: mu_const,
            include_pressure_grad: false,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::Explicit,
        };
        let law = PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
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
                fixed_dt: Some(1.0e-7),
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::MonotonizedCentral,
            ))
            .add_plugins(DarcyForchheimerPlugin::uniform(drag_cfg, law));
        if add_ns_visc {
            app.add_resource(Viscosity::Sutherland);
        }
        app.add_resource(PorosityConfig {
            kernel: DepositionKernel::NearestCell,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        });
        app.add_resource(PeriPointSet { points });
        app.add_resource(DepositionStats::default());
        app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
        app.prepare();
        app.run();

        let f = app
            .get_resource_ref::<InterphaseForceField>()
            .unwrap()
            .total_pd_drag_force[0];
        f
    };

    let f_without_ns = run_one(false);
    let f_with_ns = run_one(true);
    assert_eq!(
        f_without_ns, f_with_ns,
        "Res<Viscosity> must not silently alter constant-mu DragConfig"
    );
}

#[test]
fn point_implicit_drag_precond_honors_drag_viscosity() {
    let _mpi = mpi_test_guard();
    let dx = 1.0e-3;
    let eps = 0.85;
    let k_perm = 1.0e-10;
    let p0 = 101_325.0;
    let t_hot = 2000.0;
    let u_g = 2.0;
    let dt = 1.0e-5;
    let eos = IdealGas::air();
    let rho = p0 / (eos.r_gas() * t_hot);
    let u_bulk = eos.prim_to_cons(&PrimVar::new(rho, u_g, 0.0, 0.0, p0, t_hot)) * eps;
    let rhs0 = ConsVar::new(0.0, 100.0, 0.0, 0.0, 0.0);

    let cfg_mesh = UniformMeshConfig {
        nx: 4,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [4.0 * dx, dx, dx],
        ..Default::default()
    };
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_| u_bulk))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(IdealGasPlugin)
        .add_resource(SolverState {
            dt,
            ..SolverState::default()
        })
        .add_resource(DragConfig::default())
        .add_resource(DragViscosity::sutherland())
        .add_resource(DragPrecondLaw(PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
        }));
    app.add_update_system(
        point_implicit_drag_pre_update_system::<UniformMesh>,
        MeshScheduleSet::PreUpdate,
    );
    app.prepare();
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let n = mesh.n_cells_total();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        for c in 0..n {
            state.u[c] = u_bulk;
            state.rhs[c] = rhs0;
            por.eps[c] = eps;
        }
    }
    app.run();

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let c = mesh.idx_raw(1, 1, 1);

    let mu_suth = Viscosity::Sutherland.mu(t_hot);
    let beta_d = eps * eps * mu_suth / k_perm;
    let alpha = dt * beta_d / (eps * rho);
    let expected_rhs_u = rhs0.rho_u / (1.0 + alpha);
    let rel = (state.rhs[c].rho_u - expected_rhs_u).abs() / expected_rhs_u.abs();
    assert!(
        rel < 1e-12,
        "point_implicit_drag_pre_update_system did not honor DragViscosity: got {:.6e}, expected {:.6e}, rel={rel:.3e}",
        state.rhs[c].rho_u,
        expected_rhs_u
    );
}
