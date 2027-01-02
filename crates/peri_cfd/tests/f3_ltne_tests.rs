//! Rung F3 unit & integration tests: LTNE heat-transfer correlations,
//! discrete interphase energy balance, equilibration ODE, active `peri_thermal`
//! conduction + compressible CFD total energy conservation, analytic
//! steady-throughflow slab verification, and transient zero-conduction
//! Schumann (1929) step-response integration tests.

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, BoundaryType, Domain};

fn make_periodic_domain(length: f64) -> Domain {
    Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [length, 1.0, 1.0],
        size: [length, 1.0, 1.0],
        boundary_type: [BoundaryType::Periodic; 3],
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn make_periodic_1d_cfd_app(
    nx: usize,
    length: f64,
    eps: f64,
    rho0: f64,
    t_g_fn: impl Fn(f64) -> f64 + Send + Sync + 'static,
    dt: f64,
    use_rk3: bool,
    use_muscl: bool,
) -> App {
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

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let t = t_g_fn(x[0]);
            let p = rho0 * R_GAS * t;
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p, t)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(dt),
            viscous: false,
        }));
    if use_rk3 {
        app.add_plugins(IntegratorPlugin::rk3());
    } else {
        app.add_plugins(IntegratorPlugin::euler());
    }
    if use_muscl {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    } else {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    }
    app
}

fn make_1d_peri_points(np: usize, length: f64, phi: f64) -> Vec<PeriPoint> {
    let dx = length / np as f64;
    let vol = phi * dx * 1.0 * 1.0;
    (0..np)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0, 0.0, 0.0],
            volume: vol,
        })
        .collect()
}

#[test]
fn wakao_kaguei_and_gunn_limits() {
    let _mpi = mpi_test_guard();
    let wk = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let nu0 = wk.nusselt(1.2, 0.0, 0.86).unwrap();
    assert!((nu0 - 2.0).abs() < 1e-15, "stagnant Wakao-Kaguei Nu={nu0}");

    let re: f64 = 100.0;
    let u = re * 1.85e-5 / (0.86 * 1.2 * 2.0e-3);
    let nu_expected = 2.0 + 1.1 * re.powf(0.6) * 0.71f64.cbrt();
    let nu_got = wk.nusselt(1.2, u, 0.86).unwrap();
    assert!((nu_got - nu_expected).abs() / nu_expected < 1e-14);
    assert!(
        (wk.bulk_hv(1.2, u, 0.86) - 0.14 * wk.h_per_solid_vol(1.2, u, 0.86)).abs() < 1e-12
    );

    let gunn = HeatTransferCorrelation::Gunn {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let nu_g1 = gunn.nusselt(1.2, 0.0, 1.0).unwrap();
    assert!(
        (nu_g1 - 2.0).abs() < 1e-15,
        "Gunn at eps=1, Re=0 must be 2.0, got {nu_g1}"
    );
    let eps = 0.5;
    let nu_g50_expected = (7.0 - 10.0 * eps + 5.0 * eps * eps)
        * (1.0 + 0.7 * 50.0f64.powf(0.2) * 0.71f64.cbrt())
        + (1.33 - 2.4 * eps + 1.2 * eps * eps) * 50.0f64.powf(0.7) * 0.71f64.cbrt();
    let u50 = 50.0 * 1.85e-5 / (eps * 1.2 * 2.0e-3);
    let nu_g50 = gunn.nusselt(1.2, u50, eps).unwrap();
    assert!((nu_g50 - nu_g50_expected).abs() / nu_g50_expected < 1e-14);
}

#[test]
fn interphase_heat_exchange_discrete_conservation() {
    let _mpi = mpi_test_guard();
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.6, 0.4],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let eos = IdealGas::air();
    let mut state = CfdState::default();
    use field_core::FieldData;
    state.resize(mesh.n_cells_total());
    let mut por = PorosityField::default();
    por.reset_pure_gas(mesh.n_cells_total());

    let mut points = Vec::new();
    let mut temps = Vec::new();
    let mut indices = Vec::new();
    for k in 0..8 {
        for j in 0..8 {
            for i in 0..8 {
                let x = (i as f64 + 0.37) / 8.0;
                let y = (j as f64 + 0.61) * 0.6 / 8.0;
                let z = (k as f64 + 0.23) * 0.4 / 8.0;
                let idx = points.len();
                points.push(PeriPoint {
                    id: (idx + 1) as u64,
                    pos: [x, y, z],
                    vel: [0.1, -0.05, 0.02],
                    volume: 0.14 * (1.0 * 0.6 * 0.4) / 512.0,
                });
                temps.push(300.0 + 120.0 * (2.0 * std::f64::consts::PI * x).sin());
                indices.push(idx);
            }
        }
    }

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };

    for kernel in [DepositionKernel::NearestCell, DepositionKernel::Trilinear] {
        let cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-6,
        };
        deposit_solid_fraction(&mesh, &points, &mut por, cfg);
        for c in 0..mesh.n_cells_total() {
            let x = mesh.cell_centroid(c);
            let t = 500.0 + 80.0 * (2.0 * std::f64::consts::PI * x[0]).cos();
            let rho = 1.2;
            let p = rho * R_GAS * t;
            state.u[c] =
                eos.prim_to_cons(&PrimVar::new(rho, 2.0, -0.5, 0.3, p, t)) * por.eps[c];
        }

        let mut heat = InterphaseHeatTransfer::default();
        let mut src = CfdEnergySourceField::default();
        compute_interphase_heat_exchange(
            &mesh, &state, &por, &eos, &points, &temps, &indices, cfg, &corr, &mut heat, &mut src,
        );
        let rel_err =
            (heat.total_q_watts + src.total_s_e_watts).abs() / heat.total_q_watts.abs().max(1e-30);
        assert!(
            rel_err < 1e-14,
            "kernel={kernel:?}: total_q={} total_se={} rel_err={rel_err:.3e}",
            heat.total_q_watts,
            src.total_s_e_watts
        );
    }
}

#[test]
fn equilibration_coupled_euler_and_rk3_conserves_energy() {
    let _mpi = mpi_test_guard();
    let length = 1.0;
    let nx = 16;
    let np = 32;
    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let t_g0 = 600.0;
    let t_s0 = 300.0;
    let rho_s_cs = 1.0e4;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.5e-4,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let h_v = corr.bulk_hv(rho0, 0.0, eps);
    let gamma = 1.4;
    let c_v = R_GAS / (gamma - 1.0);
    let c_g = eps * rho0 * c_v;
    let c_s = phi * rho_s_cs;
    let (_, _, t_eq, tau_eq) = equilibration_analytic(0.0, t_g0, t_s0, c_g, c_s, h_v);

    let dt = tau_eq / 100.0;
    let n_steps = 150;

    for (use_rk3, cfd_ticks) in [(false, 1usize), (true, 3usize)] {
        let points = make_1d_peri_points(np, length, phi);
        let domain = make_periodic_domain(length);
        let th_cfg = ThermalConfig {
            dim: Dim::One,
            conductivity: 10.0,
            heat_capacity: Some(rho_s_cs),
            initial_temperature: t_s0,
            surface_correction: true,
            dt: Some(dt),
            ..Default::default()
        };
        let peri = build_peri_thermal_subapp(
            &points,
            1000.0,
            dt,
            th_cfg,
            3.0 * (length / np as f64),
            domain,
        );
        let cfd = make_periodic_1d_cfd_app(nx, length, eps, rho0, move |_| t_g0, dt, use_rk3, false);
        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-6,
        };
        let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr.clone(), cfd_ticks, 1);

        let e0 = read_total_energy(&parent);
        let mut max_e_err = 0.0f64;

        for _ in 0..n_steps {
            parent.run();
            let e = read_total_energy(&parent);
            let err = (e - e0).abs() / e0.abs();
            max_e_err = max_e_err.max(err);
        }

        let t_end = n_steps as f64 * dt;
        let (tg_exact, ts_exact, _, _) = equilibration_analytic(t_end, t_g0, t_s0, c_g, c_s, h_v);
        let tg_num = mean_gas_temp(&parent, eps);
        let ts_num = mean_solid_temp(&parent);

        assert!(
            max_e_err < 1e-13,
            "use_rk3={use_rk3}: max energy conservation err={max_e_err:.3e}"
        );
        assert!(
            (tg_num - tg_exact).abs() / t_eq < 1e-2,
            "use_rk3={use_rk3}: tg_num={tg_num:.4} vs tg_exact={tg_exact:.4}"
        );
        assert!(
            (ts_num - ts_exact).abs() / t_eq < 1e-2,
            "use_rk3={use_rk3}: ts_num={ts_num:.4} vs ts_exact={ts_exact:.4}"
        );
    }
}

#[test]
fn active_conduction_plus_compressible_flow_conserves_energy_to_roundoff() {
    let _mpi = mpi_test_guard();
    let length = 1.0;
    let nx = 32;
    let np = 64;
    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let rho_s_cs = 2.0e4;
    let dt = 2.0e-5; // satisfies acoustic CFL (~3e-5) and PD conduction dt

    let points = make_1d_peri_points(np, length, phi);
    let domain = make_periodic_domain(length);
    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: 25.0,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: 300.0,
        surface_correction: true,
        dt: Some(dt),
        ..Default::default()
    };
    let peri = build_peri_thermal_subapp(
        &points,
        1000.0,
        dt,
        th_cfg,
        3.0 * (length / np as f64),
        domain,
    );
    // Set spatially non-uniform initial solid temperature to drive PD conduction.
    {
        let reg_cell = peri
            .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let reg_ref = reg_cell.borrow();
        let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("init");
        let mut th = reg.expect_mut::<PeriThermalAtom>("init");
        for i in 0..np {
            let x = pd.ref_pos[i][0];
            th.temperature[i] = 300.0 + 150.0 * (2.0 * std::f64::consts::PI * x).sin();
        }
    }

    let cfd = make_periodic_1d_cfd_app(
        nx,
        length,
        eps,
        rho0,
        |x| 500.0 + 60.0 * (2.0 * std::f64::consts::PI * x).cos(),
        dt,
        true,
        true,
    );
    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr, 3, 1);

    let e0 = read_total_energy(&parent);
    let mut max_e_err = 0.0f64;
    for _ in 0..200 {
        parent.run();
        let e = read_total_energy(&parent);
        max_e_err = max_e_err.max((e - e0).abs() / e0.abs());
    }
    assert!(
        max_e_err < 1e-13,
        "coupled conduction + MUSCL RK3 energy err={max_e_err:.3e}"
    );
}

#[test]
fn steady_ltne_slab_analytic_satisfies_odes_and_bcs() {
    let _mpi = mpi_test_guard();
    let l = 0.1;
    let t_in = 300.0;
    let t_hot = 400.0;
    let mdot_cp = 5000.0;
    let k_eff_s = 120.0;
    let h_v = 8.0e4;

    let (tg0, _) = steady_ltne_slab_analytic(0.0, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let (tgl, tsl) = steady_ltne_slab_analytic(l, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    assert!((tg0 - t_in).abs() < 1e-12);
    assert!((tsl - t_hot).abs() < 1e-12);

    // Adiabatic front face T_s'(0) = 0
    let h = 1e-6;
    let (_, ts_p) = steady_ltne_slab_analytic(h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let (_, ts_m) = steady_ltne_slab_analytic(-h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let dts0 = (ts_p - ts_m) / (2.0 * h);
    let grad_scale = (t_hot - t_in) / l;
    assert!(
        dts0.abs() / grad_scale < 1e-9,
        "T_s'(0)/grad_scale = {:.3e}",
        dts0.abs() / grad_scale
    );

    // Interior ODE checks at x = 0.04
    let x = 0.04;
    let (tg, ts) = steady_ltne_slab_analytic(x, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let (tg_p, ts_p) = steady_ltne_slab_analytic(x + h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let (tg_m, ts_m) = steady_ltne_slab_analytic(x - h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let dtg_dx = (tg_p - tg_m) / (2.0 * h);
    let d2ts_dx2 = (ts_p - 2.0 * ts + ts_m) / (h * h);
    let gas_res = (mdot_cp * dtg_dx + h_v * (tg - ts)).abs() / (h_v * (t_hot - t_in));
    let solid_res = (k_eff_s * d2ts_dx2 + h_v * (tg - ts)).abs() / (h_v * (t_hot - t_in));
    assert!(gas_res < 1e-7, "gas ODE residual = {gas_res:.3e}");
    assert!(solid_res < 1e-5, "solid ODE residual = {solid_res:.3e}");

    // Global energy balance: k_eff_s * T_s'(L) = mdot_cp * (T_g(L) - T_in)
    let (_, ts_lp) = steady_ltne_slab_analytic(l + h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let (_, ts_lm) = steady_ltne_slab_analytic(l - h, l, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let q_cond_l = k_eff_s * (ts_lp - ts_lm) / (2.0 * h);
    let q_adv_l = mdot_cp * (tgl - t_in);
    assert!(
        (q_cond_l - q_adv_l).abs() / q_adv_l.abs() < 1e-7,
        "q_cond_l={q_cond_l} vs q_adv_l={q_adv_l}"
    );
}

#[test]
fn schumann_analytic_satisfies_pde_duality_and_limits() {
    let _mpi = mpi_test_guard();
    // Scaled Bessel normalization check via public prelude export.
    let ive = bessel_i_scaled_all(12.0, 60);
    let norm = ive[0] + 2.0 * ive[1..].iter().sum::<f64>();
    assert!((norm - 1.0).abs() < 1e-13, "Bessel norm={norm}");

    // Ahead of advective front and boundary limits.
    assert_eq!(schumann_analytic(2.0, -0.1), (0.0, 0.0));
    let (tg0, ts0) = schumann_analytic(2.5, 0.0);
    assert!((tg0 - (-2.5f64).exp()).abs() < 1e-14);
    assert!(ts0.abs() < 1e-14);
    let (tg_in, ts_in) = schumann_analytic(0.0, 2.5);
    assert!((tg_in - 1.0).abs() < 1e-14);
    assert!((ts_in - (1.0 - (-2.5f64).exp())).abs() < 1e-14);

    // Duality Θ_s(y, z) + Θ_g(z, y) = 1 and coupled PDE residuals.
    let h = 1.0e-5;
    for &(y, z) in &[(0.5, 1.5), (1.5, 1.5), (3.0, 1.2), (4.0, 6.0)] {
        let (tg, ts) = schumann_analytic(y, z);
        let (tg_swap, _) = schumann_analytic(z, y);
        assert!(
            (ts + tg_swap - 1.0).abs() < 1e-13,
            "duality at ({y}, {z}): {} vs 1",
            ts + tg_swap
        );

        let (tg_yp, _) = schumann_analytic(y + h, z);
        let (tg_ym, _) = schumann_analytic(y - h, z);
        let dtg_dy = (tg_yp - tg_ym) / (2.0 * h);
        assert!((dtg_dy + (tg - ts)).abs() < 1e-8);

        let (_, ts_zp) = schumann_analytic(y, z + h);
        let (_, ts_zm) = schumann_analytic(y, z - h);
        let dts_dz = (ts_zp - ts_zm) / (2.0 * h);
        assert!((dts_dz - (tg - ts)).abs() < 1e-8);
    }
}

/// Run a transient 1-D zero-conduction LTNE porous-slab step-response case and
/// return `(tg_l2, ts_l2)` against [`schumann_analytic`] at `z(L, t) = z_ref`.
fn run_transient_schumann_case(
    nx: usize,
    ntu_target: f64,
    z_ref: f64,
    use_wakao: bool,
) -> (f64, f64) {
    let length = 0.10;
    let dx = length / nx as f64;
    let phi = 0.14;
    let eps = 1.0 - phi;

    let t_0 = 300.0;
    let delta_t = 0.1;
    let t_in = t_0 + delta_t;
    let p_out = 101_325.0;
    let u_in = 10.0;
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let rho_0 = p_out / (R_GAS * t_0);
    let rho_in = p_out / (R_GAS * t_in);
    let rho_ref = 0.5 * (rho_0 + rho_in);
    let mdot_cp = eps * rho_ref * u_in * c_p;
    let h_v_target = ntu_target * mdot_cp / length;

    let (corr, h_v_eff) = if use_wakao {
        let mu_g = 1.85e-5;
        let k_g = 0.026;
        let pr = 0.71;
        let mut lo = 1.0e-5_f64;
        let mut hi = 1.0e-1_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let c = HeatTransferCorrelation::WakaoKaguei {
                d_p: mid,
                mu_g,
                k_g,
                pr,
            };
            if c.bulk_hv(rho_ref, u_in, eps) > h_v_target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let d_p = 0.5 * (lo + hi);
        let c = HeatTransferCorrelation::WakaoKaguei {
            d_p,
            mu_g,
            k_g,
            pr,
        };
        let hv = c.bulk_hv(rho_ref, u_in, eps);
        (c, hv)
    } else {
        (
            HeatTransferCorrelation::ConstantSurface {
                h_sf: h_v_target / phi,
                a_s: 1.0,
            },
            h_v_target,
        )
    };

    let ntu_eff = h_v_eff * length / mdot_cp;
    let t_transit = length / u_in;
    let tau_s = t_transit;
    let rho_s_cs = h_v_eff * tau_s / phi;

    let c_max = (gamma * R_GAS * t_in).sqrt();
    let dt_cfl = 0.35 * dx / (u_in + c_max);
    let steps_per_tau = (tau_s / dt_cfl).ceil() as usize;
    let dt = tau_s / steps_per_tau as f64;
    let total_steps = ((t_transit + z_ref * tau_s) / dt).round() as usize;

    let points = make_1d_peri_points(nx, length, phi);
    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: 0.0,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_0,
        surface_correction: false,
        dt: Some(dt),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [length, 1.0, 1.0],
        size: [length, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    };
    let peri = build_peri_thermal_subapp(&points, 1000.0, dt, th_cfg, 3.01 * dx, domain);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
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
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_0, u_in, 0.0, 0.0, p_out, t_0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };
    let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr, 3, 1);

    for _ in 0..total_steps {
        parent.run();
    }

    let t_now = total_steps as f64 * dt;
    let eos = IdealGas::air();
    let tg_vec = inspect_subapp_resource::<UniformMesh, Vec<f64>>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, Vec<f64>>(&parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            (0..nx)
                .map(|i| {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    eos.cons_to_prim(&(st.u[c] * (1.0 / eps))).t
                })
                .collect()
        })
    });
    let ts_vec = inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(&parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
        th.temperature[..nx].to_vec()
    });

    let mut tg_sq = 0.0f64;
    let mut ts_sq = 0.0f64;
    for i in 0..nx {
        let x = (i as f64 + 0.5) * dx;
        let y = ntu_eff * (x / length);
        let z = (t_now - x / u_in) / tau_s;
        let th_g_num = (tg_vec[i] - t_0) / delta_t;
        let th_s_num = (ts_vec[i] - t_0) / delta_t;
        let (th_g_ex, th_s_ex) = schumann_analytic(y, z);
        tg_sq += (th_g_num - th_g_ex).powi(2);
        ts_sq += (th_s_num - th_s_ex).powi(2);
    }

    ((tg_sq / nx as f64).sqrt(), (ts_sq / nx as f64).sqrt())
}

#[test]
fn transient_ltne_schumann_constant_hv_matches_analytic() {
    let _mpi = mpi_test_guard();
    // At z_ref = 1.0 with NTU = 2.0, the slab spans z > y (inlet), z == y (x = 2L/3),
    // and z < y (outlet), exercising both Schumann series branches simultaneously.
    let (tg_l2, ts_l2) = run_transient_schumann_case(24, 2.0, 1.0, false);
    assert!(
        tg_l2 < 5.0e-3,
        "transient Schumann ConstantSurface gas L2 = {tg_l2:.3e} >= 5e-3"
    );
    assert!(
        ts_l2 < 5.0e-3,
        "transient Schumann ConstantSurface solid L2 = {ts_l2:.3e} >= 5e-3"
    );
}

#[test]
fn transient_ltne_schumann_wakao_kaguei_matches_analytic() {
    let _mpi = mpi_test_guard();
    let (tg_l2, ts_l2) = run_transient_schumann_case(24, 2.0, 1.0, true);
    assert!(
        tg_l2 < 5.0e-3,
        "transient Schumann WakaoKaguei gas L2 = {tg_l2:.3e} >= 5e-3"
    );
    assert!(
        ts_l2 < 5.0e-3,
        "transient Schumann WakaoKaguei solid L2 = {ts_l2:.3e} >= 5e-3"
    );
}

fn read_total_energy(parent: &App) -> f64 {
    let e_gas = inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            total_gas_energy(mesh, &state)
        })
    });
    let e_solid = inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            total_solid_energy(&pd, &th, atoms.nlocal() as usize)
        })
    });
    e_gas + e_solid
}

fn mean_gas_temp(parent: &App, eps: f64) -> f64 {
    let eos = IdealGas::air();
    inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for (c, u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
                if mesh.is_local_cell(c) {
                    let u_intr = *u_c * (1.0 / eps);
                    sum += eos.cons_to_prim(&u_intr).t;
                    cnt += 1;
                }
            }
            sum / cnt as f64
        })
    })
}

fn mean_solid_temp(parent: &App) -> f64 {
    inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            let n = atoms.nlocal() as usize;
            th.temperature[..n].iter().sum::<f64>() / n as f64
        })
    })
}
