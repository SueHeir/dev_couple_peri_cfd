//! Serial analytical verification benchmarks for [`peri_cfd::radiation_p1`]:
//! - Fibrous optical closure `β_rad(φ, d_f)`, `κ_a(φ, d_f)` scaling with `S_v = 4 φ / d_f`
//! - 1-D optically thick Rosseland diffusion limit
//! - 1-D optically thin radiative equilibrium limit
//! - Exact Marshak boundary jump (gray radiative equilibrium + isothermal absorbing-emitting slab)
//! - 1-D Marshak and 2-D spatially-varying 2nd-order MMS spatial convergence
//! - Global radiative energy conservation, fiber-thinning penetration, and GRASS plugin wiring

mod common;

use std::f64::consts::{PI, TAU};

use common::mpi_test_guard;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistryPlugin, FvMesh, HaloPeriodicity, HaloTopology,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn make_1d_mesh(nx: usize, length: f64) -> UniformMesh {
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
    UniformMesh::from_config(&cfg)
}

fn solve_serial(
    mesh: &UniformMesh,
    state: &mut RadiationP1State,
    cfg: &RadiationP1Config,
    ext_source: Option<&[f64]>,
) -> RadiationP1Report {
    solve_radiation_p1(
        mesh,
        state,
        cfg,
        ext_source,
        #[cfg(feature = "mpi-routing")]
        None,
    )
}

#[test]
fn fibrous_optical_closure_scales_with_sv_and_penetration_grows_as_phi_thins() {
    let _mpi = mpi_test_guard();
    let closure = FibrousOpticalClosure::new(1.8, 0.85, 0.25);
    let d_f = 12e-6; // 12 um fiber diameter
    let phi_dense = 0.15;
    let phi_thin = 0.02;

    let sv_dense = FibrousOpticalClosure::specific_surface_area(phi_dense, d_f);
    let sv_thin = FibrousOpticalClosure::specific_surface_area(phi_thin, d_f);
    assert!((sv_dense - 4.0 * phi_dense / d_f).abs() < 1e-12 * sv_dense);
    assert!((sv_thin - 4.0 * phi_thin / d_f).abs() < 1e-12 * sv_thin);

    let p_dense = closure.eval(phi_dense, d_f);
    let p_thin = closure.eval(phi_thin, d_f);
    let ratio = phi_dense / phi_thin;
    assert!(((p_dense.beta_rad / p_thin.beta_rad) - ratio).abs() < 1e-12);
    assert!(((p_dense.kappa_a / p_thin.kappa_a) - ratio).abs() < 1e-12);

    // Direct S_v evaluation matches (phi, d_f) evaluation identically.
    assert_eq!(closure.eval_from_sv(sv_dense), p_dense);
    assert_eq!(closure.eval_from_sv(sv_thin), p_thin);

    // Penetration depth grows inversely with S_v as outer fibers thin (phi -> 0.02).
    let delta_dense = closure.penetration_depth(phi_dense, d_f);
    let delta_thin = closure.penetration_depth(phi_thin, d_f);
    assert!(delta_thin > 7.0 * delta_dense);
    assert!(((delta_thin / delta_dense) - ratio).abs() < 1e-12);

    // Constant fiber number density thinning: d_f = d_f0 * sqrt(phi / phi0) => S_v ~ sqrt(phi).
    let d_f_thinned = d_f * (phi_thin / phi_dense).sqrt();
    let delta_const_nf = closure.penetration_depth(phi_thin, d_f_thinned);
    assert!(((delta_const_nf / delta_dense) - ratio.sqrt()).abs() < 1e-12);

    // Zero-phi void falls back cleanly to gas floor.
    let floored = closure.with_gas_floor(1e-3, 1e-4);
    let p_void = floored.eval(0.0, d_f);
    assert_eq!(p_void.beta_rad, 1e-3);
    assert_eq!(p_void.kappa_a, 1e-4);
}

#[test]
fn rosseland_optically_thick_1d_limit() {
    let _mpi = mpi_test_guard();
    let length = 0.02;
    let nx = 200;
    let mesh = make_1d_mesh(nx, length);
    let ng = mesh.n_ghost();

    // Optical thickness tau_L = beta_rad * L = 200 >> 1.
    let beta_rad = 10_000.0;
    let kappa_a = 10_000.0;
    let t0 = 1800.0;
    let t1 = 1000.0;

    // Smooth non-linear T_s(x) = T_mid + dT * cos(pi * x / L) so q_rad != 0 in interior.
    let t_mid = 0.5 * (t0 + t1);
    let dt_amp = 0.5 * (t0 - t1);

    let cfg = RadiationP1Config::new(OpticalClosure::Constant { beta_rad, kappa_a })
        .with_boundary(
            BoundarySide::XLo,
            RadiationBc::MarshakTemperature {
                temperature: t0,
                emissivity: 1.0,
            },
        )
        .with_boundary(
            BoundarySide::XHi,
            RadiationBc::MarshakTemperature {
                temperature: t1,
                emissivity: 1.0,
            },
        );

    let mut state = RadiationP1State::new(mesh.n_cells_total());
    state.beta_rad.fill(beta_rad);
    state.kappa_a.fill(kappa_a);
    for c in 0..mesh.n_cells_total() {
        let x = mesh.cell_centroid(c)[0].clamp(0.0, length);
        let ts = t_mid + dt_amp * (PI * x / length).cos();
        state.temp_solid[c] = ts;
        state.g[c] = 4.0 * STEFAN_BOLTZMANN * ts.powi(4);
    }

    let report = solve_serial(&mesh, &mut state, &cfg, None);
    assert!(report.converged, "Rosseland solve failed: {report:?}");

    // Sample interior away from O(1/beta_rad) boundary layers (x in [0.2 L, 0.8 L]).
    let mut max_g_rel = 0.0f64;
    let mut max_flux_rel = 0.0f64;
    let mut max_qrad_abs_err = 0.0f64;
    let mut max_qrad_ref = 0.0f64;
    for i in (nx / 5)..(4 * nx / 5) {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let x = mesh.cell_centroid(c)[0];
        let ts = state.temp_solid[c];
        let dts_dx = -dt_amp * (PI / length) * (PI * x / length).sin();
        let d2ts_dx2 = -dt_amp * (PI / length).powi(2) * (PI * x / length).cos();

        let eb = 4.0 * STEFAN_BOLTZMANN * ts.powi(4);
        max_g_rel = max_g_rel.max((state.g[c] - eb).abs() / eb);

        let q_num = cell_radiative_flux(&mesh, &state, &cfg, i, 0, 0)[0];
        let q_ross = rosseland_flux_1d(beta_rad, ts, dts_dx);
        let q_scale = q_ross.abs().max(1.0);
        max_flux_rel = max_flux_rel.max((q_num - q_ross).abs() / q_scale);

        // Rosseland volumetric heating: d/dx(k_rad dT/dx) = (4 sigma / (3 beta)) d^2(T^4)/dx^2.
        let d2_t4_dx2 = 12.0 * ts.powi(2) * dts_dx.powi(2) + 4.0 * ts.powi(3) * d2ts_dx2;
        let qrad_ross = (4.0 * STEFAN_BOLTZMANN / (3.0 * beta_rad)) * d2_t4_dx2;
        max_qrad_ref = max_qrad_ref.max(qrad_ross.abs());
        max_qrad_abs_err = max_qrad_abs_err.max((state.q_rad[c] - qrad_ross).abs());
    }
    let max_qrad_rel = max_qrad_abs_err / max_qrad_ref;

    assert!(
        max_g_rel < 5e-4,
        "Rosseland G vs 4*sigma*T^4 rel err too large: {max_g_rel:.3e}"
    );
    assert!(
        max_flux_rel < 2e-3,
        "Rosseland flux rel err too large: {max_flux_rel:.3e}"
    );
    assert!(
        max_qrad_rel < 5e-3,
        "Rosseland q_rad rel err too large: {max_qrad_rel:.3e}"
    );
}

#[test]
fn optically_thin_radiative_equilibrium_limit() {
    let _mpi = mpi_test_guard();
    let length = 0.02;
    let nx = 32;
    let mesh = make_1d_mesh(nx, length);
    let ng = mesh.n_ghost();

    // tau_L = beta_rad * L = 1e-3 << 1.
    let beta_rad = 0.05;
    let kappa_a = 0.05;
    let t0: f64 = 1500.0;
    let t1: f64 = 500.0;
    let t_eq = (0.5 * (t0.powi(4) + t1.powi(4))).powf(0.25);

    let cfg = RadiationP1Config::new(OpticalClosure::Constant { beta_rad, kappa_a })
        .with_boundary(
            BoundarySide::XLo,
            RadiationBc::MarshakTemperature {
                temperature: t0,
                emissivity: 1.0,
            },
        )
        .with_boundary(
            BoundarySide::XHi,
            RadiationBc::MarshakTemperature {
                temperature: t1,
                emissivity: 1.0,
            },
        );

    let mut state = RadiationP1State::new(mesh.n_cells_total());
    state.beta_rad.fill(beta_rad);
    state.kappa_a.fill(kappa_a);
    state.init_uniform_temperature(t_eq);

    let report = solve_serial(&mesh, &mut state, &cfg, None);
    assert!(report.converged, "Optically thin solve failed: {report:?}");

    let g_thin_eq = 2.0 * STEFAN_BOLTZMANN * (t0.powi(4) + t1.powi(4));
    let q_vacuum = STEFAN_BOLTZMANN * (t0.powi(4) - t1.powi(4));

    let mut max_g_rel = 0.0f64;
    let mut max_flux_rel = 0.0f64;
    let mut max_qrad_abs = 0.0f64;
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        max_g_rel = max_g_rel.max((state.g[c] - g_thin_eq).abs() / g_thin_eq);
        let qx = cell_radiative_flux(&mesh, &state, &cfg, i, 0, 0)[0];
        max_flux_rel = max_flux_rel.max((qx - q_vacuum).abs() / q_vacuum);
        max_qrad_abs = max_qrad_abs.max(state.q_rad[c].abs());
    }

    assert!(
        max_g_rel < 2e-3,
        "Optically thin G rel err too large: {max_g_rel:.3e}"
    );
    assert!(
        max_flux_rel < 2e-3,
        "Optically thin flux vs Stefan-Boltzmann vacuum limit too large: {max_flux_rel:.3e}"
    );
    // At radiative equilibrium T_s = T_eq, q_rad is O(tau_L) * kappa_a * G_eq -> near zero.
    let qrad_ref = kappa_a * g_thin_eq;
    assert!(
        max_qrad_abs / qrad_ref < 2e-3,
        "Optically thin equilibrium q_rad too large: {:.3e}",
        max_qrad_abs / qrad_ref
    );

    // Hot isothermal thin slab (T_s = 1200 K) surrounded by cold black walls (T_w = 300 K):
    // q_rad -> 4 * kappa_a * sigma * (T_w^4 - T_s^4).
    let t_s = 1200.0;
    let t_w = 300.0;
    let cfg_cold = RadiationP1Config::new(OpticalClosure::Constant { beta_rad, kappa_a })
        .with_boundary(
            BoundarySide::XLo,
            RadiationBc::MarshakTemperature {
                temperature: t_w,
                emissivity: 1.0,
            },
        )
        .with_boundary(
            BoundarySide::XHi,
            RadiationBc::MarshakTemperature {
                temperature: t_w,
                emissivity: 1.0,
            },
        );
    state.init_uniform_temperature(t_s);
    let rep2 = solve_serial(&mesh, &mut state, &cfg_cold, None);
    assert!(rep2.converged);
    let qrad_thin_exact = 4.0 * kappa_a * STEFAN_BOLTZMANN * (t_w.powi(4) - t_s.powi(4));
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let rel = (state.q_rad[c] - qrad_thin_exact).abs() / qrad_thin_exact.abs();
        assert!(rel < 2e-3, "Hot thin slab emission rel err {rel:.3e}");
    }
}

#[test]
fn marshak_boundary_jump_exact_gray_and_absorbing_slab() {
    let _mpi = mpi_test_guard();
    let length = 0.04;
    let nx = 128;
    let mesh = make_1d_mesh(nx, length);
    let ng = mesh.n_ghost();

    // Case A: pure radiative equilibrium (kappa_a = 0) between gray Marshak walls.
    // Exact linear G(x) => FVM reproduces flux and boundary jump to solver tolerance!
    let beta_rad = 100.0; // tau_L = 4.0
    let eps0 = 0.6;
    let eps1 = 0.8;
    let t0 = 1600.0;
    let t1 = 600.0;
    let bc_lo = RadiationBc::MarshakTemperature {
        temperature: t0,
        emissivity: eps0,
    };
    let bc_hi = RadiationBc::MarshakTemperature {
        temperature: t1,
        emissivity: eps1,
    };
    let cfg_eq = RadiationP1Config::new(OpticalClosure::Constant {
        beta_rad,
        kappa_a: 0.0,
    })
    .with_boundary(BoundarySide::XLo, bc_lo)
    .with_boundary(BoundarySide::XHi, bc_hi);

    let mut state = RadiationP1State::new(mesh.n_cells_total());
    state.beta_rad.fill(beta_rad);
    state.kappa_a.fill(0.0);
    state.init_uniform_temperature(1000.0);

    let rep = solve_serial(&mesh, &mut state, &cfg_eq, None);
    assert!(rep.converged, "Marshak gray equilibrium failed: {rep:?}");

    let tau_l = beta_rad * length;
    let q_exact = STEFAN_BOLTZMANN * (t0.powi(4) - t1.powi(4))
        / (1.0 / eps0 + 1.0 / eps1 - 1.0 + 0.75 * tau_l);
    let h0 = marshak_factor(eps0);
    let h1 = marshak_factor(eps1);
    let jump_lo_exact = q_exact / h0;
    let jump_hi_exact = q_exact / h1;

    // Extrapolate boundary face values G(0) and G(L) from cell 0 and cell nx-1 using exact flux.
    let dx = length / nx as f64;
    let d_r = 1.0 / (3.0 * beta_rad);
    let c0 = mesh.idx_raw(ng, ng, ng);
    let c_last = mesh.idx_raw(nx - 1 + ng, ng, ng);
    let q_lo = cell_radiative_flux(&mesh, &state, &cfg_eq, 0, 0, 0)[0];
    let q_hi = cell_radiative_flux(&mesh, &state, &cfg_eq, nx - 1, 0, 0)[0];
    assert!((q_lo - q_exact).abs() / q_exact < 1e-11);
    assert!((q_hi - q_exact).abs() / q_exact < 1e-11);

    let g_face_0 = state.g[c0] + q_lo * (0.5 * dx / d_r);
    let g_face_l = state.g[c_last] - q_hi * (0.5 * dx / d_r);
    let jump_lo_num = 4.0 * STEFAN_BOLTZMANN * t0.powi(4) - g_face_0;
    let jump_hi_num = g_face_l - 4.0 * STEFAN_BOLTZMANN * t1.powi(4);
    assert!(
        (jump_lo_num - jump_lo_exact).abs() / jump_lo_exact < 1e-11,
        "Marshak lo jump mismatch: num={jump_lo_num} exact={jump_lo_exact}"
    );
    assert!(
        (jump_hi_num - jump_hi_exact).abs() / jump_hi_exact < 1e-11,
        "Marshak hi jump mismatch: num={jump_hi_num} exact={jump_hi_exact}"
    );

    // Case B: absorbing-emitting isothermal slab across optical depths tau_L in {0.1, 2.0, 20.0},
    // also checking MarshakIncidentFlux equivalence on XLo.
    let bc_lo_flux = RadiationBc::MarshakIncidentFlux {
        incident_flux: STEFAN_BOLTZMANN * t0.powi(4),
        emissivity: eps0,
    };
    for &tau in &[0.1, 2.0, 20.0] {
        let beta = tau / length;
        let kappa = 0.6 * beta;
        let t_s = 900.0;
        let cfg = RadiationP1Config::new(OpticalClosure::Constant {
            beta_rad: beta,
            kappa_a: kappa,
        })
        .with_boundary(BoundarySide::XLo, bc_lo_flux)
        .with_boundary(BoundarySide::XHi, bc_hi);
        state.beta_rad.fill(beta);
        state.kappa_a.fill(kappa);
        state.init_uniform_temperature(t_s);
        let r = solve_serial(&mesh, &mut state, &cfg, None);
        assert!(r.converged);

        let mut max_rel = 0.0f64;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let x = mesh.cell_centroid(c)[0];
            let g_ex = analytical_1d_slab_p1(x, length, beta, kappa, t_s, bc_lo, bc_hi);
            max_rel = max_rel.max((state.g[c] - g_ex).abs() / g_ex.abs().max(1.0));
        }
        assert!(
            max_rel < 2e-3,
            "Absorbing-emitting Marshak slab (tau={tau}) max rel err {max_rel:.3e}"
        );
    }
}

#[test]
fn mms_1d_marshak_second_order_spatial_convergence() {
    let _mpi = mpi_test_guard();
    // Manufactured 1-D solution with spatially varying beta_rad(x), kappa_a(x), T_s(x)
    // and non-zero boundary gradients exercising both Marshak Robin boundaries.
    let length = 1.0;
    let eps0 = 0.75;
    let eps1 = 0.90;
    let h0 = marshak_factor(eps0);
    let h1 = marshak_factor(eps1);

    let g_exact = |x: f64| -> f64 { 2.0 + 0.6 * (1.7 * x + 0.35).sin() + 0.25 * (2.3 * x).cos() };
    let dg_dx = |x: f64| -> f64 { 0.6 * 1.7 * (1.7 * x + 0.35).cos() - 0.25 * 2.3 * (2.3 * x).sin() };
    let d2g_dx2 = |x: f64| -> f64 {
        -0.6 * 1.7 * 1.7 * (1.7 * x + 0.35).sin() - 0.25 * 2.3 * 2.3 * (2.3 * x).cos()
    };

    let beta_fn = |x: f64| -> f64 { 3.0 + 1.2 * (PI * x).sin() };
    let dbeta_dx = |x: f64| -> f64 { 1.2 * PI * (PI * x).cos() };
    let kappa_fn = |x: f64| -> f64 { 1.5 + 0.5 * (TAU * x).cos() };
    let ts_fn = |x: f64| -> f64 { 400.0 + 50.0 * (PI * x).sin() };

    let d_fn = |x: f64| -> f64 { 1.0 / (3.0 * beta_fn(x)) };
    let dd_dx = |x: f64| -> f64 { -dbeta_dx(x) / (3.0 * beta_fn(x).powi(2)) };

    // Consistent Marshak incident fluxes at x = 0 (outward normal -1) and x = L (outward normal +1).
    let g_inc_0 = g_exact(0.0) - (d_fn(0.0) / h0) * dg_dx(0.0);
    let g_inc_l = g_exact(length) + (d_fn(length) / h1) * dg_dx(length);

    let ns = [16usize, 32, 64, 128];
    let mut l2_errs = Vec::new();
    let mut linf_errs = Vec::new();

    for &nx in &ns {
        let mesh = make_1d_mesh(nx, length);
        let ng = mesh.n_ghost();
        let nc = mesh.n_cells_total();

        let cfg = RadiationP1Config::new(OpticalClosure::Constant {
            beta_rad: 1.0,
            kappa_a: 1.0,
        })
        .with_boundary(
            BoundarySide::XLo,
            RadiationBc::MarshakIncidentFlux {
                incident_flux: 0.25 * g_inc_0,
                emissivity: eps0,
            },
        )
        .with_boundary(
            BoundarySide::XHi,
            RadiationBc::MarshakIncidentFlux {
                incident_flux: 0.25 * g_inc_l,
                emissivity: eps1,
            },
        )
        .with_tolerances(1e-14, 1e-30);

        let mut state = RadiationP1State::new(nc);
        let mut s_ext = vec![0.0; nc];
        for c in 0..nc {
            let x = mesh.cell_centroid(c)[0];
            state.beta_rad[c] = beta_fn(x);
            state.kappa_a[c] = kappa_fn(x);
            state.temp_solid[c] = ts_fn(x);
            state.g[c] = 0.0;

            let lhs = -(dd_dx(x) * dg_dx(x) + d_fn(x) * d2g_dx2(x)) + kappa_fn(x) * g_exact(x);
            let eb = 4.0 * STEFAN_BOLTZMANN * ts_fn(x).powi(4);
            s_ext[c] = lhs - kappa_fn(x) * eb;
        }

        let rep = solve_serial(&mesh, &mut state, &cfg, Some(&s_ext));
        assert!(rep.converged, "1D MMS nx={nx} failed: {rep:?}");

        let mut err_sq = 0.0;
        let mut err_inf = 0.0f64;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let x = mesh.cell_centroid(c)[0];
            let e = (state.g[c] - g_exact(x)).abs();
            err_sq += e * e * mesh.cell_volume(c);
            err_inf = err_inf.max(e);
        }
        l2_errs.push((err_sq / length).sqrt());
        linf_errs.push(err_inf);
    }

    // Check asymptotic 2nd-order convergence across the refined grids (32 -> 64 -> 128).
    for k in 2..ns.len() {
        let p_l2 = (l2_errs[k - 1] / l2_errs[k]).log2();
        let p_linf = (linf_errs[k - 1] / linf_errs[k]).log2();
        assert!(
            p_l2 >= 1.95,
            "1D Marshak MMS L2 order too low at N={}: {p_l2:.3} (errs={l2_errs:?})",
            ns[k]
        );
        assert!(
            p_linf >= 1.95,
            "1D Marshak MMS Linf order too low at N={}: {p_linf:.3} (errs={linf_errs:?})",
            ns[k]
        );
    }
}

#[test]
fn mms_2d_variable_coefficients_second_order_spatial_convergence() {
    let _mpi = mpi_test_guard();
    let lx = 1.0;
    let ly = 1.0;

    let g_exact = |x: f64, y: f64| -> f64 { 3.0 + (PI * x / lx).sin() * (TAU * y / ly).cos() };
    let dg_dx = |x: f64, y: f64| -> f64 { (PI / lx) * (PI * x / lx).cos() * (TAU * y / ly).cos() };
    let d2g_dx2 =
        |x: f64, y: f64| -> f64 { -(PI / lx).powi(2) * (PI * x / lx).sin() * (TAU * y / ly).cos() };
    let dg_dy =
        |x: f64, y: f64| -> f64 { -(TAU / ly) * (PI * x / lx).sin() * (TAU * y / ly).sin() };
    let d2g_dy2 =
        |x: f64, y: f64| -> f64 { -(TAU / ly).powi(2) * (PI * x / lx).sin() * (TAU * y / ly).cos() };

    let beta_fn = |x: f64, y: f64| -> f64 { 2.5 + 0.6 * (PI * x / lx).sin() + 0.4 * (TAU * y / ly).sin() };
    let dbeta_dx = |x: f64, _y: f64| -> f64 { 0.6 * (PI / lx) * (PI * x / lx).cos() };
    let dbeta_dy = |_x: f64, y: f64| -> f64 { 0.4 * (TAU / ly) * (TAU * y / ly).cos() };
    let kappa_fn = |x: f64, y: f64| -> f64 { 1.2 + 0.3 * (PI * x / lx).cos() * (TAU * y / ly).cos() };

    let ns = [16usize, 32, 64];
    let mut l2_errs = Vec::new();
    let mut linf_errs = Vec::new();

    for &n in &ns {
        let mesh_cfg = UniformMeshConfig {
            nx: n,
            ny: n,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, ly, 1.0],
            ..Default::default()
        };
        let mesh = UniformMesh::from_config_periodic(
            &mesh_cfg,
            HaloTopology::FaceOnly,
            HaloPeriodicity::on([false, true, false]),
        );
        let ng = mesh.n_ghost();
        let nc = mesh.n_cells_total();

        let cfg = RadiationP1Config::new(OpticalClosure::Constant {
            beta_rad: 1.0,
            kappa_a: 1.0,
        })
        .with_boundary(BoundarySide::XLo, RadiationBc::Dirichlet(3.0))
        .with_boundary(BoundarySide::XHi, RadiationBc::Dirichlet(3.0))
        .with_boundary(BoundarySide::YLo, RadiationBc::Periodic)
        .with_boundary(BoundarySide::YHi, RadiationBc::Periodic)
        .with_tolerances(1e-13, 1e-30);

        let mut state = RadiationP1State::new(nc);
        let mut s_ext = vec![0.0; nc];
        for c in 0..nc {
            let p = mesh.cell_centroid(c);
            let x = p[0];
            let y = p[1];
            let b = beta_fn(x, y);
            let k = kappa_fn(x, y);
            let d = 1.0 / (3.0 * b);
            let dd_dx = -dbeta_dx(x, y) / (3.0 * b * b);
            let dd_dy = -dbeta_dy(x, y) / (3.0 * b * b);

            state.beta_rad[c] = b;
            state.kappa_a[c] = k;
            state.temp_solid[c] = 0.0;
            state.g[c] = 0.0;

            s_ext[c] = -(dd_dx * dg_dx(x, y)
                + d * d2g_dx2(x, y)
                + dd_dy * dg_dy(x, y)
                + d * d2g_dy2(x, y))
                + k * g_exact(x, y);
        }

        let rep = solve_serial(&mesh, &mut state, &cfg, Some(&s_ext));
        assert!(rep.converged, "2D MMS N={n} failed: {rep:?}");

        let mut err_sq = 0.0;
        let mut err_inf = 0.0f64;
        for j in 0..n {
            for i in 0..n {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                let p = mesh.cell_centroid(c);
                let e = (state.g[c] - g_exact(p[0], p[1])).abs();
                err_sq += e * e * mesh.cell_volume(c);
                err_inf = err_inf.max(e);
            }
        }
        l2_errs.push((err_sq / (lx * ly)).sqrt());
        linf_errs.push(err_inf);
    }

    for k in 1..ns.len() {
        let p_l2 = (l2_errs[k - 1] / l2_errs[k]).log2();
        let p_linf = (linf_errs[k - 1] / linf_errs[k]).log2();
        assert!(
            p_l2 >= 1.95,
            "2D MMS L2 order too low at N={}: {p_l2:.3} (errs={l2_errs:?})",
            ns[k]
        );
        assert!(
            p_linf >= 1.95,
            "2D MMS Linf order too low at N={}: {p_linf:.3} (errs={linf_errs:?})",
            ns[k]
        );
    }
}

#[test]
fn global_energy_conservation_and_deeper_penetration_with_thinning_outer_layer() {
    let _mpi = mpi_test_guard();
    let length = 0.01; // 10 mm porous slab
    let nx = 100;
    let mesh = make_1d_mesh(nx, length);
    let ng = mesh.n_ghost();

    let closure = FibrousOpticalClosure::opaque_isotropic(0.85);
    let d_f = 15e-6;
    let cfg = RadiationP1Config::new(OpticalClosure::Fibrous {
        closure,
        fiber_diameter: d_f,
    })
    .with_boundary(
        BoundarySide::XLo,
        RadiationBc::MarshakTemperature {
            temperature: 2200.0,
            emissivity: 1.0,
        },
    )
    .with_boundary(
        BoundarySide::XHi,
        RadiationBc::MarshakTemperature {
            temperature: 400.0,
            emissivity: 1.0,
        },
    );

    // Run 1: uniform dense porous medium (phi = 0.15).
    let mut por_dense = PorosityField::default();
    por_dense.set_prescribed(&mesh, |_| 1.0 - 0.15);
    let mut st_dense = RadiationP1State::new(mesh.n_cells_total());
    st_dense.init_uniform_temperature(500.0);
    st_dense.populate_optical_properties(&por_dense, cfg.closure.clone());
    let rep_dense = solve_serial(&mesh, &mut st_dense, &cfg, None);
    assert!(rep_dense.converged);

    // Global radiative energy balance: ∫ q_rad dV + ∮ q_r · n dA = 0.
    let q_vol = total_volumetric_radiative_heating(
        &mesh,
        &st_dense,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    let q_bnd = net_boundary_radiative_power(
        &mesh,
        &st_dense,
        &cfg,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    let rel_bal = (q_vol + q_bnd).abs() / q_vol.abs().max(1.0);
    assert!(
        rel_bal < 1e-11,
        "Global radiative energy balance error too large: {rel_bal:.3e}"
    );

    // Run 2: outer 1 mm thinned to phi = 0.02, inner 9 mm remains phi = 0.15.
    // Penetration depth grows from ~0.06 mm (phi=0.15) to ~0.47 mm (phi=0.02).
    let mut por_thinned = PorosityField::default();
    por_thinned.set_prescribed(&mesh, |p| if p[0] < 0.001 { 1.0 - 0.02 } else { 1.0 - 0.15 });
    let mut st_thinned = RadiationP1State::new(mesh.n_cells_total());
    st_thinned.init_uniform_temperature(500.0);
    st_thinned.populate_optical_properties(&por_thinned, cfg.closure.clone());
    let rep_thinned = solve_serial(&mesh, &mut st_thinned, &cfg, None);
    assert!(rep_thinned.converged);

    // At depth x = 1.05 mm (just inside the dense core behind the thinned outer zone),
    // both G and q_rad must be significantly larger when the outer fibers have thinned.
    let i_probe = 10;
    let c_probe = mesh.idx_raw(i_probe + ng, ng, ng);
    assert!(
        st_thinned.g[c_probe] > 2.0 * st_dense.g[c_probe],
        "Expected deeper G penetration with thinned outer fibers: thinned={} dense={}",
        st_thinned.g[c_probe],
        st_dense.g[c_probe]
    );
    assert!(
        st_thinned.q_rad[c_probe] > 2.0 * st_dense.q_rad[c_probe],
        "Expected stronger subsurface q_rad with thinned outer fibers: thinned={} dense={}",
        st_thinned.q_rad[c_probe],
        st_dense.q_rad[c_probe]
    );
}

#[test]
fn radiation_p1_plugin_runs_in_grass_app() {
    let _mpi = mpi_test_guard();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 4,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.02, 0.01, 0.01],
        ..Default::default()
    };
    let rad_cfg = RadiationP1Config::new(OpticalClosure::Fibrous {
        closure: FibrousOpticalClosure::opaque_isotropic(0.8),
        fiber_diameter: 10e-6,
    })
    .with_boundary(
        BoundarySide::XLo,
        RadiationBc::MarshakTemperature {
            temperature: 1400.0,
            emissivity: 1.0,
        },
    )
    .with_boundary(
        BoundarySide::XHi,
        RadiationBc::MarshakTemperature {
            temperature: 400.0,
            emissivity: 1.0,
        },
    );

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg))
        .add_plugins(PorosityPlugin::prescribed(|_| 0.90))
        .add_plugins(RadiationP1Plugin::<UniformMesh>::new(rad_cfg))
        .add_setup_system(
            init_porosity_system::<UniformMesh>,
            grass_app::ScheduleSetupSet::PreSetup,
        );
    app.prepare();
    app.run();

    let state = app.get_resource_ref::<RadiationP1State>().unwrap();
    assert!(state.last_report.converged);
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let ng = mesh.n_ghost();
    let c0 = mesh.idx_raw(ng, ng, ng);
    assert!(state.g[c0] > 4.0 * STEFAN_BOLTZMANN * 300.0_f64.powi(4));
    assert!(state.q_rad[c0] > 0.0);
}
