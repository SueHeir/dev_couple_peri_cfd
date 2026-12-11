use std::sync::Arc;

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, PrimVar};
use field_core::{BoundarySide, FvMesh, StructuredMesh, UniformMesh};
use peri_cfd::prelude::*;

fn make_synthetic_bundle(mode: Tabulated2DInterpolation) -> PorousClosureBundle2D {
    let phi = vec![0.05, 0.15, 0.30, 0.50];
    let d_f = vec![5.0e-6, 15.0e-6, 30.0e-6];
    let n_phi = phi.len();
    let n_df = d_f.len();

    let build = |f: fn(f64, f64) -> f64, m: Tabulated2DInterpolation, lo: f64, hi: f64| {
        let mut vals = Vec::with_capacity(n_phi * n_df);
        for &p in &phi {
            for &d in &d_f {
                vals.push(f(p, d));
            }
        }
        Tabulated2DClosure::try_new(phi.clone(), d_f.clone(), vals, m, lo, hi).unwrap()
    };

    let lin = mode.linear_counterpart();
    PorousClosureBundle2D {
        k_para: build(
            |p, d| 1.0e-10 * (d / 10.0e-6).powi(2) * (-4.0 * p).exp(),
            mode,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        ),
        k_perp: build(
            |p, d| 4.0e-11 * (d / 10.0e-6).powi(2) * (-4.5 * p).exp(),
            mode,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        ),
        beta_para: build(|p, d| 2.0e3 * (1.0 + 5.0 * p) / (d / 10.0e-6), mode, 0.0, f64::INFINITY),
        beta_perp: build(|p, d| 4.0e3 * (1.0 + 6.0 * p) / (d / 10.0e-6), mode, 0.0, f64::INFINITY),
        tau_para: build(|p, _d| 1.0 + 0.8 * p, lin, f64::MIN_POSITIVE, f64::INFINITY),
        tau_perp: build(|p, _d| 1.0 + 2.4 * p, lin, f64::MIN_POSITIVE, f64::INFINITY),
        contact_shielding: build(|p, _d| (1.0 - 0.6 * p).clamp(0.0, 1.0), lin, 0.0, 1.0),
        k_s_para: build(|p, d| 0.2 + 2.5 * p + 1.0e3 * d, lin, 0.0, f64::INFINITY),
        k_s_perp: build(|p, d| 0.1 + 1.2 * p + 5.0e2 * d, lin, 0.0, f64::INFINITY),
        h_gs_scale: build(|p, d| 0.8 + 0.5 * p + 2.0e3 * d, lin, 0.0, f64::INFINITY),
        beta_rad: build(|p, d| 1.5 * p / d, mode, 0.0, f64::INFINITY),
        kappa_a: build(|p, d| 0.8 * p / d, mode, 0.0, f64::INFINITY),
        modulus_scale: build(|p, d| (0.1 + 1.8 * p) * (1.0 + 1.0e4 * d), lin, 0.0, f64::INFINITY),
        phi_crit: 0.03,
    }
}

#[test]
fn exact_reproduction_of_bilinear_and_exponential_2d_surfaces() {
    let phi = vec![0.05, 0.12, 0.27, 0.45, 0.70];
    let d_f = vec![4.0e-6, 10.0e-6, 22.0e-6, 40.0e-6];

    // Bilinear test surface: f(phi, d_f) = c0 + c1*phi + c2*d_f + c3*phi*d_f.
    let f_lin = |p: f64, d: f64| 1.25 + 3.4 * p + 2.5e4 * d + 8.0e4 * p * d;
    let mut vals_lin = Vec::new();
    for &p in &phi {
        for &d in &d_f {
            vals_lin.push(f_lin(p, d));
        }
    }

    for mode in [
        Tabulated2DInterpolation::Bilinear,
        Tabulated2DInterpolation::MonotoneBicubic,
    ] {
        let tbl = Tabulated2DClosure::try_new(
            phi.clone(),
            d_f.clone(),
            vals_lin.clone(),
            mode,
            0.0,
            f64::INFINITY,
        )
        .unwrap();
        for &p in &[0.05, 0.09, 0.19, 0.36, 0.58, 0.70] {
            for &d in &[4.0e-6, 7.5e-6, 16.0e-6, 31.0e-6, 40.0e-6] {
                let got = tbl.eval(p, d);
                let exact = f_lin(p, d);
                let rel = (got - exact).abs() / exact.abs();
                assert!(
                    rel < 1e-13,
                    "mode={mode:?} at ({p}, {d}): got={got}, exact={exact}, rel={rel:.3e}"
                );
            }
        }
    }

    // Separable exponential test surface: exact in log-linear modes.
    let f_exp = |p: f64, d: f64| 1.0e-11 * (-6.0 * p + 4.0e4 * d).exp();
    let mut vals_exp = Vec::new();
    for &p in &phi {
        for &d in &d_f {
            vals_exp.push(f_exp(p, d));
        }
    }

    for mode in [
        Tabulated2DInterpolation::BilinearLog,
        Tabulated2DInterpolation::MonotoneBicubicLog,
    ] {
        let tbl = Tabulated2DClosure::try_new(
            phi.clone(),
            d_f.clone(),
            vals_exp.clone(),
            mode,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        )
        .unwrap();
        for &p in &[0.05, 0.10, 0.21, 0.39, 0.62, 0.70] {
            for &d in &[4.0e-6, 8.0e-6, 18.0e-6, 33.0e-6, 40.0e-6] {
                let got = tbl.eval(p, d);
                let exact = f_exp(p, d);
                let rel = (got - exact).abs() / exact.abs();
                assert!(
                    rel < 1e-13,
                    "mode={mode:?} at ({p}, {d}): got={got}, exact={exact}, rel={rel:.3e}"
                );
            }
        }
    }
}

#[test]
fn monotone_bicubic_has_zero_overshoot_and_soa_matches_scalar() {
    let phi = vec![0.05, 0.10, 0.20, 0.40, 0.60];
    let d_f = vec![5.0e-6, 10.0e-6, 20.0e-6, 40.0e-6];
    // Steep monotone step across decades.
    let mut vals = Vec::new();
    for (i, _) in phi.iter().enumerate() {
        for (j, _) in d_f.iter().enumerate() {
            let v = if i < 2 { 1.0e-9 } else { 1.0e-12 } * (1.0 + j as f64);
            vals.push(v);
        }
    }
    let tbl = Tabulated2DClosure::try_monotone_log(phi.clone(), d_f.clone(), vals).unwrap();

    let mut q_phi = Vec::new();
    let mut q_df = Vec::new();
    for ip in 0..=40 {
        let p = 0.05 + 0.55 * (ip as f64 / 40.0);
        for id in 0..=20 {
            let d = 5.0e-6 + 35.0e-6 * (id as f64 / 20.0);
            let v = tbl.eval(p, d);
            assert!((1.0e-12 * (1.0 - 1e-12)..=4.0e-9 * (1.0 + 1e-12)).contains(&v));
            q_phi.push(p);
            q_df.push(d);
        }
    }

    let mut soa_out = vec![0.0; q_phi.len()];
    tbl.eval_soa(&q_phi, &q_df, &mut soa_out);
    for k in 0..q_phi.len() {
        assert_eq!(soa_out[k], tbl.eval(q_phi[k], q_df[k]));
    }
}

#[test]
fn out_of_range_clamping_and_validation_errors() {
    let phi = vec![0.10, 0.30, 0.50];
    let d_f = vec![10.0e-6, 20.0e-6];
    let vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let tbl = Tabulated2DClosure::try_new(
        phi.clone(),
        d_f.clone(),
        vals.clone(),
        Tabulated2DInterpolation::MonotoneBicubic,
        0.5,
        10.0,
    )
    .unwrap();

    // All 4 corners and edges clamp to the boundary knot values.
    assert!((tbl.eval(0.0, 1.0e-6) - 1.0).abs() < 1e-14);
    assert!((tbl.eval(0.0, 100.0e-6) - 2.0).abs() < 1e-14);
    assert!((tbl.eval(0.99, 1.0e-6) - 5.0).abs() < 1e-14);
    assert!((tbl.eval(0.99, 100.0e-6) - 6.0).abs() < 1e-14);
    assert!((tbl.eval(-0.5, 15.0e-6) - tbl.eval(0.10, 15.0e-6)).abs() < 1e-14);
    assert!((tbl.eval(1.5, 15.0e-6) - tbl.eval(0.50, 15.0e-6)).abs() < 1e-14);

    // Validation errors.
    assert!(matches!(
        Tabulated2DClosure::try_bilinear(vec![], d_f.clone(), vec![]),
        Err(Closure2DError::EmptyAxis { axis: "phi" })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_bilinear(phi.clone(), vec![], vec![]),
        Err(Closure2DError::EmptyAxis { axis: "d_f" })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_bilinear(phi.clone(), d_f.clone(), vec![1.0]),
        Err(Closure2DError::LengthMismatch { .. })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_bilinear(vec![0.3, 0.2], vec![1e-5], vec![1.0, 2.0]),
        Err(Closure2DError::NonIncreasingPhi { .. })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_bilinear(vec![0.1], vec![0.0], vec![1.0]),
        Err(Closure2DError::InvalidDiameter { .. })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_monotone_log(vec![0.1], vec![1e-5], vec![0.0]),
        Err(Closure2DError::InvalidValue { .. })
    ));
    assert!(matches!(
        Tabulated2DClosure::try_new(
            vec![0.1],
            vec![1e-5],
            vec![1.0],
            Tabulated2DInterpolation::Bilinear,
            2.0,
            1.0
        ),
        Err(Closure2DError::InvalidBounds { .. })
    ));
}

#[test]
fn round_trip_csv_and_toml_parsing_and_file_loader() {
    let orig = make_synthetic_bundle(Tabulated2DInterpolation::MonotoneBicubicLog);
    let (toml_str, csv_str) = orig.to_toml_and_csv("rve_closures.csv").unwrap();

    // Reverse row order and inject comments/blank lines to test parser robustness.
    let mut lines = csv_str.lines();
    let header = lines.next().unwrap();
    let mut data_rows: Vec<&str> = lines.collect();
    data_rows.reverse();
    let mut shuffled_csv = format!("# Synthetic micro-CT RVE table\n\n{header}\n");
    for row in data_rows {
        shuffled_csv.push_str(row);
        shuffled_csv.push('\n');
    }

    let loaded = PorousClosureBundle2D::from_csv_and_toml_str(&toml_str, &shuffled_csv).unwrap();
    assert_eq!(loaded.phi_crit, orig.phi_crit);
    assert_eq!(loaded.k_para.mode(), orig.k_para.mode());
    assert_eq!(loaded.tau_para.mode(), orig.tau_para.mode());

    for &p in &[0.05, 0.11, 0.24, 0.42, 0.50] {
        for &d in &[5.0e-6, 9.0e-6, 21.0e-6, 30.0e-6] {
            let (kp0, kt0) = orig.eval_permeability(p, d);
            let (kp1, kt1) = loaded.eval_permeability(p, d);
            assert!((kp0 - kp1).abs() / kp0 < 1e-14);
            assert!((kt0 - kt1).abs() / kt0 < 1e-14);

            let (bp0, bt0) = orig.eval_forchheimer(p, d);
            let (bp1, bt1) = loaded.eval_forchheimer(p, d);
            assert!((bp0 - bp1).abs() / bp0 < 1e-14);
            assert!((bt0 - bt1).abs() / bt0 < 1e-14);

            let (tp0, tt0) = orig.eval_tortuosity(p, d);
            let (tp1, tt1) = loaded.eval_tortuosity(p, d);
            assert!((tp0 - tp1).abs() < 1e-14);
            assert!((tt0 - tt1).abs() < 1e-14);

            assert!((orig.eval_contact_shielding(p, d) - loaded.eval_contact_shielding(p, d)).abs() < 1e-14);
            let (ksp0, kst0) = orig.eval_solid_conductivity(p, d);
            let (ksp1, kst1) = loaded.eval_solid_conductivity(p, d);
            assert!((ksp0 - ksp1).abs() < 1e-14);
            assert!((kst0 - kst1).abs() < 1e-14);
            assert!((orig.eval_h_gs_scale(p, d) - loaded.eval_h_gs_scale(p, d)).abs() < 1e-14);
            let op0 = orig.eval_optical(p, d);
            let op1 = loaded.eval_optical(p, d);
            assert!((op0.beta_rad - op1.beta_rad).abs() / op0.beta_rad < 1e-14);
            assert!((op0.kappa_a - op1.kappa_a).abs() / op0.kappa_a < 1e-14);
            assert!((orig.eval_modulus_scale(p, d) - loaded.eval_modulus_scale(p, d)).abs() < 1e-14);
        }
    }

    // Round-trip through filesystem using from_toml_file.
    let dir = std::env::temp_dir().join(format!("peri_cfd_closure2d_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let toml_path = dir.join("closures.toml");
    let csv_path = dir.join("rve_closures.csv");
    std::fs::write(&toml_path, &toml_str).unwrap();
    std::fs::write(&csv_path, &csv_str).unwrap();
    let from_disk = PorousClosureBundle2D::from_toml_file(&toml_path).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(from_disk.phi_crit, orig.phi_crit);
    assert!((from_disk.k_para.eval(0.20, 12.0e-6) - orig.k_para.eval(0.20, 12.0e-6)).abs() < 1e-24);

    // Single-table CSV round-trip.
    let single_csv = orig.k_s_para.to_csv_string("k_s_para");
    let single_rt = Tabulated2DClosure::from_csv_str(
        &single_csv,
        "k_s_para",
        orig.k_s_para.mode(),
        0.0,
        f64::INFINITY,
    )
    .unwrap();
    assert!((single_rt.eval(0.22, 18.0e-6) - orig.k_s_para.eval(0.22, 18.0e-6)).abs() < 1e-14);
}

#[test]
fn permeability_law_wires_closure_bundle_2d() {
    let bundle = Arc::new(make_synthetic_bundle(Tabulated2DInterpolation::MonotoneBicubicLog));
    let df_nom = 15.0e-6;
    let phi = 0.25;
    let eps = 1.0 - phi;

    let law = PermeabilityLaw::from_closure_bundle_2d(Arc::clone(&bundle), df_nom);
    assert!(law.is_anisotropic());
    let (ik, bf) = law.inv_k_and_beta_f_tensor(eps);
    let (kp, kt) = bundle.eval_permeability(phi, df_nom);
    let (bp, bt) = bundle.eval_forchheimer(phi, df_nom);
    assert!((ik[0] - 1.0 / kp).abs() / ik[0] < 1e-14);
    assert!((ik[1] - 1.0 / kt).abs() / ik[1] < 1e-14);
    assert!((ik[2] - 1.0 / kt).abs() / ik[2] < 1e-14);
    assert!((bf[0] - bp).abs() / bf[0] < 1e-14);
    assert!((bf[1] - bt).abs() / bf[1] < 1e-14);

    // Explicit local d_f override evaluates the 2-D surface at the new diameter.
    let df_thin = 8.0e-6;
    let (ik_thin, _) = law.inv_k_and_beta_f_tensor_with_df(eps, df_thin);
    let (kp_thin, kt_thin) = bundle.eval_permeability(phi, df_thin);
    assert!((ik_thin[0] - 1.0 / kp_thin).abs() / ik_thin[0] < 1e-14);
    assert!((ik_thin[1] - 1.0 / kt_thin).abs() / ik_thin[1] < 1e-14);

    // 90-degree Z-rotation swaps x and y principal permeabilities.
    let rot = PrincipalRotation::from_rot_z(std::f64::consts::FRAC_PI_2);
    let law_rot = PermeabilityLaw::from_closure_bundle_2d_rotated(Arc::clone(&bundle), df_nom, rot);
    let k_glob = law_rot.k_tensor_global(eps);
    assert!((k_glob[0] - kt).abs() / kt < 1e-13);
    assert!((k_glob[1] - kp).abs() / kp < 1e-13);
    assert!((k_glob[2] - kt).abs() / kt < 1e-13);
}

#[test]
fn porous_species_config_wires_anisotropic_tortuosity_from_bundle() {
    let bundle = Arc::new(make_synthetic_bundle(Tabulated2DInterpolation::Bilinear));
    let df = 15.0e-6;
    let sp0 = SpeciesProperties::constant_diffusivity("A", 0.028, 2.0e-5);
    let sp1 = SpeciesProperties::constant_diffusivity("B", 0.028, 2.0e-5);

    let cfg = PorousSpeciesConfig::new(vec![sp0, sp1], vec![0.5, 0.5])
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: f64::INFINITY,
            tortuosity: TortuosityModel::Constant(1.0),
        })
        .with_closure_bundle(Arc::clone(&bundle), df);

    let phi = 0.30;
    let eps = 1.0 - phi;
    let (tau_para, tau_perp) = bundle.eval_tortuosity(phi, df);
    let d_x = cfg.effective_diffusivity_axis(0, 0, eps, 0.0, 300.0, 101_325.0);
    let d_y = cfg.effective_diffusivity_axis(0, 1, eps, 0.0, 300.0, 101_325.0);
    assert!((d_x - (eps / tau_para) * 2.0e-5).abs() < 1e-18);
    assert!((d_y - (eps / tau_perp) * 2.0e-5).abs() < 1e-18);
    assert!(d_x > d_y);

    // Verify RHS diffusion rate ratio between parallel (x) and transverse (y) gradients.
    let mesh = UniformMesh::from_config(&make_mesh_cfg(4, 4, 1, [0.04, 0.04, 0.01]));
    let nc = mesh.n_cells_total();
    let ng = mesh.n_ghost();
    let mut por = PorosityField::default();
    por.reset_pure_gas(nc);
    por.phi.fill(phi);
    por.eps.fill(eps);

    let mut eval_grad_rhs = |axis: usize| {
        let mut st = PorousSpeciesState::new(2, nc);
        st.rho.fill(1.0);
        st.temp.fill(300.0);
        st.temp_solid.fill(300.0);
        st.pressure.fill(101_325.0);
        for k in 0..1 {
            for j in 0..4 {
                for i in 0..4 {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    let coord = if axis == 0 { i } else { j } as f64;
                    let y0 = if coord < 2.0 { 0.8 } else { 0.2 };
                    st.y[c] = y0;
                    st.y[nc + c] = 1.0 - y0;
                    st.rho_eps_y[c] = eps * y0;
                    st.rho_eps_y[nc + c] = eps * (1.0 - y0);
                }
            }
        }
        assemble_porous_species_rhs(&mesh, &mut st, &mut por, &cfg, #[cfg(feature = "mpi-routing")] None);
        st.rhs[mesh.idx_raw(1 + ng, 1 + ng, ng)]
    };

    let rhs_x = eval_grad_rhs(0);
    let rhs_y = eval_grad_rhs(1);
    let ratio = rhs_x / rhs_y;
    assert!(
        (ratio - tau_perp / tau_para).abs() < 1e-12,
        "anisotropic diffusion RHS ratio={ratio}, expected tau_perp/tau_para={}",
        tau_perp / tau_para
    );
}

#[test]
fn heat_exchange_config_wires_h_gs_scale_from_bundle() {
    let bundle = Arc::new(make_synthetic_bundle(Tabulated2DInterpolation::MonotoneBicubic));
    let df = 20.0e-6;
    let base_corr = HeatTransferCorrelation::ConstantSurface {
        h_sf: 120.0,
        a_s: 500.0,
    };
    let cfg = HeatExchangeConfig::new(base_corr.clone()).with_closure_bundle(Arc::clone(&bundle), df);

    let phi = 0.25;
    let eps = 1.0 - phi;
    let expected_scale = bundle.eval_h_gs_scale(phi, df);
    let h_base = base_corr.h_per_solid_vol(1.2, 5.0, eps);
    let h_scaled = cfg.correlation.h_per_solid_vol(1.2, 5.0, eps);
    assert!((h_scaled - expected_scale * h_base).abs() / h_scaled < 1e-14);

    // End-to-end interphase heat exchange check on a 1-cell mesh.
    let mesh = UniformMesh::from_config(&make_mesh_cfg(1, 1, 1, [0.01, 0.01, 0.01]));
    let eos = IdealGas::air();
    let mut state = CfdState::default();
    let u_init = eos.prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, 101_325.0, 300.0));
    state.u = vec![u_init; mesh.n_cells_total()];
    let mut por = PorosityField::default();
    por.reset_pure_gas(mesh.n_cells_total());
    por.phi.fill(phi);
    por.eps.fill(eps);
    let pts = vec![PeriPoint {
        id: 0,
        pos: [0.005, 0.005, 0.005],
        vel: [0.0, 0.0, 0.0],
        volume: phi * 1.0e-6,
    }];
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        ..PorosityConfig::default()
    };

    let mut heat_base = InterphaseHeatTransfer::default();
    let mut src_base = CfdEnergySourceField::default();
    compute_interphase_heat_exchange(
        &mesh,
        &state,
        &por,
        &eos,
        &pts,
        &[600.0],
        &[0],
        por_cfg,
        &base_corr,
        &mut heat_base,
        &mut src_base,
    );

    let mut heat_scaled = InterphaseHeatTransfer::default();
    let mut src_scaled = CfdEnergySourceField::default();
    compute_interphase_heat_exchange(
        &mesh,
        &state,
        &por,
        &eos,
        &pts,
        &[600.0],
        &[0],
        por_cfg,
        &cfg.correlation,
        &mut heat_scaled,
        &mut src_scaled,
    );

    let q_ratio = heat_scaled.total_q_watts / heat_base.total_q_watts;
    assert!((q_ratio - expected_scale).abs() < 1e-13);
}

#[test]
fn radiation_p1_wires_optical_closure_from_bundle() {
    let bundle = Arc::new(make_synthetic_bundle(Tabulated2DInterpolation::MonotoneBicubicLog));
    let df_fallback = 15.0e-6;
    let phi = 0.20;
    let mesh = UniformMesh::from_config(&make_mesh_cfg(32, 1, 1, [0.032, 0.001, 0.001]));
    let nc = mesh.n_cells_total();
    let ng = mesh.n_ghost();
    let mut por = PorosityField::default();
    por.reset_pure_gas(nc);
    por.phi.fill(phi);
    por.eps.fill(1.0 - phi);

    let cfg = RadiationP1Config::from_closure_bundle(Arc::clone(&bundle), df_fallback)
        .with_boundary(
            BoundarySide::XLo,
            RadiationBc::MarshakTemperature {
                temperature: 1500.0,
                emissivity: 1.0,
            },
        )
        .with_boundary(
            BoundarySide::XHi,
            RadiationBc::MarshakTemperature {
                temperature: 500.0,
                emissivity: 1.0,
            },
        );

    let mut st = RadiationP1State::new(nc);
    st.init_uniform_temperature(900.0);
    st.populate_optical_properties(&por, cfg.closure.clone());

    let expected = bundle.eval_optical(phi, df_fallback);
    let c0 = mesh.idx_raw(ng, ng, ng);
    assert!((st.beta_rad[c0] - expected.beta_rad).abs() / expected.beta_rad < 1e-14);
    assert!((st.kappa_a[c0] - expected.kappa_a).abs() / expected.kappa_a < 1e-14);

    let rep = solve_radiation_p1(
        &mesh,
        &mut st,
        &cfg,
        None,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    assert!(rep.converged, "P1 solve did not converge: {rep:?}");

    // Verify cellwise specific_surface_area -> d_f = 4 phi / S_v path.
    let df_local = 25.0e-6;
    st.specific_surface_area = vec![4.0 * phi / df_local; nc];
    st.populate_optical_properties(&por, cfg.closure.clone());
    let expected_local = bundle.eval_optical(phi, df_local);
    assert!((st.beta_rad[c0] - expected_local.beta_rad).abs() / expected_local.beta_rad < 1e-14);
    assert!((st.kappa_a[c0] - expected_local.kappa_a).abs() / expected_local.kappa_a < 1e-14);
}

#[test]
fn toml_defaults_and_zero_forchheimer_log_fallback() {
    let toml_str = r#"
table_csv = "minimal.csv"
phi_crit = 0.02
interpolation = "monotone_bicubic_log"

[defaults]
contact_shielding = 0.85
h_gs_scale = 1.15
modulus_scale = 0.75
"#;
    let csv_str = "\
phi,d_f,K_para,K_perp,beta_para,beta_perp,tau_para,tau_perp,k_s_para,k_s_perp,beta_rad,kappa_a
0.10,10e-6,1e-10,5e-11,0.0,0.0,1.1,1.3,0.4,0.2,100.0,40.0
0.10,20e-6,4e-10,2e-10,0.0,0.0,1.1,1.3,0.5,0.25,50.0,20.0
0.30,10e-6,2e-11,1e-11,0.0,0.0,1.3,1.8,0.8,0.4,300.0,120.0
0.30,20e-6,8e-11,4e-11,0.0,0.0,1.3,1.8,0.9,0.45,150.0,60.0
";
    let bundle = PorousClosureBundle2D::from_csv_and_toml_str(toml_str, csv_str).unwrap();
    assert!(bundle.is_below_critical(0.01));
    assert!(!bundle.is_below_critical(0.05));
    assert_eq!(bundle.k_para.mode(), Tabulated2DInterpolation::MonotoneBicubicLog);
    assert_eq!(bundle.beta_para.mode(), Tabulated2DInterpolation::MonotoneBicubic);
    assert!((bundle.eval_forchheimer(0.20, 15.0e-6).0).abs() < 1e-15);
    assert!((bundle.eval_contact_shielding(0.20, 15.0e-6) - 0.85).abs() < 1e-14);
    assert!((bundle.eval_h_gs_scale(0.20, 15.0e-6) - 1.15).abs() < 1e-14);
    assert!((bundle.eval_modulus_scale(0.20, 15.0e-6) - 0.75).abs() < 1e-14);
}
