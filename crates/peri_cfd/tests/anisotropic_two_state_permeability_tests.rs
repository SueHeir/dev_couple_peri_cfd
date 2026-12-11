use std::f64::consts::{FRAC_PI_2, SQRT_2};

use field_core::{StructuredMesh, UniformMesh};
use peri_cfd::prelude::*;

fn sym_to_mat(s: [f64; 6]) -> [[f64; 3]; 3] {
    [
        [s[0], s[3], s[4]],
        [s[3], s[1], s[5]],
        [s[4], s[5], s[2]],
    ]
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

fn mat_transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn det3(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

fn assert_spd(s: [f64; 6]) {
    let m = sym_to_mat(s);
    // Sylvester's criterion: all leading principal minors > 0.
    let m1 = m[0][0];
    let m2 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let m3 = det3(m);
    assert!(m1 > 0.0, "1st principal minor non-positive: {m1}");
    assert!(m2 > 0.0, "2nd principal minor non-positive: {m2}");
    assert!(m3 > 0.0, "3rd principal minor (det) non-positive: {m3}");
    for v in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, -2.0, 3.0],
        [-0.7, 0.4, 1.3],
    ] {
        let mut q = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                q += v[i] * m[i][j] * v[j];
            }
        }
        assert!(q > 0.0, "v^T K v <= 0 for v={v:?}: {q}");
    }
}

fn max_mat_diff(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> f64 {
    let mut err = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            err = err.max((a[i][j] - b[i][j]).abs());
        }
    }
    err
}

#[test]
fn anisotropic_two_state_0_90_and_rotated_frame_spd_accuracy() {
    let phi = 0.12;
    let d_f = 12.0e-6;
    let s_v = 4.0 * phi / d_f;
    let k_para = 1.8;
    let k_perp = 0.65;

    let bases = [
        TwoStateFiberPermeability::jackson_james(0.15),
        TwoStateFiberPermeability::kozeny_carman(5.0, 0.2),
        TwoStateFiberPermeability::davies(0.1),
        TwoStateFiberPermeability::jackson_james(0.15).with_shielding(ContactShielding::Linear {
            alpha: 1.5,
            min_factor: 0.2,
        }),
    ];

    let rotations = [
        ("0deg_identity", PrincipalRotation::IDENTITY),
        ("90deg_rot_z", PrincipalRotation::from_rot_z(FRAC_PI_2)),
        ("90deg_rot_y", PrincipalRotation::from_rot_y(FRAC_PI_2)),
        (
            "3d_euler",
            PrincipalRotation::from_euler_zyx(0.41, -0.29, 0.73),
        ),
        (
            "3d_axis_angle",
            PrincipalRotation::from_axis_angle([1.0, 2.0, -1.5], 0.87),
        ),
    ];

    for base in bases {
        let k_iso = base.permeability(phi, s_v).unwrap();
        let expected_diag = [k_iso * k_para, k_iso * k_perp, k_iso * k_perp];
        let expected_trace = expected_diag[0] + expected_diag[1] + expected_diag[2];
        let expected_det = expected_diag[0] * expected_diag[1] * expected_diag[2];

        // 0-degree identity check
        let aniso_0 = base.anisotropic(k_para, k_perp);
        let k0 = aniso_0.permeability_tensor(phi, s_v, None).unwrap();
        assert_spd(k0);
        assert!((k0[0] - expected_diag[0]).abs() <= 1e-15 * expected_diag[0]);
        assert!((k0[1] - expected_diag[1]).abs() <= 1e-15 * expected_diag[1]);
        assert!((k0[2] - expected_diag[2]).abs() <= 1e-15 * expected_diag[2]);
        assert_eq!([k0[3], k0[4], k0[5]], [0.0, 0.0, 0.0]);

        // 90-degree rot_z swaps x and y principal axes
        let aniso_90z = aniso_0.with_rotation(PrincipalRotation::from_rot_z(FRAC_PI_2));
        let k90z = aniso_90z.permeability_tensor(phi, s_v, None).unwrap();
        assert_spd(k90z);
        assert!((k90z[0] - expected_diag[1]).abs() <= 1e-14 * k_iso);
        assert!((k90z[1] - expected_diag[0]).abs() <= 1e-14 * k_iso);
        assert!((k90z[2] - expected_diag[2]).abs() <= 1e-14 * k_iso);
        assert!(k90z[3].abs() <= 1e-14 * k_iso);
        assert!(k90z[4].abs() <= 1e-14 * k_iso);
        assert!(k90z[5].abs() <= 1e-14 * k_iso);

        // 90-degree rot_y swaps x and z principal axes
        let aniso_90y = aniso_0.with_rotation(PrincipalRotation::from_rot_y(FRAC_PI_2));
        let k90y = aniso_90y.permeability_tensor(phi, s_v, None).unwrap();
        assert_spd(k90y);
        assert!((k90y[0] - expected_diag[2]).abs() <= 1e-14 * k_iso);
        assert!((k90y[1] - expected_diag[1]).abs() <= 1e-14 * k_iso);
        assert!((k90y[2] - expected_diag[0]).abs() <= 1e-14 * k_iso);
        assert!(k90y[3].abs() <= 1e-14 * k_iso);
        assert!(k90y[4].abs() <= 1e-14 * k_iso);
        assert!(k90y[5].abs() <= 1e-14 * k_iso);

        for (label, rot) in rotations {
            let model = base.anisotropic(k_para, k_perp).with_rotation(rot);
            let k_sym = model.permeability_tensor(phi, s_v, None).unwrap();
            let inv_k_sym = model.inv_permeability_tensor(phi, s_v, None).unwrap();
            assert_spd(k_sym);
            assert_spd(inv_k_sym);

            // Explicit R * diag(K) * R^T check
            let r = rot.matrix();
            let diag = [
                [expected_diag[0], 0.0, 0.0],
                [0.0, expected_diag[1], 0.0],
                [0.0, 0.0, expected_diag[2]],
            ];
            let k_ref = mat_mul(mat_mul(r, diag), mat_transpose(r));
            let k_mat = sym_to_mat(k_sym);
            let diff = max_mat_diff(k_mat, k_ref);
            assert!(
                diff <= 1e-14 * k_iso,
                "{label}: K mismatch {diff:.3e} > 1e-14 * k_iso"
            );

            // Trace and determinant invariance
            let trace = k_sym[0] + k_sym[1] + k_sym[2];
            assert!((trace - expected_trace).abs() <= 1e-14 * expected_trace);
            assert!((det3(k_mat) - expected_det).abs() <= 1e-13 * expected_det);

            // Exact K * K^{-1} == I
            let prod = mat_mul(k_mat, sym_to_mat(inv_k_sym));
            let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            assert!(
                max_mat_diff(prod, ident) < 1e-13,
                "{label}: K * K^-1 != I"
            );

            // Conversion to PermeabilityLaw matches principal rotation and values
            let law = model.to_permeability_law(phi, s_v, None);
            assert!(law.is_anisotropic());
            if rot.is_identity() {
                assert_eq!(law.principal_rotation(), None);
            } else {
                assert_eq!(law.principal_rotation(), Some(rot));
            }
            let (ik_law, bf_law) = law.inv_k_and_beta_f_tensor(1.0 - phi);
            for d in 0..3 {
                assert!((ik_law[d] - 1.0 / expected_diag[d]).abs() <= 1e-14 / expected_diag[d]);
                let expected_bf = base.forchheimer_cf / expected_diag[d].sqrt();
                assert!((bf_law[d] - expected_bf).abs() <= 1e-14 * expected_bf);
            }
        }
    }

    // SoA batch parity & pure-gas fallback
    let model = TwoStateFiberPermeability::kozeny_carman(5.0, 0.1)
        .anisotropic(k_para, k_perp)
        .with_rotation(PrincipalRotation::from_euler_zyx(0.3, -0.5, 0.2));
    let phis = [0.0, 0.05, 0.12, 0.25];
    let svs: Vec<f64> = phis.iter().map(|&p| 4.0 * p / d_f).collect();
    let mut out = [[0.0; 6]; 4];
    model.eval_permeability_tensors_soa(&phis, &svs, None, &mut out);
    assert_eq!(out[0], [0.0; 6]);
    assert_eq!(model.to_permeability_law(0.0, 0.0, None), PermeabilityLaw::Zero);
    for i in 1..phis.len() {
        assert_eq!(out[i], model.permeability_tensor(phis[i], svs[i], None).unwrap());
    }
}

#[test]
fn anisotropic_two_state_flattening_and_frame_objectivity() {
    let phi = 0.10;
    let d_f = 10.0e-6;
    let s_v = 4.0 * phi / d_f;
    let flattening = FiberFlatteningScaling::IsochoricStretchPower {
        exponent: 1.5,
        min_scale: 0.1,
        max_scale: 10.0,
    };
    let base = TwoStateFiberPermeability::jackson_james(0.1);
    let model = base.anisotropic(1.5, 0.8).with_flattening(flattening);
    let k_iso = base.permeability(phi, s_v).unwrap();

    // Uniaxial 2x compaction along e_0: F = diag(0.5, 1, 1)
    let f_comp = [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let k_comp = model.principal_permeabilities(phi, s_v, Some(f_comp)).unwrap();
    let s0_exp = 0.5_f64.powf(2.0 / 3.0 * 1.5);
    let s1_exp = 0.5_f64.powf(-1.0 / 3.0 * 1.5);
    assert!((k_comp[0] - k_iso * 1.5 * s0_exp).abs() <= 1e-14 * k_iso);
    assert!((k_comp[1] - k_iso * 0.8 * s1_exp).abs() <= 1e-14 * k_iso);
    assert!((k_comp[2] - k_iso * 0.8 * s1_exp).abs() <= 1e-14 * k_iso);
    assert!(s0_exp < 1.0 && s1_exp > 1.0);
    assert!((s0_exp * s1_exp * s1_exp - 1.0).abs() < 1e-14);

    // Hydrostatic scaling and pure rigid rotation leave anisotropy unchanged.
    let f_hydro = [[0.7, 0.0, 0.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.7]];
    let q_rot = PrincipalRotation::from_euler_zyx(0.6, -0.4, 0.9);
    let k_none = model.principal_permeabilities(phi, s_v, None).unwrap();
    let k_hydro = model.principal_permeabilities(phi, s_v, Some(f_hydro)).unwrap();
    let k_rigid = model
        .principal_permeabilities(phi, s_v, Some(q_rot.matrix()))
        .unwrap();
    for d in 0..3 {
        assert!((k_hydro[d] - k_none[d]).abs() <= 1e-14 * k_none[d]);
        assert!((k_rigid[d] - k_none[d]).abs() <= 1e-14 * k_none[d]);
    }

    // Observer objectivity: F' = Q F, R' = Q R => K' = Q K Q^T.
    let r0 = PrincipalRotation::from_axis_angle([0.3, -0.7, 0.5], 0.55);
    let m0 = model.with_rotation(r0);
    let k_orig = sym_to_mat(m0.permeability_tensor(phi, s_v, Some(f_comp)).unwrap());

    let q_mat = q_rot.matrix();
    let f_prime = mat_mul(q_mat, f_comp);
    let r_prime = q_rot.compose(&r0);
    let m_prime = model.with_rotation(r_prime);
    let k_prime = sym_to_mat(m_prime.permeability_tensor(phi, s_v, Some(f_prime)).unwrap());
    let q_k_qt = mat_mul(mat_mul(q_mat, k_orig), mat_transpose(q_mat));
    assert!(
        max_mat_diff(k_prime, q_k_qt) <= 1e-13 * k_iso,
        "observer objectivity failed"
    );

    // Inverted / singular deformation gradient returns None cleanly.
    let f_singular = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let f_inverted = [[-0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert_eq!(model.permeability_tensor(phi, s_v, Some(f_singular)), None);
    assert_eq!(model.permeability_tensor(phi, s_v, Some(f_inverted)), None);
}

#[test]
fn anisotropic_two_state_exact_compaction_and_oxidation_order_invariance() {
    let mesh_cfg = make_mesh_cfg(16, 4, 4, [0.16, 0.04, 0.04]);
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let phi_0 = 0.08;
    let d_f0 = 12e-6;

    let pts_0 = make_block_points([0.0, 0.0, 0.0], [0.16, 0.04, 0.04], [32, 8, 8], phi_0);
    let areas_0: Vec<f64> = pts_0.iter().map(|p| 4.0 * p.volume / d_f0).collect();

    let compact_2x = |pts: &[PeriPoint]| -> Vec<PeriPoint> {
        pts.iter()
            .map(|p| {
                let mut q = *p;
                q.pos[0] *= 0.5;
                q
            })
            .collect()
    };
    let oxidize_50pct = |pts: &[PeriPoint], areas: &[f64]| -> (Vec<PeriPoint>, Vec<f64>) {
        let p_out = pts
            .iter()
            .map(|p| {
                let mut q = *p;
                q.volume *= 0.5;
                q
            })
            .collect();
        let a_out = areas.iter().map(|&a| a / SQRT_2).collect();
        (p_out, a_out)
    };

    // Path A: 2x compact, then 50% oxidize.
    let (pts_a, areas_a) = oxidize_50pct(&compact_2x(&pts_0), &areas_0);
    // Path B: 50% oxidize, then 2x compact.
    let (pts_b1, areas_b) = oxidize_50pct(&pts_0, &areas_0);
    let pts_b = compact_2x(&pts_b1);

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };

    let mut por_0 = PorosityField::default();
    let mut sv_0 = Vec::new();
    deposit_solid_fraction(&mesh, &pts_0, &mut por_0, pcfg);
    deposit_extensive_scalar(&mesh, &pts_0, &areas_0, &mut sv_0, pcfg);

    let mut por_a = PorosityField::default();
    let mut sv_a = Vec::new();
    deposit_solid_fraction(&mesh, &pts_a, &mut por_a, pcfg);
    deposit_extensive_scalar(&mesh, &pts_a, &areas_a, &mut sv_a, pcfg);

    let mut por_b = PorosityField::default();
    let mut sv_b = Vec::new();
    deposit_solid_fraction(&mesh, &pts_b, &mut por_b, pcfg);
    deposit_extensive_scalar(&mesh, &pts_b, &areas_b, &mut sv_b, pcfg);

    let f_comp = [[0.5, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rot = PrincipalRotation::from_euler_zyx(0.37, -0.22, 0.51);
    let flat = FiberFlatteningScaling::IsochoricStretchPower {
        exponent: 1.25,
        min_scale: 0.1,
        max_scale: 10.0,
    };

    let models = [
        TwoStateFiberPermeability::jackson_james(0.1)
            .anisotropic(1.7, 0.7)
            .with_rotation(rot),
        TwoStateFiberPermeability::kozeny_carman(5.0, 0.1)
            .anisotropic(1.7, 0.7)
            .with_rotation(rot)
            .with_flattening(flat),
        TwoStateFiberPermeability::davies(0.1)
            .with_shielding(ContactShielding::Exponential {
                alpha: 2.0,
                min_factor: 0.1,
            })
            .anisotropic(2.0, 0.5)
            .with_rotation(rot)
            .with_flattening(flat),
    ];

    let ng = mesh.n_ghost();
    for k in 0..4 {
        for j in 0..4 {
            for i in 2..6 {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                for (m_idx, model) in models.iter().enumerate() {
                    let ka = model.permeability_tensor(por_a.phi[c], sv_a[c], Some(f_comp)).unwrap();
                    let kb = model.permeability_tensor(por_b.phi[c], sv_b[c], Some(f_comp)).unwrap();
                    assert_spd(ka);
                    assert_spd(kb);
                    let scale = ka[0].abs().max(ka[1].abs()).max(ka[2].abs());
                    for entry in 0..6 {
                        assert!(
                            (ka[entry] - kb[entry]).abs() <= 1e-14 * scale,
                            "model {m_idx} cell ({i},{j},{k}) entry {entry}: path A != path B"
                        );
                    }
                    // Without flattening, restored phi == phi_0 and d_f == d_f0 / sqrt(2) => K_final == 0.5 * K_0.
                    if m_idx == 0 {
                        let k0 = model.permeability_tensor(por_0.phi[c], sv_0[c], None).unwrap();
                        for entry in 0..6 {
                            assert!(
                                (ka[entry] - 0.5 * k0[entry]).abs() <= 1e-13 * scale,
                                "cell ({i},{j},{k}) entry {entry}: K_final != 0.5 * K_0"
                            );
                        }
                    }
                }
            }
        }
    }
}
