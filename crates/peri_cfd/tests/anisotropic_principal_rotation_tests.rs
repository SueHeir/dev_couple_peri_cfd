//! Verification tests for optional local principal-axis rotation on
//! `PermeabilityLaw::Anisotropic` (3×3 SPD permeability tensor
//! `K = R diag(K_0, K_1, K_2) R^T` and rotated Forchheimer resistance).
//!
//! Covers:
//! 1. `PrincipalRotation` constructors, validation, and `SO(3)` algebra.
//! 2. Compactness (`size_of::<PermeabilityLaw>() <= 32`), 3×3 SPD tensor
//!    identities (`K * K^{-1} = I`, eigenvalues, Sylvester's criterion), and
//!    SoA batch evaluation.
//! 3. Axis-aligned parity (`IDENTITY` and 90° axis permutations) and isotropic
//!    rotation invariance across `Constant`, `KozenyCarman`, and `Tabulated`.
//! 4. Exact frame-indifference (`f_d(R u) = R f_d(u)`) and analytical
//!    rotated-frame Darcy / Darcy–Forchheimer pressure-drop invariance
//!    (including off-axis transverse coupling and coupled CFD channel flow).
//! 5. Single-point and coupled multi-cell `PointImplicit` (Trilinear &
//!    Quadratic B-spline) and `CellExactPointImplicit` 3×3 SPD solves: exact
//!    discrete residuals, unconditional stability at `K -> 1e-14`, momentum
//!    conservation, non-negative dissipation, and zero hot-loop allocations.
//! 6. Cell-local 3×3 SPD drag preconditioner (`PointImplicitDragPrecondPlugin`).

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6, PI};
use std::sync::Arc;

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use peri_cfd::prelude::*;

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sym_matvec(s: [f64; 6], v: [f64; 3]) -> [f64; 3] {
    [
        s[0] * v[0] + s[3] * v[1] + s[4] * v[2],
        s[3] * v[0] + s[1] * v[1] + s[5] * v[2],
        s[4] * v[0] + s[5] * v[1] + s[2] * v[2],
    ]
}

fn make_sample_tabulated_set() -> [Arc<TabulatedPermeability>; 3] {
    let phi = vec![0.05, 0.15, 0.30, 0.50, 0.70];
    let t0 = Arc::new(TabulatedPermeability::new(
        phi.clone(),
        vec![8e-9, 2.5e-9, 7e-10, 1.5e-10, 3e-11],
        vec![15.0, 45.0, 120.0, 350.0, 900.0],
    ));
    let t1 = Arc::new(TabulatedPermeability::new(
        phi.clone(),
        vec![2e-9, 6e-10, 1.5e-10, 3e-11, 5e-12],
        vec![40.0, 110.0, 300.0, 850.0, 2200.0],
    ));
    let t2 = Arc::new(TabulatedPermeability::new(
        phi,
        vec![5e-10, 1.2e-10, 3e-11, 6e-12, 1e-12],
        vec![90.0, 260.0, 720.0, 2000.0, 5000.0],
    ));
    [t0, t1, t2]
}

fn populate_smooth_state(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    porosity: &PorosityField,
    eos: &IdealGas,
) -> CfdState {
    let n_total = mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![ConsVar::ZERO; n_total],
        u0: vec![ConsVar::ZERO; n_total],
        rhs: vec![ConsVar::ZERO; n_total],
    };
    let lx = global.bounds_hi[0] - global.bounds_lo[0];
    let ly = global.bounds_hi[1] - global.bounds_lo[1];
    let lz = global.bounds_hi[2] - global.bounds_lo[2];

    for c in 0..n_total {
        let x = mesh.cell_centroid(c);
        let sx = (2.0 * PI * (x[0] - global.bounds_lo[0]) / lx).sin();
        let cy = (2.0 * PI * (x[1] - global.bounds_lo[1]) / ly).cos();
        let sz = (2.0 * PI * (x[2] - global.bounds_lo[2]) / lz).sin();

        let rho = 1.2 + 0.12 * sx + 0.06 * cy;
        let u = 9.5 + 3.1 * cy + 1.2 * sz;
        let v = -4.2 + 2.3 * sx;
        let w = 2.8 - 1.5 * cy + 0.8 * sz;
        let p = 101_325.0 + 3600.0 * sx + 1700.0 * cy + 600.0 * sz;
        let t = p / (rho * R_GAS);

        let eps = porosity.eps[c];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t));
        state.u[c] = u_intr * eps;
        state.rhs[c] = ConsVar {
            rho: 0.28 * sx,
            rho_u: -95.0 * cy + 40.0,
            rho_v: 34.0 * sx - 12.0,
            rho_w: -21.0 * sz + 11.0,
            rho_e: 1100.0 * sx - 350.0 * cy,
        };
    }
    state.u0 = state.u.clone();
    state
}

#[test]
fn principal_rotation_constructors_validation_and_compact_size() {
    assert!(
        std::mem::size_of::<PermeabilityLaw>() <= 32,
        "PermeabilityLaw must remain <= 32 bytes (got {})",
        std::mem::size_of::<PermeabilityLaw>()
    );

    // Invalid matrices rejected
    assert_eq!(
        PrincipalRotation::try_from_matrix([
            [f64::NAN, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]),
        Err(PrincipalRotationError::NonFinite)
    );
    assert!(matches!(
        PrincipalRotation::try_from_matrix([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        Err(PrincipalRotationError::NotOrthonormal { .. })
    ));
    assert!(matches!(
        PrincipalRotation::try_from_matrix([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        Err(PrincipalRotationError::NotRightHanded { .. })
    ));
    assert_eq!(
        PrincipalRotation::try_from_axes([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        Err(PrincipalRotationError::DegenerateAxis)
    );
    assert_eq!(
        PrincipalRotation::try_from_axes([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]),
        Err(PrincipalRotationError::DegenerateAxis)
    );
    assert_eq!(
        PrincipalRotation::try_from_axis_angle([0.0, 0.0, 0.0], 0.5),
        Err(PrincipalRotationError::DegenerateAxis)
    );
    assert_eq!(
        PrincipalRotation::try_from_quaternion([0.0, 0.0, 0.0, 0.0]),
        Err(PrincipalRotationError::DegenerateAxis)
    );

    // Cross-consistency between axis-angle, quaternion, and Euler constructors
    let axis = [1.0, -2.0, 3.0];
    let angle = 0.87;
    let r_aa = PrincipalRotation::from_axis_angle(axis, angle);
    let n = norm3(axis);
    let half = 0.5 * angle;
    let q = [
        half.cos(),
        half.sin() * axis[0] / n,
        half.sin() * axis[1] / n,
        half.sin() * axis[2] / n,
    ];
    let r_q = PrincipalRotation::from_quaternion(q);
    for (a, b) in r_aa.as_row_major().iter().zip(r_q.as_row_major().iter()) {
        assert!((a - b).abs() < 1e-14, "axis-angle vs quaternion mismatch: {a} vs {b}");
    }

    // Round-trip validation via try_from_matrix & to_local/to_global
    let r_eul = PrincipalRotation::from_euler_zyx(0.73, -0.41, 1.12);
    let r_rt = PrincipalRotation::try_from_matrix(r_eul.matrix()).expect("valid SO(3)");
    assert_eq!(r_rt, r_eul);

    let v = [3.7, -2.4, 5.1];
    let v_back = r_eul.to_global(r_eul.to_local(v));
    for d in 0..3 {
        assert!((v_back[d] - v[d]).abs() < 1e-14);
    }

    // R * R^T == I
    let prod = r_eul.compose(&r_eul.transpose());
    for (a, b) in prod
        .as_row_major()
        .iter()
        .zip(PrincipalRotation::IDENTITY.as_row_major().iter())
    {
        assert!((a - b).abs() < 1e-14);
    }

    // Gram-Schmidt from arbitrary non-orthogonal axes
    let r_gs = PrincipalRotation::from_axes([1.0, 1.0, 0.0], [0.2, 1.0, 0.5]);
    assert!(PrincipalRotation::try_from_matrix(r_gs.matrix()).is_ok());
}

#[test]
fn spd_tensor_identities_and_soa_batch() {
    let k_prin = [4.0e-9, 8.0e-10, 1.5e-10];
    let bf_prin = [25.0, 120.0, 480.0];
    let rot = PrincipalRotation::from_euler_zyx(0.61, -0.35, 0.94);

    let laws = [
        PermeabilityLaw::anisotropic_constant_rotated(k_prin, bf_prin, rot),
        PermeabilityLaw::anisotropic_kozeny_carman_rotated(k_prin, 0.72, bf_prin, rot),
        PermeabilityLaw::anisotropic_tabulated_rotated(make_sample_tabulated_set(), rot),
    ];

    for law in &laws {
        assert!(law.is_anisotropic());
        assert!(law.has_rotation());
        assert_eq!(law.principal_rotation(), Some(rot));

        let eps = 0.68;
        let k_sym = law.k_tensor_global(eps);
        let ik_sym = law.inv_k_tensor_global(eps);
        let (ik_prin, _) = law.inv_k_and_beta_f_tensor(eps);

        // Sylvester's criterion for strict positive definiteness of K and K^{-1}
        for mat in [k_sym, ik_sym] {
            let m1 = mat[0];
            let m2 = mat[0] * mat[1] - mat[3] * mat[3];
            let m3 = mat[0] * (mat[1] * mat[2] - mat[5] * mat[5])
                - mat[3] * (mat[3] * mat[2] - mat[5] * mat[4])
                + mat[4] * (mat[3] * mat[5] - mat[1] * mat[4]);
            assert!(m1 > 0.0 && m2 > 0.0 && m3 > 0.0, "tensor not SPD: {mat:?}");
        }

        // Eigenvector checks: K e_d = K_d e_d and K^{-1} e_d = (1/K_d) e_d
        for (d, &ik_d) in ik_prin.iter().enumerate() {
            let e_d = rot.axis(d);
            let ke = sym_matvec(k_sym, e_d);
            let ike = sym_matvec(ik_sym, e_d);
            let k_d = 1.0 / ik_d;
            for i in 0..3 {
                assert!(
                    (ke[i] - k_d * e_d[i]).abs() <= 1e-13 * k_d,
                    "K eigenvector error on axis {d}"
                );
                assert!(
                    (ike[i] - ik_d * e_d[i]).abs() <= 1e-13 * ik_d,
                    "K^-1 eigenvector error on axis {d}"
                );
            }
        }

        // K * K^{-1} == I on arbitrary test vector
        let v = [1.3, -0.7, 2.1];
        let v_rt = sym_matvec(k_sym, sym_matvec(ik_sym, v));
        for i in 0..3 {
            assert!((v_rt[i] - v[i]).abs() < 1e-13, "K * K^-1 != I");
        }

        // SoA batch matches scalar evaluation
        let eps_vec = [0.45, 0.60, 0.72, 0.85, 0.93];
        let mut xx = vec![0.0; eps_vec.len()];
        let mut yy = vec![0.0; eps_vec.len()];
        let mut zz = vec![0.0; eps_vec.len()];
        let mut xy = vec![0.0; eps_vec.len()];
        let mut xz = vec![0.0; eps_vec.len()];
        let mut yz = vec![0.0; eps_vec.len()];
        law.eval_inv_k_tensor_global_soa(&eps_vec, &mut xx, &mut yy, &mut zz, &mut xy, &mut xz, &mut yz);
        for (i, &e) in eps_vec.iter().enumerate() {
            let ref_t = law.inv_k_tensor_global(e);
            assert_eq!([xx[i], yy[i], zz[i], xy[i], xz[i], yz[i]], ref_t);
        }
    }
}

#[test]
fn axis_aligned_parity_90deg_permutation_and_isotropic_invariance() {
    let eps = 0.7;
    let rho = 1.25;
    let mu = 1.85e-5;
    let m_g = eps * rho;
    let dt = 2.0e-4;
    let u_rel = [8.5, -5.2, 3.1];

    // 1. IDENTITY rotation matches unrotated anisotropic bit-for-bit
    let k = [5.0e-9, 1.0e-9, 2.0e-10];
    let bf = [20.0, 90.0, 310.0];
    let unrot = PermeabilityLaw::anisotropic_constant(k, bf);
    let rot_id = unrot.clone().with_principal_rotation(PrincipalRotation::IDENTITY);
    assert!(!rot_id.has_rotation());
    assert_eq!(
        unrot.drag_force_density(eps, rho, mu, u_rel),
        rot_id.drag_force_density(eps, rho, mu, u_rel)
    );
    assert_eq!(
        point_implicit_darcy_forchheimer(&unrot, eps, rho, mu, m_g, u_rel, dt),
        point_implicit_darcy_forchheimer(&rot_id, eps, rho, mu, m_g, u_rel, dt)
    );

    // Explicit AnisotropicPermeability::Rotated with IDENTITY also matches bit-for-bit
    let explicit_id = PermeabilityLaw::Anisotropic(Arc::new(AnisotropicPermeability::Rotated {
        base: Arc::new(AnisotropicPermeability::Constant {
            permeability: k,
            forchheimer: bf,
        }),
        rotation: PrincipalRotation::IDENTITY,
    }));
    assert_eq!(
        unrot.drag_force_density(eps, rho, mu, u_rel),
        explicit_id.drag_force_density(eps, rho, mu, u_rel)
    );
    assert_eq!(
        point_implicit_darcy_forchheimer(&unrot, eps, rho, mu, m_g, u_rel, dt),
        point_implicit_darcy_forchheimer(&explicit_id, eps, rho, mu, m_g, u_rel, dt)
    );

    // 2. 90-degree z-rotation swaps local x -> +y and local y -> -x, so global
    //    (x, y, z) sees (K_1, K_0, K_2) and (bf_1, bf_0, bf_2).
    let rot_z90 = PermeabilityLaw::anisotropic_constant_rotated(
        k,
        bf,
        PrincipalRotation::from_rot_z(FRAC_PI_2),
    );
    let swapped_xy = PermeabilityLaw::anisotropic_constant([k[1], k[0], k[2]], [bf[1], bf[0], bf[2]]);
    let f_rot = rot_z90.drag_force_density(eps, rho, mu, u_rel);
    let f_swp = swapped_xy.drag_force_density(eps, rho, mu, u_rel);
    let scale = norm3(f_swp).max(1.0);
    for d in 0..3 {
        assert!(
            (f_rot[d] - f_swp[d]).abs() <= 1e-13 * scale,
            "90-deg rot_z drag mismatch on axis {d}: {} vs {}",
            f_rot[d],
            f_swp[d]
        );
    }
    let pi_rot = point_implicit_darcy_forchheimer(&rot_z90, eps, rho, mu, m_g, u_rel, dt);
    let pi_swp = point_implicit_darcy_forchheimer(&swapped_xy, eps, rho, mu, m_g, u_rel, dt);
    for d in 0..3 {
        assert!(
            (pi_rot.force_density[d] - pi_swp.force_density[d]).abs()
                <= 1e-13 * norm3(pi_swp.force_density).max(1.0)
        );
        assert!(
            (pi_rot.rel_vel[d] - pi_swp.rel_vel[d]).abs() <= 1e-13 * norm3(pi_swp.rel_vel).max(1.0)
        );
    }

    // 3. Isotropic law with arbitrary 3D rotation matches scalar Constant
    let k_iso = 1.5e-9;
    let bf_iso = 85.0;
    let rot_3d = PrincipalRotation::from_euler_zyx(0.83, -0.52, 1.27);
    let iso_scalar = PermeabilityLaw::Constant {
        permeability: k_iso,
        forchheimer: bf_iso,
    };
    let aniso_eq_rot =
        PermeabilityLaw::anisotropic_constant_rotated([k_iso; 3], [bf_iso; 3], rot_3d);
    let f_iso = iso_scalar.drag_force_density(eps, rho, mu, u_rel);
    let f_ar = aniso_eq_rot.drag_force_density(eps, rho, mu, u_rel);
    for d in 0..3 {
        assert!((f_iso[d] - f_ar[d]).abs() <= 1e-13 * norm3(f_iso).max(1.0));
    }
    let pi_iso = point_implicit_darcy_forchheimer(&iso_scalar, eps, rho, mu, m_g, u_rel, dt);
    let pi_ar = point_implicit_darcy_forchheimer(&aniso_eq_rot, eps, rho, mu, m_g, u_rel, dt);
    for d in 0..3 {
        assert!((pi_iso.force_density[d] - pi_ar.force_density[d]).abs() <= 1e-13 * norm3(pi_iso.force_density).max(1.0));
        assert!((pi_iso.rel_vel[d] - pi_ar.rel_vel[d]).abs() <= 1e-13 * norm3(pi_iso.rel_vel).max(1.0));
    }
}

#[test]
fn analytical_rotated_frame_darcy_forchheimer_invariance() {
    let eps = 0.65;
    let rho = 1.18;
    let mu = 1.85e-5;
    let m_g = eps * rho;
    let dt = 5.0e-4;
    let u_loc = [6.4, -3.7, 2.2];
    let rot = PrincipalRotation::from_euler_zyx(0.73, -0.41, 1.12);
    let u_rot = rot.to_global(u_loc);

    let pairs = [
        (
            "Constant Darcy",
            PermeabilityLaw::anisotropic_constant([6e-9, 1.2e-9, 2.5e-10], [0.0; 3]),
            PermeabilityLaw::anisotropic_constant_rotated([6e-9, 1.2e-9, 2.5e-10], [0.0; 3], rot),
        ),
        (
            "Constant Darcy-Forchheimer",
            PermeabilityLaw::anisotropic_constant([6e-9, 1.2e-9, 2.5e-10], [30.0, 140.0, 420.0]),
            PermeabilityLaw::anisotropic_constant_rotated(
                [6e-9, 1.2e-9, 2.5e-10],
                [30.0, 140.0, 420.0],
                rot,
            ),
        ),
        (
            "KozenyCarman",
            PermeabilityLaw::anisotropic_kozeny_carman(
                [4e-9, 9e-10, 2e-10],
                0.7,
                [25.0, 110.0, 350.0],
            ),
            PermeabilityLaw::anisotropic_kozeny_carman_rotated(
                [4e-9, 9e-10, 2e-10],
                0.7,
                [25.0, 110.0, 350.0],
                rot,
            ),
        ),
        (
            "Tabulated",
            PermeabilityLaw::anisotropic_tabulated(make_sample_tabulated_set()),
            PermeabilityLaw::anisotropic_tabulated_rotated(make_sample_tabulated_set(), rot),
        ),
    ];

    for (name, unrot, rotated) in &pairs {
        // 1. Drag force frame-indifference: f_rot(R u) == R f_unrot(u)
        let f_unrot = unrot.drag_force_density(eps, rho, mu, u_loc);
        let f_expected = rot.to_global(f_unrot);
        let f_rot = rotated.drag_force_density(eps, rho, mu, u_rot);
        let f_scale = norm3(f_expected).max(1.0);
        for d in 0..3 {
            assert!(
                (f_rot[d] - f_expected[d]).abs() <= 1e-13 * f_scale,
                "{name}: drag frame-indifference failed on axis {d}: {} vs {}",
                f_rot[d],
                f_expected[d]
            );
        }

        // 2. Analytic -grad(p) frame-indifference
        let u_sup_loc = [eps * u_loc[0], eps * u_loc[1], eps * u_loc[2]];
        let u_sup_rot = rot.to_global(u_sup_loc);
        let gp_expected = rot.to_global(unrot.analytic_grad_p(eps, rho, mu, u_sup_loc));
        let gp_rot = rotated.analytic_grad_p(eps, rho, mu, u_sup_rot);
        let gp_scale = norm3(gp_expected).max(1.0);
        for d in 0..3 {
            assert!(
                (gp_rot[d] - gp_expected[d]).abs() <= 1e-13 * gp_scale,
                "{name}: analytic_grad_p invariance failed on axis {d}"
            );
        }

        // 3. Single-point PointImplicit frame-indifference + exact implicit residual
        let pi_unrot = point_implicit_darcy_forchheimer(unrot, eps, rho, mu, m_g, u_loc, dt);
        let pi_rot = point_implicit_darcy_forchheimer(rotated, eps, rho, mu, m_g, u_rot, dt);
        let w_exp = rot.to_global(pi_unrot.rel_vel);
        let fd_exp = rot.to_global(pi_unrot.force_density);
        for d in 0..3 {
            assert!(
                (pi_rot.rel_vel[d] - w_exp[d]).abs() <= 1e-13 * norm3(w_exp).max(1.0),
                "{name}: PI rel_vel invariance failed"
            );
            assert!(
                (pi_rot.force_density[d] - fd_exp[d]).abs() <= 1e-13 * norm3(fd_exp).max(1.0),
                "{name}: PI force_density invariance failed"
            );
        }
        // Check exact backward-Euler equation: m * (w* - w_pred) + dt * f_d(w*) == 0
        let fd_check = rotated.drag_force_density(eps, rho, mu, pi_rot.rel_vel);
        for d in 0..3 {
            let res = m_g * (pi_rot.rel_vel[d] - u_rot[d]) + dt * fd_check[d];
            assert!(
                res.abs() <= 1e-12 * (m_g * norm3(u_rot)).max(1.0),
                "{name}: PI residual non-zero ({res:.3e})"
            );
        }
        // Strict non-negative dissipation: w* · f_d(w*) >= 0
        assert!(dot3(pi_rot.rel_vel, pi_rot.force_density) >= 0.0);
    }

    // 4. Analytical 2-D tilted Darcy pressure-gradient streamwise + transverse check
    let k1 = 5.0e-9;
    let k2 = 5.0e-10; // 10:1 anisotropy
    let k3 = 1.0e-9;
    let u_sup_x = 0.8;
    for &theta in &[0.0, FRAC_PI_6, FRAC_PI_4, FRAC_PI_2] {
        let r = PrincipalRotation::from_rot_z(theta);
        let law = PermeabilityLaw::anisotropic_constant_rotated([k1, k2, k3], [0.0; 3], r);
        let gp = law.analytic_grad_p(eps, rho, mu, [u_sup_x, 0.0, 0.0]);
        let (s, c) = theta.sin_cos();
        let expected_x = mu * u_sup_x * (c * c / k1 + s * s / k2);
        let expected_y = mu * u_sup_x * s * c * (1.0 / k1 - 1.0 / k2);
        assert!(
            (gp[0] - expected_x).abs() <= 1e-13 * expected_x.abs().max(1.0),
            "theta={theta}: streamwise -dp/dx mismatch {} vs {}",
            gp[0],
            expected_x
        );
        assert!(
            (gp[1] - expected_y).abs() <= 1e-13 * expected_x.abs().max(1.0),
            "theta={theta}: transverse -dp/dy mismatch {} vs {}",
            gp[1],
            expected_y
        );
        assert!(gp[2].abs() <= 1e-15);
    }
}

/// Coupled 3-D porous-box analytical rotated-frame Darcy pressure-drop invariance:
/// drive a spatially uniform periodic porous block with a prescribed pressure
/// gradient `-∇p = R [g_0, g_1, g_2]^T` and verify that the steady-state
/// coupled CFD-PD velocity under `Explicit`, `PointImplicit`, and
/// `CellExactPointImplicit` converges to the exact rotated Darcy solution
/// `u_sup^* = R [g_0 K_0 / μ, g_1 K_1 / μ, g_2 K_2 / μ]^T` (invariant under
/// arbitrary 3-D rotation `R`).
fn make_uniform_block_points(
    lo: [f64; 3],
    hi: [f64; 3],
    n: [usize; 3],
    phi_target: f64,
) -> Vec<PeriPoint> {
    let total_vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    let n_pts = n[0] * n[1] * n[2];
    let pt_vol = phi_target * total_vol / (n_pts as f64);
    let dx = (hi[0] - lo[0]) / (n[0] as f64);
    let dy = (hi[1] - lo[1]) / (n[1] as f64);
    let dz = (hi[2] - lo[2]) / (n[2] as f64);
    let mut pts = Vec::with_capacity(n_pts);
    let mut id = 1u64;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        lo[0] + (i as f64 + 0.5) * dx,
                        lo[1] + (j as f64 + 0.5) * dy,
                        lo[2] + (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: pt_vol,
                });
                id += 1;
            }
        }
    }
    pts
}

#[test]
fn coupled_cfd_rotated_frame_darcy_pressure_drop_invariance() {
    let eos = IdealGas::air();
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 4,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.04, 0.04],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_mesh_config(&cfg);

    let phi_target = 0.35;
    let eps_target = 1.0 - phi_target;
    let points = make_uniform_block_points([0.0, 0.0, 0.0], [0.04, 0.04, 0.04], [4, 4, 4], phi_target);
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    let mut porosity = PorosityField::default();
    deposit_solid_fraction_global(&mesh, &global, &points, &mut porosity, por_cfg);

    let mu = 1.85e-5;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let k_prin = [4.0e-9, 8.0e-10, 2.0e-10];
    let gp_loc = [1500.0, -900.0, 600.0]; // -∇p in local principal frame [Pa/m]
    let u_sup_loc_exact = [
        gp_loc[0] * k_prin[0] / mu,
        gp_loc[1] * k_prin[1] / mu,
        gp_loc[2] * k_prin[2] / mu,
    ];
    let u_g_loc_exact = [
        u_sup_loc_exact[0] / eps_target,
        u_sup_loc_exact[1] / eps_target,
        u_sup_loc_exact[2] / eps_target,
    ];

    let rotations = [
        ("identity", PrincipalRotation::IDENTITY),
        ("rot_z_30deg", PrincipalRotation::from_rot_z(FRAC_PI_6)),
        ("rot_z_45deg", PrincipalRotation::from_rot_z(FRAC_PI_4)),
        (
            "euler_3d",
            PrincipalRotation::from_euler_zyx(0.73, -0.41, 1.12),
        ),
    ];

    let integrations = [
        (DragIntegration::PointImplicit, 5.0e-3, 120),
        (DragIntegration::CellExactPointImplicit, 5.0e-3, 120),
        (DragIntegration::Explicit, 2.0e-5, 650),
    ];

    for (integration, dt, n_steps) in integrations {
        for (rot_name, rot) in &rotations {
            let law = PermeabilityLaw::anisotropic_constant_rotated(k_prin, [0.0; 3], *rot);
            let perm = PointPermeability::uniform(law);
            let gp_glob = rot.to_global(gp_loc);
            let u_g_exact = rot.to_global(u_g_loc_exact);

            // Start from rest (u_g = 0) and march to steady state under body force ε (-∇p)
            let mut state = CfdState {
                u: vec![ConsVar::ZERO; mesh.n_cells_total()],
                u0: vec![ConsVar::ZERO; mesh.n_cells_total()],
                rhs: vec![ConsVar::ZERO; mesh.n_cells_total()],
            };
            let u_intr0 = eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));
            for c in 0..mesh.n_cells_total() {
                state.u[c] = u_intr0 * porosity.eps[c];
            }

            let drag_cfg = DragConfig {
                viscosity: mu,
                include_pressure_grad: false,
                include_drag_work: false,
                stage_weights: StageWeightScheme::ForwardEuler,
                phi_min: 1e-12,
                integration,
            };
            let mut scratch = DragScratchBuffers::default();
            let mut forces = Vec::new();

            for _ in 0..n_steps {
                for c in 0..mesh.n_cells_total() {
                    let ec = porosity.eps[c];
                    state.rhs[c] = ConsVar {
                        rho: 0.0,
                        rho_u: ec * gp_glob[0],
                        rho_v: ec * gp_glob[1],
                        rho_w: ec * gp_glob[2],
                        rho_e: 0.0,
                    };
                }
                let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                    &mesh,
                    &global,
                    &mut state,
                    &porosity,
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
                // Exact momentum conservation every step
                let f_scale = norm3(totals.pd_drag_force).max(1.0);
                for d in 0..3 {
                    assert!(
                        (totals.cfd_drag_sink[d] + totals.pd_drag_force[d]).abs()
                            <= 1e-13 * f_scale,
                        "{integration:?}/{rot_name}: momentum conservation error"
                    );
                }
                for c in 0..mesh.n_cells_total() {
                    if mesh.is_local_cell(c) {
                        state.u[c] = state.u[c] + state.rhs[c] * dt;
                    }
                }
            }

            // Check steady-state velocity in interior cells matches exact rotated Darcy solution
            let u_scale = norm3(u_g_exact);
            let mut max_rel_err = 0.0_f64;
            for (c, u_cell) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
                if !mesh.is_local_cell(c) {
                    continue;
                }
                let inv_m = 1.0 / u_cell.rho;
                let u_num = [
                    u_cell.rho_u * inv_m,
                    u_cell.rho_v * inv_m,
                    u_cell.rho_w * inv_m,
                ];
                let err = norm3([
                    u_num[0] - u_g_exact[0],
                    u_num[1] - u_g_exact[1],
                    u_num[2] - u_g_exact[2],
                ]) / u_scale;
                max_rel_err = max_rel_err.max(err);
            }
            assert!(
                max_rel_err < 1e-10,
                "{integration:?}/{rot_name}: rotated Darcy steady velocity rel error = {max_rel_err:.3e}"
            );
        }
    }
}

/// Verify coupled multi-cell `PointImplicit` (overlapping Trilinear and
/// Quadratic B-spline stencils with spatially varying curved-body rotations)
/// and `CellExactPointImplicit` 3×3 SPD solves:
/// - exact discrete backward-Euler residual,
/// - unconditional stability and `O(K)` no-slip limit at `K -> 1e-14`,
/// - exact momentum conservation and non-negative dissipation,
/// - zero hot-loop heap allocations in `DragScratchBuffers`.
#[test]
fn coupled_point_implicit_and_cell_exact_3x3_spd_and_zero_allocs() {
    let eos = IdealGas::air();
    let cfg = UniformMeshConfig {
        nx: 6,
        ny: 5,
        nz: 4,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.06, 0.05, 0.04],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_mesh_config(&cfg);

    let mut points = make_uniform_block_points(
        [0.01, 0.01, 0.01],
        [0.05, 0.04, 0.03],
        [8, 6, 4],
        0.32,
    );
    // Assign spatially varying velocities and curved-body local rotations (cylindrical frame)
    let center = [0.03, 0.025, 0.02];
    let base_const = Arc::new(AnisotropicPermeability::Constant {
        permeability: [4.0e-9, 6.0e-10, 1.5e-10],
        forchheimer: [35.0, 140.0, 420.0],
    });
    let mut laws = Vec::with_capacity(points.len());
    for (i, p) in points.iter_mut().enumerate() {
        let dx = p.pos[0] - center[0];
        let dy = p.pos[1] - center[1];
        let dz = p.pos[2] - center[2];
        let theta = dy.atan2(dx);
        let pitch = 0.25 * (dz / 0.02);
        let rot = PrincipalRotation::from_euler_zyx(theta, pitch, 0.15 * (i % 5) as f64);
        p.vel = [0.4 * theta.cos(), -0.3 * theta.sin(), 0.2];
        laws.push(PermeabilityLaw::Anisotropic(Arc::new(
            AnisotropicPermeability::Rotated {
                base: Arc::clone(&base_const),
                rotation: rot,
            },
        )));
    }
    let perm = PointPermeability::per_point(laws);

    for kernel in [DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-4,
        };
        let mut porosity = PorosityField::default();
        deposit_solid_fraction_global(&mesh, &global, &points, &mut porosity, por_cfg);
        let base_state = populate_smooth_state(&mesh, &global, &porosity, &eos);

        for integration in [
            DragIntegration::PointImplicit,
            DragIntegration::CellExactPointImplicit,
        ] {
            let drag_cfg = DragConfig {
                viscosity: 1.85e-5,
                include_pressure_grad: true,
                include_drag_work: true,
                stage_weights: StageWeightScheme::ForwardEuler,
                phi_min: 1e-12,
                integration,
            };
            let dt = 2.0e-3;
            let mut scratch = DragScratchBuffers::default();
            let mut forces = Vec::new();

            // Warm-up call to size SoA scratch buffers
            let mut st0 = CfdState {
                u: base_state.u.clone(),
                u0: base_state.u0.clone(),
                rhs: base_state.rhs.clone(),
            };
            let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                &mesh,
                &global,
                &mut st0,
                &porosity,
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

            // Check momentum conservation
            let f_scale = norm3(totals.pd_drag_force).max(1.0);
            for d in 0..3 {
                assert!(
                    (totals.cfd_drag_sink[d] + totals.pd_drag_force[d]).abs() <= 1e-12 * f_scale,
                    "{kernel:?}/{integration:?}: momentum conservation failed"
                );
            }

            // Record scratch capacities and verify zero reallocations on repeated calls
            let cap_before = scratch.coupled_scratch_capacities();
            let gamma_cap_before = (
                scratch.gamma_cell.capacity(),
                scratch.gamma_cell_xy.capacity(),
                scratch.gamma_cell_xz.capacity(),
                scratch.gamma_cell_yz.capacity(),
            );
            for _ in 0..3 {
                let mut st = CfdState {
                    u: base_state.u.clone(),
                    u0: base_state.u0.clone(),
                    rhs: base_state.rhs.clone(),
                };
                let _ = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                    &mesh,
                    &global,
                    &mut st,
                    &porosity,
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
                assert_eq!(
                    scratch.coupled_scratch_capacities(),
                    cap_before,
                    "{kernel:?}/{integration:?}: coupled scratch reallocated in hot loop"
                );
                assert_eq!(
                    (
                        scratch.gamma_cell.capacity(),
                        scratch.gamma_cell_xy.capacity(),
                        scratch.gamma_cell_xz.capacity(),
                        scratch.gamma_cell_yz.capacity(),
                    ),
                    gamma_cap_before,
                    "{kernel:?}/{integration:?}: gamma scratch reallocated in hot loop"
                );
            }
        }
    }

    // Stiff K -> 1e-14 rotated no-slip limit for both PointImplicit and CellExactPointImplicit
    let stiff_rot = PrincipalRotation::from_euler_zyx(0.65, -0.45, 0.92);
    let stiff_law = PermeabilityLaw::anisotropic_constant_rotated(
        [1.0e-14, 5.0e-14, 2.0e-14],
        [0.0; 3],
        stiff_rot,
    );
    let stiff_perm = PointPermeability::uniform(stiff_law);
    let static_pts =
        make_uniform_block_points([0.0, 0.0, 0.0], [0.06, 0.05, 0.04], [6, 5, 4], 0.4);
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    let mut porosity = PorosityField::default();
    deposit_solid_fraction_global(&mesh, &global, &static_pts, &mut porosity, por_cfg);
    let base_state = populate_smooth_state(&mesh, &global, &porosity, &eos);

    for integration in [
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let mut st = CfdState {
            u: base_state.u.clone(),
            u0: base_state.u0.clone(),
            rhs: base_state.rhs.clone(),
        };
        let dt = 1.0e-2;
        let drag_cfg = DragConfig {
            viscosity: 1.85e-5,
            include_pressure_grad: false,
            include_drag_work: false,
            stage_weights: StageWeightScheme::ForwardEuler,
            phi_min: 1e-12,
            integration,
        };
        let mut forces = Vec::new();
        let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
            &mesh,
            &global,
            &mut st,
            &porosity,
            &eos,
            &static_pts,
            &stiff_perm,
            por_cfg,
            drag_cfg,
            dt,
            &mut forces,
        );
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_new = st.u[c] + st.rhs[c] * dt;
            assert!(u_new.rho.is_finite() && u_new.rho_u.is_finite());
            let speed_new =
                norm3([u_new.rho_u, u_new.rho_v, u_new.rho_w]) / u_new.rho.max(1e-30);
            assert!(
                speed_new < 1e-5,
                "{integration:?}: stiff rotated no-slip limit failed (speed={speed_new:.3e})"
            );
        }
    }
}

#[test]
fn cell_local_3x3_spd_drag_preconditioner_invariants() {
    let rot = PrincipalRotation::from_euler_zyx(0.55, -0.32, 0.88);
    let alpha_loc = [12.0, 150.0, 900.0];
    let alpha_sym = rot.rotate_diag_tensor(alpha_loc);

    let rho = 0.85;
    let u_loc = [4.0, -2.5, 1.5];
    let u_glob = rot.to_global(u_loc);
    let ke = 0.5 * rho * dot3(u_glob, u_glob);
    let u_bulk_glob = ConsVar {
        rho,
        rho_u: rho * u_glob[0],
        rho_v: rho * u_glob[1],
        rho_w: rho * u_glob[2],
        rho_e: 2.0e5 + ke,
    };
    let u_bulk_loc = ConsVar {
        rho,
        rho_u: rho * u_loc[0],
        rho_v: rho * u_loc[1],
        rho_w: rho * u_loc[2],
        rho_e: 2.0e5 + ke,
    };

    let r_mom_loc = [350.0, -620.0, 190.0];
    let r_mom_glob = rot.to_global(r_mom_loc);
    let rhs_loc = ConsVar {
        rho: 1.7,
        rho_u: r_mom_loc[0],
        rho_v: r_mom_loc[1],
        rho_w: r_mom_loc[2],
        rho_e: 4.5e4,
    };
    let rhs_glob = ConsVar {
        rho: 1.7,
        rho_u: r_mom_glob[0],
        rho_v: r_mom_glob[1],
        rho_w: r_mom_glob[2],
        rho_e: 4.5e4,
    };

    let out_loc = apply_point_implicit_drag_precond_anisotropic(rhs_loc, &u_bulk_loc, alpha_loc);
    let out_glob = apply_point_implicit_drag_precond_tensor(rhs_glob, &u_bulk_glob, alpha_sym);

    // 1. Exact continuity residual preservation
    assert_eq!(out_glob.rho, rhs_glob.rho);

    // 2. Exact internal-energy / temperature residual orthogonality:
    //    w_T^T (r_new - r_in) = (r_e_new - r_e_in) - u · (r_mom_new - r_mom_in) == 0
    let dr_mom = [
        out_glob.rho_u - rhs_glob.rho_u,
        out_glob.rho_v - rhs_glob.rho_v,
        out_glob.rho_w - rhs_glob.rho_w,
    ];
    let wt_dot_dr = (out_glob.rho_e - rhs_glob.rho_e) - dot3(u_glob, dr_mom);
    assert!(wt_dot_dr.abs() < 1e-10, "w_T^T dr != 0: {wt_dot_dr:.3e}");

    // 3. Exact rotation invariance: out_glob_mom == R out_loc_mom, out_glob.rho_e == out_loc.rho_e
    let exp_mom = rot.to_global([out_loc.rho_u, out_loc.rho_v, out_loc.rho_w]);
    let got_mom = [out_glob.rho_u, out_glob.rho_v, out_glob.rho_w];
    for d in 0..3 {
        assert!(
            (got_mom[d] - exp_mom[d]).abs() <= 1e-11 * norm3(exp_mom).max(1.0),
            "precond rotation invariance failed on axis {d}"
        );
    }
    assert!(
        (out_glob.rho_e - out_loc.rho_e).abs() <= 1e-10 * out_loc.rho_e.abs().max(1.0),
        "precond energy rotation invariance failed"
    );

    // 4. Exact fixed point: zero residual maps to zero residual
    let out_zero = apply_point_implicit_drag_precond_tensor(ConsVar::ZERO, &u_bulk_glob, alpha_sym);
    assert_eq!(out_zero, ConsVar::ZERO);
}

/// Independent 3×3 symmetric linear solver (adjugate / Cramer's rule) used as
/// an external analytical oracle for the heterogeneous-rotation single-cell
/// `CellExactPointImplicit` test.
fn solve_sym3_oracle(a: [f64; 6], b: [f64; 3]) -> [f64; 3] {
    let [a00, a11, a22, a01, a02, a12] = a;
    let c00 = a11 * a22 - a12 * a12;
    let c01 = -(a01 * a22 - a12 * a02);
    let c02 = a01 * a12 - a11 * a02;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = -(a00 * a12 - a01 * a02);
    let c22 = a00 * a11 - a01 * a01;
    let det = a00 * c00 + a01 * c01 + a02 * c02;
    assert!(det > 0.0, "expected SPD 3x3 matrix, got det={det:.3e}");
    let inv_det = 1.0 / det;
    [
        (c00 * b[0] + c01 * b[1] + c02 * b[2]) * inv_det,
        (c01 * b[0] + c11 * b[1] + c12 * b[2]) * inv_det,
        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv_det,
    ]
}

/// Verify per-point `CellExactPointImplicit` drag forces, non-negative
/// per-point dissipation, and updated cell velocity when a single cell
/// contains multiple points with heterogeneous, non-commuting local
/// principal-axis rotations.
///
/// For cell `c` containing stationary points `p` with conductance tensors
/// `B_p = w_{p,c} v_{bulk,p} β_p` and cell operator
/// `A_c = I + (dt / m_c) Σ_p B_p / V_c`, the exact implicit relative velocity
/// is `u_rel^{n+1} = A_c^{-1} u_rel` and the exact per-point drag force is
/// `f_p = B_p (A_c^{-1} u_rel)` — NOT `A_c^{-1} (B_p u_rel)`, because `B_p`
/// and `A_c` do not commute when points in the same cell have distinct local
/// frames.
#[test]
fn cell_exact_point_implicit_heterogeneous_rotation_single_cell() {
    let cfg = UniformMeshConfig {
        nx: 3,
        ny: 3,
        nz: 3,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.03, 0.03, 0.03],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let eos = IdealGas::air();
    let ng = mesh.n_ghost();
    let c_mid = mesh.idx_raw(1 + ng, 1 + ng, 1 + ng);
    let vc = mesh.cell_volume(c_mid);
    let center = mesh.cell_centroid(c_mid);

    // Place three stationary points strictly inside the center cell with
    // distinct local principal-axis rotations and 100:1 permeability contrast.
    let pts = vec![
        PeriPoint {
            id: 0,
            pos: [center[0] - 1.5e-3, center[1] - 1.0e-3, center[2] + 0.5e-3],
            vel: [0.0, 0.0, 0.0],
            volume: 0.14 * vc,
        },
        PeriPoint {
            id: 1,
            pos: [center[0] + 1.2e-3, center[1] + 0.8e-3, center[2] - 0.7e-3],
            vel: [0.0, 0.0, 0.0],
            volume: 0.16 * vc,
        },
        PeriPoint {
            id: 2,
            pos: [center[0] + 0.3e-3, center[1] - 1.1e-3, center[2] + 1.2e-3],
            vel: [0.0, 0.0, 0.0],
            volume: 0.10 * vc,
        },
    ];

    let rot0 = PrincipalRotation::from_euler_zyx(0.42, -0.31, 0.77);
    let rot1 = PrincipalRotation::from_euler_zyx(-0.95, 0.63, -0.52);
    let rot2 = PrincipalRotation::from_axis_angle([1.0, 2.0, -1.5], 1.18);

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut porosity = PorosityField::default();
    deposit_solid_fraction_global(&mesh, &global, &pts, &mut porosity, por_cfg);
    let eps_c = porosity.eps[c_mid];
    assert!(
        (eps_c - 0.60).abs() < 1e-12,
        "expected center cell porosity 0.60, got {eps_c}"
    );

    let mu = 1.85e-5;
    let rho_intr = 1.25;
    let p_gas = 101_325.0;
    let t_gas = p_gas / (rho_intr * R_GAS);
    let u_rel = [4.5, -2.8, 1.9];
    let dt = 2.5e-3;

    // Test both pure Darcy (beta_f = 0) and Darcy–Forchheimer (beta_f > 0).
    for (label, bf_list) in [
        ("darcy", [[0.0; 3], [0.0; 3], [0.0; 3]]),
        (
            "darcy_forchheimer",
            [
                [120.0, 480.0, 25.0],
                [310.0, 40.0, 620.0],
                [75.0, 540.0, 190.0],
            ],
        ),
    ] {
        let laws = vec![
            PermeabilityLaw::anisotropic_constant_rotated([1.0e-10, 1.0e-8, 8.0e-10], bf_list[0], rot0),
            PermeabilityLaw::anisotropic_constant_rotated([2.0e-10, 5.0e-9, 1.5e-8], bf_list[1], rot1),
            PermeabilityLaw::anisotropic_constant_rotated([6.0e-9, 1.2e-10, 1.8e-9], bf_list[2], rot2),
        ];
        let perm = PointPermeability::per_point(laws.clone());

        let n_total = mesh.n_cells_total();
        let mut state = CfdState {
            u: vec![ConsVar::ZERO; n_total],
            u0: vec![ConsVar::ZERO; n_total],
            rhs: vec![ConsVar::ZERO; n_total],
        };
        for c in 0..n_total {
            let u_intr = eos.prim_to_cons(&PrimVar::new(
                rho_intr, u_rel[0], u_rel[1], u_rel[2], p_gas, t_gas,
            ));
            state.u[c] = u_intr * porosity.eps[c];
        }
        let m_c = state.u[c_mid].rho;

        let drag_cfg = DragConfig {
            viscosity: mu,
            include_pressure_grad: false,
            include_drag_work: false,
            stage_weights: StageWeightScheme::ForwardEuler,
            phi_min: 1e-12,
            integration: DragIntegration::CellExactPointImplicit,
        };
        let mut forces = Vec::new();
        let totals = assemble_darcy_forchheimer_exchange_global_with_dt(
            &mesh,
            &global,
            &mut state,
            &porosity,
            &eos,
            &pts,
            &perm,
            por_cfg,
            drag_cfg,
            dt,
            &mut forces,
        );

        // Build independent analytical oracle for B_p, Gamma_c, A_c, and u_rel_new.
        let phi_p = 1.0 - eps_c;
        let mut b_tensors = [[0.0f64; 6]; 3];
        let mut gamma_c = [0.0f64; 6];
        for (p_idx, (pt, law)) in pts.iter().zip(laws.iter()).enumerate() {
            let v_bulk = pt.volume / phi_p;
            let beta_sym = law.beta_df_tensor_global(eps_c, rho_intr, mu, u_rel);
            for k in 0..6 {
                b_tensors[p_idx][k] = v_bulk * beta_sym[k];
                gamma_c[k] += b_tensors[p_idx][k] / vc;
            }
        }
        let dt_inv_m = dt / m_c;
        let a_c = [
            1.0 + dt_inv_m * gamma_c[0],
            1.0 + dt_inv_m * gamma_c[1],
            1.0 + dt_inv_m * gamma_c[2],
            dt_inv_m * gamma_c[3],
            dt_inv_m * gamma_c[4],
            dt_inv_m * gamma_c[5],
        ];
        let u_rel_new = solve_sym3_oracle(a_c, u_rel);

        // Verify that B_p and A_c genuinely do not commute (so wrong order
        // A_c^{-1}(B_p u_rel) differs substantially from B_p(A_c^{-1} u_rel)).
        let mut max_commutator_diff = 0.0_f64;
        for (p_idx, b_p) in b_tensors.iter().enumerate() {
            let f_exact = sym_matvec(*b_p, u_rel_new);
            let f_wrong = solve_sym3_oracle(a_c, sym_matvec(*b_p, u_rel));
            let diff = norm3([
                f_exact[0] - f_wrong[0],
                f_exact[1] - f_wrong[1],
                f_exact[2] - f_wrong[2],
            ]) / norm3(f_exact).max(1e-30);
            max_commutator_diff = max_commutator_diff.max(diff);

            // 1. Per-point drag force matches B_p (A_c^{-1} u_rel) to machine precision.
            let got = forces[p_idx].drag;
            let err = norm3([
                got[0] - f_exact[0],
                got[1] - f_exact[1],
                got[2] - f_exact[2],
            ]);
            assert!(
                err <= 1e-12 * norm3(f_exact).max(1.0),
                "{label} point {p_idx}: CellExactPointImplicit force mismatch {err:.3e} (got {got:?}, expected {f_exact:?})"
            );

            // 2. Strict positive per-point dissipation: f_p · u_rel^{n+1} == (u_rel^{n+1})^T B_p u_rel^{n+1} > 0.
            let diss = dot3(got, u_rel_new);
            let diss_exact = dot3(f_exact, u_rel_new);
            assert!(
                diss > 0.0,
                "{label} point {p_idx}: non-positive per-point dissipation {diss:.3e}"
            );
            assert!(
                (diss - diss_exact).abs() <= 1e-12 * diss_exact.abs().max(1.0),
                "{label} point {p_idx}: dissipation mismatch {diss:.6e} vs {diss_exact:.6e}"
            );
        }
        assert!(
            max_commutator_diff > 0.25,
            "{label}: test setup did not produce strong non-commutation (rel diff = {max_commutator_diff:.3e})"
        );

        // 3. Exact cell velocity update: u_g^{n+1} == A_c^{-1} u_rel.
        let u_c_new = [
            (state.u[c_mid].rho_u + dt * state.rhs[c_mid].rho_u) / m_c,
            (state.u[c_mid].rho_v + dt * state.rhs[c_mid].rho_v) / m_c,
            (state.u[c_mid].rho_w + dt * state.rhs[c_mid].rho_w) / m_c,
        ];
        let vel_err = norm3([
            u_c_new[0] - u_rel_new[0],
            u_c_new[1] - u_rel_new[1],
            u_c_new[2] - u_rel_new[2],
        ]);
        assert!(
            vel_err <= 1e-12 * norm3(u_rel_new).max(1.0),
            "{label}: cell velocity update mismatch {vel_err:.3e}"
        );

        // 4. Exact momentum conservation across the cell.
        let f_scale = norm3(totals.pd_drag_force).max(1.0);
        for d in 0..3 {
            assert!(
                (totals.cfd_drag_sink[d] + totals.pd_drag_force[d]).abs() <= 1e-13 * f_scale,
                "{label}: momentum conservation error on axis {d}"
            );
        }
    }
}
