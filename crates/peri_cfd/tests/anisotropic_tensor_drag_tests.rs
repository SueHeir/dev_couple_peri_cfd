//! Unit and integration tests for opt-in diagonal anisotropic tensor
//! Darcy–Forchheimer drag in [`peri_cfd::drag`].
//!
//! Covers:
//! 1. Diagonal tensor algebra, oblique 3-D drag deflection, and isotropic
//!    scalar-K parity across `AnisotropicConstant`, `AnisotropicKozenyCarman`,
//!    and `AnisotropicTabulated`.
//! 2. SoA batch evaluation and zero hot-loop heap reallocation in
//!    `DragScratchBuffers` for `PointImplicit` and `CellExactPointImplicit`.
//! 3. Full 3-D assembly isotropic scalar-K parity across `Explicit`,
//!    `PointImplicit`, and `CellExactPointImplicit` (`Trilinear` and
//!    `QuadraticBSpline`).
//! 4. Exact momentum conservation, discrete steady-state fixed-point
//!    preservation, and axis-decoupled stiff no-slip under strong permeability
//!    anisotropy (`K_x << K_y`), plus anisotropic preconditioning invariants.
//! 5. Analytical anisotropic Darcy and Darcy–Forchheimer steady slab
//!    pressure-drop verification along principal axes X, Y, and Z for both
//!    `PointImplicit` and `CellExactPointImplicit`.

mod common;

use std::f64::consts::PI;
use std::sync::Arc;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

fn norm3(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn max_cons_diff(a: ConsVar, b: ConsVar) -> f64 {
    (a.rho - b.rho)
        .abs()
        .max((a.rho_u - b.rho_u).abs())
        .max((a.rho_v - b.rho_v).abs())
        .max((a.rho_w - b.rho_w).abs())
        .max((a.rho_e - b.rho_e).abs())
}

fn clone_state(s: &CfdState) -> CfdState {
    CfdState {
        u: s.u.clone(),
        u0: s.u0.clone(),
        rhs: s.rhs.clone(),
    }
}

fn build_3d_test_state(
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

        let rho = 1.18 + 0.12 * sx + 0.05 * cy;
        let u = 8.5 + 3.2 * cy + 1.1 * sz;
        let v = -4.2 + 2.4 * sx;
        let w = 2.7 - 1.5 * cy + 0.9 * sz;
        let p = 101_325.0 + 3500.0 * sx + 1400.0 * cy + 900.0 * sz;
        let t = p / (rho * R_GAS);

        let eps = porosity.eps[c];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t));
        state.u[c] = u_intr * eps;
        state.rhs[c] = ConsVar {
            rho: 0.25 * sx,
            rho_u: -95.0 * cy + 35.0,
            rho_v: 42.0 * sx - 18.0,
            rho_w: -24.0 * sz + 11.0,
            rho_e: 1100.0 * cy,
        };
    }
    state
}

fn wrap_periodic_porosity(mesh: &UniformMesh, global: &GlobalUniformGrid, por: &mut PorosityField) {
    let [nx, ny, nz] = global.dims;
    let ng = mesh.n_ghost();
    for kr in 0..(nz + 2 * ng) {
        let gk = ((kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(ny + 2 * ng) {
            let gj = ((jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(nx + 2 * ng) {
                let gi = ((ir as isize - ng as isize).rem_euclid(nx as isize)) as usize;
                let dst = mesh.idx_raw(ir, jr, kr);
                if !mesh.is_local_cell(dst) {
                    let src = mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                    por.eps[dst] = por.eps[src];
                    por.phi[dst] = por.phi[src];
                }
            }
        }
    }
}

#[test]
fn anisotropic_tensor_algebra_and_isotropic_scalar_k_parity() {
    let _mpi = mpi_test_guard();
    let eps = 0.72;
    let rho = 1.25;
    let mu = 1.85e-5;
    let u_rel = [4.2, -2.7, 1.9];
    let speed = norm3(u_rel);

    // 1. Isotropic scalar-K parity for AnisotropicConstant vs Constant.
    let k_iso = 3.5e-8;
    let bf_iso = 180.0;
    let iso_const = PermeabilityLaw::Constant {
        permeability: k_iso,
        forchheimer: bf_iso,
    };
    let aniso_const_eq = PermeabilityLaw::anisotropic_constant([k_iso; 3], [bf_iso; 3]);
    assert!(!iso_const.is_anisotropic());
    assert!(aniso_const_eq.is_anisotropic());

    let (ik_iso, bf_s) = iso_const.inv_k_and_beta_f(eps);
    let (ik_aniso, bf_a) = aniso_const_eq.inv_k_and_beta_f_tensor(eps);
    for d in 0..3 {
        assert!((ik_aniso[d] - ik_iso).abs() <= 1e-15 * ik_iso);
        assert!((bf_a[d] - bf_s).abs() <= 1e-15 * bf_s);
    }

    let fd_iso = iso_const.drag_force_density(eps, rho, mu, u_rel);
    let fd_aniso = aniso_const_eq.drag_force_density(eps, rho, mu, u_rel);
    for d in 0..3 {
        assert!(
            (fd_aniso[d] - fd_iso[d]).abs() <= 1e-14 * fd_iso[d].abs().max(1.0),
            "AnisotropicConstant equal-axis drag mismatch on axis {d}: {} vs {}",
            fd_aniso[d],
            fd_iso[d]
        );
    }

    // Single-point point-implicit parity across dt regimes.
    for &dt in &[0.0, 1e-7, 1e-4, 1e-1, 10.0] {
        let pi_iso = point_implicit_darcy_forchheimer(&iso_const, eps, rho, mu, eps * rho, u_rel, dt);
        let pi_aniso =
            point_implicit_darcy_forchheimer(&aniso_const_eq, eps, rho, mu, eps * rho, u_rel, dt);
        for d in 0..3 {
            assert!(
                (pi_aniso.force_density[d] - pi_iso.force_density[d]).abs()
                    <= 1e-14 * pi_iso.force_density[d].abs().max(1.0),
                "PI force parity failed at dt={dt} axis {d}"
            );
            assert!(
                (pi_aniso.rel_vel[d] - pi_iso.rel_vel[d]).abs() <= 1e-14 * speed.max(1.0),
                "PI rel_vel parity failed at dt={dt} axis {d}"
            );
        }
        assert!((pi_aniso.beta - pi_iso.beta).abs() <= 1e-14 * pi_iso.beta.max(1.0));
    }

    // 2. Isotropic scalar-K parity for AnisotropicKozenyCarman vs KozenyCarman.
    let iso_kc = PermeabilityLaw::KozenyCarman {
        k_ref: 2.2e-8,
        eps_ref: 0.80,
        forchheimer_ref: 95.0,
    };
    let aniso_kc_eq = PermeabilityLaw::anisotropic_kozeny_carman([2.2e-8; 3], 0.80, [95.0; 3]);
    let fd_kc_iso = iso_kc.drag_force_density(eps, rho, mu, u_rel);
    let fd_kc_aniso = aniso_kc_eq.drag_force_density(eps, rho, mu, u_rel);
    for d in 0..3 {
        assert!((fd_kc_aniso[d] - fd_kc_iso[d]).abs() <= 1e-14 * fd_kc_iso[d].abs().max(1.0));
    }

    // 3. Isotropic scalar-K parity for AnisotropicTabulated vs Tabulated.
    let tab = Arc::new(TabulatedPermeability::new(
        vec![0.10, 0.25, 0.50, 0.80],
        vec![5.0e-8, 1.2e-8, 2.0e-9, 1.5e-10],
        vec![40.0, 120.0, 450.0, 1600.0],
    ));
    let iso_tab = PermeabilityLaw::Tabulated(tab.clone());
    let aniso_tab_eq = PermeabilityLaw::anisotropic_tabulated([tab.clone(), tab.clone(), tab]);
    let fd_tab_iso = iso_tab.drag_force_density(eps, rho, mu, u_rel);
    let fd_tab_aniso = aniso_tab_eq.drag_force_density(eps, rho, mu, u_rel);
    for d in 0..3 {
        assert!((fd_tab_aniso[d] - fd_tab_iso[d]).abs() <= 1e-14 * fd_tab_iso[d].abs().max(1.0));
    }

    // 4. Pure anisotropic Darcy: oblique 3-D drag deflection ratio.
    let k_vec = [1.0e-7, 2.5e-8, 1.0e-8];
    let aniso_darcy = PermeabilityLaw::anisotropic_constant(k_vec, [0.0; 3]);
    let fd = aniso_darcy.drag_force_density(eps, rho, mu, u_rel);
    for d in 0..3 {
        let expected = eps * eps * mu * (1.0 / k_vec[d]) * u_rel[d];
        assert!(
            (fd[d] - expected).abs() <= 1e-14 * expected.abs(),
            "anisotropic Darcy axis {d} mismatch"
        );
    }
    // Check oblique force ratio f_y / f_x = (K_x / K_y) * (u_y / u_x).
    let ratio_yx = fd[1] / fd[0];
    let expected_yx = (k_vec[0] / k_vec[1]) * (u_rel[1] / u_rel[0]);
    assert!((ratio_yx - expected_yx).abs() <= 1e-14 * expected_yx.abs());

    // 5. Nonlinear anisotropic Darcy–Forchheimer: principal-axis 1-D reduction
    //    and exact single-point implicit residual for arbitrary 3-D velocity.
    let bf_vec = [80.0, 240.0, 640.0];
    let aniso_df = PermeabilityLaw::anisotropic_constant(k_vec, bf_vec);
    for axis in 0..3 {
        let mut u_axis = [0.0; 3];
        u_axis[axis] = 3.5;
        let fd_axis = aniso_df.drag_force_density(eps, rho, mu, u_axis);
        let expected = (eps * eps * mu / k_vec[axis] + eps * eps * eps * rho * bf_vec[axis] * 3.5)
            * 3.5;
        assert!(
            (fd_axis[axis] - expected).abs() <= 1e-13 * expected,
            "1-D principal-axis reduction failed on axis {axis}"
        );
        for (other, &fd_other) in fd_axis.iter().enumerate() {
            if other != axis {
                assert_eq!(fd_other, 0.0);
            }
        }
        let u_sup_axis = eps * 3.5;
        let dp_dx = aniso_df.analytic_dp_dx_axis(axis, eps, rho, mu, u_sup_axis);
        let grad_p = aniso_df.analytic_grad_p(eps, rho, mu, [
            if axis == 0 { u_sup_axis } else { 0.0 },
            if axis == 1 { u_sup_axis } else { 0.0 },
            if axis == 2 { u_sup_axis } else { 0.0 },
        ]);
        assert!((grad_p[axis] - dp_dx).abs() <= 1e-13 * dp_dx);
    }

    let m_pred = eps * rho;
    for &dt in &[1e-6, 1e-3, 1e-1, 10.0] {
        let sol = point_implicit_darcy_forchheimer(&aniso_df, eps, rho, mu, m_pred, u_rel, dt);
        let fd_eval = aniso_df.drag_force_density(eps, rho, mu, sol.rel_vel);
        // Check backward-Euler fixed point: m * (w* - w_pred) + dt * f_d(w*) == 0.
        for d in 0..3 {
            assert!(
                (sol.force_density[d] - fd_eval[d]).abs() <= 1e-12 * fd_eval[d].abs().max(1.0),
                "anisotropic PI force mismatch at dt={dt} axis {d}"
            );
            let res = m_pred * (sol.rel_vel[d] - u_rel[d]) + dt * sol.force_density[d];
            let scale = (m_pred * u_rel[d].abs()).max(dt * sol.force_density[d].abs()).max(1.0);
            assert!(
                res.abs() <= 1e-12 * scale,
                "anisotropic PI residual {res:.3e} too large at dt={dt} axis {d}"
            );
        }
        // Check non-negative dissipation r* · f_d(r*) >= 0.
        let diss = sol.rel_vel[0] * sol.force_density[0]
            + sol.rel_vel[1] * sol.force_density[1]
            + sol.rel_vel[2] * sol.force_density[2];
        assert!(diss >= 0.0, "drag dissipation must be non-negative: {diss}");
    }
}

#[test]
fn anisotropic_soa_batch_and_zero_hot_loop_allocation() {
    let _mpi = mpi_test_guard();
    assert!(
        std::mem::size_of::<PermeabilityLaw>() <= 32,
        "PermeabilityLaw must remain compact (<= 32 bytes), got {} bytes",
        std::mem::size_of::<PermeabilityLaw>()
    );
    let law = PermeabilityLaw::anisotropic_kozeny_carman(
        [1.0e-7, 2.5e-8, 5.0e-9],
        0.75,
        [60.0, 180.0, 420.0],
    );
    let eps = vec![0.45, 0.55, 0.65, 0.75, 0.85, 0.92];
    let n = eps.len();
    let mut ikx = vec![0.0; n];
    let mut iky = vec![0.0; n];
    let mut ikz = vec![0.0; n];
    let mut bfx = vec![0.0; n];
    let mut bfy = vec![0.0; n];
    let mut bfz = vec![0.0; n];
    law.eval_inv_k_and_beta_f_tensor_soa(
        &eps, &mut ikx, &mut iky, &mut ikz, &mut bfx, &mut bfy, &mut bfz,
    );
    for i in 0..n {
        let (ik, bf) = law.inv_k_and_beta_f_tensor(eps[i]);
        assert!((ikx[i] - ik[0]).abs() <= 1e-15 * ik[0]);
        assert!((iky[i] - ik[1]).abs() <= 1e-15 * ik[1]);
        assert!((ikz[i] - ik[2]).abs() <= 1e-15 * ik[2]);
        assert!((bfx[i] - bf[0]).abs() <= 1e-15 * bf[0]);
        assert!((bfy[i] - bf[1]).abs() <= 1e-15 * bf[1]);
        assert!((bfz[i] - bf[2]).abs() <= 1e-15 * bf[2]);
    }

    // Verify zero hot-loop buffer growth for PointImplicit and CellExactPointImplicit.
    let cfg_mesh = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.6, 0.4],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };

    let mut pts = Vec::new();
    let mut id = 1u64;
    for k in 0..4 {
        for j in 0..6 {
            for i in 0..8 {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.37) * 0.1,
                        (j as f64 + 0.61) * 0.1,
                        (k as f64 + 0.43) * 0.1,
                    ],
                    vel: [0.3, -0.2, 0.1],
                    volume: 0.25 * 0.1 * 0.1 * 0.1,
                });
                id += 1;
            }
        }
    }
    let mut por = PorosityField::default();
    deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
    wrap_periodic_porosity(&mesh, &global, &mut por);

    let perm = PointPermeability::uniform(law);
    let base_state = build_3d_test_state(&mesh, &global, &por, &eos);

    for &integration in &[
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let drag_cfg = DragConfig {
            viscosity: 1.85e-5,
            integration,
            ..DragConfig::default()
        };
        let mut scratch = DragScratchBuffers::default();
        let mut out_forces = Vec::new();

        // Warmup call sizes all SoA columns.
        let mut state = clone_state(&base_state);
        let _ = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
            &mesh,
            &global,
            &mut state,
            &por,
            &eos,
            &pts,
            &perm,
            por_cfg,
            drag_cfg,
            2.0e-4,
            0.0,
            &mut scratch,
            &mut out_forces,
        );
        let caps_before = scratch.coupled_scratch_capacities();
        let gamma_caps_before = (
            scratch.gamma_cell.capacity(),
            scratch.gamma_cell_y.capacity(),
            scratch.gamma_cell_z.capacity(),
        );
        let forces_cap_before = out_forces.capacity();

        // Repeated hot-loop calls must not reallocate any buffer.
        for _ in 0..5 {
            let mut s = clone_state(&base_state);
            let _ = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                &mesh,
                &global,
                &mut s,
                &por,
                &eos,
                &pts,
                &perm,
                por_cfg,
                drag_cfg,
                2.0e-4,
                0.0,
                &mut scratch,
                &mut out_forces,
            );
        }
        assert_eq!(scratch.coupled_scratch_capacities(), caps_before);
        assert_eq!(
            (
                scratch.gamma_cell.capacity(),
                scratch.gamma_cell_y.capacity(),
                scratch.gamma_cell_z.capacity(),
            ),
            gamma_caps_before
        );
        assert_eq!(out_forces.capacity(), forces_cap_before);
    }
}

#[test]
fn anisotropic_isotropic_scalar_k_assembly_parity() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.6, 0.4],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();

    let mut pts = Vec::new();
    let mut id = 1u64;
    for k in 0..4 {
        for j in 0..6 {
            for i in 0..8 {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.29) * 0.1,
                        (j as f64 + 0.63) * 0.1,
                        (k as f64 + 0.41) * 0.1,
                    ],
                    vel: [0.5, -0.3, 0.2],
                    volume: (0.20 + 0.05 * ((i + j) % 3) as f64) * 0.1 * 0.1 * 0.1,
                });
                id += 1;
            }
        }
    }

    let pairs: &[(&str, PermeabilityLaw, PermeabilityLaw)] = &[
        (
            "Constant",
            PermeabilityLaw::Constant {
                permeability: 2.5e-8,
                forchheimer: 140.0,
            },
            PermeabilityLaw::anisotropic_constant([2.5e-8; 3], [140.0; 3]),
        ),
        (
            "KozenyCarman",
            PermeabilityLaw::KozenyCarman {
                k_ref: 4.0e-8,
                eps_ref: 0.78,
                forchheimer_ref: 90.0,
            },
            PermeabilityLaw::anisotropic_kozeny_carman([4.0e-8; 3], 0.78, [90.0; 3]),
        ),
    ];

    for &(label, ref iso_law, ref aniso_law) in pairs {
        for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
            let por_cfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::ALL,
                eps_min: 1e-6,
            };
            let mut por = PorosityField::default();
            deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
            wrap_periodic_porosity(&mesh, &global, &mut por);
            let base_state = build_3d_test_state(&mesh, &global, &por, &eos);

            for &integration in &[
                DragIntegration::Explicit,
                DragIntegration::PointImplicit,
                DragIntegration::CellExactPointImplicit,
            ] {
                let drag_cfg = DragConfig {
                    viscosity: 1.85e-5,
                    integration,
                    ..DragConfig::default()
                };
                let mut state_iso = clone_state(&base_state);
                let mut state_aniso = clone_state(&base_state);
                let mut forces_iso = Vec::new();
                let mut forces_aniso = Vec::new();

                let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
                    &mesh,
                    &global,
                    &mut state_iso,
                    &por,
                    &eos,
                    &pts,
                    &PointPermeability::uniform(iso_law.clone()),
                    por_cfg,
                    drag_cfg,
                    5.0e-4,
                    &mut forces_iso,
                );
                let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
                    &mesh,
                    &global,
                    &mut state_aniso,
                    &por,
                    &eos,
                    &pts,
                    &PointPermeability::uniform(aniso_law.clone()),
                    por_cfg,
                    drag_cfg,
                    5.0e-4,
                    &mut forces_aniso,
                );

                let mut max_rhs_err = 0.0f64;
                let mut rhs_scale = 1.0f64;
                for c in 0..mesh.n_cells_total() {
                    if !mesh.is_local_cell(c) {
                        continue;
                    }
                    max_rhs_err = max_rhs_err.max(max_cons_diff(state_iso.rhs[c], state_aniso.rhs[c]));
                    rhs_scale = rhs_scale.max(
                        state_iso.rhs[c]
                            .rho_u
                            .abs()
                            .max(state_iso.rhs[c].rho_v.abs())
                            .max(state_iso.rhs[c].rho_w.abs()),
                    );
                }
                assert!(
                    max_rhs_err <= 1e-12 * rhs_scale,
                    "{label}/{kernel:?}/{integration:?} RHS scalar-K parity failed: max_err={max_rhs_err:.3e}, scale={rhs_scale:.3e}"
                );

                let mut max_f_err = 0.0f64;
                let mut f_scale = 1.0f64;
                for (fi, fa) in forces_iso.iter().zip(forces_aniso.iter()) {
                    for d in 0..3 {
                        max_f_err = max_f_err.max((fi.drag[d] - fa.drag[d]).abs());
                        f_scale = f_scale.max(fi.drag[d].abs());
                    }
                }
                assert!(
                    max_f_err <= 1e-12 * f_scale,
                    "{label}/{kernel:?}/{integration:?} point force scalar-K parity failed: max_err={max_f_err:.3e}"
                );
            }
        }
    }
}

#[test]
fn anisotropic_point_implicit_and_cell_exact_conservation_and_axis_decoupling() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.6, 0.4],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };

    let mut pts = Vec::new();
    let mut id = 1u64;
    for k in 0..4 {
        for j in 0..6 {
            for i in 0..8 {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * 0.1,
                        (j as f64 + 0.5) * 0.1,
                        (k as f64 + 0.5) * 0.1,
                    ],
                    vel: [0.0; 3],
                    volume: 0.30 * 0.1 * 0.1 * 0.1,
                });
                id += 1;
            }
        }
    }
    let mut por = PorosityField::default();
    deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
    wrap_periodic_porosity(&mesh, &global, &mut por);

    // 1. Exact momentum conservation under strong 3-axis anisotropy.
    let stiff_aniso = PermeabilityLaw::anisotropic_constant(
        [1.0e-16, 1.0e-6, 1.0e-10],
        [500.0, 20.0, 150.0],
    );
    let base_state = build_3d_test_state(&mesh, &global, &por, &eos);
    for &integration in &[
        DragIntegration::Explicit,
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let mut state = clone_state(&base_state);
        let mut forces = Vec::new();
        let totals = assemble_darcy_forchheimer_exchange_global_with_dt(
            &mesh,
            &global,
            &mut state,
            &por,
            &eos,
            &pts,
            &PointPermeability::uniform(stiff_aniso.clone()),
            por_cfg,
            DragConfig {
                viscosity: 1.85e-5,
                integration,
                ..DragConfig::default()
            },
            1.0e-3,
            &mut forces,
        );
        let pair_err = norm3([
            totals.cfd_drag_sink[0] + totals.pd_drag_force[0],
            totals.cfd_drag_sink[1] + totals.pd_drag_force[1],
            totals.cfd_drag_sink[2] + totals.pd_drag_force[2],
        ]);
        let pair_scale = norm3(totals.pd_drag_force).max(1.0);
        assert!(
            pair_err <= 1e-13 * pair_scale,
            "{integration:?} momentum pair imbalance: {pair_err:.3e} / {pair_scale:.3e}"
        );
    }

    // 2. Axis-decoupled stiff no-slip: K_x = 1e-16 (impermeable along x),
    //    K_y = 1e-4 (highly permeable along y), K_z = 1e-9 (intermediate).
    let decouple_law =
        PermeabilityLaw::anisotropic_constant([1.0e-16, 1.0e-4, 1.0e-9], [0.0; 3]);
    let u_init = [5.0, 5.0, 5.0];
    let dt = 1.0e-3;
    for &integration in &[
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let n_total = mesh.n_cells_total();
        let mut state = CfdState {
            u: vec![ConsVar::ZERO; n_total],
            u0: vec![ConsVar::ZERO; n_total],
            rhs: vec![ConsVar::ZERO; n_total],
        };
        for c in 0..n_total {
            let eps = por.eps[c];
            let p = 101_325.0;
            let rho = 1.2;
            let t = p / (rho * R_GAS);
            state.u[c] =
                eos.prim_to_cons(&PrimVar::new(rho, u_init[0], u_init[1], u_init[2], p, t)) * eps;
        }
        let mut forces = Vec::new();
        let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
            &mesh,
            &global,
            &mut state,
            &por,
            &eos,
            &pts,
            &PointPermeability::uniform(decouple_law.clone()),
            por_cfg,
            DragConfig {
                viscosity: 1.85e-5,
                integration,
                ..DragConfig::default()
            },
            dt,
            &mut forces,
        );
        // Check post-step velocity on interior cell.
        let c = mesh.idx_raw(4 + mesh.n_ghost(), 3 + mesh.n_ghost(), 2 + mesh.n_ghost());
        let m = state.u[c].rho;
        let ux_new = (state.u[c].rho_u + dt * state.rhs[c].rho_u) / m;
        let uy_new = (state.u[c].rho_v + dt * state.rhs[c].rho_v) / m;
        let uz_new = (state.u[c].rho_w + dt * state.rhs[c].rho_w) / m;
        // X-axis must be driven to no-slip (u_x -> 0).
        assert!(
            ux_new.abs() < 1e-6 * u_init[0],
            "{integration:?}: impermeable x-axis not damped to no-slip: ux_new={ux_new:.3e}"
        );
        // Y-axis must remain nearly undamped (> 99% of u_init[1]).
        assert!(
            uy_new > 0.99 * u_init[1] && uy_new <= u_init[1],
            "{integration:?}: permeable y-axis was over-damped: uy_new={uy_new:.6}"
        );
        // Z-axis is intermediate (between ux_new and uy_new).
        assert!(
            uz_new > ux_new && uz_new < uy_new,
            "{integration:?}: intermediate z-axis ordering violated: ux={ux_new:.3e}, uz={uz_new:.3e}, uy={uy_new:.3e}"
        );
    }

    // 3. Exact discrete steady-state fixed point (du = 0) for coupled PointImplicit
    //    under overlapping QuadraticBSpline stencils with large dt.
    let df_aniso = PermeabilityLaw::anisotropic_constant(
        [4.0e-8, 1.0e-8, 2.5e-9],
        [100.0, 250.0, 600.0],
    );
    let mut state_exp = build_3d_test_state(&mesh, &global, &por, &eos);
    state_exp.rhs[..mesh.n_cells_total()].fill(ConsVar::ZERO);
    let mut forces_exp = Vec::new();
    let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
        &mesh,
        &global,
        &mut state_exp,
        &por,
        &eos,
        &pts,
        &PointPermeability::uniform(df_aniso.clone()),
        por_cfg,
        DragConfig {
            viscosity: 1.85e-5,
            integration: DragIntegration::Explicit,
            ..DragConfig::default()
        },
        0.0,
        &mut forces_exp,
    );
    // Construct an inviscid RHS that exactly balances the explicit drag sink.
    let mut state_ss = clone_state(&state_exp);
    for c in 0..mesh.n_cells_total() {
        state_ss.rhs[c] = ConsVar {
            rho: 0.0,
            rho_u: -state_exp.rhs[c].rho_u,
            rho_v: -state_exp.rhs[c].rho_v,
            rho_w: -state_exp.rhs[c].rho_w,
            rho_e: -state_exp.rhs[c].rho_e,
        };
    }
    let mut forces_pi = Vec::new();
    let _ = assemble_darcy_forchheimer_exchange_global_with_dt(
        &mesh,
        &global,
        &mut state_ss,
        &por,
        &eos,
        &pts,
        &PointPermeability::uniform(df_aniso),
        por_cfg,
        DragConfig {
            viscosity: 1.85e-5,
            integration: DragIntegration::PointImplicit,
            ..DragConfig::default()
        },
        1.0, // huge dt_pseudo >> tau_drag
        &mut forces_pi,
    );
    let mut max_ss_res = 0.0f64;
    let mut max_ss_scale = 1.0f64;
    for (c, &rhs_cell) in state_ss.rhs.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            max_ss_res = max_ss_res.max(max_cons_diff(rhs_cell, ConsVar::ZERO));
            max_ss_scale = max_ss_scale.max(max_cons_diff(state_exp.rhs[c], ConsVar::ZERO));
        }
    }
    // Scale-normalized machine-precision check: `state_exp.rhs` has magnitude
    // ~2.1e4 N/m³ (1 ULP = 3.64e-12), so 2–3 ULPs of pure IEEE-754 rounding
    // between Explicit and coupled PointImplicit (cbrt / FMA / division order)
    // is ~1.1e-11 absolute (~5.2e-16 relative).
    assert!(
        max_ss_res <= 1e-13 * max_ss_scale,
        "coupled PointImplicit failed to preserve anisotropic steady-state fixed point: max_res={max_ss_res:.3e}, scale={max_ss_scale:.3e}, rel={:.3e}",
        max_ss_res / max_ss_scale
    );

    // 4. Anisotropic drag preconditioner preserves rho residual and w_T^T rhs identically.
    let u_bulk = ConsVar {
        rho: 0.9,
        rho_u: 3.6,
        rho_v: -1.8,
        rho_w: 0.9,
        rho_e: 2.2e5,
    };
    let rhs_in = ConsVar {
        rho: 0.12,
        rho_u: -45.0,
        rho_v: 18.0,
        rho_w: -9.0,
        rho_e: 1500.0,
    };
    let rhs_out =
        apply_point_implicit_drag_precond_anisotropic(rhs_in, &u_bulk, [100.0, 2.0, 0.25]);
    assert_eq!(rhs_out.rho, rhs_in.rho);
    let ux = u_bulk.rho_u / u_bulk.rho;
    let uy = u_bulk.rho_v / u_bulk.rho;
    let uz = u_bulk.rho_w / u_bulk.rho;
    let ke = 0.5 * (ux * ux + uy * uy + uz * uz);
    let wt_in = ke * rhs_in.rho - (ux * rhs_in.rho_u + uy * rhs_in.rho_v + uz * rhs_in.rho_w)
        + rhs_in.rho_e;
    let wt_out = ke * rhs_out.rho - (ux * rhs_out.rho_u + uy * rhs_out.rho_v + uz * rhs_out.rho_w)
        + rhs_out.rho_e;
    assert!(
        (wt_out - wt_in).abs() <= 1e-12 * wt_in.abs().max(1.0),
        "anisotropic drag preconditioner perturbed temperature residual: {wt_in} -> {wt_out}"
    );
    // Parity with isotropic preconditioner when alpha_x == alpha_y == alpha_z.
    let rhs_iso = apply_point_implicit_drag_precond(rhs_in, &u_bulk, 7.5);
    let rhs_aniso_eq = apply_point_implicit_drag_precond_anisotropic(rhs_in, &u_bulk, [7.5; 3]);
    assert!(max_cons_diff(rhs_iso, rhs_aniso_eq) <= 1e-15 * rhs_in.rho_e.abs());
}

/// Run a steady 1-D porous-slab flow along principal axis `axis ∈ {0, 1, 2}`
/// using a diagonal anisotropic [`PermeabilityLaw`] and return `(dp_sim, dp_analytic)`.
fn run_anisotropic_slab_along_axis(
    axis: usize,
    law: &PermeabilityLaw,
    integration: DragIntegration,
) -> (f64, f64) {
    let n_main = 64usize;
    let l_main = 0.8;
    let l_trans = 0.1;
    let dh = l_main / n_main as f64;
    let slab_0 = 20usize;
    let slab_1 = 44usize;
    let slab_len = (slab_1 - slab_0) as f64 * dh;
    let phi = 0.20;
    let eps = 1.0 - phi;
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let rho_in = p_out / (R_GAS * t0);
    let u_sup = 1.5;

    let (nx, ny, nz, bounds_hi) = match axis {
        0 => (n_main, 1, 1, [l_main, l_trans, l_trans]),
        1 => (1, n_main, 1, [l_trans, l_main, l_trans]),
        2 => (1, 1, n_main, [l_trans, l_trans, l_main]),
        _ => unreachable!(),
    };

    let mut pts = Vec::new();
    for i in slab_0..slab_1 {
        let coord = (i as f64 + 0.5) * dh;
        let pos = match axis {
            0 => [coord, 0.5 * l_trans, 0.5 * l_trans],
            1 => [0.5 * l_trans, coord, 0.5 * l_trans],
            _ => [0.5 * l_trans, 0.5 * l_trans, coord],
        };
        pts.push(PeriPoint {
            id: (i - slab_0 + 1) as u64,
            pos,
            vel: [0.0; 3],
            volume: phi * dh * l_trans * l_trans,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, 1e-5);
    peri.add_update_system(
        apply_interphase_forces_system,
        ParticleSimScheduleSet::Force,
    );

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi,
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, SlipWall);
    bcs.set(BoundarySide::XHi, SlipWall);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);
    let (in_side, out_side, u_in_vec) = match axis {
        0 => (BoundarySide::XLo, BoundarySide::XHi, [u_sup, 0.0, 0.0]),
        1 => (BoundarySide::YLo, BoundarySide::YHi, [0.0, u_sup, 0.0]),
        _ => (BoundarySide::ZLo, BoundarySide::ZHi, [0.0, 0.0, u_sup]),
    };
    bcs.set(
        in_side,
        SubsonicInflow {
            rho: rho_in,
            u: u_in_vec[0],
            v: u_in_vec[1],
            w: u_in_vec[2],
            t: t0,
        },
    );
    bcs.set(out_side, PressureOutlet { p: p_out });

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let coord = x[axis];
        let in_slab = coord >= slab_0 as f64 * dh && coord <= slab_1 as f64 * dh;
        let e = if in_slab { eps } else { 1.0 };
        let vel = [u_in_vec[0] / e, u_in_vec[1] / e, u_in_vec[2] / e];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, vel[0], vel[1], vel[2], p_out, t0));
        u_intr * e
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
            IntrinsicLimiter::MonotonizedCentral,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration,
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    for _ in 0..4000 {
        parent.run();
    }

    let (p_up, p_dn, mdot_slab) = inspect_subapp_resource::<UniformMesh, (f64, f64, f64)>(
        &parent,
        "cfd",
        |mesh| {
            inspect_subapp_resource::<FieldRegistry, (f64, f64, f64)>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let cell_at = |idx: usize| match axis {
                    0 => mesh.idx_raw(idx + ng, ng, ng),
                    1 => mesh.idx_raw(ng, idx + ng, ng),
                    _ => mesh.idx_raw(ng, ng, idx + ng),
                };
                let c_up = cell_at(slab_0 - 4);
                let c_dn = cell_at(slab_1 + 4);
                let c_mid = cell_at((slab_0 + slab_1) / 2);
                let p_up = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                let p_dn = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                let mdot = match axis {
                    0 => state.u[c_mid].rho_u,
                    1 => state.u[c_mid].rho_v,
                    _ => state.u[c_mid].rho_w,
                };
                (p_up, p_dn, mdot)
            })
        },
    );

    let dp_sim = p_up - p_dn;
    let dp_analytic =
        compressible_darcy_forchheimer_dp_axis(law, axis, eps, slab_len, mdot_slab, mu, t0, p_dn);
    (dp_sim, dp_analytic)
}

#[test]
fn analytical_anisotropic_darcy_pressure_drop_all_axes() {
    let _mpi = mpi_test_guard();
    // Pure anisotropic Darcy with K_x : K_y : K_z = 4 : 2 : 1 -> Δp_x : Δp_y : Δp_z = 1 : 2 : 4.
    let darcy_law =
        PermeabilityLaw::anisotropic_constant([2.0e-8, 1.0e-8, 5.0e-9], [0.0, 0.0, 0.0]);

    for &integration in &[
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let mut dps = [0.0f64; 3];
        for (axis, dp_slot) in dps.iter_mut().enumerate() {
            let (dp_sim, dp_analytic) =
                run_anisotropic_slab_along_axis(axis, &darcy_law, integration);
            let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic;
            assert!(
                rel_err < 0.02,
                "anisotropic Darcy {integration:?} axis {axis} dp mismatch: sim={dp_sim:.4}, analytic={dp_analytic:.4}, rel_err={rel_err:.4}"
            );
            *dp_slot = dp_sim;
        }
        let ratio_yx = dps[1] / dps[0];
        let ratio_zx = dps[2] / dps[0];
        assert!(
            (ratio_yx - 2.0).abs() < 0.05,
            "anisotropic Darcy {integration:?} expected Δp_y/Δp_x ~ 2.0, got {ratio_yx:.4}"
        );
        assert!(
            (ratio_zx - 4.0).abs() < 0.10,
            "anisotropic Darcy {integration:?} expected Δp_z/Δp_x ~ 4.0, got {ratio_zx:.4}"
        );
    }

    // Nonlinear anisotropic Darcy–Forchheimer along X and Y.
    let df_law =
        PermeabilityLaw::anisotropic_constant([1.0e-7, 5.0e-8, 2.5e-8], [120.0, 300.0, 600.0]);
    for &integration in &[
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        for axis in 0..2 {
            let (dp_sim, dp_analytic) = run_anisotropic_slab_along_axis(axis, &df_law, integration);
            let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic;
            assert!(
                rel_err < 0.02,
                "anisotropic Darcy–Forchheimer {integration:?} axis {axis} dp mismatch: sim={dp_sim:.4}, analytic={dp_analytic:.4}, rel_err={rel_err:.4}"
            );
        }
    }
}
