//! Serial unit and integration tests for [`peri_cfd::viscous_porous`].
//!
//! Covers:
//! - Face porosity factor identities (`FaceEps`, `InterfaceAware`, `Intrinsic`).
//! - Free-stream preservation for smooth and discontinuous `ε(x)` (single-step
//!   operator and multi-step RK3 `App` integration).
//! - Uniform-porosity limit matching [`cfd_solver::assemble_viscous_pr`] on
//!   both uniform and stretched 3-D meshes.
//! - Exact discrete conservation (telescoping) on periodic domains with
//!   spatially varying porosity.
//! - Viscous + conductive CFL bound matching [`cfd_solver::diffusive_lambda`]
//!   at `ε = 1`, `Pr` crossover (`4/3` vs `γ/Pr`), interface-aware `eps_ratio`
//!   tightening, optional drag/LTNE damping reduction, and `fixed_dt` respect.

mod common;

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    assemble_viscous_pr, diffusive_lambda, inviscid_lambda, CfdStatePlugin, IdealGasPlugin,
    IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn cons_max_abs(a: ConsVar) -> f64 {
    a.rho
        .abs()
        .max(a.rho_u.abs())
        .max(a.rho_v.abs())
        .max(a.rho_w.abs())
        .max(a.rho_e.abs())
}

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
        .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
        .fold(0.0_f64, f64::max)
}

fn new_cfd_state(n: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::ZERO; n],
        rhs: vec![ConsVar::ZERO; n],
        u0: vec![ConsVar::ZERO; n],
    }
}

fn fill_periodic_ghosts(mesh: &UniformMesh, state: &mut CfdState, por: &mut PorosityField) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let tot = mesh.total_dims();
    let wrap = |r: usize, n: usize| -> usize {
        let s = r as isize - ng as isize;
        s.rem_euclid(n as isize) as usize + ng
    };
    let u_copy = state.u.clone();
    let eps_copy = por.eps.clone();
    for kr in 0..tot[2] {
        let ks = wrap(kr, nk);
        for jr in 0..tot[1] {
            let js = wrap(jr, nj);
            for ir in 0..tot[0] {
                let is = wrap(ir, ni);
                let dst = mesh.idx_raw(ir, jr, kr);
                let src = mesh.idx_raw(is, js, ks);
                state.u[dst] = u_copy[src];
                por.eps[dst] = eps_copy[src];
            }
        }
    }
}

#[test]
fn face_viscous_factor_identities() {
    let _mpi = mpi_test_guard();
    for &scaling in &[
        ViscousPorosityScaling::FaceEps,
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::Intrinsic,
    ] {
        // Symmetry in (eps_lo, eps_hi).
        let f_ab = face_viscous_factor(0.3, 0.9, scaling);
        let f_ba = face_viscous_factor(0.9, 0.3, scaling);
        assert!((f_ab - f_ba).abs() < 1e-15, "{scaling:?} must be symmetric");

        // Pure fluid limit f(1, 1) == 1.
        assert!(
            (face_viscous_factor(1.0, 1.0, scaling) - 1.0).abs() < 1e-15,
            "{scaling:?} pure fluid limit must be 1.0"
        );
    }

    // Uniform porous interior f(e, e) == e for FaceEps and InterfaceAware.
    for &eps in &[0.15, 0.5, 0.82] {
        assert!((face_viscous_factor(eps, eps, ViscousPorosityScaling::FaceEps) - eps).abs() < 1e-15);
        assert!(
            (face_viscous_factor(eps, eps, ViscousPorosityScaling::InterfaceAware) - eps).abs()
                < 1e-15
        );
        assert!(
            (face_viscous_factor(eps, eps, ViscousPorosityScaling::Intrinsic) - 1.0).abs() < 1e-15
        );
    }

    // Sharp fluid-solid jump: 2 * 1.0 - 0.2 = 1.8 (approaches 2.0 as eps_solid -> 0).
    let f_jump = face_viscous_factor(1.0, 0.2, ViscousPorosityScaling::InterfaceAware);
    assert!((f_jump - 1.8).abs() < 1e-15);
    let f_avg = face_viscous_factor(1.0, 0.2, ViscousPorosityScaling::FaceEps);
    assert!((f_avg - 0.6).abs() < 1e-15);
}

#[test]
fn freestream_preservation_varied_porosity_operator() {
    let _mpi = mpi_test_guard();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 10,
        ny: 8,
        nz: 6,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.8, 0.6],
        ..Default::default()
    });
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let p_inf = 101_325.0;
    let t_inf = 340.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, 45.0, -18.0, 9.0, p_inf, t_inf));

    // Smooth + sharp-discontinuity porosity field.
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |x: Vec3| {
        if x[0] > 0.35 && x[0] < 0.70 && x[1] < 0.45 {
            0.25 + 0.15 * (TAU * x[2] / 0.6).sin()
        } else {
            0.85 + 0.10 * (TAU * x[0]).cos()
        }
    });

    let n = mesh.n_cells_total();
    for &scaling in &[
        ViscousPorosityScaling::FaceEps,
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::Intrinsic,
    ] {
        let mut state = new_cfd_state(n);
        for c in 0..n {
            state.u[c] = u_intr * por.eps[c];
        }
        assemble_volume_averaged_viscous(&mesh, &mut state, &por, &gas, &visc, Prandtl::AIR, scaling);

        let mut max_rhs = 0.0_f64;
        for (c, &rhs_c) in state.rhs.iter().enumerate() {
            if mesh.is_local_cell(c) {
                max_rhs = max_rhs.max(cons_max_abs(rhs_c));
            }
        }
        // Normalize by typical viscous scale mu * |u| / dx^2 (~1e-2) or absolute 1e-9.
        assert!(
            max_rhs < 1e-9,
            "freestream viscous RHS not zero for {scaling:?}: max_rhs={max_rhs:.3e}"
        );
    }
}

#[test]
fn freestream_preservation_multistep_plugin() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);

    // Case 1: quiescent gas with sharp + smooth 2D porosity jump (u = 0).
    // Case 2: uniform oblique flow with uniform porosity eps = 0.72.
    for &(label, vel, uniform_eps) in &[
        ("quiescent_sharp_jump", [0.0, 0.0, 0.0], false),
        ("oblique_uniform_eps", [60.0, -25.0, 0.0], true),
    ] {
        let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, vel[0], vel[1], vel[2], p_inf, t_inf));
        let eps_fn = move |x: Vec3| -> f64 {
            if uniform_eps {
                0.72
            } else if x[0] > 0.3 && x[0] < 0.7 && x[1] > 0.25 && x[1] < 0.75 {
                0.35
            } else {
                0.90 + 0.05 * (TAU * x[0]).sin()
            }
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: UniformMeshConfig {
                nx: 12,
                ny: 12,
                nz: 1,
                ng: 2,
                bounds_lo: [0.0, 0.0, 0.0],
                bounds_hi: [1.0, 1.0, 0.1],
                ..Default::default()
            },
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::interface_aware());

        app.prepare();
        for _ in 0..15 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let mut max_err = 0.0_f64;
        for c in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(c) {
                let expected = u_intr * por.eps[c];
                max_err = max_err.max(cons_max_rel_diff(state.u[c], expected));
            }
        }
        assert!(
            max_err < 1e-12,
            "{label}: multistep free-stream drift max_rel_err={max_err:.3e}"
        );
    }
}

#[test]
fn uniform_porosity_limit_matches_cfd_solver_3d_and_stretched() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.55);

    // Non-uniform x_edges for stretched-grid coverage.
    let x_edges = vec![0.0, 0.05, 0.12, 0.22, 0.36, 0.55, 0.76, 1.0];
    let configs = [
        (
            "uniform_3d",
            UniformMeshConfig {
                nx: 7,
                ny: 6,
                nz: 5,
                ng: 2,
                bounds_lo: [0.0, 0.0, 0.0],
                bounds_hi: [1.0, 0.9, 0.75],
                ..Default::default()
            },
        ),
        (
            "stretched_x_3d",
            UniformMeshConfig {
                nx: x_edges.len() - 1,
                ny: 6,
                nz: 5,
                ng: 2,
                bounds_lo: [0.0, 0.0, 0.0],
                bounds_hi: [1.0, 0.9, 0.75],
                x_edges: Some(x_edges),
                ..Default::default()
            },
        ),
    ];

    for (mesh_label, cfg) in configs {
        let mesh = UniformMesh::from_config(&cfg);
        let n = mesh.n_cells_total();

        // Populate general 3-D smoothly varying intrinsic state across all cells.
        let mut ref_state = new_cfd_state(n);
        for (c, u_c) in ref_state.u.iter_mut().enumerate() {
            let x = mesh.cell_centroid(c);
            let p = 100_000.0 + 4_000.0 * (TAU * x[0]).sin() * (TAU * x[1] / 0.9).cos();
            let t = 320.0
                + 40.0 * (TAU * x[0]).cos()
                + 25.0 * (TAU * x[1] / 0.9).sin()
                + 15.0 * (TAU * x[2] / 0.75).cos();
            let rho = p / (gas.r_gas * t);
            let ux = 30.0 + 12.0 * (TAU * x[1] / 0.9).sin() + 5.0 * (TAU * x[0]).cos();
            let uy = -10.0 + 8.0 * (TAU * x[2] / 0.75).cos() + 4.0 * (TAU * x[1] / 0.9).sin();
            let uz = 6.0 + 7.0 * (TAU * x[0]).sin() + 3.0 * (TAU * x[2] / 0.75).cos();
            *u_c = gas.prim_to_cons(&PrimVar::new(rho, ux, uy, uz, p, t));
        }

        // Reference: cfd_solver::assemble_viscous_pr on the intrinsic state.
        assemble_viscous_pr(&mesh, &mut ref_state, None, &gas, &visc, pr);

        for &eps0 in &[1.0_f64, 0.72, 0.35] {
            let mut por = PorosityField::default();
            por.set_prescribed(&mesh, |_| eps0);

            for &scaling in &[
                ViscousPorosityScaling::FaceEps,
                ViscousPorosityScaling::InterfaceAware,
                ViscousPorosityScaling::Intrinsic,
            ] {
                let mut por_state = new_cfd_state(n);
                for c in 0..n {
                    por_state.u[c] = ref_state.u[c] * eps0;
                }
                assemble_volume_averaged_viscous(
                    &mesh,
                    &mut por_state,
                    &por,
                    &gas,
                    &visc,
                    pr,
                    scaling,
                );

                let expected_scale = match scaling {
                    ViscousPorosityScaling::FaceEps | ViscousPorosityScaling::InterfaceAware => {
                        eps0
                    }
                    ViscousPorosityScaling::Intrinsic => 1.0,
                };

                let mut max_abs_err = 0.0_f64;
                let mut ref_norm = 0.0_f64;
                for c in 0..n {
                    if mesh.is_local_cell(c) {
                        let expected = ref_state.rhs[c] * expected_scale;
                        ref_norm = ref_norm.max(cons_max_abs(expected));
                        max_abs_err =
                            max_abs_err.max(cons_max_abs(por_state.rhs[c] - expected));
                    }
                }
                assert!(
                    ref_norm > 1e-4,
                    "{mesh_label}: test state must produce non-trivial viscous RHS"
                );
                let max_rel = max_abs_err / ref_norm;
                let tol = if (eps0 - 1.0).abs() < 1e-15 {
                    1e-14
                } else {
                    1e-12
                };
                assert!(
                    max_rel < tol,
                    "{mesh_label} eps={eps0} {scaling:?}: mismatch vs cfd_solver max_rel={max_rel:.3e} >= {tol:.1e}"
                );
            }
        }
    }
}

#[test]
fn discrete_conservation_telescopes_on_periodic_domain() {
    let _mpi = mpi_test_guard();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 5,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.8, 0.6],
        ..Default::default()
    });
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let n = mesh.n_cells_total();

    for &scaling in &[
        ViscousPorosityScaling::FaceEps,
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::Intrinsic,
    ] {
        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |x: Vec3| {
            0.55 + 0.30 * (TAU * x[0]).sin() * (TAU * x[1] / 0.8).cos()
                + 0.10 * (TAU * x[2] / 0.6).sin()
        });
        let mut state = new_cfd_state(n);
        for c in 0..n {
            let x = mesh.cell_centroid(c);
            let p = 101_325.0 + 3_000.0 * (TAU * x[0]).cos();
            let t = 300.0 + 60.0 * (TAU * x[0]).sin() + 30.0 * (TAU * x[1] / 0.8).cos();
            let rho = p / (gas.r_gas * t);
            let ux = 20.0 + 15.0 * (TAU * x[1] / 0.8).sin();
            let uy = -8.0 + 6.0 * (TAU * x[2] / 0.6).sin();
            let uz = 4.0 + 5.0 * (TAU * x[0]).cos();
            state.u[c] = gas.prim_to_cons(&PrimVar::new(rho, ux, uy, uz, p, t)) * por.eps[c];
        }
        fill_periodic_ghosts(&mesh, &mut state, &mut por);

        assemble_volume_averaged_viscous(&mesh, &mut state, &por, &gas, &visc, Prandtl::AIR, scaling);

        let mut sum = ConsVar::ZERO;
        let mut l1 = ConsVar::ZERO;
        for (c, &rhs_c) in state.rhs.iter().enumerate() {
            if mesh.is_local_cell(c) {
                let v = mesh.cell_volume(c);
                sum += rhs_c * v;
                l1.rho_u += (rhs_c.rho_u * v).abs();
                l1.rho_v += (rhs_c.rho_v * v).abs();
                l1.rho_w += (rhs_c.rho_w * v).abs();
                l1.rho_e += (rhs_c.rho_e * v).abs();
            }
        }

        assert!(l1.rho_u > 1e-6 && l1.rho_e > 1e-4, "non-trivial RHS expected");
        assert!(sum.rho.abs() == 0.0, "viscous operator must not touch mass");
        assert!(
            sum.rho_u.abs() / l1.rho_u < 1e-13,
            "{scaling:?}: x-mom conservation violated: {:.3e}",
            sum.rho_u.abs() / l1.rho_u
        );
        assert!(
            sum.rho_v.abs() / l1.rho_v < 1e-13,
            "{scaling:?}: y-mom conservation violated: {:.3e}",
            sum.rho_v.abs() / l1.rho_v
        );
        assert!(
            sum.rho_w.abs() / l1.rho_w < 1e-13,
            "{scaling:?}: z-mom conservation violated: {:.3e}",
            sum.rho_w.abs() / l1.rho_w
        );
        assert!(
            sum.rho_e.abs() / l1.rho_e < 1e-13,
            "{scaling:?}: energy conservation violated: {:.3e}",
            sum.rho_e.abs() / l1.rho_e
        );
    }
}

#[test]
fn viscous_cfl_bound_matches_cfd_solver_and_scales_correctly() {
    let _mpi = mpi_test_guard();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.008, 0.006, 0.004],
        ..Default::default()
    });
    let gas = IdealGas::air();
    let visc = Viscosity::Constant(1.0e-3); // large mu so diffusive term is clearly visible
    let h = [0.001, 0.001, 0.001];
    let p = 101_325.0;
    let t = 300.0;
    let rho = p / (gas.r_gas * t);
    let vel = [15.0, -5.0, 2.0];
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho, vel[0], vel[1], vel[2], p, t));
    let n = mesh.n_cells_total();

    // 1. Uniform eps = 1.0 matches cfd_solver::inviscid_lambda + diffusive_lambda.
    let mut por_pure = PorosityField::default();
    por_pure.set_prescribed(&mesh, |_| 1.0);
    let mut state_pure = new_cfd_state(n);
    state_pure.u.fill(u_intr);

    for &pr in &[Prandtl::AIR, Prandtl(f64::INFINITY)] {
        let vcfg = VolumeAveragedViscousConfig::new(ViscousPorosityScaling::FaceEps);
        let lam = volume_averaged_cfl_lambda_max(
            &mesh,
            &state_pure,
            &por_pure,
            &gas,
            &visc,
            pr,
            &vcfg,
            None,
        );
        let expected = inviscid_lambda(vel, gas.sound_speed(&u_intr), h)
            + diffusive_lambda(visc.mu(t), rho, gas.gamma, pr, h);
        let rel = (lam - expected).abs() / expected;
        assert!(
            rel < 1e-14,
            "eps=1 CFL mismatch for Pr={:?}: got={lam:.12e} expected={expected:.12e} rel={rel:.3e}",
            pr.0
        );
    }

    // 2. Sharp porosity jump (0.25 next to 1.0) under InterfaceAware increases
    //    eps_ratio = (2*1.0 - 0.25) / 0.25 = 7.0 on the porous side of the face.
    let mut por_jump = PorosityField::default();
    por_jump.set_prescribed(&mesh, |x: Vec3| if x[0] < 0.004 { 0.25 } else { 1.0 });
    let mut state_jump = new_cfd_state(n);
    for c in 0..n {
        state_jump.u[c] = u_intr * por_jump.eps[c];
    }

    let vcfg_ia = VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware);
    let lam_ia = volume_averaged_cfl_lambda_max(
        &mesh,
        &state_jump,
        &por_jump,
        &gas,
        &visc,
        Prandtl::AIR,
        &vcfg_ia,
        None,
    );
    let lam_inv = inviscid_lambda(vel, gas.sound_speed(&u_intr), h);
    let lam_diff_unit = diffusive_lambda(visc.mu(t), rho, gas.gamma, Prandtl::AIR, h);
    let expected_ia = lam_inv + 7.0 * lam_diff_unit;
    assert!(
        (lam_ia - expected_ia).abs() / expected_ia < 1e-14,
        "InterfaceAware sharp-jump CFL mismatch: got={lam_ia:.12e} expected={expected_ia:.12e}"
    );

    // 3. Point-implicit Darcy-Forchheimer drag + LTNE damping reduce the
    //    diffusive term in porous cells and clamp at 0 (never below lam_inv).
    let perm_law = PermeabilityLaw::Constant {
        permeability: 1.0e-10,
        forchheimer: 0.0,
    };
    let heat_cfg = HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: 1.0e6,
            a_s: 1.0e3,
        },
    };
    let vcfg_damped = VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware)
        .with_perm_law(perm_law)
        .with_ltne_damping(true);
    let lam_damped = volume_averaged_cfl_lambda_max(
        &mesh,
        &state_jump,
        &por_jump,
        &gas,
        &visc,
        Prandtl::AIR,
        &vcfg_damped,
        Some(&heat_cfg),
    );
    // In the pure-fluid cells (eps=1.0), eps_ratio = (2*1.0 - 0.25) / 1.0 = 1.75 and no damping.
    // In the porous cells (eps=0.25), strong drag + LTNE damp both diffusive terms to 0.
    let expected_damped = lam_inv + 1.75 * lam_diff_unit;
    assert!(
        lam_damped < lam_ia,
        "drag+LTNE damping must reduce CFL rate in porous cells"
    );
    assert!(
        (lam_damped - expected_damped).abs() / expected_damped < 1e-14,
        "damped CFL mismatch: got={lam_damped:.12e} expected={expected_damped:.12e}"
    );
}

#[test]
fn viscous_plugin_tightens_dt_and_respects_fixed_dt() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, 1.0, 0.0, 0.0, p_inf, t_inf));
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 4,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [8.0e-5, 4.0e-5, 1.0e-4],
        ..Default::default()
    };

    let make_bcs = || {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);
        bcs
    };

    // App A: inviscid SolverPlugin only.
    let mut app_inv = App::new();
    app_inv
        .add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| u_intr))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    app_inv.prepare();
    app_inv.run();
    let dt_inv = app_inv.get_resource_ref::<SolverState>().unwrap().dt;

    // App B: same setup + VolumeAveragedViscousPlugin with large viscosity.
    let mut app_visc = App::new();
    app_visc
        .add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| u_intr))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::face_eps());
    app_visc.add_resource(Viscosity::Constant(5.0e-3));
    app_visc.prepare();
    app_visc.run();
    let dt_visc = app_visc.get_resource_ref::<SolverState>().unwrap().dt;

    assert!(
        dt_visc < 0.2 * dt_inv,
        "viscous plugin must tighten dt in diffusive regime: dt_visc={dt_visc:.3e}, dt_inv={dt_inv:.3e}"
    );

    // App C: fixed_dt must be respected and never overwritten.
    let fixed = 1.23e-9;
    let mut app_fixed = App::new();
    app_fixed
        .add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_| u_intr))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(fixed),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::face_eps());
    app_fixed.add_resource(Viscosity::Constant(5.0e-3));
    app_fixed.prepare();
    app_fixed.run();
    let dt_fixed = app_fixed.get_resource_ref::<SolverState>().unwrap().dt;
    assert!(
        (dt_fixed - fixed).abs() == 0.0,
        "fixed_dt must be preserved: got={dt_fixed:.3e} expected={fixed:.3e}"
    );
}

#[test]
fn subcell_closure_viscous_cfl_system_bounds_and_fixed_dt() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, 10.0, 0.0, 0.0, p_inf, t_inf));
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [8.0e-4, 6.0e-4, 1.0e-4],
        ..Default::default()
    };

    let eps_fn = |x: Vec3| -> f64 {
        if x[0] < 3.0e-4 && x[1] < 3.0e-4 {
            0.05
        } else {
            1.0
        }
    };

    let make_bcs = || {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);
        bcs
    };

    let run_case = |enable_precond: bool, fixed_dt: Option<f64>| -> f64 {
        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
            VolumeAveragedViscousConfig::with_subcell_closure(
                InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
                enable_precond,
            ),
        ));
        app.add_resource(Viscosity::Constant(4.0e-3));
        app.prepare();
        app.run();
        let dt = app.get_resource_ref::<SolverState>().unwrap().dt;
        dt
    };

    let dt_unprecond = run_case(false, None);
    let dt_precond = run_case(true, None);
    assert!(
        dt_unprecond.is_finite() && dt_unprecond > 0.0,
        "unpreconditioned subcell CFL dt must be finite and positive, got {dt_unprecond:.3e}"
    );
    assert!(
        dt_precond.is_finite() && dt_precond > 0.0,
        "preconditioned subcell CFL dt must be finite and positive, got {dt_precond:.3e}"
    );
    assert!(
        dt_unprecond < 0.5 * dt_precond,
        "unpreconditioned 1/eps solid-cell diffusion must tighten dt relative to preconditioned mode: dt_unprecond={dt_unprecond:.3e}, dt_precond={dt_precond:.3e}"
    );

    let fixed = 2.5e-9;
    let dt_fixed = run_case(false, Some(fixed));
    assert!(
        (dt_fixed - fixed).abs() == 0.0,
        "fixed_dt must be preserved under SUBCELL_DEFAULT: got={dt_fixed:.3e} expected={fixed:.3e}"
    );
}
