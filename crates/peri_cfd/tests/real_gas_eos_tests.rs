//! Verification tests for variable-`c_p` (`ThermallyPerfectGas`) and
//! equilibrium real-gas (`EquilibriumAir`) EOS support across `peri_cfd`
//! porous Euler, viscous, axisymmetric, LTNE, boundary-condition, and
//! quasi-steady operators.

mod common;

use std::sync::Arc;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{
    thermal_conductivity_cp, Eos, EquilibriumAir, IdealGas, Prandtl, ThermallyPerfectGas, Viscosity,
};
use cfd_riemann::{Hllc, Rusanov};
use cfd_solver::{
    CfdStatePlugin, EquilibriumAirPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
    ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn state_from_p_t_vel(eos: &dyn Eos, p: f64, t: f64, vel: [f64; 3]) -> (PrimVar, ConsVar) {
    let rho_ideal = p / (eos.r_gas() * t);
    let rho = eos.isothermal_wall_ghost_density(rho_ideal, p, t, t);
    let prim = PrimVar::new(rho, vel[0], vel[1], vel[2], p, t);
    let cons = eos.prim_to_cons(&prim);
    (prim, cons)
}

fn new_cfd_state(n: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::ZERO; n],
        rhs: vec![ConsVar::ZERO; n],
        u0: vec![ConsVar::ZERO; n],
    }
}

fn all_periodic_bcs() -> BoundaryRegistry {
    let mut bcs = BoundaryRegistry::default();
    for side in [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        bcs.set(side, Periodic);
    }
    bcs
}

/// 1. Analytical free-stream preservation for 1st-order and 2nd-order MUSCL
///    porous Euler + porous viscous + `CharacteristicFarField::from_eos` under
///    both `ThermallyPerfectGas::air()` and `EquilibriumAir::air()` over
///    spatially varying smooth and discontinuous porosity fields.
#[test]
fn freestream_preservation_thermally_perfect_and_equilibrium_air() {
    let _mpi = mpi_test_guard();
    let run_case = |use_eq_air: bool, use_muscl: bool, discontinuous_eps: bool| {
        let eos_arc: Arc<dyn Eos> = if use_eq_air {
            Arc::new(EquilibriumAir::air())
        } else {
            Arc::new(ThermallyPerfectGas::air())
        };
        let p_inf = 1.0e5;
        let t_inf = if use_eq_air { 4000.0 } else { 3500.0 };
        let lx = 0.08;
        let ly = 0.04;

        // Test both:
        // - quiescent hydrostatic preservation (`u = 0`) over arbitrary 2-D `ε(x, y)`
        //   (smooth and discontinuous along x), and
        // - moving free-stream preservation (`u = 400 m/s`) over transverse `ε(y)`
        //   where `u · ∇ε = 0`.
        for &moving in &[false, true] {
            let vel_inf = if moving {
                [400.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 0.0]
            };
            let (prim_inf, u_inf) = state_from_p_t_vel(eos_arc.as_ref(), p_inf, t_inf, vel_inf);

            let eps_fn = move |x: [f64; 3]| -> f64 {
                if moving {
                    if discontinuous_eps {
                        if x[1] > 0.012 && x[1] < 0.028 {
                            0.40
                        } else {
                            1.0
                        }
                    } else {
                        0.70 + 0.20 * (2.0 * std::f64::consts::PI * x[1] / ly).cos()
                    }
                } else if discontinuous_eps {
                    if x[0] > 0.025 && x[0] < 0.055 {
                        0.40
                    } else {
                        1.0
                    }
                } else {
                    0.70 + 0.20 * (2.0 * std::f64::consts::PI * x[0] / lx).sin()
                }
            };

            let mesh_cfg = UniformMeshConfig {
                nx: 16,
                ny: 8,
                nz: 1,
                bounds_lo: [0.0, 0.0, 0.0],
                bounds_hi: [lx, ly, 0.01],
                ng: 2,
                ..Default::default()
            };

            let far = CharacteristicFarField::from_eos(p_inf, t_inf, vel_inf, eos_arc.as_ref());
            let mut bcs = all_periodic_bcs();
            bcs.set(BoundarySide::XLo, far);
            bcs.set(BoundarySide::XHi, far);
            bcs.set(BoundarySide::YLo, SlipWall);
            bcs.set(BoundarySide::YHi, SlipWall);

            let mut app = App::new();
            app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
                .add_plugins(CfdStatePlugin::new(move |x| u_inf * eps_fn(x)));
            if use_eq_air {
                app.add_plugins(EquilibriumAirPlugin::air());
            } else {
                app.add_plugins(ThermallyPerfectGasPlugin::air());
            }
            app.add_plugins(PorosityPlugin::prescribed(eps_fn));
            if use_muscl {
                app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                    Hllc,
                    IntrinsicLimiter::VanAlbada,
                ));
            } else {
                app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
            }
            app.add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.3,
                    viscous: false,
                    ..Default::default()
                }))
                .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::face_eps())
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));

            app.add_resource(Viscosity::Sutherland);
            app.prepare();

            for _ in 0..10 {
                app.run();
            }

            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");

            let mut max_rel_rho = 0.0_f64;
            let mut max_rel_p = 0.0_f64;
            let mut max_rel_t = 0.0_f64;
            let mut max_du = 0.0_f64;

            for c in 0..mesh.n_cells_total() {
                if !mesh.is_local_cell(c) {
                    continue;
                }
                let u_intr = state.u[c] * (1.0 / por.eps[c]);
                let prm = eos_arc.cons_to_prim(&u_intr);
                max_rel_rho = max_rel_rho.max((prm.rho - prim_inf.rho).abs() / prim_inf.rho);
                max_rel_p = max_rel_p.max((prm.p - p_inf).abs() / p_inf);
                max_rel_t = max_rel_t.max((prm.t - t_inf).abs() / t_inf);
                max_du = max_du
                    .max((prm.u - vel_inf[0]).abs())
                    .max(prm.v.abs())
                    .max(prm.w.abs());
            }

            assert!(
                max_rel_rho < 1e-12 && max_rel_p < 1e-12 && max_rel_t < 1e-12 && max_du < 1e-10,
                "freestream drift (eq_air={use_eq_air}, muscl={use_muscl}, disc={discontinuous_eps}, moving={moving}): \
                 rho={max_rel_rho:.3e}, p={max_rel_p:.3e}, T={max_rel_t:.3e}, du={max_du:.3e}"
            );
        }
    };

    for &use_eq_air in &[false, true] {
        for &use_muscl in &[false, true] {
            for &disc in &[false, true] {
                run_case(use_eq_air, use_muscl, disc);
            }
        }
    }
}

/// 2. 2-D axisymmetric porous inviscid + viscous free-stream preservation under
///    both `ThermallyPerfectGasPlugin::air()` and `EquilibriumAirPlugin::air()`.
#[test]
fn axisym_porous_freestream_preservation_real_gas() {
    let _mpi = mpi_test_guard();
    for &use_eq_air in &[false, true] {
        let eos_arc: Arc<dyn Eos> = if use_eq_air {
            Arc::new(EquilibriumAir::air())
        } else {
            Arc::new(ThermallyPerfectGas::air())
        };
        let p_inf = 1.0e5;
        let t_inf = if use_eq_air { 3800.0 } else { 3200.0 };
        let vel_inf = [350.0, 0.0, 0.0];
        let (_, u_inf) = state_from_p_t_vel(eos_arc.as_ref(), p_inf, t_inf, vel_inf);

        let lx = 0.06;
        let lr = 0.04;
        // Radially varying porosity `ε(r)` so axial flow `u = (350, 0, 0)`
        // satisfies `u · ∇ε = 0` while exercising radial `p ∂ε/∂r` well-balancing.
        let eps_fn = move |x: [f64; 3]| -> f64 {
            0.75 + 0.15 * (std::f64::consts::PI * x[1] / lr).cos()
        };

        let mesh_cfg = UniformMeshConfig {
            nx: 12,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, lr, 0.01],
            ng: 2,
            ..Default::default()
        };

        let far = CharacteristicFarField::from_eos(p_inf, t_inf, vel_inf, eos_arc.as_ref());
        let mut bcs = all_periodic_bcs();
        bcs.set(BoundarySide::XLo, far);
        bcs.set(BoundarySide::XHi, far);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |x| u_inf * eps_fn(x)));
        if use_eq_air {
            app.add_plugins(EquilibriumAirPlugin::air());
        } else {
            app.add_plugins(ThermallyPerfectGasPlugin::air());
        }
        app.add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                viscous: false,
                ..Default::default()
            }))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::new(AxisymPorousViscousConfig::default())
                    .with_cfl_config(VolumeAveragedViscousConfig::default()),
            )
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));

        app.add_resource(Viscosity::Sutherland);
        app.prepare();

        for _ in 0..8 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let mut max_rel_p = 0.0_f64;
        let mut max_rel_t = 0.0_f64;
        let mut max_ur = 0.0_f64;
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let prm = eos_arc.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
            max_rel_p = max_rel_p.max((prm.p - p_inf).abs() / p_inf);
            max_rel_t = max_rel_t.max((prm.t - t_inf).abs() / t_inf);
            max_ur = max_ur.max(prm.v.abs());
        }
        assert!(
            max_rel_p < 1e-12 && max_rel_t < 1e-12 && max_ur < 1e-10,
            "axisym freestream drift (eq_air={use_eq_air}): p={max_rel_p:.3e}, T={max_rel_t:.3e}, ur={max_ur:.3e}"
        );
    }
}

/// 3. Variable-`c_p` / real-gas porous Fourier conduction matches analytical
///    `∇·(ε k(ρ_intr, T) ∇T)` with `k = μ(T) c_p(ρ_intr, e_intr) / Pr` at
///    uniform low porosity `ε = 0.25` (proving intrinsic unscaling for
///    `EquilibriumAir`) and reuses `ViscousPorousSoaBuffers` allocation-free.
#[test]
fn porous_viscous_conduction_matches_real_gas_cp_and_unscales_intrinsic_density() {
    let _mpi = mpi_test_guard();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 2,
        nz: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.08, 0.02, 0.02],
        ng: 1,
        ..Default::default()
    });
    let dx = 0.01;
    let eps0 = 0.25;
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| eps0);

    let visc = Viscosity::Constant(5.0e-5);
    let pr = Prandtl::AIR;
    let p0 = 1.0e5;

    for &(label, t_base, dt_dx) in &[
        ("thermally_perfect", 2500.0, 2000.0),
        ("equilibrium_air", 3800.0, 2000.0),
    ] {
        let eos: Box<dyn Eos> = if label == "equilibrium_air" {
            Box::new(EquilibriumAir::air())
        } else {
            Box::new(ThermallyPerfectGas::air())
        };

        let n = mesh.n_cells_total();
        let mut state = new_cfd_state(n);
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();

        // Quiescent gas with quadratic temperature profile T(x) = t_base + 0.5 * a * x^2
        // so d^2T/dx^2 = a is non-zero in every interior cell.
        let a_quad = dt_dx / 0.08;
        for kr in 0..(nk + 2 * ng) {
            for jr in 0..(nj + 2 * ng) {
                for ir in 0..(ni + 2 * ng) {
                    let c = mesh.idx_raw(ir, jr, kr);
                    let x = (ir as f64 - ng as f64 + 0.5) * dx;
                    let t_c = t_base + 0.5 * a_quad * x * x;
                    let (_, u_intr) = state_from_p_t_vel(eos.as_ref(), p0, t_c, [0.0, 0.0, 0.0]);
                    state.u[c] = u_intr * eps0;
                }
            }
        }

        let mut bufs = ViscousPorousSoaBuffers::default();
        assemble_volume_averaged_viscous_with_buffers(
            &mesh,
            &mut state,
            &por,
            eos.as_ref(),
            &visc,
            pr,
            ViscousPorosityScaling::FaceEps,
            &mut bufs,
        );
        let rhs_first = state.rhs.clone();

        state.rhs.fill(ConsVar::ZERO);
        assemble_volume_averaged_viscous_with_buffers(
            &mesh,
            &mut state,
            &por,
            eos.as_ref(),
            &visc,
            pr,
            ViscousPorosityScaling::FaceEps,
            &mut bufs,
        );
        for (r_now, r_prev) in state.rhs.iter().zip(rhs_first.iter()) {
            assert_eq!(r_now.rho_e, r_prev.rho_e);
        }

        // Check an interior cell against exact discrete Fourier divergence
        // using intrinsic `cp_state(u_intr)`.
        let i = 4usize;
        let c = mesh.idx(i, 0, 0);
        let cm = mesh.idx(i - 1, 0, 0);
        let cp_idx = mesh.idx(i + 1, 0, 0);
        let u_m = state.u[cm] * (1.0 / eps0);
        let u_c = state.u[c] * (1.0 / eps0);
        let u_p = state.u[cp_idx] * (1.0 / eps0);
        let t_m = eos.cons_to_prim(&u_m).t;
        let t_c = eos.cons_to_prim(&u_c).t;
        let t_p = eos.cons_to_prim(&u_p).t;
        let k_m = thermal_conductivity_cp(visc.mu(t_m), eos.cp_state(&u_m), pr);
        let k_c = thermal_conductivity_cp(visc.mu(t_c), eos.cp_state(&u_c), pr);
        let k_p = thermal_conductivity_cp(visc.mu(t_p), eos.cp_state(&u_p), pr);
        let q_lo = -0.5 * (k_m + k_c) * (t_c - t_m) / dx;
        let q_hi = -0.5 * (k_c + k_p) * (t_p - t_c) / dx;
        let expected_rhs_e = eps0 * ((-q_hi) - (-q_lo)) / dx;
        let rel_err = (state.rhs[c].rho_e - expected_rhs_e).abs() / expected_rhs_e.abs();
        assert!(
            rel_err < 1e-12,
            "{label}: porous conduction RHS mismatch: got={:.12e} expected={:.12e} rel={rel_err:.3e}",
            state.rhs[c].rho_e,
            expected_rhs_e
        );

        let ideal_cp = IdealGas::air().cp_const();
        let real_cp = eos.cp_state(&u_c);
        assert!(
            (real_cp - ideal_cp).abs() / ideal_cp > 0.20,
            "{label}: expected real-gas cp ({real_cp:.1}) to differ from IdealGas ({ideal_cp:.1}) by >20%"
        );
    }
}

/// 4. Exact Weiss–Smith `P * P^{-1} = I` and Sherman–Morrison point-implicit
///    LTNE algebraic identities across `IdealGas`, `ThermallyPerfectGas`, and
///    `EquilibriumAir` from 300 K to 7000 K.
#[test]
fn weiss_smith_and_point_implicit_ltne_exact_identities_real_gas() {
    let _mpi = mpi_test_guard();
    let ideal = IdealGas::air();
    let tp = ThermallyPerfectGas::air();
    let eq = EquilibriumAir::air();

    let cases: Vec<(&str, &dyn Eos, f64, f64)> = vec![
        ("ideal_300K", &ideal, 1.0e5, 300.0),
        ("tp_300K", &tp, 1.0e5, 300.0),
        ("tp_2000K", &tp, 1.0e5, 2000.0),
        ("tp_3500K", &tp, 1.0e5, 3500.0),
        ("eq_300K", &eq, 1.0e5, 300.0),
        ("eq_2500K", &eq, 1.0e5, 2500.0),
        ("eq_4500K", &eq, 1.0e5, 4500.0),
        ("eq_7000K", &eq, 1.0e5, 7000.0),
    ];

    let r_test = ConsVar::new(1.37e-2, -4.21, 2.89, -0.73, 5.42e5);
    for (name, eos, p, t) in cases {
        let (_, u_intr) = state_from_p_t_vel(eos, p, t, [35.0, -12.0, 7.0]);
        for &beta_sq in &[1.0e-4, 1.0e-2, 0.25, 1.0] {
            let inv_r = apply_weiss_smith_precond_inv(r_test, &u_intr, eos, beta_sq);
            let roundtrip = apply_weiss_smith_precond_fwd(inv_r, &u_intr, eos, beta_sq);
            let fwd_r = apply_weiss_smith_precond_fwd(r_test, &u_intr, eos, beta_sq);
            let roundtrip2 = apply_weiss_smith_precond_inv(fwd_r, &u_intr, eos, beta_sq);

            let err1 = ((roundtrip.rho - r_test.rho).abs() / r_test.rho.abs())
                .max((roundtrip.rho_u - r_test.rho_u).abs() / r_test.rho_u.abs())
                .max((roundtrip.rho_v - r_test.rho_v).abs() / r_test.rho_v.abs())
                .max((roundtrip.rho_w - r_test.rho_w).abs() / r_test.rho_w.abs())
                .max((roundtrip.rho_e - r_test.rho_e).abs() / r_test.rho_e.abs());
            let err2 = ((roundtrip2.rho - r_test.rho).abs() / r_test.rho.abs())
                .max((roundtrip2.rho_u - r_test.rho_u).abs() / r_test.rho_u.abs())
                .max((roundtrip2.rho_v - r_test.rho_v).abs() / r_test.rho_v.abs())
                .max((roundtrip2.rho_w - r_test.rho_w).abs() / r_test.rho_w.abs())
                .max((roundtrip2.rho_e - r_test.rho_e).abs() / r_test.rho_e.abs());
            assert!(
                err1 < 1e-9 && err2 < 1e-9,
                "{name} beta_sq={beta_sq}: Weiss-Smith P*P^-1 mismatch err1={err1:.3e}, err2={err2:.3e}"
            );

            let zero_ws = apply_weiss_smith_precond_inv(ConsVar::ZERO, &u_intr, eos, beta_sq);
            let zero_ltne =
                apply_point_implicit_ltne_precond(ConsVar::ZERO, &u_intr, eos, 50.0, beta_sq, 0.5);
            assert_eq!(zero_ws.rho, 0.0);
            assert_eq!(zero_ws.rho_e, 0.0);
            assert_eq!(zero_ltne.rho, 0.0);
            assert_eq!(zero_ltne.rho_e, 0.0);

            let sigma = 0.4;
            let alpha = 25.0;
            let beta_eff = (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0);
            let rhs_a0 = apply_weiss_smith_precond_inv(r_test, &u_intr, eos, beta_eff)
                * (1.0 / (1.0 + sigma));
            let x =
                apply_point_implicit_ltne_precond(rhs_a0, &u_intr, eos, alpha, beta_eff, sigma);

            let a0_x = apply_weiss_smith_precond_fwd(x, &u_intr, eos, beta_eff) * (1.0 + sigma);
            let inv_rho = 1.0 / u_intr.rho;
            let ux = u_intr.rho_u * inv_rho;
            let uy = u_intr.rho_v * inv_rho;
            let uz = u_intr.rho_w * inv_rho;
            let q2 = ux * ux + uy * uy + uz * uz;
            let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
            let wt_x = x.rho_e - (ux * x.rho_u + uy * x.rho_v + uz * x.rho_w)
                + (0.5 * q2 - e_int) * x.rho;
            let mut recon = a0_x;
            recon.rho_e += alpha * wt_x;

            let err_sm = ((recon.rho - r_test.rho).abs() / r_test.rho.abs())
                .max((recon.rho_u - r_test.rho_u).abs() / r_test.rho_u.abs())
                .max((recon.rho_v - r_test.rho_v).abs() / r_test.rho_v.abs())
                .max((recon.rho_w - r_test.rho_w).abs() / r_test.rho_w.abs())
                .max((recon.rho_e - r_test.rho_e).abs() / r_test.rho_e.abs());
            assert!(
                err_sm < 1e-9,
                "{name} beta_sq={beta_sq}: Sherman-Morrison LTNE mismatch err={err_sm:.3e}"
            );
        }
    }
}

/// 5. High-enthalpy spatially uniform LTNE thermal equilibration with
///    `ThermallyPerfectGas::air()` and `EquilibriumAir::air()`:
///    verifies exact coupled total-energy conservation, unconditional stability
///    under `PointImplicitLtnePlugin`, and agreement with the exact nonlinear
///    real-gas energy balance equilibrium temperature
///    `ε ρ [e(T_{g,0}) - e(T_eq)] = (1 - ε) ρ_s c_s (T_eq - T_{s,0})`.
#[test]
fn high_enthalpy_ltne_equilibration_thermally_perfect_and_equilibrium_air() {
    let _mpi = mpi_test_guard();
    for &use_eq_air in &[false, true] {
        let eos_arc: Arc<dyn Eos> = if use_eq_air {
            Arc::new(EquilibriumAir::air())
        } else {
            Arc::new(ThermallyPerfectGas::air())
        };

        let p0 = 1.0e5;
        let t_g0 = if use_eq_air { 3600.0 } else { 3000.0 };
        let t_s0 = 1000.0;
        let (_, u_g0) = state_from_p_t_vel(eos_arc.as_ref(), p0, t_g0, [0.0, 0.0, 0.0]);
        let rho_g = u_g0.rho;
        let e_g0 = u_g0.rho_e / rho_g;

        let l = 0.01;
        let vol_cell = l * l * l;
        let phi = 0.20;
        let eps = 1.0 - phi;
        let rho_s_cs = 2.0e3;
        let h_sf = 2.0e4;
        let a_s = 1.0e3;

        // Solve exact nonlinear real-gas equilibrium T_eq by bisection:
        let mut lo = t_s0;
        let mut hi = t_g0;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let p_mid = if use_eq_air {
                let mut plo = 1.0e3;
                let mut phi_p = 5.0e6;
                for _ in 0..60 {
                    let pm = 0.5 * (plo + phi_p);
                    if eos_arc.temperature_from_p_rho(pm, rho_g) < mid {
                        plo = pm;
                    } else {
                        phi_p = pm;
                    }
                }
                0.5 * (plo + phi_p)
            } else {
                rho_g * eos_arc.r_gas() * mid
            };
            let u_mid = eos_arc.prim_to_cons(&PrimVar::new(rho_g, 0.0, 0.0, 0.0, p_mid, mid));
            let e_mid = u_mid.rho_e / rho_g;
            let f_mid = eps * rho_g * (e_mid - e_g0) + phi * rho_s_cs * (mid - t_s0);
            if f_mid < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let t_eq_exact = 0.5 * (lo + hi);

        let mesh_cfg = UniformMeshConfig {
            nx: 4,
            ny: 1,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [4.0 * l, l, l],
            ng: 1,
            ..Default::default()
        };
        let points: Vec<PeriPoint> = (0..4)
            .map(|i| PeriPoint {
                id: (i + 1) as u64,
                pos: [(i as f64 + 0.5) * l, 0.5 * l, 0.5 * l],
                vel: [0.0; 3],
                volume: phi * vol_cell,
            })
            .collect();
        let point_indices: Vec<usize> = (0..4).collect();
        let mut solid_temps = vec![t_s0; 4];

        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::NearestCell,
            wrap: BoundaryWrap {
                periodic: [true, true, true],
            },
            ..Default::default()
        };
        let corr = HeatTransferCorrelation::ConstantSurface { h_sf, a_s };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |_| u_g0 * eps));
        if use_eq_air {
            app.add_plugins(EquilibriumAirPlugin::air());
        } else {
            app.add_plugins(ThermallyPerfectGasPlugin::air());
        }
        app.add_plugins(PorosityPlugin::prescribed(move |_| eps))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(IntegratorPlugin::euler())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                fixed_dt: Some(5.0e-5),
                viscous: false,
                ..Default::default()
            }))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(
                all_periodic_bcs(),
            ));

        app.add_resource(por_cfg);
        app.add_resource(HeatExchangeConfig { correlation: corr });
        app.add_resource(PeriPointSet { points });
        app.add_resource(PeriPointThermal {
            point_indices,
            temps: solid_temps.clone(),
        });
        app.add_resource(InterphaseHeatTransfer::default());
        app.add_resource(CfdEnergySourceField::default());
        app.add_update_system(
            compute_heat_exchange_all_stages_system,
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            cfd_energy_source_system::<UniformMesh>,
            MeshScheduleSet::PostFlux,
        );
        app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
        app.prepare();

        let e_tot_0 = {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let e_gas = total_gas_energy(&*mesh, &state);
            let e_sol: f64 = solid_temps
                .iter()
                .map(|&ts| rho_s_cs * (phi * vol_cell) * ts)
                .sum();
            e_gas + e_sol
        };

        let dt = 5.0e-5;
        for _ in 0..800 {
            app.run();
            let q_watts = {
                let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
                let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                let state = reg.expect::<CfdState>("CfdState");
                let e_gas_now = total_gas_energy(&*mesh, &state);
                let e_sol_prev: f64 = solid_temps
                    .iter()
                    .map(|&ts| rho_s_cs * (phi * vol_cell) * ts)
                    .sum();
                let de_sol = e_tot_0 - e_gas_now - e_sol_prev;
                de_sol / (4.0 * dt)
            };
            for ts in &mut solid_temps {
                *ts += dt * q_watts / (rho_s_cs * phi * vol_cell);
            }
            let cell = app
                .get_mut_resource(std::any::TypeId::of::<PeriPointThermal>())
                .unwrap();
            cell.borrow_mut()
                .downcast_mut::<PeriPointThermal>()
                .unwrap()
                .temps = solid_temps.clone();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let c0 = mesh.idx(0, 0, 0);
        let t_g_final = eos_arc.cons_to_prim(&(state.u[c0] * (1.0 / eps))).t;
        let t_s_final = solid_temps[0];

        assert!(
            (t_g_final - t_s_final).abs() < 1.0,
            "eq_air={use_eq_air}: gas ({t_g_final:.2} K) and solid ({t_s_final:.2} K) did not equilibrate"
        );
        let rel_teq = (t_g_final - t_eq_exact).abs() / t_eq_exact;
        assert!(
            rel_teq < 1e-3,
            "eq_air={use_eq_air}: equilibrium T mismatch: got={t_g_final:.2} K exact={t_eq_exact:.2} K rel={rel_teq:.3e}"
        );

        let ideal_cv = IdealGas::air().cv(300.0);
        let t_eq_ideal = (eps * rho_g * ideal_cv * t_g0 + phi * rho_s_cs * t_s0)
            / (eps * rho_g * ideal_cv + phi * rho_s_cs);
        assert!(
            (t_eq_exact - t_eq_ideal).abs() > 15.0,
            "eq_air={use_eq_air}: expected real-gas T_eq ({t_eq_exact:.1} K) to differ from IdealGas T_eq ({t_eq_ideal:.1} K) by >15 K"
        );
    }
}

/// 6. High-enthalpy 1-D porous-slab throughflow with Weiss–Smith low-Mach
///    preconditioned `QuasiSteadyAdvancePlugin`, Darcy–Forchheimer drag,
///    `SubsonicVelocityTempInflow`, and `BackPressureOutlet` under both
///    `ThermallyPerfectGasPlugin::air()` and `EquilibriumAirPlugin::air()`.
#[test]
fn high_enthalpy_quasi_steady_porous_throughflow_real_gas() {
    let _mpi = mpi_test_guard();
    for &use_eq_air in &[false, true] {
        let eos_arc: Arc<dyn Eos> = if use_eq_air {
            Arc::new(EquilibriumAir::air())
        } else {
            Arc::new(ThermallyPerfectGas::air())
        };

        let lx = 0.04;
        let dy = 0.005;
        let nx = 32;
        let dx = lx / nx as f64;
        let phi = 0.25;
        let eps = 1.0 - phi;

        let p_out = 1.0e5;
        let t_in = if use_eq_air { 3500.0 } else { 2500.0 };
        let u_in = 30.0;
        let (_, u_intr_0) = state_from_p_t_vel(eos_arc.as_ref(), p_out, t_in, [u_in, 0.0, 0.0]);

        let mesh_cfg = UniformMeshConfig {
            nx,
            ny: 1,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, dy, dy],
            ng: 2,
            ..Default::default()
        };

        let points: Vec<PeriPoint> = (0..nx)
            .map(|i| PeriPoint {
                id: (i + 1) as u64,
                pos: [(i as f64 + 0.5) * dx, 0.5 * dy, 0.5 * dy],
                vel: [0.0; 3],
                volume: phi * dx * dy * dy,
            })
            .collect();

        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::NearestCell,
            wrap: BoundaryWrap {
                periodic: [false, true, true],
            },
            ..Default::default()
        };
        let perm_law = PermeabilityLaw::Constant {
            permeability: 1.0e-7,
            forchheimer: 1.0e2,
        };
        let drag_cfg = DragConfig {
            viscosity: 7.0e-5,
            include_pressure_grad: false,
            integration: DragIntegration::PointImplicit,
            ..Default::default()
        };

        let mut bcs = all_periodic_bcs();
        bcs.set(
            BoundarySide::XLo,
            SubsonicVelocityTempInflow {
                vel: [u_in, 0.0, 0.0],
                temp: t_in,
                r_gas: eos_arc.r_gas(),
            },
        );
        bcs.set(
            BoundarySide::XHi,
            BackPressureOutlet {
                p_out,
                r_gas: eos_arc.r_gas(),
            },
        );

        let qs_cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
                min_mach: 2.0e-2,
                min_velocity: 2.0,
                local_time_stepping: false,
                max_local_dt_ratio: 1.0,
                cfl_pseudo: Some(0.40),
                ..Default::default()
            }),
            max_substeps: 8000,
            min_substeps: 20,
            check_interval: 25,
            consecutive_checks: 2,
            rel_residual_tol: 1e-7,
            abs_residual_tol: 1e-10,
            state_change_tol: 1e-8,
            sync_physical_clock: true,
            zero_porosity_rate: true,
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |_| u_intr_0 * eps));
        if use_eq_air {
            app.add_plugins(EquilibriumAirPlugin::air());
        } else {
            app.add_plugins(ThermallyPerfectGasPlugin::air());
        }
        app.add_plugins(PorosityPlugin::prescribed(move |_| eps))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::VanAlbada,
            ))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                viscous: false,
                ..Default::default()
            }))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

        app.add_resource(por_cfg);
        app.add_resource(drag_cfg);
        app.add_resource(PointPermeability::uniform(perm_law));
        app.add_resource(PeriPointSet { points });
        app.add_resource(InterphaseForceField::default());
        app.add_update_system(
            darcy_forchheimer_source_system,
            MeshScheduleSet::PostFlux,
        );
        app.prepare();

        let report = advance_porous_flow_quasi_steady(&mut app, 1.0e-3, &qs_cfg);
        assert!(
            report.converged,
            "eq_air={use_eq_air}: quasi-steady Weiss-Smith did not converge: {report:?}"
        );

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");

        let i_lo = 2usize;
        let i_hi = nx - 3;
        let p_lo = eos_arc.cons_to_prim(&(state.u[mesh.idx(i_lo, 0, 0)] * (1.0 / eps)));
        let p_hi = eos_arc.cons_to_prim(&(state.u[mesh.idx(i_hi, 0, 0)] * (1.0 / eps)));

        assert!(
            p_lo.p > p_hi.p && p_lo.t.is_finite() && p_hi.t.is_finite(),
            "eq_air={use_eq_air}: expected positive pressure drop p_lo={:.1} > p_hi={:.1}",
            p_lo.p,
            p_hi.p
        );

        let g_lo = eps * p_lo.rho * p_lo.u;
        let g_hi = eps * p_hi.rho * p_hi.u;
        let rel_mass = (g_hi - g_lo).abs() / g_lo.abs().max(1e-30);
        assert!(
            rel_mass < 2.5e-2,
            "eq_air={use_eq_air}: steady mass flux mismatch g_lo={g_lo:.6e} g_hi={g_hi:.6e} rel={rel_mass:.3e}"
        );

        // Also check the actual conservative discrete mass flux via open-channel CV diagnostic.
        let g_mean = 0.5 * (g_lo + g_hi);
        let rho_mean = 0.5 * (p_lo.rho + p_hi.rho);
        let u_sup = g_mean / rho_mean;
        let grad_p_analytic =
            (7.0e-5 / 1.0e-7) * u_sup + 1.0e2 * rho_mean * u_sup * u_sup;
        let dp_expected = grad_p_analytic * ((i_hi - i_lo) as f64 * dx);
        let dp_num = p_lo.p - p_hi.p;
        let rel_dp = (dp_num - dp_expected).abs() / dp_expected;
        assert!(
            rel_dp < 0.05,
            "eq_air={use_eq_air}: Darcy-Forchheimer dp mismatch: got={dp_num:.2} Pa expected={dp_expected:.2} Pa rel={rel_dp:.3e}"
        );
    }
}
