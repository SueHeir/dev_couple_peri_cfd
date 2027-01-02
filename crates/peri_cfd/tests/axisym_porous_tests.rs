//! Serial verification tests for [`peri_cfd::axisym`]
//! (`axisym_inviscid_source_system`, `axisym_porous_viscous_system`,
//! `AxisymPorousSoaBuffers`, and `AxisymPorousPlugin`).
//!
//! Covers:
//! 1. Free-stream preservation for uniform axial flow over smooth and
//!    discontinuous porosity fields (single-step operator and multi-step RK3
//!    `App` integration with `ViscousPorosityScaling::InterfaceAware`).
//! 2. Exact analytic geometric radial source balance (cell-by-cell identity,
//!    `SolidMask` handling, pure-fluid `PorosityField`-absent default, and
//!    2nd-order cylindrical continuity balance on radial source flow `u_r ~ 1/r`).
//! 3. Porous viscous-diffusion accuracy:
//!    - Machine-exact cylindrical Poiseuille axial shear (`u_x ~ 1 - (r/R)^2`)
//!      and radial Fourier conduction (`T ~ (r/R)^2`) including the axis cell
//!      `r_lo = 0`.
//!    - 2nd-order convergence on a smooth 2-D axisymmetric `(u_x, u_r, T)` field
//!      exercising cross-derivatives, dilatation, shear work, and cylindrical
//!      hoop stress `-f_eps * tau_tt / r`.
//!    - `ViscousPorosityScaling::InterfaceAware` jump conductance and exact
//!      cylindrical conservation (`Σ r_m Δx Δr RHS`) on spatially varying `ε(x, r)`.
//! 4. Allocation-free SoA buffer reuse across repeated calls.
//! 5. 1st-ghost-ring (`ng >= 2`) centred-gradient subdomain cut invariance.

mod common;

use std::f64::consts::{PI, TAU};

use cfd_boundary::{BoundaryRegistry, IsothermalWall, Periodic, SlipWall};
use cfd_eos::{
    thermal_conductivity_cp, thermal_conductivity_pr, Eos, IdealGas, Prandtl, ThermallyPerfectGas,
    Viscosity,
};
use cfd_riemann::Hllc;
use cfd_solver::{
    record_unusable_states, unusable_state, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin,
    SolverConfig, SolverPlugin, SolverState, ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar, SolidMask, SolidWallThermal};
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

fn cons_diff_max_abs(a: ConsVar, b: ConsVar) -> f64 {
    (a.rho - b.rho)
        .abs()
        .max((a.rho_u - b.rho_u).abs())
        .max((a.rho_v - b.rho_v).abs())
        .max((a.rho_w - b.rho_w).abs())
        .max((a.rho_e - b.rho_e).abs())
}

fn new_porosity_field(n: usize) -> PorosityField {
    let mut por = PorosityField::default();
    por.reset_pure_gas(n);
    por
}

fn new_cfd_state(n: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::ZERO; n],
        rhs: vec![ConsVar::ZERO; n],
        u0: vec![ConsVar::ZERO; n],
    }
}

fn clone_cfd_state(s: &CfdState) -> CfdState {
    CfdState {
        u: s.u.clone(),
        rhs: s.rhs.clone(),
        u0: s.u0.clone(),
    }
}

fn make_axisym_mesh(nx: usize, ny: usize, ng: usize, lx: f64, ly: f64) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, 0.01],
        ..Default::default()
    })
}

fn make_annular_mesh(
    nx: usize,
    ny: usize,
    ng: usize,
    lx: f64,
    r_lo: f64,
    r_hi: f64,
) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    })
}

#[test]
fn freestream_preservation_single_step_all_scalings() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl::AIR;
    let mesh = make_axisym_mesh(16, 12, 2, 0.16, 0.12);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();

    let p_inf = 101_325.0;
    let t_inf = 350.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_inf = 120.0;
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));

    let mut state = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);

    let dx = mesh.spacing(0, 0);
    let dy = mesh.spacing(1, 0);
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = (jr as isize - ng as isize) as f64 * dy + 0.5 * dy;
            for ir in 0..tot[0] {
                let x = (ir as isize - ng as isize) as f64 * dx + 0.5 * dx;
                let c = mesh.idx_raw(ir, jr, kr);
                let eps = if x > 0.05 && x < 0.11 && r > 0.02 && r < 0.08 {
                    0.32
                } else {
                    0.85 + 0.08 * (TAU * x / 0.16).sin() * (PI * r / 0.12).cos()
                };
                por.eps[c] = eps;
                state.u[c] = u_intr * eps;
            }
        }
    }

    // 1. Inviscid axisymmetric geometric source must vanish identically for u_r == 0.
    assemble_axisym_inviscid_source(&mesh, &mut state, Some(&por), None, &gas);
    let mut max_inv = 0.0_f64;
    for j in 0..mesh.dims()[1] {
        for i in 0..mesh.dims()[0] {
            max_inv = max_inv.max(cons_max_abs(state.rhs[mesh.idx(i, j, 0)]));
        }
    }
    assert_eq!(
        max_inv, 0.0,
        "axisym inviscid source must vanish identically for uniform axial flow"
    );

    // 2. Viscous axisymmetric operator must vanish to machine precision for all scalings.
    let mut bufs = AxisymPorousSoaBuffers::default();
    for &scaling in &[
        ViscousPorosityScaling::FaceEps,
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::Intrinsic,
    ] {
        state.rhs.fill(ConsVar::ZERO);
        assemble_axisym_porous_viscous(
            &mesh,
            &mut state,
            Some(&por),
            &gas,
            &visc,
            pr,
            scaling,
            &mut bufs,
        );
        let mut max_visc_rel = 0.0_f64;
        let scale = cons_max_abs(u_intr);
        for j in 0..mesh.dims()[1] {
            for i in 0..mesh.dims()[0] {
                max_visc_rel =
                    max_visc_rel.max(cons_max_abs(state.rhs[mesh.idx(i, j, 0)]) / scale);
            }
        }
        assert!(
            max_visc_rel < 1e-13,
            "{scaling:?}: uniform axial freestream viscous RHS/scale={max_visc_rel:.3e} >= 1e-13"
        );
    }
}

#[test]
fn freestream_preservation_multistep_rk3_app() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 320.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.01],
        ..Default::default()
    };

    // Case A: Quiescent free stream over smooth + sharp-jump spatially varying eps(x, r).
    let u_quiescent = gas.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));
    let eps_var = |x: Vec3| -> f64 {
        if x[0] > 0.005 && x[0] < 0.011 && x[1] > 0.002 && x[1] < 0.008 {
            0.38
        } else {
            0.90 + 0.05 * (TAU * x[0] / 0.016).sin()
        }
    };

    // Case B: Moving uniform axial free stream (u_x = 85 m/s, u_r = 0) in uniform porous medium.
    let u_inf = 85.0;
    let u_axial = gas.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));
    let eps_unif = |_x: Vec3| -> f64 { 0.65 };

    for (label, u_intr, is_moving) in [
        ("quiescent_varying_eps", u_quiescent, false),
        ("moving_axial_uniform_eps", u_axial, true),
    ] {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin);
        if is_moving {
            app.add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_unif(x)))
                .add_plugins(PorosityPlugin::prescribed(eps_unif));
        } else {
            app.add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_var(x)))
                .add_plugins(PorosityPlugin::prescribed(eps_var));
        }
        app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::interface_aware().with_cfl_config(
                    VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware),
                ),
            );
        app.add_resource(Viscosity::Sutherland);
        app.prepare();

        for _ in 0..20 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let u_expected = if is_moving { u_inf } else { 0.0 };
        let vel_scale = u_inf;
        let [ni, nj, _] = mesh.dims();
        let mut max_rel = 0.0_f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let prm = gas.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                max_rel = max_rel
                    .max((prm.rho - rho_inf).abs() / rho_inf)
                    .max((prm.u - u_expected).abs() / vel_scale)
                    .max(prm.v.abs() / vel_scale)
                    .max((prm.p - p_inf).abs() / p_inf)
                    .max((prm.t - t_inf).abs() / t_inf);
            }
        }
        assert!(
            max_rel < 1e-12,
            "{label}: 20-step axisymmetric porous RK3 freestream drift={max_rel:.3e} >= 1e-12"
        );
    }
}

#[test]
fn geometric_radial_source_exact_identity_and_mask() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mesh = make_axisym_mesh(10, 8, 2, 0.10, 0.08);
    let n_tot = mesh.n_cells_total();
    let mut state = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);
    let mut mask = SolidMask {
        solid: vec![false; n_tot],
    };

    let [ni, nj, _] = mesh.dims();
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let [x, r, _] = mesh.cell_centroid(c);
            let eps = 0.45 + 0.4 * (PI * x / 0.10).sin() * (PI * r / 0.08).sin();
            let rho = 1.1 + 0.2 * (x / 0.10);
            let ux = 40.0 + 15.0 * (r / 0.08);
            let ur = 12.0 * (r / 0.08) + 3.0;
            let t = 310.0 + 40.0 * (x / 0.10);
            let p = rho * gas.r_gas * t;
            let u_intr = gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t));
            por.eps[c] = eps;
            state.u[c] = u_intr * eps;
            if i == 3 && j == 4 {
                mask.solid[c] = true;
            }
        }
    }

    assemble_axisym_inviscid_source(&mesh, &mut state, Some(&por), Some(&mask), &gas);

    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            if mask.solid[c] {
                assert_eq!(cons_max_abs(state.rhs[c]), 0.0, "solid cell must be skipped");
                continue;
            }
            let r = mesh.cell_centroid(c)[1];
            let eps = por.eps[c];
            let u_intr = state.u[c] * (1.0 / eps);
            let prm = gas.cons_to_prim(&u_intr);
            let expected = ConsVar {
                rho: -(eps * prm.rho * prm.v) / r,
                rho_u: -(eps * prm.rho * prm.u * prm.v) / r,
                rho_v: -(eps * prm.rho * prm.v * prm.v) / r,
                rho_w: 0.0,
                rho_e: -(eps * (u_intr.rho_e + prm.p) * prm.v) / r,
            };
            let diff = cons_diff_max_abs(state.rhs[c], expected) / cons_max_abs(expected).max(1.0);
            assert!(
                diff < 1e-14,
                "cell ({i},{j}) geometric source rel err={diff:.3e} >= 1e-14"
            );
        }
    }

    // Pure-fluid default (por = None) must match eps = 1.0 identically.
    let mut state_pure = new_cfd_state(n_tot);
    let por_one = new_porosity_field(n_tot);
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            state_pure.u[c] = state.u[c] * (1.0 / por.eps[c]);
        }
    }
    let mut state_explicit = clone_cfd_state(&state_pure);
    assemble_axisym_inviscid_source(&mesh, &mut state_pure, None, None, &gas);
    assemble_axisym_inviscid_source(&mesh, &mut state_explicit, Some(&por_one), None, &gas);
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            assert_eq!(
                cons_diff_max_abs(state_pure.rhs[c], state_explicit.rhs[c]),
                0.0
            );
        }
    }
}

#[test]
fn geometric_radial_source_cylindrical_continuity_balance_second_order() {
    let _mpi = mpi_test_guard();
    // Steady constant-density cylindrical radial source flow: u_r(r) = Q / r,
    // rho = const, u_x = 0, p = const on r in [R1, R2].
    // Exact cylindrical continuity: d(rho u_r)/dr + (rho u_r)/r = (1/r) d(r rho u_r)/dr = 0.
    // Combining centred radial flux divergence -(F_{r,+} - F_{r,-})/dr with
    // assemble_axisym_inviscid_source yields O(dr^2) convergence to zero.
    let gas = IdealGas::air();
    let r1 = 0.2;
    let r2 = 1.0;
    let q_src = 2.5;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * gas.r_gas);

    let mut errs = Vec::new();
    for &nr in &[16_usize, 32, 64] {
        let mesh = make_annular_mesh(4, nr, 2, 0.4, r1, r2);
        let n_tot = mesh.n_cells_total();
        let tot = mesh.total_dims();
        let ng = mesh.n_ghost();
        let dr = mesh.spacing(1, 0);

        let mut state = new_cfd_state(n_tot);
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                let r = r1 + ((jr as isize - ng as isize) as f64 + 0.5) * dr;
                let ur = q_src / r;
                let u_c = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, ur, 0.0, p0, t0));
                for ir in 0..tot[0] {
                    state.u[mesh.idx_raw(ir, jr, kr)] = u_c;
                }
            }
        }

        // Centred Cartesian radial mass flux divergence: -(F_{j+1/2} - F_{j-1/2}) / dr
        let [ni, nj, _] = mesh.dims();
        for j in 0..nj {
            let jr = j + ng;
            for i in 0..ni {
                let ir = i + ng;
                let c = mesh.idx_raw(ir, jr, ng);
                let cb = mesh.idx_raw(ir, jr - 1, ng);
                let ct = mesh.idx_raw(ir, jr + 1, ng);
                let f_lo = 0.5 * (state.u[cb].rho_v + state.u[c].rho_v);
                let f_hi = 0.5 * (state.u[c].rho_v + state.u[ct].rho_v);
                state.rhs[c].rho -= (f_hi - f_lo) / dr;
            }
        }

        // Add exact cylindrical geometric source: -rho * u_r / r
        assemble_axisym_inviscid_source(&mesh, &mut state, None, None, &gas);

        let mut l2 = 0.0_f64;
        let mut count = 0_usize;
        for j in 0..nj {
            for i in 0..ni {
                let r_rho = state.rhs[mesh.idx(i, j, 0)].rho;
                l2 += r_rho * r_rho;
                count += 1;
            }
        }
        errs.push((l2 / count as f64).sqrt());
    }

    let order_1 = (errs[0] / errs[1]).log2();
    let order_2 = (errs[1] / errs[2]).log2();
    assert!(
        order_1 > 1.95 && order_2 > 1.98,
        "expected 2nd-order cylindrical continuity balance, got errs={errs:?}, orders=({order_1:.3}, {order_2:.3})"
    );
}

#[test]
fn porous_viscous_cylindrical_poiseuille_and_fourier_machine_exact() {
    let _mpi = mpi_test_guard();
    // Quadratic profiles in r:
    //   u_x(r) = U_0 * (1 - (r/R)^2), u_r = 0
    //   T(r)   = T_0 + dT * (r/R)^2
    // With uniform porosity eps0, constant mu, and exact cylindrical weighting
    // (r_+ F_+ - r_- F_-) / (r_m dr), both momentum diffusion and Fourier heat
    // conduction are exact to machine precision on every cell including j = 0!
    let gas = IdealGas::air();
    let mu0 = 1.8e-3;
    let visc = Viscosity::Constant(mu0);
    let pr = Prandtl::AIR;
    let k0 = thermal_conductivity_pr(mu0, gas.gamma, gas.r_gas, pr);
    let eps0 = 0.62;

    let r_max = 0.08;
    let u0 = 25.0;
    let t0 = 300.0;
    let dt_rad = 120.0;
    let p0 = 101_325.0;

    let mesh = make_axisym_mesh(8, 12, 2, 0.08, r_max);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dy = mesh.spacing(1, 0);

    let mut state = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);
    por.eps.fill(eps0);

    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            let r_hat = r / r_max;
            let ux = u0 * (1.0 - r_hat * r_hat);
            let t = t0 + dt_rad * r_hat * r_hat;
            let rho = p0 / (gas.r_gas * t);
            let u_intr = gas.prim_to_cons(&PrimVar::new(rho, ux, 0.0, 0.0, p0, t));
            for ir in 0..tot[0] {
                state.u[mesh.idx_raw(ir, jr, kr)] = u_intr * eps0;
            }
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_porous_viscous(
        &mesh,
        &mut state,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );

    let expected_mom = -4.0 * eps0 * mu0 * u0 / (r_max * r_max);
    let expected_cond = 4.0 * eps0 * k0 * dt_rad / (r_max * r_max);

    let [ni, nj, _] = mesh.dims();
    let mut max_mom_rel = 0.0_f64;
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let mom_err = (state.rhs[c].rho_u - expected_mom).abs() / expected_mom.abs();
            max_mom_rel = max_mom_rel.max(mom_err);
            assert!(
                state.rhs[c].rho_v.abs() < 1e-12,
                "cell ({i},{j}) radial mom RHS should vanish, got {:.3e}",
                state.rhs[c].rho_v
            );
        }
    }
    assert!(
        max_mom_rel < 1e-12,
        "cylindrical Poiseuille axial momentum rel err={max_mom_rel:.3e} >= 1e-12"
    );

    // Pure radial Fourier heat conduction (u = 0) exact to machine precision.
    state.rhs.fill(ConsVar::ZERO);
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            let r_hat = r / r_max;
            let t = t0 + dt_rad * r_hat * r_hat;
            let rho = p0 / (gas.r_gas * t);
            let u_intr = gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t));
            for ir in 0..tot[0] {
                state.u[mesh.idx_raw(ir, jr, kr)] = u_intr * eps0;
            }
        }
    }
    assemble_axisym_porous_viscous(
        &mesh,
        &mut state,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );

    let mut max_eng_rel = 0.0_f64;
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let eng_err = (state.rhs[c].rho_e - expected_cond).abs() / expected_cond.abs();
            max_eng_rel = max_eng_rel.max(eng_err);
        }
    }
    assert!(
        max_eng_rel < 1e-11,
        "cylindrical Fourier conduction rel err={max_eng_rel:.3e} >= 1e-11"
    );
}

#[test]
fn radial_flows_without_viscous_force_feel_none_in_a_uniform_body() {
    let _mpi = mpi_test_guard();
    // For u_r = a r the radial and the hoop stress are equal; for u_r = b / r they are opposite and fall with
    // 1 / r^2. Both stresses are in balance in any body of uniform porosity, whatever weights them.
    let gas = IdealGas::air();
    let mu = 2.5e-3;
    let (r_out, t, p) = (0.16, 400.0, 101_325.0);
    let mut bufs = AxisymPorousSoaBuffers::default();
    // Largest radial force, relative to that of the hoop stress alone.
    let mut force = |n: usize, r_in: f64, eps: f64, linear: bool, scaling, closure| {
        let mesh = make_annular_mesh(4, n, 2, 0.16, r_in, r_out);
        let mut state = new_cfd_state(mesh.n_cells_total());
        let mut por = new_porosity_field(mesh.n_cells_total());
        por.eps.fill(eps);
        for (c, u) in state.u.iter_mut().enumerate() {
            let r = mesh.cell_centroid(c)[1];
            let speed = if linear { 50.0 * r } else { 0.1 / r };
            *u = gas.prim_to_cons(&PrimVar::new(p / (gas.r_gas * t), 0.0, speed, 0.0, p, t)) * eps;
        }
        let visc = Viscosity::Constant(mu);
        assemble_axisym_tp_viscous_closure(
            &mesh, &mut state, Some(&por), None, None, &gas, &visc, Prandtl::AIR, scaling, closure, &mut bufs,
        );
        let forces = (0..4 * n).map(|k| {
            let c = mesh.idx(k % 4, k / 4, 0);
            let r = mesh.cell_centroid(c)[1];
            let hoop = if linear { 2.0 / 3.0 * mu * 50.0 / r } else { 2.0 * mu * 0.1 / r.powi(3) };
            state.rhs[c].rho_v.abs() / (eps * hoop)
        });
        forces.fold(0.0, f64::max)
    };
    let scalings = [
        Some(ViscousPorosityScaling::FaceEps),
        Some(ViscousPorosityScaling::InterfaceAware),
        Some(ViscousPorosityScaling::Intrinsic),
        None,
    ];
    let mut wrong = Vec::new();
    for scaling in scalings {
        for closure in [None, Some(AxisymInterfaceClosure::default())] {
            // Below and above the porosity where the closure takes a cell for solid.
            for eps in [0.1, 0.8] {
                let case = format!("{scaling:?}, closure {}, porosity {eps}", closure.is_some());
                for r_in in [0.0, 0.04] {
                    let even = force(16, r_in, eps, true, scaling, closure);
                    if even > 1e-9 {
                        wrong.push(format!("{case}, a r from {r_in}: {even:.1e}"));
                    }
                }
                let [coarse, fine] = [32, 64].map(|n| force(n, 0.04, eps, false, scaling, closure));
                if coarse / fine < 3.5 {
                    wrong.push(format!("{case}, b / r: {coarse:.1e}, cells half as wide {fine:.1e}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "a radial force remains:\n{}", wrong.join("\n"));
}

#[test]
fn porous_viscous_2d_axisym_hoop_and_shear_second_order() {
    let _mpi = mpi_test_guard();
    // Smooth 2-D axisymmetric velocity + temperature field with constant mu, k,
    // and uniform porosity eps0 on an annular domain r in [R1, R2]:
    //   ux(x, r) = U0 * sin(kx * x) * cos(kr * r)
    //   ur(x, r) = V0 * cos(kx * x) * sin(kr * r)
    //   T(x, r)  = T0 + dT * sin(kx * x) * sin(kr * r)
    // Verifies 2nd-order convergence of all three non-trivial components
    // (rho_u, rho_v including hoop stress -eps*tau_tt/r, and rho_e including
    // shear work + Fourier conduction) against the exact analytic PDE operator.
    let gas = IdealGas::air();
    let mu0 = 2.5e-3;
    let visc = Viscosity::Constant(mu0);
    let pr = Prandtl::AIR;
    let k0 = thermal_conductivity_pr(mu0, gas.gamma, gas.r_gas, pr);
    let eps0 = 0.72;

    let lx = 0.16;
    let r1 = 0.04;
    let r2 = 0.16;
    let kx = TAU / lx;
    let kr = PI / (r2 - r1);
    let u0 = 18.0;
    let v0 = 9.0;
    let t0 = 400.0;
    let dt_amp = 60.0;
    let p0 = 101_325.0;

    let exact_rhs = |x: f64, r: f64| -> (f64, f64, f64) {
        let sx = (kx * x).sin();
        let cx = (kx * x).cos();
        let sr = (kr * r).sin();
        let cr = (kr * r).cos();

        let ux = u0 * sx * cr;
        let ur = v0 * cx * sr;

        let ux_x = u0 * kx * cx * cr;
        let ux_r = -u0 * kr * sx * sr;
        let ux_xx = -u0 * kx * kx * sx * cr;
        let ux_rr = -u0 * kr * kr * sx * cr;
        let ux_xr = -u0 * kx * kr * cx * sr;

        let ur_x = -v0 * kx * sx * sr;
        let ur_r = v0 * kr * cx * cr;
        let ur_xx = -v0 * kx * kx * cx * sr;
        let ur_rr = -v0 * kr * kr * cx * sr;
        let ur_xr = -v0 * kx * kr * sx * cr;

        let div = ux_x + ur_r + ur / r;
        let div_x = ux_xx + ur_xr + ur_x / r;
        let div_r = ux_xr + ur_rr + ur_r / r - ur / (r * r);

        let tau_xx = 2.0 * mu0 * ux_x - (2.0 / 3.0) * mu0 * div;
        let tau_rr = 2.0 * mu0 * ur_r - (2.0 / 3.0) * mu0 * div;
        let tau_tt = 2.0 * mu0 * (ur / r) - (2.0 / 3.0) * mu0 * div;
        let tau_xr = mu0 * (ux_r + ur_x);

        let d_tau_xx_dx = 2.0 * mu0 * ux_xx - (2.0 / 3.0) * mu0 * div_x;
        let d_tau_xr_dr = mu0 * (ux_rr + ur_xr);
        let d_tau_xr_dx = mu0 * (ux_xr + ur_xx);
        let d_tau_rr_dr = 2.0 * mu0 * ur_rr - (2.0 / 3.0) * mu0 * div_r;

        // Momentum RHS: eps0 * [ d(tau_xx)/dx + (1/r) d(r tau_xr)/dr ]
        let rhs_u = eps0 * (d_tau_xx_dx + d_tau_xr_dr + tau_xr / r);
        // Radial momentum RHS: eps0 * [ d(tau_xr)/dx + (1/r) d(r tau_rr)/dr - tau_tt/r ]
        let rhs_v = eps0 * (d_tau_xr_dx + d_tau_rr_dr + (tau_rr - tau_tt) / r);

        // Energy RHS: eps0 * [ div(tau . u) + k * (T_xx + T_rr + T_r / r) ]
        let shear_work = rhs_u * ux
            + rhs_v * ur
            + eps0 * (tau_xx * ux_x + tau_xr * ux_r + tau_xr * ur_x + tau_rr * ur_r + tau_tt * ur / r);
        let t_r = dt_amp * kr * sx * cr;
        let t_xx = -dt_amp * kx * kx * sx * sr;
        let t_rr = -dt_amp * kr * kr * sx * sr;
        let heat_cond = eps0 * k0 * (t_xx + t_rr + t_r / r);
        let rhs_e = shear_work + heat_cond;

        (rhs_u, rhs_v, rhs_e)
    };

    let mut errs_u = Vec::new();
    let mut errs_v = Vec::new();
    let mut errs_e = Vec::new();
    let mut bufs = AxisymPorousSoaBuffers::default();

    for &n in &[16_usize, 32, 64] {
        let mesh = make_annular_mesh(n, n, 2, lx, r1, r2);
        let n_tot = mesh.n_cells_total();
        let tot = mesh.total_dims();
        let ng = mesh.n_ghost();
        let dx = mesh.spacing(0, 0);
        let dy = mesh.spacing(1, 0);

        let mut state = new_cfd_state(n_tot);
        let mut por = new_porosity_field(n_tot);
        por.eps.fill(eps0);

        for k_idx in 0..tot[2] {
            for jr in 0..tot[1] {
                let r = r1 + ((jr as isize - ng as isize) as f64 + 0.5) * dy;
                for ir in 0..tot[0] {
                    let x = ((ir as isize - ng as isize) as f64 + 0.5) * dx;
                    let ux = u0 * (kx * x).sin() * (kr * r).cos();
                    let ur = v0 * (kx * x).cos() * (kr * r).sin();
                    let t = t0 + dt_amp * (kx * x).sin() * (kr * r).sin();
                    let rho = p0 / (gas.r_gas * t);
                    let u_intr = gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p0, t));
                    state.u[mesh.idx_raw(ir, jr, k_idx)] = u_intr * eps0;
                }
            }
        }

        assemble_axisym_porous_viscous(
            &mesh,
            &mut state,
            Some(&por),
            &gas,
            &visc,
            pr,
            ViscousPorosityScaling::InterfaceAware,
            &mut bufs,
        );

        let [ni, nj, _] = mesh.dims();
        let mut l2_u = 0.0_f64;
        let mut l2_v = 0.0_f64;
        let mut l2_e = 0.0_f64;
        let mut count = 0_usize;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let [x, r, _] = mesh.cell_centroid(c);
                let (eu, ev, ee) = exact_rhs(x, r);
                l2_u += (state.rhs[c].rho_u - eu).powi(2);
                l2_v += (state.rhs[c].rho_v - ev).powi(2);
                l2_e += (state.rhs[c].rho_e - ee).powi(2);
                count += 1;
            }
        }
        errs_u.push((l2_u / count as f64).sqrt());
        errs_v.push((l2_v / count as f64).sqrt());
        errs_e.push((l2_e / count as f64).sqrt());
    }

    for (name, errs) in [("rho_u", &errs_u), ("rho_v", &errs_v), ("rho_e", &errs_e)] {
        let p1 = (errs[0] / errs[1]).log2();
        let p2 = (errs[1] / errs[2]).log2();
        assert!(
            p1 > 1.90 && p2 > 1.95,
            "{name}: expected 2nd-order convergence, got errs={errs:?}, orders=({p1:.3}, {p2:.3})"
        );
    }
}

#[test]
fn interface_aware_jump_conductance_and_cylindrical_conservation() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let mu0 = 1.5e-3;
    let visc = Viscosity::Constant(mu0);
    let pr = Prandtl::AIR;
    let k0 = thermal_conductivity_pr(mu0, gas.gamma, gas.r_gas, pr);

    // 1. Axial porosity jump at i = 4: eps_lo = 1.0, eps_hi = 0.2 -> InterfaceAware f_eps = 1.8.
    let mesh = make_axisym_mesh(8, 6, 2, 0.08, 0.06);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dx = mesh.spacing(0, 0);
    let dy = mesh.spacing(1, 0);

    let mut state = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);
    let grad_t = 500.0; // K/m
    let p0 = 101_325.0;

    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            for ir in 0..tot[0] {
                let x = ((ir as isize - ng as isize) as f64 + 0.5) * dx;
                let c = mesh.idx_raw(ir, jr, kr);
                let eps = if ir < ng + 4 { 1.0 } else { 0.2 };
                let t = 300.0 + grad_t * x;
                let rho = p0 / (gas.r_gas * t);
                por.eps[c] = eps;
                state.u[c] = gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t)) * eps;
            }
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_porous_viscous(
        &mesh,
        &mut state,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );

    // At cell i = 3 (left of jump): fx_lo has f_eps = 1.0, fx_hi has f_eps = 2*1.0 - 0.2 = 1.8.
    // Net energy RHS = (1.8 - 1.0) * k0 * grad_t / dx.
    let expected_left = (1.8 - 1.0) * k0 * grad_t / dx;
    // At cell i = 4 (right of jump): fx_lo has f_eps = 1.8, fx_hi has f_eps = 0.2.
    let expected_right = (0.2 - 1.8) * k0 * grad_t / dx;
    let c_left = mesh.idx(3, 2, 0);
    let c_right = mesh.idx(4, 2, 0);
    assert!(
        (state.rhs[c_left].rho_e - expected_left).abs() / expected_left.abs() < 1e-12,
        "InterfaceAware left jump RHS mismatch"
    );
    assert!(
        (state.rhs[c_right].rho_e - expected_right).abs() / expected_right.abs() < 1e-12,
        "InterfaceAware right jump RHS mismatch"
    );

    // 2. Cylindrical volume-weighted sum Σ r_m Δx Δr RHS_e telescopes to outer x-boundary fluxes:
    //    (f_hi * k0 * grad_t - f_lo * k0 * grad_t) * Σ (r_m Δr) = (0.2 - 1.0) * k0 * grad_t * (R^2 / 2).
    let [ni, nj, _] = mesh.dims();
    let mut sum_e = 0.0_f64;
    for j in 0..nj {
        let r_m = mesh.cell_centroid(mesh.idx(0, j, 0))[1];
        for i in 0..ni {
            sum_e += r_m * dx * dy * state.rhs[mesh.idx(i, j, 0)].rho_e;
        }
    }
    let expected_sum = (0.2 - 1.0) * k0 * grad_t * (0.5 * 0.06 * 0.06);
    assert!(
        (sum_e - expected_sum).abs() / expected_sum.abs() < 1e-12,
        "cylindrical conservation mismatch: sum={sum_e:.12e}, expected={expected_sum:.12e}"
    );
}

#[test]
fn soa_buffers_allocation_free_reuse() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl::AIR;
    let mesh = make_axisym_mesh(12, 10, 2, 0.12, 0.10);
    let n_tot = mesh.n_cells_total();

    let mut state = new_cfd_state(n_tot);
    let por = new_porosity_field(n_tot);
    let u_c = gas.prim_to_cons(&PrimVar::new(1.2, 10.0, 2.0, 0.0, 101_325.0, 300.0));
    state.u.fill(u_c);

    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_porous_viscous(
        &mesh,
        &mut state,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );

    let ptrs_before = [
        bufs.ux.as_ptr() as usize,
        bufs.ur.as_ptr() as usize,
        bufs.temp.as_ptr() as usize,
        bufs.mu.as_ptr() as usize,
        bufs.kappa.as_ptr() as usize,
        bufs.eps.as_ptr() as usize,
        bufs.r_c.as_ptr() as usize,
        bufs.dux_dx.as_ptr() as usize,
        bufs.dux_dr.as_ptr() as usize,
        bufs.dur_dx.as_ptr() as usize,
        bufs.dur_dr.as_ptr() as usize,
        bufs.has_grad.as_ptr() as usize,
        bufs.coord_x.as_ptr() as usize,
        bufs.coord_y.as_ptr() as usize,
    ];
    let cap_before = bufs.ux.capacity();

    for _ in 0..10 {
        state.rhs.fill(ConsVar::ZERO);
        assemble_axisym_porous_viscous(
            &mesh,
            &mut state,
            Some(&por),
            &gas,
            &visc,
            pr,
            ViscousPorosityScaling::InterfaceAware,
            &mut bufs,
        );
    }

    let ptrs_after = [
        bufs.ux.as_ptr() as usize,
        bufs.ur.as_ptr() as usize,
        bufs.temp.as_ptr() as usize,
        bufs.mu.as_ptr() as usize,
        bufs.kappa.as_ptr() as usize,
        bufs.eps.as_ptr() as usize,
        bufs.r_c.as_ptr() as usize,
        bufs.dux_dx.as_ptr() as usize,
        bufs.dux_dr.as_ptr() as usize,
        bufs.dur_dx.as_ptr() as usize,
        bufs.dur_dr.as_ptr() as usize,
        bufs.has_grad.as_ptr() as usize,
        bufs.coord_x.as_ptr() as usize,
        bufs.coord_y.as_ptr() as usize,
    ];
    assert_eq!(ptrs_before, ptrs_after, "SoA buffers must not reallocate");
    assert_eq!(cap_before, bufs.ux.capacity());
    assert_eq!(bufs.len(), n_tot);
    assert!(!bufs.is_empty());
}

#[test]
fn ng2_first_ghost_ring_centred_gradients_exact_across_subdomain_cut() {
    let _mpi = mpi_test_guard();
    // Split a 16x12 mesh in half along x (two 8x12 subdomains) with ng = 2
    // exact halos populated from a non-constant 2-D axisymmetric shear field.
    // With 1st-ghost-ring centred gradients, the subdomain RHS matches the
    // full-mesh RHS to machine precision (< 1e-13) right up to the cut face!
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl::AIR;
    let lx = 0.16;
    let ly = 0.12;
    let ng = 2;

    let eval_state = |x: f64, r: f64| -> (ConsVar, f64) {
        let eps = 0.65 + 0.25 * (TAU * x / lx).sin() * (PI * r / ly).cos();
        let ux = 30.0 + 12.0 * (TAU * x / lx).sin() * (PI * r / ly).cos();
        let ur = 8.0 * (r / ly) * (TAU * x / lx).cos();
        let t = 340.0 + 50.0 * (TAU * x / lx).cos() * (PI * r / ly).sin();
        let p = 101_325.0;
        let rho = p / (gas.r_gas * t);
        let u_intr = gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t));
        (u_intr * eps, eps)
    };

    let populate = |mesh: &UniformMesh, x_lo: f64| -> (CfdState, PorosityField) {
        let n_tot = mesh.n_cells_total();
        let tot = mesh.total_dims();
        let dx = mesh.spacing(0, 0);
        let dy = mesh.spacing(1, 0);
        let mut st = new_cfd_state(n_tot);
        let mut por = new_porosity_field(n_tot);
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                let r = ((jr as isize - ng as isize) as f64 + 0.5) * dy;
                for ir in 0..tot[0] {
                    let x = x_lo + ((ir as isize - ng as isize) as f64 + 0.5) * dx;
                    let c = mesh.idx_raw(ir, jr, kr);
                    let (u_c, eps) = eval_state(x, r);
                    st.u[c] = u_c;
                    por.eps[c] = eps;
                }
            }
        }
        (st, por)
    };

    let full_mesh = make_axisym_mesh(16, 12, ng, lx, ly);
    let left_mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 12,
        nz: 1,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.5 * lx, ly, 0.01],
        ..Default::default()
    });
    let right_mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 12,
        nz: 1,
        ng,
        bounds_lo: [0.5 * lx, 0.0, 0.0],
        bounds_hi: [lx, ly, 0.01],
        ..Default::default()
    });

    let (mut st_full, por_full) = populate(&full_mesh, 0.0);

    // Slice exact cell values from full_mesh into left/right subdomains (matching
    // bit-exact MPI halo exchange without coordinate roundoff differences).
    let slice_from_full = |sub: &UniformMesh, i_offset: usize| -> (CfdState, PorosityField) {
        let n_tot = sub.n_cells_total();
        let tot = sub.total_dims();
        let mut st = new_cfd_state(n_tot);
        let mut por = new_porosity_field(n_tot);
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                for ir in 0..tot[0] {
                    let c_sub = sub.idx_raw(ir, jr, kr);
                    let c_full = full_mesh.idx_raw(ir + i_offset, jr, kr);
                    st.u[c_sub] = st_full.u[c_full];
                    por.eps[c_sub] = por_full.eps[c_full];
                }
            }
        }
        (st, por)
    };
    let (mut st_left, por_left) = slice_from_full(&left_mesh, 0);
    let (mut st_right, por_right) = slice_from_full(&right_mesh, 8);

    let mut bufs_full = AxisymPorousSoaBuffers::default();
    let mut bufs_left = AxisymPorousSoaBuffers::default();
    let mut bufs_right = AxisymPorousSoaBuffers::default();

    assemble_axisym_porous_viscous(
        &full_mesh,
        &mut st_full,
        Some(&por_full),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs_full,
    );
    assemble_axisym_porous_viscous(
        &left_mesh,
        &mut st_left,
        Some(&por_left),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs_left,
    );
    assemble_axisym_porous_viscous(
        &right_mesh,
        &mut st_right,
        Some(&por_right),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs_right,
    );

    // Verify 1st ghost ring has_grad == 1 on the cut side.
    assert_eq!(bufs_left.has_grad[left_mesh.idx_raw(ng + 8, ng + 4, ng)], 1);
    assert_eq!(bufs_right.has_grad[right_mesh.idx_raw(ng - 1, ng + 4, ng)], 1);

    let mut max_rel = 0.0_f64;
    for j in 0..12 {
        for i in 0..8 {
            let cf = full_mesh.idx(i, j, 0);
            let cl = left_mesh.idx(i, j, 0);
            let dl = cons_diff_max_abs(st_full.rhs[cf], st_left.rhs[cl])
                / cons_max_abs(st_full.rhs[cf]).max(1.0);
            max_rel = max_rel.max(dl);

            let cf2 = full_mesh.idx(i + 8, j, 0);
            let cr = right_mesh.idx(i, j, 0);
            let dr = cons_diff_max_abs(st_full.rhs[cf2], st_right.rhs[cr])
                / cons_max_abs(st_full.rhs[cf2]).max(1.0);
            max_rel = max_rel.max(dr);
        }
    }
    assert!(
        max_rel < 1e-13,
        "ng=2 1st-ghost-ring cut invariance error={max_rel:.3e} >= 1e-13"
    );
}

#[test]
fn tp_viscous_ideal_gas_parity_exact() {
    let _mpi = mpi_test_guard();
    let gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let mesh = make_axisym_mesh(12, 10, 2, 0.12, 0.10);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();

    let mut st_ref = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);
    let dx = mesh.spacing(0, 0);
    let dy = mesh.spacing(1, 0);
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            for ir in 0..tot[0] {
                let x = ((ir as isize - ng as isize) as f64 + 0.5) * dx;
                let c = mesh.idx_raw(ir, jr, kr);
                let eps = 0.65 + 0.25 * (TAU * x / 0.12).sin() * (PI * r / 0.10).cos();
                let u_x = 120.0 + 30.0 * (TAU * x / 0.12).cos() * (PI * r / 0.10).cos();
                let u_r = 25.0 * (PI * r / 0.10).sin() * (1.0 + 0.2 * (TAU * x / 0.12).sin());
                let t = 600.0 + 250.0 * (TAU * x / 0.12).sin() + 150.0 * (PI * r / 0.10).cos();
                let rho = 0.45;
                let p = rho * gas.r_gas * t;
                por.eps[c] = eps;
                por.phi[c] = 1.0 - eps;
                st_ref.u[c] = gas.prim_to_cons(&PrimVar::new(rho, u_x, u_r, 0.0, p, t)) * eps;
            }
        }
    }

    for scaling in [
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::FaceEps,
        ViscousPorosityScaling::Intrinsic,
    ] {
        let mut st_old = clone_cfd_state(&st_ref);
        let mut st_tp = clone_cfd_state(&st_ref);
        let mut bufs_old = AxisymPorousSoaBuffers::default();
        let mut bufs_tp = AxisymPorousSoaBuffers::default();

        assemble_axisym_porous_viscous(
            &mesh,
            &mut st_old,
            Some(&por),
            &gas,
            &visc,
            pr,
            scaling,
            &mut bufs_old,
        );
        assemble_axisym_tp_viscous(
            &mesh,
            &mut st_tp,
            Some(&por),
            None,
            &gas,
            &visc,
            pr,
            Some(scaling),
            &mut bufs_tp,
        );

        let mut max_diff = 0.0_f64;
        for j in 0..10 {
            for i in 0..12 {
                let c = mesh.idx(i, j, 0);
                max_diff = max_diff.max(cons_diff_max_abs(st_old.rhs[c], st_tp.rhs[c]));
            }
        }
        assert_eq!(
            max_diff, 0.0,
            "IdealGas parity mismatch for {scaling:?}: max_diff={max_diff:.3e}"
        );
    }
}

#[test]
fn tp_viscous_high_temp_variable_cp_and_sutherland_conduction() {
    let _mpi = mpi_test_guard();
    let tp_gas = ThermallyPerfectGas::air();
    let id_gas = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let mesh = make_axisym_mesh(6, 12, 2, 0.06, 0.12);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dy = mesh.spacing(1, 0);

    let mut st_tp = new_cfd_state(n_tot);
    let mut st_id = new_cfd_state(n_tot);
    let rho = 0.15;
    let t_base = 1600.0;
    let dt_amp = 700.0;
    let r_max = 0.12;

    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            let t = t_base + dt_amp * (r / r_max).powi(2);
            let p_tp = rho * tp_gas.r_gas() * t;
            let p_id = rho * id_gas.r_gas * t;
            let u_tp = tp_gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p_tp, t));
            let u_id = id_gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p_id, t));
            for ir in 0..tot[0] {
                let c = mesh.idx_raw(ir, jr, kr);
                st_tp.u[c] = u_tp;
                st_id.u[c] = u_id;
            }
        }
    }

    let mut bufs_tp = AxisymPorousSoaBuffers::default();
    let mut bufs_id = AxisymPorousSoaBuffers::default();
    assemble_axisym_tp_viscous(
        &mesh,
        &mut st_tp,
        None,
        None,
        &tp_gas,
        &visc,
        pr,
        None,
        &mut bufs_tp,
    );
    assemble_axisym_tp_viscous(
        &mesh,
        &mut st_id,
        None,
        None,
        &id_gas,
        &visc,
        pr,
        None,
        &mut bufs_id,
    );

    // Verify exact discrete cylindrical Fourier conduction with k(T) = mu(T) * cp(T) / Pr.
    let mut max_rel_err = 0.0_f64;
    let mut min_tp_vs_id_ratio = f64::MAX;
    for j in 0..12 {
        let r_m = (j as f64 + 0.5) * dy;
        let r_lo = (r_m - 0.5 * dy).max(0.0);
        let r_hi = r_m + 0.5 * dy;
        let t_c = t_base + dt_amp * (r_m / r_max).powi(2);
        let t_lo = t_base + dt_amp * ((r_m - dy) / r_max).powi(2);
        let t_hi = t_base + dt_amp * ((r_m + dy) / r_max).powi(2);

        let k_at = |t: f64| thermal_conductivity_cp(visc.mu(t), tp_gas.cp(t), pr);
        let q_lo = if r_lo <= 1e-15 {
            0.0
        } else {
            -0.5 * (k_at(t_lo) + k_at(t_c)) * (t_c - t_lo) / dy
        };
        let q_hi = -0.5 * (k_at(t_c) + k_at(t_hi)) * (t_hi - t_c) / dy;
        let expected_rhs_e = (r_hi * (-q_hi) - r_lo * (-q_lo)) / (r_m * dy);

        let c = mesh.idx(3, j, 0);
        let rel = (st_tp.rhs[c].rho_e - expected_rhs_e).abs() / expected_rhs_e.abs().max(1.0);
        max_rel_err = max_rel_err.max(rel);
        assert!(st_tp.rhs[c].rho.abs() < 1e-15);
        assert!(st_tp.rhs[c].rho_u.abs() < 1e-15);
        assert!(st_tp.rhs[c].rho_v.abs() < 1e-15);
        min_tp_vs_id_ratio = min_tp_vs_id_ratio.min(st_tp.rhs[c].rho_e / st_id.rhs[c].rho_e);
    }
    assert!(
        max_rel_err < 1e-12,
        "ThermallyPerfectGas Sutherland Fourier conduction rel_err={max_rel_err:.3e}"
    );
    // At T >= 1600 K, NASA-9 air c_p(T) is > 20% higher than calorically perfect air.
    assert!(
        min_tp_vs_id_ratio > 1.18,
        "expected ThermallyPerfectGas conduction to exceed IdealGas by >18% at 1600-2300 K, got ratio {min_tp_vs_id_ratio:.4}"
    );
}

#[test]
fn tp_viscous_solid_mask_pure_fluid_mode() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl::AIR;
    let mesh = make_axisym_mesh(10, 8, 2, 0.10, 0.08);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();

    let mut st = new_cfd_state(n_tot);
    let mut mask = SolidMask {
        solid: vec![false; n_tot],
    };

    let t_fluid = 1200.0;
    let t_wall = 400.0;
    let rho_f = 0.25;
    let u_fluid = eos.prim_to_cons(&PrimVar::new(
        rho_f,
        50.0,
        0.0,
        0.0,
        rho_f * eos.r_gas() * t_fluid,
        t_fluid,
    ));
    let u_wall_ghost = eos.prim_to_cons(&PrimVar::new(
        rho_f * (t_fluid / t_wall),
        0.0,
        0.0,
        0.0,
        rho_f * eos.r_gas() * t_fluid,
        t_wall,
    ));

    // Mark x >= 0.05 as solid; cells right inside the boundary hold reflected
    // wall state while deep solid cells are left zero-initialized.
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            for ir in 0..tot[0] {
                let c = mesh.idx_raw(ir, jr, kr);
                let i_rel = ir as isize - ng as isize;
                if i_rel >= 5 {
                    mask.solid[c] = true;
                    if i_rel == 5 {
                        st.u[c] = u_wall_ghost;
                    } else {
                        st.u[c] = ConsVar::ZERO;
                    }
                } else {
                    st.u[c] = u_fluid;
                }
            }
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_tp_viscous(
        &mesh,
        &mut st,
        None,
        Some(&mask),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );

    // Every solid owned cell must have identically zero RHS (and finite).
    for j in 0..8 {
        for i in 5..10 {
            let c = mesh.idx(i, j, 0);
            assert_eq!(st.rhs[c].rho, 0.0);
            assert_eq!(st.rhs[c].rho_u, 0.0);
            assert_eq!(st.rhs[c].rho_v, 0.0);
            assert_eq!(st.rhs[c].rho_e, 0.0);
        }
        // Adjacent fluid cell (i = 4) must feel cooling heat flux from the cold wall (i = 5).
        let c_adj = mesh.idx(4, j, 0);
        assert!(st.rhs[c_adj].rho_e.is_finite());
        assert!(
            st.rhs[c_adj].rho_e < 0.0,
            "fluid cell next to cold solid wall should cool, got rhs_e={}",
            st.rhs[c_adj].rho_e
        );
    }
}

#[test]
fn tp_viscous_cfl_dt_scaling_and_stretched_mesh() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);

    // Non-uniform x_edges: fine 0.002 m cell at i = 2, coarser 0.010 m elsewhere.
    let x_edges = vec![0.0, 0.010, 0.020, 0.022, 0.032, 0.042];
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 4,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.042, 0.040, 0.01],
        x_edges: Some(x_edges),
        y_edges: None,
        z_edges: None,
    });
    let n_tot = mesh.n_cells_total();
    let mut st = new_cfd_state(n_tot);
    let mut por = new_porosity_field(n_tot);
    let mut mask = SolidMask {
        solid: vec![false; n_tot],
    };

    let rho = 0.2;
    let t = 2000.0;
    let p = rho * eos.r_gas() * t;
    let u_cell = eos.prim_to_cons(&PrimVar::new(rho, 100.0, 0.0, 0.0, p, t));
    for c in 0..n_tot {
        st.u[c] = u_cell;
        por.eps[c] = 1.0;
    }

    // Set a porous cell at the fine cell (i=2, j=1) with eps = 0.5 -> InterfaceAware scale_e = 2.0.
    let c_fine = mesh.idx(2, 1, 0);
    por.eps[c_fine] = 0.5;
    st.u[c_fine] = u_cell * 0.5;

    // Set a solid cell at (i=0, j=0) with very low density/high T that MUST be ignored by SolidMask.
    let c_solid = mesh.idx(0, 0, 0);
    mask.solid[c_solid] = true;
    st.u[c_solid] = eos.prim_to_cons(&PrimVar::new(1e-4, 0.0, 0.0, 0.0, 1e-4 * eos.r_gas() * 4000.0, 4000.0));

    let cfg_ia = AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.3);
    let dt_ia = axisym_tp_viscous_cfl_dt(
        &mesh,
        &st,
        Some(&por),
        Some(&mask),
        &eos,
        &visc,
        pr,
        &cfg_ia,
    );

    let mu = visc.mu(t);
    let gamma = eos.gamma(t);
    let h_min = 0.002_f64;
    let nu_eff_expected = 2.0 * (mu / rho) * (gamma / pr.0).max(4.0 / 3.0);
    let dt_expected = 0.3 * 0.25 * h_min * h_min / nu_eff_expected;
    assert!(
        (dt_ia - dt_expected).abs() / dt_expected < 1e-13,
        "dt_ia={dt_ia:.12e} vs expected={dt_expected:.12e}"
    );

    // Pure-fluid mode (scaling = None) drops scale_e from 2.0 -> 1.0, doubling dt.
    let cfg_pf = AxisymViscousConfig::pure_fluid(0.3);
    let dt_pf = axisym_tp_viscous_cfl_dt(
        &mesh,
        &st,
        Some(&por),
        Some(&mask),
        &eos,
        &visc,
        pr,
        &cfg_pf,
    );
    assert!((dt_pf / dt_ia - 2.0).abs() < 1e-13);

    // Low-Prandtl conduction-dominated scaling: dt scales linearly with Pr.
    let dt_low_pr = axisym_tp_viscous_cfl_dt(
        &mesh,
        &st,
        Some(&por),
        Some(&mask),
        &eos,
        &visc,
        Prandtl(0.05),
        &cfg_pf,
    );
    let expected_pr_ratio = (gamma / 0.05) / (gamma / pr.0).max(4.0 / 3.0);
    assert!((dt_pf / dt_low_pr - expected_pr_ratio).abs() / expected_pr_ratio < 1e-13);
}

#[test]
fn tp_viscous_plugin_end_to_end_rk3_freestream_and_cfl() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let rho_inf = 0.12;
    let u_inf = 300.0;
    let t_inf = 1800.0;
    let p_inf = rho_inf * eos.r_gas() * t_inf;
    let u_quiescent = eos.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));
    let u_moving = eos.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));

    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.12, 0.08, 0.01],
        ..Default::default()
    };

    // Case A: quiescent high-T gas over discontinuous porosity jump.
    // Case B: moving high-T axial stream over uniform porous medium.
    for (label, u_intr, varying_eps) in [
        ("quiescent_varying_eps", u_quiescent, true),
        ("moving_uniform_eps", u_moving, false),
    ] {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let eps_fn = move |x: Vec3| -> f64 {
            if varying_eps && x[0] > 0.04 && x[0] < 0.08 && x[1] < 0.04 {
                0.45
            } else if varying_eps {
                1.0
            } else {
                0.65
            }
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| u_intr * eps_fn(x)))
        .add_plugins(ThermallyPerfectGasPlugin::air())
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
            AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.3),
        ));
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));

        app.prepare();
        app.run();

        // Capture SoA buffer pointer/capacity after step 1 and verify zero reallocation across steps 2..=5.
        let (ptr_ux_1, cap_ux_1) = {
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            assert!(!bufs.is_empty());
            (bufs.ux.as_ptr(), bufs.ux.capacity())
        };
        let dt_1 = app.get_resource_ref::<SolverState>().unwrap().dt;
        assert!(dt_1 > 0.0 && dt_1.is_finite());

        for _ in 0..4 {
            app.run();
        }

        {
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            assert_eq!(bufs.ux.as_ptr(), ptr_ux_1, "{label}: SoA buffer reallocated!");
            assert_eq!(bufs.ux.capacity(), cap_ux_1);
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let [ni, nj, _] = mesh.dims();
        let mut max_rel_err = 0.0_f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let expected = u_intr * por.eps[c];
                let err = cons_diff_max_abs(st.u[c], expected) / cons_max_abs(expected).max(1.0);
                max_rel_err = max_rel_err.max(err);
            }
        }
        assert!(
            max_rel_err < 1e-12,
            "{label}: ThermallyPerfectGas RK3 free-stream error={max_rel_err:.3e}"
        );
    }
}

/// Build geometrically clustered 1-D edges on `[0, len]` with fine spacing near
/// `len` (wall clustering ratio `ratio = dy_core / dy_wall >= 1`).
fn stretched_wall_edges(n: usize, len: f64, ratio: f64) -> Vec<f64> {
    assert!(n >= 2);
    let q = ratio.powf(1.0 / ((n - 1) as f64));
    // Raw widths decreasing from index 0 (core) to n-1 (wall): w_j = q^(n-1-j).
    let mut raw = Vec::with_capacity(n);
    let mut sum = 0.0;
    for j in 0..n {
        let w = q.powi((n - 1 - j) as i32);
        raw.push(w);
        sum += w;
    }
    let mut edges = Vec::with_capacity(n + 1);
    edges.push(0.0);
    let mut acc = 0.0;
    for (j, w) in raw.into_iter().enumerate() {
        acc += len * (w / sum);
        edges.push(if j + 1 == n { len } else { acc });
    }
    edges
}

#[test]
fn lts_soa_buffers_allocation_free_and_freestream_preservation() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let rho_inf = 0.15;
    let u_inf = 250.0;
    let t_inf = 1500.0;
    let p_inf = rho_inf * eos.r_gas() * t_inf;
    let u_quiescent = eos.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));
    let u_moving = eos.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));

    let x_edges = stretched_wall_edges(10, 0.05, 8.0);
    let y_edges = stretched_wall_edges(10, 0.04, 10.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 10,
        ny: 10,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.05, 0.04, 0.01],
        x_edges: Some(x_edges),
        y_edges: Some(y_edges),
        z_edges: None,
    };

    for (label, u_intr, varying_eps) in [
        ("lts_quiescent_varying_eps", u_quiescent, true),
        ("lts_moving_uniform_eps", u_moving, false),
    ] {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let eps_fn = move |x: Vec3| -> f64 {
            if varying_eps && x[0] > 0.015 && x[0] < 0.035 && x[1] < 0.02 {
                0.35
            } else if varying_eps {
                1.0
            } else {
                0.70
            }
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| u_intr * eps_fn(x)))
        .add_plugins(ThermallyPerfectGasPlugin::air())
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                ViscousPorosityScaling::InterfaceAware,
                0.35,
            ))
            .with_lts(AxisymLtsConfig::new(50.0)),
        );
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));

        app.prepare();
        app.run();

        let (ptr_ux, cap_ux, ptr_lts, cap_lts, ratio_1) = {
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            assert!(!bufs.is_empty());
            assert_eq!(bufs.lts_scale.len(), bufs.len());
            (
                bufs.ux.as_ptr(),
                bufs.ux.capacity(),
                bufs.lts_scale.as_ptr(),
                bufs.lts_scale.capacity(),
                bufs.lts_max_ratio,
            )
        };
        assert!(
            ratio_1 > 2.0,
            "{label}: stretched mesh should produce lts_max_ratio > 2, got {ratio_1:.3}"
        );

        // 3 calls to app.run() = 1 full RK3 step; run 10 full RK3 steps (30 stages).
        for _ in 0..29 {
            app.run();
        }

        {
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            assert_eq!(bufs.ux.as_ptr(), ptr_ux, "{label}: ux buffer reallocated");
            assert_eq!(bufs.ux.capacity(), cap_ux);
            assert_eq!(
                bufs.lts_scale.as_ptr(),
                ptr_lts,
                "{label}: lts_scale buffer reallocated"
            );
            assert_eq!(bufs.lts_scale.capacity(), cap_lts);
            assert_eq!(bufs.lts_step_count, 10);
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let [ni, nj, _] = mesh.dims();
        let mut max_rel_err = 0.0_f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let expected = u_intr * por.eps[c];
                let err = cons_diff_max_abs(st.u[c], expected) / cons_max_abs(expected).max(1.0);
                max_rel_err = max_rel_err.max(err);
            }
        }
        assert!(
            max_rel_err < 1e-12,
            "{label}: LTS RK3 free-stream error={max_rel_err:.3e}"
        );
    }
}

#[test]
fn lts_cfl_ramp_monotone_schedule() {
    let _mpi = mpi_test_guard();
    let cfg = AxisymLtsConfig::new(50.0).with_cfl_ramp(10, 0.2);
    assert!((cfg.ramp_factor(0) - 0.2).abs() < 1e-15);
    assert!((cfg.ramp_factor(5) - 0.6).abs() < 1e-15);
    assert!((cfg.ramp_factor(10) - 1.0).abs() < 1e-15);
    assert!((cfg.ramp_factor(25) - 1.0).abs() < 1e-15);

    let no_ramp = AxisymLtsConfig::default();
    assert!((no_ramp.ramp_factor(0) - 1.0).abs() < 1e-15);
}

#[test]
fn lts_stretched_grid_viscous_porous_steady_state_acceleration() {
    let _mpi = mpi_test_guard();
    // Radially stretched axisymmetric cylindrical channel [0, Lx] x [0, R]
    // clustered 15x near the stationary isothermal outer wall r = R.
    // Driven by a uniform axial body force f_x so the exact steady-state
    // viscous velocity profile is cylindrical Poiseuille:
    //   u_x(r) = (f_x / (4 * mu)) * (R^2 - r^2).
    let gas = IdealGas::air();
    let mu_const = 5.0e-2; // elevated viscosity so viscous diffusion dominates wall dt ~ h^2 / nu
    let rho0 = 1.0;
    let t_wall = 300.0;
    let p0 = rho0 * gas.r_gas * t_wall;
    let r_pipe = 0.01;
    let lx = 0.01;
    let eps_unif = 0.8;
    let u_peak_target = 1.0; // low-Mach laminar flow (M ~ 0.003)
    let f_x = 4.0 * mu_const * u_peak_target / (r_pipe * r_pipe);

    let y_edges = stretched_wall_edges(16, r_pipe, 15.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_pipe, 0.01],
        x_edges: None,
        y_edges: Some(y_edges),
        z_edges: None,
    };

    #[derive(Clone, Copy)]
    struct AxialForce(f64);

    fn axial_force_system(
        mesh: grass_scheduler::Res<UniformMesh>,
        reg: grass_scheduler::Res<FieldRegistry>,
        force: grass_scheduler::Res<AxialForce>,
    ) {
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let [ni, nj, nk] = mesh.dims();
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, k);
                    let e = por.eps[c];
                    let u = st.u[c];
                    let ux = if u.rho > 1e-30 { u.rho_u / u.rho } else { 0.0 };
                    st.rhs[c].rho_u += e * force.0;
                    st.rhs[c].rho_e += e * force.0 * ux;
                }
            }
        }
    }

    let run_case = |enable_lts: bool, n_steps: usize| -> (f64, f64, f64, Vec<(f64, f64)>) {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_wall));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let u_init = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_wall)) * eps_unif;
        let lts_cfg = if enable_lts {
            AxisymLtsConfig::new(200.0)
                .with_cfl_inv(0.4)
                .with_cfl_visc(0.4)
        } else {
            AxisymLtsConfig::disabled()
                .with_cfl_inv(0.4)
                .with_cfl_visc(0.4)
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| u_init))
        .add_plugins(PorosityPlugin::prescribed(move |_x: Vec3| eps_unif))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                ViscousPorosityScaling::FaceEps,
                0.4,
            ))
            .with_lts(lts_cfg),
        );
        app.add_resource(Viscosity::Constant(mu_const));
        app.add_resource(Prandtl::AIR);
        app.add_resource(AxialForce(f_x));
        app.add_update_system(axial_force_system, field_core::MeshScheduleSet::PostFlux);

        app.prepare();
        app.run();
        let rhs_0 = app
            .get_resource_ref::<AxisymPorousSoaBuffers>()
            .unwrap()
            .lts_rhs_l2;
        // 3 calls to app.run() = 1 full RK3 step.
        for _ in 1..(3 * n_steps) {
            app.run();
        }
        let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
        let rhs_end = bufs.lts_rhs_l2;
        let max_ratio = bufs.lts_max_ratio;

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let [_, nj, _] = mesh.dims();
        let mut profile = Vec::with_capacity(nj);
        for j in 0..nj {
            let c = mesh.idx(0, j, 0);
            let r = mesh.cell_centroid(c)[1];
            let ux = st.u[c].rho_u / st.u[c].rho;
            assert!(ux.is_finite() && st.u[c].rho > 0.0);
            profile.push((r, ux));
        }
        (rhs_0, rhs_end, max_ratio, profile)
    };

    let n_steps = 4500;
    let (rhs0_lts, rhs_lts, ratio_lts, prof_lts) = run_case(true, n_steps);
    let (rhs0_glob, rhs_glob, ratio_glob, prof_glob) = run_case(false, n_steps);

    assert!(
        (rhs0_lts - rhs0_glob).abs() / rhs0_glob.max(1e-30) < 1e-12,
        "step-0 unscaled residual must match between LTS and global: {rhs0_lts:.6e} vs {rhs0_glob:.6e}"
    );
    assert!(
        (ratio_glob - 1.0).abs() < 1e-14,
        "global mode must have ratio == 1.0, got {ratio_glob}"
    );
    assert!(
        ratio_lts > 10.0,
        "stretched fine-wall mesh should yield lts_max_ratio > 10, got {ratio_lts:.2}"
    );
    let rel_lts = rhs_lts / rhs0_lts.max(1e-30);
    let rel_glob = rhs_glob / rhs0_glob.max(1e-30);
    assert!(
        rel_lts < 2e-2,
        "LTS should converge strongly in {n_steps} RK3 steps: rel_lts={rel_lts:.3e}, rel_glob={rel_glob:.3e}"
    );
    assert!(
        rel_lts < 0.02 * rel_glob,
        "LTS should achieve >50x lower residual than global explicit dt at equal steps: rel_lts={rel_lts:.3e} vs rel_glob={rel_glob:.3e}"
    );

    // Check LTS steady-state profile against analytic cylindrical Poiseuille solution
    // and verify global explicit dt has barely developed at the same step count.
    let mut max_profile_err_lts = 0.0_f64;
    let mut max_profile_err_glob = 0.0_f64;
    for (&(r, ux_lts), &(_, ux_glob)) in prof_lts.iter().zip(prof_glob.iter()) {
        let ux_exact = u_peak_target * (1.0 - (r / r_pipe).powi(2));
        max_profile_err_lts = max_profile_err_lts.max((ux_lts - ux_exact).abs() / u_peak_target);
        max_profile_err_glob =
            max_profile_err_glob.max((ux_glob - ux_exact).abs() / u_peak_target);
    }
    assert!(
        max_profile_err_lts < 0.03,
        "LTS steady-state Poiseuille max_profile_err={max_profile_err_lts:.4e} (global={max_profile_err_glob:.4e}, rel_lts={rel_lts:.3e})"
    );
    assert!(
        max_profile_err_lts < 0.2 * max_profile_err_glob,
        "LTS should converge far closer to exact Poiseuille than global dt: lts={max_profile_err_lts:.4e} vs glob={max_profile_err_glob:.4e}"
    );
}

#[test]
fn lts_impermeable_limit_porous_interface_steady_state() {
    let _mpi = mpi_test_guard();
    // Axisymmetric channel with an impermeable-limit outer porous shell
    // (eps = 0.01 for r > 0.7 R, eps = 1.0 for r <= 0.7 R) under both
    // InterfaceAware and FaceEps scaling with ThermallyPerfectGas + Sutherland.
    // The sharp 1/eps_min diffusive jump at the interface crushes global explicit
    // dt by ~50-200x, whereas LTS keeps the interface cells stable at their local
    // dt while advancing the fluid core at full speed.
    let eos = ThermallyPerfectGas::air();
    let rho0 = 0.25;
    let t_wall = 400.0;
    let t_core_init = 700.0;
    let p0 = rho0 * eos.r_gas() * t_wall;
    let r_pipe = 0.02;
    let r_if = 0.7 * r_pipe;

    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.02, r_pipe, 0.01],
        ..Default::default()
    };

    for scaling in [
        ViscousPorosityScaling::InterfaceAware,
        ViscousPorosityScaling::FaceEps,
    ] {
        let run_case = |enable_lts: bool, n_steps: usize| -> (f64, f64, f64) {
            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, SlipWall);
            bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_wall));
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            let eps_fn = move |x: Vec3| -> f64 {
                if x[1] > r_if {
                    0.01
                } else {
                    1.0
                }
            };
            let eos_init = ThermallyPerfectGas::air();
            let init_fn = move |x: Vec3| -> ConsVar {
                let e = eps_fn(x);
                let frac = (1.0 - (x[1] / r_pipe).powi(2)).max(0.0);
                let t = t_wall + (t_core_init - t_wall) * frac;
                let rho = p0 / (eos_init.r_gas() * t);
                eos_init.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t)) * e
            };

            let lts_cfg = if enable_lts {
                AxisymLtsConfig::new(200.0)
                    .with_cfl_inv(0.35)
                    .with_cfl_visc(0.35)
            } else {
                AxisymLtsConfig::disabled()
                    .with_cfl_inv(0.35)
                    .with_cfl_visc(0.35)
            };

            let mut app = App::new();
            app.add_plugins(FieldDefaultPlugins {
                mesh: mesh_cfg.clone(),
            })
            .add_plugins(ThermallyPerfectGasPlugin::air())
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                    scaling, 0.35,
                ))
                .with_lts(lts_cfg),
            );
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));

            app.prepare();
            app.run();
            let rhs_0 = app
                .get_resource_ref::<AxisymPorousSoaBuffers>()
                .unwrap()
                .lts_rhs_l2;
            // 3 calls to app.run() = 1 full RK3 step.
            for _ in 1..(3 * n_steps) {
                app.run();
            }

            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let [ni, nj, _] = mesh.dims();
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, 0);
                    let u_intr = st.u[c] * (1.0 / por.eps[c]);
                    let prm = eos.cons_to_prim(&u_intr);
                    assert!(
                        prm.rho > 0.0 && prm.rho.is_finite() && prm.t > 0.0 && prm.t.is_finite(),
                        "{scaling:?} enable_lts={enable_lts}: non-physical state at ({i},{j}): {prm:?}"
                    );
                }
            }

            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            (rhs_0, bufs.lts_rhs_l2, bufs.lts_max_ratio)
        };

        let n_steps = 800;
        let (rhs0_lts, rhs_lts, ratio_lts) = run_case(true, n_steps);
        let (rhs0_glob, rhs_glob, _) = run_case(false, n_steps);

        assert!(
            ratio_lts > 10.0,
            "{scaling:?}: impermeable-limit interface should yield lts_max_ratio > 10, got {ratio_lts:.2}"
        );
        let rel_lts = rhs_lts / rhs0_lts.max(1e-30);
        let rel_glob = rhs_glob / rhs0_glob.max(1e-30);
        assert!(
            rel_lts < 0.25 * rel_glob,
            "{scaling:?}: LTS should converge much faster than global explicit dt in impermeable limit: rel_lts={rel_lts:.3e} vs rel_glob={rel_glob:.3e}"
        );
    }
}

#[test]
fn lts_pure_fluid_solid_mask_impermeable_steady_state() {
    let _mpi = mpi_test_guard();
    // Stretched radial mesh in pure-fluid mode (scaling = None) with SolidMask
    // flagging an inner solid core (r < 0.25 R) while the outer fluid annulus
    // is clustered 12x toward the isothermal outer wall r = R. Verifies solid
    // cells remain untouched while fluid cells accelerate under LTS.
    let gas = IdealGas::air();
    let mu_const = 4.0e-2;
    let rho0 = 1.0;
    let t_wall = 300.0;
    let t_core = 450.0;
    let p0 = rho0 * gas.r_gas * t_wall;
    let r_max = 0.01;
    let r_solid = 0.25 * r_max;

    let y_edges = stretched_wall_edges(16, r_max, 12.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.01, r_max, 0.01],
        x_edges: None,
        y_edges: Some(y_edges),
        z_edges: None,
    };

    let run_case = |enable_lts: bool, n_steps: usize| -> (f64, f64, f64, bool) {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_wall));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let u_solid = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_wall));
        let init_fn = move |x: Vec3| -> ConsVar {
            if x[1] < r_solid {
                u_solid
            } else {
                let frac = ((r_max - x[1]) / (r_max - r_solid)).clamp(0.0, 1.0);
                let t = t_wall + (t_core - t_wall) * frac;
                let rho = p0 / (gas.r_gas * t);
                gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t))
            }
        };

        let lts_cfg = if enable_lts {
            AxisymLtsConfig::new(150.0)
                .with_cfl_inv(0.35)
                .with_cfl_visc(0.35)
        } else {
            AxisymLtsConfig::disabled()
                .with_cfl_inv(0.35)
                .with_cfl_visc(0.35)
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(cfd_boundary::StructuredBoundaryPlugin::<UniformMesh>::new(
            bcs,
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(cfd_solver::FluxPlugin::<UniformMesh>::hllc())
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::pure_fluid(
                0.35,
            ))
            .with_lts(lts_cfg),
        );
        app.add_resource(Viscosity::Constant(mu_const));
        app.add_resource(Prandtl::AIR);

        #[derive(Clone, Copy)]
        struct SolidRadiusThreshold(f64);

        fn setup_radial_solid_mask(
            mesh: grass_scheduler::Res<UniformMesh>,
            mut reg: grass_scheduler::ResMut<FieldRegistry>,
            thresh: grass_scheduler::Res<SolidRadiusThreshold>,
        ) {
            let n_tot = mesh.n_cells_total();
            let mut solid = vec![false; n_tot];
            let [ni, nj, nk] = mesh.dims();
            for k in 0..nk {
                for j in 0..nj {
                    for i in 0..ni {
                        let c = mesh.idx(i, j, k);
                        if mesh.cell_centroid(c)[1] < thresh.0 {
                            solid[c] = true;
                        }
                    }
                }
            }
            reg.register(SolidMask { solid });
        }

        app.add_resource(SolidRadiusThreshold(r_solid));
        app.add_setup_system(setup_radial_solid_mask, ScheduleSetupSet::PostSetup);
        app.prepare();

        app.run();
        let rhs_0 = app
            .get_resource_ref::<AxisymPorousSoaBuffers>()
            .unwrap()
            .lts_rhs_l2;
        for _ in 1..(3 * n_steps) {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mask = reg.expect::<SolidMask>("SolidMask");
        let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
        let [ni, nj, _] = mesh.dims();
        let mut solid_scales_unit = true;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                if mask.solid[c] && (bufs.lts_scale[c] - 1.0).abs() > 1e-15 {
                    solid_scales_unit = false;
                }
            }
        }
        (rhs_0, bufs.lts_rhs_l2, bufs.lts_max_ratio, solid_scales_unit)
    };

    let n_steps = 400;
    let (rhs0_lts, rhs_lts, ratio_lts, solid_ok) = run_case(true, n_steps);
    let (rhs0_glob, rhs_glob, _, _) = run_case(false, n_steps);

    assert!(solid_ok, "SolidMask cells must keep lts_scale == 1.0");
    assert!(
        ratio_lts > 5.0,
        "stretched pure-fluid mesh should yield lts_max_ratio > 5, got {ratio_lts:.2}"
    );
    let rel_lts = rhs_lts / rhs0_lts.max(1e-30);
    let rel_glob = rhs_glob / rhs0_glob.max(1e-30);
    assert!(
        rel_lts < 0.2 * rel_glob,
        "pure-fluid LTS should converge much faster than global explicit dt: rel_lts={rel_lts:.3e} vs rel_glob={rel_glob:.3e}"
    );
}

#[test]
fn lts_clamp_porous_cells_config_and_threshold_unit() {
    let _mpi = mpi_test_guard();
    // Verify opt-in defaults and builder ergonomics (zero behavior change by default).
    let def = AxisymLtsConfig::default();
    assert!(!def.clamp_porous_cells);
    assert_eq!(def.porous_phi_threshold, 0.0);

    let enabled = AxisymLtsConfig::new(50.0).with_clamp_porous_cells(true);
    assert!(enabled.clamp_porous_cells);
    assert_eq!(enabled.porous_phi_threshold, 0.0);

    let with_thresh = AxisymLtsConfig::new(50.0)
        .with_clamp_porous_cells(true)
        .with_porous_phi_threshold(1e-3);
    assert!(with_thresh.clamp_porous_cells);
    assert!((with_thresh.porous_phi_threshold - 1e-3).abs() < 1e-15);

    let above = AxisymLtsConfig::new(50.0).with_clamp_porous_above(0.05);
    assert!(above.clamp_porous_cells);
    assert!((above.porous_phi_threshold - 0.05).abs() < 1e-15);

    let clamped_neg = AxisymLtsConfig::new(50.0).with_clamp_porous_above(-0.5);
    assert_eq!(clamped_neg.porous_phi_threshold, 0.0);

    // Direct unit test of clamp_axisym_lts_porous_scales with mixed pure-fluid,
    // tiny-tail, and porous cells.
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 3,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.03, 0.01],
        ..Default::default()
    });
    let n_tot = mesh.n_cells_total();
    let [ni, nj, _] = mesh.dims();
    let ng = mesh.n_ghost();

    let mut por = PorosityField::default();
    por.reset_pure_gas(n_tot);
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let phi = match j {
                0 => 0.35,  // strongly porous
                1 => 1e-4,  // low-phi tail
                _ => 0.0,   // pure fluid
            };
            por.phi[c] = phi;
            por.eps[c] = 1.0 - phi;
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::with_capacity(n_tot, ni + 2 * ng, nj + 2 * ng);
    let init_scales = |b: &mut AxisymPorousSoaBuffers| {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                b.lts_scale[c] = match j {
                    0 => 25.0,
                    1 => 18.0,
                    _ => 12.0 + i as f64,
                };
            }
        }
    };

    // Threshold = 0.0: clamps both j=0 (phi=0.35) and j=1 (phi=1e-4); j=2 stays untouched.
    init_scales(&mut bufs);
    let ptr_before = bufs.lts_scale.as_ptr();
    let max_r0 = clamp_axisym_lts_porous_scales(&mesh, &por, None, 0.0, &mut bufs);
    assert_eq!(
        bufs.lts_scale.as_ptr(),
        ptr_before,
        "clamp_axisym_lts_porous_scales must not reallocate"
    );
    assert!((max_r0 - 15.0).abs() < 1e-14, "expected max pure-fluid scale 15.0, got {max_r0}");
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let expected = if j < 2 { 1.0 } else { 12.0 + i as f64 };
            assert!(
                (bufs.lts_scale[c] - expected).abs() < 1e-14,
                "thresh=0.0 cell ({i},{j}): expected {expected}, got {}",
                bufs.lts_scale[c]
            );
        }
    }

    // Threshold = 1e-2: clamps only j=0 (phi=0.35); j=1 (phi=1e-4) and j=2 stay untouched.
    init_scales(&mut bufs);
    let max_r1 = clamp_axisym_lts_porous_scales(&mesh, &por, None, 1e-2, &mut bufs);
    assert!((max_r1 - 18.0).abs() < 1e-14, "expected max scale 18.0, got {max_r1}");
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let expected = match j {
                0 => 1.0,
                1 => 18.0,
                _ => 12.0 + i as f64,
            };
            assert!(
                (bufs.lts_scale[c] - expected).abs() < 1e-14,
                "thresh=1e-2 cell ({i},{j}): expected {expected}, got {}",
                bufs.lts_scale[c]
            );
        }
    }
}

#[test]
fn lts_clamp_porous_cells_stiff_cell_exact_drag_no_overshoot() {
    let _mpi = mpi_test_guard();
    // Stretched 2-D axisymmetric channel [0, Lx] x [0, R] clustered 15x near the
    // pure-fluid outer wall r = R (so pure-fluid cells have fine spacing and set
    // dt_min), with a coarser stationary porous core (r < 0.45 R, phi > 0) where
    // pre-clamp lts_scale >> 1.
    //
    // With stiff CellExactPointImplicit drag (K = 1e-12, stationary u_s = 0,
    // initial gas u_x = 10 m/s):
    // - Without clamp_porous_cells, lts_scale >> 1 amplifies the cell-exact drag
    //   RHS past -(u_x - u_s), causing severe velocity overshoot / sign reversal.
    // - With clamp_porous_cells = true, every phi > 0 cell is clamped to
    //   lts_scale == 1.0 before AXISYM_LTS_PRE_UPDATE_LABEL so u_x decays smoothly
    //   without overshoot, while pure-fluid cells march at full local CFL
    //   (lts_max_ratio > 5.0).
    let gas = IdealGas::air();
    let rho0 = 1.0;
    let t0 = 300.0;
    let p0 = rho0 * gas.r_gas * t0;
    let ux_init = 10.0;
    let lx = 0.04;
    let r_pipe = 0.02;
    let r_porous = 0.45 * r_pipe;
    let lz = 0.01;
    let mu_const = 1.85e-5;

    let y_edges = stretched_wall_edges(16, r_pipe, 15.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_pipe, lz],
        x_edges: None,
        y_edges: Some(y_edges.clone()),
        z_edges: None,
    };

    // Place one stationary PD point at the centroid of every porous-core cell (r < r_porous).
    let dx = lx / 4.0;
    let mut pts = Vec::new();
    for j in 0..16 {
        let rc = 0.5 * (y_edges[j] + y_edges[j + 1]);
        if rc < r_porous {
            let dy = y_edges[j + 1] - y_edges[j];
            let vol = 0.35 * dx * dy * lz;
            for i in 0..4 {
                let xc = (i as f64 + 0.5) * dx;
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [xc, rc, 0.5 * lz],
                    vel: [0.0, 0.0, 0.0],
                    volume: vol,
                });
            }
        }
    }

    let run_case = |clamp_porous: bool| -> (f64, f64, f64, bool, bool) {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t0));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let u_intr = gas.prim_to_cons(&PrimVar::new(rho0, ux_init, 0.0, 0.0, p0, t0));
        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::NearestCell,
            eps_min: 0.05,
            wrap: BoundaryWrap::default(),
        };
        let drag_cfg = DragConfig {
            viscosity: mu_const,
            include_pressure_grad: false,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::CellExactPointImplicit,
        };
        let perm_law = PermeabilityLaw::Constant {
            permeability: 1e-12,
            forchheimer: 0.0,
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| u_intr))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(DarcyForchheimerPlugin::uniform(drag_cfg, perm_law))
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                ViscousPorosityScaling::FaceEps,
                0.35,
            ))
            .with_lts(
                AxisymLtsConfig::new(100.0)
                    .with_cfl_inv(0.35)
                    .with_cfl_visc(0.35)
                    .with_clamp_porous_cells(clamp_porous),
            ),
        );
        app.add_resource(Viscosity::Constant(mu_const));
        app.add_resource(Prandtl::AIR);
        app.add_resource(por_cfg);
        app.add_resource(PeriPointSet {
            points: pts.clone(),
        });
        app.add_resource(DepositionStats::default());
        app.add_resource(PorosityRateTracker::default());
        app.add_update_system(deposit_points_system, field_core::MeshScheduleSet::PreHalo);
        if !clamp_porous {
            record_unusable_states(&mut app);
        }
        app.prepare();

        // Rescale initial conserved state to match deposited porosity so intrinsic state is uniform.
        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por = reg.expect_mut::<PorosityField>("PorosityField");
            deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
            let mut st = reg.expect_mut::<CfdState>("CfdState");
            for c in 0..mesh.n_cells_total() {
                st.u[c] = u_intr * por.eps[c];
            }
        }

        let mut min_porous_ux = f64::MAX;
        let mut all_finite = true;
        let mut porous_clamped = true;
        let mut max_pure_fluid_scale = 1.0_f64;

        // Run 4 full RK3 steps (12 stages).
        for _ in 0..(3 * 4) {
            app.run();
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            let [ni, nj, _] = mesh.dims();
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, 0);
                    let u = st.u[c];
                    if !u.rho.is_finite()
                        || u.rho <= 0.0
                        || !u.rho_u.is_finite()
                        || !u.rho_e.is_finite()
                    {
                        all_finite = false;
                        continue;
                    }
                    if por.phi[c] > 0.0 {
                        let ux = u.rho_u / u.rho;
                        min_porous_ux = min_porous_ux.min(ux);
                        if (bufs.lts_scale[c] - 1.0).abs() > 1e-14 {
                            porous_clamped = false;
                        }
                    } else {
                        max_pure_fluid_scale = max_pure_fluid_scale.max(bufs.lts_scale[c]);
                    }
                }
            }
        }
        all_finite &= unusable_state(&app).is_none();
        let max_ratio = app
            .get_resource_ref::<AxisymPorousSoaBuffers>()
            .unwrap()
            .lts_max_ratio;
        (
            min_porous_ux,
            max_pure_fluid_scale,
            max_ratio,
            all_finite,
            porous_clamped,
        )
    };

    let (min_ux_clamped, pure_scale_clamped, max_ratio_clamped, finite_clamped, all_clamped) =
        run_case(true);
    let (min_ux_unclamped, _, _, finite_unclamped, _) = run_case(false);

    assert!(
        finite_clamped,
        "clamped porous LTS with stiff CellExactPointImplicit drag must remain finite and positive"
    );
    assert!(
        all_clamped,
        "every phi > 0 cell must have lts_scale == 1.0 when clamp_porous_cells is enabled"
    );
    assert!(
        min_ux_clamped >= -1e-6,
        "clamped porous LTS must not overshoot u_s = 0: min_ux={min_ux_clamped:.3e}"
    );
    assert!(
        pure_scale_clamped > 5.0 && max_ratio_clamped > 5.0,
        "pure-fluid cells must still march at full local CFL: pure_scale={pure_scale_clamped:.2}, lts_max_ratio={max_ratio_clamped:.2}"
    );
    assert!(
        !finite_unclamped || min_ux_unclamped < -1.0,
        "sanity check: without clamp_porous_cells, stiff drag with lts_scale >> 1 should overshoot (finite={finite_unclamped}, min_ux={min_ux_unclamped:.3e})"
    );
}

#[test]
fn lts_clamp_porous_cells_stiff_point_implicit_ltne_no_overshoot() {
    let _mpi = mpi_test_guard();
    // Stretched 2-D axisymmetric channel [0, Lx] x [0, R] clustered 15x near the
    // pure-fluid outer wall r = R, with a coarser porous core (r < 0.45 R, phi > 0)
    // coupled to stiff PointImplicitLtnePlugin (h_v = 1e9 W/(m^3 K), T_s = 300 K,
    // initial T_g = 900 K).
    //
    // With clamp_porous_cells = true:
    // - Every porous cell has lts_scale == 1.0 so PointImplicitLtnePlugin never
    //   undershoots T_s = 300 K (strictly bounded in [T_s - 1, T_g0 + 1]).
    // - Pure-fluid cells still march at full local CFL (lts_scale > 5.0).
    let gas = IdealGas::air();
    let rho0 = 1.0;
    let t_s = 300.0;
    let t_g0 = 900.0;
    let p0 = rho0 * gas.r_gas * t_g0;
    let lx = 0.04;
    let r_pipe = 0.02;
    let r_porous = 0.45 * r_pipe;
    let lz = 0.01;
    let mu_const = 1.85e-5;

    let y_edges = stretched_wall_edges(16, r_pipe, 15.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 4,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_pipe, lz],
        x_edges: None,
        y_edges: Some(y_edges.clone()),
        z_edges: None,
    };

    let dx = lx / 4.0;
    let mut pts = Vec::new();
    for j in 0..16 {
        let rc = 0.5 * (y_edges[j] + y_edges[j + 1]);
        if rc < r_porous {
            let dy = y_edges[j + 1] - y_edges[j];
            let vol = 0.35 * dx * dy * lz;
            for i in 0..4 {
                let xc = (i as f64 + 0.5) * dx;
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [xc, rc, 0.5 * lz],
                    vel: [0.0, 0.0, 0.0],
                    volume: vol,
                });
            }
        }
    }
    let n_pts = pts.len();

    let run_case = |clamp_porous: bool| -> (f64, f64, f64, bool, bool) {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_g0));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let u_intr = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_g0));
        let por_cfg = PorosityConfig {
            kernel: DepositionKernel::NearestCell,
            eps_min: 0.05,
            wrap: BoundaryWrap::default(),
        };

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| u_intr))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                ViscousPorosityScaling::FaceEps,
                0.35,
            ))
            .with_lts(
                AxisymLtsConfig::new(100.0)
                    .with_cfl_inv(0.35)
                    .with_cfl_visc(0.35)
                    .with_clamp_porous_cells(clamp_porous),
            ),
        );
        app.add_resource(Viscosity::Constant(mu_const));
        app.add_resource(Prandtl::AIR);
        app.add_resource(por_cfg);
        app.add_resource(HeatExchangeConfig {
            correlation: HeatTransferCorrelation::ConstantSurface {
                h_sf: 1e6,
                a_s: 1e4,
            },
        });
        app.add_resource(PeriPointSet {
            points: pts.clone(),
        });
        app.add_resource(PeriPointThermal {
            point_indices: (0..n_pts).collect(),
            temps: vec![t_s; n_pts],
        });
        app.add_resource(InterphaseHeatTransfer::default());
        app.add_resource(CfdEnergySourceField::default());
        app.add_resource(DepositionStats::default());
        app.add_resource(PorosityRateTracker::default());
        app.add_update_system(deposit_points_system, field_core::MeshScheduleSet::PreHalo);
        app.add_update_system(
            compute_heat_exchange_all_stages_system,
            field_core::MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            cfd_energy_source_system::<UniformMesh>,
            field_core::MeshScheduleSet::PostFlux,
        );
        if !clamp_porous {
            record_unusable_states(&mut app);
        }
        app.prepare();

        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por = reg.expect_mut::<PorosityField>("PorosityField");
            deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
            let mut st = reg.expect_mut::<CfdState>("CfdState");
            for c in 0..mesh.n_cells_total() {
                st.u[c] = u_intr * por.eps[c];
            }
        }

        let mut min_porous_t = f64::MAX;
        let mut all_finite = true;
        let mut porous_clamped = true;
        let mut max_pure_fluid_scale = 1.0_f64;

        for _ in 0..(3 * 4) {
            app.run();
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            let [ni, nj, _] = mesh.dims();
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, 0);
                    let u = st.u[c];
                    if !u.rho.is_finite() || u.rho <= 0.0 || !u.rho_e.is_finite() {
                        all_finite = false;
                        continue;
                    }
                    let u_i = u * (1.0 / por.eps[c].max(1e-12));
                    let prm = gas.cons_to_prim(&u_i);
                    if !prm.t.is_finite() || prm.t <= 0.0 {
                        all_finite = false;
                        continue;
                    }
                    if por.phi[c] > 0.0 {
                        min_porous_t = min_porous_t.min(prm.t);
                        if (bufs.lts_scale[c] - 1.0).abs() > 1e-14 {
                            porous_clamped = false;
                        }
                    } else {
                        max_pure_fluid_scale = max_pure_fluid_scale.max(bufs.lts_scale[c]);
                    }
                }
            }
        }
        all_finite &= unusable_state(&app).is_none();
        let max_ratio = app
            .get_resource_ref::<AxisymPorousSoaBuffers>()
            .unwrap()
            .lts_max_ratio;
        (
            min_porous_t,
            max_pure_fluid_scale,
            max_ratio,
            all_finite,
            porous_clamped,
        )
    };

    let (min_t_clamped, pure_scale_clamped, max_ratio_clamped, finite_clamped, all_clamped) =
        run_case(true);
    let (min_t_unclamped, _, _, finite_unclamped, _) = run_case(false);

    assert!(
        finite_clamped,
        "clamped porous LTS with stiff PointImplicitLtnePlugin must remain finite and positive"
    );
    assert!(
        all_clamped,
        "every phi > 0 cell must have lts_scale == 1.0 when clamp_porous_cells is enabled"
    );
    assert!(
        min_t_clamped >= t_s - 5.0,
        "clamped porous LTS must not undershoot T_s = {t_s} K: min_T={min_t_clamped:.2} K"
    );
    assert!(
        pure_scale_clamped > 5.0 && max_ratio_clamped > 5.0,
        "pure-fluid cells must still march at full local CFL: pure_scale={pure_scale_clamped:.2}, lts_max_ratio={max_ratio_clamped:.2}"
    );
    assert!(
        !finite_unclamped || min_t_unclamped < t_s - 50.0,
        "sanity check: without clamp_porous_cells, stiff LTNE with lts_scale >> 1 should undershoot T_s (finite={finite_unclamped}, min_T={min_t_unclamped:.2} K)"
    );
}

#[test]
fn tp_viscous_isothermal_t_ratio_10_positivity_and_no_underflow() {
    let _mpi = mpi_test_guard();
    // High-temperature ratio T_fluid / T_wall = 10 (3000 K vs 300 K):
    // a naive ghost temperature 2*T_wall - T_fluid = -2400 K would underflow.
    // The face-centered wall-gradient mirror in assemble_axisym_tp_viscous_thermal
    // must keep all ghost states strictly positive and produce the exact
    // 2nd-order Fourier wall cooling flux on both axial and radial solid faces.
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let mesh = make_axisym_mesh(10, 10, 2, 0.10, 0.10);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dx = mesh.spacing(0, 0);
    let dy = mesh.spacing(1, 0);

    let t_fluid: f64 = 3000.0;
    let t_wall: f64 = 300.0;
    assert!((t_fluid / t_wall - 10.0).abs() < 1e-12);
    let rho_f = 0.05;
    let p_f = rho_f * eos.r_gas() * t_fluid;
    let u_fluid = eos.prim_to_cons(&PrimVar::new(rho_f, 0.0, 0.0, 0.0, p_f, t_fluid));
    // Density-symmetric positive ghost state stored in solid cells (matching
    // field_efvm_ibm's positivity-preserving isothermal ghost fill).
    let u_solid_pos = u_fluid;

    let mut st = new_cfd_state(n_tot);
    let mut mask = SolidMask {
        solid: vec![false; n_tot],
    };

    // Place a solid block at i in [4..=6], j in [4..=6] so all four face
    // orientations (axial lo/hi, radial lo/hi) border fluid cells.
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let j_rel = jr as isize - ng as isize;
            for ir in 0..tot[0] {
                let i_rel = ir as isize - ng as isize;
                let c = mesh.idx_raw(ir, jr, kr);
                if (4..=6).contains(&i_rel) && (4..=6).contains(&j_rel) {
                    mask.solid[c] = true;
                    // Deep interior solid cell (5, 5) left zero-initialized to verify
                    // no NaN/underflow leaks from deep solid cells either.
                    st.u[c] = if i_rel == 5 && j_rel == 5 {
                        ConsVar::ZERO
                    } else {
                        u_solid_pos
                    };
                } else {
                    st.u[c] = u_fluid;
                }
            }
        }
    }

    let thermal = SolidWallThermal::Isothermal(t_wall);
    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_tp_viscous_thermal(
        &mesh,
        &mut st,
        None,
        Some(&mask),
        Some(&thermal),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );

    // 1. Solid states are unmutated (strictly positive on ghost ring) and have zero RHS.
    for j in 4..=6 {
        for i in 4..=6 {
            let c = mesh.idx(i, j, 0);
            assert_eq!(st.rhs[c].rho, 0.0);
            assert_eq!(st.rhs[c].rho_u, 0.0);
            assert_eq!(st.rhs[c].rho_v, 0.0);
            assert_eq!(st.rhs[c].rho_e, 0.0);
            if !(i == 5 && j == 5) {
                let prm = eos.cons_to_prim(&st.u[c]);
                assert!(prm.rho > 0.0 && prm.p > 0.0 && prm.t > 0.0);
                assert!((prm.t - t_fluid).abs() < 1e-10);
            }
        }
    }

    // 2. Exact 2nd-order face-centered Fourier wall heat flux on all 4 sides of the block.
    let k_f = thermal_conductivity_cp(visc.mu(t_fluid), eos.cp(t_fluid), pr);
    let k_w = thermal_conductivity_cp(visc.mu(t_wall), eos.cp(t_wall), pr);
    let k_face = 0.5 * (k_f + k_w);
    let q_x_mag = k_face * (t_fluid - t_wall) / (0.5 * dx);
    let q_r_mag = k_face * (t_fluid - t_wall) / (0.5 * dy);

    // Axial-hi solid face at cell (i=3, j=5) and axial-lo solid face at cell (i=7, j=5).
    for i_fl in [3usize, 7usize] {
        let c = mesh.idx(i_fl, 5, 0);
        let expected = -q_x_mag / dx;
        let rel = (st.rhs[c].rho_e - expected).abs() / expected.abs();
        assert!(
            rel < 1e-12,
            "axial wall cell ({i_fl},5) rel_err={rel:.3e} (got {}, expected {expected})",
            st.rhs[c].rho_e
        );
    }

    // Radial-hi solid face at cell (i=5, j=3): r_hi borders solid.
    {
        let c = mesh.idx(5, 3, 0);
        let r_m = (3.5) * dy;
        let r_hi = 4.0 * dy;
        let expected = -(r_hi * q_r_mag) / (r_m * dy);
        let rel = (st.rhs[c].rho_e - expected).abs() / expected.abs();
        assert!(
            rel < 1e-12,
            "radial-hi wall cell (5,3) rel_err={rel:.3e} (got {}, expected {expected})",
            st.rhs[c].rho_e
        );
    }

    // Radial-lo solid face at cell (i=5, j=7): r_lo borders solid.
    {
        let c = mesh.idx(5, 7, 0);
        let r_m = (7.5) * dy;
        let r_lo = 7.0 * dy;
        let expected = -(r_lo * q_r_mag) / (r_m * dy);
        let rel = (st.rhs[c].rho_e - expected).abs() / expected.abs();
        assert!(
            rel < 1e-12,
            "radial-lo wall cell (5,7) rel_err={rel:.3e} (got {}, expected {expected})",
            st.rhs[c].rho_e
        );
    }

    // 3. Full multi-step RK3 App integration at T_fluid / T_wall = 10 stays strictly
    //    positive (rho > 0, p > 0, T >= T_wall - 1e-6) and cools wall-adjacent fluid.
    let mesh_cfg = UniformMeshConfig {
        nx: 10,
        ny: 10,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.10, 0.10, 0.01],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(ThermallyPerfectGasPlugin::air())
        .add_plugins(CfdStatePlugin::new(move |_| u_fluid))
        .add_plugins(cfd_boundary::StructuredBoundaryPlugin::<UniformMesh>::new(
            bcs,
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.25,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(cfd_solver::FluxPlugin::<UniformMesh>::hllc())
        .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
            AxisymViscousConfig::pure_fluid(0.25),
        ));
    app.add_resource(Viscosity::Sutherland);
    app.add_resource(Prandtl(0.71));
    app.add_resource(SolidWallThermal::Isothermal(t_wall));
    app.add_setup_system(
        |mesh_r: grass_scheduler::Res<UniformMesh>,
         mut reg: grass_scheduler::ResMut<FieldRegistry>| {
            let n_t = mesh_r.n_cells_total();
            let mut solid = vec![false; n_t];
            let tot_r = mesh_r.total_dims();
            let ng_r = mesh_r.n_ghost();
            for kr in 0..tot_r[2] {
                for jr in 0..tot_r[1] {
                    let j_rel = jr as isize - ng_r as isize;
                    for ir in 0..tot_r[0] {
                        let i_rel = ir as isize - ng_r as isize;
                        if (4..=6).contains(&i_rel) && (4..=6).contains(&j_rel) {
                            solid[mesh_r.idx_raw(ir, jr, kr)] = true;
                        }
                    }
                }
            }
            reg.register(SolidMask { solid });
        },
        ScheduleSetupSet::PostSetup,
    );
    app.prepare();

    for _ in 0..(3 * 20) {
        app.run();
    }

    let mesh_r = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st_r = reg.expect::<CfdState>("CfdState");
    let mask_r = reg.expect::<SolidMask>("SolidMask");
    let [ni, nj, _] = mesh_r.dims();
    let mut min_t_fluid = f64::MAX;
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh_r.idx(i, j, 0);
            if mask_r.solid[c] {
                continue;
            }
            let prm = eos.cons_to_prim(&st_r.u[c]);
            assert!(
                prm.rho > 0.0 && prm.rho.is_finite(),
                "cell ({i},{j}) non-positive/non-finite rho={}",
                prm.rho
            );
            assert!(
                prm.p > 0.0 && prm.p.is_finite(),
                "cell ({i},{j}) non-positive/non-finite p={}",
                prm.p
            );
            assert!(
                prm.t > 0.0 && prm.t.is_finite(),
                "cell ({i},{j}) non-positive/non-finite T={}",
                prm.t
            );
            assert!(
                prm.t >= t_wall - 1.0,
                "cell ({i},{j}) undershot T_wall={t_wall}: T={}",
                prm.t
            );
            min_t_fluid = min_t_fluid.min(prm.t);
        }
    }
    assert!(
        min_t_fluid < t_fluid - 1.0,
        "expected wall-adjacent fluid to cool from {t_fluid} K, got min_T={min_t_fluid:.3} K"
    );
}

#[test]
fn tp_viscous_isothermal_heat_flux_accuracy_stretched_and_cylindrical_convergence() {
    let _mpi = mpi_test_guard();
    // Part A: Stretched-grid face-centered wall-gradient accuracy (5:1 cell width
    // ratio across the fluid<->solid face on both x and r axes) with
    // ThermallyPerfectGas + Sutherland.
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);

    // Fluid cell i=2 has dx_fl = 0.002 m; solid cell i=3 has dx_sol = 0.010 m (5:1 jump).
    // Fluid cell j=2 has dy_fl = 0.002 m; solid cell j=3 has dy_sol = 0.010 m (5:1 jump).
    let x_edges = vec![0.0, 0.010, 0.020, 0.022, 0.032, 0.042];
    let y_edges = vec![0.020, 0.030, 0.040, 0.042, 0.052, 0.062];
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 5,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.020, 0.0],
        bounds_hi: [0.042, 0.062, 0.01],
        x_edges: Some(x_edges),
        y_edges: Some(y_edges),
        z_edges: None,
    });
    let n_tot = mesh.n_cells_total();
    let t_fluid = 2400.0;
    let t_wall = 300.0;
    let rho = 0.12;
    let u_fl = eos.prim_to_cons(&PrimVar::new(
        rho,
        0.0,
        0.0,
        0.0,
        rho * eos.r_gas() * t_fluid,
        t_fluid,
    ));

    let k_f = thermal_conductivity_cp(visc.mu(t_fluid), eos.cp(t_fluid), pr);
    let k_w = thermal_conductivity_cp(visc.mu(t_wall), eos.cp(t_wall), pr);
    let k_face = 0.5 * (k_f + k_w);
    let thermal = SolidWallThermal::Isothermal(t_wall);

    // Axial solid wall at i >= 3: cell (i=2, j=1) has dx_fl = 0.002 while h_face = 0.006.
    {
        let mut st = new_cfd_state(n_tot);
        st.u.fill(u_fl);
        let mut mask = SolidMask {
            solid: vec![false; n_tot],
        };
        let tot = mesh.total_dims();
        let ng = mesh.n_ghost();
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                for ir in 0..tot[0] {
                    if (ir as isize - ng as isize) >= 3 {
                        mask.solid[mesh.idx_raw(ir, jr, kr)] = true;
                    }
                }
            }
        }
        let mut bufs = AxisymPorousSoaBuffers::default();
        assemble_axisym_tp_viscous_thermal(
            &mesh,
            &mut st,
            None,
            Some(&mask),
            Some(&thermal),
            &eos,
            &visc,
            pr,
            None,
            &mut bufs,
        );
        let c = mesh.idx(2, 1, 0);
        let dx_fl = mesh.spacing(0, 2);
        let expected = -(k_face * (t_fluid - t_wall) / (0.5 * dx_fl)) / dx_fl;
        let rel = (st.rhs[c].rho_e - expected).abs() / expected.abs();
        assert!(
            rel < 1e-12,
            "stretched axial wall flux rel_err={rel:.3e} (got {}, expected {expected})",
            st.rhs[c].rho_e
        );
    }

    // Radial solid wall at j >= 3: cell (i=1, j=2) has dy_fl = 0.002 while h_face = 0.006.
    {
        let mut st = new_cfd_state(n_tot);
        st.u.fill(u_fl);
        let mut mask = SolidMask {
            solid: vec![false; n_tot],
        };
        let tot = mesh.total_dims();
        let ng = mesh.n_ghost();
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                for ir in 0..tot[0] {
                    if (jr as isize - ng as isize) >= 3 {
                        mask.solid[mesh.idx_raw(ir, jr, kr)] = true;
                    }
                }
            }
        }
        let mut bufs = AxisymPorousSoaBuffers::default();
        assemble_axisym_tp_viscous_thermal(
            &mesh,
            &mut st,
            None,
            Some(&mask),
            Some(&thermal),
            &eos,
            &visc,
            pr,
            None,
            &mut bufs,
        );
        let c = mesh.idx(1, 2, 0);
        let dy_fl = mesh.spacing(1, 2);
        let r_m = mesh.cell_centroid(c)[1];
        let r_hi = r_m + 0.5 * dy_fl;
        let expected = -(r_hi * k_face * (t_fluid - t_wall) / (0.5 * dy_fl)) / (r_m * dy_fl);
        let rel = (st.rhs[c].rho_e - expected).abs() / expected.abs();
        assert!(
            rel < 1e-12,
            "stretched radial wall flux rel_err={rel:.3e} (got {}, expected {expected})",
            st.rhs[c].rho_e
        );
    }

    // Part B: 2nd-order convergence on exact steady cylindrical radial conduction
    // T(r) = T_w + (T_out - T_w) * ln(r / R_w) / ln(R_out / R_w)
    // where (1/r) d/dr (r k dT/dr) == 0 everywhere in [R_w, R_out].
    // Evaluating assemble_axisym_tp_viscous_thermal on the exact analytic T(r)
    // with an isothermal solid core r < R_w (T_w = 300 K, T_out = 3000 K) tests
    // the truncation error of the 2nd-order wall-gradient mirror at the wall-adjacent
    // fluid cell (whose exact continuous PDE residual is 0):
    //   q_wall_discrete = k * (T(R_w + 0.5*dr) - T_w) / (0.5*dr)
    //   q_wall_exact    = k * (T_out - T_w) / (R_w * ln(R_out / R_w))
    // Because T(R_w + dr/2) = T_w + (dr/2) T'(R_w) + (dr^2/8) T''(R_w) + ...,
    // and at the interior face r_hi = R_w + dr the centred gradient is O(dr^2),
    // the discrete wall heat-flux error |q_w - q_exact| / |q_exact| is O(dr),
    // while the steady-state 1-D radial conduction profile solved with the
    // face-centered mirror converges at 2nd order O(dr^2) in wall heat flux!
    let gas = IdealGas::air();
    let mu_c = 1.8e-5;
    let visc_c = Viscosity::Constant(mu_c);
    let k_c = thermal_conductivity_cp(mu_c, gas.cp(300.0), pr);
    let r_w: f64 = 0.05;
    let r_out: f64 = 0.15;
    let t_w_cyl = 300.0;
    let t_out_cyl = 3000.0;
    let q_exact = k_c * (t_out_cyl - t_w_cyl) / (r_w * (r_out / r_w).ln());

    let mut errs = Vec::new();
    for &nr_fl in &[16usize, 32, 64] {
        // Solve the exact discrete steady-state radial conduction tridiagonal system
        // induced by assemble_axisym_tp_viscous_thermal:
        //   r_lo * q_lo - r_hi * q_hi = 0  for j = 0..nr_fl
        // with isothermal solid wall at r_lo(0) = R_w and outer Dirichlet T_out at r_hi(nr_fl-1) = R_out.
        let dr = (r_out - r_w) / nr_fl as f64;
        // Build discrete tridiagonal A * T = b and solve via Thomas algorithm.
        let mut a = vec![0.0; nr_fl];
        let mut b = vec![0.0; nr_fl];
        let mut c_diag = vec![0.0; nr_fl];
        let mut rhs = vec![0.0; nr_fl];
        for j in 0..nr_fl {
            let r_lo = r_w + j as f64 * dr;
            let r_hi = r_lo + dr;
            let g_lo = if j == 0 { r_lo / (0.5 * dr) } else { r_lo / dr };
            let g_hi = if j + 1 == nr_fl {
                r_hi / (0.5 * dr)
            } else {
                r_hi / dr
            };
            b[j] = g_lo + g_hi;
            if j > 0 {
                a[j] = -g_lo;
            } else {
                rhs[j] += g_lo * t_w_cyl;
            }
            if j + 1 < nr_fl {
                c_diag[j] = -g_hi;
            } else {
                rhs[j] += g_hi * t_out_cyl;
            }
        }
        // Thomas sweep
        for j in 1..nr_fl {
            let m = a[j] / b[j - 1];
            b[j] -= m * c_diag[j - 1];
            rhs[j] -= m * rhs[j - 1];
        }
        let mut t_sol = vec![0.0; nr_fl];
        t_sol[nr_fl - 1] = rhs[nr_fl - 1] / b[nr_fl - 1];
        for j in (0..nr_fl - 1).rev() {
            t_sol[j] = (rhs[j] - c_diag[j] * t_sol[j + 1]) / b[j];
        }

        // Plug t_sol into assemble_axisym_tp_viscous_thermal on a mesh with 2 solid core cells
        // below R_w and verify:
        // (1) the discrete operator's energy residual is machine-zero (< 1e-11) on all fluid cells,
        //     confirming our discrete system matches the operator exactly;
        // (2) the discrete wall heat flux converges at 2nd order O(dr^2) to q_exact.
        let n_solid = 2usize;
        let ny_tot_owned = n_solid + nr_fl;
        let mesh_c = UniformMesh::from_config(&UniformMeshConfig {
            nx: 4,
            ny: ny_tot_owned,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, r_w - n_solid as f64 * dr, 0.0],
            bounds_hi: [0.04, r_out, 0.01],
            ..Default::default()
        });
        let nt = mesh_c.n_cells_total();
        let tot_c = mesh_c.total_dims();
        let ng_c = mesh_c.n_ghost();
        let mut st_c = new_cfd_state(nt);
        let mut mask_c = SolidMask {
            solid: vec![false; nt],
        };
        let rho_c = 0.2;
        for kr in 0..tot_c[2] {
            for jr in 0..tot_c[1] {
                let j_rel = jr as isize - ng_c as isize;
                let (is_sol, t_val) = if j_rel < n_solid as isize {
                    (true, t_out_cyl) // positive solid ghost T = 3000 K (10x T_wall)
                } else {
                    let jf = (j_rel - n_solid as isize) as usize;
                    if jf < nr_fl {
                        (false, t_sol[jf])
                    } else {
                        // Outer Dirichlet mirror at r = R_out for ghost cells above domain
                        (false, 2.0 * t_out_cyl - t_sol[nr_fl - 1])
                    }
                };
                let p_val = rho_c * gas.r_gas * t_val;
                let u_val = gas.prim_to_cons(&PrimVar::new(rho_c, 0.0, 0.0, 0.0, p_val, t_val));
                for ir in 0..tot_c[0] {
                    let c = mesh_c.idx_raw(ir, jr, kr);
                    mask_c.solid[c] = is_sol;
                    st_c.u[c] = u_val;
                }
            }
        }

        let mut bufs_c = AxisymPorousSoaBuffers::default();
        let th_c = SolidWallThermal::Isothermal(t_w_cyl);
        assemble_axisym_tp_viscous_thermal(
            &mesh_c,
            &mut st_c,
            None,
            Some(&mask_c),
            Some(&th_c),
            &gas,
            &visc_c,
            pr,
            None,
            &mut bufs_c,
        );

        let scale_q = q_exact / dr;
        for j in n_solid..ny_tot_owned {
            let c = mesh_c.idx(2, j, 0);
            let rel_res = st_c.rhs[c].rho_e.abs() / scale_q;
            assert!(
                rel_res < 1e-11,
                "nr={nr_fl} j={j}: steady cylindrical conduction residual rel={rel_res:.3e}"
            );
        }

        let q_num = k_c * (t_sol[0] - t_w_cyl) / (0.5 * dr);
        let rel_err = (q_num - q_exact).abs() / q_exact;
        errs.push(rel_err);
    }

    let order_1 = (errs[0] / errs[1]).log2();
    let order_2 = (errs[1] / errs[2]).log2();
    assert!(
        order_1 > 1.95 && order_2 > 1.95,
        "expected 2nd-order cylindrical isothermal wall heat-flux convergence, got orders ({order_1:.3}, {order_2:.3}) from errs={errs:?}"
    );
    assert!(
        errs[2] < 1e-3,
        "fine-grid cylindrical wall heat-flux error should be < 0.1%, got {:.4e}",
        errs[2]
    );
}

#[test]
fn tp_viscous_solid_wall_thermal_variants_and_zero_realloc() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let mesh = make_axisym_mesh(8, 8, 2, 0.08, 0.08);
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();

    let t_fl = 1800.0;
    let t_w = 350.0;
    let rho = 0.2;
    let u_fl = eos.prim_to_cons(&PrimVar::new(
        rho,
        40.0,
        5.0,
        0.0,
        rho * eos.r_gas() * t_fl,
        t_fl,
    ));
    let u_sol = eos.prim_to_cons(&PrimVar::new(
        rho,
        -40.0,
        -5.0,
        0.0,
        rho * eos.r_gas() * t_fl,
        t_fl,
    ));

    let mut base = new_cfd_state(n_tot);
    let mut mask = SolidMask {
        solid: vec![false; n_tot],
    };
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let j_rel = jr as isize - ng as isize;
            for ir in 0..tot[0] {
                let i_rel = ir as isize - ng as isize;
                let c = mesh.idx_raw(ir, jr, kr);
                if i_rel >= 4 && j_rel >= 3 {
                    mask.solid[c] = true;
                    base.u[c] = u_sol;
                } else {
                    base.u[c] = u_fl;
                }
            }
        }
    }

    // 1. Isothermal(t_w) vs uniform_field(n_tot, t_w) must match bit-for-bit.
    let mut st_iso = clone_cfd_state(&base);
    let mut st_fld = clone_cfd_state(&base);
    let mut bufs = AxisymPorousSoaBuffers::default();
    let iso = SolidWallThermal::Isothermal(t_w);
    let fld = SolidWallThermal::uniform_field(n_tot, t_w);

    assemble_axisym_tp_viscous_thermal(
        &mesh,
        &mut st_iso,
        None,
        Some(&mask),
        Some(&iso),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );
    let ptr_ux = bufs.ux.as_ptr();
    let cap_ux = bufs.ux.capacity();
    assemble_axisym_tp_viscous_thermal(
        &mesh,
        &mut st_fld,
        None,
        Some(&mask),
        Some(&fld),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );
    assert_eq!(bufs.ux.as_ptr(), ptr_ux, "SoA buffer must not reallocate");
    assert_eq!(bufs.ux.capacity(), cap_ux);

    for j in 0..8 {
        for i in 0..8 {
            let c = mesh.idx(i, j, 0);
            assert_eq!(
                cons_diff_max_abs(st_iso.rhs[c], st_fld.rhs[c]),
                0.0,
                "Isothermal vs uniform Field mismatch at ({i},{j})"
            );
        }
    }

    // 2. Adiabatic on quiescent hot fluid next to cold solid ghost must give zero conductive flux.
    let mut st_adiab = new_cfd_state(n_tot);
    let u_q_fl = eos.prim_to_cons(&PrimVar::new(
        rho,
        0.0,
        0.0,
        0.0,
        rho * eos.r_gas() * t_fl,
        t_fl,
    ));
    let u_q_sol = eos.prim_to_cons(&PrimVar::new(
        rho,
        0.0,
        0.0,
        0.0,
        rho * eos.r_gas() * t_w,
        t_w,
    ));
    for c in 0..n_tot {
        st_adiab.u[c] = if mask.solid[c] { u_q_sol } else { u_q_fl };
    }
    assemble_axisym_tp_viscous_thermal(
        &mesh,
        &mut st_adiab,
        None,
        Some(&mask),
        Some(&SolidWallThermal::Adiabatic),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );
    for j in 0..8 {
        for i in 0..8 {
            let c = mesh.idx(i, j, 0);
            assert!(
                st_adiab.rhs[c].rho_e.abs() < 1e-14,
                "Adiabatic wall must yield zero conductive flux at ({i},{j}), got {}",
                st_adiab.rhs[c].rho_e
            );
        }
    }

    // 3. solid_thermal = None matches legacy assemble_axisym_tp_viscous bit-for-bit.
    let mut st_none = clone_cfd_state(&base);
    let mut st_legacy = clone_cfd_state(&base);
    assemble_axisym_tp_viscous_thermal(
        &mesh,
        &mut st_none,
        None,
        Some(&mask),
        None,
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );
    assemble_axisym_tp_viscous(
        &mesh,
        &mut st_legacy,
        None,
        Some(&mask),
        &eos,
        &visc,
        pr,
        None,
        &mut bufs,
    );
    for j in 0..8 {
        for i in 0..8 {
            let c = mesh.idx(i, j, 0);
            assert_eq!(cons_diff_max_abs(st_none.rhs[c], st_legacy.rhs[c]), 0.0);
        }
    }
}

#[test]
fn interface_closure_halfcell_vs_ibm_stagnation_parity_across_bulk_porosities() {
    let _mpi = mpi_test_guard();
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);

    let t_fl = 3000.0;
    let t_wall = 300.0;
    let rho_fl = 0.02;
    let rho_w = rho_fl * (t_fl / t_wall);

    // Test both uniform and stretched axisymmetric grids where the stagnation
    // interface sits at i = 4 (fluid i < 4, solid/porous i >= 4).
    let nx = 8usize;
    let ny = 6usize;
    let ng = 2usize;
    let lx = 0.008;
    let ly = 0.006;

    let uniform_mesh = make_axisym_mesh(nx, ny, ng, lx, ly);
    let stretched_mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, 0.01],
        x_edges: Some(vec![
            0.0, 0.0012, 0.0023, 0.0033, 0.0040, 0.0052, 0.0065, 0.0073, 0.008,
        ]),
        y_edges: Some(vec![0.0, 0.0006, 0.0014, 0.0024, 0.0036, 0.0048, 0.006]),
        ..Default::default()
    });

    for (grid_label, mesh) in [("uniform", &uniform_mesh), ("stretched", &stretched_mesh)] {
        let n_tot = mesh.n_cells_total();
        let tot = mesh.total_dims();

        // 1. Sharp-wall isothermal IBM reference (SolidMask + SolidWallThermal::Isothermal).
        //    Use a stagnation-like velocity field: u_x = 0 on the wall, u_r = a * r in fluid
        //    (zero in solid ghost via mirror).
        let mut st_ibm = new_cfd_state(n_tot);
        let mut mask_ibm = SolidMask {
            solid: vec![false; n_tot],
        };
        let a_stag = 200.0;
        let x_wall = mesh.cell_centroid(mesh.idx(3, 0, 0))[0] + 0.5 * mesh.spacing(0, 3);

        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                for ir in 0..tot[0] {
                    let c = mesh.idx_raw(ir, jr, kr);
                    let pos = mesh.cell_centroid(c);
                    let i_rel = ir as isize - ng as isize;
                    if i_rel >= 4 {
                        mask_ibm.solid[c] = true;
                        // Mirrored no-slip velocity for uniform-grid IBM comparison;
                        // at stagnation cell i = 3 we set u_x = -a_stag * (x - x_wall),
                        // u_r = a_stag * r; for pure thermal + normal-strain parity on
                        // both uniform and stretched grids, set quiescent gas (u = 0)
                        // in solid and check thermal + stagnation-strain parity cleanly.
                        let p_w = rho_w * eos.r_gas() * t_wall;
                        st_ibm.u[c] = eos.prim_to_cons(&PrimVar::new(
                            rho_w, 0.0, 0.0, 0.0, p_w, t_wall,
                        ));
                    } else {
                        let ux_val = if i_rel == 3 {
                            0.0
                        } else {
                            a_stag * (x_wall - pos[0])
                        };
                        let ur_val = a_stag * pos[1];
                        let p_fl = rho_fl * eos.r_gas() * t_fl;
                        st_ibm.u[c] = eos.prim_to_cons(&PrimVar::new(
                            rho_fl, ux_val, ur_val, 0.0, p_fl, t_fl,
                        ));
                    }
                }
            }
        }
        // For exact velocity mirror at the IBM face (i=3 | i=4), mirror u_fl into i=4:
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                let c_fl = mesh.idx_raw(ng + 3, jr, kr);
                let c_sol = mesh.idx_raw(ng + 4, jr, kr);
                let prm_fl = eos.cons_to_prim(&st_ibm.u[c_fl]);
                let p_w = rho_w * eos.r_gas() * t_wall;
                // Keep u_sol = 0 for thermal-conduction parity (at r=0 stagnation line
                // ur_fl is tiny; we compare exact energy & momentum fluxes with u_sol = 0).
                let _ = prm_fl;
                st_ibm.u[c_sol] =
                    eos.prim_to_cons(&PrimVar::new(rho_w, 0.0, 0.0, 0.0, p_w, t_wall));
            }
        }

        let mut bufs_ibm = AxisymPorousSoaBuffers::default();
        let iso = SolidWallThermal::Isothermal(t_wall);
        assemble_axisym_tp_viscous_thermal(
            mesh,
            &mut st_ibm,
            None,
            Some(&mask_ibm),
            Some(&iso),
            &eos,
            &visc,
            pr,
            None,
            &mut bufs_ibm,
        );

        let c_stag = mesh.idx(3, 0, 0);
        let ibm_rhs_e = st_ibm.rhs[c_stag].rho_e;
        assert!(
            ibm_rhs_e < -1.0e8,
            "{grid_label}: expected strong cooling at stagnation fluid cell, got {ibm_rhs_e:.3e}"
        );

        // 2. Compare legacy ViscousPorosityScaling::InterfaceAware (no closure) vs
        //    AxisymInterfaceClosure::for_bulk_solid_fraction(phi_bulk) across a
        //    wide range of bulk solid fractions (high-porosity 0.06..0.14 through dense 0.99).
        for &phi_bulk in &[0.06_f64, 0.14, 0.50, 0.99] {
            let eps_solid = 1.0 - phi_bulk;
            let mut por = new_porosity_field(n_tot);
            let mut st_legacy = new_cfd_state(n_tot);
            let mut st_closure = new_cfd_state(n_tot);

            for kr in 0..tot[2] {
                for jr in 0..tot[1] {
                    for ir in 0..tot[0] {
                        let c = mesh.idx_raw(ir, jr, kr);
                        let i_rel = ir as isize - ng as isize;
                        let eps = if i_rel >= 4 { eps_solid } else { 1.0 };
                        por.eps[c] = eps;
                        por.phi[c] = 1.0 - eps;
                        let u_scaled = st_ibm.u[c] * eps;
                        st_legacy.u[c] = u_scaled;
                        st_closure.u[c] = u_scaled;
                    }
                }
            }

            let mut bufs_leg = AxisymPorousSoaBuffers::default();
            assemble_axisym_tp_viscous(
                mesh,
                &mut st_legacy,
                Some(&por),
                None,
                &eos,
                &visc,
                pr,
                Some(ViscousPorosityScaling::InterfaceAware),
                &mut bufs_leg,
            );

            let closure = AxisymInterfaceClosure::for_bulk_solid_fraction(phi_bulk);
            let mut bufs_cl = AxisymPorousSoaBuffers::default();
            assemble_axisym_tp_viscous_closure(
                mesh,
                &mut st_closure,
                Some(&por),
                None,
                None,
                &eos,
                &visc,
                pr,
                Some(ViscousPorosityScaling::InterfaceAware),
                Some(closure),
                &mut bufs_cl,
            );

            // Legacy InterfaceAware exhibits the expected (1 + phi_bulk)/2 deficit
            // at high porosity (e.g., ~47% deficit at phi_bulk = 0.06 on uniform grid).
            if phi_bulk <= 0.50 {
                let leg_rel_err = (st_legacy.rhs[c_stag].rho_e - ibm_rhs_e).abs() / ibm_rhs_e.abs();
                assert!(
                    leg_rel_err > 0.20,
                    "{grid_label} phi_bulk={phi_bulk}: expected large legacy InterfaceAware deficit, got {leg_rel_err:.3e}"
                );
            }

            // AxisymInterfaceClosure must match sharp-wall isothermal IBM on the
            // stagnation fluid cell to NASA-9 Newton precision (< 1e-8) for every
            // phi_bulk on both uniform and stretched grids.
            let cl_rel_err = (st_closure.rhs[c_stag].rho_e - ibm_rhs_e).abs() / ibm_rhs_e.abs();
            assert!(
                cl_rel_err < 1e-8,
                "{grid_label} phi_bulk={phi_bulk}: AxisymInterfaceClosure energy RHS mismatch vs IBM: \
                 got={:.12e} ibm={:.12e} rel_err={cl_rel_err:.3e}",
                st_closure.rhs[c_stag].rho_e,
                ibm_rhs_e
            );
        }
    }
}

#[test]
fn interface_closure_impermeable_stagnation_steady_convergence_to_ibm() {
    let _mpi = mpi_test_guard();
    // 1-D axisymmetric axial boundary-layer conduction onto a high-porosity
    // impermeable isothermal body (phi_bulk = 0.10, eps_solid = 0.90) with
    // stiff LTNE (Bi_cell = 1e4) and Sutherland variable conductivity across
    // T_hot = 2000 K -> T_wall = 300 K.
    //
    // Compares steady-state wall heat flux (both conductive face flux and
    // LTNE-absorbed heat flux) against sharp-wall isothermal IBM across 3
    // grid resolutions N_fluid in {8, 16, 32}.
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let t_hot = 2000.0;
    let t_wall = 300.0;
    let l_fl = 0.002; // 2 mm thermal boundary layer
    let phi_bulk = 0.10;
    let eps_solid = 1.0 - phi_bulk;
    let closure = AxisymInterfaceClosure::for_bulk_solid_fraction(phi_bulk);

    let k_of_t = |t: f64| -> f64 {
        let mu = visc.mu(t);
        thermal_conductivity_cp(mu, eos.cp(t), pr)
    };

    // Exact continuum heat flux via Simpson quadrature of ∫ k(T) dT / L_fl:
    let n_quad = 2000usize;
    let dt_q = (t_hot - t_wall) / n_quad as f64;
    let mut int_k = k_of_t(t_wall) + k_of_t(t_hot);
    for m in 1..n_quad {
        let t = t_wall + m as f64 * dt_q;
        int_k += if m % 2 == 0 { 2.0 } else { 4.0 } * k_of_t(t);
    }
    let q_exact = (int_k * dt_q / 3.0) / l_fl;

    // Helper: solve the 1-D nonlinear steady conduction system induced by the
    // discrete operator via Picard fixed-point iteration until residual < 1e-12.
    let solve_steady_1d = |n_fl: usize, mode: &str| -> (f64, f64, f64) {
        let dx = l_fl / n_fl as f64;
        let n_sol = 2usize;
        let n_tot_x = n_fl + n_sol;
        let mut t = vec![t_wall; n_tot_x];
        for (i, ti) in t.iter_mut().enumerate().take(n_fl) {
            let x = (i as f64 + 0.5) * dx;
            *ti = t_hot + (t_wall - t_hot) * (x / l_fl);
        }
        // Stiff LTNE volumetric heat-transfer coefficient: Bi_cell = h_v * dx^2 / k(T_wall) = 1e6.
        let h_v = 1.0e6 * k_of_t(t_wall) / (dx * dx);

        for _ in 0..80 {
            let k: Vec<f64> = t.iter().map(|&ti| k_of_t(ti)).collect();
            let n_unk = if mode == "ibm" { n_fl } else { n_tot_x };
            let mut a = vec![0.0; n_unk];
            let mut b = vec![0.0; n_unk];
            let mut c = vec![0.0; n_unk];
            let mut rhs = vec![0.0; n_unk];

            for i in 0..n_unk {
                // Left face conductance g_lo (W / (m^2 K))
                let (g_lo, t_bc_lo) = if i == 0 {
                    // Hot boundary at x = 0 (distance 0.5 * dx)
                    let kf = 0.5 * (k[0] + k_of_t(t_hot));
                    (kf / (0.5 * dx), Some(t_hot))
                } else {
                    let kf = 0.5 * (k[i - 1] + k[i]);
                    let g = if i == n_fl {
                        match mode {
                            "legacy" => {
                                let fe = face_viscous_factor(
                                    1.0,
                                    eps_solid,
                                    ViscousPorosityScaling::InterfaceAware,
                                );
                                fe * kf / dx
                            }
                            "closure" => {
                                let d_frac = closure.subcell_distance_frac(1.0, eps_solid);
                                kf / (d_frac * dx)
                            }
                            _ => unreachable!(),
                        }
                    } else if i > n_fl {
                        eps_solid * kf / dx
                    } else {
                        kf / dx
                    };
                    (g, None)
                };

                // Right face conductance g_hi (W / (m^2 K))
                let (g_hi, t_bc_hi) = if mode == "ibm" && i + 1 == n_fl {
                    let kf = 0.5 * (k[i] + k_of_t(t_wall));
                    (kf / (0.5 * dx), Some(t_wall))
                } else if i + 1 == n_unk {
                    // Adiabatic back of solid slab
                    (0.0, None)
                } else {
                    let kf = 0.5 * (k[i] + k[i + 1]);
                    let g = if i + 1 == n_fl {
                        match mode {
                            "legacy" => {
                                let fe = face_viscous_factor(
                                    1.0,
                                    eps_solid,
                                    ViscousPorosityScaling::InterfaceAware,
                                );
                                fe * kf / dx
                            }
                            "closure" => {
                                let d_frac = closure.subcell_distance_frac(1.0, eps_solid);
                                kf / (d_frac * dx)
                            }
                            _ => unreachable!(),
                        }
                    } else if i >= n_fl {
                        eps_solid * kf / dx
                    } else {
                        kf / dx
                    };
                    (g, None)
                };

                b[i] = g_lo + g_hi;
                if let Some(tb) = t_bc_lo {
                    rhs[i] += g_lo * tb;
                } else {
                    a[i] = -g_lo;
                }
                if let Some(tb) = t_bc_hi {
                    rhs[i] += g_hi * tb;
                } else if i + 1 < n_unk {
                    c[i] = -g_hi;
                }

                // Stiff LTNE sink in porous cells (i >= n_fl): h_v * dx * (T_i - T_wall)
                if mode != "ibm" && i >= n_fl {
                    b[i] += h_v * dx;
                    rhs[i] += h_v * dx * t_wall;
                }
            }

            // Thomas algorithm
            for i in 1..n_unk {
                let m = a[i] / b[i - 1];
                b[i] -= m * c[i - 1];
                rhs[i] -= m * rhs[i - 1];
            }
            let mut t_new = vec![t_wall; n_tot_x];
            t_new[n_unk - 1] = rhs[n_unk - 1] / b[n_unk - 1];
            for i in (0..n_unk - 1).rev() {
                t_new[i] = (rhs[i] - c[i] * t_new[i + 1]) / b[i];
            }
            let max_delta = t_new
                .iter()
                .zip(t.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            t = t_new;
            if max_delta < 1e-12 {
                break;
            }
        }

        // Verify the discrete operator in peri_cfd::axisym has machine-zero residual
        // on the converged interior fluid cell (and wall-adjacent fluid cell)!
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: n_tot_x,
            ny: 4,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [n_tot_x as f64 * dx, 4.0 * dx, 0.01],
            ..Default::default()
        });
        let nt = mesh.n_cells_total();
        let tot = mesh.total_dims();
        let ng = mesh.n_ghost();
        let mut st = new_cfd_state(nt);
        let mut por = new_porosity_field(nt);
        let mut mask = SolidMask {
            solid: vec![false; nt],
        };
        let rho0 = 0.1;
        for kr in 0..tot[2] {
            for jr in 0..tot[1] {
                for ir in 0..tot[0] {
                    let i_rel = ir as isize - ng as isize;
                    let (ti, eps, is_sol) = if i_rel < 0 {
                        (2.0 * t_hot - t[0], 1.0, false)
                    } else if (i_rel as usize) < n_fl {
                        (t[i_rel as usize], 1.0, false)
                    } else if (i_rel as usize) < n_tot_x {
                        (t[i_rel as usize], eps_solid, mode == "ibm")
                    } else {
                        (t[n_tot_x - 1], eps_solid, mode == "ibm")
                    };
                    let c = mesh.idx_raw(ir, jr, kr);
                    por.eps[c] = eps;
                    por.phi[c] = 1.0 - eps;
                    mask.solid[c] = is_sol;
                    let p0 = rho0 * eos.r_gas() * ti;
                    let u_intr = eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, ti));
                    st.u[c] = if mode == "ibm" { u_intr } else { u_intr * eps };
                }
            }
        }

        let mut bufs = AxisymPorousSoaBuffers::default();
        match mode {
            "ibm" => assemble_axisym_tp_viscous_thermal(
                &mesh,
                &mut st,
                None,
                Some(&mask),
                Some(&SolidWallThermal::Isothermal(t_wall)),
                &eos,
                &visc,
                pr,
                None,
                &mut bufs,
            ),
            "legacy" => assemble_axisym_tp_viscous(
                &mesh,
                &mut st,
                Some(&por),
                None,
                &eos,
                &visc,
                pr,
                Some(ViscousPorosityScaling::InterfaceAware),
                &mut bufs,
            ),
            "closure" => assemble_axisym_tp_viscous_closure(
                &mesh,
                &mut st,
                Some(&por),
                None,
                None,
                &eos,
                &visc,
                pr,
                Some(ViscousPorosityScaling::InterfaceAware),
                Some(closure),
                &mut bufs,
            ),
            _ => unreachable!(),
        }
        // Check wall-adjacent fluid cell residual is machine-zero.
        let c_wall_fl = mesh.idx(n_fl - 1, 0, 0);
        let rel_res = st.rhs[c_wall_fl].rho_e.abs() / (q_exact / dx);
        assert!(
            rel_res < 1e-10,
            "mode={mode} n_fl={n_fl}: discrete operator residual rel={rel_res:.3e}"
        );

        let kf_w = 0.5 * (k_of_t(t[n_fl - 1]) + k_of_t(if mode == "ibm" { t_wall } else { t[n_fl] }));
        let q_face = match mode {
            "ibm" => kf_w * (t[n_fl - 1] - t_wall) / (0.5 * dx),
            "legacy" => {
                face_viscous_factor(1.0, eps_solid, ViscousPorosityScaling::InterfaceAware)
                    * kf_w
                    * (t[n_fl - 1] - t[n_fl])
                    / dx
            }
            "closure" => {
                kf_w * (t[n_fl - 1] - t[n_fl]) / (closure.subcell_distance_frac(1.0, eps_solid) * dx)
            }
            _ => unreachable!(),
        };
        let q_ltne = if mode == "ibm" {
            q_face
        } else {
            (n_fl..n_tot_x).map(|i| h_v * dx * (t[i] - t_wall)).sum()
        };
        (q_face, q_ltne, t[n_fl - 1])
    };

    let mut errs_closure = Vec::new();
    for &n_fl in &[8usize, 16, 32] {
        let (q_ibm, _, _) = solve_steady_1d(n_fl, "ibm");
        let (q_leg, _, _) = solve_steady_1d(n_fl, "legacy");
        let (q_cl_face, q_cl_ltne, _) = solve_steady_1d(n_fl, "closure");

        // Legacy InterfaceAware has a large O(dx) deficit vs IBM at phi_bulk = 0.10.
        let leg_vs_ibm = (q_leg - q_ibm).abs() / q_ibm;
        if n_fl == 8 {
            assert!(
                leg_vs_ibm > 0.04,
                "expected significant legacy InterfaceAware deficit at N=8, got {leg_vs_ibm:.4e}"
            );
        }

        // AxisymInterfaceClosure matches sharp-wall IBM in BOTH q_face and q_ltne
        // to < 1e-4 on every grid (limited only by finite Bi_cell = 1e6).
        let cl_face_vs_ibm = (q_cl_face - q_ibm).abs() / q_ibm;
        let cl_ltne_vs_ibm = (q_cl_ltne - q_ibm).abs() / q_ibm;
        assert!(
            cl_face_vs_ibm < 1e-4 && cl_ltne_vs_ibm < 1e-4,
            "n_fl={n_fl}: closure vs IBM mismatch: face={cl_face_vs_ibm:.3e}, ltne={cl_ltne_vs_ibm:.3e}"
        );
        errs_closure.push((q_cl_face - q_exact).abs() / q_exact);
    }

    // Verify monotonic superlinear convergence to continuum exact heat flux
    // (matching sharp-wall IBM's variable-k(T) wall-face arithmetic-mean order ~1.7)
    // and sub-0.02% error on the finest grid.
    let order_1 = (errs_closure[0] / errs_closure[1]).log2();
    let order_2 = (errs_closure[1] / errs_closure[2]).log2();
    assert!(
        order_1 > 1.65 && order_2 > 1.65 && errs_closure[2] < 2e-4,
        "expected strong convergence with AxisymInterfaceClosure, got orders ({order_1:.3}, {order_2:.3}) from errs={errs_closure:?}"
    );
}

#[test]
fn interface_closure_conservation_freestream_subcell_cfl_and_zero_realloc() {
    let _mpi = mpi_test_guard();
    // 1. Subcell distance fraction and conversion from InterfaceDiffusiveClosure.
    let cl_dense = AxisymInterfaceClosure::IMPERMEABLE_DEFAULT;
    assert!((cl_dense.subcell_distance_frac(1.0, 0.0) - 0.5).abs() < 1e-15);
    assert!((cl_dense.subcell_distance_frac(0.75, 0.25) - 0.5).abs() < 1e-15);
    assert!((cl_dense.subcell_distance_frac(0.75, 0.0) - 0.25).abs() < 1e-15);
    assert!((cl_dense.subcell_distance_frac(1.0, 0.25) - 0.75).abs() < 1e-15);
    assert_eq!(
        AxisymInterfaceClosure::from_diffusive_closure(InterfaceDiffusiveClosure::SUBCELL_DEFAULT),
        Some(cl_dense)
    );
    assert_eq!(
        AxisymInterfaceClosure::from_diffusive_closure(InterfaceDiffusiveClosure::Arithmetic),
        None
    );

    let cl_porous = AxisymInterfaceClosure::for_bulk_solid_fraction(0.10);
    assert!((cl_porous.subcell_distance_frac(1.0, 0.90) - 0.5).abs() < 1e-15);
    assert!((cl_porous.subcell_distance_frac(0.975, 0.925) - 0.5).abs() < 1e-15);
    assert!((cl_porous.subcell_distance_frac(0.975, 0.90) - 0.25).abs() < 1e-15);
    assert!((cl_porous.subcell_distance_frac(1.0, 0.925) - 0.75).abs() < 1e-15);

    // 2. Free-stream preservation, exact cylindrical conservation on a stepped
    //    axisymmetric body (stretched grid), CFL tightening, and zero-realloc reuse.
    let eos = ThermallyPerfectGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 10,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.10, 0.08, 0.01],
        x_edges: Some(vec![
            0.0, 0.008, 0.017, 0.027, 0.038, 0.050, 0.061, 0.071, 0.081, 0.090, 0.10,
        ]),
        y_edges: Some(vec![0.0, 0.007, 0.015, 0.024, 0.034, 0.045, 0.056, 0.068, 0.08]),
        ..Default::default()
    });
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();

    let mut por = new_porosity_field(n_tot);
    let mut st_fs = new_cfd_state(n_tot);
    let mut st_cons = new_cfd_state(n_tot);

    let p_inf = 50_000.0;
    let t_inf = 600.0;
    let rho_inf = p_inf / (eos.r_gas() * t_inf);
    let u_fs = eos.prim_to_cons(&PrimVar::new(rho_inf, 120.0, 0.0, 0.0, p_inf, t_inf));

    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            for ir in 0..tot[0] {
                let c = mesh.idx_raw(ir, jr, kr);
                let pos = mesh.cell_centroid(c);
                // Stepped/curved impermeable porous body in the interior:
                let in_body = pos[0] >= 0.04 && pos[0] <= 0.08 && pos[1] <= 0.045 && (pos[0] - 0.04 + pos[1]) >= 0.02;
                let eps = if in_body { 0.88 } else { 1.0 };
                por.eps[c] = eps;
                por.phi[c] = 1.0 - eps;
                st_fs.u[c] = u_fs * eps;

                // Non-uniform smooth interior state with uniform boundary values
                // (so outer boundary fluxes vanish and interior cylindrical sum == 0).
                let i_rel = ir as isize - ng as isize;
                let j_rel = jr as isize - ng as isize;
                let interior_bump = if (2..8).contains(&i_rel) && (1..6).contains(&j_rel) {
                    1.0
                } else {
                    0.0
                };
                let t_c = 500.0 + 400.0 * interior_bump * (PI * pos[0] / 0.10).sin();
                let ux_c = 25.0 * interior_bump * (PI * pos[1] / 0.08).sin();
                let rho_c = p_inf / (eos.r_gas() * t_c);
                st_cons.u[c] =
                    eos.prim_to_cons(&PrimVar::new(rho_c, ux_c, 0.0, 0.0, p_inf, t_c)) * eps;
            }
        }
    }

    let cl = AxisymInterfaceClosure::for_bulk_solid_fraction(0.12);
    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_tp_viscous_closure(
        &mesh,
        &mut st_fs,
        Some(&por),
        None,
        None,
        &eos,
        &visc,
        pr,
        Some(ViscousPorosityScaling::InterfaceAware),
        Some(cl),
        &mut bufs,
    );
    let k_inf = thermal_conductivity_cp(visc.mu(t_inf), eos.cp(t_inf), pr);
    let dx_min = mesh.spacing(0, 0).min(mesh.spacing(1, 0));
    let e_scale = k_inf * t_inf / (dx_min * dx_min);
    for j in 0..8 {
        for i in 0..10 {
            let c = mesh.idx(i, j, 0);
            let r = st_fs.rhs[c];
            assert!(
                r.rho.abs() < 1e-14
                    && r.rho_u.abs() < 1e-12
                    && r.rho_v.abs() < 1e-12
                    && r.rho_w.abs() < 1e-14
                    && r.rho_e.abs() / e_scale < 1e-12,
                "free-stream preservation violated at ({i},{j}): {:?} (e_scale={e_scale:.3e})",
                r
            );
        }
    }

    let ptr_ux = bufs.ux.as_ptr();
    let ptr_ge = bufs.grad_eps_x.as_ptr();
    let ptr_wx = bufs.width_x.as_ptr();
    assemble_axisym_tp_viscous_closure(
        &mesh,
        &mut st_cons,
        Some(&por),
        None,
        None,
        &eos,
        &visc,
        pr,
        Some(ViscousPorosityScaling::InterfaceAware),
        Some(cl),
        &mut bufs,
    );
    assert_eq!(bufs.ux.as_ptr(), ptr_ux, "ux buffer must not reallocate");
    assert_eq!(bufs.grad_eps_x.as_ptr(), ptr_ge, "grad_eps_x must not reallocate");
    assert_eq!(bufs.width_x.as_ptr(), ptr_wx, "width_x must not reallocate");

    // Cylindrical volume-weighted sum of energy & axial momentum RHS must vanish
    // (outer boundary faces have uniform T = 500 K, u = 0).
    let mut sum_e = 0.0;
    let mut sum_u = 0.0;
    let mut norm_e = 0.0;
    let mut norm_u = 0.0;
    for j in 0..8 {
        let dy = mesh.spacing(1, j);
        for i in 0..10 {
            let dx = mesh.spacing(0, i);
            let c = mesh.idx(i, j, 0);
            let r_m = mesh.cell_centroid(c)[1];
            let vol = r_m * dx * dy;
            sum_e += vol * st_cons.rhs[c].rho_e;
            sum_u += vol * st_cons.rhs[c].rho_u;
            norm_e += vol * st_cons.rhs[c].rho_e.abs();
            norm_u += vol * st_cons.rhs[c].rho_u.abs();
        }
    }
    assert!(norm_e > 1e-3 && norm_u > 1e-6);
    assert!(
        sum_e.abs() / norm_e < 1e-13,
        "cylindrical energy conservation mismatch: sum_e={sum_e:.3e} norm_e={norm_e:.3e}"
    );
    assert!(
        sum_u.abs() / norm_u < 1e-13,
        "cylindrical axial-momentum conservation mismatch: sum_u={sum_u:.3e} norm_u={norm_u:.3e}"
    );

    // 3. Diffusive CFL tightens appropriately with AxisymInterfaceClosure at phi_bulk = 0.12.
    let cfg_leg = AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.3);
    let cfg_cl = cfg_leg.clone().with_interface_closure(cl);
    let dt_leg = axisym_tp_viscous_cfl_dt(&mesh, &st_cons, Some(&por), None, &eos, &visc, pr, &cfg_leg);
    let dt_cl = axisym_tp_viscous_cfl_dt(&mesh, &st_cons, Some(&por), None, &eos, &visc, pr, &cfg_cl);
    assert!(
        dt_cl > 0.0 && dt_cl < dt_leg,
        "expected closure diffusive CFL dt ({dt_cl:.4e}) < legacy dt ({dt_leg:.4e})"
    );

    let visc_diff = Viscosity::Constant(0.05);
    let _ = compute_axisym_lts_local_dt(
        &mesh,
        &st_cons,
        Some(&por),
        None,
        &eos,
        &visc_diff,
        pr,
        Some(ViscousPorosityScaling::InterfaceAware),
        0.3,
        0.3,
        &mut bufs,
    );
    // Find an interface-straddling solid cell (i, j) where eps < 0.95 and a neighbor has eps == 1.0:
    let mut c_iface = None;
    for j in 0..8 {
        for i in 1..9 {
            let c = mesh.idx(i, j, 0);
            let cm = mesh.idx(i - 1, j, 0);
            if por.eps[c] < 0.95 && por.eps[cm] > 0.99 {
                c_iface = Some(c);
                break;
            }
        }
        if c_iface.is_some() {
            break;
        }
    }
    let c_iface = c_iface.expect("expected an axial fluid->solid interface cell");
    let dt_iface_leg = bufs.lts_scale[c_iface];
    let _ = compute_axisym_lts_local_dt_with_closure(
        &mesh,
        &st_cons,
        Some(&por),
        None,
        &eos,
        &visc_diff,
        pr,
        Some(ViscousPorosityScaling::InterfaceAware),
        Some(cl.with_normal_projection(false)),
        0.3,
        0.3,
        &mut bufs,
    );
    let dt_iface_cl = bufs.lts_scale[c_iface];
    assert!(
        dt_iface_cl > 0.0 && dt_iface_cl < dt_iface_leg,
        "expected closure LTS interface-cell dt ({dt_iface_cl:.4e}) < legacy ({dt_iface_leg:.4e})"
    );
}

#[test]
fn axisym_corner_ghost_bcs_fills_physical_corners_and_porosity() {
    let _mpi = mpi_test_guard();
    use field_core::BoundarySide;

    let eos = IdealGas::air();
    let x_edges = vec![0.0, 0.002, 0.005, 0.009, 0.014, 0.020];
    let y_edges = vec![0.0, 0.001, 0.003, 0.006, 0.010];
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 5,
        ny: 4,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.020, 0.010, 0.01],
        x_edges: Some(x_edges),
        y_edges: Some(y_edges),
        z_edges: None,
    });
    let [ni, nj, _] = mesh.dims();
    let ng = mesh.n_ghost();
    let n_tot = mesh.n_cells_total();

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [45.0, 3.0, 0.0],
            temp: 380.0,
            r_gas: eos.r_gas,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out: 95_000.0,
            r_gas: eos.r_gas,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, IsothermalWall::stationary(320.0));
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut state = new_cfd_state(n_tot);
    let mut por = PorosityField {
        eps: vec![1.0; n_tot],
        phi: vec![0.0; n_tot],
        deps_dt: vec![0.0; n_tot],
        solid_vol: vec![0.0; n_tot],
    };

    // Populate all cells with distinct non-uniform intrinsic states & porosities.
    let tot = mesh.total_dims();
    for jr in 0..tot[1] {
        for ir in 0..tot[0] {
            let c = mesh.idx_raw(ir, jr, ng);
            let eps = 0.55 + 0.04 * (ir as f64) + 0.03 * (jr as f64);
            let eps = eps.clamp(0.2, 0.98);
            por.eps[c] = eps;
            por.phi[c] = 1.0 - eps;
            let t = 350.0 + 12.0 * (ir as f64) + 18.0 * (jr as f64);
            let p = 100_000.0 + 400.0 * (ir as f64) - 250.0 * (jr as f64);
            let rho = p / (eos.r_gas * t);
            let ux = 25.0 + 2.0 * (ir as f64) + 1.5 * (jr as f64);
            let ur = 4.0 + 0.7 * (ir as f64) - 0.3 * (jr as f64);
            state.u[c] = eos.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps;
        }
    }

    // Poison the four 1st-ring corner ghosts so we prove they are overwritten.
    let corners = [
        (ng - 1, ng - 1, ng - 1, ng, BoundarySide::YLo),
        (ng + ni, ng - 1, ng + ni, ng, BoundarySide::YLo),
        (ng - 1, ng + nj, ng - 1, ng + nj - 1, BoundarySide::YHi),
        (ng + ni, ng + nj, ng + ni, ng + nj - 1, BoundarySide::YHi),
    ];
    let poison = ConsVar {
        rho: -999.0,
        rho_u: -999.0,
        rho_v: -999.0,
        rho_w: -999.0,
        rho_e: -999.0,
    };
    for &(ir_gh, jr_gh, _, _, _) in &corners {
        let c_gh = mesh.idx_raw(ir_gh, jr_gh, ng);
        state.u[c_gh] = poison;
        por.eps[c_gh] = 0.01;
        por.phi[c_gh] = 0.99;
    }

    let before_interior = state.u[mesh.idx(0, 0, 0)];
    fill_axisym_corner_ghost_bcs(&mesh, &mut state, Some(&mut por), &eos, Some(&bcs));

    assert_eq!(state.u[mesh.idx(0, 0, 0)].rho, before_interior.rho);
    for &(ir_gh, jr_gh, ir_src, jr_src, side) in &corners {
        let c_gh = mesh.idx_raw(ir_gh, jr_gh, ng);
        let c_src = mesh.idx_raw(ir_src, jr_src, ng);
        assert_eq!(por.eps[c_gh], por.eps[c_src]);
        assert_eq!(por.phi[c_gh], por.phi[c_src]);
        let e_src = por.eps[c_src];
        let expected = bcs
            .get(side)
            .ghost(&(state.u[c_src] * (1.0 / e_src)), side, &eos)
            * e_src;
        let diff = (state.u[c_gh].rho - expected.rho)
            .abs()
            .max((state.u[c_gh].rho_u - expected.rho_u).abs())
            .max((state.u[c_gh].rho_v - expected.rho_v).abs())
            .max((state.u[c_gh].rho_w - expected.rho_w).abs())
            .max((state.u[c_gh].rho_e - expected.rho_e).abs());
        assert!(
            diff < 1e-12,
            "corner ({ir_gh},{jr_gh}) diff={diff:.3e} (got {:?}, expected {:?})",
            state.u[c_gh],
            expected
        );
    }
}

#[test]
fn axisym_corner_ghost_bcs_ylo_symmetry_fallback_without_registry() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 4,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.008, 0.008, 0.01],
        ..Default::default()
    });
    let [ni, _, _] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut state = new_cfd_state(mesh.n_cells_total());
    let u_src = eos.prim_to_cons(&PrimVar::new(1.1, 30.0, 7.5, 0.0, 101_325.0, 320.0));
    state.u[mesh.idx_raw(ng - 1, ng, ng)] = u_src;
    state.u[mesh.idx_raw(ng + ni, ng, ng)] = u_src;

    fill_axisym_corner_ghost_bcs(&mesh, &mut state, None, &eos, None);

    for ir_gh in [ng - 1, ng + ni] {
        let u_gh = state.u[mesh.idx_raw(ir_gh, ng - 1, ng)];
        assert_eq!(u_gh.rho, u_src.rho);
        assert_eq!(u_gh.rho_u, u_src.rho_u);
        assert!((u_gh.rho_v + u_src.rho_v).abs() < 1e-14);
        assert_eq!(u_gh.rho_w, u_src.rho_w);
        assert_eq!(u_gh.rho_e, u_src.rho_e);
    }
}

#[test]
fn axisym_corner_ghost_bcs_periodic_full26_preserves_and_face_only_averages() {
    let _mpi = mpi_test_guard();
    use field_core::{HaloPeriodicity, HaloTopology};

    let eos = IdealGas::air();
    let cfg = UniformMeshConfig {
        nx: 6,
        ny: 6,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.01, 0.0],
        bounds_hi: [0.012, 0.022, 0.01],
        ..Default::default()
    };

    for (topology, expect_preserved) in
        [(HaloTopology::Full26, true), (HaloTopology::FaceOnly, false)]
    {
        let mesh = UniformMesh::from_config_periodic(
            &cfg,
            topology,
            HaloPeriodicity::on([true, true, false]),
        );
        let ng = mesh.n_ghost();
        let n_tot = mesh.n_cells_total();

        let mut state = new_cfd_state(n_tot);
        let mut por = PorosityField {
            eps: vec![0.8; n_tot],
            phi: vec![0.2; n_tot],
            deps_dt: vec![0.0; n_tot],
            solid_vol: vec![0.0; n_tot],
        };
        let u_x = eos.prim_to_cons(&PrimVar::new(1.2, 20.0, 2.0, 0.0, 100_000.0, 310.0));
        let u_y = eos.prim_to_cons(&PrimVar::new(1.0, 40.0, -4.0, 0.0, 105_000.0, 360.0));
        let u_diag = eos.prim_to_cons(&PrimVar::new(0.9, 10.0, 1.0, 0.0, 90_000.0, 340.0));

        let c_gh = mesh.idx_raw(ng - 1, ng - 1, ng);
        let c_ax_x = mesh.idx_raw(ng - 1, ng, ng);
        let c_ax_y = mesh.idx_raw(ng, ng - 1, ng);
        state.u[c_ax_x] = u_x;
        state.u[c_ax_y] = u_y;
        state.u[c_gh] = u_diag;
        por.eps[c_ax_x] = 0.6;
        por.phi[c_ax_x] = 0.4;
        por.eps[c_ax_y] = 0.9;
        por.phi[c_ax_y] = 0.1;
        por.eps[c_gh] = 0.5;
        por.phi[c_gh] = 0.5;

        fill_axisym_corner_ghost_bcs(&mesh, &mut state, Some(&mut por), &eos, None);

        if expect_preserved {
            assert_eq!(state.u[c_gh].rho, u_diag.rho);
            assert_eq!(por.eps[c_gh], 0.5);
        } else {
            let expected_u = (u_x + u_y) * 0.5;
            assert!((state.u[c_gh].rho - expected_u.rho).abs() < 1e-14);
            assert!((state.u[c_gh].rho_u - expected_u.rho_u).abs() < 1e-14);
            assert!((state.u[c_gh].rho_v - expected_u.rho_v).abs() < 1e-14);
            assert!((state.u[c_gh].rho_e - expected_u.rho_e).abs() < 1e-14);
            assert!((por.eps[c_gh] - 0.75).abs() < 1e-14);
            assert!((por.phi[c_gh] - 0.25).abs() < 1e-14);
        }
    }
}

#[test]
fn axisym_porous_plugin_auto_registers_corner_ghost_bcs_in_preflux() {
    let _mpi = mpi_test_guard();
    use field_core::{BoundarySide, CommPlugin, FieldRegistryPlugin, HaloTopology, UniformMeshPlugin};

    let eos = IdealGas::air();
    let cfg = UniformMeshConfig {
        nx: 8,
        ny: 6,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.01],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [35.0, 2.0, 0.0],
            temp: 360.0,
            r_gas: eos.r_gas,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out: 98_000.0,
            r_gas: eos.r_gas,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, IsothermalWall::stationary(310.0));
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let eps_fn = |x: Vec3| -> f64 { 0.7 + 0.15 * (TAU * x[0] / 0.016).sin() };
    let init_fn = move |x: Vec3| -> ConsVar {
        let g = IdealGas::air();
        let eps = eps_fn(x);
        let t = 340.0 + 25.0 * (x[1] / 0.012);
        let p = 100_000.0;
        let rho = p / (g.r_gas * t);
        g.prim_to_cons(&PrimVar::new(rho, 30.0, 4.0 * (x[1] / 0.012), 0.0, p, t)) * eps
    };

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(cfg).with_halo_topology(HaloTopology::Full26))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs.clone()))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.2,
            fixed_dt: Some(0.0),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(AxisymPorousPlugin::<UniformMesh>::interface_aware());
    app.add_resource(Viscosity::Sutherland);
    app.prepare();

    // Poison all four 1st-ring corner ghosts before running a zero-dt step.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let [ni, nj, _] = mesh.dims();
        let ng = mesh.n_ghost();
        for &(ir, jr) in &[
            (ng - 1, ng - 1),
            (ng + ni, ng - 1),
            (ng - 1, ng + nj),
            (ng + ni, ng + nj),
        ] {
            let c = mesh.idx_raw(ir, jr, ng);
            st.u[c] = ConsVar {
                rho: -1.0,
                rho_u: -1.0,
                rho_v: -1.0,
                rho_w: -1.0,
                rho_e: -1.0,
            };
            por.eps[c] = 0.01;
            por.phi[c] = 0.99;
        }
    }

    // One step executes Halo -> Boundary -> PreFlux (auto-registered corner BCs) -> Flux -> Update (dt = 0).
    app.run();

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let [ni, nj, _] = mesh.dims();
    let ng = mesh.n_ghost();
    for &(ir_gh, jr_gh, ir_src, jr_src, side) in &[
        (ng - 1, ng - 1, ng - 1, ng, BoundarySide::YLo),
        (ng + ni, ng - 1, ng + ni, ng, BoundarySide::YLo),
        (ng - 1, ng + nj, ng - 1, ng + nj - 1, BoundarySide::YHi),
        (ng + ni, ng + nj, ng + ni, ng + nj - 1, BoundarySide::YHi),
    ] {
        let c_gh = mesh.idx_raw(ir_gh, jr_gh, ng);
        let c_src = mesh.idx_raw(ir_src, jr_src, ng);
        assert_eq!(por.eps[c_gh], por.eps[c_src]);
        let e_src = por.eps[c_src];
        let expected = bcs
            .get(side)
            .ghost(&(st.u[c_src] * (1.0 / e_src)), side, &eos)
            * e_src;
        let diff = (st.u[c_gh].rho - expected.rho)
            .abs()
            .max((st.u[c_gh].rho_u - expected.rho_u).abs())
            .max((st.u[c_gh].rho_v - expected.rho_v).abs())
            .max((st.u[c_gh].rho_e - expected.rho_e).abs());
        assert!(
            diff < 1e-13,
            "auto-registered corner ({ir_gh},{jr_gh}) diff={diff:.3e}"
        );
    }
}
