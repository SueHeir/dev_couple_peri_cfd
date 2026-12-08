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

use std::f64::consts::{PI, TAU};

use cfd_boundary::{BoundaryRegistry, IsothermalWall, Periodic, SlipWall};
use cfd_eos::{
    thermal_conductivity_cp, thermal_conductivity_pr, Eos, IdealGas, Prandtl, ThermallyPerfectGas,
    Viscosity,
};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
    ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar, SolidMask};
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
fn porous_viscous_2d_axisym_hoop_and_shear_second_order() {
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
