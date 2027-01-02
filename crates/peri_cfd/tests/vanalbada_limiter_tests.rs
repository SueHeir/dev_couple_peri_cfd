//! Unit and smooth-flow verification tests for `IntrinsicLimiter::VanAlbada`
//! alongside `IntrinsicLimiter::Minmod` and `IntrinsicLimiter::MonotonizedCentral`:
//! symmetry, TVD Sweby bounds, monotonicity, free-stream preservation, and
//! 2nd-order smooth-flow accuracy.

mod common;

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    advance_to_time_target, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig,
    SolverPlugin, TimeTargetPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const GAMMA: f64 = 1.4;

const TVD_LIMITERS: [IntrinsicLimiter; 3] = [
    IntrinsicLimiter::Minmod,
    IntrinsicLimiter::VanAlbada,
    IntrinsicLimiter::MonotonizedCentral,
];

fn make_mesh_cfg(nx: usize, ny: usize, nz: usize, hi: Vec3) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: hi,
        ..Default::default()
    }
}

// ─── 1. Symmetry, consistency, and C¹ smoothness ────────────────────────────

#[test]
fn limiter_symmetry_consistency_and_van_albada_c1_smoothness() {
    let _mpi = mpi_test_guard();
    let vals = [
        -100.0, -3.7, -1.0, -0.25, -1e-4, 0.0, 1e-4, 0.25, 1.0, 3.7, 100.0,
    ];

    for lim in TVD_LIMITERS {
        for &a in &vals {
            for &b in &vals {
                let s_ab = lim.limit(a, b);
                let s_ba = lim.limit(b, a);
                assert!(
                    (s_ab - s_ba).abs() <= 1e-14 * (s_ab.abs().max(1.0)),
                    "{lim:?}: argument symmetry violated for ({a}, {b}): {s_ab} vs {s_ba}"
                );

                let s_neg = lim.limit(-a, -b);
                assert!(
                    (s_neg + s_ab).abs() <= 1e-14 * (s_ab.abs().max(1.0)),
                    "{lim:?}: odd sign symmetry violated for ({a}, {b}): {s_neg} vs -{s_ab}"
                );
            }
        }

        // Exact linear reproduction: limit(s, s) == s (for |s| >> 1e-15).
        for &s in &[-50.0, -1.5, -0.1, 0.1, 1.5, 50.0] {
            let out = lim.limit(s, s);
            assert!(
                (out - s).abs() <= 1e-13 * s.abs(),
                "{lim:?}: linear reproduction failed at s={s}: got {out}"
            );
        }

        // Positive homogeneity: limit(k*a, k*b) == k * limit(a, b) for k > 0.
        for &k in &[0.05, 2.5, 40.0] {
            let lhs = lim.limit(k * 1.2, k * 3.4);
            let rhs = k * lim.limit(1.2, 3.4);
            assert!(
                (lhs - rhs).abs() <= 1e-13 * rhs.abs(),
                "{lim:?}: positive homogeneity failed at k={k}: {lhs} vs {rhs}"
            );
        }

        // Sweby ratio symmetry: phi(r) / r == phi(1/r) for all r > 0.
        for exp in -40..=40 {
            let r = 10.0f64.powf(exp as f64 / 10.0);
            let phi_r = lim.limit(r, 1.0);
            let phi_inv = lim.limit(1.0 / r, 1.0);
            let err = (phi_r / r - phi_inv).abs();
            assert!(
                err <= 1e-12 * phi_inv.abs().max(1.0),
                "{lim:?}: Sweby ratio symmetry violated at r={r:.3e}: phi(r)/r={} vs phi(1/r)={}",
                phi_r / r,
                phi_inv
            );
        }
    }

    // C¹ differentiability of VanAlbada at r = 1: phi'(1-) == phi'(1+) == 0.5.
    let h = 1e-6;
    let va = IntrinsicLimiter::VanAlbada;
    let d_left = (va.limit(1.0, 1.0) - va.limit(1.0 - h, 1.0)) / h;
    let d_right = (va.limit(1.0 + h, 1.0) - va.limit(1.0, 1.0)) / h;
    assert!(
        (d_left - 0.5).abs() <= 1e-5 && (d_right - 0.5).abs() <= 1e-5,
        "VanAlbada should be C¹ at r=1 with slope 0.5: left={d_left:.6}, right={d_right:.6}"
    );
    assert!(
        (d_right - d_left).abs() <= 1e-5,
        "VanAlbada derivative jump at r=1: left={d_left:.6}, right={d_right:.6}"
    );

    // Contrast: Minmod has a derivative kink at r = 1 (left = 1.0, right = 0.0).
    let mm = IntrinsicLimiter::Minmod;
    let mm_left = (mm.limit(1.0, 1.0) - mm.limit(1.0 - h, 1.0)) / h;
    let mm_right = (mm.limit(1.0 + h, 1.0) - mm.limit(1.0, 1.0)) / h;
    assert!((mm_left - 1.0).abs() <= 1e-6 && mm_right.abs() <= 1e-6);
}

// ─── 2. TVD Sweby bounds and exact pointwise limiter ordering ───────────────

#[test]
fn limiter_tvd_sweby_bounds_and_ordering() {
    let _mpi = mpi_test_guard();
    // Extrema clipping: a * b <= 0 => limit(a, b) == 0.
    for lim in TVD_LIMITERS {
        for &(a, b) in &[
            (0.0, 0.0),
            (0.0, 1.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (1.0, -1.0),
            (-2.5, 0.3),
            (1e-6, -1e-6),
        ] {
            assert_eq!(
                lim.limit(a, b),
                0.0,
                "{lim:?}: failed to clip extremum ({a}, {b})"
            );
        }
    }

    // Sweby TVD region + 2nd-order TVD bounds + exact ordering for all r > 0:
    //   0 <= min(r, 1) == phi_Minmod(r) <= phi_VanAlbada(r) <= phi_MC(r) <= min(2r, 2).
    for k in 0..=400 {
        let r = 10.0f64.powf(-4.0 + 8.0 * (k as f64 / 400.0));
        let phi_mm = IntrinsicLimiter::Minmod.limit(r, 1.0);
        let phi_va = IntrinsicLimiter::VanAlbada.limit(r, 1.0);
        let phi_mc = IntrinsicLimiter::MonotonizedCentral.limit(r, 1.0);

        let lo_2nd = r.min(1.0);
        let hi_2nd = r.clamp(1.0, 2.0).min(2.0 * r);
        let tvd_hi = (2.0 * r).min(2.0);

        for (lim, phi) in [
            (IntrinsicLimiter::Minmod, phi_mm),
            (IntrinsicLimiter::VanAlbada, phi_va),
            (IntrinsicLimiter::MonotonizedCentral, phi_mc),
        ] {
            assert!(
                phi >= -1e-15 && phi <= tvd_hi + 1e-14,
                "{lim:?} outside Sweby TVD bound at r={r:.3e}: phi={phi:.6e}, hi={tvd_hi:.6e}"
            );
            assert!(
                phi >= lo_2nd - 1e-13 && phi <= hi_2nd + 1e-13,
                "{lim:?} outside 2nd-order Sweby region at r={r:.3e}: phi={phi:.6e}, [{lo_2nd:.6e}, {hi_2nd:.6e}]"
            );
        }

        assert!(
            phi_mm <= phi_va + 1e-14 && phi_va <= phi_mc + 1e-14,
            "expected Minmod <= VanAlbada <= MC at r={r:.3e}: ({phi_mm:.6e}, {phi_va:.6e}, {phi_mc:.6e})"
        );
    }
}

// ─── 3. TVD monotonicity on a 1-D contact discontinuity ────────────────────

#[test]
fn limiter_tvd_monotonicity_on_step_contact() {
    let _mpi = mpi_test_guard();
    let run_contact = |limiter: IntrinsicLimiter| -> (f64, f64, f64) {
        let nx = 64usize;
        let eps0 = 0.80;
        let u0 = 50.0;
        let p0 = 101_325.0;
        let rho_lo = 1.0;
        let rho_hi = 2.0;

        let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
        let init = move |x: Vec3| {
            let eos = IdealGas::air();
            let rho = if x[0] >= 0.25 && x[0] <= 0.75 {
                rho_hi
            } else {
                rho_lo
            };
            let t = p0 / (rho * R_GAS);
            eos.prim_to_cons(&PrimVar::new(rho, u0, 0.0, 0.0, p0, t)) * eps0
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(move |_| eps0))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov, limiter,
            ))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(TimeTargetPlugin::new(4e-3))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }));

        app.prepare();
        let _ = advance_to_time_target(&mut app);

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let ng = mesh.n_ghost();

        let mut rho_min = f64::INFINITY;
        let mut rho_max = f64::NEG_INFINITY;
        let mut max_grad = 0.0f64;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let c_next = mesh.idx_raw(((i + 1) % nx) + ng, ng, ng);
            let r = state.u[c].rho / por.eps[c];
            let r_next = state.u[c_next].rho / por.eps[c_next];
            rho_min = rho_min.min(r);
            rho_max = rho_max.max(r);
            max_grad = max_grad.max((r_next - r).abs());
        }
        (rho_min, rho_max, max_grad)
    };

    let (min_mm, max_mm, grad_mm) = run_contact(IntrinsicLimiter::Minmod);
    let (min_va, max_va, grad_va) = run_contact(IntrinsicLimiter::VanAlbada);
    let (min_mc, max_mc, grad_mc) = run_contact(IntrinsicLimiter::MonotonizedCentral);
    let (min_un, max_un, _) = run_contact(IntrinsicLimiter::Unlimited);

    // Minmod and VanAlbada stay strictly within [1, 2] to round-off.
    for (name, rmin, rmax) in [("Minmod", min_mm, max_mm), ("VanAlbada", min_va, max_va)] {
        assert!(
            rmin >= 1.0 - 1e-10 && rmax <= 2.0 + 1e-10,
            "{name}: TVD bounds violated on contact: [{rmin:.12}, {rmax:.12}]"
        );
    }
    // MonotonizedCentral sits on the upper Sweby boundary; under component-wise
    // conserved-variable limiting it stays within 1e-4 while Unlimited exhibits
    // >1% Gibbs undershoot/overshoot.
    assert!(
        min_mc >= 1.0 - 1e-4 && max_mc <= 2.0 + 1e-4,
        "MonotonizedCentral: contact bounds exceeded 1e-4: [{min_mc:.12}, {max_mc:.12}]"
    );
    assert!(
        min_un < 1.0 - 1e-2 || max_un > 2.0 + 1e-2,
        "negative control: Unlimited should exhibit Gibbs overshoot on step contact: [{min_un:.6}, {max_un:.6}]"
    );

    // VanAlbada and MonotonizedCentral should resolve the contact more sharply than Minmod.
    assert!(
        grad_va > grad_mm && grad_mc > grad_mm,
        "expected sharper contact for VanAlbada/MC than Minmod: grad_mm={grad_mm:.4}, grad_va={grad_va:.4}, grad_mc={grad_mc:.4}"
    );
}

// ─── 4. Free-stream preservation across a sharp porosity jump ───────────────

#[test]
fn limiter_freestream_preservation_across_porosity_jump() {
    let _mpi = mpi_test_guard();
    let rho0 = 1.2;
    let u_inf = 50.0;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    for lim in TVD_LIMITERS {
        let cfg_mesh = make_mesh_cfg(16, 16, 1, [1.0, 1.0, 0.1]);
        let eps_fn = |x: Vec3| if x[1] >= 0.25 && x[1] <= 0.75 { 0.75 } else { 1.0 };
        let init = move |x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, u_inf, 0.0, 0.0, p0, t0)) * eps_fn(x)
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(Rusanov, lim))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: None,
                viscous: false,
            }));

        app.prepare();
        for _ in 0..30 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let eos = IdealGas::air();

        let mut max_drho = 0.0f64;
        let mut max_du = 0.0f64;
        let mut max_dp = 0.0f64;
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
            max_drho = max_drho.max((prim.rho - rho0).abs() / rho0);
            max_du = max_du.max(((prim.u - u_inf).powi(2) + prim.v.powi(2) + prim.w.powi(2)).sqrt());
            max_dp = max_dp.max((prim.p - p0).abs() / p0);
        }
        assert!(max_drho < 1e-13, "{lim:?}: freestream drho={max_drho:.3e}");
        assert!(max_du < 1e-11, "{lim:?}: freestream du={max_du:.3e}");
        assert!(max_dp < 1e-13, "{lim:?}: freestream dp={max_dp:.3e}");
    }
}

// ─── 5. 2nd-order smooth-flow accuracy alongside Minmod & MonotonizedCentral ─

#[test]
fn limiter_second_order_smooth_flow_accuracy() {
    let _mpi = mpi_test_guard();
    const K: f64 = 2.0 * PI;
    const OMEGA: f64 = 200.0;
    const EPS0: f64 = 0.85;
    const A_EPS: f64 = 0.10;
    const RHO0: f64 = 1.2;
    const A_RHO: f64 = 0.15;
    const U0: f64 = 40.0;
    const A_U: f64 = 10.0;
    const P0: f64 = 100_000.0;
    const A_P: f64 = 5_000.0;

    fn eps_fn(x: f64) -> (f64, f64) {
        (EPS0 + A_EPS * (K * x).sin(), A_EPS * K * (K * x).cos())
    }

    fn exact_cons(x: f64, t: f64) -> ConsVar {
        let (eps, _) = eps_fn(x);
        let rho = RHO0 + A_RHO * (K * x - OMEGA * t).sin();
        let u = U0 + A_U * (K * x - OMEGA * t).cos();
        let p = P0 + A_P * (K * x + OMEGA * t).sin();
        let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
        ConsVar::new(eps * rho, eps * rho * u, 0.0, 0.0, eps * rho_e)
    }

    fn source_fn(x: f64, t: f64) -> ConsVar {
        let (eps, deps_dx) = eps_fn(x);
        let phi_m = K * x - OMEGA * t;
        let phi_p = K * x + OMEGA * t;

        let rho = RHO0 + A_RHO * phi_m.sin();
        let drho_dt = -A_RHO * OMEGA * phi_m.cos();
        let drho_dx = A_RHO * K * phi_m.cos();

        let u = U0 + A_U * phi_m.cos();
        let du_dt = A_U * OMEGA * phi_m.sin();
        let du_dx = -A_U * K * phi_m.sin();

        let p = P0 + A_P * phi_p.sin();
        let dp_dt = A_P * OMEGA * phi_p.cos();
        let dp_dx = A_P * K * phi_p.cos();

        let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
        let drhoe_dt = dp_dt / (GAMMA - 1.0) + 0.5 * drho_dt * u * u + rho * u * du_dt;
        let drhoe_dx = dp_dx / (GAMMA - 1.0) + 0.5 * drho_dx * u * u + rho * u * du_dx;

        let s_rho = eps * drho_dt + deps_dx * rho * u + eps * (drho_dx * u + rho * du_dx);
        let d_rhou_dt = drho_dt * u + rho * du_dt;
        let d_rhou2_dx = drho_dx * u * u + 2.0 * rho * u * du_dx;
        let s_rhou =
            eps * d_rhou_dt + deps_dx * rho * u * u + eps * d_rhou2_dx + eps * dp_dx;
        let h = rho_e + p;
        let dh_dx = drhoe_dx + dp_dx;
        let s_rhoe = eps * drhoe_dt + deps_dx * h * u + eps * (dh_dx * u + h * du_dx);

        ConsVar::new(s_rho, s_rhou, 0.0, 0.0, s_rhoe)
    }

    // Part A: Exact 2nd-order MUSCL reconstruction on a smooth monotone function
    // f(x) = exp(1.2 * x) on fixed interior subdomain [0.1, 0.9] where r = 1 + O(h) > 0.
    for lim in TVD_LIMITERS {
        let recon_err = |n: usize| -> f64 {
            let h = 1.0 / n as f64;
            let f = |x: f64| (1.2 * x).exp();
            let mut max_err = 0.0f64;
            for i in 1..(n - 1) {
                let xc = (i as f64 + 0.5) * h;
                if !(0.1..=0.9).contains(&xc) {
                    continue;
                }
                let xm = (i as f64 - 0.5) * h;
                let xp = (i as f64 + 1.5) * h;
                let fwd = f(xp) - f(xc);
                let bwd = f(xc) - f(xm);
                let slope = lim.limit(fwd, bwd);
                let f_face_rec = f(xc) + 0.5 * slope;
                let f_face_exact = f(xc + 0.5 * h);
                max_err = max_err.max((f_face_rec - f_face_exact).abs());
            }
            max_err
        };
        let e32 = recon_err(32);
        let e64 = recon_err(64);
        let order = (e32 / e64).log2();
        assert!(
            order >= 1.95,
            "{lim:?}: smooth monotone reconstruction order {order:.3} < 1.95 (e32={e32:.3e}, e64={e64:.3e})"
        );
    }

    // Part B: Full time-dependent 1-D periodic porous Euler MMS on nx = 64, 128.
    // Returns (global L1 error, global L2 error, away-from-extrema L2 error).
    let run_mms = |nx: usize, limiter: IntrinsicLimiter| -> (f64, f64, f64) {
        let t_end = 5e-4;
        let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(move |x: Vec3| exact_cons(x[0], 0.0)))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(move |x: Vec3| eps_fn(x[0]).0))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov, limiter,
            ))
            .add_plugins(MmsSourcePlugin::<UniformMesh>::new(move |x: Vec3, t: f64| {
                source_fn(x[0], t)
            }))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(TimeTargetPlugin::new(t_end))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }));

        app.prepare();
        let _ = advance_to_time_target(&mut app);

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();

        let mut l1_err = 0.0;
        let mut l1_norm = 0.0;
        let mut l2_sq = 0.0;
        let mut norm_sq = 0.0;
        let mut mono_l2_sq = 0.0;
        let mut mono_norm_sq = 0.0;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let xc = mesh.cell_centroid(c);
            let ex = exact_cons(xc[0], t_end);
            let diff = (state.u[c].rho - ex.rho).abs();
            l1_err += diff;
            l1_norm += ex.rho.abs();
            l2_sq += diff * diff;
            norm_sq += ex.rho * ex.rho;
            // Monotone regions away from sine/cosine extrema (|cos(phase)| > 0.35).
            let phase = K * xc[0] - OMEGA * t_end;
            if phase.cos().abs() > 0.35 && phase.sin().abs() > 0.35 {
                mono_l2_sq += diff * diff;
                mono_norm_sq += ex.rho * ex.rho;
            }
        }
        (
            l1_err / l1_norm,
            (l2_sq / norm_sq).sqrt(),
            (mono_l2_sq / mono_norm_sq).sqrt(),
        )
    };

    let (va_l1_64, va_l2_64, va_m_64) = run_mms(64, IntrinsicLimiter::VanAlbada);
    let (va_l1_128, va_l2_128, va_m_128) = run_mms(128, IntrinsicLimiter::VanAlbada);
    let va_ord_l1 = (va_l1_64 / va_l1_128).log2();
    let va_ord_mono = (va_m_64 / va_m_128).log2();
    assert!(
        va_ord_l1 >= 1.80 && va_ord_mono >= 1.85,
        "VanAlbada smooth-flow convergence below 2nd order: L1={va_ord_l1:.3}, mono_L2={va_ord_mono:.3} (64: {va_l1_64:.3e}/{va_m_64:.3e}, 128: {va_l1_128:.3e}/{va_m_128:.3e})"
    );

    let (mc_l1_64, mc_l2_64, mc_m_64) = run_mms(64, IntrinsicLimiter::MonotonizedCentral);
    let (mc_l1_128, mc_l2_128, mc_m_128) = run_mms(128, IntrinsicLimiter::MonotonizedCentral);
    let mc_ord_l1 = (mc_l1_64 / mc_l1_128).log2();
    let mc_ord_mono = (mc_m_64 / mc_m_128).log2();
    assert!(
        mc_ord_l1 >= 1.80 && mc_ord_mono >= 1.85,
        "MonotonizedCentral smooth-flow convergence below 2nd order: L1={mc_ord_l1:.3}, mono_L2={mc_ord_mono:.3}"
    );

    let (mm_l1_64, _mm_l2_64, _mm_m_64) = run_mms(64, IntrinsicLimiter::Minmod);
    let (mm_l1_128, mm_l2_128, _mm_m_128) = run_mms(128, IntrinsicLimiter::Minmod);
    let mm_ord_l1 = (mm_l1_64 / mm_l1_128).log2();
    assert!(
        mm_ord_l1 >= 1.4,
        "Minmod smooth-flow convergence stalled: L1={mm_ord_l1:.3} (64: {mm_l1_64:.3e}, 128: {mm_l1_128:.3e})"
    );

    // VanAlbada and MonotonizedCentral are strictly more accurate than Minmod on smooth flow.
    assert!(
        va_l2_128 < mm_l2_128 && mc_l2_128 < mm_l2_128 && va_l1_128 < mm_l1_128 && mc_l1_128 < mm_l1_128,
        "expected VanAlbada ({va_l1_128:.3e}/{va_l2_128:.3e}) and MC ({mc_l1_128:.3e}/{mc_l2_128:.3e}) to beat Minmod ({mm_l1_128:.3e}/{mm_l2_128:.3e})"
    );
    let _ = (va_l2_64, mc_l2_64);
}
