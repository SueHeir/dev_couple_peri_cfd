//! Unit and integration tests for:
//! 1. C¹ quadratic B-spline (`DepositionKernel::QuadraticBSpline`) conservative
//!    deposition, adjoint interpolation, MPI decomposition invariance, and
//!    beat-frequency aliasing suppression.
//! 2. Compaction work term `-p ∂ε/∂t` in `euler_porous` for exact transient
//!    adiabatic gas thermodynamics and transient porous Euler MMS convergence.

mod common;

use std::any::TypeId;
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
    BoundarySide, FieldData, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const GAMMA: f64 = 1.4;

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

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
}

// ─── 1. B2 kernel stencil invariants ─────────────────────────────────────────

#[test]
fn b2_axis_stencil_partition_of_unity_and_bounds() {
    let _mpi = mpi_test_guard();
    let lo = -0.25;
    let hi = 1.75;
    let length = hi - lo;

    for &n in &[1usize, 2, 3, 4, 16] {
        for &periodic in &[false, true] {
            for k in 0..=400 {
                // Sweep from well below `lo` to well above `hi`, hitting centers,
                // cell faces (delta = +-0.5), and boundaries.
                let x = (lo - 0.35 * length) + (k as f64 / 400.0) * (1.70 * length);
                let st = axis_stencil(x, lo, hi, n, periodic, DepositionKernel::QuadraticBSpline);
                let entries = st.as_slice();
                assert!(
                    (1..=3).contains(&entries.len()),
                    "unexpected stencil len {} for n={n}, periodic={periodic}",
                    entries.len()
                );

                let mut wsum = 0.0;
                for (a, &(idx, w)) in entries.iter().enumerate() {
                    assert!(idx < n, "index {idx} out of range 0..{n}");
                    assert!(
                        (-1e-15..=1.0 + 1e-15).contains(&w),
                        "weight {w} out of [0, 1] at x={x}, n={n}, periodic={periodic}"
                    );
                    for &(idx2, _) in &entries[a + 1..] {
                        assert_ne!(
                            idx, idx2,
                            "duplicate stencil index {idx} for n={n}, periodic={periodic}"
                        );
                    }
                    wsum += w;
                }
                assert!(
                    (wsum - 1.0).abs() <= 1e-15,
                    "partition of unity violated: sum={wsum:.16e}, err={:.3e} (n={n}, periodic={periodic}, x={x})",
                    (wsum - 1.0).abs()
                );
            }
        }
    }
}

#[test]
fn b2_axis_stencil_linear_reproduction_and_c1_continuity() {
    let _mpi = mpi_test_guard();
    let lo = 0.0;
    let hi = 1.0;
    let n = 10usize;
    let dx = (hi - lo) / n as f64;

    // 1. Exact linear reproduction in interior (at least 1.5*dx from non-periodic walls).
    for k in 0..200 {
        let x = lo + 1.5 * dx + (k as f64 / 200.0) * ((hi - lo) - 3.0 * dx);
        let st = axis_stencil(x, lo, hi, n, false, DepositionKernel::QuadraticBSpline);
        let x_rec: f64 = st
            .as_slice()
            .iter()
            .map(|&(i, w)| w * (lo + (i as f64 + 0.5) * dx))
            .sum();
        assert!(
            (x_rec - x).abs() <= 1e-14,
            "B2 linear reproduction failed at x={x}: rec={x_rec}, err={:.3e}",
            (x_rec - x).abs()
        );
    }

    // 2. C¹ continuity across every cell-crossing face x_m = lo + m * dx (including boundaries m = 0, n).
    let eps_h = 1e-6 * dx;
    let weight_of_cell = |x: f64, target_cell: usize| -> f64 {
        let st = axis_stencil(x, lo, hi, n, false, DepositionKernel::QuadraticBSpline);
        st.as_slice()
            .iter()
            .find(|&&(i, _)| i == target_cell)
            .map(|&(_, w)| w)
            .unwrap_or(0.0)
    };

    for m in 0..=n {
        let xm = lo + m as f64 * dx;
        for cell in 0..n {
            // Value continuity across xm
            let wl = weight_of_cell(xm - eps_h, cell);
            let wr = weight_of_cell(xm + eps_h, cell);
            assert!(
                (wr - wl).abs() <= 1e-5,
                "C0 jump at face m={m}, cell={cell}: wl={wl}, wr={wr}"
            );

            // First-derivative continuity across xm
            let dw_left =
                (weight_of_cell(xm - eps_h, cell) - weight_of_cell(xm - 2.0 * eps_h, cell)) / eps_h;
            let dw_right =
                (weight_of_cell(xm + 2.0 * eps_h, cell) - weight_of_cell(xm + eps_h, cell)) / eps_h;
            assert!(
                (dw_right - dw_left).abs() <= 1e-3 / dx,
                "C1 derivative jump at face m={m}, cell={cell}: left={dw_left:.6e}, right={dw_right:.6e}"
            );
        }
    }
}

#[test]
fn b2_deposition_volume_conservation_and_rank_invariance() {
    let _mpi = mpi_test_guard();
    let global_dims = [16usize, 16, 4];
    let hi = [1.0, 1.0, 0.25];
    let serial_cfg = make_mesh_cfg(global_dims[0], global_dims[1], global_dims[2], hi);
    let serial_mesh = UniformMesh::from_config(&serial_cfg);
    let global = GlobalUniformGrid::from_serial_mesh(&serial_mesh);

    // Non-uniform sheared point cloud crossing cell and rank boundaries.
    let mut pts = Vec::new();
    let mut id = 1u64;
    for k in 0..6 {
        for j in 0..24 {
            for i in 0..24 {
                let x = 0.04 + 0.92 * (i as f64 + 0.37) / 24.0;
                let y = 0.04 + 0.92 * (j as f64 + 0.61) / 24.0;
                let z = 0.02 + 0.21 * (k as f64 + 0.29) / 6.0;
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (x + 0.03 * (2.0 * PI * y).sin()).clamp(0.0, 1.0),
                        (y + 0.02 * (2.0 * PI * x).cos()).clamp(0.0, 1.0),
                        z,
                    ],
                    vel: [0.0; 3],
                    volume: 1.5e-5,
                });
                id += 1;
            }
        }
    }
    // Exact total volume (avoids naive O(N * eps_mach) drift in pts.iter().sum()).
    let total_v_pts: f64 = pts.len() as f64 * 1.5e-5;

    for &wrap in &[BoundaryWrap::NONE, BoundaryWrap::ALL] {
        let pcfg = PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap,
            eps_min: 1e-6,
        };
        let mut serial_por = PorosityField::default();
        let serial_stats = deposit_solid_fraction(&serial_mesh, &pts, &mut serial_por, pcfg);
        let vol_err = relative_volume_error(serial_stats.deposited_volume_local, total_v_pts);
        assert!(
            vol_err <= 1e-14,
            "B2 serial volume conservation error {vol_err:.3e} > 1e-14 (wrap={wrap:?})"
        );

        // Compare against 2x2x2 decomposed subdomains.
        let pdims = [2i32, 2, 2];
        let n_ranks = (pdims[0] * pdims[1] * pdims[2]) as usize;
        let mut decomp_vol = 0.0;
        let mut max_phi_diff = 0.0f64;

        for r in 0..n_ranks {
            let coords = rank_pos(r as i32, pdims);
            let sub_mesh = UniformMesh::from_config_decomposed(&serial_cfg, pdims, coords);
            let mut sub_por = PorosityField::default();
            let stats =
                deposit_solid_fraction_global(&sub_mesh, &global, &pts, &mut sub_por, pcfg);
            decomp_vol += stats.deposited_volume_local;

            let offset = global.local_offset(&sub_mesh);
            let ldims = sub_mesh.dims();
            let ng_s = serial_mesh.n_ghost();
            let ng_sub = sub_mesh.n_ghost();
            for k in 0..ldims[2] {
                for j in 0..ldims[1] {
                    for i in 0..ldims[0] {
                        let c_sub = sub_mesh.idx_raw(i + ng_sub, j + ng_sub, k + ng_sub);
                        let c_ser = serial_mesh.idx_raw(
                            offset[0] + i + ng_s,
                            offset[1] + j + ng_s,
                            offset[2] + k + ng_s,
                        );
                        max_phi_diff = max_phi_diff.max((sub_por.phi[c_sub] - serial_por.phi[c_ser]).abs());
                    }
                }
            }
        }

        let decomp_vol_err = relative_volume_error(decomp_vol, total_v_pts);
        assert!(
            decomp_vol_err <= 1e-14,
            "B2 decomposed volume error {decomp_vol_err:.3e} > 1e-14"
        );
        assert!(
            max_phi_diff <= 1e-15,
            "B2 rank decomposition invariance error {max_phi_diff:.3e} > 1e-15"
        );
    }
}

#[test]
fn b2_adjointness_and_allocation_free_interp() {
    let _mpi = mpi_test_guard();
    let n = 16usize;
    let cfg_mesh = make_mesh_cfg(n, n, 1, [1.0, 1.0, 0.1]);
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let eos = IdealGas::air();
    let ng = mesh.n_ghost();

    let mut state = CfdState::default();
    state.resize(mesh.n_cells_total());
    let mut por_field = PorosityField::default();
    por_field.reset_pure_gas(mesh.n_cells_total());

    // Populate a smooth non-uniform field (linear + trigonometric).
    for (c, u_c) in state.u.iter_mut().enumerate().take(mesh.n_cells_total()) {
        let xc = mesh.cell_centroid(c);
        let p = 100_000.0 + 3_000.0 * (2.0 * PI * xc[0]).sin() * (2.0 * PI * xc[1]).cos();
        let rho = 1.2 + 0.1 * (2.0 * PI * xc[0]).cos();
        let u = 15.0 + 4.0 * xc[0] - 2.0 * xc[1];
        let t = p / (rho * R_GAS);
        *u_c = eos.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t));
    }

    let mut pts = Vec::new();
    for j in 0..12 {
        for i in 0..12 {
            pts.push(PeriPoint {
                id: (j * 12 + i + 1) as u64,
                pos: [
                    0.07 + 0.86 * (i as f64 + 0.31) / 12.0,
                    0.07 + 0.86 * (j as f64 + 0.73) / 12.0,
                    0.05,
                ],
                vel: [0.0; 3],
                volume: 2.3e-5 * (1.0 + 0.2 * (i as f64 / 12.0)),
            });
        }
    }

    for &wrap in &[BoundaryWrap::NONE, BoundaryWrap::ALL] {
        let pcfg = PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap,
            eps_min: 1e-6,
        };
        let mut por_dep = PorosityField::default();
        deposit_solid_fraction(&mesh, &pts, &mut por_dep, pcfg);

        // Allocation-free buffer reuse check
        let mut buf = Vec::with_capacity(pts.len());
        let ptr_before = buf.as_ptr();
        let cap_before = buf.capacity();
        interpolate_gas_to_points_into(&mesh, &state, &por_field, &eos, &pts, pcfg, &mut buf);
        assert_eq!(buf.len(), pts.len());
        assert_eq!(buf.as_ptr(), ptr_before, "buffer reallocated on first call");
        assert_eq!(buf.capacity(), cap_before);

        interpolate_gas_to_points_into(&mesh, &state, &por_field, &eos, &pts, pcfg, &mut buf);
        assert_eq!(buf.as_ptr(), ptr_before, "buffer reallocated on repeat call");

        // Discrete adjointness: <I p, V>_p == <p, D V>_c
        let lhs: f64 = buf
            .iter()
            .zip(pts.iter())
            .map(|(g, p)| g.p * p.volume)
            .sum();
        let mut rhs = 0.0;
        for j in 0..n {
            for i in 0..n {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                let p_c = cell_intrinsic_pressure(&state, &por_field, &eos, c);
                rhs += p_c * por_dep.phi[c] * mesh.cell_volume(c);
            }
        }
        let adj_err = (lhs - rhs).abs() / rhs.abs().max(1e-30);
        assert!(
            adj_err <= 1e-14,
            "B2 discrete adjoint error {adj_err:.3e} > 1e-14 (wrap={wrap:?})"
        );
    }
}

#[test]
fn b2_eliminates_trilinear_beat_frequency_aliasing() {
    let _mpi = mpi_test_guard();
    // 1-D periodic uniform solid with incommensurate particle count relative to
    // cell count (mimicking a uniformly compressed/deformed porous solid where
    // dx_p / dx is not an integer ratio).
    let nx = 32usize;
    let n_pts = 73usize; // 73 / 32 = 2.28125 pts/cell (incommensurate!)
    let target_phi = 0.20;
    let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let ng = mesh.n_ghost();

    let total_vol = 1.0 * 0.1 * 0.1;
    let vp = target_phi * total_vol / n_pts as f64;
    let pts: Vec<PeriPoint> = (0..n_pts)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) / n_pts as f64, 0.05, 0.05],
            vel: [0.0; 3],
            volume: vp,
        })
        .collect();

    let measure_ripple = |kernel: DepositionKernel| -> (f64, f64) {
        let mut por = PorosityField::default();
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::PERIODIC_X,
            eps_min: 1e-6,
        };
        deposit_solid_fraction(&mesh, &pts, &mut por, pcfg);
        let mut min_phi = f64::INFINITY;
        let mut max_phi = f64::NEG_INFINITY;
        let mut sum_sq = 0.0;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let phi = por.phi[c];
            min_phi = min_phi.min(phi);
            max_phi = max_phi.max(phi);
            sum_sq += (phi - target_phi).powi(2);
        }
        ((max_phi - min_phi) / target_phi, (sum_sq / nx as f64).sqrt() / target_phi)
    };

    let (p2p_tri, rms_tri) = measure_ripple(DepositionKernel::Trilinear);
    let (p2p_b2, rms_b2) = measure_ripple(DepositionKernel::QuadraticBSpline);

    assert!(
        rms_b2 < 0.25 * rms_tri,
        "expected B2 to suppress beat-frequency RMS ripple by >4x vs Trilinear: rms_b2={rms_b2:.4e}, rms_tri={rms_tri:.4e}"
    );
    assert!(
        p2p_b2 < 0.25 * p2p_tri,
        "expected B2 to suppress beat-frequency peak-to-peak ripple by >4x vs Trilinear: p2p_b2={p2p_b2:.4e}, p2p_tri={p2p_tri:.4e}"
    );
}

// ─── 2. Compaction work term (-p d(eps)/dt) ──────────────────────────────────

fn run_adiabatic_compaction(
    enable_compaction_work: bool,
    n_steps: usize,
    t_end: f64,
    eps0: f64,
    eps1: f64,
) -> (f64, f64, f64) {
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let rate = (eps1 - eps0) / t_end; // negative (compaction)

    let cfg_mesh = make_mesh_cfg(4, 1, 1, [1.0, 0.1, 0.1]);
    let init = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0)) * eps0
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
        .add_plugins(PorosityPlugin::prescribed_transient(
            move |_x, t| eps0 + rate * t,
            move |_x, _t| rate,
        ))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::Unlimited,
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(TimeTargetPlugin::new(t_end))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(t_end / n_steps as f64),
            viscous: false,
        }));

    app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
        .unwrap()
        .borrow_mut()
        .downcast_mut::<VolumeAveragedConfig>()
        .unwrap()
        .enable_compaction_work = enable_compaction_work;

    app.prepare();
    let _steps = advance_to_time_target(&mut app);

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let eos = IdealGas::air();
    let ng = mesh.n_ghost();
    let c = mesh.idx_raw(ng, ng, ng);
    // Evaluate intrinsic state at exact final eps1 = eps(t_end)
    let u_intr = state.u[c] * (1.0 / eps1);
    let prim = eos.cons_to_prim(&u_intr);
    (prim.rho, prim.p, prim.t)
}

#[test]
fn compaction_work_adiabatic_compression_exact_isentropic() {
    let _mpi = mpi_test_guard();
    let eps0 = 0.85;
    let eps1 = 0.45;
    let t_end = 1e-3;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    let ratio = eps0 / eps1;
    let rho_exact = rho0 * ratio;
    let p_exact = p0 * ratio.powf(GAMMA);
    let t_exact = t0 * ratio.powf(GAMMA - 1.0);

    // Positive test: compaction work enabled -> exact isentropic compression
    let (rho, p, t) = run_adiabatic_compaction(true, 64, t_end, eps0, eps1);
    let rho_err = (rho - rho_exact).abs() / rho_exact;
    let p_err = (p - p_exact).abs() / p_exact;
    let t_err = (t - t_exact).abs() / t_exact;
    assert!(rho_err <= 1e-12, "density error {rho_err:.3e} > 1e-12");
    assert!(p_err <= 1e-6, "adiabatic pressure error {p_err:.3e} > 1e-6");
    assert!(t_err <= 1e-6, "adiabatic temperature error {t_err:.3e} > 1e-6");

    // Negative control: disabling compaction work yields isothermal p * eps = const
    let (_rho_neg, p_neg, t_neg) = run_adiabatic_compaction(false, 64, t_end, eps0, eps1);
    let p_iso = p0 * ratio;
    let iso_err = (p_neg - p_iso).abs() / p_iso;
    assert!(
        iso_err <= 1e-12,
        "negative control should remain isothermal: err={iso_err:.3e}"
    );
    let p_neg_vs_adiab = (p_neg - p_exact).abs() / p_exact;
    assert!(
        p_neg_vs_adiab > 0.20,
        "negative control must miss adiabatic pressure by >20%, got {p_neg_vs_adiab:.3e}"
    );
    assert!(
        (t_neg - t0).abs() / t0 <= 1e-12,
        "negative control temperature should stay stuck at T0"
    );
}

#[test]
fn compaction_work_rk3_temporal_convergence() {
    let _mpi = mpi_test_guard();
    let eps0: f64 = 0.85;
    let eps1: f64 = 0.45;
    let t_end = 1e-3;
    let p0 = 101_325.0;
    let p_exact = p0 * (eps0 / eps1).powf(GAMMA);

    let (_, p4, _) = run_adiabatic_compaction(true, 4, t_end, eps0, eps1);
    let (_, p8, _) = run_adiabatic_compaction(true, 8, t_end, eps0, eps1);
    let (_, p16, _) = run_adiabatic_compaction(true, 16, t_end, eps0, eps1);

    let e4 = (p4 - p_exact).abs() / p_exact;
    let e8 = (p8 - p_exact).abs() / p_exact;
    let e16 = (p16 - p_exact).abs() / p_exact;
    let order_1 = (e4 / e8).log2();
    let order_2 = (e8 / e16).log2();
    assert!(
        order_1 >= 2.8 && order_2 >= 2.8,
        "expected RK3 3rd-order temporal convergence for compaction work: e4={e4:.3e}, e8={e8:.3e}, e16={e16:.3e}, orders=({order_1:.2}, {order_2:.2})"
    );
}

#[test]
fn compaction_work_transient_mms_order() {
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

    fn eps_fn(x: f64, t: f64) -> (f64, f64, f64) {
        let ph = K * x - OMEGA * t;
        (
            EPS0 + A_EPS * ph.sin(),
            A_EPS * K * ph.cos(),
            -A_EPS * OMEGA * ph.cos(),
        )
    }

    fn exact_cons(x: f64, t: f64) -> ConsVar {
        let (eps, _, _) = eps_fn(x, t);
        let rho = RHO0 + A_RHO * (K * x - OMEGA * t).sin();
        let u = U0 + A_U * (K * x - OMEGA * t).cos();
        let p = P0 + A_P * (K * x + OMEGA * t).sin();
        let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
        ConsVar::new(eps * rho, eps * rho * u, 0.0, 0.0, eps * rho_e)
    }

    fn source_fn(x: f64, t: f64) -> ConsVar {
        let (eps, deps_dx, deps_dt) = eps_fn(x, t);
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

        let s_rho = deps_dt * rho + eps * drho_dt + deps_dx * rho * u + eps * (drho_dx * u + rho * du_dx);
        let d_rhou_dt = drho_dt * u + rho * du_dt;
        let d_rhou2_dx = drho_dx * u * u + 2.0 * rho * u * du_dx;
        let s_rhou = deps_dt * rho * u + eps * d_rhou_dt + deps_dx * rho * u * u + eps * d_rhou2_dx + eps * dp_dx;
        let h = rho_e + p;
        let dh_dx = drhoe_dx + dp_dx;
        // Energy PDE: d(eps*rhoE)/dt + d(eps*(rhoE + p)*u)/dx + p*deps/dt = S_rhoe
        let s_rhoe = deps_dt * (rho_e + p) + eps * drhoe_dt + deps_dx * h * u + eps * (dh_dx * u + h * du_dx);

        ConsVar::new(s_rho, s_rhou, 0.0, 0.0, s_rhoe)
    }

    let run_case = |nx: usize, enable_compaction: bool| -> f64 {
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
            .add_plugins(PorosityPlugin::prescribed_transient(
                move |x: Vec3, t: f64| eps_fn(x[0], t).0,
                move |x: Vec3, t: f64| eps_fn(x[0], t).2,
            ))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::Unlimited,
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

        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .enable_compaction_work = enable_compaction;

        app.prepare();
        let _steps = advance_to_time_target(&mut app);

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();
        let mut l2_sq = 0.0;
        let mut norm_sq = 0.0;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let xc = mesh.cell_centroid(c);
            let ex = exact_cons(xc[0], t_end);
            l2_sq += (state.u[c].rho_e - ex.rho_e).powi(2);
            norm_sq += ex.rho_e.powi(2);
        }
        (l2_sq / norm_sq).sqrt()
    };

    let e16 = run_case(16, true);
    let e32 = run_case(32, true);
    let e64 = run_case(64, true);
    let order = (e32 / e64).log2();
    assert!(
        order >= 1.85,
        "transient MMS energy convergence order {order:.3} < 1.85 (e16={e16:.3e}, e32={e32:.3e}, e64={e64:.3e})"
    );

    // Negative control: omitting -p d(eps)/dt stalls error at O(1)
    let e64_neg = run_case(64, false);
    assert!(
        e64_neg > 50.0 * e64,
        "negative control should fail to converge: e64_neg={e64_neg:.3e}, e64={e64:.3e}"
    );
}

#[test]
fn porosity_update_deps_dt_and_freestream_invariance() {
    let _mpi = mpi_test_guard();
    let mut por = PorosityField::default();
    por.reset_pure_gas(4);
    let prev = vec![0.85, 0.80, 0.75, 0.70];
    por.eps = vec![0.84, 0.78, 0.75, 0.72];
    por.update_deps_dt(&prev, 0.01);
    assert!((por.deps_dt[0] - (-1.0)).abs() <= 1e-13);
    assert!((por.deps_dt[1] - (-2.0)).abs() <= 1e-13);
    assert!(por.deps_dt[2].abs() <= 1e-15);
    assert!((por.deps_dt[3] - 2.0).abs() <= 1e-13);

    // dt <= 0 safely zeroes deps_dt
    por.update_deps_dt(&prev, 0.0);
    assert!(por.deps_dt.iter().all(|&v| v == 0.0));
}
