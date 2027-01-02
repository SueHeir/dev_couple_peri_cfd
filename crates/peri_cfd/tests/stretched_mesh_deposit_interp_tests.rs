//! Serial verification tests for stretched-mesh (`UniformMeshConfig`
//! `x_edges`/`y_edges`/`z_edges`) support in `peri_cfd::deposit`,
//! `peri_cfd::interp`, and adjoint momentum/heat/Euler coupling.
//!
//! Verifies:
//! 1. Exact partition of unity, non-negativity, bounds, and distinct indices
//!    for `NearestCell`, `Trilinear`, and `QuadraticBSpline` on geometrically
//!    graded and non-smooth stretched grids (periodic and non-periodic).
//! 2. Exact linear reproduction for `Trilinear` and `QuadraticBSpline`, and
//!    exact `C¹` continuity across cell edges for `QuadraticBSpline`.
//! 3. Exact solid-volume conservation and bit-identical allocation-free SoA
//!    equivalence on 3-D tri-axially graded grids (including fine boundary-layer
//!    spacing `h_min <= 0.25 mm` without uniform-grid cell counts).
//! 4. Exact free-stream preservation for adjoint gas interpolation, exact
//!    linear pressure-gradient recovery, and volume-averaged porous Euler
//!    time-stepping on stretched grids with deposited non-uniform `φ`.
//! 5. Exact discrete adjoint momentum (Darcy–Forchheimer Explicit &
//!    PointImplicit) and LTNE heat conservation on 3-D stretched grids.

mod common;

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn make_stretched_3d_config() -> UniformMeshConfig {
    // 3-D graded grid with fine wall-adjacent spacing along x (h_min <= 0.25 mm
    // over a 0.1 m span using only 24 cells instead of 400 uniform cells),
    // geometric grading along y, and non-smooth grading along z.
    let z_edges = vec![0.0, 0.002, 0.005, 0.011, 0.022, 0.040, 0.065, 0.100];
    let cfg = UniformMeshConfig {
        nx: 24,
        ny: 10,
        nz: z_edges.len() - 1,
        ng: 2,
        bounds_lo: [0.0, -0.05, 0.0],
        bounds_hi: [0.10, 0.05, 0.10],
        x_edges: None,
        y_edges: None,
        z_edges: Some(z_edges),
    }
    .geometric_x_edges(1.22)
    .geometric_y_edges(1.12);

    let xe = cfg.x_edges.as_ref().unwrap();
    let h_min_x = xe.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
    assert!(
        h_min_x <= 0.25e-3,
        "expected fine graded x spacing h_min <= 0.25 mm, got {h_min_x:.3e} m"
    );
    cfg
}

fn make_point_cloud(global: &GlobalUniformGrid, nx_p: usize, ny_p: usize, nz_p: usize) -> Vec<PeriPoint> {
    let xe = global.edges[0].as_ref().unwrap();
    let ye = global.edges[1].as_ref().unwrap();
    let ze = global.edges[2].as_ref().unwrap();
    // Place points across the interior of the stretched grid (including fine
    // graded cells), sizing each point's solid volume to a physical fraction
    // of its local cell volume so φ remains in (0, 0.7) without overpacking.
    let x_lo = xe[2];
    let x_hi = xe[global.dims[0] - 2];
    let y_lo = ye[2];
    let y_hi = ye[global.dims[1] - 2];
    let z_lo = ze[1];
    let z_hi = ze[global.dims[2] - 1];

    let locate = |edges: &[f64], x: f64| -> usize {
        edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(edges.len() - 2)
    };

    let mut pts = Vec::with_capacity(nx_p * ny_p * nz_p);
    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                let fx = ((i as f64 + 0.5) / nx_p as f64).powi(2);
                let fy = (j as f64 + 0.5) / ny_p as f64;
                let fz = (k as f64 + 0.5) / nz_p as f64;
                let x = x_lo + fx * (x_hi - x_lo);
                let y = y_lo + fy * (y_hi - y_lo);
                let z = z_lo + fz * (z_hi - z_lo);
                let ix = locate(xe, x);
                let iy = locate(ye, y);
                let iz = locate(ze, z);
                let v_cell = (xe[ix + 1] - xe[ix]) * (ye[iy + 1] - ye[iy]) * (ze[iz + 1] - ze[iz]);
                let vp = (0.15 + 0.10 * (id % 3) as f64) * v_cell;
                pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.5 - 0.5 * fx, -0.4 + 0.8 * fy, 0.2 * fz],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    pts
}

#[test]
fn stretched_axis_stencil_partition_of_unity_bounds_and_distinct_indices() {
    let _mpi = mpi_test_guard();
    let edge_sets: Vec<(&str, Vec<f64>)> = vec![
        ("geom_1.18", UniformMeshConfig::geometric_edges(20, 0.0, 0.1, 1.18)),
        ("geom_0.82", UniformMeshConfig::geometric_edges(16, -2.0, 3.0, 0.82)),
        (
            "lumpy",
            vec![0.0, 0.0002, 0.0006, 0.002, 0.01, 0.05, 0.2, 0.25, 0.26, 1.0],
        ),
        ("two_cell", vec![-1.0, -0.8, 1.0]),
        ("one_cell", vec![0.25, 1.75]),
    ];

    let kernels = [
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ];

    for (name, edges) in &edge_sets {
        let n = edges.len() - 1;
        let lo = edges[0];
        let hi = edges[n];
        let len = hi - lo;

        // Build test coordinates spanning outside-lo, exact edges, exact centroids,
        // dense interior samples, and outside-hi.
        let mut xs = vec![
            lo - 0.35 * len,
            lo - 1e-15,
            lo,
            hi,
            hi + 1e-15,
            hi + 0.42 * len,
        ];
        for &e in edges {
            xs.push(e);
            xs.push(e - 1e-12 * len);
            xs.push(e + 1e-12 * len);
        }
        for w in edges.windows(2) {
            xs.push(0.5 * (w[0] + w[1]));
            xs.push(w[0] + 0.23 * (w[1] - w[0]));
            xs.push(w[0] + 0.79 * (w[1] - w[0]));
        }
        for s in 0..=200 {
            xs.push(lo + (s as f64 / 200.0) * len);
        }

        for &kernel in &kernels {
            for &periodic in &[false, true] {
                for &x in &xs {
                    let st = axis_stencil_stretched(x, edges, periodic, kernel);
                    let sl = st.as_slice();
                    assert!((1..=3).contains(&sl.len()), "{name} {kernel:?} periodic={periodic}");

                    let mut sum = 0.0;
                    for (a, &(idx, w)) in sl.iter().enumerate() {
                        assert!(idx < n, "{name}: idx {idx} >= {n}");
                        assert!(
                            (-1e-15..=1.0 + 1e-15).contains(&w),
                            "{name} {kernel:?} periodic={periodic} x={x}: out-of-range weight {w}"
                        );
                        sum += w;
                        for &(idx2, _) in &sl[a + 1..] {
                            assert_ne!(idx, idx2, "{name}: duplicate index {idx}");
                        }
                    }
                    assert!(
                        (sum - 1.0).abs() < 1e-14,
                        "{name} {kernel:?} periodic={periodic} x={x}: sum={sum:.16}"
                    );
                }
            }
        }
    }

    // Verify uniform edges match `axis_stencil` to machine round-off.
    let uniform_edges = UniformMeshConfig::geometric_edges(12, -1.5, 4.5, 1.0);
    for &kernel in &kernels {
        for &periodic in &[false, true] {
            for s in -20..=140 {
                let x = -1.5 + (s as f64 / 120.0) * 6.0;
                // Avoid exact cell-face ties for NearestCell where floor vs partition_point
                // can differ on a single rounding ULP.
                let x = x + 1.37e-7;
                let u = axis_stencil(x, -1.5, 4.5, 12, periodic, kernel);
                let g = axis_stencil_stretched(x, &uniform_edges, periodic, kernel);
                assert_eq!(u.len, g.len, "{kernel:?} periodic={periodic} x={x}");
                for (&(iu, wu), &(ig, wg)) in u.as_slice().iter().zip(g.as_slice().iter()) {
                    assert_eq!(iu, ig, "{kernel:?} periodic={periodic} x={x}");
                    assert!(
                        (wu - wg).abs() < 1e-13,
                        "{kernel:?} periodic={periodic} x={x}: wu={wu} wg={wg}"
                    );
                }
            }
        }
    }
}

#[test]
fn stretched_axis_stencil_linear_reproduction_and_b2_c1_continuity() {
    let _mpi = mpi_test_guard();
    let edges = vec![0.0, 0.002, 0.006, 0.018, 0.050, 0.120, 0.250, 0.450, 0.700, 1.0];
    let n = edges.len() - 1;
    let centers: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();

    // Linear function f(x) = 3.2 - 7.5 x.
    let f = |x: f64| 3.2 - 7.5 * x;

    // 1. Interior linear reproduction for Trilinear and QuadraticBSpline.
    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        // Interior range where neither boundary fold nor clamp activates:
        // [edges[1], edges[n-1]] for B2, [centers[0], centers[n-1]] for Trilinear.
        let (x_min, x_max) = match kernel {
            DepositionKernel::Trilinear => (centers[0], centers[n - 1]),
            DepositionKernel::QuadraticBSpline => (edges[1], edges[n - 1]),
            DepositionKernel::NearestCell => unreachable!(),
        };
        for s in 0..=400 {
            let x = x_min + (s as f64 / 400.0) * (x_max - x_min);
            let st = axis_stencil_stretched(x, &edges, false, kernel);
            let interp: f64 = st.as_slice().iter().map(|&(i, w)| w * f(centers[i])).sum();
            let err = (interp - f(x)).abs();
            assert!(
                err < 1e-13,
                "{kernel:?} linear reproduction failed at x={x}: interp={interp}, exact={}, err={err:.3e}",
                f(x)
            );
        }
    }

    // 2. C¹ continuity of QuadraticBSpline across every interior cell edge
    //    (even with jump ratio 3x–4x across adjacent cells).
    let eps = 1e-7;
    for k in 1..n {
        let xe = edges[k];
        let eval_weights = |x: f64| -> Vec<f64> {
            let mut w_all = vec![0.0; n];
            let st = axis_stencil_stretched(x, &edges, false, DepositionKernel::QuadraticBSpline);
            for &(i, w) in st.as_slice() {
                w_all[i] = w;
            }
            w_all
        };

        let wl = eval_weights(xe - eps);
        let wm = eval_weights(xe);
        let wr = eval_weights(xe + eps);
        let wl2 = eval_weights(xe - 2.0 * eps);
        let wr2 = eval_weights(xe + 2.0 * eps);

        for i in 0..n {
            // C⁰ continuity across face k.
            assert!(
                (wl[i] - wr[i]).abs() < 1e-4,
                "B2 C⁰ discontinuity at face {k} cell {i}: left={} right={}",
                wl[i],
                wr[i]
            );
            // C¹ continuity: one-sided second-order derivatives from left and right agree.
            let dl = (3.0 * wm[i] - 4.0 * wl[i] + wl2[i]) / (2.0 * eps);
            let dr = (-3.0 * wm[i] + 4.0 * wr[i] - wr2[i]) / (2.0 * eps);
            assert!(
                (dl - dr).abs() < 1e-5 * (1.0 + dl.abs() + dr.abs()),
                "B2 C¹ derivative jump at face {k} cell {i}: dl={dl:.6e} dr={dr:.6e}"
            );
        }
    }
}

#[test]
fn stretched_3d_volume_conservation_and_soa_equivalence() {
    let _mpi = mpi_test_guard();
    let cfg = make_stretched_3d_config();
    let mesh = UniformMesh::from_config(&cfg);
    let global_cfg = GlobalUniformGrid::from_mesh_config(&cfg);
    let global_mesh = GlobalUniformGrid::from_serial_mesh(&mesh);

    assert!(global_cfg.is_stretched());
    assert!(global_mesh.is_stretched());
    for d in 0..3 {
        let ec = global_cfg.edges[d].as_ref().unwrap();
        let em = global_mesh.edges[d].as_ref().unwrap();
        assert_eq!(ec.len(), em.len());
        for (&a, &b) in ec.iter().zip(em.iter()) {
            assert!(
                (a - b).abs() < 1e-14,
                "from_serial_mesh edge mismatch on axis {d}: {a} vs {b}"
            );
        }
    }

    let pts = make_point_cloud(&global_cfg, 10, 6, 4);
    let expected_v: f64 = pts.iter().map(|p| p.volume).sum();
    let px: Vec<f64> = pts.iter().map(|p| p.pos[0]).collect();
    let py: Vec<f64> = pts.iter().map(|p| p.pos[1]).collect();
    let pz: Vec<f64> = pts.iter().map(|p| p.pos[2]).collect();
    let vols: Vec<f64> = pts.iter().map(|p| p.volume).collect();

    let mut por_aos = PorosityField::default();
    let mut por_soa = PorosityField::default();

    for &kernel in &[
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        for &wrap in &[BoundaryWrap::NONE, BoundaryWrap::ALL] {
            let pcfg = PorosityConfig {
                kernel,
                wrap,
                eps_min: 1e-6,
            };
            let s_aos =
                deposit_solid_fraction_global(&mesh, &global_cfg, &pts, &mut por_aos, pcfg);
            let s_soa = deposit_solid_fraction_soa_global(
                &mesh,
                &global_cfg,
                &px,
                &py,
                &pz,
                &vols,
                &mut por_soa,
                pcfg,
            );
            let rel_err = relative_volume_error(s_aos.deposited_volume_local, expected_v);
            assert!(
                rel_err < 1e-14,
                "{kernel:?} {wrap:?}: volume rel_err={rel_err:.3e}"
            );
            assert_eq!(s_aos.deposited_volume_local, s_soa.deposited_volume_local);
            assert_eq!(por_aos.phi, por_soa.phi);
            assert_eq!(por_aos.eps, por_soa.eps);
            assert_eq!(por_aos.solid_vol, por_soa.solid_vol);
        }
    }

    // Allocation-free repeat check on SoA buffers: capacities must not grow.
    let pcfg = PorosityConfig::default();
    let cap_phi = por_soa.phi.capacity();
    let cap_eps = por_soa.eps.capacity();
    let cap_sv = por_soa.solid_vol.capacity();
    let _ = deposit_solid_fraction_soa_global(
        &mesh,
        &global_cfg,
        &px,
        &py,
        &pz,
        &vols,
        &mut por_soa,
        pcfg,
    );
    assert_eq!(por_soa.phi.capacity(), cap_phi);
    assert_eq!(por_soa.eps.capacity(), cap_eps);
    assert_eq!(por_soa.solid_vol.capacity(), cap_sv);
}

#[test]
fn stretched_3d_freestream_preservation_interp_and_porous_euler() {
    let _mpi = mpi_test_guard();
    let cfg = make_stretched_3d_config();
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let eos = IdealGas::air();

    let pts = make_point_cloud(&global, 8, 6, 4);
    let px: Vec<f64> = pts.iter().map(|p| p.pos[0]).collect();
    let py: Vec<f64> = pts.iter().map(|p| p.pos[1]).collect();
    let pz: Vec<f64> = pts.iter().map(|p| p.pos[2]).collect();

    // 1. Uniform intrinsic free-stream state with non-uniform deposited porosity.
    let rho0 = 1.25;
    let u0 = 42.0;
    let v0 = -13.0;
    let w0 = 7.5;
    let p0 = 101_325.0;
    let prim0 = PrimVar {
        rho: rho0,
        u: u0,
        v: v0,
        w: w0,
        p: p0,
        t: p0 / (rho0 * eos.r_gas),
    };
    let u_intr0 = eos.prim_to_cons(&prim0);

    let mut por = PorosityField::default();
    let mut out_aos = Vec::new();
    let mut out_soa = InterpolatedGasSoa::default();

    for &kernel in &[
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, pcfg);
        let n_total = mesh.n_cells_total();
        let state = CfdState {
            u: (0..n_total).map(|c| u_intr0 * por.eps[c]).collect(),
            u0: vec![ConsVar::ZERO; n_total],
            rhs: vec![ConsVar::ZERO; n_total],
        };

        interpolate_gas_to_points_global_into(
            &mesh,
            &global,
            &state,
            &por,
            &eos,
            &pts,
            pcfg,
            &mut out_aos,
        );
        interpolate_gas_to_points_soa_global_into(
            &mesh,
            &global,
            &state,
            &por,
            &eos,
            &px,
            &py,
            &pz,
            pcfg,
            &mut out_soa,
        );

        assert_eq!(out_aos.len(), pts.len());
        assert_eq!(out_soa.len(), pts.len());
        for (k, g) in out_aos.iter().enumerate() {
            assert_eq!(*g, out_soa.get(k), "AoS/SoA mismatch at point {k}");
            assert!((g.rho - rho0).abs() < 1e-13 * rho0);
            assert!((g.vel[0] - u0).abs() < 1e-12);
            assert!((g.vel[1] - v0).abs() < 1e-12);
            assert!((g.vel[2] - w0).abs() < 1e-12);
            assert!((g.p - p0).abs() < 1e-12 * p0);
            assert!((g.temp - prim0.t).abs() < 1e-12 * prim0.t);
            for (d, &gp_d) in g.grad_p.iter().enumerate() {
                let scale = p0 / global.min_spacing(d);
                assert!(
                    gp_d.abs() < 1e-13 * scale,
                    "{kernel:?} pt {k} axis {d}: grad_p={gp_d} (rel={:.3e})",
                    gp_d.abs() / scale
                );
            }
        }
    }

    // 2. Exact linear pressure-gradient recovery on the 3-D stretched mesh.
    let gx = -12_500.0;
    let gy = 8_300.0;
    let gz = -4_100.0;
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, pcfg);
    let n_total = mesh.n_cells_total();
    let state_lin = CfdState {
        u: (0..n_total)
            .map(|c| {
                let xc = mesh.cell_centroid(c);
                let p = p0 + gx * xc[0] + gy * xc[1] + gz * xc[2];
                let pr = PrimVar {
                    rho: rho0,
                    u: u0,
                    v: v0,
                    w: w0,
                    p,
                    t: p / (rho0 * eos.r_gas),
                };
                eos.prim_to_cons(&pr) * por.eps[c]
            })
            .collect(),
        u0: vec![ConsVar::ZERO; n_total],
        rhs: vec![ConsVar::ZERO; n_total],
    };
    interpolate_gas_to_points_global_into(
        &mesh,
        &global,
        &state_lin,
        &por,
        &eos,
        &pts,
        pcfg,
        &mut out_aos,
    );
    for (k, g) in out_aos.iter().enumerate() {
        assert!(
            (g.grad_p[0] - gx).abs() < 1e-7 * gx.abs(),
            "pt {k}: grad_p[0]={} expected {gx}",
            g.grad_p[0]
        );
        assert!(
            (g.grad_p[1] - gy).abs() < 1e-7 * gy.abs(),
            "pt {k}: grad_p[1]={} expected {gy}",
            g.grad_p[1]
        );
        assert!(
            (g.grad_p[2] - gz).abs() < 1e-7 * gz.abs(),
            "pt {k}: grad_p[2]={} expected {gz}",
            g.grad_p[2]
        );
    }

    // 3. Volume-averaged porous Euler quiescent free-stream preservation
    //    (u = 0, uniform ρ_0, p_0) on the 3-D stretched mesh with non-uniform
    //    deposited 3-D φ(x, y, z) over multiple RK3 steps (both 1st-order and
    //    2nd-order MUSCL). Verifies the well-balanced p ∇ε term cancels the
    //    pressure flux divergence to machine round-off on graded grids.
    let prim_fs = PrimVar {
        rho: rho0,
        u: 0.0,
        v: 0.0,
        w: 0.0,
        p: p0,
        t: p0 / (rho0 * eos.r_gas),
    };
    let u_intr_fs = eos.prim_to_cons(&prim_fs);
    let mut por_deposited = PorosityField::default();
    deposit_solid_fraction_global(&mesh, &global, &pts, &mut por_deposited, pcfg);
    let deposited_eps = por_deposited.eps.clone();
    let deposited_phi = por_deposited.phi.clone();
    let deposited_sv = por_deposited.solid_vol.clone();

    for &muscl in &[false, true] {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let init = move |_x: Vec3| u_intr_fs;
        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg.clone() })
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }));
        if muscl {
            app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::MonotonizedCentral,
            ));
        } else {
            app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
        }
        app.prepare();

        // Inject the deposited non-uniform porosity field and scale U = ε U_intr_fs.
        {
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por_mut = reg.expect_mut::<PorosityField>("PorosityField");
            por_mut.eps.clone_from(&deposited_eps);
            por_mut.phi.clone_from(&deposited_phi);
            por_mut.solid_vol.clone_from(&deposited_sv);
            let mut st_mut = reg.expect_mut::<CfdState>("CfdState");
            for (u_c, &e_c) in st_mut.u.iter_mut().zip(por_mut.eps.iter()) {
                *u_c = u_intr_fs * e_c;
            }
        }

        // Run 2 full RK3 steps (6 substeps).
        for _ in 0..6 {
            app.run();
        }

        let mesh_ref = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg_ref = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg_ref.expect::<CfdState>("CfdState");
        let por_ref = reg_ref.expect::<PorosityField>("PorosityField");
        let mut max_rel_err = 0.0f64;
        for c in 0..mesh_ref.n_cells_total() {
            if !mesh_ref.is_local_cell(c) {
                continue;
            }
            let u_intr = st.u[c] * (1.0 / por_ref.eps[c]);
            let pr = eos.cons_to_prim(&u_intr);
            let e_rho = (pr.rho - rho0).abs() / rho0;
            let e_p = (pr.p - p0).abs() / p0;
            let c0 = (eos.gamma * p0 / rho0).sqrt();
            let e_u = (pr.u.powi(2) + pr.v.powi(2) + pr.w.powi(2)).sqrt() / c0;
            max_rel_err = max_rel_err.max(e_rho).max(e_p).max(e_u);
        }
        assert!(
            max_rel_err < 1e-13,
            "stretched porous Euler (muscl={muscl}) free-stream drift too large: {max_rel_err:.3e}"
        );
    }
}

#[test]
fn stretched_3d_adjoint_momentum_and_heat_conservation() {
    let _mpi = mpi_test_guard();
    let cfg = make_stretched_3d_config();
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let eos = IdealGas::air();
    let pts = make_point_cloud(&global, 9, 6, 4);
    let n_total = mesh.n_cells_total();

    let lx = global.bounds_hi[0] - global.bounds_lo[0];
    let ly = global.bounds_hi[1] - global.bounds_lo[1];
    let lz = global.bounds_hi[2] - global.bounds_lo[2];

    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        let mut por = PorosityField::default();
        deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, pcfg);

        let make_state = || -> CfdState {
            CfdState {
                u: (0..n_total)
                    .map(|c| {
                        let x = mesh.cell_centroid(c);
                        let sx = (2.0 * PI * (x[0] - global.bounds_lo[0]) / lx).sin();
                        let cy = (2.0 * PI * (x[1] - global.bounds_lo[1]) / ly).cos();
                        let sz = (2.0 * PI * (x[2] - global.bounds_lo[2]) / lz).sin();
                        let rho = 1.2 + 0.15 * sx * cy;
                        let u = 18.0 + 4.0 * cy;
                        let v = -3.0 + 1.5 * sx;
                        let w = 2.0 + 0.8 * sz;
                        let p = 101_325.0 + 2_500.0 * sx + 1_200.0 * cy * sz;
                        let pr = PrimVar {
                            rho,
                            u,
                            v,
                            w,
                            p,
                            t: p / (rho * eos.r_gas),
                        };
                        eos.prim_to_cons(&pr) * por.eps[c]
                    })
                    .collect(),
                u0: vec![ConsVar::ZERO; n_total],
                rhs: vec![ConsVar::ZERO; n_total],
            }
        };

        // 1. Adjoint momentum conservation (Explicit and PointImplicit).
        let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 2.5e-10,
            forchheimer: 150.0,
        });
        for &integration in &[DragIntegration::Explicit, DragIntegration::PointImplicit] {
            let mut state = make_state();
            let drag_cfg = DragConfig {
                viscosity: 1.8e-5,
                integration,
                ..Default::default()
            };
            let mut forces = Vec::new();
            let totals = assemble_darcy_forchheimer_exchange_global_with_dt(
                &mesh,
                &global,
                &mut state,
                &por,
                &eos,
                &pts,
                &perm,
                pcfg,
                drag_cfg,
                1e-6,
                &mut forces,
            );
            let f_scale = (totals.pd_drag_force[0].powi(2)
                + totals.pd_drag_force[1].powi(2)
                + totals.pd_drag_force[2].powi(2))
            .sqrt()
            .max(1e-30);
            for d in 0..3 {
                let net = (totals.pd_drag_force[d] + totals.cfd_drag_sink[d]).abs();
                assert!(
                    net / f_scale < 1e-13,
                    "{kernel:?} {integration:?} axis {d}: momentum imbalance rel={:.3e}",
                    net / f_scale
                );
            }
            // Cross-check cell RHS integral against reported `cfd_drag_sink`.
            let mut rhs_int = [0.0; 3];
            for (c, rhs_c) in state.rhs.iter().enumerate().take(n_total) {
                if mesh.is_local_cell(c) {
                    let vc = mesh.cell_volume(c);
                    rhs_int[0] += rhs_c.rho_u * vc;
                    rhs_int[1] += rhs_c.rho_v * vc;
                    rhs_int[2] += rhs_c.rho_w * vc;
                }
            }
            for (d, &rhs_d) in rhs_int.iter().enumerate() {
                let err = (rhs_d + totals.pd_drag_force[d]).abs() / f_scale;
                assert!(
                    err < 1e-13,
                    "{kernel:?} {integration:?} axis {d}: RHS integral mismatch rel={err:.3e}"
                );
            }
        }

        // 2. Adjoint LTNE heat conservation.
        let state = make_state();
        let solid_temps: Vec<f64> = pts
            .iter()
            .enumerate()
            .map(|(i, p)| 450.0 + 80.0 * (p.pos[0] / lx) + (i % 5) as f64 * 3.0)
            .collect();
        let point_indices: Vec<usize> = (0..pts.len()).collect();
        let corr = HeatTransferCorrelation::WakaoKaguei {
            d_p: 2.0e-4,
            mu_g: 1.8e-5,
            k_g: 0.026,
            pr: 0.71,
        };
        let mut heat_out = InterphaseHeatTransfer::default();
        let mut cfd_e_src = CfdEnergySourceField::default();
        compute_interphase_heat_exchange_global(
            &mesh,
            &global,
            &state,
            &por,
            &eos,
            &pts,
            &solid_temps,
            &point_indices,
            pcfg,
            &corr,
            &mut heat_out,
            &mut cfd_e_src,
        );
        let q_pd: f64 = heat_out.q_watts.iter().sum();
        let mut q_cfd = 0.0;
        for (c, &s_e) in cfd_e_src.s_e.iter().enumerate().take(n_total) {
            if mesh.is_local_cell(c) {
                q_cfd += s_e * mesh.cell_volume(c);
            }
        }
        let heat_rel_err = (q_pd + q_cfd).abs() / q_pd.abs().max(1e-30);
        assert!(
            heat_rel_err < 1e-13,
            "{kernel:?}: LTNE heat imbalance q_pd={q_pd:.6e} q_cfd={q_cfd:.6e} rel={heat_rel_err:.3e}"
        );
    }
}
