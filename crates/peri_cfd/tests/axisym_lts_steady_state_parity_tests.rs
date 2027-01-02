//! Regression tests for steady-state parity of [`AxisymLtsConfig`] on stretched
//! hypersonic axisymmetric porous-overlap meshes, covering:
//! 1. Unit verification of [`AxisymLtsConfig`] interface-ring clamping,
//!    neighbor-ratio smoothing, linear LTS taper, porous-region residual norms,
//!    and allocation-free SoA buffer reuse.
//! 2. Generic stretched hypersonic `M = 15.6` axisymmetric porous-overlap
//!    hemisphere steady-state parity (`Delta/R` and `q_stag`) between non-LTS
//!    and LTS (`AxisymLtsConfig` with `max_dt_ratio = 100`, porous-interface
//!    clamping, neighbor-ratio smoothing, and taper) for both
//!    [`DragIntegration::PointImplicit`] and
//!    [`DragIntegration::CellExactPointImplicit`].

mod common;

use cfd_boundary::{BoundaryRegistry, SlipWall, SupersonicInflow, SupersonicOutflow};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

/// Build 1-D stretched cell edges covering `[x_lo, x_hi]` clustered near `x_focus`.
fn clustered_edges(n: usize, x_lo: f64, x_hi: f64, x_focus: f64, beta: f64) -> Vec<f64> {
    let s_f = ((x_focus - x_lo) / (x_hi - x_lo)).clamp(0.05, 0.95);
    let a = (1.0 / (2.0 * beta))
        * (((1.0 + (beta.exp() - 1.0) * s_f) / (1.0 + ((-beta).exp() - 1.0) * s_f)).ln());
    let mut edges = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let xi = i as f64 / n as f64;
        let s = s_f * (1.0 + (beta * (xi - a)).sinh() / (beta * a).sinh());
        edges.push(x_lo + s * (x_hi - x_lo));
    }
    edges[0] = x_lo;
    edges[n] = x_hi;
    edges
}

#[test]
fn lts_interface_rings_neighbor_smooth_taper_and_soa_zero_realloc() {
    let _mpi = mpi_test_guard();
    // 1. Verify defaults (zero behavior change for existing callers) and builders.
    let def = AxisymLtsConfig::default();
    assert_eq!(def.porous_interface_rings, 0);
    assert_eq!(def.max_neighbor_ratio, None);
    assert_eq!(def.lts_taper_start_step, 0);
    assert_eq!(def.lts_taper_steps, 0);
    assert!((def.effective_max_dt_ratio(0) - 100.0).abs() < 1e-14);
    assert!((def.effective_max_dt_ratio(10_000) - 100.0).abs() < 1e-14);

    let tapered = AxisymLtsConfig::new(100.0)
        .with_clamp_porous_interface(1)
        .with_max_neighbor_ratio(1.5)
        .with_lts_taper(200, 100);
    assert!(tapered.clamp_porous_cells);
    assert_eq!(tapered.porous_interface_rings, 1);
    assert_eq!(tapered.max_neighbor_ratio, Some(1.5));
    assert!((tapered.effective_max_dt_ratio(0) - 100.0).abs() < 1e-14);
    assert!((tapered.effective_max_dt_ratio(200) - 100.0).abs() < 1e-14);
    assert!((tapered.effective_max_dt_ratio(250) - 50.5).abs() < 1e-12);
    assert!((tapered.effective_max_dt_ratio(300) - 1.0).abs() < 1e-14);
    assert!((tapered.effective_max_dt_ratio(500) - 1.0).abs() < 1e-14);

    let disabled_smooth = AxisymLtsConfig::new(50.0).with_max_neighbor_ratio(1.0);
    assert_eq!(disabled_smooth.max_neighbor_ratio, None);

    // 2. Unit test porous + interface-ring clamping and neighbor-ratio smoothing
    //    with zero heap reallocations.
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 10,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.10, 0.08, 0.01],
        x_edges: None,
        y_edges: None,
        z_edges: None,
    });
    let n_tot = mesh.n_cells_total();
    let [ni, nj, _] = mesh.dims();
    let ng = mesh.n_ghost();

    let mut por = PorosityField {
        eps: vec![1.0; n_tot],
        phi: vec![0.0; n_tot],
        ..Default::default()
    };
    // Single porous core at owned cells i in 0..=1, j in 0..=1.
    for j in 0..=1 {
        for i in 0..=1 {
            let c = mesh.idx(i, j, 0);
            por.phi[c] = 0.25;
            por.eps[c] = 0.75;
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::with_capacity(n_tot, ni + 2 * ng, nj + 2 * ng);
    bufs.lts_scale.fill(50.0);
    let ptr_scale = bufs.lts_scale.as_ptr();
    let cap_scale = bufs.lts_scale.capacity();
    let ptr_scratch = bufs.lts_scale_scratch.as_ptr();
    let cap_scratch = bufs.lts_scale_scratch.capacity();

    // Clamp porous core + 1 pure-fluid interface ring (Chebyshev distance <= 1).
    let max_r = clamp_axisym_lts_porous_interface_scales(&mesh, &por, None, 0.0, 1, true, &mut bufs);
    assert!((max_r - 50.0).abs() < 1e-14);
    assert_eq!(bufs.lts_scale.as_ptr(), ptr_scale);
    assert_eq!(bufs.lts_scale.capacity(), cap_scale);

    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            let in_clamped_zone = i <= 2 && j <= 2;
            let expected = if in_clamped_zone { 1.0 } else { 50.0 };
            assert!(
                (bufs.lts_scale[c] - expected).abs() < 1e-14,
                "cell ({i},{j}): expected lts_scale={expected}, got {}",
                bufs.lts_scale[c]
            );
        }
    }

    // Smooth neighbor jump ratio to <= 1.5 with zero reallocations.
    let max_after_smooth = smooth_axisym_lts_scales(&mesh, None, 1.5, &mut bufs);
    assert_eq!(bufs.lts_scale.as_ptr(), ptr_scale);
    assert_eq!(bufs.lts_scale_scratch.as_ptr(), ptr_scratch);
    assert_eq!(bufs.lts_scale_scratch.capacity(), cap_scratch);
    assert!((max_after_smooth - 50.0).abs() < 1e-14);

    // Cells directly orthogonally adjacent to the clamped zone (e.g. (3, 0), (3, 1), (3, 2))
    // must be capped to 1.5 * 1.0 = 1.5.
    assert!(
        (bufs.lts_scale[mesh.idx(3, 0, 0)] - 1.5).abs() < 1e-14,
        "expected 1.5 at (3,0), got {}",
        bufs.lts_scale[mesh.idx(3, 0, 0)]
    );
    assert!(
        (bufs.lts_scale[mesh.idx(0, 3, 0)] - 1.5).abs() < 1e-14,
        "expected 1.5 at (0,3), got {}",
        bufs.lts_scale[mesh.idx(0, 3, 0)]
    );

    // 3. Verify compute_axisym_porous_rhs_norms isolates porous cells cleanly.
    let mut state = CfdState {
        u: vec![ConsVar::ZERO; n_tot],
        rhs: vec![ConsVar::ZERO; n_tot],
        ..Default::default()
    };
    state.rhs[mesh.idx(0, 0, 0)].rho = 3.0;
    state.rhs[mesh.idx(5, 5, 0)].rho = 100.0; // pure-fluid cell: ignored
    let (sum_sq, max_abs, n_por) = compute_axisym_porous_rhs_norms(&mesh, &state, &por, None, 0.0);
    assert_eq!(n_por, 4);
    assert!((sum_sq - 9.0).abs() < 1e-14);
    assert!((max_abs - 3.0).abs() < 1e-14);
}

#[derive(Clone, Copy, Debug)]
struct HypersonicMetrics {
    delta_over_r: f64,
    q_stag: f64,
    rhs_l2_rel: f64,
    porous_rhs_l2_rel: f64,
    pos_limited: u64,
}

fn run_hypersonic_hemisphere(
    lts_cfg: AxisymLtsConfig,
    drag_integration: DragIntegration,
    n_steps: usize,
) -> HypersonicMetrics {
    let eos = IdealGas::air();
    let visc = Viscosity::Sutherland;
    let pr = Prandtl(0.71);

    let r_body = 0.05_f64;
    let t_inf = 200.0_f64;
    let rho_inf = 1.0e-3_f64;
    let p_inf = rho_inf * eos.r_gas * t_inf;
    let u_inf_zero = eos.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));
    let a_inf = eos.sound_speed(&u_inf_zero);
    let m_inf = 15.6_f64;
    let u_inf = m_inf * a_inf;
    let u_inf_cons = eos.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));
    let t_wall = 300.0_f64;

    let x_lo = -0.6 * r_body;
    let x_hi = 0.25 * r_body;
    let y_hi = 1.4 * r_body;
    let nx = 18usize;
    let ny = 9usize;
    let x_edges = clustered_edges(nx, x_lo, x_hi, 0.0, 5.0);
    let y_edges = clustered_edges(ny, 0.0, y_hi, 0.0, 1.5);
    let lz = x_edges[1] - x_edges[0];

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [x_lo, 0.0, 0.0],
        bounds_hi: [x_hi, y_hi, lz],
        x_edges: Some(x_edges.clone()),
        y_edges: Some(y_edges.clone()),
        z_edges: None,
    };

    let phi_bulk = 0.20_f64;
    let mut pts = Vec::new();
    let mut solid_temps = Vec::new();
    let sub = 1usize;
    for j in 0..ny {
        let y0 = y_edges[j];
        let dy = y_edges[j + 1] - y0;
        for i in 0..nx {
            let x0 = x_edges[i];
            let dx = x_edges[i + 1] - x0;
            let v_sub = (dx / sub as f64) * (dy / sub as f64) * lz;
            for sj in 0..sub {
                let yc = y0 + (sj as f64 + 0.5) * (dy / sub as f64);
                for si in 0..sub {
                    let xc = x0 + (si as f64 + 0.5) * (dx / sub as f64);
                    let dx_c = xc - r_body;
                    if dx_c * dx_c + yc * yc <= r_body * r_body {
                        pts.push(PeriPoint {
                            id: pts.len() as u64,
                            pos: [xc, yc, 0.5 * lz],
                            vel: [0.0, 0.0, 0.0],
                            volume: phi_bulk * v_sub,
                        });
                        solid_temps.push(t_wall);
                    }
                }
            }
        }
    }

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho_inf,
            u: u_inf,
            v: 0.0,
            w: 0.0,
            p: p_inf,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SupersonicOutflow);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        eps_min: 0.05,
        wrap: BoundaryWrap::default(),
    };
    let drag_cfg = DragConfig {
        viscosity: visc.mu(t_wall),
        include_pressure_grad: false,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: drag_integration,
    };
    let perm_law = PermeabilityLaw::Constant {
        permeability: 1.0e-12,
        forchheimer: 0.0,
    };
    let closure = AxisymInterfaceClosure::for_bulk_solid_fraction(phi_bulk);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| u_inf_cons))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.25,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov))
        .add_plugins(DarcyForchheimerPlugin::uniform(drag_cfg, perm_law))
        .add_plugins(
            AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                ViscousPorosityScaling::InterfaceAware,
                0.25,
            ))
            .with_lts(lts_cfg),
        )
        .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
        .add_plugins(PorousPositivityPlugin::<UniformMesh>::default());

    let n_pts = pts.len();
    app.add_resource(visc);
    app.add_resource(pr);
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points: pts.clone() });
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: 1.0e3,
            a_s: 1.0e3,
        },
    });
    app.add_resource(PeriPointThermal {
        point_indices: (0..n_pts).collect(),
        temps: solid_temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());

    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.add_update_system(
        compute_heat_exchange_all_stages_system,
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
    app.prepare();

    let u_rest_cons = eos.prim_to_cons(&PrimVar::new(
        p_inf / (eos.r_gas * t_wall),
        0.0,
        0.0,
        0.0,
        p_inf,
        t_wall,
    ));
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            let u_base = if por.phi[c] > 0.0 {
                u_rest_cons
            } else {
                u_inf_cons
            };
            st.u[c] = u_base * por.eps[c];
        }
    }

    let mut rhs0 = 0.0_f64;
    let mut prhs0 = 0.0_f64;
    for step in 0..n_steps {
        for _ in 0..3 {
            app.run();
        }
        if step == 0 {
            let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
            rhs0 = bufs.lts_rhs_l2;
            prhs0 = bufs.lts_porous_rhs_l2;
        }
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let bufs = app.get_resource_ref::<AxisymPorousSoaBuffers>().unwrap();
    let pos_stats = app.get_resource_ref::<PorousPositivityStats>().unwrap();
    let [ni, _nj, _] = mesh.dims();

    let mut rho_l = Vec::with_capacity(ni);
    let mut x_l = Vec::with_capacity(ni);
    let mut t_l = Vec::with_capacity(ni);
    let mut phi_l = Vec::with_capacity(ni);
    for i in 0..ni {
        let c = mesh.idx(i, 0, 0);
        let e = por.eps[c].max(1e-12);
        let prm = eos.cons_to_prim(&(st.u[c] * (1.0 / e)));
        assert!(
            prm.rho.is_finite() && prm.rho > 0.0 && prm.t.is_finite() && prm.t > 0.0,
            "non-physical stagnation-line state at i={i}: {prm:?}"
        );
        rho_l.push(prm.rho);
        x_l.push(mesh.cell_centroid(c)[0]);
        t_l.push(prm.t);
        phi_l.push(1.0 - por.eps[c]);
    }

    let i_n = phi_l
        .iter()
        .position(|&ph| ph >= 0.5 * phi_bulk)
        .unwrap_or(ni - 1);
    let x_n = x_edges[i_n];
    let rmax = rho_l[..i_n].iter().copied().fold(rho_inf, f64::max);
    let rmid = 0.5 * (rho_inf + rmax);
    let mut xs = x_lo;
    for i in 1..i_n {
        if rho_l[i] >= rmid && rho_l[i - 1] < rmid {
            let f = (rmid - rho_l[i - 1]) / (rho_l[i] - rho_l[i - 1]).max(1e-30);
            xs = x_l[i - 1] + f * (x_l[i] - x_l[i - 1]);
            break;
        }
    }
    let delta_over_r = (x_n - xs) / r_body;
    let q_stag = if i_n >= 1 {
        let tf = t_l[i_n - 1];
        let ts = t_l[i_n];
        let kf = 0.5 * (visc.mu(tf) * eos.cp(tf) + visc.mu(ts) * eos.cp(ts)) / pr.0;
        let df = closure.subcell_distance_frac(1.0 - phi_l[i_n - 1], 1.0 - phi_l[i_n]);
        kf * (tf - ts) / (df * mesh.spacing(0, i_n - 1))
    } else {
        0.0
    };

    HypersonicMetrics {
        delta_over_r,
        q_stag,
        rhs_l2_rel: bufs.lts_rhs_l2 / rhs0.max(1e-30),
        porous_rhs_l2_rel: bufs.lts_porous_rhs_l2 / prhs0.max(1e-30),
        pos_limited: pos_stats.total_limited_cell_stages,
    }
}

#[test]
fn hypersonic_m15_6_stretched_axisym_porous_overlap_lts_steady_state_parity() {
    let _mpi = mpi_test_guard();
    // Run a stretched M = 15.6 axisymmetric porous-overlap hemisphere to steady
    // state and verify that LTS (with max_dt_ratio = 100, porous-interface
    // clamping, neighbor-ratio smoothing, and taper-to-uniform) reproduces the
    // non-LTS bow-shock standoff Delta/R and stagnation heat flux q_stag for
    // both DragIntegration::PointImplicit and CellExactPointImplicit.
    let n_steps = 2500;
    let non_lts_cfg = AxisymLtsConfig::disabled()
        .with_cfl_inv(0.25)
        .with_cfl_visc(0.25)
        .with_cfl_ramp(30, 0.25);
    let lts_cfg = AxisymLtsConfig::new(100.0)
        .with_cfl_inv(0.25)
        .with_cfl_visc(0.25)
        .with_cfl_ramp(30, 0.25)
        .with_clamp_porous_interface(1)
        .with_max_neighbor_ratio(1.5)
        .with_lts_taper(1000, 600);

    for (label, drag) in [
        ("PointImplicit", DragIntegration::PointImplicit),
        ("CellExactPointImplicit", DragIntegration::CellExactPointImplicit),
    ] {
        let base = run_hypersonic_hemisphere(non_lts_cfg, drag, n_steps);
        let lts = run_hypersonic_hemisphere(lts_cfg, drag, n_steps);

        assert_eq!(base.pos_limited, 0, "{label} non-LTS triggered positivity limiter");
        assert_eq!(lts.pos_limited, 0, "{label} LTS triggered positivity limiter");
        assert!(
            base.rhs_l2_rel < 5e-3 && lts.rhs_l2_rel < 5e-3,
            "{label}: expected global residual drop < 5e-3, got base={:.3e}, lts={:.3e}",
            base.rhs_l2_rel,
            lts.rhs_l2_rel
        );
        assert!(
            lts.porous_rhs_l2_rel < 5e-3,
            "{label}: expected porous residual drop < 5e-3, got lts={:.3e}",
            lts.porous_rhs_l2_rel
        );

        let rel_delta = (lts.delta_over_r - base.delta_over_r).abs() / base.delta_over_r.max(1e-12);
        let rel_q = (lts.q_stag - base.q_stag).abs() / base.q_stag.abs().max(1e-12);
        assert!(
            rel_delta < 0.02,
            "{label}: LTS Delta/R={:.5} diverged from non-LTS {:.5} (rel={:.3}%)",
            lts.delta_over_r,
            base.delta_over_r,
            100.0 * rel_delta
        );
        assert!(
            rel_q < 0.025,
            "{label}: LTS q_stag={:.4e} diverged from non-LTS {:.4e} (rel={:.3}%)",
            lts.q_stag,
            base.q_stag,
            100.0 * rel_q
        );
    }
}
