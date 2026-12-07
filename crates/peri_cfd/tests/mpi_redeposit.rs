#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance tests for [`peri_cfd::redeposit`]
//! (`redeposit_and_preserve_intrinsic`, `redeposit_and_preserve_intrinsic_ramped`,
//! and `RampedRedepositPlugin`).
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions against a
//! 1-rank serial oracle that:
//!
//! 1. **Replicated-point ramped re-deposition across X/Y rank cuts**:
//!    non-uniform compressible flow with a porous block spanning both X and Y
//!    rank boundaries, displaced across multiple cells with intermediate
//!    SSP-RK3 steps, matches the 1-rank serial oracle cell-by-cell in
//!    `CfdState::u`, `PorosityField::eps`, `SolverState::dt`, and
//!    `RampedRedepositReport` diagnostics (`< 1e-11`).
//! 2. **Distributed rank-local `PeriPointSet` + `MpiCouplingBuffers` with
//!    adaptive substepping**: each rank holds a disjoint subset of points (and
//!    `PeriPointThermal`) that migrate across rank boundaries; global
//!    reduction of `max_point_displacement` selects the same adaptive
//!    `n_substeps_executed` on every rank, preserves global gas mass/energy to
//!    `< 1e-12`, and matches the 1-rank serial oracle cell-by-cell (`< 1e-11`).
//! 3. **Distributed rank-local points with zero-point (pure-gas) ranks**:
//!    only rank 0 owns the porous block's points and `PeriPointThermal` while
//!    all ranks `> 0` hold zero local points and zero local temperatures;
//!    verifies that ramping (`n_substeps_executed >= 6`, `cfd_steps_executed > 0`),
//!    intermediate thermal interpolation, and 1-vs-N-rank cell-by-cell MPI
//!    invariance (`< 1e-11`) are preserved rather than silently disabled.
//! 4. **Collective fallback on rank-local point-count mismatch**: when only
//!    rank 0 changes its local point count, all ranks collectively agree to
//!    fall back to `n_substeps_executed == 1, cfd_steps_executed == 0` without
//!    deadlocking.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_redeposit`

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::{Res, ResMut};
use peri_cfd::prelude::*;

struct SerialCommPlugin;

impl Plugin for SerialCommPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    }
}

fn max_cons_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ]
    .into_iter()
    .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
    .fold(0.0_f64, f64::max)
}

#[allow(clippy::too_many_arguments)]
fn build_block_points(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    nx_p: usize,
    ny_p: usize,
    lz: f64,
    target_phi: f64,
) -> PeriPointSet {
    let dx = (x_hi - x_lo) / nx_p as f64;
    let dy = (y_hi - y_lo) / ny_p as f64;
    let total_vol = target_phi * (x_hi - x_lo) * (y_hi - y_lo) * lz;
    let v_p = total_vol / (nx_p * ny_p) as f64;
    let mut points = Vec::with_capacity(nx_p * ny_p);
    let mut id = 0u64;
    for j in 0..ny_p {
        let y = y_lo + (j as f64 + 0.5) * dy;
        for i in 0..nx_p {
            let x = x_lo + (i as f64 + 0.5) * dx;
            points.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0, 0.0, 0.0],
                volume: v_p,
            });
            id += 1;
        }
    }
    PeriPointSet { points }
}

fn slice_points_for_rank(all: &PeriPointSet, rank: usize, size: usize) -> PeriPointSet {
    let n = all.points.len();
    let start = (n * rank) / size;
    let end = (n * (rank + 1)) / size;
    PeriPointSet {
        points: all.points[start..end].to_vec(),
    }
}

fn slice_thermal_for_rank(all: &PeriPointThermal, rank: usize, size: usize) -> PeriPointThermal {
    let n = all.temps.len();
    let start = (n * rank) / size;
    let end = (n * (rank + 1)) / size;
    PeriPointThermal {
        point_indices: (0..(end - start)).collect(),
        temps: all.temps[start..end].to_vec(),
    }
}

fn build_app(
    mesh_cfg: UniformMeshConfig,
    por_cfg: PorosityConfig,
    redeposit_cfg: RampedRedepositConfig,
    use_mpi: bool,
    with_mpi_buffers: bool,
) -> App {
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
        .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));

    let mut app = App::new();
    if use_mpi {
        app.add_plugins(CommPlugin);
    } else {
        app.add_plugins(SerialCommPlugin);
    }
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(mesh_plugin)
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(|_| ConsVar::default()))
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::Minmod,
        ))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(RampedRedepositPlugin::new(redeposit_cfg));
    app.add_resource(mesh_cfg);
    app.add_resource(por_cfg);
    app.add_resource(DepositionStats::default());
    if use_mpi && with_mpi_buffers {
        app.add_resource(MpiCouplingBuffers::default());
    }
    app.prepare();
    app
}

fn init_intrinsic(app: &mut App, gas: &IdealGas, prim_fn: impl Fn(Vec3) -> PrimVar) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let mut state = reg.expect_mut::<CfdState>("CfdState");
    for c in 0..mesh.n_cells_total() {
        let xc = mesh.cell_centroid(c);
        let u_intr = gas.prim_to_cons(&prim_fn(xc));
        let eps = if c < por.eps.len() { por.eps[c] } else { 1.0 };
        state.u[c] = u_intr * eps;
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_mpi_vs_serial(
    comm: &CommHandle,
    label: &str,
    mesh_cfg: &UniformMeshConfig,
    mpi_app: &App,
    ser_app: &App,
    mpi_rep: &RampedRedepositReport,
    ser_rep: &RampedRedepositReport,
    tol: f64,
) {
    assert_eq!(
        mpi_rep.n_substeps_executed, ser_rep.n_substeps_executed,
        "rank {}/{}: {label} n_substeps mismatch",
        comm.rank(),
        comm.size()
    );
    assert_eq!(
        mpi_rep.cfd_steps_executed, ser_rep.cfd_steps_executed,
        "rank {}/{}: {label} cfd_steps mismatch",
        comm.rank(),
        comm.size()
    );
    assert!(mpi_rep.all_positive && ser_rep.all_positive);

    for (name, a, b) in [
        ("gas_mass_before", mpi_rep.gas_mass_before, ser_rep.gas_mass_before),
        ("gas_mass_after", mpi_rep.gas_mass_after, ser_rep.gas_mass_after),
        ("gas_energy_before", mpi_rep.gas_energy_before, ser_rep.gas_energy_before),
        ("gas_energy_after", mpi_rep.gas_energy_after, ser_rep.gas_energy_after),
        (
            "max_point_displacement",
            mpi_rep.max_point_displacement,
            ser_rep.max_point_displacement,
        ),
        (
            "max_eps_change_per_substep",
            mpi_rep.max_eps_change_per_substep,
            ser_rep.max_eps_change_per_substep,
        ),
        ("min_intrinsic_rho", mpi_rep.min_intrinsic_rho, ser_rep.min_intrinsic_rho),
        (
            "min_intrinsic_pressure",
            mpi_rep.min_intrinsic_pressure,
            ser_rep.min_intrinsic_pressure,
        ),
    ] {
        let rel = (a - b).abs() / b.abs().max(1e-30);
        let global_rel = comm.all_reduce_max(rel);
        assert!(
            global_rel <= tol,
            "rank {}/{}: {label} report.{name} rel_diff={global_rel:.3e} > {tol:.1e} (mpi={a:.12e}, ser={b:.12e})",
            comm.rank(),
            comm.size()
        );
    }

    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let ser_dt = ser_app.get_resource_ref::<SolverState>().unwrap().dt;
    let dt_rel = comm.all_reduce_max((mpi_dt - ser_dt).abs() / ser_dt.abs().max(1e-30));
    assert!(
        dt_rel <= tol,
        "rank {}/{}: {label} dt rel_diff={dt_rel:.3e} > {tol:.1e}",
        comm.rank(),
        comm.size()
    );

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
    let mpi_por = mpi_reg.expect::<PorosityField>("PorosityField");

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");
    let ser_por = ser_reg.expect::<PorosityField>("PorosityField");

    let global = GlobalUniformGrid::from_mesh_config(mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();

    let mut local_max_u = 0.0_f64;
    let mut local_max_eps = 0.0_f64;
    for k in 0..ldims[2] {
        for j in 0..ldims[1] {
            for i in 0..ldims[0] {
                let gi = offset[0] + i;
                let gj = offset[1] + j;
                let gk = offset[2] + k;
                let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                local_max_u =
                    local_max_u.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
                local_max_eps =
                    local_max_eps.max((mpi_por.eps[c_mpi] - ser_por.eps[c_ser]).abs());
            }
        }
    }

    let global_max_u = comm.all_reduce_max(local_max_u);
    let global_max_eps = comm.all_reduce_max(local_max_eps);
    assert!(
        global_max_u <= tol,
        "rank {}/{}: {label} CfdState::u rel_diff={global_max_u:.3e} > {tol:.1e}",
        comm.rank(),
        comm.size()
    );
    assert!(
        global_max_eps <= tol,
        "rank {}/{}: {label} PorosityField::eps diff={global_max_eps:.3e} > {tol:.1e}",
        comm.rank(),
        comm.size()
    );
}

fn run_replicated_points_ramped_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    let cfg = RampedRedepositConfig::new(4, 6);

    // Block straddles X = 0.008 and Y = 0.006 rank boundaries in 2x1x1 and 2x2x1.
    let pts0 = build_block_points(0.004, 0.010, 0.003, 0.009, 10, 10, 0.001, 0.55);
    let mut pts1 = pts0.clone();
    for p in &mut pts1.points {
        p.pos[0] += 0.004;
        p.pos[1] += 0.002;
    }

    let prim_fn = |xc: Vec3| -> PrimVar {
        let rho = 1.15 + 0.25 * (TAU * xc[0] / 0.016).sin() * (TAU * xc[1] / 0.012).cos();
        let u = 60.0 + 20.0 * (TAU * xc[0] / 0.016).cos();
        let v = -10.0 + 15.0 * (TAU * xc[1] / 0.012).sin();
        let p = 105_000.0 + 15_000.0 * (TAU * xc[0] / 0.016).sin();
        let t = p / (rho * gas.r_gas);
        PrimVar::new(rho, u, v, 0.0, p, t)
    };

    let mut mpi_app = build_app(mesh_cfg.clone(), por_cfg, cfg, true, false);
    let mut ser_app = build_app(mesh_cfg.clone(), por_cfg, cfg, false, false);

    // Initial deposition and state initialization.
    init_intrinsic(&mut mpi_app, &gas, prim_fn);
    init_intrinsic(&mut ser_app, &gas, prim_fn);
    redeposit_and_preserve_intrinsic(&mut mpi_app, pts0.clone(), None);
    redeposit_and_preserve_intrinsic(&mut ser_app, pts0, None);

    // Run ramped re-deposition across rank boundaries.
    let mpi_rep =
        redeposit_and_preserve_intrinsic_ramped_with_config(&mut mpi_app, pts1.clone(), None);
    let ser_rep = redeposit_and_preserve_intrinsic_ramped_with_config(&mut ser_app, pts1, None);

    compare_mpi_vs_serial(
        comm,
        "replicated_points_ramped",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        &mpi_rep,
        &ser_rep,
        1e-11,
    );
}

fn run_distributed_points_adaptive_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    // Adaptive substep cap: 1.0 cell per substep.
    let cfg = RampedRedepositConfig::new(2, 5).with_max_cell_displacement(1.0);

    let pts0_all = build_block_points(0.003, 0.007, 0.002, 0.006, 8, 8, 0.001, 0.50);
    let mut pts1_all = pts0_all.clone();
    // Move by +4 cells in X and +3 cells in Y (Euclidean = 5 cells -> adaptive n_sub >= 5).
    for p in &mut pts1_all.points {
        p.pos[0] += 0.004;
        p.pos[1] += 0.003;
    }
    let th0_all = PeriPointThermal {
        point_indices: (0..pts0_all.points.len()).collect(),
        temps: vec![300.0; pts0_all.points.len()],
    };
    let th1_all = PeriPointThermal {
        point_indices: (0..pts1_all.points.len()).collect(),
        temps: (0..pts1_all.points.len())
            .map(|i| 350.0 + 2.0 * i as f64)
            .collect(),
    };

    let rank = comm.rank() as usize;
    let size = comm.size() as usize;
    let pts0_local = slice_points_for_rank(&pts0_all, rank, size);
    let pts1_local = slice_points_for_rank(&pts1_all, rank, size);
    let th0_local = slice_thermal_for_rank(&th0_all, rank, size);
    let th1_local = slice_thermal_for_rank(&th1_all, rank, size);

    // Uniform quiescent equilibrium so global mass & energy are conserved to
    // machine precision across all ramp substeps and intermediate SSP-RK3 steps.
    let p0 = 101_325.0;
    let t0 = 310.0;
    let rho0 = p0 / (gas.r_gas * t0);
    let prim0 = PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0);

    let mut mpi_app = build_app(mesh_cfg.clone(), por_cfg, cfg, true, true);
    let mut ser_app = build_app(mesh_cfg.clone(), por_cfg, cfg, false, false);

    init_intrinsic(&mut mpi_app, &gas, |_| prim0);
    init_intrinsic(&mut ser_app, &gas, |_| prim0);

    redeposit_and_preserve_intrinsic(&mut mpi_app, pts0_local, Some(th0_local));
    redeposit_and_preserve_intrinsic(&mut ser_app, pts0_all, Some(th0_all));

    let mpi_rep = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut mpi_app,
        pts1_local,
        Some(th1_local),
    );
    let ser_rep =
        redeposit_and_preserve_intrinsic_ramped_with_config(&mut ser_app, pts1_all, Some(th1_all));

    assert!(
        mpi_rep.n_substeps_executed >= 5,
        "expected adaptive n_substeps >= 5, got {}",
        mpi_rep.n_substeps_executed
    );

    let rel_m = (mpi_rep.gas_mass_after - mpi_rep.gas_mass_before).abs() / mpi_rep.gas_mass_before;
    let rel_e =
        (mpi_rep.gas_energy_after - mpi_rep.gas_energy_before).abs() / mpi_rep.gas_energy_before;
    assert!(
        rel_m < 1e-12,
        "rank {}/{}: MPI distributed gas mass error {rel_m:.3e} >= 1e-12",
        comm.rank(),
        comm.size()
    );
    assert!(
        rel_e < 1e-12,
        "rank {}/{}: MPI distributed gas energy error {rel_e:.3e} >= 1e-12",
        comm.rank(),
        comm.size()
    );

    compare_mpi_vs_serial(
        comm,
        "distributed_points_adaptive",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        &mpi_rep,
        &ser_rep,
        1e-11,
    );
}

#[derive(Default)]
struct ThermalSamples {
    first_temps: Vec<f64>,
}

fn record_thermal_sample_system(
    thermal: Res<PeriPointThermal>,
    mut samples: ResMut<ThermalSamples>,
) {
    if let Some(&t0) = thermal.temps.first() {
        samples.first_temps.push(t0);
    }
}

fn run_distributed_zero_point_ranks_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    let cfg = RampedRedepositConfig::new(3, 4).with_max_cell_displacement(1.0);

    // Porous block starts entirely inside rank 0's subdomain and translates
    // across both X and Y rank boundaries (+5 cells in X, +3 cells in Y;
    // Euclidean = sqrt(34) ≈ 5.83 cells -> adaptive n_sub >= 6).
    let pts0_all = build_block_points(0.001, 0.005, 0.001, 0.005, 6, 6, 0.001, 0.45);
    let mut pts1_all = pts0_all.clone();
    for p in &mut pts1_all.points {
        p.pos[0] += 0.005;
        p.pos[1] += 0.003;
    }
    let th0_all = PeriPointThermal {
        point_indices: (0..pts0_all.points.len()).collect(),
        temps: vec![300.0; pts0_all.points.len()],
    };
    let th1_all = PeriPointThermal {
        point_indices: (0..pts1_all.points.len()).collect(),
        temps: (0..pts1_all.points.len())
            .map(|i| 500.0 + 3.0 * i as f64)
            .collect(),
    };

    // Only rank 0 owns PD points and thermal entries; all other ranks are
    // pure-gas ranks with zero local points and zero local temperatures.
    let (pts0_local, pts1_local, th0_local, th1_local) = if comm.is_root() {
        (
            pts0_all.clone(),
            pts1_all.clone(),
            th0_all.clone(),
            th1_all.clone(),
        )
    } else {
        (
            PeriPointSet { points: Vec::new() },
            PeriPointSet { points: Vec::new() },
            PeriPointThermal {
                point_indices: Vec::new(),
                temps: Vec::new(),
            },
            PeriPointThermal {
                point_indices: Vec::new(),
                temps: Vec::new(),
            },
        )
    };
    if !comm.is_root() {
        assert!(pts0_local.points.is_empty());
        assert!(pts1_local.points.is_empty());
        assert!(th0_local.temps.is_empty());
        assert!(th1_local.temps.is_empty());
    }

    let prim_fn = |xc: Vec3| -> PrimVar {
        let rho = 1.15 + 0.20 * (TAU * xc[0] / 0.016).sin() * (TAU * xc[1] / 0.012).cos();
        let u = 45.0 + 15.0 * (TAU * xc[0] / 0.016).cos();
        let v = -8.0 + 12.0 * (TAU * xc[1] / 0.012).sin();
        let p = 102_000.0 + 12_000.0 * (TAU * xc[0] / 0.016).sin();
        let t = p / (rho * gas.r_gas);
        PrimVar::new(rho, u, v, 0.0, p, t)
    };

    let build_with_tap = |use_mpi: bool, with_mpi_buffers: bool| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin);
        } else {
            app.add_plugins(SerialCommPlugin);
        }
        app.add_plugins(FieldRegistryPlugin)
            .add_plugins(mesh_plugin)
            .add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(|_| ConsVar::default()))
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::Minmod,
            ))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(RampedRedepositPlugin::new(cfg));
        app.add_resource(mesh_cfg.clone());
        app.add_resource(por_cfg);
        app.add_resource(DepositionStats::default());
        app.add_resource(PeriPointThermal {
            point_indices: Vec::new(),
            temps: Vec::new(),
        });
        app.add_resource(ThermalSamples::default());
        app.add_update_system(record_thermal_sample_system, MeshScheduleSet::PostUpdate);
        if use_mpi && with_mpi_buffers {
            app.add_resource(MpiCouplingBuffers::default());
        }
        app.prepare();
        app
    };

    let mut mpi_app = build_with_tap(true, true);
    let mut ser_app = build_with_tap(false, false);

    init_intrinsic(&mut mpi_app, &gas, prim_fn);
    init_intrinsic(&mut ser_app, &gas, prim_fn);

    redeposit_and_preserve_intrinsic(&mut mpi_app, pts0_local, Some(th0_local));
    redeposit_and_preserve_intrinsic(&mut ser_app, pts0_all, Some(th0_all));

    let mpi_rep = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut mpi_app,
        pts1_local,
        Some(th1_local),
    );
    let ser_rep =
        redeposit_and_preserve_intrinsic_ramped_with_config(&mut ser_app, pts1_all, Some(th1_all));

    // All ranks (including zero-point ranks) must execute the full adaptive ramp.
    assert!(
        mpi_rep.n_substeps_executed >= 6,
        "rank {}/{}: expected adaptive n_substeps >= 6 with zero-point ranks, got {}",
        comm.rank(),
        comm.size(),
        mpi_rep.n_substeps_executed
    );
    assert_eq!(
        mpi_rep.cfd_steps_executed,
        (mpi_rep.n_substeps_executed - 1) * cfg.cfd_steps_per_substep,
        "rank {}/{}: expected intermediate CFD steps to execute with zero-point ranks",
        comm.rank(),
        comm.size()
    );

    // Verify thermal interpolation was NOT disabled when other ranks held zero temps.
    let mpi_samples = mpi_app.get_resource_ref::<ThermalSamples>().unwrap();
    let ser_samples = ser_app.get_resource_ref::<ThermalSamples>().unwrap();
    if comm.is_root() {
        assert_eq!(
            mpi_samples.first_temps.len(),
            ser_samples.first_temps.len(),
            "rank 0 thermal sample count mismatch"
        );
        assert!(
            !mpi_samples.first_temps.is_empty(),
            "expected intermediate thermal samples during ramp"
        );
        // First intermediate substep must be strictly interpolated between 300 K and 500 K.
        let expected_first = 300.0 + (1.0 / mpi_rep.n_substeps_executed as f64) * (500.0 - 300.0);
        assert!(
            (mpi_samples.first_temps[0] - expected_first).abs() < 1e-12,
            "expected interpolated first-substep temperature {expected_first}, got {}",
            mpi_samples.first_temps[0]
        );
        for (i, (&tm, &ts)) in mpi_samples
            .first_temps
            .iter()
            .zip(ser_samples.first_temps.iter())
            .enumerate()
        {
            assert!(
                (tm - ts).abs() < 1e-12,
                "intermediate thermal sample {i} mismatch: mpi={tm}, ser={ts}"
            );
        }
    } else {
        assert!(mpi_samples.first_temps.is_empty());
    }

    compare_mpi_vs_serial(
        comm,
        "distributed_zero_point_ranks",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        &mpi_rep,
        &ser_rep,
        1e-11,
    );
}

fn run_mismatched_point_count_collective_fallback_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.008, 0.008, 0.001],
        ..Default::default()
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-4,
    };
    let cfg = RampedRedepositConfig::new(4, 3);

    let pts0_all = build_block_points(0.002, 0.006, 0.002, 0.006, 4, 4, 0.001, 0.4);
    let rank = comm.rank() as usize;
    let size = comm.size() as usize;
    let pts0_local = slice_points_for_rank(&pts0_all, rank, size);

    // Only rank 0 changes its point count; all ranks must agree on n_substeps == 1.
    let mut pts1_local = pts0_local.clone();
    if comm.is_root() && !pts1_local.points.is_empty() {
        pts1_local.points.pop();
    }

    let mut mpi_app = build_app(mesh_cfg, por_cfg, cfg, true, true);
    init_intrinsic(&mut mpi_app, &gas, |_| {
        PrimVar::new(1.2, 10.0, 0.0, 0.0, 101_325.0, 294.0)
    });
    redeposit_and_preserve_intrinsic(&mut mpi_app, pts0_local, None);

    let rep = redeposit_and_preserve_intrinsic_ramped_with_config(&mut mpi_app, pts1_local, None);
    assert_eq!(rep.n_substeps_executed, 1);
    assert_eq!(rep.cfd_steps_executed, 0);
    assert!(rep.all_positive);
}

#[test]
fn mpi_redeposit_invariance() {
    let comm = CommHandle::new();
    run_replicated_points_ramped_mpi(&comm);
    run_distributed_points_adaptive_mpi(&comm);
    run_distributed_zero_point_ranks_mpi(&comm);
    run_mismatched_point_count_collective_fallback_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
