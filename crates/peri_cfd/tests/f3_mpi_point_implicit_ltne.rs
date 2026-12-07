#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for gas-side point-implicit LTNE
//! preconditioning (`PointImplicitLtnePlugin` /
//! `point_implicit_ltne_pre_update_system`) fused with
//! `LowMachPrecond::WeissSmith` and all-stage MPI interphase heat exchange
//! (`compute_heat_exchange_all_stages_mpi_system`).
//!
//! Exercises two stiff high-`h_v` 2-D porous-medium scenarios with the
//! cross-rank `QuadraticBSpline` deposition kernel on `1×1×1`, `2×1×1`, and
//! `2×2×1` decompositions:
//!
//! 1. **Open-channel 2-D stiff Wakao–Kaguei low-Mach throughflow**
//!    (`PorousFlowAdvanceMode::QuasiSteady` + `LowMachPrecond::WeissSmith`):
//!    - Verifies stiff convergence (`d_p = 40 μm`, `h_v ~ 1e8 W/(m³·K)`),
//!    - Verifies exact interphase heat-exchange pair symmetry (`< 1e-12`),
//!    - Verifies transverse `y`-uniformity across `2×2×1` rank cuts (`< 1e-11`),
//!    - Verifies cell-by-cell CFD conserved-state decomposition invariance
//!      against a 1-rank serial oracle (`< 1e-10`).
//!
//! 2. **Periodic 2-D stiff LTNE dual-time BDF1 equilibration**
//!    (`PorousFlowAdvanceMode::DualTime` + `LowMachPrecond::WeissSmith`):
//!    - Exercises fused Weiss–Smith + BDF1 + point-implicit LTNE preconditioning
//!      with an extreme cold-to-hot jump (`300 K -> 900 K`, `h_v = 2e8 W/(m³·K)`),
//!    - Verifies convergence to the exact analytical BDF1 equilibrium,
//!    - Verifies exact interphase pair symmetry (`< 1e-12`) and cell-by-cell
//!      decomposition invariance against a 1-rank serial oracle (`< 1e-10`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test -p peri_cfd --features mpi-routing --test f3_mpi_point_implicit_ltne`

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, HaloPeriodicity,
    MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::prelude::*;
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

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("f3_mpi_point_implicit_ltne supports 1, 2, or 4 ranks; got {other}"),
    }
}

fn max_cons_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    let comps = [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ];
    comps
        .into_iter()
        .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
        .fold(0.0_f64, f64::max)
}

fn heat_pair_rel_error(app: &App) -> f64 {
    let q_pd = app
        .get_resource_ref::<InterphaseHeatTransfer>()
        .unwrap()
        .total_q_watts;
    let s_e = app
        .get_resource_ref::<CfdEnergySourceField>()
        .unwrap()
        .total_s_e_watts;
    (q_pd + s_e).abs() / q_pd.abs().max(1.0e-30)
}

/// Partition global points across ranks by owned x/y index bands (intentionally
/// offset from the CFD mesh cut on 2/4 ranks so stencils cross rank boundaries).
fn partition_points_for_rank(
    all_pts: &[PeriPoint],
    all_temps: &[f64],
    rank: i32,
    size: i32,
) -> (Vec<PeriPoint>, Vec<usize>, Vec<f64>) {
    let mut pts = Vec::new();
    let mut idxs = Vec::new();
    let mut temps = Vec::new();
    for (k, (&p, &t)) in all_pts.iter().zip(all_temps.iter()).enumerate() {
        if (k as i32) % size == rank {
            pts.push(p);
            idxs.push(pts.len() - 1);
            temps.push(t);
        }
    }
    (pts, idxs, temps)
}

/// Build an open-channel 2-D stiff LTNE CFD App (either MPI-decomposed or 1-rank serial oracle).
#[allow(clippy::too_many_arguments)]
fn build_open_channel_app(
    nx: usize,
    ny: usize,
    dx: f64,
    eps: f64,
    u_in: f64,
    p_out: f64,
    t_in: f64,
    corr: HeatTransferCorrelation,
    por_cfg: PorosityConfig,
    all_pts: &[PeriPoint],
    all_temps: &[f64],
    mpi_decomp: Option<([i32; 3], i32, i32)>,
) -> App {
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let rho_in = p_out / (R_GAS * t_in);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, dx],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        PorousSubsonicInflow {
            eps,
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        PorousPressureOutlet {
            eps,
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    if mpi_decomp.is_some() {
        app.add_plugins(CommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg)
                    .with_halo_periodicity(HaloPeriodicity::on([false, true, false])),
            );
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(mesh_cfg));
    }

    app.add_plugins(CfdStatePlugin::new(move |_| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
    }))
    .add_plugins(IdealGasPlugin)
    .add_plugins(PorosityPlugin::prescribed(move |_| eps))
    .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
    .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
        cfl: 0.4,
        fixed_dt: None,
        viscous: false,
    }))
    .add_plugins(IntegratorPlugin::rk3())
    .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
    .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
    .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());

    let (pts, idxs, temps) = if let Some((_decomp, rank, size)) = mpi_decomp {
        partition_points_for_rank(all_pts, all_temps, rank, size)
    } else {
        (
            all_pts.to_vec(),
            (0..all_pts.len()).collect(),
            all_temps.to_vec(),
        )
    };

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: idxs,
        temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_resource(MpiCouplingBuffers::default());

    app.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    app.add_update_system(
        sync_mpi_thermal_system.before("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        compute_heat_exchange_all_stages_mpi_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();
    app
}

/// Build a periodic 2-D stiff LTNE dual-time CFD App (MPI-decomposed or 1-rank serial oracle).
#[allow(clippy::too_many_arguments)]
fn build_periodic_dual_time_app(
    nx: usize,
    ny: usize,
    dx: f64,
    eps: f64,
    p0: f64,
    t_g0: f64,
    corr: HeatTransferCorrelation,
    por_cfg: PorosityConfig,
    all_pts: &[PeriPoint],
    all_temps: &[f64],
    mpi_decomp: Option<([i32; 3], i32, i32)>,
) -> App {
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let rho0 = p0 / (R_GAS * t_g0);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, dx],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    if mpi_decomp.is_some() {
        app.add_plugins(CommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg)
                    .with_halo_periodicity(HaloPeriodicity::on([true, true, false])),
            );
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(mesh_cfg));
    }

    app.add_plugins(CfdStatePlugin::new(move |_| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t_g0)) * eps
    }))
    .add_plugins(IdealGasPlugin)
    .add_plugins(PorosityPlugin::prescribed(move |_| eps))
    .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
    .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
        cfl: 0.4,
        fixed_dt: None,
        viscous: false,
    }))
    .add_plugins(IntegratorPlugin::rk3())
    .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
    .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
    .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());

    let (pts, idxs, temps) = if let Some((_decomp, rank, size)) = mpi_decomp {
        partition_points_for_rank(all_pts, all_temps, rank, size)
    } else {
        (
            all_pts.to_vec(),
            (0..all_pts.len()).collect(),
            all_temps.to_vec(),
        )
    };

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: idxs,
        temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_resource(MpiCouplingBuffers::default());

    app.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    if mpi_decomp.is_some() {
        app.add_update_system(
            sync_mpi_thermal_system.before("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            compute_heat_exchange_all_stages_mpi_system.label("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
    } else {
        app.add_update_system(
            compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
    }
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();
    app
}

fn run_open_channel_stiff_mpi(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);

    let nx = 12usize;
    let ny = 8usize;
    let dx = 2.5e-3;
    let eps = 0.86;
    let phi = 1.0 - eps;
    let u_in = 1.8;
    let p_out = 101_325.0;
    let t_in = 300.0;
    let t_hot = 480.0;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 4.0e-5,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap {
            periodic: [false, true, false],
        },
        ..Default::default()
    };

    let mut all_pts = Vec::with_capacity(nx * ny);
    let mut all_temps = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let id = (j * nx + i + 1) as u64;
            all_pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: phi * dx * dx * dx,
            });
            let frac = (i as f64 + 0.5) / nx as f64;
            all_temps.push(t_in + (t_hot - t_in) * frac);
        }
    }

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1.0e-2,
            min_velocity: 0.0,
            cfl_pseudo: Some(0.4),
            local_time_stepping: true,
            max_local_dt_ratio: 8.0,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 6_000,
        rel_residual_tol: 1.0e-12,
        abs_residual_tol: 1.0e-12,
        state_change_tol: 1.0e-12,
        check_interval: 25,
        ..Default::default()
    };

    let mut mpi_app = build_open_channel_app(
        nx,
        ny,
        dx,
        eps,
        u_in,
        p_out,
        t_in,
        corr,
        por_cfg,
        &all_pts,
        &all_temps,
        Some((decomp, rank, size)),
    );
    let rep_mpi = advance_porous_flow_quasi_steady(&mut mpi_app, 1.0e-3, &qs_cfg);
    assert!(
        rep_mpi.converged,
        "rank {rank}/{size}: open-channel stiff LTNE MPI failed to converge: {rep_mpi:?}"
    );
    let pair_err = heat_pair_rel_error(&mpi_app);
    assert!(
        pair_err < 1.0e-12,
        "rank {rank}/{size}: interphase heat pair error {pair_err:.3e} >= 1e-12"
    );

    // 1-rank serial oracle with identical parameters.
    let mut ser_app = build_open_channel_app(
        nx,
        ny,
        dx,
        eps,
        u_in,
        p_out,
        t_in,
        corr,
        por_cfg,
        &all_pts,
        &all_temps,
        None,
    );
    let rep_ser = advance_porous_flow_quasi_steady(&mut ser_app, 1.0e-3, &qs_cfg);
    assert!(
        rep_ser.converged,
        "serial oracle open-channel stiff LTNE failed to converge: {rep_ser:?}"
    );

    // Cell-by-cell MPI decomposition invariance vs serial oracle + transverse y-uniformity.
    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
    let mpi_por = mpi_reg.expect::<PorosityField>("PorosityField");

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");

    let global = GlobalUniformGrid {
        dims: [nx, ny, 1],
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [nx as f64 * dx, ny as f64 * dx, dx],
    };
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();
    let eos = IdealGas::air();

    let mut local_max_diff = 0.0_f64;
    let mut local_max_y_var = 0.0_f64;
    for j in 0..ldims[1] {
        for i in 0..ldims[0] {
            let gi = offset[0] + i;
            let gj = offset[1] + j;
            let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, ng);
            let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, ng_ser);
            let c_ser_y0 = ser_mesh.idx_raw(gi + ng_ser, ng_ser, ng_ser);

            local_max_diff = local_max_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));

            let t_mpi = eos.cons_to_prim(&(mpi_st.u[c_mpi] * (1.0 / mpi_por.eps[c_mpi]))).t;
            let t_ref = eos.cons_to_prim(&(ser_st.u[c_ser_y0] * (1.0 / eps))).t;
            local_max_y_var = local_max_y_var.max((t_mpi - t_ref).abs() / t_ref);
        }
    }
    let global_max_diff = comm.all_reduce_max(local_max_diff);
    let global_max_y_var = comm.all_reduce_max(local_max_y_var);
    assert!(
        global_max_diff < 1.0e-10,
        "rank {rank}/{size}: open-channel MPI vs serial max_cons_rel_diff={global_max_diff:.3e}"
    );
    assert!(
        global_max_y_var < 1.0e-11,
        "rank {rank}/{size}: open-channel transverse y-uniformity error={global_max_y_var:.3e}"
    );
}

fn run_periodic_dual_time_stiff_mpi(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);

    let nx = 8usize;
    let ny = 8usize;
    let dx = 5.0e-3;
    let eps = 0.85;
    let phi = 1.0 - eps;
    let p0 = 101_325.0;
    let t_g0 = 300.0;
    let t_s = 900.0;
    let h_v = 2.0e8;
    let dt_solid = 2.0e-5;

    let corr = HeatTransferCorrelation::ConstantSurface {
        h_sf: h_v / phi,
        a_s: 1.0,
    };
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap {
            periodic: [true, true, false],
        },
        ..Default::default()
    };

    let mut all_pts = Vec::with_capacity(nx * ny);
    let mut all_temps = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let id = (j * nx + i + 1) as u64;
            all_pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: phi * dx * dx * dx,
            });
            all_temps.push(t_s);
        }
    }

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.2,
            min_velocity: 0.0,
            cfl_pseudo: Some(0.4),
            local_time_stepping: true,
            max_local_dt_ratio: 8.0,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 2_000,
        rel_residual_tol: 1.0e-12,
        abs_residual_tol: 1.0e-12,
        state_change_tol: 1.0e-12,
        check_interval: 10,
        ..Default::default()
    };

    let mut mpi_app = build_periodic_dual_time_app(
        nx,
        ny,
        dx,
        eps,
        p0,
        t_g0,
        corr,
        por_cfg,
        &all_pts,
        &all_temps,
        Some((decomp, rank, size)),
    );
    let rep_mpi = advance_porous_flow_quasi_steady(&mut mpi_app, dt_solid, &qs_cfg);
    assert!(
        rep_mpi.converged,
        "rank {rank}/{size}: periodic DualTime stiff LTNE MPI failed to converge: {rep_mpi:?}"
    );
    let pair_err = heat_pair_rel_error(&mpi_app);
    assert!(
        pair_err < 1.0e-12,
        "rank {rank}/{size}: periodic DualTime interphase pair error {pair_err:.3e}"
    );

    let mut ser_app = build_periodic_dual_time_app(
        nx,
        ny,
        dx,
        eps,
        p0,
        t_g0,
        corr,
        por_cfg,
        &all_pts,
        &all_temps,
        None,
    );
    let rep_ser = advance_porous_flow_quasi_steady(&mut ser_app, dt_solid, &qs_cfg);
    assert!(
        rep_ser.converged,
        "serial oracle periodic DualTime stiff LTNE failed to converge: {rep_ser:?}"
    );

    // Exact BDF1 analytical equilibrium temperature.
    let rho0 = p0 / (R_GAS * t_g0);
    let cv = R_GAS / (1.4 - 1.0);
    let alpha_phys = h_v * dt_solid / (eps * rho0 * cv);
    let t_bdf1_exact = (t_g0 + alpha_phys * t_s) / (1.0 + alpha_phys);

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
    let mpi_por = mpi_reg.expect::<PorosityField>("PorosityField");

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");

    let global = GlobalUniformGrid {
        dims: [nx, ny, 1],
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [nx as f64 * dx, ny as f64 * dx, dx],
    };
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();
    let eos = IdealGas::air();

    let mut local_max_diff = 0.0_f64;
    let mut local_max_t_err = 0.0_f64;
    for j in 0..ldims[1] {
        for i in 0..ldims[0] {
            let gi = offset[0] + i;
            let gj = offset[1] + j;
            let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, ng);
            let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, ng_ser);

            local_max_diff = local_max_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
            let t_mpi = eos.cons_to_prim(&(mpi_st.u[c_mpi] * (1.0 / mpi_por.eps[c_mpi]))).t;
            local_max_t_err = local_max_t_err.max((t_mpi - t_bdf1_exact).abs());
        }
    }
    let global_max_diff = comm.all_reduce_max(local_max_diff);
    let global_max_t_err = comm.all_reduce_max(local_max_t_err);
    assert!(
        global_max_diff < 1.0e-10,
        "rank {rank}/{size}: periodic DualTime MPI vs serial max_cons_rel_diff={global_max_diff:.3e}"
    );
    assert!(
        global_max_t_err < 1.0e-3,
        "rank {rank}/{size}: periodic DualTime T_g error vs exact BDF1 = {global_max_t_err:.3e} K"
    );
}

#[test]
fn mpi_point_implicit_ltne_weiss_smith_and_dual_time() {
    let comm = CommHandle::new();
    run_open_channel_stiff_mpi(&comm);
    run_periodic_dual_time_stiff_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
