#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for `quasi_steady::advance_subapp_quasi_steady`
//! under `--features mpi-routing`.
//!
//! Verifies across 1, 2, and 4 ranks that:
//! 1. All ranks exit on the exact same convergence substep (`min == max`) with
//!    identical `QuasiSteadyReport` diagnostics (both `QuasiSteady` and
//!    `DualTime { Bdf2 }` with Weiss–Smith low-Mach preconditioning, local
//!    pseudo-time stepping, and Anderson acceleration).
//! 2. Both the convergence exit step and the converged cell-by-cell conserved
//!    state `CfdState.u` match a 1-rank serial oracle on every rank.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_quasi_steady_advance`

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, MeshScheduleSet,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
use grass_multi::{MultiAppExt, SubApps};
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

#[allow(clippy::too_many_arguments)]
fn build_porous_slab_subapps(
    cfg_mesh: UniformMeshConfig,
    pts: Vec<PeriPoint>,
    law: PermeabilityLaw,
    u_in: f64,
    p_out: f64,
    t0: f64,
    phi: f64,
    use_mpi: bool,
) -> App {
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let eps = 1.0 - phi;
    let rho_in = p_out / (R_GAS * t0);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho_in,
            u: u_in,
            v: 0.0,
            w: 0.0,
            t: t0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    if use_mpi {
        cfd.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        });
    } else {
        cfd.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(cfg_mesh));
    }

    cfd.add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

    cfd.add_resource(PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    cfd.add_resource(PeriPointSet { points: pts });
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    cfd.add_resource(PorosityRateTracker::default());
    cfd.add_resource(DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    });
    cfd.add_resource(PointPermeability::uniform(law));
    cfd.add_resource(InterphaseForceField::default());
    cfd.add_resource(MpiCouplingBuffers::default());

    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);
    cfd.prepare();

    let mut parent = App::new();
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.prepare();
    parent
}

#[allow(clippy::too_many_arguments)]
fn verify_mode(
    comm: &MpiCommBackend,
    cfg_mesh: &UniformMeshConfig,
    all_pts: &[PeriPoint],
    local_pts: &[PeriPoint],
    law: PermeabilityLaw,
    qs_cfg: &QuasiSteadyConfig,
    dt_solid: f64,
    n_macro: usize,
    state_tol: f64,
    label: &str,
) {
    let rank = comm.rank();
    let size = comm.size();
    let u_in = 5.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let phi = 0.14;

    let mpi_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        local_pts.to_vec(),
        law,
        u_in,
        p_out,
        t0,
        phi,
        true,
    );
    let ser_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        all_pts.to_vec(),
        law,
        u_in,
        p_out,
        t0,
        phi,
        false,
    );

    for macro_step in 1..=n_macro {
        let rep_mpi = {
            let subs_cell = mpi_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs = subs_cell.borrow_mut();
            let subs_ref = subs.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs_ref, "cfd", dt_solid, qs_cfg)
        };
        let rep_ser = {
            let subs_cell = ser_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs = subs_cell.borrow_mut();
            let subs_ref = subs.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs_ref, "cfd", dt_solid, qs_cfg)
        };

        assert!(
            rep_mpi.converged && !rep_mpi.diverged,
            "{label} step={macro_step} rank={rank}/{size}: did not converge: {rep_mpi:?}"
        );
        assert!(
            rep_ser.converged && !rep_ser.diverged,
            "{label} step={macro_step}: serial oracle did not converge: {rep_ser:?}"
        );

        // 1. Identical convergence exit step across all MPI ranks.
        let min_steps = comm.all_reduce_min_f64(rep_mpi.substeps as f64).round() as usize;
        let max_steps = (-comm.all_reduce_min_f64(-(rep_mpi.substeps as f64))).round() as usize;
        assert_eq!(
            min_steps, max_steps,
            "{label} step={macro_step}: exit substep mismatch across ranks (min={min_steps}, max={max_steps})"
        );

        // 2. Identical exit step compared to the 1-rank serial oracle.
        assert_eq!(
            rep_mpi.substeps, rep_ser.substeps,
            "{label} step={macro_step} rank={rank}/{size}: mpi substeps {} != serial {}",
            rep_mpi.substeps, rep_ser.substeps
        );

        // 3. Identical report diagnostics across all MPI ranks.
        let min_res = comm.all_reduce_min_f64(rep_mpi.final_residual_l2);
        let max_res = -comm.all_reduce_min_f64(-rep_mpi.final_residual_l2);
        assert!(
            (max_res - min_res).abs() <= 1e-13 * max_res.abs().max(1.0),
            "{label} step={macro_step}: final_residual_l2 mismatch across ranks ({min_res:.6e} vs {max_res:.6e})"
        );
        let min_p_lo = comm.all_reduce_min_f64(rep_mpi.min_pressure);
        let min_p_hi = -comm.all_reduce_min_f64(-rep_mpi.min_pressure);
        assert!(
            (min_p_hi - min_p_lo).abs() <= 1e-12 * min_p_hi.abs().max(1.0),
            "{label} step={macro_step}: min_pressure mismatch across ranks ({min_p_lo} vs {min_p_hi})"
        );

        // 4. Synchronized physical clock matches dt_solid * macro_step.
        let t_mpi = inspect_subapp_resource::<SolverState, f64>(&mpi_parent, "cfd", |s| s.time);
        assert!(
            (t_mpi - dt_solid * macro_step as f64).abs() < 1e-11,
            "{label} step={macro_step} rank={rank}/{size}: clock={t_mpi}"
        );

        // 5. Cell-by-cell converged conserved state matches 1-rank serial oracle.
        let global = GlobalUniformGrid::from_mesh_config(cfg_mesh);
        let (max_rel_u, n_checked) =
            inspect_subapp_resource::<UniformMesh, (f64, usize)>(&mpi_parent, "cfd", |sub_mesh| {
                inspect_subapp_resource::<FieldRegistry, (f64, usize)>(
                    &mpi_parent,
                    "cfd",
                    |sub_reg| {
                        inspect_subapp_resource::<UniformMesh, (f64, usize)>(
                            &ser_parent,
                            "cfd",
                            |ser_mesh| {
                                inspect_subapp_resource::<FieldRegistry, (f64, usize)>(
                                    &ser_parent,
                                    "cfd",
                                    |ser_reg| {
                                        let sub_state = sub_reg.expect::<CfdState>("CfdState");
                                        let ser_state = ser_reg.expect::<CfdState>("CfdState");
                                        let offset = global.local_offset(sub_mesh);
                                        let [lni, lnj, lnk] = sub_mesh.dims();
                                        let ng = sub_mesh.n_ghost();
                                        let mut max_rel = 0.0f64;
                                        let mut count = 0usize;
                                        for k in 0..lnk {
                                            for j in 0..lnj {
                                                for i in 0..lni {
                                                    let c_sub =
                                                        sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                                                    let c_ser = ser_mesh.idx_raw(
                                                        offset[0] + i + ng,
                                                        offset[1] + j + ng,
                                                        offset[2] + k + ng,
                                                    );
                                                    let a = sub_state.u[c_sub];
                                                    let b = ser_state.u[c_ser];
                                                    for (va, vb) in [
                                                        (a.rho, b.rho),
                                                        (a.rho_u, b.rho_u),
                                                        (a.rho_v, b.rho_v),
                                                        (a.rho_w, b.rho_w),
                                                        (a.rho_e, b.rho_e),
                                                    ] {
                                                        let rel =
                                                            (va - vb).abs() / vb.abs().max(1.0);
                                                        max_rel = max_rel.max(rel);
                                                    }
                                                    count += 1;
                                                }
                                            }
                                        }
                                        (max_rel, count)
                                    },
                                )
                            },
                        )
                    },
                )
            });

        assert!(n_checked > 0);
        assert!(
            max_rel_u < state_tol,
            "{label} step={macro_step} rank={rank}/{size}: max cell state diff vs serial = {max_rel_u:.3e} (tol {state_tol:.1e})"
        );
    }
}

#[test]
fn mpi_advance_subapp_quasi_steady_identical_exit_and_state() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 4,
        nz: 2,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.25, 0.125],
        ..Default::default()
    };

    // Build deterministic PD points inside x in [0.25, 0.75] spanning all Y and Z.
    let dx = 1.0 / cfg_mesh.nx as f64;
    let dy = 0.25 / cfg_mesh.ny as f64;
    let dz = 0.125 / cfg_mesh.nz as f64;
    let cell_vol = dx * dy * dz;
    let phi = 0.14;
    let i0 = cfg_mesh.nx / 4;
    let i1 = (3 * cfg_mesh.nx) / 4;

    let mut all_pts = Vec::new();
    let mut id = 1u64;
    for k in 0..cfg_mesh.nz {
        for j in 0..cfg_mesh.ny {
            for i in i0..i1 {
                all_pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * dx,
                        (j as f64 + 0.5) * dy,
                        (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: phi * cell_vol,
                });
                id += 1;
            }
        }
    }

    // Partition points unevenly across ranks so stencils straddle CFD rank boundaries.
    let n_total = all_pts.len();
    let mut start = 0usize;
    let mut my_range = 0..0;
    for r in 0..(size as usize) {
        let count = if r + 1 == size as usize {
            n_total - start
        } else {
            (n_total / size as usize).saturating_sub(if r == 0 && size > 1 { 3 } else { 0 })
        };
        if r == rank as usize {
            my_range = start..(start + count);
        }
        start += count;
    }
    let local_pts = &all_pts[my_range];

    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let dt_solid = 0.5;

    // Case 1: QuasiSteady with Weiss–Smith preconditioning + LTS (exact round-off invariance).
    let qs_ws_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.25,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 2_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_mode(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law,
        &qs_ws_cfg,
        dt_solid,
        1,
        1e-11,
        "quasi_steady_ws",
    );

    // Case 2: QuasiSteady with Weiss–Smith + LTS + Anderson Acceleration.
    let qs_aa_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 2_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_mode(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law,
        &qs_aa_cfg,
        dt_solid,
        1,
        1e-5,
        "quasi_steady_ws_aa",
    );

    // Case 3: DualTime BDF2 with Weiss–Smith + LTS across 2 macro steps.
    let dt_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.25,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 2_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_mode(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law,
        &dt_cfg,
        dt_solid,
        2,
        1e-11,
        "dual_time_bdf2_ws",
    );

    grass_mpi::finalize_mpi();
}
