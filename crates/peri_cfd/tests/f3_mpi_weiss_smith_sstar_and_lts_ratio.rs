#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance test for:
//! 1. The full Weiss–Smith preconditioned-wave-speed HLLC
//!    (`preconditioned_flux_wave_speeds = true`: preconditioned `s_l`, `s_r`,
//!    `s_star` and `p_star`) in a 2nd-order MUSCL (`ng = 2`) porous channel.
//! 2. A larger `max_local_dt_ratio = 32` bounded cell-to-cell by
//!    `max_local_dt_neighbor_ratio = 2` (one Jacobi pass over halo-exchanged
//!    scales).
//!
//! 3. The plenum pressure correction (series Darcy path conductance and
//!    Galerkin path-profile step, the default), per stage and windowed, with
//!    and without the carried Darcy β².
//!
//! The case is a low-Mach `SubsonicInflow` porous channel at `p_out = 3000 Pa`
//! decomposed along x, so rank cuts cross both the porous slab and its
//! interfaces where the local pseudo-time scale jumps.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_sstar_and_lts_ratio`
//! `mpirun --oversubscribe -np 2 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_sstar_and_lts_ratio`
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_sstar_and_lts_ratio`

use std::any::TypeId;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, FvMesh, MeshScheduleSet,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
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

fn make_slab_points(nx: usize, lx: f64, ly: f64, lz: f64, phi: f64) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let v_cell = dx * ly * lz;
    let (x0, x1) = (0.25 * lx, 0.75 * lx);
    let mut pts = Vec::new();
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc >= x0 && xc <= x1 {
            pts.push(PeriPoint {
                id: pts.len() as u64,
                pos: [xc, 0.5 * ly, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * v_cell,
            });
        }
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn build_app(
    cfg_mesh: UniformMeshConfig,
    all_pts: &[PeriPoint],
    k_perm: f64,
    p_out: f64,
    u_in: f64,
    t0: f64,
    rank: i32,
    size: i32,
    use_mpi: bool,
) -> App {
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

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t0))
    };

    let pts: Vec<PeriPoint> = if use_mpi {
        all_pts
            .iter()
            .enumerate()
            .filter(|(k, _)| (*k as i32) % size == rank)
            .map(|(_, p)| *p)
            .collect()
    } else {
        all_pts.to_vec()
    };
    let laws = vec![
        PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
        };
        pts.len()
    ];
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);

    let mut app = App::new();
    if use_mpi {
        app.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        });
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(cfg_mesh));
    }
    app.add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(
            VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                .with_weiss_smith_flux(),
        )
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: 1.85e-5,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_resource(MpiCouplingBuffers::default());
    app.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    app.prepare();

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let bufs_cell = app
            .resource_cell(TypeId::of::<MpiCouplingBuffers>())
            .unwrap();
        let mut bufs_b = bufs_cell.borrow_mut();
        let mpi_bufs = bufs_b.downcast_mut::<MpiCouplingBuffers>().unwrap();
        mpi_bufs.set_global_grid(global.clone());
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        if use_mpi {
            let comm = app.get_resource_ref::<CommResource>().unwrap();
            mpi_bufs.configure_subdomain(&mesh, &global, por_cfg);
            mpi_bufs.sync_points(comm.0.as_ref(), &pts_r.points);
            deposit_solid_fraction_global(
                &mesh,
                &global,
                mpi_bufs.global_points(),
                &mut por,
                por_cfg,
            );
        } else {
            deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        }
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = st.u[c] * por.eps[c];
        }
    }
    app
}

#[test]
fn mpi_invariance_full_weiss_smith_flux_and_neighbor_bounded_lts() {
    let world = get_mpi_world();
    let comm = MpiCommBackend::new(world);
    let rank = comm.rank();
    let size = comm.size();

    let nx = 16;
    let (lx, ly, lz) = (0.04, 0.005, 0.005);
    let p_out = 3000.0;
    let u_in = 0.15;
    let t0 = 300.0;
    let k_perm = 1.0e-10;
    let all_pts = make_slab_points(nx, lx, ly, lz, 0.15);
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let ws = WeissSmithPrecondConfig {
        min_mach: 0.5,
        cfl_pseudo: Some(0.35),
        local_time_stepping: true,
        max_local_dt_ratio: 32.0,
        max_local_dt_neighbor_ratio: 2.0,
        anderson_depth: 0,
        darcy_peclet_cutoff: true,
        darcy_pressure_smoother_cfl: 50.0,
        darcy_pressure_smoother_max_eta: 15.0,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    // Case 1: fixed 400 pseudo-steps (unreachable tolerances), exact parity.
    let qs_parity = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(ws),
        max_substeps: 400,
        min_substeps: 20,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: 1e-30,
        abs_residual_tol: 1e-30,
        state_change_tol: 1e-30,
        ..Default::default()
    };
    // Case 2: fixed 400 pseudo-steps with a small cutoff (M_cut = 0.05) and
    // the default p_star-only flux, where the local pseudo-time scales vary
    // strongly across the slab interfaces, so the neighbor bound and its halo
    // exchange are active at the rank cuts.
    let qs_parity_lts = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.05,
            preconditioned_flux_wave_speeds: false,
            ..ws
        }),
        ..qs_parity
    };
    // Case 4: fixed 400 pseudo-steps of the full preconditioned flux at a
    // small cutoff (M_cut = 1e-3): the face β² is floored by the halo-exchanged
    // cell β² column and each cell's pseudo-time step by its neighbor face β²,
    // so rank cuts must reproduce the serial run exactly.
    let qs_parity_full_small = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            preconditioned_flux_wave_speeds: true,
            ..ws
        }),
        ..qs_parity
    };
    // Case 3: converged to abs_residual_tol = 1e-7.
    let qs_conv = QuasiSteadyConfig {
        max_substeps: 180_000,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        ..qs_parity
    };
    // Case 5: small cutoff (M_cut = 1e-3), p_star-only flux, LTS
    // ratio 4, with the carried Darcy-Peclet β² in pure gas and the global
    // plenum pressure correction. The plenum flood fill crosses rank cuts and
    // `Ṁ`, `G` and the carried β² are all-reduced, so rank counts must agree.
    let ws_plenum = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        max_local_dt_ratio: 4.0,
        max_local_dt_neighbor_ratio: 0.0,
        preconditioned_flux_wave_speeds: false,
        darcy_beta_gas_carry: true,
        plenum_pressure_correction: 0.5,
        ..ws
    };
    let qs_parity_plenum = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(ws_plenum),
        ..qs_parity
    };

    // Cases 6 and 7: the same plenum correction (series Darcy path
    // conductance from a Jacobi-PCG solve with one halo exchange and
    // all-reduced dot products per iteration, path-profile step) with the
    // window-averaged cadence `K = 20` (parity), and the earlier half-cell
    // plenum-only step kept for ablation (`plenum_half_cell_step`, converged;
    // this is the configuration the former converged plenum case ran). The
    // default path-profile step at `ω = 0.5` does not meet `abs 1e-7` within
    // 180 000 substeps on this 3 kPa channel (measured on the Macs
    // 2026-12-09, np = 1 and 2, no divergence); recorded follow-on.
    let ws_path_parity = WeissSmithPrecondConfig {
        plenum_pressure_correction: 0.2,
        plenum_correction_interval: 20,
        ..ws_plenum
    };
    // Case 8: the path step without the carried Darcy β² (pure-gas β² stays
    // at the cutoff), at the windowed setting accepted without the carry
    // (`ω = 0.05`, `K = 20`; see `assert_plenum_correction_stable`).
    let ws_path_nocarry = WeissSmithPrecondConfig {
        darcy_beta_gas_carry: false,
        plenum_pressure_correction: 0.05,
        plenum_correction_interval: 20,
        ..ws_plenum
    };
    let qs_parity_path_nocarry = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(ws_path_nocarry),
        ..qs_parity
    };
    let ws_half_conv = WeissSmithPrecondConfig {
        plenum_half_cell_step: true,
        ..ws_plenum
    };
    let qs_parity_path = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(ws_path_parity),
        ..qs_parity
    };
    let qs_conv_half = QuasiSteadyConfig {
        preconditioning: LowMachPrecond::WeissSmith(ws_half_conv),
        ..qs_conv
    };

    for (label, qs_cfg, require_converged, tol) in [
        ("fixed_400_plenum_path_k20_parity", &qs_parity_path, false, 1e-10),
        ("fixed_400_plenum_path_nocarry_k20_parity", &qs_parity_path_nocarry, false, 1e-10),
        ("converged_plenum_half_cell_ablation_abs_1e-7", &qs_conv_half, true, 1e-5),
        ("fixed_400_exact_parity", &qs_parity, false, 1e-10),
        ("fixed_400_lts_active_parity", &qs_parity_lts, false, 1e-10),
        ("fixed_400_full_flux_mcut_1e-3_parity", &qs_parity_full_small, false, 1e-10),
        ("converged_abs_1e-7", &qs_conv, true, 1e-5),
        ("fixed_400_plenum_mcut_1e-3_parity", &qs_parity_plenum, false, 1e-10),
    ] {
        let mut app_mpi = build_app(
            cfg_mesh.clone(),
            &all_pts,
            k_perm,
            p_out,
            u_in,
            t0,
            rank,
            size,
            true,
        );
        let mut app_ser = build_app(
            cfg_mesh.clone(),
            &all_pts,
            k_perm,
            p_out,
            u_in,
            t0,
            0,
            1,
            false,
        );
        let rep_mpi = advance_porous_flow_quasi_steady(&mut app_mpi, 0.25, qs_cfg);
        let rep_ser = advance_porous_flow_quasi_steady(&mut app_ser, 0.25, qs_cfg);
        if rank == 0 {
            eprintln!(
                "[{label}] np={size} mpi: substeps={} conv={} res={:.3e}; serial: substeps={} conv={} res={:.3e}",
                rep_mpi.substeps,
                rep_mpi.converged,
                rep_mpi.final_residual_l2,
                rep_ser.substeps,
                rep_ser.converged,
                rep_ser.final_residual_l2
            );
        }
        assert!(
            !rep_mpi.diverged && !rep_ser.diverged,
            "rank {rank}/{size} ({label}) diverged: mpi={rep_mpi:?}, ser={rep_ser:?}"
        );
        if require_converged {
            assert!(
                rep_mpi.converged && rep_ser.converged,
                "rank {rank}/{size} ({label}) failed to converge: mpi={rep_mpi:?}, ser={rep_ser:?}"
            );
        }
        assert!(rep_mpi.min_pressure > 0.5 * p_out && rep_mpi.min_density > 0.0);

        let mesh_m = app_mpi.get_resource_ref::<UniformMesh>().unwrap();
        let mesh_s = app_ser.get_resource_ref::<UniformMesh>().unwrap();
        let global = GlobalUniformGrid::from_serial_mesh(&mesh_s);
        let reg_m = app_mpi.get_resource_ref::<FieldRegistry>().unwrap();
        let reg_s = app_ser.get_resource_ref::<FieldRegistry>().unwrap();
        let st_m = reg_m.expect::<CfdState>("CfdState");
        let st_s = reg_s.expect::<CfdState>("CfdState");
        let bufs_m = app_mpi.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
        let bufs_s = app_ser.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();

        let offset = global.local_offset(&mesh_m);
        let [ni, nj, nk] = mesh_m.dims();
        let ng = mesh_m.n_ghost();
        let rho_scale = p_out / (R_GAS * t0);
        let mom_scale = rho_scale * 340.0;
        let scales = [rho_scale, mom_scale, mom_scale, mom_scale, p_out];
        let mut max_u_rel = 0.0_f64;
        let mut max_lts_rel = 0.0_f64;
        let mut max_scale = 0.0_f64;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let cm = mesh_m.idx_raw(i + ng, j + ng, k + ng);
                    let cs =
                        mesh_s.idx_raw(offset[0] + i + ng, offset[1] + j + ng, offset[2] + k + ng);
                    let um = st_m.u[cm];
                    let us = st_s.u[cs];
                    for (comp, (a, b)) in [
                        (um.rho, us.rho),
                        (um.rho_u, us.rho_u),
                        (um.rho_v, us.rho_v),
                        (um.rho_w, us.rho_w),
                        (um.rho_e, us.rho_e),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        max_u_rel = max_u_rel.max((a - b).abs() / b.abs().max(scales[comp]));
                    }
                    let (sm, ss) = (bufs_m.local_dt_scale[cm], bufs_s.local_dt_scale[cs]);
                    max_lts_rel = max_lts_rel.max((sm - ss).abs() / ss.abs().max(1.0));
                    max_scale = max_scale.max(sm);
                }
            }
        }
        let g_max_u = -comm.all_reduce_min_f64(-max_u_rel);
        let g_max_lts = -comm.all_reduce_min_f64(-max_lts_rel);
        let g_max_scale = -comm.all_reduce_min_f64(-max_scale);
        if rank == 0 {
            eprintln!(
                "[{label}] np={size} max_u_rel={g_max_u:.3e} max_lts_scale_rel={g_max_lts:.3e} max_lts_scale={g_max_scale:.3}"
            );
        }
        assert!(
            g_max_u <= tol,
            "rank {rank}/{size} ({label}) MPI invariance failed: max_u_rel={g_max_u:.3e} > {tol:.3e} (mpi_substeps={}, ser_substeps={})",
            rep_mpi.substeps,
            rep_ser.substeps
        );
        if label.contains("plenum") {
            // The plenum must be labelled identically and the correction active.
            eprintln!(
                "[{label}] rank={rank} np={size} plenum_n mpi={} ser={} G mpi={:.6e} ser={:.6e} carried_b2 mpi={:.6e} ser={:.6e}",
                bufs_m.plenum_n_cells,
                bufs_s.plenum_n_cells,
                bufs_m.plenum_conductance,
                bufs_s.plenum_conductance,
                bufs_m.last_carried_beta_sq,
                bufs_s.last_carried_beta_sq
            );
            assert!(bufs_s.plenum_n_cells > 0, "plenum not labelled: {}", bufs_s.plenum_n_cells);
            assert_eq!(bufs_m.plenum_n_cells, bufs_s.plenum_n_cells, "plenum label differs");
            assert!(
                bufs_s.plenum_conductance > 0.0
                    && (bufs_m.plenum_conductance - bufs_s.plenum_conductance).abs()
                        <= tol * bufs_s.plenum_conductance,
                "plenum conductance differs"
            );
            if label.contains("nocarry") {
                assert_eq!(bufs_s.last_carried_beta_sq, 0.0, "Darcy beta carried");
            } else {
                assert!(bufs_s.last_carried_beta_sq > 0.0, "Darcy beta not carried");
            }
        }
        if label.contains("plenum") && !label.contains("half_cell") {
            // The series path conductance (not the half-cell value) must be
            // the Newton denominator (the default), the solve must have
            // converged on every rank count, and the step must have fired.
            eprintln!(
                "[{label}] rank={rank} np={size} G_path mpi={:.6e} ser={:.6e} G_half={:.6e} cg_iters mpi={} ser={} cg_rel mpi={:.2e} dp mpi={:.3e} ser={:.3e}",
                bufs_m.plenum_conductance,
                bufs_s.plenum_conductance,
                bufs_s.plenum_half_cell_conductance,
                bufs_m.plenum_path_cg_iters,
                bufs_s.plenum_path_cg_iters,
                bufs_m.plenum_path_cg_rel_res,
                bufs_m.last_plenum_dp,
                bufs_s.last_plenum_dp
            );
            assert!(
                bufs_s.plenum_conductance < 0.1 * bufs_s.plenum_half_cell_conductance,
                "path conductance not active"
            );
            assert!(bufs_m.plenum_path_cg_rel_res <= 1e-9, "path CG not converged");
            assert!(bufs_m.last_plenum_dp != 0.0, "plenum step never fired");
        }
        if label == "fixed_400_lts_active_parity" {
            // The neighbor bound must actually be exercised in this case.
            assert!(g_max_scale > 2.0, "LTS inactive: max scale {g_max_scale}");
        }
        if !require_converged {
            assert!(
                g_max_lts <= 1e-10,
                "rank {rank}/{size} ({label}) LTS scale parity failed: {g_max_lts:.3e}"
            );
        }
    }

    grass_mpi::finalize_mpi();
}
