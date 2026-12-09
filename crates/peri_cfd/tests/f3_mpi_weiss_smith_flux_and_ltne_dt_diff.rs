#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance test for:
//! 1. Opt-in Weiss–Smith low-Mach preconditioned HLLC flux mode
//!    (`VolumeAveragedMusclPlugin::with_weiss_smith_flux()`) on a 2nd-order
//!    MUSCL (`ng = 2`) porous channel.
//! 2. `PointImplicitLtnePlugin` damping coupled to the Darcy pressure-diffusion
//!    smoother `dps_dt_diff` under step-1 compaction at intermediate low
//!    pressure (`p_out = 3000 Pa`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_flux_and_ltne_dt_diff`
//! `mpirun --oversubscribe -np 2 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_flux_and_ltne_dt_diff`
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f3_mpi_weiss_smith_flux_and_ltne_dt_diff`

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, FvMesh,
    MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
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

#[allow(clippy::too_many_arguments)]
fn make_2d_slab_points(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    x0: f64,
    x1: f64,
    phi: f64,
) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let v_cell = dx * dy * lz;
    let mut pts = Vec::new();
    for j in 0..ny {
        let yc = (j as f64 + 0.5) * dy;
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= x0 && xc <= x1 {
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [xc, yc, 0.5 * lz],
                    vel: [0.0; 3],
                    volume: phi * v_cell,
                });
            }
        }
    }
    pts
}

#[allow(clippy::too_many_arguments)]
fn build_coupled_porous_ltne_app(
    cfg_mesh: UniformMeshConfig,
    all_pts_init: &[PeriPoint],
    all_pts_compact: &[PeriPoint],
    all_laws: &[PermeabilityLaw],
    all_temps: &[f64],
    p_in: f64,
    p_out: f64,
    t_gas_init: f64,
    mu: f64,
    h_v_solid: f64,
    rank: i32,
    size: i32,
    use_mpi: bool,
) -> App {
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t_gas_init });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let s = ((x[0] - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let p_x = p_in + s * (p_out - p_in);
        let rho_x = p_x / (R_GAS * t_gas_init);
        eos.prim_to_cons(&PrimVar::new(rho_x, 0.2, 0.0, 0.0, p_x, t_gas_init))
    };

    let (pts_init, pts_compact, laws, idxs, temps) = if use_mpi {
        let mut pi = Vec::new();
        let mut pc = Vec::new();
        let mut lw = Vec::new();
        let mut ix = Vec::new();
        let mut tm = Vec::new();
        for k in 0..all_pts_init.len() {
            if (k as i32) % size == rank {
                ix.push(pi.len());
                pi.push(all_pts_init[k]);
                pc.push(all_pts_compact[k]);
                lw.push(all_laws[k].clone());
                tm.push(all_temps[k]);
            }
        }
        (pi, pc, lw, ix, tm)
    } else {
        (
            all_pts_init.to_vec(),
            all_pts_compact.to_vec(),
            all_laws.to_vec(),
            (0..all_pts_init.len()).collect(),
            all_temps.to_vec(),
        )
    };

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
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(
            VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                .with_weiss_smith_flux(),
        )
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: mu,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: h_v_solid,
            a_s: 1.0,
        },
    });
    app.add_resource(PeriPointSet { points: pts_init });
    app.add_resource(PeriPointThermal {
        point_indices: idxs,
        temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(InterpolatedGasField::default());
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

    // Configure global grid on MpiCouplingBuffers and seed initial porosity + bulk state.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let bufs_cell = app.resource_cell(TypeId::of::<MpiCouplingBuffers>()).unwrap();
        let mut bufs_b = bufs_cell.borrow_mut();
        let mpi_bufs = bufs_b.downcast_mut::<MpiCouplingBuffers>().unwrap();
        mpi_bufs.set_global_grid(global.clone());
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        if use_mpi {
            let comm = app.get_resource_ref::<CommResource>().unwrap();
            mpi_bufs.configure_subdomain(&mesh, &global, por_cfg);
            mpi_bufs.sync_points(comm.0.as_ref(), &pts_r.points);
            deposit_solid_fraction_global(&mesh, &global, mpi_bufs.global_points(), &mut por, por_cfg);
        } else {
            deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        }
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = st.u[c] * por.eps[c];
        }
    }

    // Apply step-1 compaction jump before the advance.
    {
        let pts_cell = app.get_mut_resource(TypeId::of::<PeriPointSet>()).unwrap();
        let mut pts_mut = pts_cell.borrow_mut();
        pts_mut.downcast_mut::<PeriPointSet>().unwrap().points = pts_compact;
    }
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let bufs_cell = app.resource_cell(TypeId::of::<MpiCouplingBuffers>()).unwrap();
        let mut bufs_b = bufs_cell.borrow_mut();
        let mpi_bufs = bufs_b.downcast_mut::<MpiCouplingBuffers>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        if use_mpi {
            let comm = app.get_resource_ref::<CommResource>().unwrap();
            mpi_bufs.sync_points(comm.0.as_ref(), &pts_r.points);
            deposit_solid_fraction_global(&mesh, &global, mpi_bufs.global_points(), &mut por, por_cfg);
        } else {
            deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        }
    }

    app
}

#[test]
fn mpi_invariance_weiss_smith_muscl_and_ltne_dt_diff() {
    let world = get_mpi_world();
    let comm = MpiCommBackend::new(world);
    let rank = comm.rank();
    let size = comm.size();

    let nx = 16;
    let ny = 1;
    let lx = 0.04;
    let ly = 0.005;
    let lz = 0.005;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let phi_init = 0.15;
    let phi_compact = 0.22;
    let mu = 1.85e-5;
    let p_out = 3000.0;
    let p_in = 3450.0;
    let t_gas_init = 300.0;
    let t_solid = 450.0;
    let h_v_solid = 5.0e7;

    let all_pts_init = make_2d_slab_points(nx, ny, lx, ly, lz, x0, x1, phi_init);
    let all_pts_compact = make_2d_slab_points(nx, ny, lx, ly, lz, x0, x1, phi_compact);
    let all_laws: Vec<PermeabilityLaw> = all_pts_init
        .iter()
        .map(|pt| {
            let frac = ((pt.pos[0] - x0) / (x1 - x0)).clamp(0.0, 1.0);
            PermeabilityLaw::Constant {
                permeability: 5.0e-10 * (1.0 + 2.0 * frac),
                forchheimer: 0.0,
            }
        })
        .collect();
    let all_temps = vec![t_solid; all_pts_init.len()];

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    // Case 1: Fixed-step exact MPI parity (Anderson off) under step-1 compaction + LTNE.
    let qs_parity = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            cfl_pseudo: Some(0.8),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 0,
            darcy_peclet_cutoff: true,
            darcy_pressure_smoother_cfl: 50.0,
            darcy_pressure_smoother_max_eta: 100.0,
            ..Default::default()
        }),
        max_substeps: 80,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-8,
        abs_residual_tol: 1e-10,
        state_change_tol: 1e-8,
        ..Default::default()
    };

    // Case 2: Full convergence with Anderson acceleration + Weiss-Smith MUSCL + LTNE dt_diff.
    let qs_conv = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            cfl_pseudo: Some(0.8),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 8,
            anderson_interval: 10,
            darcy_peclet_cutoff: true,
            darcy_pressure_smoother_cfl: 50.0,
            darcy_pressure_smoother_max_eta: 100.0,
            ..Default::default()
        }),
        max_substeps: 12_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 2.5e-4,
        abs_residual_tol: 2.5e-5,
        state_change_tol: 1e-6,
        ..Default::default()
    };

    for (label, qs_cfg, require_converged, tol) in [
        ("step1_compaction_exact_parity", &qs_parity, false, 1e-10),
        ("step1_compaction_converged", &qs_conv, true, 5e-3),
    ] {
        let mut app_mpi = build_coupled_porous_ltne_app(
            cfg_mesh.clone(),
            &all_pts_init,
            &all_pts_compact,
            &all_laws,
            &all_temps,
            p_in,
            p_out,
            t_gas_init,
            mu,
            h_v_solid,
            rank,
            size,
            true,
        );
        let mut app_ser = build_coupled_porous_ltne_app(
            cfg_mesh.clone(),
            &all_pts_init,
            &all_pts_compact,
            &all_laws,
            &all_temps,
            p_in,
            p_out,
            t_gas_init,
            mu,
            h_v_solid,
            0,
            1,
            false,
        );

        let rep_mpi = advance_porous_flow_quasi_steady(&mut app_mpi, 5e-3, qs_cfg);
        let rep_ser = advance_porous_flow_quasi_steady(&mut app_ser, 5e-3, qs_cfg);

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

        let offset = global.local_offset(&mesh_m);
        let [ni, nj, nk] = mesh_m.dims();
        let ng = mesh_m.n_ghost();
        let rho_scale = p_out / (R_GAS * t_gas_init);
        let mom_scale = rho_scale * 340.0;
        let e_scale = p_out;
        let scales = [rho_scale, mom_scale, mom_scale, mom_scale, e_scale];
        let mut max_u_rel = 0.0_f64;
        let mut worst_info = (0usize, 0usize, 0.0f64, 0.0f64);
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let cm = mesh_m.idx_raw(i + ng, j + ng, k + ng);
                    let cs = mesh_s.idx_raw(
                        offset[0] + i + ng,
                        offset[1] + j + ng,
                        offset[2] + k + ng,
                    );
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
                        let r = (a - b).abs() / b.abs().max(scales[comp]);
                        if r > max_u_rel {
                            max_u_rel = r;
                            worst_info = (offset[0] + i, comp, a, b);
                        }
                    }
                }
            }
        }
        let g_max_u = -comm.all_reduce_min_f64(-max_u_rel);
        assert!(
            g_max_u <= tol,
            "rank {rank}/{size} ({label}) MPI invariance failed: max_u_rel={g_max_u:.3e} > {tol:.3e} worst={worst_info:?} (mpi_substeps={}, ser_substeps={})",
            rep_mpi.substeps,
            rep_ser.substeps
        );
    }

    grass_mpi::finalize_mpi();
}
