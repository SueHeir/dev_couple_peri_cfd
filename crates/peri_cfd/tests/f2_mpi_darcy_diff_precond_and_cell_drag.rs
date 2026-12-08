#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance test for:
//! 1. Deposited cell-local drag conductance `gamma_cell` from spatially varying
//!    per-point `PermeabilityLaw::Constant` laws with Quadratic B-spline
//!    deposition in `PointImplicitDragPrecondPlugin::from_deposited()`.
//! 2. Viscous / Darcy-stiffness Peclet preconditioning cutoff and exact
//!    MPI-partitioned tridiagonal pressure-diffusion smoother in
//!    `peri_cfd::quasi_steady` on a low-pressure, low-Mach porous channel
//!    (`M ~ 1e-3`, `p ~ 334 Pa`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_darcy_diff_precond_and_cell_drag`

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, FvMesh, MeshScheduleSet,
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
fn build_low_p_porous_subapps(
    cfg_mesh: UniformMeshConfig,
    pts: Vec<PeriPoint>,
    laws: Vec<PermeabilityLaw>,
    p_in: f64,
    p_out: f64,
    g_init: f64,
    t0: f64,
    phi: f64,
    mu: f64,
    use_mpi: bool,
) -> App {
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let _ = phi;

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let s = ((x[0] - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let p_x = p_in + s * (p_out - p_in);
        let rho_x = p_x / (R_GAS * t0);
        eos.prim_to_cons(&PrimVar::new(rho_x, g_init / rho_x, 0.0, 0.0, p_x, t0))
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
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: mu,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

    cfd.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    cfd.add_resource(PeriPointSet { points: pts });
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    cfd.add_resource(PorosityRateTracker::default());
    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);

    let mut parent = App::new();
    parent.add_subapp("cfd", cfd);
    parent
}

fn configure_mpi_grid(
    parent: &mut App,
    cfg_mesh: &UniformMeshConfig,
    comm: &dyn CommBackend,
    is_mpi: bool,
) {
    let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
    let mut subs_b = subs_cell.borrow_mut();
    let subs = subs_b.downcast_mut::<SubApps>().unwrap();
    subs.prepare("cfd");
    let part = subs.find("cfd").unwrap();
    let global = GlobalUniformGrid::from_mesh_config(cfg_mesh);
    let mesh_c = part.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
    let reg_c = part.resource_cell(TypeId::of::<FieldRegistry>()).unwrap();
    let pts_c = part.resource_cell(TypeId::of::<PeriPointSet>()).unwrap();
    let cfg_c = part.resource_cell(TypeId::of::<PorosityConfig>()).unwrap();
    let bufs_c = part
        .resource_cell(TypeId::of::<MpiCouplingBuffers>())
        .unwrap();
    let mesh = mesh_c.borrow();
    let mesh = mesh.downcast_ref::<UniformMesh>().unwrap();
    let reg = reg_c.borrow();
    let reg = reg.downcast_ref::<FieldRegistry>().unwrap();
    let pts = pts_c.borrow();
    let pts = pts.downcast_ref::<PeriPointSet>().unwrap();
    let pcfg = *cfg_c.borrow().downcast_ref::<PorosityConfig>().unwrap();
    let mut por = reg.expect_mut::<PorosityField>("PorosityField");
    let mut state = reg.expect_mut::<CfdState>("CfdState");
    let mut bufs_b = bufs_c.borrow_mut();
    let bufs = bufs_b.downcast_mut::<MpiCouplingBuffers>().unwrap();
    bufs.set_global_grid(global.clone());
    if is_mpi {
        bufs.configure_subdomain(mesh, &global, pcfg);
        bufs.sync_points(comm, &pts.points);
        deposit_solid_fraction_global(mesh, &global, bufs.global_points(), &mut por, pcfg);
    } else {
        deposit_solid_fraction_global(mesh, &global, &pts.points, &mut por, pcfg);
    }
    for c in 0..mesh.n_cells_total() {
        state.u[c] = state.u[c] * por.eps[c];
    }
}

#[test]
fn mpi_invariance_darcy_diff_precond_and_deposited_cell_drag() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let nx = 24usize;
    let lx = 0.048;
    let ly = 0.005;
    let lz = 0.005;
    let dx = lx / nx as f64;
    let v_cell = dx * ly * lz;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let phi = 0.15;
    let p_in = 400.0;
    let p_out = 334.0;
    let t0 = 300.0;
    let mu = 1.85e-5;
    let k_base = 5.0e-10;
    let g_init = (p_in * p_in - p_out * p_out) * k_base / (2.0 * R_GAS * t0 * (x1 - x0) * mu);

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let mut all_pts = Vec::new();
    let mut all_laws = Vec::new();
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc >= x0 && xc <= x1 {
            all_pts.push(PeriPoint {
                id: all_pts.len() as u64,
                pos: [xc, 0.5 * ly, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * v_cell,
            });
            let frac = (xc - x0) / (x1 - x0);
            all_laws.push(PermeabilityLaw::Constant {
                permeability: k_base * (1.0 + 1.5 * frac),
                forchheimer: 0.0,
            });
        }
    }

    // Uneven point ownership across ranks to stress MPI routing.
    let n_pts = all_pts.len();
    let mut start = 0usize;
    let mut my_range = 0..0;
    for r in 0..size as usize {
        let count = if r == size as usize - 1 {
            n_pts - start
        } else {
            (n_pts / size as usize).saturating_sub(if r == 0 && size > 1 { 1 } else { 0 })
        };
        if r == rank as usize {
            my_range = start..(start + count);
        }
        start += count;
    }
    let local_pts = all_pts[my_range.clone()].to_vec();
    let local_laws = all_laws[my_range].to_vec();

    // Case 1: QuasiSteady with Darcy Peclet cutoff + exact MPI tridiagonal
    // pressure-diffusion smoother + deposited gamma_cell drag precond (no AA -> round-off parity).
    let qs_no_aa = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            cfl_pseudo: Some(0.8),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 0,
            darcy_peclet_cutoff: true,
            darcy_pressure_smoother_cfl: 50.0,
            ..Default::default()
        }),
        max_substeps: 200,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-6,
        ..Default::default()
    };

    // Case 2: Full convergence with Anderson acceleration + Darcy smoother.
    let qs_aa = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 1e-3,
            cfl_pseudo: Some(0.8),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 8,
            anderson_interval: 10,
            darcy_peclet_cutoff: true,
            darcy_pressure_smoother_cfl: 50.0,
            ..Default::default()
        }),
        max_substeps: 8_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-7,
        abs_residual_tol: 1e-10,
        state_change_tol: 1e-8,
        ..Default::default()
    };

    for (label, cfg, require_converged, tol) in [
        ("darcy_smoother_no_aa_parity", &qs_no_aa, false, 1e-10),
        ("darcy_smoother_aa_converged", &qs_aa, true, 1e-5),
    ] {
        let mut mpi_parent = build_low_p_porous_subapps(
            cfg_mesh.clone(),
            local_pts.clone(),
            local_laws.clone(),
            p_in,
            p_out,
            g_init,
            t0,
            phi,
            mu,
            true,
        );
        configure_mpi_grid(&mut mpi_parent, &cfg_mesh, &comm, true);

        let mut ser_parent = build_low_p_porous_subapps(
            cfg_mesh.clone(),
            all_pts.clone(),
            all_laws.clone(),
            p_in,
            p_out,
            g_init,
            t0,
            phi,
            mu,
            false,
        );
        configure_mpi_grid(&mut ser_parent, &cfg_mesh, &comm, false);

        let rep_mpi = {
            let subs_cell = mpi_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs_b = subs_cell.borrow_mut();
            let subs = subs_b.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs, "cfd", 1.0, cfg)
        };
        let rep_ser = {
            let subs_cell = ser_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs_b = subs_cell.borrow_mut();
            let subs = subs_b.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs, "cfd", 1.0, cfg)
        };

        assert!(!rep_mpi.diverged, "rank {rank}/{size} ({label}) diverged: {rep_mpi:?}");
        if require_converged {
            assert!(
                rep_mpi.converged && rep_ser.converged,
                "rank {rank}/{size} ({label}) failed to converge: mpi={rep_mpi:?}, ser={rep_ser:?}"
            );
        }
        if !require_converged {
            assert_eq!(
                rep_mpi.substeps, rep_ser.substeps,
                "rank {rank}/{size} ({label}) substep mismatch: mpi={} ser={}",
                rep_mpi.substeps, rep_ser.substeps
            );
        }

        let min_sub = comm.all_reduce_min_f64(rep_mpi.substeps as f64);
        let max_sub = -comm.all_reduce_min_f64(-(rep_mpi.substeps as f64));
        assert_eq!(min_sub, max_sub, "rank {rank}/{size} ({label}) ranks exited on different steps");

        // Compare deposited gamma_cell and conserved state U cell-by-cell against serial oracle.
        let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
        let subs_m_cell = mpi_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let subs_m = subs_m_cell.borrow();
        let subs_m = subs_m.downcast_ref::<SubApps>().unwrap();
        let part_m = subs_m.find("cfd").unwrap();

        let subs_s_cell = ser_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let subs_s = subs_s_cell.borrow();
        let subs_s = subs_s.downcast_ref::<SubApps>().unwrap();
        let part_s = subs_s.find("cfd").unwrap();

        let mesh_m_c = part_m.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
        let mesh_m = mesh_m_c.borrow();
        let mesh_m = mesh_m.downcast_ref::<UniformMesh>().unwrap();
        let mesh_s_c = part_s.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
        let mesh_s = mesh_s_c.borrow();
        let mesh_s = mesh_s.downcast_ref::<UniformMesh>().unwrap();

        let reg_m_c = part_m.resource_cell(TypeId::of::<FieldRegistry>()).unwrap();
        let reg_m = reg_m_c.borrow();
        let reg_m = reg_m.downcast_ref::<FieldRegistry>().unwrap();
        let st_m = reg_m.expect::<CfdState>("CfdState");

        let reg_s_c = part_s.resource_cell(TypeId::of::<FieldRegistry>()).unwrap();
        let reg_s = reg_s_c.borrow();
        let reg_s = reg_s.downcast_ref::<FieldRegistry>().unwrap();
        let st_s = reg_s.expect::<CfdState>("CfdState");

        let f_m_c = part_m.resource_cell(TypeId::of::<InterphaseForceField>()).unwrap();
        let f_m = f_m_c.borrow();
        let f_m = f_m.downcast_ref::<InterphaseForceField>().unwrap();
        let f_s_c = part_s.resource_cell(TypeId::of::<InterphaseForceField>()).unwrap();
        let f_s = f_s_c.borrow();
        let f_s = f_s.downcast_ref::<InterphaseForceField>().unwrap();

        let offset = global.local_offset(mesh_m);
        let [ni, nj, nk] = mesh_m.dims();
        let ng = mesh_m.n_ghost();
        let mut max_u_rel = 0.0f64;
        let mut max_g_rel = 0.0f64;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let cm = mesh_m.idx_raw(i + ng, j + ng, k + ng);
                    let cs = mesh_s.idx_raw(offset[0] + i + ng, offset[1] + j + ng, offset[2] + k + ng);
                    let um = st_m.u[cm];
                    let us = st_s.u[cs];
                    for (a, b) in [
                        (um.rho, us.rho),
                        (um.rho_u, us.rho_u),
                        (um.rho_v, us.rho_v),
                        (um.rho_w, us.rho_w),
                        (um.rho_e, us.rho_e),
                    ] {
                        let r = (a - b).abs() / b.abs().max(1e-12);
                        max_u_rel = max_u_rel.max(r);
                    }
                    let gm = f_m.deposited_gamma_cell_tensor(cm)[0];
                    let gs = f_s.deposited_gamma_cell_tensor(cs)[0];
                    let gr = (gm - gs).abs() / gs.abs().max(1.0);
                    max_g_rel = max_g_rel.max(gr);
                }
            }
        }
        let g_max_u = -comm.all_reduce_min_f64(-max_u_rel);
        let g_max_g = -comm.all_reduce_min_f64(-max_g_rel);
        assert!(
            g_max_u <= tol,
            "rank {rank}/{size} ({label}) state MPI invariance failed: max_u_rel={g_max_u:.3e} > {tol:.3e}"
        );
        assert!(
            g_max_g <= tol,
            "rank {rank}/{size} ({label}) deposited gamma_cell MPI invariance failed: max_g_rel={g_max_g:.3e} > {tol:.3e}"
        );
    }

    grass_mpi::finalize_mpi();
}
