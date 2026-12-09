#![cfg(feature = "mpi-routing")]

//! Parity-only probe (not a gate): runs the quasi-steady advance with the
//! Peclet cutoff and the partitioned Darcy pressure smoother on, under MPI,
//! and prints a bitwise digest of each rank's interior conserved state. The
//! parity script copies this file into `crates/peri_cfd/tests/` of both the
//! branch and `main` trees, so the same digest lines can be diffed between
//! trees on the same host. Uses only API that exists on both trees.

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use grass_multi::{MultiAppExt, SubApps};
use peri_cfd::prelude::*;

fn build_quasi_steady_app(cfg_mesh: UniformMeshConfig, pts: Vec<PeriPoint>, k: f64) -> App {
    let (p_in, p_out, t0, mu) = (400.0, 334.0, 300.0, 1.85e-5);
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let (x0, x1) = (0.25 * lx, 0.75 * lx);
    let g_init = (p_in * p_in - p_out * p_out) * k / (2.0 * R_GAS * t0 * (x1 - x0) * mu);
    let laws = vec![
        PermeabilityLaw::Constant {
            permeability: k,
            forchheimer: 0.0,
        };
        pts.len()
    ];

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    for side in [
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        bcs.set(side, SlipWall);
    }
    let init_gas = move |x: Vec3| {
        let s = ((x[0] - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let p_x = p_in + s * (p_out - p_in);
        let rho_x = p_x / (R_GAS * t0);
        IdealGas::air().prim_to_cons(&PrimVar::new(rho_x, g_init / rho_x, 0.0, 0.0, p_x, t0))
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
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

fn configure_quasi_steady_grid(parent: &mut App, cfg_mesh: &UniformMeshConfig, comm: &dyn CommBackend) {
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
    bufs.configure_subdomain(mesh, &global, pcfg);
    bufs.sync_points(comm, &pts.points);
    deposit_solid_fraction_global(mesh, &global, bufs.global_points(), &mut por, pcfg);
    for c in 0..mesh.n_cells_total() {
        state.u[c] = state.u[c] * por.eps[c];
    }
}


fn digest(parent: &App, cfg_mesh: &UniformMeshConfig) -> (u64, usize) {
    let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
    let subs_b = subs_cell.borrow();
    let subs = subs_b.downcast_ref::<SubApps>().unwrap();
    let part = subs.find("cfd").unwrap();
    let mesh_c = part.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
    let mesh_b = mesh_c.borrow();
    let mesh = mesh_b.downcast_ref::<UniformMesh>().unwrap();
    let reg_c = part.resource_cell(TypeId::of::<FieldRegistry>()).unwrap();
    let reg_b = reg_c.borrow();
    let reg = reg_b.downcast_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let off = GlobalUniformGrid::from_mesh_config(cfg_mesh).local_offset(mesh);
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    // FNV-1a over (global i, j, k, 5 conserved bit patterns), interior cells.
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |w: u64| {
        for byte in w.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    let mut n = 0;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let u = st.u[mesh.idx_raw(i + ng, j + ng, k + ng)];
                eat((off[0] + i) as u64);
                eat((off[1] + j) as u64);
                eat((off[2] + k) as u64);
                for v in [u.rho, u.rho_u, u.rho_v, u.rho_w, u.rho_e] {
                    eat(v.to_bits());
                }
                n += 1;
            }
        }
    }
    (h, n)
}

#[test]
fn quasi_steady_mpi_state_digest() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();
    let (nx, lx, ly, lz, phi, k) = (24usize, 0.048, 0.005, 0.005, 0.15, 5.0e-10);
    let dx = lx / nx as f64;
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let all_pts: Vec<PeriPoint> = (0..nx)
        .map(|i| (i as f64 + 0.5) * dx)
        .filter(|&xc| xc >= 0.25 * lx && xc <= 0.75 * lx)
        .enumerate()
        .map(|(id, xc)| PeriPoint {
            id: id as u64,
            pos: [xc, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * ly * lz,
        })
        .collect();
    let local_pts: Vec<PeriPoint> = all_pts
        .iter()
        .enumerate()
        .filter(|&(i, _)| i % size as usize == rank as usize)
        .map(|(_, &p)| p)
        .collect();
    for (label, aa) in [("no_aa", 0usize), ("aa8", 8)] {
        let cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
                min_mach: 1e-3,
                cfl_pseudo: Some(0.8),
                local_time_stepping: true,
                max_local_dt_ratio: 4.0,
                anderson_depth: aa,
                anderson_interval: 10,
                darcy_peclet_cutoff: true,
                darcy_pressure_smoother_cfl: 50.0,
                ..Default::default()
            }),
            max_substeps: 400,
            min_substeps: 20,
            check_interval: 20,
            consecutive_checks: 2,
            rel_residual_tol: 1e-7,
            abs_residual_tol: 1e-10,
            state_change_tol: 1e-8,
            ..Default::default()
        };
        let mut parent = build_quasi_steady_app(cfg_mesh.clone(), local_pts.clone(), k);
        configure_quasi_steady_grid(&mut parent, &cfg_mesh, &comm);
        for macro_step in 0..2 {
            let rep = {
                let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
                let mut subs_b = subs_cell.borrow_mut();
                let subs = subs_b.downcast_mut::<SubApps>().unwrap();
                advance_subapp_quasi_steady(subs, "cfd", 1.0, &cfg)
            };
            let (h, n) = digest(&parent, &cfg_mesh);
            comm.barrier();
            println!(
                "QS_DIGEST np={size} rank={rank} case={label} step={macro_step} cells={n} \
                 substeps={} converged={} diverged={} digest={h:016x}",
                rep.substeps, rep.converged, rep.diverged
            );
        }
    }
    grass_mpi::finalize_mpi();
}
