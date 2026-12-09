#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI ↔ serial parity for two former gaps in the MPI-routed
//! Darcy–Forchheimer drag:
//!
//! 1. **Interface stencil sharpening.** The serial drag honours
//!    `InterfaceSharpeningConfig::phi_threshold` (stencils that touch a
//!    solid-dominated cell keep only those cells, renormalised by the solid
//!    weight `W_s,p`); the MPI drag used to ignore it. Checked at function
//!    level (`assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt` vs the
//!    serial `assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch`)
//!    for every `DragIntegration` mode and three deposition kernels, on an
//!    oblique solid/gas interface that crosses the X and Y rank cuts, so `W_s,p`
//!    has to be reduced across ranks. A negative control asserts that the
//!    unsharpened MPI result is far from the sharpened serial one, so the
//!    fixture really exercises sharpening.
//! 2. **Moving points without a deposit system.** `DarcyForchheimerPlugin`
//!    with prescribed porosity and a driver that moves `PeriPointSet` every
//!    step (prescribed motion across rank cuts). The serial oracle is the
//!    serial `darcy_forchheimer_source_system`, which reads `PeriPointSet`
//!    directly; the MPI app must re-route the moved points every step. Run
//!    with sharpening off (explicit drag) and on (cell-exact drag). A control
//!    asserts the motion changes the serial answer, so stale points would fail.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release -p peri_cfd --features mpi-routing --test mpi_drag_sharpening_and_resync_parity`
//! `mpirun --oversubscribe -np 2 cargo test --release -p peri_cfd --features mpi-routing --test mpi_drag_sharpening_and_resync_parity`
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_drag_sharpening_and_resync_parity`

use std::any::TypeId;
use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, MeshScheduleSet,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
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

const LX: f64 = 0.08;
const LY: f64 = 0.04;
const LZ: f64 = 0.005;
const NX: usize = 16;
const NY: usize = 8;

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        n => [n, 1, 1],
    }
}

fn rank_pos_row_major(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank / (d[1] * d[2]), (rank / d[2]) % d[1], rank % d[2]]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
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

fn mesh_cfg() -> UniformMeshConfig {
    UniformMeshConfig {
        nx: NX,
        ny: NY,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [LX, LY, LZ],
        ..Default::default()
    }
}

/// Void fraction with an oblique solid (`φ ≈ 0.7 >= 0.5`) / porous-gas
/// (`φ ≈ 0.08`) interface. The interface line sits one cell to the right of
/// the X rank cut at mid-height and tilts across the Y rank cut, so sharpened
/// stencils straddle both cuts with mixed solid/gas cells on each side.
fn eps_fn(x: Vec3) -> f64 {
    let dx = LX / NX as f64;
    let s = x[0] + 0.35 * (x[1] - 0.5 * LY) - (0.5 * LX + 0.9 * dx);
    let wobble = 0.04 * (2.0 * PI * x[1] / LY).sin() * (2.0 * PI * x[0] / LX).cos();
    if s < 0.0 {
        0.30 + wobble
    } else {
        0.92 + 0.5 * wobble
    }
}

/// Intrinsic gas primitive state used for both the function-level fixture and
/// the app initial condition.
fn gas_prim(x: Vec3, eos: &IdealGas) -> PrimVar {
    let sx = (2.0 * PI * x[0] / LX).sin();
    let cy = (2.0 * PI * x[1] / LY).cos();
    let rho = 1.2 + 0.12 * sx * cy;
    let p = 101_325.0 + 1_800.0 * (1.0 - x[0] / LX) + 600.0 * sx * cy;
    PrimVar::new(rho, 9.0 + 2.5 * cy, -1.5 + 1.2 * sx, 0.0, p, p / (rho * eos.r_gas))
}

fn fill_porosity(mesh: &UniformMesh, por: &mut PorosityField) {
    let n = mesh.n_cells_total();
    por.eps.resize(n, 1.0);
    por.phi.resize(n, 0.0);
    for c in 0..n {
        let e = eps_fn(mesh.cell_centroid(c));
        por.eps[c] = e;
        por.phi[c] = 1.0 - e;
    }
}

fn fixture_state(mesh: &UniformMesh, por: &PorosityField, eos: &IdealGas) -> CfdState {
    let n = mesh.n_cells_total();
    CfdState {
        u: (0..n)
            .map(|c| eos.prim_to_cons(&gas_prim(mesh.cell_centroid(c), eos)) * por.eps[c])
            .collect(),
        u0: vec![ConsVar::ZERO; n],
        rhs: (0..n)
            .map(|c| {
                let x = mesh.cell_centroid(c);
                let sx = (2.0 * PI * x[0] / LX).cos();
                let sy = (2.0 * PI * x[1] / LY).sin();
                ConsVar::new(0.15 * sx, 25.0 * sy, -18.0 * sx, 6.0 * sx * sy, 120.0 * sx)
            })
            .collect(),
    }
}

/// Point cloud covering both sides of the interface and both rank cuts.
fn fixture_points() -> Vec<PeriPoint> {
    let dx = LX / NX as f64;
    let dy = LY / NY as f64;
    let v_cell = dx * dy * LZ;
    let mut pts = Vec::new();
    let mut id = 1u64;
    for j in 0..9usize {
        for i in 0..13usize {
            let x = 2.3 * dx + (i as f64 + 0.37) * 0.83 * dx;
            let y = 1.4 * dy + (j as f64 + 0.21) * 0.58 * dy;
            pts.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * LZ],
                vel: [0.6 - 0.05 * i as f64, -0.3 + 0.07 * j as f64, 0.0],
                volume: (0.16 + 0.05 * (id % 3) as f64) * v_cell,
            });
            id += 1;
        }
    }
    pts
}

/// Function-level sharpened MPI drag vs serial oracle.
fn verify_sharpened_drag_function_level(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let cfg = mesh_cfg();
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let serial_mesh = UniformMesh::from_config(&cfg);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg, decomp, rank_pos_row_major(rank, decomp));
    let offset = global.local_offset(&sub_mesh);
    let ldims = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let eos = IdealGas::air();

    let all_pts = fixture_points();
    let local_indices: Vec<usize> = (0..all_pts.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();
    let palette = [
        PermeabilityLaw::KozenyCarman {
            k_ref: 2.5e-8,
            eps_ref: 0.78,
            forchheimer_ref: 110.0,
        },
        PermeabilityLaw::Constant {
            permeability: 1.5e-8,
            forchheimer: 140.0,
        },
        PermeabilityLaw::Ergun { diameter: 1.8e-3 },
    ];
    let all_laws: Vec<PermeabilityLaw> = (0..all_pts.len())
        .map(|i| palette[i % palette.len()].clone())
        .collect();
    let local_laws: Vec<PermeabilityLaw> =
        local_indices.iter().map(|&i| all_laws[i].clone()).collect();
    let serial_perm = PointPermeability::per_point(all_laws);
    let local_perm = PointPermeability::per_point(local_laws);

    let mut serial_por = PorosityField::default();
    fill_porosity(&serial_mesh, &mut serial_por);
    let mut sub_por = PorosityField::default();
    fill_porosity(&sub_mesh, &mut sub_por);

    let phi_th = InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT.phi_threshold;
    let dt = 3e-5;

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
        let mut bufs = MpiCouplingBuffers::default();
        bufs.set_global_grid(global.clone());
        bufs.configure_subdomain(&sub_mesh, &global, pcfg);
        bufs.sync_points(comm, &local_pts);
        bufs.sync_permeability(comm, &local_perm);

        for integration in [
            DragIntegration::Explicit,
            DragIntegration::PointImplicit,
            DragIntegration::CellExactPointImplicit,
        ] {
            let label = format!("{kernel:?}/{integration:?}");
            let dcfg = DragConfig {
                viscosity: 1.85e-5,
                include_pressure_grad: true,
                include_drag_work: true,
                stage_weights: StageWeightScheme::TvdRk3,
                phi_min: 1e-12,
                integration,
            };

            let mut serial_state = fixture_state(&serial_mesh, &serial_por, &eos);
            let mut serial_forces = Vec::new();
            let mut serial_scratch = DragScratchBuffers::default();
            let serial_totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
                &serial_mesh,
                &global,
                &mut serial_state,
                &serial_por,
                &eos,
                &all_pts,
                &serial_perm,
                pcfg,
                dcfg,
                dt,
                phi_th,
                &mut serial_scratch,
                &mut serial_forces,
            );

            let mut sub_state = fixture_state(&sub_mesh, &sub_por, &eos);
            let mut mpi_forces = Vec::new();
            let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt(
                &sub_mesh,
                &global,
                &mut sub_state,
                &sub_por,
                &eos,
                &local_perm,
                pcfg,
                dcfg,
                dt,
                phi_th,
                comm,
                &mut bufs,
                &mut mpi_forces,
            );

            // Equal-and-opposite pair across all ranks.
            let pair_err = norm3([
                mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
                mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
                mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
            ]) / norm3(mpi_totals.pd_drag_force).max(1e-30);
            assert!(pair_err < 1e-13, "rank {rank}/{size} ({label}): pair_err={pair_err:.3e}");

            let tot_err = norm3([
                mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
                mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
                mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
            ]) / norm3(serial_totals.pd_drag_force).max(1e-30);
            assert!(
                tot_err < 1e-12,
                "rank {rank}/{size} ({label}): total drag mismatch {tot_err:.3e}"
            );

            assert_eq!(mpi_forces.len(), local_indices.len());
            let mut max_fd = 0.0f64;
            for (k, &gi) in local_indices.iter().enumerate() {
                let fm = mpi_forces[k];
                let fs = serial_forces[gi];
                let fd_err = norm3([
                    fm.drag[0] - fs.drag[0],
                    fm.drag[1] - fs.drag[1],
                    fm.drag[2] - fs.drag[2],
                ]) / norm3(fs.drag).max(1e-12);
                let fp_err = norm3([
                    fm.pressure_grad[0] - fs.pressure_grad[0],
                    fm.pressure_grad[1] - fs.pressure_grad[1],
                    fm.pressure_grad[2] - fs.pressure_grad[2],
                ]) / norm3(fs.pressure_grad).max(1e-12);
                max_fd = max_fd.max(fd_err.max(fp_err));
            }
            let g_fd = -comm.all_reduce_min_f64(-max_fd);
            assert!(
                g_fd < 1e-12,
                "rank {rank}/{size} ({label}): per-point force mismatch {g_fd:.3e}"
            );

            let mut max_rhs_err = 0.0_f64;
            for k in 0..ldims[2] {
                for j in 0..ldims[1] {
                    for i in 0..ldims[0] {
                        let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                        let c_ser = serial_mesh.idx_raw(
                            offset[0] + i + ng,
                            offset[1] + j + ng,
                            offset[2] + k + ng,
                        );
                        max_rhs_err = max_rhs_err
                            .max(max_cons_rel_diff(sub_state.rhs[c_sub], serial_state.rhs[c_ser]));
                    }
                }
            }
            let g_rhs = -comm.all_reduce_min_f64(-max_rhs_err);
            assert!(
                g_rhs < 1e-12,
                "rank {rank}/{size} ({label}): max_rhs_err={g_rhs:.3e}"
            );

            // Negative control (skipped for NearestCell, whose one-cell stencil
            // is unchanged by sharpening): the unsharpened MPI drag, i.e. the
            // behaviour before this fix, must be far from the sharpened serial
            // oracle on this fixture.
            if kernel != DepositionKernel::NearestCell {
                let mut un_state = fixture_state(&sub_mesh, &sub_por, &eos);
                let mut un_forces = Vec::new();
                let _ = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                    &sub_mesh,
                    &global,
                    &mut un_state,
                    &sub_por,
                    &eos,
                    &local_perm,
                    pcfg,
                    dcfg,
                    dt,
                    comm,
                    &mut bufs,
                    &mut un_forces,
                );
                let mut max_un = 0.0f64;
                for (k, &gi) in local_indices.iter().enumerate() {
                    let fm = un_forces[k];
                    let fs = serial_forces[gi];
                    let e = norm3([
                        fm.drag[0] - fs.drag[0],
                        fm.drag[1] - fs.drag[1],
                        fm.drag[2] - fs.drag[2],
                    ]) / norm3(fs.drag).max(1e-12);
                    max_un = max_un.max(e);
                }
                let g_un = -comm.all_reduce_min_f64(-max_un);
                assert!(
                    g_un > 1e-3,
                    "rank {rank}/{size} ({label}): fixture does not exercise sharpening \
                     (unsharpened vs sharpened max rel diff {g_un:.3e})"
                );
            }

            // Re-use: a second sharpened call is identical and keeps capacity.
            let cap = mpi_forces.capacity();
            let mut sub_state2 = fixture_state(&sub_mesh, &sub_por, &eos);
            let mpi_totals2 = assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt(
                &sub_mesh,
                &global,
                &mut sub_state2,
                &sub_por,
                &eos,
                &local_perm,
                pcfg,
                dcfg,
                dt,
                phi_th,
                comm,
                &mut bufs,
                &mut mpi_forces,
            );
            assert_eq!(mpi_forces.capacity(), cap);
            assert_eq!(mpi_totals2.pd_drag_force, mpi_totals.pd_drag_force);
        }
    }
}

/// Prescribed motion of every fixture point at step `n` (crosses rank cuts).
fn moved_points(base: &[PeriPoint], n: usize) -> Vec<PeriPoint> {
    let dx = LX / NX as f64;
    let dy = LY / NY as f64;
    let w = 0.7;
    base.iter()
        .map(|p| {
            let ph = 0.13 * p.id as f64;
            let t = n as f64;
            PeriPoint {
                pos: [
                    p.pos[0] + 1.6 * dx * (w * t + ph).sin(),
                    p.pos[1] + 0.9 * dy * (0.5 * w * t + ph).sin(),
                    p.pos[2],
                ],
                vel: [
                    p.vel[0] + 4.0 * (w * t + ph).cos(),
                    p.vel[1] - 2.0 * (0.5 * w * t + ph).cos(),
                    0.0,
                ],
                ..*p
            }
        })
        .collect()
}

fn set_points(app: &App, pts: Vec<PeriPoint>) {
    let cell = app.resource_cell(TypeId::of::<PeriPointSet>()).unwrap();
    let mut b = cell.borrow_mut();
    b.downcast_mut::<PeriPointSet>().unwrap().points = pts;
}

/// `use_mpi`: `CommPlugin` + `DarcyForchheimerPlugin` (MPI-routed drag, no
/// deposit system). Otherwise: single-process comm and the serial
/// `darcy_forchheimer_source_system`, registered by hand, as the oracle.
fn build_drag_app(
    use_mpi: bool,
    pts: Vec<PeriPoint>,
    dcfg: DragConfig,
    law: PermeabilityLaw,
    sharpening: Option<InterfaceSharpeningConfig>,
) -> App {
    let eos = IdealGas::air();
    let init_fn = move |x: Vec3| -> ConsVar { eos.prim_to_cons(&gas_prim(x, &eos)) * eps_fn(x) };
    let mut bcs = BoundaryRegistry::default();
    for side in [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        bcs.set(side, SlipWall);
    }
    let mut app = App::new();
    if use_mpi {
        app.add_plugins(CommPlugin);
    } else {
        app.add_plugins(SerialCommPlugin);
    }
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg()))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    if use_mpi {
        app.add_plugins(DarcyForchheimerPlugin::uniform(dcfg, law));
    } else {
        app.add_resource(dcfg);
        app.add_resource(PointPermeability::uniform(law));
        app.add_resource(InterphaseForceField::default());
        app.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    }
    if let Some(s) = sharpening {
        app.add_resource(s);
    }
    app.add_resource(VolumeAveragedConfig::default());
    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.prepare();
    app
}

fn max_state_diff(comm: &CommHandle, mpi_app: &App, ser_app: &App) -> f64 {
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg());
    let mm = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let ms = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let rm = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let rs = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let sm = rm.expect::<CfdState>("CfdState");
    let ss = rs.expect::<CfdState>("CfdState");
    let off = global.local_offset(&mm);
    let d = mm.dims();
    let (ngm, ngs) = (mm.n_ghost(), ms.n_ghost());
    let mut m = 0.0f64;
    for k in 0..d[2] {
        for j in 0..d[1] {
            for i in 0..d[0] {
                let cm = mm.idx_raw(i + ngm, j + ngm, k + ngm);
                let cs = ms.idx_raw(off[0] + i + ngs, off[1] + j + ngs, off[2] + k + ngs);
                m = m.max(max_cons_rel_diff(sm.u[cm], ss.u[cs]));
            }
        }
    }
    comm.all_reduce_max(m)
}

/// System-level: moving prescribed points with no deposit system, with and
/// without sharpening, MPI vs serial oracle.
fn verify_moving_points_system_parity(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let base = fixture_points();
    let local_indices: Vec<usize> = (0..base.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let law = PermeabilityLaw::KozenyCarman {
        k_ref: 1.0e-7,
        eps_ref: 0.75,
        forchheimer_ref: 90.0,
    };
    let n_steps = 8usize;

    for (label, integration, sharpening) in [
        ("moving_explicit_unsharpened", DragIntegration::Explicit, None),
        (
            "moving_explicit_sharpened",
            DragIntegration::Explicit,
            Some(InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT),
        ),
        (
            "moving_cell_exact_sharpened",
            DragIntegration::CellExactPointImplicit,
            Some(InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT),
        ),
    ] {
        let dcfg = DragConfig {
            viscosity: 1.85e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration,
        };
        let pick = |all: &[PeriPoint]| -> Vec<PeriPoint> {
            local_indices.iter().map(|&i| all[i]).collect()
        };
        let p0 = moved_points(&base, 0);
        let mut mpi_app = build_drag_app(true, pick(&p0), dcfg, law.clone(), sharpening);
        let mut ser_app = build_drag_app(false, p0.clone(), dcfg, law.clone(), sharpening);
        // Control: same serial run with the points frozen at step 0.
        let mut frozen_app = build_drag_app(false, p0, dcfg, law.clone(), sharpening);

        for n in 0..n_steps {
            let pn = moved_points(&base, n);
            set_points(&mpi_app, pick(&pn));
            set_points(&ser_app, pn);
            mpi_app.run();
            ser_app.run();
            frozen_app.run();

            // The routed buffers must hold this step's points on every rank.
            let bufs = mpi_app.get_resource_ref::<MpiCouplingBuffers>().unwrap();
            let pts = mpi_app.get_resource_ref::<PeriPointSet>().unwrap();
            let fresh = if bufs.local_points() == pts.points.as_slice() { 0.0 } else { 1.0 };
            assert_eq!(
                comm.all_reduce_sum(fresh),
                0.0,
                "rank {rank}/{size} ({label}) step {n}: MPI drag buffers hold stale points"
            );
        }

        let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
        let ser_dt = ser_app.get_resource_ref::<SolverState>().unwrap().dt;
        let dt_rel = comm.all_reduce_max((mpi_dt - ser_dt).abs() / ser_dt.abs().max(1e-30));
        assert!(dt_rel <= 1e-12, "rank {rank}/{size} ({label}): dt_rel={dt_rel:.3e}");

        let du = max_state_diff(comm, &mpi_app, &ser_app);
        assert!(
            du <= 1e-11,
            "rank {rank}/{size} ({label}): MPI vs serial state max_rel={du:.3e}"
        );
        let d_frozen = max_state_diff(comm, &frozen_app, &ser_app);
        assert!(
            d_frozen > 1e-8,
            "rank {rank}/{size} ({label}): point motion does not change the serial answer \
             ({d_frozen:.3e}); the test would not detect stale points"
        );

        let fm = mpi_app.get_resource_ref::<InterphaseForceField>().unwrap();
        let fs = ser_app.get_resource_ref::<InterphaseForceField>().unwrap();
        let tf = norm3([
            fm.total_pd_drag_force[0] - fs.total_pd_drag_force[0],
            fm.total_pd_drag_force[1] - fs.total_pd_drag_force[1],
            fm.total_pd_drag_force[2] - fs.total_pd_drag_force[2],
        ]) / norm3(fs.total_pd_drag_force).max(1e-30);
        let tf = comm.all_reduce_max(tf);
        assert!(tf <= 1e-11, "rank {rank}/{size} ({label}): total drag mismatch {tf:.3e}");

        assert_eq!(fm.forces.len(), local_indices.len());
        let mut max_pf = 0.0f64;
        for (k, &gi) in local_indices.iter().enumerate() {
            let a = fm.forces[k];
            let b = fs.forces[gi];
            let e = norm3([
                a.drag[0] - b.drag[0],
                a.drag[1] - b.drag[1],
                a.drag[2] - b.drag[2],
            ]) / norm3(b.drag).max(1e-12);
            max_pf = max_pf.max(e);
        }
        let max_pf = comm.all_reduce_max(max_pf);
        assert!(
            max_pf <= 1e-10,
            "rank {rank}/{size} ({label}): per-point drag mismatch {max_pf:.3e}"
        );
    }
}

#[test]
fn mpi_drag_sharpening_and_resync_parity_suite() {
    let comm = CommHandle::new();
    verify_sharpened_drag_function_level(comm.backend());
    verify_moving_points_system_parity(&comm);
    comm.barrier();
    comm.finalize();
}
