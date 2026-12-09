#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI ↔ serial parity for interface stencil sharpening in
//! the MPI-routed LTNE gas ↔ solid heat exchange.
//!
//! The serial all-stages heat exchange
//! (`compute_heat_exchange_all_stages_system` →
//! `compute_interphase_heat_exchange_global_with_config`) honours
//! `InterfaceSharpeningConfig`: with `phi_threshold > 0` a stencil that touches
//! a solid-dominated cell keeps only those cells, renormalised by the solid
//! weight `W_s,p`; with `surface_only_heat_exchange` a point exchanges heat
//! only if its host cell is an interface solid cell, through interface solid
//! cells renormalised by `W_i,p`, and deep-interior points exchange nothing.
//! The MPI twin (`compute_heat_exchange_all_stages_mpi_system`) used to ignore
//! the resource.
//!
//! 1. **Function level.** `compute_interphase_heat_exchange_mpi_with_config`
//!    vs the serial `compute_interphase_heat_exchange_global_with_config`, for
//!    `DISABLED`, `IMPERMEABLE_DEFAULT` and `CONJUGATE_IMPERMEABLE` and three
//!    deposition kernels, on an oblique solid/gas interface that crosses the X
//!    and Y rank cuts, so `W_s,p`, `W_i,p` and the interface mask all have to
//!    be assembled across ranks. Per-point `Q̇`, `h`, `T_gas`, per-cell `S_E`
//!    and `h_v`, and the totals are compared. Negative controls assert that the
//!    unsharpened MPI result is far from the sharpened serial one, and that the
//!    surface-only fixture really has both interface and deep-interior points.
//! 2. **System level.** Serial `compute_heat_exchange_all_stages_system` vs
//!    `compute_heat_exchange_all_stages_mpi_system`, with the
//!    `InterfaceSharpeningConfig` resource registered, RK3 for several steps.
//!    A control asserts that sharpening changes the serial answer.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release -p peri_cfd --features mpi-routing --test mpi_heat_sharpening_parity`
//! `mpirun --oversubscribe -np 2 cargo test --release -p peri_cfd --features mpi-routing --test mpi_heat_sharpening_parity`
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_heat_sharpening_parity`

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, MeshScheduleSet,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
use grass_scheduler::prelude::*;
use peri_cfd::heat::compute_interphase_heat_exchange_global_with_config;
use peri_cfd::prelude::*;
use peri_cfd::seam::sync_unsynced_points_mpi_system;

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

/// Void fraction with an oblique solid (`φ ≈ 0.7 >= 0.5`, left) / porous-gas
/// (`φ ≈ 0.08`, right) interface. The interface sits about one cell right of
/// the X rank cut at mid-height and tilts by about ±1.4 cells across the Y
/// rank cut, so on some rows an interface solid cell and its gas face
/// neighbour lie on different ranks. The solid block is ~8 cells wide, so the
/// fixture points include deep-interior solid points.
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

/// Intrinsic gas primitive state (non-uniform `T`, `ρ`, velocity).
fn gas_prim(x: Vec3, eos: &IdealGas) -> PrimVar {
    let sx = (2.0 * PI * x[0] / LX).sin();
    let cy = (2.0 * PI * x[1] / LY).cos();
    let p = 101_325.0 + 1_800.0 * (1.0 - x[0] / LX) + 600.0 * sx * cy;
    let t = 420.0 + 90.0 * sx * cy + 60.0 * x[0] / LX;
    let rho = p / (eos.r_gas * t);
    PrimVar::new(rho, 9.0 + 2.5 * cy, -1.5 + 1.2 * sx, 0.0, p, t)
}

/// Prescribed porosity on every cell, ghosts included (function-level
/// fixture: ghost `eps` stands in for a halo-current field).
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
        rhs: vec![ConsVar::ZERO; n],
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

/// Solid temperature of fixture point `p` (cooler than the gas, varies per point).
fn solid_temp(p: &PeriPoint) -> f64 {
    300.0 + 50.0 * p.pos[0] / LX + 7.0 * (p.id % 5) as f64
}

fn correlation() -> HeatTransferCorrelation {
    HeatTransferCorrelation::WakaoKaguei {
        d_p: 1.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    }
}

const CONFIGS: [(&str, InterfaceSharpeningConfig); 3] = [
    ("disabled", InterfaceSharpeningConfig::DISABLED),
    (
        "impermeable",
        InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
    ),
    (
        "conjugate",
        InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE,
    ),
];

fn rel(a: f64, b: f64, scale: f64) -> f64 {
    (a - b).abs() / b.abs().max(scale).max(1e-300)
}

/// Function-level sharpened MPI heat exchange vs serial oracle.
fn verify_function_level(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let cfg = mesh_cfg();
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let serial_mesh = UniformMesh::from_config(&cfg);
    let sub_mesh =
        UniformMesh::from_config_decomposed(&cfg, decomp, rank_pos_row_major(rank, decomp));
    let offset = global.local_offset(&sub_mesh);
    let ldims = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let eos = IdealGas::air();
    let corr = correlation();

    let all_pts = fixture_points();
    let all_temps: Vec<f64> = all_pts.iter().map(solid_temp).collect();
    let all_idx: Vec<usize> = (0..all_pts.len()).collect();
    let local_indices: Vec<usize> = (0..all_pts.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();
    let local_th = PeriPointThermal {
        point_indices: (0..local_pts.len()).collect(),
        temps: local_indices.iter().map(|&i| all_temps[i]).collect(),
    };

    let mut serial_por = PorosityField::default();
    fill_porosity(&serial_mesh, &mut serial_por);
    let mut sub_por = PorosityField::default();
    fill_porosity(&sub_mesh, &mut sub_por);
    let serial_state = fixture_state(&serial_mesh, &serial_por, &eos);
    let sub_state = fixture_state(&sub_mesh, &sub_por, &eos);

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
        bufs.sync_thermal(comm, &local_th);

        let mut serial_unsharpened_q = Vec::new();
        for (name, sharp) in CONFIGS {
            let label = format!("{kernel:?}/{name}");

            let mut s_heat = InterphaseHeatTransfer::default();
            let mut s_src = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_global_with_config(
                &serial_mesh,
                &global,
                &serial_state,
                &serial_por,
                &eos,
                &all_pts,
                &all_temps,
                &all_idx,
                pcfg,
                &corr,
                sharp,
                &mut s_heat,
                &mut s_src,
            );

            let mut m_heat = InterphaseHeatTransfer::default();
            let mut m_src = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_mpi_with_config(
                &sub_mesh,
                &global,
                &sub_state,
                &sub_por,
                &eos,
                pcfg,
                &corr,
                sharp,
                comm,
                &mut bufs,
                &mut m_heat,
                &mut m_src,
            );

            // Conservation across ranks: Σ_c V_c S_E = -Σ_p Q̇ to round-off.
            let pair = (m_src.total_s_e_watts + m_heat.total_q_watts).abs()
                / m_heat.total_q_watts.abs().max(1e-30);
            assert!(
                pair < 1e-12,
                "rank {rank}/{size} ({label}): pair_err={pair:.3e}"
            );
            let tq = rel(m_heat.total_q_watts, s_heat.total_q_watts, 0.0);
            assert!(
                tq < 1e-12,
                "rank {rank}/{size} ({label}): total Q mismatch {tq:.3e}"
            );

            // Per point.
            let q_scale = s_heat.q_watts.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let h_scale = s_heat.h_solid.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert_eq!(m_heat.q_watts.len(), local_indices.len());
            let mut max_pt = 0.0f64;
            for (k, &gi) in local_indices.iter().enumerate() {
                max_pt = max_pt
                    .max(rel(m_heat.q_watts[k], s_heat.q_watts[gi], 1e-12 * q_scale))
                    .max(rel(
                        m_heat.q_dot_solid[k],
                        s_heat.q_dot_solid[gi],
                        1e-12 * q_scale / all_pts[gi].volume,
                    ))
                    .max(rel(m_heat.h_solid[k], s_heat.h_solid[gi], 1e-12 * h_scale))
                    .max(rel(m_heat.t_gas[k], s_heat.t_gas[gi], 1.0));
                // Deep-interior points must be exactly zero on both sides.
                if s_heat.h_solid[gi] == 0.0 {
                    assert_eq!(
                        m_heat.h_solid[k], 0.0,
                        "rank {rank}/{size} ({label}): point {gi} must be deep-interior"
                    );
                }
            }
            let g_pt = -comm.all_reduce_min_f64(-max_pt);
            assert!(
                g_pt < 1e-12,
                "rank {rank}/{size} ({label}): per-point heat mismatch {g_pt:.3e}"
            );

            // Per cell.
            let se_scale = s_src.s_e.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let hv_scale = s_src.h_v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let mut max_cell = 0.0f64;
            for k in 0..ldims[2] {
                for j in 0..ldims[1] {
                    for i in 0..ldims[0] {
                        let cm = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                        let cs = serial_mesh.idx_raw(
                            offset[0] + i + ng,
                            offset[1] + j + ng,
                            offset[2] + k + ng,
                        );
                        max_cell = max_cell
                            .max((m_src.s_e[cm] - s_src.s_e[cs]).abs() / se_scale)
                            .max((m_src.h_v[cm] - s_src.h_v[cs]).abs() / hv_scale);
                    }
                }
            }
            let g_cell = -comm.all_reduce_min_f64(-max_cell);
            assert!(
                g_cell < 1e-12,
                "rank {rank}/{size} ({label}): per-cell S_E/h_v mismatch {g_cell:.3e}"
            );

            // Fixture controls.
            if name == "disabled" {
                serial_unsharpened_q = s_heat.q_watts.clone();
            } else {
                // The unsharpened answer (MPI behaviour before the fix) must be
                // far from the sharpened serial oracle. NearestCell's one-cell
                // stencil is unchanged by plain sharpening, so only the
                // surface-only case is checked for it.
                if kernel != DepositionKernel::NearestCell || name == "conjugate" {
                    let d = serial_unsharpened_q
                        .iter()
                        .zip(&s_heat.q_watts)
                        .map(|(a, b)| (a - b).abs() / q_scale.max(1e-300))
                        .fold(0.0f64, f64::max);
                    assert!(
                        d > 1e-3,
                        "rank {rank}/{size} ({label}): fixture does not exercise sharpening \
                         (unsharpened vs sharpened max rel diff {d:.3e})"
                    );
                }
            }
            if name == "conjugate" {
                let n_deep = s_heat.h_solid.iter().filter(|h| **h == 0.0).count();
                let n_iface = s_heat
                    .h_solid
                    .iter()
                    .zip(&all_pts)
                    .filter(|(h, p)| {
                        **h > 0.0 && {
                            let ci = (p.pos[0] / (LX / NX as f64)).floor() as usize;
                            let cj = (p.pos[1] / (LY / NY as f64)).floor() as usize;
                            let sng = serial_mesh.n_ghost();
                            let c = serial_mesh.idx_raw(ci + sng, cj + sng, sng);
                            1.0 - serial_por.eps[c] >= 0.5
                        }
                    })
                    .count();
                assert!(
                    n_deep >= 5 && n_iface >= 3,
                    "rank {rank}/{size} ({label}): fixture lacks deep-interior ({n_deep}) or \
                     interface ({n_iface}) solid points"
                );
                if rank == 0 {
                    println!(
                        "HEAT_SHARPEN np={size} {label}: deep-interior points={n_deep}, \
                         interface solid points exchanging={n_iface}, \
                         per-point max rel={g_pt:.3e}, per-cell max rel={g_cell:.3e}"
                    );
                }
            } else if rank == 0 {
                println!(
                    "HEAT_SHARPEN np={size} {label}: per-point max rel={g_pt:.3e}, \
                     per-cell max rel={g_cell:.3e}"
                );
            }

            // Re-use: a second call is bit-identical and keeps output capacity.
            let cap = (m_heat.q_watts.capacity(), m_src.s_e.capacity());
            let q_first = m_heat.q_watts.clone();
            let se_first = m_src.s_e.clone();
            compute_interphase_heat_exchange_mpi_with_config(
                &sub_mesh,
                &global,
                &sub_state,
                &sub_por,
                &eos,
                pcfg,
                &corr,
                sharp,
                comm,
                &mut bufs,
                &mut m_heat,
                &mut m_src,
            );
            assert_eq!((m_heat.q_watts.capacity(), m_src.s_e.capacity()), cap);
            assert_eq!(m_heat.q_watts, q_first, "({label}) repeat call differs");
            assert_eq!(m_src.s_e, se_first, "({label}) repeat call differs");
        }
    }
}

/// `use_mpi`: `CommPlugin` + all-stages MPI heat exchange. Otherwise
/// single-process comm and the serial all-stages system as the oracle.
fn build_heat_app(
    use_mpi: bool,
    pts: Vec<PeriPoint>,
    temps: Vec<f64>,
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
    if let Some(s) = sharpening {
        app.add_resource(s);
    }
    let n = pts.len();
    app.add_resource(VolumeAveragedConfig::default());
    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: correlation(),
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: (0..n).collect(),
        temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    if use_mpi {
        app.add_resource(MpiCouplingBuffers::default());
        // Route the (static) points once; PreHalo precedes the PreFlux sync.
        app.add_update_system(sync_unsynced_points_mpi_system, MeshScheduleSet::PreHalo);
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

/// System-level: all-stages heat exchange with the sharpening resource, MPI
/// vs serial oracle.
fn verify_system_level(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let all_pts = fixture_points();
    let all_temps: Vec<f64> = all_pts.iter().map(solid_temp).collect();
    let local_indices: Vec<usize> = (0..all_pts.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();
    let local_temps: Vec<f64> = local_indices.iter().map(|&i| all_temps[i]).collect();
    let n_steps = 6usize;

    for (name, sharp) in CONFIGS {
        let mut mpi_app = build_heat_app(true, local_pts.clone(), local_temps.clone(), Some(sharp));
        let mut ser_app = build_heat_app(false, all_pts.clone(), all_temps.clone(), Some(sharp));
        // Control: serial run with no sharpening resource.
        let mut plain_app = build_heat_app(false, all_pts.clone(), all_temps.clone(), None);
        for _ in 0..n_steps {
            mpi_app.run();
            ser_app.run();
            plain_app.run();
        }

        let du = max_state_diff(comm, &mpi_app, &ser_app);
        assert!(
            du <= 1e-11,
            "rank {rank}/{size} (system/{name}): MPI vs serial state max_rel={du:.3e}"
        );
        let d_plain = max_state_diff(comm, &plain_app, &ser_app);
        if name == "disabled" {
            assert!(
                d_plain == 0.0,
                "(system/disabled) control differs: {d_plain:.3e}"
            );
        } else {
            assert!(
                d_plain > 1e-8,
                "rank {rank}/{size} (system/{name}): sharpening does not change the serial \
                 answer ({d_plain:.3e}); the test would not detect an MPI path ignoring it"
            );
        }

        let hm = mpi_app
            .get_resource_ref::<InterphaseHeatTransfer>()
            .unwrap();
        let hs = ser_app
            .get_resource_ref::<InterphaseHeatTransfer>()
            .unwrap();
        let tq = comm.all_reduce_max(rel(hm.total_q_watts, hs.total_q_watts, 0.0));
        assert!(
            tq <= 1e-11,
            "rank {rank}/{size} (system/{name}): total Q mismatch {tq:.3e}"
        );
        let q_scale = hs.q_watts.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert_eq!(hm.q_watts.len(), local_indices.len());
        let mut max_pq = 0.0f64;
        for (k, &gi) in local_indices.iter().enumerate() {
            max_pq = max_pq.max(rel(hm.q_watts[k], hs.q_watts[gi], 1e-12 * q_scale));
        }
        let max_pq = comm.all_reduce_max(max_pq);
        assert!(
            max_pq <= 1e-10,
            "rank {rank}/{size} (system/{name}): per-point Q mismatch {max_pq:.3e}"
        );
        if rank == 0 {
            println!(
                "HEAT_SHARPEN_SYSTEM np={size} {name}: state max_rel={du:.3e}, \
                 total Q rel={tq:.3e}, per-point Q rel={max_pq:.3e}, \
                 sharpened-vs-plain serial={d_plain:.3e}"
            );
        }
    }
}

#[test]
fn mpi_heat_sharpening_parity_suite() {
    let comm = CommHandle::new();
    verify_function_level(comm.backend());
    verify_system_level(&comm);
    comm.barrier();
    comm.finalize();
}
