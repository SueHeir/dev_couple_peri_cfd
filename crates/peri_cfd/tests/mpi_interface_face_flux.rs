#![cfg(feature = "mpi-routing")]

//! Gate 2 for [`peri_cfd::interface_flux`]: the per-point interface face heat
//! flux is decomposition-invariant at 1, 2 and 4 MPI ranks.
//!
//! A 2-D `16×12` mesh carries a disk of PD points whose curved `φ = 0.5`
//! isosurface crosses the X rank cut (2 ranks) and both X and Y cuts (4 ranks).
//! Points are owned round-robin, deliberately mismatched with the CFD
//! subdomains. Porosity (deposited once on the serial mesh) and a smooth
//! analytic gas state are imposed identically on the serial oracle and on each
//! sub-mesh (ghosts included, from partition-invariant centroids), so any
//! difference comes from the export itself: rank-cut halo exchange of
//! gradients / interface geometry, per-rank `D_c` deposition sums, and the
//! routed reverse reduction.
//!
//! Exercised for all three deposition kernels and two operator configurations:
//! `InterfaceAwareSubcell` + impermeable sealing (convective column exactly 0),
//! and `FaceEps` (no closure) without sealing (non-zero convective column).
//!
//! Pass band: per point and component,
//! `|Q_mpi - Q_serial| <= 1e-13 · max_p |Q_serial|`; totals to the same band;
//! interface face counts equal; at 1 rank, bit-identical.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_interface_face_flux`

use std::f64::consts::PI;

use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use peri_cfd::prelude::*;

const TOL: f64 = 1e-13;

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        n => panic!("mpi_interface_face_flux supports 1, 2 or 4 ranks; got {n}"),
    }
}

fn rank_pos_row_major(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank / (d[1] * d[2]), (rank / d[2]) % d[1], rank % d[2]]
}

/// Copy serial porosity (owned + ghost, ghosts clamped to the nearest interior
/// global cell) onto `dst_mesh`.
fn impose_porosity(
    serial_mesh: &UniformMesh,
    serial_por: &PorosityField,
    dst_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
) -> PorosityField {
    let ng_s = serial_mesh.n_ghost();
    let ng_l = dst_mesh.n_ghost();
    let offset = global.local_offset(dst_mesh);
    let ldims = dst_mesh.dims();
    let gdims = global.dims;
    let mut por = PorosityField::default();
    por.reset_pure_gas(dst_mesh.n_cells_total());
    for kr in 0..(ldims[2] + 2 * ng_l) {
        let gk = (offset[2] as isize + kr as isize - ng_l as isize).clamp(0, gdims[2] as isize - 1)
            as usize;
        for jr in 0..(ldims[1] + 2 * ng_l) {
            let gj = (offset[1] as isize + jr as isize - ng_l as isize)
                .clamp(0, gdims[1] as isize - 1) as usize;
            for ir in 0..(ldims[0] + 2 * ng_l) {
                let gi = (offset[0] as isize + ir as isize - ng_l as isize)
                    .clamp(0, gdims[0] as isize - 1) as usize;
                let cs = serial_mesh.idx_raw(gi + ng_s, gj + ng_s, gk + ng_s);
                let cl = dst_mesh.idx_raw(ir, jr, kr);
                por.eps[cl] = serial_por.eps[cs];
                por.phi[cl] = serial_por.phi[cs];
            }
        }
    }
    por
}

/// Smooth analytic gas state (non-uniform T, u, v, p) on every cell.
fn impose_state(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    por: &PorosityField,
    gas: &IdealGas,
) -> CfdState {
    let n = mesh.n_cells_total();
    let lx = global.bounds_hi[0] - global.bounds_lo[0];
    let ly = global.bounds_hi[1] - global.bounds_lo[1];
    CfdState {
        u: (0..n)
            .map(|c| {
                let x = mesh.cell_centroid(c);
                let fx = (x[0] - global.bounds_lo[0]) / lx;
                let fy = (x[1] - global.bounds_lo[1]) / ly;
                let t = 300.0 + 400.0 * fx + 60.0 * (2.0 * PI * fy).sin();
                let p = 101_325.0 + 800.0 * (2.0 * PI * fx).cos();
                let rho = p / (gas.r_gas * t);
                let u = 30.0 + 20.0 * (2.0 * PI * fy).cos();
                let v = -12.0 + 9.0 * (2.0 * PI * fx).sin();
                gas.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t)) * por.eps[c]
            })
            .collect(),
        rhs: vec![ConsVar::ZERO; n],
        u0: vec![ConsVar::ZERO; n],
    }
}

#[derive(Clone, Copy, Debug)]
enum OpMode {
    SubcellSealed,
    FaceEpsPermeable,
}

fn run_case(comm: &MpiCommBackend, kernel: DepositionKernel, mode: OpMode) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let pos = rank_pos_row_major(rank, decomp);

    let (lx, ly, lz) = (0.016, 0.012, 0.001);
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let serial_mesh = UniformMesh::from_config(&mesh_cfg);
    let sub_mesh = UniformMesh::from_config_decomposed(&mesh_cfg, decomp, pos);

    // Disk of points (2×2 per cell) centred off the rank cuts so the curved
    // interface crosses them obliquely.
    let dx = lx / 16.0;
    let (xc, yc, r) = (0.0083, 0.0057, 0.0041);
    let phi_pts = match mode {
        OpMode::SubcellSealed => 0.97,
        OpMode::FaceEpsPermeable => 0.7,
    };
    let mut all_pts = Vec::new();
    let mut id = 0u64;
    for j in 0..24 {
        for i in 0..32 {
            let x = (i as f64 + 0.5) * dx / 2.0;
            let y = (j as f64 + 0.5) * dx / 2.0;
            if (x - xc).powi(2) + (y - yc).powi(2) <= r * r {
                all_pts.push(PeriPoint {
                    id,
                    pos: [x, y, 0.5 * lz],
                    vel: [0.0; 3],
                    volume: phi_pts * dx * dx * lz / 4.0,
                });
            }
            id += 1;
        }
    }
    let local_pts: Vec<PeriPoint> = all_pts
        .iter()
        .enumerate()
        .filter(|(i, _)| (*i as i32) % size == rank)
        .map(|(_, p)| *p)
        .collect();

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap::NONE,
        eps_min: 5e-3,
    };
    let mut serial_dep = PorosityField::default();
    deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_dep, por_cfg);
    // Same global descriptor for the oracle and the sub-meshes, so stencil
    // weights are bit-identical and only the decomposition differs.
    let global_serial = global.clone();
    let serial_por = impose_porosity(&serial_mesh, &serial_dep, &serial_mesh, &global_serial);
    let sub_por = impose_porosity(&serial_mesh, &serial_dep, &sub_mesh, &global);

    let gas = IdealGas::air();
    let serial_state = impose_state(&serial_mesh, &global, &serial_por, &gas);
    let sub_state = impose_state(&sub_mesh, &global, &sub_por, &gas);
    let visc = Viscosity::Constant(2.0e-3);
    let hllc = Hllc;
    let (closure, imp, scaling) = match mode {
        OpMode::SubcellSealed => (
            Some(InterfaceDiffusiveClosure::SUBCELL_DEFAULT),
            Some(0.5),
            ViscousPorosityScaling::default(),
        ),
        OpMode::FaceEpsPermeable => (None, None, ViscousPorosityScaling::FaceEps),
    };
    macro_rules! make {
        ($mesh:expr, $g:expr, $st:expr, $por:expr) => {
            InterfaceFluxInputs {
                mesh: $mesh,
                global: $g,
                state: $st,
                por: $por,
                eos: &gas as &dyn Eos,
                visc: &visc,
                pr: Prandtl::AIR,
                scaling,
                closure,
                impermeable_phi_threshold: imp,
                flux: Some(&hllc),
                por_cfg,
                cfg: InterfaceFaceFluxConfig::default(),
            }
        };
    }

    let mut ser = InterfaceFaceFlux::default();
    compute_interface_face_flux(
        &make!(&serial_mesh, &global_serial, &serial_state, &serial_por),
        &all_pts,
        &mut ser,
    );

    let mut bufs = MpiCouplingBuffers::default();
    let mut mpi = InterfaceFaceFlux::default();
    let inp = make!(&sub_mesh, &global, &sub_state, &sub_por);
    // Two evaluations: the second exercises the warm (reused-buffer) path.
    compute_interface_face_flux_mpi(&inp, &local_pts, comm, &mut bufs, &mut mpi);
    compute_interface_face_flux_mpi(&inp, &local_pts, comm, &mut bufs, &mut mpi);

    // Serial oracle lookup by id.
    let max_q = [ser.point_q_cond(), ser.point_q_conv(), ser.point_q_work()]
        .iter()
        .flat_map(|c| c.iter())
        .fold(0.0f64, |m, q| m.max(q.abs()))
        .max(1e-300);
    let mut local_max = 0.0f64;
    let mut local_nonbit = 0.0f64;
    for (k, pid) in mpi.point_ids().iter().enumerate() {
        let s = ser
            .point_ids()
            .iter()
            .position(|q| q == pid)
            .expect("point id present in serial oracle");
        for (a, b) in [
            (mpi.point_q_cond()[k], ser.point_q_cond()[s]),
            (mpi.point_q_conv()[k], ser.point_q_conv()[s]),
            (mpi.point_q_work()[k], ser.point_q_work()[s]),
        ] {
            local_max = local_max.max((a - b).abs() / max_q);
            if a.to_bits() != b.to_bits() {
                local_nonbit += 1.0;
            }
        }
    }
    let gmax = -comm.all_reduce_min_f64(-local_max);
    let nonbit = comm.all_reduce_sum_f64(local_nonbit);
    let n_pts = comm.all_reduce_sum_f64(mpi.point_ids().len() as f64);
    let mut tot_err = 0.0f64;
    for m in 0..3 {
        let sc = ser.total_face()[m].abs().max(max_q);
        tot_err = tot_err.max((mpi.total_point()[m] - ser.total_point()[m]).abs() / sc);
        tot_err = tot_err.max((mpi.total_face()[m] - ser.total_face()[m]).abs() / sc);
    }
    let id_err =
        (ser.total_point()[0] - ser.total_face()[0]).abs() / ser.total_face()[0].abs().max(1e-300);
    if rank == 0 {
        println!(
            "GATE2 ranks={size} kernel={kernel:?} mode={mode:?} faces(ser,mpi)=({},{}) points={n_pts} max_point_rel_diff={gmax:.3e} non_bitwise_values={nonbit} totals_rel_diff={tot_err:.3e} face_cond={:.12e} face_conv={:.6e} face_work={:.6e} serial_sum_identity={id_err:.3e} unattributed={:?}",
            ser.n_interface_faces(),
            mpi.n_interface_faces(),
            ser.total_face()[0],
            ser.total_face()[1],
            ser.total_face()[2],
            mpi.total_unattributed()
        );
    }
    assert_eq!(n_pts as usize, all_pts.len());
    assert_eq!(mpi.n_interface_faces(), ser.n_interface_faces());
    assert!(ser.n_interface_faces() > 0);
    assert!(ser.total_face()[0].abs() > 0.0);
    match mode {
        OpMode::SubcellSealed => assert_eq!(ser.total_face()[1], 0.0),
        OpMode::FaceEpsPermeable => assert!(ser.total_face()[1].abs() > 0.0),
    }
    assert!(id_err <= TOL, "serial Σ_p vs Σ_f {id_err:.3e}");
    assert!(gmax <= TOL, "ranks={size} {kernel:?} {mode:?}: point diff {gmax:.3e}");
    assert!(tot_err <= TOL, "ranks={size} {kernel:?} {mode:?}: totals diff {tot_err:.3e}");
    if size == 1 {
        assert_eq!(nonbit, 0.0, "1-rank MPI path must be bit-identical to serial");
    }
}

#[test]
fn mpi_interface_face_flux_invariance() {
    let comm = MpiCommBackend::new(get_mpi_world());
    for kernel in [
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        for mode in [OpMode::SubcellSealed, OpMode::FaceEpsPermeable] {
            run_case(&comm, kernel, mode);
        }
    }
    comm.barrier();
    CommHandle::new().finalize();
}
