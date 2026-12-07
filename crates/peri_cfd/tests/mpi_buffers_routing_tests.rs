#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration tests for the public CSR routing API on
//! `peri_cfd::seam::MpiCouplingBuffers`:
//! - read-only routed-point and CSR slice metadata (`routed_points`,
//!   `routed_point_count`, `local_points`, `local_point_count`, `send_counts`,
//!   `send_displs`, `send_point_indices`, `send_indices_for_rank`,
//!   `recv_counts`, `recv_displs`, `routed_range_for_rank`,
//!   `routed_points_from_rank`, `rank_boxes`, `is_points_synced`,
//!   `is_subdomain_configured`, `routed_porosity_config`)
//! - `forward_exchange_closure` (owned PD points -> overlapping CFD ranks)
//! - `reverse_reduce_f64` (overlapping CFD ranks -> owning PD ranks)
//! - `configure_subdomain` and `ensure_routing_matches`
//! - asymmetric/empty-rank sparsity and fallback all-to-all mode
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 <test-bin> --nocapture`

use field_core::{StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use peri_cfd::prelude::*;

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
}

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        8 => [2, 2, 2],
        n => [n, 1, 1],
    }
}

/// Deterministic closure value for point `id` and component `m`.
fn closure_value(id: u64, m: usize) -> f64 {
    let x = id as f64;
    let c = (m + 1) as f64;
    x * (0.37 * c) + (x * 0.13 + c).sin() - 0.25 * c * c
}

/// Analytic 4-component cell field on global indices `(gi, gj, gk)`:
/// component 0 is identically 1.0 (tests partition of unity),
/// components 1..4 are smooth nonlinear functions of cell coordinates.
fn cell_field(gi: usize, gj: usize, gk: usize) -> [f64; 4] {
    let x = gi as f64 + 0.5;
    let y = gj as f64 + 0.5;
    let z = gk as f64 + 0.5;
    [
        1.0,
        0.5 * x - 0.25 * y + 0.125 * z,
        (0.2 * x + 0.3 * y).sin() + 0.4 * z,
        x * y * 0.01 - 0.05 * z * z,
    ]
}

fn build_global_points(nx_p: usize, ny_p: usize, nz_p: usize) -> Vec<PeriPoint> {
    let mut pts = Vec::with_capacity(nx_p * ny_p * nz_p);
    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        0.04 + (i as f64 + 0.5) * 0.92 / nx_p as f64,
                        0.04 + (j as f64 + 0.5) * 0.72 / ny_p as f64,
                        0.04 + (k as f64 + 0.5) * 0.32 / nz_p as f64,
                    ],
                    vel: [0.1 * i as f64, -0.05 * j as f64, 0.02 * k as f64],
                    volume: 1.0e-4,
                });
                id += 1;
            }
        }
    }
    pts
}

fn partition_points_round_robin(all: &[PeriPoint], rank: usize, size: usize) -> Vec<PeriPoint> {
    all.iter()
        .enumerate()
        .filter(|&(idx, _)| idx % size == rank)
        .map(|(_, &p)| p)
        .collect()
}

fn verify_csr_metadata(bufs: &MpiCouplingBuffers, comm: &MpiCommBackend, expected_local: &[PeriPoint]) {
    let rank = comm.rank() as usize;
    let size = comm.size() as usize;

    assert!(bufs.is_points_synced());
    assert_eq!(bufs.local_point_count(), expected_local.len());
    assert_eq!(bufs.local_points().len(), expected_local.len());
    for (a, b) in bufs.local_points().iter().zip(expected_local.iter()) {
        assert_eq!(a.id, b.id);
    }

    assert_eq!(bufs.routed_point_count(), bufs.routed_points().len());
    assert_eq!(bufs.routed_points().len(), bufs.global_points().len());

    assert_eq!(bufs.send_counts().len(), size);
    assert_eq!(bufs.send_displs().len(), size);
    assert_eq!(bufs.recv_counts().len(), size);
    assert_eq!(bufs.recv_displs().len(), size);

    // Prefix sum invariants for forward CSR
    let mut send_sum = 0usize;
    for r in 0..size {
        assert_eq!(bufs.send_displs()[r], send_sum);
        let idxs = bufs.send_indices_for_rank(r);
        assert_eq!(idxs.len(), bufs.send_counts()[r]);
        for w in idxs.windows(2) {
            assert!(
                w[0] < w[1],
                "rank {rank}: send_indices_for_rank({r}) not strictly increasing"
            );
        }
        for &k in idxs {
            assert!(k < bufs.local_point_count());
        }
        send_sum += bufs.send_counts()[r];
    }
    assert_eq!(send_sum, bufs.send_point_indices().len());
    assert!(bufs.send_indices_for_rank(size).is_empty());

    // Prefix sum invariants for receive / routed CSR
    let mut recv_sum = 0usize;
    for r in 0..size {
        assert_eq!(bufs.recv_displs()[r], recv_sum);
        let range = bufs.routed_range_for_rank(r);
        assert_eq!(range, recv_sum..(recv_sum + bufs.recv_counts()[r]));
        let slice = bufs.routed_points_from_rank(r);
        assert_eq!(slice.len(), bufs.recv_counts()[r]);
        for (a, b) in slice.iter().zip(bufs.routed_points()[range].iter()) {
            assert_eq!(a.id, b.id);
        }
        recv_sum += bufs.recv_counts()[r];
    }
    assert_eq!(recv_sum, bufs.routed_point_count());
    assert_eq!(bufs.routed_range_for_rank(size), 0..0);
    assert!(bufs.routed_points_from_rank(size).is_empty());

    // Global edge-count conservation: sum_r |send_point_indices_r| == sum_r |routed_points_r|
    let total_sent = comm.all_reduce_sum_f64(bufs.send_point_indices().len() as f64);
    let total_recv = comm.all_reduce_sum_f64(bufs.routed_point_count() as f64);
    assert_eq!(
        total_sent, total_recv,
        "rank {rank}/{size}: global CSR sent/recv edge count mismatch"
    );
}

fn verify_forward_and_reverse_on_mesh(
    comm: &MpiCommBackend,
    sub_mesh: &UniformMesh,
    global: GlobalUniformGrid,
    pcfg: PorosityConfig,
    local_points: &[PeriPoint],
) {
    let rank = comm.rank() as usize;
    let size = comm.size() as usize;

    let mut bufs = MpiCouplingBuffers::default();
    bufs.configure_subdomain(sub_mesh, global, pcfg);
    assert!(bufs.is_subdomain_configured());
    let cfg_got = bufs.routed_porosity_config().expect("routed config set");
    assert_eq!(cfg_got.kernel, pcfg.kernel);
    assert_eq!(cfg_got.wrap, pcfg.wrap);

    bufs.sync_points(comm, local_points);
    verify_csr_metadata(&bufs, comm, local_points);

    if size > 1 {
        assert_eq!(bufs.rank_boxes().len(), size);
        for b in bufs.rank_boxes() {
            assert!(b[0] < b[1] && b[1] <= global.dims[0]);
            assert!(b[2] < b[3] && b[3] <= global.dims[1]);
            assert!(b[4] < b[5] && b[5] <= global.dims[2]);
        }
    }

    // 1. Forward exchange across multiple strides (1, 3, 5)
    for &stride in &[1usize, 3, 5] {
        let mut owned = vec![0.0; local_points.len() * stride];
        for (k, p) in local_points.iter().enumerate() {
            for m in 0..stride {
                owned[k * stride + m] = closure_value(p.id, m);
            }
        }
        let mut routed = vec![-1.0e99; bufs.routed_point_count() * stride];
        bufs.forward_exchange_closure(comm, stride, &owned, &mut routed);

        for (idx, p) in bufs.routed_points().iter().enumerate() {
            for m in 0..stride {
                let got = routed[idx * stride + m];
                let exp = closure_value(p.id, m);
                assert_eq!(
                    got, exp,
                    "rank {rank}/{size} stride={stride} routed idx={idx} id={} m={m}: got {got}, expected {exp}",
                    p.id
                );
            }
        }

        // Verify per-source-rank slice indexing aligns with routed output buffer.
        for src_r in 0..size {
            let range = bufs.routed_range_for_rank(src_r);
            let pts_r = bufs.routed_points_from_rank(src_r);
            for (local_i, p) in pts_r.iter().enumerate() {
                let routed_idx = range.start + local_i;
                assert_eq!(routed[routed_idx * stride], closure_value(p.id, 0));
            }
        }
    }

    // 2. Reverse reduce with actual local stencil gather (stride 4) vs global oracle
    let stride = 4usize;
    let local_dims = sub_mesh.dims();
    let offset = global.local_offset(sub_mesh);
    let mut routed_partials = vec![0.0; bufs.routed_point_count() * stride];
    for (idx, p) in bufs.routed_points().iter().enumerate() {
        let sx = axis_stencil(
            p.pos[0],
            global.bounds_lo[0],
            global.bounds_hi[0],
            global.dims[0],
            pcfg.wrap.periodic[0],
            pcfg.kernel,
        );
        let sy = axis_stencil(
            p.pos[1],
            global.bounds_lo[1],
            global.bounds_hi[1],
            global.dims[1],
            pcfg.wrap.periodic[1],
            pcfg.kernel,
        );
        let sz = axis_stencil(
            p.pos[2],
            global.bounds_lo[2],
            global.bounds_hi[2],
            global.dims[2],
            pcfg.wrap.periodic[2],
            pcfg.kernel,
        );

        let mut acc = [0.0f64; 4];
        for &(gi, wx) in sx.as_slice() {
            if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                continue;
            }
            for &(gj, wy) in sy.as_slice() {
                if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                    continue;
                }
                let wxy = wx * wy;
                for &(gk, wz) in sz.as_slice() {
                    if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                        continue;
                    }
                    let w = wxy * wz;
                    let f = cell_field(gi, gj, gk);
                    for m in 0..stride {
                        acc[m] += w * f[m];
                    }
                }
            }
        }
        routed_partials[idx * stride..(idx + 1) * stride].copy_from_slice(&acc);
    }

    let mut owned_reduced = vec![999.0; local_points.len() * stride];
    bufs.reverse_reduce_f64(comm, stride, &routed_partials, &mut owned_reduced);

    // Repeat to verify deterministic bit-identical output on buffer reuse.
    let mut owned_reduced_repeat = vec![-999.0; local_points.len() * stride];
    bufs.reverse_reduce_f64(comm, stride, &routed_partials, &mut owned_reduced_repeat);
    assert_eq!(owned_reduced, owned_reduced_repeat);

    for (k, p) in local_points.iter().enumerate() {
        let sx = axis_stencil(
            p.pos[0],
            global.bounds_lo[0],
            global.bounds_hi[0],
            global.dims[0],
            pcfg.wrap.periodic[0],
            pcfg.kernel,
        );
        let sy = axis_stencil(
            p.pos[1],
            global.bounds_lo[1],
            global.bounds_hi[1],
            global.dims[1],
            pcfg.wrap.periodic[1],
            pcfg.kernel,
        );
        let sz = axis_stencil(
            p.pos[2],
            global.bounds_lo[2],
            global.bounds_hi[2],
            global.dims[2],
            pcfg.wrap.periodic[2],
            pcfg.kernel,
        );

        let mut oracle = [0.0f64; 4];
        for &(gi, wx) in sx.as_slice() {
            for &(gj, wy) in sy.as_slice() {
                let wxy = wx * wy;
                for &(gk, wz) in sz.as_slice() {
                    let w = wxy * wz;
                    let f = cell_field(gi, gj, gk);
                    for m in 0..stride {
                        oracle[m] += w * f[m];
                    }
                }
            }
        }

        // Partition of unity on component 0
        let w_sum = owned_reduced[k * stride];
        assert!(
            (w_sum - 1.0).abs() <= 1e-14,
            "rank {rank}/{size} point id={}: partition of unity got {w_sum}",
            p.id
        );
        for m in 0..stride {
            let got = owned_reduced[k * stride + m];
            let err = (got - oracle[m]).abs();
            assert!(
                err <= 1e-13,
                "rank {rank}/{size} point id={} m={m}: got {got}, oracle {}, err={err:.3e}",
                p.id,
                oracle[m]
            );
        }
    }
}

#[test]
fn mpi_buffers_public_routing_forward_reverse_and_metadata() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 8,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.8, 0.4],
        ..Default::default()
    };
    let global = GlobalUniformGrid {
        dims: [cfg_mesh.nx, cfg_mesh.ny, cfg_mesh.nz],
        bounds_lo: cfg_mesh.bounds_lo,
        bounds_hi: cfg_mesh.bounds_hi,
    };
    let decomp = decomp_for_size(size);
    let sub_mesh =
        UniformMesh::from_config_decomposed(&cfg_mesh, decomp, rank_pos(rank, decomp));

    let pcfg_trilinear = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let pcfg_bspline = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };

    // Case A: Round-robin partitioned global cloud (cross-rank stencil overlap)
    let all_pts = build_global_points(12, 8, 4);
    let local_rr = partition_points_round_robin(&all_pts, rank as usize, size as usize);
    verify_forward_and_reverse_on_mesh(&comm, &sub_mesh, global, pcfg_trilinear, &local_rr);
    verify_forward_and_reverse_on_mesh(&comm, &sub_mesh, global, pcfg_bspline, &local_rr);

    // Case B: Asymmetric / empty-rank cloud localized inside rank 0's quadrant
    let localized_local: Vec<PeriPoint> = if rank == 0 {
        (0..16)
            .map(|i| PeriPoint {
                id: 10_000 + i as u64,
                pos: [
                    0.08 + 0.015 * (i % 4) as f64,
                    0.06 + 0.015 * (i / 4) as f64,
                    0.15,
                ],
                vel: [0.0; 3],
                volume: 1e-4,
            })
            .collect()
    } else {
        Vec::new()
    };
    verify_forward_and_reverse_on_mesh(&comm, &sub_mesh, global, pcfg_bspline, &localized_local);

    // On 4 ranks (2x2x1), rank 3 occupies the opposite quadrant and should receive 0 points.
    if size == 4 {
        let mut sparse_bufs = MpiCouplingBuffers::default();
        sparse_bufs.configure_subdomain(&sub_mesh, global, pcfg_bspline);
        sparse_bufs.sync_points(&comm, &localized_local);
        if rank == 3 {
            assert_eq!(
                sparse_bufs.routed_point_count(),
                0,
                "rank 3 should receive 0 routed points from opposite-quadrant cloud"
            );
        }
    }

    // Case C: Fallback all-to-all sync_points followed by ensure_routing_matches upgrade
    let mut bufs = MpiCouplingBuffers::default();
    bufs.sync_points(&comm, &local_rr);
    assert!(!bufs.is_subdomain_configured());
    assert_eq!(bufs.routed_point_count(), all_pts.len());
    verify_csr_metadata(&bufs, &comm, &local_rr);

    let owned_ones = vec![1.0; local_rr.len()];
    let mut routed_ones = vec![0.0; bufs.routed_point_count()];
    bufs.forward_exchange_closure(&comm, 1, &owned_ones, &mut routed_ones);
    assert!(routed_ones.iter().all(|&v| v == 1.0));

    let mut reduced_counts = vec![0.0; local_rr.len()];
    bufs.reverse_reduce_f64(&comm, 1, &routed_ones, &mut reduced_counts);
    for &c in &reduced_counts {
        assert_eq!(c, size as f64);
    }

    // Upgrade to bounding-box routing via ensure_routing_matches
    bufs.ensure_routing_matches(&sub_mesh, global, pcfg_trilinear, &comm);
    assert!(bufs.is_subdomain_configured());
    let cfg_got = bufs.routed_porosity_config().expect("routed config set");
    assert_eq!(cfg_got.kernel, pcfg_trilinear.kernel);
    assert_eq!(cfg_got.wrap, pcfg_trilinear.wrap);
    verify_csr_metadata(&bufs, &comm, &local_rr);

    grass_mpi::finalize_mpi();
}
