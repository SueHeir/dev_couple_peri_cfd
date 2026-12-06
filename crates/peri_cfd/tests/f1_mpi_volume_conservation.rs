#![cfg(feature = "mpi-routing")]

use std::f64::consts::PI;

use field_core::{UniformMesh, UniformMeshConfig};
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

#[test]
fn mpi_volume_conservation_across_ranks_and_deformation() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 24,
        ny: 16,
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

    // Deterministic global point cloud (640 points across the domain).
    let (nx_p, ny_p, nz_p) = (16, 10, 4);
    let total_vol = 0.14 * 0.9 * 0.7 * 0.3;
    let vp = total_vol / (nx_p * ny_p * nz_p) as f64;
    let mut base_pts = Vec::with_capacity(nx_p * ny_p * nz_p);
    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                base_pts.push(PeriPoint {
                    id,
                    pos: [
                        0.05 + (i as f64 + 0.5) * 0.9 / nx_p as f64,
                        0.05 + (j as f64 + 0.5) * 0.7 / ny_p as f64,
                        0.05 + (k as f64 + 0.5) * 0.3 / nz_p as f64,
                    ],
                    vel: [0.0; 3],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    let expected_total_v: f64 = base_pts.iter().map(|p| p.volume).sum();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut por = PorosityField::default();

    for step in 0..8 {
        let phase = 0.4 * step as f64;
        let deformed: Vec<PeriPoint> = base_pts
            .iter()
            .map(|p| {
                let mut q = *p;
                q.pos[0] += 0.08 * (2.0 * PI * p.pos[0] + phase).sin();
                q.pos[1] += 0.06 * (2.0 * PI * p.pos[1] - phase).cos();
                q.pos[2] += 0.04 * (2.0 * PI * p.pos[2] + 0.5 * phase).sin();
                q
            })
            .collect();

        let stats = deposit_solid_fraction_global(&sub_mesh, &global, &deformed, &mut por, pcfg);
        let global_deposited = comm.all_reduce_sum_f64(stats.deposited_volume_local);
        let rel_err = relative_volume_error(global_deposited, expected_total_v);
        assert!(
            rel_err < 1e-14,
            "rank {rank}/{size} decomp {decomp:?} step {step}: rel_err={rel_err:.3e}"
        );
    }

    grass_mpi::finalize_mpi();
}
