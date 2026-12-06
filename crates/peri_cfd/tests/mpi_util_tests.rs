#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for `peri_cfd::mpi_util::CommHandle`.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test mpi_util_tests`

use grass_mpi::CommBackend;
use peri_cfd::prelude::*;

#[test]
fn comm_handle_mpi_reductions_and_barrier() {
    let comm = CommHandle::new();
    let rank = comm.rank();
    let size = comm.size();

    assert!(size >= 1, "expected size >= 1, got {size}");
    assert!(rank >= 0 && rank < size, "rank {rank} out of [0, {size})");
    assert_eq!(comm.is_root(), rank == 0);
    assert!(comm.try_backend().is_some());
    assert_eq!(comm.backend().rank(), rank);
    assert_eq!(comm.backend().size(), size);

    // 1. all_reduce_sum: sum_{r=0}^{size-1} (r + 1) = size * (size + 1) / 2
    let r_f = rank as f64;
    let s_f = size as f64;
    let expected_tri = 0.5 * s_f * (s_f + 1.0);
    let got_sum = comm.all_reduce_sum(r_f + 1.0);
    assert!(
        (got_sum - expected_tri).abs() <= 1e-12,
        "rank {rank}/{size}: all_reduce_sum got {got_sum}, expected {expected_tri}"
    );

    // Signed/fractional sum: sum_{r=0}^{size-1} ((r - 1.5) * 0.25)
    let local_signed = (r_f - 1.5) * 0.25;
    let expected_signed: f64 = (0..size).map(|r| (r as f64 - 1.5) * 0.25).sum();
    let got_signed = comm.all_reduce_sum(local_signed);
    assert!(
        (got_signed - expected_signed).abs() <= 1e-12,
        "rank {rank}/{size}: signed sum got {got_signed}, expected {expected_signed}"
    );

    // 2. all_reduce_min: ascending and descending sequences
    let asc = r_f * 3.5 - 10.0;
    let got_min_asc = comm.all_reduce_min(asc);
    assert_eq!(
        got_min_asc, -10.0,
        "rank {rank}/{size}: all_reduce_min(asc) mismatch"
    );

    let desc = 100.0 - r_f * 7.25;
    let expected_min_desc = 100.0 - (s_f - 1.0) * 7.25;
    let got_min_desc = comm.all_reduce_min(desc);
    assert!(
        (got_min_desc - expected_min_desc).abs() <= 1e-12,
        "rank {rank}/{size}: all_reduce_min(desc) got {got_min_desc}, expected {expected_min_desc}"
    );

    // 3. all_reduce_max: mixed sign and all-negative sequences
    let expected_max_asc = (s_f - 1.0) * 3.5 - 10.0;
    let got_max_asc = comm.all_reduce_max(asc);
    assert!(
        (got_max_asc - expected_max_asc).abs() <= 1e-12,
        "rank {rank}/{size}: all_reduce_max(asc) got {got_max_asc}, expected {expected_max_asc}"
    );

    let all_neg = -(r_f + 1.0) * 2.5;
    let got_max_neg = comm.all_reduce_max(all_neg);
    assert_eq!(
        got_max_neg, -2.5,
        "rank {rank}/{size}: all_reduce_max(all_neg) mismatch"
    );

    // 4. all_reduce_vec3
    let v_local = [r_f + 1.0, -2.0 * (r_f + 1.0), 0.5 * (r_f + 1.0)];
    let v_glob = comm.all_reduce_vec3(v_local);
    let v_exp = [expected_tri, -2.0 * expected_tri, 0.5 * expected_tri];
    for d in 0..3 {
        assert!(
            (v_glob[d] - v_exp[d]).abs() <= 1e-12,
            "rank {rank}/{size}: all_reduce_vec3[{d}] got {}, expected {}",
            v_glob[d],
            v_exp[d]
        );
    }

    // 5. barrier + finalize
    comm.barrier();
    comm.finalize();
}
