#![cfg(feature = "mpi-routing")]

//! Live 1/2/4/8-rank MPI tests for
//! `peri_cfd::seam::MpiCouplingBuffers::reverse_reduce_min_f64`, the sparse
//! owner-side min over all routed copies of a point.
//!
//! Each routed copy carries the rank-local minimum of an analytic cell field
//! over the part of the point's deposition stencil this CFD rank owns (`+inf`
//! when it owns none), exactly the pattern of a cross-rank positivity-guard
//! "min over stencil" reduction. The owner-side result must then equal the
//! serial min over the *whole* stencil **bit-for-bit** (`to_bits`), which is
//! independent of the decomposition, so passing at `np = 1, 2, 4, 8` proves
//! bit-exact rank invariance. The field includes exact ties and mixed
//! `+0.0` / `-0.0` cells to pin the signed-zero rule.
//!
//! Also checked:
//! - equivalence with the legacy encoding (one `(flag, value)` slot pair per
//!   rank in a `2 * n_ranks` stride, reduced with `reverse_reduce_f64` and
//!   decoded with `f64::min`), on the non-signed-zero components;
//! - deterministic repeat on buffer reuse;
//! - zero heap allocations inside `reverse_reduce_min_f64` after a warm-up
//!   call, measured with a counting global allocator. Allocations made by the
//!   communicator backend itself (rsmpi request scopes) are excluded by a
//!   delegating `CommBackend` wrapper that pauses counting while the backend
//!   runs, so the check isolates `peri_cfd`'s own hot path.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 <test-bin> --nocapture`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use field_core::{StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend, SendRecvOp};
use peri_cfd::prelude::*;

// ── Counting allocator ───────────────────────────────────────────────────────

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

macro_rules! uncounted {
    ($e:expr) => {{
        let was = COUNTING.swap(false, Ordering::Relaxed);
        let r = $e;
        COUNTING.store(was, Ordering::Relaxed);
        r
    }};
}

/// Delegating backend that suspends allocation counting while the real MPI
/// backend runs, so only allocations made by the caller are counted.
/// (`CommBackend: 'static`, so it holds a leaked `'static` reference.)
struct StaticUncounted(&'static MpiCommBackend);

impl CommBackend for StaticUncounted {
    fn rank(&self) -> i32 {
        self.0.rank()
    }
    fn size(&self) -> i32 {
        self.0.size()
    }
    fn processor_decomposition(&self) -> [i32; 3] {
        self.0.processor_decomposition()
    }
    fn processor_position(&self) -> [i32; 3] {
        self.0.processor_position()
    }
    fn set_processor_grid(&mut self, _decomp: [i32; 3], _position: [i32; 3]) {
        unreachable!("not used by the reduction")
    }
    fn all_reduce_sum_f64(&self, local: f64) -> f64 {
        uncounted!(self.0.all_reduce_sum_f64(local))
    }
    fn all_reduce_min_f64(&self, local: f64) -> f64 {
        uncounted!(self.0.all_reduce_min_f64(local))
    }
    fn barrier(&self) {
        uncounted!(self.0.barrier())
    }
    fn send_f64(&self, dest: i32, buf: &[f64]) {
        uncounted!(self.0.send_f64(dest, buf))
    }
    fn recv_f64(&self, source: i32) -> Vec<f64> {
        uncounted!(self.0.recv_f64(source))
    }
    fn recv_f64_any(&self) -> Vec<f64> {
        uncounted!(self.0.recv_f64_any())
    }
    fn sendrecv_f64(&self, dest: i32, send_buf: &[f64], source: i32) -> Vec<f64> {
        uncounted!(self.0.sendrecv_f64(dest, send_buf, source))
    }
    fn sendrecv_f64_into(&self, dest: i32, send_buf: &[f64], source: i32, recv_buf: &mut [f64]) {
        uncounted!(self.0.sendrecv_f64_into(dest, send_buf, source, recv_buf))
    }
    fn sendrecv_batch_f64_into(&self, ops: &mut [SendRecvOp<'_>]) {
        uncounted!(self.0.sendrecv_batch_f64_into(ops))
    }
}

// ── Fixtures ─────────────────────────────────────────────────────────────────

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

const STRIDE: usize = 3;

/// Analytic per-cell field on global indices:
/// - component 0: smooth, distinct values (generic min);
/// - component 1: coarse plateau with many exact ties (`floor` levels);
/// - component 2: only `+0.0` / `-0.0` / `1.0` (signed-zero rule).
fn cell_field(gi: usize, gj: usize, gk: usize) -> [f64; STRIDE] {
    let x = gi as f64 + 0.5;
    let y = gj as f64 + 0.5;
    let z = gk as f64 + 0.5;
    let c0 = (0.31 * x + 0.17 * y).sin() * (0.23 * z + 0.4).cos() + 0.01 * x * y;
    let c1 = ((0.5 * x - 0.3 * y + 0.7 * z) * 0.25).floor() * 0.125;
    // Sparse `-0.0` cells, so some stencils hold only `+0.0` minima and others
    // mix `+0.0` and `-0.0` (possibly on different ranks).
    let c2 = if gi.is_multiple_of(4) && gj.is_multiple_of(3) && gk.is_multiple_of(2) {
        -0.0
    } else if (gi + gj + gk).is_multiple_of(3) {
        1.0
    } else {
        0.0
    };
    [c0, c1, c2]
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
                    vel: [0.0; 3],
                    volume: 1.0e-4,
                });
                id += 1;
            }
        }
    }
    pts
}

fn stencils(
    p: &PeriPoint,
    global: &GlobalUniformGrid,
    pcfg: PorosityConfig,
) -> [AxisStencil; 3] {
    std::array::from_fn(|a| {
        axis_stencil(
            p.pos[a],
            global.bounds_lo[a],
            global.bounds_hi[a],
            global.dims[a],
            pcfg.wrap.periodic[a],
            pcfg.kernel,
        )
    })
}

/// Min over the stencil cells for which `keep(gi, gj, gk)` holds, `+inf` if none.
fn stencil_min(
    s: &[AxisStencil; 3],
    keep: impl Fn(usize, usize, usize) -> bool,
) -> [f64; STRIDE] {
    let mut out = [f64::INFINITY; STRIDE];
    for &(gi, _) in s[0].as_slice() {
        for &(gj, _) in s[1].as_slice() {
            for &(gk, _) in s[2].as_slice() {
                if !keep(gi, gj, gk) {
                    continue;
                }
                let f = cell_field(gi, gj, gk);
                for m in 0..STRIDE {
                    // Serial oracle with the documented order: -0.0 < +0.0.
                    if f[m] < out[m] || (f[m] == out[m] && f[m].is_sign_negative()) {
                        out[m] = f[m];
                    }
                }
            }
        }
    }
    out
}

/// Order-independent 40-bit mix of a value's bits for cross-np checksums.
fn mix(id: u64, m: usize, v: f64) -> f64 {
    let mut h = v.to_bits() ^ (id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ ((m as u64) << 56);
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h & ((1u64 << 40) - 1)) as f64
}

fn run_case(
    comm: &MpiCommBackend,
    counted_comm: &StaticUncounted,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    pcfg: PorosityConfig,
    local_points: &[PeriPoint],
    label: &str,
) {
    let rank = comm.rank() as usize;
    let size = comm.size() as usize;

    let mut bufs = MpiCouplingBuffers::default();
    bufs.configure_subdomain(sub_mesh, global, pcfg);
    bufs.sync_points(comm, local_points);

    let local_dims = sub_mesh.dims();
    let offset = global.local_offset(sub_mesh);
    let owns = |gi: usize, gj: usize, gk: usize| {
        gi >= offset[0]
            && gi < offset[0] + local_dims[0]
            && gj >= offset[1]
            && gj < offset[1] + local_dims[1]
            && gk >= offset[2]
            && gk < offset[2] + local_dims[2]
    };

    let n_routed = bufs.routed_point_count();
    let n_local = local_points.len();
    let mut routed = vec![0.0; n_routed * STRIDE];
    for (idx, p) in bufs.routed_points().iter().enumerate() {
        let s = stencils(p, global, pcfg);
        let v = stencil_min(&s, owns);
        routed[idx * STRIDE..(idx + 1) * STRIDE].copy_from_slice(&v);
    }

    // 1. Native min vs serial whole-stencil oracle, bit-for-bit.
    let mut owned = vec![123.0; n_local * STRIDE];
    bufs.reverse_reduce_min_f64(comm, STRIDE, &routed, &mut owned);
    let mut n_neg_zero = 0usize;
    let mut n_pos_zero = 0usize;
    let mut local_hash = 0.0f64;
    for (k, p) in local_points.iter().enumerate() {
        let s = stencils(p, global, pcfg);
        let oracle = stencil_min(&s, |_, _, _| true);
        for m in 0..STRIDE {
            let got = owned[k * STRIDE + m];
            assert_eq!(
                got.to_bits(),
                oracle[m].to_bits(),
                "[{label}] rank {rank}/{size} id={} m={m}: got {got:e}, oracle {:e}",
                p.id,
                oracle[m]
            );
            if m == 2 && got == 0.0 {
                if got.is_sign_negative() {
                    n_neg_zero += 1;
                } else {
                    n_pos_zero += 1;
                }
            }
            local_hash += mix(p.id, m, got);
        }
    }
    let n_neg_zero_g = comm.all_reduce_sum_f64(n_neg_zero as f64);
    let n_pos_zero_g = comm.all_reduce_sum_f64(n_pos_zero as f64);
    assert!(
        n_neg_zero_g > 0.0 && n_pos_zero_g > 0.0,
        "[{label}] fixture must produce both -0.0 and +0.0 minima \
         (got {n_neg_zero_g} / {n_pos_zero_g})"
    );
    // < 2^40 per term * ~400 terms < 2^53, so the global sum is exact.
    let hash = comm.all_reduce_sum_f64(local_hash);

    // 2. Repeat on reused buffers is bit-identical.
    let mut owned2 = vec![-7.0; n_local * STRIDE];
    bufs.reverse_reduce_min_f64(comm, STRIDE, &routed, &mut owned2);
    assert!(owned.iter().zip(&owned2).all(|(a, b)| a.to_bits() == b.to_bits()));

    // 3. Legacy `(flag, value)` x n_ranks encoding through the sum reduction.
    let a_stride = 2 * size * STRIDE;
    let mut legacy_partial = vec![0.0; n_routed * a_stride];
    for idx in 0..n_routed {
        for m in 0..STRIDE {
            let b = idx * a_stride + m * 2 * size + 2 * rank;
            legacy_partial[b] = 1.0;
            legacy_partial[b + 1] = routed[idx * STRIDE + m];
        }
    }
    let mut legacy_owned = vec![0.0; n_local * a_stride];
    bufs.reverse_reduce_f64(comm, a_stride, &legacy_partial, &mut legacy_owned);
    for k in 0..n_local {
        // Components 0 and 1 carry no signed zeros, where `f64::min` is exact.
        for m in 0..2 {
            let mut v = f64::INFINITY;
            for r in 0..size {
                let b = k * a_stride + m * 2 * size + 2 * r;
                if legacy_owned[b] > 0.5 {
                    v = v.min(legacy_owned[b + 1]);
                }
            }
            assert_eq!(
                v.to_bits(),
                owned[k * STRIDE + m].to_bits(),
                "[{label}] rank {rank}/{size} k={k} m={m}: legacy encoding differs"
            );
        }
    }

    // 4. Hot path allocates nothing after warm-up (backend excluded).
    let mut owned3 = vec![0.0; n_local * STRIDE];
    bufs.reverse_reduce_min_f64(counted_comm, STRIDE, &routed, &mut owned3); // warm-up
    comm.barrier();
    ALLOCS.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    for _ in 0..5 {
        bufs.reverse_reduce_min_f64(counted_comm, STRIDE, &routed, &mut owned3);
    }
    COUNTING.store(false, Ordering::SeqCst);
    let n_alloc = ALLOCS.load(Ordering::SeqCst);
    assert_eq!(
        n_alloc, 0,
        "[{label}] rank {rank}/{size}: reverse_reduce_min_f64 allocated {n_alloc} times in 5 warm calls"
    );
    assert!(owned.iter().zip(&owned3).all(|(a, b)| a.to_bits() == b.to_bits()));
    let max_alloc = comm.all_reduce_sum_f64(n_alloc as f64);

    if rank == 0 {
        println!(
            "REVERSE_MIN[{label}] np={size} routed_rank0={n_routed} neg_zero={n_neg_zero_g} pos_zero={n_pos_zero_g} \
             allocs_after_warmup={max_alloc} hash={hash:.0}"
        );
    }
}

#[test]
fn mpi_reverse_reduce_min_bit_exact_rank_invariance_and_no_alloc() {
    // Leaked so the counting wrapper can hold a `'static` reference.
    let comm: &'static MpiCommBackend = Box::leak(Box::new(MpiCommBackend::new(get_mpi_world())));
    let counted_comm = StaticUncounted(comm);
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
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let decomp = decomp_for_size(size);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg_mesh, decomp, rank_pos(rank, decomp));

    let all_pts = build_global_points(12, 8, 4);
    let local_rr: Vec<PeriPoint> = all_pts
        .iter()
        .enumerate()
        .filter(|&(i, _)| i % size as usize == rank as usize)
        .map(|(_, &p)| p)
        .collect();

    for (label, kernel, wrap) in [
        ("trilinear_periodic", DepositionKernel::Trilinear, BoundaryWrap::ALL),
        ("bspline_walls", DepositionKernel::QuadraticBSpline, BoundaryWrap::NONE),
    ] {
        let pcfg = PorosityConfig {
            kernel,
            wrap,
            eps_min: 1e-6,
        };
        run_case(comm, &counted_comm, &sub_mesh, &global, pcfg, &local_rr, label);
    }

    // Asymmetric case: every point owned by rank 0 (other ranks own nothing).
    let localized: Vec<PeriPoint> = if rank == 0 { all_pts.clone() } else { Vec::new() };
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    run_case(comm, &counted_comm, &sub_mesh, &global, pcfg, &localized, "rank0_owns_all");

    grass_mpi::finalize_mpi();
}
