#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI test that the sparse peer exchanges in `peri_cfd` build
//! their `SendRecvOp` batches on recycled storage
//! ([`peri_cfd::mpi_util::SendRecvOpsStore`]) and therefore make **zero heap
//! allocations per step after warm-up** on the `peri_cfd` side.
//!
//! Measured with a counting global allocator. Allocations made by the
//! communicator backend itself (`grass_mpi::MpiCommBackend`, whose rsmpi
//! request collection allocates on every batch) are excluded by a delegating
//! `CommBackend` wrapper that pauses counting while the backend runs, so the
//! count isolates `peri_cfd`'s own code. The backend's own per-batch count is
//! measured separately and printed (substrate finding, not asserted).
//!
//! Checked per rank count:
//! 1. **Seam step loop** (`MpiCouplingBuffers`): `sync_points` (steady
//!    topology), `forward_exchange_closure`, `reverse_reduce_f64` and
//!    `reverse_reduce_min_f64` repeated for 5 steps after one warm-up step
//!    allocate nothing; forward values equal an analytic function of the routed
//!    point id; reverse results are bit-identical step to step.
//! 2. **Porous halo batch** with the exact op-building pattern used by
//!    `PorousEulerSoaBuffers` (stride 3) and `ViscousPorousSoaBuffers`
//!    (strides 10 and 4) on a real decomposed `UniformMesh` halo plan:
//!    zero allocations after warm-up, and every ghost cell across a rank cut
//!    receives the analytic value at its centroid.
//! 3. **Sensitivity control**: the previous `Vec::with_capacity` pattern
//!    allocates at least once per call when the rank has halo links, so a
//!    zero count above is not a blind counter.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 <test-bin> --nocapture`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend, SendRecvOp};
use peri_cfd::mpi_util::SendRecvOpsStore;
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

/// Count heap allocations (including reallocations) made while `f` runs.
fn count_allocs(f: impl FnOnce()) -> usize {
    ALLOCS.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    ALLOCS.load(Ordering::SeqCst)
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
        unreachable!("not used by the exchanges under test")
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

/// Process-grid position of `rank`, in `field_core`'s rank ordering
/// (`rank = px * dy * dz + py * dz + pz`, z fastest). The halo plan derives
/// neighbour ranks from this convention, so the halo check must match it.
fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank / (d[1] * d[2]), (rank / d[2]) % d[1], rank % d[2]]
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

fn mesh_config() -> UniformMeshConfig {
    UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 8,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.8, 0.4],
        ..Default::default()
    }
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

const SEAM_STRIDE: usize = 4;

/// Analytic per-point payload for the forward exchange (exactly
/// representable, so the routed copy must match bit-for-bit).
fn point_value(id: u64, m: usize, step: usize) -> f64 {
    (id as f64) * 8.0 + m as f64 + 0.25 * step as f64
}

/// Analytic per-cell halo payload on the cell centroid.
fn cell_value(c: [f64; 3], m: usize) -> f64 {
    let (x, y, z) = (c[0], c[1], c[2]);
    (1.3 * x + 0.7 * m as f64).sin() + 2.0 * y * y - 0.5 * z + 0.01 * m as f64
}

// ── 1. Seam step loop ────────────────────────────────────────────────────────

fn run_seam_loop(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    local_points: &[PeriPoint],
    label: &str,
) -> usize {
    let rank = comm.rank();
    let size = comm.size();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };

    let mut bufs = MpiCouplingBuffers::default();
    bufs.configure_subdomain(sub_mesh, global, pcfg);

    let n_local = local_points.len();
    let mut owned = vec![0.0; n_local * SEAM_STRIDE];
    let mut routed: Vec<f64> = Vec::new();
    let mut partial: Vec<f64> = Vec::new();
    let mut ones: Vec<f64> = Vec::new();
    let mut sum_out = vec![0.0; n_local * SEAM_STRIDE];
    let mut min_out = vec![0.0; n_local * SEAM_STRIDE];
    let mut copies = vec![0.0; n_local * SEAM_STRIDE];
    let mut first_sum: Vec<f64> = Vec::new();
    let mut first_min: Vec<f64> = Vec::new();

    let step_fn = |bufs: &mut MpiCouplingBuffers,
                       comm: &dyn CommBackend,
                       step: usize,
                       owned: &mut Vec<f64>,
                       routed: &mut Vec<f64>,
                       partial: &mut Vec<f64>,
                       ones: &mut Vec<f64>,
                       sum_out: &mut Vec<f64>,
                       min_out: &mut Vec<f64>,
                       copies: &mut Vec<f64>| {
        bufs.sync_points(comm, local_points);
        let n_routed = bufs.routed_point_count();
        routed.resize(n_routed * SEAM_STRIDE, 0.0);
        partial.resize(n_routed * SEAM_STRIDE, 0.0);
        ones.resize(n_routed * SEAM_STRIDE, 1.0);
        for (k, p) in local_points.iter().enumerate() {
            for m in 0..SEAM_STRIDE {
                owned[k * SEAM_STRIDE + m] = point_value(p.id, m, step);
            }
        }
        bufs.forward_exchange_closure(comm, SEAM_STRIDE, owned, routed);
        // Per-copy partial: the routed value itself (sum = value * copies).
        partial.copy_from_slice(routed);
        bufs.reverse_reduce_f64(comm, SEAM_STRIDE, partial, sum_out);
        bufs.reverse_reduce_min_f64(comm, SEAM_STRIDE, partial, min_out);
        bufs.reverse_reduce_f64(comm, SEAM_STRIDE, ones, copies);
    };

    // Warm-up step (sizes every buffer, the shared op list and the rank boxes).
    step_fn(
        &mut bufs,
        counted,
        0,
        &mut owned,
        &mut routed,
        &mut partial,
        &mut ones,
        &mut sum_out,
        &mut min_out,
        &mut copies,
    );
    first_sum.extend_from_slice(&sum_out);
    first_min.extend_from_slice(&min_out);

    comm.barrier();
    let mut n_alloc = 0usize;
    for step in 1..=5 {
        n_alloc += count_allocs(|| {
            step_fn(
                &mut bufs,
                counted,
                step,
                &mut owned,
                &mut routed,
                &mut partial,
                &mut ones,
                &mut sum_out,
                &mut min_out,
                &mut copies,
            )
        });

        // Forward: every routed copy carries its owner's analytic payload.
        for (idx, p) in bufs.routed_points().iter().enumerate() {
            for m in 0..SEAM_STRIDE {
                let got = routed[idx * SEAM_STRIDE + m];
                let want = point_value(p.id, m, step);
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "[{label}] rank {rank}/{size} step {step} routed id={} m={m}",
                    p.id
                );
            }
        }
        // Reverse: sum of identical copies = value * copy count; min = value.
        for (k, p) in local_points.iter().enumerate() {
            for m in 0..SEAM_STRIDE {
                let i = k * SEAM_STRIDE + m;
                let v = point_value(p.id, m, step);
                assert!(copies[i] >= 1.0, "[{label}] id={} has no routed copy", p.id);
                assert_eq!(sum_out[i], v * copies[i], "[{label}] sum id={} m={m}", p.id);
                assert_eq!(
                    min_out[i].to_bits(),
                    v.to_bits(),
                    "[{label}] min id={}",
                    p.id
                );
                // Step-to-step: same routing, shifted payload.
                let shift = 0.25 * step as f64;
                assert_eq!(first_min[i] + shift, min_out[i]);
                assert_eq!(first_sum[i] + shift * copies[i], sum_out[i]);
            }
        }
    }
    assert_eq!(
        n_alloc, 0,
        "[{label}] rank {rank}/{size}: seam step loop allocated {n_alloc} times in 5 warm steps"
    );

    // Backend-only cost of the same steps, for the substrate finding: run the
    // step with the raw backend and subtract nothing (peri_cfd side is zero).
    comm.barrier();
    count_allocs(|| {
        step_fn(
            &mut bufs,
            comm,
            6,
            &mut owned,
            &mut routed,
            &mut partial,
            &mut ones,
            &mut sum_out,
            &mut min_out,
            &mut copies,
        )
    })
}

// ── 2/3. Porous halo batch (euler_porous / viscous_porous pattern) ───────────

/// Exactly the op-building pattern of `PorousEulerSoaBuffers` /
/// `ViscousPorousSoaBuffers` halo exchanges after this change.
fn halo_batch_recycled(
    mesh: &UniformMesh,
    comm: &dyn CommBackend,
    store: &mut SendRecvOpsStore,
    stride: usize,
    send_buf: &[f64],
    recv_buf: &mut [f64],
) {
    let plan = mesh.halo_plan();
    let mut ops: Vec<SendRecvOp<'_>> = store.take();
    let mut send_rest = send_buf;
    let mut recv_rest = recv_buf;
    for link in &plan.links {
        let s_len = link.send_cells.len() * stride;
        let r_len = link.recv_cells.len() * stride;
        let (s_seg, s_tail) = send_rest.split_at(s_len);
        let (r_seg, r_tail) = recv_rest.split_at_mut(r_len);
        send_rest = s_tail;
        recv_rest = r_tail;
        ops.push(SendRecvOp {
            dest: if s_len > 0 { link.rank } else { -1 },
            send_buf: s_seg,
            source: if r_len > 0 { link.rank } else { -1 },
            recv_buf: r_seg,
        });
    }
    comm.sendrecv_batch_f64_into(&mut ops);
    store.restore(ops);
}

/// The pre-change pattern (fresh `Vec` per call), as a sensitivity control.
fn halo_batch_fresh_vec(
    mesh: &UniformMesh,
    comm: &dyn CommBackend,
    stride: usize,
    send_buf: &[f64],
    recv_buf: &mut [f64],
) {
    let plan = mesh.halo_plan();
    let mut ops = Vec::with_capacity(plan.links.len());
    let mut send_rest = send_buf;
    let mut recv_rest = recv_buf;
    for link in &plan.links {
        let s_len = link.send_cells.len() * stride;
        let r_len = link.recv_cells.len() * stride;
        let (s_seg, s_tail) = send_rest.split_at(s_len);
        let (r_seg, r_tail) = recv_rest.split_at_mut(r_len);
        send_rest = s_tail;
        recv_rest = r_tail;
        ops.push(SendRecvOp {
            dest: if s_len > 0 { link.rank } else { -1 },
            send_buf: s_seg,
            source: if r_len > 0 { link.rank } else { -1 },
            recv_buf: r_seg,
        });
    }
    comm.sendrecv_batch_f64_into(&mut ops);
}

fn run_halo(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    mesh: &UniformMesh,
    stride: usize,
) -> (usize, usize, usize) {
    let rank = comm.rank();
    let size = comm.size();
    let plan = mesh.halo_plan();
    let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
    let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
    let mut send = vec![0.0; total_send * stride];
    let mut recv = vec![0.0; total_recv * stride];
    let mut cursor = 0;
    for link in &plan.links {
        for &c in &link.send_cells {
            let x = mesh.cell_centroid(c);
            for m in 0..stride {
                send[cursor + m] = cell_value(x, m);
            }
            cursor += stride;
        }
    }

    let mut store = SendRecvOpsStore::default();
    halo_batch_recycled(mesh, counted, &mut store, stride, &send, &mut recv); // warm-up
    comm.barrier();
    let n_alloc = count_allocs(|| {
        for _ in 0..5 {
            halo_batch_recycled(mesh, counted, &mut store, stride, &send, &mut recv);
        }
    });
    assert_eq!(
        n_alloc, 0,
        "rank {rank}/{size} stride {stride}: recycled halo batch allocated {n_alloc} times in 5 warm calls"
    );

    // Ghost cells across each rank cut hold the analytic value at their centroid.
    let mut rcursor = 0;
    for link in &plan.links {
        for &c in &link.recv_cells {
            let x = mesh.cell_centroid(c);
            for m in 0..stride {
                let want = cell_value(x, m);
                let got = recv[rcursor + m];
                assert!(
                    (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "rank {rank}/{size} stride {stride} ghost {c} m={m}: got {got}, want {want}"
                );
            }
            rcursor += stride;
        }
    }

    // Sensitivity control: the old fresh-Vec pattern allocates per call.
    halo_batch_fresh_vec(mesh, counted, stride, &send, &mut recv);
    comm.barrier();
    let n_old = count_allocs(|| {
        for _ in 0..5 {
            halo_batch_fresh_vec(mesh, counted, stride, &send, &mut recv);
        }
    });
    if !plan.links.is_empty() {
        assert!(
            n_old >= 5,
            "rank {rank}/{size}: counter insensitive, old pattern counted {n_old} allocs in 5 calls"
        );
    }

    // Backend-internal allocations of one raw batch (substrate finding).
    comm.barrier();
    let n_backend =
        count_allocs(|| halo_batch_recycled(mesh, comm, &mut store, stride, &send, &mut recv));
    (n_old, n_backend, plan.links.len())
}

#[test]
fn mpi_seam_and_porous_halo_sendrecv_ops_allocation_free_after_warmup() {
    let comm: &'static MpiCommBackend = Box::leak(Box::new(MpiCommBackend::new(get_mpi_world())));
    let counted = StaticUncounted(comm);
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = mesh_config();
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
    let backend_seam = run_seam_loop(comm, &counted, &sub_mesh, &global, &local_rr, "round_robin");
    let localized: Vec<PeriPoint> = if rank == 0 {
        all_pts.clone()
    } else {
        Vec::new()
    };
    let _ = run_seam_loop(
        comm,
        &counted,
        &sub_mesh,
        &global,
        &localized,
        "rank0_owns_all",
    );

    let mut halo_report = Vec::new();
    for stride in [3usize, 10, 4] {
        halo_report.push((stride, run_halo(comm, &counted, &sub_mesh, stride)));
    }

    let backend_seam_g = comm.all_reduce_sum_f64(backend_seam as f64);
    if rank == 0 {
        println!(
            "SEAM_OPS_REUSE np={size}: peri_cfd-side allocs after warm-up = 0 \
             (seam 5 steps x 2 layouts, halo 5 calls x strides 3/10/4)"
        );
        println!(
            "GRASS_FINDING np={size}: MpiCommBackend allocs in one seam step \
             (sync+forward+3 reverse), summed over ranks = {backend_seam_g}"
        );
        for (stride, (n_old, n_backend, n_links)) in &halo_report {
            println!(
                "HALO np={size} rank0 stride={stride} links={n_links}: old fresh-Vec pattern \
                 allocs/5 calls = {n_old}; recycled = 0; backend allocs per batch = {n_backend}"
            );
        }
    }

    grass_mpi::finalize_mpi();
}
