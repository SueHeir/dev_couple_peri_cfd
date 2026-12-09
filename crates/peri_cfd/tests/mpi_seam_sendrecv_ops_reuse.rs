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
//! 4. **Quasi-steady halo batches** (`peri_cfd::quasi_steady`): the production
//!    helper [`peri_cfd::mpi_util::halo_sendrecv_batch`] that both
//!    `QuasiSteadySoaBuffers` exchanges now call (Peclet-cutoff pressure halo,
//!    stride 1; Darcy pressure-smoother conductance halo, stride 3) makes zero
//!    allocations after warm-up, and ghost cells receive the analytic value.
//! 5. **Quasi-steady wiring**: a live `advance_subapp_quasi_steady` run with
//!    the Peclet cutoff and the partitioned pressure smoother switched on
//!    leaves the production `QuasiSteadySoaBuffers::halo_ops` store holding
//!    capacity for at least one op per halo link on every rank that has links,
//!    and that capacity is unchanged by further pseudo-time steps (the batches
//!    really go through the recycled store, and it does not regrow).
//! 6. **Sharpened LTNE heat exchange**
//!    (`compute_interphase_heat_exchange_mpi_with_config`) with
//!    `InterfaceSharpeningConfig::DISABLED`, `IMPERMEABLE_DEFAULT` and
//!    `CONJUGATE_IMPERMEABLE` on an oblique solid/gas interface: the point
//!    re-sync, thermal sync and heat exchange (including the extra `W_s` /
//!    `W_i` reduction, the `[mode, scale]` forward exchange and the
//!    surface-only interface mask) make zero allocations after one warm-up
//!    call, and repeated calls are bit-identical.
//! 7. **Sharpened MPI Darcy–Forchheimer drag**
//!    (`assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt`) with
//!    `phi_threshold` 0 and `IMPERMEABLE_DEFAULT` for every `DragIntegration`
//!    mode, on the same oblique interface: `sync_points` +
//!    `sync_permeability` + the assembly (the `RkStage::First` work of
//!    `darcy_forchheimer_source_mpi_system`, including the extra `W_s`
//!    reduction and `1/W_s` forward exchange) make zero allocations after one
//!    warm-up call; repeated calls are bit-identical; the drag pair balances;
//!    and a control asserts that sharpening changes the global drag.
//! 8. **Point re-sync check** (`resync_points_if_stale`, the body of
//!    `sync_unsynced_points_mpi_system`): static points cost one all-reduce
//!    and zero allocations per call; points under prescribed motion through a
//!    4-phase cycle (crossing rank cuts) are re-synced on every call with zero
//!    allocations after one warm-up cycle, and the recycled buffers route
//!    exactly as a fresh buffer does.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 <test-bin> --nocapture`

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend, SendRecvOp};
use grass_multi::{MultiAppExt, SubApps};
use peri_cfd::mpi_util::{halo_sendrecv_batch, SendRecvOpsStore};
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

// ── 6. Sharpened LTNE heat exchange ─────────────────────────────────────────

/// Oblique solid (`φ = 0.7`) / gas (`φ = 0.1`) interface crossing the rank cuts.
fn heat_eps(c: [f64; 3]) -> f64 {
    if c[0] + 0.3 * (c[1] - 0.4) + 0.1 * (c[2] - 0.2) < 0.53 {
        0.3
    } else {
        0.9
    }
}

/// Zero peri_cfd-side allocations per sharpened heat-exchange step after
/// warm-up, for each `InterfaceSharpeningConfig` preset. Returns the number of
/// points this rank sees with `h = 0` under surface-only exchange.
fn run_heat_sharpening_loop(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    local_points: &[PeriPoint],
) -> usize {
    let rank = comm.rank();
    let size = comm.size();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let eos = IdealGas::air();
    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 1.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };
    let n = sub_mesh.n_cells_total();
    let mut por = PorosityField::default();
    por.eps.resize(n, 1.0);
    por.phi.resize(n, 0.0);
    for c in 0..n {
        let e = heat_eps(sub_mesh.cell_centroid(c));
        por.eps[c] = e;
        por.phi[c] = 1.0 - e;
    }
    let state = CfdState {
        u: (0..n)
            .map(|c| {
                let x = sub_mesh.cell_centroid(c);
                let t = 400.0 + 80.0 * x[0] + 30.0 * (3.0 * x[1]).sin();
                let p = 101_325.0;
                eos.prim_to_cons(&PrimVar::new(p / (eos.r_gas * t), 3.0, -1.0, 0.5, p, t))
                    * por.eps[c]
            })
            .collect(),
        u0: Vec::new(),
        rhs: Vec::new(),
    };
    let th = PeriPointThermal {
        point_indices: (0..local_points.len()).collect(),
        temps: local_points
            .iter()
            .map(|p| 300.0 + 40.0 * p.pos[0] + (p.id % 7) as f64)
            .collect(),
    };

    let mut bufs = MpiCouplingBuffers::default();
    bufs.set_global_grid(global.clone());
    bufs.configure_subdomain(sub_mesh, global, pcfg);
    let mut heat = InterphaseHeatTransfer::default();
    let mut src = CfdEnergySourceField::default();
    let mut n_deep = 0usize;

    for (name, sharp) in [
        ("disabled", InterfaceSharpeningConfig::DISABLED),
        ("impermeable", InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT),
        ("conjugate", InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE),
    ] {
        let step = |bufs: &mut MpiCouplingBuffers,
                        heat: &mut InterphaseHeatTransfer,
                        src: &mut CfdEnergySourceField| {
            bufs.sync_points(counted, local_points);
            bufs.sync_thermal(counted, &th);
            compute_interphase_heat_exchange_mpi_with_config(
                sub_mesh, global, &state, &por, &eos, pcfg, &corr, sharp, counted, bufs, heat,
                src,
            );
        };
        // Warm-up (sizes the sharpening columns and the interface mask).
        step(&mut bufs, &mut heat, &mut src);
        let q_first = heat.q_watts.clone();
        let se_first = src.s_e.clone();
        comm.barrier();
        let mut n_alloc = 0usize;
        for _ in 0..5 {
            n_alloc += count_allocs(|| step(&mut bufs, &mut heat, &mut src));
            assert_eq!(heat.q_watts, q_first, "[heat/{name}] rank {rank}: repeat differs");
            assert_eq!(src.s_e, se_first, "[heat/{name}] rank {rank}: repeat differs");
        }
        assert_eq!(
            n_alloc, 0,
            "[heat/{name}] rank {rank}/{size}: sharpened heat exchange allocated {n_alloc} \
             times in 5 warm steps"
        );
        let pair = (src.total_s_e_watts + heat.total_q_watts).abs()
            / heat.total_q_watts.abs().max(1e-30);
        assert!(pair < 1e-12, "[heat/{name}] rank {rank}/{size}: pair_err={pair:.3e}");
        if name == "conjugate" {
            n_deep = heat.h_solid.iter().filter(|h| **h == 0.0).count();
        }
    }
    n_deep
}

// ── 7. Sharpened MPI Darcy–Forchheimer drag ─────────────────────────────────

/// Zero peri_cfd-side allocations per sharpened MPI drag step after warm-up,
/// for `phi_threshold` 0 (unsharpened) and `IMPERMEABLE_DEFAULT` (0.5) and every
/// `DragIntegration` mode, on the oblique `heat_eps` interface (so `W_s,p` is
/// reduced across the rank cuts). Each step is what
/// `darcy_forchheimer_source_mpi_system` does on `RkStage::First`:
/// `sync_points` + `sync_permeability` + the sharpened assembly. Repeated
/// calls from the same input state are bit-identical. Returns the relative
/// difference of the global explicit drag total between sharpened and
/// unsharpened runs (a control that the fixture really sharpens).
fn run_drag_sharpening_loop(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    local_points: &[PeriPoint],
) -> f64 {
    let rank = comm.rank();
    let size = comm.size();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let eos = IdealGas::air();
    let n = sub_mesh.n_cells_total();
    let mut por = PorosityField::default();
    por.eps.resize(n, 1.0);
    por.phi.resize(n, 0.0);
    for c in 0..n {
        let e = heat_eps(sub_mesh.cell_centroid(c));
        por.eps[c] = e;
        por.phi[c] = 1.0 - e;
    }
    let u0: Vec<ConsVar> = (0..n)
        .map(|c| {
            let x = sub_mesh.cell_centroid(c);
            let t = 400.0 + 80.0 * x[0];
            let p = 101_325.0 + 900.0 * (1.0 - x[0]) + 300.0 * (3.0 * x[1]).sin();
            eos.prim_to_cons(&PrimVar::new(p / (eos.r_gas * t), 3.0, -1.0, 0.5, p, t))
                * por.eps[c]
        })
        .collect();
    let rhs0: Vec<ConsVar> = (0..n)
        .map(|c| {
            let x = sub_mesh.cell_centroid(c);
            ConsVar::new(0.1 * x[0], 20.0 * x[1], -15.0 * x[0], 5.0 * x[2], 90.0 * x[0])
        })
        .collect();
    let mut state = CfdState {
        u: u0.clone(),
        u0: vec![ConsVar::ZERO; n],
        rhs: rhs0.clone(),
    };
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
    let perm = PointPermeability::per_point(
        local_points
            .iter()
            .map(|p| palette[(p.id % 3) as usize].clone())
            .collect(),
    );

    let mut bufs = MpiCouplingBuffers::default();
    bufs.set_global_grid(global.clone());
    bufs.configure_subdomain(sub_mesh, global, pcfg);
    let mut forces: Vec<PointForce> = Vec::new();
    let dt = 3e-5;
    let mut explicit_totals: Vec<[f64; 3]> = Vec::new();

    for (sname, phi_th) in [
        ("unsharpened", 0.0),
        ("impermeable", InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT.phi_threshold),
    ] {
        for integration in [
            DragIntegration::Explicit,
            DragIntegration::PointImplicit,
            DragIntegration::CellExactPointImplicit,
        ] {
            let label = format!("drag/{sname}/{integration:?}");
            let dcfg = DragConfig {
                viscosity: 1.85e-5,
                include_pressure_grad: true,
                include_drag_work: true,
                stage_weights: StageWeightScheme::TvdRk3,
                phi_min: 1e-12,
                integration,
            };
            let step = |bufs: &mut MpiCouplingBuffers,
                        state: &mut CfdState,
                        forces: &mut Vec<PointForce>|
             -> DragExchangeTotals {
                state.u.copy_from_slice(&u0);
                state.rhs.copy_from_slice(&rhs0);
                bufs.sync_points(counted, local_points);
                bufs.sync_permeability(counted, &perm);
                assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt(
                    sub_mesh, global, state, &por, &eos, &perm, pcfg, dcfg, dt, phi_th, counted,
                    bufs, forces,
                )
            };
            // Warm-up (sizes the W_s column, gamma scratch and force list).
            let t_first = step(&mut bufs, &mut state, &mut forces);
            let f_first: Vec<([f64; 3], [f64; 3])> =
                forces.iter().map(|f| (f.drag, f.pressure_grad)).collect();
            let rhs_first = state.rhs.clone();
            comm.barrier();
            let mut n_alloc = 0usize;
            for _ in 0..5 {
                let mut t = None;
                n_alloc += count_allocs(|| t = Some(step(&mut bufs, &mut state, &mut forces)));
                let t = t.unwrap();
                assert_eq!(t.pd_drag_force, t_first.pd_drag_force, "[{label}] rank {rank}");
                assert_eq!(t.cfd_drag_sink, t_first.cfd_drag_sink, "[{label}] rank {rank}");
                assert_eq!(forces.len(), f_first.len(), "[{label}] rank {rank}");
                for (f, (d, g)) in forces.iter().zip(f_first.iter()) {
                    assert_eq!(f.drag, *d, "[{label}] rank {rank}: repeat drag differs");
                    assert_eq!(f.pressure_grad, *g, "[{label}] rank {rank}: repeat grad differs");
                }
                for (a, b) in state.rhs.iter().zip(rhs_first.iter()) {
                    assert_eq!(
                        [a.rho, a.rho_u, a.rho_v, a.rho_w, a.rho_e],
                        [b.rho, b.rho_u, b.rho_v, b.rho_w, b.rho_e],
                        "[{label}] rank {rank}: repeat rhs differs"
                    );
                }
            }
            assert_eq!(
                n_alloc, 0,
                "[{label}] rank {rank}/{size}: sharpened MPI drag allocated {n_alloc} times \
                 in 5 warm steps"
            );
            let pair = ((t_first.cfd_drag_sink[0] + t_first.pd_drag_force[0]).powi(2)
                + (t_first.cfd_drag_sink[1] + t_first.pd_drag_force[1]).powi(2)
                + (t_first.cfd_drag_sink[2] + t_first.pd_drag_force[2]).powi(2))
            .sqrt()
                / (t_first.pd_drag_force[0].powi(2)
                    + t_first.pd_drag_force[1].powi(2)
                    + t_first.pd_drag_force[2].powi(2))
                .sqrt()
                .max(1e-30);
            assert!(pair < 1e-12, "[{label}] rank {rank}/{size}: pair_err={pair:.3e}");
            if integration == DragIntegration::Explicit {
                explicit_totals.push(t_first.pd_drag_force);
            }
        }
    }
    let (a, b) = (explicit_totals[0], explicit_totals[1]);
    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    d / (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-30)
}

// ── 8. Point re-sync check (`sync_unsynced_points_mpi_system` body) ─────────

/// Prescribed motion of `base` at phase `n` of a 4-phase cycle: displacements
/// of up to 0.09 in x (more than one cell, 1/16) and 0.07 in y, so points cross
/// the rank cuts and change their routed copies from phase to phase.
fn cycle_points(base: &[PeriPoint], n: usize) -> Vec<PeriPoint> {
    let t = std::f64::consts::FRAC_PI_2 * n as f64;
    base.iter()
        .map(|p| {
            let ph = 0.37 * p.id as f64;
            PeriPoint {
                pos: [
                    (p.pos[0] + 0.09 * (t + ph).sin()).clamp(0.02, 0.98),
                    (p.pos[1] + 0.07 * (t + ph).cos()).clamp(0.02, 0.78),
                    p.pos[2],
                ],
                vel: [(t + ph).cos(), -(t + ph).sin(), 0.0],
                ..*p
            }
        })
        .collect()
}

/// `resync_points_if_stale` (the body of `sync_unsynced_points_mpi_system`):
/// (a) static points: after the first sync, every call agrees "not stale",
/// re-syncs nothing and allocates nothing; (b) prescribed motion through a
/// 4-phase cycle: after one warm-up cycle, every call re-syncs, allocates
/// nothing, and leaves exactly the routed set a fresh buffer gets for the same
/// points. Returns the number of routed-count changes this rank saw over the
/// counted cycles (the motion really re-routes).
fn run_resync_loop(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    sub_mesh: &UniformMesh,
    cfg_mesh: &UniformMeshConfig,
    local_points: &[PeriPoint],
) -> usize {
    let rank = comm.rank();
    let size = comm.size();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let mut bufs = MpiCouplingBuffers::default();

    // (a) Static points.
    assert!(resync_points_if_stale(sub_mesh, Some(cfg_mesh), local_points, pcfg, counted, &mut bufs));
    comm.barrier();
    let mut n_alloc = 0usize;
    for _ in 0..5 {
        let mut r = true;
        n_alloc += count_allocs(|| {
            r = resync_points_if_stale(sub_mesh, Some(cfg_mesh), local_points, pcfg, counted, &mut bufs)
        });
        assert!(!r, "rank {rank}/{size}: static points reported stale");
    }
    assert_eq!(
        n_alloc, 0,
        "[resync/static] rank {rank}/{size}: re-sync check allocated {n_alloc} times in 5 calls"
    );

    // (b) Prescribed motion.
    let phases: Vec<Vec<PeriPoint>> = (0..4).map(|n| cycle_points(local_points, n)).collect();
    for ph in &phases {
        assert!(resync_points_if_stale(sub_mesh, Some(cfg_mesh), ph, pcfg, counted, &mut bufs));
    }
    comm.barrier();
    let mut n_alloc = 0usize;
    let mut n_changes = 0usize;
    let mut last_routed = bufs.routed_point_count();
    for step in 0..8 {
        let ph = &phases[step % 4];
        let mut r = false;
        n_alloc += count_allocs(|| {
            r = resync_points_if_stale(sub_mesh, Some(cfg_mesh), ph, pcfg, counted, &mut bufs)
        });
        assert!(r, "rank {rank}/{size} step {step}: moved points not re-synced");
        assert_eq!(bufs.local_points(), ph.as_slice());
        let mut fresh = MpiCouplingBuffers::default();
        assert!(resync_points_if_stale(sub_mesh, Some(cfg_mesh), ph, pcfg, comm, &mut fresh));
        assert_eq!(
            bufs.routed_points(),
            fresh.routed_points(),
            "rank {rank}/{size} step {step}: recycled re-sync routes differently from a fresh one"
        );
        if bufs.routed_point_count() != last_routed {
            n_changes += 1;
            last_routed = bufs.routed_point_count();
        }
    }
    assert_eq!(
        n_alloc, 0,
        "[resync/moving] rank {rank}/{size}: re-sync of moving points allocated {n_alloc} \
         times in 8 warm calls"
    );
    n_changes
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

// ── 4. Quasi-steady halo batches (production helper) ─────────────────────────

/// Zero-allocation check of the production [`halo_sendrecv_batch`] at the two
/// strides `peri_cfd::quasi_steady` uses. Returns the link count.
fn run_quasi_steady_halo(
    comm: &MpiCommBackend,
    counted: &StaticUncounted,
    mesh: &UniformMesh,
    stride: usize,
) -> usize {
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
    halo_sendrecv_batch(counted, &plan.links, &mut store, stride, &send, &mut recv); // warm-up
    comm.barrier();
    let n_alloc = count_allocs(|| {
        for _ in 0..5 {
            halo_sendrecv_batch(counted, &plan.links, &mut store, stride, &send, &mut recv);
        }
    });
    assert_eq!(
        n_alloc, 0,
        "rank {rank}/{size} stride {stride}: quasi-steady halo_sendrecv_batch allocated \
         {n_alloc} times in 5 warm calls"
    );
    assert!(store.capacity() >= plan.links.len());

    let mut rcursor = 0;
    for link in &plan.links {
        for &c in &link.recv_cells {
            let x = mesh.cell_centroid(c);
            for m in 0..stride {
                let want = cell_value(x, m);
                let got = recv[rcursor + m];
                assert!(
                    (got - want).abs() <= 1e-14 * want.abs().max(1.0),
                    "rank {rank}/{size} qs stride {stride} ghost {c} m={m}: got {got}, want {want}"
                );
            }
            rcursor += stride;
        }
    }
    plan.links.len()
}

// ── 5. Quasi-steady wiring: live advance through the production systems ──────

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

/// Production `QuasiSteadySoaBuffers::halo_ops` capacity and the rank's halo
/// link count.
fn quasi_steady_store_state(parent: &App) -> (usize, usize) {
    let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
    let subs_b = subs_cell.borrow();
    let subs = subs_b.downcast_ref::<SubApps>().unwrap();
    let part = subs.find("cfd").unwrap();
    let bufs_c = part
        .resource_cell(TypeId::of::<QuasiSteadySoaBuffers>())
        .unwrap();
    let bufs_b = bufs_c.borrow();
    let bufs = bufs_b.downcast_ref::<QuasiSteadySoaBuffers>().unwrap();
    let mesh_c = part.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
    let mesh_b = mesh_c.borrow();
    let mesh = mesh_b.downcast_ref::<UniformMesh>().unwrap();
    (bufs.halo_ops.capacity(), mesh.halo_plan().links.len())
}

/// Returns `(links, store capacity)` on this rank after a live quasi-steady run.
fn run_quasi_steady_wiring(comm: &MpiCommBackend) -> (usize, usize) {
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

    let cfg = QuasiSteadyConfig {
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
        max_substeps: 20,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-12,
        abs_residual_tol: 1e-14,
        state_change_tol: 1e-14,
        ..Default::default()
    };

    let mut parent = build_quasi_steady_app(cfg_mesh.clone(), local_pts, k);
    configure_quasi_steady_grid(&mut parent, &cfg_mesh, comm);
    let advance = |parent: &mut App| {
        let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let mut subs_b = subs_cell.borrow_mut();
        let subs = subs_b.downcast_mut::<SubApps>().unwrap();
        advance_subapp_quasi_steady(subs, "cfd", 1.0, &cfg)
    };
    let rep1 = advance(&mut parent);
    assert!(!rep1.diverged, "rank {rank}/{size} quasi-steady wiring run diverged: {rep1:?}");
    let (cap1, links) = quasi_steady_store_state(&parent);
    let rep2 = advance(&mut parent);
    assert!(!rep2.diverged, "rank {rank}/{size} quasi-steady wiring run diverged: {rep2:?}");
    let (cap2, _) = quasi_steady_store_state(&parent);

    if links > 0 {
        assert!(
            cap1 >= links,
            "rank {rank}/{size}: QuasiSteadySoaBuffers::halo_ops capacity {cap1} < {links} \
             links, so the quasi-steady halo batches did not go through the recycled store"
        );
    } else {
        assert_eq!(cap1, 0, "rank {rank}/{size}: no links, store should be untouched");
    }
    assert_eq!(
        cap1, cap2,
        "rank {rank}/{size}: QuasiSteadySoaBuffers::halo_ops regrew across a second advance"
    );
    (links, cap2)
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

    let mut qs_links = 0usize;
    for stride in [1usize, 3] {
        qs_links = run_quasi_steady_halo(comm, &counted, &sub_mesh, stride);
    }
    let (wire_links, wire_cap) = run_quasi_steady_wiring(comm);
    let heat_deep = run_heat_sharpening_loop(comm, &counted, &sub_mesh, &global, &local_rr);
    let heat_deep_g = comm.all_reduce_sum_f64(heat_deep as f64);
    let drag_sharpen_effect =
        run_drag_sharpening_loop(comm, &counted, &sub_mesh, &global, &local_rr);
    assert!(
        drag_sharpen_effect > 1e-3,
        "np={size}: sharpening does not change the MPI drag ({drag_sharpen_effect:.3e}); \
         the drag fixture does not exercise sharpening"
    );
    let resync_changes = run_resync_loop(comm, &counted, &sub_mesh, &cfg_mesh, &local_rr);
    let resync_changes_g = comm.all_reduce_sum_f64(resync_changes as f64);
    // With one rank every point is routed to it, so the routed set cannot
    // change; the per-call "re-synced" assertion still runs there.
    if size > 1 {
        assert!(
            resync_changes_g >= 1.0,
            "np={size}: prescribed motion never changed a routed set; the re-sync check is \
             not exercised"
        );
    }
    assert!(
        heat_deep_g >= 1.0,
        "np={size}: surface-only heat fixture has no deep-interior solid point"
    );
    let ranks_with_links = comm.all_reduce_sum_f64(if wire_links > 0 { 1.0 } else { 0.0 });
    if size > 1 {
        assert!(
            ranks_with_links >= 1.0,
            "np={size}: no rank had a halo link in the quasi-steady wiring run"
        );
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
        println!(
            "QUASI_STEADY_OPS_REUSE np={size}: peri_cfd-side allocs after warm-up = 0 \
             (halo_sendrecv_batch 5 calls x strides 1/3, rank0 links={qs_links}); \
             live advance rank0 links={wire_links} halo_ops capacity={wire_cap} \
             (stable over a second advance); ranks with links={ranks_with_links}"
        );
        println!(
            "HEAT_SHARPEN_ALLOC np={size}: peri_cfd-side allocs after warm-up = 0 \
             (sync_points+sync_thermal+heat exchange, 5 calls x DISABLED/IMPERMEABLE_DEFAULT/\
             CONJUGATE_IMPERMEABLE); surface-only deep-interior points = {heat_deep_g}"
        );
        println!(
            "DRAG_SHARPEN_ALLOC np={size}: peri_cfd-side allocs after warm-up = 0 \
             (sync_points+sync_permeability+sharpened drag, 5 calls x phi_th 0/0.5 x \
             Explicit/PointImplicit/CellExactPointImplicit); sharpened-vs-unsharpened \
             explicit drag rel diff = {drag_sharpen_effect:.3e}"
        );
        println!(
            "RESYNC_ALLOC np={size}: peri_cfd-side allocs after warm-up = 0 \
             (static: 5 not-stale checks; moving: 8 re-syncs over a 4-phase cycle); \
             routed-count changes summed over ranks = {resync_changes_g}"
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
