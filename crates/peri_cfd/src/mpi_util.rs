//! Lightweight MPI communicator handle with transparent serial fallback.
//!
//! [`CommHandle`] wraps `grass_mpi::MpiCommBackend` when `peri_cfd` is built
//! with `--features mpi-routing` and transparently falls back to a single-rank
//! pass-through communicator (`rank == 0`, `size == 1`) when built without MPI.
//!
//! This allows coupled drivers, verification benchmarks, and diagnostic
//! reductions (`all_reduce_sum`, `all_reduce_min`, `all_reduce_max`,
//! `all_reduce_vec3`, `barrier`) to compile and run identically in both serial
//! and MPI builds without duplicating `#[cfg(feature = "mpi-routing")]`
//! boilerplate.

use field_core::Vec3;

#[cfg(feature = "mpi-routing")]
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend, SendRecvOp};

/// Communicator handle for serial and MPI-routed `peri_cfd` drivers.
///
/// Construct with [`CommHandle::new`] for live runs (which attaches to
/// `MPI_COMM_WORLD` when `feature = "mpi-routing"` is enabled, or acts as a
/// single-rank communicator otherwise), or [`CommHandle::serial`] for
/// explicitly single-rank tests.
pub struct CommHandle {
    rank: i32,
    size: i32,
    #[cfg(feature = "mpi-routing")]
    inner: Option<MpiCommBackend>,
}

impl Default for CommHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl CommHandle {
    /// Create a communicator handle for the current process.
    ///
    /// When compiled with `--features mpi-routing`, attaches to
    /// `grass_mpi::get_mpi_world()`. Otherwise returns a single-rank serial
    /// handle (`rank = 0`, `size = 1`).
    pub fn new() -> Self {
        #[cfg(feature = "mpi-routing")]
        {
            let inner = MpiCommBackend::new(get_mpi_world());
            let rank = inner.rank();
            let size = inner.size();
            Self {
                rank,
                size,
                inner: Some(inner),
            }
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            Self::serial()
        }
    }

    /// Create an explicitly single-rank serial handle (`rank = 0`, `size = 1`)
    /// without touching MPI state, even when `--features mpi-routing` is
    /// enabled.
    pub fn serial() -> Self {
        Self {
            rank: 0,
            size: 1,
            #[cfg(feature = "mpi-routing")]
            inner: None,
        }
    }

    /// MPI rank of this process (`0` in serial builds or on a [`Self::serial`]
    /// handle).
    #[inline]
    pub fn rank(&self) -> i32 {
        self.rank
    }

    /// Total number of ranks in the communicator (`1` in serial builds or on a
    /// [`Self::serial`] handle).
    #[inline]
    pub fn size(&self) -> i32 {
        self.size
    }

    /// Returns `true` on rank `0`.
    #[inline]
    pub fn is_root(&self) -> bool {
        self.rank == 0
    }

    /// Global sum reduction of a scalar `f64` across all ranks.
    #[inline]
    pub fn all_reduce_sum(&self, v: f64) -> f64 {
        #[cfg(feature = "mpi-routing")]
        if let Some(ref inner) = self.inner {
            return inner.all_reduce_sum_f64(v);
        }
        v
    }

    /// Global minimum reduction of a scalar `f64` across all ranks.
    #[inline]
    pub fn all_reduce_min(&self, v: f64) -> f64 {
        #[cfg(feature = "mpi-routing")]
        if let Some(ref inner) = self.inner {
            return inner.all_reduce_min_f64(v);
        }
        v
    }

    /// Global maximum reduction of a scalar `f64` across all ranks.
    ///
    /// Implemented via `-all_reduce_min(-v)` so it works directly on top of
    /// `grass_mpi::CommBackend` with exact IEEE-754 sign-bit negation.
    #[inline]
    pub fn all_reduce_max(&self, v: f64) -> f64 {
        -self.all_reduce_min(-v)
    }

    /// Componentwise global sum reduction of a 3-vector across all ranks.
    #[inline]
    pub fn all_reduce_vec3(&self, v: Vec3) -> Vec3 {
        [
            self.all_reduce_sum(v[0]),
            self.all_reduce_sum(v[1]),
            self.all_reduce_sum(v[2]),
        ]
    }

    /// Synchronize all ranks at an MPI barrier (no-op on serial handles).
    #[inline]
    pub fn barrier(&self) {
        #[cfg(feature = "mpi-routing")]
        if let Some(ref inner) = self.inner {
            inner.barrier();
        }
    }

    /// Borrow the underlying [`MpiCommBackend`] when this handle is MPI-backed.
    ///
    /// # Panics
    /// Panics if called on a handle constructed via [`CommHandle::serial`].
    #[cfg(feature = "mpi-routing")]
    #[inline]
    pub fn backend(&self) -> &MpiCommBackend {
        self.inner
            .as_ref()
            .expect("CommHandle::backend requires an MPI-backed handle from CommHandle::new()")
    }

    /// Borrow the underlying [`MpiCommBackend`], or `None` if this handle was
    /// constructed via [`CommHandle::serial`].
    #[cfg(feature = "mpi-routing")]
    #[inline]
    pub fn try_backend(&self) -> Option<&MpiCommBackend> {
        self.inner.as_ref()
    }

    /// Drop this handle and finalize MPI if it is MPI-backed (no-op on serial
    /// handles).
    pub fn finalize(self) {
        #[cfg(feature = "mpi-routing")]
        {
            let is_mpi = self.inner.is_some();
            drop(self);
            if is_mpi {
                grass_mpi::finalize_mpi();
            }
        }
    }
}

/// Serialise library unit tests that touch process-global communicator state.
///
/// The default libtest runner executes `#[test]` functions on parallel threads
/// within one process. Under `--features mpi-routing`, any test that builds a
/// SOIL sub-App with `CommunicationPlugin` calls `grass_mpi::get_mpi_world()`
/// (lazily `MPI_Init`) and then issues collectives (`NeighborPlugin`'s
/// `all_reduce_min_f64`). MPI is initialised at the default thread level, so a
/// second thread entering `MPI_Init` while another issues `MPI_Allreduce` is
/// undefined behaviour; in practice it aborts intermittently with
/// `MPI_ERR_OP: the reduction operation MPI_MIN is not defined on the
/// MPI_DOUBLE datatype` or a glibc `free(): invalid size`.
///
/// Every unit test that constructs a [`CommHandle`] or an App with an
/// MPI-backed communicator must hold this guard for its whole body. The lock
/// is poison-tolerant so one failing test does not cascade into unrelated
/// `PoisonError` failures.
#[cfg(test)]
pub(crate) fn mpi_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static MPI_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    MPI_TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Reusable, lifetime-erased storage for a batch of `grass_mpi::SendRecvOp`s.
///
/// Every sparse peer exchange in this crate (seam forward exchange and reverse
/// reductions, porous-solver halo exchanges) builds a short per-peer op list
/// that borrows step-local send/receive slices, so the list cannot simply live
/// in a struct field with a concrete lifetime. This store keeps only the list's
/// heap capacity between calls: [`Self::take`] hands out an empty `Vec` with
/// any caller lifetime, and [`Self::restore`] clears it and stashes the buffer
/// again. After the first call has sized it, building the op list performs no
/// heap allocation.
///
/// Lifetime erasure is done without `unsafe`: the vector is cleared, and the
/// standard library's in-place `collect` reuses the existing buffer because
/// source and target element types differ only by lifetime (same size and
/// alignment), so the `map` closure never runs.
///
/// The store is always empty between calls; cloning yields an empty store
/// (capacity is a cache, not state).
///
/// ```ignore
/// let mut ops: Vec<SendRecvOp<'_>> = store.take();
/// for link in links { ops.push(SendRecvOp { /* borrowed slices */ }); }
/// comm.sendrecv_batch_f64_into(&mut ops);
/// store.restore(ops);
/// ```
///
/// Only the op list is recycled; the communicator backend may still allocate
/// inside `sendrecv_batch_f64_into` (the rsmpi request collection does).
#[cfg(feature = "mpi-routing")]
#[derive(Default)]
pub struct SendRecvOpsStore(Vec<SendRecvOp<'static>>);

#[cfg(feature = "mpi-routing")]
impl SendRecvOpsStore {
    /// Take the (empty) op list, retaining its capacity, re-borrowed at the
    /// caller's lifetime.
    #[inline]
    pub fn take<'a>(&mut self) -> Vec<SendRecvOp<'a>> {
        recycle_send_recv_ops(std::mem::take(&mut self.0))
    }

    /// Clear `ops` and keep its heap buffer for the next [`Self::take`].
    #[inline]
    pub fn restore(&mut self, ops: Vec<SendRecvOp<'_>>) {
        self.0 = recycle_send_recv_ops(ops);
    }

    /// Retained op-list capacity (diagnostics and tests).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.0.capacity()
    }
}

#[cfg(feature = "mpi-routing")]
impl Clone for SendRecvOpsStore {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[cfg(feature = "mpi-routing")]
impl std::fmt::Debug for SendRecvOpsStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SendRecvOpsStore")
            .field("capacity", &self.0.capacity())
            .finish()
    }
}

/// One batched sparse halo exchange over `links`, with the op list built on
/// recycled storage (`store`), so it performs no heap allocation on the
/// `peri_cfd` side once `store` has been sized by a first call.
///
/// `send` holds every link's packed send cells back to back (in link order,
/// `stride` values per cell); `recv` receives every link's ghost cells the
/// same way. A link with no send (receive) cells posts `dest` (`source`)
/// `-1`, i.e. no message in that direction. The op list, its order and the
/// buffers it points at are exactly those of the former per-call
/// `Vec::with_capacity(links.len())` pattern, so results are bitwise
/// unchanged; only the op list's heap buffer is reused.
///
/// # Panics
/// If `send` / `recv` are shorter than the links require.
#[cfg(feature = "mpi-routing")]
pub fn halo_sendrecv_batch(
    comm: &dyn CommBackend,
    links: &[field_core::HaloLink],
    store: &mut SendRecvOpsStore,
    stride: usize,
    send: &[f64],
    recv: &mut [f64],
) {
    let mut ops: Vec<SendRecvOp<'_>> = store.take();
    let mut send_rest = send;
    let mut recv_rest = recv;
    for link in links {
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

/// Recycle the heap allocation of a `SendRecvOp` vector across borrow
/// lifetimes (clears it first; see [`SendRecvOpsStore`]).
#[cfg(feature = "mpi-routing")]
fn recycle_send_recv_ops<'a, 'b>(mut ops: Vec<SendRecvOp<'a>>) -> Vec<SendRecvOp<'b>> {
    ops.clear();
    ops.into_iter()
        .map(|_| -> SendRecvOp<'b> { unreachable!("ops vector was cleared") })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_handle_metadata_and_lifecycle() {
        let _mpi = mpi_test_guard();
        let comm = CommHandle::serial();
        assert_eq!(comm.rank(), 0);
        assert_eq!(comm.size(), 1);
        assert!(comm.is_root());
        #[cfg(feature = "mpi-routing")]
        assert!(comm.try_backend().is_none());
        comm.barrier();
        comm.finalize();
    }

    #[test]
    fn serial_all_reduce_sum_min_max_identity() {
        let _mpi = mpi_test_guard();
        let comm = CommHandle::serial();
        for &v in &[0.0_f64, 1.0, -42.5, 3.125e-12, 1.0e18, -1.0e18, f64::MIN, f64::MAX] {
            assert_eq!(comm.all_reduce_sum(v), v, "sum mismatch for {v}");
            assert_eq!(comm.all_reduce_min(v), v, "min mismatch for {v}");
            assert_eq!(comm.all_reduce_max(v), v, "max mismatch for {v}");
        }
    }

    #[test]
    fn serial_all_reduce_vec3_identity() {
        let _mpi = mpi_test_guard();
        let comm = CommHandle::serial();
        let v = [-1.25, 0.0, 9.75e4];
        assert_eq!(comm.all_reduce_vec3(v), v);
    }

    #[cfg(not(feature = "mpi-routing"))]
    #[test]
    fn non_mpi_new_and_default_match_serial() {
        let _mpi = mpi_test_guard();
        let c1 = CommHandle::new();
        let c2 = CommHandle::default();
        assert_eq!(c1.rank(), 0);
        assert_eq!(c1.size(), 1);
        assert!(c1.is_root());
        assert_eq!(c2.rank(), 0);
        assert_eq!(c2.size(), 1);
        assert_eq!(c1.all_reduce_sum(2.5), 2.5);
        assert_eq!(c1.all_reduce_min(-3.5), -3.5);
        assert_eq!(c1.all_reduce_max(7.25), 7.25);
        assert_eq!(c1.all_reduce_vec3([1.0, -2.0, 3.0]), [1.0, -2.0, 3.0]);
        c1.barrier();
        c1.finalize();
    }

    #[cfg(feature = "mpi-routing")]
    #[test]
    fn send_recv_ops_store_retains_capacity_across_lifetimes() {
        let mut store = SendRecvOpsStore::default();
        let ptr_after_first;
        {
            let send = vec![1.0_f64; 4];
            let mut recv = vec![0.0_f64; 4];
            let mut ops = store.take();
            ops.reserve(8);
            ops.push(SendRecvOp {
                dest: 1,
                send_buf: &send,
                source: 1,
                recv_buf: &mut recv,
            });
            ptr_after_first = ops.as_ptr() as usize;
            store.restore(ops);
        }
        let cap = store.capacity();
        assert!(cap >= 8, "capacity must be retained, got {cap}");
        // A second borrow scope gets the very same heap buffer back.
        let send = vec![2.0_f64; 2];
        let mut recv = vec![0.0_f64; 2];
        let mut ops = store.take();
        assert!(ops.is_empty());
        assert_eq!(ops.capacity(), cap);
        assert_eq!(ops.as_ptr() as usize, ptr_after_first);
        ops.push(SendRecvOp {
            dest: -1,
            send_buf: &send,
            source: -1,
            recv_buf: &mut recv,
        });
        store.restore(ops);
        assert_eq!(store.capacity(), cap);
        // Clones start empty.
        assert_eq!(store.clone().capacity(), 0);
    }
}
