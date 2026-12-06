//! Lightweight MPI communicator handle with transparent serial fallback.
//!
//! [`CommHandle`] wraps [`grass_mpi::MpiCommBackend`] when `peri_cfd` is built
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
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_handle_metadata_and_lifecycle() {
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
        let comm = CommHandle::serial();
        for &v in &[0.0_f64, 1.0, -42.5, 3.125e-12, 1.0e18, -1.0e18, f64::MIN, f64::MAX] {
            assert_eq!(comm.all_reduce_sum(v), v, "sum mismatch for {v}");
            assert_eq!(comm.all_reduce_min(v), v, "min mismatch for {v}");
            assert_eq!(comm.all_reduce_max(v), v, "max mismatch for {v}");
        }
    }

    #[test]
    fn serial_all_reduce_vec3_identity() {
        let comm = CommHandle::serial();
        let v = [-1.25, 0.0, 9.75e4];
        assert_eq!(comm.all_reduce_vec3(v), v);
    }

    #[cfg(not(feature = "mpi-routing"))]
    #[test]
    fn non_mpi_new_and_default_match_serial() {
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
}
