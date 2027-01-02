//! Shared by the test programs.

use std::sync::{Mutex, MutexGuard};

/// With `--features mpi-routing`, lets one test of a program run at a time.
///
/// An `App` then calls MPI, and MPI is started for calls from one thread at a time. The tests of a
/// program run in parallel threads, and without the lock some runs die with `free(): invalid size`
/// or an invalid operation in `MPI_Allreduce`. Without the feature there is nothing to lock.
///
/// Take it first in every test, `let _mpi = mpi_test_guard();`, so that it is released last. A
/// failed test does not fail the others. `.github/scripts/check_mpi_test_lock.py` looks for it.
pub fn mpi_test_guard() -> Option<MutexGuard<'static, ()>> {
    static LOCK: Mutex<()> = Mutex::new(());
    cfg!(feature = "mpi-routing")
        .then(|| LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner()))
}
