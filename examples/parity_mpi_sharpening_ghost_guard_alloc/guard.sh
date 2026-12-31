#!/bin/bash
# usage: guard.sh <outdir>   (run from the worktree root)
# Ghost-layer guard tests, debug profile (debug_assert live) and release
# profile (debug_assert compiled out, build-time checks still fire).
OUT=$1; mkdir -p "$OUT"; SUM=$OUT/SUMMARY.txt
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
cargo test -p peri_cfd --features mpi-routing --test mpi_surface_only_ghost_guard > $OUT/guard_debug.log 2>&1
echo "GUARD_DEBUG rc=$? $(grep -E '^test result:' $OUT/guard_debug.log)" >> $SUM
cargo test --release -p peri_cfd --features mpi-routing --test mpi_surface_only_ghost_guard > $OUT/guard_release.log 2>&1
echo "GUARD_RELEASE rc=$? $(grep -E '^test result:' $OUT/guard_release.log)" >> $SUM
grep -hE "^test " $OUT/guard_debug.log $OUT/guard_release.log >> $SUM
echo DONE >> $SUM
