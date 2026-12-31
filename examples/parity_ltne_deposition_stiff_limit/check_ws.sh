#!/bin/bash
# usage: check_ws.sh <outdir>   (run from the worktree root)
# Workspace tests and clippy gates, with and without peri_cfd's mpi-routing feature.
OUT=$1; mkdir -p "$OUT"; SUM=$OUT/SUMMARY.txt
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
cargo test --workspace --release > $OUT/test_ws.log 2>&1; echo "TEST_WORKSPACE rc=$?" >> $SUM
grep -E "^test result:" $OUT/test_ws.log | awk '{p+=$4; f+=$6; i+=$8} END {print "  passed="p" failed="f" ignored="i}' >> $SUM
cargo clippy --workspace --all-targets -- -D warnings > $OUT/clippy_ws.log 2>&1; echo "CLIPPY_WORKSPACE rc=$?" >> $SUM
cargo clippy -p peri_cfd --features mpi-routing --all-targets -- -D warnings > $OUT/clippy_mpi.log 2>&1; echo "CLIPPY_PERI_CFD_MPI_ROUTING rc=$?" >> $SUM
echo DONE >> $SUM
