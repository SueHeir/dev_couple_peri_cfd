#!/bin/bash
# usage: run_f3.sh <outdir> <schumann|mpi_ltne>   (run from the worktree root)
# Re-runs an F3 LTNE gate with its committed, unchanged pass bands.
OUT=$1; GATE=$2; mkdir -p "$OUT"; SUM=$OUT/SUMMARY_$GATE.txt
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
PY=${BENCH_PYTHON:-python3}
if ! $PY -c 'import matplotlib, numpy' 2>/dev/null; then PY="uv run --quiet --with matplotlib --with numpy python"; fi
echo "python=$PY" >> $SUM
case $GATE in
  schumann)
    $PY examples/bench_f3_schumann/sweep.py > $OUT/f3_schumann_sweep.log 2>&1; echo "SWEEP rc=$?" >> $SUM ;;
  mpi_ltne)
    $PY examples/bench_f3_mpi_ltne/sweep.py > $OUT/f3_mpi_ltne_sweep.log 2>&1; echo "SWEEP rc=$?" >> $SUM ;;
esac
echo DONE >> $SUM
