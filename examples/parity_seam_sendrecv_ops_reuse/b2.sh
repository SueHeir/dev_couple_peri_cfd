#!/bin/bash
# usage: b2.sh <label> <srcdir>; runs bench_f1_b2_compaction_gate with its output passed as a file
LABEL=$1; SRC=$2; ROOT=$(pwd); OUT=$ROOT/_parity/out_$LABEL; mkdir -p $OUT
cd "$SRC"
cargo run --release --example bench_f1_b2_compaction_gate > $OUT/b2_raw.txt 2> $OUT/b2_build.err; rc1=$?
uv run --quiet --no-project --with numpy --with matplotlib python3 examples/bench_f1_b2_compaction_gate/sweep.py $OUT/b2_raw.txt > $OUT/sweep_bench_f1_b2_compaction_gate.log 2>&1; rc=$?
echo "label=$LABEL host=$MAC_RUN_HOST rev=$(cat REV) example_rc=$rc1 sweep_rc=$rc" > $OUT/B2_SUMMARY.txt
grep -E "PASS|FAIL" $OUT/sweep_bench_f1_b2_compaction_gate.log >> $OUT/B2_SUMMARY.txt
