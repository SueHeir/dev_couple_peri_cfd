#!/bin/bash
# usage: run.sh <label> <srcdir>   (run from worktree root on the Mac)
LABEL=$1; SRC=$2
ROOT=$(pwd); OUT=$ROOT/_parity/out_$LABEL
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$SRC"
export OMPI_MCA_rmaps_base_oversubscribe=1
tmo() { perl -e '$t=shift; $SIG{ALRM}=sub{kill 9,$pid; exit 124}; $pid=fork; if(!$pid){exec @ARGV} alarm $t; waitpid $pid,0; exit($?>>8)' "$@"; }
SUM=$OUT/SUMMARY.txt
echo "label=$LABEL host=$MAC_RUN_HOST arch=$(uname -m)-$(uname -s) commit_src=$SRC" > $SUM
echo "git_rev=$(cat REV 2>/dev/null)" >> $SUM
# 1) F1/F2/F3 gate sweeps (incl. MPI sweeps)
for s in examples/bench_f1_*/sweep.py examples/bench_f2_*/sweep.py examples/bench_f3_*/sweep.py; do
  n=$(basename $(dirname $s))
  t0=$(date +%s)
  tmo 1500 uv run --quiet --no-project --with numpy --with matplotlib python3 $s > $OUT/sweep_$n.log 2>&1; rc=$?
  t1=$(date +%s)
  cp $(dirname $s)/results.csv $OUT/results_$n.csv 2>/dev/null
  echo "SWEEP $n rc=$rc secs=$((t1-t0))" >> $SUM
  grep -E "PASS|FAIL|WITHHELD|Error|error\[|panicked" $OUT/sweep_$n.log | sed "s/^/    [$n] /" | head -60 >> $SUM
done
# 2) MPI integration test binaries at np=1/2/4
cargo test -p peri_cfd --release --features mpi-routing --tests --no-run --message-format=json 2>$OUT/build_tests.err \
 | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  e=m.get("executable"); t=m.get("target",{})
  if e and "test" in t.get("kind",[]) and ("mpi" in t["name"]): print(t["name"], e)' > $OUT/mpi_bins.txt
echo "MPI_TEST_BUILD rc=${PIPESTATUS[0]} nbins=$(wc -l < $OUT/mpi_bins.txt)" >> $SUM
while read name bin; do
  for np in 1 2 4; do
    tmo 900 mpirun --oversubscribe -np $np "$bin" --nocapture < /dev/null > $OUT/test_${name}_np$np.log 2>&1; rc=$?
    res=$(grep -E "^test result:" $OUT/test_${name}_np$np.log | sort | uniq -c | tr '\n' ';')
    echo "MPITEST $name np=$np rc=$rc $res" >> $SUM
  done
done < $OUT/mpi_bins.txt
echo DONE >> $SUM
