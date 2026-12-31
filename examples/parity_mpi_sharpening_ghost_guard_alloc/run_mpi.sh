#!/bin/bash
# usage: run_mpi.sh <outdir>   (run from the worktree root)
# Builds every `--features mpi-routing` integration-test binary of peri_cfd whose
# name contains `mpi` (release) and runs each under mpirun at np = 1, 2, 4.
OUT=$1; mkdir -p "$OUT"; SUM=$OUT/SUMMARY.txt
export OMPI_MCA_rmaps_base_oversubscribe=1
tmo() { perl -e '$t=shift; $SIG{ALRM}=sub{kill 9,$pid; exit 124}; $pid=fork; if(!$pid){exec @ARGV} alarm $t; waitpid $pid,0; exit($?>>8)' "$@"; }
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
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
grep -hE "^(HEAT_SHARPEN|DRAG_SHARPEN|RESYNC_ALLOC)" $OUT/test_*_np*.log | sort -u >> $SUM
echo DONE >> $SUM
