#!/bin/bash
# usage: alloc.sh <outdir>   (run from the worktree root)
# Release build of the counting-allocator harness, run under mpirun at np = 1, 2, 4.
OUT=$1; mkdir -p "$OUT"; SUM=$OUT/SUMMARY.txt
export OMPI_MCA_rmaps_base_oversubscribe=1
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
B=$(cargo test --release -p peri_cfd --features mpi-routing --test mpi_seam_sendrecv_ops_reuse --no-run --message-format=json 2>$OUT/alloc_build.err | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  if m.get("executable"): print(m["executable"])' | tail -1)
echo "BUILD $(tail -n 1 $OUT/alloc_build.err)" >> $SUM
for np in 1 2 4; do
  mpirun --oversubscribe -np $np "$B" --nocapture </dev/null > $OUT/alloc_np$np.log 2>&1; rc=$?
  echo "ALLOC np=$np rc=$rc $(grep -E '^test result:' $OUT/alloc_np$np.log | sort | uniq -c | tr '\n' ';')" >> $SUM
  grep -hE "^(DRAG_SHARPEN_ALLOC|RESYNC_ALLOC|HEAT_SHARPEN_ALLOC|SEAM_OPS_REUSE)" $OUT/alloc_np$np.log >> $SUM
done
echo DONE >> $SUM
