#!/bin/bash
# usage: redcheck.sh <outdir>   (run from the worktree root; edits seam.rs and
# restores it from a backup at the end, so run it on a disposable copy such as
# the mac-run remote tree)
# Re-runs the allocation harness at np = 1/2/4 on the fix and on two realistic
# allocating regressions. Each regression must make the harness fail.
OUT=$1; mkdir -p "$OUT"; SUM=$OUT/SUMMARY.txt
export OMPI_MCA_rmaps_base_oversubscribe=1
F=crates/peri_cfd/src/seam.rs
cp $F $F.orig
echo "host=${MAC_RUN_HOST:-$(uname -s | sed 's/Darwin/macos/;s/Linux/linux/')-$(uname -m)} arch=$(uname -m)-$(uname -s)" > $SUM
run() {
  local tag=$1
  B=$(cargo test --release -p peri_cfd --features mpi-routing --test mpi_seam_sendrecv_ops_reuse --no-run --message-format=json 2>$OUT/build_$tag.err | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  if m.get("executable"): print(m["executable"])' | tail -1)
  for np in 1 2 4; do
    mpirun --oversubscribe -np $np "$B" --nocapture </dev/null > $OUT/out_${tag}_np$np.log 2>&1; rc=$?
    why=$(grep -m1 -E "allocated [0-9]+ times" $OUT/out_${tag}_np$np.log | sed 's/^ *//')
    echo "$tag np=$np rc=$rc ${why}" >> $SUM
  done
}
run fixed
# red1: the sharpened drag's 1/W_s column rebuilt as a fresh Vec every call.
cp $F.orig $F
perl -0pi -e 's/bufs\.drag_sharpen_inv_ws\.clear\(\);\n\s*bufs\.drag_sharpen_inv_ws\n\s*\.extend_from_slice\(&bufs\.routed_closure_flat\[\.\.n_routed\]\);/bufs.drag_sharpen_inv_ws = bufs.routed_closure_flat[..n_routed].to_vec();/' $F
grep -q "drag_sharpen_inv_ws = bufs.routed_closure_flat\[..n_routed\].to_vec()" $F && echo "red1 patch applied" >> $SUM
run red1_drag_inv_ws_fresh_vec
# red2: the re-sync staleness check compares owned copies.
cp $F.orig $F
perl -pi -e 's/let local_stale = !bufs\.points_synced \|\| bufs\.local_points\.as_slice\(\) != points;/let local_stale = !bufs.points_synced || bufs.local_points.clone() != points.to_vec();/' $F
grep -q "local_points.clone() != points.to_vec()" $F && echo "red2 patch applied" >> $SUM
run red2_resync_check_clones
cp $F.orig $F && rm $F.orig
echo DONE >> $SUM
