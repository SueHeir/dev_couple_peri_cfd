#!/bin/bash
# Red check: break each fix in turn and confirm the new parity test fails.
# Run from the root of a scratch copy of the tree (it edits sources in place),
# after `cp crates/peri_cfd/src/seam.rs seam_fixed.rs`.
set -u
R=$(cd "$(dirname "$0")" && pwd); cd $R
export CARGO_TARGET_DIR=$R/target OMPI_MCA_rmaps_base_oversubscribe=1
T=mpi_drag_sharpening_and_resync_parity
TF=crates/peri_cfd/tests/$T.rs
cp $TF test_orig.rs
run() {
  B=$(cargo test --release -p peri_cfd --features mpi-routing --test $T --no-run --message-format=json 2>build_$1.err | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  if m.get("executable"): print(m["executable"])' | tail -1)
  echo "## variant=$1 bin=$B"; tail -2 build_$1.err
  for np in 1 2 4; do
    mpirun --oversubscribe -np $np "$B" < /dev/null > out_$1_np$np.log 2>&1; rc=$?
    echo "variant=$1 np=$np rc=$rc :: $(grep -m1 -E 'rank [0-9]+/[0-9]+' out_$1_np$np.log | sed 's/^ *//')"
  done
}
# fixed (control)
cp seam_fixed.rs crates/peri_cfd/src/seam.rs; cp test_orig.rs $TF; run fixed
# red1: MPI drag system ignores InterfaceSharpeningConfig again
cp seam_fixed.rs crates/peri_cfd/src/seam.rs
perl -0pi -e 's/let phi_threshold = mpi_bufs\.drag_phi_threshold;/let phi_threshold = 0.0 * mpi_bufs.drag_phi_threshold;/' crates/peri_cfd/src/seam.rs
grep -c "0.0 \* mpi_bufs.drag_phi_threshold" crates/peri_cfd/src/seam.rs
run red1_no_sharpening
# red2: sync PeriPointSet only once (old behaviour); freshness assert disabled so the
# physics parity checks are what fails
cp seam_fixed.rs crates/peri_cfd/src/seam.rs
perl -0pi -e 's/let local_stale = !mpi_bufs\.points_synced\s*\|\| mpi_bufs\.local_points\.as_slice\(\) != points\.points\.as_slice\(\);/let local_stale = !mpi_bufs.points_synced;/' crates/peri_cfd/src/seam.rs
grep -c "let local_stale = !mpi_bufs.points_synced;" crates/peri_cfd/src/seam.rs
perl -0pi -e 's/comm\.all_reduce_sum\(fresh\),/0.0 * comm.all_reduce_sum(fresh),/' $TF
grep -c "0.0 \* comm.all_reduce_sum(fresh)" $TF
run red2_sync_once
cp seam_fixed.rs crates/peri_cfd/src/seam.rs; cp test_orig.rs $TF
echo REDDONE
