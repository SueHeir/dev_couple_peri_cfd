#!/bin/bash
# usage: run.sh <label> <srcdir>   (run from worktree root on the Mac)
# Same-host A/B for the quasi-steady SendRecvOps recycling:
#  1) bench_f2_quasi_steady_advance raw stdout, default features and
#     --features mpi-routing (serial run);
#  2) qs_mpi_digest probe (copied into the tree's tests/) under mpirun -np 1/2/4:
#     bitwise digest of the conserved state with Peclet cutoff + Darcy smoother;
#  3) quasi-steady MPI integration tests at np=1/2/4 (branch adds the
#     counting-allocator test, which main does not have).
LABEL=$1; SRC=$2
ROOT=$(pwd); OUT=$ROOT/${PARITY_OUT:-_parity}/out_$LABEL
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$SRC"
export OMPI_MCA_rmaps_base_oversubscribe=1
export CARGO_TARGET_DIR=$ROOT/target_parity_$LABEL
tmo() { perl -e '$t=shift; $SIG{ALRM}=sub{kill 9,$pid; exit 124}; $pid=fork; if(!$pid){exec @ARGV} alarm $t; waitpid $pid,0; exit($?>>8)' "$@"; }
SUM=$OUT/SUMMARY.txt
echo "label=$LABEL host=$MAC_RUN_HOST arch=$(uname -m)-$(uname -s) src=$SRC rev=$(cat REV 2>/dev/null)" > $SUM
cp $ROOT/examples/parity_quasi_steady_sendrecv_ops_reuse/qs_mpi_digest.rs crates/peri_cfd/tests/qs_mpi_digest.rs
for feat in default mpi-routing; do
  F=""; [ $feat = mpi-routing ] && F="--features mpi-routing"
  tmo 1500 cargo run --release -q $F --example bench_f2_quasi_steady_advance > $OUT/bench_qs_$feat.out 2> $OUT/bench_qs_$feat.err; rc=$?
  echo "BENCH bench_f2_quasi_steady_advance features=$feat rc=$rc lines=$(wc -l < $OUT/bench_qs_$feat.out)" >> $SUM
done
cargo test -p peri_cfd --release --features mpi-routing --tests --no-run --message-format=json 2>$OUT/build_tests.err \
 | python3 -c 'import json,sys
want={"qs_mpi_digest","mpi_seam_sendrecv_ops_reuse","f2_mpi_quasi_steady_advance","f2_mpi_darcy_diff_precond_and_cell_drag","f3_mpi_weiss_smith_flux_and_ltne_dt_diff"}
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  e=m.get("executable"); t=m.get("target",{})
  if e and "test" in t.get("kind",[]) and t["name"] in want: print(t["name"], e)' > $OUT/bins.txt
echo "TEST_BUILD rc=${PIPESTATUS[0]} nbins=$(wc -l < $OUT/bins.txt)" >> $SUM
while read name bin; do
  for np in 1 2 4; do
    tmo 900 mpirun --oversubscribe -np $np "$bin" --nocapture < /dev/null > $OUT/test_${name}_np$np.log 2>&1; rc=$?
    res=$(grep -E "^test result:" $OUT/test_${name}_np$np.log | sort | uniq -c | tr '\n' ';')
    echo "MPITEST $name np=$np rc=$rc $res" >> $SUM
    grep -hE "^(QS_DIGEST|QUASI_STEADY_OPS_REUSE|SEAM_OPS_REUSE|GRASS_FINDING|HALO)" $OUT/test_${name}_np$np.log | sort >> $SUM
  done
done < $OUT/bins.txt
rm -f crates/peri_cfd/tests/qs_mpi_digest.rs
echo DONE >> $SUM
