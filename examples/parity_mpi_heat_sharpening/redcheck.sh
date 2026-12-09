#!/bin/bash
# Red check: break the fix in turn and confirm the new parity test fails.
# Run from the root of a scratch copy of the tree (it edits sources in place).
set -u
R=$(pwd)
export CARGO_TARGET_DIR=$R/target OMPI_MCA_rmaps_base_oversubscribe=1
T=mpi_heat_sharpening_parity
SEAM=crates/peri_cfd/src/seam.rs; HEAT=crates/peri_cfd/src/heat.rs
cp $SEAM seam_fixed.rs; cp $HEAT heat_fixed.rs
run() {
  B=$(cargo test --release -p peri_cfd --features mpi-routing --test $T --no-run --message-format=json 2>build_$1.err | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  if m.get("executable"): print(m["executable"])' | tail -1)
  echo "## variant=$1 bin=$B"; tail -n 1 build_$1.err
  for np in 1 2 4; do
    mpirun --oversubscribe -np $np "$B" --nocapture < /dev/null > out_$1_np$np.log 2>&1; rc=$?
    echo "variant=$1 np=$np rc=$rc :: $(grep -a -m1 -E 'rank [0-9]+/[0-9]+.*(mismatch|max_rel|pair_err|fixture)' out_$1_np$np.log | sed 's/^ *//')"
  done
}
restore() { cp seam_fixed.rs $SEAM; cp heat_fixed.rs $HEAT; }
restore; run fixed
# red1: all-stages MPI system ignores InterfaceSharpeningConfig again (old behaviour)
restore
perl -0pi -e 's/let sharp = sharpening\.map_or\(InterfaceSharpeningConfig::DISABLED, \|s\| \*s\);\n    crate::seam::compute_interphase_heat_exchange_mpi_with_config/let _ = sharpening; let sharp = InterfaceSharpeningConfig::DISABLED;\n    crate::seam::compute_interphase_heat_exchange_mpi_with_config/' $HEAT
grep -c "let _ = sharpening; let sharp = InterfaceSharpeningConfig::DISABLED;" $HEAT
run red1_system_ignores_resource
# red2: MPI kernel drops the sharpening config
restore
perl -0pi -e 's/let phi_threshold = sharpening\.phi_threshold;\n        let sharpen = phi_threshold > 0\.0;/let phi_threshold = 0.0 * sharpening.phi_threshold;\n        let sharpen = phi_threshold > 0.0;/' $SEAM
grep -c "let phi_threshold = 0.0 \* sharpening.phi_threshold;" $SEAM
run red2_kernel_ignores_config
# red3: surface-only interface mask ignores face neighbours across rank cuts
restore
perl -0pi -e 's/\(g\[0\] > 0 &&/(li > 0 \&\&/; s/\(g\[0\] \+ 1 < gdims\[0\] &&/(li + 1 < local_dims[0] \&\&/; s/\(g\[1\] > 0 &&/(lj > 0 \&\&/; s/\(g\[1\] \+ 1 < gdims\[1\] &&/(lj + 1 < local_dims[1] \&\&/' $SEAM
grep -c "(li + 1 < local_dims\[0\] &&" $SEAM
run red3_mask_local_only
restore
echo REDDONE
