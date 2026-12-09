export CARGO_TARGET_DIR=$PWD/target OMPI_MCA_rmaps_base_oversubscribe=1
B=$(cargo test --release -p peri_cfd --features mpi-routing --test mpi_seam_sendrecv_ops_reuse --no-run --message-format=json 2>alloc_build.err | python3 -c 'import json,sys
for l in sys.stdin:
  try: m=json.loads(l)
  except: continue
  if m.get("executable"): print(m["executable"])' | tail -1)
tail -n 1 alloc_build.err
for np in 1 2 4; do mpirun --oversubscribe -np $np "$B" --nocapture </dev/null > alloc_np$np.log 2>&1; echo "np=$np rc=$?"; done
