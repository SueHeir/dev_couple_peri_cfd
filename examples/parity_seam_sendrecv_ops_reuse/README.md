# Same-host parity evidence: `SendRecvOpsStore` branch vs `main`

This directory holds evidence, not a benchmark. It records the same-Mac A/B run
behind the "F1/F2/F3 gates + MPI tests" row in `examples/VERIFICATION.md`
(section *Routing Primitive — Allocation-Free Peer Exchange Batches*).

- Trees: branch `7e3994c` (`.`) vs `main` `73312a5` (exported with
  `git archive origin/main` into `_baseline_main/`, with a `REV` file in each tree).
- Hosts: `Elizabeths-Mac-Mini` (mini-1) and `Elizabeths-Mac-Mini-2` (mini-2),
  `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release`. One `mac-run` job per
  host ran `run.sh main _baseline_main` and `run.sh branch .` concurrently, so
  both trees shared the host and its load.
- `run.sh <label> <tree>` runs every `examples/bench_f{1,2,3}_*/sweep.py`, then
  every `--features mpi-routing` integration test binary whose name contains
  `mpi` under `mpirun -np 1/2/4`. It writes `SUMMARY.txt` with each rc, each
  gate's PASS/FAIL lines and each test's result line, plus one `sweep_*.log`
  per sweep.
- `compare.py <host dir>` diffs the regenerated `results.csv` files and the MPI
  rc table. Its output is in `logs/<host>/PARITY_REPORT.txt`. The `results.csv`
  files are not committed; only the report is.
- `logs/<host>/out_branch/test_mpi_seam_sendrecv_ops_reuse_np{1,2,4}.log` are the
  counting-allocator test's own output (zero `peri_cfd`-side allocations, and the
  `GRASS_FINDING` backend count).

Result: on each host every gate passes on both trees with identical verdicts.
`12` of the `14` regenerated `results.csv` files are
byte-identical; in the other two only the `wall_s` column differs. Every MPI
test binary passes at np=1/2/4 on both trees.
