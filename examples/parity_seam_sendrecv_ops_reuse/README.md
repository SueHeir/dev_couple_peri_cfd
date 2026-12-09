# Same-host parity evidence: `SendRecvOpsStore` branch vs `main`

This directory holds evidence, not a benchmark. It records the same-Mac A/B run
behind the "F1/F2/F3 gates + MPI tests" row in `examples/VERIFICATION.md`
(section *Routing Primitive — Allocation-Free Peer Exchange Batches*).

- Trees: branch `09387c9` (`.`) vs `main` `9436e3f` (exported with
  `git archive origin/main` into `_baseline_main/`, with a `REV` file in each tree).
- Hosts: `Elizabeths-Mac-Mini` (mini-1) and `Elizabeths-Mac-Mini-2` (mini-2),
  `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release`. Both trees ran in one
  `mac-run` job per host.
- `run.sh <label> <tree>` runs every `examples/bench_f{1,2,3}_*/sweep.py`, then
  every `--features mpi-routing` integration test binary under
  `mpirun -np 1/2/4`. It writes `SUMMARY.txt` with each rc, each gate's
  PASS/FAIL lines and each test's result line, plus one `sweep_*.log` per sweep.
- `resume.sh` is `run.sh` restricted to `$SWEEPS`. It finished mini-2's branch
  run after an external interrupt (`logs/mini2/out_branch_resume`).
- `b2.sh` reruns `bench_f1_b2_compaction_gate` with its raw output passed as a
  file. The sweep reads stdin whenever stdin is not a TTY, so it crashes under
  `mac-run`. The crash is in `logs/*/out_*/sweep_bench_f1_b2_compaction_gate.log`;
  the real result is in `logs/*/out_b2_*`.
- `compare.py <host dir>` diffs the regenerated `results.csv` files and the MPI
  rc table. Its output is in `logs/<host>/PARITY_REPORT.txt`. The `results.csv`
  files are not committed; only the report is.

Result: on each host the gate verdicts are identical between trees. All pass
except `bench_f3_mpi_ltne` Gate 2, which fails identically on both trees.
Physics output is byte-identical; only `wall_s` columns differ. Every MPI test
binary passes at np=1/2/4.
