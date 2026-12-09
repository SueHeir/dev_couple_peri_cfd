# Same-host parity evidence: quasi-steady `SendRecvOpsStore` recycling vs `main`

This directory holds evidence, not a benchmark. It backs the rows in
`examples/VERIFICATION.md`, section *Routing Primitive — Allocation-Free
Quasi-Steady Halo Batches*.

- Trees: branch `348db4e` vs `main` `9695587` (exported with `git archive` into `_baseline_main/`, with a
  `REV` file in each tree).
- Host: `Elizabeths-Mac-Mini-2` (mini-2), `aarch64-apple-darwin`, OpenMPI 5.0.11,
  `--release`. One `mac-run` job ran `run.sh main _baseline_main` and
  `run.sh branch .` concurrently, so both trees shared the host and its load.
- `run.sh <label> <tree>`:
  1. runs `bench_f2_quasi_steady_advance` and keeps its raw stdout, built twice:
     default features and `--features mpi-routing` (serial run);
  2. copies `qs_mpi_digest.rs` into the tree's `crates/peri_cfd/tests/` and runs
     it under `mpirun -np 1/2/4`. It advances a quasi-steady porous channel with
     the Peclet cutoff and the partitioned Darcy pressure smoother switched on
     (the two exchanges this change touches), with and without Anderson
     acceleration, two macro steps each, and prints an FNV-1a digest of every
     rank's interior conserved-state bit patterns. It uses only API present on
     both trees;
  3. runs the quasi-steady MPI integration tests (`f2_mpi_quasi_steady_advance`,
     `f2_mpi_darcy_diff_precond_and_cell_drag`,
     `f3_mpi_weiss_smith_flux_and_ltne_dt_diff`) and the counting-allocator
     test `mpi_seam_sendrecv_ops_reuse` at `np = 1/2/4`.
- `compare.py <host dir>` diffs the bench stdout, the digests and the rc table.
  Its output is `logs/<host>/PARITY_REPORT.txt`.

Result (mini-2): both bench stdouts are byte-identical to `main` (89 lines each,
default and `mpi-routing` builds); `28`/`28` state digests are bitwise identical
at `np = 1/2/4`; every test run has `rc = 0` on both trees. The branch's
`bench_qs_default.out` fed to `sweep.py --from-csv` prints
`PASS: all quasi-steady & dual-time advance gates satisfied.`
