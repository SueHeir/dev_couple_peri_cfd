# Parity evidence: MPI drag sharpening + moved-point re-sync

This directory holds evidence, not a benchmark. It backs the rows in
`examples/VERIFICATION.md`, section *MPI Drag Parity — Interface Sharpening and
Moved-Point Re-Sync*.

## What changed

1. `darcy_forchheimer_source_mpi_system` now honours
   `InterfaceSharpeningConfig::phi_threshold`, as the serial
   `darcy_forchheimer_source_system` already did. The per-point solid stencil
   weight `W_s,p` is reduced across ranks (one sparse reverse reduction plus one
   forward exchange, both stride 1). After that the serial renormalisation is
   applied: solid-dominated cells get `w / W_s`, all other cells get `0`.
   `phi_threshold == 0` keeps the old code path, operation for operation, with no
   extra messages.
2. `sync_unsynced_points_mpi_system` re-routes `PeriPointSet` whenever it differs
   on any rank from the points of the last sync. Before, it synced only once.
   It also takes the global grid from `UniformMeshConfig`. Before, it used the
   rank-local mesh, which on a decomposed mesh is one rank's box.

## Files

- `run.sh <label> <tree> <A|B>`: the same steps as
  `../parity_seam_sendrecv_ops_reuse/run.sh`, split into two groups so that both
  Macs work at once. Group `A` runs every `examples/bench_f1_*` and
  `bench_f2_*` `sweep.py`, then every `--features mpi-routing` integration test
  binary with `mpi` in its name, under `mpirun -np 1/2/4`. Group `B` runs every
  `examples/bench_f3_*` `sweep.py`. Each Mac ran its group on `main` and on the
  branch at the same time, inside one `mac-run` job, so both trees shared the
  host and its load.
- `../parity_seam_sendrecv_ops_reuse/compare.py <host dir>` was reused as is. It
  diffs the regenerated `results.csv` files byte for byte and lists the MPI
  test rc per tree. Its output is in `logs/<host>/PARITY_REPORT.txt`.
- `logs/<host>/out_{main,branch}/`: each run's `SUMMARY.txt` and per-sweep logs.
  The `results.csv` files are not committed; only the report is.
- `redcheck.sh` and `logs/redcheck/`: the red check, run on `elizabeth-hpc`
  (`x86_64-linux`, OpenMPI, `--release`) in a scratch copy of the tree. It runs
  the new test `crates/peri_cfd/tests/mpi_drag_sharpening_and_resync_parity.rs`
  at `np = 1/2/4` three times: on the fix, with the MPI drag system forced back
  to `phi_threshold = 0`, and with the re-sync reverted to sync-once. For the
  sync-once run, the test's own buffer-freshness assertion is disabled, so the
  failure has to come from the physics comparison. The red check ran on
  `c49ef14`. The only later commit (`493962d`) adds the sharpening recorder to
  the two builders that register the MPI drag system directly, and the new test
  does not use either builder. `logs/redcheck/GREEN_493962d_SUMMARY.txt` is the
  re-run on `493962d` in the same scratch setup: `cargo check` with and without
  `mpi-routing`, plus `mpi_drag_sharpening_and_resync_parity`,
  `f2_mpi_quasi_steady_advance` and `f2_mpi_coupled_exchange` at `np = 1/2/4`.
  The branch was then rebased onto `main` `34315c8` (quasi-steady halo op
  recycling and an opt-in quasi-steady convergence criterion, each with its own
  record). `c49ef14` became `b93e68a`, and `493962d` became `c1734f8`.
  `logs/redcheck/GREEN_rebased_SUMMARY.txt` is the same Linux re-run on the
  rebased tree.

## Trees

- `main`: `da187fe`, exported with `git archive origin/main` into `_baseline_main/`.
- branch: `493962d` (the pre-rebase code commit; see above).
- Hosts: `Elizabeths-Mac-Mini` (mini-1, group A) and `Elizabeths-Mac-Mini-2`
  (mini-2, group B). Both are `aarch64-apple-darwin` with OpenMPI 5.0.11, built
  with `--release`. Python (numpy, matplotlib) came from `uv`.

## Result

- All `14` F1/F2/F3 gate sweeps **PASS** on both trees, with identical verdict
  lines.
- `12` of the `14` regenerated `results.csv` files are byte-identical. In
  `bench_f3_mpi_ltne` and `bench_f3_schumann`, the only differing cells are the
  `wall_s` columns. With those columns dropped, the files are identical (see
  `logs/mini2/PARITY_REPORT.txt`).
- MPI test binaries pass at `np = 1/2/4`: `main` `27`/`27` and branch `28`/`28`
  (the `27` plus the new test), every run `rc = 0`.
- Red check: the new test passes on the fix and fails at `np = 1/2/4` when
  either fix is reverted.

See `logs/*/PARITY_REPORT.txt` and `examples/VERIFICATION.md`.
