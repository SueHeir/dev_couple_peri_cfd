# Evidence: surface-only ghost-layer guard and zero-allocation checks for the sharpened MPI exchanges

This directory holds evidence, not a benchmark. It backs the section
*MPI Sharpening — Ghost-Layer Guard and Allocation Checks* in
`examples/VERIFICATION.md`.

## What changed

1. **Ghost-layer guard.** With surface-only interphase heat exchange
   (`InterfaceSharpeningConfig { surface_only_heat_exchange: true,
   phi_threshold > 0 }`), `compute_interphase_heat_exchange_mpi_with_config`
   classifies each owned solid cell by its six face neighbours. On a rank cut
   the neighbour `i - 1` of the first owned cell (and `i + 1`, `j ± 1`, `k ± 1`
   at the other faces) belongs to the next rank and lives in the ghost band. With
   `UniformMeshConfig::ng == 0` there is no ghost band. In debug the index
   underflows and panics. In release it wraps and silently reads a wrong cell.
   - `debug_assert!` at the top of the kernel: surface-only exchange needs
     `n_ghost() >= 1` unless the mesh is undecomposed (local dims equal the
     global dims, so no neighbour leaves the array).
   - `SurfaceOnlyGhostLayerError` and `check_surface_only_heat_ghost_layers(&App)`
     (in `seam.rs`, exported in the prelude): a documented build-time error,
     live in every build profile. It reads the `InterfaceSharpeningConfig`
     resource and `UniformMeshConfig::ng` (falling back to `UniformMesh`). The
     rank decomposition is chosen in `PreSetup`, after the App is built, so the
     check applies at every rank count.
   - `couple_peri_cfd_multirate` (the builder that wires the sharpened
     all-stages MPI heat exchange) runs the check when `heat` and
     `point_implicit_ltne` are on, and panics with the error. This is
     documented under `# Panics`.
2. **Allocation checks.** `mpi_seam_sendrecv_ops_reuse.rs` gains two sections:
   - **7.** The sharpened MPI drag (PR #88).
     `sync_points + sync_permeability + assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt`
     is the `RkStage::First` work of `darcy_forchheimer_source_mpi_system`. It
     runs for `φ_th` 0 and 0.5 with every `DragIntegration` mode.
   - **8.** The point re-sync check. Its body moved from
     `sync_unsynced_points_mpi_system` into the new public
     `resync_points_if_stale`, which the system now calls; the behaviour is
     unchanged. Static points and prescribed motion through a 4-phase cycle
     that crosses rank cuts.

   The sharpened heat exchange (PR #89) was already section 6.

## Files

- `alloc.sh <outdir>`: release build of the allocation harness, then `mpirun
  -np 1/2/4`.
- `guard.sh <outdir>`: the ghost-guard tests in debug (the `debug_assert` is
  live) and in release.
- `redcheck.sh <outdir>`: the harness on the fix and on two realistic
  allocating regressions. It edits `seam.rs` and restores it, so run it on a
  disposable tree (the `mac-run` remote copy).
- `run_mpi.sh <outdir>`: every `mpi` integration-test binary at `np = 1/2/4`
  (copied from `parity_mpi_heat_sharpening`, grepping the new tags).
- `check_ws.sh <outdir>`: workspace tests, plus clippy and rustdoc at
  `-D warnings`, with and without `--features mpi-routing`.
- `logs/`: the outputs, one directory per run, each with a `SUMMARY.txt`.

## Results (all on the Macs, `aarch64-apple-darwin`, OpenMPI 5.0.11)

| Run | Host | Result |
|---|---|---|
| `alloc.sh` | macos-arm64-a | `np = 1, 2, 4` all `rc = 0`. Sections 1–8 report `0` `peri_cfd`-side allocations after warm-up. The sharpened-vs-unsharpened explicit drag differs by `3.896e-2`, so the fixture does sharpen. The routed set changes `10` (np 2) and `24` (np 4) times over the counted motion cycles, so moving points really re-route |
| `guard.sh` | macos-arm64-b | debug: `4/4` pass, including the `debug_assert` `should_panic` on a decomposed `ng = 0` subdomain. release: `3/3` pass, because the debug-only test is compiled out. The build-time check and the multirate panic fire in both profiles |
| `redcheck.sh` | macos-arm64-b | fix: `rc = 0` at `np = 1, 2, 4`. `red1` (rebuilds the drag `1/W_s` column as a fresh `Vec` every call): `rc = 101` at `np = 1, 2, 4`, `allocated 5 times in 5 warm steps`. `red2` (the staleness check compares cloned `Vec`s): `rc = 101` at `np = 1, 2, 4`, `allocated 10 times in 5 calls` |
| `run_mpi.sh` | macos-arm64-a | `30` binaries (the `29` before this change plus `mpi_surface_only_ghost_guard`) × `np = 1, 2, 4`: `90`/`90` runs `rc = 0` |
| `check_ws.sh` | macos-arm64-a | `cargo test --workspace --release`: `245` passed, `0` failed. clippy workspace, clippy `peri_cfd --features mpi-routing --all-targets`, rustdoc workspace and rustdoc `peri_cfd --features mpi-routing`, all at `-D warnings`: all `rc = 0` |

## Where this is weak

- The build-time check runs only in `couple_peri_cfd_multirate`. An App that
  registers `compute_heat_exchange_all_stages_mpi_system` by hand (as
  `mpi_heat_sharpening_parity.rs` does) has to call
  `check_surface_only_heat_ghost_layers` itself. Otherwise it gets only the
  debug-build assertion. The check also needs the sharpening resource to be
  registered *before* `couple_peri_cfd_multirate` is called.
- The check is deliberately conservative. It rejects `ng = 0` with
  surface-only exchange even on one rank, where that would be safe, because the
  decomposition is not known at build time.
- The allocation counts exclude the communicator backend (`MpiCommBackend`
  allocates per batch; this is the substrate finding already recorded for
  sections 1–5).
- The checks run at function level, not through the scheduled systems. The
  wrappers `darcy_forchheimer_source_mpi_system` and
  `compute_heat_exchange_all_stages_mpi_system` also clone
  `MpiCouplingBuffers::global_grid` on every call, and
  `resync_points_if_stale` rebuilds it from `UniformMeshConfig` on every
  re-sync. That is allocation-free only for uniform grids
  (`edges = [None; 3]`). On a stretched mesh each of these allocates per step.
  This is not covered here and is recorded as a follow-up.
- "After warm-up" for moving points means after one full pass through the
  4-phase cycle. A trajectory that keeps reaching larger routed sets would
  grow the buffers the first time it reaches each new maximum.
