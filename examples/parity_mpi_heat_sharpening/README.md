# Parity evidence: MPI LTNE heat exchange with interface sharpening

This directory holds evidence, not a benchmark. It backs the rows in
`examples/VERIFICATION.md`, section *MPI Heat-Exchange Parity — Interface
Sharpening*.

## What changed

The serial all-stages LTNE heat exchange
(`compute_heat_exchange_all_stages_system`, which calls
`compute_interphase_heat_exchange_global_with_config`) honours an optional
`InterfaceSharpeningConfig` resource. Its MPI twin
(`compute_heat_exchange_all_stages_mpi_system`) ignored it, so an MPI run with
sharpening registered computed different physics from the same serial run.

- New `compute_interphase_heat_exchange_mpi_with_config` (in `seam.rs`) ports
  the serial renormalisation. With `phi_threshold > 0`, one sparse reverse
  reduction (stride 3) sends each rank's partial `(W_s,p, W_i,p, own_iface)` to
  the owning PD rank. `W_s,p` is the solid-dominated stencil weight, `W_i,p` the
  interface-solid stencil weight, and `own_iface` says whether the point's host
  cell is an interface solid cell. The owner picks the stencil mode (raw,
  solid-renormalised, interface-renormalised, or deep-interior skip) and its
  scale and sends `[mode, scale]` back with one forward exchange (stride 2).
  After that, the gather and the deposition apply the serial weights.
- The surface-only interface mask reads the porosity of face neighbours across
  rank cuts from ghost cells. In the scheduled system that is the
  halo-exchanged `PorosityField::eps` (`#[forward]`, exchanged in
  `MeshScheduleSet::Halo`, before `PreFlux`). Neighbours outside the global
  mesh are never read, on periodic axes too, as in serial.
- `phi_threshold == 0` runs the old code path with the same operations and no
  extra messages. `compute_interphase_heat_exchange_mpi` now delegates with
  `InterfaceSharpeningConfig::DISABLED`.
- `compute_heat_exchange_all_stages_mpi_system` had 9 system parameters, so it
  takes `Option<Res<InterfaceSharpeningConfig>>` directly as the 10th. No
  companion recording system was needed, unlike the MPI drag (PR #88).
- The new scratch is three persistent columns in `MpiCouplingBuffers`
  (`heat_sharpen_mode_scale`, `heat_owned_mode`, `heat_iface_mask`), plus the
  existing `partial_soa` / `owned_closure_flat` / `routed_closure_flat`. There
  are no maps and no atomics.

**Not changed:** the `RkStage::First` pair. The serial
`compute_heat_exchange_system` calls the unsharpened
`compute_interphase_heat_exchange` and never reads `InterfaceSharpeningConfig`.
Its MPI twin `compute_heat_exchange_mpi_system` therefore stays unsharpened
too. Sharpening only one side would break the parity this goal is about. The
goal text says the serial `compute_heat_exchange_system` honours sharpening;
it does not. That is recorded as a follow-up.

## Files

- `run_mpi.sh <outdir>`: builds every `--features mpi-routing` integration-test
  binary of `peri_cfd` whose name contains `mpi` and runs each under
  `mpirun -np 1/2/4`.
- `check_ws.sh <outdir>`: `cargo test --workspace --release`, `cargo clippy
  --workspace --all-targets -- -D warnings`, and `cargo clippy -p peri_cfd
  --features mpi-routing --all-targets -- -D warnings`.
- `redcheck.sh`: the red check. Run it in a scratch copy of the tree, because
  it edits sources in place. It runs the new test at `np = 1/2/4` on the fix
  and then on three broken variants:
  - `red1`: the all-stages MPI system ignores the resource again (the old
    behaviour).
  - `red2`: the MPI kernel drops the config.
  - `red3`: the surface-only mask ignores face neighbours across rank cuts.
- `logs/redcheck/`: red-check output from `linux-x86_64`.
- `logs/linux_alloc/`: Linux run of the counting-allocator test.
- `alloc.sh`: the Linux run of the counting-allocator test
  (`mpi_seam_sendrecv_ops_reuse`, section 6), at `np = 1/2/4`.
- `logs/mac_mpi/`: `run_mpi.sh` on macos-arm64-a. `29` binaries × `np = 1/2/4`,
  `87`/`87` runs `rc = 0`.
- `logs/macos-arm64-b_ws/`: `check_ws.sh` on macos-arm64-b. Workspace tests `245` passed and
  `0` failed. Both clippy gates `rc = 0`.

The F1/F2/F3 gate sweeps were not re-run (see the honest read in
`examples/VERIFICATION.md`).
