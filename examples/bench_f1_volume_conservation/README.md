# `bench_f1_volume_conservation` — Conservative Volume Deposition & Adjoint Gas Interpolation

**Rung:** F1 (Gate 1) · **Evidence tier:** Numerical verification

## What it verifies

1. **Deforming-solid volume conservation through `grass_multi`**: a 3-D block of
   peridynamic (PD) material points (nominal solid fraction `φ = 0.14`) lives in
   the `PeriNs` sub-App (`soil_core::Atom` + `peri_atom::PeriAtom` +
   `soil_verlet::VelocityVerletPlugin`) and deforms under a spatially varying
   shear/compression velocity field for 20 coupling steps across grids
   `N ∈ {8, 16, 32, 64}` (`N × N × 4`, with `≥ 2` PD points per CFD cell axis).
   Both `DepositionKernel::NearestCell` and `DepositionKernel::Trilinear` must
   conserve total solid volume `Σ_c φ_c V_c == Σ_p V_p` to round-off with zero
   clamped cells.
2. **Multi-rank decomposition invariance**: the same deformed 3-D point cloud
   (periodic on all axes) is deposited onto decomposed `UniformMesh` subdomains
   across `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2`, and `4×2×1` grids using
   `deposit_solid_fraction_global`. Global solid volume must match `Σ_p V_p` to
   round-off, and every cell's `φ_c` must match the single-rank deposition.
   (A companion 4-rank OpenMPI integration test in
   `crates/peri_cfd/tests/f1_mpi_volume_conservation.rs` verifies the same
   invariant under live `mpirun --oversubscribe -np 4`.)
3. **Adjoint gas-state interpolation**: a smooth 2-D trigonometric gas field
   `(ρ, u, p)` and void fraction `ε(x, y)` is interpolated from `N ∈ {8, 16, 32, 64, 128}`
   meshes onto 256 off-grid PD points using `interpolate_gas_to_points`, checking
   both L2 grid-convergence order (`O(h²)` for `Trilinear`, `O(h)` for
   `NearestCell`) and exact discrete adjointness
   `Σ_p V_p (I p)_p == Σ_c (D V)_c p_c`.

## Pass band

| Metric | Gate |
|---|---|
| Deforming solid max relative volume error (all grids & kernels) | `≤ 1e-13`, `clamped == 0` |
| Multi-rank decomposition volume error & max `|φ_rank - φ_serial|` | `≤ 1e-13` / `≤ 1e-14` |
| Discrete adjointness residual `|<I p, V>_p - <p, D V>_c| / |<p, D V>_c|` | `≤ 1e-13` |
| `Trilinear` L2 convergence order (`N ∈ {32, 64, 128}`) for `p`, `u` / `∇p` | `≥ 1.90` / `≥ 1.85` |
| `NearestCell` L2 convergence order for `p` | `≥ 0.90` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f1_volume_conservation > examples/bench_f1_volume_conservation/results.csv
python3 examples/bench_f1_volume_conservation/sweep.py --from-csv examples/bench_f1_volume_conservation/results.csv
```

## Plots

![Volume conservation and rank invariance](plots/volume_conservation.png)

![Adjoint gas-state interpolation convergence](plots/interpolation_convergence.png)

## Honest read

This gate verifies exact discrete conservation, rank invariance, and adjoint
consistency of the deposition and interpolation operators on uniform Cartesian
meshes. It does **not** test non-uniform/stretched or AMR (`ForestMesh`) meshes,
nor does it validate interphase drag or heat-transfer closures (Rungs F2–F3).
The deforming-solid host test drives points with a prescribed velocity field
rather than live PD bond forces (coupled PD mechanics is Rung F4).
