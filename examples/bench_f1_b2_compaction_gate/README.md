# B2 Quadratic B-Spline Kernel & Compaction Work Verification Gate

Verifies two generic numerical capabilities in `crates/peri_cfd`:

1. **`DepositionKernel::QuadraticBSpline` (C¹ B2 / TSC kernel)** in
   `crates/peri_cfd/src/deposit.rs` and `crates/peri_cfd/src/interp.rs`:
   - Conservative solid-volume deposition under a 3-D deforming point cloud
     (`N ∈ {8, 16, 32, 64}`, up to 131,072 points, 20 `grass_multi` steps).
   - Multi-rank MPI subdomain decomposition invariance (`1×1×1` through
     `4×2×1`).
   - Discrete adjointness `|<I p, V>_p - <p, D V>_c| / |<p, D V>_c|` and
     2nd-order `O(h²)` gas-state interpolation convergence (`N ∈ {8..128}`).
   - Beat-frequency aliasing suppression vs. `Trilinear` across 8
     incommensurate compressed particle-per-cell ratios (`1.59–3.22` pts/cell).
2. **Compaction work term `-p ∂ε/∂t`** in `crates/peri_cfd/src/euler_porous.rs`:
   - Exact adiabatic (isentropic) gas thermodynamics (`p ε^γ = const`,
     `T ∝ ε^{-(γ-1)}`, `p / ρ^γ = const`) during rapid uniform porous
     compaction (`ε: 0.85 → 0.45`, `∂ε/∂t = -400 s⁻¹`) with TVD-RK3 temporal
     convergence and negative control (`enable_compaction_work = false`).
   - 1-D periodic transient volume-averaged Euler MMS with time-varying
     `ε(x, t) = 0.85 + 0.10 sin(2πx - ωt)` (`N ∈ {16, 32, 64, 128}`) and
     negative control (`enable_compaction_work = false`).

## Evidence tier

Numerical verification + analytical ODE/MMS + negative controls.

## Results (`macos-arm64-b`, `arm64-apple-darwin`, `--release`)

| Check | Measured result | Pass band | Status |
|---|---|---|---|
| B2 deforming-solid volume conservation (`N = 8..64`) | max rel err `5.163e-16`, `clamped = 0` | `≤ 1e-13`, `clamped = 0` | **PASS** |
| B2 rank-decomposition invariance (`1×1×1..4×2×1`) | vol err `2.003e-16`, max `\|Δφ\| = 0.000e+00` | vol `≤ 1e-13`, `\|Δφ\| ≤ 1e-14` | **PASS** |
| B2 discrete adjointness (`N = 64`) | `1.066e-15` | `≤ 1e-13` | **PASS** |
| B2 interpolation L2 convergence (`N = 8..128`) | `p = 1.999`, `u = 1.999`, `∇p = 1.998` | `p, u ≥ 1.90`, `∇p ≥ 1.85` | **PASS** |
| Beat-frequency aliasing suppression (`1.59..3.22` pts/cell) | max RMS `5.192e-2` (Trilinear) → `9.878e-3` (B2), **5.3× reduction** (up to 24.6× at 2.09 pts/cell) | `≥ 4.0×` reduction | **PASS** |
| Adiabatic compaction ODE (`ε: 0.85 → 0.45`, TVD-RK3) | RK3 order `3.006`; finest `p / T / (p/ρ^γ)` err `4.267e-9`; neg. control `p` err `2.246e-1` (22.5%, isothermal) | order `≥ 2.80`; finest `≤ 1e-6`; neg. control `≥ 0.20` | **PASS** |
| Transient porous Euler MMS (`ε(x, t)`, `N = 16..128`) | L2 orders `ε ρ = 2.892`, `ε ρ u = 1.996`, `ε ρ E = 1.866`; neg. control `N = 64` `ε ρ E` err `2.676e-3` vs `1.192e-5` (224× worse) | all orders `≥ 1.85`; neg. control `≥ 50×` worse | **PASS** |

**Round-off variation in the deform volume error.** The B2 deforming-solid max
relative volume error is a sum of ~1e-16 terms, so its last bits are not
reproducible between runs and hosts. The table above (and the committed
`results.csv`) shows `5.163e-16` from an earlier run on `macos-arm64-b`. `macos-arm64-a`
reported `3.442e-16`. On 2026-12-09, `sweep.py` (which rebuilds and runs the
bench) gave `3.442e-16` on **both** `macos-arm64-a` and `macos-arm64-b`. So the value is not
fixed per host: it varies at round-off level (≈1.7e-16 steps, i.e. one or two
ulp-scale terms), and builds on the same host have produced both values. Both
are more than 190× below the `1e-13` band. No other row changed between these
runs.

## Plots

![B2 aliasing suppression and interpolation convergence](plots/b2_aliasing_and_interp.png)

![Compaction work RK3 temporal and transient MMS spatial convergence](plots/compaction_work_convergence.png)

## Reproducing

```bash
cargo run --release --example bench_f1_b2_compaction_gate > examples/bench_f1_b2_compaction_gate/results.csv
python3 examples/bench_f1_b2_compaction_gate/sweep.py examples/bench_f1_b2_compaction_gate/results.csv
```

`sweep.py` with no argument runs the bench binary itself (this is how
`examples/ci_validation.py --suite full` calls it); `sweep.py -` reads the bench
output from stdin. stdin is never read implicitly. If any required row group is
missing (empty input, wrong file, truncated run), the script prints which groups
are missing and `GATE STATUS: FAIL (incomplete input; nothing was gated)`, then
exits 2. It never crashes and never passes silently.

matplotlib is optional. The gate verdict is computed before any plotting. If
matplotlib cannot be imported (as with the system python on the Mac minis),
the summary prints `Plots : SKIPPED (...)` and the PASS/FAIL verdict is
unchanged. To regenerate the PNGs, use a python that has it, for example
`uv run --with matplotlib python3 examples/bench_f1_b2_compaction_gate/sweep.py ...`.

## Honest read

- B2 conservation, adjointness, and aliasing suppression are verified on uniform
  Cartesian meshes; non-uniform/stretched meshes are not exercised here.
- Compaction work `-p ∂ε/∂t` is verified against prescribed analytic `ε(x, t)`
  (both 0-D adiabatic compression and 1-D transient MMS); two-way coupled
  deforming porous mechanics with live solid constitutive stresses belongs to
  Rung F4.
