# `bench_f2_quasi_steady_advance` — Quasi-Steady & Dual-Time Sub-Cycled Porous-Flow Advance Gate

## Purpose

Verifies and validates the generic quasi-steady and Jameson (1991) dual-time
porous-flow advance driver (`crates/peri_cfd/src/quasi_steady.rs`) across a
`10^4×` macroscopic-to-acoustic timestep-ratio sweep
(`Δt_solid / Δt_acoustic ∈ [1, 10^4]`).

All scratch and physical-time history buffers live in flat Structure-of-Arrays
(SoA) columns (`QuasiSteadySoaBuffers`), performing zero heap allocations after
initial sizing and using no `f64` atomics for future GPU compatibility.

## Gates & Pass Bands

Executed in `--release` mode on **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`):

| Gate | Reference | Measured result | Pass band | Status |
|---|---|---|---|---|
| Gate 1a: 1-D Darcy–Forchheimer `10^4×` ratio sweep (`QuasiSteady` + Weiss–Smith) | Compressible DF integral + explicit RK3 (`N_x = 80`) | `Δp` err vs analytic `0.549%`; vs RK3 `1.310e-4`; profile L2 `2.256e-6`; load `0.99986`; cold `2,775` (down from `23,225` unpreconditioned, `8.4×` fewer) / warm `25` substeps across `1.0× – 9,918.5×` | analytic `≤ 2.0%`; vs RK3 `≤ 1e-3`; prof L2 `≤ 1e-3`; load `1 ± 0.02`; warm `< 0.25 × cold` | **PASS** |
| Gate 1b: 1-D Darcy–Forchheimer steady recovery (`DualTime BDF2` + Weiss–Smith) | Compressible DF integral + explicit RK3 (`N_x = 80`) | `Δp` err vs analytic `0.552% – 0.561%`; vs RK3 `8.037e-5 – 3.884e-4`; prof L2 `1.471e-6 – 7.320e-6`; load `0.99986`; cold `23,625 / 6,875 / 3,700` (down from `173,750 / 117,000 / 60,100`) across `100× – 10,009×` | analytic `≤ 2.0%`; vs RK3 `≤ 1e-3`; prof L2 `≤ 1e-3`; load `1 ± 0.02` | **PASS** |
| Gate 1c: Grid convergence at `10^4×` | Compressible DF integral | `N_x = 40 → 80 → 160`: `1.276% → 0.549% → 0.246%` (`1,050 / 2,775 / 9,525` cold substeps vs `15,700 / 23,225 / 30,000` unpreconditioned) | monotonic, finest `≤ 1.0%` | **PASS** |
| Gate 1d: Truncated negative control (`max_substeps = 5`) | Convergence monitor | `converged = false`, `Δp` rel err `92.05%` | `converged = false`, err `≥ 10%` | **PASS** |
| Gate 2: Steady 1-D LTNE throughflow slab (`100× – 10,000×`) | Amiri & Vafai (1994) / Nield & Bejan (2017, §2.2) + explicit RK3 (`N_x = 64`, `WakaoKaguei` + `peri_thermal`) | `L2(T_g) = 9.951e-4`, `L2(T_s) = 3.636e-4`, vs RK3 `(1.409e-4, 2.213e-4)`, flux balance `5.744e-4`, mean `10.2` CFD substeps/macro step (`978×` fewer than explicit at `10^4×`) | analytic L2 `≤ 1.5e-2`; vs RK3 `≤ 2.0e-3`; flux `≤ 2.0e-2` | **PASS** |
| Gate 3: Dual-time transient relaxation (`BDF1` & `BDF2`) | Exact DF relaxation ODE + explicit RK3 | BDF1 order `0.978`; BDF2 order `2.016`; BDF2 finest err vs RK3 `9.538e-4` | BDF1 `≥ 0.90`; BDF2 `≥ 1.80`; finest `≤ 2.0e-3` | **PASS** |

## Plots

![Darcy-Forchheimer 10^4x timestep-ratio sweep](plots/df_ratio_sweep.png)

![Steady LTNE throughflow slab at 10^4x](plots/ltne_quasi_steady.png)

![Dual-time BDF1 and BDF2 transient convergence](plots/dual_time_convergence.png)

## Reproducing

```bash
# Run benchmark and regenerate CSV + plots:
python3 examples/bench_f2_quasi_steady_advance/sweep.py

# Or re-verify & re-plot from committed CSV:
python3 examples/bench_f2_quasi_steady_advance/sweep.py \
    --from-csv examples/bench_f2_quasi_steady_advance/results.csv
```

## Honest Read

- **What this proves:** At fixed solid porosity, geometry, temperature, and
  sources over macroscopic solid timesteps `Δt_solid ≫ Δt_acoustic`, the
  allocation-free SoA driver reproduces both closed-form 1-D compressible
  Darcy–Forchheimer and steady LTNE analytical solutions and matches explicit
  RK3 references to `O(10⁻⁶–10⁻⁴)` across a full `10^4×` timestep-ratio sweep,
  with `O(1)` warm-started CFD substeps per macroscopic solid step (`15–25`
  substeps instead of `10^4`). In transient regimes, Jameson dual-time
  stepping with Melson–Sanetrik–Atkins point-implicit scaling achieves full
  1st-order (`BDF1 = 0.978`) and 2nd-order (`BDF2 = 2.016`) temporal accuracy.
- **Where this test is weak:** All quantitative gates are 1-D stationary-solid
  or spatially uniform transient problems. Multi-dimensional deforming porous
  solids with active `∂ε/∂t ≠ 0` and coupled high-Mach shocks are not exercised
  here. Weiss–Smith low-Mach preconditioning with cell-local pseudo-time
  stepping and allocation-free SoA Anderson acceleration cuts cold-start
  relaxation by `8×–17×` (`O(10⁴) → O(10²–10³)` pseudo-steps, e.g., `11,460 →
  840–980` on `N_x = 40` and `23,225 → 2,775` on `N_x = 80`) while preserving
  unchanged steady-state accuracy (`O(10⁻⁴)` vs explicit RK3); multigrid or
  implicit linear solvers would be required for `O(10¹)` cold-start counts on
  very fine (`N_x ≥ 160`) meshes.
