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

Executed in `--release` mode on x86_64 Linux on 2026-12-26, with soil `f3809d9`,
dev_soil_peri `e5019b0` and dev_field_efvm `8ce189dc` (`ddccf51b` changes only
immersed-boundary code, which this benchmark does not use):

| Gate | Reference | Measured result | Pass band | Status |
|---|---|---|---|---|
| Gate 1a: 1-D Darcy–Forchheimer `10^4×` ratio sweep (`QuasiSteady` + Weiss–Smith) | Compressible DF integral + explicit RK3 (`N_x = 80`) | `Δp` err vs analytic `0.549%`; vs RK3 `4.238e-7`; profile L2 `1.674e-8`; load `0.99986`; cold `4,350 – 4,575` / warm `25` substeps across `1.0× – 9,934.6×` | analytic `≤ 2.0%`; vs RK3 `≤ 1e-3`; prof L2 `≤ 1e-3`; load `1 ± 0.02`; warm `< 0.25 × cold` | **PASS** |
| Gate 1b: 1-D Darcy–Forchheimer steady recovery (`DualTime BDF2` + Weiss–Smith) | Compressible DF integral + explicit RK3 (`N_x = 80`) | `Δp` err vs analytic `0.552% – 0.561%`; vs RK3 `8.067e-6 – 2.296e-4`; prof L2 `1.103e-7 – 4.582e-6`; load `0.99986`; cold `76,125 / 13,950 / 7,125`, warm `350 / 475 / 1,500` across `100× – 10,009×` | analytic `≤ 2.0%`; vs RK3 `≤ 1e-3`; prof L2 `≤ 1e-3`; load `1 ± 0.02` | **PASS** |
| Gate 1c: Grid convergence at `10^4×` | Compressible DF integral | `N_x = 40 → 80 → 160`: `1.276% → 0.549% → 0.248%` (`1,300 / 4,575 / 9,750` cold substeps) | monotonic, finest `≤ 1.0%` | **PASS** |
| Gate 1d: Truncated negative control (`max_substeps = 5`) | Convergence monitor | `converged = false`, `Δp` rel err `92.05%` | `converged = false`, err `≥ 10%` | **PASS** |
| Gate 2: Steady 1-D LTNE throughflow slab (`100× – 10,000×`) | Amiri & Vafai (1994) / Nield & Bejan (2017, §2.2) + explicit RK3 (`N_x = 64`, `WakaoKaguei` + `peri_thermal`) | `L2(T_g) ≤ 9.962e-4`, `L2(T_s) ≤ 3.671e-4`, vs RK3 `≤ (1.462e-4, 2.297e-4)`, flux balance `≤ 6.014e-4`; mean `30.7 / 218 / 543` CFD substeps per macro step at `100× / 1,000× / 10,000×` | analytic L2 `≤ 1.5e-2`; vs RK3 `≤ 2.0e-3`; flux `≤ 2.0e-2` | **PASS** |
| Gate 3: Dual-time transient relaxation (`BDF1` & `BDF2`) | Exact DF relaxation ODE + explicit RK3 | BDF1 order `0.978`; BDF2 order `2.016`; BDF2 finest err vs RK3 `9.538e-4` | BDF1 `≥ 0.90`; BDF2 `≥ 1.80`; finest `≤ 2.0e-3` | **PASS** |

### What changed since the previous record

Every gate still passes. The accuracy moved little, but the driver now does far
more work per step. The cause is in this repository, not in the dependencies: the
run gives the same output, digit for digit, with the previous dependency versions.
`f7267f4` and `035b40d` scale the residual by the solid timestep and always
enforce the absolute tolerance; `4984766` enforces the relative one as well.

| Quantity | Previous | Now |
|---|---|---|
| Gate 1a cold substeps | `2,775` | `4,350 – 4,575` |
| Gate 1a `Δp` vs RK3 | `1.310e-4` | `≤ 4.238e-7` |
| Gate 1b cold substeps | `23,625 / 6,875 / 3,700` | `76,125 / 13,950 / 7,125` |
| Gate 1b `Δp` vs RK3, largest | `3.884e-4` | `2.296e-4` |
| Gate 2 mean substeps per macro step | `10.2` at every ratio | `30.7 / 218 / 543` |
| Gate 2 flux balance, largest | `5.744e-4` | `6.014e-4` |
| Gate 3 orders and finest error | `0.978`, `2.016`, `9.538e-4` | unchanged |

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

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. Here `S` is about 0.01, so the agreement does not carry over to thin gas, tight bodies or coarse cells. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

- **What this proves:** At fixed solid porosity, geometry, temperature, and
  sources over macroscopic solid timesteps `Δt_solid ≫ Δt_acoustic`, the
  allocation-free SoA driver reproduces both closed-form 1-D compressible
  Darcy–Forchheimer and steady LTNE analytical solutions and matches explicit
  RK3 references to `O(10⁻⁶–10⁻⁴)` across a full `10^4×` timestep-ratio sweep,
  with `25` warm-started CFD substeps per macroscopic solid step for
  Darcy–Forchheimer flow. With heat exchange (Gate 2) the count grows with the
  timestep ratio, to `543` at `10^4×`. In transient regimes, Jameson dual-time
  stepping with Melson–Sanetrik–Atkins point-implicit scaling achieves full
  1st-order (`BDF1 = 0.978`) and 2nd-order (`BDF2 = 2.016`) temporal accuracy.
- **Where this test is weak:** All quantitative gates are 1-D stationary-solid
  or spatially uniform transient problems. Multi-dimensional deforming porous
  solids with active `∂ε/∂t ≠ 0` and coupled high-Mach shocks are not exercised
  here. Weiss–Smith low-Mach preconditioning with cell-local pseudo-time
  stepping and allocation-free SoA Anderson acceleration cuts cold-start
  relaxation by `8×–17×` (`O(10⁴) → O(10²–10³)` pseudo-steps, e.g., `11,460 →
  840–980` on `N_x = 40` and `23,225 → 2,775` on `N_x = 80`, measured with the
  earlier residual scaling and not repeated since) while preserving
  unchanged steady-state accuracy (`O(10⁻⁴)` vs explicit RK3); multigrid or
  implicit linear solvers would be required for `O(10¹)` cold-start counts on
  very fine (`N_x ≥ 160`) meshes.

## Convergence-criterion audit (`QuasiSteadyPhysicalConvergence`, 2026-12-09)

**Not re-measured.** This audit predates the residual change described above, so
its substep and refusal counts do not describe the present driver.

The driver's default stop test is the normalised residual plus the per-step
state change. That test can be met before the flow is steady. The opt-in
`QuasiSteadyPhysicalConvergence` resource adds three checks: the up/downstream
solver face mass-flux mismatch must be steady and `≤ 1e-3`, the pressure
spread `Δp` must stop changing, and on the first macro step `Δp/p_max` must be
`≥ 1e-6`. This audit re-ran every row of this ladder with the criterion on
(`QS_PHYSICAL=1`, control volume `x_span(2, nx-2)`) to find any row that had
passed only because the residual test stopped too early. Bands are unchanged.

```bash
cargo run --release --example bench_f2_quasi_steady_advance \
    > audit/legacy.csv 2> legacy.err                        # residual test only
QS_PHYSICAL=1 cargo run --release --example bench_f2_quasi_steady_advance \
    > audit/physical.csv 2> physical.err                    # + physical criterion
uv run --with matplotlib --with numpy python sweep.py --from-csv audit/<run>.csv
```

Legacy: `macos-arm64-a`, 151 s. Physical: `macos-arm64-b`, 281 s. Both use `--release`. The
`AUDIT` lines are in `audit/*.audit.txt`.

| Row | Residual-only stop vs physical stop | Gate values, legacy → physical | Verdict |
|---|---|---|---|
| Gate 1a `QuasiSteady`, `1×–10^4×` (5 rows) | The residual test stopped one check (25 substeps) before the face-flux balance held, on both the cold and the warm step (`2` refusals per row). Cold `2,800 → 2,825`, warm `25 → 50` | analytic `5.500e-3 → 5.499e-3`, vs RK3 `1.360e-4 → 8.820e-5`, profile L2 `2.393e-6 → 1.543e-6`, load `0.99986` | PASS both. **Not** false convergence: the gates pass by a wide margin either way |
| Gate 1b `DualTime BDF2` (3 rows) | Criterion not applied (`DualTime`) | identical | PASS both |
| Gate 1c grid ladder `N_x = 40/80/160` | `2/2/1` refusals, stop one check later | `1.276e-2 → 5.500e-3 → 2.480e-3` vs `1.276e-2 → 5.499e-3 → 2.480e-3` | PASS both. Not false convergence |
| Gate 1d negative control (`max_substeps = 5`) | Unconverged under both | err `92.05%` both | PASS both (still unconverged) |
| Gate 2 LTNE slab `100×/1000×/10^4×` | Every warm macro step: the residual test (`rel 1e-4`) stopped while the face-flux mismatch was still `> 1e-3` (`≈ 3` refusals per step). Mean CFD substeps `10.2 → 45.8 / 45.8 / 46.1`; macro steps to solid steady state `7,200 → 7,150` | `L2(T_g) 9.951e-4 → 9.960e-4`, `L2(T_s) 3.636e-4 → 3.667e-4`, vs RK3 `(1.409e-4, 2.213e-4) → (1.451e-4, 2.287e-4)`, flux `5.744e-4 → 5.956e-4` | PASS both. The per-step stop was premature in flux terms, but the macro-step march absorbs it, so no gate value depended on it |
| Gate 3 dual-time orders | Not applied (`DualTime`) | identical | PASS both |

**Result: no row of this ladder passed only through false convergence.** The
LTNE "mean `10.2` CFD substeps per macro step" figure in the gate table above
is the residual-only count. With the physical criterion on, it is `≈ 46`.

**Weak points of this audit:** this ladder starts every case from a gas
already moving at `u_in`, with a short (`0.5 m`) plenum and `p ≈ 1 atm`. It
does not exercise the slow low-pressure plenum-filling mode that motivated the
criterion. That mode is covered by the new regression test
`crates/peri_cfd/tests/qs_physical_convergence_tests.rs`, which starts from
rest. The low-pressure plenum ladder (`weiss_smith_sstar_and_lts_ratio_tests`,
`ladder_history_explore`) is not on `main` at the time of this audit, so it
could not be re-run here.
