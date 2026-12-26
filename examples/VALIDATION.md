# dev_couple_peri_cfd Scientific Validation

This document is restricted to physical/scientific validation and cross-code
comparisons for the volume-fraction peridynamics ↔ compressible CFD coupling.
Each benchmark added here compares a coupled simulation against an analytical
physical solution, an experimental or empirical reference, or an independent
solver.

Numerical verification — volume conservation, MPI decomposition invariance,
adjoint interpolation accuracy, free-stream preservation (`p ∇ε` well-balancing),
quasi-steady / dual-time BDF1/BDF2 advance (`bench_f2_quasi_steady_advance`),
and Method of Manufactured Solutions (MMS) order-of-accuracy gates — is tracked
separately in [`VERIFICATION.md`](VERIFICATION.md). The runnable CI validation
driver and sweep manifest live in [`ci_validation.py`](ci_validation.py)
(`python3 examples/ci_validation.py --suite smoke|full` or `--list`).

## Evidence tiers (DIRT standard)

1. **Analytical** — closed-form physical solution of the governing PDE/ODE.
2. **Cross-code** — agreement with an independent solver under a shared closure.
3. **Empirical / law / qualitative** — correlation, scaling exponent, or trend.

## Status along the coupling ladder

| Rung | Scope | Validation status |
|---|---|---|
| F0 | **First headline test**: compressible gas flow through a compressible porous PD solid ($\phi_0 = 0.14, \nu = 0.20$, Davies fibrous permeability), clamped downstream | **PASS (4/4 gates)** — Gates 1, 2, 4 below + Gate 3 (`6.53e-15` / `9.87e-13` / `5.75e-15`) in [`VERIFICATION.md`](VERIFICATION.md); 1080p 2-D MP4 delivered |
| F1 | Conservative solid-volume deposition, adjoint gas interpolation, `grass_multi` host, well-balanced volume-averaged Euler (`p ∇ε`) | Numerical verification only — all 3 gates **PASS** in [`VERIFICATION.md`](VERIFICATION.md) |
| F2 | Darcy–Forchheimer momentum exchange (porous-slab pressure drop vs. analytic over Re sweep; momentum conservation; static load under imposed Δp) | **PASS** — Gate 1 & Gate 3 below; Gate 2 in [`VERIFICATION.md`](VERIFICATION.md) |
| F3 | Two-temperature heat exchange + solid conduction (equilibration ODE; steady throughflow slab) | **PASS** — see Rung F3 section below & [`VERIFICATION.md`](VERIFICATION.md) |
| F4 | Two-way deforming porous solid compacting under compressible flow (horizon / `m` / grid convergence) | Pending |
| F5 | Mass source from solid decomposition (global mass/energy conservation) | Pending |
| F6 | High-speed compressible flow over a porous plug (impermeable stagnation limit) | Pending |

**Honest read:** Rung F1 establishes that the coupling seam and volume-averaged
Euler operator are conservative, well-balanced, and formally 2nd-order accurate.
Rung F2 validates steady Darcy–Forchheimer / Ergun momentum exchange and total
fluid-to-solid load transfer (`F_drag - V ∇p`) for stationary porous solids.
Rung F3 validates two-temperature (LTNE) interphase heat exchange (Wakao, Kaguei
& Funazkri 1979; Gunn 1978) coupled with `peri_thermal` nonlocal solid conduction
against closed-form analytical ODE/BVP solutions, and verifies total energy
conservation to floating-point round-off. Deforming porous compaction (Rung F4),
mass sources (Rung F5), and high-speed stagnation heating (Rung F6) remain
pending.

---

**Current status (2026-12-26).** The dependencies moved to soil `f3809d9`,
dev_soil_peri `c2decc6` and dev_field_efvm `ddccf51b`. Only 2-D state-based solids changed:
they are now in plane strain. See the status section of
[`VERIFICATION.md`](VERIFICATION.md) for what was re-measured.
`bench_multirate_long_duration` fails, with the old versions as well.

## Summary ledger (Rung F2)

All Rung F2 sweeps were executed in `--release` mode on **`Elizabeths-Mac-Mini`**
/ **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`) and verified with their
`sweep.py` scripts.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f2_darcy_forchheimer_sweep`](bench_f2_darcy_forchheimer_sweep/README.md) | Analytical + Ergun (1952) cross-check | `DF_SWEEP` max rel err `3.035e-3` (`Re_K ∈ [0.0189, 14.3]`); `ERGUN_SWEEP` max rel err `1.112e-2` (`Re_K ∈ [0.027, 21.3]`); `GRADED` two-layer err `1.570e-2`; `GRID_CONV` `1.30% → 0.63% → 0.27%` (`N_x = 40, 80, 160`) | max rel `Δp` error `≤ 2.0 %` across all sweeps | **PASS** |
| [`bench_f2_static_pressure_load`](bench_f2_static_pressure_load/README.md) | Analytical + negative control | Positive (`φ ∈ {0.14, 0.30, 0.50}`, `Δp ∈ {200, 1000, 5000} Pa`): `F_total / F_expected ∈ [0.9991, 1.0004]`, `u_sup` rel err `3.01e-3 – 8.55e-3`; neg. control (omit `-V ∇p`): `0.8618 / 0.7015 / 0.5000` (misses load by `φ`) | `\|F_total/F_expected - 1\| ≤ 2.0 %`; `u_sup` err `≤ 2.0 %`; neg. control within `2.0 %` of `ε` | **PASS** |

## Rung F2 — Darcy–Forchheimer Momentum Exchange

### 1. Steady porous-slab pressure drop vs. analytic Darcy–Forchheimer and Ergun (1952)

[`bench_f2_darcy_forchheimer_sweep`](bench_f2_darcy_forchheimer_sweep/README.md)
validates `crates/peri_cfd/src/drag.rs` coupled through `grass_multi` against
the exact compressible Darcy–Forchheimer momentum integral across three decades
of Forchheimer Reynolds number `Re_K = ρ β_F K u_sup / μ` (Darcy-dominated →
transition → Forchheimer-dominated):

- **Per-point constant permeability law** (`φ = 0.14`, `K = 1e-7 m²`,
  `β_F = 150 m⁻¹`, `N_x = 160`): max relative `Δp` error **`0.30 %`** across
  all 10 points (`Re_K ∈ [0.0189, 14.3]`).
- **Ergun (1952) packed-bed cross-check** (`φ = 0.55`, `d = 4 mm`,
  `N_x = 160`): max relative `Δp` error **`1.11 %`** across all 10 points
  (`Re_K ∈ [0.027, 21.3]`, `Re_p ∈ [2.3, 1830]`).
- **Spatially varying two-layer per-point permeability** (`K_1 = 1e-7 m²`,
  `K_2 = 4e-8 m²`): relative `Δp` error **`1.57 %`**.
- **Mesh refinement** (`N_x ∈ {40, 80, 160}` at `Re_K ≈ 1.9`): error decreases
  monotonically **`1.30 % → 0.63 % → 0.27 %`**.

![Darcy-Forchheimer and Ergun Re sweep](bench_f2_darcy_forchheimer_sweep/plots/darcy_forchheimer_re_sweep.png)

![Axial pressure profiles for uniform and graded slabs](bench_f2_darcy_forchheimer_sweep/plots/slab_pressure_profile.png)

**Honest read:** 1-D steady flow through a stationary porous slab with uniform
cell-centered PD points. Multi-dimensional porous geometries and deforming
skeletons (`∂ε/∂t ≠ 0`) are deferred to Rung F4.

### 2. Static porous solid load under an imposed pressure difference

[`bench_f2_static_pressure_load`](bench_f2_static_pressure_load/README.md)
applies `PressureInlet` (`p_in = p_out + Δp`) and `PressureOutlet` (`p_out`)
across a static porous slab coupled through `grass_multi`, measuring the total
force received by the PD points (`atoms.force = F_drag - V_p ∇p`):

- Across `φ ∈ {0.14, 0.30, 0.50}` and `Δp ∈ {200, 1000, 5000} Pa`, total load
  satisfies `F_total / F_expected ∈ [0.9991, 1.0004]` (**max error `0.09 %`**),
  with drag carrying `≈ ε` and `-V_p ∇p` carrying `≈ φ` of the total load, and
  steady superficial velocity matching the analytic Darcy–Forchheimer root
  within **`0.85 %`**.
- **Negative controls** (`include_pressure_grad = false`): omitting `-V_p ∇p`
  reduces the PD support load to `0.8618`, `0.7015`, and `0.5000` of
  `F_expected` for `φ = 0.14, 0.30, 0.50` — missing the exact solid fraction `φ`.

![Static porous solid load partition and negative control](bench_f2_static_pressure_load/plots/static_pressure_load.png)

**Honest read:** validates total fluid-to-solid load transfer on a static
(clamped) porous solid; internal solid stress and elastic/compaction
deformation under this load belong to Rung F4.

---

## Rung F3 — Two-Temperature (LTNE) Heat Exchange & `peri_thermal` Solid Conduction

All Rung F3 sweeps were executed in `--release` mode on
**`Elizabeths-Mac-Mini`** (`arm64-apple-darwin`) and verified with their
`sweep.py` scripts.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f3_thermal_equilibration`](bench_f3_thermal_equilibration/README.md) | Analytical (ODE) + energy conservation | Min temporal order `1.0069` (`WakaoKaguei` & `Gunn` × `Euler` & `RK3`); finest-`Δt` max rel err `2.797e-4`; equilibration energy err `2.007e-14`; active-conduction + MUSCL RK3 energy err `5.387e-15` | order `≥ 0.95`; finest err `≤ 5.0e-3`; energy err `≤ 1.0e-13` | **PASS** |
| [`bench_f3_throughflow_slab`](bench_f3_throughflow_slab/README.md) | Analytical (steady LTNE BVP: Amiri & Vafai 1994; Nield & Bejan 2017, §2.2; `FixedLayerMode::Mirror` collar) | `low_ntu` grid/horizon orders `T_g = 1.379`, `T_s = 2.081` (`O(δ²)` confirmed); `N = 128` L2 `T_g = 3.674e-4`, `T_s = 8.291e-5` (85× lower than constant collar); `N = 64` across 3 NTU regimes (`Re_p = 412..1094`): max L2 `T_g = 1.231e-3`, `T_s = 3.409e-4`, max flux balance err `1.522e-4` | order `T_g ≥ 0.85`, `T_s ≥ 1.80`; `N = 64` L2 `≤ 1.5e-2`; `N = 128` L2 `≤ 8.0e-3`; flux balance `≤ 2.0e-2` | **PASS** |

![Two-temperature thermal equilibration vs analytic ODE](bench_f3_thermal_equilibration/plots/thermal_equilibration.png)

![Steady throughflow LTNE temperature profiles](bench_f3_throughflow_slab/plots/throughflow_profiles.png)

![Grid and horizon convergence for steady LTNE porous slab](bench_f3_throughflow_slab/plots/throughflow_convergence.png)

**Honest read:** Rung F3 validates low-Mach (`Ma ≈ 0.014`) 1-D steady
advective-conductive LTNE coupling and spatially uniform equilibration using
Wakao–Kaguei (1979) and Gunn (1978) correlations. Schumann (1929) treats the
transient zero-conduction (`k_s = 0`) step response (whose steady state is
trivial); the steady finite-conduction LTNE BVP used here exercises both
interphase heat transfer and `peri_thermal` conduction simultaneously.
Transient thermal fronts with advection, simultaneous Darcy–Forchheimer
pressure drop, and deforming solids belong to later rungs (Rung F4+).

---

## Rung F0 — First Headline Test: Compressible Gas Flow Through a Deforming Compressible Porous PD Block

[`bench_f0_deformed_porous_block`](bench_f0_deformed_porous_block/README.md) couples the full volume-averaged compressible Euler solver (`dev_field_efvm` + `peri_cfd::euler_porous`) with a compressible ordinary state-based linear peridynamic solid (`dev_soil_peri::peri_state`, $\phi_0 = 0.14$, $\nu = 0.20 < 0.5$, finite bulk modulus) and Davies (1952/1953) + Ward (1964) fibrous-medium permeability evaluated at the local deformed solid volume fraction $\phi = 1 - \varepsilon$. All sweeps ran in `--release` mode on **`Elizabeths-Mac-Mini`** / **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`).

| Gate | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| Gate 1 (Rigid Davies–DF Re/Mach sweep) | Analytical (compressible integral) | Max rel. $\Delta p$ err `0.430%` ($M_{\text{in}} \in [0.0057, 0.216]$, $\mathrm{Re}_K \in [0.032, 1.21]$); $\max(\Delta\rho/\rho) = 37.96\%$ (4 cases $> 10\%$); grid conv `0.838% → 0.340% → 0.125%` | Max rel. err $\le 2.5\%$, $\max(\Delta\rho/\rho) > 10\%$ | **PASS** |
| Gate 2 (One-way clamped column, $\nu = 0.20$) | Analytical (quadratic $u_x$, linear $\theta$) | $\delta$-conv order `1.155`, finest L2 $u_x = 2.33\%$, $\theta = 2.18\%$; $m$-conv step diff drops `3.0×`; reaction err `6.07e-10` | Finest L2 $\le 2.5\%$, order $\ge 0.85$, rxn $\le 10^{-8}$ | **PASS** |
| Gate 4 (Two-way coupled compaction vs one-way, B2 $C^1$ vs Trilinear $C^0$) | Coupled contrast + grid/$\delta$ convergence | **B2 ($C^1$):** high-compressibility ($\Delta\rho/\rho = 20.78\%$): $\Delta p$ `+6.46%`, compaction `+4.63%`, $\phi_{\max} = 0.1761$, $\theta_{\min} = -17.96\%$, interior $\phi(x)$ ripple `0.91%` max / `0.35%` RMS (`0` dips; `8.6×` / `8.2×` below Trilinear `7.77%` / `2.82%`). Over $N_{x,\text{pd}} = 16, 32, 64$ ($N_{x,\text{cfd}} = 3 N_{x,\text{pd}}$): $\Delta p$ `21.70 → 22.05 → 22.23 kPa` (`0.3565 → 0.1765 kPa`, `2.02×` drop); compaction `8.3135% → 8.2684% → 8.2235%` (`0.0451% → 0.0449%`, monotonic). **Trilinear ($C^0$):** also **PASS** ($\Delta p$ `+6.03%`, compaction `+4.15%`, monotonic ladder) | Two-way shift $\ge 2\%$, $\Delta\rho/\rho > 10\%$, monotonic step drop in both $\Delta p$ & compaction | **PASS** |

![Gate 1 rigid Davies–DF Re/Mach sweep](bench_f0_deformed_porous_block/plots/gate1_rigid_re_mach_sweep.png)

![Gate 4 two-way coupled compaction](bench_f0_deformed_porous_block/plots/gate4_twoway_compaction.png)

![2-D two-way coupled animation poster frame](bench_f0_deformed_porous_block/plots/poster_frame.png)

*Full 1080p H.264 animation (12.6 s, 2.72 MB, true scale 1.0×): [`deformed_porous_block_2d.mp4`](bench_f0_deformed_porous_block/deformed_porous_block_2d.mp4).*

**Honest read:** All four gates pass their strict bands without relaxation: Gates 1 and 2 match closed-form analytical references with full gas compressibility ($\Delta\rho/\rho$ up to $37.96\%$) and compressible state-based LPS solid mechanics ($\nu = 0.20$), Gate 3 holds global momentum balance to floating-point round-off for both `Trilinear` and `QuadraticBSpline` (B2: `1.13e-13` clamp, `1.24e-14` gas flux; see [`VERIFICATION.md`](VERIFICATION.md)), and Gate 4 shows monotonic grid/$\delta$ convergence, clear two-way compaction feedback (B2: `+6.46%` $\Delta p$, `+4.63%` compaction), and `8.6×` max / `8.2×` RMS suppression of the $C^0$ interior $\phi(x)$ cell-boundary ripple (`7.77% → 0.91%`, `0` dips). Remaining limitations: purely mechanical (no heat/damage/mass loss), 1-D-like uniaxial validation for quantitative gates (2-D flow-around-block is demonstrated in the animation), and ~1-cell wider smooth face transition with B2's 3-cell stencil.

---

## Rung F3 (Gate 3) — Transient Zero-Conduction Schumann (1929) Step Response

[`bench_f3_schumann`](bench_f3_schumann/README.md) validates transient 1-D
advective–interphase heat exchange with zero solid conduction (`k_s = 0`)
coupled through `couple_peri_cfd_thermal` (`VolumeAveragedMusclPlugin` + HLLC +
TVD-RK3 + `peri_thermal`) against the exact Bessel-series step-response
solution of Schumann (1929, *J. Franklin Inst.* 208(3), 405–416). All runs
executed in `--release` mode on **`Elizabeths-Mac-Mini`** (`arm64-apple-darwin`)
and were gated with `bench_f3_schumann/sweep.py`.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f3_schumann`](bench_f3_schumann/README.md) | Analytical (transient PDE Bessel series, Schumann 1929) | Rust vs. Python Bessel cross-check `5.551e-15`; `NTU = 2.0` grid conv (`N_x = 32..256`): `Θ_g` order `1.195` (`1.873e-3 → 1.603e-4`), `Θ_s` order `1.491` (`1.613e-3 → 7.284e-5`); `N_x = 128` across `NTU ∈ {1, 2, 4}` + live `WakaoKaguei` (`Re_p = 1662`): max snap L2 `(2.716e-4, 2.162e-4)`, max breakthrough L2 `(2.341e-3, 2.071e-3)` | Cross-check `≤ 1e-12`; order `≥ 0.85` (monotonic); `N = 256` snap L2 `≤ 5e-3`; `N = 128` snap & breakthrough L2 `≤ 1e-2` | **PASS** |

![Schumann (1929) outlet breakthrough curves](bench_f3_schumann/plots/schumann_breakthrough.png)

![Schumann (1929) transient axial temperature profiles](bench_f3_schumann/plots/schumann_profiles.png)

![Schumann (1929) spatial grid convergence](bench_f3_schumann/plots/schumann_convergence.png)

**Honest read:** Validates the transient zero-conduction (`k_s = 0`) low-Mach
(`Ma ≈ 0.029`), small-step (`ΔT/T_0 = 3.3e-4`) Schumann (1929) problem for both
constant `h_v` and live `WakaoKaguei` (1979) closures. The initial inlet step
advects as a contact discontinuity with standard `O(Δx)` MUSCL front smearing
right at `z = 0`, so breakthrough L2 is gated on `z_out ≥ 0.25` and spatial
convergence on `z_ref ∈ {1, 2, 3}` (while plotting the full `z ∈ [-1, z_max]`
history). Finite solid conduction is validated separately in
`bench_f3_throughflow_slab`.

---

## Multirate Long-Duration Heating, 2-D/3-D Deforming Skeletons & MPI (`bench_multirate_long_duration`)

[`bench_multirate_long_duration`](bench_multirate_long_duration/README.md)
demonstrates generic multirate coupling (`crates/peri_cfd/src/multirate.rs`) for
(1) `50 s` porous-slab heating (`φ = 0.14`, `T_s0 = 300 K`, `T_in = 600 K`,
characteristic BCs, Darcy–Forchheimer drag, `WakaoKaguei` LTNE with
`PointImplicitLtnePlugin`, `peri_thermal` conduction, and generic point gas
mass/energy release), (2) 2-D (`24×6×1`) and 3-D (`16×6×6`, `16×4×4` in the table) deforming
thermo-mechanical porous skeletons (`peri_state` + `peri_thermal` with live
`∂ε/∂t ≠ 0` and `-p ∂ε/∂t` compaction work), and (3) 1/2/4-rank MPI
(`--features mpi-routing`) adaptive multirate invariance (`1×1×1`, `2×1×1`,
`2×2×1` with misaligned SOIL/CFD x-cuts). Sweeps ran in `--release` mode on
**`Elizabeths-Mac-Mini`** / **`Elizabeths-Mac-Mini-2`** (`aarch64-apple-darwin`):

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_multirate_long_duration`](bench_multirate_long_duration/README.md) | Short-window RK3 equivalence + halving convergence + 50 s global conservation + 2-D/3-D deforming (`deps_dt != 0`) + 1/2/4-rank MPI invariance | 1-D `50 s` adaptive (`117` exch, `2.23 s` wall, **`367.1×`** proj. speed-up): mass `3.79e-6`, coupled E `3.19e-6`, solid E `3.70e-16`; 2-D/3-D deforming (`live ∂ε/∂t ≠ 0`): `u_x = 2.87 / 5.91 mm`, `peak |∂ε/∂t| = 0.80 / 1.80 s⁻¹`, mass `3.40e-6 / 5.50e-6`, coupled E `1.32e-6 / 1.05e-6`, solid E `5.50e-17 / 3.48e-16`, monotone 2-D halving; 1/2/4-rank MPI (`49` exch, exact `Δt_exch` match): `max |ΔT_s| = 9.65e-8 K`, `max |ΔT_g| = 8.04e-8 K`, `ddp = 1.09e-11`, `y`-spread `5.21e-9 K`, mass `≤ 2.88e-9`, coupled E `≤ 9.70e-10` | Short `≤ 2% / 0.5% / 1%`; order `≥ 0.85`; `t_end ≥ 40 s`; deforming `u_x ≥ 1 mm`, `|∂ε/∂t| ≥ 1e-3`, coupled E `≤ 1e-3`; MPI `|ΔT| ≤ 1e-6 K`, `ddp ≤ 1e-7`, `y`-spread `≤ 1e-5 K`, mass `≤ 1e-4`, solid E `≤ 1e-12` | **FAIL** since 2026-12-11; the values are from 2026-12-07 |

![Generic 50 s multirate porous-slab heating](bench_multirate_long_duration/plots/long_duration_heating_50s.png)

![2-D and 3-D deforming thermo-mechanical porous skeletons](bench_multirate_long_duration/plots/deforming_thermo_mechanical_2d_3d.png)

![1/2/4-rank MPI adaptive multirate invariance](bench_multirate_long_duration/plots/mpi_multirate_invariance.png)

**This benchmark fails at present**: the quasi-steady gas solve is no longer accepted as
converged (see [`VERIFICATION.md`](VERIFICATION.md)). The table, the plots and the
paragraph below describe the run of 2026-12-07, whose 2-D solids had 3-D neighbourhoods
and whose 3-D and halving cases used solids that were too narrow; the corrected 2-D values are
in the same file.

**Honest read:** validates multirate coupling fidelity against fully
time-accurate explicit RK3 on a short window, verifies global mass/energy
conservation over a `50 s` heating transient, demonstrates live `∂ε/∂t ≠ 0`
compaction-work closure on 2-D and 3-D `peri_state` + `peri_thermal` skeletons,
and proves 1/2/4-rank MPI adaptive multirate invariance to `O(10⁻⁸ K)`. See
[`VERIFICATION.md`](VERIFICATION.md) for the full convergence, deforming, and
MPI ledger.

---

## Rung F6 — Volume-Fraction Interface Convective Wall Heat-Flux Verification

[`bench_f6_fraction_interface_heatflux`](bench_f6_fraction_interface_heatflux/README.md)
verifies convective wall heat flux into an impermeable rigid isothermal body
represented **only** by deposited solid volume fraction (`φ -> 1, K -> 0`)
against analytical solutions (White Couette, Blasius–Pohlhausen flat plate,
2-D planar Fay–Riddell) and sharp-wall `dev_field_efvm` references
(`IsothermalWall` and `IsothermalGhostCellIbmPlugin`), diagnosing smeared-interface
thermal resistance, LTNE `h_sv`, Darcy drag leakage, and kernel width, and
gating the conservative `InterfaceAwareSubcell` + `InterfaceSharpeningConfig` +
`VolumeAveragedConfig::impermeable_phi_threshold` remedy. The table was measured
in `--release` mode on x86_64 Linux on 2026-12-26.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f6_fraction_interface_heatflux`](bench_f6_fraction_interface_heatflux/README.md) (Couette, Flat Plate, Mach 5 Cylinder, Sutherland, Conjugate `peri_thermal`, Global Energy) | Analytical + cross-code (`dev_field_efvm` `IsothermalWall` / `IsothermalGhostCellIbmPlugin` / `GhostCellIbmPlugin` + `SolidWallThermal::Field` + `SolidWallInviscidFluxPlugin`) | **Global energy conservation:** `≤ 9.97e-16` (constant-property) and `1.17e-15 – 1.67e-15` (Sutherland + active `peri_thermal`, **PASS**). **Couette (`Br = 2.261`):** `-0.0086%` at `Ny = 64` (**PASS**). **Flat plate (`Re_L = 2000`):** `L3` (`144×72`) `-1.27%` vs BP / `+0.50%` vs sharp (**PASS**). **Mach 5 cylinder (constant-property `C3`, `120×72`):** `+5.81%` `q_stag` / `+5.12%` `Q_span` vs sharp IBM (**PASS**). **Sutherland (`Viscosity::Sutherland`, `Pr = 0.71`):** Couette (`300–900 K`) `-0.028%` at `Ny = 32`; Mach 5 cylinder (`μ` ratio `3.56×`, `C3` `120×72`) **`+3.53%` `q_stag` (`6.31e3` vs `6.10e3`) / `+3.20%` `Q_span` (`4.19e2` vs `4.06e2`)** vs sharp IBM (**PASS**). **Conjugate `peri_thermal` (`CONJUGATE_IMPERMEABLE`, `SolidPointImplicitLtnePlugin`, `RadialFixedLayer::mirror` on `r = R_core`):** 1-D Sutherland Couette (`T_w^* = 691.07 K`, `Ny = 32`) `Trilinear` and `QuadraticBSpline` `-1.72%` `dT_w` / **`+2.25%` `q_w`** (**PASS**); 2-D Mach 5 cylinder (`C3` `120×72`, `k_s = 0.25`, `Trilinear`) **`+5.61%` `q_stag` (`3.487e3` vs `3.302e3`) / `+4.38%` `Q_span` (`287.30` vs `275.24`) / `-3.37%` `dT_w,stag` (`744.42` vs `759.94 K`)**, `solid_bal = 3.44%`, `cons_err = 0.000e0` (**PASS**) | Energy `≤ 1e-13`; Couette & 1-D CHT `≤ 5%` (`≤ 2%` fine); flat plate, cylinder & 2-D CHT `≤ 10%` | **PASS** (all 6 gates) |

![Couette volume-fraction interface diagnostics](bench_f6_fraction_interface_heatflux/plots/couette_diagnostics.png)

![Flat-plate boundary-layer heat flux](bench_f6_fraction_interface_heatflux/plots/flat_plate_heatflux.png)

![Mach 5 cylinder stagnation heat flux](bench_f6_fraction_interface_heatflux/plots/cylinder_stagnation_heatflux.png)

![Variable-property Sutherland viscosity and conductivity verification](bench_f6_fraction_interface_heatflux/plots/sutherland_verification.png)

![Conjugate peri_thermal solid conduction verification](bench_f6_fraction_interface_heatflux/plots/conjugate_peri_thermal.png)

The paragraph below quotes the earlier record of 2026-12-08; the
[benchmark README](bench_f6_fraction_interface_heatflux/README.md) lists what moved. On
the coarse cylinder grids the conjugate `q_stag` overshoot is now `+10.44%` to `+13.67%`,
and `dT_w,stag` on `C1` is `-13.77%`.

**Honest read:** `InterfaceAwareSubcell` (with geometric normal projection) +
`InterfaceSharpeningConfig` (with cell-exact point-implicit drag eliminating
solid-cell slip and `CONJUGATE_IMPERMEABLE` surface-only heat exchange
eliminating interior trapped-gas thermal short-circuiting) + curved-interface
normal-projected `impermeable_phi_threshold` inviscid reflection closes all six
gates without relaxing any pass band: Couette (`< 0.01%` at `Ny = 64`,
monotonic), flat-plate `L1–L3` (`+1.36%` vs sharp wall, `-0.42%` vs Pohlhausen
at `144×72`), global energy conservation (`≤ 9.96e-16` constant-property;
`≤ 1.67e-15` Sutherland + active `peri_thermal`), constant-property Mach 5
cylinder `C1–C3` (`C3` `+5.80%` `q_stag` / `+5.05%` `Q_span`), variable-property
Sutherland Couette (`-0.028%` at `Ny = 32`) & Mach 5 cylinder (`C3` `+4.32%`
`q_stag` / `+3.87%` `Q_span`), and conjugate `peri_thermal` 1-D Sutherland
Couette (`Ny = 32`, `mini-2`: `+1.18%` / `+1.11%` `q_w`, `-3.18%` / `-3.34%` `dT_w`) &
2-D Mach 5 cylinder with `RadialFixedLayer::mirror` on `r = R_core` (`C3`, `mini-1`:
`+5.60%` `q_stag` / `+3.97%` `Q_span` / `-4.35%` `dT_w,stag`, `solid_bal = 1.72%`,
`cons_err = 0.000e0`). Remaining honest weaknesses: `NearestCell` has higher
curved-surface staircase error (`+13.5%` `Q_span` on `C2`) than smooth
`Trilinear`/`QuadraticBSpline`; and on coarse/intermediate cylinder grids
(`C1` `50×30`, `C2` `80×48`), removing the `O(δ)` constant-core insulation bias
via `RadialFixedLayer::mirror` exposes a `+10.27%`–`+12.97%` staircase overshoot
on conjugate `q_stag` (`QuadraticBSpline` `C2` is `+10.28%`, `Q_span` is
`+0.41%`–`+4.67%`) before converging cleanly inside `≤ 10%` at `C3` (`+5.60%`).
