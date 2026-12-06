# dev_couple_peri_cfd Scientific Validation

This document is restricted to physical/scientific validation and cross-code
comparisons for the volume-fraction peridynamics ↔ compressible CFD coupling.
Each benchmark added here compares a coupled simulation against an analytical
physical solution, an experimental or empirical reference, or an independent
solver.

Numerical verification — volume conservation, MPI decomposition invariance,
adjoint interpolation accuracy, free-stream preservation (`p ∇ε` well-balancing),
and Method of Manufactured Solutions (MMS) order-of-accuracy gates — is tracked
separately in [`VERIFICATION.md`](VERIFICATION.md).

## Evidence tiers (DIRT standard)

1. **Analytical** — closed-form physical solution of the governing PDE/ODE.
2. **Cross-code** — agreement with an independent solver under a shared closure.
3. **Empirical / law / qualitative** — correlation, scaling exponent, or trend.

## Status along the coupling ladder

| Rung | Scope | Validation status |
|---|---|---|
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
| [`bench_f3_throughflow_slab`](bench_f3_throughflow_slab/README.md) | Analytical (steady LTNE BVP: Amiri & Vafai 1994; Nield & Bejan 2017, §2.2) | `low_ntu` grid/horizon orders `T_g = 0.947`, `T_s = 0.997`; `N = 128` L2 `T_g = 2.641e-3`, `T_s = 7.079e-3`; `N = 64` across 3 NTU regimes (`Re_p = 412..1094`): max L2 `T_g = 8.370e-3`, `T_s = 1.446e-2`, max flux balance err `1.293e-4` | order `≥ 0.85`; `N = 64` L2 `≤ 1.5e-2`; `N = 128` L2 `≤ 8.0e-3`; flux balance `≤ 2.0e-2` | **PASS** |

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
