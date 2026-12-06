# `bench_f3_throughflow_slab` — Steady Throughflow Porous Slab (Classical Two-Temperature LTNE)

**Rung:** F3 (Gate 2) · **Evidence tier:** Analytical (steady 1-D two-temperature LTNE boundary-value problem)

## Governing equations and classical analytical solution

For steady low-Mach 1-D gas flow at constant mass flux `ṁ'' = ε ρ u` through a
stationary porous slab `x ∈ [0, L]` (`L = 0.1 m`, `ε = 0.86`, `φ = 0.14`) with
bulk effective solid conductivity `k_{eff,s} = φ k_s` and volumetric interphase
heat-transfer coefficient `h_v`, the classical steady two-temperature (local
thermal non-equilibrium, LTNE) energy equations are (Amiri & Vafai 1994,
*Int. J. Heat Mass Transf.* 37(6), 939–954; Nield & Bejan 2017, *Convection in
Porous Media*, 5th ed., §2.2):

```text
  ṁ'' c_p dT_g/dx      = -h_v (T_g - T_s)
  -k_{eff,s} d²T_s/dx² = +h_v (T_g - T_s)
```

*(Note on Schumann 1929: Schumann's 1929 solution, J. Franklin Inst. 208(3),
405–416, treats the **transient** zero-conduction `k_s = 0` step response whose
steady state is trivial `T_g = T_s = T_in`. The steady throughflow porous slab
with finite `k_{eff,s} > 0` above is the classical steady LTNE generalization
that simultaneously exercises gas↔solid interphase exchange and `peri_thermal`
solid conduction.)*

With gas inlet `T_g(0) = T_in = 300 K`, adiabatic solid front face `T_s'(0) = 0`
(natural free PD boundary), and fixed hot solid back face `T_s(L) = T_hot = 400 K`
(enforced via an odd-reflected `peri_thermal::FixedLayer::mirror` collar on
`[L, L + 2δ]`, Oterkus, Madenci & Agwai 2014, *J. Comput. Phys.* 265, 71–96,
so that every collar point bonded to a physical point also possesses a complete
symmetric `2m` family for surface correction), the exact closed-form solution is:

```text
  α = h_v / (ṁ'' c_p),   β² = h_v / k_{eff,s}
  r_1 = (-α + √(α² + 4 β²)) / 2 > 0,   r_2 = (-α - √(α² + 4 β²)) / 2 < 0
  C_1 = (T_hot - T_in) / [(1 + r_1/α) e^{r_1 L} - (1 + r_2/α) e^{r_2 L}]

  T_g(x) = T_in + C_1 (e^{r_1 x} - e^{r_2 x})
  T_s(x) = T_in + C_1 [(1 + r_1/α) e^{r_1 x} - (1 + r_2/α) e^{r_2 x}]
```

Because **Wakao, Kaguei & Funazkri (1979)** (*Chem. Eng. Sci.* 34(3), 325–336)
defines `Re_p = ε ρ u d_p / μ_g = ṁ'' d_p / μ_g` using the superficial mass flux
`ṁ''`, and `ṁ''` is strictly constant in steady 1-D compressible flow, `h_v` is
uniform across the slab even with full compressible ideal-gas density variation!

## What it validates

1. **Grid + horizon convergence (`low_ntu`):** `N ∈ {16, 32, 64, 128}` with
   `δ = 3 Δx` (`m = 3` fixed, `δ → 0`), verifying simultaneous convergence of
   `T_g(x)` and `T_s(x)` to the exact analytical LTNE solution.
2. **LTNE regime sweep (`N = 64`):** three regimes spanning strong to tight
   gas↔solid thermal coupling (`d_p ∈ {4.0, 2.5, 1.5} mm`, `Re_p ∈ [400, 1100]`,
   inside Wakao–Kaguei's validated `15 ≤ Re_p ≤ 8500` range), plus steady-state
   global energy flux balance (`peri_thermal::plane_crossing_heat_flux` at
   `x = L` vs. gas enthalpy gain `ṁ'' c_p (T_g(L) - T_in)`).

## Pass band

| Metric | Gate |
|---|---|
| Grid + horizon convergence order (`low_ntu`, `T_g` L2) | `≥ 0.85` |
| Grid + horizon convergence order (`low_ntu`, `T_s` L2, `FixedLayerMode::Mirror`) | `≥ 1.80` |
| Relative L2 error `‖T - T_exact‖_2 / (T_hot - T_in)` at `N = 64` (all 3 regimes) | `≤ 1.5e-2` |
| Relative L2 error at `N = 128` (`low_ntu`) | `≤ 8.0e-3` |
| Steady-state global energy flux balance error at `N = 64` | `≤ 2.0e-2` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f3_throughflow_slab > examples/bench_f3_throughflow_slab/results.csv
python3 examples/bench_f3_throughflow_slab/sweep.py --from-csv examples/bench_f3_throughflow_slab/results.csv
```

## Plots

![Steady throughflow LTNE temperature profiles](plots/throughflow_profiles.png)

![Grid and horizon convergence for steady LTNE porous slab](plots/throughflow_convergence.png)

## Measured results (`Elizabeths-Mac-Mini`, `arm64-apple-darwin`)

- **Grid + horizon convergence (`low_ntu`, `N ∈ {16, 32, 64, 128}`, `δ = 3 Δx`, `FixedLayerMode::Mirror`):**
  - `T_g` L2 order = **`1.379`** (gate `≥ 0.85`), `T_s` L2 order = **`2.081`** (gate `≥ 1.80`; pairwise `T_s` L2 orders `2.098`, `2.099`, `2.040`).
  - Finest (`N = 128`): `T_g` L2 = **`3.674e-4`**, `T_s` L2 = **`8.291e-5`** (gate `≤ 8.0e-3`; **85× lower** `T_s` L2 error than the prior constant-collar baseline `7.079e-3`).
- **LTNE regime sweep (`N = 64`, Wakao–Kaguei 1979):**
  - `low_ntu` (`NTU = 1.81`, `Re_p = 1094`): `T_g` L2 = `1.006e-3`, `T_s` L2 = `3.409e-4`, flux balance err = `8.802e-5`.
  - `mid_ntu` (`NTU = 3.52`, `Re_p = 684`): `T_g` L2 = `1.231e-3`, `T_s` L2 = `2.670e-4`, flux balance err = `1.213e-4`.
  - `high_ntu` (`NTU = 7.30`, `Re_p = 412`): `T_g` L2 = `1.145e-3`, `T_s` L2 = `2.382e-4`, flux balance err = `1.522e-4`.
- **Status:** **PASS**.

## Honest read

This benchmark validates steady 1-D subsonic low-Mach (`Ma ≈ 0.014`) coupled
advection, Wakao–Kaguei interphase exchange, and nonlocal `peri_thermal` solid
conduction against an exact analytical solution. Upgrading the hot back face
from a constant `FixedLayer` collar to an odd-reflected `FixedLayerMode::Mirror`
collar of depth `2δ` removes the `O(δ)` boundary-layer shift and recovers full
2nd-order `O(δ²)` convergence in `T_s` (order `2.081`, 85× lower finest-grid L2
error). `T_g` converges at order `1.379` (up from `0.947`), limited by
first-order subsonic ghost-cell boundary treatment at the slab inlet/outlet.
Transient thermal fronts, Darcy–Forchheimer pressure drop (Rung F2), and
moving/deforming solids (Rung F4) are outside Rung F3's scope.
