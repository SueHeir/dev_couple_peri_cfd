# `bench_f3_schumann` — Transient Zero-Conduction Schumann (1929) Step Response

**Rung:** F3 (Gate 3) · **Evidence tier:** Analytical (transient 1-D two-temperature hyperbolic PDE, Bessel-series solution)

## Governing equations and classical analytical solution

For transient low-Mach, constant-property 1-D gas flow at interstitial speed
`u_g` through a stationary porous medium `x ∈ [0, L]` (`L = 0.10 m`, `ε = 0.86`,
`φ = 0.14`) with zero solid thermal conduction (`k_s = 0`), volumetric
interphase heat-transfer coefficient `h_v`, and initial uniform temperature
`T_g(x, 0) = T_s(x, 0) = T_0` subjected to a step inlet temperature
`T_g(0, t) = T_in = T_0 + ΔT` for `t > 0`, the governing two-temperature
equations are (T. E. W. Schumann 1929, "Heat transfer: a liquid flowing through
a porous prism," *Journal of the Franklin Institute* 208(3), 405–416,
doi:10.1016/S0016-0032(29)91186-8):

```text
  ε ρ_g c_{p,g} (∂T_g/∂t + u_g ∂T_g/∂x) = -h_v (T_g - T_s)
  (1 - ε) ρ_s c_s ∂T_s/∂t                = +h_v (T_g - T_s)
```

In dimensionless variables:

```text
  y = h_v x / (ṁ'' c_{p,g})                     (local NTU)
  z = (h_v / (φ ρ_s c_s)) (t - x / u_g)         (retarded dimensionless time)
  Θ_g = (T_g - T_0) / (T_in - T_0),   Θ_s = (T_s - T_0) / (T_in - T_0)
```

the PDEs reduce to `∂Θ_g/∂y = -(Θ_g - Θ_s)` and `∂Θ_s/∂z = +(Θ_g - Θ_s)` on
`y ≥ 0, z ≥ 0` (with `Θ_g = Θ_s = 0` for `z < 0` ahead of the advecting front
`x = u_g t`). The exact Bessel-series solution (Schumann 1929, eqs. 10–13) is:

```text
  Θ_s(y, z) = exp(-(y + z)) Σ_{m=1}^∞ (z/y)^{m/2} I_m(2 √(y z))
  Θ_g(y, z) = Θ_s(y, z) + exp(-(y + z)) I_0(2 √(y z))
```

with the complementary form (`1 - exp(-(y+z)) Σ (y/z)^{m/2} I_m(2 √(y z))`)
used for `z > y` so every series term stays positive and geometrically decaying.
In `peri_cfd::heat` (`schumann_analytic` / `bessel_i_scaled_all`), the
exponentially scaled modified Bessel functions `e^{-w} I_m(w)` are evaluated
via Miller's downward recurrence and cross-checked in `sweep.py` against an
independent Python Poisson-weight double-sum implementation to `< 1e-12`
(measured `5.551e-15`).

## What it validates

The benchmark runs the full coupled compressible Euler (`VolumeAveragedMusclPlugin`
+ HLLC + `MonotonizedCentral` limiter + TVD-RK3) and `peri_thermal` (`k_s = 0`,
`horizon = 3.01 Δx`) seam (`couple_peri_cfd_thermal`) in the low-Mach
(`u_g = 10 m/s`, `Ma ≈ 0.029`), small-step (`T_0 = 300 K`, `ΔT = 0.1 K`,
`Δρ/ρ ≈ 0.033%`) regime:

1. **Spatial grid convergence (`ntu2`, `NTU = 2.0`, `ConstantSurface`):**
   `N_x ∈ {32, 64, 128, 256}` with 1 cell-centered PD point per CFD cell,
   evaluating max-snapshot spatial L2 error across `z_ref ∈ {1.0, 2.0, 3.0}`
   (smooth profiles after the initial contact discontinuity clears the slab).
2. **Multi-NTU regime sweep (`N_x = 128`):** `NTU ∈ {1.0, 2.0, 4.0}` with
   exact constant `h_v` (`ConstantSurface`) plus a live `WakaoKaguei` (1979)
   case (`NTU = 2.0`, `Re_p = 1662.1`, `Nu = 86.0`) evaluating dynamic local
   `Re_p` and `Nu` at every step. Both spatial snapshots and outlet breakthrough
   curves (`z_out ∈ [0.25, z_max]`) are gated.

## Pass band

| Metric | Gate |
|---|---|
| Independent Python vs. Rust Schumann Bessel-series cross-check | `≤ 1.0e-12` |
| Spatial grid convergence order (`ntu2`, `N_x = 32..256`, `Θ_g` and `Θ_s`) | `≥ 0.85` (monotonic) |
| Finest-grid max-snapshot L2 error (`ntu2`, `N_x = 256`) | `≤ 5.0e-3` |
| Multi-NTU & live `WakaoKaguei` max-snapshot L2 error (`N_x = 128`) | `≤ 1.0e-2` |
| Outlet breakthrough L2 error (`z_out ≥ 0.25`, `N_x = 128`, all 4 cases) | `≤ 1.0e-2` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f3_schumann > examples/bench_f3_schumann/results.csv
uv run --with matplotlib --with numpy python examples/bench_f3_schumann/sweep.py --from-csv examples/bench_f3_schumann/results.csv
```

## Plots

![Schumann (1929) outlet breakthrough curves across NTU regimes](plots/schumann_breakthrough.png)

![Schumann (1929) transient axial temperature profiles](plots/schumann_profiles.png)

![Schumann (1929) spatial grid convergence](plots/schumann_convergence.png)

## Measured results (`Elizabeths-Mac-Mini`, `arm64-apple-darwin`)

- **Independent analytical cross-check (Rust Miller recurrence vs. Python Poisson double-sum):** max diff = **`5.551e-15`** (gate `≤ 1.0e-12`).
- **Spatial grid convergence (`ntu2`, `NTU = 2.0`, `N_x ∈ {32, 64, 128, 256}`):**
  - `Θ_g` max-snapshot L2: `1.873e-3 → 6.729e-4 → 2.716e-4 → 1.603e-4` (**order `1.195`**).
  - `Θ_s` max-snapshot L2: `1.613e-3 → 5.724e-4 → 2.020e-4 → 7.284e-5` (**order `1.491`**).
  - Outlet breakthrough L2 (`z_out ≥ 0.25`): `Θ_g` `7.894e-3 → 3.941e-3 → 1.954e-3 → 9.618e-4`; `Θ_s` `7.275e-3 → 3.644e-3 → 1.812e-3 → 8.924e-4`.
- **Multi-NTU & live `WakaoKaguei` regime sweep (`N_x = 128`):**
  - `ntu1` (`NTU = 1.0`): snap L2 = `(2.216e-4, 1.921e-4)`, breakthrough L2 = `(1.351e-3, 1.473e-3)` (`17.70 s`).
  - `ntu2` (`NTU = 2.0`): snap L2 = `(2.716e-4, 2.020e-4)`, breakthrough L2 = `(1.954e-3, 1.812e-3)` (`21.61 s`).
  - `ntu4` (`NTU = 4.0`): snap L2 = `(2.595e-4, 2.162e-4)`, breakthrough L2 = `(2.341e-3, 2.071e-3)` (`20.65 s`).
  - `wakao_ntu2` (`NTU = 2.0`, `Re_p = 1662.1`, `Nu = 86.0`): snap L2 = `(2.704e-4, 2.032e-4)`, breakthrough L2 = `(1.948e-3, 1.818e-3)` (`19.19 s`).
- **Status:** **PASS**.

## Honest read

This benchmark validates transient 1-D advective-interphase heat exchange in
the zero-conduction (`k_s = 0`), low-Mach (`Ma ≈ 0.029`), small-temperature-step
(`ΔT / T_0 = 3.3e-4`) limit against Schumann's (1929) exact Bessel-series
solution. Because the compressible Euler solver captures the initial inlet step
as a contact discontinuity advecting at `u_g`, the first `O(Δx)` cells behind
`z = 0` exhibit standard MUSCL contact smearing (which is why breakthrough L2 is
evaluated for `z_out ≥ 0.25` and spatial convergence snapshots at
`z_ref ∈ {1, 2, 3}`, while the full `z ∈ [-1, z_max]` curve is plotted). At
`N_x = 256`, the `Θ_g` spatial L2 error (`1.60e-4`) begins approaching the
`O(ΔT / T_0) ≈ 3.3e-4` finite-compressibility floor, explaining why its fitted
order (`1.195`) is slightly below `Θ_s` (`1.491`). Finite solid conduction is
validated separately in `bench_f3_throughflow_slab`; simultaneous Darcy–Forchheimer
pressure drop and deforming porous skeletons belong to Rung F4+.
