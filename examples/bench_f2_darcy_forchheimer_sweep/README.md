# `bench_f2_darcy_forchheimer_sweep` — Steady Porous-Slab Pressure Drop vs Analytic Darcy–Forchheimer & Ergun

**Rung:** F2 (Gate 1) · **Evidence tier:** Analytical validation + Ergun (1952) cross-check

## Governing equations and closure

For steady 1-D flow through a fixed porous slab of thickness `L = 0.4 m` and
void fraction `ε = 1 - φ` with per-point intrinsic permeability `K` [m²] and
Forchheimer inertial coefficient `β_F` [m⁻¹], the Darcy–Forchheimer law gives

```text
  -dp/dx = (μ / K) u_sup + ρ β_F |u_sup| u_sup,    u_sup = ε u_g.
```

In the volume-averaged compressible Euler momentum equation
`∂(ε ρ u)/∂t + ∇·(ε ρ u ⊗ u + ε p I) = p ∇ε - f_d`, steady low-Mach balance
requires `f_d = -ε ∇p`, yielding the interphase momentum-exchange coefficient

```text
  f_d = β_DF (u_g - u_s),    β_DF = ε² (μ / K) + ε³ ρ β_F |u_g - u_s|.
```

Accounting for ideal-gas compressibility at constant mass flux `G = ε ρ u_g`
and temperature `T_0`, the exact steady momentum integral across the slab is

```text
  (p_in² - p_out²) / (2 R T_0) - (G² / ε²) ln(p_in / p_out)
      = L · ((μ / K) G + β_F G²).
```

## What it validates

1. **Darcy–Forchheimer Re sweep (`DF_SWEEP`)**: `φ = 0.14` (`ε = 0.86`),
   constant per-point `K = 1e-7 m²`, `β_F = 150 m⁻¹`, air (`μ = 1.85e-5 Pa·s`,
   `T_0 = 300 K`, `p_out = 101,325 Pa`), across 10 inlet velocities
   `u_in ∈ [0.02, 15.0] m/s`, spanning Forchheimer Reynolds number
   `Re_K = ρ β_F K u_sup / μ ∈ [0.019, 14.4]` (Darcy-dominated → transition →
   Forchheimer-dominated).
2. **Ergun (1952) packed-bed cross-check (`ERGUN_SWEEP`)**: `φ = 0.55`
   (`ε = 0.45`), sphere diameter `d = 4 mm`, across 10 inlet velocities
   `u_in ∈ [0.005, 4.0] m/s`, spanning `Re_K ∈ [0.027, 21.7]`
   (`Re_p ∈ [2.3, 1850]`).
3. **Spatially varying per-point permeability (`GRADED`)**: two-layer slab
   (`K_1 = 1e-7 m², β_{F,1} = 100 m⁻¹` in `x ∈ [0.3, 0.5]`, `K_2 = 4e-8 m²,
   β_{F,2} = 250 m⁻¹` in `x ∈ [0.5, 0.7]`) vs. exact two-layer integral
   `Δp = Δp_1 + Δp_2`.
4. **Grid refinement (`GRID_CONV`)**: `N_x ∈ {40, 80, 160}` at `u_in = 2.0 m/s`
   (`Re_K ≈ 1.9`).

## Pass band

| Metric | Gate |
|---|---|
| `DF_SWEEP` max relative `Δp` error across all 10 `Re_K` points | `≤ 2.0 %` |
| `ERGUN_SWEEP` max relative `Δp` error across all 10 `Re_K` points | `≤ 2.0 %` |
| `GRADED` two-layer per-point permeability relative `Δp` error | `≤ 2.0 %` |
| `GRID_CONV` relative `Δp` error on `N_x ∈ {40, 80, 160}` | `≤ 2.0 %` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f2_darcy_forchheimer_sweep > examples/bench_f2_darcy_forchheimer_sweep/results.csv
python3 examples/bench_f2_darcy_forchheimer_sweep/sweep.py --from-csv examples/bench_f2_darcy_forchheimer_sweep/results.csv
```

## Plots

![Darcy-Forchheimer and Ergun Re sweep](plots/darcy_forchheimer_re_sweep.png)

![Axial pressure profiles for uniform and graded slabs](plots/slab_pressure_profile.png)

## Honest read

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. Here `S` is at most about 0.04, so the agreement does not carry over to thin gas, tight bodies or coarse cells. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

Validates 1-D steady compressible flow through a stationary porous slab with
uniform cell-centered PD points using 2nd-order MUSCL + HLLC. Sub-cell point
jitter at sharp slab boundaries, multi-dimensional porous obstacles, and
deforming solid skeletons (`∂ε/∂t ≠ 0`) are not tested here (two-way
deformation enters at Rung F4).
