# `bench_f2_stiff_drag` — Point-Implicit Darcy–Forchheimer Stability & Convergence

**Rung:** F2 (Stiff-Drag Verification) · **Evidence tier:** Analytical (0-D Bernoulli relaxation ODE + 1-D compressible Darcy–Forchheimer integral) + negative control

## What it verifies

1. **Non-stiff temporal convergence & agreement with explicit RK3 (`NON_STIFF_CONV`)**:
   in a spatially uniform periodic porous medium (`φ = 0.14`, `u_0 = 10 m/s`,
   `K = 1e-7 m²`, `β_F = 150 m⁻¹`, `τ_drag ≈ 0.81 ms`), sweeps
   `Δt ∈ [3.125 μs, 100 μs]` (`Δt / τ_drag ∈ [3.9e-3, 0.12]`) to `t_end = 1 ms`
   and compares `DragIntegration::PointImplicit` (TVD-RK3) against both
   `DragIntegration::Explicit` (TVD-RK3) and the exact closed-form
   Darcy–Forchheimer relaxation ODE (`darcy_forchheimer_relaxation_analytic`).
2. **Stiff relaxation stability & round-off momentum conservation (`STIFF_STABILITY`)**:
   at high solid fraction (`φ = 0.50`) and speed (`u_0 = 10 m/s`) with
   `τ_drag = 0.355 μs`, sweeps `Δt / τ_drag ∈ [0.5, 1000]` for 20 coupled
   TVD-RK3 ticks with moving solid velocity kicks. Verifies that
   `DragIntegration::Explicit` destabilizes for `Δt / τ_drag ≥ 3`, while
   `DragIntegration::PointImplicit` stays strictly finite, positive-pressure,
   monotone, and conserves total gas + solid momentum to floating-point
   round-off up to `Δt / τ_drag = 1000`.
3. **Stiff 1-D steady porous-slab pressure drop & grid convergence (`STIFF_SLAB`, `STIFF_GRID_CONV`, `STIFF_NEG_CTRL`)**:
   1-D compressible flow (`p_out = 101 325 Pa`, `u_sup(p_out) = 10 m/s`) through
   a high-solid-fraction slab (`φ ∈ {0.45, 0.50, 0.55}`, `K = 3e-12 m²`,
   `β_F = 1e5 m⁻¹`, `τ_drag ∈ [0.29, 0.36] μs`) integrated at full acoustic
   CFL (`cfl = 0.4`, `Δt_CFL / τ_drag ∈ [3.2, 11.9]`). Verifies steady pressure
   drop against `compressible_darcy_forchheimer_dp`, total fluid-to-solid load
   ratio `F_total / (A Δp) ≈ 1.0`, monotonic grid convergence across
   `N_x ∈ {40, 80, 160}`, and a negative control confirming that explicit RK3
   diverges at the same acoustic CFL.

## Pass band

| Metric | Gate |
|---|---|
| `NON_STIFF_CONV` temporal convergence order (`PointImplicit`) | `≥ 0.95` |
| `NON_STIFF_CONV` finest-`Δt` `\|u_imp - u_exp\| / u_exact` | `≤ 5e-3` |
| `STIFF_STABILITY` stability & positivity for `Δt / τ_drag ∈ [0.5, 1000]` | all `ok = true`, `p_min > 0`, `u ≥ 0` |
| `STIFF_STABILITY` total gas + solid momentum drift | `≤ 1e-13` |
| `STIFF_STABILITY` explicit RK3 negative control (`Δt / τ_drag ≥ 5`) | destabilizes |
| `STIFF_SLAB` (`φ ∈ {0.45, 0.50, 0.55}`, `Δt_CFL / τ_drag > 2.5`) `Δp` rel err | `≤ 3.0 %` |
| `STIFF_SLAB` static load ratio `\|F_total / (A Δp) - 1\|` | `≤ 3.0 %` |
| `STIFF_GRID_CONV` (`N_x = 40, 80, 160`) | monotonic decrease, `N_x = 160` `≤ 3.0 %` |
| `STIFF_NEG_CTRL` explicit RK3 on stiff slab at `cfl = 0.4` | diverges (`ok = false`) |

## Run & regenerate plots

```bash
cargo run --release --example bench_f2_stiff_drag > examples/bench_f2_stiff_drag/results.csv
python3 examples/bench_f2_stiff_drag/sweep.py --from-csv examples/bench_f2_stiff_drag/results.csv
```

## Plots

![Non-stiff temporal convergence and stiff relaxation stability](plots/stiff_drag_stability_convergence.png)

![Stiff porous-slab pressure-drop verification and grid convergence](plots/stiff_slab_verification.png)

## Honest read

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. The stiff slab here has `S` of 2 to 9. Its error of 7.4, 2.9 and 1.2 % on 40, 80 and 160 cells comes for the most part from this on 40 and 80 cells, and for 44 % on 160: with balanced faces it is 1.6, 1.1 and 0.7 %. **The `STIFF_SLAB` gate passes narrowly because of this loss:** up to 2.98 % against the limit of 3 %; with balanced faces 1.0 to 1.4 %. Coarser cells in the slab lose much more. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

Verifies point-implicit stability, non-stiff agreement with explicit RK3,
exact steady-state preservation, and round-off momentum conservation for
stationary and uniformly translating porous media on uniform Cartesian meshes.
Transient temporal accuracy of the point-implicit drag step is first-order
`O(Δt)` (backward-Euler per substage), whereas steady states have zero
`Δt`-dependent splitting error. Deforming porous skeletons (`∂ε/∂t ≠ 0`) enter
at Rung F4.
