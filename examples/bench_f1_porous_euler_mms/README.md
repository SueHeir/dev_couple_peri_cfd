# `bench_f1_porous_euler_mms` — Method of Manufactured Solutions for Volume-Averaged Euler

**Rung:** F1 (Gate 3) · **Evidence tier:** Numerical verification (order of accuracy)

## What it verifies

Verifies the spatial order of accuracy of the volume-averaged compressible Euler
solver (`crates/peri_cfd/src/euler_porous.rs`) with a prescribed smooth
spatially-varying void fraction on the periodic 1-D domain `x ∈ [0, 1]`:

```text
  ε(x)   = 0.85 + 0.10 sin(2πx)
  ρ(x,t) = 1.20 + 0.15 sin(2πx - ωt)
  u(x,t) = 40.0 + 10.0 cos(2πx - ωt)
  p(x,t) = 10^5 + 5000 sin(2πx + ωt)    (ω = 200 rad/s, γ = 1.4)
```

The exact analytical source term `S(x, t)` for
`∂_t U_ε + ∂_x (ε F(U_intr)) - (0, p ∂_x ε, 0) = S(x, t)` is injected at each
Shu–Osher TVD-RK3 stage time (`t`, `t + dt`, `t + 0.5 dt`) via
`MmsSourcePlugin`. Because the flux divergence `∂_x(ε p)` and the nozzle term
`-p ∂_x ε` are assembled by separate discrete operators, any sign, scaling, or
ghost-layer defect in either term destroys the order of convergence.

The sweep runs `N ∈ {16, 32, 64, 128, 256}` to `t_end = 1e-3 s` (`CFL = 0.3`)
for:
- `order1`: 1st-order `VolumeAveragedFluxPlugin` (`Rusanov` + `Rk3Integrator`),
- `muscl2`: 2nd-order `VolumeAveragedMusclPlugin` with `IntrinsicLimiter::Unlimited`
  (smooth central linear reconstruction without TVD extremum clipping),
- `muscl2_mc`: 2nd-order `VolumeAveragedMusclPlugin` with `IntrinsicLimiter::MonotonizedCentral`
  (plotted alongside for transparency, showing the textbook TVD extremum-clipping
  reduction on smooth sine waves).

## Pass band

Fitted on the fine triple `N ∈ {64, 128, 256}` for all three volume-averaged
conserved variables `(ε ρ, ε ρ u, ε ρ E)` in both L1 and L2 norms:

| Scheme | Gate |
|---|---|
| `order1` (L1 and L2) | `p ≥ 0.90` |
| `muscl2` (L1 and L2) | `p ≥ 1.85` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f1_porous_euler_mms > examples/bench_f1_porous_euler_mms/results.csv
python3 examples/bench_f1_porous_euler_mms/sweep.py --from-csv examples/bench_f1_porous_euler_mms/results.csv
```

## Plots

![Volume-averaged Euler MMS grid convergence](plots/mms_convergence.png)

## Honest read

MMS is a sharp code-verification check for the discretized PDE terms (flux
divergence, `p ∇ε` nozzle source, periodic ghost reconstruction, and RK3 stage
timing), not a physical validation. It tests smooth, shock-free, 1-D periodic
flow with stationary `ε(x)`. Shock-capturing across porous interfaces and
time-varying `ε(x, t)` compaction work (`-p ∂ε/∂t`) are covered in later rungs.
