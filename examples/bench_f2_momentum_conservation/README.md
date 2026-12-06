# `bench_f2_momentum_conservation` — Total Momentum Conservation to Round-Off

**Rung:** F2 (Gate 2) · **Evidence tier:** Numerical verification (discrete conservation)

## What it verifies

1. **Drag exchange-pair conservation (`EXCHANGE_PAIR`)**: because the CFD
   momentum sink `S_mom,c = -(1/V_c) Σ_p w_{p,c} F_drag,p` uses the exact same
   conservative stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`) as solid-volume
   deposition, `Σ_c V_c S_mom,c + Σ_p F_drag,p = 0` holds to floating-point
   round-off across both `NearestCell` and `Trilinear` kernels and all
   permeability laws (`Constant` spatially varying, `KozenyCarman`, `Ergun`).
2. **Nozzle / pressure-gradient discrete duality (`NOZZLE_PGRAD`)**: on a
   uniform periodic 2-D mesh with simultaneously non-uniform porosity `ε(x, y)`
   and non-uniform pressure `p(x, y)`, the well-balanced nozzle term
   `Σ_c V_c p_c (∇_h ε)_c` and the PD pressure-gradient force
   `Σ_p (-V_p ∇_h p_p)` cancel to floating-point round-off because deposition
   and interpolation are exact discrete adjoints and central differences are
   skew-symmetric.
3. **Full time-integrated coupled momentum (`COUPLED_TRAJ`)**: running 50
   coupled `grass_multi` ticks (`Export -> TickCfd -> Import -> TickPeri`) with
   moving PD points, spatially varying per-point `K_p`, and both Forward Euler
   (1 substep) and TVD-RK3 (3 substeps with exact Shu–Osher stage weights
   `1/6, 1/6, 2/3`) conserves total gas + solid momentum
   `P_tot(t) = Σ_c V_c (ε ρ u)_c + Σ_p m_p u_{s,p}` to round-off.

## Pass band

| Metric | Gate |
|---|---|
| `NOZZLE_PGRAD` relative residual (`NearestCell` & `Trilinear`) | `≤ 1e-13` |
| `EXCHANGE_PAIR` relative residual (all kernels & laws) | `≤ 1e-13` |
| `COUPLED_TRAJ` max relative total-momentum drift over 50 steps (Euler & RK3) | `≤ 1e-13` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f2_momentum_conservation > examples/bench_f2_momentum_conservation/results.csv
python3 examples/bench_f2_momentum_conservation/sweep.py --from-csv examples/bench_f2_momentum_conservation/results.csv
```

## Plots

![Total momentum conservation over 50 coupled RK3 steps](plots/momentum_conservation.png)

## Honest read

Verifies exact discrete momentum conservation on periodic uniform Cartesian
meshes with fixed `dt` and zero cell clamping (`φ_c < 1 - eps_min`). Non-periodic
inflow/outflow domains exchange momentum across physical boundaries (verified
separately in `bench_f2_static_pressure_load`), and solid position updates with
time-varying porosity (`∂ε/∂t ≠ 0`) enter at Rung F4.
