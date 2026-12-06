# `bench_f3_thermal_equilibration` — LTNE Equilibration ODE & Total Energy Conservation

**Rung:** F3 (Gates 1 & 3) · **Evidence tier:** Analytical (ODE) + Numerical verification (discrete energy conservation)

## Governing equations

For a quiescent, spatially uniform porous medium of void fraction `ε = 1 - φ`
and solid fraction `φ = 0.14`, the volume-averaged compressible Euler equations
coupled to `peri_thermal` solid energy reduce to the exact two-temperature ODE:

```text
  C_g dT_g/dt = -h_v (T_g - T_s),    C_g = ε ρ_0 c_v
  C_s dT_s/dt = +h_v (T_g - T_s),    C_s = φ ρ_s c_s
```

with closed-form solution:

```text
  T_eq   = (C_g T_{g,0} + C_s T_{s,0}) / (C_g + C_s)
  τ_eq   = (C_g C_s) / [h_v (C_g + C_s)]
  T_g(t) = T_eq + (T_{g,0} - T_eq) exp(-t / τ_eq)
  T_s(t) = T_eq + (T_{s,0} - T_eq) exp(-t / τ_eq)
```

Interphase heat transfer is evaluated per PD point using cited volumetric
correlations:

- **Wakao, Kaguei & Funazkri (1979)**, *Chem. Eng. Sci.* 34(3), 325–336,
  doi:10.1016/0009-2509(79)85064-2:
  `Nu = 2.0 + 1.1 Re_p^0.6 Pr^(1/3)`, `h_sf = Nu k_g / d_p`, `a_s = 6 / d_p`.
- **Gunn (1978)**, *Int. J. Heat Mass Transf.* 21(4), 467–476,
  doi:10.1016/0017-9310(78)90080-7:
  `Nu = (7 - 10 ε + 5 ε²)(1 + 0.7 Re_p^0.2 Pr^(1/3)) + (1.33 - 2.4 ε + 1.2 ε²) Re_p^0.7 Pr^(1/3)`.

In the stagnant limit `Re_p = 0`, both correlations yield exact constant `Nu`
(`2.0` and `7 - 10 ε + 5 ε² = 2.098` at `ε = 0.86`), providing an exact closed-form
reference for both `T_g(t)` and `T_s(t)`.

## What it verifies

1. **Temporal convergence to the analytic equilibration ODE:** coupled PD ↔ CFD
   runs across `Δt / τ_eq ∈ {1/20, 1/40, 1/80, 1/160, 1/320}` up to `t = 3 τ_eq`,
   for both `WakaoKaguei` and `Gunn` correlations and both Forward Euler and
   Shu–Osher TVD-RK3 on the CFD side.
2. **Exact discrete total energy conservation with active conduction and
   compressible gas dynamics:** spatially non-uniform initial temperatures
   `T_s(x, 0) = 300 + 150 sin(2πx)` and `T_g(x, 0) = 500 + 60 cos(2πx)` on a
   closed periodic 1-D domain (`nx = 32`, `np = 64`, `k_s = 25 W/(m·K)`),
   exciting acoustic waves, non-zero `Re_p > 0` Wakao–Kaguei exchange, and
   nonlocal `peri_thermal` solid conduction simultaneously for 400 coupled steps
   across all 8 combinations of `{order1, muscl2} × {euler, rk3} × {nearest, trilinear}`.

## Pass band

| Metric | Gate |
|---|---|
| Temporal convergence order (all correlations & integrators) | `≥ 0.95` |
| Finest-`Δt` max relative temperature error `|T - T_exact| / T_eq` | `≤ 5.0e-3` |
| Total energy conservation `|E_tot(t) - E_tot(0)| / E_tot(0)` (equilibration & active conduction) | `≤ 1.0e-13` |

## Run & regenerate plots

```bash
cargo run --release --example bench_f3_thermal_equilibration > examples/bench_f3_thermal_equilibration/results.csv
python3 examples/bench_f3_thermal_equilibration/sweep.py --from-csv examples/bench_f3_thermal_equilibration/results.csv
```

## Plots

![Two-temperature thermal equilibration vs analytic ODE](plots/thermal_equilibration.png)

![Total energy conservation with active conduction and compressible flow](plots/energy_conservation.png)

## Measured results (`Elizabeths-Mac-Mini`, `arm64-apple-darwin`)

- **Temporal convergence order** (`WakaoKaguei` & `Gunn` × `Euler` & `RK3`): min order **`1.0069`** (gate `≥ 0.95`).
- **Finest-`Δt` relative error** (`Δt = τ_eq / 320`): max **`2.7967e-4`** (gate `≤ 5.0e-3`).
- **Equilibration total energy conservation:** max **`2.0068e-14`** (gate `≤ 1.0e-13`).
- **Active conduction + compressible flow total energy conservation** (400 steps, 8 combinations of `{order1, muscl2} × {euler, rk3} × {nearest, trilinear}`, `~125 kJ` transferred): max **`5.3865e-15`** (gate `≤ 1.0e-13`).
- **Status:** **PASS**.

## Honest read

During development this gate caught a real numerical-physics subtlety: empirical
correlations containing fractional powers of Reynolds number (`Re_p^0.6` in
Wakao–Kaguei 1979; `Re_p^0.2` in Gunn 1978) have an infinite derivative
`dNu/d|u| → ∞` at `u = 0`. Without snapping sub-round-off quiescent noise
(`Re_p < 1e-12`) to `0.0`, `1e-16 m/s` velocity round-off amplifies into
`O(0.05 m/s)` spurious thermo-acoustic waves. Snapping `Re_p < 1e-12` to `0.0`
in `HeatTransferCorrelation::reynolds_p` eliminates this non-Lipschitz artifact
while leaving all physical flows (`Re_p ≥ 1e-12`) bit-exact.

The equilibration ODE tests spatially uniform zero-velocity heat transfer, while
the active-conduction conservation test verifies exact discrete energy
conservation (`E_gas + E_solid`) under simultaneous acoustic waves, interphase
heat exchange, and nonlocal `peri_thermal` conduction. Spatial accuracy of
advective-conductive LTNE coupling is validated separately in
`bench_f3_throughflow_slab`.
