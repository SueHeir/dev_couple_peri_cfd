# `bench_f2_static_pressure_load` — Static Porous Solid Load Under Imposed Pressure Difference

**Rung:** F2 (Gate 3) · **Evidence tier:** Analytical validation + negative control

## Governing force balance

Consider a static porous slab of thickness `L = 0.4 m`, cross-sectional area
`A = 0.01 m²`, and solid volume fraction `φ = 1 - ε` held stationary in a duct
under an imposed pressure difference `Δp = p_in - p_out` (`PressureInlet` at
`XLo`, `PressureOutlet` at `XHi`). Each PD material point `p` receives both
interphase drag and the pressure-gradient (buoyancy) force:

```text
  F_p = F_drag,p + F_pgrad,p = (V_p / φ_p) β_DF,p (u_g,p - u_s,p) - V_p ∇p_p.
```

In steady flow, the control-volume momentum balance across the slab gives the
expected total load carried by the static solid skeleton:

```text
  F_expected = A · [(p_up + ρ_up u_up²) - (p_dn + ρ_dn u_dn²)] ≈ A · Δp,
```

partitioned into drag `F_drag ≈ ε · F_expected` and pressure-gradient force
`F_pgrad ≈ φ · F_expected`, so `F_drag + F_pgrad = (ε + φ) F_expected = F_expected`.

## What it validates

1. **Porosity sweep at `Δp = 1000 Pa`**: `φ ∈ {0.14, 0.30, 0.50}` — verifies
   that `F_total / F_expected ≈ 1.00`, `F_drag / F_expected ≈ ε`,
   `F_pgrad / F_expected ≈ φ`, and steady `u_sup` matches the analytic
   Darcy–Forchheimer quadratic root.
2. **Pressure-difference sweep at `φ = 0.14`**: `Δp ∈ {200, 1000, 5000} Pa`.
3. **Negative controls (`include_pressure_grad = false`)**: across
   `φ ∈ {0.14, 0.30, 0.50}`, omitting `-V_p ∇p` reduces the solid load to
   `ε · F_expected`, under-predicting the support load by `14 %`, `30 %`, and
   `50 %` respectively.

## Pass band

| Metric | Gate |
|---|---|
| Positive cases: `|F_total / F_expected - 1.0|` | `≤ 2.0 %` |
| Positive cases: steady `u_sup` relative error vs analytic root | `≤ 2.0 %` |
| Negative controls: `|F_total / F_expected - ε|` | `≤ 2.0 %` (must miss load by `φ`) |

## Run & regenerate plots

```bash
cargo run --release --example bench_f2_static_pressure_load > examples/bench_f2_static_pressure_load/results.csv
python3 examples/bench_f2_static_pressure_load/sweep.py --from-csv examples/bench_f2_static_pressure_load/results.csv
```

## Plots

![Static porous solid load partition and negative control](plots/static_pressure_load.png)

## Honest read

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. Here `S` is about 0.02, so the agreement does not carry over to thin gas, tight bodies or coarse cells. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

Validates total interphase load transfer (`F_drag + (-V ∇p)`) onto a clamped
(static) PD point cloud under an imposed pressure difference. Internal solid
stress distribution and elastic/compaction displacement of the porous skeleton
under this load belong to Rung F4.
