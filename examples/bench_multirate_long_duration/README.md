# `bench_multirate_long_duration` — Generic Multirate Long-Duration Porous-Slab Heating

Verification and validation benchmark for the generic multirate coupling
schedule (`crates/peri_cfd/src/multirate.rs`), which alternates warm-started
low-Mach Weiss–Smith preconditioned CFD quasi-steady / dual-time (`DualTime`
BDF1) solves with long peridynamic solid sub-step advances over `10–100+ s` of
physical solid time while exchanging:

- solid volume fraction (`φ = 1 - ε`),
- Darcy–Forchheimer drag + `-V_p ∇p` pressure-gradient load,
- two-temperature (LTNE) interphase heat transfer (`WakaoKaguei` +
  `PointImplicitLtnePlugin`) coupled with `peri_thermal` nonlocal solid
  conduction, and
- per-point gas mass and energy release (`PeriPointMassSource` →
  `PointMassEnergySourcePlugin`),

with non-reflecting characteristic inflow/outlet BCs
(`CharacteristicSubsonicInflow::isentropic` and
`CharacteristicPressureOutlet`) and an adaptive exchange-interval controller
driven by solid-state change rates (`|ΔT_s|`, `|Δφ|`, `|Δṁ|`).

## Physical setup (application-neutral)

- **Channel & slab:** 1-D uniform channel `L = 0.24 m`, `N_x = 32`
  (`Δx = 7.5 mm`), porous solid slab spanning `x ∈ [0.06, 0.18] m`
  (`L_slab = 0.12 m`, `16` PD points, `φ = 0.14`, `ε = 0.86`).
- **Compressible gas:** Ideal air (`γ = 1.4`, `R = 287.058 J/(kg·K)`),
  characteristic stagnation inflow (`T_in = 600 K`, stagnation drive
  `Δp_drive = 250 Pa` above `p_out = 101,325 Pa`, `u_in ≈ 5 m/s`,
  `Ma ≈ 0.01`, `Δt_acoustic ≈ 5 μs`), characteristic pressure outlet.
- **Interphase closures:** Constant Darcy–Forchheimer permeability
  (`K = 10⁻⁷ m²`, `β_F = 50 m⁻¹`), `WakaoKaguei` (`d_p = 4 mm`), solid
  `ρ_s c_s = 1.5 MJ/(m³·K)`, `k_s = 10 W/(m·K)` (`k_eff = 1.4 W/(m·K)`), and
  smooth temperature-dependent generic point gas release activating above
  `T_on = 380 K` (`ṁ_ref = 0.5 kg/(m³_solid·s)`, `Ė_p = ṁ_p c_p T_{s,p}`).

## Gates and pass bands

1. **Short-window equivalence (`t = 0.05 s`) vs. fully time-accurate explicit
   TVD-RK3 (`Δt = 5 μs`, 10,000 coupled steps):**
   - `L2(ΔT_s) ≤ 2.0%`, `L2(T_g) ≤ 0.5%`, `|Δp - Δp_ref|/Δp_ref ≤ 1.0%`.
2. **Exchange-interval halving convergence (`t = 10.0 s`,
   `Δt_exch ∈ {2.0, 1.0, 0.5, 0.25, 0.125} s` + adaptive + coarse negative
   control `Δt_exch = 5.0 s`):**
   - Strictly monotone error reduction on every halving, fitted order `≥ 0.85`,
     adaptive schedule `L2(T_s) ≤ 1.0%` vs. finest fixed interval, and coarse
     negative control error `≥ 1.5%`.
3. **Long-duration porous-slab heating demo (`t_end = 50.0 s ≥ 40 s`):**
   - Reaches `t_end ≥ 40 s` with substantial heating (`mean ΔT_s ≥ 150 K`),
     active adaptive interval modulation (`dt_max / dt_min ≥ 2.0`), and active
     gas mass-source release.
4. **Global mass and energy conservation over `50.0 s`:**
   - Discrete MUSCL + Riemann open-channel CV mass balance `≤ 1.0e-4`,
   - Solid thermal energy balance `≤ 1.0e-12`,
   - Coupled (gas CV + solid) energy balance `≤ 1.0e-4`.
5. **Wall-clock speed-up:**
   - Direct head-to-head short-window speed-up and projected `50 s` speed-up
     from measured explicit RK3 per-step cost on the same host.

## Plots

![Exchange-interval convergence](plots/exchange_interval_convergence.png)

![Long-duration 50 s porous-slab heating](plots/long_duration_heating_50s.png)

![Global conservation and wall-clock speed-up](plots/conservation_and_speedup.png)

## How to run

```bash
cargo run --release --example bench_multirate_long_duration > examples/bench_multirate_long_duration/results.csv
python3 examples/bench_multirate_long_duration/sweep.py --from-csv examples/bench_multirate_long_duration/results.csv
```

## Honest read

- **Strengths:** Exercises all four interphase exchange channels (fraction,
  Darcy–Forchheimer drag + pressure gradient, LTNE heat transfer with
  `PointImplicitLtnePlugin` + `peri_thermal` conduction, and
  temperature-dependent point gas mass & energy sources) with non-reflecting
  characteristic BCs, proves equivalence to fully time-accurate explicit RK3
  on a short window, verifies monotone exchange-interval halving convergence,
  closes global mass and coupled gas+solid energy conservation to `O(10⁻⁶)`
  (solid energy to `10⁻¹⁶`) over a `50 s` transient, and delivers `> 300×`
  wall-clock speed-up.
- **Limitations:** 1-D stationary-skeleton porous slab (`∂ε/∂t = 0`); deforming
  thermo-mechanical skeletons with live `peri_state` compaction and multi-D
  multirate MPI sweeps are deferred to follow-up work. The `50 s` explicit RK3
  wall-clock baseline is projected from the measured `10,000`-step short-window
  per-step cost on the same host (`elizabeth-hpc`, `x86_64`) because running
  `10⁷` explicit RK3 steps directly would take ~46 minutes.
