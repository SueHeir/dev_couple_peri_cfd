# `bench_multirate_long_duration` — Generic Multirate Long-Duration Porous-Slab Heating

> **Status: PASS (2027-01-02).** All seven gates pass. `results.csv`, `results_mpi.csv`,
> `audit/` and the plots are from this version (x86_64 Linux). In 17 solves over all runs the first
> exchange reaches its substep cap and is accepted at round-off: 14 serial ones, and Gate 7 on 1, 2 and 4
> ranks. The audit logs list them (`accepted_at_round_off=true`). The 2-D and 3-D cases of
> Gate 6 are uniform across the flow, so they do not test transverse flow. How the values of 2026-12-26
> differ from the run of 2026-12-07 is in [`VERIFICATION.md`](../VERIFICATION.md).
>
> **Inflow corrected (2027-01-02).** The gas inside the channel starts with a slightly other entropy than the
> inflow. `CharacteristicSubsonicInflow::isentropic` took it as equal, and so gave a wrong speed until inflow
> gas had filled the first cells. No gate verdict changes:
>
> | | 2026-12-26 | 2027-01-02 |
> |---|---|---|
> | Temperatures, compaction, pressure drop | | the same to `2e-7` or better |
> | Errors in Gates 1 and 2, rows of the halving study | | the same to `4e-6` or better |
> | Rate of porosity and compaction work at one exchange of the 3-D case | `6.6099e-4 1/s`, `4.2296e-5 W` | `6.6097e-4 1/s`, `4.2293e-5 W` |
> | Mass balance over `50 s` (limit `1e-4`) | `3.02e-11` | `3.11e-11` |
> | Solves accepted at round-off | 6 | 17 |
> | Substeps, `50 s` run / adaptive `10 s` run | `40,220` / `28,620` | `47,080` / `36,600` |
> | Substeps, 2-D / 3-D deforming | `16,440` / `17,800` | `24,020` / `14,920` |
> | Gate 7, largest difference of substeps between ranks (limit 2 %) | `1.3 %` | `1.7 %` |
>
> Why more substeps: almost all of them come from the first exchange, which now starts with another residual.
> The solver asks for `1e-6` of that residual, unless it is below the absolute tolerance of `1e-8` from the start.
> - 1-D: with a first exchange of `0.25 s`, as in the `50 s` run, it was `1.6e-9`, so the relative tolerance was
>   waived and the solve passed after 20 substeps. Now it is **larger**, `3.6e-8`, and the relative tolerance applies.
> - 2-D: it is smaller, `8.4e-7` instead of `5.0e-6`.
>
> In both cases `1e-6` of it lies below round-off. The solve then runs to its cap and is accepted at round-off.
> Where the relaxation before the first exchange happens to stop decides this, not the inflow.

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

with characteristic inflow/outlet BCs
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
6. **2-D & 3-D deforming thermo-mechanical porous skeletons (`peri_state` +
   `peri_thermal`, live `∂ε/∂t ≠ 0`, `C¹` B2 deposition):**
   - Compressible LPS skeleton (`E = 15 kPa`, `ν = 0.20`, finite bulk modulus
     `K = 8.33 kPa`, downstream clamped support collar) coupled to compressible
     flow (`Δp_drive = 1500 Pa`, `T_in = 550 K`) with `zero_porosity_rate = false`
     so `PorosityRateTracker` holds the macroscopic porosity rate
     `∂ε/∂t = (ε^n - ε^{n-1}) / Δt_exch` live across all dual-time pseudo-steps
     and `-p ∂ε/∂t` compaction work is tracked in `MultirateConservationTracker`.
   - Pass bands (both 2-D `24×6×1` and 3-D `16×6×6`): `max u_x ≥ 1.0 mm`,
     `peak |∂ε/∂t| ≥ 1e-3 s⁻¹`, `peak |W_comp| > 0`, solid heating
     `≥ 2.0 K` (2-D) / `≥ 1.0 K` (3-D), CV mass `≤ 1e-4`, solid energy
     `≤ 1e-12`, coupled energy `≤ 1e-3`; zero-rate negative control
     (`zero_porosity_rate = true`) yields `peak |∂ε/∂t| = 0`, `peak |W_comp| = 0`;
     2-D exchange-interval halving (`Δt_exch ∈ {0.16, 0.08, 0.04, 0.02} s`)
     reduces both `u_x` and `ΔT_s` errors strictly monotonically.
7. **1/2/4-rank MPI (`--features mpi-routing`) invariance (`1×1×1`, `2×1×1`,
   `2×2×1`):**
   - 2-D porous slab (`24×8×1`, `t_end = 5.0 s`) with intentionally misaligned
     SOIL/CFD x-cuts, adaptive exchange intervals, and all four exchange
     channels active (including `PeriPointMassSource` MPI routing).
   - Pass bands (`np ∈ {2, 4}` vs. `np = 1`): identical `exchanges` and
     `solid_substeps`, `max |Δt_exch| ≤ 1e-10 s`, `cfd_substeps` within `2%`,
     `max |ΔT_s| ≤ 1e-6 K`, `max |ΔT_g| ≤ 1e-6 K`, `|Δ(Δp)| / |Δp| ≤ 1e-7`,
     `y`-spread `≤ 1e-5 K`, CV mass `≤ 1e-4`, solid energy `≤ 1e-12`, coupled
     energy `≤ 1e-4`.

## Plots

![Exchange-interval convergence](plots/exchange_interval_convergence.png)

![Long-duration 50 s porous-slab heating](plots/long_duration_heating_50s.png)

![Global conservation and wall-clock speed-up](plots/conservation_and_speedup.png)

![2-D and 3-D deforming thermo-mechanical porous skeletons](plots/deforming_thermo_mechanical_2d_3d.png)

![1/2/4-rank MPI adaptive multirate invariance](plots/mpi_multirate_invariance.png)

## How to run

```bash
# Serial Gates 1-6 (1-D long duration + 2-D/3-D deforming skeletons)
cargo run --release --example bench_multirate_long_duration > examples/bench_multirate_long_duration/results.csv

# 1/2/4-rank MPI Gate 7 (--features mpi-routing)
cargo build --release --features mpi-routing --example bench_multirate_long_duration
rm -f examples/bench_multirate_long_duration/results_mpi.csv
for np in 1 2 4; do
  mpirun --oversubscribe -np $np target/release/examples/bench_multirate_long_duration --mode mpi \
    >> examples/bench_multirate_long_duration/results_mpi.csv
done

# Gate evaluation & DIRT-standard plots
python3 examples/bench_multirate_long_duration/sweep.py \
  --from-csv examples/bench_multirate_long_duration/results.csv \
  --mpi-csv examples/bench_multirate_long_duration/results_mpi.csv
```

## Honest read

- **Strengths:** Exercises all four interphase exchange channels (fraction,
  Darcy–Forchheimer drag + pressure gradient, LTNE heat transfer with
  `PointImplicitLtnePlugin` + `peri_thermal` conduction, and
  temperature-dependent point gas mass & energy sources) with
  characteristic BCs; proves equivalence to fully time-accurate explicit RK3
  on a short window; verifies monotone exchange-interval halving convergence;
  closes global mass and coupled gas+solid energy conservation to `3e-11`
  (solid energy to `4e-16`) over a `50 s` transient with `171×` projected
  wall-clock speed-up while other jobs were running; extends to 2-D and
  3-D deforming thermo-mechanical porous skeletons (`peri_state` +
  `peri_thermal`) with live `∂ε/∂t ≠ 0` and `-p ∂ε/∂t` compaction-work
  accounting; and verifies 1/2/4-rank MPI (`--features mpi-routing`) invariance
  to below `1e-9 K` in `T_s`/`T_g` and `4e-13` in `Δp` with exact adaptive
  `Δt_exch` trajectory agreement across ranks.
- **Limitations:** The `50 s` explicit RK3 wall-clock baseline is projected
  from the measured `10,000`-step short-window per-step cost on the same host. The 2-D/3-D deforming `peri_state` +
  `peri_thermal` sub-App builder (`build_thermo_mechanical_peri_subapp`) is
  currently serial (in-process `PeriNs`); combining live `peri_state`
  deformation with multi-rank SOIL MPI decomposition is a natural next step
  once `peri_state` MPI bond-family plugins are wired into `PeriNs`.
