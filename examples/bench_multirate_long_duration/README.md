# `bench_multirate_long_duration` — Generic Multirate Long-Duration Porous-Slab Heating

> **Status: FAIL (2026-12-26).** The run stops at the first exchange of the halving study
> because the quasi-steady gas solve is not accepted as converged. The state no longer
> changes (`1.5e-16` per substep), but the residual stays at `1.3e-2` of its starting
> value and the tolerance is `1e-6`. `f7267f4`, `035b40d` and `4984766` changed how that
> residual is scaled and tested; this benchmark kept its tolerances. It fails with the
> previous dependency versions too. `results.csv`, `results_mpi.csv`, `audit/` and the
> plots are from 2026-12-07 and 2026-12-09, when all seven gates passed, and are not
> current. The 2-D solids of Gate 6 then had 3-D neighbourhoods and 3-D elastic constants,
> which made them too stiff. The 3-D curve and the halving data in those files and plots
> also come from solids that were too narrow (below). In plane strain `max u_x` is `5.939 mm` instead of `2.871 mm`,
> close to the `6.031 mm` of classical elasticity under the same load, and the 2-D bands
> still hold. The 2-D halving study and the 3-D case of Gate 6 used to be `4` cells across,
> too narrow for the neighbour search, which needs `5`. They lost bonds on one side, and the
> false sideways flow this caused stalled the gas solve. They are now `6` cells across, but
> the program still stops before the halving study: in Gate 2, or with `--mode deform` in the
> 3-D case, both at round-off. In a trial that accepts round-off, all seven gates pass.
> Details are in [`VERIFICATION.md`](../VERIFICATION.md).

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
  temperature-dependent point gas mass & energy sources) with non-reflecting
  characteristic BCs; proves equivalence to fully time-accurate explicit RK3
  on a short window; verifies monotone exchange-interval halving convergence;
  closes global mass and coupled gas+solid energy conservation to `O(10⁻⁶)`
  (solid energy to `10⁻¹⁶`) over a `50 s` transient with `367×` projected
  wall-clock speed-up on `Elizabeths-Mac-Mini` (`aarch64`); extends to 2-D and
  3-D deforming thermo-mechanical porous skeletons (`peri_state` +
  `peri_thermal`) with live `∂ε/∂t ≠ 0` and `-p ∂ε/∂t` compaction-work
  accounting; and verifies 1/2/4-rank MPI (`--features mpi-routing`) invariance
  to `O(10⁻⁸ K)` in `T_s`/`T_g` and `O(10⁻¹¹)` in `Δp` with exact adaptive
  `Δt_exch` trajectory agreement across ranks.
- **Limitations:** The `50 s` explicit RK3 wall-clock baseline is projected
  from the measured `10,000`-step short-window per-step cost on the same host
  (`Elizabeths-Mac-Mini`, `aarch64`). The 2-D/3-D deforming `peri_state` +
  `peri_thermal` sub-App builder (`build_thermo_mechanical_peri_subapp`) is
  currently serial (in-process `PeriNs`); combining live `peri_state`
  deformation with multi-rank SOIL MPI decomposition is a natural next step
  once `peri_state` MPI bond-family plugins are wired into `PeriNs`.
