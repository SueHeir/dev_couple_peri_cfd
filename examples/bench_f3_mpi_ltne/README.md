# `bench_f3_mpi_ltne` — 1/2/4-Rank MPI LTNE Heat-Exchange Invariance Gate

**Rung:** F3 (MPI LTNE Invariance) · **Evidence tier:** Numerical verification (multi-rank MPI decomposition invariance, discrete heat-exchange conservation, analytical steady LTNE slab, and transient Schumann 1929 step-response reference)

## What it verifies

Exercises the full two-way `grass_multi` thermal coupling seam
(`couple_peri_cfd_thermal` in `crates/peri_cfd/src/heat.rs` and
`compute_interphase_heat_exchange_mpi` in `crates/peri_cfd/src/seam.rs`) with
live SOIL MPI ghost exchange in `PeriThermalPlugin` (including odd-reflected
`FixedLayerMode::Mirror`) across serial (no `mpi-routing` feature) and live
OpenMPI runs at `1`, `2`, and `4` ranks (`1×1×1`, `2×1×1`, `2×2×1`) for both
`Trilinear` (B1) and `QuadraticBSpline` (B2) kernels:

1. **Gate 1 — Steady 2-D throughflow LTNE porous slab (`SLAB`, `SLAB_PROFILE`):**
   Steady compressible flow through a 2-D porous slab (`24 × 16 × 1`; `φ = 0.14`,
   `ε = 0.86`, `L = 0.10 m`, `u_in = 5 m/s`, `T_in = 300 K`, `T_hot = 400 K`,
   `Hllc` + `VanAlbada` MUSCL + `TVD-RK3`, 40,000 coupled steps) coupling
   `WakaoKaguei` volumetric heat transfer (`d_p = 4.0 mm`) with nonlocal 2-D
   `PeriThermalPlugin` conduction (`dim = 2`, `k_eff,s = 80 W/(m·K)`,
   `surface_correction = true`, `m = 3`, periodic `y`, odd-reflected
   `FixedLayerMode::Mirror` hot back face at `x = L` with `2m = 6` fictitious
   collar columns). Because SOIL's domain includes the mirror collar
   (`x ∈ [0, 0.1292 m]`) while CFD covers `x ∈ [0, 0.10 m]`, SOIL and CFD
   `x`-rank cuts (`0.0646 m` vs. `0.0500 m`) are intentionally misaligned; on
   `2×2×1`, cross-rank thermal bonds and `y`-periodic B2 coupling stencils also
   straddle the `y` rank cut. Verifies `T_g(x)` and `T_s(x)` against
   `steady_ltne_slab_analytic`, global steady energy balance
   `|q_cond_in - q_adv_num| / |q_adv_ex|`, discrete interphase heat-pair
   symmetry `|Σ_p Q̇_{gs,p} + Σ_c V_c S_{E,c}| / |Σ_p Q̇_{gs,p}|`, transverse
   `y`-uniformity, and 1/2/4-rank invariance vs. serial.
2. **Gate 2 — Transient 2-D Schumann (1929) step-response (`SCHUMANN`, `SCHUMANN_SNAP`, `SCHUMANN_PROFILE`, `SCHUMANN_BT`):**
   Zero-conduction (`k_s = 0`) step-response benchmark (`24 × 16 × 1`; `1×1×1`,
   `2×1×1`, `2×2×1`; `NTU = 2.0` via `WakaoKaguei`, `T_0 = 300 K`,
   `ΔT = 2.0 K`, `u_in = 10 m/s`, `z_max = 2.0`, 7,374 coupled steps) with
   asymmetric SOIL `x`-bounds (`[-0.01, 0.12] m`, shifting SOIL's `x`-cut to
   `0.055 m` vs. CFD's `0.050 m`). Verifies spatial snapshots at
   `z_ref ∈ {1.0, 2.0}` and outlet breakthrough (`z_out ≥ 0.25`) against the
   exact Bessel-series `schumann_analytic` solution (Schumann 1929), discrete
   heat-pair symmetry at every step, transverse `y`-uniformity, and 1/2/4-rank
   invariance vs. serial.

## Results & Pass Band

Executed in `--release` mode on **`Elizabeths-Mac-Mini`** (mini-1, `arm64-apple-darwin`, OpenMPI 5.0.11), 2026-12-09, after the stiff-limit deposition change below (log: `examples/parity_ltne_deposition_stiff_limit/logs/f3_mpi_ltne/`):

| Gate & Metric | Measured (`Trilinear` / `B2`, serial & 1/2/4 ranks) | Pass band | Status |
|---|---|---|---|
| **Gate 1:** Steady slab `T_g` / `T_s` L2 vs. `steady_ltne_slab_analytic` | `0.381% / 0.190%` (`B1`), `0.384% / 0.187%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 1:** Global steady flux balance `\|q_cond_in - q_adv\| / \|q_adv_ex\|` | `0.030%` (`B1` and `B2`) | `≤ 2.0%` | **PASS** |
| **Gate 1:** 1/2/4-rank invariance vs. serial (`T_g`, `T_s`, `q_cond`, `Q_int`) | `T_g ≤ 4.55e-15`, `T_s ≤ 2.84e-15`, `q_cond = 0`, `Q_int = 0` | `≤ 1e-11` | **PASS** |
| **Gate 1:** Interphase heat-pair symmetry & `y`-uniformity | pair `2.21e-16 – 4.05e-16`; `y`-spread `6.31e-14 – 1.40e-13` | pair `≤ 1e-13`; `y` `≤ 1e-11` | **PASS** |
| **Gate 2:** Schumann snapshot `Θ_g` / `Θ_s` L2 (`z ∈ {1, 2}`) vs. exact | `0.329% / 0.307%` (`B1`), `0.321% / 0.252%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 2:** Schumann breakthrough `Θ_g` / `Θ_s` L2 (`z_out ≥ 0.25`) vs. exact | `1.445% / 1.011%` (`B1`), `1.427% / 0.634%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 2:** 1/2/4-rank invariance vs. serial (snapshots & breakthrough) | `snap ≤ 5.10e-13`, `bt ≤ 3.90e-13` (`B1` & `B2`, all ranks) | `≤ 1e-11` | **PASS** |
| **Gate 2:** Interphase heat-pair symmetry & `y`-uniformity | pair `2.22e-16 – 4.42e-16`; `y`-spread `7.20e-14 – 1.71e-13` | pair `≤ 1e-13`; `y` `≤ 1e-11` | **PASS** |

Wall times on **`Elizabeths-Mac-Mini`** (mini-1, `arm64-apple-darwin`; the
Mac was shared with other fleet jobs, so these are not clean timings):
- Gate 1 (40,000 steps): `67.7 s` serial, `69.4 s → 90.7 s → 170.1 s` (`Trilinear`, 1→2→4 ranks); `79.7 s` serial, `90.1 s → 101.3 s → 188.3 s` (`B2`, 1→2→4 ranks).
- Gate 2 (7,374 steps): `10.7 s` serial, `12.5 s → 15.0 s → 28.6 s` (`Trilinear`, 1→2→4 ranks); `14.4 s` serial, `14.7 s → 16.6 s → 32.4 s` (`B2`, 1→2→4 ranks).

### Stiff-limit deposition change (2026-12-09)

The gas-side deposition went back to the adjoint form `-w_{p,c} Q̇_p / V_c`,
with a per-cell sliver-guard cap (see `crates/peri_cfd/src/heat.rs` and
`examples/parity_ltne_deposition_stiff_limit/`). The cell-local form of
`4b5df1f` conducted heat between stencil planes. Every band is unchanged and
every gate passes. Every `Trilinear` number is identical to the previous run.
The `B2` values move, as expected, because `B2` stencils span three cells:

| `B2` metric | cell-local (previous run, mini-1) | this change (mini-1) |
|---|---|---|
| Gate 1 `T_g` / `T_s` L2 | `0.381% / 0.186%` | `0.384% / 0.187%` |
| Gate 2 snapshot `Θ_g` / `Θ_s` L2 | `0.335% / 0.276%` | `0.321% / 0.252%` |
| Gate 2 breakthrough `Θ_g` / `Θ_s` L2 | `1.395% / 0.597%` | `1.427% / 0.634%` |

The breakthrough `T_s` value `0.634%` is the pre-`4b5df1f` figure recorded in
the section below. The heat pair stays at `≤ 4.42e-16` against `1e-13`. This
shows that the change keeps the `ΔT_g` accumulation fix: `Q̇_p` is still
`h V_p ΔT_g`, and the deposition redistributes exactly `Σ_c w g = |ΔT_g|`.

### Heat-pair regression (2026-12-09) and its fix

Commit `4b5df1f` (cell-local `ΔT` LTNE deposition) made Gate 2's heat-pair
check fail with `pair = 2.647e-1` (serial `Trilinear`) and up to `1.148`
under MPI. Bisect on mini-2: `8690a09` (parent) gives `2.22e-16`, `4b5df1f`
gives `2.647e-1`, and `main` at `9436e3f` (after PR #76) still gave `2.647e-1`.
The deposition built each cell's sink from the exact difference
`T_{g,c} - T_{s,p}`, but the PD side still used
`Q̇_p = h V_p (fl(Σ_c w T_{g,c}) - T_{s,p})`. The two agree only to the
absolute rounding of the interpolated `T_g` (`~eps · 300 K`), which is not
round-off *relative to `Q̇`* when `|T_g - T_s| << T`. In Schumann, the solid ahead
of the front sits at equilibrium and `ΔT = 2 K`, so this happens all the time.
The fix (`crates/peri_cfd/src/heat.rs`, `seam.rs`) adds
`ΔT_g = Σ_c w_{p,c} (T_{g,c} - T_{s,p})` to the accumulation and uses
`Q̇_p = h V_p ΔT_g`. In the MPI path, `T_{s,p}` is now routed to CFD ranks
before the gather. Both sides now share identical per-cell rounding. The
`1e-13` band was **not** changed. It was derived correctly: the identity
`Σ_c V_c S_{E,c} = -Σ_p Q̇_p` is exact in exact arithmetic for this
deposition, so a round-off band is the right gate. The regression test is
`heat::tests::cell_local_deposition_conserves_near_equilibrium`. It gives `5.1e-5`
without the fix and passes `< 1e-13` with it. The B2 Schumann L2 values moved
slightly between the old README run and this one (e.g. breakthrough
`T_s` `0.634% → 0.597%`). That shift comes from the deposition change in `4b5df1f`
itself (the bisect shows the same B2 values at `4b5df1f`), not from this fix.

## Run & regenerate plots

```bash
# Run full serial + 1/2/4-rank MPI sweep and regenerate plots:
python3 examples/bench_f3_mpi_ltne/sweep.py

# Run sweep without matplotlib (e.g. headless build host) then plot from CSV:
python3 examples/bench_f3_mpi_ltne/sweep.py --no-plot
uv run --with matplotlib --with numpy python examples/bench_f3_mpi_ltne/sweep.py --from-csv examples/bench_f3_mpi_ltne/results.csv
```

## Plots

![Steady 2-D LTNE slab profiles and 1/2/4-rank invariance vs serial](plots/mpi_ltne_slab_invariance.png)

![Transient Schumann (1929) breakthrough and 1/2/4-rank invariance vs serial](plots/mpi_schumann_invariance.png)

## Honest read

Verifies exact 1/2/4-rank (`1×1×1`, `2×1×1`, `2×2×1`) MPI decomposition
invariance, discrete interphase heat-pair conservation, and analytical
agreement for two-way coupled LTNE heat exchange combining live
`PeriThermalPlugin` ghost communication (with odd-reflected
`FixedLayerMode::Mirror`) and `peri_cfd` MPI-routed coupling across both
`Trilinear` and `QuadraticBSpline` kernels. During development this gate also
caught a sub-App double-preparation defect in `couple_peri_cfd_thermal`
(`crates/peri_cfd/src/heat.rs`), where calling `peri.prepare()` / `cfd.prepare()`
before `parent.add_subapp_typed` caused `PeriLatticePlugin` to execute twice;
preparing through `grass_multi::SubApps::prepare` resolved it cleanly.
Stationary uniform Cartesian meshes and fixed solid geometry (`∂ε/∂t = 0`) are
tested here; periodic CFD boundary wrapping across MPI ranks remains deferred
in `cfd_boundary` (transverse CFD boundaries use `SlipWall`, while SOIL thermal
bonds and `peri_cfd` coupling stencils wrap periodically in `y`), and
deforming/coupled thermo-mechanical MPI invariance belongs to Rung F4+.
