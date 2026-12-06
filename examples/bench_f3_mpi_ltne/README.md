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

Executed in `--release` mode on **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`, OpenMPI 5.0.11):

| Gate & Metric | Measured (`Trilinear` / `B2`, serial & 1/2/4 ranks) | Pass band | Status |
|---|---|---|---|
| **Gate 1:** Steady slab `T_g` / `T_s` L2 vs. `steady_ltne_slab_analytic` | `0.381% / 0.185%` (`B1`), `0.383% / 0.182%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 1:** Global steady flux balance `\|q_cond_in - q_adv\| / \|q_adv_ex\|` | `0.030%` (`B1` and `B2`) | `≤ 2.0%` | **PASS** |
| **Gate 1:** 1/2/4-rank invariance vs. serial (`T_g`, `T_s`, `q_cond`, `Q_int`) | `T_g ≤ 4.60e-14`, `T_s ≤ 2.64e-13`, `q_cond ≤ 1.45e-12`, `Q_int ≤ 5.08e-12` | `≤ 1e-11` | **PASS** |
| **Gate 1:** Interphase heat-pair symmetry & `y`-uniformity | pair `2.20e-16 – 3.38e-16`; `y`-spread `6.54e-14 – 7.59e-13` | pair `≤ 1e-13`; `y` `≤ 1e-11` | **PASS** |
| **Gate 2:** Schumann snapshot `Θ_g` / `Θ_s` L2 (`z ∈ {1, 2}`) vs. exact | `0.329% / 0.307%` (`B1`), `0.321% / 0.252%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 2:** Schumann breakthrough `Θ_g` / `Θ_s` L2 (`z_out ≥ 0.25`) vs. exact | `1.445% / 1.011%` (`B1`), `1.427% / 0.634%` (`B2`) | `≤ 2.0%` | **PASS** |
| **Gate 2:** 1/2/4-rank invariance vs. serial (snapshots & breakthrough) | `snap ≤ 5.43e-12`, `bt ≤ 1.25e-12` (`B1` & `B2`, all ranks) | `≤ 1e-11` | **PASS** |
| **Gate 2:** Interphase heat-pair symmetry & `y`-uniformity | pair `2.20e-16 – 4.42e-16`; `y`-spread `7.67e-14 – 1.97e-13` | pair `≤ 1e-13`; `y` `≤ 1e-11` | **PASS** |

Wall times on **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`):
- Gate 1 (40,000 steps): `26.0 s → 19.4 s → 16.6 s` (`Trilinear`, 1→2→4 ranks), `29.0 s → 21.0 s → 18.1 s` (`B2`, 1→2→4 ranks).
- Gate 2 (7,374 steps): `4.3 s → 3.2 s → 2.7 s` (`Trilinear`, 1→2→4 ranks), `4.8 s → 3.6 s → 3.0 s` (`B2`, 1→2→4 ranks).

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
