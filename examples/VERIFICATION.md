# dev_couple_peri_cfd Numerical and Software Verification

This document records numerical and software verification evidence for the
volume-fraction peridynamics ↔ compressible CFD coupling (`crates/peri_cfd`).
These gates prove discrete conservation, MPI decomposition invariance, adjoint
consistency, well-balancing (`p ∇ε`), and formal order of accuracy; they do not
by themselves validate physical interphase closures against experiments or
analytical porous-flow laws (tracked separately in
[`VALIDATION.md`](VALIDATION.md)).

All Rung F1 sweeps below were executed in `--release` mode on
**`Elizabeths-Mac-Mini`** (`arm64-apple-darwin`) and verified with the
corresponding `sweep.py` scripts.

## Status on the current dependencies (2026-12-26)

soil `f3809d9`, dev_soil_peri `c2decc6`, dev_field_efvm `ddccf51b`; grass and field
unchanged. The table was measured with dev_soil_peri `e5019b0`. `c2decc6` gives 2-D
state-based solids the constants of plane strain. That changes Gate 6 of
`bench_multirate_long_duration` and one case of `multirate_tests`, which were re-measured.
Measured on x86_64 Linux, `--release`, with unchanged gates and settings.

**Moving the dependencies up to `e5019b0` changed no gated number.** Every benchmark in the first two
rows was run with the old and the new versions on one machine, and the outputs agree
digit for digit, wall-clock columns aside. The failures below exist with the old
versions too. They come from three commits to `crates/peri_cfd/src/quasi_steady.rs`
on 2026-12-11.

| Benchmark or test | Status | Note |
|---|---|---|
| All F1 sweeps; F2 Darcy–Forchheimer, momentum, static load, stiff drag; F3 equilibration, throughflow slab, Schumann | **PASS** | Committed tables kept: differences from them are solver-tolerance or round-off level |
| `bench_f2_quasi_steady_advance` | **PASS** | Data replaced; it needs more substeps than before |
| `bench_f0_deformed_porous_block` | **PASS** | Committed data kept. Old and new versions agree in every case run with both. Gate 4 compaction passes by `4e-5` percentage points; see its README |
| `bench_f6_fraction_interface_heatflux` | **PASS** | Data replaced; three uncorrected cylinder cases were not re-measured. Old and new versions agree in every case run with both |
| `bench_f2_mpi_coupling`, `bench_f3_mpi_ltne` (serial, 1/2/4 ranks) | **PASS** | New versions only. `bench_f2_mpi_coupling --scaling` was not re-measured |
| `bench_multirate_long_duration` | **PASS** | Data, plots and audit logs replaced. Six solves over all runs are accepted at round-off; see its section |
| `cargo test -p peri_cfd` (serial) | **PASS** | `314` passed, `0` failed, with `c2decc6` |
| One MPI test file, below | **FAIL** | `f3_mpi_real_gas_ltne_sliver` on 4 ranks. The other 34 files pass on 1, 2 and 4 ranks |

`f7267f4` and `035b40d` multiply the residual by the solid timestep instead of the
acoustic one (450 to 785,000 times larger here) and always enforce the absolute
tolerance. `4984766` enforces the relative tolerance too. The serial tests were given
looser tolerances in the same commits; these files and the multirate benchmark were
not. No tolerance is changed here. The table lists what the solves reach on one rank at the
substep cap they had then.

| Test (`--features mpi-routing`, 1/2/4 ranks) | Refused since | Final residual | Tolerance (absolute, relative) | Reading | Now |
|---|---|---|---|---|---|
| `f2_mpi_quasi_steady_advance` | `f7267f4` | `3.49e-6` | `1e-7`, `1e-5` | Was still converging at its cap of `2,000` substeps; the cap is now `4,000` | PASS; its solve with Anderson acceleration is compared in another way (below) |
| `f2_mpi_darcy_diff_precond_and_cell_drag` | `035b40d` | `8.06e-10` | `1e-10`, `1e-7` | At round-off: the state changes by `8e-17` per substep | PASS |
| `f3_mpi_point_implicit_ltne` | `035b40d` | `2.53e-12` | `1e-12`, `1e-12` | At round-off (`1e-16`) | PASS |
| `f3_mpi_real_gas_ltne_sliver` | `035b40d` | `2.30e-12` | `1e-12`, `1e-12` | At round-off (`8e-16`) | PASS on 1 and 2 ranks; **FAIL** on 4: parity `1.119e-10` against `1e-10` |
| `multirate_mpi_tests` | `4984766` | `2.14e-11`, ratio `4.5e-5` | `1e-9`, `1e-7` | At round-off (`2e-16`); the warm start leaves no room for the relative test | PASS |

**Round-off stop.** A solve that reaches `max_substeps` is accepted if its residual is at
most `64 ε Δt_solid / Δt_acoustic` (at most `1e-6`) at the last checks and its state passes
the state-change test. A solve that meets its tolerances stops as before, digit for digit.
"Error" is the largest difference in density / momentum from a march three times as long,
on 1 to 4 ranks.

| Case accepted this way | Residual | Limit | Error |
|---|---|---|---|
| `f2_mpi_darcy_diff_precond_and_cell_drag` | `1.0e-9` | `1.1e-8` | `1e-14` / `6e-13` |
| `f3_mpi_point_implicit_ltne` | `2.5e-12` | `1.9e-11` | `1e-14` / `1e-11` |
| `f3_mpi_real_gas_ltne_sliver` | `2.8e-12` | `6.4e-12` | `1e-13` / `2e-12` |
| `multirate_mpi_tests` | `2.4e-11` | `8.8e-10` | `5e-14` / `2e-12` |
| `bench_multirate_long_duration`, 1-D | `2.9e-10` | `1.2e-8` | `3e-14` / `9e-13` |

Solves of the last two that meet their tolerances have errors up to `7e-8` / `9e-7`. A stalled
solve (residual `1.9e-2`, error `4e-2`) and one cut short (`1.2e-5`, `1.3e-5`) are still
refused (`weiss_smith_pseudo_cutoff_tests`). Applying the limit before the cap was rejected:
two solves of `dual_time_porous_mass_conservation_tests` then stopped while still converging,
with mass errors of `1.0e-10` and `4.0e-10` against `1e-10`.

**The Anderson solve of `f2_mpi_quasi_steady_advance`.** Three of the four solves of this test must take
exactly the substeps of one rank, and they do on 1, 2 and 4 ranks (`2,780`, `2,360`, `2,160`). The fourth
uses Anderson acceleration, and its substep count depends on round-off: it takes `1,300` on 2 ranks and
`1,280` on one, and one rank whose inlet velocity changes by `1` to `8` units of `2.2e-16` takes `1,280` to
`1,480`. The converged states differ by at most `3e-8`, but they cannot show a fault in the acceleration, which
changes the path and not the solution. That solve is therefore checked in two steps:

1. After exactly `100` substeps, before round-off grows, the state must match one rank to `1e-9`.
2. Run to convergence, all ranks must stop at the same substep and the state must match to `1e-5`, as before.

| Code, 2 and 4 ranks | Difference after `100` substeps | Test |
|---|---|---|
| Correct, inlet unchanged or changed by `-3` to `8` units | at most `1.4e-11` | passes, also on one rank |
| One rank's share missing from the Anderson sums | `5.6e-1`, `2.0e-1` | fails |
| Ghost cells counted in the sums | `2.3e-2`, `2.3e-2` | fails |
| Sums not reduced over the ranks | `3.3e-1`, `3.1` | fails |
| Right-hand side not reduced | `6.6e-1`, `4.6e-1` | fails |
| Off-diagonal terms not reduced | `4.9e-2`, `7.3e-2` | fails |

`1.119e-10` is amplified round-off, not a decomposition error: one rank whose initial
energy is changed by at most one unit in the last place differs from itself by `1.1e-10`
to `2.8e-10`.

### Periodic solids that are too narrow

A bond names its partner by a number, so it can hold only one periodic image of that partner. If a
neighbour is within the search radius through two images, one bond was dropped without a message.
Mid-length points of a lattice, horizon `2.01 dx`, search radius `2.51 dx`:

| Cells across | Bonds, 2-D | Bonds, 3-D | Sideways force under axial stretch, 2-D / 3-D | Conduction against a wide solid, 2-D / 3-D |
|---|---|---|---|---|
| `3` | `14` | `44` | `4e-14` / `3e-14` | `0.947` / `0.929` |
| `4` | `17` | `62` | **`1.8e-3`** / **`2.0e-3`** | `0.973` / `0.964` |
| `5` to `8` | `20` | `80` | `6e-14` / `4e-14` | `1` / `1` |

The force is relative to the largest axial force. At `4` cells the bonds at `+2 dx` and `-2 dx` reach the
same partner, and all points in one half of the solid keep the same one. The solid is then pushed
sideways although the problem is uniform across the flow. At `3` cells the loss is even, so the force
balances and does not show the error. At a horizon of `3 dx` the minimum is `7` cells, and `4` and `6`
give a sideways force.

`init_state_families_serial` and `build_peri_thermal_subapp` now stop with the minimum safe width, twice
the search radius. A lattice that loses no bond is accepted below that width (`5` cells here, against
`5.02 dx`), and each partner is then counted once. A neighbour at exactly half the width is refused only
if it carries weight (`narrow_periodic_solid_tests`).

**Effect on `bench_multirate_long_duration`** (x86_64 Linux, unchanged tolerances and caps, with the
round-off stop; refused solves were ignored so that every run could finish):

| Case | Exchanges refused | Largest transverse speed | `max u_x`, or errors of the halving study |
|---|---|---|---|
| 2-D halving, `4` across | `3` of `30`, at `2.3e-6` to `4.6e-6` | `1.2e-3 m/s` | `4.18e-3`, `2.08e-3`, `1.18e-3` |
| 2-D halving, `5` and `6` across | none | `5e-12 m/s` | `2.87e-3`, `1.41e-3`, `1.19e-4` |
| 3-D, `4` across | `1` of `26`, at `2.3e-7` | `2.1e-3 m/s` | `5.919 mm` |
| 3-D, `5` and `6` across | none | `4e-9 m/s` | `5.766 mm` |

The false transverse flow holds the van Albada limiter at its kink at zero slope, and there the residual
stops falling. The narrow solid is the trigger and the limiter only the mechanism. An earlier reading of
the 3-D stall as a limiter fault was incomplete.

Without the round-off stop, the halving study at `6` across also converges in all `30` exchanges. The
3-D case then stops at its first exchange, at `3.3e-12` and `1.2e-6` of its starting value against `1e-6`.
That is round-off and has nothing to do with the width.

**Other periodic solids in this repository.** Every example and test that builds one was checked:

| Case | Cells across | Needed |
|---|---|---|
| `bench_multirate_long_duration`, 2-D halving (now `16x6`) and 3-D (now `16x6x6`) | `4`, now `6` | `5` |
| `multirate_tests`, 2-D (now `16x6`) and 3-D (now `16x6x6`) | `4`, now `6` | `5` |
| `solid_point_implicit_ltne_tests`, three tests | `4`, now `6` | `5` |
| two unit tests in `heat.rs`, no conduction | `4`, now `8` | `7` |
| `bench_multirate_long_duration`, 2-D `24x6` / Gate 7 | `6` / `8` | `5` |
| `bench_f0` and `f0_solid_and_davies_tests`, horizon `m dx` | `2m + 2` | `2m + 1` |
| `bench_f6`, conjugate Couette and equilibration | `6`, `8` | `5` |
| `bench_f3_mpi_ltne` / `f3_mpi_ltne_exchange`, `multirate_mpi_tests`, `f3_mpi_solid_point_implicit_ltne` | `16` / `8` | `7` / `5` |
| `solid_family_dimension_tests` | `8` or more | `5` |
| 1-D slabs | one point, `1 m` thick; `16` or more along a periodic `x` | thicker than the horizon; `7` |

**`multirate_tests` at `4` and `6` cells across.** Only the width changes, and no assertion does. `5` and
`6` cells give the same displacements and temperatures.

| Quantity | 2-D, `4` | 2-D, `6` | 3-D, `4` | 3-D, `6` |
|---|---|---|---|---|
| Axial modulus of the solid, relative to the exact one | `1.141` | `1.021` | `1.008` | `1.035` |
| `max u_x` | `5.509 mm` | `6.260 mm` | `5.805 mm` | `5.708 mm` |
| Peak `\|∂ε/∂t\|` | `0.742 s⁻¹` | `1.066 s⁻¹` | `0.954 s⁻¹` | `0.880 s⁻¹` |
| Peak `\|W_comp\|`, grows with the area | `0.989 W` | `1.966 W` | `0.0725 W` | `0.153 W` |
| Mean temperature rise | `19.77 K` | `19.81 K` | `15.95 K` | `15.94 K` |

The modulus comes from the internal force under a quadratic axial displacement, with no gas solve; the
exact one is `E (1 - ν) / ((1 + ν)(1 - 2ν))`. The narrow solid is `11.7%` too stiff in 2-D and `2.6%` too
soft in 3-D, so `u_x` moves in opposite directions: `+13.6%` and `-1.7%`. The remaining difference was not
separated; the tests end while the solid is still settling.

The other widened tests assert properties only. In `solid_point_implicit_ltne_tests` the stable step moves
from `5.89` to `6.47 s` and from `1.43` to `1.57 s`, and temperatures by less than `0.3 K`.

**Limits.** The refusal checks the reference shape. Forces use the nearest image of the current positions,
so a bond flips to the wrong image once its ends move apart sideways by more than `0.5 dx` at `5` cells or
`1 dx` at `6`. No case here moves sideways. A 2-D solid that is periodic through a thickness below the safe
width is refused as well, although it has no neighbours that way; switch that periodic axis off.

**The two narrow cases of `bench_multirate_long_duration` are now `6` cells across.** The benchmark computes
the width from the horizon: the first whole number of cells above the safe width of `5.02 dx`. Tolerances,
caps and bands do not change.

| Gate 6 quantity | `4` across, refused solves ignored | `6` across |
|---|---|---|
| Halving, `u_x` errors | `4.18e-3`, `2.08e-3`, `1.18e-3` | `2.87e-3`, `1.41e-3`, `1.19e-4` |
| Halving, `ΔT_s` errors | `3.67e-2`, `1.53e-2`, `4.98e-3` | `3.60e-2`, `1.52e-2`, `5.00e-3` |
| 3-D `max u_x` | `5.919 mm` | `5.766 mm` |
| 3-D peak `\|∂ε/∂t\|` | `1.793 s⁻¹` | `1.655 s⁻¹` |
| 3-D peak `\|W_comp\|`, grows with the area | `0.136 W` | `0.288 W` |
| 3-D mean `T_s` at `0.6 s` | `354.93 K` | `354.91 K` |

The 2-D and 3-D cases are uniform across the flow, so they do not test transverse flow.

**Still open.** `build_peri_thermal_plugin_subapp` uses the family builder of dev_soil_peri, which has the
same fault and does not refuse a narrow solid yet.

### Solver fixes (2026-12-26)

| Fault | Before | After | Check |
|---|---|---|---|
| MUSCL flux with one ghost layer computed two different fluxes at a rank seam | A closed box lost `8.9e-4` of its mass on 2 ranks and `5.2e-4` on 4 in 300 steps | `7e-15` on 1, 2 and 4 ranks; equal to one rank cell by cell | `mpi_muscl_seam_conservation` |
| 2-D solids got the family of a 3-D cell | `60` neighbours to `4.243 dx` at a horizon of `2.01 dx` | `20` neighbours to `2.236 dx` | `solid_family_dimension_tests` |
| Porous and reacting timestep limits skipped a NaN cell | The old step was kept | Every rank stops | `unusable_state_timestep_tests` |
| Low-Mach pseudo-time march stalled at `min_mach = 1e-3` | Residual `1.9e-2` after `12,000` substeps, solution `4%` off | Converges in `3,900` substeps to a residual of `7e-11` | `weiss_smith_pseudo_cutoff_tests` |

The last fix gives the pseudo-time operator its own lower bound on the cutoff,
`pseudo_min_mach = 0.015`; the flux keeps `min_mach`. The solution matches a march with
no preconditioner to `1.8e-10`, while raising the flux cutoff to `0.05` changes it by
`4%`. `f3_mpi_weiss_smith_flux_and_ltne_dt_diff` and, with `mpi-routing`,
`weiss_smith_flux_and_ltne_dt_diff_tests` now pass with unchanged tolerances.

The stall is reduced, not cured: in `f3_mpi_weiss_smith_flux_and_ltne_dt_diff` the march
meets its tolerance at step `2,180` with a momentum error of `3e-5`, but if it is
continued the residual rises again, to `1.6e-2` by step `36,000`. The bound was chosen by
trial. Converged solutions agree to `1e-10` for bounds from `0.01` to `0.05`.

Study of the bound, one rank unless noted:

| `pseudo_min_mach` | Low-pressure case, substeps to its tolerance | Stiff heat-exchange case, residual after `6,000` substeps | 200 unconverged substeps, 4 ranks against one (limit `1e-10`) |
|---|---|---|---|
| `0` | stalls | `5.4e-12` | `5.6e-11` |
| `0.01` | `5,100` | `5.4e-12` | `8.5e-12` |
| **`0.015`** | `2,180` | `2.5e-12` | `5.5e-12` |
| `0.02` | `1,480` | `1.5e-12` | `3.2e-9` |
| `0.03` | `1,120` | `2.6e-12` | `1.5e-10` |
| `0.05` | `840` | `2.1e-8` | `1.5e-12` |

The last column is round-off amplified by the transient: one rank perturbed in the last
one or two places gives `1.8e-9` at `0.02` and `1.1e-11` at `0.015`.

## Summary ledger (Rung F1)

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f1_volume_conservation`](bench_f1_volume_conservation/README.md) | Numerical / MPI / adjoint | Deform vol err `3.442e-16` (`clamped = 0`); decomp vol err `8.236e-15`, max `\|Δφ\| = 0.000e+00`; adjoint err `5.330e-16`; Trilinear L2 orders `p = 2.015`, `u = 2.011`, `∇p = 2.006` | vol/adjoint `≤ 1e-13`; `\|Δφ\| ≤ 1e-14`; Trilinear `p, u ≥ 1.90`, `∇p ≥ 1.85` | **PASS** |
| [`bench_f1_freestream_preservation`](bench_f1_freestream_preservation/README.md) | Well-balancing + neg. control | Positive cases: max `\|Δρ\|/ρ_0 = 1.850e-16`, max `\|Δu\| = 1.059e-13 m/s`, max `\|Δp\|/p_0 = 2.872e-16`; neg. control (no `p ∇ε`): min `\|Δp\|/p_0 = 0.335` | `\|Δρ\|/ρ_0, \|Δp\|/p_0 ≤ 1e-12`; `\|Δu\| ≤ 1e-10`; neg. control `≥ 1e-2` | **PASS** |
| [`bench_f1_porous_euler_mms`](bench_f1_porous_euler_mms/README.md) | MMS order of accuracy | `order1` L1/L2 = `0.968` all vars; `muscl2` L1 = `2.365 / 1.944 / 2.170`, L2 = `2.364 / 1.943 / 2.171` | `order1 ≥ 0.90`; `muscl2 ≥ 1.85` (all vars, L1 & L2) | **PASS** |

---

## Rung F1 — Fraction Deposition, Adjoint Interpolation, and Volume-Averaged Euler

### 1. Conservative volume deposition, MPI rank invariance, and adjoint interpolation

[`bench_f1_volume_conservation`](bench_f1_volume_conservation/README.md) tests
three invariants of `crates/peri_cfd/src/deposit.rs` and
`crates/peri_cfd/src/interp.rs`:

- **Deforming solid through `grass_multi`:** a 3-D block of PD points (`φ = 0.14`)
  deforms under a spatially varying shear/compression velocity field inside
  `PeriNs` for 20 coupling steps across `N ∈ {8, 16, 32, 64}` (`N × N × 4`, up
  to 131,072 PD points). Both `NearestCell` and `Trilinear` kernels conserve
  total solid volume to **`3.442e-16`** with zero clamped cells.
- **Multi-rank decomposition invariance:** depositing a sheared 3-D point cloud
  onto `1×1×1`, `2×1×1`, `2×2×1`, `2×2×2`, and `4×2×1` decomposed `UniformMesh`
  subdomains yields max global volume error **`8.236e-15`** and max cell-by-cell
  `φ` difference vs. serial **`0.000e+00`**. A live 4-rank OpenMPI integration
  test (`crates/peri_cfd/tests/f1_mpi_volume_conservation.rs`) also passes on
  all 4 ranks under `mpirun --oversubscribe -np 4`.
- **Adjoint gas-state interpolation:** on a smooth 2-D trigonometric field over
  `N ∈ {8, 16, 32, 64, 128}`, `Trilinear` achieves L2 convergence orders
  `2.015` (`p`), `2.011` (`u`), and `2.006` (`∇p`), `NearestCell` achieves
  `1.024 / 1.022 / 1.020`, and the discrete adjointness residual
  `|<I p, V>_p - <p, D V>_c| / |<p, D V>_c|` is **`5.330e-16`**.

![Volume conservation and rank invariance](bench_f1_volume_conservation/plots/volume_conservation.png)

![Adjoint gas-state interpolation convergence](bench_f1_volume_conservation/plots/interpolation_convergence.png)

**Honest read:** verifies exact discrete conservation and adjointness on
uniform Cartesian meshes only. Stretched/AMR meshes and live PD bond forces are
not exercised here.

### 2. Free-stream preservation and well-balanced `p ∇ε` treatment

[`bench_f1_freestream_preservation`](bench_f1_freestream_preservation/README.md)
verifies that the volume-averaged compressible Euler operator
(`crates/peri_cfd/src/euler_porous.rs`) preserves a uniform free stream across a
still porous block to machine precision when `p ∇ε` is discretized using the
exact same face void fractions `ε_f = 0.5(ε_L + ε_R)` as the pressure flux and
MUSCL slopes are reconstructed on intrinsic states `U_intr = U_ε / ε`:

- **Positive cases** (quiescent sharp 2-D block, `u_∞ = 50 m/s` parallel to a
  sharp porous slab, and uniform `ε = 0.86` medium; 1st-order and 2nd-order
  MUSCL; 100 RK3 steps): max `|Δρ|/ρ_0 = 1.850e-16`, max `|Δu| = 1.059e-13 m/s`,
  max `|Δp|/p_0 = 2.872e-16`.
- **Negative controls** (`enable_nozzle_term = false`): omitting `p ∇ε` causes
  immediate `33.5 % – 57.8 %` pressure blowup and `> 11 m/s` spurious velocity.
- **Companion quasi-1D nozzle diagnostic** (`M = 2` flow normal to a smooth 1-D
  porous bump, `u_∞ · ∇ε ≠ 0`): documents that normal flow through a porous
  constriction obeys the quasi-1D variable-area nozzle invariants (`ε ρ u`,
  `h_0`, `p / ρ^γ` conserved to `1.35e-3 / 6.01e-4 / 2.15e-5` on `N = 128`) and
  recovers the free stream downstream.

![Free-stream preservation vs negative control](bench_f1_freestream_preservation/plots/freestream_preservation.png)

![Quasi-1D normal-flow nozzle diagnostic](bench_f1_freestream_preservation/plots/quasi1d_nozzle_diagnostic.png)

**Honest read:** tests stationary `ε(x)` well-balancing only; the compaction
work term `-p ∂ε/∂t` for deforming solids enters at Rung F4.

### 3. Method of Manufactured Solutions (MMS) for volume-averaged Euler

[`bench_f1_porous_euler_mms`](bench_f1_porous_euler_mms/README.md) verifies
formal spatial order of accuracy on `N ∈ {16, 32, 64, 128, 256}` with smooth
`ε(x) = 0.85 + 0.10 sin(2πx)` and time-dependent `(ρ, u, p)` integrated with
TVD-RK3 to `t_end = 1e-3 s`:

- `order1` (`VolumeAveragedFluxPlugin`): L1 and L2 orders **`0.968`** across
  all three conserved variables `(ε ρ, ε ρ u, ε ρ E)`.
- `muscl2` (`VolumeAveragedMusclPlugin` with `IntrinsicLimiter::Unlimited`):
  L1 orders **`2.365 / 1.944 / 2.170`**, L2 orders **`2.364 / 1.943 / 2.171`**.
  (`muscl2_mc` with `MonotonizedCentral` is also plotted to show textbook TVD
  extremum clipping on smooth sine waves.)

This gate caught a real defect during development: ghost-cell slopes on periodic
seams were initially zero because `UniformMesh::axis_neighbors` returns `&[]`
for ghost cells, degrading L2 convergence to `O(h)`. Wrapping interior-edge
slopes into the first periodic ghost layer restored strict periodic conservation
and full 2nd-order convergence.

![Volume-averaged Euler MMS grid convergence](bench_f1_porous_euler_mms/plots/mms_convergence.png)

**Honest read:** 1-D periodic smooth flow with stationary `ε(x)` only; shocks
across porous interfaces and multi-D MMS are not yet covered.

---

## Rung F2 — Interphase Momentum Conservation to Round-Off

All Rung F2 verification runs were executed in `--release` mode on
**`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`) and verified with
`sweep.py`.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f2_momentum_conservation`](bench_f2_momentum_conservation/README.md) | Discrete conservation (Euler & TVD-RK3) | Nozzle/pgrad duality: `9.108e-17` (`NearestCell`), `2.147e-16` (`Trilinear`); drag exchange pair: `0.000e+00 – 3.892e-15`; 50-step coupled total momentum drift: `1.057e-15 – 1.675e-15` (Euler & RK3, `Constant` varying, `KozenyCarman`, `Ergun`) | all conservation residuals `≤ 1e-13` | **PASS** |

[`bench_f2_momentum_conservation`](bench_f2_momentum_conservation/README.md)
verifies exact discrete momentum conservation for `crates/peri_cfd/src/drag.rs`
and `crates/peri_cfd/src/seam.rs`:

- **Drag exchange-pair conservation:** `Σ_c V_c S_mom,c + Σ_p F_drag,p = 0` to
  **`3.892e-15`** across both `NearestCell` and `Trilinear` kernels and all
  permeability laws (`Constant` spatially varying, `KozenyCarman`, `Ergun`).
- **Nozzle / pressure-gradient duality:** on a periodic 2-D mesh with
  non-uniform `ε(x, y)` and non-uniform `p(x, y)`,
  `Σ_c V_c p_c (∇_h ε)_c + Σ_p (-V_p ∇_h p_p) = 0` to **`2.147e-16`**.
- **Full 50-step coupled trajectory (`grass_multi`):** with stage-weighted
  interphase force accumulation (`1.0` for Forward Euler; exact Shu–Osher
  weights `1/6, 1/6, 2/3` for TVD-RK3), total gas + solid momentum
  `P_tot(t) = P_gas(t) + P_solid(t)` is conserved to **`1.675e-15`**.

![Total momentum conservation over 50 coupled RK3 steps](bench_f2_momentum_conservation/plots/momentum_conservation.png)

**Honest read:** proves exact discrete momentum conservation on periodic
uniform Cartesian meshes with fixed `dt` and zero cell clamping; moving solid
positions with `∂ε/∂t ≠ 0` enter at Rung F4.

---

## Rung F3 — Discrete Total Energy Conservation (`E_gas + E_solid`)

[`bench_f3_thermal_equilibration`](bench_f3_thermal_equilibration/README.md)
(run in `--release` mode on **`Elizabeths-Mac-Mini`**, `arm64-apple-darwin`)
verifies discrete total energy conservation across the `grass_multi` seam
(`crates/peri_cfd/src/heat.rs`):

- **Discrete source/sink duality (`f3_ltne_tests`):** `|Σ_p Q̇_{gs,p} + Σ_c V_c S_{E,c}| / |Σ_p Q̇_{gs,p}| < 1e-14` for both `NearestCell` and `Trilinear` stencils on a non-uniform 3-D mesh.
- **Equilibration ODE sweep:** max `|E_tot(t) - E_tot(0)| / E_tot(0) = 2.007e-14` (gate `≤ 1e-13`) across `WakaoKaguei` & `Gunn` × `Euler` & `RK3`.
- **Simultaneous compressible flow + `peri_thermal` conduction + interphase exchange:** spatially non-uniform initial temperatures (`T_s = 300 + 150 sin(2πx)`, `T_g = 500 + 60 cos(2πx)`, `k_s = 25 W/(m·K)`) run for 400 coupled steps across all 8 combinations of `{order1, muscl2} × {euler, rk3} × {nearest, trilinear}` transferring `~125 kJ` between phases: max `|E_tot(t) - E_tot(0)| / E_tot(0) = 5.387e-15` (gate `≤ 1e-13`). **PASS**.

![Total energy conservation with active conduction and compressible flow](bench_f3_thermal_equilibration/plots/energy_conservation.png)

**Honest read:** verifies exact discrete energy conservation for stationary
solids (`∂ε/∂t = 0`) on closed periodic domains; mechanical work `-p ∂ε/∂t`
and drag dissipation belong to coupled thermo-mechanical rungs (Rung F4+).

---

## Rung F2 Addendum — Point-Implicit Stiff Darcy–Forchheimer Drag

[`bench_f2_stiff_drag`](bench_f2_stiff_drag/README.md) (run in `--release` mode
on **`Elizabeths-Mac-Mini`**, `arm64-apple-darwin`) verifies the point-implicit
quadratic Darcy–Forchheimer drag update (`DragIntegration::PointImplicit` in
`crates/peri_cfd/src/drag.rs`):

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f2_stiff_drag`](bench_f2_stiff_drag/README.md) | Analytical (0-D ODE + 1-D compressible integral) + neg. control | Non-stiff temporal order `0.997`, `\|u_imp - u_exp\| / u_exact = 2.959e-3`; stiff stability to `Δt / τ_drag = 1000` (`φ = 0.50`, `u = 10 m/s`, `τ_drag = 0.355 μs`, max mom err `4.441e-16`; explicit fails at `Δt / τ_drag ≥ 3`); stiff slab (`φ ∈ {0.45, 0.50, 0.55}`, `Δt_CFL / τ_drag ∈ [5.63, 6.84]`): `Δp` rel err `2.91% – 2.98%`, load `0.9998`, grid conv `7.36% → 2.85% → 1.22%` (`N_x = 40, 80, 160`); explicit neg. control diverges | order `≥ 0.95`; non-stiff diff `≤ 5e-3`; mom err `≤ 1e-13`; stiff slab `Δp` & load err `≤ 3.0%`; monotonic grid conv; explicit neg. control fails | **PASS** |

![Non-stiff temporal convergence and stiff relaxation stability](bench_f2_stiff_drag/plots/stiff_drag_stability_convergence.png)

![Stiff porous-slab pressure-drop verification and grid convergence](bench_f2_stiff_drag/plots/stiff_slab_verification.png)

**Honest read:** point-implicit drag is unconditionally stable for arbitrarily
small `τ_drag`, preserves exact steady states with zero `Δt`-splitting error,
and conserves total gas + solid momentum to floating-point round-off; transient
drag relaxation is first-order `O(Δt)` per substage. Deforming skeletons
(`∂ε/∂t ≠ 0`) enter at Rung F4.

---

## Rung F0 — Coupled Global Momentum Balance & State-Based Column Verification

Executed in `--release` mode on **`Elizabeths-Mac-Mini`** / **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`) via [`bench_f0_deformed_porous_block`](bench_f0_deformed_porous_block/README.md).

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f0_deformed_porous_block`](bench_f0_deformed_porous_block/README.md) (Gate 2: $\delta$/$m$ convergence) | Analytical convergence | $\delta$-order `1.155` ($u_x$ L2 `11.56% → 5.45% → 2.33%`), $m$-conv step diff drops `3.0×`, clamp reaction err `6.07e-10` | order $\ge 0.85$, finest L2 $\le 2.5\%$, rxn $\le 10^{-8}$ | **PASS** |
| [`bench_f0_deformed_porous_block`](bench_f0_deformed_porous_block/README.md) (Gate 3: coupled momentum balance, $C^0$ Trilinear vs $C^1$ B2) | Coupled steady-state conservation | **B2 ($C^1$):** drag pair `7.17e-15`, gas flux `1.24e-14` (cell `1.33e-6`), clamp `1.13e-13`. **Trilinear ($C^0$):** drag pair `6.53e-15`, gas flux `5.75e-15` (cell `2.91e-6`), clamp `9.87e-13` | Drag pair $\le 10^{-13}$, clamp $\le 10^{-8}$, gas mom $\le 10^{-4}$ | **PASS** |
| [`bench_f0_deformed_porous_block`](bench_f0_deformed_porous_block/README.md) (Gate 4: B2 vs Trilinear interior $\phi(x)$ smoothness & two-way convergence) | Coupled self-convergence + kernel comparison | **B2 ($C^1$):** `highcomp_m013` $\Delta p$ `+6.46%`, comp `+4.63%`, $\Delta\rho/\rho = 20.78\%$, interior $\phi(x)$ ripple `0.91%` max / `0.35%` RMS (`0` dips; `8.6×` / `8.2×` lower than Trilinear `7.77%` / `2.82%`, `2` dips); ladder $\Delta p$ `21.70 → 22.05 → 22.23 kPa` (`2.02×` step drop), comp `8.3135% → 8.2684% → 8.2235%` (monotonic). **Trilinear ($C^0$):** also **PASS** | Two-way shift $\ge 2\%$, $\Delta\rho/\rho > 10\%$, monotonic step drop in $\Delta p$ & comp (unrelaxed) | **PASS** |

![Gate 2 one-way column convergence](bench_f0_deformed_porous_block/plots/gate2_oneway_column_convergence.png)

![Gate 3 global momentum balance](bench_f0_deformed_porous_block/plots/gate3_global_momentum_balance.png)

**Honest read:** with the smooth differentiable `IntrinsicLimiter::VanAlbada` limiter and matched $dx_{\text{pd}} = dx_{\text{cfd}}$ deposition, all three coupled steady-state global momentum balances hold to floating-point round-off for both `Trilinear` ($C^0$) and `QuadraticBSpline` (B2, $C^1$; drag pair `7.17e-15`, clamp `1.13e-13`, HLLC gas flux `1.24e-14`, gas cell `1.33e-6` at compaction `5.32%`, $\Delta\rho/\rho = 12.11\%$). Upgrading to B2 eliminates the residual $O(5\%)$ $C^0$ cell-boundary ripple in $\phi(x)$ near the compressed downstream face (`7.77% → 0.91%` max, `2.82% → 0.35%` RMS, `0` interior dips) while passing every Gate 3 and Gate 4 band without relaxation; B2's 3-cell support slightly widens the smooth transition layer at porous-block faces by ~1 cell.

---

## Rung F1 Addendum — C¹ Quadratic B-Spline (B2) Kernel & Compaction Work `-p ∂ε/∂t`

[`bench_f1_b2_compaction_gate`](bench_f1_b2_compaction_gate/README.md) (run in
`--release` mode on **`Elizabeths-Mac-Mini-2`**, `arm64-apple-darwin`) verifies
the C¹ quadratic B-spline deposition/interpolation kernel
(`DepositionKernel::QuadraticBSpline` in `crates/peri_cfd/src/deposit.rs` and
`interp.rs`) and the compaction work term `-p ∂ε/∂t` in
`crates/peri_cfd/src/euler_porous.rs`:

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f1_b2_compaction_gate`](bench_f1_b2_compaction_gate/README.md) | Conservation / MPI / adjoint / analytical ODE / transient MMS + neg. controls | B2 deform vol err `5.163e-16` (`clamped = 0`), decomp vol err `2.003e-16`, `\|Δφ\| = 0.000e+00`, adjoint `1.066e-15`, interp L2 orders `p = 1.999`, `u = 1.999`, `∇p = 1.998`; aliasing RMS max `5.192e-2` (Trilinear) → `9.878e-3` (B2, `5.3×` reduction); adiabatic compaction ODE RK3 order `3.006`, finest `p/T/(p/ρ^γ)` err `4.267e-9` (neg. control `0.225`); transient MMS L2 orders `2.892 / 1.996 / 1.866` (neg. control `224×` worse) | vol/adjoint `≤ 1e-13`; `\|Δφ\| ≤ 1e-14`; interp `≥ 1.90 / 1.85`; aliasing `≥ 4×`; RK3 `≥ 2.80`, finest `≤ 1e-6`, neg. control `≥ 0.20`; MMS `≥ 1.85`, neg. control `≥ 50×` | **PASS** |

![B2 aliasing suppression and interpolation convergence](bench_f1_b2_compaction_gate/plots/b2_aliasing_and_interp.png)

![Compaction work RK3 temporal and transient MMS spatial convergence](bench_f1_b2_compaction_gate/plots/compaction_work_convergence.png)

**Honest read:** B2 conservation, adjointness, and beat-frequency suppression
are verified on uniform Cartesian meshes, and `-p ∂ε/∂t` is verified against
prescribed analytic `ε(x, t)` in 0-D adiabatic compression and 1-D transient
MMS; two-way coupled deforming porous mechanics with live solid constitutive
stresses belongs to Rung F4.

---

## Rung F2 Addendum — 1/2/4-Rank MPI-Routed Coupling Invariance & 1/2/4/8-Rank Neighborhood Halo Scaling

[`bench_f2_mpi_coupling`](bench_f2_mpi_coupling/README.md) (run in `--release`
mode on **`Elizabeths-Mac-Mini`** / **`Elizabeths-Mac-Mini-2`**, `arm64-apple-darwin`, OpenMPI 5.0.11)
verifies MPI-routed cross-rank coupling (`feature = "mpi-routing"` in
`crates/peri_cfd/src/seam.rs`) using bounding-box-filtered neighborhood halo
routing in `MpiCouplingBuffers` (exchanging only PD points whose deposition
stencil overlaps each rank's CFD bounding box, reducing partial gas states only
to owning PD ranks, and evaluating nonlinear interphase closures once per owned
point) with zero public API changes:

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f2_mpi_coupling`](bench_f2_mpi_coupling/README.md) (1/2/4-rank invariance gate, `Elizabeths-Mac-Mini`) | 1/2/4-rank MPI decomposition invariance + force symmetry + analytical slab | Slab `Δp` err `0.803%` (`Trilinear`) / `1.962%` (`B2`), load balance `0.99938` / `0.99954`; drag force symmetry `6.50e-16 – 6.40e-15`; 1/2/4-rank invariance vs. serial (`Δp`, `F_drag`, `F_pgrad`, `max_x \|Δp(x)\|/Δp`, 50-step `P_gas`/`P_solid`) = `0.000e+00` across both `Trilinear` and `B2` | slab `Δp` & load `≤ 3.0%`; force symmetry `≤ 1e-13`; rank invariance vs. serial `≤ 1e-11` (unrelaxed) | **PASS** |
| [`bench_f2_mpi_coupling --scaling`](bench_f2_mpi_coupling/README.md) (1/2/4/8-rank scaling check, `Elizabeths-Mac-Mini-2`) | 1/2/4/8-rank strong-scaling & halo-filtering check (`64×32×32`, `65,536` PD pts, `B2` + `PointImplicit`, 50 steps) | Max routed pts/rank `65,536 → 33,792 → 17,952 → 9,537` (`100% → 51.6% → 27.4% → 14.6%`, `6.87×` reduction at 8 ranks; remote halo `1,345` pts = `2.05%` of `N_global`, `42.6×` less point traffic than all-gather); `61.46 → 32.91 → 21.82 → 22.53 ms/step` (`1.00× → 1.87× → 2.82× → 2.73×`); `vol_err = 0.000e+00`, `pair_err ≤ 3.45e-14` | Routed pts/rank `< N_global` for `P > 1`; `vol_err ≤ 1e-13`; `pair_err ≤ 1e-13` | **PASS** |

- **1/2/4/8-rank scaling check detail** (`Elizabeths-Mac-Mini-2`, `arm64-apple-darwin`, Apple M6: 2 Super + 4 Performance + 6 Efficiency cores, OpenMPI 5.0.11; `64×32×32` uniform mesh, `N_global = 65,536` spatially co-located PD points, `QuadraticBSpline` B2 kernel, `PointImplicit` drag, 50 full `deposit + drag + interpolate` steps after 5 warmup steps):

| Ranks | Decomposition | Max routed pts / rank | Remote halo pts / rank | Routed / `N_global` | Wall time / step [ms] | Speedup vs. 1 rank | `vol_err` | `pair_err` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `1×1×1` | 65,536 | 0 | `100.00%` | 61.461 | `1.00×` | `0.000e+00` | `3.45e-14` |
| 2 | `2×1×1` | 33,792 | 1,024 | `51.56%` | 32.913 | `1.87×` | `0.000e+00` | `2.32e-14` |
| 4 | `2×2×1` | 17,952 | 1,568 | `27.39%` | 21.822 | `2.82×` | `0.000e+00` | `1.54e-14` |
| 8 | `2×2×2` | 9,537 | 1,345 | `14.55%` | 22.527 | `2.73×` | `0.000e+00` | `5.05e-15` |

- **Companion 5-operation live MPI integration test**
  (`crates/peri_cfd/tests/f2_mpi_coupled_exchange.rs`, executed under
  `mpirun --oversubscribe -np {1,2,4,8}` with `1×1×1`, `2×1×1`, `2×2×1`, and
  `2×2×2` decompositions and non-aligned PD point partitions): verifies
  solid-fraction deposition, exact bounding-box routed point counts, adjoint
  gas-state interpolation, explicit and point-implicit Darcy–Forchheimer drag +
  `-V ∇p` interphase forces, LTNE heat exchange, point mass/energy sources, and
  empty-sender / empty-receiver rank handling against a serial oracle across
  both `Trilinear` and `QuadraticBSpline` kernels.

![Coupled porous-slab pressure profile and 1/2/4-rank invariance vs serial](bench_f2_mpi_coupling/plots/mpi_pressure_drop_invariance.png)

![50-step coupled trajectory and interphase drag force symmetry across 1/2/4 ranks](bench_f2_mpi_coupling/plots/mpi_force_symmetry_invariance.png)

**Honest read:** proves exact multi-rank decomposition invariance,
interphase force symmetry, and `O(N_global / P + N_halo)` routed-point scaling
on uniform Cartesian meshes under SPMD `grass_multi` coupling (including
2nd-order MUSCL slope reconstruction across rank boundaries with `ng >= 2`).
On `Elizabeths-Mac-Mini-2` (Apple M6 with 2 Super + 4 Performance + 6 Efficiency
cores), wall time scales near-linearly across the 2 Super cores (`1.87×`),
reaches `2.82×` at 4 ranks (spilling onto 2 Performance cores), and plateaus at
`2.73×` at 8 ranks because per-step scalar reductions synchronize at the speed
of the 2 ranks scheduled on Efficiency cores — even though per-rank routed work
drops `6.87×` and remote halo traffic is only `2.05%` of `N_global`. Metadata
count exchange remains `O(P)` scalar pairs per sync (negligible up to
`P ~ 10³`), and periodic CFD boundary wrapping across MPI ranks remains
deferred in `cfd_boundary`.

---

## Rung F2 Addendum — Quasi-Steady & Dual-Time Sub-Cycled Porous-Flow Advance (`10^4×` Timestep-Ratio Sweep)

[`bench_f2_quasi_steady_advance`](bench_f2_quasi_steady_advance/README.md) (run
in `--release` mode on x86_64 Linux, 2026-12-26)
verifies and validates the allocation-free SoA quasi-steady and Jameson (1991)
dual-time porous-flow advance driver (`crates/peri_cfd/src/quasi_steady.rs`,
with Melson–Sanetrik–Atkins point-implicit diagonal scaling) across a `10^4×`
macroscopic-to-acoustic timestep-ratio sweep (`Δt_solid / Δt_acoustic ∈ [1, 10^4]`):

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f2_quasi_steady_advance`](bench_f2_quasi_steady_advance/README.md) | Analytical (1-D compressible DF + steady LTNE BVP + DF relaxation ODE) + explicit RK3 reference + neg. control | DF `QuasiSteady` (`1× – 9,935×`): `Δp` err `0.549%`, vs RK3 `≤ 4.238e-7`, prof L2 `≤ 1.674e-8`, load `0.99986`, warm `25` vs cold `4,350 – 4,575` substeps; DF `DualTime BDF2` (`100× – 10,009×`): `Δp` err `0.552% – 0.561%`, vs RK3 `8.067e-6 – 2.296e-4`; DF grid conv `@10^4×`: `1.276% → 0.549% → 0.248%`; neg. ctrl (`max = 5`): `converged = false`, err `92.05%`; LTNE (`100× – 10^4×`, `N_x = 64`): `L2(T_g, T_s) ≤ (9.962e-4, 3.671e-4)`, vs RK3 `≤ (1.462e-4, 2.297e-4)`, flux `≤ 6.014e-4`, `30.7 / 218 / 543` substeps/macro step; Dual-time transient: BDF1 order `0.978`, BDF2 order `2.016`, finest err vs RK3 `9.538e-4` | DF analytic `≤ 2.0%`, vs RK3 `≤ 1e-3`, load `1 ± 0.02`, monotonic grid conv (`≤ 1%` finest); neg. ctrl unconverged (`≥ 10%`); LTNE analytic `≤ 1.5e-2`, vs RK3 `≤ 2e-3`, flux `≤ 2e-2`; BDF1 `≥ 0.90`, BDF2 `≥ 1.80`, finest `≤ 2e-3` | **PASS** |

- **Companion integration suite** (`crates/peri_cfd/tests/quasi_steady_advance_tests.rs`, 5 tests passing): verifies zero-allocation SoA buffer reuse (`prev_*`, `u_n_*`, `u_nm1_*` capacities and pointer stability across repeated macroscopic steps), exact physical clock synchronization (`SolverState.time += dt_solid`), zero spurious `deps_dt`, warm-start acceleration, stiff dual-time stability at `Δt_solid < Δt_acoustic`, steady fixed-point mass-source conservation (`|Σ V rhs_ρ| / ṁ_src < 1e-4`), and truncated-substep negative control.

![Darcy-Forchheimer 10^4x timestep-ratio sweep](bench_f2_quasi_steady_advance/plots/df_ratio_sweep.png)

![Steady LTNE throughflow slab at 10^4x](bench_f2_quasi_steady_advance/plots/ltne_quasi_steady.png)

![Dual-time BDF1 and BDF2 transient convergence](bench_f2_quasi_steady_advance/plots/dual_time_convergence.png)

**Honest read:** Closes the acoustic-vs-solid timescale gap for coupled porous
flows over fixed-solid macroscopic timesteps (`Δt_solid ≫ Δt_acoustic`),
cutting warm-started CFD work from `O(10⁴)` explicit acoustic steps to `25`
pseudo-steps per macroscopic step for Darcy–Forchheimer flow, and to `31–543` with
heat exchange, with `O(10⁻⁷–10⁻⁴)` fidelity against explicit RK3. Limitations:
quantitative gates are 1-D stationary-solid or uniform transient; cold-start low-Mach relaxation still uses explicit RK3 pseudo-time
marching (without low-Mach preconditioning or multigrid acceleration).

---

## Rung F3 Addendum — 1/2/4-Rank MPI LTNE Heat-Exchange Invariance (`PeriThermalPlugin` + `peri_cfd`)

[`bench_f3_mpi_ltne`](bench_f3_mpi_ltne/README.md) (run in `--release` mode on
**`Elizabeths-Mac-Mini-2`**, `arm64-apple-darwin`, OpenMPI 5.0.11) verifies
1/2/4-rank (`1×1×1`, `2×1×1`, `2×2×1`) MPI decomposition invariance for two-way
coupled LTNE heat exchange combining live SOIL MPI ghost exchange in
`PeriThermalPlugin` (including odd-reflected `FixedLayerMode::Mirror`) and
MPI-routed `peri_cfd` thermal coupling (`feature = "mpi-routing"`) across both
`Trilinear` (B1) and `QuadraticBSpline` (B2) kernels with intentionally
misaligned SOIL and CFD `x`-rank cuts:

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_f3_mpi_ltne`](bench_f3_mpi_ltne/README.md) (Gate 1: Steady 2-D LTNE slab, `PeriThermalPlugin` + `FixedLayerMode::Mirror`, `Elizabeths-Mac-Mini-2`) | 1/2/4-rank MPI invariance (`1×1×1`, `2×1×1`, `2×2×1`) + analytical steady LTNE slab + heat-pair conservation | `T_g / T_s` L2 `0.381% / 0.185%` (`B1`), `0.383% / 0.182%` (`B2`); flux balance `0.030%`; heat-pair sym `2.20e-16 – 3.38e-16`; `y`-spread `≤ 7.59e-13`; 1/2/4-rank invariance vs. serial `T_g ≤ 4.60e-14`, `T_s ≤ 2.64e-13`, `q_cond ≤ 1.45e-12`, `Q_int ≤ 5.08e-12` | `T_g, T_s, flux ≤ 2.0%`; heat pair `≤ 1e-13`; `y`-spread & rank invariance `≤ 1e-11` (unrelaxed) | **PASS** |
| [`bench_f3_mpi_ltne`](bench_f3_mpi_ltne/README.md) (Gate 2: Transient 2-D Schumann 1929, `NTU = 2`, `WakaoKaguei`, `Elizabeths-Mac-Mini-2`) | 1/2/4-rank MPI invariance (`1×1×1`, `2×1×1`, `2×2×1`) + analytical Bessel-series Schumann (1929) + heat-pair conservation | Snap `Θ_g / Θ_s` L2 `0.329% / 0.307%` (`B1`), `0.321% / 0.252%` (`B2`); breakthrough `Θ_g / Θ_s` L2 `1.445% / 1.011%` (`B1`), `1.427% / 0.634%` (`B2`); heat-pair sym `2.20e-16 – 4.42e-16`; `y`-spread `≤ 1.97e-13`; 1/2/4-rank invariance vs. serial `snap ≤ 5.43e-12`, `bt ≤ 1.25e-12` | snap & bt L2 `≤ 2.0%`; heat pair `≤ 1e-13`; `y`-spread & rank invariance `≤ 1e-11` (unrelaxed) | **PASS** |

![Steady 2-D LTNE slab profiles and 1/2/4-rank invariance vs serial](bench_f3_mpi_ltne/plots/mpi_ltne_slab_invariance.png)

![Transient Schumann (1929) breakthrough and 1/2/4-rank invariance vs serial](bench_f3_mpi_ltne/plots/mpi_schumann_invariance.png)

**Honest read:** proves exact 1/2/4-rank (`1×1×1`, `2×1×1`, `2×2×1`) MPI
decomposition invariance and machine-precision interphase heat-pair
conservation across both `Trilinear` and `QuadraticBSpline` kernels for live
`PeriThermalPlugin` + `peri_cfd` LTNE coupling (including odd-reflected
`FixedLayerMode::Mirror` collars and misaligned SOIL/CFD rank boundaries).
Also caught and fixed a sub-App double-`prepare()` bug in
`couple_peri_cfd_thermal` (`crates/peri_cfd/src/heat.rs`) that previously ran
`PeriLatticePlugin` twice; `couple_peri_cfd` and `couple_peri_cfd_momentum`
should receive the same `SubApps::prepare` cleanup in a follow-up. Stationary
uniform Cartesian meshes with `∂ε/∂t = 0` are tested here; periodic CFD
boundary wrapping across MPI ranks remains deferred in `cfd_boundary` (CFD uses
`SlipWall` in `y`/`z`, while SOIL thermal bonds and coupling stencils wrap
periodically in `y`), and deforming thermo-mechanical MPI invariance belongs to
Rung F4+.

---

## Multirate Coupling Schedule — Long-Duration Heating, 2-D/3-D Deforming Skeletons & 1/2/4-Rank MPI (`t_end = 50 s`)

[`bench_multirate_long_duration`](bench_multirate_long_duration/README.md) (run
in `--release` mode on x86_64 Linux) verifies the generic multirate coupling driver
(`crates/peri_cfd/src/multirate.rs`) across seven gates: 1-D short-window
explicit RK3 equivalence, exchange-interval halving convergence, `50 s`
long-duration heating, global mass/energy conservation, wall-clock speed-up,
2-D & 3-D deforming thermo-mechanical porous skeletons (`peri_state` +
`peri_thermal` with live `∂ε/∂t ≠ 0` and `-p ∂ε/∂t` compaction work), and
1/2/4-rank MPI (`--features mpi-routing`) adaptive multirate invariance.

**All seven gates pass** since the round-off stop and the wider solids of Gate 6. The committed data,
plots and audit logs are from 2026-12-26 (x86_64 Linux, unchanged tolerances and bands). Three
serial solves reach the cap of `8,000` substeps and are accepted at round-off: the first exchange at
`2 s`, the first of the `5 s` control, and the first of the 3-D case. So is the first exchange of
Gate 7, at its cap of `12,000`, on 1, 2 and 4 ranks: six over all runs. The audit logs list them
(`accepted_at_round_off=true`). All other solves meet their tolerances. The gates
other than Gate 6, against the run of 2026-12-07:

| Gate | 2026-12-07 | 2026-12-26 |
|---|---|---|
| 1, `Δt_exch = 5 ms`: `ΔT_s`, `T_g`, `Δp` errors | `8.971e-4`, `3.316e-4`, `7.211e-5` | `8.957e-4`, `3.317e-4`, `7.118e-5` |
| 2, halving: `ΔT_s` error at `2`, `1`, `0.5`, `0.25 s` | `9.505e-2`, `3.931e-2`, `1.606e-2`, `5.238e-3` | `9.505e-2`, `3.931e-2`, `1.606e-2`, `5.239e-3` |
| 2, adaptive `T_s` error; coarse control `ΔT_s` error | `2.912e-5`; `61.8%` | `2.924e-5`; `61.8%` |
| 3 and 4, `50 s`: mass, solid energy, coupled energy errors | `3.790e-6`, `3.696e-16`, `3.188e-6` | `3.021e-11`, `1.355e-15`, `2.034e-11` |
| 5, speed-up over projected RK3 | `367×` | `147×`, another machine with other jobs running; it varies with the load |
| 7, 2 and 4 ranks: `ΔT_s`, `ΔT_g` | at most `9.65e-8 K` | below `1e-10 K` |
| 7, `Δp`; substeps against one rank | at most `1.09e-11` | `4.2e-13`; `+1.2%`, `+1.3%` (band `2%`) |

**Gate 6, 2-D** (2026-12-26, x86_64 Linux, unchanged tolerances and bands). The round-off stop
does not change these values.

| 2-D quantity | 2026-12-07 | 3-D family, 3-D constants | 2-D family, 3-D constants | 2-D family, plane strain (current) | Band |
|---|---|---|---|---|---|
| Neighbours of an interior point (`24×6`) | `47` | `47` | `20` | `20` | |
| `max u_x` | `2.871 mm` | `2.874 mm` | `3.200 mm` | `5.939 mm` | `≥ 1 mm` |
| Largest `φ` | `0.14484` | `0.14483` | `0.14590` | `0.15126` | |
| `peak \|∂ε/∂t\|` | `0.799 s⁻¹` | `0.797 s⁻¹` | `1.241 s⁻¹` | `3.187 s⁻¹` | `≥ 1e-3 s⁻¹` |
| `peak \|W_comp\|` | `0.779 W` | `0.777 W` | `0.878 W` | `2.415 W` | `> 0` |
| Mean `T_s` at `1.2 s` | `398.53 K` | `398.47 K` | `398.52 K` | `399.13 K` | rise `≥ 2 K` |
| Mass, solid energy, coupled energy errors | `3.4e-6`, `5.5e-17`, `1.3e-6` | `3.5e-10`, `5.5e-17`, `1.1e-7` | `2.0e-10`, `1.3e-15`, `6.6e-8` | `2.8e-11`, `1.9e-15`, `2.2e-7` | `1e-4`, `1e-12`, `1e-3` |
| Zero-rate control, `\|∂ε/∂t\|` and `\|W_comp\|` | `0`, `0` | `0`, `0` | `0`, `0` | `0`, `0` | `0`, `0` |
| Halving, `u_x` error (`16×4`) | `4.60e-3`, `1.81e-3`, `1.03e-3` | `4.54e-3`, `1.78e-3`, `1.02e-3` | `4.55e-3`, `2.37e-3`, `1.43e-3` | `2.87e-3`, `1.41e-3`, `1.19e-4` (`16×6`) | decreasing |
| Halving, `ΔT_s` error | `3.89e-2`, `1.63e-2`, `5.35e-3` | `3.86e-2`, `1.61e-2`, `5.33e-3` | `3.84e-2`, `1.58e-2`, `5.11e-3` | `3.60e-2`, `1.52e-2`, `5.00e-3` (`16×6`) | decreasing |

The first three columns are too stiff: with 3-D constants a 2-D solid has `1.75` to `2`
times the stiffness of plane strain, depending on Poisson's ratio. With the current ones
`C11 + G` is `0.9994` of plane strain (`solid_family_dimension_tests`).

**Is `5.939 mm` right?** An independent check applied the fluid force on each point at the
end of the run to the solid alone:

| Model | Free-end displacement |
|---|---|
| Classical linear elasticity, laterally confined | `6.031 mm` |
| 3-D peridynamic block, `6×6` periodic cells | `5.968 mm` |
| 2-D peridynamic slab | `5.941 mm` |
| Coupled run | `5.939 mm` |

The remaining `1.5%` is lattice error at a horizon of `2.01 dx` plus finite strain (about
`9%`). This checks the solid under a given load, not the load itself.

**The 2-D halving study and the 3-D case stalled because their solids were too narrow.** Both are
`4` cells across each periodic direction, and at a horizon of `2.01 dx` they need `5`. See
[Periodic solids that are too narrow](#periodic-solids-that-are-too-narrow). Such a solid is now
refused, and both cases are `6` cells across. The errors of the study given in the first
three columns come from the same narrow solid. In the first two columns the `24×6` solid was too narrow
too: its 3-D neighbourhood reaches `4.243 dx`, and it kept `47` of `60` neighbours.

The 2-D cases use no surface correction. They used to ask for the directional one, which
has no 2-D form and only multiplied each bond by one; it is now refused in 2-D. The results
agree to round-off.

All bands of the gate hold. In plane strain the `16×4` case of `multirate_tests` moved from
`u_x = 3.076 mm` to `5.509 mm` and from `|∂ε/∂t| = 0.245` to `0.742 s⁻¹`; that solid was
too narrow as well, and at `6` cells it gives `6.260 mm` and `1.066 s⁻¹`. The deforming block of `bench_f0` is 3-D and is not affected.

| Benchmark | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| [`bench_multirate_long_duration`](bench_multirate_long_duration/README.md) | 7-gate suite: RK3 equivalence + halving + 50 s conservation + speed-up + 2-D/3-D deforming (`deps_dt != 0`) + 1/2/4-rank MPI invariance | Short (`0.05 s`, vs 10k RK3): `ΔT_s` L2 `8.957e-4`, `T_g` L2 `3.317e-4`, `Δp` err `7.118e-5` (`4.35×`/`7.90×`); halving (`10 s`): monotone, order `1.383`, adaptive `T_s` L2 `2.924e-5`, neg. ctrl `61.8%`; `50 s` adaptive (`117` exch, `14.7 s` wall vs `2,162 s` proj. RK3, **`147×`**, other jobs running): mass `3.021e-11`, solid E `1.355e-15`, coupled E `2.034e-11`; Gate 6 2-D (`24×6×1`, `1.2 s`): `u_x = 5.939 mm`, `peak |∂ε/∂t| = 3.187 s⁻¹`, `peak |W_comp| = 2.415 W`, `T_s = 399.13 K`, mass `2.82e-11`, solid E `1.59e-15`, coupled E `2.24e-7` (neg. ctrl `0.0`); Gate 6 3-D (`16×6×6`, `0.6 s`): `u_x = 5.766 mm`, `peak |∂ε/∂t| = 1.655 s⁻¹`, `T_s = 354.91 K`, mass `3.20e-10`, solid E below `1e-16`, coupled E `2.93e-7`; 2-D halving (`16×6`) monotone (`u_x`: `2.87e-3 → 1.41e-3 → 1.19e-4`, `ΔT_s`: `3.60e-2 → 1.52e-2 → 5.00e-3`); Gate 7 1/2/4-rank MPI (`24×8×1`, `5 s`, `49` exch, exact `Δt_exch`): `np=2` and `np=4` `ΔT_s`, `ΔT_g` below `1e-9 K`, `ddp = 4.19e-13`, `y`-spread `≤ 9.55e-12 K`, mass `≤ 2.82e-12`, solid E `≤ 9.62e-17`, coupled E `≤ 1.37e-12` | Short `≤ 2%/0.5%/1%`; order `≥ 0.85`; `t_end ≥ 40 s`; deforming `u_x ≥ 1 mm`, `|∂ε/∂t| ≥ 1e-3`, coupled E `≤ 1e-3`; MPI `|ΔT| ≤ 1e-6 K`, `ddp ≤ 1e-7`, `y`-spread `≤ 1e-5 K`, mass `≤ 1e-4`, solid E `≤ 1e-12` | **PASS** |

- **Companion integration suites:**
  - `crates/peri_cfd/tests/multirate_tests.rs` (9 tests passing): adaptive controller math, allocation-free SoA snapshots, algebraic conservation tracker, `relax_initial_gas_equilibrium` + `seed_cfd_state`, macro-step `PorosityRateTracker` locking, and 2-D & 3-D deforming thermo-mechanical (`peri_state` + `peri_thermal`, live `∂ε/∂t ≠ 0`) multirate runs.
  - `crates/peri_cfd/tests/multirate_mpi_tests.rs` (passes at `np = 1, 2, 4` under `--features mpi-routing`): 2-D adaptive multirate slab with misaligned SOIL/CFD x-cuts and all four exchange channels (including `PeriPointMassSource` MPI routing) matching the serial oracle across `1×1×1`, `2×1×1`, and `2×2×1`.

![Multirate exchange-interval halving convergence](bench_multirate_long_duration/plots/exchange_interval_convergence.png)

![Generic 50 s multirate porous-slab heating](bench_multirate_long_duration/plots/long_duration_heating_50s.png)

![Global conservation and wall-clock speed-up](bench_multirate_long_duration/plots/conservation_and_speedup.png)

![2-D and 3-D deforming thermo-mechanical porous skeletons](bench_multirate_long_duration/plots/deforming_thermo_mechanical_2d_3d.png)

![1/2/4-rank MPI adaptive multirate invariance](bench_multirate_long_duration/plots/mpi_multirate_invariance.png)

**Honest read:** proves short-window equivalence to fully time-accurate explicit
RK3, monotone exchange-interval halving convergence, global mass and coupled energy
conservation to `3e-11` over `50 s` (solid energy to `1.4e-15`), and a `147×` projected
`50 s` wall-clock speed-up, extends to
2-D and 3-D deforming thermo-mechanical porous skeletons (`peri_state` +
`peri_thermal`) with live `∂ε/∂t ≠ 0` and `-p ∂ε/∂t` compaction work, and
proves 1/2/4-rank MPI (`--features mpi-routing`) invariance to below `1e-9 K`.
Limitations: the `50 s` explicit RK3 baseline is projected from measured
`10,000`-step per-step cost on the same host, and `build_thermo_mechanical_peri_subapp`
is currently serial (multi-rank MPI `peri_state` + `peri_thermal` remains
future work once `peri_state` MPI bond-family plugins are wired into `PeriNs`).

## Routing Primitive — Sparse Owner-Side Min Reduction (`MpiCouplingBuffers::reverse_reduce_min_f64`)

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_reverse_reduce_min_tests.rs` (`--features mpi-routing`, `mpirun -np 1/2/4/8`) | Exact oracle: each routed copy carries the rank-local min of an analytic cell field over the part of its deposition stencil the CFD rank owns; the owner-side min must equal the serial whole-stencil min | `np = 1, 2, 4, 8`, three cases (trilinear periodic, quadratic B-spline walls, all points owned by rank 0), `384` points × stride `3`: every value equal **by `to_bits()`**; order-independent result hashes identical at every `np` (`638635939661990` / `646459029351467`); `-0.0` and `+0.0` minima both exercised (`100`/`284` and `288`/`96`); equal to the legacy `(flag, value) × n_ranks` sum encoding on non-signed-zero components; **`0`** heap allocations in 5 warm calls per rank | Bit-identical to the serial oracle; `0` allocations after warm-up | **PASS** |

- **Second consumer:** `dev_couple_sph_cfd`'s `assemble_subgrid_shields_sink_mpi_with_dt` positivity guard, previously a `2 * n_ranks` `(flag, value)` stride through `reverse_reduce_f64`. Its `mpi_shields_positivity_guard` and `mpi_shields_sink` gates print the same lines (forces, sinks, clamp counts at `%.15e` / `%.3e`) at `np = 1, 2, 4, 8` with the old encoding on pristine `main`, with the old encoding on this `peri_cfd`, and with the new call (`elizabeth-hpc`, `x86_64-linux`, OpenMPI, `--release`).

**Honest read:** the allocation count covers `peri_cfd`'s own code only. A delegating
`CommBackend` pauses counting while the backend runs, because the rsmpi request scope
inside `MpiCommBackend::sendrecv_batch_f64_into` allocates on every call (grass, not
changed here). Signed zeros are ordered `-0.0 < +0.0` and any NaN copy gives NaN, so
the result is decomposition-invariant for non-NaN data; NaN payloads are not
preserved. An owned point with no routed copy gets `+inf`, which can only happen
with more than one rank. The sum reduction now shares the same core and the same
recycled op list. It still runs `0.0 + x` in ascending rank order, and
`mpi_buffers_routing_tests` and the sph gates above give the same results as
before.

## Diagnostic Export — Per-Point Porous-Interface Face Heat Flux (`peri_cfd::interface_flux`)

`InterfaceFaceFluxPlugin` publishes `InterfaceFaceFlux`, a read-only SoA resource. For each interface face
(`(φ_lo >= φ_th) != (φ_hi >= φ_th)`, `φ_th = 0.5`), it re-evaluates the conductive, viscous-work and
first-order convective energy rate into the solid-side cell with the operators' own face formulas
(`volume_averaged_viscous_face_flux` / `face_viscous_factor`, impermeable `F_ρE = 0` sealing). It then
attributes that rate to PD points with the seam's deposition share `V_p w_{p,c} / Σ_q V_q w_{q,c}`.
Evaluated once per step (`PreFlux`, `RkStage::First`); MPI partials are folded to the owning rank with
`MpiCouplingBuffers::reverse_reduce_f64`.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/interface_face_flux_tests.rs` — Gate 1 (impermeable fraction-defined Couette of `bench_f6_fraction_interface_heatflux`, `remedy_subcell`, `Ny = 16`, 1000 RK3 steps, `Elizabeths-Mac-Mini-2`) | Conservation identity + independent operator check (`Σ_{φ_c≥0.5} V_c RHS_E` from `assemble_volume_averaged_viscous_pr`, less the YLo wall-face term) | `Σ_p Q_cond` vs `Σ_f Q_cond`: `0.0` (`NearestCell`), `0.0` (`Trilinear`), `1.95e-16` (`QuadraticBSpline`); work `≤ 1.2e-23`; convective exactly `0` on both sides (sealed); unattributed `0`; face `(cond + work)` vs operator: `0.0` rel for all three kernels (`Q_cond ≈ 1166 W` over 3 faces) | `≤ 1e-13` (identity), `≤ 1e-12` (operator) | **PASS** |
| same file — permeable interface (`φ = 0.6`, unsealed, blowing `v = -5 m/s`) | Conservation identity on all three columns | face `[893.53, 7340.56, 4.12] W` vs point sum, rel `≤ 1.3e-16` | `≤ 1e-13` | **PASS** |
| same file — allocation-free | Column buffer address + length stable over 50 warm steps; 1 evaluation per RK3 step | unchanged; `evaluations = steps` | exact | **PASS** |
| `crates/peri_cfd/tests/mpi_interface_face_flux.rs` — Gate 2 (`--features mpi-routing`, `mpirun -np 1/2/4`, `16×12` mesh, curved disk interface crossing the X and Y cuts, round-robin point ownership, 3 kernels × {`SUBCELL` + sealed, `FaceEps` unsealed}, `Elizabeths-Mac-Mini-2`) | Decomposition invariance vs. a serial oracle on an identical imposed state | `np = 1`: bit-identical (`0` differing values of 651). `np = 2`: max per-point diff `≤ 6.62e-16` of `max_p |Q|`, totals `≤ 1.83e-15`. `np = 4`: `≤ 4.97e-16`, totals `≤ 1.50e-15`. `NearestCell` is bit-identical at every `np`. Face counts equal (`32`) | `≤ 1e-13`; `np = 1` bit-identical | **PASS** |

**Honest read.**
- Gate 2 is decomposition invariance to round-off, not bit-identity. With `Trilinear`/`QuadraticBSpline`,
  up to 538 of 651 values differ in the last bits at 2 and 4 ranks. That comes from per-rank `D_c`
  summation order and the rank-ordered reverse fold. `NearestCell` (one cell per point) is bit-identical.
- Gate 2 evaluates the export on an imposed state. It does not run a coupled multi-step MPI simulation,
  so it isolates the export from the existing round-off drift of the solver state across decompositions.
- Gate 1's identity is close to true by construction (`Σ_p s_{p,c} = 1`). The independent part of
  Gate 1 is the operator check: the faces the export finds and their values reproduce the energy the
  viscous operator moves into the solid region.
- The convective column is the first-order face flux of `volume_averaged_flux_system`. With
  `VolumeAveragedMusclPlugin` it is not the MUSCL-reconstructed flux the solver actually applies. On
  sealed impermeable faces it is exactly `0` in both schemes.
- The value is the first-RK-stage (`t^n`) flux, not the RK3-weighted step average.
- The allocation check covers the exported columns in serial. The MPI path re-syncs routed points on
  every evaluation (`sync_points`, allocation-free once sized per its docs), and the rsmpi backend
  allocates internally.
- Physical-boundary faces are excluded using `PorosityConfig::wrap.periodic` as the periodicity flag. A
  mesh whose halo periodicity disagrees with the deposition wrap would misclassify domain-edge faces.

## Regression Record — Weiss–Smith + LTNE `dt_diff` Step-1 Compaction Pseudo-Time Plateau (`p_out = 3000 Pa`)

`weiss_smith_flux_and_ltne_dt_diff_tests::intermediate_low_pressure_ltne_compaction_step1_no_overshoot`
and the 1/2/4-rank `f3_mpi_weiss_smith_flux_and_ltne_dt_diff` were reported red on `main` (Linux and
macOS, field `5c26fda` / `f289139`): no convergence at `p_out = 3000 Pa` after the 12000-substep cap.
This entry records why, what fixed it, and the evidence that the convergence criterion is right. No code,
tolerance or substep budget was changed for it.

**Cause.** `4b5df1f` made LTNE energy deposition cell-local (`S_{E,c} = -h_{v,c} (T_{g,c} - T_s)`).
After that change, temperature-error modes produce cell-sharp energy residuals. The point-implicit LTNE
inverse still applied the Darcy pressure-smoother gain `β_dps² = η β_eff² / (1 + σ_diff)` (`~10–12` in the
slab). That gain only holds for residuals that are smooth over the smoother's tridiagonal stencil, so the
inverse over-corrected the cell-local energy/density mode on every RK stage. The result was an undamped
pseudo-time limit cycle. `7a4396c` (merged as `9436e3f`) caps that coupling at `β_eff² = 1`, the exact
cell-local LTNE Jacobian.

| Check (`cargo test`, `mini-2` unless noted) | Measured result | Status |
|---|---|---|
| `main` @ `874377f`, `cargo test --workspace` (debug) | `242` passed, `0` failed (`mini-2`); `242` passed, `0` failed (Linux x86_64, `elizabeth-hpc` qsub) | **PASS** |
| `main`, serial `weiss_smith_flux_and_ltne_dt_diff_tests` | 4/4 ok (debug and release) | PASS |
| `main`, `f3_mpi_weiss_smith_flux_and_ltne_dt_diff` `mpirun -np 1/2/4` (debug, as in CI) | ok at every `np` on two machines | **PASS**; failed between `035b40d` and the pseudo-time cutoff of 2026-12-26 |
| `main` + `git revert 7a4396c` only, serial | `p_out = 3000`: not converged at 12000, `final_residual_l2 = 1.959e-4`, `residual_ratio = 2.265e-3` (the reported failure, reproduced exactly) | FAIL (expected) |
| `main` + `git revert 7a4396c` only, MPI `np = 1` | not converged at 12000, `residual_ratio = 1.745e-3` (reported range `1.7e-3–2.3e-3`) | FAIL (expected) |

**Plateau diagnosis (scratch probes, not committed; release build, `mini-2`).** The `p_out = 3000 Pa`
case was run with Anderson acceleration on (`anderson_depth = 8`) and off (`0`):

| Build | AA | `p_out = 1000` | `p_out = 3000` | `p_out = 10000` |
|---|---|---|---|---|
| pre-fix (revert `7a4396c`) | off | stalls: res `3.59e-4`, `‖ΔU‖/step 8.6e-5` | stalls: res `1.35e-4`, `‖ΔU‖/step 5.3e-5` | converges, 740 substeps |
| pre-fix | on | converges, 8580 | stalls: res `1.96e-4`, `‖ΔU‖/step 1.5e-4` | stalls: res `3.08e-5`, ratio `1.19e-3` |
| `main` | off | converges, 1160 (ratio `8.5e-6`) | converges, 1240 (ratio `5.8e-5`) | converges, 840 (ratio `2.4e-4`) |
| `main` | on | converges, 2000 (ratio `4.4e-5`) | converges, 2500 (ratio `8.2e-5`) | converges, 1500 (ratio `5.2e-4`) |

- **Anderson acceleration is not the cause.** Before the fix the plateau appears with AA off as well,
  at a per-step state change of `~5e-5`. That matches the followup's "stalls at ~4e-5 without Anderson"
  in magnitude. After the fix, AA off converges in all three cases, at about half the substeps of AA on.
- **Location.** Before the fix, the states at substeps 11980 and 12000 differ most in the pure-gas cells
  beside the slab:
  - Upstream (`x = 1.25–6.25 mm`, `ε = 1`), the gas runs backwards at `u = -0.3` to `-1.45 m/s`: heated
    gas pushing against the inflow, which is the upstream near-zero-velocity stagnation region.
  - Velocity changes by `|Δu|` up to `1.1 m/s` (`x = 6.25 mm`) and `2.6–3.0 m/s` (`x = 33.75 mm`) over
    those 20 substeps, and changes sign in the downstream edge cells.
  - Slab pressure moves by `2–19 Pa`.

  This is a limit cycle in the cells that the cell-sharp LTNE over-correction drives, not slow
  convergence.
- **The criterion is right.** On `main` the `p_out = 3000` case passes `rel_residual_tol = 2.5e-4` at
  2500 of 12000 substeps (4.8× budget headroom), with ratio `8.2e-5`. Raising the substep cap would not
  have helped before the fix, because the residual was cycling at `~1e-4` rather than decaying. So the
  budget and tolerance stay as they are.

**CI.** The 1/2/4-rank `f3_mpi_weiss_smith_flux_and_ltne_dt_diff` step was already added to
`.github/workflows/ci.yml` by `c5064b2`. It is unchanged here.

**Honest read.**
- `main` + revert `7a4396c` is a counterfactual build used to reproduce the report. Fields `5c26fda` and
  `f289139` were not bisected separately; `Cargo.lock` resolves `field_core` to `f289139`.
- The location numbers come from one decomposition (serial) and one 20-substep window.
- With the fix, Anderson acceleration slows this case down (2500 vs 1240 substeps). The test keeps
  `anderson_depth = 8`, so AA stays exercised.

## Routing Primitive — Allocation-Free Peer Exchange Batches (`mpi_util::SendRecvOpsStore`)

Every sparse peer exchange in `peri_cfd` used to build a fresh `Vec<SendRecvOp>`
on each call: the seam forward exchange (`forward_exchange_slices`, also used by
`sync_points`), the `sync_points` routing-metadata and rank-box exchanges, and the
MPI halo exchanges in `PorousEulerSoaBuffers` (`∇ε` reference gradients, stride 3)
and `ViscousPorousSoaBuffers` (velocity gradients, stride 10; interface geometry,
stride 4). They now take a recycled, lifetime-erased op list from
`SendRecvOpsStore` (the mechanism the reverse reductions already used, promoted
to `mpi_util` and shared). Message contents, order and peers are unchanged.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_seam_sendrecv_ops_reuse.rs` (`--features mpi-routing`, `mpirun -np 1/2/4`) | Counting global allocator (backend excluded by a delegating `CommBackend`); exact analytic payload oracles | Seam step loop (`sync_points` + `forward_exchange_closure` + `reverse_reduce_f64` ×2 + `reverse_reduce_min_f64`), 5 warm steps × 2 point layouts: **`0`** allocations per rank; every routed value equals the owner's analytic payload by `to_bits()`, reverse sum = value × copy count, min = value. Halo batch built exactly as the porous solvers now build it, strides 3/10/4 on a real decomposed `UniformMesh` plan: **`0`** allocations in 5 warm calls; every ghost across a rank cut equals the analytic value at its centroid (`≤ 1e-14` rel). Control: the previous fresh-`Vec` pattern counts `5` allocations in 5 calls on ranks with links, so the counter is live | `0` allocations after warm-up; exact payloads | **PASS** |
| F1/F2/F3 gates + MPI tests, branch (`7e3994c`) vs `main` (`73312a5`) on the **same Mac**, both Macs (`Elizabeths-Mac-Mini` and `Elizabeths-Mac-Mini-2`, `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release`) | Same-host A/B: every `examples/bench_f{1,2,3}_*/sweep.py` (including the `mpirun -np 1/2/4` sweeps `bench_f2_mpi_coupling` and `bench_f3_mpi_ltne`) and every `--features mpi-routing` MPI integration test binary under `mpirun -np 1/2/4`; every regenerated `results.csv` compared byte for byte | On each Mac, all `14` gate sweeps **PASS** on both trees with identical verdicts (`bench_f1_b2_compaction_gate`, `bench_f1_freestream_preservation`, `bench_f1_porous_euler_mms`, `bench_f1_volume_conservation`, `bench_f2_darcy_forchheimer_sweep`, `bench_f2_momentum_conservation`, `bench_f2_mpi_coupling`, `bench_f2_quasi_steady_advance`, `bench_f2_static_pressure_load`, `bench_f2_stiff_drag`, `bench_f3_mpi_ltne`, `bench_f3_schumann`, `bench_f3_thermal_equilibration`, `bench_f3_throughflow_slab`). Of the `14` regenerated `results.csv` files, `12` are byte-identical; in the other `2` (`bench_f3_mpi_ltne`, `bench_f3_schumann`) the only differing column is `wall_s`. MPI test binaries: `main` `26`/`26` and branch `27`/`27` (the `26` plus `mpi_seam_sendrecv_ops_reuse`) pass at `np = 1, 2, 4` on both Macs (`78`/`78` and `81`/`81` runs, each `rc = 0` with `test result: ok` and no `FAILED`). Logs: `examples/parity_seam_sendrecv_ops_reuse/` | Identical gate verdicts and byte-identical physics output vs `main` on the same host | **PASS** |
| Earlier check, before the rebases: branch vs `main` (`03f391f`) on `elizabeth-hpc` (`x86_64-linux`, OpenMPI, `--release`) | Bit-for-bit stdout comparison of the F2/F3 MPI gate binaries | `bench_f2_mpi_coupling` and `bench_f3_mpi_ltne`, serial build and `mpirun -np 1/2/4`: all `182` / `314` output lines identical (excluding only the wall-clock column and the order in which non-root ranks print their `Run:` banner) | Byte-identical physics output | **PASS** |

**Honest read:** the zero count covers `peri_cfd`'s own code. The porous-solver halo
paths are private methods reached only through scheduler systems, so the test
reproduces their op-building code verbatim on a real halo plan rather than calling
them; their correctness under MPI is covered by the existing
`mpi_euler_porous_impermeable` / `mpi_viscous_porous` parity tests. The seam loop
uses a steady routing topology: if PD points move so that a rank's routed-point
count grows past its previous maximum, the flat buffers grow once (amortised), as
before. `quasi_steady.rs` still builds two per-call `Vec<SendRecvOp>` batches; it
was outside this change's scope (its other batches are fixed-size stack arrays).
**Substrate finding (grass, not changed):**
`MpiCommBackend::sendrecv_batch_f64_into` itself allocates on every call (the
rsmpi `multiple_scope` request collection plus a `completed` `Vec`), measured by
the test at `5` heap allocations per halo batch per rank with links (both Macs,
`--release`; `60` and `120` backend allocations per seam step summed over ranks at
`np = 2` and `4`), so an MPI step is not yet allocation-free end to end. Fixing it
needs a caller-owned request buffer API in `grass_mpi`.

**How the Mac evidence was made, and where it is weak:** `examples/parity_seam_sendrecv_ops_reuse/run.sh`
ran `main` (an exported copy of `73312a5` in `_baseline_main/`) and the branch
concurrently inside one `mac-run` job per Mac, so they shared host and load; only
`wall_s` differs. The comparison is same-host, not cross-host: the Macs are not
expected to match `elizabeth-hpc` bit for bit. Python came from `uv` (numpy,
matplotlib); the Macs' system `python3` has neither. The regenerated
`results.csv` files are not committed, only `PARITY_REPORT.txt`.

## Routing Primitive — Allocation-Free Quasi-Steady Halo Batches (`mpi_util::halo_sendrecv_batch`)

Completes the `SendRecvOpsStore` change above for `quasi_steady.rs`. Its two
`MPI` cell-halo exchanges, the Peclet-cutoff pressure halo in
`precond_cfl_system` (stride 1) and the Darcy pressure-smoother conductance halo
in `darcy_pressure_smoother_pre_update_system` (stride 3), built a fresh
`Vec<SendRecvOp>` on every pseudo-time stage. Both now call one shared helper,
`mpi_util::halo_sendrecv_batch`, which builds the op list on a
`SendRecvOpsStore` held in `QuasiSteadySoaBuffers::halo_ops`. Message contents,
order, peers and buffers are unchanged. The remaining batches in
`quasi_steady.rs` are fixed-size stack arrays and did not allocate.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_seam_sendrecv_ops_reuse.rs`, quasi-steady part (`--features mpi-routing`, `mpirun -np 1/2/4`) | Counting global allocator (backend excluded by a delegating `CommBackend`); analytic ghost-value oracle; live-run wiring check | The production `halo_sendrecv_batch` at strides 1 and 3 on a real decomposed `UniformMesh` plan: **`0`** allocations in 5 warm calls per stride at `np = 1, 2, 4`; every ghost across a rank cut equals the analytic value at its centroid (`≤ 1e-14` rel). A live `advance_subapp_quasi_steady` run (Peclet cutoff + partitioned smoother on, 24-cell channel) leaves `QuasiSteadySoaBuffers::halo_ops` with capacity `≥` its link count on every rank with links (asserted per rank; rank 0 prints `4`) (`2`/`2` ranks at `np = 2`, `4`/`4` at `np = 4`) and the capacity is unchanged by a second advance. The existing fresh-`Vec` control in the same binary counts `5` allocations in 5 calls on ranks with links, so the counter is live | `0` allocations after warm-up; store used and not regrowing | **PASS** |
| Branch (`348db4e`) vs `main` (`9695587`) on the **same Mac** (`Elizabeths-Mac-Mini-2`, `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release`) | Same-host A/B, byte comparison | `bench_f2_quasi_steady_advance` stdout byte-identical to `main` in both the default build and the `--features mpi-routing` build (89 lines each); gate verdict `PASS` from `sweep.py --from-csv` on the branch output. Parity probe `qs_mpi_digest` (Peclet cutoff + smoother, with and without Anderson acceleration, 2 macro steps, `mpirun -np 1/2/4`): `28`/`28` per-rank conserved-state digests bitwise identical. `f2_mpi_quasi_steady_advance`, `f2_mpi_darcy_diff_precond_and_cell_drag`, `f3_mpi_weiss_smith_flux_and_ltne_dt_diff`, `mpi_seam_sendrecv_ops_reuse` and the probe: `rc = 0` at `np = 1, 2, 4` on both trees. Logs: `examples/parity_quasi_steady_sendrecv_ops_reuse/` | Byte-identical bench output and bitwise-identical MPI state vs `main` on the same host | **PASS** |

**Honest read:** the two quasi-steady systems are scheduler systems, so the zero
count is measured on the helper they both call, `halo_sendrecv_batch`, not on a
whole system invocation; the wiring check shows the live systems really use the
recycled store. The checked-in bench builds without `mpi-routing`, and with it a
single process has no halo links, so the byte-identical bench output cannot see
this change by construction. The MPI digest probe is the comparison that does
exercise both exchanges. It does not run to convergence (400 pseudo-steps cap);
it checks bitwise identity, not accuracy. Parity was run on one Mac only, same
host, not across hosts. The `grass` substrate finding recorded in the section
above still holds: `MpiCommBackend::sendrecv_batch_f64_into` allocates `5` times
per batch per rank with links, so a quasi-steady MPI stage is still not
allocation-free end to end. That code is in `grass` and is not changed here.

## Convergence Criterion — Opt-In Physical Steadiness for the Quasi-Steady Driver (`QuasiSteadyPhysicalConvergence`)

**Counts below are not current.** They were taken on 2026-12-09, before the residual
was rescaled (see the status section), and the ladder audit was not repeated.

**What changed.** By default `QuasiSteady` mode stops when the normalised L2
residual and the per-step state change meet their tolerances. A slow
reservoir-filling mode can meet that test far from steady state, and on a cold
first macro step it can stop before any pressure difference has formed. A new
CFD-App resource, `QuasiSteadyPhysicalConvergence`, makes the driver also
require three things at the same check:

1. The solver's own MUSCL + Riemann face mass fluxes at the up- and downstream
   control-volume faces agree to `≤ 1e-3` and changed by `≤ 1e-4` since the
   last check.
2. The pressure spread `Δp = p_max − p_min` has stopped changing (`≤ 1e-4`
   relative).
3. On the first macro step only, `Δp / p_max ≥ 1e-6`.

The criterion is opt-in. Its pressure extrema and fluxes are all-reduced
across ranks. It does not apply in `DualTime` mode, where a physical step is a
transient. Every report now also records:

- `residual_criterion_met_at`: where the residual test alone would have
  stopped;
- `physical_refusals`;
- `headroom_exceeded`: a soft check, which also prints a warning on rank 0,
  set when a step needs more than half of `max_substeps`.

| Check | Evidence | Result | Band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/qs_physical_convergence_tests.rs`: cold start from rest, 1-D DF channel (`N_x = 40`, inlet plenum + slab), loose residual tolerances (`rel 0.2`) | Regression (`mini-2`, `--release`) | Residual test alone stops at `275` substeps. At that point the face-flux mismatch is `14.0%` and the slab `Δp = 3573 Pa` against the compressible DF integral's `3214 Pa` (`+11%`), so this is **false convergence**. With the criterion: `403` refusals, stop at `10,350`, mismatch `8.1e-4`, `Δp = 2634` against `2601 Pa` (`1.3%`). The warm step 2 converges faster | mismatch `≤ 1e-3`; DF `≤ 2%` | **PASS** |
| Same file: gas at rest, no inflow | Regression | `Δp`-change check alone converges at `50` substeps (`Δp/p = 1.1e-15`). Adding the first-step guard refuses all `400` substeps (`17` refusals), and step 2 then converges | refuse on step 1; accept on step 2 | **PASS** |
| Same file: disabled criterion and headroom | Regression | `disabled()` gives the same `substeps` and the same `final_residual_l2` / `final_state_change_l2` bits as no resource. A cap `1.25×` the converged count sets `headroom_exceeded` | bit-identical | **PASS** |
| `f2_mpi_quasi_steady_advance` with `QS_PHYSICAL=1`, `mpirun -np 1/2/4` | Decomposition invariance | Every rank exits on the same substep as the serial oracle with the criterion active. `quasi_steady_ws` `1300` (`0` refusals). `quasi_steady_ws_aa`: residual test at `900`, `4` refusals, exit `1000` at every `np`. Final mismatch `4.8e-6` (serial) and `4.5e-6`/`4.6e-6` (`np = 2/4`). The existing state-vs-oracle checks pass. `QS_PHYSICAL=0` runs are unchanged | identical exit step; existing state band | PASS then; not re-run. Without the variable: see the status section |
| Full `cargo test --release -p peri_cfd -- --test-threads=1` (`mini-1`) | Regression | `245` passed, `0` failed | all pass | **PASS** |

**Ladder audit: which rows had passed only through false convergence.** Every
quasi-steady ladder on `main` was re-run on the Macs with and without the
criterion. Bands are unchanged. The audit logs are committed under
`examples/bench_f2_quasi_steady_advance/audit/` and
`examples/bench_multirate_long_duration/audit/`.

| Ladder | Rows | Finding | Gates |
|---|---|---|---|
| `bench_f2_quasi_steady_advance` Gate 1a/1c (`QuasiSteady`) | 5 ratios + 3 grids | The residual test stopped one check (`25` substeps) early on each cold and warm step: cold `2,800 → 2,825`, vs RK3 `1.36e-4 → 8.82e-5` | PASS both; **no** false-convergence pass |
| `bench_f2_quasi_steady_advance` Gate 2 LTNE (`QuasiSteady`) | `100×/1000×/10^4×` | On every warm macro step the residual test stopped while the flux mismatch was `> 1e-3` (`≈ 3` refusals per step; mean substeps `10.2 → ≈ 46`). The solid-steady march absorbs this: `L2(T_g) 9.951e-4 → 9.960e-4` | PASS both; **no** false-convergence pass. The "10.2 substeps/step" figure is residual-only |
| `bench_f2_quasi_steady_advance` Gates 1b, 1d, 3 | `DualTime` / negative control | Criterion not applicable / still unconverged | PASS both |
| `bench_multirate_long_duration` initial `QuasiSteady` gas relax (Gate 6 serial, Gate 7 `np = 1/2/4`) | 7 + 7 relaxes | `0` refusals; the residual stop is the physical stop (mismatch `≤ 1.6e-6`; logs re-run on 2026-12-26) | all 7 gates PASS |
| `weiss_smith_flux_and_ltne_dt_diff_tests` step-1 `p_out = 1/3/10 kPa` | 3 | `DualTime BDF2`, so the criterion does not apply. `2000/2500/1500` of `12000` substeps, no headroom flag | PASS |

**Where this is weak.** None of the ladders on `main` contains the
low-pressure plenum-filling case that motivated this change. That ladder
(`weiss_smith_sstar_and_lts_ratio_tests::ladder_history_explore`) lives on an
unmerged branch, so the defect is evidenced here only by the new regression
test. The first-step `Δp` guard is a heuristic: a through-flow problem whose
true `Δp/p` is below `1e-6` would need a smaller threshold. The criterion
covers axis-aligned through-flow only (one `OpenChannelCvSpec`). Multi-inlet
geometries would need several control volumes.

## MPI Drag Parity — Interface Sharpening and Moved-Point Re-Sync (`darcy_forchheimer_source_mpi_system`)

Two cases where the MPI-routed Darcy–Forchheimer drag did not match the serial
drag:

1. **Interface sharpening.** `darcy_forchheimer_source_mpi_system` ignored
   `InterfaceSharpeningConfig::phi_threshold`. The serial
   `darcy_forchheimer_source_system` honours it: a point whose stencil touches a
   solid-dominated cell (`1 - ε_c >= φ_th`) keeps only those cells, with
   weights `w / W_s,p`. Sharpening now also works under MPI
   (`assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt`). `W_s,p` is
   reduced across ranks by one sparse reverse reduction plus one forward
   exchange, both stride 1. `PointImplicit` is promoted to the cell-exact path,
   as in serial. With `φ_th = 0` the code path is unchanged and sends no extra
   messages. The drag system already has grass's limit of 10 system
   parameters, so a PreFlux `record_drag_sharpening_mpi_system` copies
   `φ_th` into `MpiCouplingBuffers`. Every builder that registers the MPI drag
   system registers it too.
2. **Moved points.** `sync_unsynced_points_mpi_system` routed `PeriPointSet`
   only once. With moving points and no deposit system, the MPI drag therefore
   used the first step's positions and velocities. It now re-syncs whenever
   `PeriPointSet` differs, on any rank, from the owned points of the last sync.
   The comparison is exact, and the ranks agree via one scalar all-reduce,
   because `sync_points` is collective. It also takes the global grid from
   `UniformMeshConfig`. Before, it called `from_serial_mesh` on the decomposed
   mesh, which returns only that rank's box, so this path was also wrong on
   more than one rank.

New loops reuse flat `Vec<f64>` columns (`partial_soa`, `owned_closure_flat`,
`drag_sharpen_inv_ws`) with no per-point maps or atomics. They are
allocation-free after warm-up by construction. A counting allocator did not
measure this; see the honest read below.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_drag_sharpening_and_resync_parity.rs`, function level (`--features mpi-routing`, `mpirun -np 1/2/4`) | Serial oracle `assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch` with `φ_th = 0.5`. Oblique solid (`φ ≈ 0.7`) / porous-gas (`φ ≈ 0.08`) interface that crosses both the X and the Y rank cuts. `117` points with heterogeneous per-point laws (Kozeny–Carman, constant, Ergun) | For every `DragIntegration` (`Explicit`, `PointImplicit`, `CellExactPointImplicit`) and kernel (`NearestCell`, `Trilinear`, `QuadraticBSpline`), at `np = 1, 2, 4`: total drag, per-point drag and `-V∇p`, and cell-by-cell `rhs` match serial within the band; momentum pair `< 1e-13`. **Negative control:** the unsharpened MPI drag (behaviour before the fix) differs from the sharpened serial oracle by `> 1e-3` relative at some point, for every non-`NearestCell` case. A second call reuses `out_forces` capacity and gives identical totals | `< 1e-12` relative vs serial; pair `< 1e-13`; control `> 1e-3` | **PASS** |
| Same file, system level | Serial oracle: the serial `darcy_forchheimer_source_system`, registered by hand, which reads `PeriPointSet` on every stage. MPI: `CommPlugin` + `DarcyForchheimerPlugin`, prescribed porosity, **no deposit system**. A driver moves all `117` points every step (`±1.6 Δx`, `±0.9 Δy`, crossing rank cuts) and changes their velocities. `8` RK3 steps | Cases: explicit unsharpened, explicit sharpened, cell-exact sharpened. At `np = 1, 2, 4`: `dt`, conserved state cell by cell, total and per-point drag all match serial. The routed buffers hold the current step's points on every rank after every step. **Control:** the same serial run with points frozen at step 0 differs from the moving run by `> 1e-8`, so stale points would be caught | state `<= 1e-11`, `dt <= 1e-12`, total drag `<= 1e-11`, per-point `<= 1e-10` relative | **PASS** |
| Red check (`examples/parity_mpi_drag_sharpening_and_resync/redcheck.sh`, `elizabeth-hpc`, `x86_64-linux`, OpenMPI, `--release`) | Each fix reverted in turn in a scratch copy | Fix: `rc = 0` at `np = 1, 2, 4`. MPI system forced to `φ_th = 0`: fails at `np = 1, 2, 4` (`moving_explicit_sharpened: dt_rel = 6.949e-7`). Re-sync reverted to sync-once, with the test's freshness assertion disabled: fails at `np = 1, 2, 4` (`moving_explicit_unsharpened: dt_rel = 2.2e-6`) | Each revert must fail | **PASS** |
| F1/F2/F3 gates + MPI tests: branch (`493962d`) vs `main` (`da187fe`) on the **same Mac**. Group A (all F1/F2 sweeps + every `mpi` test binary at `np = 1/2/4`) on `Elizabeths-Mac-Mini`. Group B (all F3 sweeps) on `Elizabeths-Mac-Mini-2`. Both `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release` | Same-host A/B, both trees run concurrently in one `mac-run` job per Mac. Every regenerated `results.csv` compared byte for byte | All `14` gate sweeps **PASS** on both trees, with identical verdict lines. `12`/`14` `results.csv` files are byte-identical. In the other `2` (`bench_f3_mpi_ltne`, `bench_f3_schumann`), the only differing cells are the `wall_s` columns (16 and 7 cells), and the files are identical once those are dropped. MPI test binaries: `main` `27`/`27`, branch `28`/`28` (the `27` plus the new test), all `rc = 0` at `np = 1, 2, 4` (`81`/`81` and `84`/`84` runs, no `FAILED` or `panicked`). Logs: `examples/parity_mpi_drag_sharpening_and_resync/` | Identical gate verdicts and byte-identical physics output vs `main` on the same host | **PASS** |

**Honest read:** no F1/F2/F3 bench registers `InterfaceSharpeningConfig`
(checked by grep), so the drag sharpening threshold stays `0` in all of them.
The coupled benches with drag also register a deposit system (by grep, not
audited case by case). Their byte-identical output shows that the change does
not perturb them. It does not show that the benches exercise either fix; the
new test is the evidence for the fixes themselves.
On more than one rank, the re-sync check adds one scalar all-reduce per PreFlux
stage to apps that register `DarcyForchheimerPlugin` under `mpi-routing`. Only
`wall_s` can show that cost.

MPI and serial sharpened weights are equal to round-off, not bitwise. `W_s,p`
is summed per rank and then across ranks in rank order, not in serial stencil
order. With sharpening on, every RK stage also pays two extra stride-1 sparse
exchanges.

Allocation-freedom of the new loops is by construction: amortised `resize` and
`clear`/`extend` on persistent columns. It was not measured with the counting
allocator from `mpi_seam_sendrecv_ops_reuse`. A re-sync (`sync_points`) grows
buffers only when a rank's routed-point count exceeds its previous maximum, as
before.

The Mac A/B ran on the pre-rebase commit `493962d`. The branch was then
rebased onto `main` `34315c8`, which brings in two upstream changes, each with
its own verification record: `6265fef` recycles the quasi-steady halo op lists,
and an opt-in physical convergence criterion for the quasi-steady driver.
After the rebase, `493962d` corresponds to `c1734f8`. The rebased tree was
re-checked on `elizabeth-hpc` only: `cargo check` with and without
`mpi-routing`, plus the new test, `f2_mpi_quasi_steady_advance` and
`f2_mpi_coupled_exchange` at `np = 1/2/4`, all passing. The Mac A/B was not
repeated after the rebase.

The MPI LTNE heat exchange (`compute_heat_exchange_mpi_system`) still ignores
`InterfaceSharpeningConfig`, while the serial heat system honours it. That is
recorded as a follow-up, not fixed here.

## MPI Heat-Exchange Parity — Interface Sharpening (`compute_heat_exchange_all_stages_mpi_system`)

The serial all-stages LTNE heat exchange
(`compute_heat_exchange_all_stages_system` →
`compute_interphase_heat_exchange_global_with_config`) honours
`InterfaceSharpeningConfig`. With `φ_th > 0`, a point whose stencil touches a
solid-dominated cell keeps only those cells, with weights `w / W_s,p`. With
`surface_only_heat_exchange` as well, a point exchanges heat only if its host
cell is an interface solid cell, and then only through interface solid cells
(`w / W_i,p`). Deep-interior points get `Q̇ = h = 0`. The MPI twin
`compute_heat_exchange_all_stages_mpi_system` ignored the resource. It now
calls the new `compute_interphase_heat_exchange_mpi_with_config`:

- One sparse reverse reduction (stride 3) sends `(W_s,p, W_i,p, own_iface)` to
  the owning PD rank, which picks the stencil mode and scale.
- One forward exchange (stride 2) sends `[mode, scale]` back to every routed
  copy.
- The surface-only interface mask reads face-neighbour porosity across rank
  cuts from halo-current ghost cells.
- With `φ_th = 0` the code path is unchanged and sends no extra messages.

The system had 9 parameters, so it reads the resource directly, with no
companion system. The `RkStage::First` pair is deliberately left unsharpened on
both sides: the serial `compute_heat_exchange_system` does not read
`InterfaceSharpeningConfig`, so neither does `compute_heat_exchange_mpi_system`.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_heat_sharpening_parity.rs`, function level (`--features mpi-routing`, `mpirun -np 1/2/4`) | Serial oracle `compute_interphase_heat_exchange_global_with_config`. Same oblique solid (`φ ≈ 0.7`) / porous-gas (`φ ≈ 0.08`) interface as the drag record, crossing both the X and the Y rank cuts. On some rows an interface solid cell and its gas face neighbour lie on different ranks. `117` points; non-uniform gas `T`, `ρ`, `u`; per-point solid `T_s`; Wakao–Kaguei | For `DISABLED`, `IMPERMEABLE_DEFAULT` and `CONJUGATE_IMPERMEABLE`, each with `NearestCell`, `Trilinear` and `QuadraticBSpline`, at `np = 1, 2, 4`: per-point `Q̇`, `q̇`, `h`, `T_gas`, cell-by-cell `S_E` and `h_v`, and total `Q` match serial. The worst case at `np = 4` is `8.3e-16` per point and `3.1e-16` per cell; `np = 1` is bitwise. Deep-interior points are exactly `0` on both sides. Heat pair `Σ V S_E + Σ Q̇ < 1e-12`. **Controls:** the unsharpened answer differs from the sharpened serial one by `> 1e-3`, in every case except `NearestCell` with plain sharpening, whose one-cell stencil is unchanged. Surface-only has `61`–`77` deep-interior and `9` exchanging interface points. A repeat call is bit-identical and keeps capacity | `< 1e-12` relative vs serial; pair `< 1e-12`; control `> 1e-3` | **PASS** (`elizabeth-hpc`) |
| Same file, system level | Serial `compute_heat_exchange_all_stages_system` vs `compute_heat_exchange_all_stages_mpi_system`, with the `InterfaceSharpeningConfig` resource registered. Prescribed porosity, RK3, `6` steps, QuadraticBSpline | At `np = 1, 2, 4`, for all three configs: the conserved state cell by cell has max relative difference `0`, total `Q` `≤ 1.8e-16`, per-point `Q̇` `≤ 1.2e-15`. **Control:** the serial run without the resource differs from the sharpened run by `4.1e-2` (impermeable) and `1.35e-2` (conjugate), so an MPI path that ignores the resource fails | state `≤ 1e-11`, total `Q` `≤ 1e-11`, per-point `≤ 1e-10` | **PASS** (`elizabeth-hpc`) |
| Red check (`examples/parity_mpi_heat_sharpening/redcheck.sh`, `elizabeth-hpc`, `x86_64-linux`, OpenMPI, `--release`, tree `5c2cee8`) | Each part of the fix broken in turn, in a scratch copy | Fix: `rc = 0` at `np = 1, 2, 4`. `red1`, the system ignores the resource (old behaviour): fails at `np = 1, 2, 4` (`system/impermeable: state max_rel = 4.063e-2`). `red2`, the kernel drops the config: fails at `np = 1, 2, 4` (`NearestCell/conjugate: total Q mismatch 4.036e-1`). `red3`, the interface mask ignores face neighbours across rank cuts: passes at `np = 1` (no cuts) and fails at `np = 2, 4` (`total Q mismatch 2.857e-2`) | Each break must fail wherever it changes the physics | **PASS** |
| `crates/peri_cfd/tests/mpi_seam_sendrecv_ops_reuse.rs`, section 6 (counting global allocator; backend allocations excluded as in sections 1–5) | `sync_points` + `sync_thermal` + `compute_interphase_heat_exchange_mpi_with_config`, `5` calls after one warm-up, for each of the three presets, on a 3-D `16×12×8` mesh with an oblique interface | `0` `peri_cfd`-side allocations at `np = 1, 2, 4`. Repeat calls are bit-identical, and heat pair `< 1e-12`. `210` surface-only deep-interior points summed over ranks, so the skip branch runs | `0` allocations | **PASS** (`elizabeth-hpc`) |

| Mac gates (`examples/parity_mpi_heat_sharpening/run_mpi.sh`, `check_ws.sh`). `Elizabeths-Mac-Mini` (mini-1) and `Elizabeths-Mac-Mini-2` (mini-2), both `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release` | mini-1: every `mpi` integration-test binary at `np = 1/2/4`. mini-2: workspace tests and clippy | mini-1: `29`/`29` binaries (the `28` from before plus the new test) pass at `np = 1, 2, 4`, `87`/`87` runs `rc = 0`. The new test and section 6 print the same numbers as on Linux, including `0` allocations. mini-2: `cargo test --workspace --release` passed `245`, failed `0`. `cargo clippy --workspace --all-targets -- -D warnings` and `cargo clippy -p peri_cfd --features mpi-routing --all-targets -- -D warnings` both `rc = 0`. Logs: `examples/parity_mpi_heat_sharpening/logs/{mac_mpi,mini2_ws}/` | all pass | **PASS** |

**Honest read:** no F1/F2/F3 bench registers `InterfaceSharpeningConfig`
together with the all-stages MPI heat system (by grep), so the benches do not
exercise this fix. The new test is the evidence. The F1/F2/F3 gate sweeps were
not re-run on this branch. With no sharpening resource, the kernel runs the
same operations as before (`φ_th = 0`), but that equivalence is argued from
the code, not shown by an A/B. MPI and serial sharpened
weights agree to round-off, not bitwise, at `np > 1`: `W_s,p` and `W_i,p` are
summed per rank and then across ranks. With sharpening on, each call also pays
two extra sparse exchanges.

The function-level fixture fills ghost `eps` from the analytic profile, which
stands in for a halo-current field. The system-level test relies on the real
`Halo` exchange. A caller who invokes the kernel directly with surface-only
exchange and stale ghost `eps` would get a wrong mask at rank cuts. The doc
comment states this precondition.

`own_iface` is reported only by ranks that hold a routed copy of the point.
For the three kernels the host cell is always inside the stencil, so the
owning rank receives it.

## MPI Sharpening — Ghost-Layer Guard and Allocation Checks

Evidence: `examples/parity_mpi_sharpening_ghost_guard_alloc/`. With
surface-only heat exchange, `compute_interphase_heat_exchange_mpi_with_config`
reads face neighbours (`i - 1`, …) across rank cuts from the ghost band. With
`ng = 0` that read leaves the array. In release it wraps and silently reads a
wrong cell. There is now a `debug_assert!` in the kernel and a documented
build-time error, `check_surface_only_heat_ghost_layers` →
`SurfaceOnlyGhostLayerError`, which `couple_peri_cfd_multirate` enforces. The
counting-allocator harness now also covers the sharpened MPI drag (PR #88) and
the point re-sync check (`resync_points_if_stale`, the body of
`sync_unsynced_points_mpi_system`).

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/mpi_surface_only_ghost_guard.rs` (mini-2, debug and release; mini-1 under `mpirun -np 1/2/4`) | Direct trigger with `0` ghost layers | Build check: `Err(SurfaceOnlyGhostLayerError { n_ghost: 0 })` for `CONJUGATE_IMPERMEABLE` with `ng = 0`, and `Ok` for sharpening off, plain sharpening, `φ_th = 0`, and `ng = 1, 2`. `couple_peri_cfd_multirate` panics with the documented message. Debug: the kernel asserts on a decomposed `ng = 0` subdomain and does not fire on an undecomposed `ng = 0` mesh | each case as stated | **PASS** |
| `crates/peri_cfd/tests/mpi_seam_sendrecv_ops_reuse.rs`, sections 7–8 (mini-1, `--release`, `np = 1, 2, 4`) | Counting global allocator, backend excluded as in sections 1–6 | Section 7: `sync_points + sync_permeability + sharpened drag`, `5` calls after warm-up × `φ_th ∈ {0, 0.5}` × three `DragIntegration` modes, makes `0` allocations. Calls are bit-identical, with drag pair `< 1e-12`. **Control:** sharpening changes the global drag by `3.9e-2`. Section 8: static points, `5` not-stale checks, make `0` allocations. Moving points, `8` re-syncs after one warm-up cycle, make `0` allocations and route identically to a fresh buffer; the routed set changes `10` / `24` times at `np = 2 / 4` | `0` allocations | **PASS** |
| Red check (`redcheck.sh`, mini-2) | Two realistic allocating regressions | Fix: `rc = 0`. A fresh-`Vec` drag `1/W_s` column fails at `np = 1, 2, 4` (`5` allocations). A cloning staleness check fails at `np = 1, 2, 4` (`10` allocations) | each break must fail | **PASS** |
| Mac gates (`run_mpi.sh` and `check_ws.sh`, mini-1) | Full MPI suite and workspace gates | `90`/`90` MPI runs `rc = 0` (`30` binaries × `np = 1, 2, 4`). `cargo test --workspace --release`: `245` passed. clippy and rustdoc at `-D warnings`, with and without `mpi-routing`: all `rc = 0` | all pass | **PASS** |

**Honest read:** apps that wire the all-stages MPI heat system by hand
get only the debug assertion unless they call the check themselves. The
build-time check rejects `ng = 0` with surface-only exchange even on one rank.
The allocation checks are at function level. The scheduled-system wrappers
clone `global_grid` on every call, which allocates on stretched meshes; that
is not covered here.

## LTNE Deposition — No Plane-to-Plane Conductance in the Stiff Limit (`compute_interphase_heat_exchange_*`)

Commit `4b5df1f` replaced the gas-side deposition `-w_{p,c} Q̇_p / V_c` with the
cell-local form `-w_{p,c} H_p (T_{g,c} - T_{s,p}) / V_c`. That form couples
every point to every stencil cell through `w_{p,c} H_p`. With a multi-cell
stencil, a gas cell shared by two planes of points therefore carries heat
between them at about `w w H`. The deposition now uses the adjoint form again,
with a per-cell sliver-guard cap that acts only while the point cools the gas:
`κ = max(T_{g,c} - T_{s,p}, θ T_{g,c})`, `θ = 1/4`. Any excess is redistributed
conservatively onto the stencil cells that have headroom. If no cell is capped,
the deposition is exactly adjoint. Serial and MPI share the same helpers. MPI
adds one stride-2 reverse reduction and one stride-1 forward exchange. Design,
scheme comparison and logs: `examples/parity_ltne_deposition_stiff_limit/`.

| Test | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| `crates/peri_cfd/tests/ltne_deposition_plane_conductance_tests.rs` (new). A 1-D periodic column with one plane of points per cell and `H = 200 W/K` per plane. The gas is relaxed to the stiff-limit equilibrium of the deposition. Plane `k` is raised by `δ ∈ {1e-3, 1, 50} K`, giving `G = ΔQ̇_{k±1}/δ` | Discrete operator property (exact zero for the adjoint form) | Branch: `max \|G\| = 5.4e-6 W/K` over B2 offsets 0.5/0.2 and Trilinear offsets 0.8/0.3. This is the residual of the gas solve. `origin/main` `673f55f` (red check): `37.5 W/K` (B2 at cell centres, `= 3H/16`), `44.9` (B2, offset 0.2), `42.0` (Trilinear, offset 0.8), `32.0 W/K` (Trilinear, offset 0.3), at every `δ`. Logs: `logs/linux/conductance_{branch,main_673f55f}.log` | `\|G\| < 1e-6 H = 2e-4 W/K` | **PASS** (fails on main) |
| 1-D Schur-complement model `model_plane_conductance.py`, with upwind flow `ṁ c_p = 3 W/K` | Independent model of the discrete operators | Plane-to-plane `\|dQ_{k±1}/dT_{s,k}\|`, B2 at cell centres: adjoint `7.76 / 2.40`, cell-local `38.68 / 36.99`, this change `7.76 / 2.40 W/K` | identical to adjoint | **PASS** |
| `real_gas_ltne_hardening_tests` (sliver guard). Checks 3–4 of `cross_cell_sliver_energy_deposition_bounds_cold_cell_sink_and_conserves_q` were rewritten | Positivity / conservation invariants | The old checks asserted the cell-local formula, and that a `220 K` sliver is *heated* while the point extracts heat. Both encoded the cell → point → cell path, so they are replaced by: each cell's sink per unit `h_v` lies in `[0, κ]`, and the sliver's stiff-limit temperature is `≥ min(T_s, 0.75 T_c)`. Unchanged: heat pair `< 1e-13`, sliver sink `< 0.05×` the unguarded sink, and the 20-step EquilibriumAir RK3 positivity run, for both kernels | unchanged | **PASS** |
| `weiss_smith_flux_and_ltne_dt_diff_tests::intermediate_low_pressure_ltne_compaction_step1_no_overshoot` | Regression | A first version also capped *heating*. That stalled this stiff heated-slab case at 12000 substeps (state change `2.2e-6` vs `1e-6`). With the cooling-only cap, `p_out = 1000/3000/10000 Pa` converge in `4040/2160/780` substeps. The β cap of `7a4396c` is kept: the case converges with and without it | unchanged | **PASS** |
| `examples/parity_ltne_deposition_stiff_limit/run_mpi.sh`, `check_ws.sh` on `elizabeth-hpc` (`x86_64-linux`, OpenMPI, `--release`) | MPI vs serial parity, workspace | Every `mpi` test binary (`29`) at `np = 1/2/4`: `87/87` `rc = 0`, including `f3_mpi_real_gas_ltne_sliver`, `f3_mpi_ltne_exchange`, `mpi_heat_sharpening_parity` and `mpi_seam_sendrecv_ops_reuse` (zero allocations after warm-up). `cargo test --workspace --release`: `246` passed, `0` failed. Both clippy gates `rc = 0` | all pass | **PASS** |
| Mac gates: `run_mpi.sh` on `Elizabeths-Mac-Mini` (mini-1), and `check_ws.sh` on `Elizabeths-Mac-Mini-2` (mini-2). Both `aarch64-apple-darwin`, OpenMPI 5.0.11, `--release` | MPI vs serial parity, workspace | mini-1: `29` binaries at `np = 1/2/4`, `87/87` `rc = 0`. mini-2: `cargo test --workspace --release` `246` passed, `0` failed; both clippy gates `rc = 0`. Logs: `logs/{mac_mpi,mac_ws}/` | all pass | **PASS** |
| Re-run after rebasing onto `caa4d09` (`elizabeth-hpc`, `logs/{linux_mpi_rebased,linux_ws_rebased}/`) | MPI vs serial parity, workspace | `30` `mpi` binaries (the new `mpi_surface_only_ghost_guard` included) at `np = 1/2/4`: `90/90` `rc = 0`. Workspace `246` passed, `0` failed. Both clippy gates `rc = 0` | all pass | **PASS** |
| F3 Schumann gate (`examples/bench_f3_schumann`, mini-2) | Analytic (Schumann 1929) | `STATUS: PASS`. Every `SUMMARY` L2 is identical to the committed CSV (for example ntu2 `N=256` snapshot `1.6029e-4 / 7.2843e-5`). Convergence order `1.195 / 1.491`. The bench's committed files are unchanged. Log: `logs/f3_schumann/` | committed bands | **PASS** |
| F3 1/2/4-rank MPI LTNE gate (`examples/bench_f3_mpi_ltne`, mini-1) | Analytic + MPI invariance | `ALL RUNG F3 MPI LTNE GATES PASSED`. `Trilinear` is identical to before. `B2` moves back to its pre-`4b5df1f` values: Gate 2 breakthrough `T_s` `0.597% → 0.634%`. Invariance `≤ 5.1e-13`, heat pair `≤ 4.42e-16`. Table in the bench README | committed bands | **PASS** |

**Honest read:** the conductance test shows the operator property in a 1-D
column. It does not show it in a coupled transient run. The F3 gates show
that nothing regressed, not that results improved: their stencils sit near
thermal equilibrium, where the old and new forms differ only at `O(w w H)`.
The cap constant `θ = 1/4` is a design choice, not a derived value. It keeps the
sliver sink at `≤ 0.023` of the unguarded sink in the existing test. Inside a
capped stencil the deposition is no longer adjoint, and the point-implicit
`h_v` there is an over-estimate of the true Jacobian (stable but over-damped).
Heating is never capped, so a very hot sliver cell next to a hotter solid
point can be heated past `T_s` in a stiff step. That cannot cause a positivity
failure, but it is not bounded either.
