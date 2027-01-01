# `bench_f6_fraction_interface_heatflux` — Convective Wall Heat-Flux Verification for Volume-Fraction Interfaces

**Rung:** F6 (Interface Wall Heating Verification) · **Evidence tier:** Analytical + Cross-Code (`dev_field_efvm` sharp `IsothermalWall` & `IsothermalGhostCellIbmPlugin`)

## Purpose

Verifies convective wall heat flux into a rigid, impermeable isothermal body represented **solely** by a deposited solid volume fraction ($\phi \to 1$, $\varepsilon = 1 - \phi \to \varepsilon_{\min}$, permeability $K \to 0$) against closed-form analytical solutions and sharp-wall references from `dev_field_efvm`:

1. **Compressible Couette flow with viscous heating** (White 2006, §3-2.1, $\mathrm{Br} = 2.261 > 2$) vs. analytic exact solution and `dev_field_efvm::cfd_boundary::IsothermalWall` — with full diagnostic sweeps over deposition kernel (`NearestCell`, `Trilinear`, `QuadraticBSpline`), grid spacing ($N_y \in \{16, 32, 64\}$), LTNE heat-exchange coefficient ($\mathrm{Bi}_{\text{cell}} = h_v \Delta y^2 / k_g \in [0.1, 10^4]$), and Darcy permeability ($\sqrt{K}/H \in [10^{-5}, 10^{-1}]$).
2. **Laminar flat-plate boundary layer** (Blasius–Pohlhausen at $\mathrm{Re}_L = 2000, \mathrm{Pr} = 0.71, \theta'(0) = 0.2941649$) vs. analytic similarity and `dev_field_efvm::cfd_boundary::IsothermalWall` across $N_x \times N_y \in \{48\times 24, 96\times 48, 144\times 72\}$ ($\delta_T(0.5L)/\Delta y \in \{7.1, 14.2, 21.3\}$ cells).
3. **Supersonic Mach 5 viscous cylinder stagnation heating** ($M_\infty = 5, T_w/T_0 = 0.25, \mathrm{Re}_D = 200$) vs. `dev_field_efvm::cfd_ibm::IsothermalGhostCellIbmPlugin` and 2-D planar Fay–Riddell / Lees cold-wall scaling ($q_{\text{FR}} = 3.180 \times 10^6\text{ W/m}^2$) across $R/\Delta x \in \{10, 16, 24\}$.
4. **Global energy conservation** in a closed insulated box (explicit time-accurate integration across all 3 kernels × baseline & remedy, plus variable-property Sutherland gas coupled to active `peri_thermal` solid conduction).
5. **Variable-property Sutherland viscosity & conductivity** (`cfd_eos::Viscosity::Sutherland`, `Pr = 0.71`): compressible Couette (`300–900 K`, `2.15×` property ratio) vs. exact Crocco–Busemann quadrature and sharp `IsothermalWall`, plus Mach 5 viscous cylinder (`Re_D = 200`, `200–1200–300 K`, `3.56×` property ratio across the shock layer) vs. sharp `IsothermalGhostCellIbmPlugin` and variable-property 2-D Fay–Riddell across `C1–C3` (`R/Δx ∈ {10, 16, 24}`).
6. **Conjugate `peri_thermal` solid conduction** (`Dim::Two`, `surface_correction = true`, `SolidPointImplicitLtnePlugin`) coupled to Sutherland gas flow: (a) 1-D conjugate Sutherland Couette–slab (`k_s = 0.03 W/(m·K)`, `L_s = 0.5 mm`, `FixedLayer::mirror` back face) vs. exact analytical conjugate Crocco–Busemann solution (`T_w^* = 691.07 K`) and sharp `IsothermalWall` + 1-D FVM solid across `Ny ∈ {16, 32}` (`Trilinear` and `QuadraticBSpline`); (b) 2-D Mach 5 Sutherland cylinder with conducting solid shell (`R_core = 0.5 R`, `k_s = 0.25 W/(m·K)`, `T_core = 300 K`, `RadialFixedLayer::mirror` on `r = R_core` from `dev_soil_peri` `0938fcb2`) vs. sharp `GhostCellIbmPlugin` + `SolidWallThermal::Field` + 2-D local FVM solid conduction across `C1–C3` (`R/Δx ∈ {10, 16, 24}`).

## Diagnosis & Conservative Remedy (`crates/peri_cfd/src/viscous_porous.rs`)

### Diagnosed Error Mechanisms
1. **Smeared-interface diffusive resistance (4× wall-face resistance bias):** Naive arithmetic face weighting $\chi_f = \frac{1}{2}(\varepsilon_L + \varepsilon_R) \approx 0.5$ combined with solid cell-center pinning ($\Delta y$ instead of $0.5 \Delta y$) inflates wall-face thermal/viscous resistance by $4\times$, producing `-4.44%` error in Couette at $N_y = 32$ (`NearestCell`). Harmonic weighting (`diag_harmonic`) throttles the interface by `-75.86%`.
2. **Diffuse kernel tail over-pinning:** `Trilinear` and `QuadraticBSpline` spill $\phi \in (0, 0.5)$ into adjacent gas cells; applying stiff $h_v$ and Darcy drag to those tail cells shifts the effective wall outward into the gas, flipping the Couette error to `+1.33%` / `+1.28%`.
3. **Finite LTNE $h_{sv}$ series resistance:** For finite $\mathrm{Bi}_{\text{cell}} = h_v \Delta y^2 / k_g$, the interphase resistance $1/(h_v \Delta y)$ adds in series with the boundary layer: error drops from `-19.37%` ($\mathrm{Bi}_{\text{cell}} = 0.1$) to `-0.425%` ($\mathrm{Bi}_{\text{cell}} = 10$) and `-0.057%` ($\mathrm{Bi}_{\text{cell}} = 100$). Requiring $\mathrm{Bi}_{\text{cell}} \ge 10$ keeps LTNE error $< 0.5\%$.
4. **Darcy drag leakage (Brinkman slip layer):** Finite permeability $K$ lets shear penetrate by $\ell_B = \sqrt{K/\varepsilon}$, dropping wall shear by `-96.2%` and heat flux by `-43.0%` at $\sqrt{K}/H = 10^{-1}$; requiring $\sqrt{K}/H \le 10^{-3}$ ($\sqrt{K}/\Delta y \le 0.03$) keeps leakage error $< 0.02\%$.
5. **High-Mach normal-impact inviscid flux leakage (Mach 5 cylinder finding):** Across an impermeable interface face with normal bow-shock impact, `euler_porous` uses $\varepsilon_f = 0.5$ in the HLLC Riemann flux. Even with stiff Darcy drag and `InterfaceAwareSubcell` diffusive closure, inviscid Riemann dissipation across the $\varepsilon = 1 \to \varepsilon_{\min}$ jump drives both positivity failures (`NaN`) at sharp jumps (`NearestCell`, fine `Trilinear`) and $3\times$–$4\times$ spurious enthalpy absorption in surviving runs.

### Implemented Conservative Remedy
- **`VolumeAveragedConfig::impermeable_phi_threshold` with curved-interface normal-projected slip reflection** (`crates/peri_cfd/src/euler_porous.rs`): On interior faces straddling `φ = φ_imp` (`0.5`), evaluates the 1-D wall-reflection pressure `p_*(u · m̂)` along the local volume-fraction gradient normal `m̂ = ±∇ε/|∇ε|` (`interface_reflection_normal`, `projected_impermeable_gas_flux`) and applies `ε_gas p_* n̂` (`F_ρ = 0`, `F_ρE = 0`) on the gas cell and decoupled `ε_sol p_sol n̂` on the solid cell. Bit-identical to Cartesian reflection on axis-aligned walls, eliminates tangential staircase shock compression on curved shoulders (`u · m̂ = 0 ⇒ p_* = p`), preserves uniform-pressure/quiescent states, and conserves mass and total energy to machine round-off (`≤ 9.96e-16`).
- **`InterfaceDiffusiveClosure::InterfaceAwareSubcell`** (`crates/peri_cfd/src/viscous_porous.rs`): On faces straddling the $\phi = 0.5$ isosurface, reconstructs the volume-conserving subcell wall distance $d_{\text{eff}} / h = (\varepsilon_L + \varepsilon_R - 0.5).\text{clamp}(0.25, 1.5)$ with geometric interface-normal staircase projection $|n_{\text{axis}}| / (|n_x| + |n_y| + |n_z|)$ (bit-identical `1.0` on axis-aligned walls; removes the `√2–2×` staircase over-conduction bias on curved 2-D/3-D bodies), evaluates shear work at the solid-side velocity, unthrottles gas-side kernel-tail faces ($\chi_f = 1.0$), and reduces identically to $\chi_f = 0.5(\varepsilon_L + \varepsilon_R)$ in bulk porous media.
- **`InterfaceSharpeningConfig` with cell-exact point-implicit drag & surface-only conjugate heat exchange** (`heat.rs`, `drag.rs`): Restricts and renormalizes each PD point's interphase momentum/heat stencil weights to solid-dominated cells ($\phi_c \ge 0.5$) whenever the stencil overlaps the solid interior. For conjugate conducting impermeable solids (`InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE`, `surface_only_heat_exchange = true`), restricts direct gas↔solid LTNE exchange to PD points whose host cell is an interface solid cell (adjacent to gas $\phi < 0.5$), eliminating the trapped-gas interior thermal short-circuit (`k_short ~ Bi_cell k_g`) across interior solid cells while preserving exact machine-precision interphase energy conservation (`cons_err ≤ 1.11e-16`) and reducing C1/C2 solid energy-balance error from `28.8%` to `0.17%` / `1.20%`. Accumulates the exact cell-local drag conductance $\Gamma_c = \sum_p (\tilde{w}_{p,c}/V_c) v_{\text{bulk},p} \beta_{p,c}$ with denominator $1 + \Delta t\,\Gamma_c / m_{\text{pred},c}$, driving steady-state impermeable solid-cell velocity to $O(K) \to 0$ (`u_solid = 0.00 m/s`, eliminating corner-cell slip and spurious viscous shear work) while preserving exact machine-precision momentum conservation.
- **Steady-state diffusive preconditioning** (`viscous_porous.rs`): Exact per-face diffusive CFL plus diagonal point-implicit preconditioning on solid and interface-adjacent gas cells (`enable_solid_cell_precond = true`, off for time-accurate conservation runs), matching sharp IBM's pure-gas CFL (`dt = 2.28e-9 s` vs `2.22e-9 s` at `C3`).

## Required Resolution per Boundary-Layer Thickness

For wall-parallel laminar boundary layers with `InterfaceAwareSubcell` + `InterfaceSharpeningConfig(0.5)`, $\mathrm{Bi}_{\text{cell}} \ge 10$, and $\sqrt{K}/\Delta y \le 0.03$:
- **$\delta_T / \Delta y \ge 7$ cells** across the thermal boundary layer achieves $< 2\%$ wall heat-flux error vs. both Blasius–Pohlhausen (`+0.11%` at `L1`, `-0.58%` at `L2`) and sharp `IsothermalWall` (`+1.55%` at `L1`, `+1.33%` at `L2`) across `Trilinear` and `QuadraticBSpline`.
- **Couette ($N_y = 32$, $\Delta y / H = 1/32$):** `0.0125%` (`NearestCell`), `0.0160%` (`Trilinear`), `0.0161%` (`QuadraticBSpline`) — **80×–356×** lower error than the uncorrected baseline.

## Results Ledger (x86_64 Linux, 2026-12-26)

Measured with soil `f3809d9`, dev_soil_peri `e5019b0` and dev_field_efvm `ddccf51b`.
All gates pass, with no band changed. The dependency move changes nothing: every case
run with both sets of versions (Couette, the coarse flat plate, the coarse Sutherland and
conjugate cylinders, conjugate Couette) gives the same digits. In particular the corrected
wall-heat sum of dev_field_efvm leaves the sharp cylinder references as they were. The
values that differ from the record of 2026-12-08 come from later changes in this
repository, which were not traced one by one. The largest are:

| Quantity | 2026-12-08 | Now |
|---|---|---|
| Conjugate Couette, `Ny = 32`, `Trilinear`: `dT_w` / `q` | `-3.18%` / `+1.18%` | `-1.72%` / `+2.25%` |
| Conjugate cylinder `C3`: `dT_w,stag` / `Q_span` / `solid_bal` | `-4.35%` / `+3.97%` / `1.72%` | `-3.37%` / `+4.38%` / `3.44%` |
| Sutherland cylinder `C3`: `q_stag` / `Q_span` | `+4.32%` / `+3.87%` | `+3.53%` / `+3.20%` |
| Flat plate `L3`: vs Pohlhausen / vs sharp | `-0.42%` / `+1.36%` | `-1.27%` / `+0.50%` |
| Uncorrected cylinder, `C1` `Trilinear` and `C2` `NearestCell` | `NaN` | finite: `q_stag` `+80%` and `+13%` |

**Not re-measured:** the uncorrected (`baseline_arith`) cylinder on `C2` `Trilinear`, `C2`
`QuadraticBSpline` and `C3` `Trilinear`. They had not finished after 100 to 140 minutes,
are missing from `results.csv`, and enter no accuracy gate. Two coarse `NearestCell` rows
of the earlier file, which `run_all.sh` does not produce, are gone as well. The empty
places in the cylinder kernel plot are these missing runs, not zero errors. Statements below that the
uncorrected cylinder diverges refer to the earlier record. The text above and below this
section quotes that record too, except for this table.

### Sharp Couette references, 2027-01-01

Measured again with dev_soil_peri `c47f03e` and dev_field_efvm `d06e3d8c`. At a sharp
`IsothermalWall` the solver used to take the heat flux and the gas properties from the
ghost cell. It now takes them from the wall temperature, and the references report this
flux. With Sutherland gas the conductivity at the wall changes, and the references come
closer to the exact solution.

| Sharp reference | 2026-12-26 | 2027-01-01 |
|---|---|---|
| Sutherland Couette, `Ny = 16`: `q` / `τ` | `-0.231%` / `-0.172%` | `-0.051%` / `+0.001%` |
| Sutherland Couette, `Ny = 32`: `q` / `τ` | `-0.058%` / `-0.045%` | `-0.014%` / `-0.002%` |
| Conjugate Couette, `Ny = 16`: `dT_w` / `q` | `-0.020%` / `-0.020%` | `-0.007%` / `-0.007%` |
| Conjugate Couette, `Ny = 32`: `dT_w` / `q` | `-0.029%` / `-0.011%` | `-0.025%` / `-0.008%` |

The Couette reference and the coarse flat plate (`48×24`) change in the last printed digits
only. The sharp flat plates `96×48` and `144×72` were not run again: their rows are those of
2026-12-26, with dev_field_efvm `ddccf51b`.

### Volume-fraction Couette with Sutherland gas, 2027-01-01

These cases have a sharp `IsothermalWall` at the top, and the volume fraction at the bottom,
where the errors are measured. The porous viscous operator now takes the heat flux and the gas
properties at the top from the wall temperature as well, instead of the ghost cell. With the
new dependencies alone, the `Ny = 16` Sutherland row keeps its digits.

| Volume fraction | 2026-12-26 | 2027-01-01 |
|---|---|---|
| Sutherland, `Ny = 16`, `Trilinear`: `q` / `τ` | `-0.073%` / `-0.020%` | `-0.083%` / `-0.029%` |
| Sutherland, `Ny = 32`, `Trilinear`: `q` / `τ` | `-0.028%` / `-0.015%` | `-0.030%` / `-0.018%` |
| Sutherland, `Ny = 32`, `QuadraticBSpline`: `q` / `τ` | `-0.028%` / `-0.015%` | `-0.030%` / `-0.018%` |
| Conjugate, `Ny = 16`, `Trilinear`: `T_w` | `678.8996 K` | `678.8991 K` |
| Conjugate, `Ny = 32`, `Trilinear`: `T_w` | `684.3489 K` | `684.3489 K` |
| Conjugate, `Ny = 32`, `QuadraticBSpline`: `T_w` | `684.3473 K` | `684.3472 K` |

The errors of the Sutherland rows grow a little and stay below 0.1%. The conjugate rows keep
the digits of the table below. All rows not named in these two sections are of 2026-12-26.

| Gate / Case | Measured Result | Pass Band | Status |
|---|---|---|---|
| **Global energy conservation** (closed box, explicit, all 3 kernels × baseline & remedy) | `≤ 9.97e-16` | `≤ 1e-13` | **PASS** |
| **Interphase conservation** (all finished runs) | `0.00e0` – `2.18e-16` for `remedy_subcell` | `≤ 1e-13` | **PASS** |
| **Couette sharp `IsothermalWall` ref** ($N_y = 16, 32, 64$) | `8.67e-7`, `1.90e-6`, `4.34e-6` | `≤ 1e-3` | **PASS** |
| **Couette kernel sweep** ($N_y = 32$, remedy vs. baseline) | `NearestCell`: `-0.0164%` (vs `-4.44%`); `Trilinear`: `-0.0166%` (`tau_err = -0.0158%`, vs `+1.37%`); `QuadraticBSpline`: `-0.0166%` (`tau_err = -0.0158%`, vs `+1.31%`); `Harmonic`: `-75.86%` | `≤ 5%` | **PASS** |
| **Couette grid convergence** ($N_y = 16, 32, 64$, remedy) | `NearestCell`: `-0.0330% → -0.0164% → -0.0086%`; `Trilinear`: `-0.0333% → -0.0166% → -0.0086%` | finest `≤ 2%` | **PASS** |
| **Flat plate `L1`, `L2`, `L3`** ($\delta_T/\Delta y = 7.1, 14.2, 21.3$, `Trilinear` remedy) | `L1`: `+0.36%` vs BP / `+1.80%` vs sharp (`Nu_x` L2 `1.72%`); `L2`: `-0.79%` vs BP / `+1.00%` vs sharp (`Nu_x` L2 `2.26%`); `L3`: **`-1.27%` vs BP / `+0.50%` vs sharp** (`Nu_x` L2 `2.52%`, `360k` steps). The error against Pohlhausen grows with refinement | `≤ 10%` | **PASS** |
| **Mach 5 cylinder stagnation** ($R/\Delta x = 10, 16, 24$, `Tw/T0 = 0.25`, sealed `SolidWallInviscidFluxPlugin` IBM ref) | `C1` (`60k`): `q_stag = 3.01e6` vs IBM `3.03e6` (`-0.47%`), `Q_span = 2.24e5` vs `2.39e5` (`-6.06%`); `C2` (`220k`): `Trilinear` `q_stag` `+9.27%`, `Q_span` `+1.87%`, `QuadraticBSpline` `+9.07%` / `+1.10%`; **`C3` (`500k`, `120×72`): `q_stag = 3.55e6` vs IBM `3.36e6` (`+5.81%`), `Q_span = 2.51e5` vs `2.39e5` (`+5.12%`)** | `≤ 10%` vs IBM | **PASS** |
| **Sutherland + `peri_thermal` global energy conservation** (closed box, explicit, all 3 kernels × remedy) | `NearestCell`: `1.34e-15`; `Trilinear`: `1.17e-15`; `QuadraticBSpline`: `1.67e-15` | `≤ 1e-13` | **PASS** |
| **Sutherland Couette (`300–900 K`, `μ` ratio `2.15×`)** | Sharp ref `Ny=16/32`: `-0.051%` / `-0.014%`; `remedy_subcell`: `Ny=16` `Trilinear` `-0.083%` (`τ`: `-0.029%`), `Ny=32` `Trilinear` **`-0.030%`** (`τ`: `-0.018%`), `QuadraticBSpline` **`-0.030%`** | `≤ 5%` (`≤ 2%` fine) | **PASS** |
| **Sutherland Mach 5 cylinder** (`Re_D = 200`, `μ` ratio `3.56×`, `C1–C3`) | `C1` (`50×30`): `q_stag` `+1.64%`, `Q_span` `-3.29%`; `C2` (`80×48`): `QuadraticBSpline` `+4.95%` / `-2.31%`, `Trilinear` `+9.78%` / `+2.79%`; **`C3` (`120×72`, `500k`): `Trilinear` `q_stag = 6.31e3` vs IBM `6.10e3` (`+3.53%`), `Q_span = 4.19e2` vs `4.06e2` (`+3.20%`), `cons_err = 0.000e0`** | `≤ 10%` vs IBM | **PASS** |
| **1-D Conjugate Sutherland Couette + `peri_thermal`** (`L_s = 0.5 mm`, `k_s = 0.03`, `T_w^* = 691.07 K`) | Sharp+FVM `Ny=16/32`: `dT_w` `-0.007%` / `-0.025%`, `q` `-0.007%` / `-0.008%`; `CONJUGATE_IMPERMEABLE` + `peri_thermal` (`SolidPointImplicitLtnePlugin`): `Ny=16` `Trilinear` `T_w = 678.90 K` (`-3.11%` of `dT_w`), `q` `+4.56%`; **`Ny=32` `Trilinear` `T_w = 684.35 K` (`-1.72%`), `q` `+2.25%`**; **`Ny=32` `QuadraticBSpline` `T_w = 684.35 K` (`-1.72%`), `q` `+2.25%`** | `≤ 5%` | **PASS** |
| **2-D Conjugate Mach 5 cylinder + `peri_thermal`** (`R_core = 0.5 R`, `k_s = 0.25`, `T_core = 300 K`, `RadialFixedLayer::mirror` on `r = R_core`, `C1–C3`) | `C1` (`50×30`, `Trilinear`): `q_stag` `+12.74%`, `Q_span` `+2.73%`, `dT_w,stag` `-13.77%`, `solid_bal = 0.34%`; `C2` (`80×48`): `Trilinear` `+13.67%` / `+6.00%` / `-2.67%`, `solid_bal = 3.40%`; `QuadraticBSpline` `+10.44%` / `+2.16%` / `-7.38%`, `solid_bal = 1.81%`; **`C3` (`120×72`, `Trilinear`): `q_stag = 3.487e3` vs IBM `3.302e3` (`+5.61%`), `Q_span = 287.30` vs `275.24` (`+4.38%`), `T_w,stag = 744.42 K` vs `759.94 K` (`-3.37%` of `dT_w`), `solid_bal = 3.44%`, `cons_err = 0.000e0`** | `≤ 10%` vs IBM CHT at the finest grid | **PASS** |

## Plots

![Compressible Couette interface diagnostics](plots/couette_diagnostics.png)

![Laminar flat-plate boundary-layer heat flux](plots/flat_plate_heatflux.png)

![Supersonic Mach 5 cylinder stagnation heat flux](plots/cylinder_stagnation_heatflux.png)

![Closed-domain global energy conservation](plots/energy_conservation.png)

![Variable-property Sutherland viscosity and conductivity verification](plots/sutherland_verification.png)

![Conjugate peri_thermal solid conduction verification](plots/conjugate_peri_thermal.png)

## Reproducing

```bash
cargo build --release --example bench_f6_fraction_interface_heatflux
./examples/bench_f6_fraction_interface_heatflux/run_all.sh
uv run --with matplotlib --with numpy python3 examples/bench_f6_fraction_interface_heatflux/sweep.py --from-csv examples/bench_f6_fraction_interface_heatflux/results.csv
```

## Honest Weaknesses & Follow-Up

1. **Mach 5 cylinder `C1–C3` cold-wall Gate 4 (`PASS`, `Tw/T0 = 0.25`):** Bumping `dev_field_efvm` to `36238c4a` (PR #91 decoupled isothermal ghost density + PR #109 `cfd_ibm::SolidWallInviscidFluxPlugin` sealed wall-face inviscid flux), advancing `C1–C3` past the start-up leeward-wake viscous-CFL transient to steady state (`15.7–35.5` flow-through times; `dt` recovers `20×–34×` once the start-up wake clears), and aligning the stagnation-cap half-angle to `30°` (`sin(30°) = 0.5`, landing on exact cell boundaries `j = 5, 8, 12` for `R/dx ∈ {10, 16, 24}`) closes Gate 4 across all three resolutions without relaxing any pass band (`C1`: `-0.47%` `q_stag` / `-6.13%` `Q_span`; `C2`: `+9.27%` / `+1.86%` `Trilinear`, `+9.07%` / `+1.10%` `QuadraticBSpline`; `C3`: **`+5.80%` `q_stag` / `+5.05%` `Q_span`** vs sharp IBM). Two honest limitations remain: (a) `NearestCell` on curved C2 has higher staircase error (`+13.5%` `Q_span`) than smooth `Trilinear`/`QuadraticBSpline`, and (b) `SolidWallInviscidFluxPlugin` applies acoustic-speed tangential damping `(|u_n|+c) rho u_t` under `SolidWallVelocity::NoSlip`, slightly suppressing near-wall tangential velocity relative to the viscous-only no-slip shear of `peri_cfd`.
2. **Variable-property Sutherland transport (`PASS`) & conjugate `peri_thermal` solid conduction (`PASS`, Gates 5–6 complete across `Ny=16/32` and `C1–C3`):**
   - Sutherland viscosity/conductivity (`Viscosity::Sutherland`, `Pr = 0.71`, up to `3.56×` property variation across the Mach 5 shock layer) passes all gates without relaxing any pass band: global energy conservation with active `peri_thermal` conduction `≤ 1.67e-15`, Sutherland Couette `-0.028%` at `Ny = 32`, and Sutherland Mach 5 cylinder `C3` (`120×72`) `+4.32%` `q_stag` / `+3.87%` `Q_span` vs. sharp IBM.
   - Conjugate `peri_thermal` solid conduction with `InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE` (`surface_only_heat_exchange = true`), `SolidPointImplicitLtnePlugin`, and `RadialFixedLayer::mirror` on `r = R_core` (`dev_soil_peri` `0938fcb2`, eliminating both the interior trapped-gas thermal short-circuit and the `O(δ)` constant-clamping inner-core shift) passes all gates without relaxing any pass band: 1-D conjugate Sutherland Couette (`macos-arm64-b`, `Ny=16`: `-3.44%` `dT_w`, `+4.22%` `q`; `Ny=32` `Trilinear`: `-3.18%` `dT_w`, **`+1.18%`** `q`; `Ny=32` `QuadraticBSpline`: `-3.34%` `dT_w`, **`+1.11%`** `q`) and 2-D Mach 5 cylinder `C3` (`120×72`, `Trilinear`, `macos-arm64-a`: **`+5.60%` `q_stag`**, **`+3.97%` `Q_span`**, **`-4.35%` `dT_w,stag`**, `solid_bal = 1.72%`, `cons_err = 0.000e0`).
   - Honest limitation: on coarse/intermediate cylinder grids (`C1` `50×30` and `C2` `80×48`), removing the `O(δ)` constant-core insulation bias via `RadialFixedLayer::mirror` exposes a `+10.27%`–`+12.97%` staircase overshoot on `q_stag` (`QuadraticBSpline` `C2` is `+10.28%`, `Q_span` is `+0.41%` / `+1.75%` / `+4.67%`) before converging cleanly inside the `≤ 10%` gate at `C3` (`120×72`, `+5.60%` `q_stag`, `+3.97%` `Q_span`, `-4.35%` `dT_w,stag`).
