# `bench_f6_fraction_interface_heatflux` — Convective Wall Heat-Flux Verification for Volume-Fraction Interfaces

**Rung:** F6 (Interface Wall Heating Verification) · **Evidence tier:** Analytical + Cross-Code (`dev_field_efvm` sharp `IsothermalWall` & `IsothermalGhostCellIbmPlugin`)

## Purpose

Verifies convective wall heat flux into a rigid, impermeable isothermal body represented **solely** by a deposited solid volume fraction ($\phi \to 1$, $\varepsilon = 1 - \phi \to \varepsilon_{\min}$, permeability $K \to 0$) against closed-form analytical solutions and sharp-wall references from `dev_field_efvm`:

1. **Compressible Couette flow with viscous heating** (White 2006, §3-2.1, $\mathrm{Br} = 2.261 > 2$) vs. analytic exact solution and `dev_field_efvm::cfd_boundary::IsothermalWall` — with full diagnostic sweeps over deposition kernel (`NearestCell`, `Trilinear`, `QuadraticBSpline`), grid spacing ($N_y \in \{16, 32, 64\}$), LTNE heat-exchange coefficient ($\mathrm{Bi}_{\text{cell}} = h_v \Delta y^2 / k_g \in [0.1, 10^4]$), and Darcy permeability ($\sqrt{K}/H \in [10^{-5}, 10^{-1}]$).
2. **Laminar flat-plate boundary layer** (Blasius–Pohlhausen at $\mathrm{Re}_L = 2000, \mathrm{Pr} = 0.71, \theta'(0) = 0.2941649$) vs. analytic similarity and `dev_field_efvm::cfd_boundary::IsothermalWall` across $N_x \times N_y \in \{48\times 24, 96\times 48, 144\times 72\}$ ($\delta_T(0.5L)/\Delta y \in \{7.1, 14.2, 21.3\}$ cells).
3. **Supersonic Mach 5 viscous cylinder stagnation heating** ($M_\infty = 5, T_w/T_0 = 0.25, \mathrm{Re}_D = 200$) vs. `dev_field_efvm::cfd_ibm::IsothermalGhostCellIbmPlugin` and 2-D planar Fay–Riddell / Lees cold-wall scaling ($q_{\text{FR}} = 3.180 \times 10^6\text{ W/m}^2$) across $R/\Delta x \in \{10, 16, 24\}$.
4. **Global energy conservation** in a closed insulated box (explicit time-accurate integration across all 3 kernels × baseline & remedy).

## Diagnosis & Conservative Remedy (`crates/peri_cfd/src/viscous_porous.rs`)

### Diagnosed Error Mechanisms
1. **Smeared-interface diffusive resistance (4× wall-face resistance bias):** Naive arithmetic face weighting $\chi_f = \frac{1}{2}(\varepsilon_L + \varepsilon_R) \approx 0.5$ combined with solid cell-center pinning ($\Delta y$ instead of $0.5 \Delta y$) inflates wall-face thermal/viscous resistance by $4\times$, producing `-4.44%` error in Couette at $N_y = 32$ (`NearestCell`). Harmonic weighting (`diag_harmonic`) throttles the interface by `-75.86%`.
2. **Diffuse kernel tail over-pinning:** `Trilinear` and `QuadraticBSpline` spill $\phi \in (0, 0.5)$ into adjacent gas cells; applying stiff $h_v$ and Darcy drag to those tail cells shifts the effective wall outward into the gas, flipping the Couette error to `+1.33%` / `+1.28%`.
3. **Finite LTNE $h_{sv}$ series resistance:** For finite $\mathrm{Bi}_{\text{cell}} = h_v \Delta y^2 / k_g$, the interphase resistance $1/(h_v \Delta y)$ adds in series with the boundary layer: error drops from `-19.37%` ($\mathrm{Bi}_{\text{cell}} = 0.1$) to `-0.425%` ($\mathrm{Bi}_{\text{cell}} = 10$) and `-0.057%` ($\mathrm{Bi}_{\text{cell}} = 100$). Requiring $\mathrm{Bi}_{\text{cell}} \ge 10$ keeps LTNE error $< 0.5\%$.
4. **Darcy drag leakage (Brinkman slip layer):** Finite permeability $K$ lets shear penetrate by $\ell_B = \sqrt{K/\varepsilon}$, dropping wall shear by `-96.2%` and heat flux by `-43.0%` at $\sqrt{K}/H = 10^{-1}$; requiring $\sqrt{K}/H \le 10^{-3}$ ($\sqrt{K}/\Delta y \le 0.03$) keeps leakage error $< 0.02\%$.
5. **High-Mach normal-impact inviscid flux leakage (Mach 5 cylinder finding):** Across an impermeable interface face with normal bow-shock impact, `euler_porous` uses $\varepsilon_f = 0.5$ in the HLLC Riemann flux. Even with stiff Darcy drag and `InterfaceAwareSubcell` diffusive closure, inviscid Riemann dissipation across the $\varepsilon = 1 \to \varepsilon_{\min}$ jump drives both positivity failures (`NaN`) at sharp jumps (`NearestCell`, fine `Trilinear`) and $3\times$–$4\times$ spurious enthalpy absorption in surviving runs.

### Implemented Conservative Remedy
- **`VolumeAveragedConfig::impermeable_phi_threshold`** (`crates/peri_cfd/src/euler_porous.rs`): On interior faces straddling `φ = φ_imp` (`0.5`), reflects the gas-side normal velocity inside the Riemann solver (`F_ρ = 0`, `F_ρE = 0`, exact wall-reflection pressure `ε_gas p_* n̂` on the gas cell, decoupled `ε_sol p_sol n̂` on the solid cell) and seals non-periodic domain-boundary end-caps of impermeable solid slabs. Eliminates Mach 5 HLLC mass/enthalpy leakage and `NaN`s while preserving uniform-pressure/quiescent states and global energy conservation to machine round-off (`≤ 9.96e-16`).
- **`InterfaceDiffusiveClosure::InterfaceAwareSubcell`** (`crates/peri_cfd/src/viscous_porous.rs`): On faces straddling the $\phi = 0.5$ isosurface, reconstructs the volume-conserving subcell wall distance $d_{\text{eff}} / h = (\varepsilon_L + \varepsilon_R - 0.5).\text{clamp}(0.25, 1.5)$ with geometric interface-normal staircase projection $|n_{\text{axis}}| / (|n_x| + |n_y| + |n_z|)$ (bit-identical `1.0` on axis-aligned walls; removes the `√2–2×` staircase over-conduction bias on curved 2-D/3-D bodies), evaluates shear work at the solid-side velocity, unthrottles gas-side kernel-tail faces ($\chi_f = 1.0$), and reduces identically to $\chi_f = 0.5(\varepsilon_L + \varepsilon_R)$ in bulk porous media.
- **`InterfaceSharpeningConfig`** (`heat.rs`, `drag.rs`): Restricts and renormalizes each PD point's interphase momentum/heat stencil weights to solid-dominated cells ($\phi_c \ge 0.5$) whenever the stencil overlaps the solid interior, with overlap-safe point-implicit drag mass bound `m_min / α_p` (preventing corner-cell sign-flip blow-ups while preserving exact steady states and machine-precision conservation).
- **Steady-state diffusive preconditioning** (`viscous_porous.rs`): Exact per-face diffusive CFL plus diagonal point-implicit preconditioning on solid and interface-adjacent gas cells (`enable_solid_cell_precond = true`, off for time-accurate conservation runs).

## Required Resolution per Boundary-Layer Thickness

For wall-parallel laminar boundary layers with `InterfaceAwareSubcell` + `InterfaceSharpeningConfig(0.5)`, $\mathrm{Bi}_{\text{cell}} \ge 10$, and $\sqrt{K}/\Delta y \le 0.03$:
- **$\delta_T / \Delta y \ge 7$ cells** across the thermal boundary layer achieves $< 2\%$ wall heat-flux error vs. both Blasius–Pohlhausen (`+0.11%` at `L1`, `-0.58%` at `L2`) and sharp `IsothermalWall` (`+1.55%` at `L1`, `+1.33%` at `L2`) across `Trilinear` and `QuadraticBSpline`.
- **Couette ($N_y = 32$, $\Delta y / H = 1/32$):** `0.0125%` (`NearestCell`), `0.0160%` (`Trilinear`), `0.0161%` (`QuadraticBSpline`) — **80×–356×** lower error than the uncorrected baseline.

## Results Ledger (`mini-1` / `mini-2` `aarch64-apple-darwin` + `elizabeth-hpc` `x86_64`)

| Gate / Case | Measured Result | Pass Band | Status |
|---|---|---|---|
| **Global energy conservation** (closed box, explicit, all 3 kernels × baseline & remedy, `mini-2`) | `5.98e-16` – `9.96e-16` | `≤ 1e-13` | **PASS** |
| **Interphase conservation** (all finite `remedy_subcell` Couette / flat-plate / cylinder runs) | `0.00e0` – `2.20e-16` | `≤ 1e-13` | **PASS** |
| **Couette sharp `IsothermalWall` ref** ($N_y = 16, 32, 64$) | `8.67e-7`, `1.90e-6`, `4.34e-6` | `≤ 1e-3` | **PASS** |
| **Couette kernel sweep** ($N_y = 32$, remedy vs. baseline) | `NearestCell`: `-0.0125%` (vs `-4.44%`); `Trilinear`: `-0.0160%` (vs `+1.33%`); `QuadraticBSpline`: `-0.0161%` (vs `+1.28%`); `Harmonic`: `-75.86%` | `≤ 5%` | **PASS** |
| **Couette grid convergence** ($N_y = 16, 32, 64$, remedy, `mini-2`) | `NearestCell`: `-0.0256% → -0.0125% → -0.0086%`; `Trilinear`: `-0.0333% → -0.0160% → -0.0087%` (converged at `856.5k` steps, monotonic) | finest `≤ 2%` | **PASS** |
| **Flat plate `L1`, `L2`, `L3`** ($\delta_T/\Delta y = 7.1, 14.2, 21.3$, `Trilinear` remedy, `mini-2`) | `L1`: `+0.27%` vs BP / `+1.71%` vs sharp (`Nu_x` L2 `1.68%`); `L2`: `-0.40%` vs BP / `+1.51%` vs sharp (`Nu_x` L2 `0.60%`); `L3`: **`-0.42%` vs BP / `+1.36%` vs sharp** (`Nu_x` L2 `2.23%`, `360k` steps) | `≤ 10%` | **PASS** |
| **Mach 5 cylinder stagnation** ($R/\Delta x = 10, 16, 24$, `mini-1`/`mini-2`) | All `remedy_subcell` `NaN`s eliminated (`cons_err = 0.000e0`, `p_stag` within `0.02%–1.2%` of IBM); `C1` `q_stag = 2.98e6` (`-6.2%` vs `q_FR = 3.18e6`), `Q_span = 2.29e5` (vs IBM `1.07e5`); `C3` `q_stag = 4.60e6`, `Q_span = 3.21e5` vs IBM `2.73e6` / `1.71e5` (`+68.2%` / `+87.6%`, shock still relaxing at `0.31 R` vs Billig `0.47 R`) | `≤ 10%` vs IBM | **FAIL** (NaNs fixed; `C3` relaxation & shoulder over-heating remain) |

## Plots

![Compressible Couette interface diagnostics](plots/couette_diagnostics.png)

![Laminar flat-plate boundary-layer heat flux](plots/flat_plate_heatflux.png)

![Supersonic Mach 5 cylinder stagnation heat flux](plots/cylinder_stagnation_heatflux.png)

![Closed-domain global energy conservation](plots/energy_conservation.png)

## Reproducing

```bash
cargo build --release --example bench_f6_fraction_interface_heatflux
./examples/bench_f6_fraction_interface_heatflux/run_all.sh
uv run --with matplotlib --with numpy python3 examples/bench_f6_fraction_interface_heatflux/sweep.py --from-csv examples/bench_f6_fraction_interface_heatflux/results.csv
```

## Honest Weaknesses & Follow-Up

1. **Mach 5 cylinder `C3` relaxation & shoulder over-heating (`FAIL`):** Impermeable-face inviscid reflection + overlap-safe sharpened drag eliminated all `remedy_subcell` `NaN`s across `C1–C3` and all 3 kernels, matched stagnation pressure to `0.02%–1.2%`, and brought `C1` `q_stag` within `-6.2%` of Fay–Riddell (`2.98e6` vs `3.18e6`). However, `C3` (`120×72`) remained `+68.2%` (`q_stag`) / `+87.6%` (`Q_span`) above sharp IBM (`sweep.py` exits `FAIL`): (a) interface-adjacent gas cells throttled `C3` CFL so the bow shock had only reached `0.31 R` vs Billig `0.47 R` at `160k` steps (interface-gas diffusive preconditioning is now committed in `viscous_porous.rs` for the follow-up sweep), and (b) tangential staircase reflection along the `45°–90°` cylinder shoulder still over-heats `Q_span` relative to Lees/IBM.
2. **Constant-property gas:** Constant $\mu$ and $\mathrm{Pr} = 0.71$ are used throughout; variable-property Sutherland transport and conjugate `peri_thermal` solid conduction remain follow-ups.
