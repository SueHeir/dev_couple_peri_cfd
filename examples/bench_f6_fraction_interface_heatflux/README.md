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
- **`InterfaceDiffusiveClosure::InterfaceAwareSubcell`** (`crates/peri_cfd/src/viscous_porous.rs`): On faces straddling the $\phi = 0.5$ isosurface, reconstructs the exact volume-conserving 1-D subcell wall distance $d_{\text{eff}} / h = (\varepsilon_L + \varepsilon_R - 0.5).\text{clamp}(0.25, 1.5)$ (giving $\chi_f = h / d_{\text{eff}} = 2.0$ for any face-aligned sharp or symmetric-kernel wall), evaluates shear work at the solid-side velocity, unthrottles gas-side kernel-tail faces ($\chi_f = 1.0$), and reduces identically to $\chi_f = 0.5(\varepsilon_L + \varepsilon_R)$ in bulk porous media ($\phi < 0.5$ everywhere).
- **`InterfaceSharpeningConfig`** (wired into `heat.rs` and `drag.rs`): Restricts and renormalizes each PD point's interphase momentum/heat stencil weights to solid-dominated cells ($\phi_c \ge 0.5$) whenever the stencil overlaps the solid interior, preserving $\sum_c \tilde{w}_{p,c} = 1$ identically (machine-precision conservation) and falling back to unmodified adjoint weights for porous solids ($\phi < 0.5$).

## Required Resolution per Boundary-Layer Thickness

For wall-parallel laminar boundary layers with `InterfaceAwareSubcell` + `InterfaceSharpeningConfig(0.5)`, $\mathrm{Bi}_{\text{cell}} \ge 10$, and $\sqrt{K}/\Delta y \le 0.03$:
- **$\delta_T / \Delta y \ge 7$ cells** across the thermal boundary layer achieves $< 2\%$ wall heat-flux error vs. both Blasius–Pohlhausen (`+0.11%` at `L1`, `-0.58%` at `L2`) and sharp `IsothermalWall` (`+1.55%` at `L1`, `+1.33%` at `L2`) across `Trilinear` and `QuadraticBSpline`.
- **Couette ($N_y = 32$, $\Delta y / H = 1/32$):** `0.0125%` (`NearestCell`), `0.0160%` (`Trilinear`), `0.0161%` (`QuadraticBSpline`) — **80×–356×** lower error than the uncorrected baseline.

## Results Ledger (`elizabeth-hpc`, `x86_64-unknown-linux-gnu`)

*Execution host note: both Mac minis (`mini-1` and `mini-2`) returned exit 255 (`rsync: write: No space left on device`), so all sweeps were executed via the sanctioned `qsub` fallback on `elizabeth-hpc` (`x86_64`).*

| Gate / Case | Measured Result | Pass Band | Status |
|---|---|---|---|
| **Global energy conservation** (closed box, explicit, all 3 kernels × baseline & remedy) | `5.98e-16` – `1.20e-15` | `≤ 1e-13` | **PASS** |
| **Interphase conservation** (all finite steady Couette / flat-plate / cylinder runs) | `0.00e0` – `6.35e-16` | `≤ 1e-13` | **PASS** |
| **Couette sharp `IsothermalWall` ref** ($N_y = 16, 32, 64$) | `8.67e-7`, `1.90e-6`, `4.34e-6` | `≤ 1e-3` | **PASS** |
| **Couette kernel sweep** ($N_y = 32$, remedy vs. baseline) | `NearestCell`: `-0.0125%` (vs `-4.44%`); `Trilinear`: `-0.0160%` (vs `+1.33%`); `QuadraticBSpline`: `-0.0161%` (vs `+1.28%`); `Harmonic`: `-75.86%` | `≤ 5%` | **PASS** |
| **Couette grid convergence** ($N_y = 16, 32, 64$, `Trilinear` remedy) | `-0.033%`, `-0.016%`, `-0.179%` | finest `≤ 2%` | **PASS** |
| **Flat plate `L1` & `L2`** ($\delta_T/\Delta y = 7.1, 14.2$, `Trilinear`/`QuadraticBSpline` remedy) | `L1`: `+0.11%` vs BP / `+1.55%` vs sharp (`Nu_x` L2 `1.58%` vs `7.32%` base); `L2`: `-0.58%` vs BP / `+1.33%` vs sharp (`Nu_x` L2 `2.15%`) | `≤ 10%` | **PASS** |
| **Flat plate `L3`** ($\delta_T/\Delta y = 21.3$, `Trilinear` remedy) | `+7.08%` vs BP (PASS), `+10.18%` vs sharp (`max_steps=120,000` explicit step cap before full solid-cell pressure relaxation) | `≤ 10%` | **FAIL** (step-cap limited) |
| **Mach 5 cylinder stagnation** ($R/\Delta x = 10, 16, 24$) | Sharp IBM converges (`q_stag`: `1.30e6 → 1.97e6 → 2.55e6` vs `q_FR = 3.18e6`); fraction-defined cylinder hits `NaN` on sharp jumps (`C3`, `NearestCell`) and over-heats `3×–4×` (`Q_span = 6.26e5` vs IBM `1.50e5`) due to inviscid HLLC enthalpy leakage across `ε_f = 0.5` | `≤ 10%` | **FAIL** (root cause diagnosed) |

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

1. **High-Mach normal-impact stagnation heating (`FAIL`):** At a Mach 5 bow shock impinging normally on an impermeable fraction-defined cylinder, volume-averaged HLLC with $\varepsilon_f = 0.5$ leaks inviscid mass/enthalpy into solid cells, causing positivity blow-ups on sharp jumps and $3\times$–$4\times$ over-heating. Closing this requires an impermeable-face inviscid reflection (zero normal mass/enthalpy flux on faces straddling $\phi = 0.5$ in the impermeable limit) coupled with `InterfaceAwareSubcell` diffusive conduction.
2. **Flat-plate `L3` explicit step cap:** Explicit RK3 with solid-cell local capacitance scaling `s_cap ~ ε_min` slows pressure equilibration inside solid cells on fine grids, causing `L3` (`144×72`) to stop at `120,000` steps (`+10.18%` vs sharp wall). Raising the step budget or using dual-time / implicit pseudo-time stepping will close `L3` cleanly.
3. **Constant-property gas:** Constant $\mu$ and $\mathrm{Pr} = 0.71$ are used throughout; variable-property Sutherland transport and conjugate `peri_thermal` solid conduction remain follow-ups.
