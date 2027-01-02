# `bench_f0_deformed_porous_block` — First Headline Coupled Compressible Gas ↔ Compressible Porous Peridynamic Solid

> **The gas is hotter than the inlet states (found 1 January 2027).** All recorded values are unchanged.
>
> - **Size.** The inlet states 300 K. In Gate 4 and in both animations the gas is at 340 to 379 K, in the recorded profiles
>   379 K for `highcomp_m013` two-way. In Gate 1 it reaches 488 K at the highest speed.
> - **Cause.** Both inlets used here, `SubsonicInflow` and `CharacteristicSubsonicInflow::velocity_relaxed`, fix density and
>   velocity and take the pressure from inside. Density and pressure then fix the temperature, and the stated one has no effect.
>   The gas is hotter than stated by the factor inlet pressure over outlet pressure. The mass flow is right.
> - **Gate 1 hardly depends on it:** its formula uses the gas temperature found in the block. The quoted density variation
>   would be smaller at 300 K.
> - **Gates 2 and 3** test the solid alone and the momentum balance, not the temperature.
> - **Gate 4 depends on it,** in its pressure drops and compactions. At 300 K and the same mass flow the pressure drop of
>   `highcomp_m013` would be about 21 to 22 instead of 25 to 27 kPa (estimate for Darcy flow, not a run), so the block would be pressed
>   less. One-way and two-way runs also differ a little in gas temperature (375 and 379 K), which adds to the difference
>   quoted between them. The limits on that difference and on the density variation would probably still be met; the grid ladder
>   has too little margin to say. Not run.
> - **Next.** An inlet that holds mass flow and temperature is in preparation in the flow library. Gate 4 and the
>   animations are to be repeated with it.

## Overview

This benchmark implements the **Rung F0 headline test** of `dev_couple_peri_cfd`: a highly porous, purely mechanical peridynamic solid block ($\phi_0 = 0.14$, porosity $\varepsilon_0 = 0.86$) clamped at its downstream face in a channel and deformed solely by compressible gas flow through it.

**Both phases are modeled as genuinely compressible (no incompressible or Boussinesq shortcut anywhere):**

- **Gas phase (`dev_field_efvm` + `peri_cfd::euler_porous`):** Full volume-averaged compressible Euler equations (`IdealGas::air()`, $\gamma = 1.4$, $R = 287.058\text{ J/(kg}\cdot\text{K)}$, $\mu = 1.85 \times 10^{-5}\text{ Pa}\cdot\text{s}$), 2nd-order intrinsic MUSCL (`VanAlbada` smooth TVD limiter) + HLLC + TVD-RK3 + point-implicit Darcy–Forchheimer drag, covering the entire channel domain. The porous solid enters the flow solver strictly through its conservatively deposited solid volume fraction $\phi = 1 - \varepsilon$.
- **Solid phase (`dev_soil_peri::peri_state`):** Compressible ordinary state-based linear peridynamic solid (LPS) with effective Young's modulus $E = 120\text{ kPa}$, Poisson's ratio $\nu = 0.20 < 0.5$ (finite bulk modulus $K = 66.67\text{ kPa}$, shear modulus $\mu = 50.0\text{ kPa}$, oedometric modulus $M_{\text{oed}} = 133.33\text{ kPa}$), bulk skeleton density $\rho_{\text{bulk}} = \phi_0 \rho_s = 210\text{ kg/m}^3$, inverse-length influence function, linear partial-volume quadrature, and variational directional surface correction.
- **Permeability & drag closure (`peri_cfd::drag::PermeabilityLaw::DaviesFibrous`):** Evaluated at the **local deformed solid volume fraction** $\phi = 1 - \varepsilon$:
  - Viscous permeability from **Davies (1952/1953)** (*The Separation of Airborne Dust and Particles*, Proc. Inst. Mech. Eng., Section B, Vol. 1B, No. 5, pp. 185–213), valid for random fibrous media over $\phi \in [0.006, 0.30]$:
    $$\frac{1}{K(\phi)} = \frac{64\,\phi^{3/2}(1 + 56\,\phi^3)}{d_f^2}, \qquad d_f = 50\,\mu\text{m}$$
  - Inertial Forchheimer resistance from **Ward (1964)** (*Turbulent Flow in Porous Media*, J. Hydraulics Div. ASCE, Vol. 90, No. HY5, pp. 1–12):
    $$\beta_F(\phi) = \frac{c_F}{\sqrt{K(\phi)}}, \qquad c_F = 0.01$$
  - Interphase exchange applies Darcy–Forchheimer drag + pressure-gradient force ($-V_p \nabla p$) on PD points and the exact equal-and-opposite drag sink on the gas via the discrete adjoint stencil.

## Animations (Gate-4 Two-Way Coupled Transient → Converged Steady State)

The animations below are rendered directly from the **Gate-4 `highcomp_m013` two-way coupled simulation** ($30\text{ mm} \times 10\text{ mm}$ 2-D channel, $72 \times 24$ CFD cells; $10\text{ mm} \times 10\text{ mm}$ porous PD block, $24 \times 24 \times 8$ periodic-$y,z$ LPS points + 3-layer clamped downstream collar, `QuadraticBSpline` B2 $C^1$ deposition, $u_{\text{in}} = 45\text{ m/s}$, $M_{\text{in}} = 0.13$, executed on `macos-arm64-a`, `arm64-apple-darwin`) at **true scale (`1.0×`, no exaggeration)**:

![Two-way 2-D coupled animation poster frame](plots/poster_frame.png)

- **Full transient-to-steady animation (1920×1080 H.264 MP4, 416 frames @ 15 fps = 27.7 s, 1.94 MB):** [`deformed_porous_block_2d.mp4`](deformed_porous_block_2d.mp4) — covers the complete coupled transient from $t = 0$ through convergence at step `14,000` ($t = 4.13\text{ ms}$) and a live flat steady plateau to step `17,000` ($t = 5.01\text{ ms}$), followed by a 5 s hold with a final-frame overlay comparing two-way vs one-way compaction and $\Delta p$ against the Gate 4 numbers. Colour bars are fixed globally across all frames, and the dashed undeformed block outline is computed directly from the free-point reference coordinates (`pd[free, 0:2] ± 0.5 dx_pd`) so its downstream edge aligns identically with the clamp interface at $x = 20\text{ mm}$.
- **Slow-motion zoomed volumetric-strain clip (1920×1080 H.264 MP4, 206 frames @ 10 fps = 20.6 s, 2.50 MB):** [`deformed_porous_block_zoom_strain.mp4`](deformed_porous_block_zoom_strain.mp4) — zoomed view on the porous block (`x ∈ [9.2, 22.0] mm`) showing the volumetric-strain field $\theta(x, y)$, live true-scale front displacement $\Delta L(t)$, undeformed reference outline, clamped collar, and live axial $\theta(x_{\text{def}})$ and $\phi(x_{\text{def}})$ profiles against the Gate 4 one-way and two-way steady curves.
- **Convergence criterion & steady-state verification:** Convergence is declared when, over 3 consecutive 500-step checks, the relative change in pressure drop satisfies $|\Delta p_k - \Delta p_{k-1}| / |\Delta p_k| < 2 \times 10^{-5}$, relative compaction change $< 2 \times 10^{-5}$, and peak free-point force residual $\max |F_{\text{free}}| / F_{\text{ext}} < 10^{-5}$. Met at step `14,000` ($t = 4.128\text{ ms}$); by step `17,000` ($t = 5.012\text{ ms}$) the residuals reach `rel Δp = 4.94e-7`, `rel comp = 1.43e-6`, `F_res = 1.51e-9`, yielding:
  - **2-D video two-way (`bc_alpha = 0.25`):** $\Delta p = 26.78528\text{ kPa}$, compaction $= 10.10247\%$, $\Delta\rho/\rho = 20.7831\%$, $\phi_{\max} = 0.17606$, $\theta_{\min} = -17.960\%$ (matching Gate 4 `highcomp_m013` two-way: `26.7855 kPa`, `10.1031%`, `20.7832%`, `0.17607`, `-17.961%`).
  - **2-D one-way baseline (`--one-way`, `bc_alpha = 0.25`):** $\Delta p = 25.15997\text{ kPa}$, compaction $= 9.65583\%$, $\Delta\rho/\rho = 19.7721\%$, $\theta_{\min} = -16.834\%$ (matching Gate 4 `highcomp_m013` one-way: `25.1600 kPa`, `9.6558%`, `19.7722%`, `-16.8344%`).
- **Characteristic non-reflecting BCs & diagnosis of the prior 50%-blockage oscillation:**
  - The earlier 12.6 s video (PR #6) simulated a 50%-blockage finite-height block in an *inviscid* 2-D Euler channel ($u_{\text{in}} = 50\text{ m/s}$, bypass $M_{\max} = 0.47$) with hard-reflective `SubsonicInflow` ($u'=0$, acoustic reflection $R = +1$) and `PressureOutlet` ($p'=0$, $R = -1$). Controlled diagnostics showed that even with a **100% rigid** solid (`--one-way`), centerline $\Delta p$ still oscillated between $-1.5$ and $+19.0\text{ kPa}$ and grew through step `14,500` ($t = 4.06\text{ ms}$): the open zero-drag bypass lanes support quarter-wave acoustic sloshing ($T_1 = 4 L_x / c_0 \approx 0.415\text{ ms}$) that locks into inviscid Kelvin–Helmholtz shear-layer shedding behind the 50%-blockage block, preventing convergence to a steady state.
  - The Gate-4 two-way video uses 1-D characteristic non-reflecting ghost-cell BCs (`CharacteristicSubsonicInflow` + `CharacteristicPressureOutlet`, $\alpha = 0.25$, reflection $|R| = \alpha$) together with near-critical solid velocity damping ($\gamma = 4500\text{ s}^{-1}$, which vanishes identically at $v = 0$). Both modifications leave the coupled steady state **strictly unchanged**: running with hard BCs ($\alpha = 1.0$) converges at the same step (`14,000`) to identical 7-digit values ($\Delta p = 26.78528\text{ kPa}$, compaction $= 10.10247\%$, $\Delta\rho/\rho = 20.7831\%$).
- **Snapshot I/O & regeneration:** binary frames (`cfd_NNNN.bin`, `pd_NNNN.bin`, `meta.json`, `timeseries.csv`) are written via the reusable [`peri_cfd::snapshot`](../../crates/peri_cfd/src/snapshot.rs) helper (`SnapshotSeriesWriter`, `CfdSlice2D`, `PdSlice2D`) and rendered by [`make_video.py`](make_video.py).

## Summary of All Four Gates

All release simulations were executed on **`macos-arm64-a`** and **`macos-arm64-b`** (`arm64-apple-darwin`) and verified with [`sweep.py`](sweep.py).

| Gate | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| **Gate 1:** Rigid block Re/Mach sweep (Davies fibrous, compressible gas) | Analytical (isothermal compressible Darcy–Forchheimer integral) | Max rel. $\Delta p$ err **`0.430%`** across $M_{\text{in}} \in [0.0057, 0.216]$, $\mathrm{Re}_K \in [0.032, 1.21]$; gas density variation up to **`37.96%`** (4 cases $> 10\%$); grid refinement `0.838% → 0.340% → 0.125%` | Max rel. err $\le 2.5\%$ and $\max(\Delta\rho/\rho) > 10\%$ | **PASS** |
| **Gate 2:** One-way clamped 1-D-like column ($\nu = 0.20$) | Analytical (linear-elasticity quadratic $u_x(x)$ & linear $\theta(x)$) | $\delta$-conv ($m=3$, $N_x=10,20,40$): $u_x$ L2 `11.56% → 5.45% → 2.33%` (order **`1.155`**), $\theta$ L2 `8.90% → 3.78% → 2.18%`; $m$-conv ($\delta/L=0.20$, $m=2,3,4$): step diff shrinks `3.0×` (`2.57% → 0.87%`); clamp reaction err **`6.07e-10`** | Finest L2 $\le 2.5\%$, $\delta$-order $\ge 0.85$, reaction err $\le 10^{-8}$, $m$-convergent | **PASS** |
| **Gate 3:** Global momentum conservation at coupled steady state ($u_{\text{in}} = 30\text{ m/s}$, $\Delta\rho/\rho = 12.1\%$, compaction $= 5.32\%$) | Discrete conservation (`Trilinear` $C^0$ vs `QuadraticBSpline` B2 $C^1$) | **B2 ($C^1$):** drag pair **`7.17e-15`**, gas flux **`1.24e-14`** (cell **`1.33e-6`**), clamp **`1.13e-13`**. **Trilinear ($C^0$):** drag pair **`6.53e-15`**, gas flux **`5.75e-15`** (cell **`2.91e-6`**), clamp **`9.87e-13`** | Drag pair $\le 10^{-13}$, clamp $\le 10^{-8}$, gas mom $\le 10^{-4}$ | **PASS** |
| **Gate 4:** Two-way coupled steady state vs one-way + grid/$\delta$ convergence | Coupled self-convergence + one-way contrast (`Trilinear` $C^0$ vs `QuadraticBSpline` B2 $C^1$) | **B2 ($C^1$):** high-compressibility ($M_{\text{in}}=0.13$, $\Delta\rho/\rho = 20.78\%$): $\Delta p$ **`+6.46%`** (`25.16 → 26.79 kPa`), compaction **`+4.63%`** (`9.66% → 10.10%`), $\phi_{\max} = 0.1761$, $\theta_{\min} = -17.96\%$, interior $\phi(x)$ ripple **`0.91%`** max / **`0.35%`** RMS (**`0`** interior dips; **`8.6×` max / `8.2×` RMS reduction** vs Trilinear **`7.77%`** / **`2.82%`**, `2` dips). Ladder ($u_{\text{in}}=40\text{ m/s}$, $N_{x,\text{pd}}=16,32,64$): $\Delta p$ `21.70 → 22.05 → 22.23 kPa` (`0.3565 → 0.1765 kPa`, `2.02×` drop); compaction `8.3135% → 8.2684% → 8.2235%` (`0.0451% → 0.0449%`, monotonic). **Trilinear ($C^0$):** also **PASS** ($\Delta p$ `+6.03%`, compaction `+4.15%`, monotonic ladder) | Two-way shift $\ge 2\%$, $\Delta\rho/\rho > 10\%$, monotonic step reduction in both $\Delta p$ and compaction (unrelaxed for both kernels) | **PASS** |

**Re-measured on 2026-12-26** on x86_64 Linux with soil `f3809d9`, dev_soil_peri `e5019b0`
and dev_field_efvm `8ce189dc`: all four gates pass and the coupled results agree with the
table to `4e-5`, so the committed data stay. One pass is very narrow. For B2, the
compaction steps of the grid ladder are `0.04495% → 0.04491%` (`0.04512% → 0.04494%` in the
committed data). The gate asks only that the second is smaller, so it does not show that
compaction converges at a useful rate; `Δp` does (`0.357 → 0.177 kPa`). The animation was not
made again.

## Plots

### Gate 1 — Rigid Block Compressible Re/Mach Sweep
![Gate 1 rigid Re/Mach sweep](plots/gate1_rigid_re_mach_sweep.png)

### Gate 2 — One-Way Clamped Column ($\delta$- and $m$-Convergence)
![Gate 2 one-way column convergence](plots/gate2_oneway_column_convergence.png)

### Gate 3 — Coupled Steady-State Global Momentum Balance
![Gate 3 global momentum balance](plots/gate3_global_momentum_balance.png)

### Gate 4 — Two-Way Coupled Compaction, Volumetric Strain, and Convergence
![Gate 4 two-way compaction](plots/gate4_twoway_compaction.png)

## Honest Weaknesses & Findings

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. Here `S` is about 0.01, so the agreement does not carry over to thin gas, tight bodies or coarse cells. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

1. **Limiter smoothness and steady-state convergence:** During development, the non-differentiable `MonotonizedCentral` TVD limiter stalled Gate 3's coupled steady-state residual in an $O(10^{-5})$ limit cycle (`clamp = 2.88e-5`); adding the smooth differentiable `IntrinsicLimiter::VanAlbada` (van Albada, van Leer & Roberts 1982) in `crates/peri_cfd/src/euler_porous.rs` drove all three Gate 3 conservation balances to floating-point round-off (`6.53e-15`, `9.87e-13`, `5.75e-15`).
2. **Deposition kernel comparison (`Trilinear` $C^0$ vs `QuadraticBSpline` B2 $C^1$):** Matching $N_{x,\text{cfd}} = 3 N_{x,\text{pd}}$ ($dx_{\text{pd}} = dx_{\text{cfd}}$ at rest, $dx_{\text{pd}} < dx_{\text{cfd}}$ under compaction) eliminates gross beat-frequency aliasing, but the piecewise-linear $C^0$ `Trilinear` kernel still exhibits a `7.77%` max (`2.82%` RMS, `2` non-monotonic dips) interior cell-boundary ripple in $\phi(x)$ near the compressed downstream face (`highcomp_m013`, Panel b). Switching to `DepositionKernel::QuadraticBSpline` (B2, $C^1$) cuts the interior ripple by **`8.6×` max / `8.2×` RMS** (`7.77% → 0.91%`, `2.82% → 0.35%`) with **`0` interior dips** (strictly monotonic $\phi(x)$ across all three profiled Gate 4 cases), tightens Gate 3's clamp reaction balance by `8.7×` (`9.87e-13 → 1.13e-13`), and passes every Gate 3 and Gate 4 band without relaxation. Note that B2's 3-cell support slightly widens the smooth physical transition layer at the porous-block faces by ~1 cell compared with Trilinear.
3. **Inviscid bypass wake unsteadiness vs full-channel Gate-4 steady state:** In an inviscid Euler channel with a finite-height (50%-blockage) porous block, high-speed bypass jets ($M_{\max} \approx 0.47$) create undamped Kelvin–Helmholtz shear layers that lock into the $T_1 = 4 L_x / c_0 \approx 0.42\text{ ms}$ quarter-wave acoustic mode between reflective inlet/outlet BCs (persisting even for a rigid block). Showing a genuine converged two-way steady state without artificial viscosity therefore uses the full-channel Gate-4 `highcomp_m013` geometry with 1-D characteristic non-reflecting BCs (`alpha = 0.25`), which matches the Gate 4 steady numbers to 6+ digits.
4. **Purely mechanical, small-to-moderate strain:** No heat transfer, no thermal expansion, no bond breakage/damage, and no mass source are included at Rung F0.

## Reproduction

```bash
# Run all 4 quantitative gates (Gates 3 & 4 run both --kernel trilinear and b2 by default)
cargo run --release --example bench_f0_deformed_porous_block -- --mode all --kernel both > examples/bench_f0_deformed_porous_block/results.csv

# Verify pass bands and regenerate plots
uv run --with matplotlib --with numpy python examples/bench_f0_deformed_porous_block/sweep.py

# Run Gate-4 2-D transient-to-steady video simulation and render both 1080p MP4s + poster frame
cargo run --release --example bench_f0_deformed_porous_block -- --mode video --kernel b2 --bc-alpha 0.25 --stride 50 --frames-dir examples/bench_f0_deformed_porous_block/frames
uv run --with imageio-ffmpeg --with matplotlib --with numpy python examples/bench_f0_deformed_porous_block/make_video.py
```
