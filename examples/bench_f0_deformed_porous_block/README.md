# `bench_f0_deformed_porous_block` — First Headline Coupled Compressible Gas ↔ Compressible Porous Peridynamic Solid

## Overview

This benchmark implements the **Rung F0 headline test** of `dev_couple_peri_cfd`: a highly porous, purely mechanical peridynamic solid block ($\phi_0 = 0.14$, porosity $\varepsilon_0 = 0.86$) clamped at its downstream face in a channel and deformed solely by compressible gas flow through it.

**Both phases are modeled as genuinely compressible (no incompressible or Boussinesq shortcut anywhere):**

- **Gas phase (`dev_field_efvm` + `peri_cfd::euler_porous`):** Full volume-averaged compressible Euler equations (`IdealGas::air()`, $\gamma = 1.4$, $R = 287.058\text{ J/(kg}\cdot\text{K)}$, $\mu = 1.85 \times 10^{-5}\text{ Pa}\cdot\text{s}$), 2nd-order intrinsic MUSCL (`MonotonizedCentral`) + HLLC + TVD-RK3, covering the entire channel domain. The porous solid enters the flow solver strictly through its conservatively deposited solid volume fraction $\phi = 1 - \varepsilon$.
- **Solid phase (`dev_soil_peri::peri_state`):** Compressible ordinary state-based linear peridynamic solid (LPS) with effective Young's modulus $E = 120\text{ kPa}$, Poisson's ratio $\nu = 0.20 < 0.5$ (finite bulk modulus $K = 66.67\text{ kPa}$, shear modulus $\mu = 50.0\text{ kPa}$, oedometric modulus $M_{\text{oed}} = 133.33\text{ kPa}$), bulk skeleton density $\rho_{\text{bulk}} = \phi_0 \rho_s = 210\text{ kg/m}^3$, inverse-length influence function, linear partial-volume quadrature, and variational directional surface correction.
- **Permeability & drag closure (`peri_cfd::drag::PermeabilityLaw::DaviesFibrous`):** Evaluated at the **local deformed solid volume fraction** $\phi = 1 - \varepsilon$:
  - Viscous permeability from **Davies (1952/1953)** (*The Separation of Airborne Dust and Particles*, Proc. Inst. Mech. Eng., Section B, Vol. 1B, No. 5, pp. 185–213), valid for random fibrous media over $\phi \in [0.006, 0.30]$:
    $$\frac{1}{K(\phi)} = \frac{64\,\phi^{3/2}(1 + 56\,\phi^3)}{d_f^2}, \qquad d_f = 50\,\mu\text{m}$$
  - Inertial Forchheimer resistance from **Ward (1964)** (*Turbulent Flow in Porous Media*, J. Hydraulics Div. ASCE, Vol. 90, No. HY5, pp. 1–12):
    $$\beta_F(\phi) = \frac{c_F}{\sqrt{K(\phi)}}, \qquad c_F = 0.01$$
  - Interphase exchange applies Darcy–Forchheimer drag + pressure-gradient force ($-V_p \nabla p$) on PD points and the exact equal-and-opposite drag sink on the gas via the discrete adjoint stencil.

## Animation (2-D Two-Way Coupled Transient → Converged State)

A 2-D channel ($36\text{ mm} \times 20\text{ mm}$, $90 \times 50$ CFD cells) with a finite-height porous PD block ($10\text{ mm} \times 10\text{ mm}$, $20 \times 20 \times 8$ periodic-$z$ LPS points + clamped downstream collar) at $u_{\text{in}} = 50\text{ m/s}$ ($M_{\text{in}} = 0.144$) shows compressible gas flowing **through and around** the block while compacting the porous skeleton at **true scale (`1.0×`, no exaggeration)**:

![Two-way 2-D coupled animation poster frame](plots/poster_frame.png)

- **Video (1080p H.264 MP4, 151 frames @ 12 fps = 12.6 s, 2.72 MB):** [`deformed_porous_block_2d.mp4`](deformed_porous_block_2d.mp4)
- **Regeneration script:** [`make_video.py`](make_video.py) (regenerates MP4 and `plots/poster_frame.png` directly from saved binary simulation snapshots).

## Summary of All Four Gates

All release simulations were executed on **`Elizabeths-Mac-Mini`** and **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`) and verified with [`sweep.py`](sweep.py).

| Gate | Evidence tier | Measured result | Pass band | Status |
|---|---|---|---|---|
| **Gate 1:** Rigid block Re/Mach sweep (Davies fibrous, compressible gas) | Analytical (isothermal compressible Darcy–Forchheimer integral) | Max rel. $\Delta p$ err **`0.461%`** across $M_{\text{in}} \in [0.0058, 0.216]$, $\mathrm{Re}_K \in [0.032, 1.21]$; gas density variation up to **`37.94%`** (4 cases $> 10\%$); grid refinement `0.81% → 0.36% → 0.16%` | Max rel. err $\le 2.5\%$ and $\max(\Delta\rho/\rho) > 10\%$ | **PASS** |
| **Gate 2:** One-way clamped 1-D-like column ($\nu = 0.20$) | Analytical (linear-elasticity quadratic $u_x(x)$ & linear $\theta(x)$) | $\delta$-conv ($m=3$, $N_x=10,20,40$): $u_x$ L2 `11.56% → 5.45% → 2.33%` (order **`1.155`**), $\theta$ L2 `8.90% → 3.78% → 2.18%`; $m$-conv ($\delta/L=0.20$, $m=2,3,4$): step diff shrinks `3.0×` (`2.57% → 0.87%`); clamp reaction err **`6.07e-10`** | Finest L2 $\le 2.5\%$, $\delta$-order $\ge 0.85$, reaction err $\le 10^{-8}$, $m$-convergent | **PASS** |
| **Gate 3:** Global momentum conservation at coupled steady state ($u_{\text{in}} = 30\text{ m/s}$, $\Delta\rho/\rho = 12.4\%$, compaction $= 5.43\%$) | Discrete conservation | Drag pair (PD vs CFD): **`4.14e-15`**; gas momentum deficit vs $F_{\text{fluid}}$: **`4.29e-5`** (HLLC face) / **`1.53e-5`** (cell); clamp reaction vs $F_{\text{fluid}}$: **`2.88e-5`** | Drag pair $\le 10^{-13}$, clamp $\le 10^{-8}$, gas mom $\le 10^{-4}$ | **FAIL** (clamp residual $2.88\times 10^{-5} > 10^{-8}$; drag pair and gas deficit pass) |
| **Gate 4:** Two-way coupled steady state vs one-way + grid/$\delta$ convergence | Coupled self-convergence + one-way contrast | High-compressibility ($M_{\text{in}}=0.13$, $\Delta\rho/\rho = 21.1\%$): $\Delta p$ **`+6.59%`** (`25.54 → 27.23 kPa`), compaction **`+4.53%`** (`9.80% → 10.25%`), $\phi_{\max} = 0.185$, $\theta_{\min} = -18.2\%$. Ladder ($u_{\text{in}}=40\text{ m/s}$, $N_{x,\text{pd}}=12,24,48$): $\Delta p$ `22.01 → 22.36 → 22.44 kPa` (`4.2×` step drop); compaction `8.46% → 8.44% → 8.34%` (`0.019% → 0.102%`) | Two-way shift $\ge 2\%$, $\Delta\rho/\rho > 10\%$, monotonic step reduction in both $\Delta p$ and compaction | **FAIL** (non-monotonic compaction step difference due to $dx_{\text{pd}} = \frac{4}{3} dx_{\text{cfd}}$ deposition aliasing; $\Delta p$ and one-way compaction converge monotonically) |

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

1. **Gate 3 clamp-reaction residual (`2.88e-5` vs `1e-8` gate):** While the discrete drag exchange pair (`4.14e-15`) and static-load clamp reaction in Gate 2 (`6.07e-10`) hold to round-off/solver precision, the fully coupled 1-D steady-state run exhibits a persistent $O(10^{-5})$ acoustic–elastic limit-cycle ripple from reflecting `SubsonicInflow`/`PressureOutlet` boundaries interacting with the $C^0$-slope piecewise-linear `Trilinear` deposition kernel. Non-reflecting (characteristic) CFD BCs and a $C^1$ B-spline (quadratic) deposition kernel are natural follow-ups.
2. **Gate 4 deposition aliasing (`dx_pd = 4/3 dx_cfd`):** Panel (b) of Gate 4 shows a beat-frequency sawtooth in deposited $\phi(x)$ because the 1-D coupled cases used $N_{x,\text{cfd}} = 4 N_{x,\text{pd}}$ over $L_x = 3 L_b$ ($dx_{\text{pd}} > dx_{\text{cfd}}$). Ensuring $dx_{\text{pd}} \le dx_{\text{cfd}}$ (or a smoother $C^1$ deposition kernel) eliminates this aliasing and restores strictly monotonic two-way compaction convergence.
3. **2-D animation wake unsteadiness:** In the 2-D finite-height block video ($50\%$ channel blockage, $M_{\text{in}} = 0.144$, peak bypass $M_{\max} = 0.47$), inviscid compressible Euler flow produces natural wake/acoustic shedding behind the porous block, so centerline $\Delta p$ oscillates around its mean while block compaction settles near $4.5\%$ ($\phi_{\max} \approx 0.21$, $\theta_{\min} \approx -7.6\%$).
4. **Purely mechanical, small-to-moderate strain:** No heat transfer, no thermal expansion, no bond breakage/damage, and no mass source are included at Rung F0.

## Reproduction

```bash
# Run all 4 quantitative gates (or split --mode gate1|gate2|gate3|gate4)
cargo run --release --example bench_f0_deformed_porous_block -- --mode all > examples/bench_f0_deformed_porous_block/results.csv

# Verify pass bands and regenerate plots
uv run --with matplotlib --with numpy python examples/bench_f0_deformed_porous_block/sweep.py

# Run 2-D transient-to-steady video simulation and render 1080p MP4 + poster frame
cargo run --release --example bench_f0_deformed_porous_block -- --mode video --frames-dir examples/bench_f0_deformed_porous_block/frames
uv run --with imageio-ffmpeg --with matplotlib --with numpy python examples/bench_f0_deformed_porous_block/make_video.py
```
