# `bench_f1_freestream_preservation` — Well-Balanced `p ∇ε` Free-Stream Preservation

**Rung:** F1 (Gate 2) · **Evidence tier:** Numerical verification (well-balancing)

## Governing equations and `p ∇ε` discretization

For a gas phase occupying void fraction `ε(x) = 1 - φ(x)` in a stationary porous
solid (Rung F1, zero interphase drag/heat), the volume-averaged compressible
Euler equations are:

```text
  ∂(ε ρ)/∂t     + ∇·(ε ρ u)             = 0
  ∂(ε ρ u)/∂t   + ∇·(ε ρ u ⊗ u + ε p I) = p ∇ε
  ∂(ε ρ E)/∂t   + ∇·(ε (ρ E + p) u)     = 0
```

`CfdState.u` stores the volume-averaged conserved vector
`U_ε = (ε ρ, ε ρ u, ε ρ v, ε ρ w, ε ρ E)`; intrinsic states are `U_intr = U_ε / ε`.
At each face `f` separating `owner` and `other` with outward unit normal `n̂_f`
and area `A_f`, the face void fraction is `ε_f = 0.5 (ε_owner + ε_other)` and
the numerical flux is evaluated on **intrinsic** states:

```text
  F_{ε,f} = ε_f · F_num(U_intr,L, U_intr,R; n̂_f)
```

MUSCL reconstruction is performed on `U_intr` (never `U_ε`), so a uniform
intrinsic state `(ρ_∞, u_∞, p_∞)` has zero slopes everywhere and `U_L = U_R = U_∞`.
The nozzle source term `p ∇ε` in cell `c` uses the **exact same** face `ε_f`:

```text
  (∇_h ε)_c = (1 / V_c) Σ_{f ∈ ∂c} ε_f n̂_f A_f
  S_nozzle,c = (0, p_c (∇_h ε)_c, 0)
```

Consequently, for uniform pressure `p_c = p_∞`, the pressure flux divergence
`-(1/V_c) Σ_f ε_f p_∞ n̂_f A_f` cancels `+p_∞ (∇_h ε)_c` **term-by-term to
machine round-off** for any `ε(x)` — including discontinuous porous blocks.

## What it verifies

1. **Quiescent sharp 2-D porous block** (`u_∞ = 0`, `ε = 0.70` in `[0.25, 0.75]²`,
   `1.0` outside) on `N ∈ {16, 32, 64}` for 100 RK3 steps, both 1st-order and
   2nd-order MUSCL(MC).
2. **Uniform flow parallel to a sharp porous slab** (`u_∞ = 50 m/s`, `ε = 0.75`
   for `0.25 ≤ y ≤ 0.75`, `1.0` outside — `u_∞ · ∇ε = 0` with discontinuous
   transverse `∇ε ≠ 0`) on `N ∈ {16, 32, 64}` for 100 RK3 steps, both orders.
3. **Uniform flow through a uniform porous medium** (`u_∞ = 50 m/s`, `ε = 0.86`
   everywhere).
4. **Negative controls** (`enable_nozzle_term = false`) on both the quiescent
   block and parallel slab, proving that omitting `p ∇ε` destroys the free
   stream (`|Δp|/p_0 > 0.33`).
5. **Companion quasi-1D normal-flow nozzle diagnostic**: supersonic `M = 2` flow
   normal to a smooth 1-D porous bump (`u_∞ · ∇ε ≠ 0`), documenting that the
   exact volume-averaged Euler solution is **not** constant inside a normal
   constriction — it acts as a quasi-1D variable-area nozzle (`A(x) = ε(x)`)
   conserving mass flux `ε ρ u`, total enthalpy `h_0`, and entropy `p / ρ^γ`,
   and returning to the free stream downstream.

## Pass band

| Metric | Gate |
|---|---|
| Positive free-stream cases: max `|ρ - ρ_0|/ρ_0` and `|p - p_0|/p_0` | `≤ 1e-12` |
| Positive free-stream cases: max `|u - u_∞|` | `≤ 1e-10 m/s` |
| Negative controls (no `p ∇ε`): max `|p - p_0|/p_0` | `≥ 1e-2` (must fail) |

## Run & regenerate plots

```bash
cargo run --release --example bench_f1_freestream_preservation > examples/bench_f1_freestream_preservation/results.csv
python3 examples/bench_f1_freestream_preservation/sweep.py --from-csv examples/bench_f1_freestream_preservation/results.csv
```

## Plots

![Free-stream preservation vs negative control](plots/freestream_preservation.png)

![Quasi-1D normal-flow nozzle diagnostic](plots/quasi1d_nozzle_diagnostic.png)

## Honest read

Exact round-off free-stream preservation is a necessary well-balancing check for
the `p ∇ε` discretization, not a test of transient wave accuracy (see
`bench_f1_porous_euler_mms`) or interphase drag (Rung F2). For moving solids
(`∂ε/∂t ≠ 0`), the compaction work term `-p ∂ε/∂t` in the energy equation is
deferred to Rung F4.
