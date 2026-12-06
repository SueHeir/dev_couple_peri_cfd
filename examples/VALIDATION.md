# dev_couple_peri_cfd Scientific Validation

This document is restricted to physical/scientific validation and cross-code
comparisons for the volume-fraction peridynamics ↔ compressible CFD coupling.
Each benchmark added here compares a coupled simulation against an analytical
physical solution, an experimental or empirical reference, or an independent
solver.

Numerical verification — volume conservation, MPI decomposition invariance,
adjoint interpolation accuracy, free-stream preservation (`p ∇ε` well-balancing),
and Method of Manufactured Solutions (MMS) order-of-accuracy gates — is tracked
separately in [`VERIFICATION.md`](VERIFICATION.md).

## Evidence tiers (DIRT standard)

1. **Analytical** — closed-form physical solution of the governing PDE/ODE.
2. **Cross-code** — agreement with an independent solver under a shared closure.
3. **Empirical / law / qualitative** — correlation, scaling exponent, or trend.

## Status along the coupling ladder

| Rung | Scope | Validation status |
|---|---|---|
| F1 | Conservative solid-volume deposition, adjoint gas interpolation, `grass_multi` host, well-balanced volume-averaged Euler (`p ∇ε`) | Numerical verification only — all 3 gates **PASS** in [`VERIFICATION.md`](VERIFICATION.md) |
| F2 | Darcy–Forchheimer momentum exchange (porous-slab pressure drop vs. analytic over Re sweep; momentum conservation) | Pending |
| F3 | Two-temperature heat exchange + solid conduction (equilibration ODE; steady throughflow slab) | Pending |
| F4 | Two-way deforming porous solid compacting under compressible flow (horizon / `m` / grid convergence) | Pending |
| F5 | Mass source from solid decomposition (global mass/energy conservation) | Pending |
| F6 | High-speed compressible flow over a porous plug (impermeable stagnation limit) | Pending |

**Honest read:** Rung F1 establishes that the coupling seam and volume-averaged
Euler operator are conservative, well-balanced, and formally 2nd-order accurate.
It does **not** validate interphase drag, heat transfer, or coupled solid
compaction against physical experiments or analytical porous-media flow laws;
those belong to Rungs F2–F6.
