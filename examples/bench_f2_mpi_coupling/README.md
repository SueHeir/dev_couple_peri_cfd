# `bench_f2_mpi_coupling` — 1/2/4-Rank MPI Decomposition Invariance Gate

**Rung:** F2 (MPI Coupling Invariance) · **Evidence tier:** Numerical verification (multi-rank MPI decomposition invariance, force symmetry, and analytical porous-slab pressure drop)

## What it verifies

Exercises the full `grass_multi` coupling seam (`couple_peri_cfd_momentum`) with
MPI-routed cross-rank exchange (`feature = "mpi-routing"` in
`crates/peri_cfd/src/seam.rs`) across serial (no MPI feature) and live OpenMPI
runs at `1`, `2`, and `4` ranks (`mpirun --oversubscribe -np {1,2,4}`), with PD
points intentionally partitioned unevenly across ranks so point ownership does
not align with CFD subdomain boundaries:

1. **Gate 1 — Coupled porous-slab pressure drop & static load balance (`SLAB`, `PROFILE`):**
   Steady compressible Darcy–Forchheimer flow through a 2-D porous slab
   (`64 × 4 × 1`; `φ = 0.20`, `ε = 0.80`, `KozenyCarman` with viscous +
   Forchheimer resistance, `Hllc` + `VanAlbada` MUSCL + `TVD-RK3` +
   `PointImplicit` drag, 1500 coupled steps) across both `Trilinear` (B1) and
   `QuadraticBSpline` (B2) kernels on decompositions `1×1×1`, `2×1×1`, and
   `4×1×1` (cutting right through both slab faces and the slab midpoint).
   Verifies pressure drop `Δp` vs. the exact compressible Darcy–Forchheimer
   integral, static load balance `F_total / (Δp · A)`, interphase drag force
   symmetry, and rank invariance of `Δp`, `F_drag`, `F_pgrad`, and the axial
   pressure profile `p(x)` against serial.
2. **Gate 2 — 50-step two-way moving-point force symmetry & momentum invariance (`MOM_SYM`, `TRAJ`):**
   Closed `SlipWall` 2-D box (`32 × 8 × 1`; `1×1×1`, `2×1×1`, `4×1×1`) with
   moving PD points, spatially varying per-point permeability laws (`Constant`,
   `KozenyCarman`, `Ergun`), and `TVD-RK3` (`Trilinear` and `QuadraticBSpline`).
   Verifies exact drag exchange-pair symmetry
   `Σ_c V_c S_mom,c + Σ_p F_drag,p = 0` at every step and rank invariance of
   `P_gas(t)`, `P_solid(t)`, `F_drag(t)`, and `F_pgrad(t)` against serial.

Companion multi-rank integration test
`crates/peri_cfd/tests/f2_mpi_coupled_exchange.rs` additionally verifies all
five MPI-routed operations (solid-fraction deposition, adjoint gas-state
interpolation, explicit & point-implicit Darcy–Forchheimer drag + `-V ∇p`, LTNE
heat exchange, and point mass/energy sources) on 1, 2, and 4 ranks (`1×1×1`,
`2×1×1`, `2×2×1`) against a serial oracle.

## Results & Pass Band

Executed in `--release` mode on **`Elizabeths-Mac-Mini-2`** (`arm64-apple-darwin`, OpenMPI 5.0.11):

| Metric | Measured (`Trilinear` / `B2`, 1/2/4 ranks) | Pass band | Status |
|---|---|---|---|
| Slab `Δp` vs. analytic compressible Darcy–Forchheimer | `0.803%` (`Trilinear`), `1.962%` (`B2`) | `≤ 3.0%` | **PASS** |
| Slab static pressure load balance `\|F_total / (Δp · A) - 1\|` | `0.062%` (`Trilinear`), `0.046%` (`B2`) | `≤ 3.0%` | **PASS** |
| Interphase drag force symmetry `\|Σ_c V_c S_mom,c + Σ_p F_drag,p\| / \|Σ_p F_drag,p\|` | `9.10e-16 – 6.40e-15` (all ranks & gates) | `≤ 1e-13` | **PASS** |
| Slab rank invariance vs. serial (`Δp`, `F_drag`, `F_pgrad`, `max_x \|Δp(x)\| / Δp`) | `0.000e+00` (1, 2, and 4 ranks) | `≤ 1e-11` | **PASS** |
| 50-step coupled trajectory rank invariance (`P_gas`, `P_solid`, `F_drag`, `F_pgrad`) | `0.000e+00` (1, 2, and 4 ranks) | `≤ 1e-11` | **PASS** |

## Run & regenerate plots

```bash
# Run serial + 1/2/4-rank MPI sweep and regenerate plots:
python3 examples/bench_f2_mpi_coupling/sweep.py

# Or regenerate plots from committed results.csv:
python3 examples/bench_f2_mpi_coupling/sweep.py --from-csv examples/bench_f2_mpi_coupling/results.csv
```

## Plots

![Coupled porous-slab pressure profile and 1/2/4-rank invariance vs serial](plots/mpi_pressure_drop_invariance.png)

![50-step coupled trajectory and interphase drag force symmetry across 1/2/4 ranks](plots/mpi_force_symmetry_invariance.png)

## Honest read

Verifies exact multi-rank decomposition invariance and interphase force symmetry
on uniform Cartesian meshes under SPMD `grass_multi` coupling with OpenMPI
(`1×1×1`, `2×1×1`, `4×1×1` in the benchmark driver and `2×2×1` in the
companion 5-operation integration test). Periodic CFD boundary wrapping across
MPI ranks is deferred in `cfd_boundary` (serial-only), so Gate 2 uses a closed
`SlipWall` domain; the cross-rank exchange currently uses `O(N_global)` SoA
all-gather/all-reduce over `CommBackend` rather than bounding-box-filtered
neighborhood routing, which is exact and allocation-free for moderate rank
counts (`P ≤ 16`) and can be specialized to sparse halo routing at high core
counts without changing the public API.
