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

Executed in `--release` mode on **`macos-arm64-a`** / **`macos-arm64-b`** (`arm64-apple-darwin`, OpenMPI 5.0.11):

| Metric | Measured (`Trilinear` / `B2`, 1/2/4 ranks) | Pass band | Status |
|---|---|---|---|
| Slab `Δp` vs. analytic compressible Darcy–Forchheimer | `0.803%` (`Trilinear`), `1.962%` (`B2`) | `≤ 3.0%` | **PASS** |
| Slab static pressure load balance `\|F_total / (Δp · A) - 1\|` | `0.062%` (`Trilinear`), `0.046%` (`B2`) | `≤ 3.0%` | **PASS** |
| Interphase drag force symmetry `\|Σ_c V_c S_mom,c + Σ_p F_drag,p\| / \|Σ_p F_drag,p\|` | `6.50e-16 – 6.40e-15` (all ranks & gates) | `≤ 1e-13` | **PASS** |
| Slab rank invariance vs. serial (`Δp`, `F_drag`, `F_pgrad`, `max_x \|Δp(x)\| / Δp`) | `0.000e+00` (1, 2, and 4 ranks) | `≤ 1e-11` | **PASS** |
| 50-step coupled trajectory rank invariance (`P_gas`, `P_solid`, `F_drag`, `F_pgrad`) | `0.000e+00` (1, 2, and 4 ranks) | `≤ 1e-11` | **PASS** |

### 1/2/4/8-Rank Neighborhood Halo Scaling Check (`--scaling`)

Measured on **`macos-arm64-b`** (`arm64-apple-darwin`, Apple M6: 2 Super + 4 Performance + 6 Efficiency cores, OpenMPI 5.0.11) on a `64×32×32` uniform mesh with `N_global = 65,536` spatially co-located PD points (`QuadraticBSpline` B2 kernel, `PointImplicit` drag, 50 full `deposit + drag + interpolate` steps after 5 warmup steps):

| Ranks | Decomposition | Max routed pts / rank | Remote halo pts / rank | Routed / `N_global` | Wall time / step [ms] | Speedup | `vol_err` | `pair_err` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `1×1×1` | 65,536 | 0 | `100.00%` | 61.461 | `1.00×` | `0.000e+00` | `3.45e-14` |
| 2 | `2×1×1` | 33,792 | 1,024 | `51.56%` | 32.913 | `1.87×` | `0.000e+00` | `2.32e-14` |
| 4 | `2×2×1` | 17,952 | 1,568 | `27.39%` | 21.822 | `2.82×` | `0.000e+00` | `1.54e-14` |
| 8 | `2×2×2` | 9,537 | 1,345 | `14.55%` | 22.527 | `2.73×` | `0.000e+00` | `5.05e-15` |

## Run & regenerate plots

```bash
# Run serial + 1/2/4-rank MPI sweep and regenerate plots:
python3 examples/bench_f2_mpi_coupling/sweep.py

# Run 1/2/4/8-rank neighborhood halo scaling check:
cargo build --release --features mpi-routing --example bench_f2_mpi_coupling
for np in 1 2 4 8; do
  mpirun -np $np target/release/examples/bench_f2_mpi_coupling --scaling
done

# Or regenerate plots from committed results.csv:
python3 examples/bench_f2_mpi_coupling/sweep.py --from-csv examples/bench_f2_mpi_coupling/results.csv
```

## Plots

![Coupled porous-slab pressure profile and 1/2/4-rank invariance vs serial](plots/mpi_pressure_drop_invariance.png)

![50-step coupled trajectory and interphase drag force symmetry across 1/2/4 ranks](plots/mpi_force_symmetry_invariance.png)

## Honest read

**Range.** Plain faces hold the drag of a porous cell only while `S = ε h μ / (2 K ρ c)`, the pressure held in the cell over that of a sound wave with the gas velocity, is well below one. Here `S` is about 0.03, so the agreement does not carry over to thin gas, tight bodies or coarse cells. See `drag_loss_number` and `with_drag_balanced_faces` in `peri_cfd`.

Verifies exact multi-rank decomposition invariance, interphase force symmetry,
and `O(N_global / P + N_halo)` bounding-box-filtered neighborhood halo routing
on uniform Cartesian meshes under SPMD `grass_multi` coupling with OpenMPI
(`1×1×1`, `2×1×1`, `4×1×1` in the invariance driver and `1×1×1`, `2×1×1`,
`2×2×1`, `2×2×2` in the scaling check and companion 5-operation integration
test). On Apple M6 (`2 Super + 4 Performance + 6 Efficiency` cores), wall-time
speedup plateaus beyond 4 ranks when per-step scalar reductions synchronize on
Efficiency-core ranks even though per-rank routed points drop `6.87×` and remote
halo traffic is only `2.05%` of `N_global`. Periodic CFD boundary wrapping
across MPI ranks remains deferred in `cfd_boundary`.
