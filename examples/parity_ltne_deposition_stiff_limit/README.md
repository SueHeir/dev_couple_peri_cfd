# LTNE energy deposition: no plane-to-plane conductance in the stiff limit

Evidence for the change to the gas-side LTNE energy deposition in
`crates/peri_cfd/src/heat.rs` (`compute_interphase_heat_exchange_global_with_config`)
and `crates/peri_cfd/src/seam.rs` (`compute_interphase_heat_exchange_mpi`).

## What changed and why

Commit `4b5df1f` replaced the adjoint deposition
`S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_p` with the cell-local form
`S_{E,c} = -(1/V_c) Σ_p w_{p,c} H_p (T_{g,c} - T_{s,p})` to stop a wide stencil
from cooling a cold low-pressure sliver cell below zero. The cell-local form
couples every point to every stencil cell through its own conductance
`w_{p,c} H_p`. With a multi-cell stencil (Trilinear or QuadraticBSpline), a gas
cell shared by two planes of points becomes a resistor between them. In the
stiff limit (fine fibres, large `H_p`) the deposition alone then conducts heat
from plane to plane at about `w w H`. For QuadraticBSpline at cell centres
that is `3H/16`, which is `37.5 W/K` at `H = 200 W/K`. For fine fibres that
can exceed the real solid conduction between planes by orders of magnitude.
The adjoint form has no such path. In the stiff limit the gas relaxes to
`T_{g,p} = T_{s,p}` and every exchange vanishes.

The new deposition is the adjoint form with a per-cell cap (the sliver guard)
and a conservative water-filling redistribution:

```text
D_p = Σ_c w_{p,c} (T_{g,c} - T_{s,p}),   s_p = sign(D_p),   H_p = h_solid V_p
κ_{p,c} = max(T_{g,c} - T_{s,p}, θ T_{g,c})  if D_p > 0 (gas cooled),  θ = 1/4
κ_{p,c} = ∞                                 if D_p ≤ 0 (gas heated)
μ_p = Σ_c w (|D_p| - κ)⁺ / Σ_c w (κ - |D_p|)⁺   ∈ [0, 1]
g_{p,c} = min(|D_p|, κ_{p,c}) + μ_p (κ_{p,c} - |D_p|)⁺
S_{E,c} = -(1/V_c) Σ_p w_{p,c} H_p s_p g_{p,c}
```

- If no stencil cell is capped, `g = |D_p|` and the deposition is exactly
  `-w_{p,c} Q̇_p / V_c`. Every smooth or near-equilibrium state falls in this
  case.
- `Σ_c w κ ≥ D_p` always holds, because `κ ≥ T_{g,c} - T_{s,p}`. So the
  excess always fits, `Σ_c w g = |D_p|`, and the heat pair
  `Σ_c V_c S_{E,c} = -Σ_p Q̇_p` stays at round-off.
- Every cell exchanges with the sign of `Q̇_p`. The guard never sends heat
  through a point either.
- In the point-implicit stiff limit, one point never moves a cell by more than
  `max(|T_{g,c} - T_{s,p}|, θ T_{g,c})` toward and past `T_{s,p}`. So a cold
  sliver cell is never cooled below `min(T_{s,p}, (1-θ) T_{g,c}) > 0`.
- The cap acts only when the point cools the gas. Heating cannot drive a
  cell negative. A first version also capped heating, at
  `max(T_{s,p} - T_{g,c}, θ T_{g,c})`. On the stiff heated slab of
  `weiss_smith_flux_and_ltne_dt_diff_tests::intermediate_low_pressure_ltne_compaction_step1_no_overshoot`
  (`T_s = 450 K`, gas `300 K`), cells near the slab sit at the cap at steady
  state. The switching stalled the pseudo-time solve at the 12000-substep
  limit, with the state change at `2.2e-6` against a tolerance of `1e-6`. So
  heating is the pure adjoint form.
- `h_{v,c}` is unchanged.
- MPI uses one extra sparse reverse reduction (`[excess, headroom]`, stride 2)
  and one extra forward exchange (`μ_p`). The closure routed to CFD ranks
  becomes `[hv_w, D_p]`. All buffers are reused, so there are no allocations
  after warm-up.

### Why a cap of `θ T_c` and not the strict cell-local bound

Any conservative scheme that keeps the strict bound `g ≤ (T_{g,c} - T_{s,p})⁺`
reduces to the cell-local form whenever every stencil cell is on the same side
of `T_{s,p}`. For a two-cell stencil it is always the cell-local form. So it
keeps the spurious conductance. The 1-D model `model_plane_conductance.py` (`H = 200 W/K` per plane, upwind
flow `ṁ c_p = 3 W/K`, gas at stiff-limit steady state) gives the plane-to-plane
conductances below:

| scheme | `-dQ_{k+1}/dT_{s,k}` / `-dQ_{k-1}/dT_{s,k}` (B2 at cell centres) |
|---|---|
| adjoint (pre-`4b5df1f`) | `7.76 / 2.40 W/K` |
| cell-local (`4b5df1f` … `673f55f`) | `38.7 / 37.0 W/K` |
| this change (θ = 1/4) | `7.76 / 2.40 W/K` (identical to adjoint; no cap binds) |

The model also showed that two "sign-only" variants are ill-posed: they gave
non-smooth, non-convergent stiff-limit solves. These were (a) depositing only on
cells on the `Q̇_p` side of `T_{s,p}`, and (b) capping wrong-side cells at 0.
Both were rejected.

`θ = 1/4` keeps the existing sliver test's assertion that the sink is less than
`0.05` of the unguarded sink. The sink is `85/3707 = 0.023` for Trilinear at
`T_c = 340 K`, against `0.046` at `θ = 1/2`. It also caps any single-point
stiff-limit cooling at 25% of the cell temperature.

## Test changes

- **New** `crates/peri_cfd/tests/ltne_deposition_plane_conductance_tests.rs`.
  A 1-D periodic column with one plane of points per cell. The gas is relaxed
  to the stiff-limit equilibrium of the deposition (point-implicit Jacobi on
  `S_{E,c} = 0`). Plane `k` is raised by `δ ∈ {1e-3, 1, 50} K`, and the test
  measures `G_{k→k±1} = ΔQ̇_{k±1}/δ`. Band: `|G| < 1e-6 H = 2e-4 W/K`.
- `real_gas_ltne_hardening_tests::cross_cell_sliver_energy_deposition_bounds_cold_cell_sink_and_conserves_q`,
  checks 3 and 4. The old check 3 asserted the cell-local formula
  `S_{E,c} = -h_{v,c}(T_c - T_s)` exactly. The old check 4 asserted that a cold
  sliver (`T_c = 220 K < T_s = 300 K`) is *heated* while the point extracts
  heat (`Q̇_p > 0`). That is the cell → point → cell path this change removes,
  so both assertions encoded the defect. They are replaced by the guard's
  invariants: every cell's sink per unit `h_v` lies in `[0, κ_c]`, and the
  sliver's stiff-limit temperature stays at or above `min(T_s, (1-θ) T_c)`.
  The positivity checks are kept unchanged: the heat pair `< 1e-13`, hot
  `T_{g,p} > 3000 K`, and the sliver sink `< 0.05 ×` the unguarded sink, for
  both temperatures. So are all the other sliver tests, including the 20-step
  EquilibriumAir RK3 positivity run and the MPI sliver parity.

## Results

See the tables in `examples/VERIFICATION.md` (section "LTNE deposition stiff
limit") and the logs under `logs/`.

## Scripts

- `run_mpi.sh <out>`: every `mpi` integration-test binary of `peri_cfd`
  (`--features mpi-routing`, release) under `mpirun` at `np = 1, 2, 4`.
- `check_ws.sh <out>`: `cargo test --workspace --release` and both clippy
  gates.
- `model_plane_conductance.py`: the 1-D Schur-complement model above
  (`uv run --with numpy --with scipy python model_plane_conductance.py`).
- `run_f3.sh <out> schumann|mpi_ltne`: re-runs the F3 Schumann gate
  (`examples/bench_f3_schumann`) or the F3 1/2/4-rank MPI LTNE gate
  (`examples/bench_f3_mpi_ltne`) with their committed, unchanged bands.
