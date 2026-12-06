# dev_couple_peri_cfd

Cross-substrate coupling between **peridynamic solids**
([dev_soil_peri](https://github.com/SueHeir/dev_soil_peri), on SOIL) and
**compressible CFD** ([dev_field_efvm](https://github.com/SueHeir/dev_field_efvm),
on FIELD), in the same family as
[dev_couple_dem_cfd](https://github.com/SueHeir/dev_couple_dem_cfd).

> Research proof of concept. See [DISCLAIMER.md](DISCLAIMER.md).

## Design: volume-fraction (porous overlap) coupling

- The flow solver covers the **whole domain**.
- PD material points occupy flow cells only through a **solid volume fraction**
  deposited from the points (conservative, MPI-consistent).
- All gas flow — including flow through a porous, deforming solid — is the flow
  solver's job (volume-averaged compressible equations). The PD side never
  solves fluid flow.
- PD solves solid mechanics and solid heat conduction and receives interphase
  drag (Darcy–Forchheimer), the pressure-gradient force and interphase heat
  transfer (two-temperature); the flow side receives the equal-and-opposite
  momentum and energy sources, and mass sources for gas released by the solid.

The unresolved Euler–Lagrange pieces of dev_couple_dem_cfd (void-fraction
deposition, exchange seam, closures) are reused rather than rewritten.

## Ladder

| rung | what | gate |
|---|---|---|
| F0 | **first headline test**: porous PD solid at ~14 % solid fraction, purely mechanical, deformed by flow through it — both the gas (full compressible equations, low-to-moderate Mach) and the solid skeleton (finite bulk modulus, compacts) are compressible | rigid-block pressure drop vs Darcy–Forchheimer; analytic column displacement; momentum balance drag = clamp reaction; two-way compaction convergent |
| F1 | fraction deposition + gas-state interpolation | solid volume conserved to round-off (incl. ranks, deforming solid); still porous block in uniform flow preserves the free stream; MMS for volume-averaged Euler with prescribed smooth fraction |
| F2 | Darcy–Forchheimer momentum exchange | porous-slab pressure drop vs analytic over a Re sweep; total momentum conserved |
| F3 | two-temperature heat exchange + solid conduction | equilibration ODE; steady throughflow porous slab vs classical two-temperature solution; total energy conserved |
| F4 | two-way: deforming porous solid compacting under flow | one-way vs two-way, convergence in horizon, m and grid |
| F5 | mass source from solid decomposition | global mass/energy conservation |
| F6 | supersonic/hypersonic flow over a porous plug | impermeable limit reproduces solid-wall stagnation heating and pressure |

Evidence follows the DIRT standard: [`examples/VALIDATION.md`](examples/VALIDATION.md) and
[`examples/VERIFICATION.md`](examples/VERIFICATION.md), each benchmark in `examples/<name>/` with README,
sweep script, committed plots and PASS/FAIL.

## Quick start (Rungs F1–F3)

```bash
# Serial unit & integration tests (Rungs F1–F3)
cargo test --release -p peri_cfd

# Rung F1 verification benchmarks
cargo run --release --example bench_f1_volume_conservation
cargo run --release --example bench_f1_freestream_preservation
cargo run --release --example bench_f1_porous_euler_mms

# Rung F2 validation & verification benchmarks
cargo run --release --example bench_f2_darcy_forchheimer_sweep
cargo run --release --example bench_f2_momentum_conservation
cargo run --release --example bench_f2_static_pressure_load

# Rung F3 LTNE heat exchange + peri_thermal conduction benchmarks
cargo run --release --example bench_f3_thermal_equilibration
cargo run --release --example bench_f3_throughflow_slab
```

## License

MIT OR Apache-2.0.
