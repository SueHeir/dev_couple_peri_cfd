#!/usr/bin/env python3
"""Run the dev_couple_peri_cfd validation sweeps expected to be green in stock CI.

Follows DIRT's `examples/ci_validation.py` convention: every `examples/*/sweep.py`
driver in the repository must be accounted for in either `FULL_SWEEPS` or
`DOCUMENTED_EXCLUSIONS` so coverage decisions are explicit and reviewable.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

Sweep = tuple[str, tuple[str, ...]]

# Bounded fast no-MPI smoke suite (< 1 min in --release).
SMOKE_SWEEPS: list[Sweep] = [
    ("examples/bench_f1_volume_conservation/sweep.py", ()),
    ("examples/bench_f1_freestream_preservation/sweep.py", ()),
    ("examples/bench_f2_momentum_conservation/sweep.py", ()),
    ("examples/bench_f3_thermal_equilibration/sweep.py", ()),
]

# Full green no-MPI validation and verification suite.
# Note: `examples/bench_f6_fraction_interface_heatflux/sweep.py` gates and
# plots `results.csv` (regenerated via `run_all.sh`).
FULL_SWEEPS: list[Sweep] = [
    ("examples/bench_f0_deformed_porous_block/sweep.py", ()),
    ("examples/bench_f1_b2_compaction_gate/sweep.py", ()),
    ("examples/bench_f1_freestream_preservation/sweep.py", ()),
    ("examples/bench_f1_porous_euler_mms/sweep.py", ()),
    ("examples/bench_f1_volume_conservation/sweep.py", ()),
    ("examples/bench_f2_darcy_forchheimer_sweep/sweep.py", ()),
    ("examples/bench_f2_momentum_conservation/sweep.py", ()),
    ("examples/bench_f2_quasi_steady_advance/sweep.py", ()),
    ("examples/bench_f2_static_pressure_load/sweep.py", ()),
    ("examples/bench_f2_stiff_drag/sweep.py", ()),
    ("examples/bench_f3_schumann/sweep.py", ()),
    ("examples/bench_f3_thermal_equilibration/sweep.py", ()),
    ("examples/bench_f3_throughflow_slab/sweep.py", ()),
    ("examples/bench_f6_fraction_interface_heatflux/sweep.py", ()),
    ("examples/bench_multirate_long_duration/sweep.py", ()),
]

DOCUMENTED_EXCLUSIONS: dict[str, str] = {
    "examples/bench_f2_mpi_coupling/sweep.py": (
        "requires `--features mpi-routing` and `mpirun` (1/2/4-rank MPI "
        "decomposition invariance gate; exercised by MPI CI tests)"
    ),
    "examples/bench_f3_mpi_ltne/sweep.py": (
        "requires `--features mpi-routing` and `mpirun` (1/2/4-rank MPI "
        "LTNE invariance gate; exercised by MPI CI tests)"
    ),
}


def format_sweep(sweep: Sweep) -> str:
    path, extra_args = sweep
    if extra_args:
        return " ".join((path, *extra_args))
    return path


def sweep_paths(sweeps: list[Sweep]) -> set[str]:
    return {path for path, _ in sweeps}


def discover_sweeps() -> set[str]:
    return {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "examples").rglob("sweep.py")
    }


def validate_manifest() -> bool:
    discovered = discover_sweeps()
    run_paths = sweep_paths(FULL_SWEEPS)
    excluded_paths = set(DOCUMENTED_EXCLUSIONS)
    accounted = run_paths | excluded_paths

    missing = sorted(discovered - accounted)
    stale = sorted(accounted - discovered)
    duplicate_runs = sorted(
        path
        for path in run_paths
        if sum(1 for sweep_path, _ in FULL_SWEEPS if sweep_path == path) > 1
    )
    overlap = sorted(run_paths & excluded_paths)

    if not missing and not stale and not duplicate_runs and not overlap:
        return True

    print("CI validation manifest is inconsistent:")
    for path in missing:
        print(f"  MISSING {path}")
    for path in stale:
        print(f"  STALE {path}")
    for path in duplicate_runs:
        print(f"  DUPLICATE {path}")
    for path in overlap:
        print(f"  OVERLAP {path}")
    return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=("smoke", "full"),
        default="smoke",
        help="validation suite to run (default: smoke)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list selected sweeps, documented exclusions, and accounting",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sweeps = SMOKE_SWEEPS if args.suite == "smoke" else FULL_SWEEPS

    if not validate_manifest():
        return 2

    if args.list:
        for sweep in sweeps:
            print(format_sweep(sweep))
        print("\nDocumented exclusions from stock no-MPI green CI:")
        for sweep, reason in DOCUMENTED_EXCLUSIONS.items():
            print(f"{sweep}: {reason}")
        print(
            "\nAccounting: "
            f"{len(FULL_SWEEPS)} run + {len(DOCUMENTED_EXCLUSIONS)} excluded = "
            f"{len(discover_sweeps())} discovered sweep.py drivers"
        )
        return 0

    python = os.environ.get("BENCH_PYTHON", sys.executable)
    timeout_s = int(os.environ.get("PERI_CFD_CI_BENCH_TIMEOUT", "1800"))
    failures: list[str] = []

    print(f"dev_couple_peri_cfd CI validation sweeps ({args.suite}):")
    for sweep in sweeps:
        sweep_path, extra_args = sweep
        print(f"  RUN {format_sweep(sweep)}")
        try:
            proc = subprocess.run(
                [python, sweep_path, *extra_args],
                cwd=REPO_ROOT,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  TIMEOUT {format_sweep(sweep)} after {timeout_s}s")
            failures.append(f"{format_sweep(sweep)} (timeout)")
            continue

        if proc.returncode == 0:
            print(f"  PASS {format_sweep(sweep)}")
        else:
            print(f"  FAIL {format_sweep(sweep)} exit={proc.returncode}")
            failures.append(f"{format_sweep(sweep)} (exit {proc.returncode})")

    print("\nDocumented exclusions from stock no-MPI green CI:")
    for sweep, reason in DOCUMENTED_EXCLUSIONS.items():
        print(f"  SKIP {sweep}: {reason}")

    if failures:
        print("\nCI VALIDATION FAILED")
        for failure in failures:
            print(f"  {failure}")
        return 1

    print("\nCI VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
