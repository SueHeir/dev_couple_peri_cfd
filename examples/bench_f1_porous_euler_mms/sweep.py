#!/usr/bin/env python3
"""Rung F1 Gate 3: Method of Manufactured Solutions (MMS) grid-convergence
sweep for the volume-averaged compressible Euler equations with smooth eps(x)."""

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PLOTS = HERE / "plots"
CSV_PATH = HERE / "results.csv"

ORDER1_GATE = 0.90
ORDER2_GATE = 1.85


def fit_order(ns, errs):
    x = np.log(np.array(ns, dtype=float))
    y = np.log(np.array(errs, dtype=float))
    slope, _ = np.polyfit(x, y, 1)
    return -slope


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f1_porous_euler_mms"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", type=Path, default=None)
    args = ap.parse_args()

    host = os.environ.get("MAC_RUN_HOST", platform.node())
    arch = platform.machine()

    if args.from_csv is not None:
        raw = args.from_csv.read_text()
        for line in raw.splitlines():
            if line.startswith("# host="):
                tokens = dict(tok.split("=", 1) for tok in line[2:].split() if "=" in tok)
                host = tokens.get("host", host)
                arch = tokens.get("arch", arch)
                break
    else:
        raw = run_binary()
        CSV_PATH.write_text(f"# host={host} arch={arch}\n" + raw)

    rows = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "MMS":
            rows.append({
                "scheme": p[1],
                "nx": int(p[2]),
                "t_final": float(p[3]),
                "l1_rho": float(p[4]),
                "l1_rhou": float(p[5]),
                "l1_rhoe": float(p[6]),
                "l2_rho": float(p[7]),
                "l2_rhou": float(p[8]),
                "l2_rhoe": float(p[9]),
            })

    failures = []
    orders = {}
    for scheme, gate in [("order1", ORDER1_GATE), ("muscl2", ORDER2_GATE)]:
        srows = sorted([r for r in rows if r["scheme"] == scheme], key=lambda r: r["nx"])
        fine = [r for r in srows if r["nx"] >= 64]
        ns = [r["nx"] for r in fine]
        orders[scheme] = {}
        for key in ("l1_rho", "l1_rhou", "l1_rhoe", "l2_rho", "l2_rhou", "l2_rhoe"):
            ord_val = fit_order(ns, [r[key] for r in fine])
            orders[scheme][key] = ord_val
            if ord_val < gate:
                failures.append(f"MMS {scheme} {key} order={ord_val:.3f} < {gate}")

    PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    specs = [
        ("l2_rho", "eps * rho", "Mass (eps*rho)"),
        ("l2_rhou", "eps * rho * u", "Momentum (eps*rho*u)"),
        ("l2_rhoe", "eps * rho * E", "Total energy (eps*rho*E)"),
    ]
    for ax, (key, ylabel, title) in zip(axes, specs):
        for scheme, color, marker, label_prefix in [
            ("order1", "#1f77b4", "o", "1st-order"),
            ("muscl2_mc", "#ff7f0e", "^", "MUSCL-MC (TVD)"),
            ("muscl2", "#d62728", "s", "MUSCL-central"),
        ]:
            srows = sorted([r for r in rows if r["scheme"] == scheme], key=lambda r: r["nx"])
            if not srows:
                continue
            hs = [1.0 / r["nx"] for r in srows]
            errs = [r[key] for r in srows]
            ord_p = fit_order([r["nx"] for r in srows if r["nx"] >= 64],
                              [r[key] for r in srows if r["nx"] >= 64])
            ax.loglog(hs, errs, marker=marker, color=color,
                      label=f"{label_prefix} (p={ord_p:.2f})")
        # Reference slope lines anchored to N=16
        s1 = sorted([r for r in rows if r["scheme"] == "order1"], key=lambda r: r["nx"])
        s2 = sorted([r for r in rows if r["scheme"] == "muscl2"], key=lambda r: r["nx"])
        h_ref = np.array([1.0 / 256, 1.0 / 16])
        ax.loglog(h_ref, s1[0][key] * (h_ref / (1.0 / 16)), "k:", alpha=0.5, label="O(h)")
        ax.loglog(h_ref, s2[0][key] * (h_ref / (1.0 / 16))**2, "k-.", alpha=0.5, label="O(h^2)")
        ax.set_xlabel("Grid spacing h = 1/N")
        ax.set_ylabel(f"L2 error in {ylabel}")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Volume-averaged compressible Euler MMS with smooth eps(x)", y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS / "mms_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Host: {host} ({arch})")
    for scheme in ("order1", "muscl2"):
        o = orders[scheme]
        print(
            f"{scheme:6s} L1 orders: rho={o['l1_rho']:.3f}, rhou={o['l1_rhou']:.3f}, rhoe={o['l1_rhoe']:.3f} | "
            f"L2 orders: rho={o['l2_rho']:.3f}, rhou={o['l2_rhou']:.3f}, rhoe={o['l2_rhoe']:.3f}"
        )

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
