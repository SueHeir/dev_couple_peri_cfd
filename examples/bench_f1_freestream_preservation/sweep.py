#!/usr/bin/env python3
"""Rung F1 Gate 2: Free-stream preservation for a still porous block in uniform
flow (well-balanced p*grad(eps) gate + negative control + quasi-1D nozzle check)."""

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

REL_DRIFT_GATE = 1e-12
VEL_DRIFT_GATE = 1e-10
NEG_CTRL_DP_MIN = 1e-2


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f1_freestream_preservation"]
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

    fs_rows, nozzle_rows = [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "FREESTREAM":
            fs_rows.append({
                "name": p[1],
                "nx": int(p[2]),
                "order": p[3],
                "nozzle": p[4] == "true",
                "drho": float(p[5]),
                "du": float(p[6]),
                "dp": float(p[7]),
            })
        elif p[0] == "NOZZLE":
            nozzle_rows.append({
                "x": float(p[1]),
                "eps": float(p[2]),
                "u_norm": float(p[3]),
                "p_norm": float(p[4]),
                "mdot_err": float(p[5]),
                "h0_err": float(p[6]),
                "s_err": float(p[7]),
            })

    failures = []
    pos_rows = [r for r in fs_rows if r["nozzle"]]
    neg_rows = [r for r in fs_rows if not r["nozzle"]]

    for r in pos_rows:
        if r["drho"] > REL_DRIFT_GATE or r["dp"] > REL_DRIFT_GATE or r["du"] > VEL_DRIFT_GATE:
            failures.append(
                f"FREESTREAM {r['name']} N={r['nx']} {r['order']}: drho={r['drho']:.3e}, du={r['du']:.3e}, dp={r['dp']:.3e}"
            )

    for r in neg_rows:
        if r["dp"] < NEG_CTRL_DP_MIN:
            failures.append(f"NEG_CTRL {r['name']}: expected dp >= {NEG_CTRL_DP_MIN}, got {r['dp']:.3e}")

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Well-balanced vs negative control bar chart
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    summary = [
        ("Quiescent block\n(order1, N=64)", [r for r in pos_rows if r["name"] == "quiescent_block" and r["nx"] == 64 and r["order"] == "order1"][0]["dp"]),
        ("Quiescent block\n(muscl2, N=64)", [r for r in pos_rows if r["name"] == "quiescent_block" and r["nx"] == 64 and r["order"] == "muscl2"][0]["dp"]),
        ("Parallel slab\n(order1, N=64)", [r for r in pos_rows if r["name"] == "parallel_slab" and r["nx"] == 64 and r["order"] == "order1"][0]["dp"]),
        ("Parallel slab\n(muscl2, N=64)", [r for r in pos_rows if r["name"] == "parallel_slab" and r["nx"] == 64 and r["order"] == "muscl2"][0]["dp"]),
        ("Uniform eps=0.86\n(muscl2, N=32)", [r for r in pos_rows if r["name"] == "uniform_porous"][0]["dp"]),
        ("Neg. ctrl: quiescent\n(no p grad eps)", [r for r in neg_rows if r["name"] == "neg_ctrl_quiescent"][0]["dp"]),
        ("Neg. ctrl: parallel\n(no p grad eps)", [r for r in neg_rows if r["name"] == "neg_ctrl_parallel"][0]["dp"]),
    ]
    labels = [s[0] for s in summary]
    vals = [max(s[1], 1e-17) for s in summary]
    colors = ["#2ca02c"] * 5 + ["#d62728"] * 2
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, alpha=0.85)
    ax.set_yscale("log")
    ax.axhline(REL_DRIFT_GATE, color="k", ls="--", lw=1.2, label=f"PASS gate ({REL_DRIFT_GATE:.0e})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Max relative pressure drift |p - p0| / p0")
    ax.set_title("Free-stream preservation (100 RK3 steps) vs. omitted p*grad(eps) negative control")
    ax.set_ylim(1e-17, 1.0)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "freestream_preservation.png", dpi=150)
    plt.close(fig)

    # Plot 2: Quasi-1D normal-flow nozzle diagnostic
    if nozzle_rows:
        xs = [r["x"] for r in nozzle_rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        ax1.plot(xs, [r["eps"] for r in nozzle_rows], "k-", lw=1.6, label="Void fraction eps(x)")
        ax1.plot(xs, [r["u_norm"] for r in nozzle_rows], "b--", lw=1.4, label="u / u_inf")
        ax1.plot(xs, [r["p_norm"] for r in nozzle_rows], "r-.", lw=1.4, label="p / p_inf")
        ax1.set_xlabel("x [m]")
        ax1.set_ylabel("Normalized profile")
        ax1.set_title("Normal flow through smooth porous bump (M=2 nozzle effect)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8)

        ax2.semilogy(xs, [max(r["mdot_err"], 1e-16) for r in nozzle_rows], label="Mass flux |eps*rho*u - mdot0|/mdot0")
        ax2.semilogy(xs, [max(r["h0_err"], 1e-16) for r in nozzle_rows], label="Total enthalpy |h0 - h0_ref|/h0_ref")
        ax2.semilogy(xs, [max(r["s_err"], 1e-16) for r in nozzle_rows], label="Entropy |p/rho^g - s0|/s0")
        ax2.set_xlabel("x [m]")
        ax2.set_ylabel("Relative invariant error")
        ax2.set_title("Quasi-1D isentropic nozzle invariants (N=128)")
        ax2.grid(True, which="both", alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS / "quasi1d_nozzle_diagnostic.png", dpi=150)
        plt.close(fig)

    print(f"Host: {host} ({arch})")
    print(f"Positive cases max drho={max(r['drho'] for r in pos_rows):.3e}, max du={max(r['du'] for r in pos_rows):.3e}, max dp={max(r['dp'] for r in pos_rows):.3e}")
    print(f"Negative controls min dp={min(r['dp'] for r in neg_rows):.3e} (must be >= {NEG_CTRL_DP_MIN})")
    if nozzle_rows:
        print(f"Quasi-1D M=2 nozzle max errors: mdot={max(r['mdot_err'] for r in nozzle_rows):.3e}, h0={max(r['h0_err'] for r in nozzle_rows):.3e}, s={max(r['s_err'] for r in nozzle_rows):.3e}")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
