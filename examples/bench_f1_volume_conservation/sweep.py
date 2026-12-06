#!/usr/bin/env python3
"""Rung F1 Gate 1: Volume conservation, rank invariance, and adjoint
gas-state interpolation sweep, gate check, and plot generator."""

import argparse
import csv
import math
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

VOL_ERR_GATE = 1e-13
PHI_DIFF_GATE = 1e-14
ADJOINT_GATE = 1e-13
TRILINEAR_ORDER_GATE = 1.90
GRAD_P_ORDER_GATE = 1.85
NEAREST_ORDER_GATE = 0.90


def fit_order(ns, errs):
    x = np.log(np.array(ns, dtype=float))
    y = np.log(np.array(errs, dtype=float))
    slope, _ = np.polyfit(x, y, 1)
    return -slope


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f1_volume_conservation"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", type=Path, default=None, help="Parse pre-captured stdout/CSV file")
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

    deform, decomp, interp, adjoint = [], [], [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        tag = parts[0]
        if tag == "DEFORM":
            deform.append({
                "n": int(parts[1]),
                "kernel": parts[2],
                "max_rel_err": float(parts[3]),
                "max_phi": float(parts[4]),
                "min_eps": float(parts[5]),
                "clamped": int(parts[6]),
            })
        elif tag == "DECOMP":
            decomp.append({
                "grid": parts[1],
                "ranks": int(parts[2]),
                "rel_err": float(parts[3]),
                "max_phi_diff": float(parts[4]),
            })
        elif tag == "INTERP":
            interp.append({
                "n": int(parts[1]),
                "kernel": parts[2],
                "l2_p": float(parts[3]),
                "l2_u": float(parts[4]),
                "l2_gp": float(parts[5]),
            })
        elif tag == "ADJOINT":
            adjoint.append({
                "n": int(parts[1]),
                "kernel": parts[2],
                "rel_err": float(parts[3]),
            })

    failures = []

    # Gate 1a: Deforming solid volume conservation
    for row in deform:
        if row["max_rel_err"] > VOL_ERR_GATE or row["clamped"] != 0:
            failures.append(f"DEFORM N={row['n']} {row['kernel']}: err={row['max_rel_err']:.3e}, clamped={row['clamped']}")

    # Gate 1b: Decomposed rank invariance
    for row in decomp:
        if row["rel_err"] > VOL_ERR_GATE or row["max_phi_diff"] > PHI_DIFF_GATE:
            failures.append(f"DECOMP {row['grid']}: vol_err={row['rel_err']:.3e}, phi_diff={row['max_phi_diff']:.3e}")

    # Gate 1c: Adjointness
    for row in adjoint:
        if row["rel_err"] > ADJOINT_GATE:
            failures.append(f"ADJOINT N={row['n']} {row['kernel']}: err={row['rel_err']:.3e}")

    # Gate 1d: Interpolation convergence orders (fine triple N=32,64,128)
    orders = {}
    for kernel in ("nearest", "trilinear"):
        rows = sorted([r for r in interp if r["kernel"] == kernel], key=lambda r: r["n"])
        fine = [r for r in rows if r["n"] >= 32]
        ns = [r["n"] for r in fine]
        orders[kernel] = {
            "p": fit_order(ns, [r["l2_p"] for r in fine]),
            "u": fit_order(ns, [r["l2_u"] for r in fine]),
            "gp": fit_order(ns, [r["l2_gp"] for r in fine]),
        }

    if orders["trilinear"]["p"] < TRILINEAR_ORDER_GATE:
        failures.append(f"INTERP trilinear p order={orders['trilinear']['p']:.3f} < {TRILINEAR_ORDER_GATE}")
    if orders["trilinear"]["u"] < TRILINEAR_ORDER_GATE:
        failures.append(f"INTERP trilinear u order={orders['trilinear']['u']:.3f} < {TRILINEAR_ORDER_GATE}")
    if orders["trilinear"]["gp"] < GRAD_P_ORDER_GATE:
        failures.append(f"INTERP trilinear grad_p order={orders['trilinear']['gp']:.3f} < {GRAD_P_ORDER_GATE}")
    if orders["nearest"]["p"] < NEAREST_ORDER_GATE:
        failures.append(f"INTERP nearest p order={orders['nearest']['p']:.3f} < {NEAREST_ORDER_GATE}")

    # Plots
    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Volume conservation errors (deforming + decomposed)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for kernel, marker, color in [("nearest", "o", "#1f77b4"), ("trilinear", "s", "#d62728")]:
        rows = sorted([r for r in deform if r["kernel"] == kernel], key=lambda r: r["n"])
        ax1.semilogy(
            [r["n"] for r in rows],
            [max(r["max_rel_err"], 1e-17) for r in rows],
            marker=marker,
            color=color,
            label=f"{kernel} (20 deform steps)",
        )
    ax1.axhline(VOL_ERR_GATE, color="k", ls="--", lw=1.2, label=f"PASS gate ({VOL_ERR_GATE:.0e})")
    ax1.set_xlabel("Grid resolution N (N x N x 4)")
    ax1.set_ylabel("Max relative solid volume error")
    ax1.set_title("Deforming solid volume conservation")
    ax1.set_ylim(1e-17, 1e-11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8)

    labels = [r["grid"] for r in decomp]
    x_pos = np.arange(len(labels))
    ax2.semilogy(
        x_pos,
        [max(r["rel_err"], 1e-17) for r in decomp],
        "o-",
        color="#2ca02c",
        label="Global volume rel. error",
    )
    ax2.semilogy(
        x_pos,
        [max(r["max_phi_diff"], 1e-17) for r in decomp],
        "s--",
        color="#9467bd",
        label="Max |phi_rank - phi_serial|",
    )
    ax2.axhline(VOL_ERR_GATE, color="k", ls="--", lw=1.2, label=f"PASS gate ({VOL_ERR_GATE:.0e})")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Domain decomposition")
    ax2.set_ylabel("Error magnitude")
    ax2.set_title("Multi-rank decomposition invariance")
    ax2.set_ylim(1e-17, 1e-11)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(PLOTS / "volume_conservation.png", dpi=150)
    plt.close(fig)

    # Plot 2: Adjoint gas-state interpolation convergence
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for kernel, ls, color in [("nearest", "--", "#1f77b4"), ("trilinear", "-", "#d62728")]:
        rows = sorted([r for r in interp if r["kernel"] == kernel], key=lambda r: r["n"])
        hs = [1.0 / r["n"] for r in rows]
        ax.loglog(hs, [r["l2_p"] for r in rows], marker="o", ls=ls, color=color,
                  label=f"{kernel} p (order={orders[kernel]['p']:.2f})")
        ax.loglog(hs, [r["l2_gp"] for r in rows], marker="^", ls=":", color=color, alpha=0.8,
                  label=f"{kernel} grad_p (order={orders[kernel]['gp']:.2f})")

    h_ref = np.array([1.0 / 128, 1.0 / 8])
    ax.loglog(h_ref, 2.5 * h_ref, "k:", alpha=0.5, label="O(h) reference")
    ax.loglog(h_ref, 5.0 * h_ref**2, "k-.", alpha=0.5, label="O(h^2) reference")
    ax.set_xlabel("Grid spacing h = 1/N")
    ax.set_ylabel("Normalized L2 interpolation error")
    ax.set_title("Adjoint gas-state interpolation convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "interpolation_convergence.png", dpi=150)
    plt.close(fig)

    print(f"Host: {host} ({arch})")
    print(f"Deform max rel vol err: {max(r['max_rel_err'] for r in deform):.3e} (gate <= {VOL_ERR_GATE:.0e})")
    print(f"Decomp max rel vol err: {max(r['rel_err'] for r in decomp):.3e}, max phi diff: {max(r['max_phi_diff'] for r in decomp):.3e}")
    print(f"Adjoint max rel err:    {max(r['rel_err'] for r in adjoint):.3e} (gate <= {ADJOINT_GATE:.0e})")
    print(f"Trilinear orders: p={orders['trilinear']['p']:.3f}, u={orders['trilinear']['u']:.3f}, grad_p={orders['trilinear']['gp']:.3f}")
    print(f"Nearest orders:   p={orders['nearest']['p']:.3f}, u={orders['nearest']['u']:.3f}, grad_p={orders['nearest']['gp']:.3f}")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
