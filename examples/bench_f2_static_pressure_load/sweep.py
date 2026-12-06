#!/usr/bin/env python3
"""Rung F2 Gate 3: Static porous solid under an imposed pressure difference
carries the expected load F_total = F_drag + F_pgrad = A * Δp, with negative
controls omitting -V grad(p)."""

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

LOAD_ERR_GATE = 0.02  # 2.0 % relative load balance error
VEL_ERR_GATE = 0.02   # 2.0 % steady velocity error


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f2_static_pressure_load"]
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
        if p[0] == "LOAD":
            rows.append({
                "tag": p[1],
                "phi": float(p[2]),
                "dp_imposed": float(p[3]),
                "include_pgrad": p[4] == "true",
                "dp_actual": float(p[5]),
                "f_atoms": float(p[6]),
                "f_drag": float(p[7]),
                "f_pgrad": float(p[8]),
                "f_expected": float(p[9]),
                "f_adp": float(p[10]),
                "load_ratio": float(p[11]),
                "drag_frac": float(p[12]),
                "pgrad_frac": float(p[13]),
                "u_sim": float(p[14]),
                "u_ana": float(p[15]),
                "u_err": float(p[16]),
            })

    failures = []
    for r in rows:
        eps = 1.0 - r["phi"]
        if r["include_pgrad"]:
            if abs(r["load_ratio"] - 1.0) > LOAD_ERR_GATE:
                failures.append(f"{r['tag']}: load_ratio={r['load_ratio']:.4f} (expected 1.00 +/- {LOAD_ERR_GATE})")
            if r["u_err"] > VEL_ERR_GATE:
                failures.append(f"{r['tag']}: u_rel_err={r['u_err']:.4f} > {VEL_ERR_GATE}")
        else:
            if abs(r["load_ratio"] - eps) > LOAD_ERR_GATE:
                failures.append(f"NEG {r['tag']}: load_ratio={r['load_ratio']:.4f} (expected eps={eps:.3f})")

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Stacked bar chart across phi in {0.14, 0.30, 0.50}: positive vs negative control
    pos_phi = [r for r in rows if r["include_pgrad"] and r["tag"].startswith("phi_")]
    neg_phi = [r for r in rows if not r["include_pgrad"] and r["tag"].startswith("neg_phi_")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.4))

    x = np.arange(len(pos_phi))
    w = 0.34
    labels = [f"φ = {r['phi']:.2f}\n(ε = {1-r['phi']:.2f})" for r in pos_phi]
    drag_pos = [r["drag_frac"] for r in pos_phi]
    pgrad_pos = [r["pgrad_frac"] for r in pos_phi]
    neg_tot = [r["load_ratio"] for r in neg_phi]

    ax1.bar(x - w / 2, drag_pos, w, color="#1f77b4", label="Drag force F_drag / F_exp (≈ ε)")
    ax1.bar(x - w / 2, pgrad_pos, w, bottom=drag_pos, color="#ff7f0e", label="Pressure-grad force -V∇p / F_exp (≈ φ)")
    ax1.bar(x + w / 2, neg_tot, w, color="#d62728", alpha=0.85, hatch="//", label="Neg. control (omit -V∇p)")
    ax1.axhline(1.0, color="k", ls="--", lw=1.2, label="Expected total load (1.0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Normalized solid support load F / F_expected")
    ax1.set_title("Load Partition: Drag (ε) + Pressure Grad (φ) = 1")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Right panel: total load vs A * Δp across all positive cases (dp sweep + phi sweep)
    pos_all = [r for r in rows if r["include_pgrad"]]
    f_exp_arr = np.array([r["f_expected"] for r in pos_all])
    f_got_arr = np.array([r["f_atoms"] for r in pos_all])
    line_x = np.linspace(0, f_exp_arr.max() * 1.1, 50)
    ax2.plot(line_x, line_x, "k--", lw=1.4, label="Exact F_solid = F_expected (≈ A Δp)")
    ax2.plot(f_exp_arr, f_got_arr, "o", ms=7, color="#2ca02c", label="Coupled PD support reaction")
    ax2.set_xlabel("Expected momentum load F_expected [N]")
    ax2.set_ylabel("Measured PD support force Σ F_p [N]")
    ax2.set_title(f"Static Porous Solid Load Carry ({host}, {arch})")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS / "static_pressure_load.png", dpi=150)
    plt.close(fig)

    for r in rows:
        print(
            f"LOAD {r['tag']:12s} phi={r['phi']:.2f} dp={r['dp_imposed']:6.1f} pgrad={str(r['include_pgrad']):5s} "
            f"ratio={r['load_ratio']:.4f} (drag={r['drag_frac']:.4f}, pgrad={r['pgrad_frac']:.4f}) u_err={r['u_err']:.3e}"
        )

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
