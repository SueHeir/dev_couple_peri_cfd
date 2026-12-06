#!/usr/bin/env python3
"""Rung F2 Gate 2: Total momentum conservation to floating-point round-off."""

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

ROUNDOFF_GATE = 1e-13


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f2_momentum_conservation"]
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

    duality_rows, summary_rows, traj_rows = [], [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "NOZZLE_PGRAD":
            duality_rows.append({"kernel": p[1], "nozzle": float(p[2]), "pgrad": float(p[3]), "rel_err": float(p[4])})
        elif p[0] == "SUMMARY":
            summary_rows.append({
                "tag": p[1],
                "integ": p[2],
                "kernel": p[3],
                "law": p[4],
                "pair_err": float(p[5]),
                "tot_err": float(p[6]),
            })
        elif p[0] == "TRAJ":
            traj_rows.append({
                "step": int(p[2]),
                "p_gas": float(p[3]),
                "p_sol": float(p[4]),
                "p_tot": float(p[5]),
                "rel_err": float(p[6]),
            })

    failures = []
    for r in duality_rows:
        if r["rel_err"] > ROUNDOFF_GATE:
            failures.append(f"NOZZLE_PGRAD {r['kernel']}: rel_err={r['rel_err']:.3e} > {ROUNDOFF_GATE}")
    for r in summary_rows:
        if r["pair_err"] > ROUNDOFF_GATE:
            failures.append(f"EXCHANGE_PAIR {r['tag']}: pair_err={r['pair_err']:.3e} > {ROUNDOFF_GATE}")
        if r["tot_err"] > ROUNDOFF_GATE:
            failures.append(f"COUPLED_TOTAL {r['tag']}: tot_err={r['tot_err']:.3e} > {ROUNDOFF_GATE}")

    PLOTS.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    steps = np.array([r["step"] for r in traj_rows])
    pg = np.array([r["p_gas"] for r in traj_rows])
    ps = np.array([r["p_sol"] for r in traj_rows])
    pt = np.array([r["p_tot"] for r in traj_rows])
    err = np.array([max(r["rel_err"], 1e-17) for r in traj_rows])

    ax1.plot(steps, pg - pg[0], "-", lw=2.0, color="#1f77b4", label="ΔP_gas (CFD)")
    ax1.plot(steps, ps - ps[0], "--", lw=2.0, color="#d62728", label="ΔP_solid (PD)")
    ax1.plot(steps, pt - pt[0], "k:", lw=2.0, label="ΔP_total = Δ(P_gas + P_solid)")
    ax1.set_xlabel("Coupled step")
    ax1.set_ylabel("Momentum change ΔP_x [N·s]")
    ax1.set_title("Interphase Momentum Exchange (TVD-RK3, Trilinear)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8.5)

    ax2.semilogy(steps, err, "o-", ms=3.5, color="#2ca02c", label="Relative total-momentum drift")
    ax2.axhline(ROUNDOFF_GATE, color="k", ls=":", lw=1.2, label=f"Pass band ({ROUNDOFF_GATE:.0e})")
    ax2.set_xlabel("Coupled step")
    ax2.set_ylabel("|P_tot(t) - P_tot(0)| / |P_tot(0)|")
    ax2.set_ylim(1e-17, 1e-11)
    ax2.set_title(f"Round-Off Conservation ({host}, {arch})")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS / "momentum_conservation.png", dpi=150)
    plt.close(fig)

    for r in duality_rows:
        print(f"NOZZLE_PGRAD  {r['kernel']:10s}  rel_err={r['rel_err']:.3e}")
    for r in summary_rows:
        print(f"SUMMARY       {r['tag']:24s}  pair_err={r['pair_err']:.3e}  tot_err={r['tot_err']:.3e}")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
