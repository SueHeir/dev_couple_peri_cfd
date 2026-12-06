#!/usr/bin/env python3
"""Rung F3 Gate 2: Steady 1-D throughflow porous slab vs. classical two-temperature
(LTNE) analytical solution (Amiri & Vafai 1994; Nield & Bejan 2017, §2.2)."""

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

L2_REL_GATE_N64 = 1.5e-2
L2_REL_GATE_N128 = 8.0e-3
FLUX_BALANCE_GATE = 2.0e-2
CONVERGENCE_ORDER_GATE = 0.85
TS_CONVERGENCE_ORDER_GATE = 1.80


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f3_throughflow_slab"]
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

    slab_rows, profile_rows = [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "SLAB":
            slab_rows.append({
                "name": p[1],
                "nx": int(p[2]),
                "d_p": float(p[3]),
                "k_eff_s": float(p[4]),
                "re_p": float(p[5]),
                "nu": float(p[6]),
                "ntu": float(p[7]),
                "tg_l2": float(p[8]),
                "ts_l2": float(p[9]),
                "tg_linf": float(p[10]),
                "ts_linf": float(p[11]),
                "flux_err": float(p[12]),
                "mdot_spread": float(p[13]),
                "steps": int(p[14]),
                "res": float(p[15]),
            })
        elif p[0] == "PROFILE":
            profile_rows.append({
                "name": p[1],
                "nx": int(p[2]),
                "x": float(p[3]),
                "tg_num": float(p[4]),
                "tg_ex": float(p[5]),
                "ts_num": float(p[6]),
                "ts_ex": float(p[7]),
            })

    failures = []
    # 1. Grid/horizon refinement on low_ntu
    ref = sorted([r for r in slab_rows if r["name"] == "low_ntu"], key=lambda r: r["nx"])
    nxs = np.array([r["nx"] for r in ref], dtype=float)
    tg_l2s = np.array([r["tg_l2"] for r in ref])
    ts_l2s = np.array([r["ts_l2"] for r in ref])
    order_tg = -np.polyfit(np.log(nxs), np.log(tg_l2s), 1)[0]
    order_ts = -np.polyfit(np.log(nxs), np.log(ts_l2s), 1)[0]

    if not (np.isfinite(order_tg) and np.isfinite(order_ts)) or order_tg < CONVERGENCE_ORDER_GATE or order_ts < TS_CONVERGENCE_ORDER_GATE:
        failures.append(
            f"Grid/horizon convergence order: tg={order_tg:.3f} (gate >= {CONVERGENCE_ORDER_GATE}), "
            f"ts={order_ts:.3f} (gate >= {TS_CONVERGENCE_ORDER_GATE})"
        )

    finest = ref[-1]
    if not (np.isfinite(finest["tg_l2"]) and np.isfinite(finest["ts_l2"])) or finest["tg_l2"] > L2_REL_GATE_N128 or finest["ts_l2"] > L2_REL_GATE_N128:
        failures.append(
            f"low_ntu N={finest['nx']}: tg_l2={finest['tg_l2']:.3e}, ts_l2={finest['ts_l2']:.3e} > {L2_REL_GATE_N128}"
        )

    # 2. All three LTNE regimes at N = 64
    for r in [row for row in slab_rows if row["nx"] == 64]:
        if not (np.isfinite(r["tg_l2"]) and np.isfinite(r["ts_l2"])) or r["tg_l2"] > L2_REL_GATE_N64 or r["ts_l2"] > L2_REL_GATE_N64:
            failures.append(
                f"{r['name']} N=64: tg_l2={r['tg_l2']:.3e}, ts_l2={r['ts_l2']:.3e} > {L2_REL_GATE_N64}"
            )
        if not np.isfinite(r["flux_err"]) or r["flux_err"] > FLUX_BALANCE_GATE:
            failures.append(
                f"{r['name']} N=64: flux_balance_err={r['flux_err']:.3e} > {FLUX_BALANCE_GATE}"
            )

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Gas and solid temperature profiles across the 3 LTNE regimes (N = 64)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), sharey=True)
    regime_titles = [
        ("low_ntu", "Low NTU (strong LTNE)"),
        ("mid_ntu", "Moderate NTU (balanced LTNE)"),
        ("high_ntu", "High NTU (tighter coupling)"),
    ]
    for ax, (name, title) in zip(axes, regime_titles):
        pr = [r for r in profile_rows if r["name"] == name]
        row = [r for r in slab_rows if r["name"] == name and r["nx"] == 64][0]
        x = np.array([r["x"] for r in pr]) * 1e3  # mm
        ax.plot(x, [r["ts_ex"] for r in pr], "r-", lw=1.8, label=r"$T_s$ analytic")
        ax.plot(x, [r["tg_ex"] for r in pr], "b-", lw=1.8, label=r"$T_g$ analytic")
        ax.scatter(x[::3], [r["ts_num"] for r in pr][::3], color="r", s=22, marker="s", facecolors="none", zorder=4, label=r"$T_s$ PD-CFD")
        ax.scatter(x[::3], [r["tg_num"] for r in pr][::3], color="b", s=22, marker="o", zorder=4, label=r"$T_g$ PD-CFD")
        ax.set_xlabel("x [mm]")
        ax.set_title(f"{title}\nNTU={row['ntu']:.2f}, Re_p={row['re_p']:.0f}, L2=({row['tg_l2']:.2e}, {row['ts_l2']:.2e})", fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Temperature [K]")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(PLOTS / "throughflow_profiles.png", dpi=160)
    plt.close(fig)

    # Plot 2: Grid + horizon convergence (delta = 3*dx -> 0)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    h = 0.1 / nxs
    ax.loglog(h * 1e3, tg_l2s, "bo-", lw=1.6, label=rf"$T_g$ L2 rel err (order {order_tg:.2f})")
    ax.loglog(h * 1e3, ts_l2s, "rs-", lw=1.6, label=rf"$T_s$ L2 rel err (order {order_ts:.2f})")
    ax.loglog(h * 1e3, (h / h[0]) * tg_l2s[0] * 1.4, "k--", lw=1.0, label="O(h) reference")
    ax.loglog(h * 1e3, ((h / h[0]) ** 2) * ts_l2s[0] * 0.6, "k:", lw=1.2, label=r"$O(h^2)$ reference")
    ax.set_xlabel(r"Grid spacing $\Delta x$ [mm] ($\delta = 3 \Delta x$)")
    ax.set_ylabel(r"Relative L2 error $\|T - T_{\mathrm{exact}}\|_2 / (T_{\mathrm{hot}} - T_{\mathrm{in}})$")
    ax.set_title("Steady LTNE porous slab: convergence (low_ntu, Mirror collar)", fontsize=10.5)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "throughflow_convergence.png", dpi=160)
    plt.close(fig)

    print(f"Host: {host} ({arch})")
    print(f"Grid/horizon order (low_ntu): T_g={order_tg:.3f} (gate >= {CONVERGENCE_ORDER_GATE}), T_s={order_ts:.3f} (gate >= {TS_CONVERGENCE_ORDER_GATE})")
    print(f"Finest (N={finest['nx']}): T_g L2={finest['tg_l2']:.4e}, T_s L2={finest['ts_l2']:.4e} (gate <= {L2_REL_GATE_N128:.1e})")
    for r in [row for row in slab_rows if row["nx"] == 64]:
        print(
            f"  {r['name']:8s} N=64 NTU={r['ntu']:.2f} Re_p={r['re_p']:.0f}: "
            f"T_g L2={r['tg_l2']:.3e}, T_s L2={r['ts_l2']:.3e}, flux_err={r['flux_err']:.3e}"
        )

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
