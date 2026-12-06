#!/usr/bin/env python3
"""Rung F3 Gate 3: Transient zero-conduction Schumann (1929) step-response
validation against the analytical Bessel-series solution
(Schumann 1929, J. Franklin Inst. 208(3), 405-416)."""

import argparse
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

SNAP_L2_GATE_N128 = 1.0e-2
SNAP_L2_GATE_N256 = 5.0e-3
BT_L2_GATE_N128 = 1.0e-2
CONVERGENCE_ORDER_GATE = 0.85
ANALYTIC_CROSSCHECK_GATE = 1.0e-12


def schumann_python_reference(y: float, z: float):
    """Independent Python evaluation of Schumann (1929) eqs. (10)-(13) using
    the direct double-sum / Poisson-weight expansion:
      Theta_s(y, z) = exp(-y) sum_{n=0}^inf (y^n/n!) * [1 - exp(-z) sum_{k=0}^n (z^k/k!)]
      Theta_g(y, z) = Theta_s(y, z) + exp(-(y+z)) * I_0(2 sqrt(y z))
    Independent of the Miller-recurrence Bessel implementation in Rust."""
    if z < 0.0:
        return 0.0, 0.0
    if y == 0.0:
        return 1.0, 1.0 - math.exp(-z)
    if z == 0.0:
        return math.exp(-y), 0.0

    # Poisson weights p_n(y) = exp(-y) y^n / n! and q_n(z) = exp(-z) z^n / n!
    # Tail probability P(Z > n) = 1 - sum_{k=0}^n q_k(z).
    # For numerical accuracy when n < z, compute upper tail directly if needed.
    max_n = int(max(60, y + 12.0 * math.sqrt(y) + 40, z + 12.0 * math.sqrt(z) + 40))

    # Build normalized Poisson PMFs via log-gamma to avoid overflow for any y, z.
    p = [math.exp(-y + n * math.log(y) - math.lgamma(n + 1)) for n in range(max_n + 1)]
    q = [math.exp(-z + n * math.log(z) - math.lgamma(n + 1)) for n in range(max_n + 1)]

    # Upper tail tail[n] = sum_{k=n+1}^{max_n} q[k]
    tail = [0.0] * (max_n + 1)
    acc = 0.0
    for n in range(max_n - 1, -1, -1):
        acc += q[n + 1]
        tail[n] = acc

    theta_s = sum(p[n] * tail[n] for n in range(max_n + 1))
    diag = sum(p[n] * q[n] for n in range(max_n + 1))
    theta_g = theta_s + diag
    return min(max(theta_g, 0.0), 1.0), min(max(theta_s, 0.0), 1.0)


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f3_schumann"]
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

    summaries, snapshots, profiles, breakthroughs = [], [], [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "SUMMARY":
            summaries.append({
                "name": p[1],
                "nx": int(p[2]),
                "ntu": float(p[3]),
                "re_p": float(p[4]),
                "nu": float(p[5]),
                "snap_tg_l2": float(p[6]),
                "snap_ts_l2": float(p[7]),
                "snap_tg_linf": float(p[8]),
                "snap_ts_linf": float(p[9]),
                "bt_tg_l2": float(p[10]),
                "bt_ts_l2": float(p[11]),
                "steps": int(p[12]),
                "wall_s": float(p[13]),
            })
        elif tag == "SNAPSHOT":
            snapshots.append({
                "name": p[1],
                "nx": int(p[2]),
                "z_ref": float(p[3]),
                "ntu": float(p[4]),
                "tg_l2": float(p[5]),
                "ts_l2": float(p[6]),
                "tg_linf": float(p[7]),
                "ts_linf": float(p[8]),
            })
        elif tag == "PROFILE":
            profiles.append({
                "name": p[1],
                "nx": int(p[2]),
                "z_ref": float(p[3]),
                "x": float(p[4]),
                "y": float(p[5]),
                "tg_num": float(p[6]),
                "tg_ex": float(p[7]),
                "ts_num": float(p[8]),
                "ts_ex": float(p[9]),
            })
        elif tag == "BREAKTHROUGH":
            breakthroughs.append({
                "name": p[1],
                "nx": int(p[2]),
                "y_out": float(p[3]),
                "z_out": float(p[4]),
                "tg_num": float(p[5]),
                "tg_ex": float(p[6]),
                "ts_num": float(p[7]),
                "ts_ex": float(p[8]),
            })

    failures = []

    # 0. Independent Python cross-check of Rust Schumann Bessel-series evaluator
    max_analytic_diff = 0.0
    for r in breakthroughs[::4]:
        if r["z_out"] >= 0.0:
            tg_py, ts_py = schumann_python_reference(r["y_out"], r["z_out"])
            max_analytic_diff = max(
                max_analytic_diff,
                abs(tg_py - r["tg_ex"]),
                abs(ts_py - r["ts_ex"]),
            )
    if not math.isfinite(max_analytic_diff) or max_analytic_diff > ANALYTIC_CROSSCHECK_GATE:
        failures.append(
            f"Analytic cross-check diff={max_analytic_diff:.3e} > {ANALYTIC_CROSSCHECK_GATE:.1e}"
        )

    # 1. Spatial grid convergence on ntu2 (N_x = 32, 64, 128, 256)
    ref = sorted([r for r in summaries if r["name"] == "ntu2"], key=lambda r: r["nx"])
    nxs = np.array([r["nx"] for r in ref], dtype=float)
    tg_l2s = np.array([r["snap_tg_l2"] for r in ref])
    ts_l2s = np.array([r["snap_ts_l2"] for r in ref])
    order_tg = -np.polyfit(np.log(nxs), np.log(tg_l2s), 1)[0]
    order_ts = -np.polyfit(np.log(nxs), np.log(ts_l2s), 1)[0]

    if (
        not (np.isfinite(order_tg) and np.isfinite(order_ts))
        or order_tg < CONVERGENCE_ORDER_GATE
        or order_ts < CONVERGENCE_ORDER_GATE
    ):
        failures.append(
            f"Grid convergence order (ntu2): tg={order_tg:.3f}, ts={order_ts:.3f} < {CONVERGENCE_ORDER_GATE}"
        )

    for i in range(len(ref) - 1):
        if not (ref[i + 1]["snap_tg_l2"] < ref[i]["snap_tg_l2"] and ref[i + 1]["snap_ts_l2"] < ref[i]["snap_ts_l2"]):
            failures.append(
                f"Non-monotonic grid refinement between N={ref[i]['nx']} and N={ref[i+1]['nx']}"
            )

    finest = ref[-1]
    if (
        not (np.isfinite(finest["snap_tg_l2"]) and np.isfinite(finest["snap_ts_l2"]))
        or finest["snap_tg_l2"] > SNAP_L2_GATE_N256
        or finest["snap_ts_l2"] > SNAP_L2_GATE_N256
    ):
        failures.append(
            f"ntu2 N={finest['nx']}: snap_tg_l2={finest['snap_tg_l2']:.3e}, "
            f"snap_ts_l2={finest['snap_ts_l2']:.3e} > {SNAP_L2_GATE_N256:.1e}"
        )

    # 2. All NTU regimes + live Wakao-Kaguei at N_x = 128
    for r in [row for row in summaries if row["nx"] == 128]:
        if (
            not (np.isfinite(r["snap_tg_l2"]) and np.isfinite(r["snap_ts_l2"]))
            or r["snap_tg_l2"] > SNAP_L2_GATE_N128
            or r["snap_ts_l2"] > SNAP_L2_GATE_N128
        ):
            failures.append(
                f"{r['name']} N=128: snap L2=({r['snap_tg_l2']:.3e}, {r['snap_ts_l2']:.3e}) > {SNAP_L2_GATE_N128:.1e}"
            )
        if (
            not (np.isfinite(r["bt_tg_l2"]) and np.isfinite(r["bt_ts_l2"]))
            or r["bt_tg_l2"] > BT_L2_GATE_N128
            or r["bt_ts_l2"] > BT_L2_GATE_N128
        ):
            failures.append(
                f"{r['name']} N=128: breakthrough L2=({r['bt_tg_l2']:.3e}, {r['bt_ts_l2']:.3e}) > {BT_L2_GATE_N128:.1e}"
            )

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Outlet breakthrough curves across NTU regimes + Wakao-Kaguei (N=128)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    case_styles = [
        ("ntu1", r"NTU = 1.0 (const $h_v$)", "tab:blue"),
        ("ntu2", r"NTU = 2.0 (const $h_v$)", "tab:orange"),
        ("ntu4", r"NTU = 4.0 (const $h_v$)", "tab:green"),
        ("wakao_ntu2", r"NTU = 2.0 (Wakao–Kaguei)", "tab:red"),
    ]
    for name, label, color in case_styles:
        rows = [r for r in breakthroughs if r["name"] == name]
        z = np.array([r["z_out"] for r in rows])
        tg_num = np.array([r["tg_num"] for r in rows])
        tg_ex = np.array([r["tg_ex"] for r in rows])
        ts_num = np.array([r["ts_num"] for r in rows])
        ts_ex = np.array([r["ts_ex"] for r in rows])

        # Smooth analytical curve for z >= 0
        y_out = rows[0]["y_out"]
        z_fine = np.linspace(0.0, z.max(), 300)
        ex_fine = [schumann_python_reference(y_out, zv) for zv in z_fine]
        tg_fine = [e[0] for e in ex_fine]
        ts_fine = [e[1] for e in ex_fine]

        ls = "--" if name == "wakao_ntu2" else "-"
        marker = "x" if name == "wakao_ntu2" else "o"
        ms = 24 if name == "wakao_ntu2" else 18

        if name != "wakao_ntu2":
            axes[0].plot(z_fine, tg_fine, color=color, ls=ls, lw=1.6, alpha=0.85)
            axes[1].plot(z_fine, ts_fine, color=color, ls=ls, lw=1.6, alpha=0.85)
        axes[0].scatter(z[::3], tg_num[::3], color=color, s=ms, marker=marker, label=label, zorder=4)
        axes[1].scatter(z[::3], ts_num[::3], color=color, s=ms, marker=marker, label=label, zorder=4)

    axes[0].axvline(0.0, color="k", ls=":", lw=1.0, alpha=0.5)
    axes[1].axvline(0.0, color="k", ls=":", lw=1.0, alpha=0.5)
    axes[0].set_title(r"Outlet gas breakthrough $\Theta_g(L, z)$ (solid: Schumann 1929)")
    axes[1].set_title(r"Outlet solid breakthrough $\Theta_s(L, z)$ (solid: Schumann 1929)")
    for ax in axes:
        ax.set_xlabel(r"Retarded dimensionless time $z = (t - x/u_g)/\tau_s$")
        ax.set_ylim(-0.04, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"Normalized temperature $\Theta = (T - T_0)/(T_{\mathrm{in}} - T_0)$")
    axes[1].legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS / "schumann_breakthrough.png", dpi=160)
    plt.close(fig)

    # Plot 2: Transient spatial profiles at z_ref in {1.0, 2.0, 3.0} across NTU = 1, 2, 4
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), sharey=True)
    panel_meta = [
        ("ntu1", "NTU = 1.0"),
        ("ntu2", "NTU = 2.0"),
        ("ntu4", "NTU = 4.0"),
    ]
    z_colors = {1.0: "tab:blue", 2.0: "tab:orange", 3.0: "tab:green"}
    for ax, (name, title) in zip(axes, panel_meta):
        srow = [r for r in summaries if r["name"] == name and r["nx"] == 128][0]
        for z_ref, col in z_colors.items():
            pr = [r for r in profiles if r["name"] == name and abs(r["z_ref"] - z_ref) < 1e-6]
            x_mm = np.array([r["x"] for r in pr]) * 1e3
            ax.plot(x_mm, [r["tg_ex"] for r in pr], color=col, ls="-", lw=1.6, label=rf"$T_g$ ($z_{{\mathrm{{ref}}}}={z_ref:.0f}$)")
            ax.plot(x_mm, [r["ts_ex"] for r in pr], color=col, ls="--", lw=1.4, label=rf"$T_s$ ($z_{{\mathrm{{ref}}}}={z_ref:.0f}$)")
            ax.scatter(x_mm[::6], [r["tg_num"] for r in pr][::6], color=col, s=18, marker="o", zorder=4)
            ax.scatter(x_mm[::6], [r["ts_num"] for r in pr][::6], color=col, s=18, marker="s", facecolors="none", zorder=4)
        ax.set_xlabel("Axial coordinate $x$ [mm]")
        ax.set_title(
            f"{title} (N=128)\n"
            f"max L2=({srow['snap_tg_l2']:.2e}, {srow['snap_ts_l2']:.2e})",
            fontsize=9.5,
        )
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"Normalized temperature $\Theta$")
    axes[0].legend(fontsize=7.2, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS / "schumann_profiles.png", dpi=160)
    plt.close(fig)

    # Plot 3: Spatial grid convergence (N_x = 32, 64, 128, 256) at NTU = 2.0
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    h_mm = (0.10 / nxs) * 1e3
    ax.loglog(h_mm, tg_l2s, "bo-", lw=1.6, label=rf"$\Theta_g$ max-snapshot L2 (order {order_tg:.2f})")
    ax.loglog(h_mm, ts_l2s, "rs-", lw=1.6, label=rf"$\Theta_s$ max-snapshot L2 (order {order_ts:.2f})")
    ax.loglog(h_mm, 1.4 * tg_l2s[0] * (h_mm / h_mm[0]), "k--", lw=1.0, label=r"$O(\Delta x)$ reference")
    ax.loglog(h_mm, 0.7 * ts_l2s[0] * (h_mm / h_mm[0]) ** 2, "k:", lw=1.0, label=r"$O(\Delta x^2)$ reference")
    ax.set_xlabel(r"Grid spacing $\Delta x$ [mm]")
    ax.set_ylabel(r"Max-snapshot L2 error $\|\Theta - \Theta_{\mathrm{Schumann}}\|_2$")
    ax.set_title(r"Schumann (1929) step response: grid convergence (NTU = 2.0)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.2)
    fig.tight_layout()
    fig.savefig(PLOTS / "schumann_convergence.png", dpi=160)
    plt.close(fig)

    print(f"Host: {host} ({arch})")
    print(f"Analytic cross-check max diff (Rust vs Python): {max_analytic_diff:.3e} (gate <= {ANALYTIC_CROSSCHECK_GATE:.1e})")
    print(f"Grid convergence order (ntu2, N=32..256): T_g={order_tg:.3f}, T_s={order_ts:.3f} (gate >= {CONVERGENCE_ORDER_GATE})")
    print(
        f"Finest (ntu2 N={finest['nx']}): snap L2 T_g={finest['snap_tg_l2']:.4e}, "
        f"T_s={finest['snap_ts_l2']:.4e} (gate <= {SNAP_L2_GATE_N256:.1e})"
    )
    for r in [row for row in summaries if row["nx"] == 128]:
        print(
            f"  {r['name']:11s} N=128 NTU={r['ntu']:.2f}: "
            f"snap L2=({r['snap_tg_l2']:.3e}, {r['snap_ts_l2']:.3e}), "
            f"bt L2=({r['bt_tg_l2']:.3e}, {r['bt_ts_l2']:.3e}), wall={r['wall_s']:.2f}s"
        )

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
