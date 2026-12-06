#!/usr/bin/env python3
"""Rung F2 Stiff-Drag Verification: Point-implicit Darcy-Forchheimer stability,
non-stiff agreement with explicit RK3, temporal convergence, and high-phi /
high-speed steady porous-slab pressure drop."""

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

MIN_TIME_ORDER = 0.95
MAX_NONSTIFF_DIFF = 5e-3
MAX_MOM_ERR = 1e-13
MAX_SLAB_ERR = 0.03
MAX_LOAD_ERR = 0.03


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f2_stiff_drag"]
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

    conv_rows, stab_rows, slab_rows, grid_rows, neg_rows = [], [], [], [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "NON_STIFF_CONV":
            conv_rows.append({
                "steps": int(p[1]),
                "dt": float(p[2]),
                "dt_over_tau": float(p[3]),
                "u_exact": float(p[4]),
                "u_exp": float(p[5]),
                "u_imp": float(p[6]),
                "err_exp": float(p[7]),
                "err_imp": float(p[8]),
                "diff_ie": float(p[9]),
            })
        elif p[0] == "STIFF_STABILITY":
            stab_rows.append({
                "ratio": float(p[1]),
                "tau": float(p[2]),
                "dt": float(p[3]),
                "exp_ok": int(p[4]) == 1,
                "exp_u": float(p[5]),
                "imp_ok": int(p[6]) == 1,
                "imp_u": float(p[7]),
                "imp_pmin": float(p[8]),
                "mom_err": float(p[9]),
            })
        elif p[0] == "STIFF_SLAB":
            slab_rows.append({
                "phi": float(p[1]),
                "tau": float(p[2]),
                "dt_cfl": float(p[3]),
                "stiffness": float(p[4]),
                "dp_sim": float(p[5]),
                "dp_analytic": float(p[6]),
                "rel_err": float(p[7]),
                "load_ratio": float(p[8]),
            })
        elif p[0] == "STIFF_GRID_CONV":
            grid_rows.append({
                "nx": int(p[1]),
                "tau": float(p[2]),
                "dt_cfl": float(p[3]),
                "stiffness": float(p[4]),
                "dp_sim": float(p[5]),
                "dp_analytic": float(p[6]),
                "rel_err": float(p[7]),
                "load_ratio": float(p[8]),
            })
        elif p[0] == "STIFF_NEG_CTRL":
            neg_rows.append({
                "nx": int(p[1]),
                "phi": float(p[2]),
                "tau": float(p[3]),
                "exp_ok": int(p[4]) == 1,
            })

    failures = []

    # 1. Temporal convergence order of PointImplicit & non-stiff agreement with Explicit.
    dts = np.array([r["dt"] for r in conv_rows])
    err_imp = np.array([r["err_imp"] for r in conv_rows])
    diff_ie = np.array([r["diff_ie"] for r in conv_rows])
    orders = np.log(err_imp[:-1] / err_imp[1:]) / np.log(dts[:-1] / dts[1:])
    finest_order = float(orders[-1])
    finest_diff = float(diff_ie[-1])
    if finest_order < MIN_TIME_ORDER:
        failures.append(f"NON_STIFF_CONV temporal order={finest_order:.3f} < {MIN_TIME_ORDER}")
    if finest_diff > MAX_NONSTIFF_DIFF:
        failures.append(f"NON_STIFF_CONV finest |u_imp-u_exp|/u_exact={finest_diff:.3e} > {MAX_NONSTIFF_DIFF}")

    # 2. Stiff stability sweep.
    for r in stab_rows:
        if not r["imp_ok"] or r["imp_pmin"] <= 0.0 or r["imp_u"] < 0.0:
            failures.append(f"STIFF_STABILITY PointImplicit failed at dt/tau={r['ratio']:.1f}")
        if not np.isfinite(r["mom_err"]) or r["mom_err"] > MAX_MOM_ERR:
            failures.append(f"STIFF_STABILITY mom_err={r['mom_err']:.3e} > {MAX_MOM_ERR} at dt/tau={r['ratio']:.1f}")
        if r["ratio"] >= 5.0 and r["exp_ok"] and abs(r["exp_u"]) < 1e3 and r["exp_u"] >= 0.0:
            failures.append(f"STIFF_STABILITY Explicit unexpectedly stayed bounded at dt/tau={r['ratio']:.1f}")

    # 3. Stiff slab steady pressure drop & load transfer.
    for r in slab_rows:
        if r["rel_err"] > MAX_SLAB_ERR:
            failures.append(f"STIFF_SLAB phi={r['phi']:.2f} rel_err={r['rel_err']:.4f} > {MAX_SLAB_ERR}")
        if abs(r["load_ratio"] - 1.0) > MAX_LOAD_ERR:
            failures.append(f"STIFF_SLAB phi={r['phi']:.2f} load_ratio={r['load_ratio']:.4f}")
        if r["stiffness"] <= 2.5:
            failures.append(f"STIFF_SLAB phi={r['phi']:.2f} not stiff enough: dt/tau={r['stiffness']:.2f}")

    # 4. Stiff slab grid convergence.
    grid_errs = [r["rel_err"] for r in grid_rows]
    if grid_errs[-1] > MAX_SLAB_ERR:
        failures.append(f"STIFF_GRID_CONV finest nx={grid_rows[-1]['nx']} rel_err={grid_errs[-1]:.4f} > {MAX_SLAB_ERR}")
    if not (grid_errs[0] >= grid_errs[1] >= grid_errs[2]):
        failures.append(f"STIFF_GRID_CONV non-monotonic errors: {grid_errs}")

    # 5. Negative control: explicit RK3 must fail on stiff slab at acoustic CFL.
    for r in neg_rows:
        if r["exp_ok"]:
            failures.append("STIFF_NEG_CTRL explicit RK3 unexpectedly succeeded on stiff slab")

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Non-stiff temporal convergence + Stiff stability & momentum conservation.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    ax1.loglog(dts, err_imp, "o-", lw=2.0, color="#1f77b4", label="PointImplicit vs analytic")
    ax1.loglog(dts, diff_ie, "s--", lw=1.8, color="#ff7f0e", label="|PointImplicit − Explicit| / u_exact")
    ref_line = err_imp[0] * (dts / dts[0])
    ax1.loglog(dts, ref_line, "k:", lw=1.2, label="O(Δt) reference")
    ax1.set_xlabel("Timestep Δt [s]")
    ax1.set_ylabel("Relative velocity error")
    ax1.set_title(f"Non-Stiff Temporal Convergence (order = {finest_order:.2f})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ratios = np.array([r["ratio"] for r in stab_rows])
    imp_u = np.array([max(r["imp_u"], 1e-16) for r in stab_rows])
    exp_ok = np.array([r["exp_ok"] and 0.0 <= r["exp_u"] < 1e3 for r in stab_rows])
    exp_u = np.array([max(r["exp_u"], 1e-16) if ok else np.nan for r, ok in zip(stab_rows, exp_ok)])

    ax2.loglog(ratios, imp_u, "o-", lw=2.0, color="#2ca02c", label="PointImplicit (stable to Δt/τ = 1000)")
    ax2.loglog(ratios[exp_ok], exp_u[exp_ok], "x--", ms=7, lw=1.8, color="#d62728", label="Explicit RK3 (blows up for Δt/τ ≥ 3)")
    ax2.axvline(2.51, color="#d62728", ls=":", lw=1.3, label="RK3 linear limit (Δt/τ ≈ 2.51)")
    ax2.set_xlabel("Stiffness ratio Δt / τ_drag")
    ax2.set_ylabel("Post-relaxation speed u_g [m/s]")
    ax2.set_title(f"Stiff Relaxation Stability (φ=0.50, u=10 m/s, {host})")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="best", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(PLOTS / "stiff_drag_stability_convergence.png", dpi=150)
    plt.close(fig)

    # Plot 2: Stiff slab pressure-drop error across phi and grid resolution.
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.2))

    phis = [r["phi"] for r in slab_rows]
    errs_phi = [100.0 * r["rel_err"] for r in slab_rows]
    stiffs_phi = [r["stiffness"] for r in slab_rows]
    bars = ax1.bar([f"φ={p:.2f}\n(Δt/τ={s:.1f})" for p, s in zip(phis, stiffs_phi)], errs_phi, color="#1f77b4", width=0.5)
    ax1.axhline(100.0 * MAX_SLAB_ERR, color="k", ls=":", lw=1.2, label=f"Pass band ({100*MAX_SLAB_ERR:.0f}%)")
    for b, e in zip(bars, errs_phi):
        ax1.text(b.get_x() + b.get_width() / 2, e + 0.05, f"{e:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax1.set_ylabel("Relative Δp error vs analytic [%]")
    ax1.set_title("Stiff Porous Slab (u = 10 m/s, τ_drag ~ 0.3 μs)")
    ax1.set_ylim(0, 100.0 * MAX_SLAB_ERR * 1.25)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    nxs = np.array([r["nx"] for r in grid_rows])
    gerrs = np.array([100.0 * r["rel_err"] for r in grid_rows])
    ax2.plot(nxs, gerrs, "o-", lw=2.0, color="#2ca02c", label="PointImplicit RK3 (cfl = 0.4)")
    ax2.axhline(100.0 * MAX_SLAB_ERR, color="k", ls=":", lw=1.2, label=f"Pass band ({100*MAX_SLAB_ERR:.0f}%)")
    ax2.set_xlabel("Grid resolution N_x")
    ax2.set_ylabel("Relative Δp error vs analytic [%]")
    ax2.set_title(f"Stiff Slab Grid Convergence (φ=0.50, {host})")
    ax2.set_xticks(nxs)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS / "stiff_slab_verification.png", dpi=150)
    plt.close(fig)

    print(f"NON_STIFF_CONV   finest_order={finest_order:.3f}  finest_diff_vs_explicit={finest_diff:.3e}")
    print(f"STIFF_STABILITY  max_ratio={ratios[-1]:.0f}  max_mom_err={max(r['mom_err'] for r in stab_rows):.3e}")
    for r in slab_rows:
        print(f"STIFF_SLAB       phi={r['phi']:.2f}  tau={r['tau']:.3e}  dt/tau={r['stiffness']:.2f}  rel_err={r['rel_err']:.4e}  load={r['load_ratio']:.4f}")
    for r in grid_rows:
        print(f"STIFF_GRID_CONV  nx={r['nx']:3d}  dt/tau={r['stiffness']:.2f}  rel_err={r['rel_err']:.4e}")
    for r in neg_rows:
        print(f"STIFF_NEG_CTRL   nx={r['nx']:3d}  phi={r['phi']:.2f}  explicit_ok={r['exp_ok']}")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
