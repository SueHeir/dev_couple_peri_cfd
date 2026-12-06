#!/usr/bin/env python3
"""Rung F2 Addendum Gate: Quasi-steady and dual-time sub-cycled porous-flow
advance driver across a 10^4x macroscopic-to-acoustic timestep-ratio sweep."""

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

# Pass bands
MAX_DF_ANALYTIC_ERR = 0.02     # 2.0 % vs compressible Darcy-Forchheimer integral
MAX_DF_RK3_ERR = 1.0e-3        # 0.1 % vs explicit RK3 steady reference
MAX_DF_PROF_L2 = 1.0e-3        # 0.1 % axial pressure profile L2 vs explicit RK3
MAX_LOAD_ERR = 0.02            # 2.0 % total load transfer F_total / (dp * A)
MAX_DF_FINEST_ERR = 0.01       # 1.0 % at N_x = 160
MIN_NEG_CTRL_ERR = 0.10        # truncated 5-step run must leave >= 10 % error

MAX_LTNE_L2_ANA = 1.5e-2       # 1.5 % vs Amiri-Vafai / Nield-Bejan analytic
MAX_LTNE_L2_RK3 = 2.0e-3       # 0.2 % vs explicit RK3 steady reference
MAX_LTNE_FLUX_ERR = 2.0e-2     # 2.0 % global steady heat-flux balance

MIN_BDF1_ORDER = 0.90
MIN_BDF2_ORDER = 1.80
MAX_BDF2_FINEST_ERR = 2.0e-3


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f2_quasi_steady_advance"]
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

    df_ref = None
    df_sweep = []
    df_grid = []
    neg_ctrl = None
    ltne_ref = None
    ltne_qs = []
    ltne_prof = []
    dt_trans = []

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "DF_EXP_REF":
            df_ref = {
                "nx": int(p[1]),
                "dp_ref": float(p[2]),
                "dp_ana": float(p[3]),
                "rel_err": float(p[4]),
                "steps_ref": int(p[5]),
                "dt_cfl": float(p[6]),
                "load_ratio": float(p[7]),
            }
        elif tag == "DF_RATIO_SWEEP":
            df_sweep.append({
                "mode": p[1],
                "ratio_target": float(p[2]),
                "ratio_actual": float(p[3]),
                "dt_solid": float(p[4]),
                "dt_acoustic": float(p[5]),
                "substeps_cold": int(p[6]),
                "substeps_warm": int(p[7]),
                "speedup": float(p[8]),
                "converged": int(p[9]) == 1,
                "dp_sim": float(p[10]),
                "dp_ana": float(p[11]),
                "rel_err_ana": float(p[12]),
                "rel_err_rk3": float(p[13]),
                "prof_l2_rk3": float(p[14]),
                "load_ratio": float(p[15]),
                "res_ratio": float(p[16]),
            })
        elif tag == "DF_GRID_CONV":
            df_grid.append({
                "nx": int(p[1]),
                "ratio_actual": float(p[2]),
                "substeps": int(p[3]),
                "dp_sim": float(p[4]),
                "dp_ana": float(p[5]),
                "rel_err": float(p[6]),
            })
        elif tag == "NEG_CTRL":
            neg_ctrl = {
                "max_substeps": int(p[1]),
                "converged": int(p[2]) == 1,
                "dp_sim": float(p[3]),
                "dp_ana": float(p[4]),
                "rel_err": float(p[5]),
            }
        elif tag == "LTNE_EXP_REF":
            ltne_ref = {
                "nx": int(p[1]),
                "l2_tg": float(p[2]),
                "l2_ts": float(p[3]),
                "flux_bal": float(p[4]),
                "steps_ref": int(p[5]),
            }
        elif tag == "LTNE_QUASI_STEADY":
            ltne_qs.append({
                "nx": int(p[1]),
                "ratio_target": float(p[2]),
                "ratio_actual": float(p[3]),
                "dt_solid": float(p[4]),
                "macro_steps": int(p[5]),
                "total_substeps": int(p[6]),
                "mean_sub": float(p[7]),
                "l2_tg": float(p[8]),
                "l2_ts": float(p[9]),
                "l2_tg_rk3": float(p[10]),
                "l2_ts_rk3": float(p[11]),
                "flux_bal": float(p[12]),
            })
        elif tag == "LTNE_PROFILE":
            ltne_prof.append({
                "x": float(p[1]),
                "tg_qs": float(p[2]),
                "ts_qs": float(p[3]),
                "tg_rk3": float(p[4]),
                "ts_rk3": float(p[5]),
                "tg_ana": float(p[6]),
                "ts_ana": float(p[7]),
            })
        elif tag == "DUAL_TIME_TRANSIENT":
            dt_trans.append({
                "scheme": p[1],
                "n_macro": int(p[2]),
                "dt_solid": float(p[3]),
                "ratio_actual": float(p[4]),
                "u_sim": float(p[5]),
                "u_rk3": float(p[6]),
                "u_ana": float(p[7]),
                "err_rk3": float(p[8]),
                "err_ana": float(p[9]),
                "substeps": int(p[10]),
            })

    failures = []

    # ── Gate 1 checks ────────────────────────────────────────────────────────
    if df_ref is None or not df_sweep:
        failures.append("Missing DF_EXP_REF or DF_RATIO_SWEEP data")
    else:
        qs_rows = [r for r in df_sweep if r["mode"] == "quasi_steady"]
        dt_rows = [r for r in df_sweep if r["mode"] == "dual_time_bdf2"]
        max_ratio = max(r["ratio_actual"] for r in qs_rows)
        if max_ratio < 9500.0:
            failures.append(f"DF max ratio {max_ratio:.1f} < 9500")
        for r in df_sweep:
            tag = f"{r['mode']}@{r['ratio_target']:.0f}x"
            if not r["converged"]:
                failures.append(f"{tag}: did not converge")
            if r["rel_err_ana"] > MAX_DF_ANALYTIC_ERR:
                failures.append(f"{tag}: dp rel_err_ana={r['rel_err_ana']:.4e} > {MAX_DF_ANALYTIC_ERR}")
            if r["rel_err_rk3"] > MAX_DF_RK3_ERR:
                failures.append(f"{tag}: dp rel_err_rk3={r['rel_err_rk3']:.4e} > {MAX_DF_RK3_ERR}")
            if r["prof_l2_rk3"] > MAX_DF_PROF_L2:
                failures.append(f"{tag}: prof_l2_rk3={r['prof_l2_rk3']:.4e} > {MAX_DF_PROF_L2}")
            if abs(r["load_ratio"] - 1.0) > MAX_LOAD_ERR:
                failures.append(f"{tag}: load_ratio={r['load_ratio']:.5f} outside 1+-{MAX_LOAD_ERR}")
        for r in qs_rows:
            if r["substeps_warm"] >= 0.25 * r["substeps_cold"]:
                failures.append(
                    f"quasi_steady@{r['ratio_target']:.0f}x: warm={r['substeps_warm']} not << cold={r['substeps_cold']}"
                )

    if len(df_grid) < 3:
        failures.append("Missing DF_GRID_CONV rows")
    else:
        errs = [r["rel_err"] for r in sorted(df_grid, key=lambda x: x["nx"])]
        if not (errs[0] > errs[1] > errs[2]):
            failures.append(f"DF_GRID_CONV not monotonic: {errs}")
        if errs[-1] > MAX_DF_FINEST_ERR:
            failures.append(f"DF_GRID_CONV finest err={errs[-1]:.4e} > {MAX_DF_FINEST_ERR}")

    if neg_ctrl is None:
        failures.append("Missing NEG_CTRL row")
    else:
        if neg_ctrl["converged"]:
            failures.append("NEG_CTRL falsely reported converged=1")
        if neg_ctrl["rel_err"] < MIN_NEG_CTRL_ERR:
            failures.append(f"NEG_CTRL rel_err={neg_ctrl['rel_err']:.4e} < {MIN_NEG_CTRL_ERR}")

    # ── Gate 2 checks ────────────────────────────────────────────────────────
    if ltne_ref is None or not ltne_qs:
        failures.append("Missing LTNE_EXP_REF or LTNE_QUASI_STEADY data")
    else:
        for r in ltne_qs:
            tag = f"LTNE@{r['ratio_target']:.0f}x"
            if r["l2_tg"] > MAX_LTNE_L2_ANA or r["l2_ts"] > MAX_LTNE_L2_ANA:
                failures.append(f"{tag}: L2 vs analytic ({r['l2_tg']:.4e}, {r['l2_ts']:.4e}) > {MAX_LTNE_L2_ANA}")
            if r["l2_tg_rk3"] > MAX_LTNE_L2_RK3 or r["l2_ts_rk3"] > MAX_LTNE_L2_RK3:
                failures.append(f"{tag}: L2 vs RK3 ({r['l2_tg_rk3']:.4e}, {r['l2_ts_rk3']:.4e}) > {MAX_LTNE_L2_RK3}")
            if r["flux_bal"] > MAX_LTNE_FLUX_ERR:
                failures.append(f"{tag}: flux_bal={r['flux_bal']:.4e} > {MAX_LTNE_FLUX_ERR}")

    # ── Gate 3 checks ────────────────────────────────────────────────────────
    bdf1 = sorted([r for r in dt_trans if r["scheme"] == "bdf1"], key=lambda x: x["n_macro"])
    bdf2 = sorted([r for r in dt_trans if r["scheme"] == "bdf2"], key=lambda x: x["n_macro"])
    ord_bdf1 = float("nan")
    ord_bdf2 = float("nan")
    if len(bdf1) < 2 or len(bdf2) < 2:
        failures.append("Missing DUAL_TIME_TRANSIENT rows")
    else:
        ord_bdf1 = math.log2(bdf1[-2]["err_ana"] / bdf1[-1]["err_ana"])
        ord_bdf2 = math.log2(bdf2[-2]["err_ana"] / bdf2[-1]["err_ana"])
        if ord_bdf1 < MIN_BDF1_ORDER:
            failures.append(f"BDF1 order={ord_bdf1:.3f} < {MIN_BDF1_ORDER}")
        if ord_bdf2 < MIN_BDF2_ORDER:
            failures.append(f"BDF2 order={ord_bdf2:.3f} < {MIN_BDF2_ORDER}")
        if bdf2[-1]["err_rk3"] > MAX_BDF2_FINEST_ERR:
            failures.append(f"BDF2 finest err_rk3={bdf2[-1]['err_rk3']:.4e} > {MAX_BDF2_FINEST_ERR}")
        if bdf2[-1]["err_ana"] > MAX_BDF2_FINEST_ERR:
            failures.append(f"BDF2 finest err_ana={bdf2[-1]['err_ana']:.4e} > {MAX_BDF2_FINEST_ERR}")

    # ── Plots ────────────────────────────────────────────────────────────────
    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Darcy-Forchheimer 10^4x sweep (accuracy + substep scaling)
    qs_rows = sorted([r for r in df_sweep if r["mode"] == "quasi_steady"], key=lambda x: x["ratio_target"])
    dt_rows = sorted([r for r in df_sweep if r["mode"] == "dual_time_bdf2"], key=lambda x: x["ratio_target"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.loglog([r["ratio_actual"] for r in qs_rows], [r["rel_err_ana"] for r in qs_rows],
               "o-", label="Quasi-steady vs analytic", lw=2)
    ax1.loglog([r["ratio_actual"] for r in qs_rows], [max(r["rel_err_rk3"], 1e-12) for r in qs_rows],
               "s--", label="Quasi-steady vs explicit RK3", lw=1.8)
    ax1.loglog([r["ratio_actual"] for r in dt_rows], [r["rel_err_ana"] for r in dt_rows],
               "^-", label="Dual-time BDF2 vs analytic", lw=2)
    ax1.loglog([r["ratio_actual"] for r in dt_rows], [max(r["rel_err_rk3"], 1e-12) for r in dt_rows],
               "d--", label="Dual-time BDF2 vs explicit RK3", lw=1.8)
    ax1.axhline(MAX_DF_ANALYTIC_ERR, color="tab:red", ls=":", label="2% analytic band")
    ax1.axhline(MAX_DF_RK3_ERR, color="tab:gray", ls=":", label="0.1% RK3 band")
    ax1.set_xlabel(r"Timestep ratio $\Delta t_{\mathrm{solid}} / \Delta t_{\mathrm{acoustic}}$")
    ax1.set_ylabel(r"Relative $\Delta p$ error")
    ax1.set_title(r"1-D Darcy–Forchheimer accuracy across $10^4\times$ sweep")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(fontsize=8, loc="lower left")

    ratios_arr = np.array([r["ratio_actual"] for r in qs_rows])
    ax2.loglog(ratios_arr, [r["substeps_cold"] for r in qs_rows], "o-", lw=2, label="Quasi-steady (cold start)")
    ax2.loglog(ratios_arr, [r["substeps_warm"] for r in qs_rows], "s-", lw=2, label="Quasi-steady (warm start)")
    ax2.loglog(ratios_arr, ratios_arr, "k--", lw=1.5, label=r"Explicit acoustic ($N = \Delta t_{\mathrm{solid}}/\Delta t_{\mathrm{acoustic}}$)")
    ax2.set_xlabel(r"Timestep ratio $\Delta t_{\mathrm{solid}} / \Delta t_{\mathrm{acoustic}}$")
    ax2.set_ylabel("CFD substeps per macroscopic solid step")
    ax2.set_title(r"$O(1)$ substeps vs. $O(\Delta t_{\mathrm{solid}}/\Delta t_{\mathrm{acoustic}})$ explicit")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(f"Quasi-Steady & Dual-Time Darcy–Forchheimer Sweep ({host}, {arch})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "df_ratio_sweep.png", dpi=150)
    plt.close(fig)

    # Plot 2: Steady LTNE throughflow slab at 10^4x
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    xs = [r["x"] for r in ltne_prof]
    ax1.plot(xs, [r["tg_ana"] for r in ltne_prof], "k-", lw=2, label=r"$T_g$ analytic (Amiri–Vafai)")
    ax1.plot(xs, [r["ts_ana"] for r in ltne_prof], "k--", lw=2, label=r"$T_s$ analytic (Amiri–Vafai)")
    ax1.plot(xs[::3], [r["tg_qs"] for r in ltne_prof[::3]], "o", ms=5, label=r"$T_g$ quasi-steady ($10^4\times$)")
    ax1.plot(xs[::3], [r["ts_qs"] for r in ltne_prof[::3]], "s", ms=5, label=r"$T_s$ quasi-steady ($10^4\times$)")
    ax1.plot(xs[1::4], [r["tg_rk3"] for r in ltne_prof[1::4]], "x", ms=5, label=r"$T_g$ explicit RK3")
    ax1.plot(xs[1::4], [r["ts_rk3"] for r in ltne_prof[1::4]], "+", ms=6, label=r"$T_s$ explicit RK3")
    ax1.set_xlabel("Axial position x [m]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title(r"Steady LTNE profiles at $\Delta t_{\mathrm{solid}}/\Delta t_{\mathrm{acoustic}} = 10^4$")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ltne_sorted = sorted(ltne_qs, key=lambda x: x["ratio_target"])
    lr = [r["ratio_actual"] for r in ltne_sorted]
    ax2.loglog(lr, [r["l2_tg"] for r in ltne_sorted], "o-", lw=2, label=r"$T_g$ L2 vs analytic")
    ax2.loglog(lr, [r["l2_ts"] for r in ltne_sorted], "s-", lw=2, label=r"$T_s$ L2 vs analytic")
    ax2.loglog(lr, [max(r["l2_tg_rk3"], 1e-12) for r in ltne_sorted], "^--", lw=1.8, label=r"$T_g$ L2 vs explicit RK3")
    ax2.loglog(lr, [max(r["l2_ts_rk3"], 1e-12) for r in ltne_sorted], "d--", lw=1.8, label=r"$T_s$ L2 vs explicit RK3")
    ax2.axhline(MAX_LTNE_L2_ANA, color="tab:red", ls=":", label="1.5% analytic band")
    ax2.axhline(MAX_LTNE_L2_RK3, color="tab:gray", ls=":", label="0.2% RK3 band")
    ax2.set_xlabel(r"Timestep ratio $\Delta t_{\mathrm{solid}} / \Delta t_{\mathrm{acoustic}}$")
    ax2.set_ylabel("Normalized L2 error")
    ax2.set_title("LTNE accuracy invariance across timestep ratios")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(f"Quasi-Steady Coupled LTNE Throughflow Slab ({host}, {arch})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "ltne_quasi_steady.png", dpi=150)
    plt.close(fig)

    # Plot 3: Dual-time BDF1 / BDF2 transient temporal convergence
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    dts1 = np.array([r["dt_solid"] for r in bdf1])
    e1 = np.array([r["err_ana"] for r in bdf1])
    dts2 = np.array([r["dt_solid"] for r in bdf2])
    e2 = np.array([r["err_ana"] for r in bdf2])
    e2_rk3 = np.array([r["err_rk3"] for r in bdf2])
    ax.loglog(dts1, e1, "o-", lw=2, label=f"Dual-time BDF1 vs analytic (order={ord_bdf1:.2f})")
    ax.loglog(dts2, e2, "s-", lw=2, label=f"Dual-time BDF2 vs analytic (order={ord_bdf2:.2f})")
    ax.loglog(dts2, e2_rk3, "^--", lw=1.8, label="Dual-time BDF2 vs explicit RK3")
    # Reference slopes
    ax.loglog(dts1, e1[0] * (dts1 / dts1[0]), "k:", alpha=0.6, label=r"$O(\Delta t)$")
    ax.loglog(dts2, e2[0] * (dts2 / dts2[0]) ** 2, "k-.", alpha=0.6, label=r"$O(\Delta t^2)$")
    ax.set_xlabel(r"Macroscopic timestep $\Delta t_{\mathrm{solid}}$ [s]")
    ax.set_ylabel("Relative velocity error at $t = \\tau_{\\mathrm{drag}}$")
    ax.set_title(f"Dual-Time Transient Convergence vs. Explicit RK3 ({host}, {arch})", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "dual_time_convergence.png", dpi=150)
    plt.close(fig)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"Host: {host} ({arch})")
    print(f"Gate 1 DF explicit ref: dp={df_ref['dp_ref']:.3f} Pa (analytic err={df_ref['rel_err']:.3e}, steps={df_ref['steps_ref']})")
    for r in df_sweep:
        print(
            f"  {r['mode']:14s} ratio={r['ratio_actual']:8.1f}x cold={r['substeps_cold']:5d} warm={r['substeps_warm']:4d} "
            f"err_ana={r['rel_err_ana']:.3e} err_rk3={r['rel_err_rk3']:.3e} prof_l2={r['prof_l2_rk3']:.3e} load={r['load_ratio']:.5f}"
        )
    print(f"Gate 1 DF grid conv @10^4x: " + " -> ".join(f"N={r['nx']}:{r['rel_err']:.3e}" for r in df_grid))
    print(f"Gate 1 Neg ctrl (max=5): converged={neg_ctrl['converged']} rel_err={neg_ctrl['rel_err']:.3e}")
    print(f"Gate 2 LTNE explicit ref: l2_tg={ltne_ref['l2_tg']:.3e} l2_ts={ltne_ref['l2_ts']:.3e} flux={ltne_ref['flux_bal']:.3e}")
    for r in ltne_qs:
        print(
            f"  LTNE ratio={r['ratio_actual']:8.1f}x macro={r['macro_steps']:5d} mean_sub={r['mean_sub']:5.1f} "
            f"l2_tg={r['l2_tg']:.3e} l2_ts={r['l2_ts']:.3e} vs_rk3=({r['l2_tg_rk3']:.3e},{r['l2_ts_rk3']:.3e}) flux={r['flux_bal']:.3e}"
        )
    print(f"Gate 3 Dual-time orders: BDF1={ord_bdf1:.3f}, BDF2={ord_bdf2:.3f}, BDF2 finest err_rk3={bdf2[-1]['err_rk3']:.3e}")

    if failures:
        print("\nFAIL:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\nPASS: all quasi-steady & dual-time advance gates satisfied.")


if __name__ == "__main__":
    main()
