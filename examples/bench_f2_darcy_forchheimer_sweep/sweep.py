#!/usr/bin/env python3
"""Rung F2 Gate 1: Steady pressure drop through a fixed porous slab vs analytic
Darcy-Forchheimer and Ergun (1952) over a Reynolds-number sweep."""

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

DP_REL_ERR_GATE = 0.02  # 2.0 % relative error band across all Re_K


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f2_darcy_forchheimer_sweep"]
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

    df_rows, ergun_rows, graded_rows, grid_rows = [], [], [], []
    profiles = {"df_uniform": [], "df_graded": []}

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "DF_SWEEP":
            df_rows.append({
                "u_in": float(p[1]),
                "u_sup": float(p[2]),
                "re_k": float(p[3]),
                "dp_sim": float(p[4]),
                "dp_analytic": float(p[5]),
                "dp_inc": float(p[6]),
                "rel_err": float(p[7]),
                "mdot": float(p[8]),
            })
        elif p[0] == "ERGUN_SWEEP":
            ergun_rows.append({
                "u_in": float(p[1]),
                "u_sup": float(p[2]),
                "re_k": float(p[3]),
                "re_p": float(p[4]),
                "dp_sim": float(p[5]),
                "dp_analytic": float(p[6]),
                "dp_inc": float(p[7]),
                "rel_err": float(p[8]),
            })
        elif p[0] == "GRADED":
            graded_rows.append({
                "u_in": float(p[1]),
                "dp_sim": float(p[2]),
                "dp_analytic": float(p[3]),
                "rel_err": float(p[4]),
                "dp_a": float(p[5]),
                "dp_b": float(p[6]),
            })
        elif p[0] == "GRID_CONV":
            grid_rows.append({
                "nx": int(p[1]),
                "dp_sim": float(p[2]),
                "dp_analytic": float(p[3]),
                "rel_err": float(p[4]),
            })
        elif p[0] == "PROFILE":
            profiles[p[1]].append((float(p[2]), float(p[3]), float(p[4])))

    failures = []
    for r in df_rows:
        if r["rel_err"] > DP_REL_ERR_GATE:
            failures.append(f"DF_SWEEP Re_K={r['re_k']:.3g}: rel_err={r['rel_err']:.4f} > {DP_REL_ERR_GATE}")
    for r in ergun_rows:
        if r["rel_err"] > DP_REL_ERR_GATE:
            failures.append(f"ERGUN_SWEEP Re_K={r['re_k']:.3g}: rel_err={r['rel_err']:.4f} > {DP_REL_ERR_GATE}")
    for r in graded_rows:
        if r["rel_err"] > DP_REL_ERR_GATE:
            failures.append(f"GRADED: rel_err={r['rel_err']:.4f} > {DP_REL_ERR_GATE}")
    for r in grid_rows:
        if r["rel_err"] > DP_REL_ERR_GATE:
            failures.append(f"GRID_CONV nx={r['nx']}: rel_err={r['rel_err']:.4f} > {DP_REL_ERR_GATE}")

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Re sweep (Darcy -> Transition -> Forchheimer) for DF and Ergun
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    re_df = np.array([r["re_k"] for r in df_rows])
    dp_df_sim = np.array([r["dp_sim"] for r in df_rows])
    dp_df_ana = np.array([r["dp_analytic"] for r in df_rows])
    err_df = np.array([r["rel_err"] * 100.0 for r in df_rows])

    re_er = np.array([r["re_k"] for r in ergun_rows])
    dp_er_sim = np.array([r["dp_sim"] for r in ergun_rows])
    dp_er_ana = np.array([r["dp_analytic"] for r in ergun_rows])
    err_er = np.array([r["rel_err"] * 100.0 for r in ergun_rows])

    ax1.loglog(re_df, dp_df_ana, "-", color="#1f77b4", lw=2.0, label="Analytic Darcy-Forchheimer (phi=0.14)")
    ax1.loglog(re_df, dp_df_sim, "o", color="#1f77b4", ms=6, label="Coupled PD-CFD (per-point K, beta_F)")
    ax1.loglog(re_er, dp_er_ana, "--", color="#d62728", lw=2.0, label="Analytic Ergun (1952) (phi=0.55, d=4 mm)")
    ax1.loglog(re_er, dp_er_sim, "s", color="#d62728", ms=5.5, label="Coupled PD-CFD (Ergun cross-check)")
    ax1.axvline(1.0, color="0.5", ls=":", lw=1.2)
    ax1.text(0.06, 0.88, "Darcy regime\n(slope 1)", transform=ax1.transAxes, fontsize=9, color="0.35")
    ax1.text(0.75, 0.14, "Forchheimer regime\n(slope 2)", transform=ax1.transAxes, fontsize=9, color="0.35")
    ax1.set_ylabel("Slab pressure drop Δp [Pa]")
    ax1.set_title(f"Rung F2 Gate 1: Porous-Slab Pressure Drop vs Analytic ({host}, {arch})")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.semilogx(re_df, err_df, "o-", color="#1f77b4", ms=5, label="Darcy-Forchheimer")
    ax2.semilogx(re_er, err_er, "s--", color="#d62728", ms=5, label="Ergun cross-check")
    ax2.axhline(DP_REL_ERR_GATE * 100.0, color="k", ls=":", lw=1.2, label=f"Pass band ({DP_REL_ERR_GATE*100:.1f}%)")
    ax2.set_xlabel("Forchheimer Reynolds number Re_K = ρ β_F K u_sup / μ")
    ax2.set_ylabel("Rel. error [%]")
    ax2.set_ylim(0, max(2.5, 1.3 * max(err_df.max(), err_er.max())))
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS / "darcy_forchheimer_re_sweep.png", dpi=150)
    plt.close(fig)

    # Plot 2: Axial pressure profiles (uniform vs two-layer graded slab)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for key, label, col in [
        ("df_uniform", "Uniform slab (K=1e-7 m², β_F=150 m⁻¹, u=2.0 m/s)", "#1f77b4"),
        ("df_graded", "Two-layer graded slab (K₁=1e-7, K₂=4e-8 m², u=1.5 m/s)", "#2ca02c"),
    ]:
        arr = np.array(profiles[key])
        if len(arr) > 0:
            ax.plot(arr[:, 0], arr[:, 1] - arr[-1, 1], "-", lw=2.0, color=col, label=label)
    ax.axvspan(0.3, 0.7, color="0.85", alpha=0.45, label="Porous slab [0.3, 0.7] m")
    ax.axvline(0.5, color="0.4", ls="--", lw=1.0, label="Layer interface (x=0.5 m)")
    ax.set_xlabel("Axial coordinate x [m]")
    ax.set_ylabel("Gauge pressure p(x) - p_out [Pa]")
    ax.set_title(f"Steady Axial Pressure Drop Across Uniform & Graded Slabs ({host})")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "slab_pressure_profile.png", dpi=150)
    plt.close(fig)

    max_df = max(r["rel_err"] for r in df_rows)
    max_er = max(r["rel_err"] for r in ergun_rows)
    max_gr = max(r["rel_err"] for r in graded_rows)
    print(f"DF_SWEEP    max_rel_err = {max_df:.4e} (Re_K in [{re_df.min():.3g}, {re_df.max():.3g}])")
    print(f"ERGUN_SWEEP max_rel_err = {max_er:.4e} (Re_K in [{re_er.min():.3g}, {re_er.max():.3g}])")
    print(f"GRADED      rel_err     = {max_gr:.4e}")
    for r in grid_rows:
        print(f"GRID_CONV   nx={r['nx']:3d}  dp_sim={r['dp_sim']:.3f}  dp_ana={r['dp_analytic']:.3f}  rel_err={r['rel_err']:.4e}")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
