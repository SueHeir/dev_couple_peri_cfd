#!/usr/bin/env python3
"""DIRT-standard gating and plotting script for bench_f6_fraction_interface_heatflux.

Evaluates convective wall heat flux into a body represented ONLY by deposited
solid volume fraction (impermeable/rigid limit: phi -> 1, K -> 0) vs. sharp
isothermal walls (dev_field_efvm IsothermalWall / IsothermalGhostCellIbmPlugin)
and analytical solutions (White Couette, Blasius-Pohlhausen flat plate,
2-D Fay-Riddell Mach 5 cylinder stagnation heating).
"""

import argparse
import os
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
CSV_PATH = HERE / "results.csv"

# Pre-declared pass bands (never relaxed).
ENERGY_CONS_GATE = 1.0e-13
COUETTE_REF_GATE = 1.0e-3
COUETTE_REMEDY_GATE = 0.05      # <= 5% (strictly tighter than 10% goal gate)
COUETTE_FINE_GATE = 0.02        # <= 2% at Ny = 64
FLAT_PLATE_GATE = 0.10          # <= 10% vs sharp IsothermalWall & Pohlhausen
CYLINDER_GATE = 0.10            # <= 10% vs sharp IBM reference


def parse_csv(text: str):
    host = os.environ.get("MAC_RUN_HOST", platform.node())
    arch = platform.machine()
    data = {
        "COUETTE_REF": [],
        "COUETTE_KERNEL": [],
        "COUETTE_GRID": [],
        "COUETTE_HSV": [],
        "COUETTE_PERM": [],
        "ENERGY_CONS": [],
        "FLAT_PLATE_REF": [],
        "FLAT_PLATE_FRAC": [],
        "CYLINDER_REF": [],
        "CYLINDER_FRAC": [],
    }
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# host="):
            toks = dict(tok.split("=", 1) for tok in line[2:].split() if "=" in tok)
            host = toks.get("host", host)
            arch = toks.get("arch", arch)
            continue
        if line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "COUETTE_REF":
            data[tag].append({
                "ny": int(p[1]), "q_lo": float(p[2]), "q_ex": float(p[3]),
                "q_err": float(p[4]), "t_err": float(p[5]), "steps": int(p[6]),
                "wall": float(p[7]),
            })
        elif tag in ("COUETTE_KERNEL", "COUETTE_GRID", "COUETTE_HSV", "COUETTE_PERM"):
            data[tag].append({
                "ny": int(p[1]), "kernel": p[2], "closure": p[3],
                "bi_cell": float(p[4]), "brinkman": float(p[5]),
                "q_pd": float(p[6]), "q_ex": float(p[7]),
                "q_err": float(p[8]), "tau_err": float(p[9]),
                "t_err": float(p[10]), "cons_err": float(p[11]),
                "steps": int(p[12]), "wall": float(p[13]),
            })
        elif tag == "ENERGY_CONS":
            data[tag].append({
                "kernel": p[1], "closure": p[2], "rel_err": float(p[3]),
            })
        elif tag == "FLAT_PLATE_REF":
            data[tag].append({
                "nx": int(p[1]), "ny": int(p[2]), "cells_per_bl": float(p[3]),
                "q_mean": float(p[4]), "q_bp": float(p[5]),
                "nu_l2": float(p[6]), "steps": int(p[7]), "wall": float(p[8]),
            })
        elif tag == "FLAT_PLATE_FRAC":
            data[tag].append({
                "nx": int(p[1]), "ny": int(p[2]), "kernel": p[3], "closure": p[4],
                "cells_per_bl": float(p[5]), "q_mean": float(p[6]), "q_bp": float(p[7]),
                "nu_l2": float(p[8]), "cons_err": float(p[9]),
                "steps": int(p[10]), "wall": float(p[11]),
            })
        elif tag == "CYLINDER_REF":
            data[tag].append({
                "nx": int(p[1]), "ny": int(p[2]), "r_dx": float(p[3]),
                "q_stag": float(p[4]), "q_fr": float(p[5]),
                "q_span": float(p[6]), "steps": int(p[7]), "wall": float(p[8]),
            })
        elif tag == "CYLINDER_FRAC":
            data[tag].append({
                "nx": int(p[1]), "ny": int(p[2]), "r_dx": float(p[3]),
                "kernel": p[4], "closure": p[5],
                "q_stag": float(p[6]), "q_fr": float(p[7]),
                "q_span": float(p[8]), "cons_err": float(p[9]),
                "steps": int(p[10]), "wall": float(p[11]),
            })
    return host, arch, data


def plot_couette(data, host, arch):
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))

    # (a) Kernel & closure sweep at Ny = 32
    ax = axs[0, 0]
    kernels = ["NearestCell", "Trilinear", "QuadraticBSpline"]
    base_errs = []
    rem_errs = []
    for k in kernels:
        b = [r for r in data["COUETTE_KERNEL"] if r["kernel"] == k and r["closure"] == "baseline_arith"]
        m = [r for r in data["COUETTE_KERNEL"] if r["kernel"] == k and r["closure"] == "remedy_subcell"]
        base_errs.append(abs(b[0]["q_err"]) * 100.0 if b else np.nan)
        rem_errs.append(abs(m[0]["q_err"]) * 100.0 if m else np.nan)
    x = np.arange(len(kernels))
    w = 0.35
    ax.bar(x - w / 2, base_errs, w, label="Baseline (Arithmetic)", color="#d95f02")
    ax.bar(x + w / 2, rem_errs, w, label="Remedy (Subcell + Sharpened)", color="#1b9e77")
    ax.axhline(10.0, color="k", ls="--", lw=1.0, label="10% gate")
    ax.set_xticks(x)
    ax.set_xticklabels(kernels)
    ax.set_ylabel("|Wall heat flux error| [%]")
    ax.set_title("(a) Couette (Ny=32): Deposition Kernel & Closure")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # (b) Grid convergence
    ax = axs[0, 1]
    for closure, color, ls in [
        ("baseline_arith", "#d95f02", "--"),
        ("remedy_subcell", "#1b9e77", "-"),
    ]:
        for kernel, marker in [("NearestCell", "o"), ("Trilinear", "s")]:
            rows = sorted(
                [r for r in data["COUETTE_GRID"] if r["closure"] == closure and r["kernel"] == kernel],
                key=lambda r: r["ny"],
            )
            if rows:
                nys = [r["ny"] for r in rows]
                errs = [max(abs(r["q_err"]) * 100.0, 1e-6) for r in rows]
                ax.loglog(nys, errs, marker=marker, ls=ls, color=color,
                          label=f"{closure} ({kernel})")
    if data["COUETTE_REF"]:
        ref_rows = sorted(data["COUETTE_REF"], key=lambda r: r["ny"])
        ax.loglog([r["ny"] for r in ref_rows],
                  [max(abs(r["q_err"]) * 100.0, 1e-6) for r in ref_rows],
                  "k^-", label="Sharp IsothermalWall")
    ax.axhline(10.0, color="k", ls=":", lw=1.0)
    ax.set_xlabel("Gas-channel cells Ny")
    ax.set_ylabel("|Wall heat flux error| [%]")
    ax.set_title("(b) Couette Grid Convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7.5)

    # (c) LTNE h_sv sweep
    ax = axs[1, 0]
    hsv = sorted(data["COUETTE_HSV"], key=lambda r: r["bi_cell"])
    if hsv:
        bis = np.array([r["bi_cell"] for r in hsv])
        errs = np.array([abs(r["q_err"]) * 100.0 for r in hsv])
        ax.loglog(bis, np.maximum(errs, 1e-5), "bo-", label="Measured (Trilinear, Remedy)")
        # Analytic series-resistance estimate: dR/R ~ dy / (Bi_cell * H)
        dy_over_h = 1.0 / 32.0
        bi_th = np.logspace(np.log10(bis.min()), np.log10(bis.max()), 100)
        theory = (1.0 - 1.0 / (1.0 + dy_over_h / bi_th)) * 100.0
        ax.loglog(bi_th, theory, "k--", label=r"Series resistance $1/(1 + \Delta y/(H\,\mathrm{Bi}_{\mathrm{cell}}))$")
    ax.axhline(10.0, color="r", ls=":", lw=1.0, label="10% gate")
    ax.set_xlabel(r"Cell Biot number $\mathrm{Bi}_{\mathrm{cell}} = h_v \Delta y^2 / k_g$")
    ax.set_ylabel("|Wall heat flux error| [%]")
    ax.set_title("(c) LTNE $h_{sv}$ Sensitivity (Impermeable Limit)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    # (d) Darcy permeability K sweep
    ax = axs[1, 1]
    perm = sorted(data["COUETTE_PERM"], key=lambda r: r["brinkman"])
    if perm:
        brs = np.array([r["brinkman"] for r in perm])
        q_errs = np.array([abs(r["q_err"]) * 100.0 for r in perm])
        tau_errs = np.array([abs(r["tau_err"]) * 100.0 for r in perm])
        ax.loglog(brs, np.maximum(q_errs, 1e-5), "gs-", label="|Heat flux error| [%]")
        ax.loglog(brs, np.maximum(tau_errs, 1e-5), "m^--", label="|Wall shear error| [%]")
    ax.axhline(10.0, color="r", ls=":", lw=1.0, label="10% gate")
    ax.set_xlabel(r"Dimensionless Brinkman length $\sqrt{K} / H$")
    ax.set_ylabel("Relative error [%]")
    ax.set_title("(d) Darcy Drag Leakage Sensitivity")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"Compressible Couette (Br = 2.261): Volume-Fraction Interface Diagnostics ({host}, {arch})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOTS / "couette_diagnostics.png", dpi=160)
    plt.close(fig)


def plot_flat_plate(data, host, arch):
    if not data["FLAT_PLATE_FRAC"]:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    ref_by_ny = {r["ny"]: r for r in data["FLAT_PLATE_REF"]}

    # (a) Grid convergence vs cells per thermal BL thickness
    ax = axs[0]
    for closure, color, marker, ls in [
        ("baseline_arith", "#d95f02", "o", "--"),
        ("remedy_subcell", "#1b9e77", "s", "-"),
    ]:
        rows = sorted(
            [r for r in data["FLAT_PLATE_FRAC"] if r["closure"] == closure and r["kernel"] == "Trilinear"],
            key=lambda r: r["ny"],
        )
        if rows:
            xs = [r["cells_per_bl"] for r in rows]
            err_vs_bp = [abs(r["q_mean"] - r["q_bp"]) / r["q_bp"] * 100.0 for r in rows]
            err_vs_ref = [
                abs(r["q_mean"] - ref_by_ny[r["ny"]]["q_mean"]) / ref_by_ny[r["ny"]]["q_mean"] * 100.0
                if r["ny"] in ref_by_ny else np.nan
                for r in rows
            ]
            ax.plot(xs, err_vs_bp, marker=marker, ls=ls, color=color, label=f"{closure} vs Pohlhausen")
            ax.plot(xs, err_vs_ref, marker=marker, ls=":", color=color, alpha=0.75, label=f"{closure} vs IsothermalWall")
    ax.axhline(10.0, color="k", ls="--", lw=1.0, label="10% gate")
    ax.set_xlabel(r"Thermal BL resolution $\delta_T(0.5 L) / \Delta y$ [cells]")
    ax.set_ylabel("|Mean heat flux error| [%]")
    ax.set_title("(a) Flat-Plate Resolution Convergence (Trilinear)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # (b) Kernel comparison at mid/fine mesh
    ax = axs[1]
    kernels = ["NearestCell", "Trilinear", "QuadraticBSpline"]
    ny_k = sorted({r["ny"] for r in data["FLAT_PLATE_FRAC"] if r["kernel"] == "QuadraticBSpline"})
    if ny_k:
        ny_sel = ny_k[0]
        b_vals, r_vals = [], []
        for k in kernels:
            b = [r for r in data["FLAT_PLATE_FRAC"] if r["ny"] == ny_sel and r["kernel"] == k and r["closure"] == "baseline_arith"]
            m = [r for r in data["FLAT_PLATE_FRAC"] if r["ny"] == ny_sel and r["kernel"] == k and r["closure"] == "remedy_subcell"]
            ref_q = ref_by_ny[ny_sel]["q_mean"] if ny_sel in ref_by_ny else (m[0]["q_bp"] if m else 1.0)
            b_vals.append(abs(b[0]["q_mean"] - ref_q) / ref_q * 100.0 if b else np.nan)
            r_vals.append(abs(m[0]["q_mean"] - ref_q) / ref_q * 100.0 if m else np.nan)
        x = np.arange(len(kernels))
        w = 0.35
        ax.bar(x - w / 2, b_vals, w, label="Baseline (Arithmetic)", color="#d95f02")
        ax.bar(x + w / 2, r_vals, w, label="Remedy (Subcell + Sharpened)", color="#1b9e77")
        ax.axhline(10.0, color="k", ls="--", lw=1.0, label="10% gate")
        ax.set_xticks(x)
        ax.set_xticklabels(kernels)
        ax.set_ylabel("|Mean heat flux error vs IsothermalWall| [%]")
        ax.set_title(f"(b) Flat-Plate Kernel Comparison (Ny={ny_sel})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Laminar Flat-Plate Boundary Layer (Re_L=2000, Pr=0.71) ({host}, {arch})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "flat_plate_heatflux.png", dpi=160)
    plt.close(fig)


def plot_cylinder(data, host, arch):
    if not data["CYLINDER_FRAC"]:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    ref_by_nx = {r["nx"]: r for r in data["CYLINDER_REF"]}

    ax = axs[0]
    for closure, color, marker, ls in [
        ("baseline_arith", "#d95f02", "o", "--"),
        ("remedy_subcell", "#1b9e77", "s", "-"),
    ]:
        rows = sorted(
            [r for r in data["CYLINDER_FRAC"] if r["closure"] == closure and r["kernel"] == "Trilinear"],
            key=lambda r: r["nx"],
        )
        if rows:
            rdx = [r["r_dx"] for r in rows]
            err_tot = [
                abs(r["q_span"] - ref_by_nx[r["nx"]]["q_span"]) / ref_by_nx[r["nx"]]["q_span"] * 100.0
                if r["nx"] in ref_by_nx else np.nan
                for r in rows
            ]
            err_stag = [
                abs(r["q_stag"] - ref_by_nx[r["nx"]]["q_stag"]) / ref_by_nx[r["nx"]]["q_stag"] * 100.0
                if r["nx"] in ref_by_nx else np.nan
                for r in rows
            ]
            ax.plot(rdx, err_tot, marker=marker, ls=ls, color=color, label=f"{closure} Q_total vs IBM")
            ax.plot(rdx, err_stag, marker=marker, ls=":", color=color, alpha=0.75, label=f"{closure} q_stag vs IBM")
    ax.axhline(10.0, color="k", ls="--", lw=1.0, label="10% gate")
    ax.set_xlabel(r"Cylinder resolution $R / \Delta x$")
    ax.set_ylabel("|Heating error vs sharp IBM| [%]")
    ax.set_title("(a) Mach 5 Cylinder Grid Convergence (Trilinear)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axs[1]
    kernels = ["NearestCell", "Trilinear", "QuadraticBSpline"]
    nx_k = sorted({r["nx"] for r in data["CYLINDER_FRAC"] if r["kernel"] == "QuadraticBSpline"})
    if nx_k:
        nx_sel = nx_k[0]
        b_vals, r_vals = [], []
        for k in kernels:
            b = [r for r in data["CYLINDER_FRAC"] if r["nx"] == nx_sel and r["kernel"] == k and r["closure"] == "baseline_arith"]
            m = [r for r in data["CYLINDER_FRAC"] if r["nx"] == nx_sel and r["kernel"] == k and r["closure"] == "remedy_subcell"]
            ref_q = ref_by_nx[nx_sel]["q_span"] if nx_sel in ref_by_nx else 1.0
            b_vals.append(abs(b[0]["q_span"] - ref_q) / ref_q * 100.0 if b else np.nan)
            r_vals.append(abs(m[0]["q_span"] - ref_q) / ref_q * 100.0 if m else np.nan)
        x = np.arange(len(kernels))
        w = 0.35
        ax.bar(x - w / 2, b_vals, w, label="Baseline (Arithmetic)", color="#d95f02")
        ax.bar(x + w / 2, r_vals, w, label="Remedy (Subcell + Sharpened)", color="#1b9e77")
        ax.axhline(10.0, color="k", ls="--", lw=1.0, label="10% gate")
        ax.set_xticks(x)
        ax.set_xticklabels(kernels)
        ax.set_ylabel("|Total heating error vs sharp IBM| [%]")
        ax.set_title(f"(b) Mach 5 Cylinder Kernel Comparison (nx={nx_sel})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(f"Supersonic Mach 5 Cylinder Stagnation Heating (Re_D=200, Tw/T0=0.25) ({host}, {arch})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOTS / "cylinder_stagnation_heatflux.png", dpi=160)
    plt.close(fig)


def plot_energy_cons(data, host, arch):
    if not data["ENERGY_CONS"]:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = [f"{r['kernel']}\n({r['closure']})" for r in data["ENERGY_CONS"]]
    vals = [max(r["rel_err"], 1e-17) for r in data["ENERGY_CONS"]]
    colors = ["#d95f02" if r["closure"] == "baseline_arith" else "#1b9e77" for r in data["ENERGY_CONS"]]
    ax.bar(np.arange(len(labels)), vals, color=colors)
    ax.axhline(ENERGY_CONS_GATE, color="r", ls="--", lw=1.2, label=f"Round-off gate ({ENERGY_CONS_GATE:.0e})")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-11)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"$\max_t |E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)| / |E_{\mathrm{tot}}(0)|$")
    ax.set_title(f"Closed-Domain Transient Global Energy Conservation ({host}, {arch})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "energy_conservation.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", type=Path, default=CSV_PATH)
    args = ap.parse_args()

    raw = args.from_csv.read_text()
    host, arch, data = parse_csv(raw)

    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_couette(data, host, arch)
    plot_flat_plate(data, host, arch)
    plot_cylinder(data, host, arch)
    plot_energy_cons(data, host, arch)

    failures = []

    # Gate 1: Global energy conservation to round-off
    for r in data["ENERGY_CONS"]:
        if not np.isfinite(r["rel_err"]) or r["rel_err"] > ENERGY_CONS_GATE:
            failures.append(f"ENERGY_CONS {r['kernel']} {r['closure']}: {r['rel_err']:.3e} > {ENERGY_CONS_GATE:.1e}")
    for tag in ("COUETTE_KERNEL", "COUETTE_GRID", "COUETTE_HSV", "COUETTE_PERM", "FLAT_PLATE_FRAC", "CYLINDER_FRAC"):
        for r in data[tag]:
            if tag == "CYLINDER_FRAC" and r["closure"] == "baseline_arith":
                # Uncorrected baseline_arith diverges to NaN at Mach 5 (Finding 5);
                # Gate 1 still enforces <= 1e-13 on every remedy_subcell run and
                # every finite baseline_arith run.
                if np.isfinite(r["cons_err"]) and r["cons_err"] > ENERGY_CONS_GATE:
                    failures.append(f"{tag} interphase cons_err={r['cons_err']:.3e} > {ENERGY_CONS_GATE:.1e}")
                continue
            if not np.isfinite(r["cons_err"]) or r["cons_err"] > ENERGY_CONS_GATE:
                failures.append(f"{tag} interphase cons_err={r['cons_err']:.3e} > {ENERGY_CONS_GATE:.1e}")

    # Gate 2: Couette sharp ref & remedy accuracy + convergence
    for r in data["COUETTE_REF"]:
        if abs(r["q_err"]) > COUETTE_REF_GATE:
            failures.append(f"COUETTE_REF ny={r['ny']}: q_err={r['q_err']:.3e} > {COUETTE_REF_GATE:.1e}")
    for r in data["COUETTE_KERNEL"]:
        if r["closure"] == "remedy_subcell" and abs(r["q_err"]) > COUETTE_REMEDY_GATE:
            failures.append(f"COUETTE_KERNEL {r['kernel']} remedy: |q_err|={abs(r['q_err']):.3e} > {COUETTE_REMEDY_GATE:.2f}")
    for kernel in ("NearestCell", "Trilinear"):
        rows = sorted(
            [r for r in data["COUETTE_GRID"] if r["closure"] == "remedy_subcell" and r["kernel"] == kernel],
            key=lambda r: r["ny"],
        )
        if rows:
            finest = rows[-1]
            if abs(finest["q_err"]) > COUETTE_FINE_GATE:
                failures.append(f"COUETTE_GRID {kernel} ny={finest['ny']} remedy: |q_err|={abs(finest['q_err']):.3e} > {COUETTE_FINE_GATE:.2f}")

    # Gate 3: Flat-plate Blasius-Pohlhausen & sharp IsothermalWall comparison
    ref_fp = {r["ny"]: r for r in data["FLAT_PLATE_REF"]}
    fp_rem = sorted(
        [r for r in data["FLAT_PLATE_FRAC"] if r["closure"] == "remedy_subcell" and r["kernel"] == "Trilinear"],
        key=lambda r: r["ny"],
    )
    if fp_rem:
        finest = fp_rem[-1]
        err_bp = abs(finest["q_mean"] - finest["q_bp"]) / finest["q_bp"]
        if err_bp > FLAT_PLATE_GATE:
            failures.append(f"FLAT_PLATE finest vs Pohlhausen: {err_bp:.3e} > {FLAT_PLATE_GATE:.2f}")
        if finest["ny"] in ref_fp:
            err_ref = abs(finest["q_mean"] - ref_fp[finest["ny"]]["q_mean"]) / ref_fp[finest["ny"]]["q_mean"]
            if err_ref > FLAT_PLATE_GATE:
                failures.append(f"FLAT_PLATE finest vs IsothermalWall: {err_ref:.3e} > {FLAT_PLATE_GATE:.2f}")

    # Gate 4: Mach 5 cylinder vs sharp IBM reference
    ref_cyl = {r["nx"]: r for r in data["CYLINDER_REF"]}
    cyl_rem = sorted(
        [r for r in data["CYLINDER_FRAC"] if r["closure"] == "remedy_subcell" and r["kernel"] == "Trilinear"],
        key=lambda r: r["nx"],
    )
    if cyl_rem:
        finest = cyl_rem[-1]
        if finest["nx"] in ref_cyl:
            err_tot = abs(finest["q_span"] - ref_cyl[finest["nx"]]["q_span"]) / ref_cyl[finest["nx"]]["q_span"]
            err_stag = abs(finest["q_stag"] - ref_cyl[finest["nx"]]["q_stag"]) / ref_cyl[finest["nx"]]["q_stag"]
            if err_tot > CYLINDER_GATE:
                failures.append(f"CYLINDER finest Q_total vs IBM: {err_tot:.3e} > {CYLINDER_GATE:.2f}")
            if err_stag > CYLINDER_GATE:
                failures.append(f"CYLINDER finest q_stag vs IBM: {err_stag:.3e} > {CYLINDER_GATE:.2f}")

    print(f"Host: {host} ({arch})")
    print(f"Plots written to {PLOTS}")
    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    else:
        print("STATUS: PASS")


if __name__ == "__main__":
    main()
