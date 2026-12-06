#!/usr/bin/env python3
"""DIRT-standard verification & validation driver for the F0 headline test:
Compressible gas flow through a compressible porous peridynamic solid block
(phi_0 = 0.14, nu = 0.20, Davies 1952/1953 + Ward 1964 permeability).

Parses `results.csv` produced by `bench_f0_deformed_porous_block`, checks all
four gates against strict pass bands, prints a PASS/FAIL summary, and writes
four plots into `plots/`.
"""

import csv
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS_CSV = HERE / "results.csv"
PLOTS_DIR = HERE / "plots"

# ── Pass bands (never relax) ─────────────────────────────────────────────────
GATE1_MAX_REL_ERR = 0.025       # <= 2.5% vs analytic compressible Davies-DF
GATE1_MIN_DRHO_FRAC = 0.10      # at least one case with > 10% gas density variation
GATE2_FINEST_L2_U = 0.025       # <= 2.5% L2 displacement error at finest delta
GATE2_MIN_DELTA_ORDER = 0.85    # delta-convergence order >= 0.85
GATE2_MAX_REACTION_ERR = 1e-8   # clamp reaction = total body force
GATE3_DRAG_PAIR_ERR = 1e-13     # exact discrete drag pair round-off
GATE3_CLAMP_ERR = 1e-8          # clamp reaction = total fluid force
GATE3_GAS_MOM_ERR = 1e-4        # gas momentum deficit = total fluid force
GATE4_MIN_TWOWAY_SHIFT = 0.02   # two-way visibly increases compaction & dp (>= 2%)


def load_results(path: Path):
    data = {
        "GATE1_SWEEP": [],
        "GATE1_GRID": [],
        "GATE2_DELTA": [],
        "GATE2_M": [],
        "GATE2_PROFILE": [],
        "GATE3_MOMENTUM": [],
        "GATE4_CASE": [],
        "GATE4_SOLID_PROFILE": [],
        "GATE4_GAS_PROFILE": [],
    }
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            tag = row[0].strip()
            if tag in data:
                data[tag].append(row[1:])
    return data


def plot_gate1(data):
    rows = data["GATE1_SWEEP"]
    u_in = np.array([float(r[0]) for r in rows])
    mach = np.array([float(r[1]) for r in rows])
    re_k = np.array([float(r[2]) for r in rows])
    dp_sim = np.array([float(r[5]) for r in rows]) / 1e3
    dp_ana = np.array([float(r[6]) for r in rows]) / 1e3
    dp_inc = np.array([float(r[7]) for r in rows]) / 1e3
    rel_err = np.array([float(r[8]) for r in rows]) * 100.0
    drho_pct = np.array([float(r[11]) for r in rows]) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    ax1.loglog(re_k, dp_ana, "-", color="#1f77b4", lw=2.0, label="Analytic compressible Davies–DF")
    ax1.loglog(re_k, dp_inc, "--", color="#7f7f7f", lw=1.4, label="Incompressible Davies–DF")
    ax1.loglog(re_k, dp_sim, "o", color="#d62728", ms=6, label="Coupled CFD–PD (rigid)")
    ax1.set_xlabel(r"Forchheimer Reynolds number $\mathrm{Re}_K = \rho \beta_F K u_{\mathrm{sup}} / \mu$")
    ax1.set_ylabel(r"Pressure drop $\Delta p$ [kPa]")
    ax1.set_title("Gate 1: Rigid Porous Block (Davies Fibrous, $\\phi_0=0.14$)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(frameon=True, fontsize=8.5)

    ax2_r = ax2.twinx()
    ax2.axhspan(0, GATE1_MAX_REL_ERR * 100.0, color="#2ca02c", alpha=0.12, label="Pass band (≤ 2.5%)")
    l1 = ax2.plot(mach, rel_err, "o-", color="#d62728", lw=1.8, label="Rel. $\\Delta p$ error [%]")
    l2 = ax2_r.plot(mach, drho_pct, "s--", color="#1f77b4", lw=1.8, label="Gas $\\Delta\\rho/\\rho_{\\mathrm{up}}$ [%]")
    ax2_r.axhline(10.0, color="#1f77b4", ls=":", lw=1.2, alpha=0.8)
    ax2_r.text(mach[0] + 0.005, 10.6, ">10% compressibility target", color="#1f77b4", fontsize=8)
    ax2.set_xlabel(r"Upstream Mach number $M_{\mathrm{in}}$")
    ax2.set_ylabel("Relative $\\Delta p$ error [%]", color="#d62728")
    ax2_r.set_ylabel(r"Gas density variation $\Delta\rho / \rho_{\mathrm{up}}$ [%]", color="#1f77b4")
    ax2.set_ylim(0, max(3.5, rel_err.max() * 1.4))
    ax2.set_title("Gate 1: Error vs Pass Band & Gas Compressibility")
    ax2.grid(True, alpha=0.3)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate1_rigid_re_mach_sweep.png")
    plt.close(fig)

    max_err = float(np.max(rel_err / 100.0))
    max_drho = float(np.max(drho_pct / 100.0))
    passed = (max_err <= GATE1_MAX_REL_ERR) and (max_drho > GATE1_MIN_DRHO_FRAC)
    return passed, {
        "max_rel_err": max_err,
        "max_drho_frac": max_drho,
        "mach_range": (float(mach.min()), float(mach.max())),
        "re_k_range": (float(re_k.min()), float(re_k.max())),
    }


def plot_gate2(data):
    d_rows = data["GATE2_DELTA"]
    m_rows = data["GATE2_M"]
    p_rows = data["GATE2_PROFILE"]

    d_over_l = np.array([float(r[2]) for r in d_rows])
    l2_u_d = np.array([float(r[5]) for r in d_rows])
    l2_th_d = np.array([float(r[7]) for r in d_rows])
    rxn_d = np.array([float(r[8]) for r in d_rows])

    m_vals = np.array([int(r[1]) for r in m_rows])
    l2_u_m = np.array([float(r[5]) for r in m_rows])
    rxn_m = np.array([float(r[8]) for r in m_rows])

    xl = np.array([float(r[0]) for r in p_rows])
    u_sim = np.array([float(r[1]) for r in p_rows]) * 1e3
    u_ex = np.array([float(r[2]) for r in p_rows]) * 1e3
    th_sim = np.array([float(r[3]) for r in p_rows]) * 100.0
    th_ex = np.array([float(r[4]) for r in p_rows]) * 100.0

    # Fit delta-convergence order
    order_delta = float(np.polyfit(np.log(d_over_l), np.log(l2_u_d), 1)[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)
    ax1_r = ax1.twinx()
    l1 = ax1.plot(xl, u_ex, "-", color="#1f77b4", lw=2.0, label="Analytic quadratic $u_x(x)$")
    l2 = ax1.plot(xl, u_sim, "o", color="#d62728", ms=4.5, label="LPS PD $u_x(x)$ ($N_x=40, m=3$)")
    l3 = ax1_r.plot(xl, th_ex, "--", color="#2ca02c", lw=1.8, label="Analytic linear $\\theta(x)$")
    l4 = ax1_r.plot(xl, th_sim, "s", color="#ff7f0e", ms=3.8, alpha=0.85, label="LPS PD dilatation $\\theta(x)$")
    ax1.set_xlabel(r"Normalized axial coordinate $x / L_b$ (clamped at $x/L_b = 1$)")
    ax1.set_ylabel("Axial displacement $u_x$ [mm]", color="#1f77b4")
    ax1_r.set_ylabel(r"Solid volumetric strain $\theta$ [%]", color="#2ca02c")
    ax1.set_title("Gate 2: One-Way Clamped Column Profile ($\\nu=0.20$)")
    ax1.grid(True, alpha=0.3)
    lines = l1 + l2 + l3 + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=8)

    ax2.loglog(d_over_l, l2_u_d * 100.0, "o-", color="#d62728", lw=2.0,
               label=f"$\\delta$-conv ($m=3$): $u_x$ L2 (order {order_delta:.2f})")
    ax2.loglog(d_over_l, l2_th_d * 100.0, "s--", color="#ff7f0e", lw=1.6,
               label="$\\delta$-conv ($m=3$): $\\theta$ L2")
    # Reference slope-1 line
    ref_y = (l2_u_d[-1] * 100.0) * (d_over_l / d_over_l[-1]) ** 1.0
    ax2.loglog(d_over_l, ref_y, ":", color="#555555", lw=1.2, label="$O(\\delta)$ reference")
    # Inset or secondary markers for m-convergence
    for mv, ev in zip(m_vals, l2_u_m * 100.0):
        ax2.scatter([0.20], [ev], marker="^", s=55, color="#1f77b4", zorder=5)
    ax2.scatter([], [], marker="^", s=55, color="#1f77b4",
                label=f"$m$-conv ($\\delta/L=0.20$, $m={[int(v) for v in m_vals]}$)")
    ax2.axhline(GATE2_FINEST_L2_U * 100.0, color="#2ca02c", ls="-.", lw=1.2, label="Finest L2 gate (2.5%)")
    ax2.set_xlabel(r"Normalized horizon $\delta / L_b$")
    ax2.set_ylabel("Relative L2 error [%]")
    ax2.set_title("Gate 2: $\\delta$-Convergence and $m$-Convergence")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate2_oneway_column_convergence.png")
    plt.close(fig)

    finest_u = float(l2_u_d[-1])
    max_rxn = float(max(rxn_d.max(), rxn_m.max()))
    # Check m-convergence: difference between m=3 and m=4 smaller than m=2 and m=3
    m_diff_1 = abs(float(l2_u_m[1] - l2_u_m[0]))
    m_diff_2 = abs(float(l2_u_m[2] - l2_u_m[1]))
    m_convergent = (m_diff_2 < m_diff_1) or (float(l2_u_m[-1]) <= float(l2_u_m[0]))
    passed = (
        finest_u <= GATE2_FINEST_L2_U
        and order_delta >= GATE2_MIN_DELTA_ORDER
        and max_rxn <= GATE2_MAX_REACTION_ERR
        and m_convergent
    )
    return passed, {
        "order_delta": order_delta,
        "finest_l2_u": finest_u,
        "finest_l2_theta": float(l2_th_d[-1]),
        "max_reaction_err": max_rxn,
        "m_l2_u": [float(v) for v in l2_u_m],
    }


def plot_gate3(data):
    r = data["GATE3_MOMENTUM"][0]
    f_drag_pd = float(r[0])
    f_drag_cfd = float(r[1])
    f_pgrad_pd = float(r[2])
    f_fluid = float(r[3])
    r_clamp = float(r[4])
    dp_gas_mom = float(r[5])
    dp_gas_cell = float(r[6])
    err_drag = float(r[7])
    err_clamp = float(r[8])
    err_gas = float(r[9])
    err_gas_cell = float(r[10])
    comp_pct = float(r[11])
    drho_frac = float(r[12])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=180)
    labels = ["$F_{\\mathrm{drag}}$ (PD)", "$F_{\\mathrm{pgrad}}$ (PD)",
              "$F_{\\mathrm{fluid}}$", "$R_{\\mathrm{clamp}}$", "$\\Delta \\dot{P}_{\\mathrm{gas}}$"]
    vals = [f_drag_pd, f_pgrad_pd, f_fluid, r_clamp, dp_gas_mom]
    colors = ["#1f77b4", "#aec7e8", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax1.bar(labels, vals, color=colors, edgecolor="black", lw=0.7)
    ax1.set_ylabel("Axial force [N]")
    ax1.set_title(f"Gate 3: Coupled Steady-State Momentum Balance\n(compaction={comp_pct:.2f}%, $\\Delta\\rho/\\rho$={drho_frac*100:.1f}%)")
    ax1.grid(True, axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    res_labels = ["Drag pair\n(PD vs CFD)", "Clamp vs\n$F_{\\mathrm{fluid}}$",
                  "Gas flux vs\n$F_{\\mathrm{fluid}}$", "Gas cell vs\n$F_{\\mathrm{fluid}}$"]
    res_vals = [max(err_drag, 1e-16), max(err_clamp, 1e-16),
                max(err_gas, 1e-16), max(err_gas_cell, 1e-16)]
    gates = [GATE3_DRAG_PAIR_ERR, GATE3_CLAMP_ERR, GATE3_GAS_MOM_ERR, GATE3_GAS_MOM_ERR]
    x = np.arange(len(res_labels))
    ax2.bar(x, res_vals, color="#1f77b4", edgecolor="black", lw=0.7, label="Measured residual")
    for xi, g in zip(x, gates):
        ax2.plot([xi - 0.38, xi + 0.38], [g, g], color="#d62728", lw=2.2)
    ax2.plot([], [], color="#d62728", lw=2.2, label="Pass gate")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1e-1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(res_labels, fontsize=8.5)
    ax2.set_ylabel("Relative imbalance")
    ax2.set_title("Gate 3: Conservation Residuals (Log Scale)")
    ax2.grid(True, which="both", axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate3_global_momentum_balance.png")
    plt.close(fig)

    passed = (
        err_drag <= GATE3_DRAG_PAIR_ERR
        and err_clamp <= GATE3_CLAMP_ERR
        and err_gas <= GATE3_GAS_MOM_ERR
    )
    return passed, {
        "err_drag_pair": err_drag,
        "err_clamp_vs_fluid": err_clamp,
        "err_gas_vs_fluid": err_gas,
        "compaction_pct": comp_pct,
        "drho_frac": drho_frac,
    }


def plot_gate4(data):
    cases = {}
    for r in data["GATE4_CASE"]:
        label, nx_cfd, nx_pd, u_in, mode = r[0], int(r[1]), int(r[2]), float(r[3]), r[4]
        cases[(label, mode)] = {
            "nx_cfd": nx_cfd,
            "nx_pd": nx_pd,
            "u_in": u_in,
            "dp": float(r[5]),
            "drho": float(r[6]),
            "comp_pct": float(r[7]),
            "u_max_mm": float(r[8]),
            "phi_max": float(r[9]),
            "theta_min": float(r[10]),
        }

    # Profiles for highcomp_m013 (where gas density varies by >10%)
    prof_label = "highcomp_m013"
    sprof = {"one_way": [], "two_way": []}
    for r in data["GATE4_SOLID_PROFILE"]:
        if r[0] == prof_label:
            sprof[r[1]].append([float(x) for x in r[2:]])
    gprof = {"one_way": [], "two_way": []}
    for r in data["GATE4_GAS_PROFILE"]:
        if r[0] == prof_label:
            gprof[r[1]].append([float(x) for x in r[2:]])

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=180)
    (ax1, ax2), (ax3, ax4) = axes

    # (a) Solid displacement & volumetric strain (one-way vs two-way)
    ax1_r = ax1.twinx()
    for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
        arr = np.array(sprof[mode])
        xr = (arr[:, 0] - 0.010) * 1e3
        ux = arr[:, 2] * 1e3
        th = arr[:, 3] * 100.0
        lbl = "One-way" if mode == "one_way" else "Two-way"
        ax1.plot(xr, ux, ls, color=col, lw=2.0, label=f"{lbl} $u_x$ [mm]")
        ax1_r.plot(xr, th, ":", color=col, lw=1.8, label=f"{lbl} $\\theta$ [%]")
    ax1.set_xlabel("Reference position in block $x_{\\mathrm{ref}} - x_0$ [mm]")
    ax1.set_ylabel("Axial displacement $u_x$ [mm]")
    ax1_r.set_ylabel(r"Solid volumetric strain $\theta$ [%]")
    ax1.set_title("(a) Solid Compaction & Volumetric Strain ($M_{\\mathrm{in}}\\approx 0.13$)")
    ax1.grid(True, alpha=0.3)
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="center left")

    # (b) Deposited solid fraction phi(x) and Davies permeability ratio K/K0
    ax2_r = ax2.twinx()
    for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
        arr = np.array(gprof[mode])
        x_mm = arr[:, 0] * 1e3
        phi = 1.0 - arr[:, 5]
        # Davies K/K0 where phi > 0.01
        phi0 = 0.14
        k0_inv = phi0**1.5 * (1.0 + 56.0 * phi0**3)
        k_ratio = np.where(phi > 0.08, k0_inv / (np.maximum(phi, 1e-6)**1.5 * (1.0 + 56.0 * phi**3)), np.nan)
        lbl = "One-way" if mode == "one_way" else "Two-way"
        ax2.plot(x_mm, phi, ls, color=col, lw=2.0, label=f"{lbl} $\\phi(x)$")
        ax2_r.plot(x_mm, k_ratio, ":", color=col, lw=1.8, label=f"{lbl} $K(\\phi)/K(\\phi_0)$")
    ax2.set_xlim(8, 22)
    ax2.set_xlabel("Channel position $x$ [mm]")
    ax2.set_ylabel(r"Deposited solid fraction $\phi = 1 - \varepsilon$")
    ax2_r.set_ylabel(r"Davies permeability ratio $K(\phi)/K(\phi_0)$")
    ax2.set_title("(b) Deformed Fraction & Permeability Feedback")
    ax2.grid(True, alpha=0.3)
    l1, lab1 = ax2.get_legend_handles_labels()
    l2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper left")

    # (c) Gas pressure and density profiles (showing >10% compressibility)
    ax3_r = ax3.twinx()
    for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
        arr = np.array(gprof[mode])
        x_mm = arr[:, 0] * 1e3
        p_kpa = arr[:, 1] / 1e3
        rho = arr[:, 2]
        lbl = "One-way" if mode == "one_way" else "Two-way"
        ax3.plot(x_mm, p_kpa, ls, color=col, lw=2.0, label=f"{lbl} $p(x)$ [kPa]")
        ax3_r.plot(x_mm, rho, ":", color=col, lw=1.8, label=f"{lbl} $\\rho(x)$ [kg/m³]")
    ax3.set_xlabel("Channel position $x$ [mm]")
    ax3.set_ylabel("Gas pressure $p$ [kPa]")
    ax3_r.set_ylabel("Gas density $\\rho$ [kg/m³]")
    hc2 = cases[("highcomp_m013", "two_way")]
    ax3.set_title(f"(c) Compressible Gas Pressure & Density ($\\Delta\\rho/\\rho$ = {hc2['drho']*100:.1f}%)")
    ax3.grid(True, alpha=0.3)
    l1, lab1 = ax3.get_legend_handles_labels()
    l2, lab2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper right")

    # (d) Grid / delta convergence of two-way vs one-way compaction & dp
    conv_labels = ["conv_coarse", "conv_medium", "conv_fine"]
    nx_pds = [cases[(l, "two_way")]["nx_pd"] for l in conv_labels]
    comp_ow = [cases[(l, "one_way")]["comp_pct"] for l in conv_labels]
    comp_tw = [cases[(l, "two_way")]["comp_pct"] for l in conv_labels]
    dp_ow = [cases[(l, "one_way")]["dp"] / 1e3 for l in conv_labels]
    dp_tw = [cases[(l, "two_way")]["dp"] / 1e3 for l in conv_labels]

    ax4_r = ax4.twinx()
    l1 = ax4.plot(nx_pds, comp_ow, "o--", color="#1f77b4", lw=1.8, label="One-way compaction [%]")
    l2 = ax4.plot(nx_pds, comp_tw, "o-", color="#d62728", lw=2.0, label="Two-way compaction [%]")
    l3 = ax4_r.plot(nx_pds, dp_ow, "s--", color="#2ca02c", lw=1.6, label="One-way $\\Delta p$ [kPa]")
    l4 = ax4_r.plot(nx_pds, dp_tw, "s-", color="#ff7f0e", lw=1.8, label="Two-way $\\Delta p$ [kPa]")
    ax4.set_xlabel(r"PD axial resolution $N_{x,\mathrm{pd}}$ ($N_{x,\mathrm{cfd}} = 4 N_{x,\mathrm{pd}}$, $m=3$)")
    ax4.set_ylabel("Block compaction $-\\Delta L / L_b$ [%]")
    ax4_r.set_ylabel("Pressure drop $\\Delta p$ [kPa]")
    ax4.set_title("(d) Grid & $\\delta$ Convergence ($u_{\\mathrm{in}} = 40$ m/s)")
    ax4.grid(True, alpha=0.3)
    lines = l1 + l2 + l3 + l4
    ax4.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="center right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate4_twoway_compaction.png")
    plt.close(fig)

    # Check convergence & two-way feedback shift
    d_comp_1 = abs(comp_tw[1] - comp_tw[0])
    d_comp_2 = abs(comp_tw[2] - comp_tw[1])
    d_dp_1 = abs(dp_tw[1] - dp_tw[0])
    d_dp_2 = abs(dp_tw[2] - dp_tw[1])
    convergent = (d_comp_2 < d_comp_1) and (d_dp_2 < d_dp_1)

    hc_ow = cases[("highcomp_m013", "one_way")]
    hc_tw = cases[("highcomp_m013", "two_way")]
    dp_shift = (hc_tw["dp"] - hc_ow["dp"]) / hc_ow["dp"]
    comp_shift = (hc_tw["comp_pct"] - hc_ow["comp_pct"]) / hc_ow["comp_pct"]

    passed = (
        convergent
        and dp_shift >= GATE4_MIN_TWOWAY_SHIFT
        and comp_shift >= GATE4_MIN_TWOWAY_SHIFT
        and hc_tw["drho"] > 0.10
    )
    return passed, {
        "cases": cases,
        "hc_dp_shift": dp_shift,
        "hc_comp_shift": comp_shift,
        "d_comp_coarse_med": d_comp_1,
        "d_comp_med_fine": d_comp_2,
        "d_dp_coarse_med": d_dp_1,
        "d_dp_med_fine": d_dp_2,
    }


def main():
    if not RESULTS_CSV.exists():
        print(f"ERROR: {RESULTS_CSV} not found", file=sys.stderr)
        sys.exit(1)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results(RESULTS_CSV)

    g1_ok, g1 = plot_gate1(data)
    g2_ok, g2 = plot_gate2(data)
    g3_ok, g3 = plot_gate3(data)
    g4_ok, g4 = plot_gate4(data)

    print("=== F0 HEADLINE BENCHMARK SUMMARY ===")
    print(f"Gate 1 (Rigid Davies-DF Re/Mach sweep): {'PASS' if g1_ok else 'FAIL'} "
          f"| max_rel_err={g1['max_rel_err']*100:.3f}% (<=2.5%), max_drho={g1['max_drho_frac']*100:.2f}% (>10%)")
    print(f"Gate 2 (One-way quadratic column):      {'PASS' if g2_ok else 'FAIL'} "
          f"| delta_order={g2['order_delta']:.3f} (>=0.85), finest_L2_u={g2['finest_l2_u']*100:.3f}% (<=2.5%), "
          f"rxn_err={g2['max_reaction_err']:.2e} (<=1e-8)")
    print(f"Gate 3 (Global momentum balance):       {'PASS' if g3_ok else 'FAIL'} "
          f"| drag_pair={g3['err_drag_pair']:.2e} (<=1e-13), clamp={g3['err_clamp_vs_fluid']:.2e} (<=1e-8), "
          f"gas_mom={g3['err_gas_vs_fluid']:.2e} (<=1e-4)")
    print(f"Gate 4 (Two-way coupled compaction):    {'PASS' if g4_ok else 'FAIL'} "
          f"| highcomp dp_shift={g4['hc_dp_shift']*100:+.2f}%, comp_shift={g4['hc_comp_shift']*100:+.2f}%, "
          f"conv_dcomp: {g4['d_comp_coarse_med']:.4f}% -> {g4['d_comp_med_fine']:.4f}%, "
          f"conv_ddp: {g4['d_dp_coarse_med']:.4f} -> {g4['d_dp_med_fine']:.4f} kPa")

    all_ok = g1_ok and g2_ok and g3_ok and g4_ok
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
