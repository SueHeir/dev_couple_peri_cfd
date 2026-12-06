#!/usr/bin/env python3
"""DIRT-standard verification & validation driver for the F0 headline test:
Compressible gas flow through a compressible porous peridynamic solid block
(phi_0 = 0.14, nu = 0.20, Davies 1952/1953 + Ward 1964 permeability).

Parses `results.csv` produced by `bench_f0_deformed_porous_block`, checks all
four gates against strict pass bands (including both C0 Trilinear and C1
Quadratic B-spline B2 kernels in Gates 3 and 4 without relaxing any band),
prints a PASS/FAIL summary, and writes four plots into `plots/`.
"""

import csv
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
            if not row or row[0].strip().startswith("#"):
                continue
            tag = row[0].strip()
            if tag in data:
                data[tag].append(row[1:])
    return data


def interior_phi_ripple(phi: np.ndarray, threshold: float = 0.10):
    """Measure interior cell-boundary ripple of deposited solid fraction phi(x)
    via the local midpoint second-difference residual:
        r_i = |phi[i] - 0.5 * (phi[i-1] + phi[i+1])|
    evaluated over strict interior block cells (at least 2 cells inside the
    physical porous-block faces, where phi[i-2..i+2] > threshold).
    Returns (max_rel_ripple, rms_rel_ripple, interior_dips).
    """
    residuals = []
    vals = []
    dips = 0
    for i in range(2, len(phi) - 2):
        if all(phi[j] > threshold for j in range(i - 2, i + 3)):
            r = abs(phi[i] - 0.5 * (phi[i - 1] + phi[i + 1]))
            residuals.append(r)
            vals.append(phi[i])
            if phi[i] < phi[i - 1]:
                dips += 1
    if not residuals:
        return 0.0, 0.0, 0
    res_arr = np.array(residuals)
    val_arr = np.array(vals)
    max_rel = float(np.max(res_arr / val_arr))
    rms_rel = float(np.sqrt(np.mean(res_arr**2)) / np.mean(val_arr))
    return max_rel, rms_rel, dips


def plot_gate1(data):
    rows = data["GATE1_SWEEP"]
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
    ref_y = (l2_u_d[-1] * 100.0) * (d_over_l / d_over_l[-1]) ** 1.0
    ax2.loglog(d_over_l, ref_y, ":", color="#555555", lw=1.2, label="$O(\\delta)$ reference")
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


def parse_gate3_rows(rows):
    by_kernel = {}
    for r in rows:
        if len(r) == 14:
            k = r[0]
            nums = [float(x) for x in r[1:]]
        else:
            k = "trilinear"
            nums = [float(x) for x in r]
        by_kernel[k] = {
            "f_drag_pd": nums[0],
            "f_drag_cfd": nums[1],
            "f_pgrad_pd": nums[2],
            "f_fluid": nums[3],
            "r_clamp": nums[4],
            "dp_gas_mom": nums[5],
            "dp_gas_cell": nums[6],
            "err_drag": nums[7],
            "err_clamp": nums[8],
            "err_gas": nums[9],
            "err_gas_cell": nums[10],
            "comp_pct": nums[11],
            "drho_frac": nums[12],
        }
    return by_kernel


def plot_gate3(data):
    by_kernel = parse_gate3_rows(data["GATE3_MOMENTUM"])
    primary_key = "b2" if "b2" in by_kernel else next(iter(by_kernel))
    p = by_kernel[primary_key]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    labels = ["$F_{\\mathrm{drag}}$ (PD)", "$F_{\\mathrm{pgrad}}$ (PD)",
              "$F_{\\mathrm{fluid}}$", "$R_{\\mathrm{clamp}}$", "$\\Delta \\dot{P}_{\\mathrm{gas}}$"]
    vals = [p["f_drag_pd"], p["f_pgrad_pd"], p["f_fluid"], p["r_clamp"], p["dp_gas_mom"]]
    colors = ["#1f77b4", "#aec7e8", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = ax1.bar(labels, vals, color=colors, edgecolor="black", lw=0.7)
    ax1.set_ylabel("Axial force [N]")
    klabel = "B2 ($C^1$)" if primary_key == "b2" else "Trilinear ($C^0$)"
    ax1.set_title(
        f"Gate 3: Coupled Steady-State Momentum Balance ({klabel})\n"
        f"(compaction={p['comp_pct']:.2f}%, $\\Delta\\rho/\\rho$={p['drho_frac']*100:.1f}%)"
    )
    ax1.grid(True, axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.01, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    res_labels = ["Drag pair\n(PD vs CFD)", "Clamp vs\n$F_{\\mathrm{fluid}}$",
                  "Gas flux vs\n$F_{\\mathrm{fluid}}$", "Gas cell vs\n$F_{\\mathrm{fluid}}$"]
    gates = [GATE3_DRAG_PAIR_ERR, GATE3_CLAMP_ERR, GATE3_GAS_MOM_ERR, GATE3_GAS_MOM_ERR]
    x = np.arange(len(res_labels))

    if "trilinear" in by_kernel and "b2" in by_kernel:
        w = 0.34
        tri = by_kernel["trilinear"]
        b2 = by_kernel["b2"]
        tri_vals = [max(tri["err_drag"], 1e-16), max(tri["err_clamp"], 1e-16),
                    max(tri["err_gas"], 1e-16), max(tri["err_gas_cell"], 1e-16)]
        b2_vals = [max(b2["err_drag"], 1e-16), max(b2["err_clamp"], 1e-16),
                   max(b2["err_gas"], 1e-16), max(b2["err_gas_cell"], 1e-16)]
        ax2.bar(x - w / 2, tri_vals, width=w, color="#1f77b4", edgecolor="black", lw=0.7, label="Trilinear ($C^0$)")
        ax2.bar(x + w / 2, b2_vals, width=w, color="#2ca02c", edgecolor="black", lw=0.7, label="Quadratic B-spline B2 ($C^1$)")
    else:
        res_vals = [max(p["err_drag"], 1e-16), max(p["err_clamp"], 1e-16),
                    max(p["err_gas"], 1e-16), max(p["err_gas_cell"], 1e-16)]
        ax2.bar(x, res_vals, color="#1f77b4", edgecolor="black", lw=0.7, label="Measured residual")

    for xi, g in zip(x, gates):
        ax2.plot([xi - 0.40, xi + 0.40], [g, g], color="#d62728", lw=2.2)
    ax2.plot([], [], color="#d62728", lw=2.2, label="Pass gate")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1e-1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(res_labels, fontsize=8.5)
    ax2.set_ylabel("Relative imbalance")
    ax2.set_title("Gate 3: Conservation Residuals (C⁰ Trilinear vs C¹ B2)")
    ax2.grid(True, which="both", axis="y", alpha=0.3)
    ax2.legend(fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate3_global_momentum_balance.png")
    plt.close(fig)

    all_passed = True
    summary = {}
    for k, m in by_kernel.items():
        ok = (
            m["err_drag"] <= GATE3_DRAG_PAIR_ERR
            and m["err_clamp"] <= GATE3_CLAMP_ERR
            and m["err_gas"] <= GATE3_GAS_MOM_ERR
        )
        all_passed = all_passed and ok
        summary[k] = {
            "passed": ok,
            "err_drag_pair": m["err_drag"],
            "err_clamp_vs_fluid": m["err_clamp"],
            "err_gas_vs_fluid": m["err_gas"],
            "err_gas_cell_vs_fluid": m["err_gas_cell"],
            "compaction_pct": m["comp_pct"],
            "drho_frac": m["drho_frac"],
        }
    return all_passed, summary


def parse_gate4(data):
    cases = {}
    for r in data["GATE4_CASE"]:
        if len(r) == 14:
            k, label, nx_cfd, nx_pd, u_in, mode = r[0], r[1], int(r[2]), int(r[3]), float(r[4]), r[5]
            nums = [float(x) for x in r[6:]]
        else:
            k = "trilinear"
            label, nx_cfd, nx_pd, u_in, mode = r[0], int(r[1]), int(r[2]), float(r[3]), r[4]
            nums = [float(x) for x in r[5:]]
        cases[(k, label, mode)] = {
            "nx_cfd": nx_cfd,
            "nx_pd": nx_pd,
            "u_in": u_in,
            "dp": nums[0],
            "drho": nums[1],
            "comp_pct": nums[2],
            "u_max_mm": nums[3],
            "phi_max": nums[4],
            "theta_min": nums[5],
        }

    sprof = {}
    for r in data["GATE4_SOLID_PROFILE"]:
        if len(r) == 8:
            k, label, mode = r[0], r[1], r[2]
            vals = [float(x) for x in r[3:]]
        else:
            k, label, mode = "trilinear", r[0], r[1]
            vals = [float(x) for x in r[2:]]
        sprof.setdefault((k, label, mode), []).append(vals)

    gprof = {}
    for r in data["GATE4_GAS_PROFILE"]:
        if len(r) == 9:
            k, label, mode = r[0], r[1], r[2]
            vals = [float(x) for x in r[3:]]
        else:
            k, label, mode = "trilinear", r[0], r[1]
            vals = [float(x) for x in r[2:]]
        gprof.setdefault((k, label, mode), []).append(vals)

    kernels = sorted({k for (k, _, _) in cases.keys()})
    return cases, sprof, gprof, kernels


def plot_gate4(data):
    cases, sprof, gprof, kernels = parse_gate4(data)
    primary_k = "b2" if "b2" in kernels else kernels[0]
    prof_label = "highcomp_m013"

    # Compute ripple metrics per kernel on highcomp_m013 two-way phi(x)
    ripple = {}
    for k in kernels:
        arr = np.array(gprof[(k, prof_label, "two_way")])
        phi = 1.0 - arr[:, 5]
        max_r, rms_r, dips = interior_phi_ripple(phi, threshold=0.10)
        ripple[k] = {"max_rel": max_r, "rms_rel": rms_r, "dips": dips}

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), dpi=180)
    (ax1, ax2), (ax3, ax4) = axes

    # (a) Solid displacement & volumetric strain (primary kernel, one-way vs two-way)
    ax1_r = ax1.twinx()
    for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
        arr = np.array(sprof[(primary_k, prof_label, mode)])
        xr = (arr[:, 0] - 0.010) * 1e3
        ux = arr[:, 2] * 1e3
        th = arr[:, 3] * 100.0
        lbl = "One-way" if mode == "one_way" else "Two-way"
        ax1.plot(xr, ux, ls, color=col, lw=2.0, label=f"{lbl} $u_x$ [mm]")
        ax1_r.plot(xr, th, ":", color=col, lw=1.8, label=f"{lbl} $\\theta$ [%]")
    ax1.set_xlabel("Reference position in block $x_{\\mathrm{ref}} - x_0$ [mm]")
    ax1.set_ylabel("Axial displacement $u_x$ [mm]")
    ax1_r.set_ylabel(r"Solid volumetric strain $\theta$ [%]")
    k_title = "B2 ($C^1$)" if primary_k == "b2" else "Trilinear ($C^0$)"
    ax1.set_title(f"(a) Solid Compaction & Volumetric Strain ({k_title}, $M_{{\\mathrm{{in}}}}\\approx 0.13$)")
    ax1.grid(True, alpha=0.3)
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="center left")

    # (b) Deposited solid fraction phi(x) — direct C0 Trilinear vs C1 B2 comparison!
    ax2_r = ax2.twinx()
    phi0 = 0.14
    k0_inv = phi0**1.5 * (1.0 + 56.0 * phi0**3)
    if "trilinear" in kernels and "b2" in kernels:
        arr_ow = np.array(gprof[("b2", prof_label, "one_way")])
        arr_tri = np.array(gprof[("trilinear", prof_label, "two_way")])
        arr_b2 = np.array(gprof[("b2", prof_label, "two_way")])

        x_ow, phi_ow = arr_ow[:, 0] * 1e3, 1.0 - arr_ow[:, 5]
        x_tri, phi_tri = arr_tri[:, 0] * 1e3, 1.0 - arr_tri[:, 5]
        x_b2, phi_b2 = arr_b2[:, 0] * 1e3, 1.0 - arr_b2[:, 5]

        k_b2 = np.where(phi_b2 > 0.12, k0_inv / (np.maximum(phi_b2, 1e-6)**1.5 * (1.0 + 56.0 * phi_b2**3)), np.nan)
        k_tri = np.where(phi_tri > 0.12, k0_inv / (np.maximum(phi_tri, 1e-6)**1.5 * (1.0 + 56.0 * phi_tri**3)), np.nan)

        ax2.plot(x_ow, phi_ow, "--", color="#7f7f7f", lw=1.5, label="One-way B2 $\\phi(x)$ (rigid)")
        ax2.plot(x_tri, phi_tri, "-", color="#1f77b4", lw=1.8, alpha=0.85,
                 label=f"Two-way Trilinear ($C^0$, ripple {ripple['trilinear']['max_rel']*100:.2f}%)")
        ax2.plot(x_b2, phi_b2, "-", color="#d62728", lw=2.2,
                 label=f"Two-way B2 ($C^1$, ripple {ripple['b2']['max_rel']*100:.2f}%)")
        ax2_r.plot(x_tri, k_tri, ":", color="#1f77b4", lw=1.4, alpha=0.75, label="$K/K_0$ (Trilinear)")
        ax2_r.plot(x_b2, k_b2, ":", color="#d62728", lw=1.8, label="$K/K_0$ (B2)")
        ax2_r.set_ylim(0.50, 1.15)
        ax2.set_title("(b) Deformed $\\phi(x)$: $C^0$ Trilinear Ripple Eliminated by $C^1$ B2")
    else:
        for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
            arr = np.array(gprof[(primary_k, prof_label, mode)])
            x_mm = arr[:, 0] * 1e3
            phi = 1.0 - arr[:, 5]
            k_ratio = np.where(phi > 0.08, k0_inv / (np.maximum(phi, 1e-6)**1.5 * (1.0 + 56.0 * phi**3)), np.nan)
            lbl = "One-way" if mode == "one_way" else "Two-way"
            ax2.plot(x_mm, phi, ls, color=col, lw=2.0, label=f"{lbl} $\\phi(x)$")
            ax2_r.plot(x_mm, k_ratio, ":", color=col, lw=1.8, label=f"{lbl} $K(\\phi)/K(\\phi_0)$")
        ax2.set_title("(b) Deformed Fraction & Permeability Feedback")

    ax2.set_xlim(9, 22)
    ax2.set_xlabel("Channel position $x$ [mm]")
    ax2.set_ylabel(r"Deposited solid fraction $\phi = 1 - \varepsilon$")
    ax2_r.set_ylabel(r"Davies permeability ratio $K(\phi)/K(\phi_0)$")
    ax2.grid(True, alpha=0.3)
    l1, lab1 = ax2.get_legend_handles_labels()
    l2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lab1 + lab2, fontsize=7.6, loc="lower left")

    # (c) Gas pressure and density profiles (primary kernel)
    ax3_r = ax3.twinx()
    for mode, col, ls in [("one_way", "#1f77b4", "--"), ("two_way", "#d62728", "-")]:
        arr = np.array(gprof[(primary_k, prof_label, mode)])
        x_mm = arr[:, 0] * 1e3
        p_kpa = arr[:, 1] / 1e3
        rho = arr[:, 2]
        lbl = "One-way" if mode == "one_way" else "Two-way"
        ax3.plot(x_mm, p_kpa, ls, color=col, lw=2.0, label=f"{lbl} $p(x)$ [kPa]")
        ax3_r.plot(x_mm, rho, ":", color=col, lw=1.8, label=f"{lbl} $\\rho(x)$ [kg/m³]")
    ax3.set_xlabel("Channel position $x$ [mm]")
    ax3.set_ylabel("Gas pressure $p$ [kPa]")
    ax3_r.set_ylabel("Gas density $\\rho$ [kg/m³]")
    hc2 = cases[(primary_k, "highcomp_m013", "two_way")]
    ax3.set_title(f"(c) Compressible Gas Pressure & Density ({k_title}, $\\Delta\\rho/\\rho$ = {hc2['drho']*100:.1f}%)")
    ax3.grid(True, alpha=0.3)
    l1, lab1 = ax3.get_legend_handles_labels()
    l2, lab2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper right")

    # (d) Grid / delta convergence of two-way vs one-way compaction & dp
    conv_labels = ["conv_coarse", "conv_medium", "conv_fine"]
    nx_pds = [cases[(primary_k, l, "two_way")]["nx_pd"] for l in conv_labels]
    comp_ow = [cases[(primary_k, l, "one_way")]["comp_pct"] for l in conv_labels]
    comp_tw = [cases[(primary_k, l, "two_way")]["comp_pct"] for l in conv_labels]
    dp_ow = [cases[(primary_k, l, "one_way")]["dp"] / 1e3 for l in conv_labels]
    dp_tw = [cases[(primary_k, l, "two_way")]["dp"] / 1e3 for l in conv_labels]

    ax4_r = ax4.twinx()
    l1 = ax4.plot(nx_pds, comp_ow, "o--", color="#1f77b4", lw=1.8, label=f"One-way {k_title} comp [%]")
    l2 = ax4.plot(nx_pds, comp_tw, "o-", color="#d62728", lw=2.0, label=f"Two-way {k_title} comp [%]")
    l3 = ax4_r.plot(nx_pds, dp_ow, "s--", color="#2ca02c", lw=1.6, label=f"One-way {k_title} $\\Delta p$ [kPa]")
    l4 = ax4_r.plot(nx_pds, dp_tw, "s-", color="#ff7f0e", lw=1.8, label=f"Two-way {k_title} $\\Delta p$ [kPa]")
    lines = l1 + l2 + l3 + l4
    if "trilinear" in kernels and primary_k == "b2":
        comp_tri = [cases[("trilinear", l, "two_way")]["comp_pct"] for l in conv_labels]
        dp_tri = [cases[("trilinear", l, "two_way")]["dp"] / 1e3 for l in conv_labels]
        l5 = ax4.plot(nx_pds, comp_tri, "^:", color="#9467bd", lw=1.4, label="Two-way Trilinear comp [%]")
        l6 = ax4_r.plot(nx_pds, dp_tri, "v:", color="#8c564b", lw=1.4, label="Two-way Trilinear $\\Delta p$ [kPa]")
        lines = lines + l5 + l6
    ax4.set_xlabel(r"PD axial resolution $N_{x,\mathrm{pd}}$ ($N_{x,\mathrm{cfd}} = 3 N_{x,\mathrm{pd}}$, $m=3$)")
    ax4.set_ylabel("Block compaction $-\\Delta L / L_b$ [%]")
    ax4_r.set_ylabel("Pressure drop $\\Delta p$ [kPa]")
    ax4.set_title("(d) Grid & $\\delta$ Convergence ($u_{\\mathrm{in}} = 40$ m/s)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="center right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "gate4_twoway_compaction.png")
    plt.close(fig)

    # Check pass bands on EVERY kernel present (never relax!)
    all_passed = True
    per_kernel = {}
    for k in kernels:
        c_tw = [cases[(k, l, "two_way")]["comp_pct"] for l in conv_labels]
        d_tw = [cases[(k, l, "two_way")]["dp"] / 1e3 for l in conv_labels]
        d_comp_1 = abs(c_tw[1] - c_tw[0])
        d_comp_2 = abs(c_tw[2] - c_tw[1])
        d_dp_1 = abs(d_tw[1] - d_tw[0])
        d_dp_2 = abs(d_tw[2] - d_tw[1])
        convergent = (d_comp_2 < d_comp_1) and (d_dp_2 < d_dp_1)

        hc_ow = cases[(k, "highcomp_m013", "one_way")]
        hc_tw = cases[(k, "highcomp_m013", "two_way")]
        dp_shift = (hc_tw["dp"] - hc_ow["dp"]) / hc_ow["dp"]
        comp_shift = (hc_tw["comp_pct"] - hc_ow["comp_pct"]) / hc_ow["comp_pct"]
        ok = (
            convergent
            and dp_shift >= GATE4_MIN_TWOWAY_SHIFT
            and comp_shift >= GATE4_MIN_TWOWAY_SHIFT
            and hc_tw["drho"] > 0.10
        )
        all_passed = all_passed and ok
        per_kernel[k] = {
            "passed": ok,
            "hc_dp_shift": dp_shift,
            "hc_comp_shift": comp_shift,
            "hc_drho": hc_tw["drho"],
            "hc_phi_max": hc_tw["phi_max"],
            "hc_theta_min": hc_tw["theta_min"],
            "d_comp_coarse_med": d_comp_1,
            "d_comp_med_fine": d_comp_2,
            "d_dp_coarse_med": d_dp_1,
            "d_dp_med_fine": d_dp_2,
            "ripple_max_rel": ripple[k]["max_rel"],
            "ripple_rms_rel": ripple[k]["rms_rel"],
            "ripple_dips": ripple[k]["dips"],
        }

    return all_passed, {"cases": cases, "per_kernel": per_kernel}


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
    for k, m in sorted(g3.items()):
        print(f"Gate 3 [{k:9s}] (Global momentum): {'PASS' if m['passed'] else 'FAIL'} "
              f"| drag_pair={m['err_drag_pair']:.2e} (<=1e-13), clamp={m['err_clamp_vs_fluid']:.2e} (<=1e-8), "
              f"gas_mom={m['err_gas_vs_fluid']:.2e} (<=1e-4), gas_cell={m['err_gas_cell_vs_fluid']:.2e}")
    for k, m in sorted(g4["per_kernel"].items()):
        print(f"Gate 4 [{k:9s}] (Two-way compact): {'PASS' if m['passed'] else 'FAIL'} "
              f"| dp_shift={m['hc_dp_shift']*100:+.2f}%, comp_shift={m['hc_comp_shift']*100:+.2f}%, "
              f"conv_dcomp: {m['d_comp_coarse_med']:.4f}% -> {m['d_comp_med_fine']:.4f}%, "
              f"conv_ddp: {m['d_dp_coarse_med']:.4f} -> {m['d_dp_med_fine']:.4f} kPa, "
              f"phi_ripple_max={m['ripple_max_rel']*100:.2f}% (rms={m['ripple_rms_rel']*100:.2f}%, dips={m['ripple_dips']})")

    if "trilinear" in g4["per_kernel"] and "b2" in g4["per_kernel"]:
        r_tri = g4["per_kernel"]["trilinear"]["ripple_max_rel"]
        r_b2 = g4["per_kernel"]["b2"]["ripple_max_rel"]
        rms_tri = g4["per_kernel"]["trilinear"]["ripple_rms_rel"]
        rms_b2 = g4["per_kernel"]["b2"]["ripple_rms_rel"]
        print(f"B2 vs Trilinear phi(x) ripple reduction: "
              f"max {r_tri*100:.2f}% -> {r_b2*100:.2f}% ({r_tri/max(r_b2,1e-12):.1f}x), "
              f"rms {rms_tri*100:.2f}% -> {rms_b2*100:.2f}% ({rms_tri/max(rms_b2,1e-12):.1f}x)")

    all_ok = g1_ok and g2_ok and g3_ok and g4_ok
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
