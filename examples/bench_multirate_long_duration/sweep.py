#!/usr/bin/env python3
"""Generic multirate long-duration porous-solid heating verification &
validation sweep (DIRT standard).

Gates:
  1. Short-window equivalence to fully time-accurate explicit RK3 (t = 0.05 s):
     - L2 rel error in solid temperature rise <= 2.0%
     - L2 rel error in gas temperature profile <= 0.5%
     - Rel error in slab pressure drop <= 1.0%
  2. Exchange-interval convergence by halving dt_exch over t = 10.0 s:
     - Strictly monotone error reduction in solid temperature rise on every halving
     - Observed temporal convergence order >= 0.85
     - Adaptive schedule L2 rel error in T_s <= 1.0% vs finest fixed dt_exch
     - Negative control (dt_exch = 5.0 s) exhibits degraded error >= 1.5%
  3. Long-duration porous-slab heating demo (t_end >= 40.0 s; here 50.0 s):
     - Reaches t_end >= 40.0 s with substantial slab heating (mean dT_s >= 150 K)
     - Adaptive dt_exch actively adapts (dt_max / dt_min >= 2.0)
     - Active point gas mass source (cum_mass_src > 0)
  4. Global mass and energy conservation over the 50.0 s run:
     - Global CV mass balance rel error <= 1.0e-4
     - Solid energy balance rel error <= 1.0e-12
     - Coupled (gas CV + solid) energy balance rel error <= 1.0e-4
  5. Wall-clock speed-up reported (direct short-window and projected 50 s).
"""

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

# Strict pass bands (never relaxed)
MAX_SHORT_DTS_ERR = 0.02       # 2.0 % L2 rel error in solid temperature rise vs explicit RK3
MAX_SHORT_TG_ERR = 0.005       # 0.5 % L2 rel error in gas temperature vs explicit RK3
MAX_SHORT_DP_ERR = 0.01        # 1.0 % rel error in slab pressure drop vs explicit RK3

MIN_CONV_ORDER = 0.85          # formal 1st-order O(dt_exch) operator-splitting convergence
MAX_ADAPT_10S_TS_ERR = 0.01    # 1.0 % L2 rel error vs finest fixed dt_exch
MIN_NEG_CTRL_DTS_ERR = 0.015   # >= 1.5 % solid-heating error at coarse dt_exch = 5.0 s

MIN_LONG_DURATION_S = 40.0     # >= 40 s of solid time
MIN_LONG_HEATING_K = 150.0     # substantial slab heating over 50 s
MIN_ADAPT_SPAN_RATIO = 2.0     # adaptive dt_exch must span at least 2x dynamic range

MAX_REL_MASS_ERR = 1.0e-4      # global open-channel CV mass conservation
MAX_REL_SOLID_E_ERR = 1.0e-12  # discrete solid thermal energy conservation
MAX_REL_COUPLED_E_ERR = 1.0e-4 # global coupled (gas CV + solid) energy conservation


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_multirate_long_duration"]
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
    else:
        raw = run_binary()
        CSV_PATH.write_text(raw)

    meta = {"host": host, "arch": arch}
    short_rows = []
    conv_fixed = []
    conv_adapt = None
    neg_ctrl = None
    long_hist = []
    long_prof = {}
    long_sum = None

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "META":
            for tok in p[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    meta[k] = v
        elif tag == "SHORT_WINDOW":
            short_rows.append({
                "label": p[1],
                "dt": float(p[2]),
                "cfd_steps": int(p[3]),
                "solid_steps": int(p[4]),
                "wall_s": float(p[5]),
                "err_dts": float(p[6]),
                "err_tg": float(p[7]),
                "err_dp": float(p[8]),
                "dp_pa": float(p[9]),
                "speedup": float(p[10]),
            })
        elif tag == "EXCH_CONV":
            row = {
                "kind": p[1],
                "dt_exch": float(p[2]),
                "exchanges": int(p[3]),
                "cfd_substeps": int(p[4]),
                "solid_substeps": int(p[5]),
                "wall_s": float(p[6]),
                "err_ts": float(p[7]),
                "err_dts": float(p[8]),
                "err_tg": float(p[9]),
                "err_dp": float(p[10]),
                "rel_mass_err": float(p[11]),
                "rel_energy_err": float(p[12]),
            }
            if row["kind"] == "fixed":
                conv_fixed.append(row)
            else:
                conv_adapt = row
        elif tag == "NEG_CTRL":
            neg_ctrl = {
                "label": p[1],
                "dt_exch": float(p[2]),
                "exchanges": int(p[3]),
                "cfd_substeps": int(p[4]),
                "wall_s": float(p[5]),
                "err_dts": float(p[6]),
                "err_tg": float(p[7]),
            }
        elif tag == "LONG_HISTORY":
            long_hist.append({
                "idx": int(p[1]),
                "t": float(p[2]),
                "dt_exch": float(p[3]),
                "solid_substeps": int(p[4]),
                "cfd_substeps": int(p[5]),
                "ts_min": float(p[6]),
                "ts_mean": float(p[7]),
                "ts_max": float(p[8]),
                "tg_out": float(p[9]),
                "dp_pa": float(p[10]),
                "q_gs_w": float(p[11]),
                "mdot_src": float(p[12]),
                "rel_mass_err": float(p[13]),
                "rel_energy_err": float(p[14]),
                "indicator": float(p[15]),
            })
        elif tag == "LONG_PROFILE":
            t_snap = float(p[1])
            long_prof.setdefault(t_snap, []).append((float(p[2]), float(p[3]), float(p[4])))
        elif tag == "LONG_SUMMARY":
            long_sum = {
                "t_end": float(p[1]),
                "exchanges": int(p[2]),
                "cfd_substeps": int(p[3]),
                "solid_substeps": int(p[4]),
                "wall_s": float(p[5]),
                "dt_min": float(p[6]),
                "dt_max": float(p[7]),
                "ts_min": float(p[8]),
                "ts_mean": float(p[9]),
                "ts_max": float(p[10]),
                "cum_mass_src": float(p[11]),
                "cum_q_gs": float(p[12]),
                "rel_mass_err": float(p[13]),
                "rel_solid_e_err": float(p[14]),
                "rel_coupled_e_err": float(p[15]),
                "dt_ac_mean": float(p[16]),
                "exp_proj_wall_50s": float(p[17]),
                "speedup_50s_proj": float(p[18]),
            }

    assert short_rows and conv_fixed and conv_adapt and neg_ctrl and long_hist and long_sum, \
        "Incomplete CSV data from bench_multirate_long_duration"

    # ── Evaluate all gates ───────────────────────────────────────────────────
    failures = []

    # Gate 1: short-window equivalence
    exp_short = short_rows[0]
    mr_short = short_rows[1:]
    finest_short = mr_short[-1]
    if finest_short["err_dts"] > MAX_SHORT_DTS_ERR:
        failures.append(f"Gate 1: short-window dT_s L2 err {finest_short['err_dts']:.3e} > {MAX_SHORT_DTS_ERR}")
    if finest_short["err_tg"] > MAX_SHORT_TG_ERR:
        failures.append(f"Gate 1: short-window T_g L2 err {finest_short['err_tg']:.3e} > {MAX_SHORT_TG_ERR}")
    if finest_short["err_dp"] > MAX_SHORT_DP_ERR:
        failures.append(f"Gate 1: short-window dp err {finest_short['err_dp']:.3e} > {MAX_SHORT_DP_ERR}")

    # Gate 2: exchange-interval halving convergence (excluding finest reference itself)
    conv_eval = conv_fixed[:-1]
    dts = np.array([r["dt_exch"] for r in conv_eval])
    errs_dts = np.array([r["err_dts"] for r in conv_eval])
    errs_tg = np.array([r["err_tg"] for r in conv_eval])
    monotone = all(errs_dts[i + 1] < errs_dts[i] for i in range(len(errs_dts) - 1))
    if not monotone:
        failures.append(f"Gate 2: non-monotone exchange-interval convergence: {errs_dts}")
    # Pairwise orders on consecutive halvings & log-log fit
    orders = [math.log2(errs_dts[i] / max(errs_dts[i + 1], 1e-30)) for i in range(len(errs_dts) - 1)]
    fit_order = float(np.polyfit(np.log(dts), np.log(np.maximum(errs_dts, 1e-30)), 1)[0])
    if fit_order < MIN_CONV_ORDER:
        failures.append(f"Gate 2: fitted convergence order {fit_order:.3f} < {MIN_CONV_ORDER}")
    if conv_adapt["err_ts"] > MAX_ADAPT_10S_TS_ERR:
        failures.append(f"Gate 2: adaptive 10 s T_s err {conv_adapt['err_ts']:.3e} > {MAX_ADAPT_10S_TS_ERR}")
    if neg_ctrl["err_dts"] < MIN_NEG_CTRL_DTS_ERR:
        failures.append(f"Gate 2 (neg ctrl): coarse dt=5.0s err {neg_ctrl['err_dts']:.3e} < {MIN_NEG_CTRL_DTS_ERR}")

    # Gate 3: long-duration demo (>= 40 s)
    t_s0 = float(meta.get("t_s0", 300.0))
    if long_sum["t_end"] < MIN_LONG_DURATION_S:
        failures.append(f"Gate 3: t_end {long_sum['t_end']} < {MIN_LONG_DURATION_S}")
    if (long_sum["ts_mean"] - t_s0) < MIN_LONG_HEATING_K:
        failures.append(f"Gate 3: mean solid heating {long_sum['ts_mean'] - t_s0:.2f} K < {MIN_LONG_HEATING_K} K")
    adapt_ratio = long_sum["dt_max"] / max(long_sum["dt_min"], 1e-12)
    if adapt_ratio < MIN_ADAPT_SPAN_RATIO:
        failures.append(f"Gate 3: adaptive dt_exch span ratio {adapt_ratio:.2f} < {MIN_ADAPT_SPAN_RATIO}")
    if long_sum["cum_mass_src"] <= 0.0:
        failures.append(f"Gate 3: point mass source not active (cum_mass_src={long_sum['cum_mass_src']})")

    # Gate 4: global mass & energy conservation over 50 s
    if long_sum["rel_mass_err"] > MAX_REL_MASS_ERR:
        failures.append(f"Gate 4: rel mass balance err {long_sum['rel_mass_err']:.3e} > {MAX_REL_MASS_ERR}")
    if long_sum["rel_solid_e_err"] > MAX_REL_SOLID_E_ERR:
        failures.append(f"Gate 4: rel solid energy err {long_sum['rel_solid_e_err']:.3e} > {MAX_REL_SOLID_E_ERR}")
    if long_sum["rel_coupled_e_err"] > MAX_REL_COUPLED_E_ERR:
        failures.append(f"Gate 4: rel coupled energy err {long_sum['rel_coupled_e_err']:.3e} > {MAX_REL_COUPLED_E_ERR}")

    # ── Generate DIRT-standard plots ─────────────────────────────────────────
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "savefig.dpi": 160,
    })

    # Plot 1: Exchange-interval convergence + adaptive efficiency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.loglog(dts, errs_dts, "o-", lw=2, label=f"Fixed $\\Delta t_{{\\mathrm{{exch}}}}$ ($\\Delta T_s$ L2, order={fit_order:.2f})")
    ax1.loglog(dts, errs_tg, "s--", lw=1.6, label="Fixed $\\Delta t_{\\mathrm{exch}}$ ($T_g$ L2)")
    ref_line = errs_dts[-1] * (dts / dts[-1]) ** 1.0
    ax1.loglog(dts, ref_line, "k:", lw=1.2, label="$O(\\Delta t_{\\mathrm{exch}})$ reference")
    ax1.loglog([conv_adapt["dt_exch"]], [conv_adapt["err_dts"]], "D", ms=8, color="tab:green",
               label=f"Adaptive (mean $\\Delta t$={conv_adapt['dt_exch']:.2f} s)")
    ax1.loglog([neg_ctrl["dt_exch"]], [neg_ctrl["err_dts"]], "x", ms=9, mew=2.2, color="tab:red",
               label=f"Neg. ctrl ($\\Delta t$=5.0 s, err={neg_ctrl['err_dts']*100:.1f}%)")
    ax1.set_xlabel("Exchange interval $\\Delta t_{\\mathrm{exch}}$ [s]")
    ax1.set_ylabel("Relative L2 error vs. finest ($\\Delta t = 0.125$ s)")
    ax1.set_title("Gate 2: Exchange-Interval Halving Convergence ($t = 10$ s)")
    ax1.legend(fontsize=8.5, loc="lower right")

    fixed_sub = [r["cfd_substeps"] for r in conv_eval]
    ax2.loglog(fixed_sub, errs_dts, "o-", lw=2, label="Fixed $\\Delta t_{\\mathrm{exch}}$")
    ax2.loglog([conv_adapt["cfd_substeps"]], [conv_adapt["err_dts"]], "D", ms=9, color="tab:green",
               label=f"Adaptive ({conv_adapt['exchanges']} exch, {conv_adapt['cfd_substeps']} CFD steps)")
    ax2.set_xlabel("Total CFD pseudo-time steps")
    ax2.set_ylabel("Relative L2 error in $\\Delta T_s(x, 10\\text{ s})$")
    ax2.set_title("Accuracy vs. CFD Sub-Step Cost ($t = 10$ s)")
    ax2.legend(fontsize=8.5)
    fig.suptitle(f"Multirate Exchange-Interval Convergence ({meta['host']}, {meta['arch']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "exchange_interval_convergence.png")
    plt.close(fig)

    # Plot 2: 50 s long-duration porous-slab heating dashboard
    t_arr = np.array([r["t"] for r in long_hist])
    dt_arr = np.array([r["dt_exch"] for r in long_hist])
    ts_min_arr = np.array([r["ts_min"] for r in long_hist])
    ts_mean_arr = np.array([r["ts_mean"] for r in long_hist])
    ts_max_arr = np.array([r["ts_max"] for r in long_hist])
    tg_out_arr = np.array([r["tg_out"] for r in long_hist])
    q_gs_arr = np.array([r["q_gs_w"] for r in long_hist])
    mdot_arr = np.array([r["mdot_src"] for r in long_hist])
    ind_arr = np.array([r["indicator"] for r in long_hist])

    fig, axs = plt.subplots(2, 2, figsize=(12.0, 8.2))
    ax = axs[0, 0]
    ax.fill_between(t_arr, ts_min_arr, ts_max_arr, alpha=0.22, color="tab:orange", label="Solid $T_s$ [min, max]")
    ax.plot(t_arr, ts_mean_arr, "-", lw=2.2, color="tab:orange", label="Solid mean $T_s$")
    ax.plot(t_arr, tg_out_arr, "--", lw=1.8, color="tab:blue", label="Downstream gas $T_{g,\\mathrm{out}}$")
    ax.axhline(float(meta.get("t_in", 600.0)), color="k", ls=":", lw=1.1, label="Inflow $T_{\\mathrm{in}}$")
    ax.set_xlabel("Physical solid time $t$ [s]")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("(a) 50 s Porous-Slab Thermal Evolution")
    ax.legend(fontsize=8.5)

    ax = axs[0, 1]
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(long_prof)))
    for col, t_snap in zip(colors, sorted(long_prof.keys())):
        pts = long_prof[t_snap]
        xs = [q[0] * 100.0 for q in pts]
        tss = [q[1] for q in pts]
        tgs = [q[2] for q in pts]
        ax.plot(xs, tss, "-", lw=2.0, color=col, label=f"$T_s$ ($t={t_snap:.0f}$ s)")
        ax.plot(xs, tgs, ":", lw=1.3, color=col)
    ax.set_xlabel("Axial position $x$ [cm]")
    ax.set_ylabel("Temperature [K]")
    ax.set_title("(b) Axial Profiles (solid = $T_s$, dotted = $T_g$)")
    ax.legend(fontsize=8.0, ncol=2)

    ax = axs[1, 0]
    ax.step(t_arr, dt_arr, where="post", lw=2.0, color="tab:green", label="$\\Delta t_{\\mathrm{exch}}(t)$ [s]")
    ax.set_xlabel("Physical solid time $t$ [s]")
    ax.set_ylabel("Exchange interval $\\Delta t_{\\mathrm{exch}}$ [s]", color="tab:green")
    ax2_r = ax.twinx()
    ax2_r.plot(t_arr, ind_arr, "--", lw=1.4, color="tab:purple", alpha=0.85, label="Change indicator $\\eta$")
    ax2_r.axhline(1.0, color="tab:purple", ls=":", lw=1.0)
    ax2_r.set_ylabel("Solid change indicator $\\eta$", color="tab:purple")
    ax2_r.grid(False)
    ax.set_title("(c) Adaptive Exchange Interval & Change Rate Indicator")

    ax = axs[1, 1]
    ax.plot(t_arr, q_gs_arr / 1e3, "-", lw=2.0, color="tab:red", label="Interphase heat $\\dot{Q}_{gs}$ [kW]")
    ax.set_xlabel("Physical solid time $t$ [s]")
    ax.set_ylabel("Interphase heat rate $\\dot{Q}_{gs}$ [kW]", color="tab:red")
    ax3_r = ax.twinx()
    ax3_r.plot(t_arr, mdot_arr * 1e3, "--", lw=1.8, color="tab:cyan", label="Mass source $\\dot{M}_{\\mathrm{src}}$ [g/s]")
    ax3_r.set_ylabel("Gas mass release $\\dot{M}_{\\mathrm{src}}$ [g/s]", color="tab:cyan")
    ax3_r.grid(False)
    ax.set_title("(d) Interphase Heat Transfer & Gas-Release Source")

    fig.suptitle(
        f"Generic 50 s Multirate Porous-Slab Heating ({long_sum['exchanges']} exchanges, "
        f"{long_sum['wall_s']:.2f} s wall on {meta['host']})",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(PLOTS / "long_duration_heating_50s.png")
    plt.close(fig)

    # Plot 3: Global conservation over 50 s + wall-clock speed-up
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    mass_err_arr = np.maximum(np.array([r["rel_mass_err"] for r in long_hist]), 1e-16)
    ener_err_arr = np.maximum(np.array([r["rel_energy_err"] for r in long_hist]), 1e-16)
    ax1.semilogy(t_arr, mass_err_arr, "-", lw=2.0, label="Global CV mass rel. error")
    ax1.semilogy(t_arr, ener_err_arr, "--", lw=2.0, label="Coupled (gas+solid) energy rel. error")
    ax1.axhline(MAX_REL_MASS_ERR, color="tab:red", ls=":", lw=1.4, label=f"Pass band ({MAX_REL_MASS_ERR:.0e})")
    ax1.set_xlabel("Physical solid time $t$ [s]")
    ax1.set_ylabel("Cumulative relative conservation error")
    ax1.set_title("Gate 4: Global Mass & Energy Conservation (50 s)")
    ax1.set_ylim(1e-10, 1e-2)
    ax1.legend(fontsize=8.5)

    labels = [
        f"Short (0.05 s)\nExplicit RK3",
        f"Short (0.05 s)\nMultirate",
        f"Long (50 s)\nExplicit (proj.)",
        f"Long (50 s)\nMultirate (meas.)",
    ]
    walls = [
        exp_short["wall_s"],
        finest_short["wall_s"],
        long_sum["exp_proj_wall_50s"],
        long_sum["wall_s"],
    ]
    bar_colors = ["tab:gray", "tab:blue", "tab:gray", "tab:green"]
    bars = ax2.bar(labels, walls, color=bar_colors, edgecolor="k", alpha=0.88)
    ax2.set_yscale("log")
    ax2.set_ylabel("Wall-clock time [s] (log scale)")
    ax2.set_title(
        f"Gate 5: Wall-Clock Speed-Up ({finest_short['speedup']:.1f}× short, "
        f"{long_sum['speedup_50s_proj']:.0f}× @ 50 s)"
    )
    for b, w in zip(bars, walls):
        ax2.text(b.get_x() + b.get_width() / 2.0, w * 1.25, f"{w:.2f} s", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(min(walls) * 0.3, max(walls) * 4.0)

    fig.suptitle(f"Global Conservation & Wall-Clock Speed-Up ({meta['host']}, {meta['arch']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "conservation_and_speedup.png")
    plt.close(fig)

    # ── Summary report ───────────────────────────────────────────────────────
    print("=" * 72)
    print(f"Multirate Long-Duration Benchmark Summary  [host={meta['host']} arch={meta['arch']}]")
    print("=" * 72)
    print(f"Gate 1 (Short window t=0.05 s vs explicit RK3, {exp_short['cfd_steps']} steps, {exp_short['wall_s']:.3f} s):")
    for r in mr_short:
        print(f"  {r['label']:22s}  dT_s_L2={r['err_dts']:.3e}  T_g_L2={r['err_tg']:.3e}  "
              f"dp_err={r['err_dp']:.3e}  wall={r['wall_s']:.3f}s  speedup={r['speedup']:.2f}x")
    print(f"Gate 2 (Exchange-interval halving over t=10 s):")
    print(f"  Monotone={monotone}  pairwise_orders={[round(o, 3) for o in orders]}  fit_order={fit_order:.3f}")
    print(f"  Adaptive: exch={conv_adapt['exchanges']} cfd_steps={conv_adapt['cfd_substeps']} "
          f"T_s_L2={conv_adapt['err_ts']:.3e} dT_s_L2={conv_adapt['err_dts']:.3e} wall={conv_adapt['wall_s']:.3f}s")
    print(f"  NegCtrl (dt=5.0 s): dT_s_L2={neg_ctrl['err_dts']:.3e} T_g_L2={neg_ctrl['err_tg']:.3e}")
    print(f"Gate 3 (Long-duration 50 s adaptive demo):")
    print(f"  t_end={long_sum['t_end']:.1f}s  exchanges={long_sum['exchanges']}  "
          f"cfd_substeps={long_sum['cfd_substeps']}  solid_substeps={long_sum['solid_substeps']}")
    print(f"  dt_exch in [{long_sum['dt_min']:.3f}, {long_sum['dt_max']:.3f}] s (ratio={adapt_ratio:.2f}x)")
    print(f"  T_s final: min={long_sum['ts_min']:.2f} K  mean={long_sum['ts_mean']:.2f} K  max={long_sum['ts_max']:.2f} K")
    print(f"  cum_mass_src={long_sum['cum_mass_src']:.4e} kg  cum_q_gs={long_sum['cum_q_gs']:.4e} J")
    print(f"Gate 4 (Global conservation over 50 s):")
    print(f"  rel_mass_err={long_sum['rel_mass_err']:.3e} (band <= {MAX_REL_MASS_ERR:.1e})")
    print(f"  rel_solid_e_err={long_sum['rel_solid_e_err']:.3e} (band <= {MAX_REL_SOLID_E_ERR:.1e})")
    print(f"  rel_coupled_e_err={long_sum['rel_coupled_e_err']:.3e} (band <= {MAX_REL_COUPLED_E_ERR:.1e})")
    print(f"Gate 5 (Wall-clock speed-up on {meta['host']}):")
    print(f"  50 s multirate wall={long_sum['wall_s']:.3f} s  vs  projected explicit RK3={long_sum['exp_proj_wall_50s']:.1f} s  "
          f"-> {long_sum['speedup_50s_proj']:.1f}x speed-up")
    print("=" * 72)

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print(f"  FAIL: {f}")
        sys.exit(1)
    else:
        print("STATUS: PASS (all 5 gates passed within strict bands)")


if __name__ == "__main__":
    main()
