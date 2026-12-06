#!/usr/bin/env python3
"""Rung F3 Gates 1 & 3: LTNE thermal equilibration vs. analytic ODE + total
energy conservation to round-off with active peri_thermal conduction."""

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

ORDER_GATE = 0.95
FINEST_REL_ERR_GATE = 5.0e-3
ENERGY_ROUNDOFF_GATE = 1.0e-13


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_f3_thermal_equilibration"]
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

    equil_rows, equil_trace, conserve_rows, conserve_trace = [], [], [], []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        if p[0] == "EQUIL":
            equil_rows.append({
                "corr": p[1],
                "integrator": p[2],
                "n_per_tau": int(p[3]),
                "dt": float(p[4]),
                "max_tg_err": float(p[5]),
                "max_ts_err": float(p[6]),
                "max_e_err": float(p[7]),
            })
        elif p[0] == "EQUIL_TRACE":
            equil_trace.append({
                "corr": p[1],
                "t_tau": float(p[2]),
                "tg_num": float(p[3]),
                "tg_ex": float(p[4]),
                "ts_num": float(p[5]),
                "ts_ex": float(p[6]),
                "e_err": float(p[7]),
            })
        elif p[0] == "CONSERVE":
            conserve_rows.append({
                "order": p[1],
                "integrator": p[2],
                "kernel": p[3],
                "steps": int(p[4]),
                "delta_eg": float(p[5]),
                "max_e_err": float(p[6]),
            })
        elif p[0] == "CONSERVE_TRACE":
            conserve_trace.append({
                "step": int(p[1]),
                "eg": float(p[2]),
                "es": float(p[3]),
                "etot": float(p[4]),
                "e_err": float(p[5]),
            })

    failures = []
    # Check temporal convergence order and finest-dt accuracy for every (corr, integrator)
    orders_summary = {}
    for corr in ["wakao_kaguei", "gunn"]:
        for integ in ["euler", "rk3"]:
            sub = sorted(
                [r for r in equil_rows if r["corr"] == corr and r["integrator"] == integ],
                key=lambda r: r["n_per_tau"],
            )
            dts = np.array([r["dt"] for r in sub])
            tg_errs = np.array([r["max_tg_err"] for r in sub])
            ts_errs = np.array([r["max_ts_err"] for r in sub])
            slope_g = np.polyfit(np.log(dts), np.log(tg_errs), 1)[0]
            slope_s = np.polyfit(np.log(dts), np.log(ts_errs), 1)[0]
            orders_summary[(corr, integ)] = (slope_g, slope_s, tg_errs[-1], ts_errs[-1])

            if not (np.isfinite(slope_g) and np.isfinite(slope_s)) or slope_g < ORDER_GATE or slope_s < ORDER_GATE:
                failures.append(
                    f"EQUIL order {corr}/{integ}: slope_g={slope_g:.3f}, slope_s={slope_s:.3f} < {ORDER_GATE}"
                )
            if not (np.isfinite(tg_errs[-1]) and np.isfinite(ts_errs[-1])) or tg_errs[-1] > FINEST_REL_ERR_GATE or ts_errs[-1] > FINEST_REL_ERR_GATE:
                failures.append(
                    f"EQUIL finest err {corr}/{integ}: tg={tg_errs[-1]:.3e}, ts={ts_errs[-1]:.3e} > {FINEST_REL_ERR_GATE}"
                )
            for r in sub:
                if not np.isfinite(r["max_e_err"]) or r["max_e_err"] > ENERGY_ROUNDOFF_GATE:
                    failures.append(
                        f"EQUIL energy {corr}/{integ} N={r['n_per_tau']}: err={r['max_e_err']:.3e} > {ENERGY_ROUNDOFF_GATE}"
                    )

    for r in conserve_rows:
        if not np.isfinite(r["max_e_err"]) or r["max_e_err"] > ENERGY_ROUNDOFF_GATE:
            failures.append(
                f"CONSERVE {r['order']}/{r['integrator']}/{r['kernel']}: err={r['max_e_err']:.3e} > {ENERGY_ROUNDOFF_GATE}"
            )
        if not np.isfinite(r["delta_eg"]) or r["delta_eg"] <= 1.0:
            failures.append(
                f"CONSERVE {r['order']}/{r['integrator']}/{r['kernel']}: trivial heat exchange delta_eg={r['delta_eg']:.3e}"
            )

    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Equilibration time history + dt convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for corr, color, ls in [("wakao_kaguei", "#1f77b4", "-"), ("gunn", "#ff7f0e", "--")]:
        tr = [r for r in equil_trace if r["corr"] == corr]
        t = [r["t_tau"] for r in tr]
        ax1.plot(t, [r["tg_ex"] for r in tr], color=color, ls=ls, lw=1.6, label=f"{corr} $T_g$ exact")
        ax1.plot(t, [r["ts_ex"] for r in tr], color=color, ls=ls, lw=1.6, alpha=0.65)
        ax1.scatter(t[::4], [r["tg_num"] for r in tr][::4], color=color, s=22, marker="o", zorder=4)
        ax1.scatter(t[::4], [r["ts_num"] for r in tr][::4], color=color, s=22, marker="s", facecolors="none", zorder=4)
    ax1.set_xlabel(r"Dimensionless time $t / \tau_{\mathrm{eq}}$")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("Two-temperature equilibration vs. analytic ODE\n(symbols: coupled PD-CFD; lines: exact)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    for (corr, integ), marker, color in [
        (("wakao_kaguei", "rk3"), "o", "#1f77b4"),
        (("wakao_kaguei", "euler"), "s", "#2ca02c"),
        (("gunn", "rk3"), "^", "#ff7f0e"),
        (("gunn", "euler"), "d", "#d62728"),
    ]:
        sub = sorted(
            [r for r in equil_rows if r["corr"] == corr and r["integrator"] == integ],
            key=lambda r: r["n_per_tau"],
        )
        npts = np.array([r["n_per_tau"] for r in sub], dtype=float)
        err = np.array([max(r["max_tg_err"], r["max_ts_err"]) for r in sub])
        sg, ss, _, _ = orders_summary[(corr, integ)]
        ax2.loglog(1.0 / npts, err, marker=marker, color=color, lw=1.4, label=f"{corr} ({integ}, p={min(sg, ss):.2f})")
    ref_x = np.array([1.0 / 320.0, 1.0 / 20.0])
    ax2.loglog(ref_x, 0.25 * ref_x, "k--", lw=1.0, label="O(dt) reference")
    ax2.set_xlabel(r"$\Delta t / \tau_{\mathrm{eq}}$")
    ax2.set_ylabel(r"Max relative error $|T - T_{\mathrm{exact}}| / T_{\mathrm{eq}}$")
    ax2.set_title("Temporal convergence to analytic ODE")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "thermal_equilibration.png", dpi=160)
    plt.close(fig)

    # Plot 2: Total energy conservation with active conduction + compressible flow
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    steps = [r["step"] for r in conserve_trace]
    eg = np.array([r["eg"] for r in conserve_trace])
    es = np.array([r["es"] for r in conserve_trace])
    etot = np.array([r["etot"] for r in conserve_trace])
    ax1.plot(steps, (eg - eg[0]) / 1e3, color="#1f77b4", lw=1.6, label=r"$\Delta E_{\mathrm{gas}}$ [kJ]")
    ax1.plot(steps, (es - es[0]) / 1e3, color="#d62728", lw=1.6, label=r"$\Delta E_{\mathrm{solid}}$ [kJ]")
    ax1.plot(steps, (etot - etot[0]) / 1e3, color="k", ls="--", lw=1.4, label=r"$\Delta E_{\mathrm{total}}$ [kJ]")
    ax1.set_xlabel("Coupled step")
    ax1.set_ylabel("Energy change from t = 0 [kJ]")
    ax1.set_title("Gas <-> solid energy transfer\n(active peri_thermal conduction + MUSCL RK3)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    labels = [f"{r['order']}\n{r['integrator']}\n{r['kernel']}" for r in conserve_rows]
    errs = [max(r["max_e_err"], 1e-17) for r in conserve_rows]
    x = np.arange(len(labels))
    ax2.bar(x, errs, color="#2ca02c", alpha=0.85)
    ax2.set_yscale("log")
    ax2.axhline(ENERGY_ROUNDOFF_GATE, color="k", ls="--", lw=1.2, label=f"PASS gate ({ENERGY_ROUNDOFF_GATE:.0e})")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7)
    ax2.set_ylabel(r"Max $|E_{\mathrm{tot}}(t) - E_{\mathrm{tot}}(0)| / E_{\mathrm{tot}}(0)$")
    ax2.set_title("Total energy conservation across schemes (400 steps)")
    ax2.set_ylim(1e-17, 1e-11)
    ax2.grid(True, axis="y", which="both", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "energy_conservation.png", dpi=160)
    plt.close(fig)

    max_equil_e = max(r["max_e_err"] for r in equil_rows)
    max_cons_e = max(r["max_e_err"] for r in conserve_rows)
    min_order = min(min(v[0], v[1]) for v in orders_summary.values())
    max_finest_err = max(max(v[2], v[3]) for v in orders_summary.values())
    print(f"Host: {host} ({arch})")
    print(f"Min temporal convergence order: {min_order:.4f} (gate >= {ORDER_GATE})")
    print(f"Max finest-dt relative error:   {max_finest_err:.4e} (gate <= {FINEST_REL_ERR_GATE:.1e})")
    print(f"Max equilibration energy err:   {max_equil_e:.4e} (gate <= {ENERGY_ROUNDOFF_GATE:.1e})")
    print(f"Max active-cond energy err:     {max_cons_e:.4e} (gate <= {ENERGY_ROUNDOFF_GATE:.1e})")

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
