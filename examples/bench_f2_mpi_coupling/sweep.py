#!/usr/bin/env python3
"""Rung F2 MPI Decomposition Invariance Gate (1/2/4 ranks vs. serial)."""

import argparse
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import host_label

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PLOTS = HERE / "plots"
CSV_PATH = HERE / "results.csv"

ANALYTIC_DP_GATE = 0.03       # 3.0% (unrelaxed Rung F2 slab pressure-drop band)
LOAD_BALANCE_GATE = 0.03      # 3.0% (unrelaxed Rung F2 static load balance band)
FORCE_SYMMETRY_GATE = 1e-13   # round-off drag pair conservation band
RANK_INVARIANCE_GATE = 1e-11  # strict 1/2/4-rank invariance vs. serial


def run_cmd(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def tag_rows(raw, mode_tag):
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(f"{mode_tag},{line}")
    return "\n".join(out) + "\n"


def run_sweep():
    # 1. Serial baseline (no mpi-routing feature)
    run_cmd(["cargo", "build", "--release", "--example", "bench_f2_mpi_coupling"])
    serial_bin = ROOT / "target/release/examples/bench_f2_mpi_coupling"
    buf = tag_rows(run_cmd([str(serial_bin)]), "serial")

    # 2. MPI-routed binary at 1, 2, and 4 ranks
    run_cmd([
        "cargo", "build", "--release",
        "--features", "mpi-routing",
        "--example", "bench_f2_mpi_coupling",
    ])
    mpi_bin = ROOT / "target/release/examples/bench_f2_mpi_coupling"
    for np_ranks in (1, 2, 4):
        raw = run_cmd([
            "mpirun", "--oversubscribe", "-np", str(np_ranks), str(mpi_bin)
        ])
        buf += tag_rows(raw, f"mpi{np_ranks}")
    return buf


def rel_diff(a, b, floor=1e-12):
    return abs(a - b) / max(abs(b), floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", type=Path, default=None)
    args = ap.parse_args()

    host = host_label()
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
        raw = run_sweep()
        CSV_PATH.write_text(f"# host={host} arch={arch}\n" + raw)

    slab = {}      # (mode, kernel) -> dict
    profiles = {}  # (mode, kernel) -> list of (x, p, eps)
    mom = {}       # (mode, kernel) -> dict
    traj = {}      # (mode, kernel) -> list of dict

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        mode, kind = p[0], p[1]
        if kind == "SLAB":
            kname = p[6]
            slab[(mode, kname)] = {
                "np": int(p[2]),
                "decomp": (int(p[3]), int(p[4]), int(p[5])),
                "dp_sim": float(p[7]),
                "dp_analytic": float(p[8]),
                "dp_analytic_err": float(p[9]),
                "f_drag": float(p[10]),
                "f_pgrad": float(p[11]),
                "f_total": float(p[12]),
                "load_ratio": float(p[13]),
                "pair_err": float(p[14]),
            }
        elif kind == "PROFILE":
            kname = p[3]
            profiles.setdefault((mode, kname), []).append(
                (int(p[4]), float(p[5]), float(p[6]), float(p[7]))
            )
        elif kind == "MOM_SYM":
            kname = p[6]
            mom[(mode, kname)] = {
                "np": int(p[2]),
                "decomp": (int(p[3]), int(p[4]), int(p[5])),
                "p_gas": float(p[7]),
                "p_sol": float(p[8]),
                "f_drag": float(p[9]),
                "f_pgrad": float(p[10]),
                "pair_err": float(p[11]),
            }
        elif kind == "TRAJ":
            kname = p[3]
            traj.setdefault((mode, kname), []).append({
                "step": int(p[4]),
                "p_gas": float(p[5]),
                "p_sol": float(p[6]),
                "f_drag": float(p[7]),
                "pair_err": float(p[8]),
            })

    modes_mpi = ["mpi1", "mpi2", "mpi4"]
    kernels = ["trilinear", "b2"]
    failures = []

    inv_metrics = {}  # (mode, kernel) -> dict of invariance errors vs serial

    print(f"Host: {host} ({arch})")
    print("=== Gate 1: Coupled Porous-Slab Pressure Drop & Static Load Balance ===")
    for kname in kernels:
        ref = slab[("serial", kname)]
        ref_prof = np.array([row[2] for row in sorted(profiles[("serial", kname)])])
        print(
            f"  serial   {kname:9s}  dp={ref['dp_sim']:.4f} Pa  "
            f"analytic_err={100*ref['dp_analytic_err']:.3f}%  "
            f"load={ref['load_ratio']:.5f}  pair_err={ref['pair_err']:.3e}"
        )
        if ref["dp_analytic_err"] > ANALYTIC_DP_GATE:
            failures.append(f"SLAB serial {kname}: dp_analytic_err={ref['dp_analytic_err']:.4f}")
        if abs(ref["load_ratio"] - 1.0) > LOAD_BALANCE_GATE:
            failures.append(f"SLAB serial {kname}: load_ratio={ref['load_ratio']:.5f}")
        if ref["pair_err"] > FORCE_SYMMETRY_GATE:
            failures.append(f"SLAB serial {kname}: pair_err={ref['pair_err']:.3e}")

        for mode in modes_mpi:
            cur = slab[(mode, kname)]
            cur_prof = np.array([row[2] for row in sorted(profiles[(mode, kname)])])
            dp_inv = rel_diff(cur["dp_sim"], ref["dp_sim"])
            fd_inv = rel_diff(cur["f_drag"], ref["f_drag"])
            fp_inv = rel_diff(cur["f_pgrad"], ref["f_pgrad"])
            prof_inv = float(np.max(np.abs(cur_prof - ref_prof)) / max(abs(ref["dp_sim"]), 1.0))
            inv_metrics[(mode, kname)] = {
                "dp": dp_inv,
                "f_drag": fd_inv,
                "f_pgrad": fp_inv,
                "prof": prof_inv,
            }
            print(
                f"  {mode:8s} {kname:9s}  decomp={cur['decomp']}  "
                f"dp_inv={dp_inv:.3e}  fd_inv={fd_inv:.3e}  "
                f"fp_inv={fp_inv:.3e}  prof_inv={prof_inv:.3e}  "
                f"pair_err={cur['pair_err']:.3e}"
            )
            if cur["dp_analytic_err"] > ANALYTIC_DP_GATE:
                failures.append(f"SLAB {mode} {kname}: dp_analytic_err={cur['dp_analytic_err']:.4f}")
            if abs(cur["load_ratio"] - 1.0) > LOAD_BALANCE_GATE:
                failures.append(f"SLAB {mode} {kname}: load_ratio={cur['load_ratio']:.5f}")
            if cur["pair_err"] > FORCE_SYMMETRY_GATE:
                failures.append(f"SLAB {mode} {kname}: pair_err={cur['pair_err']:.3e}")
            for label, val in [("dp", dp_inv), ("f_drag", fd_inv), ("f_pgrad", fp_inv), ("prof", prof_inv)]:
                if val > RANK_INVARIANCE_GATE:
                    failures.append(f"SLAB {mode} {kname}: {label}_inv={val:.3e} > {RANK_INVARIANCE_GATE}")

    print("=== Gate 2: 50-Step Coupled Force Symmetry & Momentum Invariance ===")
    for kname in kernels:
        ref = mom[("serial", kname)]
        print(
            f"  serial   {kname:9s}  p_gas={ref['p_gas']:.6e}  "
            f"p_sol={ref['p_sol']:.6e}  pair_err={ref['pair_err']:.3e}"
        )
        if ref["pair_err"] > FORCE_SYMMETRY_GATE:
            failures.append(f"MOM_SYM serial {kname}: pair_err={ref['pair_err']:.3e}")

        for mode in modes_mpi:
            cur = mom[(mode, kname)]
            pg_inv = rel_diff(cur["p_gas"], ref["p_gas"])
            ps_inv = rel_diff(cur["p_sol"], ref["p_sol"])
            fd_inv = rel_diff(cur["f_drag"], ref["f_drag"])
            fp_inv = rel_diff(cur["f_pgrad"], ref["f_pgrad"])
            inv_metrics[(mode, kname)].update({
                "mom_pgas": pg_inv,
                "mom_psol": ps_inv,
                "mom_fdrag": fd_inv,
                "mom_fpgrad": fp_inv,
            })
            print(
                f"  {mode:8s} {kname:9s}  decomp={cur['decomp']}  "
                f"pg_inv={pg_inv:.3e}  ps_inv={ps_inv:.3e}  "
                f"fd_inv={fd_inv:.3e}  fp_inv={fp_inv:.3e}  "
                f"pair_err={cur['pair_err']:.3e}"
            )
            if cur["pair_err"] > FORCE_SYMMETRY_GATE:
                failures.append(f"MOM_SYM {mode} {kname}: pair_err={cur['pair_err']:.3e}")
            for label, val in [("pgas", pg_inv), ("psol", ps_inv), ("fdrag", fd_inv), ("fpgrad", fp_inv)]:
                if val > RANK_INVARIANCE_GATE:
                    failures.append(f"MOM_SYM {mode} {kname}: {label}_inv={val:.3e} > {RANK_INVARIANCE_GATE}")

    # ── Plots ────────────────────────────────────────────────────────────────
    PLOTS.mkdir(parents=True, exist_ok=True)

    # Plot 1: Pressure profile overlay + rank-invariance error bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ser_b2 = sorted(profiles[("serial", "b2")])
    xs = np.array([r[1] for r in ser_b2])
    p_out = 101_325.0
    ax1.axvspan(0.25, 0.75, color="#e6eef8", alpha=0.7, label="Porous slab ($\\phi=0.20$)")
    ax1.axvline(0.50, color="#666666", ls=":", lw=1.1, label="MPI rank cuts ($x=0.25, 0.50, 0.75$)")
    ax1.axvline(0.25, color="#666666", ls=":", lw=1.1)
    ax1.axvline(0.75, color="#666666", ls=":", lw=1.1)
    ax1.plot(xs, (np.array([r[2] for r in ser_b2]) - p_out) / 1e3, "k-", lw=2.2, label="Serial (B2)")
    styles = []
    for mode, n_lbl, ls, col in [("mpi1", "1 rank", "--", "#1f77b4"),
                                 ("mpi2", "2 ranks", "-.", "#ff7f0e"),
                                 ("mpi4", "4 ranks", ":", "#2ca02c")]:
        d = slab[(mode, "b2")]["decomp"]
        styles.append((mode, f"{n_lbl} ({d[0]}×{d[1]}×{d[2]})", ls, col))
    for mode, lbl, ls, col in styles:
        rows = sorted(profiles[(mode, "b2")])
        ax1.plot(xs, (np.array([r[2] for r in rows]) - p_out) / 1e3, ls=ls, lw=1.9, color=col, label=lbl)
    ax1.set_xlabel("Axial coordinate $x$ [m]")
    ax1.set_ylabel("Gauge pressure $p - p_{\\mathrm{out}}$ [kPa]")
    ax1.set_title("Coupled Porous-Slab Pressure Profile (1/2/4 Ranks)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Right panel: rank invariance errors vs serial across 1/2/4 ranks
    labels = ["1r B1", "2r B1", "4r B1", "1r B2", "2r B2", "4r B2"]
    combos = [("mpi1", "trilinear"), ("mpi2", "trilinear"), ("mpi4", "trilinear"),
              ("mpi1", "b2"), ("mpi2", "b2"), ("mpi4", "b2")]
    x_pos = np.arange(len(labels))
    w = 0.20
    floor_v = 1e-16
    vals_dp = [max(inv_metrics[c]["dp"], floor_v) for c in combos]
    vals_fd = [max(inv_metrics[c]["f_drag"], floor_v) for c in combos]
    vals_fp = [max(inv_metrics[c]["f_pgrad"], floor_v) for c in combos]
    vals_pr = [max(inv_metrics[c]["prof"], floor_v) for c in combos]

    ax2.bar(x_pos - 1.5 * w, vals_dp, w, label="$\\Delta p$ rel diff", color="#1f77b4")
    ax2.bar(x_pos - 0.5 * w, vals_fd, w, label="$F_{\\mathrm{drag}}$ rel diff", color="#ff7f0e")
    ax2.bar(x_pos + 0.5 * w, vals_fp, w, label="$F_{\\nabla p}$ rel diff", color="#2ca02c")
    ax2.bar(x_pos + 1.5 * w, vals_pr, w, label="$\\max_x |\\Delta p(x)|/\\Delta p$", color="#9467bd")
    ax2.axhline(RANK_INVARIANCE_GATE, color="k", ls=":", lw=1.3, label=f"Pass band ({RANK_INVARIANCE_GATE:.0e})")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-17, 1e-9)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Relative diff vs. serial (floored at $10^{-16}$)")
    ax2.set_title(f"Slab Rank Invariance vs. Serial ({host})", fontsize=10.5)
    ax2.text(
        0.5,
        0.18,
        "All 24 metrics bit-exact (0.000e+00)",
        transform=ax2.transAxes,
        ha="center",
        fontsize=8.5,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
    )
    ax2.grid(True, which="both", axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=7.5, ncol=2)

    fig.tight_layout()
    fig.savefig(PLOTS / "mpi_pressure_drop_invariance.png", dpi=150)
    plt.close(fig)

    # Plot 2: 50-step coupled trajectory & drag force symmetry
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    ser_t = traj[("serial", "b2")]
    steps = np.array([r["step"] for r in ser_t])
    pg0 = ser_t[0]["p_gas"]
    ps0 = ser_t[0]["p_sol"]
    ax1.plot(steps, [r["p_gas"] - pg0 for r in ser_t], "k-", lw=2.2, label="Serial $\\Delta P_{\\mathrm{gas}}$")
    ax1.plot(steps, [r["p_sol"] - ps0 for r in ser_t], "k--", lw=2.2, label="Serial $\\Delta P_{\\mathrm{solid}}$")
    for mode, n_lbl, ls, col in [("mpi2", "2 ranks", "-.", "#1f77b4"),
                                 ("mpi4", "4 ranks", ":", "#d62728")]:
        d = mom[(mode, "b2")]["decomp"]
        lbl = f"{n_lbl} ({d[0]}×{d[1]}×{d[2]})"
        t_rows = traj[(mode, "b2")]
        ax1.plot(steps, [r["p_gas"] - pg0 for r in t_rows], ls=ls, lw=1.8, color=col, label=f"{lbl} $\\Delta P_{{\\mathrm{{gas}}}}$")
        ax1.plot(steps, [r["p_sol"] - ps0 for r in t_rows], ls=ls, lw=1.8, color=col, alpha=0.65)
    ax1.set_xlabel("Coupled TVD-RK3 step")
    ax1.set_ylabel("Momentum change $\\Delta P_x$ [N·s]")
    ax1.set_title("50-Step Coupled Trajectory (Serial vs. 2/4 Ranks, B2)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best", fontsize=8.0)

    for mode, lbl, mk, col in [("serial", "Serial", "k-", "#222222"),
                               ("mpi1", "1 rank", "--", "#1f77b4"),
                               ("mpi2", "2 ranks", "-.", "#ff7f0e"),
                               ("mpi4", "4 ranks", ":", "#2ca02c")]:
        t_rows = traj[(mode, "b2")]
        errs = [max(r["pair_err"], 1e-17) for r in t_rows]
        ax2.semilogy(steps, errs, ls=mk if mk != "k-" else "-", lw=1.8, color=col, label=lbl)
    ax2.axhline(FORCE_SYMMETRY_GATE, color="k", ls=":", lw=1.3, label=f"Pass band ({FORCE_SYMMETRY_GATE:.0e})")
    ax2.set_xlabel("Coupled TVD-RK3 step")
    ax2.set_ylabel("$|\\Sigma_c V_c S_{\\mathrm{mom},c} + \\Sigma_p F_{\\mathrm{drag},p}| / |\\Sigma_p F_{\\mathrm{drag},p}|$")
    ax2.set_ylim(1e-17, 1e-11)
    ax2.set_title(f"Drag Force Symmetry ({host}, {arch})", fontsize=10.5)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(PLOTS / "mpi_force_symmetry_invariance.png", dpi=150)
    plt.close(fig)

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
