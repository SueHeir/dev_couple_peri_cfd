#!/usr/bin/env python3
"""Rung F3 MPI Decomposition Invariance Gate (1/2/4 ranks vs. serial).

Exercises two-way coupled LTNE heat exchange (`PeriThermalPlugin` + `peri_cfd`
heat with odd-reflected `FixedLayerMode::Mirror` and both `Trilinear` and
`QuadraticBSpline` kernels) on `1x1x1`, `2x1x1`, and `2x2x1` decompositions
against:
  1. Analytical steady 1-D LTNE throughflow slab (`steady_ltne_slab_analytic`)
  2. Analytical transient Schumann (1929) step-response (`schumann_analytic`)
"""

import argparse
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _common import host_label  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PLOTS = HERE / "plots"
CSV_PATH = HERE / "results.csv"

VALID_KINDS = {
    "SLAB",
    "SLAB_PROFILE",
    "SCHUMANN",
    "SCHUMANN_SNAP",
    "SCHUMANN_PROFILE",
    "SCHUMANN_BT",
}

EXPECTED_DECOMP = {
    "serial": (1, 1, 1),
    "mpi1": (1, 1, 1),
    "mpi2": (2, 1, 1),
    "mpi4": (2, 2, 1),
}

# Unrelaxed pass bands
SLAB_ANALYTIC_L2_GATE = 0.02     # 2.0% L2 error vs steady_ltne_slab_analytic
SLAB_FLUX_BAL_GATE = 0.02        # 2.0% steady global energy balance
SCHUMANN_SNAP_L2_GATE = 0.02     # 2.0% L2 error vs schumann_analytic snapshots
SCHUMANN_BT_L2_GATE = 0.02       # 2.0% L2 error vs schumann_analytic breakthrough
HEAT_PAIR_GATE = 1e-13           # round-off interphase heat conservation
Y_UNIFORMITY_GATE = 1e-11        # exact y-uniformity across 2x2x1 y rank cut
RANK_INVARIANCE_GATE = 1e-11     # strict 1/2/4-rank invariance vs serial


def run_cmd(cmd):
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def tag_rows(raw, mode_tag):
    out = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        kind = line.split(",", 1)[0]
        if kind not in VALID_KINDS:
            continue
        out.append(f"{mode_tag},{line}")
    return "\n".join(out) + "\n"


def run_sweep():
    # 1. Serial baseline (no mpi-routing feature)
    run_cmd(["cargo", "build", "--release", "--example", "bench_f3_mpi_ltne"])
    serial_bin = ROOT / "target/release/examples/bench_f3_mpi_ltne"
    buf = tag_rows(run_cmd([str(serial_bin)]), "serial")

    # 2. MPI-routed binary at 1, 2, and 4 ranks (1x1x1, 2x1x1, 2x2x1)
    run_cmd([
        "cargo", "build", "--release",
        "--features", "mpi-routing",
        "--example", "bench_f3_mpi_ltne",
    ])
    mpi_bin = ROOT / "target/release/examples/bench_f3_mpi_ltne"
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
    ap.add_argument("--no-plot", action="store_true", help="Skip plot generation")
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

    slab = {}          # (mode, kernel) -> dict
    slab_prof = {}     # (mode, kernel) -> list of (i, x, tg_num, tg_ex, ts_num, ts_ex)
    schumann = {}      # (mode, kernel) -> dict
    sch_prof = {}      # (mode, kernel, z_ref) -> list of (i, x, tg_num, tg_ex, ts_num, ts_ex)
    sch_bt = {}        # (mode, kernel) -> list of (step, z_out, tg_num, tg_ex, ts_num, ts_ex)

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
                "tg_l2": float(p[7]),
                "ts_l2": float(p[8]),
                "tg_linf": float(p[9]),
                "ts_linf": float(p[10]),
                "q_cond": float(p[11]),
                "q_adv": float(p[12]),
                "flux_err": float(p[13]),
                "q_int": float(p[14]),
                "pair_err": float(p[15]),
                "y_spread": float(p[16]),
                "mdot_spread": float(p[17]),
                "final_res": float(p[18]),
                "wall_s": float(p[19]),
            }
        elif kind == "SLAB_PROFILE":
            kname = p[3]
            slab_prof.setdefault((mode, kname), []).append((
                int(p[4]), float(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9])
            ))
        elif kind == "SCHUMANN":
            kname = p[6]
            schumann[(mode, kname)] = {
                "np": int(p[2]),
                "decomp": (int(p[3]), int(p[4]), int(p[5])),
                "snap_tg_l2": float(p[7]),
                "snap_ts_l2": float(p[8]),
                "bt_tg_l2": float(p[9]),
                "bt_ts_l2": float(p[10]),
                "pair_err": float(p[11]),
                "y_spread": float(p[12]),
                "steps": int(p[13]),
                "wall_s": float(p[14]),
            }
        elif kind == "SCHUMANN_PROFILE":
            kname = p[3]
            z_ref = float(p[4])
            sch_prof.setdefault((mode, kname, z_ref), []).append((
                int(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9]), float(p[10])
            ))
        elif kind == "SCHUMANN_BT":
            kname = p[3]
            sch_bt.setdefault((mode, kname), []).append((
                int(p[4]), float(p[5]), float(p[6]), float(p[7]), float(p[8]), float(p[9])
            ))

    modes_mpi = ["mpi1", "mpi2", "mpi4"]
    kernels = ["trilinear", "b2"]
    failures = []

    slab_inv = {}  # (mode, kernel) -> dict
    sch_inv = {}   # (mode, kernel) -> dict

    print(f"Host: {host} ({arch})")
    print("=== Gate 1: Steady 2-D LTNE Throughflow Slab (PeriThermalPlugin + Mirror) ===")
    dt_slab = 100.0
    for kname in kernels:
        ref = slab[("serial", kname)]
        ref_p = sorted(slab_prof[("serial", kname)])
        ref_tg = [r[2] for r in ref_p]
        ref_ts = [r[4] for r in ref_p]
        print(
            f"  serial   {kname:9s}  decomp={ref['decomp']}  "
            f"Tg_L2={100*ref['tg_l2']:.3f}%  Ts_L2={100*ref['ts_l2']:.3f}%  "
            f"flux_err={100*ref['flux_err']:.3f}%  pair={ref['pair_err']:.2e}  "
            f"y_spr={ref['y_spread']:.2e}  res={ref['final_res']:.2e}  t={ref['wall_s']:.1f}s"
        )
        if ref["tg_l2"] > SLAB_ANALYTIC_L2_GATE:
            failures.append(f"SLAB serial {kname}: tg_l2={ref['tg_l2']:.4e}")
        if ref["ts_l2"] > SLAB_ANALYTIC_L2_GATE:
            failures.append(f"SLAB serial {kname}: ts_l2={ref['ts_l2']:.4e}")
        if ref["flux_err"] > SLAB_FLUX_BAL_GATE:
            failures.append(f"SLAB serial {kname}: flux_err={ref['flux_err']:.4e}")
        if ref["pair_err"] > HEAT_PAIR_GATE:
            failures.append(f"SLAB serial {kname}: pair_err={ref['pair_err']:.3e}")
        if ref["y_spread"] > Y_UNIFORMITY_GATE:
            failures.append(f"SLAB serial {kname}: y_spread={ref['y_spread']:.3e}")

        for mode in modes_mpi:
            cur = slab[(mode, kname)]
            if cur["decomp"] != EXPECTED_DECOMP[mode]:
                failures.append(
                    f"SLAB {mode} {kname}: decomp={cur['decomp']} != {EXPECTED_DECOMP[mode]}"
                )
            cur_p = sorted(slab_prof[(mode, kname)])
            cur_tg = [r[2] for r in cur_p]
            cur_ts = [r[4] for r in cur_p]
            tg_inv = max(abs(a - b) for a, b in zip(cur_tg, ref_tg)) / dt_slab
            ts_inv = max(abs(a - b) for a, b in zip(cur_ts, ref_ts)) / dt_slab
            qc_inv = rel_diff(cur["q_cond"], ref["q_cond"])
            qa_inv = rel_diff(cur["q_adv"], ref["q_adv"])
            qi_inv = rel_diff(cur["q_int"], ref["q_int"])
            slab_inv[(mode, kname)] = {
                "tg": tg_inv,
                "ts": ts_inv,
                "q_cond": qc_inv,
                "q_adv": qa_inv,
                "q_int": qi_inv,
                "pair": cur["pair_err"],
                "y_spread": cur["y_spread"],
            }
            print(
                f"  {mode:8s} {kname:9s}  decomp={cur['decomp']}  "
                f"Tg_inv={tg_inv:.2e}  Ts_inv={ts_inv:.2e}  "
                f"q_cond_inv={qc_inv:.2e}  Q_int_inv={qi_inv:.2e}  "
                f"pair={cur['pair_err']:.2e}  y_spr={cur['y_spread']:.2e}  t={cur['wall_s']:.1f}s"
            )
            if cur["tg_l2"] > SLAB_ANALYTIC_L2_GATE:
                failures.append(f"SLAB {mode} {kname}: tg_l2={cur['tg_l2']:.4e}")
            if cur["ts_l2"] > SLAB_ANALYTIC_L2_GATE:
                failures.append(f"SLAB {mode} {kname}: ts_l2={cur['ts_l2']:.4e}")
            if cur["flux_err"] > SLAB_FLUX_BAL_GATE:
                failures.append(f"SLAB {mode} {kname}: flux_err={cur['flux_err']:.4e}")
            if cur["pair_err"] > HEAT_PAIR_GATE:
                failures.append(f"SLAB {mode} {kname}: pair_err={cur['pair_err']:.3e}")
            if cur["y_spread"] > Y_UNIFORMITY_GATE:
                failures.append(f"SLAB {mode} {kname}: y_spread={cur['y_spread']:.3e}")
            for lbl, val in [
                ("tg", tg_inv), ("ts", ts_inv), ("q_cond", qc_inv),
                ("q_adv", qa_inv), ("q_int", qi_inv),
            ]:
                if val > RANK_INVARIANCE_GATE:
                    failures.append(
                        f"SLAB {mode} {kname}: {lbl}_inv={val:.3e} > {RANK_INVARIANCE_GATE}"
                    )

    print("=== Gate 2: Transient 2-D Schumann (1929) Step-Response (NTU = 2, WakaoKaguei) ===")
    for kname in kernels:
        ref = schumann[("serial", kname)]
        print(
            f"  serial   {kname:9s}  decomp={ref['decomp']}  "
            f"snap_Tg={100*ref['snap_tg_l2']:.3f}%  snap_Ts={100*ref['snap_ts_l2']:.3f}%  "
            f"bt_Tg={100*ref['bt_tg_l2']:.3f}%  bt_Ts={100*ref['bt_ts_l2']:.3f}%  "
            f"pair={ref['pair_err']:.2e}  y_spr={ref['y_spread']:.2e}  t={ref['wall_s']:.1f}s"
        )
        if ref["snap_tg_l2"] > SCHUMANN_SNAP_L2_GATE:
            failures.append(f"SCHUMANN serial {kname}: snap_tg_l2={ref['snap_tg_l2']:.4e}")
        if ref["snap_ts_l2"] > SCHUMANN_SNAP_L2_GATE:
            failures.append(f"SCHUMANN serial {kname}: snap_ts_l2={ref['snap_ts_l2']:.4e}")
        if ref["bt_tg_l2"] > SCHUMANN_BT_L2_GATE:
            failures.append(f"SCHUMANN serial {kname}: bt_tg_l2={ref['bt_tg_l2']:.4e}")
        if ref["bt_ts_l2"] > SCHUMANN_BT_L2_GATE:
            failures.append(f"SCHUMANN serial {kname}: bt_ts_l2={ref['bt_ts_l2']:.4e}")
        if ref["pair_err"] > HEAT_PAIR_GATE:
            failures.append(f"SCHUMANN serial {kname}: pair_err={ref['pair_err']:.3e}")
        if ref["y_spread"] > Y_UNIFORMITY_GATE:
            failures.append(f"SCHUMANN serial {kname}: y_spread={ref['y_spread']:.3e}")

        ref_bt = sorted(sch_bt[("serial", kname)])
        ref_bt_tg = [r[2] for r in ref_bt]
        ref_bt_ts = [r[4] for r in ref_bt]

        for mode in modes_mpi:
            cur = schumann[(mode, kname)]
            if cur["decomp"] != EXPECTED_DECOMP[mode]:
                failures.append(
                    f"SCHUMANN {mode} {kname}: decomp={cur['decomp']} != {EXPECTED_DECOMP[mode]}"
                )
            snap_tg_inv = 0.0
            snap_ts_inv = 0.0
            for z_ref in (1.0, 2.0):
                rp = sorted(sch_prof[("serial", kname, z_ref)])
                cp = sorted(sch_prof[(mode, kname, z_ref)])
                snap_tg_inv = max(
                    snap_tg_inv,
                    max(abs(a[2] - b[2]) for a, b in zip(cp, rp)),
                )
                snap_ts_inv = max(
                    snap_ts_inv,
                    max(abs(a[4] - b[4]) for a, b in zip(cp, rp)),
                )
            cur_bt = sorted(sch_bt[(mode, kname)])
            bt_tg_inv = max(abs(a[2] - b) for a, b in zip(cur_bt, ref_bt_tg))
            bt_ts_inv = max(abs(a[4] - b) for a, b in zip(cur_bt, ref_bt_ts))
            sch_inv[(mode, kname)] = {
                "snap_tg": snap_tg_inv,
                "snap_ts": snap_ts_inv,
                "bt_tg": bt_tg_inv,
                "bt_ts": bt_ts_inv,
                "pair": cur["pair_err"],
                "y_spread": cur["y_spread"],
            }
            print(
                f"  {mode:8s} {kname:9s}  decomp={cur['decomp']}  "
                f"snap_Tg_inv={snap_tg_inv:.2e}  snap_Ts_inv={snap_ts_inv:.2e}  "
                f"bt_Tg_inv={bt_tg_inv:.2e}  bt_Ts_inv={bt_ts_inv:.2e}  "
                f"pair={cur['pair_err']:.2e}  y_spr={cur['y_spread']:.2e}  t={cur['wall_s']:.1f}s"
            )
            if cur["snap_tg_l2"] > SCHUMANN_SNAP_L2_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: snap_tg_l2={cur['snap_tg_l2']:.4e}")
            if cur["snap_ts_l2"] > SCHUMANN_SNAP_L2_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: snap_ts_l2={cur['snap_ts_l2']:.4e}")
            if cur["bt_tg_l2"] > SCHUMANN_BT_L2_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: bt_tg_l2={cur['bt_tg_l2']:.4e}")
            if cur["bt_ts_l2"] > SCHUMANN_BT_L2_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: bt_ts_l2={cur['bt_ts_l2']:.4e}")
            if cur["pair_err"] > HEAT_PAIR_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: pair_err={cur['pair_err']:.3e}")
            if cur["y_spread"] > Y_UNIFORMITY_GATE:
                failures.append(f"SCHUMANN {mode} {kname}: y_spread={cur['y_spread']:.3e}")
            for lbl, val in [
                ("snap_tg", snap_tg_inv), ("snap_ts", snap_ts_inv),
                ("bt_tg", bt_tg_inv), ("bt_ts", bt_ts_inv),
            ]:
                if val > RANK_INVARIANCE_GATE:
                    failures.append(
                        f"SCHUMANN {mode} {kname}: {lbl}_inv={val:.3e} > {RANK_INVARIANCE_GATE}"
                    )

    # ── Plots ────────────────────────────────────────────────────────────────
    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        PLOTS.mkdir(parents=True, exist_ok=True)
        floor_vis = 1e-16

        # Plot 1: Steady LTNE slab profiles + rank-invariance & conservation bars
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

        ser_b2 = sorted(slab_prof[("serial", "b2")])
        xs = np.array([r[1] for r in ser_b2])
        tg_ex = np.array([r[3] for r in ser_b2])
        ts_ex = np.array([r[5] for r in ser_b2])
        ax1.axvline(0.050, color="#666666", ls=":", lw=1.1, label="CFD $x$-cut (0.050 m)")
        ax1.axvline(0.06458, color="#8c564b", ls="--", lw=1.0, label="SOIL $x$-cut (0.065 m)")
        ax1.plot(xs, ts_ex, "k-", lw=2.0, label="$T_s$ analytic")
        ax1.plot(xs, tg_ex, color="#555555", ls="-", lw=1.8, label="$T_g$ analytic")
        for mode, lbl, mk, col in [
            ("mpi1", "1 rank (1×1×1)", "o", "#1f77b4"),
            ("mpi2", "2 ranks (2×1×1)", "s", "#ff7f0e"),
            ("mpi4", "4 ranks (2×2×1)", "^", "#2ca02c"),
        ]:
            rows = sorted(slab_prof[(mode, "b2")])
            ax1.plot(xs[::2], [r[4] for r in rows][::2], mk, ms=4.5, mfc="none", color=col, label=f"$T_s, T_g$ {lbl}")
            ax1.plot(xs[::2], [r[2] for r in rows][::2], mk, ms=4.5, mfc="none", color=col)
        ax1.set_xlabel("Axial coordinate $x$ [m]")
        ax1.set_ylabel("Temperature $T$ [K]")
        ax1.set_title("Steady LTNE Slab (B2, Mirror Collar at $x = 0.10$ m)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.5, loc="upper left", ncol=2)

        groups = []
        tg_vals, ts_vals, qc_vals, pair_vals = [], [], [], []
        for kname, klbl in [("trilinear", "B1"), ("b2", "B2")]:
            for mode, n_lbl in [("mpi1", "1r"), ("mpi2", "2r"), ("mpi4", "4r")]:
                m = slab_inv[(mode, kname)]
                groups.append(f"{klbl}\n{n_lbl}")
                tg_vals.append(max(m["tg"], floor_vis))
                ts_vals.append(max(m["ts"], floor_vis))
                qc_vals.append(max(m["q_cond"], floor_vis))
                pair_vals.append(max(m["pair"], floor_vis))
        x_pos = np.arange(len(groups))
        w = 0.19
        ax2.bar(x_pos - 1.5 * w, tg_vals, w, label="$T_g$ rank diff", color="#1f77b4")
        ax2.bar(x_pos - 0.5 * w, ts_vals, w, label="$T_s$ rank diff", color="#ff7f0e")
        ax2.bar(x_pos + 0.5 * w, qc_vals, w, label="$q_{\\mathrm{cond}}$ rank diff", color="#2ca02c")
        ax2.bar(x_pos + 1.5 * w, pair_vals, w, label="Heat pair sym.", color="#9467bd")
        ax2.axhline(RANK_INVARIANCE_GATE, color="#d62728", ls="--", lw=1.2, label="Rank gate ($10^{-11}$)")
        ax2.axhline(HEAT_PAIR_GATE, color="#8c564b", ls=":", lw=1.2, label="Pair gate ($10^{-13}$)")
        ax2.set_yscale("log")
        ax2.set_ylim(3e-17, 1e-9)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(groups, fontsize=8.5)
        ax2.set_ylabel("Relative error (floor $10^{-16}$)")
        ax2.set_title("Steady Slab 1/2/4-Rank Invariance & Conservation")
        ax2.grid(True, which="both", axis="y", alpha=0.3)
        ax2.legend(fontsize=7.2, loc="upper right", ncol=2)

        fig.suptitle(f"bench_f3_mpi_ltne — Gate 1: Steady LTNE Slab ({host}, {arch})", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(PLOTS / "mpi_ltne_slab_invariance.png", dpi=160)
        plt.close(fig)

        # Plot 2: Transient Schumann snapshots/breakthrough + invariance bars
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

        bt_ser = sorted(sch_bt[("serial", "b2")])
        z_bt = np.array([r[1] for r in bt_ser])
        ax1.plot(z_bt, [r[3] for r in bt_ser], "k-", lw=2.0, label="$\\Theta_g$ analytic (outlet)")
        ax1.plot(z_bt, [r[5] for r in bt_ser], color="#555555", ls="--", lw=1.8, label="$\\Theta_s$ analytic (outlet)")
        for mode, lbl, mk, col in [
            ("mpi1", "1 rank (1×1×1)", "o", "#1f77b4"),
            ("mpi2", "2 ranks (2×1×1)", "s", "#ff7f0e"),
            ("mpi4", "4 ranks (2×2×1)", "^", "#2ca02c"),
        ]:
            rows = sorted(sch_bt[(mode, "b2")])
            ax1.plot(z_bt[::3], [r[2] for r in rows][::3], mk, ms=4.2, mfc="none", color=col, label=f"$\\Theta_g, \\Theta_s$ {lbl}")
            ax1.plot(z_bt[::3], [r[4] for r in rows][::3], mk, ms=4.2, mfc="none", color=col)
        ax1.set_xlim(-0.2, 2.05)
        ax1.set_ylim(-0.05, 1.05)
        ax1.set_xlabel("Retarded dimensionless time $z_{\\mathrm{out}}$")
        ax1.set_ylabel("Dimensionless temperature $\\Theta$")
        ax1.set_title("Transient Schumann (1929) Breakthrough (B2, $\\mathrm{NTU}=2$)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.5, loc="lower right")

        s_tg, s_ts, b_tg, p_err = [], [], [], []
        for kname in kernels:
            for mode in modes_mpi:
                m = sch_inv[(mode, kname)]
                s_tg.append(max(m["snap_tg"], floor_vis))
                s_ts.append(max(m["snap_ts"], floor_vis))
                b_tg.append(max(max(m["bt_tg"], m["bt_ts"]), floor_vis))
                p_err.append(max(m["pair"], floor_vis))
        ax2.bar(x_pos - 1.5 * w, s_tg, w, label="Snap $\\Theta_g$ diff", color="#1f77b4")
        ax2.bar(x_pos - 0.5 * w, s_ts, w, label="Snap $\\Theta_s$ diff", color="#ff7f0e")
        ax2.bar(x_pos + 0.5 * w, b_tg, w, label="Breakthrough diff", color="#2ca02c")
        ax2.bar(x_pos + 1.5 * w, p_err, w, label="Heat pair sym.", color="#9467bd")
        ax2.axhline(RANK_INVARIANCE_GATE, color="#d62728", ls="--", lw=1.2, label="Rank gate ($10^{-11}$)")
        ax2.axhline(HEAT_PAIR_GATE, color="#8c564b", ls=":", lw=1.2, label="Pair gate ($10^{-13}$)")
        ax2.set_yscale("log")
        ax2.set_ylim(3e-17, 1e-9)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(groups, fontsize=8.5)
        ax2.set_ylabel("Max difference / residual (floor $10^{-16}$)")
        ax2.set_title("Schumann 1/2/4-Rank Invariance & Conservation")
        ax2.grid(True, which="both", axis="y", alpha=0.3)
        ax2.legend(fontsize=7.2, loc="upper right", ncol=2)

        fig.suptitle(f"bench_f3_mpi_ltne — Gate 2: Transient Schumann (1929) ({host}, {arch})", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(PLOTS / "mpi_schumann_invariance.png", dpi=160)
        plt.close(fig)

    if failures:
        print("\nFAIL:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\nALL RUNG F3 MPI LTNE GATES PASSED.")


if __name__ == "__main__":
    main()
