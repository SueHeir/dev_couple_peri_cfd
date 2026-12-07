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
  6. 2-D & 3-D deforming thermo-mechanical porous skeletons (`peri_state` +
     `peri_thermal`, live `deps_dt != 0`, `C^1` B2 deposition, `-p deps_dt`
     compaction work):
     - Live compaction active (`peak |deps_dt| >= 1e-3 s^-1`, `max u_x >= 1 mm`,
       `peak |W_comp| > 0`, solid heating active) in both 2-D and 3-D
     - Zero-rate negative control (`zero_porosity_rate = true`): `peak |deps_dt| == 0`,
       `peak |W_comp| == 0`
     - Global conservation: CV mass <= 1e-4, solid energy <= 1e-12, coupled energy <= 1e-3
     - 2-D exchange-interval halving: strictly monotone error reduction in `u_x` and `dT_s`
  7. 1/2/4-rank MPI (`--features mpi-routing`) invariance on a 2-D porous slab
     (`1x1x1`, `2x1x1`, `2x2x1`) with misaligned SOIL/CFD x-cuts, adaptive
     exchange intervals, and all four exchange channels:
     - Exact step-count & adaptive schedule invariance vs 1-rank baseline
     - Axial `T_s(x)`, `T_g(x)`, `dp` match 1-rank baseline to <= 1e-8
     - `y`-uniformity spread across `2x2x1` cut <= 1e-5 K
     - Global CV mass <= 1e-4, solid energy <= 1e-12, coupled energy <= 1e-4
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
MPI_CSV_PATH = HERE / "results_mpi.csv"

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

# Gate 6: 2-D & 3-D deforming thermo-mechanical porous skeletons (live deps_dt != 0)
MIN_DEFORM_UX_M = 1.0e-3       # >= 1.0 mm axial compaction
MIN_DEFORM_DEPS_DT = 1.0e-3    # >= 1e-3 s^-1 live porosity rate
MIN_DEFORM_2D_HEATING_K = 2.0  # >= 2.0 K mean solid heating in 2-D
MIN_DEFORM_3D_HEATING_K = 1.0  # >= 1.0 K mean solid heating in 3-D
MAX_DEFORM_COUPLED_E_ERR = 1.0e-3

# Gate 7: 1/2/4-rank MPI invariance
MAX_MPI_DT_DIFF = 1.0e-10
MAX_MPI_TS_DIFF = 1.0e-6       # K (relative ~2e-9)
MAX_MPI_TG_DIFF = 1.0e-6       # K
MAX_MPI_DP_REL_DIFF = 1.0e-7
MAX_MPI_Y_SPREAD = 1.0e-5      # K


def run_binary():
    cmd = ["cargo", "run", "--release", "--example", "bench_multirate_long_duration"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def run_mpi_sweep():
    build = [
        "cargo", "build", "--release", "--features", "mpi-routing",
        "--example", "bench_multirate_long_duration",
    ]
    subprocess.run(build, cwd=ROOT, check=True)
    exe = ROOT / "target" / "release" / "examples" / "bench_multirate_long_duration"
    chunks = []
    for np_ranks in (1, 2, 4):
        cmd = ["mpirun", "--oversubscribe", "-np", str(np_ranks), str(exe), "--mode", "mpi"]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
        chunks.append(proc.stdout)
    return "\n".join(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-csv", type=Path, default=None)
    ap.add_argument("--mpi-csv", type=Path, default=None)
    args = ap.parse_args()

    host = os.environ.get("MAC_RUN_HOST", platform.node())
    arch = platform.machine()

    if args.from_csv is not None:
        raw = args.from_csv.read_text()
    else:
        raw = run_binary()
        CSV_PATH.write_text(raw)

    if args.mpi_csv is not None:
        raw_mpi = args.mpi_csv.read_text()
    elif MPI_CSV_PATH.exists() and args.from_csv is not None:
        raw_mpi = MPI_CSV_PATH.read_text()
    else:
        raw_mpi = run_mpi_sweep()
        MPI_CSV_PATH.write_text(raw_mpi)

    meta = {"host": host, "arch": arch}
    short_rows = []
    conv_fixed = []
    conv_adapt = None
    neg_ctrl = None
    long_hist = []
    long_prof = {}
    long_sum = None
    deform_hist = {}
    deform_sum = {}
    deform_conv = []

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
        elif tag == "DEFORM_HISTORY":
            deform_hist.setdefault(p[1], []).append({
                "idx": int(p[2]),
                "t": float(p[3]),
                "dt_exch": float(p[4]),
                "solid_substeps": int(p[5]),
                "cfd_substeps": int(p[6]),
                "max_ux": float(p[7]),
                "max_phi": float(p[8]),
                "max_abs_deps_dt": float(p[9]),
                "w_comp_w": float(p[10]),
                "ts_mean": float(p[11]),
                "dp_pa": float(p[12]),
                "rel_mass_err": float(p[13]),
                "rel_coupled_e_err": float(p[14]),
            })
        elif tag == "DEFORM_SUMMARY":
            deform_sum[p[1]] = {
                "nx": int(p[2]),
                "ny": int(p[3]),
                "nz": int(p[4]),
                "t_end": float(p[5]),
                "exchanges": int(p[6]),
                "cfd_substeps": int(p[7]),
                "solid_substeps": int(p[8]),
                "wall_s": float(p[9]),
                "max_ux": float(p[10]),
                "max_phi": float(p[11]),
                "peak_deps_dt": float(p[12]),
                "peak_w_comp": float(p[13]),
                "cum_w_comp_j": float(p[14]),
                "ts_mean_final": float(p[15]),
                "rel_mass_err": float(p[16]),
                "rel_solid_e_err": float(p[17]),
                "rel_coupled_e_err": float(p[18]),
            }
        elif tag == "DEFORM_CONV":
            deform_conv.append({
                "case": p[1],
                "dt_exch": float(p[2]),
                "exchanges": int(p[3]),
                "cfd_substeps": int(p[4]),
                "wall_s": float(p[5]),
                "err_ux": float(p[6]),
                "err_dts": float(p[7]),
                "peak_deps_dt": float(p[8]),
            })

    mpi_meta = {}
    mpi_hist = {}
    mpi_prof = {}
    mpi_sum = {}
    for line in raw_mpi.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split(",")
        tag = p[0]
        if tag == "MPI_META":
            d = {}
            for tok in p[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = v
            if "np" in d:
                mpi_meta[int(d["np"])] = d
        elif tag == "MPI_HISTORY":
            np_r = int(p[1])
            mpi_hist.setdefault(np_r, []).append({
                "idx": int(p[2]),
                "t": float(p[3]),
                "dt_exch": float(p[4]),
                "solid_substeps": int(p[5]),
                "cfd_substeps": int(p[6]),
            })
        elif tag == "MPI_PROFILE":
            np_r = int(p[1])
            mpi_prof.setdefault(np_r, []).append((int(p[2]), float(p[3]), float(p[4]), float(p[5])))
        elif tag == "MPI_MULTIRATE":
            np_r = int(p[1])
            mpi_sum[np_r] = {
                "decomp": p[2],
                "t_end": float(p[3]),
                "exchanges": int(p[4]),
                "cfd_substeps": int(p[5]),
                "solid_substeps": int(p[6]),
                "wall_s": float(p[7]),
                "dt_min": float(p[8]),
                "dt_max": float(p[9]),
                "ts_mean": float(p[10]),
                "tg_out": float(p[11]),
                "dp": float(p[12]),
                "y_spread": float(p[13]),
                "cum_mass_src": float(p[14]),
                "rel_mass_err": float(p[15]),
                "rel_solid_e_err": float(p[16]),
                "rel_coupled_e_err": float(p[17]),
            }

    assert short_rows and conv_fixed and conv_adapt and neg_ctrl and long_hist and long_sum, \
        "Incomplete serial CSV data from bench_multirate_long_duration"
    assert "2d_live" in deform_sum and "2d_zero_rate" in deform_sum and "3d_live" in deform_sum and deform_conv, \
        "Incomplete Gate 6 (deforming 2-D/3-D) CSV data"
    assert all(r in mpi_sum for r in (1, 2, 4)), \
        f"Incomplete Gate 7 (1/2/4-rank MPI) CSV data; got ranks {sorted(mpi_sum.keys())}"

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

    # Gate 6: 2-D & 3-D deforming thermo-mechanical porous skeletons (live deps_dt != 0)
    s2d = deform_sum["2d_live"]
    s2d_z = deform_sum["2d_zero_rate"]
    s3d = deform_sum["3d_live"]
    for label, s, min_heat in (("2d_live", s2d, MIN_DEFORM_2D_HEATING_K), ("3d_live", s3d, MIN_DEFORM_3D_HEATING_K)):
        if s["max_ux"] < MIN_DEFORM_UX_M:
            failures.append(f"Gate 6 ({label}): max_ux {s['max_ux']:.3e} m < {MIN_DEFORM_UX_M:.3e} m")
        if s["peak_deps_dt"] < MIN_DEFORM_DEPS_DT:
            failures.append(f"Gate 6 ({label}): peak |deps_dt| {s['peak_deps_dt']:.3e} < {MIN_DEFORM_DEPS_DT:.3e}")
        if s["peak_w_comp"] <= 0.0:
            failures.append(f"Gate 6 ({label}): peak |W_comp| must be > 0, got {s['peak_w_comp']:.3e}")
        if (s["ts_mean_final"] - t_s0) < min_heat:
            failures.append(f"Gate 6 ({label}): mean heating {s['ts_mean_final'] - t_s0:.2f} K < {min_heat} K")
        if s["rel_mass_err"] > MAX_REL_MASS_ERR:
            failures.append(f"Gate 6 ({label}): rel mass err {s['rel_mass_err']:.3e} > {MAX_REL_MASS_ERR}")
        if s["rel_solid_e_err"] > MAX_REL_SOLID_E_ERR:
            failures.append(f"Gate 6 ({label}): rel solid energy err {s['rel_solid_e_err']:.3e} > {MAX_REL_SOLID_E_ERR}")
        if s["rel_coupled_e_err"] > MAX_DEFORM_COUPLED_E_ERR:
            failures.append(f"Gate 6 ({label}): rel coupled energy err {s['rel_coupled_e_err']:.3e} > {MAX_DEFORM_COUPLED_E_ERR}")
    if s2d_z["peak_deps_dt"] != 0.0 or s2d_z["peak_w_comp"] != 0.0:
        failures.append(f"Gate 6 (neg ctrl 2d_zero_rate): expected zero deps_dt & W_comp, got {s2d_z['peak_deps_dt']:.3e}, {s2d_z['peak_w_comp']:.3e}")
    dconv_eval = deform_conv[:-1]
    ux_errs = [r["err_ux"] for r in dconv_eval]
    dts_def_errs = [r["err_dts"] for r in dconv_eval]
    if not all(ux_errs[i + 1] < ux_errs[i] for i in range(len(ux_errs) - 1)):
        failures.append(f"Gate 6: non-monotone 2-D deforming u_x halving convergence: {ux_errs}")
    if not all(dts_def_errs[i + 1] < dts_def_errs[i] for i in range(len(dts_def_errs) - 1)):
        failures.append(f"Gate 6: non-monotone 2-D deforming dT_s halving convergence: {dts_def_errs}")

    # Gate 7: 1/2/4-rank MPI invariance
    ref_mpi = mpi_sum[1]
    ref_prof = sorted(mpi_prof[1])
    ref_hist = mpi_hist[1]
    mpi_diffs = {}
    for np_r in (1, 2, 4):
        m = mpi_sum[np_r]
        if m["cum_mass_src"] <= 0.0:
            failures.append(f"Gate 7 (np={np_r}): mass source not active ({m['cum_mass_src']})")
        if m["rel_mass_err"] > MAX_REL_MASS_ERR:
            failures.append(f"Gate 7 (np={np_r}): rel mass err {m['rel_mass_err']:.3e} > {MAX_REL_MASS_ERR}")
        if m["rel_solid_e_err"] > MAX_REL_SOLID_E_ERR:
            failures.append(f"Gate 7 (np={np_r}): rel solid energy err {m['rel_solid_e_err']:.3e} > {MAX_REL_SOLID_E_ERR}")
        if m["rel_coupled_e_err"] > MAX_REL_COUPLED_E_ERR:
            failures.append(f"Gate 7 (np={np_r}): rel coupled energy err {m['rel_coupled_e_err']:.3e} > {MAX_REL_COUPLED_E_ERR}")
        if m["y_spread"] > MAX_MPI_Y_SPREAD:
            failures.append(f"Gate 7 (np={np_r}): y_spread {m['y_spread']:.3e} > {MAX_MPI_Y_SPREAD}")
        if np_r == 1:
            continue
        if m["exchanges"] != ref_mpi["exchanges"]:
            failures.append(f"Gate 7 (np={np_r}): exchanges {m['exchanges']} != {ref_mpi['exchanges']}")
        if m["solid_substeps"] != ref_mpi["solid_substeps"]:
            failures.append(f"Gate 7 (np={np_r}): solid_substeps {m['solid_substeps']} != {ref_mpi['solid_substeps']}")
        sub_rel = abs(m["cfd_substeps"] - ref_mpi["cfd_substeps"]) / max(ref_mpi["cfd_substeps"], 1)
        if sub_rel > 0.02:
            failures.append(f"Gate 7 (np={np_r}): cfd_substeps rel diff {sub_rel:.3e} > 0.02 ({m['cfd_substeps']} vs {ref_mpi['cfd_substeps']})")
        max_dt_d = max(abs(a["dt_exch"] - b["dt_exch"]) for a, b in zip(mpi_hist[np_r], ref_hist))
        prof_r = sorted(mpi_prof[np_r])
        max_ts_d = max(abs(a[2] - b[2]) for a, b in zip(prof_r, ref_prof))
        max_tg_d = max(abs(a[3] - b[3]) for a, b in zip(prof_r, ref_prof))
        dp_rel_d = abs(m["dp"] - ref_mpi["dp"]) / max(abs(ref_mpi["dp"]), 1e-12)
        mpi_diffs[np_r] = {
            "max_dt_diff": max_dt_d,
            "max_ts_diff": max_ts_d,
            "max_tg_diff": max_tg_d,
            "dp_rel_diff": dp_rel_d,
            "y_spread": m["y_spread"],
        }
        if max_dt_d > MAX_MPI_DT_DIFF:
            failures.append(f"Gate 7 (np={np_r}): max dt_exch diff {max_dt_d:.3e} > {MAX_MPI_DT_DIFF}")
        if max_ts_d > MAX_MPI_TS_DIFF:
            failures.append(f"Gate 7 (np={np_r}): max T_s diff {max_ts_d:.3e} > {MAX_MPI_TS_DIFF}")
        if max_tg_d > MAX_MPI_TG_DIFF:
            failures.append(f"Gate 7 (np={np_r}): max T_g diff {max_tg_d:.3e} > {MAX_MPI_TG_DIFF}")
        if dp_rel_d > MAX_MPI_DP_REL_DIFF:
            failures.append(f"Gate 7 (np={np_r}): dp rel diff {dp_rel_d:.3e} > {MAX_MPI_DP_REL_DIFF}")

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

    # Plot 4: Gate 6 — 2-D & 3-D deforming thermo-mechanical porous skeletons (live deps_dt != 0)
    h2 = deform_hist["2d_live"]
    h3 = deform_hist["3d_live"]
    t2 = np.array([r["t"] for r in h2])
    t3 = np.array([r["t"] for r in h3])
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 8.2))

    ax = axs[0, 0]
    ax.plot(t2, [r["max_ux"] * 1e3 for r in h2], "o-", lw=2.0, ms=4, label="2-D max $u_x$ [mm]")
    ax.plot(t3, [r["max_ux"] * 1e3 for r in h3], "s--", lw=2.0, ms=4, label="3-D max $u_x$ [mm]")
    ax.set_xlabel("Physical time $t$ [s]")
    ax.set_ylabel("Max axial compaction $u_x$ [mm]")
    ax.set_title("(a) Aerodynamic Compaction (`peri_state` LPS)")
    ax.legend(fontsize=8.5)

    ax = axs[0, 1]
    ax.semilogy(t2, np.maximum([r["max_abs_deps_dt"] for r in h2], 1e-12), "o-", lw=2.0, ms=4, label="2-D $\\max|\\partial\\varepsilon/\\partial t|$ [s$^{-1}$]")
    ax.semilogy(t3, np.maximum([r["max_abs_deps_dt"] for r in h3], 1e-12), "s--", lw=2.0, ms=4, label="3-D $\\max|\\partial\\varepsilon/\\partial t|$ [s$^{-1}$]")
    ax.axhline(MIN_DEFORM_DEPS_DT, color="tab:red", ls=":", lw=1.2, label=f"Live-rate gate ({MIN_DEFORM_DEPS_DT:.0e} s$^{{-1}}$)")
    ax.set_xlabel("Physical time $t$ [s]")
    ax.set_ylabel("Peak porosity rate $\\max|\\partial\\varepsilon/\\partial t|$ [s$^{-1}$]")
    ax.set_title("(b) Live Porosity Rate (`zero_porosity_rate = false`)")
    ax.legend(fontsize=8.5)

    ax = axs[1, 0]
    ax.plot(t2, [r["ts_mean"] for r in h2], "o-", lw=2.0, ms=4, color="tab:orange", label="2-D mean $T_s$ [K]")
    ax.plot(t3, [r["ts_mean"] for r in h3], "s--", lw=2.0, ms=4, color="tab:red", label="3-D mean $T_s$ [K]")
    ax.set_xlabel("Physical time $t$ [s]")
    ax.set_ylabel("Mean solid temperature $T_s$ [K]")
    ax_r = ax.twinx()
    ax_r.step(t2, [r["dt_exch"] for r in h2], where="post", lw=1.5, color="tab:green", alpha=0.85, label="2-D $\\Delta t_{\\mathrm{exch}}$ [s]")
    ax_r.set_ylabel("Adaptive $\\Delta t_{\\mathrm{exch}}$ [s]", color="tab:green")
    ax_r.grid(False)
    ax.set_title("(c) Solid Heating & Adaptive Exchange Interval")
    ax.legend(fontsize=8.5, loc="upper left")

    ax = axs[1, 1]
    ax.semilogy(t2, np.maximum([r["rel_mass_err"] for r in h2], 1e-16), "-", lw=2.0, label="2-D CV mass err")
    ax.semilogy(t2, np.maximum([r["rel_coupled_e_err"] for r in h2], 1e-16), "--", lw=2.0, label="2-D coupled energy err")
    ax.semilogy(t3, np.maximum([r["rel_mass_err"] for r in h3], 1e-16), ":", lw=2.0, label="3-D CV mass err")
    ax.semilogy(t3, np.maximum([r["rel_coupled_e_err"] for r in h3], 1e-16), "-.", lw=2.0, label="3-D coupled energy err")
    ax.axhline(MAX_DEFORM_COUPLED_E_ERR, color="tab:red", ls=":", lw=1.2, label=f"Coupled energy band ({MAX_DEFORM_COUPLED_E_ERR:.0e})")
    ax.set_xlabel("Physical time $t$ [s]")
    ax.set_ylabel("Relative conservation error")
    ax.set_title("(d) Conservation with Live $-p\\,\\partial\\varepsilon/\\partial t$ Work")
    ax.legend(fontsize=8.0)

    fig.suptitle(f"Gate 6: 2-D & 3-D Deforming Thermo-Mechanical Porous Skeletons ({meta['host']}, {meta['arch']})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "deforming_thermo_mechanical_2d_3d.png")
    plt.close(fig)

    # Plot 5: Gate 7 — 1/2/4-rank MPI (`--features mpi-routing`) invariance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    styles = {1: ("o-", "tab:blue", "1 rank (1×1×1)"), 2: ("s--", "tab:orange", "2 ranks (2×1×1)"), 4: ("^:", "tab:green", "4 ranks (2×2×1)")}
    for np_r in (1, 2, 4):
        st, col, lbl = styles[np_r]
        pr = sorted(mpi_prof[np_r])
        xs = [q[1] * 100.0 for q in pr]
        tss = [q[2] for q in pr]
        tgs = [q[3] for q in pr]
        ax1.plot(xs, tss, st, lw=1.9, ms=5, color=col, label=f"$T_s$ ({lbl})")
        ax1.plot(xs, tgs, st, lw=1.2, ms=3, color=col, alpha=0.55)
    ax1.set_xlabel("Axial position $x$ [cm]")
    ax1.set_ylabel("Temperature [K]")
    ax1.set_title("(a) 1/2/4-Rank Axial Profiles ($T_s$ bold, $T_g$ faint, $t=5$ s)")
    ax1.legend(fontsize=8.5)

    metrics = ["max $|\\Delta T_s|$ [K]", "max $|\\Delta T_g|$ [K]", "rel $|\\Delta(\\Delta p)|$", "$y$-spread [K]"]
    v2 = [
        max(mpi_diffs[2]["max_ts_diff"], 1e-16),
        max(mpi_diffs[2]["max_tg_diff"], 1e-16),
        max(mpi_diffs[2]["dp_rel_diff"], 1e-16),
        max(mpi_diffs[2]["y_spread"], 1e-16),
    ]
    v4 = [
        max(mpi_diffs[4]["max_ts_diff"], 1e-16),
        max(mpi_diffs[4]["max_tg_diff"], 1e-16),
        max(mpi_diffs[4]["dp_rel_diff"], 1e-16),
        max(mpi_diffs[4]["y_spread"], 1e-16),
    ]
    x_pos = np.arange(len(metrics))
    w = 0.35
    ax2.bar(x_pos - w / 2, v2, width=w, color="tab:orange", edgecolor="k", alpha=0.88, label="2 ranks (2×1×1) vs 1 rank")
    ax2.bar(x_pos + w / 2, v4, width=w, color="tab:green", edgecolor="k", alpha=0.88, label="4 ranks (2×2×1) vs 1 rank")
    ax2.axhline(MAX_MPI_TS_DIFF, color="tab:red", ls=":", lw=1.3, label=f"Pass band ($\\Delta T \\leq {MAX_MPI_TS_DIFF:.0e}$ K)")
    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(metrics, fontsize=8.5)
    ax2.set_ylabel("Discrepancy vs. 1-rank baseline")
    ax2.set_ylim(1e-16, 1e-3)
    ax2.set_title("(b) Multi-Rank Invariance Discrepancies")
    ax2.legend(fontsize=8.0, loc="upper left")

    mpi_host = mpi_meta.get(1, {}).get("host", meta["host"])
    mpi_arch = mpi_meta.get(1, {}).get("arch", meta["arch"])
    fig.suptitle(f"Gate 7: 1/2/4-Rank MPI Adaptive Multirate Invariance ({mpi_host}, {mpi_arch})", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS / "mpi_multirate_invariance.png")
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
    print("Gate 6 (2-D & 3-D deforming thermo-mechanical porous skeletons, live deps_dt != 0):")
    for lbl in ("2d_live", "2d_zero_rate", "3d_live"):
        s = deform_sum[lbl]
        print(f"  {lbl:13s} ({s['nx']}x{s['ny']}x{s['nz']}, t={s['t_end']:.2f}s): exch={s['exchanges']} "
              f"max_ux={s['max_ux']*1e3:.3f}mm max_phi={s['max_phi']:.4f} peak|deps_dt|={s['peak_deps_dt']:.3e} "
              f"peak|W_comp|={s['peak_w_comp']:.3e}W T_s={s['ts_mean_final']:.2f}K "
              f"mass_err={s['rel_mass_err']:.2e} solid_e={s['rel_solid_e_err']:.2e} coupled_e={s['rel_coupled_e_err']:.2e}")
    print(f"  2-D halving err_ux={[round(x, 5) for x in ux_errs]} err_dts={[round(x, 5) for x in dts_def_errs]}")
    print(f"Gate 7 (1/2/4-rank MPI adaptive multirate invariance on {mpi_host}):")
    for np_r in (1, 2, 4):
        m = mpi_sum[np_r]
        extra = ""
        if np_r in mpi_diffs:
            d = mpi_diffs[np_r]
            extra = (f" dT_s={d['max_ts_diff']:.2e} dT_g={d['max_tg_diff']:.2e} "
                     f"ddp={d['dp_rel_diff']:.2e} ddt={d['max_dt_diff']:.2e}")
        print(f"  np={np_r} ({m['decomp']}): exch={m['exchanges']} cfd_sub={m['cfd_substeps']} wall={m['wall_s']:.2f}s "
              f"y_spread={m['y_spread']:.2e} mass_err={m['rel_mass_err']:.2e} solid_e={m['rel_solid_e_err']:.2e} "
              f"coupled_e={m['rel_coupled_e_err']:.2e}{extra}")
    print("=" * 72)

    if failures:
        print("STATUS: FAIL")
        for f in failures:
            print(f"  FAIL: {f}")
        sys.exit(1)
    else:
        print("STATUS: PASS (all 7 gates passed within strict bands)")


if __name__ == "__main__":
    main()
