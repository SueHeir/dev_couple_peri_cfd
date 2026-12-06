#!/usr/bin/env python3
"""Render 1080p H.264 MP4 animations and poster frame from the actual 2-D
Gate-4 (`highcomp_m013`) two-way coupled compressible gas + compressible
peridynamic porous block simulation snapshots saved by
`bench_f0_deformed_porous_block --mode video`.

Outputs:
  1. `deformed_porous_block_2d.mp4` (1920x1080, H.264, ~28 s): full transient
     through coupled steady state + 5 s converged hold with a final-frame
     comparison overlay against the Gate 4 two-way and one-way numbers.
  2. `deformed_porous_block_zoom_strain.mp4` (1920x1080, H.264, ~21 s):
     slow-motion zoomed view on the porous block showing the true-scale
     volumetric-strain field θ(x, y), undeformed reference outline, clamped
     collar, and live axial θ(x) and φ(x) profiles.
  3. `plots/poster_frame.png`: final converged frame with comparison overlay.

Usage:
    uv run --with imageio-ffmpeg --with matplotlib --with numpy \
        python examples/bench_f0_deformed_porous_block/make_video.py
"""

import argparse
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent


def load_timeseries(path: Path):
    cols = {
        "frame": [], "step": [], "time_ms": [], "dp_center_kpa": [],
        "compaction_pct": [], "max_phi": [], "min_theta": [],
        "max_mach": [], "drho_pct": [], "force_rel": [],
    }
    with path.open() as f:
        reader = csv.DictReader(f)
        present = set(reader.fieldnames or [])
        for row in reader:
            for k in cols:
                if k in present:
                    cols[k].append(float(row[k]))
                else:
                    cols[k].append(0.0)
    return {k: np.array(v) for k, v in cols.items()}


def load_gate4_reference(results_csv: Path, kernel: str = "b2", label: str = "highcomp_m013"):
    """Load exact Gate 4 one-way and two-way numbers & solid profiles from results.csv."""
    cases = {}
    profiles = {"one_way": [], "two_way": []}
    if not results_csv.exists():
        return cases, profiles
    with results_csv.open() as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            tag = row[0].strip()
            if tag == "GATE4_CASE" and len(row) >= 14:
                if row[1] == kernel and row[2] == label:
                    mode = row[6]
                    cases[mode] = {
                        "dp_kpa": float(row[7]) / 1e3,
                        "drho_pct": float(row[8]) * 100.0,
                        "comp_pct": float(row[9]),
                        "u_max_mm": float(row[10]),
                        "phi_max": float(row[11]),
                        "theta_min_pct": float(row[12]) * 100.0,
                    }
            elif tag == "GATE4_SOLID_PROFILE" and len(row) >= 9:
                if row[1] == kernel and row[2] == label:
                    mode = row[3]
                    if mode in profiles:
                        profiles[mode].append((
                            float(row[4]) * 1e3,  # x_ref [mm]
                            float(row[5]) * 1e3,  # x_def [mm]
                            float(row[6]) * 1e3,  # u_x [mm]
                            float(row[7]) * 100.0,  # theta [%]
                            float(row[8]),  # phi_local
                        ))
    for mode in profiles:
        if profiles[mode]:
            profiles[mode] = np.array(profiles[mode])
        else:
            profiles[mode] = None
    return cases, profiles


def load_cfd_frame(frames_dir: Path, idx: int, nx: int, ny: int):
    raw = np.fromfile(frames_dir / f"cfd_{idx:04d}.bin", dtype=np.float64)
    return raw.reshape((ny, nx, 6))  # u, v, speed, p, rho, phi


def load_pd_frame(frames_dir: Path, idx: int):
    raw = np.fromfile(frames_dir / f"pd_{idx:04d}.bin", dtype=np.float64)
    return raw.reshape((-1, 8))  # xr, yr, xd, yd, ux, uy, theta, is_clamped


def reference_block_bounds_mm(pd0: np.ndarray, dx_pd_mm: float):
    """Compute the undeformed reference block rectangle directly from free PD
    reference coordinates `pd0[free, 0:2]` +/- `0.5 * dx_pd`, so its downstream
    edge sits identically on the clamp interface."""
    free = pd0[:, 7] < 0.5
    xr = pd0[free, 0] * 1e3
    yr = pd0[free, 1] * 1e3
    x0 = float(xr.min()) - 0.5 * dx_pd_mm
    x1 = float(xr.max()) + 0.5 * dx_pd_mm
    y0 = float(yr.min()) - 0.5 * dx_pd_mm
    y1 = float(yr.max()) + 0.5 * dx_pd_mm
    return x0, y0, x1 - x0, y1 - y0


def scan_global_limits(frames_dir: Path, n_frames: int, nx: int, ny: int):
    """Scan all frames to fix colour-bar limits across the entire animation."""
    spd_min = 1e9
    spd_max = 0.0
    p_min = 1e9
    p_max = -1e9
    th_min = 0.0
    th_max = 0.0
    step_scan = max(1, n_frames // 40)
    indices = sorted(set(list(range(0, n_frames, step_scan)) + [0, n_frames - 1]))
    for idx in indices:
        cfd = load_cfd_frame(frames_dir, idx, nx, ny)
        pd = load_pd_frame(frames_dir, idx)
        spd_min = min(spd_min, float(cfd[:, :, 2].min()))
        spd_max = max(spd_max, float(cfd[:, :, 2].max()))
        p_min = min(p_min, float(cfd[:, :, 3].min()) / 1e3)
        p_max = max(p_max, float(cfd[:, :, 3].max()) / 1e3)
        free = pd[:, 7] < 0.5
        if np.any(free):
            th_pct = pd[free, 6] * 100.0
            th_min = min(th_min, float(th_pct.min()))
            th_max = max(th_max, float(th_pct.max()))
    spd_lo = max(0.0, np.floor(spd_min / 5.0) * 5.0)
    spd_hi = np.ceil(spd_max * 1.03 / 5.0) * 5.0
    p_lo = np.floor(p_min)
    p_hi = np.ceil(p_max * 1.01)
    th_lo = min(-20.0, np.floor(th_min * 1.05))
    th_hi = max(2.0, np.ceil(th_max + 1.0))
    return spd_lo, spd_hi, p_lo, p_hi, th_lo, th_hi


def style_axes(ax):
    ax.set_facecolor("#161b22")
    for sp in ax.spines.values():
        sp.set_color("#8b949e")
    ax.tick_params(colors="#e6edf3", labelsize=9)
    ax.xaxis.label.set_color("#e6edf3")
    ax.yaxis.label.set_color("#e6edf3")
    ax.title.set_color("#f0f6fc")


def render_main_video(
    frames_dir: Path,
    out_mp4: Path,
    poster_png: Path,
    fps: int,
    hold_secs: float,
    g4_cases: dict,
):
    meta = json.loads((frames_dir / "meta.json").read_text())
    ts = load_timeseries(frames_dir / "timeseries.csv")

    lx = meta["lx"] * 1e3
    ly = meta["ly"] * 1e3
    nx = int(meta["nx_cfd"])
    ny = int(meta["ny_cfd"])
    dx_pd_mm = meta.get("dx_pd", meta["lb"] / meta["nx_pd"]) * 1e3
    n_frames = len(ts["frame"])
    conv_t_ms = float(meta.get("converged_time_ms", ts["time_ms"][-1]))
    conv_step = int(meta.get("converged_step", ts["step"][-1]))
    bc_alpha = float(meta.get("bc_alpha", 0.25))

    spd_lo, spd_hi, p_lo, p_hi, th_lo, th_hi = scan_global_limits(frames_dir, n_frames, nx, ny)

    x_edges = np.linspace(0.0, lx, nx + 1)
    y_edges = np.linspace(0.0, ly, ny + 1)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    XC, YC = np.meshgrid(xc, yc)

    cfd0 = load_cfd_frame(frames_dir, 0, nx, ny)
    pd0 = load_pd_frame(frames_dir, 0)
    free0 = pd0[:, 7] < 0.5
    clamp0 = ~free0
    bx0, by0, blb, bhb = reference_block_bounds_mm(pd0, dx_pd_mm)

    # 1920x1080 exact pixel geometry (figsize=16x9 @ 120 dpi).
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor="#0e1117")
    gs = GridSpec(
        2, 2, width_ratios=[1.48, 1.0], height_ratios=[1.0, 1.0],
        left=0.048, right=0.952, top=0.89, bottom=0.185, wspace=0.38, hspace=0.36,
    )

    ax_spd = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0])
    ax_ts1 = fig.add_subplot(gs[0, 1])
    ax_ts2 = fig.add_subplot(gs[1, 1])

    for ax in (ax_spd, ax_p, ax_ts1, ax_ts2):
        style_axes(ax)

    # Top-left: Gas speed |u| + deforming PD solid coloured by volumetric strain θ
    mesh_spd = ax_spd.pcolormesh(
        x_edges, y_edges, cfd0[:, :, 2], cmap="viridis",
        vmin=spd_lo, vmax=spd_hi, shading="flat",
    )
    qs_x, qs_y = 6, 4
    quiv = ax_spd.quiver(
        XC[::qs_y, ::qs_x], YC[::qs_y, ::qs_x],
        cfd0[::qs_y, ::qs_x, 0], cfd0[::qs_y, ::qs_x, 1],
        color="white", alpha=0.55, scale=spd_hi * 15.0, width=0.0022,
    )
    # Dashed undeformed block outline derived directly from pd0[free] reference coords
    ax_spd.add_patch(Rectangle(
        (bx0, by0), blb, bhb, fill=False, ec="#ffffff",
        ls="--", lw=1.4, alpha=0.9, zorder=7, label="Undeformed ref. block",
    ))
    ax_spd.axvline(bx0 + blb, color="#ffd166", ls=":", lw=1.2, alpha=0.85, zorder=7)
    sc_free = ax_spd.scatter(
        pd0[free0, 2] * 1e3, pd0[free0, 3] * 1e3,
        c=pd0[free0, 6] * 100.0, cmap="coolwarm_r",
        vmin=th_lo, vmax=th_hi,
        s=15, edgecolors="#111111", linewidths=0.25, zorder=5,
    )
    ax_spd.scatter(
        pd0[clamp0, 2] * 1e3, pd0[clamp0, 3] * 1e3,
        c="#b0b8c1", marker="s", s=14, edgecolors="#1b1f24",
        linewidths=0.3, zorder=6, label="Clamped collar",
    )
    ax_spd.set_xlim(0.0, lx)
    ax_spd.set_ylim(0.0, ly)
    ax_spd.set_aspect("equal")
    ax_spd.set_xlabel("x [mm]")
    ax_spd.set_ylabel("y [mm]")
    ax_spd.set_title(
        "Gas Speed |u| [m/s] & Deforming PD Solid (True Scale 1.0×, Coloured by Vol. Strain θ)",
        fontsize=10.2,
    )
    cb_spd = fig.colorbar(mesh_spd, ax=ax_spd, pad=0.018, fraction=0.028)
    cb_spd.set_label("Gas speed [m/s]", color="#e6edf3", fontsize=8.5)
    cb_spd.ax.tick_params(colors="#e6edf3", labelsize=8)
    pos_spd = ax_spd.get_position()
    cax_th = fig.add_axes([pos_spd.x1 + 0.062, pos_spd.y0, 0.011, pos_spd.height])
    cb_th = fig.colorbar(sc_free, cax=cax_th)
    cb_th.set_label("Solid vol. strain θ [%]", color="#e6edf3", fontsize=8.5)
    cb_th.ax.tick_params(colors="#e6edf3", labelsize=8)

    # Bottom-left: Gas pressure p + same undeformed outline & clamp collar
    mesh_p = ax_p.pcolormesh(
        x_edges, y_edges, cfd0[:, :, 3] / 1e3, cmap="inferno",
        vmin=p_lo, vmax=p_hi, shading="flat",
    )
    ax_p.add_patch(Rectangle(
        (bx0, by0), blb, bhb, fill=False, ec="#ffffff",
        ls="--", lw=1.4, alpha=0.85, zorder=7,
    ))
    ax_p.axvline(bx0 + blb, color="#ffd166", ls=":", lw=1.2, alpha=0.85, zorder=7)
    sc_p_free = ax_p.scatter(
        pd0[free0, 2] * 1e3, pd0[free0, 3] * 1e3,
        c="none", edgecolors="#79c0ff", s=9, linewidths=0.35, alpha=0.75, zorder=5,
    )
    ax_p.scatter(
        pd0[clamp0, 2] * 1e3, pd0[clamp0, 3] * 1e3,
        c="#b0b8c1", marker="s", s=11, edgecolors="#1b1f24",
        linewidths=0.25, alpha=0.85, zorder=6,
    )
    ax_p.set_xlim(0.0, lx)
    ax_p.set_ylim(0.0, ly)
    ax_p.set_aspect("equal")
    ax_p.set_xlabel("x [mm]")
    ax_p.set_ylabel("y [mm]")
    ax_p.set_title(
        "Compressible Gas Pressure p [kPa] (Volume-Averaged Euler + B2 Deposition)",
        fontsize=10.2,
    )
    cb_p = fig.colorbar(mesh_p, ax=ax_p, pad=0.015, fraction=0.032)
    cb_p.set_label("Gas pressure [kPa]", color="#e6edf3", fontsize=8.5)
    cb_p.ax.tick_params(colors="#e6edf3", labelsize=8)

    # Top-right: Compaction & peak solid fraction time series
    t_ms = ts["time_ms"]
    ax_ts1_r = ax_ts1.twinx()
    ax_ts1_r.tick_params(colors="#79c0ff", labelsize=8.5)
    ax_ts1_r.yaxis.label.set_color("#79c0ff")
    for sp in ax_ts1_r.spines.values():
        sp.set_color("#8b949e")

    g4_tw = g4_cases.get("two_way")
    g4_ow = g4_cases.get("one_way")

    ax_ts1.plot(t_ms, ts["compaction_pct"], color="#ff7b72", lw=2.1, label="Two-way compaction")
    if g4_ow is not None:
        ax_ts1.axhline(
            g4_ow["comp_pct"], color="#ff7b72", ls=":", lw=1.1, alpha=0.65,
            label=f"One-way steady ({g4_ow['comp_pct']:.2f}%)",
        )
    ax_ts1.axvline(conv_t_ms, color="#3fb950", ls="--", lw=1.1, alpha=0.8)
    ax_ts1.text(
        conv_t_ms - 0.08, 5.2, f"Converged\n({conv_t_ms:.2f} ms)",
        color="#3fb950", fontsize=8.0, ha="right", va="center",
    )
    ax_ts1_r.plot(t_ms, ts["max_phi"], color="#79c0ff", lw=1.7, ls="--", label="Peak φ_max")
    cur1 = ax_ts1.axvline(0.0, color="#ffffff", lw=1.2, ls=":")
    dot1, = ax_ts1.plot([0.0], [ts["compaction_pct"][0]], "o", color="#ff7b72", ms=6, zorder=6)
    ax_ts1.set_xlim(0.0, t_ms[-1])
    ax_ts1.set_ylim(0.0, max(12.0, ts["compaction_pct"].max() * 1.14))
    ax_ts1_r.set_ylim(0.135, max(0.185, ts["max_phi"].max() * 1.05))
    ax_ts1.set_xlabel("Time [ms]")
    ax_ts1.set_ylabel("Block compaction −ΔL/L [%]", color="#ff7b72")
    ax_ts1_r.set_ylabel("Peak solid fraction φ_max", color="#79c0ff")
    ax_ts1.set_title("Coupled Solid Compaction & Peak Solid Fraction", fontsize=10.2)
    ax_ts1.grid(True, alpha=0.22, color="#8b949e")
    ax_ts1.legend(loc="lower right", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3")

    # Bottom-right: Pressure drop & gas compressibility time series
    ax_ts2_r = ax_ts2.twinx()
    ax_ts2_r.tick_params(colors="#d2a8ff", labelsize=8.5)
    ax_ts2_r.yaxis.label.set_color("#d2a8ff")
    for sp in ax_ts2_r.spines.values():
        sp.set_color("#8b949e")

    ax_ts2.plot(t_ms, ts["dp_center_kpa"], color="#ffa657", lw=2.1, label="Two-way Δp")
    if g4_ow is not None:
        ax_ts2.axhline(
            g4_ow["dp_kpa"], color="#ffa657", ls=":", lw=1.1, alpha=0.65,
            label=f"One-way steady ({g4_ow['dp_kpa']:.2f} kPa)",
        )
    ax_ts2.axvline(conv_t_ms, color="#3fb950", ls="--", lw=1.1, alpha=0.8)
    ax_ts2_r.plot(t_ms, ts["drho_pct"], color="#d2a8ff", lw=1.7, ls="--", label="Gas Δρ/ρ [%]")
    cur2 = ax_ts2.axvline(0.0, color="#ffffff", lw=1.2, ls=":")
    dot2, = ax_ts2.plot([0.0], [ts["dp_center_kpa"][0]], "o", color="#ffa657", ms=6, zorder=6)
    ax_ts2.set_xlim(0.0, t_ms[-1])
    ax_ts2.set_ylim(0.0, max(32.0, ts["dp_center_kpa"].max() * 1.12))
    ax_ts2_r.set_ylim(0.0, max(25.0, ts["drho_pct"].max() * 1.15))
    ax_ts2.set_xlabel("Time [ms]")
    ax_ts2.set_ylabel("Pressure drop Δp [kPa]", color="#ffa657")
    ax_ts2_r.set_ylabel("Gas density variation Δρ/ρ [%]", color="#d2a8ff")
    ax_ts2.set_title("Pressure Drop & Gas Compressibility (Characteristic BCs)", fontsize=10.2)
    ax_ts2.grid(True, alpha=0.22, color="#8b949e")
    ax_ts2.legend(loc="lower right", fontsize=7.8, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3")

    title_text = fig.suptitle("", color="#f0f6fc", fontsize=12.8, fontweight="bold", y=0.968)
    fig.text(
        0.5, 0.926,
        f"Gate-4 Two-Way Coupled Compressible Gas ↔ Compressible State-Based PD Solid  |  φ₀ = 0.14, ν = 0.20, Davies Fibrous, B2 (C¹), Char. BC α = {bc_alpha:.2f}  |  Scale: 1.0×",
        ha="center", va="center", color="#8b949e", fontsize=9.1,
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    poster_png.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (1920, 1080),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=8,
        output_params=["-crf", "20", "-movflags", "+faststart"],
    )
    writer.send(None)

    for idx in range(n_frames):
        cfd = load_cfd_frame(frames_dir, idx, nx, ny)
        pd = load_pd_frame(frames_dir, idx)
        free = pd[:, 7] < 0.5

        mesh_spd.set_array(cfd[:, :, 2].ravel())
        quiv.set_UVC(cfd[::qs_y, ::qs_x, 0], cfd[::qs_y, ::qs_x, 1])
        pts_xy = np.column_stack((pd[free, 2] * 1e3, pd[free, 3] * 1e3))
        sc_free.set_offsets(pts_xy)
        sc_free.set_array(pd[free, 6] * 100.0)

        mesh_p.set_array((cfd[:, :, 3] / 1e3).ravel())
        sc_p_free.set_offsets(pts_xy)

        t_now = ts["time_ms"][idx]
        cur1.set_xdata([t_now, t_now])
        dot1.set_data([t_now], [ts["compaction_pct"][idx]])
        cur2.set_xdata([t_now, t_now])
        dot2.set_data([t_now], [ts["dp_center_kpa"][idx]])

        status_badge = "  [CONVERGED STEADY STATE]" if int(ts["step"][idx]) >= conv_step else "  [TRANSIENT]"
        title_text.set_text(
            f"Step {int(ts['step'][idx]):5d}  |  t = {t_now:4.2f} ms  |  "
            f"Compaction = {ts['compaction_pct'][idx]:5.2f}%  |  "
            f"Δp = {ts['dp_center_kpa'][idx]:5.2f} kPa  |  "
            f"Δρ/ρ = {ts['drho_pct'][idx]:4.1f}%  |  "
            f"θ_min = {ts['min_theta'][idx]*100.0:6.2f}%{status_badge}"
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        writer.send(buf.tobytes())

    # Add final-frame comparison overlay card comparing two-way vs one-way & Gate 4 numbers
    dp_fin = ts["dp_center_kpa"][-1]
    comp_fin = ts["compaction_pct"][-1]
    drho_fin = ts["drho_pct"][-1]
    phi_fin = ts["max_phi"][-1]
    th_fin = ts["min_theta"][-1] * 100.0

    if g4_tw is not None and g4_ow is not None:
        dp_shift = 100.0 * (dp_fin - g4_ow["dp_kpa"]) / g4_ow["dp_kpa"]
        comp_shift = 100.0 * (comp_fin - g4_ow["comp_pct"]) / g4_ow["comp_pct"]
        g4_dp_shift = 100.0 * (g4_tw["dp_kpa"] - g4_ow["dp_kpa"]) / g4_ow["dp_kpa"]
        g4_comp_shift = 100.0 * (g4_tw["comp_pct"] - g4_ow["comp_pct"]) / g4_ow["comp_pct"]
        overlay_lines = [
            "CONVERGED TWO-WAY STEADY STATE vs ONE-WAY & GATE 4 (highcomp_m013, B2)",
            f"  Compaction −ΔL/L :  Two-way {comp_fin:5.2f}%  vs  One-way {g4_ow['comp_pct']:5.2f}%  ({comp_shift:+.2f}%)   |   Gate 4: {g4_tw['comp_pct']:5.2f}% ({g4_comp_shift:+.2f}%)",
            f"  Pressure drop Δp :  Two-way {dp_fin:5.2f} kPa vs One-way {g4_ow['dp_kpa']:5.2f} kPa ({dp_shift:+.2f}%)   |   Gate 4: {g4_tw['dp_kpa']:5.2f} kPa ({g4_dp_shift:+.2f}%)",
            f"  Gas Δρ/ρ = {drho_fin:5.2f}% (1-way {g4_ow['drho_pct']:5.2f}%)  |  φ_max = {phi_fin:.4f} (φ₀=0.14)  |  θ_min = {th_fin:6.2f}% (Gate 4: {g4_tw['theta_min_pct']:6.2f}%)",
            f"  Criterion met at step {conv_step:,} (t = {conv_t_ms:.2f} ms): rel Δp < 2e-5, rel comp < 2e-5, max |F_free|/F_ext < 1e-5",
        ]
    else:
        overlay_lines = [
            "CONVERGED TWO-WAY STEADY STATE",
            f"  Compaction = {comp_fin:.2f}%  |  Δp = {dp_fin:.2f} kPa  |  Δρ/ρ = {drho_fin:.2f}%  |  φ_max = {phi_fin:.4f}  |  θ_min = {th_fin:.2f}%",
        ]

    # Place clean banner card below the 2x2 grid with zero overlap
    ax_ov = fig.add_axes([0.048, 0.012, 0.904, 0.118], zorder=20)
    ax_ov.set_axis_off()
    ax_ov.add_patch(FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor="#0d1117", edgecolor="#3fb950", linewidth=1.6, alpha=0.94,
        transform=ax_ov.transAxes,
    ))
    ax_ov.text(
        0.015, 0.87, overlay_lines[0], color="#3fb950", fontsize=9.4, fontweight="bold",
        family="monospace", va="top", transform=ax_ov.transAxes,
    )
    ax_ov.text(
        0.015, 0.66, "\n".join(overlay_lines[1:]), color="#e6edf3", fontsize=8.4,
        family="monospace", va="top", linespacing=1.32, transform=ax_ov.transAxes,
    )

    fig.canvas.draw()
    fig.savefig(poster_png, dpi=120, facecolor=fig.get_facecolor())
    hold_buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].tobytes()
    n_hold = max(1, int(round(hold_secs * fps)))
    for _ in range(n_hold):
        writer.send(hold_buf)

    writer.close()
    plt.close(fig)
    total_f = n_frames + n_hold
    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"VIDEO_RENDERED: {out_mp4} ({size_mb:.2f} MB, {total_f} frames @ {fps} fps = {total_f/fps:.1f} s)")
    print(f"POSTER_FRAME:   {poster_png}")


def render_zoom_strain_video(
    frames_dir: Path,
    out_mp4: Path,
    fps: int,
    hold_secs: float,
    g4_profiles: dict,
):
    """Render a slow-motion zoomed 1080p clip on the porous block showing the
    volumetric-strain field θ(x, y), undeformed reference outline, clamped
    collar, and live axial θ(x) and φ(x) profiles."""
    meta = json.loads((frames_dir / "meta.json").read_text())
    ts = load_timeseries(frames_dir / "timeseries.csv")

    nx_pd = int(meta["nx_pd"])
    ny_pd = int(meta["ny_pd"])
    dx_pd_mm = meta.get("dx_pd", meta["lb"] / meta["nx_pd"]) * 1e3
    phi0 = float(meta["phi0"])
    lb_mm = float(meta["lb"]) * 1e3
    n_frames = len(ts["frame"])
    conv_step = int(meta.get("converged_step", ts["step"][-1]))

    _, _, _, _, th_lo, th_hi = scan_global_limits(frames_dir, n_frames, int(meta["nx_cfd"]), int(meta["ny_cfd"]))

    pd0 = load_pd_frame(frames_dir, 0)
    free0 = pd0[:, 7] < 0.5
    clamp0 = ~free0
    bx0, by0, blb, bhb = reference_block_bounds_mm(pd0, dx_pd_mm)

    # Frame schedule: slow-motion through rapid deformation (0..120), then
    # stride-4 through damped settling (124..n_frames-1), plus converged hold.
    slow_end = min(121, n_frames)
    frame_seq = list(range(0, slow_end))
    if slow_end < n_frames:
        frame_seq.extend(range(slow_end + 3, n_frames - 1, 4))
        if frame_seq[-1] != n_frames - 1:
            frame_seq.append(n_frames - 1)

    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor="#0e1117")
    gs = GridSpec(
        2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0],
        left=0.055, right=0.955, top=0.885, bottom=0.115, wspace=0.28, hspace=0.34,
    )
    ax_zoom = fig.add_subplot(gs[:, 0])
    ax_th = fig.add_subplot(gs[0, 1])
    ax_phi = fig.add_subplot(gs[1, 1])
    for ax in (ax_zoom, ax_th, ax_phi):
        style_axes(ax)

    # Build initial deformed 2-D grid for continuous pcolormesh background
    def reshape_free(pd_arr):
        f = pd_arr[pd_arr[:, 7] < 0.5]
        xd = f[:, 2].reshape((nx_pd, ny_pd)) * 1e3
        yd = f[:, 3].reshape((nx_pd, ny_pd)) * 1e3
        th = f[:, 6].reshape((nx_pd, ny_pd)) * 100.0
        return xd, yd, th

    xd0, yd0, th0 = reshape_free(pd0)
    qm = ax_zoom.pcolormesh(
        xd0, yd0, th0, cmap="coolwarm_r", vmin=th_lo, vmax=th_hi,
        shading="gouraud", alpha=0.85, zorder=2,
    )
    sc_z = ax_zoom.scatter(
        pd0[free0, 2] * 1e3, pd0[free0, 3] * 1e3,
        c=pd0[free0, 6] * 100.0, cmap="coolwarm_r", vmin=th_lo, vmax=th_hi,
        s=52, edgecolors="#0d1117", linewidths=0.45, zorder=5,
    )
    ax_zoom.scatter(
        pd0[clamp0, 2] * 1e3, pd0[clamp0, 3] * 1e3,
        c="#b0b8c1", marker="s", s=54, edgecolors="#1b1f24",
        linewidths=0.5, zorder=6, label="Clamped collar (3 layers)",
    )
    ax_zoom.add_patch(Rectangle(
        (bx0, by0), blb, bhb, fill=False, ec="#ffffff",
        ls="--", lw=1.8, alpha=0.95, zorder=7, label="Undeformed ref. outline",
    ))
    ax_zoom.axvline(bx0 + blb, color="#ffd166", ls=":", lw=1.5, alpha=0.9, zorder=7, label="Clamp interface (x = 20 mm)")

    # Live compaction displacement indicator at top of block
    comp_line, = ax_zoom.plot([bx0, bx0], [bhb + 0.35, bhb + 0.35], color="#ff7b72", lw=2.5, zorder=8)
    comp_txt = ax_zoom.text(
        bx0 + 0.5, bhb + 0.52, "ΔL = 0.00 mm (0.00%)",
        color="#ff7b72", fontsize=10.0, fontweight="bold", ha="left", va="bottom", zorder=8,
    )

    ax_zoom.set_xlim(bx0 - 0.8, bx0 + blb + 2.0)
    ax_zoom.set_ylim(by0 - 0.6, by0 + bhb + 1.15)
    ax_zoom.set_aspect("equal")
    ax_zoom.set_xlabel("x [mm] (True Scale 1.0×)")
    ax_zoom.set_ylabel("y [mm]")
    ax_zoom.set_title("Zoomed Porous Block: Volumetric Strain Field θ(x, y) [%]", fontsize=11.0)
    ax_zoom.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.085), ncol=3,
        fontsize=8.3, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3",
    )
    cb_z = fig.colorbar(sc_z, ax=ax_zoom, pad=0.02, fraction=0.036)
    cb_z.set_label("Volumetric strain θ [%]", color="#e6edf3", fontsize=9.2)
    cb_z.ax.tick_params(colors="#e6edf3", labelsize=8.5)

    # Right top: Axial volumetric strain profile θ(x_def)
    prof_tw = g4_profiles.get("two_way")
    prof_ow = g4_profiles.get("one_way")
    if prof_ow is not None:
        ax_th.plot(prof_ow[:, 1], prof_ow[:, 3], color="#8b949e", ls="--", lw=1.5, label="Gate 4 one-way steady")
    if prof_tw is not None:
        ax_th.plot(prof_tw[:, 1], prof_tw[:, 3], color="#3fb950", ls=":", lw=1.8, label="Gate 4 two-way steady")
    line_th, = ax_th.plot(xd0[:, 0], th0.mean(axis=1), color="#ff7b72", lw=2.3, label="Live 2-D profile θ(x)")
    ax_th.axvline(bx0, color="#ffffff", ls="--", lw=0.9, alpha=0.5)
    ax_th.axvline(bx0 + blb, color="#ffd166", ls=":", lw=1.1, alpha=0.8)
    ax_th.set_xlim(bx0 - 0.3, bx0 + blb + 0.4)
    ax_th.set_ylim(th_lo, th_hi)
    ax_th.set_xlabel("Deformed axial position x_def [mm]")
    ax_th.set_ylabel("Volumetric strain θ [%]")
    ax_th.set_title("Axial Volumetric Strain Profile θ(x_def)", fontsize=10.5)
    ax_th.grid(True, alpha=0.22, color="#8b949e")
    ax_th.legend(loc="lower left", fontsize=8.0, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3")

    # Right bottom: Axial local solid volume fraction φ(x_def)
    if prof_ow is not None:
        ax_phi.plot(prof_ow[:, 1], prof_ow[:, 4], color="#8b949e", ls="--", lw=1.5, label="Gate 4 one-way steady")
    if prof_tw is not None:
        ax_phi.plot(prof_tw[:, 1], prof_tw[:, 4], color="#3fb950", ls=":", lw=1.8, label="Gate 4 two-way steady")
    ax_phi.axhline(phi0, color="#ffffff", ls="--", lw=0.9, alpha=0.45, label=f"Initial φ₀ = {phi0:.2f}")
    phi_live0 = phi0 / np.maximum(1.0 + th0.mean(axis=1) / 100.0, 0.1)
    line_phi, = ax_phi.plot(xd0[:, 0], phi_live0, color="#79c0ff", lw=2.3, label="Live 2-D φ(x) = φ₀/(1+θ)")
    ax_phi.axvline(bx0 + blb, color="#ffd166", ls=":", lw=1.1, alpha=0.8)
    ax_phi.set_xlim(bx0 - 0.3, bx0 + blb + 0.4)
    ax_phi.set_ylim(0.135, 0.185)
    ax_phi.set_xlabel("Deformed axial position x_def [mm]")
    ax_phi.set_ylabel("Local solid fraction φ")
    ax_phi.set_title("Local Solid Volume Fraction φ(x_def) (B2 Smooth Deposition)", fontsize=10.5)
    ax_phi.grid(True, alpha=0.22, color="#8b949e")
    ax_phi.legend(loc="upper left", fontsize=8.0, facecolor="#0e1117", edgecolor="#30363d", labelcolor="#e6edf3")

    title_text = fig.suptitle("", color="#f0f6fc", fontsize=12.8, fontweight="bold", y=0.968)
    fig.text(
        0.5, 0.926,
        "Slow-Motion Zoom on Deforming Porous Peridynamic Block (True Scale 1.0×)  |  Gate-4 Two-Way (M_in = 0.13, B2 Kernel)",
        ha="center", va="center", color="#8b949e", fontsize=9.2,
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (1920, 1080),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        macro_block_size=8,
        output_params=["-crf", "20", "-movflags", "+faststart"],
    )
    writer.send(None)

    for idx in frame_seq:
        pd = load_pd_frame(frames_dir, idx)
        free = pd[:, 7] < 0.5
        xd, yd, th = reshape_free(pd)

        # Update deformed background pcolormesh cleanly
        qm.remove()
        qm = ax_zoom.pcolormesh(
            xd, yd, th, cmap="coolwarm_r", vmin=th_lo, vmax=th_hi,
            shading="gouraud", alpha=0.85, zorder=2,
        )
        sc_z.set_offsets(np.column_stack((pd[free, 2] * 1e3, pd[free, 3] * 1e3)))
        sc_z.set_array(pd[free, 6] * 100.0)

        x_front = float(xd[0, :].mean()) - 0.5 * dx_pd_mm
        dl_mm = max(0.0, x_front - bx0)
        comp_pct = 100.0 * dl_mm / lb_mm
        comp_line.set_data([bx0, x_front], [bhb + 0.35, bhb + 0.35])
        comp_txt.set_text(f"Front shift ΔL = {dl_mm:.2f} mm ({comp_pct:.2f}%)")

        x_prof = xd.mean(axis=1)
        th_prof = th.mean(axis=1)
        phi_prof = phi0 / np.maximum(1.0 + th_prof / 100.0, 0.1)
        line_th.set_data(x_prof, th_prof)
        line_phi.set_data(x_prof, phi_prof)

        t_now = ts["time_ms"][idx]
        step_now = int(ts["step"][idx])
        phase = "CONVERGED" if step_now >= conv_step else ("SLOW-MO TRANSIENT" if idx < slow_end else "SETTLING")
        title_text.set_text(
            f"Step {step_now:5d}  |  t = {t_now:4.2f} ms  |  "
            f"Compaction = {ts['compaction_pct'][idx]:5.2f}%  |  "
            f"θ_min = {ts['min_theta'][idx]*100.0:6.2f}%  |  "
            f"φ_max = {ts['max_phi'][idx]:.4f}  [{phase}]"
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        writer.send(buf.tobytes())

    n_hold = max(1, int(round(hold_secs * fps)))
    hold_buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3].tobytes()
    for _ in range(n_hold):
        writer.send(hold_buf)

    writer.close()
    plt.close(fig)
    total_f = len(frame_seq) + n_hold
    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"ZOOM_VIDEO_RENDERED: {out_mp4} ({size_mb:.2f} MB, {total_f} frames @ {fps} fps = {total_f/fps:.1f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, default=HERE / "frames")
    ap.add_argument("--results-csv", type=Path, default=HERE / "results.csv")
    ap.add_argument("--out-mp4", type=Path, default=HERE / "deformed_porous_block_2d.mp4")
    ap.add_argument("--zoom-mp4", type=Path, default=HERE / "deformed_porous_block_zoom_strain.mp4")
    ap.add_argument("--poster-png", type=Path, default=HERE / "plots" / "poster_frame.png")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--hold-secs", type=float, default=5.0)
    ap.add_argument("--zoom-fps", type=int, default=10)
    ap.add_argument("--zoom-hold-secs", type=float, default=3.0)
    args = ap.parse_args()

    g4_cases, g4_profiles = load_gate4_reference(args.results_csv, kernel="b2", label="highcomp_m013")
    render_main_video(args.frames_dir, args.out_mp4, args.poster_png, args.fps, args.hold_secs, g4_cases)
    render_zoom_strain_video(args.frames_dir, args.zoom_mp4, args.zoom_fps, args.zoom_hold_secs, g4_profiles)


if __name__ == "__main__":
    main()
