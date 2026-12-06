#!/usr/bin/env python3
"""Render a 1080p H.264 MP4 animation and poster frame from the actual 2-D
two-way coupled compressible gas + compressible peridynamic porous block
simulation snapshots saved by `bench_f0_deformed_porous_block --mode video`.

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
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent


def load_timeseries(path: Path):
    cols = {
        "frame": [], "step": [], "time_ms": [], "dp_center_kpa": [],
        "compaction_pct": [], "max_phi": [], "min_theta": [],
        "max_mach": [], "drho_pct": [],
    }
    with path.open() as f:
        for row in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(row[k]))
    return {k: np.array(v) for k, v in cols.items()}


def load_cfd_frame(frames_dir: Path, idx: int, nx: int, ny: int):
    raw = np.fromfile(frames_dir / f"cfd_{idx:04d}.bin", dtype=np.float64)
    return raw.reshape((ny, nx, 6))  # u, v, speed, p, rho, phi


def load_pd_frame(frames_dir: Path, idx: int):
    raw = np.fromfile(frames_dir / f"pd_{idx:04d}.bin", dtype=np.float64)
    return raw.reshape((-1, 8))  # xr, yr, xd, yd, ux, uy, theta, is_clamped


def render(frames_dir: Path, out_mp4: Path, poster_png: Path, fps: int):
    meta = json.loads((frames_dir / "meta.json").read_text())
    ts = load_timeseries(frames_dir / "timeseries.csv")

    lx = meta["lx"] * 1e3  # mm
    ly = meta["ly"] * 1e3  # mm
    nx = int(meta["nx_cfd"])
    ny = int(meta["ny_cfd"])
    x_b0 = meta["x_b0"] * 1e3
    lb = meta["lb"] * 1e3
    y_b0 = meta["y_b0"] * 1e3
    hb = meta["hb"] * 1e3
    n_frames = len(ts["frame"])

    # Determine consistent colour-bar limits from the actual simulation data.
    spd_max = 0.0
    p_min = 1e9
    p_max = -1e9
    th_min = 0.0
    for idx in range(0, n_frames, max(1, n_frames // 20)):
        cfd = load_cfd_frame(frames_dir, idx, nx, ny)
        pd = load_pd_frame(frames_dir, idx)
        spd_max = max(spd_max, float(cfd[:, :, 2].max()))
        p_min = min(p_min, float(cfd[:, :, 3].min()) / 1e3)
        p_max = max(p_max, float(cfd[:, :, 3].max()) / 1e3)
        free = pd[:, 7] < 0.5
        if np.any(free):
            th_min = min(th_min, float(pd[free, 6].min()) * 100.0)
    # Also include final frame
    cfd_last = load_cfd_frame(frames_dir, n_frames - 1, nx, ny)
    pd_last = load_pd_frame(frames_dir, n_frames - 1)
    spd_max = max(spd_max, float(cfd_last[:, :, 2].max())) * 1.03
    p_min = min(p_min, float(cfd_last[:, :, 3].min()) / 1e3)
    p_max = max(p_max, float(cfd_last[:, :, 3].max()) / 1e3)
    free_last = pd_last[:, 7] < 0.5
    th_min = min(th_min, float(pd_last[free_last, 6].min()) * 100.0)
    th_lim = max(abs(th_min) * 1.05, 1.0)

    x_edges = np.linspace(0.0, lx, nx + 1)
    y_edges = np.linspace(0.0, ly, ny + 1)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    XC, YC = np.meshgrid(xc, yc)

    # 1920x1080 exact pixel geometry (figsize=16x9 @ 120 dpi).
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor="#0e1117")
    gs = GridSpec(2, 2, width_ratios=[1.45, 1.0], height_ratios=[1.0, 1.0],
                  left=0.045, right=0.955, top=0.895, bottom=0.075, wspace=0.38, hspace=0.28)

    ax_spd = fig.add_subplot(gs[0, 0])
    ax_p = fig.add_subplot(gs[1, 0])
    ax_ts1 = fig.add_subplot(gs[0, 1])
    ax_ts2 = fig.add_subplot(gs[1, 1])

    for ax in (ax_spd, ax_p, ax_ts1, ax_ts2):
        ax.set_facecolor("#161b22")
        for sp in ax.spines.values():
            sp.set_color("#8b949e")
        ax.tick_params(colors="#e6edf3", labelsize=9)
        ax.xaxis.label.set_color("#e6edf3")
        ax.yaxis.label.set_color("#e6edf3")
        ax.title.set_color("#f0f6fc")

    # Initialize pcolormesh & scatter on frame 0
    cfd0 = load_cfd_frame(frames_dir, 0, nx, ny)
    pd0 = load_pd_frame(frames_dir, 0)
    free0 = pd0[:, 7] < 0.5
    clamp0 = ~free0

    mesh_spd = ax_spd.pcolormesh(x_edges, y_edges, cfd0[:, :, 2], cmap="viridis",
                                 vmin=0.0, vmax=spd_max, shading="flat")
    # Subsampled velocity quiver arrows
    qs_x, qs_y = 5, 4
    quiv = ax_spd.quiver(XC[::qs_y, ::qs_x], YC[::qs_y, ::qs_x],
                         cfd0[::qs_y, ::qs_x, 0], cfd0[::qs_y, ::qs_x, 1],
                         color="white", alpha=0.55, scale=spd_max * 16.0, width=0.0022)
    # Reference undeformed block outline
    ax_spd.add_patch(Rectangle((x_b0, y_b0), lb, hb, fill=False, ec="#ffffff",
                               ls="--", lw=1.1, alpha=0.75, label="Undeformed outline"))
    sc_free = ax_spd.scatter(pd0[free0, 2] * 1e3, pd0[free0, 3] * 1e3,
                             c=pd0[free0, 6] * 100.0, cmap="coolwarm_r",
                             vmin=-th_lim, vmax=0.25 * th_lim,
                             s=16, edgecolors="#111111", linewidths=0.25, zorder=5)
    ax_spd.scatter(pd0[clamp0, 2] * 1e3, pd0[clamp0, 3] * 1e3,
                   c="#cccccc", marker="s", s=14, edgecolors="#222222",
                   linewidths=0.3, zorder=6, label="Clamped collar")
    ax_spd.set_xlim(0.0, lx)
    ax_spd.set_ylim(0.0, ly)
    ax_spd.set_aspect("equal")
    ax_spd.set_xlabel("x [mm]")
    ax_spd.set_ylabel("y [mm]")
    ax_spd.set_title("Gas Speed |u| [m/s] & Deforming PD Solid (True Scale 1.0×, Coloured by Volumetric Strain θ)", fontsize=10.5)
    cb_spd = fig.colorbar(mesh_spd, ax=ax_spd, pad=0.018, fraction=0.028)
    cb_spd.set_label("Gas speed [m/s]", color="#e6edf3", fontsize=8.5)
    cb_spd.ax.tick_params(colors="#e6edf3", labelsize=8)
    # Place second colorbar in an explicit axes to the right of cb_spd with zero overlap
    pos_spd = ax_spd.get_position()
    cax_th = fig.add_axes([pos_spd.x1 + 0.062, pos_spd.y0, 0.011, pos_spd.height])
    cb_th = fig.colorbar(sc_free, cax=cax_th)
    cb_th.set_label("Solid vol. strain θ [%]", color="#e6edf3", fontsize=8.5)
    cb_th.ax.tick_params(colors="#e6edf3", labelsize=8)

    mesh_p = ax_p.pcolormesh(x_edges, y_edges, cfd0[:, :, 3] / 1e3, cmap="inferno",
                             vmin=p_min, vmax=p_max, shading="flat")
    ax_p.add_patch(Rectangle((x_b0, y_b0), lb, hb, fill=False, ec="#ffffff",
                             ls="--", lw=1.1, alpha=0.7))
    sc_p_free = ax_p.scatter(pd0[free0, 2] * 1e3, pd0[free0, 3] * 1e3,
                             c="none", edgecolors="#79c0ff", s=9, linewidths=0.35, alpha=0.75, zorder=5)
    ax_p.set_xlim(0.0, lx)
    ax_p.set_ylim(0.0, ly)
    ax_p.set_aspect("equal")
    ax_p.set_xlabel("x [mm]")
    ax_p.set_ylabel("y [mm]")
    ax_p.set_title("Compressible Gas Pressure p [kPa] (Full Volume-Averaged Euler)", fontsize=10.5)
    cb_p = fig.colorbar(mesh_p, ax=ax_p, pad=0.015, fraction=0.032)
    cb_p.set_label("Gas pressure [kPa]", color="#e6edf3", fontsize=8.5)
    cb_p.ax.tick_params(colors="#e6edf3", labelsize=8)

    # Time-series panels
    t_ms = ts["time_ms"]
    ax_ts1_r = ax_ts1.twinx()
    ax_ts1_r.tick_params(colors="#79c0ff", labelsize=8.5)
    ax_ts1_r.yaxis.label.set_color("#79c0ff")
    for sp in ax_ts1_r.spines.values():
        sp.set_color("#8b949e")
    ax_ts1.plot(t_ms, ts["compaction_pct"], color="#ff7b72", lw=2.0, label="Compaction −ΔL/L [%]")
    ax_ts1_r.plot(t_ms, ts["max_phi"], color="#79c0ff", lw=1.8, ls="--", label="Peak solid frac. φ_max")
    cur1 = ax_ts1.axvline(0.0, color="#ffffff", lw=1.2, ls=":")
    dot1, = ax_ts1.plot([0.0], [ts["compaction_pct"][0]], "o", color="#ff7b72", ms=6, zorder=6)
    ax_ts1.set_xlim(0.0, t_ms[-1])
    ax_ts1.set_ylim(0.0, max(1.0, ts["compaction_pct"].max() * 1.15))
    ax_ts1_r.set_ylim(0.135, max(0.16, ts["max_phi"].max() * 1.05))
    ax_ts1.set_xlabel("Time [ms]")
    ax_ts1.set_ylabel("Block compaction −ΔL/L [%]", color="#ff7b72")
    ax_ts1_r.set_ylabel("Peak solid fraction φ_max", color="#79c0ff")
    ax_ts1.set_title("Transient Solid Compaction & Deposited Fraction", fontsize=10.5)
    ax_ts1.grid(True, alpha=0.22, color="#8b949e")

    ax_ts2_r = ax_ts2.twinx()
    ax_ts2_r.tick_params(colors="#d2a8ff", labelsize=8.5)
    ax_ts2_r.yaxis.label.set_color("#d2a8ff")
    for sp in ax_ts2_r.spines.values():
        sp.set_color("#8b949e")
    ax_ts2.plot(t_ms, ts["dp_center_kpa"], color="#ffa657", lw=2.0, label="Centerline Δp [kPa]")
    ax_ts2_r.plot(t_ms, ts["drho_pct"], color="#d2a8ff", lw=1.8, ls="--", label="Gas Δρ/ρ [%]")
    cur2 = ax_ts2.axvline(0.0, color="#ffffff", lw=1.2, ls=":")
    dot2, = ax_ts2.plot([0.0], [ts["dp_center_kpa"][0]], "o", color="#ffa657", ms=6, zorder=6)
    ax_ts2.set_xlim(0.0, t_ms[-1])
    ax_ts2.set_ylim(0.0, max(1.0, ts["dp_center_kpa"].max() * 1.15))
    ax_ts2_r.set_ylim(0.0, max(1.0, ts["drho_pct"].max() * 1.18))
    ax_ts2.set_xlabel("Time [ms]")
    ax_ts2.set_ylabel("Centerline Δp [kPa]", color="#ffa657")
    ax_ts2_r.set_ylabel("Gas density variation Δρ/ρ [%]", color="#d2a8ff")
    ax_ts2.set_title("Transient Pressure Drop & Gas Compressibility", fontsize=10.5)
    ax_ts2.grid(True, alpha=0.22, color="#8b949e")

    title_text = fig.suptitle("", color="#f0f6fc", fontsize=13.0, fontweight="bold", y=0.968)
    sub_text = fig.text(
        0.5, 0.928,
        "Two-Way Coupled Compressible Gas (EFVM) ↔ Compressible State-Based PD Solid (φ₀ = 0.14, ν = 0.20, Davies Fibrous)  |  Deformation Scale: 1.0× (True Scale)",
        ha="center", va="center", color="#8b949e", fontsize=9.5,
    )
    _ = sub_text

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    poster_png.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio_ffmpeg.write_frames(
        str(out_mp4),
        (1920, 1080),
        fps=fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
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

        title_text.set_text(
            f"Step {int(ts['step'][idx]):5d}   |   t = {t_now:5.2f} ms   |   "
            f"Compaction = {ts['compaction_pct'][idx]:4.2f}%   |   "
            f"Δp = {ts['dp_center_kpa'][idx]:5.2f} kPa   |   "
            f"Δρ/ρ = {ts['drho_pct'][idx]:4.1f}%   |   M_max = {ts['max_mach'][idx]:.2f}"
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        writer.send(buf.tobytes())

        if idx == n_frames - 1:
            fig.savefig(poster_png, dpi=120, facecolor=fig.get_facecolor())

    writer.close()
    plt.close(fig)
    size_mb = out_mp4.stat().st_size / (1024.0 * 1024.0)
    print(f"VIDEO_RENDERED: {out_mp4} ({size_mb:.2f} MB, {n_frames} frames @ {fps} fps = {n_frames/fps:.1f} s)")
    print(f"POSTER_FRAME:   {poster_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", type=Path, default=HERE / "frames")
    ap.add_argument("--out-mp4", type=Path, default=HERE / "deformed_porous_block_2d.mp4")
    ap.add_argument("--poster-png", type=Path, default=HERE / "plots" / "poster_frame.png")
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    render(args.frames_dir, args.out_mp4, args.poster_png, args.fps)


if __name__ == "__main__":
    main()
