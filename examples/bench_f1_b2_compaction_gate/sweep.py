#!/usr/bin/env python3
"""Parse, gate, and plot results from bench_f1_b2_compaction_gate."""

import math
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
PLOTS = HERE / "plots"


def run_or_read():
    """Return the bench's CSV lines.

    * ``sweep.py <file>`` reads a saved ``results.csv``.
    * ``sweep.py -`` reads the bench output from stdin (explicit opt-in only).
    * ``sweep.py`` with no argument runs the bench binary.

    stdin is deliberately *not* sniffed with ``isatty()``: under
    ``ci_validation.py``, ``mac-run`` or CI the inherited stdin is a non-tty
    that carries no data, which used to make this script parse zero rows and
    crash with ``max() iterable argument is empty``.
    """
    if len(sys.argv) > 1:
        if sys.argv[1] == "-":
            return sys.stdin.read().splitlines()
        return pathlib.Path(sys.argv[1]).read_text().splitlines()
    proc = subprocess.run(
        ["cargo", "run", "--release", "--example", "bench_f1_b2_compaction_gate"],
        cwd=HERE.parent.parent,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        print(f"GATE STATUS: FAIL (bench binary exited {proc.returncode}; nothing was gated)")
        sys.exit(proc.returncode or 1)
    return proc.stdout.splitlines()


def main():
    lines = run_or_read()
    deform = []
    decomp = []
    adjoint = []
    interp = {"trilinear": [], "quadratic_bspline": []}
    aliasing = {"nearest": [], "trilinear": [], "quadratic_bspline": []}
    compaction_on = []
    compaction_off = None
    mms_on = []
    mms_off = None

    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        tag = parts[0]
        if tag == "B2_DEFORM":
            deform.append((parts[1], int(parts[2]), int(parts[3]), float(parts[4]), int(parts[5])))
        elif tag == "B2_DECOMP":
            decomp.append((parts[1], int(parts[2]), float(parts[3]), float(parts[4])))
        elif tag == "B2_ADJOINT":
            adjoint.append((parts[1], int(parts[2]), float(parts[3])))
        elif tag == "B2_INTERP":
            interp[parts[1]].append((int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])))
        elif tag == "ALIASING":
            aliasing[parts[1]].append((int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])))
        elif tag == "COMPACTION":
            rec = (int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7]))
            if parts[1] == "compaction_on":
                compaction_on.append(rec)
            else:
                compaction_off = rec
        elif tag == "TRANSIENT_MMS":
            rec = (int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
            if parts[1] == "muscl2_on":
                mms_on.append(rec)
            else:
                mms_off = rec

    # Refuse to gate on incomplete input. A missing row group means the bench
    # did not run (or the wrong file was passed), which is a FAIL with a
    # reason, never a crash and never a silent PASS.
    b2_deform = [r for r in deform if r[0] == "quadratic_bspline"]
    required = [
        ("B2_DEFORM quadratic_bspline rows", len(b2_deform), 1),
        ("B2_DECOMP rows", len(decomp), 1),
        ("B2_ADJOINT rows", len(adjoint), 1),
        ("B2_INTERP quadratic_bspline rows", len(interp["quadratic_bspline"]), 2),
        ("B2_INTERP trilinear rows", len(interp["trilinear"]), 2),
        ("ALIASING trilinear rows", len(aliasing["trilinear"]), 1),
        ("ALIASING quadratic_bspline rows", len(aliasing["quadratic_bspline"]), 1),
        ("COMPACTION compaction_on rows", len(compaction_on), 3),
        ("COMPACTION negative-control row", 0 if compaction_off is None else 1, 1),
        ("TRANSIENT_MMS muscl2_on rows", len(mms_on), 2),
        ("TRANSIENT_MMS muscl2_on N=64 row", sum(1 for r in mms_on if r[0] == 64), 1),
        ("TRANSIENT_MMS negative-control row", 0 if mms_off is None else 1, 1),
    ]
    missing = [f"{name}: got {got}, need >= {need}" for name, got, need in required if got < need]
    if missing:
        print("=== bench_f1_b2_compaction_gate summary ===")
        print(f"Parsed {len(lines)} input lines; required result rows are missing:")
        for m in missing:
            print(f"  - {m}")
        print("GATE STATUS: FAIL (incomplete input; nothing was gated)")
        sys.exit(2)

    failures = []

    # 1. Volume conservation, rank invariance & adjointness
    max_deform_err = max(r[3] for r in b2_deform)
    max_clamped = max(r[4] for r in b2_deform)
    max_decomp_vol = max(r[2] for r in decomp)
    max_phi_diff = max(r[3] for r in decomp)
    max_adj_err = max(r[2] for r in adjoint)
    if max_deform_err > 1e-13 or max_clamped != 0:
        failures.append(f"B2_DEFORM vol_err={max_deform_err:.3e}, clamped={max_clamped}")
    if max_decomp_vol > 1e-13 or max_phi_diff > 1e-14:
        failures.append(f"B2_DECOMP vol={max_decomp_vol:.3e}, phi_diff={max_phi_diff:.3e}")
    if max_adj_err > 1e-13:
        failures.append(f"B2_ADJOINT err={max_adj_err:.3e}")

    # 2. B2 interpolation 2nd-order convergence
    b2_i = interp["quadratic_bspline"]
    ord_p = math.log2(b2_i[-2][1] / b2_i[-1][1])
    ord_u = math.log2(b2_i[-2][2] / b2_i[-1][2])
    ord_gp = math.log2(b2_i[-2][3] / b2_i[-1][3])
    if ord_p < 1.90 or ord_u < 1.90 or ord_gp < 1.85:
        failures.append(f"B2_INTERP orders p={ord_p:.3f}, u={ord_u:.3f}, gp={ord_gp:.3f}")

    # 3. Beat-frequency aliasing suppression
    max_rms_tri = max(r[3] for r in aliasing["trilinear"])
    max_rms_b2 = max(r[3] for r in aliasing["quadratic_bspline"])
    suppression = max_rms_tri / max(max_rms_b2, 1e-30)
    if suppression < 4.0:
        failures.append(f"ALIASING suppression={suppression:.2f}x < 4.0x")

    # 4. Compaction work adiabatic ODE + RK3 temporal order + negative control
    compaction_on.sort(key=lambda r: r[0])
    rk3_ord = math.log2(compaction_on[1][3] / compaction_on[2][3])
    finest_p_err = compaction_on[-1][3]
    finest_t_err = compaction_on[-1][4]
    finest_s_err = compaction_on[-1][5]
    neg_p_err = compaction_off[3]
    if rk3_ord < 2.80:
        failures.append(f"COMPACTION RK3 order={rk3_ord:.3f} < 2.80")
    if finest_p_err > 1e-6 or finest_t_err > 1e-6 or finest_s_err > 1e-6:
        failures.append(f"COMPACTION finest err p={finest_p_err:.3e} t={finest_t_err:.3e} s={finest_s_err:.3e}")
    if neg_p_err < 0.20:
        failures.append(f"COMPACTION neg_control p_err={neg_p_err:.3e} < 0.20")

    # 5. Transient 1-D porous Euler MMS
    mms_on.sort(key=lambda r: r[0])
    mms_ord_r = math.log2(mms_on[-2][1] / mms_on[-1][1])
    mms_ord_m = math.log2(mms_on[-2][2] / mms_on[-1][2])
    mms_ord_e = math.log2(mms_on[-2][3] / mms_on[-1][3])
    mms_pos_64_e = [r[3] for r in mms_on if r[0] == 64][0]
    mms_neg_64_e = mms_off[3]
    if min(mms_ord_r, mms_ord_m, mms_ord_e) < 1.85:
        failures.append(f"TRANSIENT_MMS orders=({mms_ord_r:.3f}, {mms_ord_m:.3f}, {mms_ord_e:.3f})")
    if mms_neg_64_e < 50.0 * mms_pos_64_e:
        failures.append(f"TRANSIENT_MMS neg_control={mms_neg_64_e:.3e} vs pos={mms_pos_64_e:.3e}")

    # Plots are a by-product; the verdict above must not depend on them. The
    # Mac minis and the local box have no matplotlib in their system python,
    # and a top-level import used to kill the sweep before anything was gated.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        plt = None
        plot_note = f"SKIPPED ({exc}; gate verdict unaffected)"
    else:
        plot_note = f"written to {PLOTS}"

    if plt is not None:
        _plot(plt, aliasing, interp, b2_i, ord_p, ord_gp, compaction_on, compaction_off,
              rk3_ord, mms_on, mms_off, mms_ord_r, mms_ord_m, mms_ord_e)

    print("=== bench_f1_b2_compaction_gate summary ===")
    print(f"B2 deform max vol err : {max_deform_err:.3e} (clamped={max_clamped})")
    print(f"B2 decomp max vol err : {max_decomp_vol:.3e}, max |dphi|={max_phi_diff:.3e}")
    print(f"B2 adjoint err        : {max_adj_err:.3e}")
    print(f"B2 interp L2 orders   : p={ord_p:.3f}, u={ord_u:.3f}, grad_p={ord_gp:.3f}")
    print(f"Aliasing RMS max      : trilinear={max_rms_tri:.3e}, B2={max_rms_b2:.3e} ({suppression:.1f}x reduction)")
    print(f"Compaction ODE (RK3)  : order={rk3_ord:.3f}, finest p/T/s err={finest_p_err:.3e}/{finest_t_err:.3e}/{finest_s_err:.3e}, neg_ctrl p_err={neg_p_err:.3e}")
    print(f"Transient MMS orders  : rho={mms_ord_r:.3f}, rhou={mms_ord_m:.3f}, rhoE={mms_ord_e:.3f}, neg_ctrl={mms_neg_64_e:.3e} vs pos={mms_pos_64_e:.3e}")
    print(f"Plots                 : {plot_note}")

    if failures:
        print("GATE STATUS: FAIL")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("GATE STATUS: PASS")


def _plot(plt, aliasing, interp, b2_i, ord_p, ord_gp, compaction_on, compaction_off,
          rk3_ord, mms_on, mms_off, mms_ord_r, mms_ord_m, mms_ord_e):
    PLOTS.mkdir(parents=True, exist_ok=True)
    # ── Plot 1: B2 aliasing suppression & interpolation convergence ──
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for kname, label, marker in [
        ("nearest", "NearestCell (B0)", "s"),
        ("trilinear", "Trilinear (B1)", "^"),
        ("quadratic_bspline", "QuadraticBSpline (B2)", "o"),
    ]:
        rows = aliasing[kname]
        ax.semilogy([r[1] for r in rows], [r[3] for r in rows], f"-{marker}", label=label)
    ax.set_xlabel("Points per cell (incommensurate compressed ratios)")
    ax.set_ylabel(r"Relative RMS ripple in $\phi$")
    ax.set_title("Beat-frequency aliasing suppression")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    ax = axes[1]
    ns = [r[0] for r in b2_i]
    ax.loglog([r[0] for r in interp["trilinear"]], [r[1] for r in interp["trilinear"]], "^--", label="Trilinear $p$")
    ax.loglog(ns, [r[1] for r in b2_i], "o-", label=f"B2 $p$ (ord {ord_p:.2f})")
    ax.loglog(ns, [r[3] for r in b2_i], "s-", label=f"B2 $\\nabla p$ (ord {ord_gp:.2f})")
    ref = [b2_i[0][1] * (ns[0] / n) ** 2 for n in ns]
    ax.loglog(ns, ref, "k:", alpha=0.6, label=r"$O(h^2)$ reference")
    ax.set_xlabel("Grid resolution $N$")
    ax.set_ylabel("Relative $L_2$ interpolation error")
    ax.set_title("Adjoint gas-state interpolation convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "b2_aliasing_and_interp.png", dpi=150)
    plt.close(fig)

    # ── Plot 2: Compaction work RK3 temporal & transient MMS spatial convergence ──
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    dts = [r[1] for r in compaction_on]
    ax.loglog(dts, [r[3] for r in compaction_on], "o-", label=f"$-p\\,\\partial\\varepsilon/\\partial t$ ON ($p$, ord {rk3_ord:.2f})")
    ax.loglog(dts, [r[5] for r in compaction_on], "s--", label=r"Isentropic invariant $p/\rho^\gamma$")
    ax.loglog([compaction_off[1]], [compaction_off[3]], "rx", markersize=10, mew=2, label="Neg. control OFF (isothermal)")
    ref3 = [compaction_on[0][3] * (dt / dts[0]) ** 3 for dt in dts]
    ax.loglog(dts, ref3, "k:", alpha=0.6, label=r"$O(\Delta t^3)$ reference")
    ax.set_xlabel(r"Timestep $\Delta t$ [s]")
    ax.set_ylabel("Relative error at $t_{\\mathrm{end}}$")
    ax.set_title("Adiabatic uniform compaction ($\\varepsilon: 0.85 \\to 0.45$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    ax = axes[1]
    m_ns = [r[0] for r in mms_on]
    ax.loglog(m_ns, [r[1] for r in mms_on], "o-", label=f"$\\varepsilon\\rho$ (ord {mms_ord_r:.2f})")
    ax.loglog(m_ns, [r[2] for r in mms_on], "^-", label=f"$\\varepsilon\\rho u$ (ord {mms_ord_m:.2f})")
    ax.loglog(m_ns, [r[3] for r in mms_on], "s-", label=f"$\\varepsilon\\rho E$ (ord {mms_ord_e:.2f})")
    ax.loglog([mms_off[0]], [mms_off[3]], "rx", markersize=10, mew=2, label="Neg. control OFF ($\\varepsilon\\rho E$)")
    ref2 = [mms_on[0][3] * (m_ns[0] / n) ** 2 for n in m_ns]
    ax.loglog(m_ns, ref2, "k:", alpha=0.6, label=r"$O(h^2)$ reference")
    ax.set_xlabel("Grid resolution $N$")
    ax.set_ylabel("Relative $L_2$ error")
    ax.set_title("Transient porous Euler MMS ($\\varepsilon(x, t)$)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "compaction_work_convergence.png", dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
