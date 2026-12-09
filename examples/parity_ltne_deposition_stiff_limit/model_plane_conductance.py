#!/usr/bin/env python3
"""1-D model of the plane-to-plane conductance created by LTNE energy deposition.

N gas cells (dx = 1) with upwind flow (mdot*cp = G) carry planes of PD points
at x_p. Each point exchanges H*(stencil share) with its stencil cells under one
of three deposition schemes. The gas is solved to steady state for prescribed
solid temperatures; raising plane k by dT gives -dQ_{k±1}/dT_{s,k}.

  adjoint : q_pc = w_pc * H * (T_gp - T_sp)
  local   : q_pc = w_pc * H * (T_gc - T_sp)                  (4b5df1f)
  guarded : adjoint with per-cell cap kappa = max(s*(T_gc-T_sp), theta*T_gc)
            and conservative water-filling redistribution (this change)
"""
import numpy as np
from scipy.optimize import fsolve

N, H, G, TIN, THETA = 12, 200.0, 3.0, 1000.0, 0.25


def weights(xp, kernel):
    w = np.zeros(N)
    if kernel == "trilinear":
        s = xp - 0.5
        i = int(np.floor(s))
        f = s - i
        terms = ((i, 1 - f), (i + 1, f))
    else:
        i = int(np.floor(xp))
        xi = xp - (i + 0.5)
        terms = ((i - 1, 0.5 * (0.5 - xi) ** 2), (i, 0.75 - xi**2), (i + 1, 0.5 * (0.5 + xi) ** 2))
    for c, wc in terms:
        w[min(max(c, 0), N - 1)] += wc
    return w


def deposit(tc, ts, wm, scheme):
    q = np.zeros((len(ts), N))
    for p in range(len(ts)):
        w = wm[p]
        d = tc - ts[p]
        dd = w @ d
        if scheme == "adjoint":
            q[p] = w * dd
        elif scheme == "local":
            q[p] = w * d
        else:
            s = np.sign(dd)
            if s == 0:
                continue
            cap = np.maximum(s * d, THETA * tc)
            g = np.minimum(abs(dd), cap)
            ex = w @ (abs(dd) - g)
            hr = w @ np.maximum(cap - abs(dd), 0)
            mu = ex / hr if hr > 0 else 0.0
            q[p] = s * w * (g + mu * np.maximum(cap - abs(dd), 0))
    return H * q


def residual(tc, ts, wm, scheme):
    up = np.concatenate([[TIN], tc[:-1]])
    return G * (up - tc) - deposit(tc, ts, wm, scheme).sum(0)


def point_heat(ts, wm, scheme, t0):
    tc = fsolve(residual, t0, args=(ts, wm, scheme), xtol=1e-13)
    return deposit(tc, ts, wm, scheme).sum(1), tc


def main():
    for kernel, off in (("trilinear", 0.3), ("bspline", 0.5), ("bspline", 0.2)):
        xp = np.arange(1, N - 1) + off
        wm = np.array([weights(x, kernel) for x in xp])
        ts = np.linspace(900, 300, len(xp))
        k = len(xp) // 2
        for scheme in ("adjoint", "local", "guarded"):
            q0, tc = point_heat(ts, wm, scheme, np.full(N, 600.0))
            ts2 = ts.copy()
            ts2[k] += 1e-3
            q1, _ = point_heat(ts2, wm, scheme, tc)
            dq = (q1 - q0) / 1e-3
            print(f"{kernel:9s} offset {off}: {scheme:8s} |dQ(k+1)/dTs(k)| = {abs(dq[k+1]):7.2f} W/K, "
                  f"|dQ(k-1)/dTs(k)| = {abs(dq[k-1]):7.2f} W/K")


if __name__ == "__main__":
    main()
