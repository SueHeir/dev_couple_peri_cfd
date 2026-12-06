//! Adjoint interpolation of intrinsic gas state from the CFD mesh back to PD
//! material points.
//!
//! Uses the exact same stencil weights `w_{p,c}` produced by
//! [`crate::deposit::axis_stencil`], so that:
//! - Any uniform intrinsic gas state `(ρ_0, u_0, p_0, T_0)` is reproduced at
//!   every PD point to floating-point round-off.
//! - Any linear field is reproduced exactly in the interior with
//!   [`crate::deposit::DepositionKernel::Trilinear`] and
//!   [`crate::deposit::DepositionKernel::QuadraticBSpline`], and smooth fields
//!   converge at 2nd order `O(h²)`. `QuadraticBSpline` additionally provides
//!   `C¹` continuity across cell crossings.
//! - The interpolation operator is the discrete adjoint of solid-volume
//!   deposition, which is required for exact discrete momentum/energy balance
//!   in two-way interphase exchange (Rungs F2–F4).

use cfd_eos::Eos;
use cfd_state::CfdState;
use field_core::{StructuredMesh, UniformMesh, Vec3};

use crate::deposit::{axis_stencil, GlobalUniformGrid, PeriPoint, PorosityConfig, PorosityField};

/// Intrinsic gas state interpolated at one PD material point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GasStateAtPoint {
    /// Intrinsic gas density `ρ` [kg/m³].
    pub rho: f64,
    /// Interstitial gas velocity `u` [m/s].
    pub vel: Vec3,
    /// Intrinsic gas pressure `p` \[Pa\].
    pub p: f64,
    /// Gas temperature `T` \[K\].
    pub temp: f64,
    /// Local gas void fraction `ε` (dimensionless).
    pub eps: f64,
    /// Intrinsic pressure gradient `∇p` [Pa/m].
    pub grad_p: Vec3,
}

/// Interpolated gas state exported across the CFD → PD seam each coupling step.
#[derive(Clone, Debug, Default)]
pub struct InterpolatedGasField {
    /// One entry per exported PD point, in the same order as `PeriPointSet`.
    pub states: Vec<GasStateAtPoint>,
}

/// Intrinsic pressure in cell `c` from volume-averaged conserved state `U_ε`
/// and void fraction `ε`.
#[inline]
pub fn cell_intrinsic_pressure(state: &CfdState, porosity: &PorosityField, eos: &dyn Eos, c: usize) -> f64 {
    let eps = porosity.eps[c];
    let u_intr = state.u[c] * (1.0 / eps);
    eos.pressure(&u_intr)
}

/// Central-difference gradient of intrinsic pressure `∇p` at interior cell
/// `(i, j, k)` (0-based interior indices).
///
/// Requires ghost cells of `CfdState` and `PorosityField` to be populated (via
/// `Halo` + `Boundary`) for 2nd-order accuracy at domain edges. If an axis has
/// only 1 cell (`n == 1`), that gradient component is 0.
#[inline]
pub fn cell_pressure_gradient(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    i: usize,
    j: usize,
    k: usize,
) -> Vec3 {
    let dims = mesh.dims();
    let ng = mesh.n_ghost();
    let (ir, jr, kr) = (i + ng, j + ng, k + ng);
    let mut gp = [0.0; 3];

    if dims[0] > 1 {
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir + 1, jr, kr));
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir - 1, jr, kr));
        gp[0] = (p_hi - p_lo) / (2.0 * mesh.spacing(0, i));
    }
    if dims[1] > 1 {
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir, jr + 1, kr));
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir, jr - 1, kr));
        gp[1] = (p_hi - p_lo) / (2.0 * mesh.spacing(1, j));
    }
    if dims[2] > 1 {
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir, jr, kr + 1));
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, mesh.idx_raw(ir, jr, kr - 1));
        gp[2] = (p_hi - p_lo) / (2.0 * mesh.spacing(2, k));
    }

    gp
}

/// Interpolate the intrinsic gas state and pressure gradient from a serial
/// [`UniformMesh`] to each PD point using the exact adjoint stencil of
/// [`crate::deposit::deposit_solid_fraction`].
pub fn interpolate_gas_to_points(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    cfg: PorosityConfig,
) -> Vec<GasStateAtPoint> {
    let mut out = Vec::with_capacity(points.len());
    interpolate_gas_to_points_into(mesh, state, porosity, eos, points, cfg, &mut out);
    out
}

/// Allocation-free variant of [`interpolate_gas_to_points`] that reuses `out`'s
/// buffer capacity across coupling steps.
pub fn interpolate_gas_to_points_into(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    cfg: PorosityConfig,
    out: &mut Vec<GasStateAtPoint>,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    interpolate_gas_to_points_global_into(mesh, &global, state, porosity, eos, points, cfg, out);
}

/// Interpolate intrinsic gas state on a (possibly MPI-decomposed) [`UniformMesh`].
///
/// Each rank accumulates the weighted contribution from its own interior cells;
/// under MPI, summing the partial `GasStateAtPoint` contributions across ranks
/// (for each point ID) yields the exact global interpolated state.
pub fn interpolate_gas_to_points_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    cfg: PorosityConfig,
) -> Vec<GasStateAtPoint> {
    let mut out = Vec::with_capacity(points.len());
    interpolate_gas_to_points_global_into(mesh, global, state, porosity, eos, points, cfg, &mut out);
    out
}

/// Allocation-free variant of [`interpolate_gas_to_points_global`] that reuses
/// `out`'s buffer capacity across coupling steps.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_gas_to_points_global_into(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    cfg: PorosityConfig,
    out: &mut Vec<GasStateAtPoint>,
) {
    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    out.clear();
    out.reserve(points.len());
    for p in points {
        let sx = axis_stencil(
            p.pos[0],
            global.bounds_lo[0],
            global.bounds_hi[0],
            global.dims[0],
            cfg.wrap.periodic[0],
            cfg.kernel,
        );
        let sy = axis_stencil(
            p.pos[1],
            global.bounds_lo[1],
            global.bounds_hi[1],
            global.dims[1],
            cfg.wrap.periodic[1],
            cfg.kernel,
        );
        let sz = axis_stencil(
            p.pos[2],
            global.bounds_lo[2],
            global.bounds_hi[2],
            global.dims[2],
            cfg.wrap.periodic[2],
            cfg.kernel,
        );

        let mut g = GasStateAtPoint::default();
        for &(gi, wx) in sx.as_slice() {
            if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                continue;
            }
            let li = gi - offset[0];
            for &(gj, wy) in sy.as_slice() {
                if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                    continue;
                }
                let lj = gj - offset[1];
                let wxy = wx * wy;
                for &(gk, wz) in sz.as_slice() {
                    if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                        continue;
                    }
                    let lk = gk - offset[2];
                    let w = wxy * wz;
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    let eps = porosity.eps[c];
                    let u_intr = state.u[c] * (1.0 / eps);
                    let prim = eos.cons_to_prim(&u_intr);
                    let gp = cell_pressure_gradient(mesh, state, porosity, eos, li, lj, lk);

                    g.rho += w * prim.rho;
                    g.vel[0] += w * prim.u;
                    g.vel[1] += w * prim.v;
                    g.vel[2] += w * prim.w;
                    g.p += w * prim.p;
                    g.temp += w * prim.t;
                    g.eps += w * eps;
                    g.grad_p[0] += w * gp[0];
                    g.grad_p[1] += w * gp[1];
                    g.grad_p[2] += w * gp[2];
                }
            }
        }
        out.push(g);
    }
}
