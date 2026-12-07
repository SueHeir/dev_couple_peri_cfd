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
use field_core::{FvMesh, StructuredMesh, UniformMesh, Vec3};

use crate::deposit::{GlobalUniformGrid, PeriPoint, PorosityConfig, PorosityField};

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

/// Structure-of-Arrays (SoA) container for intrinsic gas state interpolated at
/// PD material points, designed for allocation-free hot loops and future device
/// portability (no per-point maps, no `f64` atomics).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InterpolatedGasSoa {
    /// Intrinsic gas density `ρ` [kg/m³].
    pub rho: Vec<f64>,
    /// Interstitial gas velocity x-component `u` [m/s].
    pub vel_x: Vec<f64>,
    /// Interstitial gas velocity y-component `v` [m/s].
    pub vel_y: Vec<f64>,
    /// Interstitial gas velocity z-component `w` [m/s].
    pub vel_z: Vec<f64>,
    /// Intrinsic gas pressure `p` \[Pa\].
    pub p: Vec<f64>,
    /// Gas temperature `T` \[K\].
    pub temp: Vec<f64>,
    /// Local gas void fraction `ε` (dimensionless).
    pub eps: Vec<f64>,
    /// Intrinsic pressure gradient x-component `∂p/∂x` [Pa/m].
    pub grad_p_x: Vec<f64>,
    /// Intrinsic pressure gradient y-component `∂p/∂y` [Pa/m].
    pub grad_p_y: Vec<f64>,
    /// Intrinsic pressure gradient z-component `∂p/∂z` [Pa/m].
    pub grad_p_z: Vec<f64>,
}

impl InterpolatedGasSoa {
    /// Resize all SoA columns to `n` and zero them, reusing existing buffer
    /// capacities (allocation-free after first call).
    pub fn resize_zero(&mut self, n: usize) {
        self.rho.resize(n, 0.0);
        self.vel_x.resize(n, 0.0);
        self.vel_y.resize(n, 0.0);
        self.vel_z.resize(n, 0.0);
        self.p.resize(n, 0.0);
        self.temp.resize(n, 0.0);
        self.eps.resize(n, 0.0);
        self.grad_p_x.resize(n, 0.0);
        self.grad_p_y.resize(n, 0.0);
        self.grad_p_z.resize(n, 0.0);
        self.rho.fill(0.0);
        self.vel_x.fill(0.0);
        self.vel_y.fill(0.0);
        self.vel_z.fill(0.0);
        self.p.fill(0.0);
        self.temp.fill(0.0);
        self.eps.fill(0.0);
        self.grad_p_x.fill(0.0);
        self.grad_p_y.fill(0.0);
        self.grad_p_z.fill(0.0);
    }

    /// Number of points stored in each SoA column.
    #[inline]
    pub fn len(&self) -> usize {
        self.rho.len()
    }

    /// Whether the SoA columns are empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rho.is_empty()
    }

    /// Read point `idx` as a [`GasStateAtPoint`].
    #[inline]
    pub fn get(&self, idx: usize) -> GasStateAtPoint {
        GasStateAtPoint {
            rho: self.rho[idx],
            vel: [self.vel_x[idx], self.vel_y[idx], self.vel_z[idx]],
            p: self.p[idx],
            temp: self.temp[idx],
            eps: self.eps[idx],
            grad_p: [self.grad_p_x[idx], self.grad_p_y[idx], self.grad_p_z[idx]],
        }
    }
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
        let c_hi = mesh.idx_raw(ir + 1, jr, kr);
        let c_lo = mesh.idx_raw(ir - 1, jr, kr);
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, c_hi);
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, c_lo);
        let dx_span = mesh.cell_centroid(c_hi)[0] - mesh.cell_centroid(c_lo)[0];
        gp[0] = (p_hi - p_lo) / dx_span;
    }
    if dims[1] > 1 {
        let c_hi = mesh.idx_raw(ir, jr + 1, kr);
        let c_lo = mesh.idx_raw(ir, jr - 1, kr);
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, c_hi);
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, c_lo);
        let dy_span = mesh.cell_centroid(c_hi)[1] - mesh.cell_centroid(c_lo)[1];
        gp[1] = (p_hi - p_lo) / dy_span;
    }
    if dims[2] > 1 {
        let c_hi = mesh.idx_raw(ir, jr, kr + 1);
        let c_lo = mesh.idx_raw(ir, jr, kr - 1);
        let p_hi = cell_intrinsic_pressure(state, porosity, eos, c_hi);
        let p_lo = cell_intrinsic_pressure(state, porosity, eos, c_lo);
        let dz_span = mesh.cell_centroid(c_hi)[2] - mesh.cell_centroid(c_lo)[2];
        gp[2] = (p_hi - p_lo) / dz_span;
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
        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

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

/// Allocation-free Structure-of-Arrays (SoA) adjoint gas interpolation on a
/// serial (undecomposed, uniform or stretched) [`UniformMesh`], with zero `f64`
/// atomics.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_gas_to_points_soa_into(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    cfg: PorosityConfig,
    out: &mut InterpolatedGasSoa,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    interpolate_gas_to_points_soa_global_into(
        mesh, &global, state, porosity, eos, px, py, pz, cfg, out,
    );
}

/// Allocation-free Structure-of-Arrays (SoA) adjoint gas interpolation on a
/// (possibly MPI-decomposed, uniform or stretched) [`UniformMesh`], with zero
/// per-step heap allocations once `out` is sized and zero `f64` atomics.
///
/// Produces bit-identical results to [`interpolate_gas_to_points_global_into`]
/// for the same point coordinates.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_gas_to_points_soa_global_into(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    cfg: PorosityConfig,
    out: &mut InterpolatedGasSoa,
) {
    let n_pts = px.len();
    assert_eq!(py.len(), n_pts, "py length must match px length");
    assert_eq!(pz.len(), n_pts, "pz length must match px length");

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    out.resize_zero(n_pts);

    for p in 0..n_pts {
        let sx = global.axis_stencil(0, px[p], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, py[p], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, pz[p], cfg.wrap.periodic[2], cfg.kernel);

        let mut rho = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        let mut vz = 0.0;
        let mut press = 0.0;
        let mut temp = 0.0;
        let mut eps_acc = 0.0;
        let mut gpx = 0.0;
        let mut gpy = 0.0;
        let mut gpz = 0.0;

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

                    rho += w * prim.rho;
                    vx += w * prim.u;
                    vy += w * prim.v;
                    vz += w * prim.w;
                    press += w * prim.p;
                    temp += w * prim.t;
                    eps_acc += w * eps;
                    gpx += w * gp[0];
                    gpy += w * gp[1];
                    gpz += w * gp[2];
                }
            }
        }

        out.rho[p] = rho;
        out.vel_x[p] = vx;
        out.vel_y[p] = vy;
        out.vel_z[p] = vz;
        out.p[p] = press;
        out.temp[p] = temp;
        out.eps[p] = eps_acc;
        out.grad_p_x[p] = gpx;
        out.grad_p_y[p] = gpy;
        out.grad_p_z[p] = gpz;
    }
}
