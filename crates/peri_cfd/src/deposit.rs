//! Conservative solid volume-fraction deposition from peridynamic (PD) material
//! points onto a finite-volume CFD mesh.
//!
//! Each PD point carries a physical solid volume `V_p` \[m³\] (from `PeriAtom.volume`).
//! The deposition operator assigns weights `w_{p,c} >= 0` to a local cell stencil
//! such that `Σ_c w_{p,c} = 1` identically — including at periodic and
//! non-periodic domain boundaries and across MPI rank decompositions — so that
//!
//! ```text
//!   Σ_c (φ_c V_c) = Σ_c (Σ_p w_{p,c} V_p) = Σ_p V_p (Σ_c w_{p,c}) = Σ_p V_p
//! ```
//!
//! holds to floating-point round-off, even as the solid deforms and points cross
//! cell or rank boundaries.
//!
//! The exact same stencil weights are reused by [`crate::interp`] to interpolate
//! gas state back to points, making the deposition and interpolation operators
//! discrete adjoints.

use field_core::{extent_offset, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig, Vec3};
use soil_core::{BoundaryType, Domain};

/// Kinematics and solid volume of one PD material point crossing the
/// PD → CFD seam.
///
/// Deliberately POD and independent of SOIL's internal storage so the CFD tier
/// never depends on particle-store layout.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PeriPoint {
    /// Stable point identifier across migration and repartitioning.
    pub id: u64,
    /// Current world-space position \[m\].
    pub pos: Vec3,
    /// Current world-space velocity [m/s].
    pub vel: Vec3,
    /// Solid material volume represented by this PD point \[m³\].
    pub volume: f64,
}

/// Set of PD points exported across the PD → CFD seam each coupling step.
#[derive(Clone, Debug, Default)]
pub struct PeriPointSet {
    /// Exported peridynamic points.
    pub points: Vec<PeriPoint>,
}

/// Spatial kernel for depositing solid volume onto cells and interpolating gas
/// state back to PD points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepositionKernel {
    /// Nearest-grid-point (cell containment): 1-cell stencil with unit weight.
    NearestCell,
    /// Conservative trilinear (Cloud-In-Cell / B1 B-spline) stencil: up to 8
    /// cells with weights summing identically to `1.0`, including at periodic
    /// and non-periodic boundaries.
    #[default]
    Trilinear,
    /// Conservative C¹ quadratic B-spline (Triangular-Shaped-Cloud / B2
    /// B-spline) stencil: up to 27 cells (3 per axis) with weights summing
    /// identically to `1.0`, including at periodic and non-periodic boundaries.
    /// Continuous first derivatives eliminate cell-crossing noise and suppress
    /// beat-frequency aliasing under solid deformation.
    QuadraticBSpline,
}

/// Per-axis periodicity flags for deposition and interpolation stencils.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundaryWrap {
    /// Whether axis `[x, y, z]` wraps periodically.
    pub periodic: [bool; 3],
}

impl BoundaryWrap {
    /// Non-periodic on all three axes.
    pub const NONE: Self = Self {
        periodic: [false, false, false],
    };

    /// Periodic on all three axes.
    pub const ALL: Self = Self {
        periodic: [true, true, true],
    };

    /// Periodic on x only (useful for 1-D periodic sweeps).
    pub const PERIODIC_X: Self = Self {
        periodic: [true, false, false],
    };
}

/// Configuration for volume-fraction deposition and adjoint gas interpolation.
#[derive(Clone, Copy, Debug)]
pub struct PorosityConfig {
    /// Deposition / interpolation kernel.
    pub kernel: DepositionKernel,
    /// Per-axis periodicity for stencils.
    pub wrap: BoundaryWrap,
    /// Lower floor on gas void fraction `ε = 1 - φ` for numerical safety.
    pub eps_min: f64,
}

impl Default for PorosityConfig {
    fn default() -> Self {
        Self {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        }
    }
}

/// Per-cell porosity and solid volume-fraction field registered on
/// [`field_core::FieldRegistry`].
///
/// Both `eps` (gas void fraction) and `phi` (solid volume fraction) are marked
/// `#[forward]` so `field_core` halo exchanges and periodic wraps populate ghost
/// cells automatically.
#[derive(field_core::FieldData, Default)]
pub struct PorosityField {
    /// Gas void fraction `ε = 1 - φ`, clamped to `[eps_min, 1.0]`.
    #[forward]
    pub eps: Vec<f64>,
    /// Solid volume fraction `φ = V_solid / V_cell` (unclamped physical ratio
    /// before applying the `eps_min` floor to `eps`).
    #[forward]
    pub phi: Vec<f64>,
    /// Deposited solid volume `Σ_p w_{p,c} V_p` in each cell \[m³\].
    pub solid_vol: Vec<f64>,
    /// Time rate of change of gas void fraction `∂ε/∂t` [1/s] in each cell.
    /// Zero for stationary porous solids; populated by [`Self::update_deps_dt`]
    /// or [`Self::set_prescribed_with_rate`] when the porous solid deforms.
    pub deps_dt: Vec<f64>,
}

impl PorosityField {
    /// Initialize every cell to pure gas (`ε = 1`, `φ = 0`, `solid_vol = 0`,
    /// `deps_dt = 0`). Reuses existing vector capacities (allocation-free after
    /// the first call).
    pub fn reset_pure_gas(&mut self, n_cells: usize) {
        self.eps.resize(n_cells, 1.0);
        self.phi.resize(n_cells, 0.0);
        self.solid_vol.resize(n_cells, 0.0);
        self.deps_dt.resize(n_cells, 0.0);
        self.eps.fill(1.0);
        self.phi.fill(0.0);
        self.solid_vol.fill(0.0);
        self.deps_dt.fill(0.0);
    }

    /// Set a prescribed analytic void fraction `ε(x)` on all cells (including
    /// ghosts, evaluated at each cell centroid) with `∂ε/∂t = 0`. Useful for
    /// free-stream and stationary MMS verification gates.
    pub fn set_prescribed<M: FvMesh>(&mut self, mesh: &M, eps_fn: impl Fn(Vec3) -> f64) {
        let n = mesh.n_cells_total();
        self.reset_pure_gas(n);
        for c in 0..n {
            let e = eps_fn(mesh.cell_centroid(c));
            self.eps[c] = e;
            self.phi[c] = 1.0 - e;
            self.solid_vol[c] = (1.0 - e) * mesh.cell_volume(c);
        }
    }

    /// Set prescribed analytic void fraction `ε(x)` and rate `∂ε/∂t(x)` on all
    /// cells (evaluated at each cell centroid). Reuses existing vector
    /// capacities (allocation-free after the first call).
    pub fn set_prescribed_with_rate<M: FvMesh>(
        &mut self,
        mesh: &M,
        eps_fn: impl Fn(Vec3) -> f64,
        deps_dt_fn: impl Fn(Vec3) -> f64,
    ) {
        let n = mesh.n_cells_total();
        self.eps.resize(n, 1.0);
        self.phi.resize(n, 0.0);
        self.solid_vol.resize(n, 0.0);
        self.deps_dt.resize(n, 0.0);
        for c in 0..n {
            let xc = mesh.cell_centroid(c);
            let e = eps_fn(xc);
            self.eps[c] = e;
            self.phi[c] = 1.0 - e;
            self.solid_vol[c] = (1.0 - e) * mesh.cell_volume(c);
            self.deps_dt[c] = deps_dt_fn(xc);
        }
    }

    /// Populate `deps_dt` from a previous void-fraction snapshot via backward
    /// difference `(eps[c] - eps_prev[c]) / dt`. Allocation-free after first
    /// resize; sets `deps_dt = 0` when `dt <= 0.0` or `eps_prev.len() < eps.len()`.
    pub fn update_deps_dt(&mut self, eps_prev: &[f64], dt: f64) {
        let n = self.eps.len();
        self.deps_dt.resize(n, 0.0);
        if dt <= 0.0 || eps_prev.len() < n {
            self.deps_dt.fill(0.0);
            return;
        }
        let inv_dt = 1.0 / dt;
        for (dst, (&eps_cur, &eps_p)) in self
            .deps_dt
            .iter_mut()
            .zip(self.eps.iter().zip(eps_prev.iter()))
            .take(n)
        {
            *dst = (eps_cur - eps_p) * inv_dt;
        }
    }
}

/// Global grid metadata used for MPI-consistent stencil indexing on both
/// uniform and axis-stretched ([`UniformMeshConfig::x_edges`] /
/// [`UniformMeshConfig::y_edges`] / [`UniformMeshConfig::z_edges`]) Cartesian
/// meshes.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalUniformGrid {
    /// Global interior cell counts `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Global domain lower corner \[m\].
    pub bounds_lo: Vec3,
    /// Global domain upper corner \[m\].
    pub bounds_hi: Vec3,
    /// Optional explicit per-axis cell-edge coordinates (`len == dims[d] + 1`)
    /// for stretched/graded axes. `None` uses the uniform fast path over
    /// `[bounds_lo[d], bounds_hi[d]]`.
    pub edges: [Option<Vec<f64>>; 3],
}

impl GlobalUniformGrid {
    /// Construct a uniform (unstretched) global grid descriptor.
    pub fn uniform(dims: [usize; 3], bounds_lo: Vec3, bounds_hi: Vec3) -> Self {
        Self {
            dims,
            bounds_lo,
            bounds_hi,
            edges: [None, None, None],
        }
    }

    /// Construct from a [`UniformMeshConfig`], preserving the full global
    /// domain bounds, cell counts, and any explicit `x_edges` / `y_edges` /
    /// `z_edges` arrays even when `UniformMesh` is MPI-decomposed.
    ///
    /// # Panics
    ///
    /// Panics if any explicit edge array has length `!= dims[d] + 1` or is not
    /// finite and strictly increasing.
    pub fn from_mesh_config(cfg: &UniformMeshConfig) -> Self {
        let dims = [cfg.nx, cfg.ny, cfg.nz];
        let edges = [
            cfg.x_edges.clone(),
            cfg.y_edges.clone(),
            cfg.z_edges.clone(),
        ];
        let mut lo = cfg.bounds_lo;
        let mut hi = cfg.bounds_hi;
        for d in 0..3 {
            if let Some(ref e) = edges[d] {
                assert_eq!(
                    e.len(),
                    dims[d] + 1,
                    "GlobalUniformGrid: axis {d} edges length ({}) must equal dims[{d}] + 1 ({})",
                    e.len(),
                    dims[d] + 1
                );
                for w in e.windows(2) {
                    assert!(
                        w[0].is_finite() && w[1].is_finite() && w[1] > w[0],
                        "GlobalUniformGrid: axis {d} edges must be finite and strictly increasing"
                    );
                }
                lo[d] = e[0];
                hi[d] = e[dims[d]];
            }
        }
        Self {
            dims,
            bounds_lo: lo,
            bounds_hi: hi,
            edges,
        }
    }

    /// Construct from a serial (undecomposed) [`UniformMesh`], automatically
    /// detecting any stretched axis and reconstructing its exact global edge
    /// array so serial convenience helpers work on graded meshes as well.
    pub fn from_serial_mesh(mesh: &UniformMesh) -> Self {
        let dims = mesh.dims();
        let ng = mesh.n_ghost();
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        let c_first = mesh.cell_centroid(mesh.idx_raw(ng, ng, ng));
        let c_last = mesh.cell_centroid(mesh.idx_raw(
            dims[0] - 1 + ng,
            dims[1] - 1 + ng,
            dims[2] - 1 + ng,
        ));
        let mut edges: [Option<Vec<f64>>; 3] = [None, None, None];
        for d in 0..3 {
            let h0 = mesh.spacing(d, 0);
            let h1 = mesh.spacing(d, dims[d] - 1);
            lo[d] = c_first[d] - 0.5 * h0;
            hi[d] = c_last[d] + 0.5 * h1;
            let tol = 1e-12 * h0.abs().max(1.0);
            let is_stretched = (1..dims[d]).any(|i| (mesh.spacing(d, i) - h0).abs() > tol);
            if is_stretched {
                let mut e = Vec::with_capacity(dims[d] + 1);
                e.push(lo[d]);
                for i in 0..dims[d] {
                    let idx = match d {
                        0 => mesh.idx_raw(i + ng, ng, ng),
                        1 => mesh.idx_raw(ng, i + ng, ng),
                        _ => mesh.idx_raw(ng, ng, i + ng),
                    };
                    let ci = mesh.cell_centroid(idx)[d];
                    let hi_cell = mesh.spacing(d, i);
                    e.push(ci + 0.5 * hi_cell);
                }
                hi[d] = e[dims[d]];
                edges[d] = Some(e);
            }
        }
        Self {
            dims,
            bounds_lo: lo,
            bounds_hi: hi,
            edges,
        }
    }

    /// Whether any axis carries an explicit stretched edge array.
    #[inline]
    pub fn is_stretched(&self) -> bool {
        self.edges.iter().any(Option::is_some)
    }

    /// Mean cell spacing along axis `d` (`(bounds_hi[d] - bounds_lo[d]) / dims[d]`).
    /// On a uniform axis this is the exact cell width.
    #[inline]
    pub fn spacing(&self, d: usize) -> f64 {
        (self.bounds_hi[d] - self.bounds_lo[d]) / self.dims[d] as f64
    }

    /// Exact width of global cell `i` along axis `d` (handles both uniform and
    /// stretched axes).
    #[inline]
    pub fn cell_spacing(&self, d: usize, i: usize) -> f64 {
        match &self.edges[d] {
            Some(e) => e[i + 1] - e[i],
            None => self.spacing(d),
        }
    }

    /// Minimum cell spacing along axis `d` (handles both uniform and stretched
    /// axes).
    pub fn min_spacing(&self, d: usize) -> f64 {
        match &self.edges[d] {
            Some(e) => e
                .windows(2)
                .map(|w| w[1] - w[0])
                .fold(f64::INFINITY, f64::min),
            None => self.spacing(d),
        }
    }

    /// Compute the conservative 1-D stencil for coordinate `x` along axis `d`,
    /// dispatching to [`axis_stencil_stretched`] when explicit edges are
    /// present and to [`axis_stencil`] on uniform axes.
    #[inline]
    pub fn axis_stencil(
        &self,
        axis: usize,
        x: f64,
        periodic: bool,
        kernel: DepositionKernel,
    ) -> AxisStencil {
        match &self.edges[axis] {
            Some(edges) => axis_stencil_stretched(x, edges, periodic, kernel),
            None => axis_stencil(
                x,
                self.bounds_lo[axis],
                self.bounds_hi[axis],
                self.dims[axis],
                periodic,
                kernel,
            ),
        }
    }

    /// This rank's global index offset `[i0, j0, k0]` from the mesh's process grid.
    pub fn local_offset(&self, mesh: &UniformMesh) -> [usize; 3] {
        let (dims_p, coords) = mesh.process_grid();
        let (_local_dims, offset) = extent_offset(self.dims, dims_p, coords);
        offset
    }
}

/// 1-D conservative stencil along one uniform axis: 1, 2, or 3 `(index, weight)`
/// pairs with distinct cell indices whose weights sum identically to `1.0`.
#[derive(Clone, Copy, Debug)]
pub struct AxisStencil {
    /// Active entries (`len` is 1, 2, or 3).
    pub entries: [(usize, f64); 3],
    /// Number of valid entries (1, 2, or 3).
    pub len: usize,
}

impl AxisStencil {
    /// Slice of valid `(cell_index, weight)` entries.
    #[inline]
    pub fn as_slice(&self) -> &[(usize, f64)] {
        &self.entries[..self.len]
    }
}

/// Compute the conservative 1-D stencil for coordinate `x` on `[lo, hi]` with `n`
/// uniform cells.
///
/// Guarantees:
/// - Every returned index lies in `0..n` and all returned indices are distinct.
/// - Every weight lies in `[0.0, 1.0]`.
/// - The weights sum to `1.0` to floating-point round-off for all finite `x`,
///   whether `periodic` is true or false.
#[inline]
pub fn axis_stencil(
    x: f64,
    lo: f64,
    hi: f64,
    n: usize,
    periodic: bool,
    kernel: DepositionKernel,
) -> AxisStencil {
    debug_assert!(n >= 1, "axis must have at least one cell");
    if n == 1 {
        return AxisStencil {
            entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
            len: 1,
        };
    }
    let length = hi - lo;
    let dx = length / n as f64;
    match kernel {
        DepositionKernel::NearestCell => {
            let idx = if periodic {
                let wrapped = (x - lo).rem_euclid(length);
                let i = (wrapped / dx).floor() as isize;
                i.rem_euclid(n as isize) as usize
            } else {
                let i = ((x - lo) / dx).floor() as isize;
                i.clamp(0, n as isize - 1) as usize
            };
            AxisStencil {
                entries: [(idx, 1.0), (0, 0.0), (0, 0.0)],
                len: 1,
            }
        }
        DepositionKernel::Trilinear => {
            if periodic {
                let wrapped = (x - lo).rem_euclid(length);
                let s = wrapped / dx - 0.5;
                let i0_s = s.floor() as isize;
                let frac = s - i0_s as f64;
                let i0 = i0_s.rem_euclid(n as isize) as usize;
                let i1 = (i0_s + 1).rem_euclid(n as isize) as usize;
                AxisStencil {
                    entries: [(i0, 1.0 - frac), (i1, frac), (0, 0.0)],
                    len: 2,
                }
            } else {
                let s = (x - lo) / dx - 0.5;
                if s <= 0.0 {
                    AxisStencil {
                        entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
                        len: 1,
                    }
                } else if s >= (n - 1) as f64 {
                    AxisStencil {
                        entries: [(n - 1, 1.0), (0, 0.0), (0, 0.0)],
                        len: 1,
                    }
                } else {
                    let i0 = s.floor() as usize;
                    let frac = s - i0 as f64;
                    AxisStencil {
                        entries: [(i0, 1.0 - frac), (i0 + 1, frac), (0, 0.0)],
                        len: 2,
                    }
                }
            }
        }
        DepositionKernel::QuadraticBSpline => {
            if periodic {
                let wrapped = (x - lo).rem_euclid(length);
                let s = wrapped / dx - 0.5;
                let ic = (s + 0.5).floor() as isize;
                let delta = s - ic as f64;
                let a = 0.5 - delta;
                let b = 0.5 + delta;
                let w_m = 0.5 * a * a;
                let w_0 = 0.75 - delta * delta;
                let w_p = 0.5 * b * b;
                let ni = n as isize;
                let im = (ic - 1).rem_euclid(ni) as usize;
                let i0 = ic.rem_euclid(ni) as usize;
                let ip = (ic + 1).rem_euclid(ni) as usize;
                if n == 2 {
                    // For n == 2, im == ip; merge so returned indices are distinct.
                    AxisStencil {
                        entries: [(i0, w_0), (im, w_m + w_p), (0, 0.0)],
                        len: 2,
                    }
                } else {
                    AxisStencil {
                        entries: [(im, w_m), (i0, w_0), (ip, w_p)],
                        len: 3,
                    }
                }
            } else {
                let s = (x - lo) / dx - 0.5;
                let s_max = (n as f64) - 0.5;
                if s <= -0.5 {
                    AxisStencil {
                        entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
                        len: 1,
                    }
                } else if s >= s_max {
                    AxisStencil {
                        entries: [(n - 1, 1.0), (0, 0.0), (0, 0.0)],
                        len: 1,
                    }
                } else {
                    let ic = ((s + 0.5).floor() as isize).clamp(0, n as isize - 1);
                    let delta = s - ic as f64;
                    let a = 0.5 - delta;
                    let b = 0.5 + delta;
                    let w_m = 0.5 * a * a;
                    let w_0 = 0.75 - delta * delta;
                    let w_p = 0.5 * b * b;
                    let iu = ic as usize;
                    if iu == 0 {
                        // Fold out-of-domain index -1 onto cell 0 (C¹ at s = -0.5).
                        AxisStencil {
                            entries: [(0, w_m + w_0), (1, w_p), (0, 0.0)],
                            len: 2,
                        }
                    } else if iu == n - 1 {
                        // Fold out-of-domain index n onto cell n - 1 (C¹ at s = n - 0.5).
                        AxisStencil {
                            entries: [(n - 2, w_m), (n - 1, w_0 + w_p), (0, 0.0)],
                            len: 2,
                        }
                    } else {
                        AxisStencil {
                            entries: [(iu - 1, w_m), (iu, w_0), (iu + 1, w_p)],
                            len: 3,
                        }
                    }
                }
            }
        }
    }
}

/// Compute the conservative 1-D stencil for coordinate `x` on a stretched
/// (non-uniform) axis defined by strictly increasing cell edges `edges`
/// (`len == n + 1`, with cell `i` spanning `[edges[i], edges[i + 1]]` and
/// cell centroid `c_i = 0.5 * (edges[i] + edges[i + 1])`).
///
/// Guarantees for all finite `x` and any strictly increasing `edges`:
/// - Every returned index lies in `0..n` and all returned indices are distinct.
/// - Every weight lies in `[0.0, 1.0]`.
/// - Partition of unity: `Σ w_k = 1.0` to floating-point round-off, whether
///   `periodic` is true or false.
/// - Linear reproduction (`Σ w_k c_{i_k} = x` identically in the interior) for
///   both [`DepositionKernel::Trilinear`] and
///   [`DepositionKernel::QuadraticBSpline`] (non-uniform Cox–de Boor degree-2
///   B-spline on cell-edge knots, whose Greville abscissae are the exact cell
///   centroids `c_i` and which is `C¹` continuous across every cell edge).
/// - Allocation-free `O(log n)` binary search with zero `f64` atomics.
#[inline]
pub fn axis_stencil_stretched(
    x: f64,
    edges: &[f64],
    periodic: bool,
    kernel: DepositionKernel,
) -> AxisStencil {
    debug_assert!(edges.len() >= 2, "stretched axis must have at least one cell");
    let n = edges.len() - 1;
    if n == 1 {
        return AxisStencil {
            entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
            len: 1,
        };
    }

    let lo = edges[0];
    let hi = edges[n];
    let length = hi - lo;

    let wrap_coord = |pos: f64| -> f64 {
        let r = (pos - lo).rem_euclid(length);
        let w = lo + r;
        if w >= hi {
            lo
        } else {
            w
        }
    };

    let locate_cell = |pos: f64| -> usize {
        edges
            .partition_point(|&e| e <= pos)
            .saturating_sub(1)
            .min(n - 1)
    };

    match kernel {
        DepositionKernel::NearestCell => {
            let pos = if periodic { wrap_coord(x) } else { x };
            let idx = locate_cell(pos);
            AxisStencil {
                entries: [(idx, 1.0), (0, 0.0), (0, 0.0)],
                len: 1,
            }
        }
        DepositionKernel::Trilinear => {
            let c0 = 0.5 * (edges[0] + edges[1]);
            let cn = 0.5 * (edges[n - 1] + edges[n]);
            if periodic {
                let xw = wrap_coord(x);
                if xw < c0 {
                    let h_wrap = (c0 - lo) + (hi - cn);
                    let frac = (((xw - lo) + (hi - cn)) / h_wrap).clamp(0.0, 1.0);
                    AxisStencil {
                        entries: [(n - 1, 1.0 - frac), (0, frac), (0, 0.0)],
                        len: 2,
                    }
                } else if xw >= cn {
                    let h_wrap = (c0 - lo) + (hi - cn);
                    let frac = ((xw - cn) / h_wrap).clamp(0.0, 1.0);
                    AxisStencil {
                        entries: [(n - 1, 1.0 - frac), (0, frac), (0, 0.0)],
                        len: 2,
                    }
                } else {
                    let i = locate_cell(xw);
                    let ci = 0.5 * (edges[i] + edges[i + 1]);
                    let i0 = if xw < ci { i - 1 } else { i };
                    let c_lo = 0.5 * (edges[i0] + edges[i0 + 1]);
                    let c_hi = 0.5 * (edges[i0 + 1] + edges[i0 + 2]);
                    let frac = ((xw - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0);
                    AxisStencil {
                        entries: [(i0, 1.0 - frac), (i0 + 1, frac), (0, 0.0)],
                        len: 2,
                    }
                }
            } else if x <= c0 {
                AxisStencil {
                    entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
                    len: 1,
                }
            } else if x >= cn {
                AxisStencil {
                    entries: [(n - 1, 1.0), (0, 0.0), (0, 0.0)],
                    len: 1,
                }
            } else {
                let i = locate_cell(x);
                let ci = 0.5 * (edges[i] + edges[i + 1]);
                let i0 = if x < ci { i - 1 } else { i };
                let c_lo = 0.5 * (edges[i0] + edges[i0 + 1]);
                let c_hi = 0.5 * (edges[i0 + 1] + edges[i0 + 2]);
                let frac = ((x - c_lo) / (c_hi - c_lo)).clamp(0.0, 1.0);
                AxisStencil {
                    entries: [(i0, 1.0 - frac), (i0 + 1, frac), (0, 0.0)],
                    len: 2,
                }
            }
        }
        DepositionKernel::QuadraticBSpline => {
            if periodic {
                let xw = wrap_coord(x);
                let i = locate_cell(xw);
                let im = if i == 0 { n - 1 } else { i - 1 };
                let ip = if i + 1 == n { 0 } else { i + 1 };
                let h_m = edges[im + 1] - edges[im];
                let h_i = edges[i + 1] - edges[i];
                let h_p = edges[ip + 1] - edges[ip];
                let u = (xw - edges[i]).clamp(0.0, h_i);
                let v = h_i - u;
                let w_m = (v * v) / (h_i * (h_m + h_i));
                let w_p = (u * u) / (h_i * (h_i + h_p));
                let w_0 = ((h_m + u) * v) / (h_i * (h_m + h_i))
                    + ((h_p + v) * u) / (h_i * (h_i + h_p));
                if n == 2 {
                    AxisStencil {
                        entries: [(i, w_0), (im, w_m + w_p), (0, 0.0)],
                        len: 2,
                    }
                } else {
                    AxisStencil {
                        entries: [(im, w_m), (i, w_0), (ip, w_p)],
                        len: 3,
                    }
                }
            } else if x <= lo {
                AxisStencil {
                    entries: [(0, 1.0), (0, 0.0), (0, 0.0)],
                    len: 1,
                }
            } else if x >= hi {
                AxisStencil {
                    entries: [(n - 1, 1.0), (0, 0.0), (0, 0.0)],
                    len: 1,
                }
            } else {
                let i = locate_cell(x);
                let h_i = edges[i + 1] - edges[i];
                let h_m = if i == 0 {
                    h_i
                } else {
                    edges[i] - edges[i - 1]
                };
                let h_p = if i + 1 == n {
                    h_i
                } else {
                    edges[i + 2] - edges[i + 1]
                };
                let u = (x - edges[i]).clamp(0.0, h_i);
                let v = h_i - u;
                let w_m = (v * v) / (h_i * (h_m + h_i));
                let w_p = (u * u) / (h_i * (h_i + h_p));
                let w_0 = ((h_m + u) * v) / (h_i * (h_m + h_i))
                    + ((h_p + v) * u) / (h_i * (h_i + h_p));
                if i == 0 {
                    // Fold out-of-domain index -1 onto cell 0 (C¹ at x = lo).
                    AxisStencil {
                        entries: [(0, w_m + w_0), (1, w_p), (0, 0.0)],
                        len: 2,
                    }
                } else if i == n - 1 {
                    // Fold out-of-domain index n onto cell n - 1 (C¹ at x = hi).
                    AxisStencil {
                        entries: [(n - 2, w_m), (n - 1, w_0 + w_p), (0, 0.0)],
                        len: 2,
                    }
                } else {
                    AxisStencil {
                        entries: [(i - 1, w_m), (i, w_0), (i + 1, w_p)],
                        len: 3,
                    }
                }
            }
        }
    }
}

/// Summary returned by a deposition pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct DepositionStats {
    /// Total solid volume summed over all local cells `Σ_{c local} φ_c V_c` \[m³\].
    pub deposited_volume_local: f64,
    /// Number of local cells where `1 - φ < eps_min` triggered clamping of `eps`.
    pub clamped_cells: usize,
    /// Maximum local solid volume fraction `max_c φ_c`.
    pub max_phi: f64,
    /// Minimum local gas void fraction `min_c ε_c`.
    pub min_eps: f64,
}

/// Deposit PD point volumes conservatively onto a serial (undecomposed)
/// [`UniformMesh`].
pub fn deposit_solid_fraction(
    mesh: &UniformMesh,
    points: &[PeriPoint],
    porosity: &mut PorosityField,
    cfg: PorosityConfig,
) -> DepositionStats {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_solid_fraction_global(mesh, &global, points, porosity, cfg)
}

/// Deposit PD point volumes conservatively onto a (possibly MPI-decomposed)
/// [`UniformMesh`] using global grid coordinates.
///
/// Each rank accumulates only the stencil entries `(gi, gj, gk)` that fall
/// within its owned global index box `[offset .. offset + local_dims)`. Because
/// every global cell index belongs to a unique rank, summing
/// `deposited_volume_local` across all ranks equals `Σ_p V_p` to machine
/// round-off, regardless of decomposition or point motion across rank edges.
pub fn deposit_solid_fraction_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    points: &[PeriPoint],
    porosity: &mut PorosityField,
    cfg: PorosityConfig,
) -> DepositionStats {
    let n_total = mesh.n_cells_total();
    porosity.reset_pure_gas(n_total);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    for p in points {
        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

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
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    porosity.solid_vol[c] += p.volume * (wxy * wz);
                }
            }
        }
    }

    let mut stats = DepositionStats {
        deposited_volume_local: 0.0,
        clamped_cells: 0,
        max_phi: 0.0,
        min_eps: 1.0,
    };

    // Neumaier compensated sum so large point clouds conserve volume to ~1 ULP.
    let mut vol_sum = 0.0f64;
    let mut vol_comp = 0.0f64;

    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vc = mesh.cell_volume(c);
                let phi = porosity.solid_vol[c] / vc;
                let raw_eps = 1.0 - phi;
                if raw_eps < cfg.eps_min {
                    stats.clamped_cells += 1;
                }
                let eps = raw_eps.clamp(cfg.eps_min, 1.0);
                porosity.phi[c] = phi;
                porosity.eps[c] = eps;
                let term = phi * vc;
                let t = vol_sum + term;
                if vol_sum.abs() >= term.abs() {
                    vol_comp += (vol_sum - t) + term;
                } else {
                    vol_comp += (term - t) + vol_sum;
                }
                vol_sum = t;
                if phi > stats.max_phi {
                    stats.max_phi = phi;
                }
                if eps < stats.min_eps {
                    stats.min_eps = eps;
                }
            }
        }
    }
    stats.deposited_volume_local = vol_sum + vol_comp;

    stats
}

/// Allocation-free Structure-of-Arrays (SoA) solid-volume deposition onto a
/// serial (undecomposed) [`UniformMesh`] (uniform or stretched), with zero
/// `f64` atomics.
#[allow(clippy::too_many_arguments)]
pub fn deposit_solid_fraction_soa(
    mesh: &UniformMesh,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    volumes: &[f64],
    porosity: &mut PorosityField,
    cfg: PorosityConfig,
) -> DepositionStats {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_solid_fraction_soa_global(mesh, &global, px, py, pz, volumes, porosity, cfg)
}

/// Allocation-free Structure-of-Arrays (SoA) solid-volume deposition onto a
/// (possibly MPI-decomposed, uniform or stretched) [`UniformMesh`], with zero
/// per-step heap allocations once `porosity` is sized and zero `f64` atomics.
///
/// Produces bit-identical results to [`deposit_solid_fraction_global`] when
/// given the same point coordinates and volumes in the same order.
#[allow(clippy::too_many_arguments)]
pub fn deposit_solid_fraction_soa_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    volumes: &[f64],
    porosity: &mut PorosityField,
    cfg: PorosityConfig,
) -> DepositionStats {
    let n_pts = volumes.len();
    assert_eq!(px.len(), n_pts, "px length must match volumes length");
    assert_eq!(py.len(), n_pts, "py length must match volumes length");
    assert_eq!(pz.len(), n_pts, "pz length must match volumes length");

    let n_total = mesh.n_cells_total();
    porosity.reset_pure_gas(n_total);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    for p in 0..n_pts {
        let sx = global.axis_stencil(0, px[p], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, py[p], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, pz[p], cfg.wrap.periodic[2], cfg.kernel);
        let vp = volumes[p];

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
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    porosity.solid_vol[c] += vp * (wxy * wz);
                }
            }
        }
    }

    let mut stats = DepositionStats {
        deposited_volume_local: 0.0,
        clamped_cells: 0,
        max_phi: 0.0,
        min_eps: 1.0,
    };

    let mut vol_sum = 0.0f64;
    let mut vol_comp = 0.0f64;

    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vc = mesh.cell_volume(c);
                let phi = porosity.solid_vol[c] / vc;
                let raw_eps = 1.0 - phi;
                if raw_eps < cfg.eps_min {
                    stats.clamped_cells += 1;
                }
                let eps = raw_eps.clamp(cfg.eps_min, 1.0);
                porosity.phi[c] = phi;
                porosity.eps[c] = eps;
                let term = phi * vc;
                let t = vol_sum + term;
                if vol_sum.abs() >= term.abs() {
                    vol_comp += (vol_sum - t) + term;
                } else {
                    vol_comp += (term - t) + vol_sum;
                }
                vol_sum = t;
                if phi > stats.max_phi {
                    stats.max_phi = phi;
                }
                if eps < stats.min_eps {
                    stats.min_eps = eps;
                }
            }
        }
    }
    stats.deposited_volume_local = vol_sum + vol_comp;

    stats
}

/// Total solid volume stored on owned cells of `mesh`: `Σ_{c local} φ_c V_c`.
pub fn total_solid_volume<M: FvMesh>(mesh: &M, porosity: &PorosityField) -> f64 {
    let mut sum = 0.0;
    for (c, &phi) in porosity.phi.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            sum += phi * mesh.cell_volume(c);
        }
    }
    sum
}

/// Relative volume conservation error `|V_deposited - V_points| / max(V_points, 1e-30)`.
pub fn relative_volume_error(deposited_volume: f64, point_volume: f64) -> f64 {
    (deposited_volume - point_volume).abs() / point_volume.abs().max(1e-30)
}

/// Deposit a per-particle extensive scalar (e.g. surface area `A_f` \[m²\]) conservatively onto a
/// serial [`UniformMesh`], writing cell density `S_v = (1/V_c) Σ_p w_{p,c} q_p` into `out_density`
/// and returning the Neumaier-compensated local integral `Σ_{c local} S_{v,c} V_c`.
pub fn deposit_extensive_scalar(
    mesh: &UniformMesh,
    points: &[PeriPoint],
    values: &[f64],
    out_density: &mut Vec<f64>,
    cfg: PorosityConfig,
) -> f64 {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_extensive_scalar_global(mesh, &global, points, values, out_density, cfg)
}

/// Deposit a per-particle extensive scalar conservatively onto a (possibly MPI-decomposed)
/// [`UniformMesh`] using global grid coordinates, returning the local conserved integral.
///
/// # Panics
///
/// Panics if `values.len() != points.len()`.
pub fn deposit_extensive_scalar_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    points: &[PeriPoint],
    values: &[f64],
    out_density: &mut Vec<f64>,
    cfg: PorosityConfig,
) -> f64 {
    assert_eq!(
        values.len(),
        points.len(),
        "values length must match points length"
    );

    let n_total = mesh.n_cells_total();
    out_density.resize(n_total, 0.0);
    out_density.fill(0.0);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    for (p, &val) in points.iter().zip(values.iter()) {
        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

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
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    out_density[c] += val * (wxy * wz);
                }
            }
        }
    }

    let mut total_sum = 0.0f64;
    let mut total_comp = 0.0f64;

    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vc = mesh.cell_volume(c);
                let density = out_density[c] / vc;
                out_density[c] = density;
                let term = density * vc;
                let t = total_sum + term;
                if total_sum.abs() >= term.abs() {
                    total_comp += (total_sum - t) + term;
                } else {
                    total_comp += (term - t) + total_sum;
                }
                total_sum = t;
            }
        }
    }

    total_sum + total_comp
}

/// Allocation-free SoA extensive-scalar deposition onto a serial [`UniformMesh`].
#[allow(clippy::too_many_arguments)]
pub fn deposit_extensive_scalar_soa(
    mesh: &UniformMesh,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    values: &[f64],
    out_density: &mut Vec<f64>,
    cfg: PorosityConfig,
) -> f64 {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_extensive_scalar_soa_global(mesh, &global, px, py, pz, values, out_density, cfg)
}

/// Allocation-free SoA extensive-scalar deposition onto a (possibly MPI-decomposed)
/// [`UniformMesh`], returning the Neumaier-compensated local conserved integral.
///
/// # Panics
///
/// Panics if `px`, `py`, `pz`, and `values` do not all have the same length.
#[allow(clippy::too_many_arguments)]
pub fn deposit_extensive_scalar_soa_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    px: &[f64],
    py: &[f64],
    pz: &[f64],
    values: &[f64],
    out_density: &mut Vec<f64>,
    cfg: PorosityConfig,
) -> f64 {
    let n_pts = values.len();
    assert_eq!(px.len(), n_pts, "px length must match values length");
    assert_eq!(py.len(), n_pts, "py length must match values length");
    assert_eq!(pz.len(), n_pts, "pz length must match values length");

    let n_total = mesh.n_cells_total();
    out_density.resize(n_total, 0.0);
    out_density.fill(0.0);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    for p in 0..n_pts {
        let sx = global.axis_stencil(0, px[p], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, py[p], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, pz[p], cfg.wrap.periodic[2], cfg.kernel);
        let val = values[p];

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
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    out_density[c] += val * (wxy * wz);
                }
            }
        }
    }

    let mut total_sum = 0.0f64;
    let mut total_comp = 0.0f64;

    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vc = mesh.cell_volume(c);
                let density = out_density[c] / vc;
                out_density[c] = density;
                let term = density * vc;
                let t = total_sum + term;
                if total_sum.abs() >= term.abs() {
                    total_comp += (total_sum - t) + term;
                } else {
                    total_comp += (term - t) + total_sum;
                }
                total_sum = t;
            }
        }
    }

    total_sum + total_comp
}

/// Effective cylindrical diameter `d_f = 4 φ / S_v` \[m\] from solid volume fraction `φ` and
/// specific surface area `S_v` [m²/m³]; returns `None` if either input is non-positive or non-finite.
#[inline]
pub fn effective_cylinder_diameter(phi: f64, s_v: f64) -> Option<f64> {
    if !phi.is_finite() || !s_v.is_finite() || phi <= 0.0 || s_v <= 0.0 {
        return None;
    }
    let d = 4.0 * phi / s_v;
    if d.is_finite() && d > 0.0 {
        Some(d)
    } else {
        None
    }
}

/// Build a standard 2-ghost [`UniformMeshConfig`] spanning `[0, hi]`.
pub fn make_mesh_cfg(nx: usize, ny: usize, nz: usize, hi: Vec3) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: hi,
        ..Default::default()
    }
}

/// Build a uniform cell-centered `n[0] × n[1] × n[2]` block of [`PeriPoint`]s
/// spanning `[lo, hi]` with total solid volume `target_phi * block_volume`.
pub fn make_block_points(lo: Vec3, hi: Vec3, n: [usize; 3], target_phi: f64) -> Vec<PeriPoint> {
    let total_block_vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    let count = n[0] * n[1] * n[2];
    let vp = target_phi * total_block_vol / count as f64;
    let dx = [
        (hi[0] - lo[0]) / n[0] as f64,
        (hi[1] - lo[1]) / n[1] as f64,
        (hi[2] - lo[2]) / n[2] as f64,
    ];
    let mut pts = Vec::with_capacity(count);
    let mut id = 1u64;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        lo[0] + (i as f64 + 0.5) * dx[0],
                        lo[1] + (j as f64 + 0.5) * dx[1],
                        lo[2] + (k as f64 + 0.5) * dx[2],
                    ],
                    vel: [0.0, 0.0, 0.0],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    pts
}

/// Build a box [`Domain`] spanning `[lo, hi]` with per-axis periodicity.
pub fn make_box_domain(lo: Vec3, hi: Vec3, periodic: [bool; 3]) -> Domain {
    let bt = |is_p| {
        if is_p {
            BoundaryType::Periodic
        } else {
            BoundaryType::Fixed
        }
    };
    Domain {
        boundaries_low: lo,
        boundaries_high: hi,
        size: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]],
        boundary_type: [bt(periodic[0]), bt(periodic[1]), bt(periodic[2])],
        ..Default::default()
    }
}

/// Build a 1-D slab [`Domain`] spanning `[0, length_x] × [0, 1] × [0, 1]` with
/// fixed `x` boundaries and periodic `y`/`z` boundaries.
pub fn make_slab_domain(length_x: f64) -> Domain {
    make_box_domain([0.0, 0.0, 0.0], [length_x, 1.0, 1.0], [false, true, true])
}

#[cfg(test)]
mod builder_tests {
    use super::*;

    #[test]
    fn slab_and_block_builders_preserve_volume_and_bounds() {
        let cfg = make_mesh_cfg(8, 4, 2, [0.8, 0.4, 0.2]);
        assert_eq!((cfg.nx, cfg.ny, cfg.nz, cfg.ng), (8, 4, 2, 2));
        assert_eq!(cfg.bounds_hi, [0.8, 0.4, 0.2]);

        let pts = make_block_points([0.1, 0.0, 0.0], [0.5, 0.4, 0.2], [4, 2, 2], 0.25);
        assert_eq!(pts.len(), 16);
        let v_sum: f64 = pts.iter().map(|p| p.volume).sum();
        let expected = 0.25 * 0.4 * 0.4 * 0.2;
        assert!((v_sum - expected).abs() < 1e-15);

        let dom = make_slab_domain(0.24);
        assert_eq!(dom.boundaries_high, [0.24, 1.0, 1.0]);
        assert_eq!(
            dom.boundary_type,
            [
                BoundaryType::Fixed,
                BoundaryType::Periodic,
                BoundaryType::Periodic
            ]
        );
    }
}
