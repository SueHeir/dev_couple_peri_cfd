//! Read-only export of the CFD face heat flux across a porous-fraction
//! interface, attributed to individual PD points.
//!
//! ## What is exported
//!
//! A face is a **porous-fraction interface face** when it separates two cells
//! on opposite sides of the solid-fraction isosurface `φ = φ_th`
//! (`(φ_lo >= φ_th) != (φ_hi >= φ_th)`). For every such interior face the
//! exporter re-evaluates, from the current conserved state and with exactly the
//! same face formulas the flux operators use, the energy rate \[W\] crossing the
//! face **into the solid-side cell**, split into three columns:
//!
//! - `cond` — Fourier conduction `-q·n A` from
//!   [`crate::viscous_porous`] (including the `InterfaceAwareSubcell` /
//!   `FaceEps` / `InterfaceAware` face weighting actually configured in
//!   [`VolumeAveragedViscousConfig`]);
//! - `work` — viscous shear work `(τ·u_f)·n A` from the same face evaluation;
//! - `conv` — inviscid (convective) total-energy flux `F_ρE·n A` with the
//!   first-order face evaluation of
//!   [`crate::euler_porous::volume_averaged_flux_system`]. On faces straddling
//!   `VolumeAveragedConfig::impermeable_phi_threshold` the operator seals
//!   `F_ρE = 0`, and so does the export.
//!
//! The rate is attributed to the solid-side cell `c` and then distributed to
//! every PD point `p` whose deposition stencil touches `c` with the seam's
//! conservative deposition share
//!
//! ```text
//!   s_{p,c} = V_p w_{p,c} / D_c,      D_c = Σ_q V_q w_{q,c}
//! ```
//!
//! (`w_{p,c}` is the tensor-product deposition weight of
//! [`GlobalUniformGrid::axis_stencil`], the one
//! [`crate::deposit::deposit_solid_fraction_global`] uses), so
//! `Σ_p s_{p,c} = 1` and `Σ_p Q_p = Σ_faces Q_f` to round-off. A solid-side
//! cell with `D_c = 0` (porosity prescribed without points) cannot be
//! attributed; its rate is reported in `total_unattributed` instead of being
//! dropped silently.
//!
//! ## Layout and cost
//!
//! [`InterfaceFaceFlux`] is a Structure-of-Arrays resource with private
//! columns behind read-only slice accessors. Every column and scratch buffer is
//! sized once and reused, so evaluation is allocation-free after the first
//! call (the MPI backend may still allocate inside its own send/recv). There
//! are no `f64` atomics and no per-point maps: the per-point gather is an
//! i-centric loop in which each point writes only its own slot.
//!
//! ## MPI
//!
//! Under `--features mpi-routing`, each rank evaluates the faces whose
//! solid-side cell it owns (so each interface face is counted exactly once),
//! computes `D_c` on its owned cells from the routed points of
//! [`crate::seam::MpiCouplingBuffers`] (all points whose stencil overlaps the
//! rank), forms per-routed-point partials, and folds them back to the owning
//! PD rank with [`crate::seam::MpiCouplingBuffers::reverse_reduce_f64`] in
//! deterministic CFD-rank order. Per-point results are therefore
//! decomposition-invariant to round-off.
//!
//! ## Timing
//!
//! [`InterfaceFaceFluxPlugin`] evaluates once per step in
//! `MeshScheduleSet::PreFlux` on `RkStage::First`, i.e. on the state at `t^n`
//! after halo and boundary fill. It is the instantaneous first-stage face flux,
//! not the RK-weighted step average.

use std::marker::PhantomData;
use std::sync::Arc;

use cfd_eos::{Eos, EosResource, Prandtl, Viscosity};
use cfd_riemann::RiemannFlux;
use cfd_solver::{viscous_face_flux, RiemannFluxResource, RkStage, SolverState};
use cfd_state::CfdState;
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource};

use crate::deposit::{GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField};
use crate::euler_porous::VolumeAveragedConfig;
#[cfg(feature = "mpi-routing")]
use crate::seam::MpiCouplingBuffers;
use crate::viscous_porous::{
    face_diffusive_weight_projected, face_viscous_factor, volume_averaged_viscous_face_flux,
    InterfaceDiffusiveClosure, ViscousPorosityScaling, ViscousPorousSoaBuffers,
    VolumeAveragedViscousConfig,
};

/// Number of exported flux components per cell / point (`cond`, `conv`, `work`).
const NCOMP: usize = 3;

/// Configuration of [`InterfaceFaceFlux`] evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceFaceFluxConfig {
    /// Solid-fraction isosurface defining the interface (`0 < φ_th <= 1`,
    /// typically `0.5`).
    pub phi_threshold: f64,
    /// Whether to evaluate the convective (inviscid) energy flux column. When
    /// `false` (or no Riemann flux is registered) that column is zero.
    pub include_convective: bool,
}

impl Default for InterfaceFaceFluxConfig {
    fn default() -> Self {
        Self {
            phi_threshold: 0.5,
            include_convective: true,
        }
    }
}

/// Read-only SoA export of interface face heat flux, per solid-side cell and
/// per PD point. See the [module docs](self).
///
/// Sign convention: positive = energy entering the solid side (gas → solid).
#[derive(Clone, Debug, Default)]
pub struct InterfaceFaceFlux {
    cell_cond: Vec<f64>,
    cell_conv: Vec<f64>,
    cell_work: Vec<f64>,
    point_ids: Vec<u64>,
    point_cond: Vec<f64>,
    point_conv: Vec<f64>,
    point_work: Vec<f64>,
    total_face: [f64; NCOMP],
    total_point: [f64; NCOMP],
    total_unattributed: [f64; NCOMP],
    n_interface_faces: u64,
    evaluations: u64,
    // Per-step operator-configuration snapshot (see `interface_face_flux_config_system`).
    snap: Option<OperatorSnapshot>,
    // Reused scratch.
    denom: Vec<f64>,
    partial: Vec<f64>,
    owned: Vec<f64>,
    visc: ViscousPorousSoaBuffers,
}

impl InterfaceFaceFlux {
    /// Conductive rate \[W\] into each solid-side cell (`n_cells_total`, zero
    /// away from the interface and on non-owned cells).
    #[inline]
    pub fn cell_q_cond(&self) -> &[f64] {
        &self.cell_cond
    }
    /// Convective (inviscid total-energy) rate \[W\] into each solid-side cell.
    #[inline]
    pub fn cell_q_conv(&self) -> &[f64] {
        &self.cell_conv
    }
    /// Viscous shear-work rate \[W\] into each solid-side cell.
    #[inline]
    pub fn cell_q_work(&self) -> &[f64] {
        &self.cell_work
    }
    /// Stable ids of the points in the per-point columns (this rank's owned
    /// points, in the order of the local [`PeriPointSet`]).
    #[inline]
    pub fn point_ids(&self) -> &[u64] {
        &self.point_ids
    }
    /// Conductive rate \[W\] attributed to each point.
    #[inline]
    pub fn point_q_cond(&self) -> &[f64] {
        &self.point_cond
    }
    /// Convective rate \[W\] attributed to each point.
    #[inline]
    pub fn point_q_conv(&self) -> &[f64] {
        &self.point_conv
    }
    /// Viscous-work rate \[W\] attributed to each point.
    #[inline]
    pub fn point_q_work(&self) -> &[f64] {
        &self.point_work
    }
    /// Global sum over interface faces of `[cond, conv, work]` \[W\].
    #[inline]
    pub fn total_face(&self) -> [f64; 3] {
        self.total_face
    }
    /// Global sum over points of `[cond, conv, work]` \[W\].
    #[inline]
    pub fn total_point(&self) -> [f64; 3] {
        self.total_point
    }
    /// Global `[cond, conv, work]` \[W\] on solid-side cells with no deposited
    /// point volume (`D_c = 0`), which cannot be attributed to any point.
    #[inline]
    pub fn total_unattributed(&self) -> [f64; 3] {
        self.total_unattributed
    }
    /// Global number of interface faces found at the last evaluation.
    #[inline]
    pub fn n_interface_faces(&self) -> u64 {
        self.n_interface_faces
    }
    /// Number of evaluations performed so far.
    #[inline]
    pub fn evaluations(&self) -> u64 {
        self.evaluations
    }
}

/// Operator configuration captured once per step by
/// [`interface_face_flux_config_system`] (all `Copy` or `Arc`, no allocation).
#[derive(Clone)]
struct OperatorSnapshot {
    pending: bool,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
    closure: Option<InterfaceDiffusiveClosure>,
    impermeable_phi_threshold: Option<f64>,
    flux: Option<Arc<dyn RiemannFlux>>,
    por_cfg: PorosityConfig,
    cfg: InterfaceFaceFluxConfig,
}

impl std::fmt::Debug for OperatorSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OperatorSnapshot")
            .field("pending", &self.pending)
            .field("closure", &self.closure)
            .finish_non_exhaustive()
    }
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, term: f64) {
    let t = *sum + term;
    if sum.abs() >= term.abs() {
        *comp += (*sum - t) + term;
    } else {
        *comp += (term - t) + *sum;
    }
    *sum = t;
}

/// Inputs shared by the serial and MPI evaluation paths.
pub struct InterfaceFluxInputs<'a> {
    /// Local (sub)mesh.
    pub mesh: &'a UniformMesh,
    /// Global grid descriptor (use [`GlobalUniformGrid::from_serial_mesh`] in
    /// serial).
    pub global: &'a GlobalUniformGrid,
    /// Conserved CFD state with valid ghost cells.
    pub state: &'a CfdState,
    /// Void-fraction field.
    pub por: &'a PorosityField,
    /// Equation of state.
    pub eos: &'a dyn Eos,
    /// Viscosity law.
    pub visc: &'a Viscosity,
    /// Prandtl number.
    pub pr: Prandtl,
    /// Viscous face porosity scaling (used when `closure` is `None`), as in
    /// [`VolumeAveragedViscousConfig::scaling`].
    pub scaling: ViscousPorosityScaling,
    /// Viscous interface closure, as in [`VolumeAveragedViscousConfig::closure`].
    pub closure: Option<InterfaceDiffusiveClosure>,
    /// Inviscid sealing threshold, as in
    /// [`VolumeAveragedConfig::impermeable_phi_threshold`].
    pub impermeable_phi_threshold: Option<f64>,
    /// Riemann flux for the convective column (`None` → convective = 0).
    pub flux: Option<&'a dyn RiemannFlux>,
    /// Deposition configuration (kernel + periodic wrap).
    pub por_cfg: PorosityConfig,
    /// Export configuration.
    pub cfg: InterfaceFaceFluxConfig,
}

/// Evaluate all owned solid-side interface faces into the per-cell columns.
/// Returns `(local face totals, local face count)`.
fn evaluate_cells(
    inp: &InterfaceFluxInputs<'_>,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
    out: &mut InterfaceFaceFlux,
) -> ([f64; NCOMP], u64) {
    let mesh = inp.mesh;
    let por = inp.por;
    let n_tot = mesh.n_cells_total();
    out.cell_cond.resize(n_tot, 0.0);
    out.cell_conv.resize(n_tot, 0.0);
    out.cell_work.resize(n_tot, 0.0);
    out.cell_cond.fill(0.0);
    out.cell_conv.fill(0.0);
    out.cell_work.fill(0.0);

    let closure = inp.closure;
    let solid_thresh = closure.and_then(|c| c.phi_threshold());
    let b = &mut out.visc;
    b.populate_cell_states(
        mesh,
        &inp.state.u,
        por,
        inp.eos,
        inp.visc,
        inp.pr,
        solid_thresh,
    );
    b.exchange_velocity_gradients(
        mesh,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    if let Some(cl) = closure {
        b.populate_interface_geometry(mesh, por, cl);
        b.exchange_interface_geometry(
            mesh,
            #[cfg(feature = "mpi-routing")]
            comm,
        );
    }

    let phi_th = inp.cfg.phi_threshold;
    let imp_th = inp.impermeable_phi_threshold;
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = inp.global.local_offset(mesh);
    let gdims = inp.global.dims;
    let mut sums = [0.0f64; NCOMP];
    let mut comps = [0.0f64; NCOMP];
    let mut n_faces = 0u64;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                if 1.0 - por.eps[c] < phi_th {
                    continue;
                }
                let area_c_vol = mesh.cell_volume(c);
                let mut q = [0.0f64; NCOMP];
                for axis in 0..3 {
                    let area = area_c_vol / mesh.spacing(axis, interior[axis]);
                    for side in [-1isize, 1] {
                        // Physical (non-periodic) domain-boundary faces are not
                        // interface faces.
                        let g = (offset[axis] + interior[axis]) as isize + side;
                        if (g < 0 || g >= gdims[axis] as isize) && !inp.por_cfg.wrap.periodic[axis]
                        {
                            continue;
                        }
                        let mut nraw = raw;
                        nraw[axis] = (raw[axis] as isize + side) as usize;
                        let n = mesh.idx_raw(nraw[0], nraw[1], nraw[2]);
                        if 1.0 - por.eps[n] >= phi_th {
                            continue;
                        }
                        n_faces += 1;
                        // Canonical (lo, hi) ordering along +axis.
                        let (c_lo, c_hi) = if side < 0 { (n, c) } else { (c, n) };
                        let r = raw[axis];
                        let coord = b.axis_coord(axis);
                        let h = if side < 0 {
                            coord[r] - coord[r - 1]
                        } else {
                            coord[r + 1] - coord[r]
                        };
                        let s_lo = b.cell_state(c_lo);
                        let s_hi = b.cell_state(c_hi);
                        // `heat` = q·e_axis, `work` = (τ·u_f)·e_axis (both along +axis).
                        let (heat, work) = if let Some(cl) = closure {
                            let np = b.face_normal_proj(c_lo, c_hi, axis);
                            let (chi, solid_side) = face_diffusive_weight_projected(
                                por.eps[c_lo],
                                por.eps[c_hi],
                                b.adj_solid[c_lo] != 0,
                                b.adj_solid[c_hi] != 0,
                                np,
                                cl,
                            );
                            let f = volume_averaged_viscous_face_flux(
                                axis, &s_lo, &s_hi, h, chi, solid_side,
                            );
                            (f.heat, f.energy + f.heat)
                        } else {
                            let f = viscous_face_flux(axis, &s_lo, &s_hi, h);
                            let ef = face_viscous_factor(
                                por.eps[c_lo],
                                por.eps[c_hi],
                                inp.scaling,
                            );
                            (ef * f.heat, ef * (f.energy + f.heat))
                        };
                        // Convective total-energy flux along +axis.
                        let conv = match inp.flux {
                            Some(flux) if inp.cfg.include_convective => {
                                let eps_l = por.eps[c_lo];
                                let eps_r = por.eps[c_hi];
                                let sealed = imp_th.is_some_and(|t| {
                                    (1.0 - eps_l >= t) != (1.0 - eps_r >= t)
                                });
                                if sealed {
                                    0.0
                                } else {
                                    let mut nhat = [0.0; 3];
                                    nhat[axis] = 1.0;
                                    let u_l = inp.state.u[c_lo] * (1.0 / eps_l);
                                    let u_r = inp.state.u[c_hi] * (1.0 / eps_r);
                                    (flux.flux_normal(&u_l, &u_r, inp.eos, nhat)
                                        * (0.5 * (eps_l + eps_r)))
                                        .rho_e
                                }
                            }
                            _ => 0.0,
                        };
                        // Flux along +axis enters the solid cell through its lo
                        // face and leaves through its hi face. Conduction enters
                        // as +q, work as -(τ·u) (energy flux is q - τ·u).
                        let sgn = if side < 0 { 1.0 } else { -1.0 };
                        q[0] += sgn * heat * area;
                        q[1] += sgn * conv * area;
                        q[2] -= sgn * work * area;
                    }
                }
                out.cell_cond[c] = q[0];
                out.cell_conv[c] = q[1];
                out.cell_work[c] = q[2];
                for m in 0..NCOMP {
                    neumaier_add(&mut sums[m], &mut comps[m], q[m]);
                }
            }
        }
    }
    let mut tot = [0.0; NCOMP];
    for m in 0..NCOMP {
        tot[m] = sums[m] + comps[m];
    }
    (tot, n_faces)
}

/// Gather per-point partials (i-centric: each point writes only its own slot)
/// from owned cells, after building `D_c` on owned cells from the same points.
/// Returns the local unattributed `[cond, conv, work]`.
fn attribute_points(
    inp: &InterfaceFluxInputs<'_>,
    points: &[PeriPoint],
    out: &mut InterfaceFaceFlux,
) -> [f64; NCOMP] {
    let mesh = inp.mesh;
    let global = inp.global;
    let cfg = inp.por_cfg;
    let n_tot = mesh.n_cells_total();
    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    out.denom.resize(n_tot, 0.0);
    out.denom.fill(0.0);
    out.partial.resize(points.len() * NCOMP, 0.0);
    out.partial.fill(0.0);

    // Visit every owned stencil cell of point p as (cell, w_{p,c}).
    let for_stencil = |p: &PeriPoint, f: &mut dyn FnMut(usize, f64)| {
        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);
        for &(gi, wx) in sx.as_slice() {
            if gi < offset[0] || gi >= offset[0] + local_dims[0] {
                continue;
            }
            for &(gj, wy) in sy.as_slice() {
                if gj < offset[1] || gj >= offset[1] + local_dims[1] {
                    continue;
                }
                let wxy = wx * wy;
                for &(gk, wz) in sz.as_slice() {
                    if gk < offset[2] || gk >= offset[2] + local_dims[2] {
                        continue;
                    }
                    let c = mesh.idx_raw(gi - offset[0] + ng, gj - offset[1] + ng, gk - offset[2] + ng);
                    f(c, wxy * wz);
                }
            }
        }
    };

    // Pass 1: deposition denominators D_c = Σ_q V_q w_{q,c} (same products and
    // order as `deposit_solid_fraction_global`).
    {
        let denom = &mut out.denom;
        for p in points {
            let v = p.volume;
            for_stencil(p, &mut |c, w| denom[c] += v * w);
        }
    }

    // Pass 2: per-point gather of s_{p,c} Q_c.
    {
        let denom = &out.denom;
        let (cc, cv, cw) = (&out.cell_cond, &out.cell_conv, &out.cell_work);
        for (idx, p) in points.iter().enumerate() {
            let v = p.volume;
            let mut acc = [0.0f64; NCOMP];
            for_stencil(p, &mut |c, w| {
                let d = denom[c];
                if d > 0.0 && (cc[c] != 0.0 || cv[c] != 0.0 || cw[c] != 0.0) {
                    let s = v * w / d;
                    acc[0] += s * cc[c];
                    acc[1] += s * cv[c];
                    acc[2] += s * cw[c];
                }
            });
            out.partial[idx * NCOMP..(idx + 1) * NCOMP].copy_from_slice(&acc);
        }
    }

    // Unattributed: solid-side cells carrying flux but no deposited volume.
    let mut un = [0.0f64; NCOMP];
    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                if out.denom[c] <= 0.0 {
                    un[0] += out.cell_cond[c];
                    un[1] += out.cell_conv[c];
                    un[2] += out.cell_work[c];
                }
            }
        }
    }
    un
}

/// Copy owned per-point results into the public columns and return their local
/// compensated sums.
fn finish_points(out: &mut InterfaceFaceFlux, points: &[PeriPoint], use_owned: bool) -> [f64; NCOMP] {
    let n = points.len();
    out.point_ids.clear();
    out.point_ids.extend(points.iter().map(|p| p.id));
    out.point_cond.resize(n, 0.0);
    out.point_conv.resize(n, 0.0);
    out.point_work.resize(n, 0.0);
    let src: &[f64] = if use_owned { &out.owned } else { &out.partial };
    let mut sums = [0.0f64; NCOMP];
    let mut comps = [0.0f64; NCOMP];
    for k in 0..n {
        let s = &src[k * NCOMP..(k + 1) * NCOMP];
        out.point_cond[k] = s[0];
        out.point_conv[k] = s[1];
        out.point_work[k] = s[2];
        for m in 0..NCOMP {
            neumaier_add(&mut sums[m], &mut comps[m], s[m]);
        }
    }
    let mut tot = [0.0; NCOMP];
    for m in 0..NCOMP {
        tot[m] = sums[m] + comps[m];
    }
    tot
}

/// Serial evaluation: faces of the whole mesh, all `points` owned locally.
pub fn compute_interface_face_flux(
    inp: &InterfaceFluxInputs<'_>,
    points: &[PeriPoint],
    out: &mut InterfaceFaceFlux,
) {
    let (face_tot, n_faces) = evaluate_cells(
        inp,
        #[cfg(feature = "mpi-routing")]
        None,
        out,
    );
    let un = attribute_points(inp, points, out);
    let pt_tot = finish_points(out, points, false);
    out.total_face = face_tot;
    out.total_point = pt_tot;
    out.total_unattributed = un;
    out.n_interface_faces = n_faces;
    out.evaluations += 1;
}

/// MPI-routed evaluation (`feature = "mpi-routing"`): each rank evaluates the
/// faces of its owned solid-side cells, gathers partials for the points routed
/// to it and reverse-reduces them to the owning PD ranks.
///
/// `local_points` are this rank's owned points; they are (re)synced into
/// `mpi_bufs` so the routing always matches the current positions. Per-point
/// columns refer to `local_points` in order.
#[cfg(feature = "mpi-routing")]
pub fn compute_interface_face_flux_mpi(
    inp: &InterfaceFluxInputs<'_>,
    local_points: &[PeriPoint],
    comm: &dyn CommBackend,
    mpi_bufs: &mut MpiCouplingBuffers,
    out: &mut InterfaceFaceFlux,
) {
    let (face_tot, n_faces) = evaluate_cells(inp, Some(comm), out);
    mpi_bufs.configure_subdomain(inp.mesh, inp.global, inp.por_cfg);
    mpi_bufs.sync_points(comm, local_points);
    let un = attribute_points(inp, mpi_bufs.routed_points(), out);
    let n_routed = mpi_bufs.routed_point_count();
    out.owned.resize(local_points.len() * NCOMP, 0.0);
    mpi_bufs.reverse_reduce_f64(
        comm,
        NCOMP,
        &out.partial[..n_routed * NCOMP],
        &mut out.owned,
    );
    let pt_tot = finish_points(out, local_points, true);
    for m in 0..NCOMP {
        out.total_face[m] = comm.all_reduce_sum_f64(face_tot[m]);
        out.total_point[m] = comm.all_reduce_sum_f64(pt_tot[m]);
        out.total_unattributed[m] = comm.all_reduce_sum_f64(un[m]);
    }
    out.n_interface_faces = comm.all_reduce_sum_f64(n_faces as f64).round() as u64;
    out.evaluations += 1;
}

/// Plugin registering [`InterfaceFaceFlux`] and its evaluation system on a CFD
/// [`App`] (`UniformMesh`).
///
/// Requires [`PorosityField`], [`CfdState`], [`EosResource`], [`Viscosity`],
/// [`VolumeAveragedViscousConfig`], [`PorosityConfig`] and [`PeriPointSet`].
pub struct InterfaceFaceFluxPlugin<M = UniformMesh> {
    config: InterfaceFaceFluxConfig,
    _marker: PhantomData<M>,
}

impl InterfaceFaceFluxPlugin {
    /// Create the plugin with `config`.
    pub fn new(config: InterfaceFaceFluxConfig) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }
}

impl Plugin for InterfaceFaceFluxPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        app.add_resource(InterfaceFaceFlux::default());
        app.add_update_system(
            interface_face_flux_config_system.label(INTERFACE_FACE_FLUX_CONFIG_LABEL),
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            interface_face_flux_system
                .label(INTERFACE_FACE_FLUX_LABEL)
                .after(INTERFACE_FACE_FLUX_CONFIG_LABEL),
            MeshScheduleSet::PreFlux,
        );
    }
}

/// Label of [`interface_face_flux_config_system`].
pub const INTERFACE_FACE_FLUX_CONFIG_LABEL: &str = "peri_cfd::interface_face_flux_config";
/// Label of [`interface_face_flux_system`].
pub const INTERFACE_FACE_FLUX_LABEL: &str = "peri_cfd::interface_face_flux";

/// `PreFlux` system: snapshot the operator configuration that
/// [`interface_face_flux_system`] mirrors, and arm it on `RkStage::First`.
#[allow(clippy::too_many_arguments)]
pub fn interface_face_flux_config_system(
    solver: Res<SolverState>,
    prandtl: Option<Res<Prandtl>>,
    vcfg: Res<VolumeAveragedViscousConfig>,
    euler_cfg: Option<Res<VolumeAveragedConfig>>,
    flux: Option<Res<RiemannFluxResource>>,
    por_cfg: Res<PorosityConfig>,
    cfg: Res<InterfaceFaceFluxConfig>,
    mut out: ResMut<InterfaceFaceFlux>,
) {
    out.snap = Some(OperatorSnapshot {
        pending: solver.rk_stage == RkStage::First,
        pr: prandtl.as_deref().copied().unwrap_or(Prandtl::AIR),
        scaling: vcfg.scaling,
        closure: vcfg.closure,
        impermeable_phi_threshold: euler_cfg.and_then(|c| c.impermeable_phi_threshold),
        flux: flux.map(|f| Arc::clone(&f.0)),
        por_cfg: *por_cfg,
        cfg: *cfg,
    });
}

/// `PreFlux` system evaluating [`InterfaceFaceFlux`] once per step
/// (`RkStage::First`, armed by [`interface_face_flux_config_system`]).
#[cfg_attr(feature = "mpi-routing", allow(clippy::too_many_arguments))]
pub fn interface_face_flux_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    points: Res<PeriPointSet>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    #[cfg(feature = "mpi-routing")] mpi_bufs: Option<ResMut<MpiCouplingBuffers>>,
    mut out: ResMut<InterfaceFaceFlux>,
) {
    let Some(snap) = out.snap.as_mut() else {
        return;
    };
    if !snap.pending {
        return;
    }
    snap.pending = false;
    let snap = snap.clone();
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    #[cfg(feature = "mpi-routing")]
    let global = mpi_bufs
        .as_deref()
        .and_then(|b| b.global_grid.clone())
        .unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(&mesh));
    #[cfg(not(feature = "mpi-routing"))]
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let inp = InterfaceFluxInputs {
        mesh: &mesh,
        global: &global,
        state: &state,
        por: &por,
        eos: eos.0.as_ref(),
        visc: &visc,
        pr: snap.pr,
        scaling: snap.scaling,
        closure: snap.closure,
        impermeable_phi_threshold: snap.impermeable_phi_threshold,
        flux: snap.flux.as_deref(),
        por_cfg: snap.por_cfg,
        cfg: snap.cfg,
    };
    #[cfg(feature = "mpi-routing")]
    if let (Some(comm), Some(mut bufs)) = (comm, mpi_bufs) {
        if comm.0.size() > 1 {
            compute_interface_face_flux_mpi(
                &inp,
                &points.points,
                comm.0.as_ref(),
                &mut bufs,
                &mut out,
            );
            return;
        }
    }
    compute_interface_face_flux(&inp, &points.points, &mut out);
}
