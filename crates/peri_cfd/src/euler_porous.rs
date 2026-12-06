//! Well-balanced volume-averaged compressible Euler solver on FIELD +
//! `dev_field_efvm`.
//!
//! ## Governing equations
//!
//! For a gas phase occupying volume fraction `ε(x) = 1 - φ(x)` (`0 < ε <= 1`)
//! in a stationary porous solid (Rung F1, zero drag/heat):
//!
//! ```text
//!   ∂(ε ρ)/∂t       + ∇·(ε ρ u)               = 0
//!   ∂(ε ρ u)/∂t     + ∇·(ε ρ u ⊗ u + ε p I)   = p ∇ε
//!   ∂(ε ρ E)/∂t     + ∇·(ε (ρ E + p) u)       = 0
//! ```
//!
//! `CfdState.u[c]` stores the volume-averaged conserved vector
//! `U_ε = (ε ρ, ε ρ u, ε ρ v, ε ρ w, ε ρ E)`. Intrinsic conserved variables
//! are `U_intr = U_ε / ε`. For an ideal gas, `p` is homogeneous of degree 1 in
//! `ConsVar`, so `U_ε.velocity() == u` and `eos.sound_speed(&U_ε) == c`,
//! allowing `cfd_solver`'s CFL and RK3/Euler integrators to run unmodified.
//!
//! ## Well-balanced treatment of `p ∇ε`
//!
//! On each face `f` separating `owner` and `other` with outward unit normal
//! `n̂_f` and area `A_f`, we define the face void fraction
//!
//! ```text
//!   ε_f = 0.5 * (ε_owner + ε_other)
//! ```
//!
//! and evaluate the volume-averaged numerical flux on the **intrinsic** states:
//!
//! ```text
//!   F_{ε,f} = ε_f * F_num(U_intr,L, U_intr,R; n̂_f)
//! ```
//!
//! The non-conservative nozzle term `p ∇ε` in cell `c` is discretized using the
//! **exact same** face void fractions `ε_f`:
//!
//! ```text
//!   (∇_h ε)_c = (1 / V_c) Σ_{f ∈ ∂c} ε_f n̂_f A_f
//!   S_nozzle,c = (0, p_c (∇_h ε)_c, 0)
//! ```
//!
//! where `p_c = eos.pressure(&(U_ε,c / ε_c))` is the cell-center intrinsic
//! pressure. For any uniform intrinsic state `(ρ_∞, u_∞, p_∞)`:
//! - Every consistent Riemann solver gives `F_num(U_∞, U_∞; n̂_f) = F_phys(U_∞)·n̂_f`.
//! - With MUSCL reconstruction performed on **intrinsic** variables `U_intr`,
//!   all slopes vanish identically so `U_L = U_R = U_∞` at every face.
//! - The pressure part of the flux divergence `-(1/V_c) Σ_f ε_f p_∞ n̂_f A_f`
//!   cancels `+p_∞ (∇_h ε)_c` **term-by-term to machine round-off** for any
//!   `ε(x)`, including sharp/discontinuous porous blocks.
//! - Whenever `u_∞ = 0` (quiescent gas) or `u_∞ · ∇_h ε = 0` (uniform flow
//!   parallel to a porous slab, or uniform `ε`), the full RHS is zero to
//!   machine precision.
//! - When `u_∞ · ∇ε ≠ 0` (flow entering a porous constriction head-on), the
//!   exact PDE is a quasi-1D variable-area nozzle with `A(x) = ε(x)` — the gas
//!   accelerates inside the block (`ε ρ u = const`) and recovers the free stream
//!   upon exit.

use std::marker::PhantomData;
use std::sync::Arc;

use cfd_boundary::{BoundaryCondition, BoundaryRegistry};
use cfd_eos::{Eos, EosResource};
use cfd_riemann::RiemannFlux;
use cfd_solver::{RiemannFluxResource, RkStage, SolverState};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CartesianMesh, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

use crate::deposit::PorosityField;

/// Configuration for the volume-averaged Euler flux operator.
#[derive(Clone, Copy, Debug)]
pub struct VolumeAveragedConfig {
    /// Whether to include the well-balanced `p ∇ε` nozzle source term.
    /// Always `true` in production; set `false` only in negative-control tests
    /// to verify that omitting `p ∇ε` breaks free-stream preservation.
    pub enable_nozzle_term: bool,
}

impl Default for VolumeAveragedConfig {
    fn default() -> Self {
        Self {
            enable_nozzle_term: true,
        }
    }
}

/// Optional manufactured-solution (MMS) source term `(x, t) -> ConsVar` added
/// to `CfdState.rhs` in `MeshScheduleSet::Source`.
pub struct MmsSourceFn(pub Arc<dyn Fn(Vec3, f64) -> ConsVar + Send + Sync>);

/// Per-cell limited slopes of **intrinsic** conserved variables `U_intr = U_ε / ε`.
#[derive(Default)]
pub struct IntrinsicMusclSlopes(pub Vec<[ConsVar; 3]>);

/// Registers [`PorosityField`] on [`FieldRegistry`] and initializes it with a
/// user-provided `ε(x)` closure (or pure gas `ε = 1` if none).
pub struct PorosityPlugin {
    init_eps: Option<Arc<dyn Fn(Vec3) -> f64 + Send + Sync>>,
}

impl PorosityPlugin {
    /// Pure gas (`ε = 1`) initial porosity (updated later by PD deposition).
    pub fn pure_gas() -> Self {
        Self { init_eps: None }
    }

    /// Prescribed analytic void fraction `ε(x)` evaluated at each cell centroid.
    pub fn prescribed(f: impl Fn(Vec3) -> f64 + Send + Sync + 'static) -> Self {
        Self {
            init_eps: Some(Arc::new(f)),
        }
    }
}

impl Plugin for PorosityPlugin {
    fn build(&self, app: &mut App) {
        if let Some(reg) = app.get_resource_ref::<FieldRegistry>() {
            let _ = reg;
        }
        // Register PorosityField in setup or immediately if FieldRegistry exists.
        if let Some(cell) = app.get_mut_resource(std::any::TypeId::of::<FieldRegistry>()) {
            cell.borrow_mut()
                .downcast_mut::<FieldRegistry>()
                .expect("FieldRegistry")
                .register(PorosityField::default());
        }
        if let Some(f) = &self.init_eps {
            app.add_resource(PrescribedPorosity(Arc::clone(f)));
        }
        app.add_resource(VolumeAveragedConfig::default());
    }
}

/// Resource storing an optional prescribed `ε(x)` initializer.
pub struct PrescribedPorosity(pub Arc<dyn Fn(Vec3) -> f64 + Send + Sync>);

/// Setup system that initializes `PorosityField` (and scales `CfdState.u` by
/// `ε` if desired, or leaves `CfdState.u` as initialized).
pub fn init_porosity_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    prescribed: Option<Res<PrescribedPorosity>>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    if let Some(p) = prescribed {
        por.set_prescribed(&*mesh, |x| (p.0)(x));
    } else {
        por.reset_pure_gas(mesh.n_cells_total());
    }
}

/// Fill non-periodic physical-boundary ghost cells of [`PorosityField`] by
/// zero-gradient copy (`ε_ghost = ε_owner`). Periodic boundaries are already
/// handled by `field_core` / `periodic_wrap_system` because `eps` and `phi` are
/// `#[forward]`.
pub fn porosity_boundary_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    bcs: Option<Res<BoundaryRegistry>>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let bcs_ref = bcs.as_deref();
    mesh.for_each_face(&mut |f| {
        if let Some(side_idx) = f.patch {
            let is_periodic = BoundarySide::from_index(side_idx)
                .and_then(|side| bcs_ref.map(|b| b.get(side).is_periodic()))
                .unwrap_or(false);
            if !is_periodic {
                por.eps[f.other] = por.eps[f.owner];
                por.phi[f.other] = por.phi[f.owner];
            }
        }
    });
}

// ─── 1st-order volume-averaged flux + well-balanced p ∇ε ─────────────────────

/// `Flux` system: 1st-order volume-averaged Euler flux divergence plus the
/// consistent well-balanced `p ∇ε` nozzle source term.
pub fn volume_averaged_flux_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    flux: Res<RiemannFluxResource>,
    cfg: Res<VolumeAveragedConfig>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;
    let flux: &dyn RiemannFlux = &*flux.0;

    let n_total = mesh.n_cells_total();
    let mut grad_eps = vec![[0.0f64; 3]; n_total];

    mesh.for_each_face(&mut |f| {
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];

        let eps_l = por.eps[f.owner];
        let eps_r = por.eps[f.other];
        let eps_f = 0.5 * (eps_l + eps_r);

        let u_l = state.u[f.owner] * (1.0 / eps_l);
        let u_r = state.u[f.other] * (1.0 / eps_r);

        let fn_ = flux.flux_normal(&u_l, &u_r, eos, nhat) * eps_f;

        let inv_vo = area / mesh.cell_volume(f.owner);
        state.rhs[f.owner] -= fn_ * inv_vo;
        grad_eps[f.owner][0] += eps_f * inv_vo * nhat[0];
        grad_eps[f.owner][1] += eps_f * inv_vo * nhat[1];
        grad_eps[f.owner][2] += eps_f * inv_vo * nhat[2];

        if f.patch.is_none() && mesh.is_local_cell(f.other) {
            let inv_vr = area / mesh.cell_volume(f.other);
            state.rhs[f.other] += fn_ * inv_vr;
            grad_eps[f.other][0] -= eps_f * inv_vr * nhat[0];
            grad_eps[f.other][1] -= eps_f * inv_vr * nhat[1];
            grad_eps[f.other][2] -= eps_f * inv_vr * nhat[2];
        }
    });

    if cfg.enable_nozzle_term {
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let p = eos.pressure(&u_intr);
            state.rhs[c].rho_u += p * grad_eps[c][0];
            state.rhs[c].rho_v += p * grad_eps[c][1];
            state.rhs[c].rho_w += p * grad_eps[c][2];
        }
    }
}

/// Plugin registering 1st-order volume-averaged Euler flux assembly and its
/// Riemann flux resource. Drop-in replacement for `cfd_solver::FluxPlugin`.
pub struct VolumeAveragedFluxPlugin<M: FvMesh> {
    flux: Arc<dyn RiemannFlux>,
    _marker: PhantomData<M>,
}

impl<M: FvMesh> VolumeAveragedFluxPlugin<M> {
    /// Construct with the given Riemann flux scheme (e.g. `Rusanov`, `Hllc`).
    pub fn new(flux: impl RiemannFlux + 'static) -> Self {
        Self {
            flux: Arc::new(flux),
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> Plugin for VolumeAveragedFluxPlugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["riemann_flux"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(RiemannFluxResource(Arc::clone(&self.flux)));
        app.add_setup_system(init_porosity_system::<M>, grass_app::ScheduleSetupSet::Setup);
        app.add_update_system(porosity_boundary_system::<M>, MeshScheduleSet::Boundary);
        app.add_update_system(volume_averaged_flux_system::<M>, MeshScheduleSet::Flux);
    }
}

// ─── 2nd-order MUSCL volume-averaged flux on intrinsic states ────────────────

#[inline]
fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

#[inline]
fn monotonized_central(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        let s = if a > 0.0 { 1.0 } else { -1.0 };
        s * (2.0 * a.abs()).min(2.0 * b.abs()).min(0.5 * (a + b).abs())
    }
}

/// Slope limiter applied to **intrinsic** conserved states `U_intr = U_ε / ε`
/// in [`VolumeAveragedMusclPlugin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IntrinsicLimiter {
    /// Two-argument minmod (most diffusive TVD limiter).
    Minmod,
    /// van Leer's monotonized-central TVD limiter (default for general flows).
    #[default]
    MonotonizedCentral,
    /// Unlimited central slope `0.5 * (u_hi - u_lo)` (pure 2nd-order Fromm
    /// reconstruction for smooth-flow MMS verification without extremum clipping).
    Unlimited,
}

#[inline]
fn unlimited_central(a: f64, b: f64) -> f64 {
    0.5 * (a + b)
}

#[inline]
fn limited_slope_cons(fwd: ConsVar, bwd: ConsVar, limiter: IntrinsicLimiter) -> ConsVar {
    let lim: fn(f64, f64) -> f64 = match limiter {
        IntrinsicLimiter::Minmod => minmod,
        IntrinsicLimiter::MonotonizedCentral => monotonized_central,
        IntrinsicLimiter::Unlimited => unlimited_central,
    };
    ConsVar::new(
        lim(fwd.rho, bwd.rho),
        lim(fwd.rho_u, bwd.rho_u),
        lim(fwd.rho_v, bwd.rho_v),
        lim(fwd.rho_w, bwd.rho_w),
        lim(fwd.rho_e, bwd.rho_e),
    )
}

#[inline]
fn neighbor_mean_intrinsic(idx: &[usize], u: &[ConsVar], eps: &[f64]) -> Option<ConsVar> {
    if idx.is_empty() {
        return None;
    }
    let mut sum = ConsVar::ZERO;
    for &n in idx {
        sum += u[n] * (1.0 / eps[n]);
    }
    Some(sum * (1.0 / idx.len() as f64))
}

#[inline]
fn reconstruct_intrinsic(
    u_cell: ConsVar,
    slopes: &[ConsVar; 3],
    face_centroid: Vec3,
    cell_centroid: Vec3,
) -> ConsVar {
    let dx = [
        face_centroid[0] - cell_centroid[0],
        face_centroid[1] - cell_centroid[1],
        face_centroid[2] - cell_centroid[2],
    ];
    let mut axis = 0usize;
    let mut best = dx[0].abs();
    for d in 1..3 {
        if dx[d].abs() > best {
            best = dx[d].abs();
            axis = d;
        }
    }
    let sign = if dx[axis] >= 0.0 { 0.5 } else { -0.5 };
    u_cell + slopes[axis] * sign
}

/// Compute limited MUSCL slopes on **intrinsic** conserved states `U_intr = U_ε / ε`,
/// and wrap boundary-adjacent slopes into the first ghost layer on periodic axes
/// so periodic seams remain strictly conservative and 2nd-order accurate.
pub fn compute_intrinsic_slopes_system<M: StructuredMesh + CartesianMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    limiter: Res<IntrinsicLimiter>,
    bcs: Option<Res<BoundaryRegistry>>,
    mut slopes: ResMut<IntrinsicMusclSlopes>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let n_total = mesh.n_cells_total();
    slopes.0.resize(n_total, [ConsVar::ZERO; 3]);
    let lim = *limiter;

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            slopes.0[c] = [ConsVar::ZERO; 3];
            continue;
        }
        let uc = state.u[c] * (1.0 / por.eps[c]);
        for axis in 0..3 {
            let hi = neighbor_mean_intrinsic(mesh.axis_neighbors(c, axis, true), &state.u, &por.eps);
            let lo =
                neighbor_mean_intrinsic(mesh.axis_neighbors(c, axis, false), &state.u, &por.eps);
            slopes.0[c][axis] = match (hi, lo) {
                (Some(u_hi), Some(u_lo)) => limited_slope_cons(u_hi - uc, uc - u_lo, lim),
                _ => ConsVar::ZERO,
            };
        }
    }

    // Wrap interior-edge slopes into the 1st ghost layer on periodic axes so
    // both sides of every periodic face reconstruct with identical opposite-edge
    // slopes (strictly conservative and full 2nd-order across periodic seams).
    if let Some(bcs) = bcs {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        if ng >= 1 {
            if ni > 0 && bcs.is_periodic(BoundarySide::XLo) && bcs.is_periodic(BoundarySide::XHi) {
                for k in 0..nk {
                    for j in 0..nj {
                        let lo_int = mesh.idx_raw(ng, j + ng, k + ng);
                        let hi_int = mesh.idx_raw(ni - 1 + ng, j + ng, k + ng);
                        let lo_gh = mesh.idx_raw(ng - 1, j + ng, k + ng);
                        let hi_gh = mesh.idx_raw(ni + ng, j + ng, k + ng);
                        slopes.0[lo_gh] = slopes.0[hi_int];
                        slopes.0[hi_gh] = slopes.0[lo_int];
                    }
                }
            }
            if nj > 0 && bcs.is_periodic(BoundarySide::YLo) && bcs.is_periodic(BoundarySide::YHi) {
                for k in 0..nk {
                    for i in 0..ni {
                        let lo_int = mesh.idx_raw(i + ng, ng, k + ng);
                        let hi_int = mesh.idx_raw(i + ng, nj - 1 + ng, k + ng);
                        let lo_gh = mesh.idx_raw(i + ng, ng - 1, k + ng);
                        let hi_gh = mesh.idx_raw(i + ng, nj + ng, k + ng);
                        slopes.0[lo_gh] = slopes.0[hi_int];
                        slopes.0[hi_gh] = slopes.0[lo_int];
                    }
                }
            }
            if nk > 0 && bcs.is_periodic(BoundarySide::ZLo) && bcs.is_periodic(BoundarySide::ZHi) {
                for j in 0..nj {
                    for i in 0..ni {
                        let lo_int = mesh.idx_raw(i + ng, j + ng, ng);
                        let hi_int = mesh.idx_raw(i + ng, j + ng, nk - 1 + ng);
                        let lo_gh = mesh.idx_raw(i + ng, j + ng, ng - 1);
                        let hi_gh = mesh.idx_raw(i + ng, j + ng, nk + ng);
                        slopes.0[lo_gh] = slopes.0[hi_int];
                        slopes.0[hi_gh] = slopes.0[lo_int];
                    }
                }
            }
        }
    }
}

/// `Flux` system: 2nd-order MUSCL volume-averaged Euler flux divergence plus
/// consistent well-balanced `p ∇ε` nozzle source term.
pub fn volume_averaged_muscl_flux_system<M: CartesianMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    flux: Res<RiemannFluxResource>,
    slopes: Res<IntrinsicMusclSlopes>,
    cfg: Res<VolumeAveragedConfig>,
    bcs: Option<Res<BoundaryRegistry>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;
    let flux: &dyn RiemannFlux = &*flux.0;
    let slopes = &slopes.0;
    let bcs_ref = bcs.as_deref();

    let n_total = mesh.n_cells_total();
    let mut grad_eps = vec![[0.0f64; 3]; n_total];

    mesh.for_each_face(&mut |f| {
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];

        let eps_l = por.eps[f.owner];
        let eps_r = por.eps[f.other];
        let eps_f = 0.5 * (eps_l + eps_r);

        let u_owner_intr = state.u[f.owner] * (1.0 / eps_l);
        let u_other_intr = state.u[f.other] * (1.0 / eps_r);

        let interior = f.patch.is_none();
        let is_periodic_face = f
            .patch
            .and_then(BoundarySide::from_index)
            .and_then(|s| bcs_ref.map(|b| b.is_periodic(s)))
            .unwrap_or(false);
        let reconstruct = interior || is_periodic_face;

        let u_l = if reconstruct {
            reconstruct_intrinsic(
                u_owner_intr,
                &slopes[f.owner],
                f.centroid,
                mesh.cell_centroid(f.owner),
            )
        } else {
            u_owner_intr
        };
        let u_r = if reconstruct && (mesh.is_local_cell(f.other) || is_periodic_face) {
            reconstruct_intrinsic(
                u_other_intr,
                &slopes[f.other],
                f.centroid,
                mesh.cell_centroid(f.other),
            )
        } else {
            u_other_intr
        };

        let fn_ = flux.flux_normal(&u_l, &u_r, eos, nhat) * eps_f;

        let inv_vo = area / mesh.cell_volume(f.owner);
        state.rhs[f.owner] -= fn_ * inv_vo;
        grad_eps[f.owner][0] += eps_f * inv_vo * nhat[0];
        grad_eps[f.owner][1] += eps_f * inv_vo * nhat[1];
        grad_eps[f.owner][2] += eps_f * inv_vo * nhat[2];

        if interior && mesh.is_local_cell(f.other) {
            let inv_vr = area / mesh.cell_volume(f.other);
            state.rhs[f.other] += fn_ * inv_vr;
            grad_eps[f.other][0] -= eps_f * inv_vr * nhat[0];
            grad_eps[f.other][1] -= eps_f * inv_vr * nhat[1];
            grad_eps[f.other][2] -= eps_f * inv_vr * nhat[2];
        }
    });

    if cfg.enable_nozzle_term {
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let p = eos.pressure(&u_intr);
            state.rhs[c].rho_u += p * grad_eps[c][0];
            state.rhs[c].rho_v += p * grad_eps[c][1];
            state.rhs[c].rho_w += p * grad_eps[c][2];
        }
    }
}

/// Plugin registering 2nd-order MUSCL volume-averaged Euler flux assembly and
/// its Riemann flux resource. Drop-in replacement for `cfd_solver::MusclPlugin`.
pub struct VolumeAveragedMusclPlugin<M: StructuredMesh + CartesianMesh> {
    flux: Arc<dyn RiemannFlux>,
    /// Slope limiter applied to intrinsic conserved variables.
    pub limiter: IntrinsicLimiter,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh + CartesianMesh> VolumeAveragedMusclPlugin<M> {
    /// Construct with the given Riemann flux scheme and slope limiter.
    pub fn new(flux: impl RiemannFlux + 'static, limiter: IntrinsicLimiter) -> Self {
        Self {
            flux: Arc::new(flux),
            limiter,
            _marker: PhantomData,
        }
    }
}

impl<M: StructuredMesh + CartesianMesh> Plugin for VolumeAveragedMusclPlugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["riemann_flux"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(RiemannFluxResource(Arc::clone(&self.flux)));
        app.add_resource(self.limiter);
        app.add_resource(IntrinsicMusclSlopes::default());
        app.add_setup_system(init_porosity_system::<M>, grass_app::ScheduleSetupSet::Setup);
        app.add_update_system(porosity_boundary_system::<M>, MeshScheduleSet::Boundary);
        app.add_update_system(
            compute_intrinsic_slopes_system::<M>,
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            volume_averaged_muscl_flux_system::<M>,
            MeshScheduleSet::Flux,
        );
    }
}

// ─── MMS source term system ──────────────────────────────────────────────────

/// Stage time for Shu–Osher TVD-RK3 (and Forward Euler, which stays on `First`).
#[inline]
pub fn rk_stage_time(base_time: f64, dt: f64, stage: RkStage) -> f64 {
    match stage {
        RkStage::First => base_time,
        RkStage::Second => base_time + dt,
        RkStage::Third => base_time + 0.5 * dt,
    }
}

/// `Source` system: add an analytic MMS source term evaluated at each local
/// cell centroid and current RK stage time.
pub fn mms_source_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    mms: Res<MmsSourceFn>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let t = rk_stage_time(solver.time, solver.dt, solver.rk_stage);
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        state.rhs[c] += (mms.0)(mesh.cell_centroid(c), t);
    }
}

/// Plugin that adds an [`MmsSourceFn`] system in `MeshScheduleSet::Source`.
pub struct MmsSourcePlugin<M: FvMesh> {
    source: Arc<dyn Fn(Vec3, f64) -> ConsVar + Send + Sync>,
    _marker: PhantomData<M>,
}

impl<M: FvMesh> MmsSourcePlugin<M> {
    /// Construct with the given `(x, t) -> ConsVar` source closure.
    pub fn new(f: impl Fn(Vec3, f64) -> ConsVar + Send + Sync + 'static) -> Self {
        Self {
            source: Arc::new(f),
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> Plugin for MmsSourcePlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(MmsSourceFn(Arc::clone(&self.source)));
        app.add_update_system(mms_source_system::<M>, MeshScheduleSet::PostFlux);
    }
}

// ─── Volume-averaged subsonic boundary conditions ────────────────────────────

/// Subsonic velocity + temperature inlet for volume-averaged `CfdState`
/// (`U_ε = ε U_intr`).
///
/// Extrapolates intrinsic pressure `p_intr = eos.pressure(U_ε) / eps` from the
/// adjacent interior cell, computes `ρ_intr = p_intr / (r_gas * t)`, and
/// returns the volume-averaged conserved state `ε · prim_to_cons(ρ, u, v, w, p, T)`.
#[derive(Clone, Copy, Debug)]
pub struct PorousSubsonicInflow {
    /// Void fraction `ε` at the boundary face.
    pub eps: f64,
    /// Prescribed interstitial velocity `[u, v, w]` [m/s].
    pub vel: Vec3,
    /// Prescribed gas temperature `T_in` [K].
    pub temp: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for PorousSubsonicInflow {
    fn ghost(&self, interior: &ConsVar, _side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let p_intr = eos.pressure(interior) / self.eps;
        let rho_intr = p_intr / (self.r_gas * self.temp);
        let u_intr = eos.prim_to_cons(&PrimVar::new(
            rho_intr,
            self.vel[0],
            self.vel[1],
            self.vel[2],
            p_intr,
            self.temp,
        ));
        u_intr * self.eps
    }

    fn name(&self) -> &'static str {
        "PorousSubsonicInflow"
    }
}

/// Subsonic back-pressure outlet for volume-averaged `CfdState` (`U_ε = ε U_intr`).
///
/// Extrapolates intrinsic density and velocity from the adjacent interior cell,
/// imposes intrinsic pressure `p_out`, and returns `ε · prim_to_cons(...)`.
#[derive(Clone, Copy, Debug)]
pub struct PorousPressureOutlet {
    /// Void fraction `ε` at the boundary face.
    pub eps: f64,
    /// Prescribed intrinsic back pressure `p_out` [Pa].
    pub p_out: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for PorousPressureOutlet {
    fn ghost(&self, interior: &ConsVar, _side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let u_intr = *interior * (1.0 / self.eps);
        let mut prim = eos.cons_to_prim(&u_intr);
        prim.p = self.p_out;
        prim.t = self.p_out / (prim.rho * self.r_gas);
        eos.prim_to_cons(&prim) * self.eps
    }

    fn name(&self) -> &'static str {
        "PorousPressureOutlet"
    }
}
