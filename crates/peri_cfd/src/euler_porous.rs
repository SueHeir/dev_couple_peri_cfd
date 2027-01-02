//! Well-balanced volume-averaged compressible Euler solver on FIELD +
//! `dev_field_efvm`.
//!
//! ## Governing equations
//!
//! For a gas phase occupying volume fraction `ε(x, t) = 1 - φ(x, t)` (`0 < ε <= 1`)
//! in a stationary or deforming porous solid (zero drag/heat):
//!
//! ```text
//!   ∂(ε ρ)/∂t       + ∇·(ε ρ u)               = 0
//!   ∂(ε ρ u)/∂t     + ∇·(ε ρ u ⊗ u + ε p I)   = p ∇ε
//!   ∂(ε ρ E)/∂t     + ∇·(ε (ρ E + p) u)       = -p ∂ε/∂t
//! ```
//!
//! The compaction work term `-p ∂ε/∂t` on the total-energy RHS enforces exact
//! transient gas thermodynamics during porous solid deformation: for uniform
//! adiabatic compaction of a quiescent ideal gas (`u = 0`, `∇ε = 0`), it gives
//! `d(ε p / (γ - 1))/dt = -p dε/dt`, i.e., exact isentropic compression
//! `p ε^γ = const` and `T ∝ ε^{-(γ - 1)}`. For stationary solids (`∂ε/∂t = 0`)
//! it vanishes identically.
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

use cfd_boundary::BoundaryRegistry;
use cfd_eos::{Eos, EosResource};
use cfd_riemann::RiemannFlux;
use cfd_solver::{RiemannFluxResource, RkStage, SolverState};
use cfd_state::{CfdState, ConsVar};
use field_core::{
    BoundarySide, CartesianMesh, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut, SystemExt};

#[cfg(feature = "mpi-routing")]
use cfd_solver::MusclSlopes;
#[cfg(feature = "mpi-routing")]
use field_core::HaloPlan;
#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource, SendRecvOp};

use crate::deposit::PorosityField;
use crate::drag::InterphaseForceField;
use crate::quasi_steady::{
    weiss_smith_preconditioned_flux_normal, LowMachPrecond, QuasiSteadySoaBuffers,
    WeissSmithPrecondConfig,
};

/// Opt-in low-Mach preconditioned Riemann flux mode for
/// [`VolumeAveragedMusclPlugin`].
///
/// Defaults to [`LowMachFluxMode::Standard`] (unpreconditioned `RiemannFlux`),
/// preserving bit-identical behavior for existing callers. When enabled,
/// [`volume_averaged_muscl_flux_system`] evaluates
/// [`weiss_smith_preconditioned_flux_normal`] on intrinsic reconstructed face
/// states, scaling numerical dissipation from `O(c)` down to `O(U_r)` while
/// preserving exact well-balancing (`F(U, U; n̂) = F_phys(U) · n̂`), strict
/// `L ↔ R` symmetry (1/2/4-rank MPI invariance), and sharp contact resolution.
#[derive(Clone, Copy, Debug, Default)]
pub enum LowMachFluxMode {
    /// Standard unpreconditioned `RiemannFlux` (default).
    #[default]
    Standard,
    /// Automatically evaluate [`weiss_smith_preconditioned_flux_normal`]
    /// whenever [`QuasiSteadySoaBuffers`] has
    /// [`LowMachPrecond::WeissSmith`] active, falling back to the standard
    /// `RiemannFlux` when unpreconditioned.
    WeissSmithAuto,
    /// Always evaluate [`weiss_smith_preconditioned_flux_normal`] using the
    /// specified [`WeissSmithPrecondConfig`].
    WeissSmith(WeissSmithPrecondConfig),
}

/// Configuration for the volume-averaged Euler flux operator.
#[derive(Clone, Copy, Debug)]
pub struct VolumeAveragedConfig {
    /// Whether to include the well-balanced `p ∇ε` nozzle source term.
    /// Always `true` in production; set `false` only in negative-control tests
    /// to verify that omitting `p ∇ε` breaks free-stream preservation.
    pub enable_nozzle_term: bool,
    /// Whether to include the compaction work term `-p ∂ε/∂t` in the gas total
    /// energy equation. Always `true` in production; set `false` only in
    /// negative-control tests to verify that omitting `-p ∂ε/∂t` breaks
    /// transient adiabatic gas thermodynamics during porous compaction.
    pub enable_compaction_work: bool,
    /// Optional solid-fraction threshold `φ_imp` (`0 < φ_imp <= 1`) enabling
    /// conservative impermeable-face inviscid reflection on interior faces
    /// straddling the `φ = φ_imp` isosurface (`(φ_L >= φ_imp) != (φ_R >= φ_imp)`).
    ///
    /// When `Some(phi_th)`, a face separating a gas-dominated cell (`φ < phi_th`)
    /// from an impermeable solid-dominated cell (`φ >= phi_th`) reflects the
    /// gas-side normal velocity (`u_refl = u_gas - 2 (u_gas · n̂) n̂`) inside the
    /// Riemann solver and uses `ε_f = ε_gas` in both the flux and `∇_h ε`:
    /// - Zero normal mass flux (`F_ρ = 0`) and zero inviscid enthalpy/energy flux
    ///   (`F_ρE = 0`) across the impermeable interface (machine-exact conservation).
    /// - Exact wall-reflection pressure `p_* n̂` on the gas cell (eliminating
    ///   high-Mach HLLC enthalpy leakage and positivity failures).
    /// - Exact free-stream / quiescent pressure preservation (`p ∇_h ε` cancels
    ///   `p_0 n̂` term-by-term to round-off).
    ///
    /// Defaults to `None` (bit-identical to standard porous Euler).
    pub impermeable_phi_threshold: Option<f64>,
}

impl Default for VolumeAveragedConfig {
    fn default() -> Self {
        Self {
            enable_nozzle_term: true,
            enable_compaction_work: true,
            impermeable_phi_threshold: None,
        }
    }
}

/// Reflect the normal momentum component of an intrinsic conserved state across
/// a face with unit normal `nhat`, preserving density, tangential momentum,
/// kinetic energy, and pressure identically.
#[inline]
pub fn reflect_normal_velocity(u: ConsVar, nhat: [f64; 3]) -> ConsVar {
    let mom_n = u.rho_u * nhat[0] + u.rho_v * nhat[1] + u.rho_w * nhat[2];
    ConsVar::new(
        u.rho,
        u.rho_u - 2.0 * mom_n * nhat[0],
        u.rho_v - 2.0 * mom_n * nhat[1],
        u.rho_w - 2.0 * mom_n * nhat[2],
        u.rho_e,
    )
}

/// Unit interface normal `m̂` oriented from `owner` toward `other`, derived
/// from the face-averaged volume-fraction gradient `∇ε`.
///
/// On planar axis-aligned walls `m̂ == n̂` identically; on curved interfaces
/// (`45°–90°` shoulders) `m̂` aligns with `-∇ε/|∇ε|` (when `owner` is gas) or
/// `+∇ε/|∇ε|` (when `owner` is solid), so tangential flow along a staircase
/// interface has `u · m̂ ≈ 0` and avoids spurious normal-impact shock heating.
#[inline]
pub fn interface_reflection_normal(
    g_lo: [f64; 3],
    g_hi: [f64; 3],
    nhat: [f64; 3],
    owner_is_gas: bool,
) -> [f64; 3] {
    let sign = if owner_is_gas { -1.0 } else { 1.0 };
    let gx = sign * (g_lo[0] + g_hi[0]);
    let gy = sign * (g_lo[1] + g_hi[1]);
    let gz = sign * (g_lo[2] + g_hi[2]);
    let norm = (gx * gx + gy * gy + gz * gz).sqrt();
    if norm <= 1.0e-14 {
        return nhat;
    }
    let mhat = [gx / norm, gy / norm, gz / norm];
    let dot = mhat[0] * nhat[0] + mhat[1] * nhat[1] + mhat[2] * nhat[2];
    if dot >= -1.0e-6 {
        mhat
    } else {
        nhat
    }
}

/// Evaluate the normal-projected slip-reflection wall pressure `p_*` along the
/// curved interface normal `m̂` and project the impermeable pressure flux onto
/// the Cartesian face normal `n̂`.
///
/// - `owner_is_gas == true`: `m̂` points from gas (`owner`) into solid (`other`).
/// - `owner_is_gas == false`: `m̂` points from solid (`owner`) into gas (`other`).
///
/// Preserves:
/// 1. Exact identity with Cartesian face-normal reflection whenever `m̂ == n̂`.
/// 2. Exact uniform-pressure / quiescent equilibrium (`u = 0 => p_* = p`).
/// 3. Zero spurious shock compression for pure tangential flow (`u · m̂ = 0 => p_* = p`).
/// 4. Exact zero mass and energy flux (`F_ρ = 0, F_ρE = 0`) across the interface.
#[inline]
#[allow(clippy::too_many_arguments)]
fn projected_impermeable_gas_flux_impl(
    u_gas_intr: ConsVar,
    eps_gas: f64,
    eos: &dyn Eos,
    flux: &dyn RiemannFlux,
    ws_flux_cfg: Option<&WeissSmithPrecondConfig>,
    nhat: [f64; 3],
    mhat: [f64; 3],
    owner_is_gas: bool,
) -> ConsVar {
    let rho = u_gas_intr.rho;
    let mom_m = u_gas_intr.rho_u * mhat[0] + u_gas_intr.rho_v * mhat[1] + u_gas_intr.rho_w * mhat[2];
    let e_int = (u_gas_intr.rho_e - u_gas_intr.kinetic_energy()).max(0.0);
    let ke_m = if rho > 0.0 {
        0.5 * mom_m * mom_m / rho
    } else {
        0.0
    };
    let u_1d = ConsVar::new(rho, mom_m, 0.0, 0.0, e_int + ke_m);
    let u_1d_refl = ConsVar::new(rho, -mom_m, 0.0, 0.0, e_int + ke_m);
    let x_hat = [1.0, 0.0, 0.0];
    let fn_m = match (ws_flux_cfg, owner_is_gas) {
        (Some(ws_cfg), true) => {
            weiss_smith_preconditioned_flux_normal(&u_1d, &u_1d_refl, eos, x_hat, ws_cfg)
        }
        (Some(ws_cfg), false) => {
            weiss_smith_preconditioned_flux_normal(&u_1d_refl, &u_1d, eos, x_hat, ws_cfg)
        }
        (None, true) => flux.flux_normal(&u_1d, &u_1d_refl, eos, x_hat),
        (None, false) => flux.flux_normal(&u_1d_refl, &u_1d, eos, x_hat),
    };
    let p_star = fn_m.rho_u.max(0.0);
    ConsVar::new(
        0.0,
        eps_gas * p_star * nhat[0],
        eps_gas * p_star * nhat[1],
        eps_gas * p_star * nhat[2],
        0.0,
    )
}

#[inline]
pub fn projected_impermeable_gas_flux(
    u_gas_intr: ConsVar,
    eps_gas: f64,
    eos: &dyn Eos,
    flux: &dyn RiemannFlux,
    nhat: [f64; 3],
    mhat: [f64; 3],
    owner_is_gas: bool,
) -> ConsVar {
    projected_impermeable_gas_flux_impl(
        u_gas_intr,
        eps_gas,
        eos,
        flux,
        None,
        nhat,
        mhat,
        owner_is_gas,
    )
}

/// Evaluate the impermeable-face reflected inviscid flux and consistent face
/// void fraction `ε_f` when an interior face straddles `φ = phi_th`.
///
/// Returns `Some((fn_, eps_f))` if the face straddles `phi_th` (one side gas,
/// one side impermeable solid), or `None` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn impermeable_straddling_flux(
    eps_l: f64,
    eps_r: f64,
    u_l_intr: ConsVar,
    u_r_intr: ConsVar,
    eos: &dyn Eos,
    flux: &dyn RiemannFlux,
    nhat: [f64; 3],
    phi_th: f64,
) -> Option<(ConsVar, f64)> {
    let lo_solid = 1.0 - eps_l >= phi_th;
    let hi_solid = 1.0 - eps_r >= phi_th;
    match (lo_solid, hi_solid) {
        (false, true) => {
            // owner is gas, other is impermeable solid
            let u_refl = reflect_normal_velocity(u_l_intr, nhat);
            let mut fn_ = flux.flux_normal(&u_l_intr, &u_refl, eos, nhat) * eps_l;
            fn_.rho = 0.0;
            fn_.rho_e = 0.0;
            Some((fn_, eps_l))
        }
        (true, false) => {
            // owner is impermeable solid, other is gas
            let u_refl = reflect_normal_velocity(u_r_intr, nhat);
            let mut fn_ = flux.flux_normal(&u_refl, &u_r_intr, eos, nhat) * eps_r;
            fn_.rho = 0.0;
            fn_.rho_e = 0.0;
            Some((fn_, eps_r))
        }
        _ => None,
    }
}

/// Optional manufactured-solution (MMS) source term `(x, t) -> ConsVar` added
/// to `CfdState.rhs` in `MeshScheduleSet::Source`.
pub struct MmsSourceFn(pub Arc<dyn Fn(Vec3, f64) -> ConsVar + Send + Sync>);

/// Per-cell limited slopes of **intrinsic** conserved variables `U_intr = U_ε / ε`.
///
/// They are computed in `Flux`, directly before the flux. To change them, use
/// [`VolumeAveragedMusclPlugin::with_slope_edit`]; a system in an earlier set would change those of
/// the stage before.
#[derive(Default)]
pub struct IntrinsicMusclSlopes(Vec<[ConsVar; 3]>);

impl IntrinsicMusclSlopes {
    /// The slopes along each axis by cell index, ghosts included, for a system of
    /// [`VolumeAveragedMusclPlugin::with_slope_edit`].
    pub fn cells_mut(&mut self) -> &mut [[ConsVar; 3]] {
        &mut self.0
    }
}

#[cfg(feature = "mpi-routing")]
impl IntrinsicMusclSlopes {
    /// Copy each owner's limited slopes into its ghosts.
    pub fn exchange(&mut self, plan: &HaloPlan, comm: &dyn CommBackend) {
        let mut slopes = MusclSlopes::default();
        std::mem::swap(&mut slopes.0, &mut self.0);
        slopes.exchange(plan, comm);
        std::mem::swap(&mut slopes.0, &mut self.0);
    }
}

/// Registers [`PorosityField`] on [`FieldRegistry`] and initializes it with a
/// user-provided `ε(x)` closure, a time-varying `(ε(x, t), ∂ε/∂t(x, t))` pair,
/// or pure gas (`ε = 1`) if none.
pub struct PorosityPlugin {
    init_eps: Option<Arc<dyn Fn(Vec3) -> f64 + Send + Sync>>,
    transient: Option<PrescribedPorosityTransient>,
}

impl PorosityPlugin {
    /// Pure gas (`ε = 1`) initial porosity (updated later by PD deposition).
    pub fn pure_gas() -> Self {
        Self {
            init_eps: None,
            transient: None,
        }
    }

    /// Prescribed stationary analytic void fraction `ε(x)` evaluated at each
    /// cell centroid (`∂ε/∂t = 0`).
    pub fn prescribed(f: impl Fn(Vec3) -> f64 + Send + Sync + 'static) -> Self {
        Self {
            init_eps: Some(Arc::new(f)),
            transient: None,
        }
    }

    /// Prescribed time-varying analytic void fraction `ε(x, t)` and rate
    /// `∂ε/∂t(x, t)`, evaluated at each RK stage time. Useful for adiabatic
    /// compaction and transient MMS verification gates.
    pub fn prescribed_transient(
        eps: impl Fn(Vec3, f64) -> f64 + Send + Sync + 'static,
        deps_dt: impl Fn(Vec3, f64) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self {
            init_eps: None,
            transient: Some(PrescribedPorosityTransient {
                eps: Arc::new(eps),
                deps_dt: Arc::new(deps_dt),
            }),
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
        if let Some(tr) = &self.transient {
            app.add_resource(tr.clone());
        }
        app.add_resource(VolumeAveragedConfig::default());
    }
}

/// Resource storing an optional prescribed stationary `ε(x)` initializer.
pub struct PrescribedPorosity(pub Arc<dyn Fn(Vec3) -> f64 + Send + Sync>);

/// Resource storing an optional prescribed time-varying `(ε(x, t), ∂ε/∂t(x, t))`
/// evaluated at each RK stage time.
#[derive(Clone)]
pub struct PrescribedPorosityTransient {
    /// Void fraction `ε(x, t)`.
    pub eps: Arc<dyn Fn(Vec3, f64) -> f64 + Send + Sync>,
    /// Void fraction time derivative `∂ε/∂t(x, t)` [1/s].
    pub deps_dt: Arc<dyn Fn(Vec3, f64) -> f64 + Send + Sync>,
}

/// Setup system that initializes `PorosityField`.
pub fn init_porosity_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    prescribed: Option<Res<PrescribedPorosity>>,
    transient: Option<Res<PrescribedPorosityTransient>>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    if let Some(tr) = transient {
        por.set_prescribed_with_rate(&*mesh, |x| (tr.eps)(x, 0.0), |x| (tr.deps_dt)(x, 0.0));
    } else if let Some(p) = prescribed {
        por.set_prescribed(&*mesh, |x| (p.0)(x));
    } else {
        por.reset_pure_gas(mesh.n_cells_total());
    }
}

/// `PreHalo` system: when [`PrescribedPorosityTransient`] is registered, update
/// `PorosityField` (`eps`, `phi`, `solid_vol`, `deps_dt`) at the current RK
/// stage time. No-op when absent.
pub fn porosity_transient_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Option<Res<SolverState>>,
    transient: Option<Res<PrescribedPorosityTransient>>,
) {
    let Some(tr) = transient else {
        return;
    };
    let t = solver
        .map(|s| rk_stage_time(s.time, s.dt, s.rk_stage))
        .unwrap_or(0.0);
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    por.set_prescribed_with_rate(&*mesh, |x| (tr.eps)(x, t), |x| (tr.deps_dt)(x, t));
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

/// Persistent flat Structure-of-Arrays (SoA) scratch columns reused by
/// [`volume_averaged_flux_system`] and [`volume_averaged_muscl_flux_system`]
/// so the inviscid porous Euler hot loops perform zero per-step heap
/// allocations and zero `f64` atomics.
#[derive(Clone, Debug, Default)]
pub struct PorousEulerSoaBuffers {
    grad_eps_x: Vec<f64>,
    grad_eps_y: Vec<f64>,
    grad_eps_z: Vec<f64>,
    ref_grad_x: Vec<f64>,
    ref_grad_y: Vec<f64>,
    ref_grad_z: Vec<f64>,
    low_mach_flux: LowMachFluxMode,
    /// Mass flux of the last stage through the high face of each cell along x, y, z [kg/(m²·s)], if
    /// something asked for it.
    mass_flux: Option<[Vec<f64>; 3]>,
    /// Relative change of the pressure across each cell along x, y, z that holds the drag, with
    /// [`VolumeAveragedMusclPlugin::with_drag_balanced_faces`]: at rest, and by mass flux.
    drag_change: Option<DragChange>,
    #[cfg(feature = "mpi-routing")]
    halo_send_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_recv_buf: Vec<f64>,
    /// Recycled per-link `SendRecvOp` list for the MPI halo exchanges (only
    /// its capacity persists, so the batch allocates nothing once warmed).
    #[cfg(feature = "mpi-routing")]
    halo_ops: crate::mpi_util::SendRecvOpsStore,
}

impl PorousEulerSoaBuffers {
    /// Construct buffers configured with the given opt-in [`LowMachFluxMode`].
    pub fn with_low_mach_flux(mode: LowMachFluxMode) -> Self {
        Self {
            low_mach_flux: mode,
            ..Self::default()
        }
    }

    /// Return the configured [`LowMachFluxMode`].
    pub fn low_mach_flux(&self) -> LowMachFluxMode {
        self.low_mach_flux
    }

    /// Update the configured [`LowMachFluxMode`] at runtime.
    pub fn set_low_mach_flux(&mut self, mode: LowMachFluxMode) {
        self.low_mach_flux = mode;
    }

    /// Keep the mass flux of each stage from now on.
    pub(crate) fn keep_mass_flux(&mut self) {
        self.mass_flux.get_or_insert_default();
    }

    /// Mass flux of the last stage, if a flux system of this module has stored one.
    pub(crate) fn mass_flux_mut(&mut self) -> Option<&mut [Vec<f64>; 3]> {
        self.mass_flux.as_mut().filter(|flux| !flux[0].is_empty())
    }

    #[inline]
    fn prepare(&mut self, n_total: usize, need_ref_grad: bool) {
        for flux in self.mass_flux.iter_mut().flatten() {
            flux.resize(n_total, 0.0);
        }
        if self.grad_eps_x.len() != n_total {
            self.grad_eps_x.resize(n_total, 0.0);
            self.grad_eps_y.resize(n_total, 0.0);
            self.grad_eps_z.resize(n_total, 0.0);
        } else {
            self.grad_eps_x.fill(0.0);
            self.grad_eps_y.fill(0.0);
            self.grad_eps_z.fill(0.0);
        }
        if need_ref_grad {
            if self.ref_grad_x.len() != n_total {
                self.ref_grad_x.resize(n_total, 0.0);
                self.ref_grad_y.resize(n_total, 0.0);
                self.ref_grad_z.resize(n_total, 0.0);
            } else {
                self.ref_grad_x.fill(0.0);
                self.ref_grad_y.fill(0.0);
                self.ref_grad_z.fill(0.0);
            }
        }
    }

    /// Populate cell-centered void-fraction gradients `∇ε_c` via the Green–Gauss
    /// divergence formula using arithmetic face averages `ε_f = 0.5 (ε_L + ε_R)`.
    ///
    /// Under `--features mpi-routing`, when a `grass_mpi::CommBackend` is provided
    /// and `mesh.halo_plan()` is non-serial, forward-exchanges the owned-cell
    /// gradients across every halo link so ghost cells across MPI subdomain cuts
    /// carry the exact owning-rank gradient. This keeps
    /// [`interface_reflection_normal`] rank-count invariant when a curved solid
    /// boundary coincides with an MPI subdomain cut (including at multi-rank corner
    /// intersections and for `ng == 1`).
    fn populate_ref_eps_gradients<M: FvMesh>(
        &mut self,
        mesh: &M,
        por: &PorosityField,
        #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
    ) {
        mesh.for_each_face(&mut |f| {
            let an = f.area_normal;
            let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
            if area == 0.0 {
                return;
            }
            let nhat = [an[0] / area, an[1] / area, an[2] / area];
            let eps_f = 0.5 * (por.eps[f.owner] + por.eps[f.other]);
            let inv_vo = area / mesh.cell_volume(f.owner);
            self.ref_grad_x[f.owner] += eps_f * inv_vo * nhat[0];
            self.ref_grad_y[f.owner] += eps_f * inv_vo * nhat[1];
            self.ref_grad_z[f.owner] += eps_f * inv_vo * nhat[2];
            if f.patch.is_none() && mesh.is_local_cell(f.other) {
                let inv_vr = area / mesh.cell_volume(f.other);
                self.ref_grad_x[f.other] -= eps_f * inv_vr * nhat[0];
                self.ref_grad_y[f.other] -= eps_f * inv_vr * nhat[1];
                self.ref_grad_z[f.other] -= eps_f * inv_vr * nhat[2];
            }
        });
        let plan = mesh.halo_plan();
        for copy in &plan.local_copies {
            for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
                self.ref_grad_x[dst] = self.ref_grad_x[src];
                self.ref_grad_y[dst] = self.ref_grad_y[src];
                self.ref_grad_z[dst] = self.ref_grad_z[src];
            }
        }
        #[cfg(feature = "mpi-routing")]
        if let Some(comm) = comm {
            if !plan.is_serial() && !plan.links.is_empty() {
                const STRIDE: usize = 3;
                let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
                let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
                self.halo_send_buf.resize(total_send * STRIDE, 0.0);
                self.halo_recv_buf.resize(total_recv * STRIDE, 0.0);
                let mut cursor = 0usize;
                for link in &plan.links {
                    for &c in &link.send_cells {
                        self.halo_send_buf[cursor] = self.ref_grad_x[c];
                        self.halo_send_buf[cursor + 1] = self.ref_grad_y[c];
                        self.halo_send_buf[cursor + 2] = self.ref_grad_z[c];
                        cursor += STRIDE;
                    }
                }
                {
                    let mut ops: Vec<SendRecvOp<'_>> = self.halo_ops.take();
                    let mut send_rest = self.halo_send_buf.as_slice();
                    let mut recv_rest = self.halo_recv_buf.as_mut_slice();
                    for link in &plan.links {
                        let s_len = link.send_cells.len() * STRIDE;
                        let r_len = link.recv_cells.len() * STRIDE;
                        let (s_seg, s_tail) = send_rest.split_at(s_len);
                        let (r_seg, r_tail) = recv_rest.split_at_mut(r_len);
                        send_rest = s_tail;
                        recv_rest = r_tail;
                        ops.push(SendRecvOp {
                            dest: if s_len > 0 { link.rank } else { -1 },
                            send_buf: s_seg,
                            source: if r_len > 0 { link.rank } else { -1 },
                            recv_buf: r_seg,
                        });
                    }
                    comm.sendrecv_batch_f64_into(&mut ops);
                    self.halo_ops.restore(ops);
                }
                let mut rcursor = 0usize;
                for link in &plan.links {
                    for &c in &link.recv_cells {
                        self.ref_grad_x[c] = self.halo_recv_buf[rcursor];
                        self.ref_grad_y[c] = self.halo_recv_buf[rcursor + 1];
                        self.ref_grad_z[c] = self.halo_recv_buf[rcursor + 2];
                        rcursor += STRIDE;
                    }
                }
            }
        }
    }
}

type DragChange = [[Vec<f64>; 2]; 3];

/// Intrinsic state of cell `c` at the face towards `other`, on the high (`side = 1`) or low (`side = -1`) side
/// along `axis`, with the pressure change that holds the drag: see [`drag_balanced_faces_system`].
#[inline]
#[allow(clippy::too_many_arguments)]
fn state_at_face(
    change: Option<&DragChange>,
    u: &[ConsVar],
    eps: &[f64],
    eos: &dyn Eos,
    c: usize,
    other: usize,
    axis: usize,
    side: f64,
) -> ConsVar {
    let cell = u[c] * (1.0 / eps[c]);
    let Some([at_rest, by_flux]) = change.map(|change| &change[axis]) else {
        return cell;
    };
    if at_rest[c] == 0.0 && by_flux[c] == 0.0 {
        return cell;
    }
    let flux = |u: &ConsVar| [u.rho_u, u.rho_v, u.rho_w][axis];
    // The mass flux of the face, which both cells share. A velocity that alternates from cell to cell has none.
    // The cells count by their drag: free gas beside the body has nothing that damps it at once.
    let (own, next) = (by_flux[c].abs(), by_flux[other].abs());
    let at_face = (own * flux(&u[c]) + next * flux(&u[other])) / (own + next).max(f64::MIN_POSITIVE);
    let change = at_rest[c] + by_flux[c] * at_face;
    // A steady pressure stays positive at both faces; a transient need not. Towards the speed of sound the
    // pressure drives the gas and no longer holds only the drag.
    let mach = flux(&cell) / (cell.rho * eos.sound_speed(&cell));
    let most = 0.95 * (1.0 - 4.0 * mach * mach).max(0.0);
    let part = 1.0 + side * (0.5 * change).clamp(-most, most);
    // Same temperature and same mass flux, so the gas is faster where it is thinner.
    let mut heat = (cell.rho_e - cell.kinetic_energy()) * part;
    let mut face = cell * part;
    *[&mut face.rho_u, &mut face.rho_v, &mut face.rho_w][axis] = flux(&cell);
    let kinetic = face.kinetic_energy();
    face.rho_e = heat + kinetic;
    // In dissociating gas the pressure does not quite follow the density at the same specific energy.
    let wanted = part * eos.pressure(&cell);
    for _ in 0..8 {
        let off = wanted / eos.pressure(&face);
        if (off - 1.0).abs() < 1e-12 || !off.is_finite() {
            break;
        }
        heat *= off;
        face.rho_e = heat + kinetic;
    }
    face
}

/// [`state_at_face`] of the owner and the other cell of a face.
#[inline]
fn face_states(
    change: Option<&DragChange>,
    u: &[ConsVar],
    eps: &[f64],
    eos: &dyn Eos,
    f: &field_core::Face,
    nhat: [f64; 3],
) -> (ConsVar, ConsVar) {
    let axis = (0..3).find(|&axis| nhat[axis] != 0.0).unwrap_or(0);
    let side = nhat[axis].signum();
    (
        state_at_face(change, u, eps, eos, f.owner, f.other, axis, side),
        state_at_face(change, u, eps, eos, f.other, f.owner, axis, -side),
    )
}

/// `Flux` system before slopes and flux: the pressure change across each cell that holds the drag of the stage
/// before. Registered by [`VolumeAveragedMusclPlugin::with_drag_balanced_faces`] and
/// [`VolumeAveragedFluxPlugin::with_drag_balanced_faces`].
///
/// A Riemann solver turns a pressure jump `Δp` at a face into a mass flux of about `Δp / (2 c)`. In a porous
/// body the pressure falls by `h D / ε` across a cell with drag `D`, without driving any acoustic wave. Left in
/// the jump, it carries part of the mass flux, so the cells move too slowly and the drag is too small: by a
/// factor of up to `1 + S` with constant states in the cells and near the edges of the body with slopes, where
/// `S = h μ / (2 K ρ c)`.
///
/// In the steady state without inertia `ε ∇p = -D` holds cell by cell, with the face void fractions of the
/// flux. So the states at the two faces of a cell are taken apart by this change, at constant mass flux and
/// temperature. The jump is then zero, the mass flux is that of the cells, and the drag and the heat exchange
/// see the right velocity. Gas and solid still exchange the same momentum, as only the flux changes.
///
/// The drag at a face is that of the cell at the present mass flux of the face, which both of its cells share.
/// With the drag of the cell itself, a velocity that alternates from cell to cell would be balanced too, and
/// stay.
///
/// # Limits
///
/// - **Filling.** Gas still fills a body too fast on coarse grids, as the pressure bends strongly at its front. From
///   334 to 4068 Pa, a body with a closed end is half full after 0.08 to 0.13 of the exact time with 4 cells, 0.33 to
///   0.62 with 8 and 0.72 to 0.91 with 16. Steady values are not affected.
/// - **Free gas along the body.** Where gas can also pass beside it, 30 to 40 % too much goes through with 4 cells
///   across the body, and 7 to 9 % with 8.
/// - The first stage after a start has no drag to balance yet, so a restarted run differs in the last bits.
pub fn drag_balanced_faces_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    bcs: Option<Res<BoundaryRegistry>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    forces: Option<ResMut<InterphaseForceField>>,
    mut bufs: ResMut<PorousEulerSoaBuffers>,
) {
    let Some(mut forces) = forces else {
        return;
    };
    let drag = forces.scratch.gas_drag.get_or_insert_default();
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let b = &mut *bufs;
    let change = b.drag_change.get_or_insert_default();
    for values in change.iter_mut().flatten() {
        values.clear();
        values.resize(mesh.n_cells_total(), 0.0);
    }
    let ng = mesh.n_ghost();
    let dims = mesh.dims();
    let [ni, nj, nk] = dims;
    if drag.rate.len() == mesh.n_cells_total() {
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    if drag.at_rest[c] == [0.0; 3] && drag.rate[c] == [0.0; 3] {
                        continue;
                    }
                    let p = eos.0.pressure(&(state.u[c] * (1.0 / por.eps[c])));
                    for axis in 0..3 {
                        let (mut lo, mut hi) = ([i + ng, j + ng, k + ng], [i + ng, j + ng, k + ng]);
                        lo[axis] -= 1;
                        hi[axis] += 1;
                        let eps_lo = por.eps[mesh.idx_raw(lo[0], lo[1], lo[2])];
                        let eps_hi = por.eps[mesh.idx_raw(hi[0], hi[1], hi[2])];
                        let eps = 0.25 * (eps_lo + 2.0 * por.eps[c] + eps_hi);
                        let h = mesh.spacing(axis, [i, j, k][axis]);
                        let held = -h / (eps * p);
                        change[axis][0][c] = held * drag.at_rest[c][axis];
                        change[axis][1][c] = held * drag.rate[c][axis] / state.u[c].rho;
                    }
                }
            }
        }
    }
    // Ghosts of a periodic axis that is not split; those of a split one come from their owner below.
    let sides = [
        [BoundarySide::XLo, BoundarySide::XHi],
        [BoundarySide::YLo, BoundarySide::YHi],
        [BoundarySide::ZLo, BoundarySide::ZHi],
    ];
    for (axis, sides) in sides.iter().enumerate() {
        if !sides.iter().all(|&side| bcs.as_deref().is_some_and(|bcs| bcs.is_periodic(side))) {
            continue;
        }
        let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
        for (i, j) in (0..dims[a]).flat_map(|i| (0..dims[b]).map(move |j| (i, j))) {
            for layer in 0..ng {
                for (ghost, owned) in [(layer, layer + dims[axis]), (ng + dims[axis] + layer, ng + layer)] {
                    let cell = |n: usize| {
                        let mut raw = [0; 3];
                        (raw[axis], raw[a], raw[b]) = (n, i + ng, j + ng);
                        mesh.idx_raw(raw[0], raw[1], raw[2])
                    };
                    for values in &mut change[axis] {
                        values[cell(ghost)] = values[cell(owned)];
                    }
                }
            }
        }
    }
    for values in change.iter_mut().flatten() {
        crate::radiation_p1::exchange_scalar_halo(
            &*mesh,
            values,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_send_buf,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_recv_buf,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_ops,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref().map(|c| c.0.as_ref()),
        );
    }
}

/// Watches how much of the drag the plain faces lose, and says so once. Registered by
/// [`VolumeAveragedMusclPlugin`] and [`VolumeAveragedFluxPlugin`] without `with_drag_balanced_faces`.
/// It changes no result. It leaves out the faces between ranks, so its number depends a little on their count.
///
/// The drag of each face's cells holds a pressure step. The watch sends that step through the flux in use and
/// compares the gas that passes for it with the mass flux of the cells. So it has the whole drag, with inertia, at
/// the present velocity, and the dissipation of the flux itself. The mean over the body is weighted by the step.
///
/// With constant states in the cells this is the share of the drag that is lost. With slopes the loss is
/// smaller, at the edges of the body, and depends on the limiter: where the watch finds 10 %, up to 7 % too much gas
/// passes a body of four cells.
#[derive(Clone, Debug)]
pub struct DragLossWatch {
    /// Share of the drag that plain faces with constant states lose, 0 to 1, at the last look, over all ranks.
    pub loss: f64,
    /// Share from which the watch warns: 0.05 with constant states, 0.1 with slopes.
    pub limit: f64,
    /// Whether it has warned.
    pub warned: bool,
    stages: u64,
}

impl DragLossWatch {
    fn new(limit: f64) -> Self {
        Self { loss: 0.0, limit, warned: false, stages: 0 }
    }
}

/// Pressure that the drag holds in one cell of width `h` \[m\] over that of a sound wave with the velocity of
/// the gas: `S = h D / (2 ε ρ c u)`, with the drag coefficient `rate = D / u` \[kg/(m³ s)\] of the cell, its void
/// fraction `eps`, and the intrinsic density `rho` and sound speed `c` of the gas. For Darcy's law it is
/// `ε h μ / (2 K ρ c)`.
///
/// An estimate before a run: plain HLLC faces with constant states keep about `1 / (1 + S)` of the drag, AUSM+-up
/// about `1 / (1 + S / 2)`. [`DragLossWatch`] measures it in the run.
///
/// Plain faces are accurate for `S` well below one. Otherwise use
/// [`VolumeAveragedMusclPlugin::with_drag_balanced_faces`], or cells smaller by the same factor.
pub fn drag_loss_number(h: f64, rate: f64, eps: f64, rho: f64, c: f64) -> f64 {
    h * rate / (2.0 * eps * rho * c)
}

/// `Flux` system of [`DragLossWatch`]. It looks after 1, 2, 4, 8, ... stages.
pub fn watch_drag_loss_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    flux: Res<RiemannFluxResource>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    forces: Option<ResMut<InterphaseForceField>>,
    mut watch: ResMut<DragLossWatch>,
) {
    let Some(mut forces) = forces.filter(|_| !watch.warned) else {
        return;
    };
    watch.stages += 1;
    // The drag of the stage that follows is kept if the next call is one that looks.
    let keep = (watch.stages + 1).is_power_of_two();
    let kept = std::mem::replace(&mut forces.scratch.gas_drag, keep.then(Default::default));
    if !watch.stages.is_power_of_two() || watch.stages == 1 {
        return;
    }
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    // Lost and whole flux, each times step and area, and the largest step with the width of its cell.
    let (mut lost, mut whole, mut most) = (0.0, 0.0, [0.0_f64, 0.0]);
    if let Some(drag) = kept.filter(|drag| drag.rate.len() == mesh.n_cells_total()) {
        mesh.for_each_face(&mut |f| {
            let axis = (0..3).find(|&a| f.area_normal[a] != 0.0).unwrap_or(0);
            let area = f.area_normal[axis].abs();
            if area == 0.0 || f.patch.is_some() || !mesh.is_local_cell(f.other) {
                return;
            }
            let gas = [f.owner, f.other].map(|c| state.u[c] * (1.0 / por.eps[c]));
            let held = [f.owner, f.other].map(|c| {
                let velocity = state.u[c].velocity()[axis];
                let force = drag.at_rest[c][axis] + drag.rate[c][axis] * velocity;
                force * mesh.cell_volume(c) / (area * por.eps[c])
            });
            // While gas in free motion slows down, no pressure holds the drag and nothing is lost.
            let p = gas.map(|u| eos.0.pressure(&u));
            let step = (0.5 * (held[0] + held[1])).abs().min((p[0] - p[1]).abs());
            if step <= 0.0 {
                return;
            }
            let mut n = [0.0; 3];
            n[axis] = 1.0;
            let part = (0.5 * step / p[0]).min(0.9);
            let (through, leak) = (gas[0].velocity()[axis] * gas[0].rho, |side: f64| {
                // The step in pressure alone: a step in density also shifts the mass flux, without any drag.
                let heat = side * part * (gas[0].rho_e - gas[0].kinetic_energy());
                let [l, r] = [heat, -heat].map(|heat| ConsVar { rho_e: gas[0].rho_e + heat, ..gas[0] });
                flux.0.flux_normal(&l, &r, &*eos.0, n).rho
            });
            // Half the difference of a step down and a step up is what the step alone drives.
            let leak = 0.5 * (leak(1.0) - leak(-1.0)).abs();
            let cells = 0.5 * (through + gas[1].velocity()[axis] * gas[1].rho).abs();
            lost += step * area * leak;
            whole += step * area * (leak + cells);
            if step > most[0] {
                most = [step, mesh.cell_volume(f.owner) / area];
            }
        });
    }
    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm.as_deref() {
        lost = comm.0.all_reduce_sum_f64(lost);
        whole = comm.0.all_reduce_sum_f64(whole);
        let step = -comm.0.all_reduce_min_f64(-most[0]);
        most[1] = -comm.0.all_reduce_min_f64(if most[0] == step { -most[1] } else { 0.0 });
    }
    #[cfg(feature = "mpi-routing")]
    let first = comm.as_deref().is_none_or(|comm| comm.0.rank() == 0);
    #[cfg(not(feature = "mpi-routing"))]
    let first = true;
    watch.loss = if whole > 0.0 { lost / whole } else { 0.0 };
    if watch.loss > watch.limit {
        watch.warned = true;
        forces.scratch.gas_drag = None;
        if first {
            // The leak grows with the width of the cells: loss / (1 - loss) is proportional to it.
            let odds = |loss: f64| loss / (1.0 - loss);
            eprintln!(
                "[peri_cfd] WARNING: with constant states in the cells, the faces lose about {:.0} % of the drag in \
                 the porous body (cells {:.2e} m wide); with slopes a part of that, near its edges. Gas then passes \
                 the body too easily. Use `with_drag_balanced_faces()` of the flux plugin, or cells below {:.0e} m.",
                100.0 * watch.loss,
                most[1],
                most[1] * odds(watch.limit) / odds(watch.loss.min(0.999)),
            );
        }
    }
}

/// Stores the mass flux `rho_flux` along `nhat` at the cell on the low side of the face.
#[inline(always)]
fn store_mass_flux(
    mass_flux: &mut Option<[Vec<f64>; 3]>,
    face: &field_core::Face,
    nhat: [f64; 3],
    rho_flux: f64,
) {
    if let Some(mass_flux) = mass_flux {
        let axis = if nhat[0] != 0.0 {
            0
        } else if nhat[1] != 0.0 {
            1
        } else {
            2
        };
        let forward = nhat[axis] > 0.0;
        let low = if forward { face.owner } else { face.other };
        mass_flux[axis][low] = if forward { rho_flux } else { -rho_flux };
    }
}

/// `Flux` system: 1st-order volume-averaged Euler flux divergence plus the
/// consistent well-balanced `p ∇ε` nozzle source term.
///
/// Under `--features mpi-routing`, when `impermeable_phi_threshold` is `Some`
/// and `grass_mpi::CommResource` is registered, cell-centered `∇ε` used by
/// [`interface_reflection_normal`] is halo-exchanged across MPI rank cuts so
/// curved impermeable interfaces remain rank-count invariant.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_flux_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    flux: Res<RiemannFluxResource>,
    cfg: Res<VolumeAveragedConfig>,
    bcs: Option<Res<BoundaryRegistry>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut bufs: Option<ResMut<PorousEulerSoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;
    let flux: &dyn RiemannFlux = &*flux.0;
    let bcs_ref = bcs.as_deref();

    let n_total = mesh.n_cells_total();
    let need_ref = cfg.impermeable_phi_threshold.is_some();
    let mut local_bufs;
    let b: &mut PorousEulerSoaBuffers = match bufs.as_deref_mut() {
        Some(b) => b,
        None => {
            local_bufs = PorousEulerSoaBuffers::default();
            &mut local_bufs
        }
    };
    b.prepare(n_total, need_ref);
    if need_ref {
        b.populate_ref_eps_gradients(
            &*mesh,
            &por,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref().map(|c| c.0.as_ref()),
        );
    }

    let grad_eps_x = &mut b.grad_eps_x;
    let grad_eps_y = &mut b.grad_eps_y;
    let grad_eps_z = &mut b.grad_eps_z;
    let ref_gx = &b.ref_grad_x;
    let ref_gy = &b.ref_grad_y;
    let ref_gz = &b.ref_grad_z;
    let mass_flux = &mut b.mass_flux;
    let drag_change = b.drag_change.as_ref();

    mesh.for_each_face(&mut |f| {
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];

        let eps_l = por.eps[f.owner];
        let eps_r = por.eps[f.other];

        let u_l = state.u[f.owner] * (1.0 / eps_l);
        let u_r = state.u[f.other] * (1.0 / eps_r);

        let inv_vo = area / mesh.cell_volume(f.owner);
        if f.patch.is_none() {
            if let Some(phi_th) = cfg.impermeable_phi_threshold {
                let lo_solid = 1.0 - eps_l >= phi_th;
                let hi_solid = 1.0 - eps_r >= phi_th;
                if lo_solid != hi_solid {
                    let mhat = interface_reflection_normal(
                        [ref_gx[f.owner], ref_gy[f.owner], ref_gz[f.owner]],
                        [ref_gx[f.other], ref_gy[f.other], ref_gz[f.other]],
                        nhat,
                        !lo_solid,
                    );
                    if !lo_solid {
                        // owner is gas, other is impermeable solid
                        let fn_gas =
                            projected_impermeable_gas_flux(u_l, eps_l, eos, flux, nhat, mhat, true);
                        state.rhs[f.owner] -= fn_gas * inv_vo;
                        store_mass_flux(mass_flux, f, nhat, 0.0);
                        grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                        grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                        grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                        if mesh.is_local_cell(f.other) {
                            let inv_vr = area / mesh.cell_volume(f.other);
                            let p_sol = eos.pressure(&u_r);
                            let fn_sol = ConsVar::new(
                                0.0,
                                eps_r * p_sol * nhat[0],
                                eps_r * p_sol * nhat[1],
                                eps_r * p_sol * nhat[2],
                                0.0,
                            );
                            state.rhs[f.other] += fn_sol * inv_vr;
                            grad_eps_x[f.other] -= eps_r * inv_vr * nhat[0];
                            grad_eps_y[f.other] -= eps_r * inv_vr * nhat[1];
                            grad_eps_z[f.other] -= eps_r * inv_vr * nhat[2];
                        }
                    } else {
                        // owner is impermeable solid, other is gas
                        let p_sol = eos.pressure(&u_l);
                        let fn_sol = ConsVar::new(
                            0.0,
                            eps_l * p_sol * nhat[0],
                            eps_l * p_sol * nhat[1],
                            eps_l * p_sol * nhat[2],
                            0.0,
                        );
                        state.rhs[f.owner] -= fn_sol * inv_vo;
                        store_mass_flux(mass_flux, f, nhat, 0.0);
                        grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                        grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                        grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                        if mesh.is_local_cell(f.other) {
                            let inv_vr = area / mesh.cell_volume(f.other);
                            let fn_gas = projected_impermeable_gas_flux(
                                u_r, eps_r, eos, flux, nhat, mhat, false,
                            );
                            state.rhs[f.other] += fn_gas * inv_vr;
                            grad_eps_x[f.other] -= eps_r * inv_vr * nhat[0];
                            grad_eps_y[f.other] -= eps_r * inv_vr * nhat[1];
                            grad_eps_z[f.other] -= eps_r * inv_vr * nhat[2];
                        }
                    }
                    return;
                }
            }
        } else if let Some(phi_th) = cfg.impermeable_phi_threshold {
            let is_periodic_face = f
                .patch
                .and_then(BoundarySide::from_index)
                .and_then(|s| bcs_ref.map(|b| b.is_periodic(s)))
                .unwrap_or(false);
            if !is_periodic_face && 1.0 - eps_l >= phi_th {
                // Impermeable solid cell touching a non-periodic domain boundary
                // (e.g., the end-cap of a fraction-defined slab at an inflow/outflow
                // patch): seal mass and energy flux and preserve uniform pressure.
                let p_sol = eos.pressure(&u_l);
                let fn_sol = ConsVar::new(
                    0.0,
                    eps_l * p_sol * nhat[0],
                    eps_l * p_sol * nhat[1],
                    eps_l * p_sol * nhat[2],
                    0.0,
                );
                state.rhs[f.owner] -= fn_sol * inv_vo;
                store_mass_flux(mass_flux, f, nhat, 0.0);
                grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                return;
            }
        }

        let eps_f = 0.5 * (eps_l + eps_r);
        let (u_l, u_r) = face_states(drag_change, &state.u, &por.eps, eos, f, nhat);
        let fn_ = flux.flux_normal(&u_l, &u_r, eos, nhat) * eps_f;

        state.rhs[f.owner] -= fn_ * inv_vo;
        store_mass_flux(mass_flux, f, nhat, fn_.rho);
        grad_eps_x[f.owner] += eps_f * inv_vo * nhat[0];
        grad_eps_y[f.owner] += eps_f * inv_vo * nhat[1];
        grad_eps_z[f.owner] += eps_f * inv_vo * nhat[2];

        if f.patch.is_none() && mesh.is_local_cell(f.other) {
            let inv_vr = area / mesh.cell_volume(f.other);
            state.rhs[f.other] += fn_ * inv_vr;
            grad_eps_x[f.other] -= eps_f * inv_vr * nhat[0];
            grad_eps_y[f.other] -= eps_f * inv_vr * nhat[1];
            grad_eps_z[f.other] -= eps_f * inv_vr * nhat[2];
        }
    });

    if cfg.enable_nozzle_term || cfg.enable_compaction_work {
        let has_deps_dt = cfg.enable_compaction_work && por.deps_dt.len() >= n_total;
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let p = eos.pressure(&u_intr);
            if cfg.enable_nozzle_term {
                state.rhs[c].rho_u += p * grad_eps_x[c];
                state.rhs[c].rho_v += p * grad_eps_y[c];
                state.rhs[c].rho_w += p * grad_eps_z[c];
            }
            if has_deps_dt {
                state.rhs[c].rho_e -= p * por.deps_dt[c];
            }
        }
    }
}

/// Plugin registering 1st-order volume-averaged Euler flux assembly and its
/// Riemann flux resource. Drop-in replacement for `cfd_solver::FluxPlugin`.
pub struct VolumeAveragedFluxPlugin<M: FvMesh> {
    flux: Arc<dyn RiemannFlux>,
    drag_balance: Option<SlopeEdit>,
    _marker: PhantomData<M>,
}

impl<M: FvMesh> VolumeAveragedFluxPlugin<M> {
    /// Construct with the given Riemann flux scheme (e.g. `Rusanov`, `Hllc`).
    pub fn new(flux: impl RiemannFlux + 'static) -> Self {
        Self {
            flux: Arc::new(flux),
            drag_balance: None,
            _marker: PhantomData,
        }
    }

    /// Opt in to face states that hold the drag of porous cells: see [`drag_balanced_faces_system`].
    pub fn with_drag_balanced_faces(mut self) -> Self
    where
        M: StructuredMesh,
    {
        self.drag_balance = Some(Arc::new(|app| {
            app.add_update_system(drag_balanced_faces_system::<M>, MeshScheduleSet::Flux);
        }));
        self
    }
}

impl<M: FvMesh> Plugin for VolumeAveragedFluxPlugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["riemann_flux"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(RiemannFluxResource(Arc::clone(&self.flux)));
        app.add_resource(PorousEulerSoaBuffers::default());
        app.add_setup_system(init_porosity_system::<M>, grass_app::ScheduleSetupSet::Setup);
        app.add_update_system(porosity_transient_system::<M>, MeshScheduleSet::PreHalo);
        app.add_update_system(porosity_boundary_system::<M>, MeshScheduleSet::Boundary);
        if let Some(add) = &self.drag_balance {
            add(app);
        } else {
            app.add_resource(DragLossWatch::new(0.05));
            app.add_update_system(watch_drag_loss_system::<M>, MeshScheduleSet::Flux);
        }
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
    /// Smooth differentiable van Albada TVD limiter (van Albada, van Leer &
    /// Roberts 1982): 2nd-order accurate on smooth flows without the `r = 1`
    /// slope kink that can stall steady-state residuals in a limit cycle.
    VanAlbada,
    /// Unlimited central slope `0.5 * (u_hi - u_lo)` (pure 2nd-order Fromm
    /// reconstruction for smooth-flow MMS verification without extremum clipping).
    Unlimited,
}

#[inline]
fn van_albada(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        return 0.0;
    }
    let a2 = a * a;
    let b2 = b * b;
    (a * b * (a + b)) / (a2 + b2 + 1e-30)
}

#[inline]
fn unlimited_central(a: f64, b: f64) -> f64 {
    0.5 * (a + b)
}

impl IntrinsicLimiter {
    /// Evaluate the scalar slope limiter on forward and backward differences
    /// `(a, b) = (u_{i+1} - u_i, u_i - u_{i-1})`.
    #[inline]
    pub fn limit(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Minmod => minmod(a, b),
            Self::MonotonizedCentral => monotonized_central(a, b),
            Self::VanAlbada => van_albada(a, b),
            Self::Unlimited => unlimited_central(a, b),
        }
    }
}

#[inline]
fn limited_slope_cons(fwd: ConsVar, bwd: ConsVar, limiter: IntrinsicLimiter) -> ConsVar {
    ConsVar::new(
        limiter.limit(fwd.rho, bwd.rho),
        limiter.limit(fwd.rho_u, bwd.rho_u),
        limiter.limit(fwd.rho_v, bwd.rho_v),
        limiter.limit(fwd.rho_w, bwd.rho_w),
        limiter.limit(fwd.rho_e, bwd.rho_e),
    )
}

#[inline]
fn mean_state(idx: &[usize], state: impl Fn(usize) -> ConsVar) -> Option<ConsVar> {
    if idx.is_empty() {
        return None;
    }
    let mut sum = ConsVar::ZERO;
    for &n in idx {
        sum += state(n);
    }
    Some(sum * (1.0 / idx.len() as f64))
}

/// Exact analytical positivity-preserving scaling factor `α ∈ [0, 1]` for a
/// conserved-variable increment `du` applied to a positive base state `u_base`:
///
/// ```text
///   u(α) = u_base + α * du
/// ```
///
/// Guarantees that the scaled state satisfies both:
/// - `u(α).rho >= rho_floor_frac * u_base.rho`
/// - `e_int(u(α)) >= e_int_floor_frac * e_int(u_base)`
///
/// where `e_int(u) = u.rho_e - 0.5 * |u.mom|² / u.rho` is the volumetric
/// internal energy (concave on `{rho > 0}`).
///
/// Key properties:
/// - **Bit-exact identity when benign**: returns `1.0` immediately whenever
///   `u_base + du` already satisfies both floors.
/// - **Closed-form, allocation-free, cancellation-free**: uses the exact
///   quadratic root of `g(α) = ρ(α) (E(α) - e_target) - ½ |m(α)|² = 0` with
///   zero iterations and zero `f64` atomics.
/// - **Exact steady-state fixed point**: for `du == 0` returns `1.0`, and for
///   any finite `du` with `u_base` strictly positive, returns `α > 0`.
#[inline]
pub fn positivity_preserving_increment_scale(
    u_base: &ConsVar,
    du: &ConsVar,
    rho_floor_frac: f64,
    e_int_floor_frac: f64,
) -> f64 {
    let rho0 = u_base.rho;
    if rho0 <= 0.0 || !rho0.is_finite() {
        return 1.0;
    }
    if !(du.rho.is_finite()
        && du.rho_u.is_finite()
        && du.rho_v.is_finite()
        && du.rho_w.is_finite()
        && du.rho_e.is_finite())
    {
        return 0.0;
    }
    let e_int0 = u_base.rho_e - u_base.kinetic_energy();
    if e_int0 <= 0.0 || !e_int0.is_finite() {
        return 1.0;
    }

    let eta_rho = rho_floor_frac.clamp(1e-6, 0.99);
    let eta_e = e_int_floor_frac.clamp(1e-6, 0.99);
    let rho_target = eta_rho * rho0;
    let e_target = eta_e * e_int0;

    // Fast path: check full increment (α = 1).
    let rho1 = rho0 + du.rho;
    if rho1 >= rho_target {
        let u1 = *u_base + *du;
        let e_int1 = u1.rho_e - u1.kinetic_energy();
        if e_int1 >= e_target && e_int1.is_finite() {
            return 1.0;
        }
    }

    // 1. Density positivity cap α_rho ∈ (0, 1].
    let alpha_rho = if rho1 >= rho_target {
        1.0
    } else {
        // du.rho < -(1 - eta_rho) * rho0 < 0
        (((1.0 - eta_rho) * rho0) / (-du.rho)).clamp(0.0, 1.0)
    };

    // Check internal energy at α = alpha_rho.
    let u_r = *u_base + *du * alpha_rho;
    let e_int_r = u_r.rho_e - u_r.kinetic_energy();
    if e_int_r >= e_target && e_int_r.is_finite() {
        return alpha_rho;
    }

    // 2. Solve g(α) = ρ(α) (E(α) - e_target) - ½ |m(α)|² = A α² + B α + C = 0
    //    on (0, alpha_rho). Because e_int(u(α)) is concave and g(0) = C > 0 > g(alpha_rho),
    //    there is a unique root in (0, alpha_rho).
    let c_quad = (1.0 - eta_e) * rho0 * e_int0;
    let b_quad = rho0 * du.rho_e + du.rho * (u_base.rho_e - e_target)
        - (u_base.rho_u * du.rho_u + u_base.rho_v * du.rho_v + u_base.rho_w * du.rho_w);
    let a_quad =
        du.rho * du.rho_e - 0.5 * (du.rho_u * du.rho_u + du.rho_v * du.rho_v + du.rho_w * du.rho_w);

    let alpha_e = if a_quad.abs() <= 1e-30 * (b_quad.abs() + c_quad) {
        if b_quad < 0.0 {
            -c_quad / b_quad
        } else {
            0.0
        }
    } else {
        let disc = (b_quad * b_quad - 4.0 * a_quad * c_quad).max(0.0).sqrt();
        if b_quad <= 0.0 {
            // Cancellation-free Citardauq root (valid for both A > 0 and A < 0).
            (2.0 * c_quad) / (-b_quad + disc)
        } else if a_quad < 0.0 {
            // B > 0, C > 0, A < 0: unique positive root is (B + sqrt(disc)) / (-2 A).
            (b_quad + disc) / (-2.0 * a_quad)
        } else {
            0.0
        }
    };

    // Apply 1% safety margin against floating-point round-off.
    (0.99 * alpha_e).clamp(0.0, alpha_rho)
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
    for (d, &val) in dx.iter().enumerate().skip(1) {
        if val.abs() > best {
            best = val.abs();
            axis = d;
        }
    }
    let sign = if dx[axis] >= 0.0 { 0.5 } else { -0.5 };
    let du = slopes[axis] * sign;
    let theta = positivity_preserving_increment_scale(&u_cell, &du, 0.05, 0.05);
    if theta == 1.0 {
        u_cell + du
    } else {
        u_cell + du * theta
    }
}

/// `Flux`, before [`volume_averaged_muscl_flux_system`] and after every wall and ghost cell is
/// written: compute limited MUSCL slopes on **intrinsic** conserved states `U_intr = U_ε / ε`,
/// and fill the first ghost layer on periodic axes and rank seams so both sides of a seam face
/// compute the same flux.
#[allow(clippy::too_many_arguments)]
pub fn compute_intrinsic_slopes_system<M: StructuredMesh + CartesianMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    limiter: Res<IntrinsicLimiter>,
    bcs: Option<Res<BoundaryRegistry>>,
    bufs: Option<Res<PorousEulerSoaBuffers>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut slopes: ResMut<IntrinsicMusclSlopes>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let n_total = mesh.n_cells_total();
    slopes.0.resize(n_total, [ConsVar::ZERO; 3]);
    let lim = *limiter;
    // Limit the differences between the states of two cells at their common face.
    let at_face = |c: usize, other: usize, axis: usize, side: f64| {
        let change = bufs.as_deref().and_then(|b| b.drag_change.as_ref());
        state_at_face(change, &state.u, &por.eps, &*eos.0, c, other, axis, side)
    };
    let limited = |axis: usize, c: usize, c_lo: usize, c_hi: usize| {
        let (u_hi, u_lo) = (at_face(c_hi, c, axis, -1.0), at_face(c_lo, c, axis, 1.0));
        limited_slope_cons(u_hi - at_face(c, c_hi, axis, 1.0), at_face(c, c_lo, axis, -1.0) - u_lo, lim)
    };

    for (c, of_cell) in slopes.0.iter_mut().enumerate() {
        if !mesh.is_local_cell(c) {
            *of_cell = [ConsVar::ZERO; 3];
            continue;
        }
        for (axis, slope_axis) in of_cell.iter_mut().enumerate() {
            let (c_hi, c_lo) = (mesh.axis_neighbors(c, axis, true), mesh.axis_neighbors(c, axis, false));
            // The neighbours and this cell, both at their common face.
            let across = |cells: &[usize], side: f64| {
                let others = mean_state(cells, |n| at_face(n, c, axis, -side))?;
                Some((others, mean_state(cells, |n| at_face(c, n, axis, side))?))
            };
            *slope_axis = match (across(c_hi, 1.0), across(c_lo, -1.0)) {
                (Some((u_hi, own_hi)), Some((u_lo, own_lo))) => {
                    limited_slope_cons(u_hi - own_hi, own_lo - u_lo, lim)
                }
                _ => ConsVar::ZERO,
            };
        }
    }

    // Populate 1st-ghost-layer axis-normal slopes when `ng >= 2` so both sides
    // of every MPI rank-boundary face (and periodic seam) reconstruct with the
    // exact same opposite-cell slope as a serial mesh.
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    if ng >= 2 {
        // X-axis 1st ghost layers: ir = ng - 1 and ir = ni + ng
        if ni > 0 {
            for k in 0..nk {
                for j in 0..nj {
                    for &ir in &[ng - 1, ni + ng] {
                        let c = mesh.idx_raw(ir, j + ng, k + ng);
                        let c_lo = mesh.idx_raw(ir - 1, j + ng, k + ng);
                        let c_hi = mesh.idx_raw(ir + 1, j + ng, k + ng);
                        slopes.0[c][0] = limited(0, c, c_lo, c_hi);
                    }
                }
            }
        }
        // Y-axis 1st ghost layers: jr = ng - 1 and jr = nj + ng
        if nj > 0 {
            for k in 0..nk {
                for i in 0..ni {
                    for &jr in &[ng - 1, nj + ng] {
                        let c = mesh.idx_raw(i + ng, jr, k + ng);
                        let c_lo = mesh.idx_raw(i + ng, jr - 1, k + ng);
                        let c_hi = mesh.idx_raw(i + ng, jr + 1, k + ng);
                        slopes.0[c][1] = limited(1, c, c_lo, c_hi);
                    }
                }
            }
        }
        // Z-axis 1st ghost layers: kr = ng - 1 and kr = nk + ng
        if nk > 0 {
            for j in 0..nj {
                for i in 0..ni {
                    for &kr in &[ng - 1, nk + ng] {
                        let c = mesh.idx_raw(i + ng, j + ng, kr);
                        let c_lo = mesh.idx_raw(i + ng, j + ng, kr - 1);
                        let c_hi = mesh.idx_raw(i + ng, j + ng, kr + 1);
                        slopes.0[c][2] = limited(2, c, c_lo, c_hi);
                    }
                }
            }
        }
    } else if let Some(bcs) = bcs {
        // Fallback for single-ghost-layer (`ng == 1`) serial periodic runs:
        // wrap interior-edge slopes into the 1st ghost layer.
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

    // One ghost layer cannot hold the stencil of a ghost's slope, so its owner sends it.
    #[cfg(feature = "mpi-routing")]
    if ng < 2 {
        if let Some(comm) = comm.as_deref() {
            slopes.exchange(mesh.halo_plan(), comm.0.as_ref());
        }
    }
}

/// `Flux` system: 2nd-order MUSCL volume-averaged Euler flux divergence plus
/// consistent well-balanced `p ∇ε` nozzle source term.
///
/// Under `--features mpi-routing`, when `impermeable_phi_threshold` is `Some`
/// and `grass_mpi::CommResource` is registered, cell-centered `∇ε` used by
/// [`interface_reflection_normal`] is halo-exchanged across MPI rank cuts so
/// curved impermeable interfaces remain rank-count invariant.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_muscl_flux_system<M: CartesianMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    flux: Res<RiemannFluxResource>,
    slopes: Res<IntrinsicMusclSlopes>,
    cfg: Res<VolumeAveragedConfig>,
    qs_bufs: Option<Res<QuasiSteadySoaBuffers>>,
    bcs: Option<Res<BoundaryRegistry>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut bufs: Option<ResMut<PorousEulerSoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;
    let flux: &dyn RiemannFlux = &*flux.0;
    let slopes = &slopes.0;
    let bcs_ref = bcs.as_deref();
    let low_mach_mode = bufs
        .as_deref()
        .map_or(LowMachFluxMode::Standard, PorousEulerSoaBuffers::low_mach_flux);
    let ws_flux_cfg: Option<WeissSmithPrecondConfig> = match low_mach_mode {
        LowMachFluxMode::Standard => None,
        LowMachFluxMode::WeissSmithAuto => {
            qs_bufs.as_deref().and_then(|b| match b.active_precond {
                LowMachPrecond::WeissSmith(ws) => Some(ws),
                LowMachPrecond::None => None,
            })
        }
        LowMachFluxMode::WeissSmith(ws) => Some(ws),
    };

    let n_total = mesh.n_cells_total();
    let need_ref = cfg.impermeable_phi_threshold.is_some();
    let mut local_bufs;
    let b: &mut PorousEulerSoaBuffers = match bufs.as_deref_mut() {
        Some(b) => b,
        None => {
            local_bufs = PorousEulerSoaBuffers::default();
            &mut local_bufs
        }
    };
    b.prepare(n_total, need_ref);
    if need_ref {
        b.populate_ref_eps_gradients(
            &*mesh,
            &por,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref().map(|c| c.0.as_ref()),
        );
    }

    let grad_eps_x = &mut b.grad_eps_x;
    let grad_eps_y = &mut b.grad_eps_y;
    let grad_eps_z = &mut b.grad_eps_z;
    let ref_gx = &b.ref_grad_x;
    let ref_gy = &b.ref_grad_y;
    let ref_gz = &b.ref_grad_z;
    let mass_flux = &mut b.mass_flux;
    let drag_change = b.drag_change.as_ref();

    mesh.for_each_face(&mut |f| {
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];

        let eps_l = por.eps[f.owner];
        let eps_r = por.eps[f.other];

        let u_owner_intr = state.u[f.owner] * (1.0 / eps_l);
        let u_other_intr = state.u[f.other] * (1.0 / eps_r);

        let interior = f.patch.is_none();
        let inv_vo = area / mesh.cell_volume(f.owner);
        if interior {
            if let Some(phi_th) = cfg.impermeable_phi_threshold {
                let lo_solid = 1.0 - eps_l >= phi_th;
                let hi_solid = 1.0 - eps_r >= phi_th;
                if lo_solid != hi_solid {
                    let mhat = interface_reflection_normal(
                        [ref_gx[f.owner], ref_gy[f.owner], ref_gz[f.owner]],
                        [ref_gx[f.other], ref_gy[f.other], ref_gz[f.other]],
                        nhat,
                        !lo_solid,
                    );
                    if !lo_solid {
                        let fn_gas = projected_impermeable_gas_flux_impl(
                            u_owner_intr,
                            eps_l,
                            eos,
                            flux,
                            ws_flux_cfg.as_ref(),
                            nhat,
                            mhat,
                            true,
                        );
                        state.rhs[f.owner] -= fn_gas * inv_vo;
                        store_mass_flux(mass_flux, f, nhat, 0.0);
                        grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                        grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                        grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                        if mesh.is_local_cell(f.other) {
                            let inv_vr = area / mesh.cell_volume(f.other);
                            let p_sol = eos.pressure(&u_other_intr);
                            let fn_sol = ConsVar::new(
                                0.0,
                                eps_r * p_sol * nhat[0],
                                eps_r * p_sol * nhat[1],
                                eps_r * p_sol * nhat[2],
                                0.0,
                            );
                            state.rhs[f.other] += fn_sol * inv_vr;
                            grad_eps_x[f.other] -= eps_r * inv_vr * nhat[0];
                            grad_eps_y[f.other] -= eps_r * inv_vr * nhat[1];
                            grad_eps_z[f.other] -= eps_r * inv_vr * nhat[2];
                        }
                    } else {
                        let p_sol = eos.pressure(&u_owner_intr);
                        let fn_sol = ConsVar::new(
                            0.0,
                            eps_l * p_sol * nhat[0],
                            eps_l * p_sol * nhat[1],
                            eps_l * p_sol * nhat[2],
                            0.0,
                        );
                        state.rhs[f.owner] -= fn_sol * inv_vo;
                        store_mass_flux(mass_flux, f, nhat, 0.0);
                        grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                        grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                        grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                        if mesh.is_local_cell(f.other) {
                            let inv_vr = area / mesh.cell_volume(f.other);
                            let fn_gas = projected_impermeable_gas_flux_impl(
                                u_other_intr,
                                eps_r,
                                eos,
                                flux,
                                ws_flux_cfg.as_ref(),
                                nhat,
                                mhat,
                                false,
                            );
                            state.rhs[f.other] += fn_gas * inv_vr;
                            grad_eps_x[f.other] -= eps_r * inv_vr * nhat[0];
                            grad_eps_y[f.other] -= eps_r * inv_vr * nhat[1];
                            grad_eps_z[f.other] -= eps_r * inv_vr * nhat[2];
                        }
                    }
                    return;
                }
            }
        } else if let Some(phi_th) = cfg.impermeable_phi_threshold {
            let is_periodic_face = f
                .patch
                .and_then(BoundarySide::from_index)
                .and_then(|s| bcs_ref.map(|b| b.is_periodic(s)))
                .unwrap_or(false);
            if !is_periodic_face && 1.0 - eps_l >= phi_th {
                // Impermeable solid cell touching a non-periodic domain boundary
                // (e.g., the end-cap of a fraction-defined slab at an inflow/outflow
                // patch): seal mass and energy flux and preserve uniform pressure.
                let p_sol = eos.pressure(&u_owner_intr);
                let fn_sol = ConsVar::new(
                    0.0,
                    eps_l * p_sol * nhat[0],
                    eps_l * p_sol * nhat[1],
                    eps_l * p_sol * nhat[2],
                    0.0,
                );
                state.rhs[f.owner] -= fn_sol * inv_vo;
                store_mass_flux(mass_flux, f, nhat, 0.0);
                grad_eps_x[f.owner] += eps_l * inv_vo * nhat[0];
                grad_eps_y[f.owner] += eps_l * inv_vo * nhat[1];
                grad_eps_z[f.owner] += eps_l * inv_vo * nhat[2];
                return;
            }
        }

        let eps_f = 0.5 * (eps_l + eps_r);
        let is_periodic_face = f
            .patch
            .and_then(BoundarySide::from_index)
            .and_then(|s| bcs_ref.map(|b| b.is_periodic(s)))
            .unwrap_or(false);
        let reconstruct = interior || is_periodic_face;
        let (face_l, face_r) = face_states(drag_change, &state.u, &por.eps, eos, f, nhat);
        let u_l = if reconstruct {
            reconstruct_intrinsic(
                face_l,
                &slopes[f.owner],
                f.centroid,
                mesh.cell_centroid(f.owner),
            )
        } else {
            u_owner_intr
        };
        let u_r = if reconstruct {
            reconstruct_intrinsic(
                face_r,
                &slopes[f.other],
                f.centroid,
                mesh.cell_centroid(f.other),
            )
        } else {
            u_other_intr
        };
        let fn_ = if let Some(ref ws_cfg) = ws_flux_cfg {
            weiss_smith_preconditioned_flux_normal(&u_l, &u_r, eos, nhat, ws_cfg) * eps_f
        } else {
            flux.flux_normal(&u_l, &u_r, eos, nhat) * eps_f
        };

        state.rhs[f.owner] -= fn_ * inv_vo;
        store_mass_flux(mass_flux, f, nhat, fn_.rho);
        grad_eps_x[f.owner] += eps_f * inv_vo * nhat[0];
        grad_eps_y[f.owner] += eps_f * inv_vo * nhat[1];
        grad_eps_z[f.owner] += eps_f * inv_vo * nhat[2];

        if interior && mesh.is_local_cell(f.other) {
            let inv_vr = area / mesh.cell_volume(f.other);
            state.rhs[f.other] += fn_ * inv_vr;
            grad_eps_x[f.other] -= eps_f * inv_vr * nhat[0];
            grad_eps_y[f.other] -= eps_f * inv_vr * nhat[1];
            grad_eps_z[f.other] -= eps_f * inv_vr * nhat[2];
        }
    });

    if cfg.enable_nozzle_term || cfg.enable_compaction_work {
        let has_deps_dt = cfg.enable_compaction_work && por.deps_dt.len() >= n_total;
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let p = eos.pressure(&u_intr);
            if cfg.enable_nozzle_term {
                state.rhs[c].rho_u += p * grad_eps_x[c];
                state.rhs[c].rho_v += p * grad_eps_y[c];
                state.rhs[c].rho_w += p * grad_eps_z[c];
            }
            if has_deps_dt {
                state.rhs[c].rho_e -= p * por.deps_dt[c];
            }
        }
    }
}

type SlopeEdit = Arc<dyn Fn(&mut App) + Send + Sync>;

/// Plugin registering 2nd-order MUSCL volume-averaged Euler flux assembly and
/// its Riemann flux resource. Drop-in replacement for `cfd_solver::MusclPlugin`.
///
/// Slopes and flux both run in `Flux`, one after the other, so the slopes see the cells of immersed
/// walls and other ghosts that are written in `PreFlux`, whatever the order of the plugins.
pub struct VolumeAveragedMusclPlugin<M: StructuredMesh + CartesianMesh> {
    flux: Arc<dyn RiemannFlux>,
    /// Slope limiter applied to intrinsic conserved variables.
    pub limiter: IntrinsicLimiter,
    /// Opt-in low-Mach preconditioned Riemann flux mode (default:
    /// [`LowMachFluxMode::Standard`]).
    pub low_mach_flux: LowMachFluxMode,
    drag_balanced_faces: bool,
    slope_edits: Vec<SlopeEdit>,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh + CartesianMesh> VolumeAveragedMusclPlugin<M> {
    /// Construct with the given Riemann flux scheme and slope limiter
    /// (defaults to [`LowMachFluxMode::Standard`]).
    pub fn new(flux: impl RiemannFlux + 'static, limiter: IntrinsicLimiter) -> Self {
        Self {
            flux: Arc::new(flux),
            limiter,
            low_mach_flux: LowMachFluxMode::Standard,
            drag_balanced_faces: false,
            slope_edits: Vec::new(),
            _marker: PhantomData,
        }
    }

    /// Opt in to face states that hold the drag of porous cells: see [`drag_balanced_faces_system`].
    pub fn with_drag_balanced_faces(mut self) -> Self {
        self.drag_balanced_faces = true;
        self
    }

    /// Add a system that changes the [`IntrinsicMusclSlopes`] between slopes and flux. `add` must
    /// register it in `MeshScheduleSet::Flux`.
    pub fn with_slope_edit(mut self, add: impl Fn(&mut App) + Send + Sync + 'static) -> Self {
        self.slope_edits.push(Arc::new(add));
        self
    }

    /// Configure the opt-in low-Mach preconditioned Riemann flux mode.
    pub fn with_low_mach_flux(mut self, mode: LowMachFluxMode) -> Self {
        self.low_mach_flux = mode;
        self
    }

    /// Opt in to automatic Weiss–Smith low-Mach preconditioned HLLC fluxes
    /// ([`LowMachFluxMode::WeissSmithAuto`]), activating
    /// [`weiss_smith_preconditioned_flux_normal`] whenever
    /// [`QuasiSteadySoaBuffers`] has [`LowMachPrecond::WeissSmith`] active.
    pub fn with_weiss_smith_flux(self) -> Self {
        self.with_low_mach_flux(LowMachFluxMode::WeissSmithAuto)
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
        app.add_resource(PorousEulerSoaBuffers::with_low_mach_flux(
            self.low_mach_flux,
        ));
        app.add_setup_system(init_porosity_system::<M>, grass_app::ScheduleSetupSet::Setup);
        app.add_update_system(porosity_transient_system::<M>, MeshScheduleSet::PreHalo);
        app.add_update_system(porosity_boundary_system::<M>, MeshScheduleSet::Boundary);
        if self.drag_balanced_faces {
            app.add_update_system(drag_balanced_faces_system::<M>, MeshScheduleSet::Flux);
        } else {
            app.add_resource(DragLossWatch::new(0.1));
            app.add_update_system(watch_drag_loss_system::<M>, MeshScheduleSet::Flux);
        }
        app.add_update_system(
            compute_intrinsic_slopes_system::<M>,
            MeshScheduleSet::Flux,
        );
        self.slope_edits.iter().for_each(|add| add(app));
        app.add_update_system(
            volume_averaged_muscl_flux_system::<M>,
            MeshScheduleSet::Flux,
        );
    }
}

// ─── Positivity-preserving porous RHS limiter ────────────────────────────────

/// Schedule label for [`porous_positivity_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
pub const POROUS_POSITIVITY_PRE_UPDATE_LABEL: &str = "peri_cfd::porous_positivity_pre_update";

/// Configuration for [`porous_positivity_pre_update_system`] and
/// [`PorousPositivityPlugin`].
///
/// On each explicit RK substage (Forward Euler, RK2, Shu–Osher TVD-RK3),
/// enforces that every owned cell's Euler trial update `U_c + dt * R_c` remains
/// strictly inside the convex admissible set `{ρ > 0, e_int > 0}` by scaling
/// `state.rhs[c]` by the exact analytical factor `α_c ∈ (0, 1]` from
/// [`positivity_preserving_increment_scale`].
///
/// Because TVD-RK3 and RK2 stages are convex combinations of `U^n` and
/// `U^(k) + dt * R(U^(k))`, keeping every substage trial update positive
/// mathematically eliminates Stage-1, Stage-2, and Stage-3 positivity failures
/// (`ρ <= 0` or `e_int <= 0`) across sharp low-pressure porous–fluid shoulder
/// interfaces while:
/// - leaving benign cells (`α_c == 1.0`) bit-for-bit unchanged;
/// - preserving the exact discrete steady-state fixed point `R(U*) == 0`;
/// - operating purely cell-locally with zero heap allocations and zero `f64`
///   atomics (bit-for-bit MPI decomposition invariant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PorousPositivityConfig {
    /// Minimum retained bulk density fraction per RK substage
    /// (`ρ_trial >= rho_floor_frac * ρ_c`, default `0.25`).
    pub rho_floor_frac: f64,
    /// Minimum retained bulk internal energy fraction per RK substage
    /// (`e_int_trial >= e_int_floor_frac * e_int_c`, default `0.25`).
    pub e_int_floor_frac: f64,
    /// Whether to also verify `eos.pressure(&u_intr_trial) > 0` (useful for
    /// non-ideal / thermally-perfect EOS with non-zero reference energy;
    /// defaults to `true`).
    pub check_eos_pressure: bool,
}

impl Default for PorousPositivityConfig {
    fn default() -> Self {
        Self {
            rho_floor_frac: 0.25,
            e_int_floor_frac: 0.25,
            check_eos_pressure: true,
        }
    }
}

/// Per-stage and cumulative diagnostics recorded by
/// [`porous_positivity_pre_update_system`].
///
/// All values are those of the owned cells of this rank. For the whole mesh, sum the counts over the
/// ranks and take the minimum of the factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PorousPositivityStats {
    /// Number of owned cells limited (`α_c < 1.0`) on the most recent RK stage.
    pub stage_limited_cells: usize,
    /// Minimum scaling factor `α_c ∈ [0, 1]` applied on the most recent RK stage.
    pub stage_min_alpha: f64,
    /// Cumulative number of `(cell, stage)` limit events since startup.
    pub total_limited_cell_stages: u64,
    /// Minimum scaling factor `α_c` observed across all stages since startup.
    pub run_min_alpha: f64,
}

impl Default for PorousPositivityStats {
    fn default() -> Self {
        Self {
            stage_limited_cells: 0,
            stage_min_alpha: 1.0,
            total_limited_cell_stages: 0,
            run_min_alpha: 1.0,
        }
    }
}

/// `MeshScheduleSet::PreUpdate` system: cell-local positivity-preserving RHS
/// limiter guaranteeing `ρ > 0` and `e_int > 0` (and `p > 0`) on every RK
/// stage without altering benign cells or steady-state fixed points.
#[allow(clippy::too_many_arguments)]
pub fn porous_positivity_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    cfg: Res<PorousPositivityConfig>,
    eos: Option<Res<EosResource>>,
    mut stats: Option<ResMut<PorousPositivityStats>>,
) {
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por_opt = reg.get::<PorosityField>();
    let eos_ref = if cfg.check_eos_pressure {
        eos.as_deref().map(|e| &*e.0)
    } else {
        None
    };

    let n_total = mesh.n_cells_total();
    let mut stage_limited = 0usize;
    let mut stage_min_alpha = 1.0f64;

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let u_c = state.u[c];
        let du = state.rhs[c] * dt;
        let mut alpha = positivity_preserving_increment_scale(
            &u_c,
            &du,
            cfg.rho_floor_frac,
            cfg.e_int_floor_frac,
        );

        if let Some(eos_r) = eos_ref {
            let eps = por_opt
                .as_deref()
                .and_then(|p| p.eps.get(c).copied())
                .unwrap_or(1.0)
                .max(1e-12);
            let inv_eps = 1.0 / eps;
            let mut u_trial = if alpha == 1.0 {
                u_c + du
            } else {
                u_c + du * alpha
            };
            if u_trial.rho > 0.0 {
                let p_trial = eos_r.pressure(&(u_trial * inv_eps));
                if !(p_trial > 0.0 && p_trial.is_finite()) {
                    for _ in 0..16 {
                        alpha *= 0.5;
                        u_trial = u_c + du * alpha;
                        let p_t = eos_r.pressure(&(u_trial * inv_eps));
                        if p_t > 0.0 && p_t.is_finite() {
                            break;
                        }
                    }
                }
            }
        }

        if alpha < 1.0 {
            state.rhs[c] = state.rhs[c] * alpha;
            stage_limited += 1;
            if alpha < stage_min_alpha {
                stage_min_alpha = alpha;
            }
        }
    }

    if let Some(st) = stats.as_deref_mut() {
        st.stage_limited_cells = stage_limited;
        st.stage_min_alpha = stage_min_alpha;
        st.total_limited_cell_stages += stage_limited as u64;
        if stage_min_alpha < st.run_min_alpha {
            st.run_min_alpha = stage_min_alpha;
        }
    }
}

/// Plugin registering [`PorousPositivityConfig`], [`PorousPositivityStats`],
/// and [`porous_positivity_pre_update_system`] in `MeshScheduleSet::PreUpdate`
/// strictly after all porous preconditioning and LTS systems.
pub struct PorousPositivityPlugin<M: FvMesh> {
    /// Positivity limiter configuration.
    pub config: PorousPositivityConfig,
    _marker: PhantomData<M>,
}

impl<M: FvMesh> Default for PorousPositivityPlugin<M> {
    fn default() -> Self {
        Self::new(PorousPositivityConfig::default())
    }
}

impl<M: FvMesh> PorousPositivityPlugin<M> {
    /// Construct with the given [`PorousPositivityConfig`].
    pub fn new(config: PorousPositivityConfig) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> Plugin for PorousPositivityPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        app.add_resource(PorousPositivityStats::default());
        app.add_update_system(
            porous_positivity_pre_update_system::<M>
                .label(POROUS_POSITIVITY_PRE_UPDATE_LABEL)
                .after(crate::quasi_steady::DUAL_TIME_PRE_UPDATE_LABEL)
                .after(crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL)
                .after(crate::drag::POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL)
                .after(crate::quasi_steady::DARCY_PRESSURE_SMOOTHER_LABEL)
                .after(crate::axisym::AXISYM_LTS_PRE_UPDATE_LABEL)
                .after(crate::viscous_porous::SOLID_CELL_DIFFUSIVE_PRECOND_LABEL),
            MeshScheduleSet::PreUpdate,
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
    for (c, rhs_c) in state.rhs.iter_mut().enumerate().take(mesh.n_cells_total()) {
        if !mesh.is_local_cell(c) {
            continue;
        }
        *rhs_c += (mms.0)(mesh.cell_centroid(c), t);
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

// ─── Re-exported volume-averaged subsonic boundary conditions ────────────────

pub use crate::boundary::{PorousPressureOutlet, PorousSubsonicInflow};

#[cfg(test)]
mod tests {
    use super::*;
    use cfd_eos::IdealGas;
    use cfd_riemann::Hllc;
    use cfd_state::PrimVar;

    #[test]
    fn projected_slip_reflection_matches_cartesian_on_planar_wall() {
        let eos = IdealGas::air();
        let flux = Hllc;
        let prim = PrimVar::new(1.2, 500.0, 200.0, 0.0, 1.0e5, 300.0);
        let u = eos.prim_to_cons(&prim);
        let nhat = [1.0, 0.0, 0.0];
        let f_proj = projected_impermeable_gas_flux(u, 0.9, &eos, &flux, nhat, nhat, true);
        let u_refl = reflect_normal_velocity(u, nhat);
        let mut f_cart = flux.flux_normal(&u, &u_refl, &eos, nhat) * 0.9;
        f_cart.rho = 0.0;
        f_cart.rho_e = 0.0;
        assert_eq!(f_proj.rho, 0.0);
        assert_eq!(f_proj.rho_e, 0.0);
        assert!((f_proj.rho_u - f_cart.rho_u).abs() < 1e-9 * f_cart.rho_u.abs());
        assert_eq!(f_proj.rho_v, 0.0);
        assert_eq!(f_proj.rho_w, 0.0);
    }

    #[test]
    fn projected_slip_reflection_eliminates_tangential_staircase_compression() {
        let eos = IdealGas::air();
        let flux = Hllc;
        let p0 = 1.0e5;
        let t0 = 300.0;
        let rho0 = p0 / (eos.r_gas * t0);

        // 60-degree shoulder: interface normal pointing into solid is
        // mhat = (cos 60°, -sin 60°, 0) = (0.5, -sqrt(3)/2, 0).
        // Purely tangential supersonic flow along the shoulder has u · mhat == 0.
        let mhat = [0.5, -(3.0_f64.sqrt()) * 0.5, 0.0];
        let speed = 1200.0;
        let u_tan = eos.prim_to_cons(&PrimVar::new(
            rho0,
            speed * (3.0_f64.sqrt()) * 0.5,
            speed * 0.5,
            0.0,
            p0,
            t0,
        ));
        let nhat_x = [1.0, 0.0, 0.0];
        let f_proj = projected_impermeable_gas_flux(u_tan, 1.0, &eos, &flux, nhat_x, mhat, true);
        assert_eq!(f_proj.rho, 0.0);
        assert_eq!(f_proj.rho_e, 0.0);
        assert!(
            (f_proj.rho_u - p0).abs() < 1e-8 * p0,
            "tangential flow should feel pure static pressure p0={p0}, got {}",
            f_proj.rho_u
        );
        assert_eq!(f_proj.rho_v, 0.0);

        // Also check 90-degree crest (mhat = (0, -1, 0) on vertical face nhat = (1, 0, 0)):
        // interface_reflection_normal must preserve mhat rather than falling back to nhat.
        let m90 = interface_reflection_normal([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], nhat_x, true);
        assert!((m90[0]).abs() < 1e-12 && (m90[1] + 1.0).abs() < 1e-12);
        let u_horiz = eos.prim_to_cons(&PrimVar::new(rho0, speed, 0.0, 0.0, p0, t0));
        let f_90 = projected_impermeable_gas_flux(u_horiz, 1.0, &eos, &flux, nhat_x, m90, true);
        assert!(
            (f_90.rho_u - p0).abs() < 1e-8 * p0,
            "90-deg crest flow should feel pure static pressure p0={p0}, got {}",
            f_90.rho_u
        );
    }

    #[test]
    fn projected_slip_reflection_preserves_quiescent_pressure_both_orientations() {
        let eos = IdealGas::air();
        let flux = Hllc;
        let p0 = 2.5e5;
        let t0 = 400.0;
        let rho0 = p0 / (eos.r_gas * t0);
        let u_rest = eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));
        let nhat = [0.0, 1.0, 0.0];
        let mhat = [0.6, 0.8, 0.0];
        for owner_is_gas in [true, false] {
            let f = projected_impermeable_gas_flux(
                u_rest,
                0.75,
                &eos,
                &flux,
                nhat,
                mhat,
                owner_is_gas,
            );
            assert_eq!(f.rho, 0.0);
            assert_eq!(f.rho_e, 0.0);
            assert!((f.rho_v - 0.75 * p0).abs() < 1e-10 * p0);
        }
    }

    #[test]
    fn curved_interface_normal_depends_on_both_side_gradients() {
        use field_core::{UniformMesh, UniformMeshConfig};

        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 8,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.008, 0.008, 0.001],
            ng: 2,
            ..Default::default()
        });
        let eps_fn = |x: Vec3| -> f64 {
            let dx = x[0] - 0.0020;
            let dy = x[1] - 0.0038;
            let r = (dx * dx + dy * dy).sqrt();
            if r <= 0.0015 {
                0.05
            } else if r >= 0.0035 {
                1.0
            } else {
                0.05 + 0.95 * (r - 0.0015) / 0.0020
            }
        };
        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, eps_fn);

        let mut bufs = PorousEulerSoaBuffers::default();
        bufs.prepare(mesh.n_cells_total(), true);
        bufs.populate_ref_eps_gradients(
            &mesh,
            &por,
            #[cfg(feature = "mpi-routing")]
            None,
        );

        // Verify that along the curved phi = 0.5 boundary straddling x = 0.004
        // (i = 3 | 4), dropping the opposite cell's gradient (as occurred across
        // an MPI rank seam before halo exchange) perturbs `interface_reflection_normal`.
        let phi_th = 0.5;
        let ng = mesh.n_ghost();
        let nhat = [1.0, 0.0, 0.0];
        let mut saw_straddling_with_perturbation = false;
        for j in 0..8 {
            let c_lo = mesh.idx_raw(3 + ng, j + ng, ng);
            let c_hi = mesh.idx_raw(4 + ng, j + ng, ng);
            let lo_solid = 1.0 - por.eps[c_lo] >= phi_th;
            let hi_solid = 1.0 - por.eps[c_hi] >= phi_th;
            if lo_solid != hi_solid {
                let g_lo = [bufs.ref_grad_x[c_lo], bufs.ref_grad_y[c_lo], bufs.ref_grad_z[c_lo]];
                let g_hi = [bufs.ref_grad_x[c_hi], bufs.ref_grad_y[c_hi], bufs.ref_grad_z[c_hi]];
                let m_full = interface_reflection_normal(g_lo, g_hi, nhat, !lo_solid);
                let m_zero_ghost =
                    interface_reflection_normal(g_lo, [0.0; 3], nhat, !lo_solid);
                let diff = ((m_full[0] - m_zero_ghost[0]).powi(2)
                    + (m_full[1] - m_zero_ghost[1]).powi(2)
                    + (m_full[2] - m_zero_ghost[2]).powi(2))
                .sqrt();
                if diff > 1e-3 {
                    saw_straddling_with_perturbation = true;
                }
            }
        }
        assert!(
            saw_straddling_with_perturbation,
            "expected curved solid boundary at i=3|4 to have non-trivial ghost-gradient sensitivity"
        );
    }
}
