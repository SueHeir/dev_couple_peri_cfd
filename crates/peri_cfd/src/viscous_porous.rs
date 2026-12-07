//! Volume-averaged Navier–Stokes viscous/conductive flux operator and
//! combined inviscid + diffusive CFL time-step bound for porous-overlap CFD.
//!
//! ## Governing equations
//!
//! For a compressible ideal gas occupying void fraction `ε(x, t) = 1 - φ(x, t)`
//! (`0 < ε ≤ 1`), the volume-averaged viscous stress divergence, shear work,
//! and Fourier heat conduction enter the momentum and total-energy equations as
//!
//! ```text
//!   RHS_mom,visc = ∇ · (f_ε τ)
//!   RHS_eng,visc = ∇ · (f_ε (τ · u - q))
//! ```
//!
//! where `τ` is the Newtonian viscous stress tensor under Stokes' hypothesis,
//! `q = -k ∇T` is the Fourier heat flux with `k = c_p μ / Pr`, and `f_ε` is the
//! symmetric face porosity factor controlled by [`ViscousPorosityScaling`].
//!
//! Because `CfdState.u` stores volume-averaged conserved variables
//! `U_ε = ε U_intr` and an ideal gas's velocity `u` and temperature `T` are
//! homogeneous of degree 0 in `ConsVar`, the intrinsic primitives and transport
//! coefficients `(u, T, μ(T), k(T))` are invariant to `ε`. Consequently, this
//! module delegates the cell-state construction and face-flux evaluation
//! directly to [`cfd_solver::viscous_cell_states_pr`] and
//! [`cfd_solver::viscous_face_flux`].
//!
//! ## Key properties
//!
//! - **Exact conservation**: each interior face is evaluated from the canonical
//!   `(lo, hi)` cell pair with a symmetric `f_ε(ε_lo, ε_hi)`, so `Σ_c V_c RHS_c`
//!   telescopes bit-identically to the physical boundary fluxes.
//! - **Free-stream preservation**: for any uniform intrinsic state
//!   `(ρ_∞, u_∞, T_∞)` and any spatially varying porosity field `ε(x)` (smooth
//!   or discontinuous), all velocity and temperature differences vanish, so the
//!   viscous/conductive RHS is zero to machine precision.
//! - **Uniform-porosity limit**: at uniform `ε = 1` the operator matches
//!   [`cfd_solver::assemble_viscous_pr`] to machine precision for all scaling
//!   modes; at uniform `ε = ε_0` the `FaceEps` and `InterfaceAware` modes match
//!   `ε_0` times [`cfd_solver::assemble_viscous_pr`].
//! - **Diffusive CFL bound**: [`volume_averaged_cfl_system`] enforces the
//!   combined inviscid + volume-averaged diffusive stability bound, accounting
//!   for the face-to-cell porosity ratio `max_f(f_ε) / ε_c` and (optionally)
//!   point-implicit Darcy–Forchheimer drag and point-implicit LTNE damping in
//!   porous cells, with MPI global minimum reduction when `mpi-routing` is
//!   enabled.
//!
//! ## MPI note
//!
//! Because this operator delegates directly to
//! [`cfd_solver::viscous_cell_states_pr`] and [`cfd_solver::viscous_face_flux`],
//! it inherits `cfd_solver`'s exact ghost-cell gradient convention: normal
//! velocity derivatives, Fourier heat conduction, discrete conservation, and
//! the global CFL time step are rank-count invariant to machine precision,
//! whereas non-constant tangential velocity gradients at MPI subdomain cuts use
//! the one-sided owned-cell gradient (see [`cfd_solver::assemble_viscous`]).

use std::marker::PhantomData;

use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_solver::{
    axis_centre_coords, inviscid_lambda, viscous_cell_states_pr, viscous_face_flux, RkStage,
    SolverConfig, SolverState,
};
use cfd_state::{CfdState, ConsVar};
use field_core::{FieldRegistry, MeshScheduleSet, StructuredMesh};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

use crate::deposit::PorosityField;
use crate::drag::PermeabilityLaw;
use crate::heat::HeatExchangeConfig;

/// Floor applied to cell void fraction `ε` when computing intrinsic states and
/// porosity ratios in the CFL bound.
const EPS_FLOOR: f64 = 1e-12;

/// Floor applied to intrinsic gas density `ρ` when forming kinematic viscosity
/// and damping rates in the CFL bound.
const RHO_FLOOR: f64 = 1e-30;

/// Face porosity scaling `f_ε(ε_lo, ε_hi)` for the volume-averaged viscous and
/// conductive face fluxes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViscousPorosityScaling {
    /// Arithmetic-mean volume-averaged face porosity
    /// `f_ε = 0.5 * (ε_lo + ε_hi)`, matching the face porosity used in
    /// [`crate::euler_porous::volume_averaged_flux_system`].
    #[default]
    FaceEps,
    /// Parallel-path geometric interface conductance:
    /// `f_ε = ε_min + 2 * (ε_max - ε_min) = 2 * ε_max - ε_min`.
    ///
    /// Across a cell face between porosities `(ε_lo, ε_hi)`, the common
    /// open-pore area `ε_min` conducts across the full cell spacing `h`, while
    /// the exposed fluid–solid step area `|ε_lo - ε_hi|` conducts across the
    /// fluid half-cell `h / 2` to the solid interface at the face. Recovers
    /// `1.0` in pure fluid, `ε` in uniform porous interiors, and
    /// `2 - ε_solid → 2.0` at a sharp impermeable fluid–solid jump.
    InterfaceAware,
    /// Unscaled intrinsic flux (`f_ε = 1.0`) for diagnostic comparison.
    Intrinsic,
}

/// Evaluate the symmetric face porosity factor `f_ε(ε_lo, ε_hi)` for the given
/// [`ViscousPorosityScaling`].
#[inline]
pub fn face_viscous_factor(eps_lo: f64, eps_hi: f64, scaling: ViscousPorosityScaling) -> f64 {
    match scaling {
        ViscousPorosityScaling::FaceEps => 0.5 * (eps_lo + eps_hi),
        ViscousPorosityScaling::InterfaceAware => 2.0 * eps_lo.max(eps_hi) - eps_lo.min(eps_hi),
        ViscousPorosityScaling::Intrinsic => 1.0,
    }
}

/// Configuration resource for [`volume_averaged_viscous_system`] and
/// [`volume_averaged_cfl_system`].
#[derive(Clone, Debug)]
pub struct VolumeAveragedViscousConfig {
    /// Face porosity scaling applied to viscous stress and heat conduction.
    pub scaling: ViscousPorosityScaling,
    /// Optional CFL override for [`volume_averaged_cfl_system`]. When `None`,
    /// uses [`SolverConfig::cfl`] if registered (or `0.4` as a fallback).
    pub cfl: Option<f64>,
    /// Optional permeability law used to subtract the point-implicit
    /// Darcy–Forchheimer momentum damping rate in porous cells from the
    /// explicit momentum-diffusion CFL rate. When `None`, no drag damping
    /// reduction is assumed (conservative explicit bound).
    pub perm_law: Option<PermeabilityLaw>,
    /// When `true` and [`HeatExchangeConfig`] is registered as a resource,
    /// subtracts the point-implicit LTNE volumetric heat-transfer damping rate
    /// in porous cells from the explicit energy-diffusion CFL rate.
    pub include_ltne_damping: bool,
}

impl Default for VolumeAveragedViscousConfig {
    fn default() -> Self {
        Self {
            scaling: ViscousPorosityScaling::FaceEps,
            cfl: None,
            perm_law: None,
            include_ltne_damping: true,
        }
    }
}

impl VolumeAveragedViscousConfig {
    /// Create a configuration with the specified face porosity scaling and
    /// conservative default CFL settings.
    pub fn new(scaling: ViscousPorosityScaling) -> Self {
        Self {
            scaling,
            ..Self::default()
        }
    }

    /// Override the CFL number used by [`volume_averaged_cfl_system`].
    pub fn with_cfl(mut self, cfl: f64) -> Self {
        self.cfl = Some(cfl);
        self
    }

    /// Supply a [`PermeabilityLaw`] to credit point-implicit Darcy–Forchheimer
    /// drag damping in porous cells.
    pub fn with_perm_law(mut self, perm_law: PermeabilityLaw) -> Self {
        self.perm_law = Some(perm_law);
        self
    }

    /// Enable or disable crediting point-implicit LTNE heat-transfer damping
    /// (when [`HeatExchangeConfig`] is registered) in porous cells.
    pub fn with_ltne_damping(mut self, enabled: bool) -> Self {
        self.include_ltne_damping = enabled;
        self
    }
}

/// Plugin registering [`VolumeAveragedViscousConfig`],
/// [`volume_averaged_cfl_system`] (in `MeshScheduleSet::Setup`), and
/// [`volume_averaged_viscous_system`] (in `MeshScheduleSet::Flux`).
///
/// Add this plugin **after** [`cfd_solver::SolverPlugin`] with
/// `SolverConfig { viscous: false, .. }` so that `cfd_solver`'s non-porous
/// viscous operator is disabled while `volume_averaged_cfl_system` tightens the
/// step computed by `cfl_system` when viscous/conductive diffusion controls the
/// stability limit.
pub struct VolumeAveragedViscousPlugin<M: StructuredMesh> {
    config: VolumeAveragedViscousConfig,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh> Default for VolumeAveragedViscousPlugin<M> {
    fn default() -> Self {
        Self::new(VolumeAveragedViscousConfig::default())
    }
}

impl<M: StructuredMesh> VolumeAveragedViscousPlugin<M> {
    /// Construct the plugin with an explicit [`VolumeAveragedViscousConfig`].
    pub fn new(config: VolumeAveragedViscousConfig) -> Self {
        Self {
            config,
            _marker: PhantomData,
        }
    }

    /// Construct with arithmetic-mean [`ViscousPorosityScaling::FaceEps`].
    pub fn face_eps() -> Self {
        Self::new(VolumeAveragedViscousConfig::new(
            ViscousPorosityScaling::FaceEps,
        ))
    }

    /// Construct with parallel-path [`ViscousPorosityScaling::InterfaceAware`].
    pub fn interface_aware() -> Self {
        Self::new(VolumeAveragedViscousConfig::new(
            ViscousPorosityScaling::InterfaceAware,
        ))
    }
}

impl<M: StructuredMesh> Plugin for VolumeAveragedViscousPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config.clone());
        app.add_update_system(volume_averaged_cfl_system::<M>, MeshScheduleSet::Setup);
        app.add_update_system(volume_averaged_viscous_system::<M>, MeshScheduleSet::Flux);
    }
}

/// Plain-reference core of [`volume_averaged_viscous_system`]: accumulate
/// conservative volume-averaged viscous stress divergence, shear work, and
/// Fourier heat conduction (`∇·(f_ε τ)`, `∇·(f_ε (τ·u - q))`) into `state.rhs`
/// across all three coordinate axes of a [`StructuredMesh`].
///
/// Uses [`cfd_solver::viscous_cell_states_pr`] and
/// [`cfd_solver::viscous_face_flux`] directly, with per-axis cell-centre
/// distances from [`cfd_solver::axis_centre_coords`] and cell thicknesses from
/// [`StructuredMesh::spacing`] so both uniform and stretched Cartesian grids
/// are supported.
pub fn assemble_volume_averaged_viscous<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    gas: &IdealGas,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
) {
    let cells = viscous_cell_states_pr(mesh, &state.u, None, gas, visc, pr);
    let coord = axis_centre_coords(mesh);
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let sc = cells[c];
                let eps_c = por.eps[c];
                let mut d = ConsVar::ZERO;

                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);

                    let r = raw[axis];
                    let h_lo = coord[axis][r] - coord[axis][r - 1];
                    let h_hi = coord[axis][r + 1] - coord[axis][r];
                    let f_lo = viscous_face_flux(axis, &cells[c_lo], &sc, h_lo);
                    let f_hi = viscous_face_flux(axis, &sc, &cells[c_hi], h_hi);

                    let ef_lo = face_viscous_factor(por.eps[c_lo], eps_c, scaling);
                    let ef_hi = face_viscous_factor(eps_c, por.eps[c_hi], scaling);

                    let inv_w = 1.0 / mesh.spacing(axis, interior[axis]);
                    d.rho_u += (ef_hi * f_hi.stress[0] - ef_lo * f_lo.stress[0]) * inv_w;
                    d.rho_v += (ef_hi * f_hi.stress[1] - ef_lo * f_lo.stress[1]) * inv_w;
                    d.rho_w += (ef_hi * f_hi.stress[2] - ef_lo * f_lo.stress[2]) * inv_w;
                    d.rho_e += (ef_hi * f_hi.energy - ef_lo * f_lo.energy) * inv_w;
                }

                state.rhs[c] += d;
            }
        }
    }
}

/// `MeshScheduleSet::Flux` system: adds conservative volume-averaged viscous
/// stress divergence, shear work, and Fourier heat conduction
/// (`∇·(f_ε τ)`, `∇·(f_ε (τ·u - q))`) to `CfdState.rhs`.
///
/// Reads [`PorosityField`] and [`CfdState`] from [`FieldRegistry`], transport
/// properties from [`IdealGas`], [`Viscosity`], and optional [`Prandtl`]
/// (defaulting to [`Prandtl::AIR`]), and scaling mode from
/// [`VolumeAveragedViscousConfig`].
pub fn volume_averaged_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    vcfg: Res<VolumeAveragedViscousConfig>,
) {
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    assemble_volume_averaged_viscous(&*mesh, &mut state, &por, &gas, &visc, pr, vcfg.scaling);
}

/// Compute the local maximum combined inviscid + volume-averaged diffusive
/// stability rate `λ_max` \[1/s\] over all owned cells of `mesh`.
///
/// For each owned cell `c` with intrinsic state `U_intr = U_ε / ε_c`, cell
/// spacings `h = [dx, dy, dz]`, kinematic viscosity `ν = μ(T) / ρ`, and
/// worst-case face-to-cell porosity ratio
/// `r_ε = max_{f ∈ ∂c} f_ε(ε_c, ε_nbr) / ε_c`:
///
/// ```text
///   λ_inv      = inviscid_lambda(u, a, h)
///   inv_h2     = 2 * (1/dx² + 1/dy² + 1/dz²)
///   λ_mom_diff = max(0, (4/3) ν r_ε inv_h2 - λ_drag)
///   λ_eng_diff = max(0, (γ/Pr) ν r_ε inv_h2 - λ_ltne)
///   λ(c)       = λ_inv + max(λ_mom_diff, λ_eng_diff)
/// ```
///
/// where `λ_drag = ε_c μ K⁻¹ / ρ` (when `vcfg.perm_law` is `Some` and
/// `φ_c > 1e-12`) and `λ_ltne = h_v / (ε_c ρ c_v)` (when
/// `vcfg.include_ltne_damping` is `true`, `heat_cfg` is `Some`, and
/// `φ_c > 1e-12`). At uniform `ε = 1` with no porous damping, this equals
/// `inviscid_lambda + cfd_solver::diffusive_lambda` identically.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_cfl_lambda_max<M: StructuredMesh>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &dyn Eos,
    gas: &IdealGas,
    visc: &Viscosity,
    pr: Prandtl,
    vcfg: &VolumeAveragedViscousConfig,
    heat_cfg: Option<&HeatExchangeConfig>,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let cv = gas.r_gas / (gas.gamma - 1.0);
    let mut lambda_max = 0.0_f64;

    let eps_at = |idx: usize| -> f64 { por.eps.get(idx).copied().unwrap_or(1.0) };

    for k in 0..nk {
        let kr = k + ng;
        let dz = mesh.spacing(2, k);
        for j in 0..nj {
            let jr = j + ng;
            let dy = mesh.spacing(1, j);
            for i in 0..ni {
                let ir = i + ng;
                let dx = mesh.spacing(0, i);
                let c = mesh.idx_raw(ir, jr, kr);
                let u = &state.u[c];
                if u.rho <= 0.0 {
                    continue;
                }

                let eps_c = eps_at(c).max(EPS_FLOOR);
                let phi_c = (1.0 - eps_c).max(0.0);
                let u_intr = *u * (1.0 / eps_c);
                let vel = u_intr.velocity();
                let a = eos.sound_speed(&u_intr);
                let h = [dx, dy, dz];
                let lam_inv = inviscid_lambda(vel, a, h);

                let prim = gas.cons_to_prim(&u_intr);
                let rho_safe = prim.rho.max(RHO_FLOOR);
                let mu = visc.mu(prim.t);
                let nu_intr = mu / rho_safe;

                let f_xm = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir - 1, jr, kr)), vcfg.scaling);
                let f_xp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir + 1, jr, kr)), vcfg.scaling);
                let f_ym = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr - 1, kr)), vcfg.scaling);
                let f_yp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr + 1, kr)), vcfg.scaling);
                let f_zm = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr, kr - 1)), vcfg.scaling);
                let f_zp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr, kr + 1)), vcfg.scaling);
                let f_max = f_xm.max(f_xp).max(f_ym).max(f_yp).max(f_zm).max(f_zp);
                let eps_ratio = f_max / eps_c;

                let inv_h2 = 2.0 * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));

                let lam_drag = if phi_c > EPS_FLOOR {
                    if let Some(ref perm_law) = vcfg.perm_law {
                        let (inv_k, _) = perm_law.inv_k_and_beta_f(eps_c);
                        eps_c * mu * inv_k / rho_safe
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let lam_ltne = if phi_c > EPS_FLOOR && vcfg.include_ltne_damping {
                    if let Some(hcfg) = heat_cfg {
                        let speed =
                            (prim.u * prim.u + prim.v * prim.v + prim.w * prim.w).sqrt();
                        let h_v = hcfg.correlation.bulk_hv(prim.rho, speed, eps_c);
                        h_v / (eps_c * rho_safe * cv)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let lam_mom_diff =
                    ((4.0 / 3.0) * nu_intr * eps_ratio * inv_h2 - lam_drag).max(0.0);
                let lam_eng_diff =
                    ((gas.gamma / pr.0) * nu_intr * eps_ratio * inv_h2 - lam_ltne).max(0.0);
                let lam_diff = lam_mom_diff.max(lam_eng_diff);
                let lam = lam_inv + lam_diff;
                if lam > lambda_max {
                    lambda_max = lam;
                }
            }
        }
    }

    lambda_max
}

/// `MeshScheduleSet::Setup` system (run after [`cfd_solver::cfl_system`]):
/// enforces the combined inviscid + volume-averaged diffusive CFL time step,
/// tightening `SolverState::dt` whenever the viscous/conductive bound is more
/// restrictive than the existing `dt` (and respecting `SolverConfig::fixed_dt`).
///
/// Under `--features mpi-routing`, performs an `all_reduce_min_f64` across all
/// ranks via `grass_mpi::CommResource` so every rank steps with the identical
/// global time step.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Option<Res<SolverConfig>>,
    vcfg: Res<VolumeAveragedViscousConfig>,
    heat_cfg: Option<Res<HeatExchangeConfig>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut sstate: ResMut<SolverState>,
) {
    if sstate.rk_stage != RkStage::First {
        return;
    }
    if let Some(cfg) = solver_cfg.as_deref() {
        if cfg.fixed_dt.is_some() {
            return;
        }
    }

    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let cfl = vcfg
        .cfl
        .or_else(|| solver_cfg.as_deref().map(|c| c.cfl))
        .unwrap_or(0.4);

    let lambda_max = volume_averaged_cfl_lambda_max(
        &*mesh,
        &state,
        &por,
        &*gas,
        &gas,
        &visc,
        pr,
        &vcfg,
        heat_cfg.as_deref(),
    );

    #[allow(unused_mut)]
    let mut dt_new = if lambda_max > 0.0 {
        cfl / lambda_max
    } else {
        f64::INFINITY
    };

    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            dt_new = comm_res.0.all_reduce_min_f64(dt_new);
        }
    }

    if dt_new.is_finite() && dt_new > 0.0 && (sstate.dt <= 0.0 || dt_new < sstate.dt) {
        sstate.dt = dt_new;
    }
}
