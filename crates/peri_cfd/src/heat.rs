//! Local thermal non-equilibrium (LTNE) two-temperature gas ↔ solid heat
//! exchange coupled with peridynamic solid heat conduction (`peri_thermal`).
//!
//! ## Governing equations
//!
//! For a gas phase occupying void fraction `ε(x) = 1 - φ(x)` and a peridynamic
//! solid phase occupying volume fraction `φ(x)`:
//!
//! ```text
//!   Gas energy:    ∂(ε ρ E)/∂t + ∇·(ε (ρ E + p) u) = -q_gs
//!   Solid energy:  (ρ_s c_s)_p dT_{s,p}/dt         = q̇_{cond,p} + Q̇_{gs,p} / V_p
//! ```
//!
//! where `q̇_{cond,p}` is the nonlocal peridynamic conductive heat rate density
//! evaluated by `peri_thermal::compute_heat_rates`, and the interphase heat
//! transfer rate into point `p` (gas → solid) is
//!
//! ```text
//!   Q̇_{gs,p} = (h_sf · a_s)_p · V_p · (T_{g,p} - T_{s,p})   [W]
//! ```
//!
//! with `T_{g,p} = Σ_c w_{p,c} T_{g,c}` interpolated using the exact adjoint
//! stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`) from [`crate::deposit`].
//! The equal-and-opposite volumetric source deposited onto CFD cell `c` is
//! the cross-cell (adjoint) deposition, limited per cell by a sliver guard:
//!
//! ```text
//!   S_{E,c} = -(1 / V_c) Σ_p w_{p,c} H_p s_p g_{p,c}                     [W/m³]
//!   H_p = (h_sf · a_s)_p V_p,   D_p = T_{g,p} - T_{s,p},   s_p = sign(D_p)
//!   κ_{p,c} = max(T_{g,c} - T_{s,p}, θ T_{g,c})  if D_p > 0  (θ = 1/4)
//!   κ_{p,c} = ∞                                 if D_p ≤ 0  (heating)
//!   g_{p,c} = min(|D_p|, κ_{p,c}) + μ_p (κ_{p,c} - |D_p|)⁺
//!   μ_p     = Σ_c w_{p,c} (|D_p| - κ_{p,c})⁺ / Σ_c w_{p,c} (κ_{p,c} - |D_p|)⁺
//! ```
//!
//! Wherever no cell is capped (`|D_p| ≤ κ_{p,c}` for every stencil cell, which
//! includes every smooth or near-equilibrium state) this is exactly the
//! adjoint deposition `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_{gs,p}`. That form
//! carries no heat between stencil cells through a point: in the stiff limit
//! (`H_p → ∞`) the gas relaxes to `T_{g,p} = T_{s,p}` and every exchange
//! vanishes, so a multi-cell (Trilinear / QuadraticBSpline) stencil adds no
//! spurious plane-to-plane conductance. The purely cell-local form
//! `-(1/V_c) Σ_p w_{p,c} H_p (T_{g,c} - T_{s,p})` used between commits
//! `4b5df1f` and this one couples points and cells pairwise with conductance
//! `w_{p,c} H_p`, which in the stiff limit conducts heat plane-to-plane at
//! `~ w_{p,c} w_{q,c} H` (tens of W/K for fine fibres); see
//! `tests/ltne_deposition_plane_conductance_tests.rs`.
//!
//! The cap `κ_{p,c}` is the sliver positivity guard. It only acts while the
//! point cools the gas (`D_p > 0`): heating cannot drive a cell negative, and
//! a cap on heating switches on and off at the steady state of stiff heated
//! slabs, which stalls the quasi-steady pseudo-time solve. One point's exchange
//! never moves a cell, in the point-implicit stiff limit, by more than
//! `max(|T_{g,c} - T_{s,p}|, θ T_{g,c})` toward and past `T_{s,p}`, so a cold
//! low-pressure sliver cell in a stencil whose other cells are hot shock cells
//! (`T_{g,c} << T_{g,p}`) is never cooled below `min(T_{s,p}, (1-θ) T_{g,c})`.
//! The excess `Σ_c w (|D_p| - κ)⁺` is redistributed onto the cells with
//! headroom (`μ_p ∈ [0, 1]`, and `Σ_c w κ ≥ D_p` always holds because
//! `κ_{p,c} ≥ T_{g,c} - T_{s,p}`), so `Σ_c w_{p,c} g_{p,c} = |D_p|` and
//! `Σ_c V_c S_{E,c} = -Σ_p Q̇_{gs,p}` is conserved to floating-point round-off
//! on closed/periodic domains (for both Forward Euler and Shu–Osher TVD-RK3
//! when `S_{E,c}` is held constant across the three RK3 stages of a coupling
//! step). Every capped or receiving cell exchanges with the same sign as
//! `Q̇_{gs,p}`, so the guard itself never routes heat through the point
//! either. The deposited point-implicit coefficient `h_{v,c}` is unchanged.

use std::any::TypeId;
use std::marker::PhantomData;

use cfd_eos::{thermal_conductivity_cp, Eos, EosResource, Prandtl, Viscosity};
use cfd_solver::{RkStage, SolverState};
use cfd_state::{CfdState, ConsVar};
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_multi::{tick_n_times, MultiAppExt, MultiRes, MultiResMut};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::{
    FamilyQuadrature, PartialVolumeScheme, PeriAtom, PeriAtomPlugin, PeriLatticePlugin,
    PeriMaterialTable, StepTimestep,
};
use peri_thermal::boundary::{correction_factors, FixedLayer, FluxLayer};
use peri_thermal::kernel::micro_conductivity;
use peri_thermal::{
    compute_min_stable_dt, plane_crossing_heat_flux, thermal_heat_rate, thermal_integrate,
    PeriThermalAtom, PeriThermalPlugin, PeriThermalState, ThermalConfig, ThermalTagIndex,
    BOND_INTACT,
};
use soil_core::{
    Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommConfig, CommResource,
    CommTopology, CommunicationPlugin, Config, Domain, DomainPlugin, GroupPlugin, NeighborPlugin,
    ParticleSimScheduleSet, Real, RunConfig, RunPlugin, ScheduleSetupSet, SingleProcessComm,
};

use crate::closure_2d::PorousClosureBundle2D;
use crate::deposit::{
    GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
};
use crate::viscous_porous::InterfaceSharpeningConfig;
use crate::interp::InterpolatedGasField;
use crate::solid::assert_one_periodic_image;
use crate::quasi_steady::{
    LowMachPrecond, QuasiSteadySoaBuffers, DARCY_PRESSURE_SMOOTHER_LABEL, DUAL_TIME_PRE_UPDATE_LABEL,
};
use crate::seam::{
    deposit_points_system, import_gas_state, interpolate_gas_system, push_peri_points, CfdNs,
    CouplePhase, PeriNs, PeriSolidFraction,
};

// ─── Interphase heat-transfer correlations ───────────────────────────────────

/// 2-D `(φ, d_f)` tabulated multiplier wrapping a base [`HeatTransferCorrelation`] with `h_gs_scale(φ, d_f)`.
#[derive(Clone, Debug, PartialEq)]
pub struct TabulatedHeatTransfer {
    /// Underlying interphase heat-transfer correlation.
    pub base: HeatTransferCorrelation,
    /// Shared 2-D closure bundle supplying `h_gs_scale(φ, d_f)`.
    pub bundle: std::sync::Arc<PorousClosureBundle2D>,
    /// Nominal characteristic diameter `d_f` \[m\] (`> 0`).
    pub fiber_diameter: f64,
}

/// Volumetric gas ↔ solid interphase heat-transfer closure for porous media.
///
/// Each variant returns the heat-transfer coefficient per unit **solid**
/// volume `h_sf * a_s` [W/(m³_solid · K)], where `a_s = a_sf / φ` is the
/// interfacial surface area per unit solid volume (`6 / d_p` for equivalent
/// spheres of diameter `d_p`). Multiplying by solid fraction `φ = 1 - ε` yields
/// the classical bulk volumetric heat-transfer coefficient `h_v = h_sf * a_sf`
/// [W/(m³_bulk · K)].
#[derive(Clone, Debug, PartialEq)]
pub enum HeatTransferCorrelation {
    /// Wakao, Kaguei & Funazkri (1979), *Chem. Eng. Sci.* 34(3), 325–336,
    /// doi:10.1016/0009-2509(79)85064-2:
    ///
    /// ```text
    ///   Nu = 2.0 + 1.1 · Re_p^0.6 · Pr^(1/3)
    ///   Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g   (superficial-velocity Re)
    ///   h_sf = Nu · k_g / d_p,   a_s = 6 / d_p
    /// ```
    ///
    /// Validated over `15 <= Re_p <= 8500` and smoothly recovers the stagnant
    /// spherical conduction limit `Nu = 2` as `Re_p -> 0`.
    WakaoKaguei {
        /// Characteristic solid length scale (equivalent sphere diameter) `d_p` \[m\].
        d_p: f64,
        /// Gas dynamic viscosity `μ_g` [Pa·s].
        mu_g: f64,
        /// Gas thermal conductivity `k_g` [W/(m·K)].
        k_g: f64,
        /// Gas Prandtl number `Pr = μ_g c_{p,g} / k_g` (dimensionless).
        pr: f64,
    },
    /// Wakao, Kaguei & Funazkri (1979) with state-dependent gas transport
    /// properties `μ_g(T)` (via [`cfd_eos::Viscosity`]) and real-gas thermal
    /// conductivity `k_g(T, ρ, e) = μ_g(T) · c_p(ρ, e) / Pr`:
    ///
    /// ```text
    ///   μ_g = viscosity.mu(max(T_g, 1 K))
    ///   k_g = μ_g · c_p(ρ_g, e_g) / Pr
    ///   Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g
    ///   Nu = 2.0 + 1.1 · Re_p^0.6 · Pr^(1/3)
    ///   h_sf = Nu · k_g / d_p,   a_s = 6 / d_p
    /// ```
    ///
    /// Evaluates local real-gas `μ_g(T)` and `k_g(T, ρ, e)` via
    /// [`Self::h_per_solid_vol_state`] / [`Self::bulk_hv_state`] inside
    /// [`compute_interphase_heat_exchange`],
    /// `compute_interphase_heat_exchange_mpi`, and
    /// [`point_implicit_ltne_pre_update_system`], capturing high-temperature
    /// and dissociation-driven thermal conductivity increases in
    /// `ThermallyPerfectGas` and `EquilibriumAir`.
    WakaoKagueiRealGas {
        /// Characteristic solid length scale (equivalent sphere diameter) `d_p` \[m\].
        d_p: f64,
        /// Gas dynamic viscosity law `μ_g(T)` (e.g. `Viscosity::Sutherland`).
        viscosity: Viscosity,
        /// Gas Prandtl number `Pr = μ_g c_{p,g} / k_g` (dimensionless).
        pr: f64,
    },
    /// Gunn (1978), *Int. J. Heat Mass Transf.* 21(4), 467–476,
    /// doi:10.1016/0017-9310(78)90080-7:
    ///
    /// ```text
    ///   Nu = (7 - 10 ε + 5 ε²)(1 + 0.7 Re_p^0.2 Pr^(1/3))
    ///      + (1.33 - 2.4 ε + 1.2 ε²) Re_p^0.7 Pr^(1/3)
    ///   Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g
    ///   h_sf = Nu · k_g / d_p,   a_s = 6 / d_p
    /// ```
    ///
    /// Validated over `0.35 <= ε <= 1.0` and `Re_p <= 1e5`.
    Gunn {
        /// Characteristic solid length scale `d_p` \[m\].
        d_p: f64,
        /// Gas dynamic viscosity `μ_g` [Pa·s].
        mu_g: f64,
        /// Gas thermal conductivity `k_g` [W/(m·K)].
        k_g: f64,
        /// Gas Prandtl number `Pr` (dimensionless).
        pr: f64,
    },
    /// Constant interfacial heat-transfer coefficient `h_sf` [W/(m²·K)] and
    /// surface-to-solid-volume ratio `a_s` [m⁻¹], yielding `h_v = φ · h_sf · a_s`.
    /// Useful for exact verification against constant-`h_v` analytical solutions.
    ConstantSurface {
        /// Interfacial heat-transfer coefficient `h_sf` [W/(m²·K)].
        h_sf: f64,
        /// Interfacial surface area per unit solid volume `a_s` [m⁻¹].
        a_s: f64,
    },
    /// Base correlation scaled by `h_gs_scale(φ, d_f)` from a [`PorousClosureBundle2D`].
    TabulatedScaled(std::sync::Arc<TabulatedHeatTransfer>),
}

/// Standard 300 K air reference `c_p` [J/(kg·K)] used only when the legacy
/// state-free [`HeatTransferCorrelation::h_per_solid_vol`] helper is called on
/// [`HeatTransferCorrelation::WakaoKagueiRealGas`].
const REF_AIR_CP_300K: f64 = 1.4 * 287.058 / 0.4;
const REF_AIR_T_300K: f64 = 300.0;

impl HeatTransferCorrelation {
    /// Construct a [`Self::WakaoKagueiRealGas`] correlation with the given
    /// pore/particle diameter `d_p` \[m\], dynamic-viscosity law `μ_g(T)`, and
    /// Prandtl number `Pr`.
    #[inline]
    pub const fn wakao_kaguei_real_gas(d_p: f64, viscosity: Viscosity, pr: f64) -> Self {
        Self::WakaoKagueiRealGas { d_p, viscosity, pr }
    }

    /// Wrap this correlation with `h_gs_scale(φ, d_f)` from a [`PorousClosureBundle2D`].
    ///
    /// # Panics
    /// Panics if `fiber_diameter` is non-finite or `<= 0`.
    pub fn with_closure_bundle(
        self,
        bundle: std::sync::Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
    ) -> Self {
        assert!(
            fiber_diameter.is_finite() && fiber_diameter > 0.0,
            "fiber_diameter must be finite and > 0"
        );
        Self::TabulatedScaled(std::sync::Arc::new(TabulatedHeatTransfer {
            base: self,
            bundle,
            fiber_diameter,
        }))
    }

    /// Returns `true` when this correlation evaluates state-dependent gas
    /// transport properties `μ_g(T)` and `k_g(T, c_p)` from the local EOS state.
    #[inline]
    pub fn needs_state_properties(&self) -> bool {
        match self {
            Self::WakaoKagueiRealGas { .. } => true,
            Self::TabulatedScaled(t) => t.base.needs_state_properties(),
            _ => false,
        }
    }

    /// Gas dynamic viscosity `μ_g(T)` [Pa·s] for Nusselt correlations
    /// (returns `None` for [`Self::ConstantSurface`]).
    #[inline]
    pub fn mu_g_state(&self, t_g: f64) -> Option<f64> {
        match self {
            Self::WakaoKaguei { mu_g, .. } | Self::Gunn { mu_g, .. } => Some(*mu_g),
            Self::WakaoKagueiRealGas { viscosity, .. } => Some(viscosity.mu(t_g.max(1.0))),
            Self::ConstantSurface { .. } => None,
            Self::TabulatedScaled(t) => t.base.mu_g_state(t_g),
        }
    }

    /// Gas thermal conductivity `k_g(T, c_p)` [W/(m·K)] for Nusselt
    /// correlations (returns `None` for [`Self::ConstantSurface`]).
    #[inline]
    pub fn k_g_state(&self, t_g: f64, cp_g: f64) -> Option<f64> {
        match self {
            Self::WakaoKaguei { k_g, .. } | Self::Gunn { k_g, .. } => Some(*k_g),
            Self::WakaoKagueiRealGas { viscosity, pr, .. } => {
                let mu_g = viscosity.mu(t_g.max(1.0));
                Some(thermal_conductivity_cp(mu_g, cp_g.max(1.0), Prandtl(*pr)))
            }
            Self::ConstantSurface { .. } => None,
            Self::TabulatedScaled(t) => t.base.k_g_state(t_g, cp_g),
        }
    }

    /// Superficial-velocity particle Reynolds number
    /// `Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g(T)` at local gas temperature
    /// `t_g` \[K\] (returns `None` for [`Self::ConstantSurface`]).
    #[inline]
    pub fn reynolds_p_state(
        &self,
        rho_g: f64,
        rel_speed: f64,
        eps: f64,
        t_g: f64,
    ) -> Option<f64> {
        match self {
            Self::WakaoKaguei { d_p, mu_g, .. } | Self::Gunn { d_p, mu_g, .. } => {
                let re = (eps * rho_g * rel_speed * d_p / mu_g).max(0.0);
                Some(if re < 1e-12 { 0.0 } else { re })
            }
            Self::WakaoKagueiRealGas { d_p, viscosity, .. } => {
                let mu_g = viscosity.mu(t_g.max(1.0)).max(1.0e-30);
                let re = (eps * rho_g * rel_speed * d_p / mu_g).max(0.0);
                Some(if re < 1e-12 { 0.0 } else { re })
            }
            Self::ConstantSurface { .. } => None,
            Self::TabulatedScaled(t) => t.base.reynolds_p_state(rho_g, rel_speed, eps, t_g),
        }
    }

    /// Superficial-velocity particle Reynolds number
    /// `Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g` (returns `None` for
    /// [`Self::ConstantSurface`]).
    ///
    /// Values below `1e-12` (sub-round-off quiescent noise) are snapped to
    /// `0.0` so the non-Lipschitz fractional powers (`Re_p^0.6`, `Re_p^0.2`)
    /// at `Re_p = 0` do not amplify floating-point round-off into spurious
    /// thermo-acoustic waves.
    #[inline]
    pub fn reynolds_p(&self, rho_g: f64, rel_speed: f64, eps: f64) -> Option<f64> {
        self.reynolds_p_state(rho_g, rel_speed, eps, REF_AIR_T_300K)
    }

    /// Interphase Nusselt number `Nu = h_sf · d_p / k_g` at local gas
    /// temperature `t_g` \[K\] (returns `None` for [`Self::ConstantSurface`]).
    #[inline]
    pub fn nusselt_state(
        &self,
        rho_g: f64,
        rel_speed: f64,
        eps: f64,
        t_g: f64,
    ) -> Option<f64> {
        match self {
            Self::WakaoKaguei { pr, .. } | Self::WakaoKagueiRealGas { pr, .. } => {
                let re_p = self.reynolds_p_state(rho_g, rel_speed, eps, t_g).unwrap();
                Some(2.0 + 1.1 * re_p.powf(0.6) * pr.cbrt())
            }
            Self::Gunn { pr, .. } => {
                let re_p = self.reynolds_p_state(rho_g, rel_speed, eps, t_g).unwrap();
                let pr_13 = pr.cbrt();
                let c1 = 7.0 - 10.0 * eps + 5.0 * eps * eps;
                let c2 = 1.33 - 2.4 * eps + 1.2 * eps * eps;
                Some(c1 * (1.0 + 0.7 * re_p.powf(0.2) * pr_13) + c2 * re_p.powf(0.7) * pr_13)
            }
            Self::ConstantSurface { .. } => None,
            Self::TabulatedScaled(t) => t.base.nusselt_state(rho_g, rel_speed, eps, t_g),
        }
    }

    /// Interphase Nusselt number `Nu = h_sf · d_p / k_g` (returns `None` for
    /// [`Self::ConstantSurface`]).
    #[inline]
    pub fn nusselt(&self, rho_g: f64, rel_speed: f64, eps: f64) -> Option<f64> {
        self.nusselt_state(rho_g, rel_speed, eps, REF_AIR_T_300K)
    }

    /// Volumetric heat-transfer coefficient per unit **solid** volume
    /// `h_sf · a_s` [W/(m³_solid · K)] evaluated at the local gas state
    /// `(ρ_g, |u_g - u_s|, ε, T_g, c_{p,g})`.
    #[inline]
    pub fn h_per_solid_vol_state(
        &self,
        rho_g: f64,
        rel_speed: f64,
        eps: f64,
        t_g: f64,
        cp_g: f64,
    ) -> f64 {
        match self {
            Self::WakaoKaguei { d_p, k_g, .. } | Self::Gunn { d_p, k_g, .. } => {
                let nu = self.nusselt_state(rho_g, rel_speed, eps, t_g).unwrap();
                let h_sf = nu * k_g / d_p;
                let a_s = 6.0 / d_p;
                h_sf * a_s
            }
            Self::WakaoKagueiRealGas { d_p, .. } => {
                let nu = self.nusselt_state(rho_g, rel_speed, eps, t_g).unwrap();
                let k_g = self.k_g_state(t_g, cp_g).unwrap();
                let h_sf = nu * k_g / d_p;
                let a_s = 6.0 / d_p;
                h_sf * a_s
            }
            Self::ConstantSurface { h_sf, a_s } => h_sf * a_s,
            Self::TabulatedScaled(t) => {
                let phi = (1.0 - eps).clamp(0.0, 1.0);
                let scale = t.bundle.eval_h_gs_scale(phi, t.fiber_diameter);
                scale * t.base.h_per_solid_vol_state(rho_g, rel_speed, eps, t_g, cp_g)
            }
        }
    }

    /// Volumetric heat-transfer coefficient per unit **solid** volume at an explicit local diameter `d_f` \[m\].
    #[inline]
    pub fn h_per_solid_vol_state_with_df(
        &self,
        rho_g: f64,
        rel_speed: f64,
        eps: f64,
        t_g: f64,
        cp_g: f64,
        d_f: f64,
    ) -> f64 {
        match self {
            Self::TabulatedScaled(t) => {
                let phi = (1.0 - eps).clamp(0.0, 1.0);
                let scale = t.bundle.eval_h_gs_scale(phi, d_f);
                scale * t.base.h_per_solid_vol_state_with_df(rho_g, rel_speed, eps, t_g, cp_g, d_f)
            }
            _ => self.h_per_solid_vol_state(rho_g, rel_speed, eps, t_g, cp_g),
        }
    }

    /// Volumetric heat-transfer coefficient per unit **solid** volume
    /// `h_sf · a_s` [W/(m³_solid · K)].
    #[inline]
    pub fn h_per_solid_vol(&self, rho_g: f64, rel_speed: f64, eps: f64) -> f64 {
        self.h_per_solid_vol_state(rho_g, rel_speed, eps, REF_AIR_T_300K, REF_AIR_CP_300K)
    }

    /// Bulk volumetric heat-transfer coefficient `h_v = (1 - ε) · h_sf · a_s`
    /// [W/(m³_bulk · K)] evaluated at the local gas state
    /// `(ρ_g, |u_g - u_s|, ε, T_g, c_{p,g})`.
    #[inline]
    pub fn bulk_hv_state(
        &self,
        rho_g: f64,
        rel_speed: f64,
        eps: f64,
        t_g: f64,
        cp_g: f64,
    ) -> f64 {
        (1.0 - eps) * self.h_per_solid_vol_state(rho_g, rel_speed, eps, t_g, cp_g)
    }

    /// Bulk volumetric heat-transfer coefficient `h_v = (1 - ε) · h_sf · a_s`
    /// [W/(m³_bulk · K)].
    #[inline]
    pub fn bulk_hv(&self, rho_g: f64, rel_speed: f64, eps: f64) -> f64 {
        (1.0 - eps) * self.h_per_solid_vol(rho_g, rel_speed, eps)
    }
}

// ─── Seam & source resources ─────────────────────────────────────────────────

/// Resource configuring the active interphase heat-transfer correlation on `CfdNs`.
#[derive(Clone, Debug)]
pub struct HeatExchangeConfig {
    /// Interphase heat-transfer correlation.
    pub correlation: HeatTransferCorrelation,
}

impl HeatExchangeConfig {
    /// Construct a [`HeatExchangeConfig`] from an interphase [`HeatTransferCorrelation`].
    pub fn new(correlation: HeatTransferCorrelation) -> Self {
        Self { correlation }
    }

    /// Scale the configured correlation by `h_gs_scale(φ, d_f)` from a [`PorousClosureBundle2D`].
    pub fn with_closure_bundle(
        mut self,
        bundle: std::sync::Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
    ) -> Self {
        self.correlation = self.correlation.with_closure_bundle(bundle, fiber_diameter);
        self
    }
}

/// Per-point solid temperatures exported from `PeriNs` to `CfdNs` alongside
/// [`PeriPointSet`].
///
/// `point_indices[k]` records the local row index in `PeriNs`'s `Atom` /
/// `PeriThermalAtom` arrays corresponding to `PeriPointSet.points[k]`, so
/// fictitious boundary points (e.g. `peri_thermal::FixedLayer` outside the
/// physical domain) can be excluded from fluid coupling without losing index
/// alignment.
#[derive(Clone, Debug, Default)]
pub struct PeriPointThermal {
    /// Local `PeriNs` atom index for each coupled point.
    pub point_indices: Vec<usize>,
    /// Solid temperature `T_s` \[K\] for each coupled point.
    pub temps: Vec<f64>,
}

/// Per-point interphase heat transfer computed on `CfdNs` and imported to `PeriNs`.
#[derive(Clone, Debug, Default)]
pub struct InterphaseHeatTransfer {
    /// Local `PeriNs` atom index for each coupled point.
    pub point_indices: Vec<usize>,
    /// Per-point volumetric heat source `q_ext,p = Q̇_{gs,p} / V_p` [W/m³_solid]
    /// written into `PeriThermalAtom.heat_source`.
    pub q_dot_solid: Vec<f64>,
    /// Per-point heat transfer rate `Q̇_{gs,p}` \[W\] (positive = gas → solid).
    pub q_watts: Vec<f64>,
    /// Per-point volumetric interphase heat-transfer coefficient per unit solid
    /// volume `(h_sf · a_s)_p` [W/(m³_solid·K)] for coupled point-implicit
    /// solid-side LTNE updates (`0.0` for uncoupled / deep-interior points).
    pub h_solid: Vec<f64>,
    /// Per-point interpolated intrinsic gas temperature `T_{g,p}` \[K\] paired
    /// with `h_solid` (`q_dot_solid[k] = h_solid[k] * (t_gas[k] - T_{s,p})`).
    pub t_gas: Vec<f64>,
    /// Compensated sum `Σ_p Q̇_{gs,p}` \[W\] over all coupled points.
    pub total_q_watts: f64,
    /// Whether the most recently imported `q_dot_solid` payload has already
    /// been written into `PeriThermalAtom.heat_source` on `PeriNs`.
    ///
    /// Reset to `false` by [`import_heat_exchange`] and set to `true` after
    /// [`apply_interphase_heat_source_system`] writes it on substep 1 of a
    /// multirate solid advance so subsequent solid substeps preserve each
    /// atom's migrated/permuted `heat_source` column under MPI.
    pub applied: bool,
}

impl InterphaseHeatTransfer {
    /// Copy all SoA columns from `src` into `self`, reusing existing `Vec`
    /// capacities (allocation-free after warm-up) and resetting
    /// `self.applied = false`.
    pub fn copy_from(&mut self, src: &Self) {
        self.point_indices.clear();
        self.point_indices.extend_from_slice(&src.point_indices);
        self.q_dot_solid.clear();
        self.q_dot_solid.extend_from_slice(&src.q_dot_solid);
        self.q_watts.clear();
        self.q_watts.extend_from_slice(&src.q_watts);
        self.h_solid.clear();
        self.h_solid.extend_from_slice(&src.h_solid);
        self.t_gas.clear();
        self.t_gas.extend_from_slice(&src.t_gas);
        self.total_q_watts = src.total_q_watts;
        self.applied = false;
    }
}

/// Per-cell volumetric gas energy source `S_{E,c}` [W/m³_bulk] and
/// cell-consistent deposited volumetric heat-transfer coefficient `h_{v,c}`
/// [W/(m³_bulk·K)] deposited on `CfdNs`.
///
/// `s_e` is added to `CfdState.rhs[c].rho_e` during `PostFlux`, and `h_v` is
/// consumed by [`point_implicit_ltne_pre_update_system`] during `PreUpdate` so
/// the point-implicit LTNE Jacobian matches the exact deposited source stencil
/// (including real-gas `k_g(T)`, interface sharpening, and low-`φ` redeposit
/// sliver cells).
#[derive(Clone, Debug, Default)]
pub struct CfdEnergySourceField {
    /// Volumetric gas energy source `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_{gs,p}`
    /// (adjoint deposition) with the per-cell sliver-guard cap described in
    /// the module docs [W/m³].
    pub s_e: Vec<f64>,
    /// Cell-consistent deposited volumetric heat-transfer coefficient
    /// `h_{v,c} = (1/V_c) Σ_p w_{p,c} (h_sf · a_s)_p V_p` [W/(m³_bulk·K)],
    /// deposited with the exact same stencil weights `w_{p,c}` as `s_e`.
    pub h_v: Vec<f64>,
    /// Compensated sum `Σ_c V_c S_{E,c}` \[W\] over all local cells (equals
    /// `-total_q_watts` to floating-point round-off).
    pub total_s_e_watts: f64,
}

// ─── Conservative interphase heat exchange kernel ────────────────────────────

/// Sliver-guard cap fraction `θ` of the LTNE energy deposition: one point's
/// exchange may move a stencil cell by at most `max(|T_{g,c} - T_{s,p}|, θ T_{g,c})`
/// in the point-implicit stiff limit (see the module docs).
pub const LTNE_DEPOSITION_CAP_FRACTION: f64 = 0.25;

/// Per-unit-weight cap `κ_{p,c} = max(T_{g,c} - T_{s,p}, θ T_{g,c})` of the
/// sliver-guarded LTNE deposition when the point cools the gas (`D_p > 0`,
/// `sign = +1`). Heating (`D_p ≤ 0`) cannot drive a cell negative and is left
/// as the pure adjoint deposition (`κ = ∞`).
#[inline]
pub(crate) fn ltne_deposition_cap(sign: f64, t_c: f64, t_s: f64) -> f64 {
    if sign > 0.0 {
        (t_c - t_s).max(LTNE_DEPOSITION_CAP_FRACTION * t_c)
    } else {
        f64::INFINITY
    }
}

/// Water-filling excess and headroom terms `(w (|D| - κ)⁺, w (κ - |D|)⁺)` of
/// one stencil cell.
#[inline]
pub(crate) fn ltne_deposition_fill_terms(w: f64, abs_d: f64, kappa: f64) -> (f64, f64) {
    (w * (abs_d - kappa).max(0.0), w * (kappa - abs_d).max(0.0))
}

/// Redistribution factor `μ_p = excess / headroom ∈ [0, 1]` (zero when no
/// stencil cell is capped, so the deposition is exactly adjoint).
#[inline]
pub(crate) fn ltne_deposition_mu(excess: f64, headroom: f64) -> f64 {
    if excess > 0.0 && headroom > 0.0 {
        (excess / headroom).min(1.0)
    } else {
        0.0
    }
}

/// Signed per-unit-weight deposited temperature difference
/// `s_p g_{p,c} = s_p (min(|D_p|, κ) + μ_p (κ - |D_p|)⁺)`; the cell's share of
/// `Q̇_{gs,p}` is `H_p w_{p,c} s_p g_{p,c}`. Returns exactly `D_p` when the
/// cell is not capped and `μ_p = 0`.
#[inline]
pub(crate) fn ltne_deposition_share(d: f64, kappa: f64, mu: f64) -> f64 {
    let abs_d = d.abs();
    if abs_d <= kappa && mu == 0.0 {
        return d;
    }
    let g = abs_d.min(kappa) + mu * (kappa - abs_d).max(0.0);
    if d < 0.0 {
        -g
    } else {
        g
    }
}

/// Neumaier compensated accumulation step.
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

/// Evaluate conservative gas ↔ solid interphase heat exchange on a serial
/// [`UniformMesh`].
///
/// Uses the exact adjoint stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`) from
/// [`GlobalUniformGrid::axis_stencil`] to interpolate the intrinsic gas state
/// to each PD point and deposit the equal-and-opposite energy source
/// `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_{gs,p}` onto CFD cells, with the per-cell
/// sliver-guard cap and conservative redistribution described in the module
/// docs (conserving `Σ_c V_c S_{E,c} = -Σ_p Q̇_{gs,p}` to round-off while
/// preventing cross-cell cooling overshoot on cold low-pressure sliver cells).
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    compute_interphase_heat_exchange_global(
        mesh,
        &global,
        state,
        porosity,
        eos,
        points,
        solid_temps,
        point_indices,
        cfg,
        corr,
        out_heat,
        out_cfd_source,
    );
}

/// Evaluate conservative gas ↔ solid interphase heat exchange on a (possibly
/// MPI-decomposed) [`UniformMesh`].
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    compute_interphase_heat_exchange_global_sharpened(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        solid_temps,
        point_indices,
        cfg,
        corr,
        0.0,
        out_heat,
        out_cfd_source,
    );
}

/// Evaluate conservative gas ↔ solid interphase heat exchange with optional
/// impermeable-interface stencil sharpening (`phi_threshold > 0.0`).
///
/// When `phi_threshold > 0.0` and a PD point's deposition stencil overlaps at
/// least one solid-dominated cell (`φ_c >= phi_threshold`), the stencil weights
/// are restricted to those solid-dominated cells and renormalized so
/// `Σ_c w̃_{p,c} = 1` identically, conserving total energy to round-off while
/// preventing diffuse kernel tails from spuriously pinning adjacent gas cells.
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange_global_sharpened(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    phi_threshold: f64,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    compute_interphase_heat_exchange_global_with_config(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        solid_temps,
        point_indices,
        cfg,
        corr,
        InterfaceSharpeningConfig {
            phi_threshold,
            surface_only_heat_exchange: false,
        },
        out_heat,
        out_cfd_source,
    );
}

/// Evaluate conservative interphase heat exchange with full
/// [`InterfaceSharpeningConfig`] control (including optional surface-only
/// interphase heat exchange for conjugate impermeable solids).
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange_global_with_config(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    sharpening: InterfaceSharpeningConfig,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    let phi_threshold = sharpening.phi_threshold;
    let surface_only = sharpening.surface_only_heat_exchange && phi_threshold > 0.0;
    assert_eq!(
        points.len(),
        solid_temps.len(),
        "points and solid_temps must have equal length"
    );
    assert_eq!(
        points.len(),
        point_indices.len(),
        "points and point_indices must have equal length"
    );

    let n_total = mesh.n_cells_total();
    out_cfd_source.s_e.resize(n_total, 0.0);
    out_cfd_source.s_e.fill(0.0);
    out_cfd_source.h_v.resize(n_total, 0.0);
    out_cfd_source.h_v.fill(0.0);

    let n_pts = points.len();
    out_heat.point_indices.clear();
    out_heat.point_indices.extend_from_slice(point_indices);
    out_heat.q_dot_solid.resize(n_pts, 0.0);
    out_heat.q_watts.resize(n_pts, 0.0);
    out_heat.h_solid.resize(n_pts, 0.0);
    out_heat.t_gas.resize(n_pts, 0.0);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    // When `surface_only_heat_exchange` is enabled, identify solid-dominated
    // interior cells (`1 - eps >= phi_threshold`) that share at least one
    // interior face with a gas-dominated cell (`1 - eps < phi_threshold`).
    let is_iface_solid: Vec<bool> = if surface_only {
        let mut mask = vec![false; n_total];
        let [ni, nj, nk] = local_dims;
        for lk in 0..nk {
            for lj in 0..nj {
                for li in 0..ni {
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    if 1.0 - porosity.eps[c] < phi_threshold {
                        continue;
                    }
                    let mut adj_gas = false;
                    if li > 0
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng - 1, lj + ng, lk + ng)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    if !adj_gas
                        && li + 1 < ni
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng + 1, lj + ng, lk + ng)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    if !adj_gas
                        && lj > 0
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng, lj + ng - 1, lk + ng)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    if !adj_gas
                        && lj + 1 < nj
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng, lj + ng + 1, lk + ng)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    if !adj_gas
                        && lk > 0
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng, lj + ng, lk + ng - 1)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    if !adj_gas
                        && lk + 1 < nk
                        && 1.0 - porosity.eps[mesh.idx_raw(li + ng, lj + ng, lk + ng + 1)]
                            < phi_threshold
                    {
                        adj_gas = true;
                    }
                    mask[c] = adj_gas;
                }
            }
        }
        mask
    } else {
        Vec::new()
    };

    let mut q_sum = 0.0f64;
    let mut q_comp = 0.0f64;

    for (k, p) in points.iter().enumerate() {
        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

        let mut stencil_cells = [(0usize, 0.0f64); 27];
        let mut n_stencil = 0usize;
        let mut w_solid_sum = 0.0f64;
        let mut w_iface_sum = 0.0f64;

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
                    stencil_cells[n_stencil] = (c, w);
                    n_stencil += 1;
                    if phi_threshold > 0.0 && 1.0 - porosity.eps[c] >= phi_threshold {
                        w_solid_sum += w;
                        if surface_only && is_iface_solid[c] {
                            w_iface_sum += w;
                        }
                    }
                }
            }
        }

        if surface_only && w_solid_sum > 1.0e-14 {
            // Only PD points whose own host cell is an interface solid cell
            // exchange heat directly with the gas; deep-interior points whose
            // wide kernel tail merely overlaps the interface cell receive zero
            // direct gas heating so heat enters strictly at the surface layer
            // regardless of kernel width (Trilinear vs QuadraticBSpline).
            let mut own_in_local = true;
            let mut li_own = [0usize; 3];
            for a in 0..3 {
                let h = (global.bounds_hi[a] - global.bounds_lo[a]) / global.dims[a] as f64;
                let g = ((p.pos[a] - global.bounds_lo[a]) / h).floor() as isize;
                let g_idx = if cfg.wrap.periodic[a] {
                    g.rem_euclid(global.dims[a] as isize) as usize
                } else {
                    g.clamp(0, (global.dims[a] - 1) as isize) as usize
                };
                if g_idx < offset[a] || g_idx >= offset[a] + local_dims[a] {
                    own_in_local = false;
                    break;
                }
                li_own[a] = g_idx - offset[a];
            }
            let own_is_iface = own_in_local
                && is_iface_solid[mesh.idx_raw(li_own[0] + ng, li_own[1] + ng, li_own[2] + ng)];
            if own_is_iface && w_iface_sum > 1.0e-14 {
                let inv_wi = 1.0 / w_iface_sum;
                for entry in &mut stencil_cells[..n_stencil] {
                    if is_iface_solid[entry.0] {
                        entry.1 *= inv_wi;
                    } else {
                        entry.1 = 0.0;
                    }
                }
            } else {
                // Deep interior solid point: conduct purely through peri_thermal.
                out_heat.q_dot_solid[k] = 0.0;
                out_heat.q_watts[k] = 0.0;
                out_heat.h_solid[k] = 0.0;
                out_heat.t_gas[k] = solid_temps[k];
                continue;
            }
        } else {
            let sharpen = phi_threshold > 0.0 && w_solid_sum > 1.0e-14;
            if sharpen {
                let inv_ws = 1.0 / w_solid_sum;
                for entry in &mut stencil_cells[..n_stencil] {
                    if 1.0 - porosity.eps[entry.0] >= phi_threshold {
                        entry.1 *= inv_ws;
                    } else {
                        entry.1 = 0.0;
                    }
                }
            }
        }

        // Pass 1: interpolate intrinsic gas state (rho, vel, T, eps, and optional c_p) at point p
        // and cache each stencil cell's local gas temperature T_{g,c} on the stack
        // (allocation-free) for the sliver-guard cap of the energy deposition in Pass 2.
        let need_cp = corr.needs_state_properties();
        let mut rho_g = 0.0;
        let mut vel_g = [0.0; 3];
        let mut t_g = 0.0;
        let mut eps_g = 0.0;
        let mut cp_g = 0.0;
        // Stencil-weighted gas-to-solid difference accumulated from exact
        // per-cell differences: dT_g = Σ_c w_{p,c} (T_{g,c} - T_{s,p}). Equal to
        // t_g - t_s mathematically, but it carries the same per-cell rounding as
        // the Pass 2 deposition, so Σ_c V_c S_{E,c} = -Σ_p Q̇_p holds to round-off
        // relative to Q̇ even when |T_g - T_s| << T (fl(t_g) - t_s would leave an
        // absolute eps·T error per point that the deposition does not share).
        let t_s = solid_temps[k];
        let mut dt_g = 0.0;
        let mut stencil_t = [0.0f64; 27];

        for (s_idx, &(c, w)) in stencil_cells[..n_stencil].iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let eps = porosity.eps[c];
            let u_intr = state.u[c] * (1.0 / eps);
            let prim = eos.cons_to_prim(&u_intr);
            stencil_t[s_idx] = prim.t;
            rho_g += w * prim.rho;
            vel_g[0] += w * prim.u;
            vel_g[1] += w * prim.v;
            vel_g[2] += w * prim.w;
            t_g += w * prim.t;
            dt_g += w * (prim.t - t_s);
            eps_g += w * eps;
            if need_cp {
                cp_g += w * eos.cp_state(&u_intr);
            }
        }

        let du = vel_g[0] - p.vel[0];
        let dv = vel_g[1] - p.vel[1];
        let dw = vel_g[2] - p.vel[2];
        let rel_speed = (du * du + dv * dv + dw * dw).sqrt();

        let h_solid = corr.h_per_solid_vol_state(rho_g, rel_speed, eps_g, t_g, cp_g);
        let q_dot_solid = h_solid * dt_g;
        let q_w = q_dot_solid * p.volume;
        let hv_w = h_solid * p.volume;

        out_heat.q_dot_solid[k] = q_dot_solid;
        out_heat.q_watts[k] = q_w;
        out_heat.h_solid[k] = h_solid;
        out_heat.t_gas[k] = t_g;
        neumaier_add(&mut q_sum, &mut q_comp, q_w);

        // Pass 2: deposit the adjoint source -H_p w_{p,c} D_p / V_c, capped per
        // cell by the sliver guard κ_{p,c} with the excess redistributed onto
        // the cells with headroom (module docs), and the cell-consistent
        // volumetric h_v = hv_w * w_{p,c} / V_c, using the exact same stencil
        // weights. Uncapped stencils deposit exactly w_{p,c} Q_p, which keeps
        // a multi-cell stencil from conducting heat between cells via p.
        // The cap only applies while the point cools the gas (D_p > 0).
        let sign = if dt_g > 0.0 { 1.0 } else { -1.0 };
        let abs_d = dt_g.abs();
        let mut excess = 0.0f64;
        let mut headroom = 0.0f64;
        for (s_idx, &(_, w)) in stencil_cells[..n_stencil].iter().enumerate() {
            if w == 0.0 || sign < 0.0 {
                continue;
            }
            let kappa = ltne_deposition_cap(sign, stencil_t[s_idx], t_s);
            let (e, h) = ltne_deposition_fill_terms(w, abs_d, kappa);
            excess += e;
            headroom += h;
        }
        let mu = ltne_deposition_mu(excess, headroom);
        for (s_idx, &(c, w)) in stencil_cells[..n_stencil].iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            let inv_vc = 1.0 / mesh.cell_volume(c);
            let kappa = ltne_deposition_cap(sign, stencil_t[s_idx], t_s);
            let q_cell_w = hv_w * ltne_deposition_share(dt_g, kappa, mu);
            out_cfd_source.s_e[c] -= q_cell_w * w * inv_vc;
            out_cfd_source.h_v[c] += hv_w * w * inv_vc;
        }
    }

    out_heat.total_q_watts = q_sum + q_comp;

    let mut se_sum = 0.0f64;
    let mut se_comp = 0.0f64;
    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                neumaier_add(&mut se_sum, &mut se_comp, out_cfd_source.s_e[c] * mesh.cell_volume(c));
            }
        }
    }
    out_cfd_source.total_s_e_watts = se_sum + se_comp;
}

// ─── Energy conservation diagnostics ─────────────────────────────────────────

/// Total gas energy `Σ_{c local} V_c (ε ρ E)_c` \[J\] using Neumaier compensated
/// summation.
pub fn total_gas_energy<M: FvMesh>(mesh: &M, state: &CfdState) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for (c, u) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            neumaier_add(&mut sum, &mut comp, u.rho_e * mesh.cell_volume(c));
        }
    }
    sum + comp
}

/// Total solid thermal energy `Σ_{p=0..nlocal} (ρ_s c_s)_p V_p T_{s,p}` \[J\]
/// using Neumaier compensated summation.
pub fn total_solid_energy(pd: &PeriAtom, th: &PeriThermalAtom, nlocal: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for i in 0..nlocal {
        neumaier_add(
            &mut sum,
            &mut comp,
            th.heat_capacity[i] * pd.volume[i] * th.temperature[i],
        );
    }
    sum + comp
}

// ─── Analytical LTNE reference solutions ─────────────────────────────────────

/// Exact analytical solution of the spatially uniform two-temperature thermal
/// equilibration ODE:
///
/// ```text
///   C_g dT_g/dt = -h_v (T_g - T_s)
///   C_s dT_s/dt = +h_v (T_g - T_s)
/// ```
///
/// Returns `(T_g(t), T_s(t), T_eq, tau_eq)`.
#[inline]
pub fn equilibration_analytic(
    t: f64,
    t_g0: f64,
    t_s0: f64,
    c_g: f64,
    c_s: f64,
    h_v: f64,
) -> (f64, f64, f64, f64) {
    let t_eq = (c_g * t_g0 + c_s * t_s0) / (c_g + c_s);
    let tau_eq = (c_g * c_s) / (h_v * (c_g + c_s));
    let decay = (-t / tau_eq).exp();
    let t_g = t_eq + (t_g0 - t_eq) * decay;
    let t_s = t_eq + (t_s0 - t_eq) * decay;
    (t_g, t_s, t_eq, tau_eq)
}

/// Classical 1-D steady two-temperature (LTNE) porous-slab throughflow
/// analytical solution with finite solid conduction (Amiri & Vafai 1994,
/// *Int. J. Heat Mass Transf.* 37(6), 939–954; Nield & Bejan 2017,
/// *Convection in Porous Media*, 5th ed., §2.2):
///
/// ```text
///   ṁ'' c_p dT_g/dx     = -h_v (T_g - T_s)
///   -k_{eff,s} d²T_s/dx² = +h_v (T_g - T_s)
/// ```
///
/// on `x ∈ [0, L]` with boundary conditions:
/// - Gas inlet temperature: `T_g(0) = T_in`
/// - Solid front face adiabatic: `T_s'(0) = 0`
/// - Solid back face fixed: `T_s(L) = T_hot`
///
/// Returns `(T_g(x), T_s(x))`.
#[inline]
pub fn steady_ltne_slab_analytic(
    x: f64,
    length: f64,
    t_in: f64,
    t_hot: f64,
    mdot_cp: f64,
    k_eff_s: f64,
    h_v: f64,
) -> (f64, f64) {
    let alpha = h_v / mdot_cp;
    let beta2 = h_v / k_eff_s;
    let disc = (alpha * alpha + 4.0 * beta2).sqrt();
    let r1 = 0.5 * (-alpha + disc);
    let r2 = 0.5 * (-alpha - disc);

    let f1 = 1.0 + r1 / alpha;
    let f2 = 1.0 + r2 / alpha;
    let denom = f1 * (r1 * length).exp() - f2 * (r2 * length).exp();
    let c1 = (t_hot - t_in) / denom;

    let e1 = (r1 * x).exp();
    let e2 = (r2 * x).exp();
    let t_g = t_in + c1 * (e1 - e2);
    let t_s = t_in + c1 * (f1 * e1 - f2 * e2);
    (t_g, t_s)
}

/// Compute exponentially scaled modified Bessel functions of the first kind,
/// `I_m_scaled(w) = exp(-w) * I_m(w)` for `m = 0..=m_max`, via Miller's
/// downward recurrence normalized by `I_0(w) + 2 Σ_{m=1}^∞ I_m(w) = exp(w)`.
///
/// Rescales intermediate values when approaching `f64` overflow so large
/// arguments `w` remain accurate without overflow or underflow.
pub fn bessel_i_scaled_all(w: f64, m_max: usize) -> Vec<f64> {
    debug_assert!(w >= 0.0, "bessel_i_scaled_all requires w >= 0, got {w}");
    if w == 0.0 {
        let mut out = vec![0.0; m_max + 1];
        out[0] = 1.0;
        return out;
    }
    let m_top = (m_max + 40).max((w + 40.0 + 10.0 * w.sqrt()).ceil() as usize);
    let mut vals = vec![0.0f64; m_top + 2];
    vals[m_top] = 1.0e-300;
    let inv_w = 1.0 / w;
    for m in (1..=m_top).rev() {
        let next = (2.0 * m as f64) * inv_w * vals[m] + vals[m + 1];
        vals[m - 1] = next;
        // Rescale if approaching f64 overflow (1e250).
        if next > 1.0e250 {
            let scale = 1.0e-250;
            for v in vals[(m - 1)..=m_top].iter_mut() {
                *v *= scale;
            }
        }
    }
    let mut norm = vals[0];
    for &v in vals[1..=m_top].iter() {
        norm += 2.0 * v;
    }
    let inv_norm = 1.0 / norm;
    vals[..=m_max].iter().map(|&v| v * inv_norm).collect()
}

/// Exact transient zero-conduction two-temperature porous-medium step-response
/// solution (T. E. W. Schumann 1929, "Heat transfer: a liquid flowing through
/// a porous prism," *J. Franklin Inst.* 208(3), 405–416,
/// doi:10.1016/S0016-0032(29)91186-8).
///
/// Solves the dimensionless coupled hyperbolic system on `y >= 0, z >= 0`:
///
/// ```text
///   ∂Θ_g / ∂y = -(Θ_g - Θ_s)
///   ∂Θ_s / ∂z = +(Θ_g - Θ_s)
/// ```
///
/// where
/// - `y = h_v * x / (ṁ'' * c_{p,g})` is the local number of transfer units,
/// - `z = (h_v / (φ * ρ_s * c_s)) * (t - x / u_g)` is the retarded
///   dimensionless time (`z < 0` ahead of the advective front `x = u_g * t`),
/// - `Θ_g = (T_g - T_0) / (T_in - T_0)`, `Θ_s = (T_s - T_0) / (T_in - T_0)`.
///
/// For `z <= y`, evaluates the direct Bessel series
/// `Θ_s = exp(-(y+z)) Σ_{m=1}^∞ (z/y)^{m/2} I_m(2 √(y z))`,
/// `Θ_g = Θ_s + exp(-(y+z)) I_0(2 √(y z))`; for `z > y`, uses the complementary
/// series in `(y/z)^{m/2} < 1` so every term stays positive and geometrically
/// decaying.
///
/// Returns `(Θ_g(y, z), Θ_s(y, z))` for `y >= 0` and any real `z`.
pub fn schumann_analytic(y: f64, z: f64) -> (f64, f64) {
    debug_assert!(y >= 0.0, "schumann_analytic requires y >= 0, got {y}");
    if z < 0.0 {
        return (0.0, 0.0);
    }
    if y == 0.0 {
        return (1.0, 1.0 - (-z).exp());
    }
    if z == 0.0 {
        return ((-y).exp(), 0.0);
    }

    let sy = y.sqrt();
    let sz = z.sqrt();
    let w = 2.0 * sy * sz;
    let diff = sy - sz;
    let env = (-diff * diff).exp();

    let m_max = (w + 60.0 + 12.0 * w.sqrt()).ceil() as usize;
    let ive = bessel_i_scaled_all(w, m_max);

    if z <= y {
        let r = sz / sy; // <= 1
        let mut r_pow = r;
        let mut sum = 0.0f64;
        for &im in ive[1..=m_max].iter() {
            let term = r_pow * im;
            sum += term;
            r_pow *= r;
            if term < 1.0e-17 * (sum + 1.0e-30) {
                break;
            }
        }
        let theta_s = env * sum;
        let theta_g = theta_s + env * ive[0];
        (theta_g.clamp(0.0, 1.0), theta_s.clamp(0.0, 1.0))
    } else {
        let r = sy / sz; // < 1
        let mut r_pow = r;
        let mut sum = 0.0f64;
        for &im in ive[1..=m_max].iter() {
            let term = r_pow * im;
            sum += term;
            r_pow *= r;
            if term < 1.0e-17 * (sum + 1.0e-30) {
                break;
            }
        }
        let theta_g = 1.0 - env * sum;
        let theta_s = theta_g - env * ive[0];
        (theta_g.clamp(0.0, 1.0), theta_s.clamp(0.0, 1.0))
    }
}

// ─── GRASS sub-App builder & coupling systems ────────────────────────────────

/// Minimum-image displacement vector `xj - xi` respecting periodic `Domain` flags.
#[inline]
fn min_image_disp(xi: [f64; 3], xj: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    let mut d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    for a in 0..3 {
        if pflags[a] && box_size[a] > 0.0 {
            d[a] -= box_size[a] * (d[a] / box_size[a]).round();
        }
    }
    d
}

/// Build an in-process PD thermal sub-App wired with `peri_thermal` nonlocal
/// heat conduction (`thermal_heat_rate` + `thermal_integrate`) and interphase
/// heat-source injection (`apply_interphase_heat_source_system`).
///
/// Builds symmetric reference peridynamic bonds within `horizon` (respecting
/// `domain.periodic_flags()`), computes axis-wise `correction_factors` when
/// `thermal_cfg.surface_correction` is enabled, and applies any configured
/// `thermal_cfg.fixed_layers`; panics on a periodic axis too narrow for the family.
#[allow(clippy::unnecessary_cast)]
pub fn build_peri_thermal_subapp(
    points: &[PeriPoint],
    density: f64,
    dt: f64,
    mut thermal_cfg: ThermalConfig,
    horizon: f64,
    domain: Domain,
) -> App {
    if thermal_cfg.dt.is_none() {
        thermal_cfg.dt = Some(dt);
    }

    let mut app = App::new();
    let mut atoms = Atom::new();
    atoms.dt = dt as Real;
    let registry = AtomDataRegistry::default();
    app.add_resource(atoms);
    app.add_resource(registry);
    soil_core::register_atom_data!(&mut app, PeriAtom::new());
    soil_core::register_atom_data!(&mut app, BondStore::new());
    soil_core::register_atom_data!(&mut app, PeriThermalAtom::new());

    let table = PeriMaterialTable {
        horizon,
        ..Default::default()
    };
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    app.add_resource(table);
    app.add_resource(domain);
    app.add_resource(RunConfig::default());
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_resource(CommConfig::default());
    app.add_resource(CommTopology {
        swap_directions: [[-1, -1, -1], [-1, -1, -1]],
        periodic_swap: [[0.0; 3], [0.0; 3]],
        swap_data: Vec::new(),
        maxneed: [0, 0, 0],
    });
    app.add_resource(CommBuffers::default());
    let th_state = PeriThermalState {
        families_initialized: true,
        ..Default::default()
    };
    app.add_resource(th_state);
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(PeriSolidFraction::default());

    // Populate points and thermal columns synchronously before first parent tick.
    {
        let atoms_ptr = app.resource_cell(TypeId::of::<Atom>()).unwrap();
        let reg_ptr = app
            .resource_cell(TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let mut atoms_ref = atoms_ptr.borrow_mut();
        let reg_ref = reg_ptr.borrow();
        let atoms_mut = atoms_ref.downcast_mut::<Atom>().unwrap();
        let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();

        push_peri_points(atoms_mut, reg, points, density);
        let n = points.len();
        let rc = thermal_cfg.volumetric_heat_capacity(density);
        let k0 = thermal_cfg.conductivity_at(thermal_cfg.initial_temperature);

        {
            let pd = reg.expect::<PeriAtom>("build_peri_thermal_subapp");
            let mut th = reg.expect_mut::<PeriThermalAtom>("build_peri_thermal_subapp");
            for i in 0..n {
                th.temperature[i] = thermal_cfg.initial_temperature;
                th.conductivity[i] = k0;
                th.heat_capacity[i] = rc;
                th.heat_source[i] = 0.0;
                th.heat_rate[i] = 0.0;
                th.surface_correction[i] = [1.0, 1.0, 1.0];
                th.eigenstrain[i] = thermal_cfg.eigenstrain;
                th.inelastic_theta[i] = 0.0;
            }
            for layer in &thermal_cfg.fixed_layers {
                layer.apply(&pd.ref_pos[..n], &mut th.temperature[..n]);
            }
        }

        // Build symmetric reference thermal bonds within `horizon` and compute
        // axis-wise surface correction factors.
        if horizon > 0.0 {
            let delta_sq = horizon * horizon;
            let kappa_unit = micro_conductivity(1.0, horizon, thermal_cfg.dim);
            let family = FamilyQuadrature {
                partial_volume: PartialVolumeScheme::None,
                dim: thermal_cfg.dim.n(),
            };

            let mut pd = reg.expect_mut::<PeriAtom>("build_peri_thermal_subapp");
            let mut th = reg.expect_mut::<PeriThermalAtom>("build_peri_thermal_subapp");
            let mut bond_store = reg.expect_mut::<BondStore>("build_peri_thermal_subapp");
            while bond_store.bonds.len() < n {
                bond_store.bonds.push(Vec::new());
            }

            let mut geom: Vec<([f64; 3], f64)> = Vec::with_capacity(64);
            for i in 0..n {
                geom.clear();
                let pos_i = pd.ref_pos[i];
                for j in 0..n {
                    let xi = min_image_disp(pos_i, pd.ref_pos[j], pflags, box_size);
                    let r2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
                    if r2 > delta_sq {
                        continue;
                    }
                    assert_one_periodic_image(xi, pflags, box_size, horizon, pd.volume[j], family);
                    if i != j && r2 > 0.0 {
                        let r0 = r2.sqrt();
                        bond_store.bonds[i].push(BondEntry {
                            partner_tag: atoms_mut.tag[j],
                            bond_type: BOND_INTACT,
                            r0,
                        });
                        geom.push((xi, pd.volume[j]));
                    }
                }
                pd.n0[i] = bond_store.bonds[i].len() as f64;
                if thermal_cfg.surface_correction {
                    th.surface_correction[i] = correction_factors(1.0, kappa_unit, &geom);
                }
            }
        }
    }

    app.add_resource(thermal_cfg);
    app.add_update_system(
        apply_interphase_heat_source_system.label(APPLY_INTERPHASE_HEAT_SOURCE_LABEL),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(thermal_heat_rate, ParticleSimScheduleSet::Force);
    app.add_update_system(thermal_integrate, ParticleSimScheduleSet::FinalIntegration);

    app
}

/// Resource storing the rank-local back-plane conductive heat flow rate
/// evaluated in `ParticleSimScheduleSet::PostForce` while ghost temperatures
/// are guaranteed fresh.
#[derive(Clone, Copy, Debug, Default)]
pub struct BackPlaneFlux {
    /// Axial coordinate `x` \[m\] of the sampling plane perpendicular to axis 0.
    pub cut_x: f64,
    /// Rank-local inward conductive heat flow rate `-q_pd` \[W\] crossing `cut_x`
    /// in the `-x` direction (positive when heat enters the domain from `x > cut_x`).
    pub local_inward_watts: f64,
}

/// PD sub-App `PostForce` system: evaluate the rank-local conductive heat flow
/// crossing `BackPlaneFlux::cut_x` (axis 0, positive in `-x`) via
/// `peri_thermal::plane_crossing_heat_flux` while ghost temperatures are fresh.
pub fn record_back_plane_flux(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    mut out: ResMut<BackPlaneFlux>,
) {
    let pd = reg.expect::<PeriAtom>("record_back_plane_flux");
    let th = reg.expect::<PeriThermalAtom>("record_back_plane_flux");
    let bs = reg.expect::<BondStore>("record_back_plane_flux");
    let map = ThermalTagIndex::build(&atoms);
    // Heat flows in -x from the hot mirror collar into the slab; inward flow is -q_pd.
    out.local_inward_watts =
        -plane_crossing_heat_flux(0, out.cut_x, &atoms, &pd, &th, &bs, &table, &cfg, &map);
}

/// Build a SOIL + `PeriThermalPlugin` sub-App from a TOML configuration string,
/// scaling per-point volumes by `phi` and applying an optional linear initial
/// temperature ramp in `ScheduleSetupSet::PostSetup`.
///
/// Wires the standard SOIL plugin stack (`CommunicationPlugin`, `DomainPlugin`,
/// `NeighborPlugin`, `GroupPlugin`, `RunPlugin`, `PeriAtomPlugin`,
/// `PeriLatticePlugin`, `PeriThermalPlugin`), schedules
/// [`apply_interphase_heat_source_system`] in
/// `ParticleSimScheduleSet::PreInitialIntegration` (so exported
/// `point_indices` are applied before `NeighborPlugin::sort_atoms_by_bin` and
/// `comm_exchange` permute or migrate rows), and optionally registers
/// [`BackPlaneFlux`] + [`record_back_plane_flux`] in
/// `ParticleSimScheduleSet::PostForce` when `back_flux_cut_x` is `Some(cut_x)`.
///
/// The returned `App` is left unprepared so [`couple_peri_cfd_thermal`] can
/// prepare it exactly once through `grass_multi::SubApps::prepare`.
///
/// A periodic axis too narrow for the family is not refused here and loses bonds silently, until dev_soil_peri, which builds the family, refuses it.
pub fn build_peri_thermal_plugin_subapp(
    toml_cfg: &str,
    phi: f64,
    init_ramp: Option<(f64, f64, f64)>,
    back_flux_cut_x: Option<f64>,
) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    // Scale lattice volumes by solid volume fraction `phi` so `V_p = phi * V_cell`
    // before step-0 borders/families build, and optionally initialize a generic
    // linear temperature ramp on physical points.
    app.add_setup_system(
        move |atoms: Res<Atom>, reg: Res<AtomDataRegistry>, cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = reg.expect_mut::<PeriAtom>("init_peri_ltne");
            let mut th = reg.expect_mut::<PeriThermalAtom>("init_peri_ltne");
            for i in 0..nlocal {
                pd.volume[i] *= phi;
                if let Some((length, t_in, t_hot)) = init_ramp {
                    let in_fixed = cfg.fixed_layers.iter().any(|l| l.contains(pd.ref_pos[i]));
                    if !in_fixed {
                        let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
                        th.temperature[i] = t_in + (t_hot - t_in) * frac;
                    }
                }
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    // Inject imported interphase heat source in `PreInitialIntegration` so
    // `heat.point_indices` (captured by `export_peri_points_thermal` before
    // `TickPeri`) are applied BEFORE `NeighborPlugin`'s `sort_atoms_by_bin`
    // and `comm_exchange` permute or migrate `Atom` + `PeriThermalAtom` rows.
    app.add_update_system(
        apply_interphase_heat_source_system.label(APPLY_INTERPHASE_HEAT_SOURCE_LABEL),
        ParticleSimScheduleSet::PreInitialIntegration,
    );

    if let Some(cut_x) = back_flux_cut_x {
        app.add_resource(BackPlaneFlux {
            cut_x,
            local_inward_watts: 0.0,
        });
        app.add_update_system(record_back_plane_flux, ParticleSimScheduleSet::PostForce);
    }

    if app.get_resource_ref::<PeriSolidFraction>().is_none() {
        app.add_resource(PeriSolidFraction::default());
    }

    app
}

/// Returns `true` if `pos` lies inside any configured [`FixedLayer`].
#[inline]
fn in_any_fixed_layer(pos: [f64; 3], layers: &[FixedLayer]) -> bool {
    layers.iter().any(|l| l.contains(pos))
}

/// Parent `CouplePhase::Export` system: export physical (non-fictitious) PD
/// points (`Atom` + `PeriAtom.volume`) and solid temperatures
/// (`PeriThermalAtom.temperature`) from `PeriNs` to `CfdNs`.
///
/// Points inside `ThermalConfig::fixed_layers` are treated as fictitious
/// Dirichlet boundary points outside the fluid domain and excluded from
/// fluid-solid deposition and interphase heat exchange.
#[allow(clippy::unnecessary_cast)]
pub fn export_peri_points_thermal(
    atoms: MultiRes<Atom, PeriNs>,
    reg: MultiRes<AtomDataRegistry, PeriNs>,
    thermal_cfg: MultiRes<ThermalConfig, PeriNs>,
    solid_frac: MultiRes<PeriSolidFraction, PeriNs>,
    mut out_pts: MultiResMut<PeriPointSet, CfdNs>,
    mut out_th: MultiResMut<PeriPointThermal, CfdNs>,
) {
    let n = atoms.nlocal() as usize;
    let peri = reg
        .get::<PeriAtom>()
        .expect("PeriAtom not registered on peri sub-App");
    let th = reg
        .get::<PeriThermalAtom>()
        .expect("PeriThermalAtom not registered on peri sub-App");

    out_pts.points.clear();
    out_th.point_indices.clear();
    out_th.temps.clear();
    out_pts.points.reserve(n);
    out_th.point_indices.reserve(n);
    out_th.temps.reserve(n);

    for i in 0..n {
        if in_any_fixed_layer(peri.ref_pos[i], &thermal_cfg.fixed_layers) {
            continue;
        }
        out_pts.points.push(PeriPoint {
            id: atoms.tag[i] as u64,
            pos: [
                atoms.pos[i][0] as f64,
                atoms.pos[i][1] as f64,
                atoms.pos[i][2] as f64,
            ],
            vel: [
                atoms.vel[i][0] as f64,
                atoms.vel[i][1] as f64,
                atoms.vel[i][2] as f64,
            ],
            volume: solid_frac.for_point(i) * peri.volume[i],
        });
        out_th.point_indices.push(i);
        out_th.temps.push(th.temperature[i]);
    }
}

/// CFD sub-App `PreFlux` system: compute conservative interphase heat transfer
/// and deposit `CfdEnergySourceField` at `RkStage::First` of each step.
///
/// Holding `CfdEnergySourceField` constant across the stages of TVD-RK3
/// guarantees that the total energy removed from the gas in one step equals
/// `dt · Σ_p Q̇_{gs,p}` identically, matching the solid's energy gain to
/// machine round-off.
#[allow(clippy::too_many_arguments)]
pub fn compute_heat_exchange_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    solver: Res<SolverState>,
    points: Res<PeriPointSet>,
    point_th: Res<PeriPointThermal>,
    por_cfg: Res<PorosityConfig>,
    heat_cfg: Res<HeatExchangeConfig>,
    mut out_heat: ResMut<InterphaseHeatTransfer>,
    mut out_cfd_source: ResMut<CfdEnergySourceField>,
) {
    if solver.rk_stage != RkStage::First {
        return;
    }
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    compute_interphase_heat_exchange(
        &mesh,
        &state,
        &por,
        &*eos.0,
        &points.points,
        &point_th.temps,
        &point_th.point_indices,
        *por_cfg,
        &heat_cfg.correlation,
        &mut out_heat,
        &mut out_cfd_source,
    );
}

/// CFD sub-App `PreFlux` system: evaluate conservative interphase heat
/// exchange on **every** RK stage (without freezing [`CfdEnergySourceField`]
/// on stages 2 and 3).
///
/// Re-evaluating the gas-side interphase heat source on every RK stage
/// eliminates frozen-source pseudo-time limit cycles in stiff high-`h_v`
/// porous media when paired with [`point_implicit_ltne_pre_update_system`].
/// Operates in allocation-free SoA layout with no `f64` atomics.
#[allow(clippy::too_many_arguments)]
pub fn compute_heat_exchange_all_stages_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    points: Res<PeriPointSet>,
    point_th: Res<PeriPointThermal>,
    por_cfg: Res<PorosityConfig>,
    heat_cfg: Res<HeatExchangeConfig>,
    sharpening: Option<Res<InterfaceSharpeningConfig>>,
    mut out_heat: ResMut<InterphaseHeatTransfer>,
    mut out_cfd_source: ResMut<CfdEnergySourceField>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let sharp = sharpening.map_or(InterfaceSharpeningConfig::DISABLED, |s| *s);
    compute_interphase_heat_exchange_global_with_config(
        &mesh,
        &global,
        &state,
        &por,
        &*eos.0,
        &points.points,
        &point_th.temps,
        &point_th.point_indices,
        *por_cfg,
        &heat_cfg.correlation,
        sharp,
        &mut out_heat,
        &mut out_cfd_source,
    );
}

/// CFD sub-App `PreFlux` system (`feature = "mpi-routing"`): evaluate
/// MPI-routed conservative interphase heat exchange on **every** RK stage
/// (without freezing [`CfdEnergySourceField`] on stages 2 and 3).
///
/// Schedule in `MeshScheduleSet::PreFlux` with `.label("peri_cfd_heat_exchange")`
/// after `sync_mpi_thermal_system.before("peri_cfd_heat_exchange")`. Solid
/// temperatures are held constant across the RK stages of a single CFD step,
/// so the `RkStage::First` thermal sync keeps `MpiCouplingBuffers` current for
/// all stages while reusing all SoA scratch buffers without per-stage heap
/// allocations or `f64` atomics.
///
/// Like its serial twin [`compute_heat_exchange_all_stages_system`], it honours
/// an optional [`InterfaceSharpeningConfig`] resource (`phi_threshold` and
/// `surface_only_heat_exchange`), with the stencil weights `W_s,p` / `W_i,p`
/// reduced across rank cuts by
/// `crate::seam::compute_interphase_heat_exchange_mpi_with_config`.
#[cfg(feature = "mpi-routing")]
#[allow(clippy::too_many_arguments)]
pub fn compute_heat_exchange_all_stages_mpi_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    por_cfg: Res<PorosityConfig>,
    heat_cfg: Res<HeatExchangeConfig>,
    comm: Res<grass_mpi::CommResource>,
    sharpening: Option<Res<InterfaceSharpeningConfig>>,
    mut mpi_bufs: ResMut<crate::seam::MpiCouplingBuffers>,
    mut out_heat: ResMut<InterphaseHeatTransfer>,
    mut out_cfd_source: ResMut<CfdEnergySourceField>,
) {
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let global = mpi_bufs
        .global_grid
        .clone()
        .unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(&mesh));
    let sharp = sharpening.map_or(InterfaceSharpeningConfig::DISABLED, |s| *s);
    crate::seam::compute_interphase_heat_exchange_mpi_with_config(
        &mesh,
        &global,
        &state,
        &por,
        &*eos.0,
        *por_cfg,
        &heat_cfg.correlation,
        sharp,
        comm.0.as_ref(),
        &mut mpi_bufs,
        &mut out_heat,
        &mut out_cfd_source,
    );
}

/// Schedule label for [`point_implicit_ltne_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
pub const POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL: &str = "peri_cfd_point_implicit_ltne_pre_update";

/// Compute the tangent isochoric specific heat `c_v = (∂e / ∂T)_ρ` [J/(kg·K)]
/// at an intrinsic conserved state `u_intr` via central finite differences of
/// `eos.temperature(&u)` at fixed density and velocity.
///
/// For calorically perfect (`IdealGas`) and thermally perfect
/// (`ThermallyPerfectGas`) gases this matches `c_v(T) = c_p(T) - R`; for
/// dissociating equilibrium real gases (`EquilibriumAir`) it captures the true
/// local `(∂T / ∂e)_ρ^{-1}` slope (which is strictly smaller than `c_p / γ_s`
/// whenever `(∂Z / ∂ρ)_T < 0`), preventing under-damped point-implicit LTNE
/// updates and non-finite overshoot in high-enthalpy flows.
#[inline]
pub fn tangent_cv_state<E: Eos + ?Sized>(eos: &E, u_intr: &ConsVar) -> f64 {
    let fallback = || {
        let cp = eos.cp_state(u_intr);
        let gamma = eos.gamma_state(u_intr).clamp(1.01, 3.0);
        if cp.is_finite() && cp > 0.0 {
            (cp / gamma).max(1.0)
        } else {
            717.0
        }
    };
    let cv_fb = fallback();
    if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() || !u_intr.rho_e.is_finite() {
        return cv_fb;
    }
    let e_int = (u_intr.rho_e - u_intr.kinetic_energy()) / u_intr.rho;
    if e_int <= 0.0 || !e_int.is_finite() {
        return cv_fb;
    }
    let de = (1.0e-4 * e_int).max(1.0).min(0.25 * e_int);
    let d_rho_e = u_intr.rho * de;
    let mut u_plus = *u_intr;
    let mut u_minus = *u_intr;
    u_plus.rho_e += d_rho_e;
    u_minus.rho_e -= d_rho_e;
    let t_plus = eos.temperature(&u_plus);
    let t_minus = eos.temperature(&u_minus);
    let dt = t_plus - t_minus;
    if dt > 0.0 && dt.is_finite() {
        let cv = (2.0 * de) / dt;
        if cv.is_finite() && cv > 0.0 && cv <= 1.0e5 {
            // Preserve exact bit-identical `cp / gamma` for calorically perfect
            // ideal gases (avoiding O(1e-12) finite-difference cancellation noise
            // in sensitive Krylov/Anderson trajectories) while retaining the
            // full finite-difference tangent `(de/dT)_rho` whenever the EOS
            // departs from `cp / gamma`.
            if (cv - cv_fb).abs() <= 1.0e-9 * cv_fb {
                return cv_fb;
            }
            return cv.max(1.0);
        }
    }
    cv_fb
}

/// Apply the exact Sherman–Morrison rank-1 point-implicit LTNE operator fused
/// with Weiss–Smith low-Mach preconditioning and dual-time BDF diagonal
/// scaling to a cell's preconditioned conserved residual `rhs_in`.
///
/// Given `rhs_in = lts * A_0^{-1} R` where
/// `A_0 = P(β²) + σ I = (1 + σ) P(β_eff²)` with
/// `β_eff² = β² (1 + σ) / (1 + σ β²)`, this returns
///
/// ```text
///   rhs_out = lts * (A_0 + α e_5 w_T^T)^{-1} R
///           = rhs_in - [α (w_T^T rhs_in) / (1 + α (w_T^T A_0^{-1} e_5))] (A_0^{-1} e_5)
/// ```
///
/// where `α = Δτ_c h_v / (ε ρ c_v) >= 0` is the dimensionless LTNE stiffness
/// number, `e_5 = [0, 0, 0, 0, 1]^T`, and
/// `w_T^T = ε ρ c_v (∂T_g / ∂U)^T = [½|u|² - e_int, -u, -v, -w, 1]`.
///
/// Key properties:
/// - **Exact fixed point**: `rhs_out == 0 ⟺ rhs_in == 0 ⟺ R == 0` for all
///   `α >= 0`, `β_eff² ∈ (0, 1]`, and `σ >= 0` (zero splitting error).
/// - **Unconditional L-stability under Weiss–Smith**: the denominator
///   `D = 1 + α [1 + (γ - 1) β_eff²] / [γ (1 + σ)] >= 1` smoothly bridges the
///   constant-volume rate `h_v / (ε ρ c_v)` at `β_eff² = 1` to the isobaric
///   constant-pressure rate `h_v / (ε ρ c_p)` as `β_eff² -> 0`, damping both
///   the energy and Weiss–Smith isobaric density modes together.
/// - **Identity limit**: returns `rhs_in` unchanged when `α <= 0`.
#[inline]
pub fn apply_point_implicit_ltne_precond(
    rhs_in: ConsVar,
    u_intr: &ConsVar,
    eos: &dyn Eos,
    alpha_ltne: f64,
    beta_eff_sq: f64,
    sigma_bdf: f64,
) -> ConsVar {
    if alpha_ltne <= 0.0 || !alpha_ltne.is_finite() {
        return rhs_in;
    }
    let inv_rho = 1.0 / u_intr.rho.max(1e-30);
    let ux = u_intr.rho_u * inv_rho;
    let uy = u_intr.rho_v * inv_rho;
    let uz = u_intr.rho_w * inv_rho;
    let q2 = ux * ux + uy * uy + uz * uz;
    let p = eos.pressure(u_intr).max(1e-30);
    let c = eos.sound_speed(u_intr).max(1e-12);
    let c2 = c * c;
    let gamma = (c2 * u_intr.rho / p).clamp(1.01, 3.0);
    let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
    let h_total = (u_intr.rho_e + p) * inv_rho;

    let inv_one_plus_sigma = 1.0 / (1.0 + sigma_bdf.max(0.0));
    let beta_eff = beta_eff_sq.max(1e-8);

    // w_T^T rhs_in where w_T^T = [0.5 |u|^2 - e_int, -ux, -uy, -uz, 1].
    let wt_dot_rhs = rhs_in.rho_e
        - (ux * rhs_in.rho_u + uy * rhs_in.rho_v + uz * rhs_in.rho_w)
        + (0.5 * q2 - e_int) * rhs_in.rho;

    // w_T^T A_0^{-1} e_5 = [1 + (gamma - 1) * beta_eff] / [gamma * (1 + sigma)].
    let wt_dot_q = (1.0 + (gamma - 1.0) * beta_eff) * inv_one_plus_sigma / gamma;
    let denom = 1.0 + alpha_ltne * wt_dot_q;
    let scale = (alpha_ltne * wt_dot_rhs / denom) * inv_one_plus_sigma;

    if (beta_eff - 1.0).abs() <= 1e-12 {
        ConsVar {
            rho: rhs_in.rho,
            rho_u: rhs_in.rho_u,
            rho_v: rhs_in.rho_v,
            rho_w: rhs_in.rho_w,
            rho_e: rhs_in.rho_e - scale,
        }
    } else {
        let k = (1.0 - beta_eff) * (gamma - 1.0) / c2;
        let q_rho = -k;
        let q_e = 1.0 - k * h_total;
        ConsVar {
            rho: rhs_in.rho - scale * q_rho,
            rho_u: rhs_in.rho_u - scale * (q_rho * ux),
            rho_v: rhs_in.rho_v - scale * (q_rho * uy),
            rho_w: rhs_in.rho_w - scale * (q_rho * uz),
            rho_e: rhs_in.rho_e - scale * q_e,
        }
    }
}

/// CFD sub-App `MeshScheduleSet::PreUpdate` system: gas-side point-implicit
/// LTNE preconditioning fused with [`LowMachPrecond::WeissSmith`], dual-time
/// BDF diagonal scaling, and local pseudo-time stepping.
///
/// Schedule strictly **after** [`crate::quasi_steady::dual_time_pre_update_system`]
/// (using `.after(DUAL_TIME_PRE_UPDATE_LABEL)` or [`PointImplicitLtnePlugin`])
/// so that:
/// 1. `dual_time_pre_update_system` records the unscaled discrete PDE residual
///    norm before any preconditioning;
/// 2. `dual_time_pre_update_system` applies `lts * A_0^{-1}` where
///    `A_0 = P(β²) + σ I`; and
/// 3. this system post-multiplies by the exact Sherman–Morrison rank-1
///    operator via [`apply_point_implicit_ltne_precond`], yielding
///    `lts * (P(β²) + σ I - Δτ_c J_LTNE)^{-1} R` to machine precision.
///
/// Also operates standalone when [`QuasiSteadySoaBuffers`] is absent or
/// [`LowMachPrecond::None`] is active (`β_eff² = 1`, `σ = 0`, `lts = 1`).
/// Operates purely cell-locally in allocation-free SoA layout with no `f64`
/// atomics, preserving exact MPI decomposition invariance and the exact
/// steady / dual-time fixed point (`rhs == 0`).
#[allow(clippy::too_many_arguments)]
pub fn point_implicit_ltne_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    solver: Res<SolverState>,
    heat_cfg: Res<HeatExchangeConfig>,
    cfd_source: Option<Res<CfdEnergySourceField>>,
    qs_bufs: Option<Res<QuasiSteadySoaBuffers>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let eos_ref: &dyn Eos = &*eos.0;
    let n_total = mesh.n_cells_total();
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }

    let (use_ws, use_lts, use_pi, use_dps, dt_solid, a0) = if let Some(bufs) = qs_bufs.as_deref() {
        let use_dual =
            bufs.active_dt_solid > 0.0 && bufs.has_u_n && bufs.u_n_rho.len() >= n_total;
        let use_ws = matches!(bufs.active_precond, LowMachPrecond::WeissSmith(_));
        let (use_lts, use_dps) = match bufs.active_precond {
            LowMachPrecond::WeissSmith(ws) => (
                ws.local_time_stepping,
                ws.darcy_pressure_smoother_cfl > 0.0 && ws.darcy_pressure_smoother_cfl.is_finite(),
            ),
            LowMachPrecond::None => (false, false),
        };
        let use_pi = use_dual && bufs.active_point_implicit_scale;
        (
            use_ws,
            use_lts,
            use_pi,
            use_dps,
            bufs.active_dt_solid,
            bufs.active_alpha[0],
        )
    } else {
        (false, false, false, false, 0.0, 0.0)
    };

    let has_beta = use_ws
        && qs_bufs
            .as_deref()
            .is_some_and(|b| b.cell_beta_sq.len() >= n_total);
    let has_lts = use_lts
        && qs_bufs
            .as_deref()
            .is_some_and(|b| b.local_dt_scale.len() >= n_total);
    let has_dps_dt_diff = use_dps
        && qs_bufs
            .as_deref()
            .is_some_and(|b| b.dps_dt_diff.len() >= n_total);
    let deposited_hv_slice = cfd_source
        .as_deref()
        .filter(|src| src.h_v.len() >= n_total)
        .map(|src| src.h_v.as_slice());

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps[c];
        if eps <= 1.0e-12 || !eps.is_finite() {
            continue;
        }
        let deposited_hv = deposited_hv_slice.map(|s| s[c]);
        if let Some(hv) = deposited_hv {
            if hv <= 0.0 || !hv.is_finite() {
                continue;
            }
        } else {
            let phi = 1.0 - eps;
            if phi <= 1.0e-12 {
                continue;
            }
        }
        let u_intr = state.u[c] * (1.0 / eps);
        if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
            continue;
        }
        let prim = eos_ref.cons_to_prim(&u_intr);
        if prim.t <= 0.0 || !prim.t.is_finite() {
            continue;
        }
        let h_v = match deposited_hv {
            Some(hv) => hv,
            None => {
                let q2 = prim.u * prim.u + prim.v * prim.v + prim.w * prim.w;
                let speed = q2.sqrt();
                let cp_cell = if heat_cfg.correlation.needs_state_properties() {
                    eos_ref.cp_state(&u_intr)
                } else {
                    0.0
                };
                heat_cfg
                    .correlation
                    .bulk_hv_state(prim.rho, speed, eps, prim.t, cp_cell)
            }
        };
        if h_v <= 0.0 || !h_v.is_finite() {
            continue;
        }
        // Tangent isochoric specific heat c_v = (de/dT)_rho from EOS state
        // (exact for calorically perfect, thermally perfect, and dissociating
        // equilibrium real gases where c_p / gamma_s > (de/dT)_rho).
        let cv_cell = tangent_cv_state(eos_ref, &u_intr);
        let rho_cv = prim.rho * cv_cell;
        let denom_cap = (eps * rho_cv).max(1.0e-30);

        let lts = if has_lts {
            qs_bufs.as_deref().unwrap().local_dt_scale[c]
        } else {
            1.0
        };
        let beta_sq = if has_beta {
            qs_bufs.as_deref().unwrap().cell_beta_sq[c]
        } else {
            1.0
        };
        let dt_c = dt * lts;
        let sigma = if use_pi { a0 * dt_c / dt_solid } else { 0.0 };
        let mut beta_eff_sq = if use_ws {
            if use_pi {
                (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0)
            } else {
                beta_sq
            }
        } else {
            1.0
        };
        if has_dps_dt_diff {
            let bufs = qs_bufs.as_deref().unwrap();
            let dt_diff = bufs.dps_dt_diff[c];
            if dt_diff > 0.0 && dt_diff.is_finite() {
                let sigma_diff = bufs.dps_sigma_diff.get(c).copied().unwrap_or(0.0).max(0.0);
                // `beta_dps_sq = eta * beta_eff^2 / (1 + sigma_diff)` is the
                // Darcy smoother's pressure-mode gain for residuals that are
                // *smooth* over its tridiagonal stencil (the diffusive part of
                // `(1 + sigma_diff - dt_diff div(D grad))^{-1}` cancels). The
                // cell-local LTNE deposition `S_{E,c} = -h_{v,c} (T_{g,c} - T_s)`
                // makes the stiff energy residual cell-sharp, and on a
                // cell-sharp residual the smoother's realised gain is smaller by
                // ~`sqrt(1 + 4 g)` (g = dt_diff D / h^2, ~25 in stiff porous
                // cells). Feeding the smooth-mode `beta_dps_sq` (~10) into the
                // rank-1 Sherman-Morrison inverse then over-corrects the
                // cell-local LTNE energy/density mode every stage, and the
                // pseudo-time residual stalls in an undamped limit cycle next to
                // porous/pure-gas edges. Cap the smoother-driven coupling at the
                // exact unpreconditioned constant-volume limit `beta_eff^2 = 1`,
                // where the operator reduces to the cell-local LTNE Jacobian
                // `dS_{E,c}/dT_{g,c} = -h_{v,c}` acting on `rho_e` alone and makes
                // no assumption about the non-local smoother. The fixed point
                // (`rhs == 0`) and cell-locality (MPI invariance) are unchanged.
                let beta_dps_sq =
                    ((dt_diff / (1.0 + sigma_diff)) * (1.0 + sigma) / dt_c.max(1e-30)).min(1.0);
                if beta_dps_sq.is_finite() {
                    beta_eff_sq = beta_eff_sq.max(beta_dps_sq);
                }
            }
        }
        let alpha_ltne = dt_c * h_v / denom_cap;
        let mut rhs_new = apply_point_implicit_ltne_precond(
            state.rhs[c],
            &u_intr,
            eos_ref,
            alpha_ltne,
            beta_eff_sq,
            sigma,
        );
        // Positivity-preserving under-relaxation for extreme jumps and low-phi
        // redeposit sliver cells: ensure a single stage cannot drop bulk
        // density below 50% of its current positive value or drop bulk total
        // energy by more than 50% of the current bulk internal energy.
        // We intentionally do NOT form a trial kinetic energy from
        // `rhs_new.rho_u/v/w` here because `PointImplicitDragPrecondPlugin`
        // runs after `PointImplicitLtnePlugin` in `PreUpdate`, so momentum
        // residuals may still carry un-preconditioned stiff Darcy drag.
        // Multiplying by a strictly positive scalar preserves the exact fixed
        // point (`rhs == 0`) and exact MPI decomposition invariance.
        let u_bulk = state.u[c];
        let drho_step = dt * rhs_new.rho;
        let rho_bulk = u_bulk.rho;
        if drho_step < -0.5 * rho_bulk {
            let relax = (0.5 * rho_bulk) / (-drho_step);
            rhs_new = rhs_new * relax;
        }
        let e_int_bulk = u_bulk.rho_e - u_bulk.kinetic_energy();
        if e_int_bulk > 0.0 && e_int_bulk.is_finite() {
            let de_step = dt * rhs_new.rho_e;
            if !de_step.is_finite() {
                rhs_new = rhs_new * 1.0e-6;
            } else if de_step < -0.5 * e_int_bulk {
                let relax_e = ((0.5 * e_int_bulk) / (-de_step)).clamp(1.0e-6, 1.0);
                rhs_new = rhs_new * relax_e;
            }
        }
        state.rhs[c] = rhs_new;
    }
}

/// Plugin registering [`point_implicit_ltne_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate` strictly after [`DUAL_TIME_PRE_UPDATE_LABEL`].
///
/// Pair with [`compute_heat_exchange_all_stages_system`] (or
/// `compute_heat_exchange_all_stages_mpi_system` under `feature = "mpi-routing"`)
/// in `MeshScheduleSet::PreFlux` for unconditionally stable pseudo-time
/// convergence in stiff high-`h_v` porous LTNE flows with or without
/// [`LowMachPrecond::WeissSmith`].
pub struct PointImplicitLtnePlugin<M: FvMesh> {
    _marker: PhantomData<M>,
}

impl<M: FvMesh> Default for PointImplicitLtnePlugin<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: FvMesh> PointImplicitLtnePlugin<M> {
    /// Create a new [`PointImplicitLtnePlugin`].
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> Plugin for PointImplicitLtnePlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_update_system(
            point_implicit_ltne_pre_update_system::<M>
                .after(DUAL_TIME_PRE_UPDATE_LABEL)
                .after(DARCY_PRESSURE_SMOOTHER_LABEL)
                .label(POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL),
            MeshScheduleSet::PreUpdate,
        );
    }
}

/// CFD sub-App `PostFlux` system: add the deposited volumetric energy source
/// `S_{E,c}` [W/m³] to `CfdState.rhs[c].rho_e` for every local cell.
pub fn cfd_energy_source_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    source: Res<CfdEnergySourceField>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) && c < source.s_e.len() {
            state.rhs[c].rho_e += source.s_e[c];
        }
    }
}

/// Parent `CouplePhase::Import` system: copy [`InterphaseHeatTransfer`] from
/// `CfdNs` to `PeriNs`.
pub fn import_heat_exchange(
    src: MultiRes<InterphaseHeatTransfer, CfdNs>,
    mut dst: MultiResMut<InterphaseHeatTransfer, PeriNs>,
) {
    dst.copy_from(&src);
}

/// Schedule label for [`apply_interphase_heat_source_system`].
pub const APPLY_INTERPHASE_HEAT_SOURCE_LABEL: &str = "peri_cfd_apply_interphase_heat_source";

/// Schedule label for [`apply_solid_point_implicit_ltne_system`] in
/// `ParticleSimScheduleSet::PostForce`.
pub const SOLID_POINT_IMPLICIT_LTNE_LABEL: &str = "peri_cfd_solid_point_implicit_ltne";

/// Default safety factor applied to [`peri_thermal_stable_dt`] by
/// [`step_peri_thermal_subcycled`] and multirate solid subcycling.
pub const PERI_THERMAL_SUBCYCLE_CFL: f64 = 0.35;

/// Compute the rank-local (and optionally MPI-reduced) minimum explicit
/// forward-Euler stable timestep \[s\] from `peri_thermal` resources, accounting
/// for `ThermalConfig::surface_correction` (`bond_correction`) scaling.
pub fn peri_thermal_stable_dt_from_resources(
    atoms: &Atom,
    reg: &AtomDataRegistry,
    table: &PeriMaterialTable,
    cfg: &ThermalConfig,
    domain: &Domain,
    comm: Option<&CommResource>,
) -> Option<f64> {
    let pd = reg.get::<PeriAtom>()?;
    let th = reg.get::<PeriThermalAtom>()?;
    let bonds = reg.get::<BondStore>()?;
    let tag_idx = ThermalTagIndex::build(atoms);
    let local_dt = compute_min_stable_dt(atoms, &pd, &th, &bonds, table, cfg, domain, &tag_idx);
    let global_dt = if let Some(c) = comm {
        if c.0.size() > 1 {
            c.0.all_reduce_min_f64(local_dt)
        } else {
            local_dt
        }
    } else {
        local_dt
    };
    Some(global_dt)
}

/// Try to compute the exact minimum explicit forward-Euler stable timestep \[s\]
/// for a `peri_thermal` sub-App, accounting for `ThermalConfig::surface_correction`
/// (`bond_correction`) scaling and globally reduced across MPI ranks when a
/// multi-rank `soil_core::CommResource` is present.
///
/// Returns `None` if the sub-App does not carry the required `peri_thermal`
/// resources (`Atom`, `AtomDataRegistry`, `PeriMaterialTable`, `ThermalConfig`,
/// `Domain`, `PeriAtom`, `PeriThermalAtom`, `BondStore`). Returns
/// `Some(f64::INFINITY)` if there are no local points or no conducting bonds.
pub fn try_peri_thermal_stable_dt(peri: &App) -> Option<f64> {
    let atoms = peri.get_resource_ref::<Atom>()?;
    let reg = peri.get_resource_ref::<AtomDataRegistry>()?;
    let table = peri.get_resource_ref::<PeriMaterialTable>()?;
    let cfg = peri.get_resource_ref::<ThermalConfig>()?;
    let domain = peri.get_resource_ref::<Domain>()?;
    let comm = peri.get_resource_ref::<CommResource>();
    peri_thermal_stable_dt_from_resources(
        &atoms,
        &reg,
        &table,
        &cfg,
        &domain,
        comm.as_deref(),
    )
}

/// Try to compute [`peri_thermal_stable_dt`] for a named `grass_multi` sub-App
/// inside `parent` (e.g. `"peri"`).
pub fn try_subapp_peri_thermal_stable_dt(parent: &App, sub: &str) -> Option<f64> {
    let subs = parent.get_resource_ref::<grass_multi::SubApps>()?;
    let participant = subs.find(sub)?;
    let atoms_cell = participant.resource_cell(TypeId::of::<Atom>())?;
    let reg_cell = participant.resource_cell(TypeId::of::<AtomDataRegistry>())?;
    let table_cell = participant.resource_cell(TypeId::of::<PeriMaterialTable>())?;
    let cfg_cell = participant.resource_cell(TypeId::of::<ThermalConfig>())?;
    let domain_cell = participant.resource_cell(TypeId::of::<Domain>())?;
    let comm_cell = participant.resource_cell(TypeId::of::<CommResource>());

    let atoms_b = atoms_cell.borrow();
    let reg_b = reg_cell.borrow();
    let table_b = table_cell.borrow();
    let cfg_b = cfg_cell.borrow();
    let domain_b = domain_cell.borrow();
    let comm_b = comm_cell.as_ref().map(|c| c.borrow());

    let atoms = atoms_b.downcast_ref::<Atom>()?;
    let reg = reg_b.downcast_ref::<AtomDataRegistry>()?;
    let table = table_b.downcast_ref::<PeriMaterialTable>()?;
    let cfg = cfg_b.downcast_ref::<ThermalConfig>()?;
    let domain = domain_b.downcast_ref::<Domain>()?;
    let comm = comm_b
        .as_ref()
        .and_then(|b| b.downcast_ref::<CommResource>());

    peri_thermal_stable_dt_from_resources(atoms, reg, table, cfg, domain, comm)
}

/// Exact minimum explicit forward-Euler stable timestep \[s\] for a
/// `peri_thermal` sub-App.
///
/// Incorporates `ThermalConfig::surface_correction` (`bond_correction`) scaling
/// directly through `peri_thermal::compute_min_stable_dt` and globally reduces
/// the minimum across MPI ranks when a multi-rank `soil_core::CommResource` is
/// present.
///
/// # Panics
/// Panics if the required `peri_thermal` resources are not registered on `peri`.
pub fn peri_thermal_stable_dt(peri: &App) -> f64 {
    try_peri_thermal_stable_dt(peri).expect("peri_thermal_stable_dt requires peri_thermal sub-App resources")
}

/// Subcycle a `peri_thermal` sub-App over `dt_total` with interphase heat input
/// `heat_in`, subdividing into
/// `n_sub = ceil(dt_total / (0.35 * dt_stable)).max(1)` uniform substeps and
/// invoking `clamp_fn(ref_pos, temperatures)` after each substep.
///
/// Copies `heat_in` into `peri`'s [`InterphaseHeatTransfer`] resource once
/// before subcycling using reusable `Vec` storage (zero per-step heap
/// allocations after warm-up). Compatible with both explicit constant-source
/// stepping and [`SolidPointImplicitLtnePlugin`] (which removes the explicit
/// `dt * h_sf / (ρ_s c_s) < 1` stability limit).
///
/// Returns the number of substeps executed (`n_sub`).
#[allow(clippy::unnecessary_cast)]
pub fn step_peri_thermal_subcycled<F>(
    peri: &mut App,
    heat_in: &InterphaseHeatTransfer,
    dt_total: f64,
    dt_stable: f64,
    mut clamp_fn: F,
) -> usize
where
    F: FnMut(&[[f64; 3]], &mut [f64]),
{
    let n_sub = if dt_stable.is_finite() && dt_stable > 0.0 {
        (dt_total / (PERI_THERMAL_SUBCYCLE_CFL * dt_stable))
            .ceil()
            .max(1.0) as usize
    } else {
        1
    };
    let dt_sub = dt_total / n_sub as f64;
    {
        let cell = peri.get_mut_resource(TypeId::of::<Atom>()).unwrap();
        cell.borrow_mut().downcast_mut::<Atom>().unwrap().dt = dt_sub as Real;
    }
    {
        let cell = peri
            .get_mut_resource(TypeId::of::<ThermalConfig>())
            .unwrap();
        cell.borrow_mut()
            .downcast_mut::<ThermalConfig>()
            .unwrap()
            .dt = Some(dt_sub);
    }
    {
        let cell = peri
            .get_mut_resource(TypeId::of::<InterphaseHeatTransfer>())
            .unwrap();
        let mut guard = cell.borrow_mut();
        let dst = guard.downcast_mut::<InterphaseHeatTransfer>().unwrap();
        dst.copy_from(heat_in);
    }
    for _ in 0..n_sub {
        peri.run();
        {
            let atoms = peri.get_resource_ref::<Atom>().unwrap();
            let n = atoms.nlocal() as usize;
            let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
            let pd = reg.expect::<PeriAtom>("step_peri_thermal_subcycled");
            let mut th = reg.expect_mut::<PeriThermalAtom>("step_peri_thermal_subcycled");
            clamp_fn(&pd.ref_pos[..n], &mut th.temperature[..n]);
        }
    }
    n_sub
}

// ─── Coupled point-implicit solid-side LTNE update ───────────────────────────

/// Allocation-free SoA scratch buffers on `PeriNs` for the coupled
/// point-implicit solid-side LTNE update (no `f64` atomics).
///
/// Stores per-atom effective interphase heat-transfer coefficients
/// `h_eff[i] = φ_i · (h_sf · a_s)_i` [W/(m³_solid·K)] and interpolated gas
/// temperatures `t_gas[i]` \[K\] aligned with `0..atoms.nlocal()`.
#[derive(Clone, Debug, Default)]
pub struct SolidPointImplicitLtneSoa {
    /// Effective volumetric interphase coefficient `φ_i · (h_sf · a_s)_i` [W/(m³_solid·K)].
    pub h_eff: Vec<f64>,
    /// Interpolated intrinsic gas temperature `T_{g,i}` \[K\].
    pub t_gas: Vec<f64>,
    /// Whether `h_eff` and `t_gas` have been populated from the latest imported
    /// [`InterphaseHeatTransfer`] payload.
    pub synced: bool,
    /// Neumaier-compensated rank-local sum `Σ_i V_i · heat_source[i]` \[W\] of
    /// the effective point-implicit interphase heat rate absorbed on the most
    /// recent solid substep.
    pub last_local_q_watts: f64,
}

/// Pure allocation-free SoA kernel for the coupled point-implicit solid-side
/// LTNE temperature update (no `f64` atomics).
///
/// Rewrites `heat_sources[i]` (`0..nlocal`) so that the subsequent explicit
/// forward-Euler integration
/// `T_{s,i}^{n+1} = T_{s,i}^n + (dt / rc_i) · (q_cond,i + heat_source_i + q_flux,i)`
/// in `peri_thermal::thermal_integrate` is algebraically identical to the
/// unconditionally L-stable point-implicit solid-side LTNE update:
///
/// ```text
///   rc_i · (T_{s,i}^{n+1} - T_{s,i}^n) / dt
///       = q_cond,i + q_flux,i + h_eff,i · (T_{g,i} - T_{s,i}^{n+1})
/// ```
///
/// With dimensionless solid-side LTNE stiffness `α_i = dt · h_eff,i / rc_i >= 0`:
///
/// ```text
///   heat_sources[i] = [h_eff,i · (T_{g,i} - T_{s,i}^n) - α_i · (q_cond,i + q_flux,i)]
///                     / (1 + α_i)
///                   = h_eff,i · (T_{g,i} - T_{s,i}^{n+1})
/// ```
///
/// Key properties:
/// - **Unconditional L-stability:** removes the explicit
///   `dt · h_eff / (ρ_s c_s) < 1` stability limit for arbitrary `α_i >= 0`.
/// - **Exact steady-state fixed point:** `ΔT_s == 0 ⟺ q_cond + q_flux + h_eff (T_g - T_s) == 0`.
/// - **Exact uncoupled identity:** leaves `heat_sources[i]` untouched when `h_eff[i] <= 0.0`.
/// - **Zero heap allocations, zero `f64` atomics:** flat `0..nlocal` SoA pass.
///
/// Returns the Neumaier-compensated local sum `Σ_{i: h_eff > 0} V_i · heat_sources[i]` \[W\].
#[allow(clippy::too_many_arguments)]
pub fn apply_solid_point_implicit_ltne_soa(
    temperatures: &[f64],
    heat_rates: &[f64],
    heat_capacities: &[f64],
    volumes: &[f64],
    ref_pos: &[[f64; 3]],
    h_eff: &[f64],
    t_gas: &[f64],
    flux_layers: &[FluxLayer],
    dt: f64,
    nlocal: usize,
    heat_sources: &mut [f64],
) -> f64 {
    if dt <= 0.0 || !dt.is_finite() {
        return 0.0;
    }
    let n = nlocal
        .min(temperatures.len())
        .min(heat_rates.len())
        .min(heat_capacities.len())
        .min(volumes.len())
        .min(ref_pos.len())
        .min(h_eff.len())
        .min(t_gas.len())
        .min(heat_sources.len());

    let mut q_sum = 0.0f64;
    let mut q_comp = 0.0f64;
    for i in 0..n {
        let h = h_eff[i];
        if h <= 0.0 || !h.is_finite() {
            continue;
        }
        let rc = heat_capacities[i];
        if rc <= 0.0 || !rc.is_finite() {
            continue;
        }
        let mut q_flux = 0.0f64;
        for layer in flux_layers {
            if layer.contains(ref_pos[i]) {
                q_flux += layer.volumetric_source();
            }
        }
        let alpha = dt * h / rc;
        let q_exp = h * (t_gas[i] - temperatures[i]);
        let q_eff = (q_exp - alpha * (heat_rates[i] + q_flux)) / (1.0 + alpha);
        heat_sources[i] = q_eff;
        neumaier_add(&mut q_sum, &mut q_comp, q_eff * volumes[i]);
    }
    q_sum + q_comp
}

/// PD sub-App `PreInitialIntegration` system: scatter imported
/// [`InterphaseHeatTransfer::h_solid`] and [`InterphaseHeatTransfer::t_gas`]
/// into atom-aligned [`SolidPointImplicitLtneSoa`] columns (allocation-free
/// after warm-up) before [`apply_interphase_heat_source_system`] marks
/// `heat.applied = true`.
pub fn sync_solid_point_implicit_ltne_system(
    atoms: Res<Atom>,
    heat: Res<InterphaseHeatTransfer>,
    solid_frac: Option<Res<PeriSolidFraction>>,
    mut soa: ResMut<SolidPointImplicitLtneSoa>,
) {
    if heat.applied {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    soa.h_eff.resize(nlocal, 0.0);
    soa.h_eff.fill(0.0);
    soa.t_gas.resize(nlocal, 0.0);
    soa.t_gas.fill(0.0);

    let n_src = heat
        .point_indices
        .len()
        .min(heat.h_solid.len())
        .min(heat.t_gas.len());
    for k in 0..n_src {
        let idx = heat.point_indices[k];
        if idx < nlocal {
            let phi = solid_frac.as_ref().map_or(1.0, |sf| sf.for_point(idx));
            soa.h_eff[idx] = phi * heat.h_solid[k];
            soa.t_gas[idx] = heat.t_gas[k];
        }
    }
    soa.synced = true;
}

/// PD sub-App `PostForce` system: apply [`apply_solid_point_implicit_ltne_soa`]
/// after `peri_thermal::thermal_heat_rate` (`Force`) and before
/// `peri_thermal::thermal_integrate` (`FinalIntegration`), removing the
/// explicit `dt · h_sf / (ρ_s c_s) < 1` stability constraint in allocation-free
/// SoA layout with no `f64` atomics.
pub fn apply_solid_point_implicit_ltne_system(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    cfg: Res<ThermalConfig>,
    run_config: Res<RunConfig>,
    scheduler: Option<Res<SchedulerManager>>,
    step: Option<Res<StepTimestep>>,
    mut soa: ResMut<SolidPointImplicitLtneSoa>,
) {
    if !cfg.update_temperature || !soa.synced {
        return;
    }
    let stage = scheduler.map_or(0, |s| s.index);
    let dt = cfg.step_dt(step.as_deref(), &atoms, &run_config, stage);
    let nlocal = atoms.nlocal() as usize;
    let pd = reg.expect::<PeriAtom>("apply_solid_point_implicit_ltne_system");
    let mut th_guard = reg.expect_mut::<PeriThermalAtom>("apply_solid_point_implicit_ltne_system");
    let th = &mut *th_guard;
    let q_local = apply_solid_point_implicit_ltne_soa(
        &th.temperature,
        &th.heat_rate,
        &th.heat_capacity,
        &pd.volume,
        &pd.ref_pos,
        &soa.h_eff,
        &soa.t_gas,
        &cfg.flux_layers,
        dt,
        nlocal,
        &mut th.heat_source,
    );
    soa.last_local_q_watts = q_local;
}

/// Plugin registering the coupled point-implicit solid-side LTNE update on
/// `PeriNs`, removing the explicit `dt · h_sf / (ρ_s c_s) < 1` stability limit
/// in allocation-free SoA layout with no `f64` atomics.
///
/// Registers [`SolidPointImplicitLtneSoa`], schedules
/// [`sync_solid_point_implicit_ltne_system`] in
/// `ParticleSimScheduleSet::PreInitialIntegration` (strictly before
/// [`APPLY_INTERPHASE_HEAT_SOURCE_LABEL`]), and schedules
/// [`apply_solid_point_implicit_ltne_system`] in
/// `ParticleSimScheduleSet::PostForce` (strictly between
/// `peri_thermal::thermal_heat_rate` and `peri_thermal::thermal_integrate`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SolidPointImplicitLtnePlugin;

impl Plugin for SolidPointImplicitLtnePlugin {
    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<SolidPointImplicitLtneSoa>().is_none() {
            app.add_resource(SolidPointImplicitLtneSoa::default());
        }
        app.add_update_system(
            sync_solid_point_implicit_ltne_system.before(APPLY_INTERPHASE_HEAT_SOURCE_LABEL),
            ParticleSimScheduleSet::PreInitialIntegration,
        );
        app.add_update_system(
            apply_solid_point_implicit_ltne_system.label(SOLID_POINT_IMPLICIT_LTNE_LABEL),
            ParticleSimScheduleSet::PostForce,
        );
    }
}

/// PD sub-App `PreForce` / `PreInitialIntegration` system: write imported
/// interphase heat sources into `PeriThermalAtom.heat_source` (zeroing any
/// uncoupled / fictitious points).
///
/// Applies each imported payload once (before any `comm_exchange` or
/// `sort_atoms_by_bin` permutation on substep 1 of a multirate advance) so
/// subsequent solid substeps retain the atom-aligned `heat_source` column.
pub fn apply_interphase_heat_source_system(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    mut heat: ResMut<InterphaseHeatTransfer>,
    solid_frac: Option<Res<PeriSolidFraction>>,
) {
    if heat.applied {
        return;
    }
    let nlocal = atoms.nlocal() as usize;
    let mut th = reg.expect_mut::<PeriThermalAtom>("PeriThermalAtom not registered");
    for s in th.heat_source[..nlocal].iter_mut() {
        *s = 0.0;
    }
    for (&idx, &q_dot) in heat.point_indices.iter().zip(heat.q_dot_solid.iter()) {
        if idx < nlocal {
            let phi = solid_frac.as_ref().map_or(1.0, |sf| sf.for_point(idx));
            th.heat_source[idx] = phi * q_dot;
        }
    }
    heat.applied = true;
}

/// Assemble a `grass_multi` parent [`App`] for two-temperature (LTNE) coupled
/// PD ↔ CFD simulations with `peri_thermal` solid conduction.
///
/// Four-phase schedule per parent tick:
/// `Export -> TickCfd (cfd_ticks_per_step) -> Import -> TickPeri (peri_ticks_per_step)`.
///
/// Set `cfd_ticks_per_step = 1` when `cfd` uses `EulerIntegrator`, or `3` when
/// `cfd` uses `Rk3Integrator` (so one parent tick completes one full CFD step
/// and one PD thermal step of matching `dt`).
pub fn couple_peri_cfd_thermal(
    mut peri: App,
    mut cfd: App,
    cfg: PorosityConfig,
    correlation: HeatTransferCorrelation,
    cfd_ticks_per_step: usize,
    peri_ticks_per_step: usize,
) -> App {
    peri.add_resource(InterpolatedGasField::default());
    if peri.get_resource_ref::<PeriSolidFraction>().is_none() {
        peri.add_resource(PeriSolidFraction::default());
    }
    if peri.get_resource_ref::<InterphaseHeatTransfer>().is_none() {
        peri.add_resource(InterphaseHeatTransfer::default());
    }

    cfd.add_resource(cfg);
    cfd.add_resource(HeatExchangeConfig { correlation });
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(PeriPointThermal::default());
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(InterphaseHeatTransfer::default());
    cfd.add_resource(CfdEnergySourceField::default());
    cfd.add_resource(crate::deposit::DepositionStats::default());
    if cfd
        .get_resource_ref::<crate::seam::PorosityRateTracker>()
        .is_none()
    {
        cfd.add_resource(crate::seam::PorosityRateTracker::default());
    }
    #[cfg(feature = "mpi-routing")]
    if cfd
        .get_resource_ref::<crate::seam::MpiCouplingBuffers>()
        .is_none()
    {
        cfd.add_resource(crate::seam::MpiCouplingBuffers::default());
    }

    cfd.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    #[cfg(feature = "mpi-routing")]
    {
        cfd.add_update_system(
            crate::seam::sync_mpi_thermal_system.before("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
        cfd.add_update_system(
            crate::seam::compute_heat_exchange_mpi_system.label("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
    }
    #[cfg(not(feature = "mpi-routing"))]
    cfd.add_update_system(
        compute_heat_exchange_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    cfd.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    // Note: do not call `peri.prepare()` / `cfd.prepare()` before
    // `parent.add_subapp_typed` — `parent.prepare()` prepares each sub-App
    // once; preparing beforehand causes sub-App `Setup` systems (such as
    // `PeriLatticePlugin::peri_lattice_insert`) to execute twice.
    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points_thermal, CouplePhase::Export);
    parent.add_update_system(
        tick_n_times::<CfdNs>(cfd_ticks_per_step),
        CouplePhase::TickCfd,
    );
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_heat_exchange, CouplePhase::Import);
    parent.add_update_system(
        tick_n_times::<PeriNs>(peri_ticks_per_step),
        CouplePhase::TickPeri,
    );
    parent.prepare();
    // Prepare both sub-Apps through `SubApps::prepare` so their `Setup`
    // schedules (e.g. `PeriLatticePlugin`, `UniformMesh::decompose_mesh`) run
    // exactly once before the first `CouplePhase::Export`, and `tick_n_times`
    // sees `ParticipantState::Prepared` without re-running setup.
    if let Some(cell) = parent.resource_cell(TypeId::of::<grass_multi::SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<grass_multi::SubApps>() {
            subs.prepare("peri");
            subs.prepare("cfd");
        }
    }
    parent
}

/// Solve by bisection for the equivalent particle diameter `d_p` \[m\] such
/// that [`HeatTransferCorrelation::WakaoKaguei`] produces
/// `bulk_hv(rho_ref, u_ref, eps) == h_v_target`.
pub fn solve_wakao_dp_for_hv(
    h_v_target: f64,
    rho_ref: f64,
    u_ref: f64,
    eps: f64,
    mu_g: f64,
    k_g: f64,
    pr: f64,
) -> f64 {
    let mut lo = 1.0e-5_f64;
    let mut hi = 1.0e-1_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let c = HeatTransferCorrelation::WakaoKaguei {
            d_p: mid,
            mu_g,
            k_g,
            pr,
        };
        if c.bulk_hv(rho_ref, u_ref, eps) > h_v_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Replace the [`PeriSolidFraction`] resource on a `peri_thermal` sub-App.
pub fn set_peri_solid_fraction(peri: &mut App, frac: PeriSolidFraction) {
    let cell = peri
        .get_mut_resource(TypeId::of::<PeriSolidFraction>())
        .expect("PeriSolidFraction resource must be registered on peri sub-App");
    *cell
        .borrow_mut()
        .downcast_mut::<PeriSolidFraction>()
        .unwrap() = frac;
}

/// Copy `temps` into the first `temps.len()` entries of `PeriThermalAtom.temperature`.
pub fn set_peri_temperatures(peri: &mut App, temps: &[f64]) {
    let reg = peri
        .get_resource_ref::<AtomDataRegistry>()
        .expect("AtomDataRegistry must be registered on peri sub-App");
    let mut th = reg.expect_mut::<PeriThermalAtom>("set_peri_temperatures");
    for (dst, &src) in th.temperature.iter_mut().zip(temps.iter()) {
        *dst = src;
    }
}

/// Read the first `n_points` entries of `PeriThermalAtom.temperature`.
pub fn read_peri_temperatures(peri: &App, n_points: usize) -> Vec<f64> {
    let reg = peri
        .get_resource_ref::<AtomDataRegistry>()
        .expect("AtomDataRegistry must be registered on peri sub-App");
    let th = reg.expect::<PeriThermalAtom>("read_peri_temperatures");
    th.temperature[..n_points].to_vec()
}

/// Build and prepare a conjugate `peri_thermal` sub-App with
/// [`SolidPointImplicitLtnePlugin`] and uniform solid volume fraction
/// `phi_solid`, returning `(app, dt_pd_stable)`.
pub fn build_conjugate_thermal_subapp(
    points: &[PeriPoint],
    rho_s: f64,
    dt: f64,
    cfg: ThermalConfig,
    horizon: f64,
    domain: soil_core::Domain,
    phi_solid: f64,
) -> (App, f64) {
    let mut peri = build_peri_thermal_subapp(points, rho_s, dt, cfg, horizon, domain);
    peri.add_plugins(SolidPointImplicitLtnePlugin);
    set_peri_solid_fraction(&mut peri, PeriSolidFraction::uniform(phi_solid));
    peri.prepare();
    let dt_pd_stable = peri_thermal_stable_dt(&peri);
    (peri, dt_pd_stable)
}

/// Snapshot [`InterphaseHeatTransfer`] from `cfd`, advance `peri` via
/// [`step_peri_thermal_subcycled`] over `dt_acc`, and copy the first `n_phys`
/// solid temperatures back into `cfd`'s [`PeriPointThermal`] resource.
pub fn step_conjugate_thermal_and_sync(
    cfd: &mut App,
    peri: &mut App,
    heat_snap: &mut InterphaseHeatTransfer,
    dt_acc: f64,
    dt_pd_stable: f64,
    n_phys: usize,
) {
    {
        let h = cfd
            .get_resource_ref::<InterphaseHeatTransfer>()
            .expect("InterphaseHeatTransfer must be registered on cfd App");
        heat_snap.copy_from(&h);
    }
    step_peri_thermal_subcycled(peri, heat_snap, dt_acc, dt_pd_stable, |_, _| {});
    {
        let preg = peri
            .get_resource_ref::<AtomDataRegistry>()
            .expect("AtomDataRegistry must be registered on peri App");
        let th_p = preg.expect::<PeriThermalAtom>("step_conjugate_thermal_and_sync");
        let cell = cfd
            .get_mut_resource(TypeId::of::<PeriPointThermal>())
            .expect("PeriPointThermal must be registered on cfd App");
        let mut guard = cell.borrow_mut();
        let th_c = guard.downcast_mut::<PeriPointThermal>().unwrap();
        th_c.temps[..n_phys].copy_from_slice(&th_p.temperature[..n_phys]);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bessel_i_scaled_all, build_peri_thermal_plugin_subapp, schumann_analytic, BackPlaneFlux,
        InterphaseHeatTransfer,
    };
    use peri_atom::PeriAtom;
    use peri_thermal::{PeriThermalAtom, ThermalConfig};
    use soil_core::{Atom, AtomDataRegistry};

    /// Direct power-series reference for `exp(-w) * I_m(w)` at moderate `w`.
    fn bessel_i_scaled_series(w: f64, m: usize) -> f64 {
        let half = 0.5 * w;
        let mut term = half.powi(m as i32);
        for k in 1..=m {
            term /= k as f64;
        }
        let mut sum = term;
        let half_sq = half * half;
        for k in 1..200 {
            term *= half_sq / ((k as f64) * ((k + m) as f64));
            sum += term;
            if term <= 1e-17 * sum {
                break;
            }
        }
        (-w).exp() * sum
    }

    #[test]
    fn bessel_i_scaled_all_zero_normalization_and_recurrence() {
        let z0 = bessel_i_scaled_all(0.0, 6);
        assert_eq!(z0.len(), 7);
        assert_eq!(z0[0], 1.0);
        for &v in &z0[1..] {
            assert_eq!(v, 0.0);
        }

        // Includes large w (up to 500) to exercise Miller overflow rescaling.
        for &w in &[0.1_f64, 1.0, 5.0, 20.0, 100.0, 500.0] {
            let m_max = (w + 60.0 + 12.0 * w.sqrt()).ceil() as usize;
            let ive = bessel_i_scaled_all(w, m_max);
            assert_eq!(ive.len(), m_max + 1);

            // Normalization: e^{-w} (I_0 + 2 sum_{m>=1} I_m) == 1.
            let norm = ive[0] + 2.0 * ive[1..].iter().sum::<f64>();
            assert!(
                (norm - 1.0).abs() < 1e-13,
                "w={w}: normalization error = {:.3e}",
                (norm - 1.0).abs()
            );

            // Non-negativity and monotone decrease in order m.
            for m in 0..m_max {
                assert!(ive[m] >= 0.0, "w={w}, m={m}: negative value {}", ive[m]);
                assert!(
                    ive[m] >= ive[m + 1],
                    "w={w}, m={m}: non-monotone {} < {}",
                    ive[m],
                    ive[m + 1]
                );
            }

            // Three-term recurrence: I_{m-1} - I_{m+1} = (2m / w) I_m.
            for m in 1..m_max.min(40) {
                let lhs = ive[m - 1] - ive[m + 1];
                let rhs = (2.0 * m as f64 / w) * ive[m];
                let scale = ive[m - 1].max(1e-30);
                assert!(
                    (lhs - rhs).abs() / scale < 1e-13,
                    "w={w}, m={m}: recurrence err = {:.3e}",
                    (lhs - rhs).abs() / scale
                );
            }
        }
    }

    #[test]
    fn bessel_i_scaled_all_matches_power_series() {
        for &w in &[0.5, 1.0, 2.5, 5.0] {
            let ive = bessel_i_scaled_all(w, 8);
            for (m, &got) in ive.iter().enumerate() {
                let exact = bessel_i_scaled_series(w, m);
                assert!(
                    (got - exact).abs() < 1e-14,
                    "w={w}, m={m}: got={got:.16e}, exact={exact:.16e}"
                );
            }
        }
    }

    #[test]
    fn schumann_analytic_limits_duality_continuity_and_pde() {
        // Ahead of the advective front (z < 0).
        for &y in &[0.0, 0.5, 2.0, 10.0] {
            assert_eq!(schumann_analytic(y, -1e-6), (0.0, 0.0));
            assert_eq!(schumann_analytic(y, -3.5), (0.0, 0.0));
        }

        // Exact boundary limits at z = 0 and y = 0.
        for &y in &[0.0, 0.5, 1.0, 2.0, 4.0, 8.0] {
            let (tg0, ts0) = schumann_analytic(y, 0.0);
            assert!((tg0 - (-y).exp()).abs() < 1e-14);
            assert!(ts0.abs() < 1e-14);

            let (tg_in, ts_in) = schumann_analytic(0.0, y);
            assert!((tg_in - 1.0).abs() < 1e-14);
            assert!((ts_in - (1.0 - (-y).exp())).abs() < 1e-14);
        }

        // Diagonal identity and continuity across the z <= y / z > y branch switch.
        for &y in &[0.5, 2.0, 8.0, 25.0] {
            let (tg, ts) = schumann_analytic(y, y);
            let i0_scaled = bessel_i_scaled_all(2.0 * y, 0)[0];
            assert!(
                ((tg - ts) - i0_scaled).abs() < 1e-14,
                "diagonal gap at y={y}: {} vs {i0_scaled}",
                tg - ts
            );
            let eps = 1e-9;
            let (tg_lo, ts_lo) = schumann_analytic(y, y - eps);
            let (tg_hi, ts_hi) = schumann_analytic(y, y + eps);
            assert!((tg_hi - tg_lo).abs() < 1e-7);
            assert!((ts_hi - ts_lo).abs() < 1e-7);
        }

        // Exact Schumann duality Θ_s(y, z) + Θ_g(z, y) = 1 and PDE residuals.
        for &y in &[0.3, 1.0, 2.0, 4.0, 6.0, 20.0] {
            for &z in &[0.2, 1.0, 2.0, 3.5, 6.0, 25.0] {
                let (tg_yz, ts_yz) = schumann_analytic(y, z);
                assert!((0.0..=1.0).contains(&tg_yz));
                assert!((0.0..=1.0).contains(&ts_yz));
                assert!(tg_yz + 1e-15 >= ts_yz);

                let (tg_zy, _ts_zy) = schumann_analytic(z, y);
                assert!(
                    (ts_yz + tg_zy - 1.0).abs() < 1e-13,
                    "duality failed at ({y}, {z}): {} vs 1",
                    ts_yz + tg_zy
                );

                let h = 1.0e-5;
                let (tg_yp, _) = schumann_analytic(y + h, z);
                let (tg_ym, _) = schumann_analytic(y - h, z);
                let dtg_dy = (tg_yp - tg_ym) / (2.0 * h);
                assert!(
                    (dtg_dy + (tg_yz - ts_yz)).abs() < 1e-8,
                    "gas PDE residual at ({y}, {z})"
                );

                let (_, ts_zp) = schumann_analytic(y, z + h);
                let (_, ts_zm) = schumann_analytic(y, z - h);
                let dts_dz = (ts_zp - ts_zm) / (2.0 * h);
                assert!(
                    (dts_dz - (tg_yz - ts_yz)).abs() < 1e-8,
                    "solid PDE residual at ({y}, {z})"
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_test_thermal_toml(
        nx: usize,
        ny: usize,
        dx: f64,
        k_s: f64,
        rho_s_cs: f64,
        t_in: f64,
        t_hot: f64,
        dt: f64,
        with_mirror: bool,
    ) -> String {
        let length = nx as f64 * dx;
        let ly = ny as f64 * dx;
        let m_ratio = 3usize;
        let horizon = (m_ratio as f64 + 0.01) * dx;
        let bin_size = horizon * 1.15;
        let n_fict = if with_mirror { 2 * m_ratio } else { 0 };
        let x_lat_hi = length + n_fict as f64 * dx;
        let x_dom_hi = length + (n_fict as f64 + 1.0) * dx;
        let mirror_depth = 2.0 * horizon;
        let fixed_block = if with_mirror {
            format!(
                r#"
[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length:.16e}
depth = {mirror_depth:.16e}
value = {t_hot:.16e}
mode = "mirror"
"#
            )
        } else {
            String::new()
        };
        format!(
            r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = {x_dom_hi:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{x_lat_hi:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = {k_s:.16e}
heat_capacity = {rho_s_cs:.16e}
initial_temperature = {t_in:.16e}
surface_correction = true
dt = {dt:.16e}
{fixed_block}
[run]
steps = 100
dt = {dt:.16e}
thermo = 100
"#
        )
    }

    #[test]
    fn build_peri_thermal_plugin_subapp_scales_volume_applies_ramp_and_records_back_plane_flux() {
        // Builds SOIL sub-Apps with `CommunicationPlugin` (MPI init + collectives
        // under `mpi-routing`); serialise against other MPI-touching tests.
        let _mpi = crate::mpi_util::mpi_test_guard();
        let nx = 10usize;
        let ny = 8usize;
        let dx = 0.01;
        let length = nx as f64 * dx;
        let ly = ny as f64 * dx;
        let phi = 0.25;
        let k_eff = 20.0;
        let k_s = k_eff / phi;
        let t_in = 300.0;
        let t_hot = 400.0;
        let dt = 1.0e-5;
        let rho_s_cs = 1.0e6;

        let toml = make_test_thermal_toml(nx, ny, dx, k_s, rho_s_cs, t_in, t_hot, dt, true);

        // Reference sub-App with phi = 1.0 to verify exact volume scaling.
        let mut ref_app = build_peri_thermal_plugin_subapp(&toml, 1.0, None, None);
        ref_app.add_resource(InterphaseHeatTransfer::default());
        ref_app.prepare();
        let ref_vol = {
            let reg = ref_app.get_resource_ref::<AtomDataRegistry>().unwrap();
            let pd = reg.expect::<PeriAtom>("ref_vol");
            pd.volume[0]
        };

        let mut app = build_peri_thermal_plugin_subapp(
            &toml,
            phi,
            Some((length, t_in, t_hot)),
            Some(length),
        );
        app.add_resource(InterphaseHeatTransfer::default());
        app.prepare();

        // Check volume scaling and linear temperature ramp before first step.
        {
            let atoms = app.get_resource_ref::<Atom>().unwrap();
            let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
            let cfg = app.get_resource_ref::<ThermalConfig>().unwrap();
            let pd = reg.expect::<PeriAtom>("check_setup");
            let th = reg.expect::<PeriThermalAtom>("check_setup");
            let nlocal = atoms.nlocal() as usize;
            assert_eq!(nlocal, (nx + 6) * ny);
            for i in 0..nlocal {
                assert!(
                    (pd.volume[i] - phi * ref_vol).abs() < 1e-15 * ref_vol,
                    "point {i}: volume {} != phi * ref_vol {}",
                    pd.volume[i],
                    phi * ref_vol
                );
                let in_fixed = cfg.fixed_layers.iter().any(|l| l.contains(pd.ref_pos[i]));
                if !in_fixed {
                    let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
                    let expected_t = t_in + (t_hot - t_in) * frac;
                    assert!(
                        (th.temperature[i] - expected_t).abs() < 1e-12,
                        "point {i}: T={} != expected {}",
                        th.temperature[i],
                        expected_t
                    );
                }
            }
        }

        // Run one step so PostForce evaluates BackPlaneFlux with fresh mirror ghosts.
        app.run();
        let bf = app
            .get_resource_ref::<BackPlaneFlux>()
            .expect("BackPlaneFlux should be registered when back_flux_cut_x is Some");
        assert!((bf.cut_x - length).abs() < 1e-15);

        // Analytical Fourier inward conductive heat rate for a linear ramp
        // T(x) = t_in + (t_hot - t_in) * (x / L): Q_in = k_eff * (dT/dx) * A_y.
        // With dim = 2, PeriLatticePlugin volumes have thickness 1.0 per unit z
        // (matching `q_cond_in = local_inward_watts / ly`).
        let expected_flux = k_eff * (t_hot - t_in) / length;
        let measured_flux = bf.local_inward_watts / ly;
        assert!(
            measured_flux > 0.0,
            "expected positive inward back-plane heat flux, got {measured_flux}"
        );
        let rel_err = (measured_flux - expected_flux).abs() / expected_flux;
        assert!(
            rel_err < 0.05,
            "back-plane conductive flux {measured_flux:.3e} W/m^2 differs from Fourier {expected_flux:.3e} W/m^2 (rel_err={rel_err:.3e})"
        );
    }

    #[test]
    fn build_peri_thermal_plugin_subapp_without_optional_ramp_or_back_flux() {
        // Builds SOIL sub-Apps with `CommunicationPlugin` (MPI init + collectives
        // under `mpi-routing`); serialise against other MPI-touching tests.
        let _mpi = crate::mpi_util::mpi_test_guard();
        let nx = 6usize;
        let ny = 8usize;
        let dx = 0.01;
        let t_in = 320.0;
        let dt = 1.0e-4;
        let rho_s_cs = 1.0e5;

        let toml = make_test_thermal_toml(nx, ny, dx, 0.0, rho_s_cs, t_in, 400.0, dt, false);
        let mut app = build_peri_thermal_plugin_subapp(&toml, 1.0, None, None);
        assert!(
            app.get_resource_ref::<BackPlaneFlux>().is_none(),
            "BackPlaneFlux should not be registered when back_flux_cut_x is None"
        );

        let q_dot_solid = 2.0e6;
        let n_pts = nx * ny;
        app.add_resource(InterphaseHeatTransfer {
            point_indices: (0..n_pts).collect(),
            q_dot_solid: vec![q_dot_solid; n_pts],
            q_watts: vec![0.0; n_pts],
            h_solid: Vec::new(),
            t_gas: Vec::new(),
            total_q_watts: 0.0,
            applied: false,
        });
        app.prepare();

        {
            let atoms = app.get_resource_ref::<Atom>().unwrap();
            let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
            let th = reg.expect::<PeriThermalAtom>("check_uniform_init");
            assert_eq!(atoms.nlocal() as usize, n_pts);
            for &temp in th.temperature.iter().take(n_pts) {
                assert!((temp - t_in).abs() < 1e-12);
            }
        }

        // One step with k = 0 and constant q_dot_solid should raise T by q_dot_solid * dt / (rho_s * c_s).
        app.run();
        let expected_t = t_in + q_dot_solid * dt / rho_s_cs;
        let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let th = reg.expect::<PeriThermalAtom>("check_source_step");
        for (i, &temp) in th.temperature.iter().enumerate().take(n_pts) {
            assert!(
                (temp - expected_t).abs() < 1e-10,
                "point {i}: T={temp} != expected {expected_t}",
            );
        }
    }

    #[test]
    fn solid_point_implicit_ltne_uses_the_timestep_of_the_step() {
        use super::SolidPointImplicitLtnePlugin;
        use peri_atom::StepTimestep;

        let _mpi = crate::mpi_util::mpi_test_guard();
        let (nx, ny, dx) = (6usize, 8usize, 0.01);
        let (t_s, t_g, h, rho_s_cs) = (300.0, 500.0, 4.0e8, 1.0e5);
        let run_dt = 1.0e-4;
        let step_dt = 3.0 * run_dt;

        let toml = make_test_thermal_toml(nx, ny, dx, 0.0, rho_s_cs, t_s, 400.0, run_dt, false);
        let thermal_dt = format!("surface_correction = true\ndt = {run_dt:.16e}\n");
        assert!(toml.contains(&thermal_dt));
        let toml = toml.replace(&thermal_dt, "surface_correction = true\n");
        let mut app = build_peri_thermal_plugin_subapp(&toml, 1.0, None, None);
        app.add_plugins(SolidPointImplicitLtnePlugin);
        app.add_resource(StepTimestep(step_dt));
        let n_pts = nx * ny;
        app.add_resource(InterphaseHeatTransfer {
            point_indices: (0..n_pts).collect(),
            q_dot_solid: vec![h * (t_g - t_s); n_pts],
            q_watts: vec![0.0; n_pts],
            h_solid: vec![h; n_pts],
            t_gas: vec![t_g; n_pts],
            total_q_watts: 0.0,
            applied: false,
        });
        app.prepare();
        app.run();

        let alpha = step_dt * h / rho_s_cs;
        let expected = (t_s + alpha * t_g) / (1.0 + alpha);
        let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let th = reg.expect::<PeriThermalAtom>("step_timestep");
        for &temp in th.temperature.iter().take(n_pts) {
            assert!((temp - expected).abs() < 1e-9, "T = {temp}, expected {expected}");
        }
    }

    #[test]
    fn conjugate_impermeable_surface_only_zeroes_interior_and_conserves() {
        use super::{
            compute_interphase_heat_exchange_global_with_config, CfdEnergySourceField,
            HeatTransferCorrelation,
        };
        use crate::deposit::{
            BoundaryWrap, DepositionKernel, GlobalUniformGrid, PeriPoint, PorosityConfig,
            PorosityField,
        };
        use crate::viscous_porous::InterfaceSharpeningConfig;
        use cfd_eos::{Eos, IdealGas};
        use cfd_state::{CfdState, ConsVar, PrimVar};
        use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

        let gas = IdealGas::air();
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 6,
            ny: 3,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.06, 0.03, 0.01],
            ng: 1,
            ..Default::default()
        });
        let global = GlobalUniformGrid::from_serial_mesh(&mesh);
        let n_tot = mesh.n_cells_total();
        let ng = mesh.n_ghost();

        // Solid in i = 0, 1, 2 (so i = 2 is the interface solid layer; i = 0, 1
        // are deep interior solid cells); pure gas in i = 3, 4, 5.
        let mut por = PorosityField::default();
        por.reset_pure_gas(n_tot);
        let mut state = CfdState {
            u: vec![ConsVar::ZERO; n_tot],
            rhs: vec![ConsVar::ZERO; n_tot],
            u0: vec![ConsVar::ZERO; n_tot],
        };
        for j in 0..3 {
            for i in 0..6 {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                let eps = if i <= 2 { 0.005 } else { 1.0 };
                por.eps[c] = eps;
                por.phi[c] = 1.0 - eps;
                let t_g = 300.0 + 100.0 * i as f64;
                let rho = 1000.0 / (gas.r_gas * t_g);
                state.u[c] = gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, 1000.0, t_g)) * eps;
            }
        }

        // Three points: deep interior (i=0), second layer (i=1, whose B2/trilinear
        // tail overlaps i=2), and interface layer (i=2).
        let pts = vec![
            PeriPoint {
                id: 0,
                pos: [0.005, 0.015, 0.005],
                vel: [0.0; 3],
                volume: 0.995 * 1e-6,
            },
            PeriPoint {
                id: 1,
                pos: [0.018, 0.015, 0.005],
                vel: [0.0; 3],
                volume: 0.995 * 1e-6,
            },
            PeriPoint {
                id: 2,
                pos: [0.025, 0.015, 0.005],
                vel: [0.0; 3],
                volume: 0.995 * 1e-6,
            },
        ];
        let solid_temps = [300.0, 350.0, 400.0];
        let point_indices = [0usize, 1, 2];
        let corr = HeatTransferCorrelation::ConstantSurface {
            h_sf: 1.0e5,
            a_s: 1.0,
        };

        for kernel in [DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
            let cfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap {
                    periodic: [false, true, true],
                },
                eps_min: 0.005,
            };
            let mut out_heat = InterphaseHeatTransfer::default();
            let mut out_src = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_global_with_config(
                &mesh,
                &global,
                &state,
                &por,
                &gas,
                &pts,
                &solid_temps,
                &point_indices,
                cfg,
                &corr,
                InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE,
                &mut out_heat,
                &mut out_src,
            );
            assert_eq!(out_heat.q_watts[0], 0.0, "{kernel:?}: deep interior point must have zero Q_gs");
            assert_eq!(out_heat.q_watts[1], 0.0, "{kernel:?}: 2nd-layer point must have zero Q_gs");
            assert!(out_heat.q_watts[2] > 0.0, "{kernel:?}: interface point must receive positive Q_gs");
            let cons = (out_heat.total_q_watts + out_src.total_s_e_watts).abs()
                / out_heat.total_q_watts.abs();
            assert!(cons < 1e-14, "{kernel:?}: interphase conservation violated: {cons:.3e}");
        }
    }

    /// Regression for the F3 Schumann heat-pair failure introduced with the
    /// cell-local `(T_{g,c} - T_{s,p})` deposition: near thermal equilibrium
    /// (`|T_g - T_s| ~ 1e-10 K` on a `T ~ 300 K` background) the PD-side
    /// `Q̇_p` must be built from the same per-cell differences that are
    /// deposited, or the absolute `eps·T` rounding of the interpolated `T_g`
    /// dominates `Σ_p Q̇_p` and the round-off pair balance fails.
    #[test]
    fn cell_local_deposition_conserves_near_equilibrium() {
        use super::{
            compute_interphase_heat_exchange_global_with_config, CfdEnergySourceField,
            HeatTransferCorrelation,
        };
        use crate::deposit::{
            BoundaryWrap, DepositionKernel, GlobalUniformGrid, PeriPoint, PorosityConfig,
            PorosityField,
        };
        use crate::viscous_porous::InterfaceSharpeningConfig;
        use cfd_eos::{Eos, IdealGas};
        use cfd_state::{CfdState, ConsVar, PrimVar};
        use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};

        let gas = IdealGas::air();
        let (nx, ny) = (8usize, 4usize);
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx,
            ny,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.08, 0.04, 0.01],
            ng: 2,
            ..Default::default()
        });
        let global = GlobalUniformGrid::from_serial_mesh(&mesh);
        let n_tot = mesh.n_cells_total();
        let ng = mesh.n_ghost();
        let eps = 0.86;
        let t0 = 300.0;

        let mut por = PorosityField::default();
        por.reset_pure_gas(n_tot);
        let mut state = CfdState {
            u: vec![ConsVar::ZERO; n_tot],
            rhs: vec![ConsVar::ZERO; n_tot],
            u0: vec![ConsVar::ZERO; n_tot],
        };
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                por.eps[c] = eps;
                por.phi[c] = 1.0 - eps;
                let t_g = t0 + 1.0e-10 * (i as f64 + 0.37 * j as f64);
                let rho = 101_325.0 / (gas.r_gas * t_g);
                state.u[c] =
                    gas.prim_to_cons(&PrimVar::new(rho, 3.0, 0.0, 0.0, 101_325.0, t_g)) * eps;
            }
        }

        // Off-centre points so every stencil has non-trivial weights.
        let mut pts = Vec::new();
        let mut solid_temps = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [0.01 * (i as f64 + 0.31), 0.01 * (j as f64 + 0.73), 0.005],
                    vel: [0.0; 3],
                    volume: 0.14 * 1e-6,
                });
                solid_temps.push(t0 + 0.7e-10 * i as f64);
            }
        }
        let point_indices: Vec<usize> = (0..pts.len()).collect();
        let corr = HeatTransferCorrelation::ConstantSurface {
            h_sf: 1.0e3,
            a_s: 1.0e3,
        };

        for kernel in [DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
            let cfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap {
                    periodic: [false, true, true],
                },
                eps_min: 1e-6,
            };
            let mut out_heat = InterphaseHeatTransfer::default();
            let mut out_src = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_global_with_config(
                &mesh,
                &global,
                &state,
                &por,
                &gas,
                &pts,
                &solid_temps,
                &point_indices,
                cfg,
                &corr,
                InterfaceSharpeningConfig::default(),
                &mut out_heat,
                &mut out_src,
            );
            assert!(out_heat.total_q_watts.abs() > 0.0);
            let pair = (out_heat.total_q_watts + out_src.total_s_e_watts).abs()
                / out_heat.total_q_watts.abs();
            assert!(
                pair < 1e-13,
                "{kernel:?}: near-equilibrium heat-pair error {pair:.3e} >= 1e-13"
            );
        }
    }
}
