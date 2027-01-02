//! Reusable volume-averaged boundary conditions for porous compressible flow.
//!
//! In `peri_cfd`, `CfdState.u[c]` stores the volume-averaged conserved state
//! `U_ε = ε U_intr`, where `ε(x, t) = 1 - φ(x, t)` is the gas void fraction.
//! Intrinsic `cfd_boundary::BoundaryCondition` implementations expect intrinsic
//! conserved states `U_intr = (ρ, ρ u, ρ v, ρ w, ρ E)`.
//!
//! This module provides two composable ways to apply any intrinsic
//! [`BoundaryCondition`] to a volume-averaged flow solver:
//!
//! 1. **[`VolumeAveragedBc<B>`]** — wraps any intrinsic `B: BoundaryCondition`
//!    for a known constant boundary void fraction `ε` by unscaling
//!    `U_intr = U_ε / ε`, evaluating `B::ghost(&U_intr, side, eos)`, and
//!    rescaling by `ε`. Works directly with `cfd_boundary::BoundaryPlugin` and
//!    `cfd_boundary::StructuredBoundaryPlugin`.
//! 2. **[`VolumeAveragedBoundaryPlugin<M>`]** (backed by
//!    [`volume_averaged_boundary_system`]) — drop-in replacement for
//!    `cfd_boundary::StructuredBoundaryPlugin<M>` that reads the live
//!    [`PorosityField`] on every physical boundary face, enabling spatially or
//!    temporally varying boundary void fractions `ε(x, t)` (e.g. deforming
//!    porous solids, mass-source boundaries, or partially obstructed plugs)
//!    while using standard intrinsic BCs in [`BoundaryRegistry`].
//!
//! It also provides intrinsic [`SubsonicVelocityTempInflow`],
//! [`BackPressureOutlet`], [`CharacteristicSubsonicInflow`],
//! [`CharacteristicPressureOutlet`], and [`CharacteristicFarField`] (with
//! configurable gas constant `R`), together with the convenience wrappers
//! [`PorousSubsonicInflow`] and [`PorousPressureOutlet`].

use std::marker::PhantomData;

use cfd_boundary::{
    periodic_wrap_system, BoundaryCondition, BoundaryFaceContext, BoundaryRegistry,
};
use cfd_eos::{Eos, EosResource};
use cfd_state::{CfdState, ConsVar, PrimVar, WallFaceTemperatures};
use field_core::{
    BoundarySide, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

use crate::deposit::PorosityField;

/// Ghost and wall temperature of `bc` from the intrinsic state `interior`.
///
/// # Panics
///
/// If `bc` needs the conductivity and the distance of the wall, and neither `ctx` nor the wall
/// itself has them. The wall would be insulated.
fn ghost_and_wall_temperature_of<B: BoundaryCondition + ?Sized>(
    bc: &B,
    interior: &ConsVar,
    side: BoundarySide,
    eos: &dyn Eos,
    ctx: Option<&BoundaryFaceContext>,
) -> (ConsVar, Option<f64>) {
    let found = bc.ghost_and_wall_temperature(interior, side, eos, ctx);
    assert!(
        found.1.is_some() || !bc.needs_face_context(),
        "{} on side {side:?} needs the gas conductivity and the distance from the first cell \
         centre to the wall, which it does not get here. Without them it would be an insulated \
         wall. Give them with with_fallback_geometry(kappa, dn_wall)",
        bc.name()
    );
    found
}

// ─── Generic volume-averaged BC wrapper ──────────────────────────────────────

/// Wraps any intrinsic [`BoundaryCondition`] `B` for a volume-averaged
/// `CfdState` (`U_ε = ε U_intr`) at a prescribed boundary void fraction `eps`.
///
/// On non-periodic faces, [`ghost`](BoundaryCondition::ghost) unscales the
/// interior state `U_intr = U_ε / eps`, delegates to `inner.ghost(&U_intr, ...)`,
/// and rescales the returned ghost state by `eps`.
///
/// The boundary step of the flow solver gives each face its distance and the conductivity of an
/// ideal gas to `inner`, for example to a `RadiativeEquilibriumWall`. It takes the conductivity
/// at the temperature of `U_ε`, which a real gas does not have for `ε < 1`: such a wall then
/// needs its fallback conductivity, and without it the first boundary step panics.
#[derive(Clone, Copy, Debug)]
pub struct VolumeAveragedBc<B> {
    /// Void fraction `ε` (`0 < ε <= 1`) at the physical boundary face.
    pub eps: f64,
    /// Underlying intrinsic boundary condition.
    pub inner: B,
}

impl<B> VolumeAveragedBc<B> {
    /// Construct a volume-averaged wrapper around `inner` at void fraction `eps`.
    ///
    /// # Panics
    ///
    /// Panics if `eps` is not finite or not in `(0.0, 1.0]`.
    pub fn new(eps: f64, inner: B) -> Self {
        assert!(
            eps.is_finite() && eps > 0.0 && eps <= 1.0,
            "VolumeAveragedBc requires 0 < eps <= 1, got {eps}"
        );
        Self { eps, inner }
    }

    /// Borrow the wrapped intrinsic boundary condition.
    pub fn inner(&self) -> &B {
        &self.inner
    }
}

impl<B: BoundaryCondition> BoundaryCondition for VolumeAveragedBc<B> {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        if self.inner.is_periodic() {
            return *interior;
        }
        self.inner.ghost(&(*interior * (1.0 / self.eps)), side, eos) * self.eps
    }

    fn needs_face_context(&self) -> bool {
        self.inner.needs_face_context()
    }

    fn ghost_and_wall_temperature(
        &self,
        interior: &ConsVar,
        side: BoundarySide,
        eos: &dyn Eos,
        ctx: Option<&BoundaryFaceContext>,
    ) -> (ConsVar, Option<f64>) {
        if self.inner.is_periodic() {
            return (*interior, None);
        }
        let u_intr = *interior * (1.0 / self.eps);
        let ctx = ctx.map(|ctx| {
            let (t_scaled, t_gas) = (eos.cons_to_prim(interior).t, eos.cons_to_prim(&u_intr).t);
            let at_gas = (t_scaled - t_gas).abs() <= 1e-9 * t_gas;
            BoundaryFaceContext { kappa: ctx.kappa.filter(|_| at_gas), ..*ctx }
        });
        let (ghost, t_wall) =
            ghost_and_wall_temperature_of(&self.inner, &u_intr, side, eos, ctx.as_ref());
        (ghost * self.eps, t_wall)
    }

    fn is_periodic(&self) -> bool {
        self.inner.is_periodic()
    }

    fn name(&self) -> &'static str {
        self.inner.name()
    }
}

// ─── Intrinsic throughflow boundary conditions ───────────────────────────────

/// Intrinsic subsonic velocity + temperature inlet.
///
/// Extrapolates static pressure `p` from the adjacent interior cell, computes
/// `ρ = p / (r_gas * temp)` for exact ideal-gas consistency, and returns
/// `prim_to_cons(ρ, u, v, w, p, T)`.
#[derive(Clone, Copy, Debug)]
pub struct SubsonicVelocityTempInflow {
    /// Prescribed interstitial velocity `[u, v, w]` [m/s].
    pub vel: Vec3,
    /// Prescribed static gas temperature `T_in` \[K\].
    pub temp: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for SubsonicVelocityTempInflow {
    fn ghost(&self, interior: &ConsVar, _side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let prim_i = eos.cons_to_prim(interior);
        let p = prim_i.p;
        let rho = if (self.r_gas - eos.r_gas()).abs() <= 1e-9 * eos.r_gas().abs().max(1.0)
            && p > 0.0
            && prim_i.t > 0.0
        {
            eos.isothermal_wall_ghost_density(prim_i.rho, p, prim_i.t, self.temp)
        } else {
            p / (self.r_gas * self.temp)
        };
        eos.prim_to_cons(&PrimVar::new(
            rho,
            self.vel[0],
            self.vel[1],
            self.vel[2],
            p,
            self.temp,
        ))
    }

    fn name(&self) -> &'static str {
        "SubsonicVelocityTempInflow"
    }
}

/// Intrinsic subsonic back-pressure outlet with configurable gas constant `R`.
///
/// Extrapolates density and velocity from the adjacent interior cell, imposes
/// static pressure `p_out`, and recomputes `T = p_out / (ρ * r_gas)`.
#[derive(Clone, Copy, Debug)]
pub struct BackPressureOutlet {
    /// Prescribed static back pressure `p_out` \[Pa\].
    pub p_out: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for BackPressureOutlet {
    fn ghost(&self, interior: &ConsVar, _side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let mut prim = eos.cons_to_prim(interior);
        prim.p = self.p_out;
        prim.t = if (self.r_gas - eos.r_gas()).abs() <= 1e-9 * eos.r_gas().abs().max(1.0) {
            eos.temperature_from_p_rho(self.p_out, prim.rho)
        } else {
            self.p_out / (prim.rho * self.r_gas)
        };
        eos.prim_to_cons(&prim)
    }

    fn name(&self) -> &'static str {
        "BackPressureOutlet"
    }
}

// ─── Intrinsic 1-D characteristic BCs ─────────────────────────

/// Extract `(axis_index, outward_sign)` for a [`BoundarySide`].
///
/// The outward unit normal is `outward_sign * e_{axis_index}` and the inward
/// unit normal is `-outward_sign * e_{axis_index}`.
#[inline]
fn side_axis_and_outward_sign(side: BoundarySide) -> (usize, f64) {
    match side {
        BoundarySide::XLo => (0, -1.0),
        BoundarySide::XHi => (0, 1.0),
        BoundarySide::YLo => (1, -1.0),
        BoundarySide::YHi => (1, 1.0),
        BoundarySide::ZLo => (2, -1.0),
        BoundarySide::ZHi => (2, 1.0),
    }
}

/// Specification for [`CharacteristicSubsonicInflow`].
#[derive(Clone, Copy, Debug)]
pub enum CharacteristicInflowSpec {
    /// 1-D nonlinear Riemann invariant `R^- = u_n - 2 c / (γ - 1)` extrapolated
    /// from the interior combined with isentropic stagnation `(p0, T0)` and
    /// prescribed tangential velocity components.
    ///
    /// Preserves uniform subsonic flow and its total pressure `p0` to floating-point
    /// round-off. It reflects sound: a pulse that arrives at Mach number `M` through gas of
    /// the inflow's temperature comes back with `-(1 - M) / (1 + M)` of its pressure.
    ///
    /// Gas of another temperature inside meets the inflow in a contact: both have the same pressure and
    /// normal velocity there, and the gas inside keeps its entropy. So gas at rest at `p0` stays at rest,
    /// cold or hot. Behind a strong shock into the gas inside the speed is too low: with a tenth of `p0`
    /// inside by up to 4 % for gas at rest down to a quarter of `t0`, by 10 % for very cold gas, and by more
    /// against strong backflow.
    ///
    /// Gas at higher pressure than `p0` flows out backwards. If the gas inside asks for more than the speed
    /// of sound, the face has just that; if its pressure is far above `p0`, the face has gas at rest. There is
    /// no warning in either case.
    IsentropicStagnation {
        /// Total (stagnation) pressure `p_0` \[Pa\].
        p0: f64,
        /// Total (stagnation) temperature `T_0` \[K\].
        t0: f64,
        /// Ratio of specific heats `γ = c_p / c_v` (`γ > 1`).
        gamma: f64,
        /// Specific gas constant `R` [J/(kg·K)].
        r_gas: f64,
        /// Prescribed tangential velocity components `[v_t1, v_t2]` [m/s] along
        /// the two transverse axes in cyclic order (`(y, z)` for X faces,
        /// `(z, x)` for Y faces, `(x, y)` for Z faces).
        tangential_vel: [f64; 2],
    },
    /// 1-D linearized characteristic velocity-relaxation inflow
    /// (Rudy–Strikwerda / Poinsot–Lele LODI form).
    ///
    /// Relaxes the inward-normal velocity toward `vel` and adjusts static
    /// pressure along the outgoing acoustic characteristic with reflection
    /// coefficient `|R| = alpha ∈ [0, 1]`. Reduces to hard fixed-velocity inflow
    /// at steady state (`u_n = u_target`) or `alpha = 1`, while letting upstream
    /// static pressure float to match downstream flow resistance.
    VelocityRelaxed {
        /// Prescribed inlet density `ρ` [kg/m³].
        rho: f64,
        /// Prescribed target velocity `[u, v, w]` [m/s].
        vel: Vec3,
        /// Prescribed static temperature `T` \[K\].
        temp: f64,
        /// Characteristic relaxation parameter `α ∈ [0, 1]`.
        alpha: f64,
    },
}

/// Intrinsic 1-D characteristic subsonic inflow boundary condition.
///
/// Supports two formulations via [`CharacteristicInflowSpec`]:
///
/// - [`CharacteristicSubsonicInflow::isentropic`] — exact 1-D nonlinear
///   Riemann invariant `R^-` extrapolation coupled with isentropic stagnation
///   `(p_0, T_0)`.
/// - [`CharacteristicSubsonicInflow::velocity_relaxed`] — linearized
///   Rudy–Strikwerda / Poinsot–Lele characteristic relaxation toward a target
///   `(ρ, u, v, w, T)` state with reflection coefficient `|R| = α`.
///
/// Works on any [`BoundarySide`] and composes with [`VolumeAveragedBc`] and
/// [`VolumeAveragedBoundaryPlugin`] for porous boundaries.
#[derive(Clone, Copy, Debug)]
pub struct CharacteristicSubsonicInflow {
    /// Underlying characteristic inflow formulation.
    pub spec: CharacteristicInflowSpec,
}

impl CharacteristicSubsonicInflow {
    /// Construct a 1-D nonlinear Riemann `R^-` + isentropic `(p0, T0)` inflow
    /// with zero tangential velocity.
    ///
    /// # Panics
    ///
    /// Panics if `p0 <= 0`, `t0 <= 0`, `gamma <= 1`, `r_gas <= 0`, or any
    /// argument is non-finite.
    pub fn isentropic(p0: f64, t0: f64, gamma: f64, r_gas: f64) -> Self {
        assert!(
            p0.is_finite() && p0 > 0.0,
            "CharacteristicSubsonicInflow requires finite p0 > 0, got {p0}"
        );
        assert!(
            t0.is_finite() && t0 > 0.0,
            "CharacteristicSubsonicInflow requires finite t0 > 0, got {t0}"
        );
        assert!(
            gamma.is_finite() && gamma > 1.0,
            "CharacteristicSubsonicInflow requires finite gamma > 1, got {gamma}"
        );
        assert!(
            r_gas.is_finite() && r_gas > 0.0,
            "CharacteristicSubsonicInflow requires finite r_gas > 0, got {r_gas}"
        );
        Self {
            spec: CharacteristicInflowSpec::IsentropicStagnation {
                p0,
                t0,
                gamma,
                r_gas,
                tangential_vel: [0.0, 0.0],
            },
        }
    }

    /// Convenience constructor for [`Self::isentropic`] using standard dry-air
    /// ideal-gas constants (`γ = 1.4`, `R = 287.058 J/(kg·K)`).
    pub fn isentropic_air(p0: f64, t0: f64) -> Self {
        Self::isentropic(p0, t0, 1.4, crate::seam::R_GAS)
    }

    /// Set the prescribed tangential velocity components `[v_t1, v_t2]` [m/s]
    /// for an [`CharacteristicInflowSpec::IsentropicStagnation`] inflow.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not `IsentropicStagnation` or if any component is
    /// non-finite.
    pub fn with_tangential_vel(mut self, tangential_vel: [f64; 2]) -> Self {
        assert!(
            tangential_vel[0].is_finite() && tangential_vel[1].is_finite(),
            "CharacteristicSubsonicInflow requires finite tangential_vel, got {tangential_vel:?}"
        );
        match &mut self.spec {
            CharacteristicInflowSpec::IsentropicStagnation {
                tangential_vel: vt, ..
            } => {
                *vt = tangential_vel;
            }
            CharacteristicInflowSpec::VelocityRelaxed { .. } => {
                panic!("with_tangential_vel is only valid for IsentropicStagnation inflow");
            }
        }
        self
    }

    /// Construct a 1-D linearized characteristic velocity-relaxation inflow
    /// with reflection coefficient `|R| = alpha ∈ [0, 1]`.
    ///
    /// # Panics
    ///
    /// Panics if `rho <= 0`, `temp <= 0`, `alpha` is outside `[0, 1]`, or any
    /// argument is non-finite.
    pub fn velocity_relaxed(rho: f64, vel: Vec3, temp: f64, alpha: f64) -> Self {
        assert!(
            rho.is_finite() && rho > 0.0,
            "CharacteristicSubsonicInflow requires finite rho > 0, got {rho}"
        );
        assert!(
            vel.iter().all(|v| v.is_finite()),
            "CharacteristicSubsonicInflow requires finite vel, got {vel:?}"
        );
        assert!(
            temp.is_finite() && temp > 0.0,
            "CharacteristicSubsonicInflow requires finite temp > 0, got {temp}"
        );
        assert!(
            alpha.is_finite() && (0.0..=1.0).contains(&alpha),
            "CharacteristicSubsonicInflow requires 0 <= alpha <= 1, got {alpha}"
        );
        Self {
            spec: CharacteristicInflowSpec::VelocityRelaxed {
                rho,
                vel,
                temp,
                alpha,
            },
        }
    }
}

impl BoundaryCondition for CharacteristicSubsonicInflow {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let prim = eos.cons_to_prim(interior);
        let c_i = eos.sound_speed(interior);
        let (axis, out_sign) = side_axis_and_outward_sign(side);
        let in_sign = -out_sign;
        let vel_i = [prim.u, prim.v, prim.w];
        let u_n_i = in_sign * vel_i[axis];

        match self.spec {
            CharacteristicInflowSpec::IsentropicStagnation {
                p0,
                t0,
                gamma,
                r_gas,
                tangential_vel,
            } => {
                let gm1 = gamma - 1.0;
                let vt_sq =
                    tangential_vel[0] * tangential_vel[0] + tangential_vel[1] * tangential_vel[1];
                let h0 = (gamma * r_gas / gm1) * t0;
                let h0_eff = h0 - 0.5 * vt_sq;
                assert!(
                    h0_eff > 0.0,
                    "CharacteristicSubsonicInflow tangential kinetic energy exceeds total enthalpy"
                );

                // The gas inside sends out R^- = u_n - B with B = 2 c_i / (γ - 1). Brought to the pressure p of
                // the face without heat, it has the sound speed c_i (p / p_i)^((γ-1)/(2γ)), and p follows from the
                // total state: (p / p0)^((γ-1)/γ) = 1 - w with w = (u_n^2 + v_t^2) / (2 h0). So
                // u_n = R^- + A sqrt(1 - w) with A = B (p0 / p_i)^((γ-1)/(2γ)), which squared is
                // (1 + A^2 / (2 h0)) u_n^2 - 2 R^- u_n + D = 0 with D = (R^-)^2 - A^2 (1 - v_t^2 / (2 h0)).
                // At low speed the large terms of D cancel, so it is formed from the pressure difference.
                let b = 2.0 * c_i / gm1;
                let rise = (0.5 * gm1 / gamma * ((p0 - prim.p) / prim.p).ln_1p()).exp_m1();
                let a = b * (1.0 + rise);
                let r_minus = u_n_i - b;
                let d = a * a * vt_sq / (2.0 * h0) - (u_n_i + b * rise) * (b + a - u_n_i);
                let q = 1.0 + a * a / (2.0 * h0);
                let root = (r_minus * r_minus - q * d).max(0.0).sqrt();
                let mut u_n_b =
                    if r_minus < 0.0 { -d / (root - r_minus) } else { (r_minus + root) / q };
                let mut c_b = (gm1 * (h0_eff - 0.5 * u_n_b * u_n_b)).max(0.0).sqrt();

                // Clamp at the sonic limit if the interior state would choke the inlet.
                if u_n_b > c_b {
                    c_b = (2.0 * gm1 * h0_eff / (gamma + 1.0)).sqrt();
                    u_n_b = c_b;
                } else if u_n_b < 0.0 && c_b <= 0.0 {
                    // Gas inside far above the total pressure fits no state with (p0, T0): gas at rest.
                    // A speed that is not finite passes on, for the checks of the solver.
                    c_b = (gm1 * h0_eff).sqrt();
                    u_n_b = 0.0;
                }

                let t_b = (c_b * c_b) / (gamma * r_gas);
                let p_b = p0 * (t_b / t0).powf(gamma / gm1);
                let rho_b = p_b / (r_gas * t_b);

                let mut vel_b = [0.0; 3];
                vel_b[axis] = in_sign * u_n_b;
                vel_b[(axis + 1) % 3] = tangential_vel[0];
                vel_b[(axis + 2) % 3] = tangential_vel[1];

                eos.prim_to_cons(&PrimVar::new(
                    rho_b, vel_b[0], vel_b[1], vel_b[2], p_b, t_b,
                ))
            }
            CharacteristicInflowSpec::VelocityRelaxed {
                rho,
                vel,
                temp,
                alpha,
            } => {
                let a = alpha.clamp(0.0, 1.0);
                let u_n_target = in_sign * vel[axis];
                let du_n = u_n_target - u_n_i;
                let u_n_g = u_n_i + a * du_n;
                let p_g = (prim.p + a * prim.rho * c_i * du_n).max(1.0);

                let mut vel_g = vel;
                vel_g[axis] = in_sign * u_n_g;

                eos.prim_to_cons(&PrimVar::new(
                    rho, vel_g[0], vel_g[1], vel_g[2], p_g, temp,
                ))
            }
        }
    }

    fn name(&self) -> &'static str {
        "CharacteristicSubsonicInflow"
    }
}

/// Intrinsic 1-D characteristic non-reflecting pressure outlet boundary condition
/// (Rudy–Strikwerda / Poinsot–Lele LODI form).
///
/// Relaxes the static pressure toward `p_out` while adjusting the outward-normal
/// velocity along the outgoing acoustic characteristic so that outgoing acoustic
/// waves reflect with amplitude `|R| = alpha ∈ [0, 1]`:
///
/// - `alpha = 0`: purely non-reflecting acoustic outflow (`|R| = 0`).
/// - `0 < alpha < 1`: weakly reflecting pressure outlet (e.g. `alpha = 0.05`–`0.25`)
///   that absorbs outgoing acoustic waves while anchoring the mean outlet pressure
///   to `p_out`.
/// - `alpha = 1`: hard reflective pressure outlet (`|R| = 1`).
///
/// Reduces identically to [`BackPressureOutlet`] at steady state (`p_i = p_out`),
/// works on any [`BoundarySide`], and composes with [`VolumeAveragedBc`] and
/// [`VolumeAveragedBoundaryPlugin`].
#[derive(Clone, Copy, Debug)]
pub struct CharacteristicPressureOutlet {
    /// Prescribed target static back pressure `p_out` \[Pa\].
    pub p_out: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
    /// Characteristic relaxation parameter `α ∈ [0, 1]`.
    pub alpha: f64,
}

impl CharacteristicPressureOutlet {
    /// Construct a characteristic pressure outlet with target pressure `p_out`,
    /// gas constant `r_gas`, and relaxation parameter `alpha ∈ [0, 1]`.
    ///
    /// # Panics
    ///
    /// Panics if `p_out <= 0`, `r_gas <= 0`, `alpha` is outside `[0, 1]`, or
    /// any argument is non-finite.
    pub fn new(p_out: f64, r_gas: f64, alpha: f64) -> Self {
        assert!(
            p_out.is_finite() && p_out > 0.0,
            "CharacteristicPressureOutlet requires finite p_out > 0, got {p_out}"
        );
        assert!(
            r_gas.is_finite() && r_gas > 0.0,
            "CharacteristicPressureOutlet requires finite r_gas > 0, got {r_gas}"
        );
        assert!(
            alpha.is_finite() && (0.0..=1.0).contains(&alpha),
            "CharacteristicPressureOutlet requires 0 <= alpha <= 1, got {alpha}"
        );
        Self {
            p_out,
            r_gas,
            alpha,
        }
    }

    /// Convenience constructor using standard dry-air `R = 287.058 J/(kg·K)`.
    pub fn air(p_out: f64, alpha: f64) -> Self {
        Self::new(p_out, crate::seam::R_GAS, alpha)
    }
}

impl BoundaryCondition for CharacteristicPressureOutlet {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let mut prim = eos.cons_to_prim(interior);
        let c = eos.sound_speed(interior);
        let (axis, out_sign) = side_axis_and_outward_sign(side);
        let a = self.alpha.clamp(0.0, 1.0);
        let dp = prim.p - self.p_out;
        prim.p = (prim.p - a * dp).max(1.0);

        let mut vel = [prim.u, prim.v, prim.w];
        let u_out = out_sign * vel[axis];
        vel[axis] = out_sign * (u_out + a * dp / (prim.rho * c));
        prim.u = vel[0];
        prim.v = vel[1];
        prim.w = vel[2];

        prim.t = if (self.r_gas - eos.r_gas()).abs() <= 1e-9 * eos.r_gas().abs().max(1.0) {
            eos.temperature_from_p_rho(prim.p, prim.rho)
        } else {
            prim.p / (prim.rho * self.r_gas)
        };
        eos.prim_to_cons(&prim)
    }

    fn name(&self) -> &'static str {
        "CharacteristicPressureOutlet"
    }
}

/// Intrinsic 1-D normal-characteristic (Riemann-invariant) far-field boundary
/// condition.
///
/// Evaluates the 1-D Euler characteristic waves along the outward unit normal
/// of any [`BoundarySide`] against a prescribed far-field state
/// `(ρ_∞, u_∞, v_∞, w_∞, p_∞)`:
///
/// - **Supersonic outflow** (`u_{n,i} ≥ c_i`): all characteristics leave the
///   domain; the ghost state is extrapolated from the adjacent interior cell.
/// - **Supersonic inflow** (`u_{n,i} ≤ -c_i`): all characteristics enter from
///   the far-field; the ghost state is set to the far-field state.
/// - **Subsonic** (`|u_{n,i}| < c_i`): combines the outgoing interior Riemann
///   invariant `R^+ = u_{n,i} + 2 c_i / (γ - 1)` with the incoming far-field
///   Riemann invariant `R^- = u_{n,∞} - 2 c_∞ / (γ - 1)` to recover
///   `u_{n,b} = (R^+ + R^-) / 2` and `c_b = (γ - 1)(R^+ - R^-) / 4`. Entropy
///   and the two tangential velocity components are advected from the interior
///   on outflow (`u_{n,b} ≥ 0`) and from the far-field on inflow (`u_{n,b} < 0`).
///
/// Preserves uniform free-stream states (transverse, oblique, subsonic, or
/// supersonic) to floating-point round-off on every [`BoundarySide`], absorbs
/// outgoing acoustic waves on transverse far-field boundaries, and composes
/// with [`VolumeAveragedBc`] and [`VolumeAveragedBoundaryPlugin`] for porous
/// boundaries.
#[derive(Clone, Copy, Debug)]
pub struct CharacteristicFarField {
    /// Far-field static density `ρ_∞` [kg/m³].
    pub rho_inf: f64,
    /// Far-field velocity vector `[u_∞, v_∞, w_∞]` [m/s].
    pub vel_inf: Vec3,
    /// Far-field static pressure `p_∞` \[Pa\].
    pub p_inf: f64,
    /// Ratio of specific heats `γ = c_p / c_v` (`γ > 1`).
    pub gamma: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl CharacteristicFarField {
    /// Construct a 1-D normal-characteristic far-field BC from far-field
    /// density `rho_inf`, velocity `vel_inf`, static pressure `p_inf`, ratio
    /// of specific heats `gamma`, and gas constant `r_gas`.
    ///
    /// # Panics
    ///
    /// Panics if `rho_inf <= 0`, `p_inf <= 0`, `gamma <= 1`, `r_gas <= 0`, or
    /// any argument is non-finite.
    pub fn new(rho_inf: f64, vel_inf: Vec3, p_inf: f64, gamma: f64, r_gas: f64) -> Self {
        assert!(
            rho_inf.is_finite() && rho_inf > 0.0,
            "CharacteristicFarField requires finite rho_inf > 0, got {rho_inf}"
        );
        assert!(
            vel_inf.iter().all(|v| v.is_finite()),
            "CharacteristicFarField requires finite vel_inf, got {vel_inf:?}"
        );
        assert!(
            p_inf.is_finite() && p_inf > 0.0,
            "CharacteristicFarField requires finite p_inf > 0, got {p_inf}"
        );
        assert!(
            gamma.is_finite() && gamma > 1.0,
            "CharacteristicFarField requires finite gamma > 1, got {gamma}"
        );
        assert!(
            r_gas.is_finite() && r_gas > 0.0,
            "CharacteristicFarField requires finite r_gas > 0, got {r_gas}"
        );
        Self {
            rho_inf,
            vel_inf,
            p_inf,
            gamma,
            r_gas,
        }
    }

    /// Construct a 1-D normal-characteristic far-field BC from far-field
    /// static pressure `p_inf`, static temperature `t_inf`, velocity `vel_inf`,
    /// ratio of specific heats `gamma`, and gas constant `r_gas`.
    ///
    /// Computes `ρ_∞ = p_∞ / (R T_∞)` for exact ideal-gas consistency.
    ///
    /// # Panics
    ///
    /// Panics if `p_inf <= 0`, `t_inf <= 0`, `gamma <= 1`, `r_gas <= 0`, or
    /// any argument is non-finite.
    pub fn from_p_t(p_inf: f64, t_inf: f64, vel_inf: Vec3, gamma: f64, r_gas: f64) -> Self {
        assert!(
            p_inf.is_finite() && p_inf > 0.0,
            "CharacteristicFarField requires finite p_inf > 0, got {p_inf}"
        );
        assert!(
            t_inf.is_finite() && t_inf > 0.0,
            "CharacteristicFarField requires finite t_inf > 0, got {t_inf}"
        );
        assert!(
            r_gas.is_finite() && r_gas > 0.0,
            "CharacteristicFarField requires finite r_gas > 0, got {r_gas}"
        );
        let rho_inf = p_inf / (r_gas * t_inf);
        Self::new(rho_inf, vel_inf, p_inf, gamma, r_gas)
    }

    /// Convenience constructor for [`Self::from_p_t`] using standard dry-air
    /// ideal-gas constants (`γ = 1.4`, `R = 287.058 J/(kg·K)`).
    pub fn air(p_inf: f64, t_inf: f64, vel_inf: Vec3) -> Self {
        Self::from_p_t(p_inf, t_inf, vel_inf, 1.4, crate::seam::R_GAS)
    }

    /// Construct a 1-D normal-characteristic far-field BC from `(p_inf, t_inf, vel_inf)`
    /// using an arbitrary [`Eos`] (calorically perfect, thermally perfect, or
    /// equilibrium real gas) to determine the consistent far-field density
    /// `ρ_∞(p_∞, T_∞)` and local isentropic exponent `γ_s`.
    pub fn from_eos(p_inf: f64, t_inf: f64, vel_inf: Vec3, eos: &dyn Eos) -> Self {
        assert!(
            p_inf.is_finite() && p_inf > 0.0,
            "CharacteristicFarField requires finite p_inf > 0, got {p_inf}"
        );
        assert!(
            t_inf.is_finite() && t_inf > 0.0,
            "CharacteristicFarField requires finite t_inf > 0, got {t_inf}"
        );
        let r_gas = eos.r_gas();
        let rho_ideal = p_inf / (r_gas * t_inf);
        let rho_inf = eos.isothermal_wall_ghost_density(rho_ideal, p_inf, t_inf, t_inf);
        let u_inf = eos.prim_to_cons(&PrimVar::new(
            rho_inf, vel_inf[0], vel_inf[1], vel_inf[2], p_inf, t_inf,
        ));
        let gamma = eos.gamma_state(&u_inf).clamp(1.01, 3.0);
        Self::new(rho_inf, vel_inf, p_inf, gamma, r_gas)
    }

    /// Far-field static temperature `T_∞ = p_∞ / (ρ_∞ R)` \[K\].
    #[inline]
    pub fn t_inf(&self) -> f64 {
        self.p_inf / (self.rho_inf * self.r_gas)
    }

    /// Far-field speed of sound `c_∞ = sqrt(γ p_∞ / ρ_∞)` [m/s].
    #[inline]
    pub fn c_inf(&self) -> f64 {
        (self.gamma * self.p_inf / self.rho_inf).sqrt()
    }
}

impl BoundaryCondition for CharacteristicFarField {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let prim_i = eos.cons_to_prim(interior);
        let c_i = eos.sound_speed(interior);
        let t_inf = if (self.r_gas - eos.r_gas()).abs() <= 1e-9 * eos.r_gas().abs().max(1.0) {
            eos.temperature_from_p_rho(self.p_inf, self.rho_inf)
        } else {
            self.t_inf()
        };
        let u_inf = eos.prim_to_cons(&PrimVar::new(
            self.rho_inf,
            self.vel_inf[0],
            self.vel_inf[1],
            self.vel_inf[2],
            self.p_inf,
            t_inf,
        ));
        let c_inf = eos.sound_speed(&u_inf);
        let gamma_eff = eos.gamma_state(&u_inf).clamp(1.01, 3.0);
        let (axis, out_sign) = side_axis_and_outward_sign(side);
        let t1 = (axis + 1) % 3;
        let t2 = (axis + 2) % 3;

        let vel_i = [prim_i.u, prim_i.v, prim_i.w];
        let u_n_i = out_sign * vel_i[axis];
        let u_n_inf = out_sign * self.vel_inf[axis];

        // Supersonic outflow: all characteristics leave the domain.
        if u_n_i >= c_i {
            return *interior;
        }

        // Supersonic inflow: all characteristics enter from the far-field.
        if u_n_i <= -c_i {
            return u_inf;
        }

        // Subsonic branch: outgoing interior R+ and incoming far-field R-.
        let gm1 = gamma_eff - 1.0;
        let r_plus = u_n_i + 2.0 * c_i / gm1;
        let r_minus = u_n_inf - 2.0 * c_inf / gm1;

        let u_n_b = 0.5 * (r_plus + r_minus);
        let c_floor = (1e-6 * c_inf).max(1e-12);
        let c_b = (0.25 * gm1 * (r_plus - r_minus)).max(c_floor);

        // Entropy and tangential velocities advect from interior on outflow
        // (u_{n,b} >= 0) and from far-field on inflow (u_{n,b} < 0).
        let (rho_ref, c_ref, vt1, vt2) = if u_n_b >= 0.0 {
            (prim_i.rho, c_i, vel_i[t1], vel_i[t2])
        } else {
            (self.rho_inf, c_inf, self.vel_inf[t1], self.vel_inf[t2])
        };

        let rho_b = rho_ref * (c_b / c_ref).powf(2.0 / gm1);
        let p_b = rho_b * c_b * c_b / gamma_eff;
        let t_b = if (self.r_gas - eos.r_gas()).abs() <= 1e-9 * eos.r_gas().abs().max(1.0) {
            eos.temperature_from_p_rho(p_b, rho_b)
        } else {
            (c_b * c_b) / (gamma_eff * self.r_gas)
        };

        let mut vel_b = [0.0; 3];
        vel_b[axis] = out_sign * u_n_b;
        vel_b[t1] = vt1;
        vel_b[t2] = vt2;

        eos.prim_to_cons(&PrimVar::new(
            rho_b, vel_b[0], vel_b[1], vel_b[2], p_b, t_b,
        ))
    }

    fn name(&self) -> &'static str {
        "CharacteristicFarField"
    }
}

// ─── Convenience volume-averaged subsonic BCs ────────────────────────────────

/// Subsonic velocity + temperature inlet for volume-averaged `CfdState`
/// (`U_ε = ε U_intr`).
///
/// Equivalent to `VolumeAveragedBc::new(eps, SubsonicVelocityTempInflow { vel, temp, r_gas })`.
#[derive(Clone, Copy, Debug)]
pub struct PorousSubsonicInflow {
    /// Void fraction `ε` at the boundary face.
    pub eps: f64,
    /// Prescribed interstitial velocity `[u, v, w]` [m/s].
    pub vel: Vec3,
    /// Prescribed gas temperature `T_in` \[K\].
    pub temp: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for PorousSubsonicInflow {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        VolumeAveragedBc::new(
            self.eps,
            SubsonicVelocityTempInflow {
                vel: self.vel,
                temp: self.temp,
                r_gas: self.r_gas,
            },
        )
        .ghost(interior, side, eos)
    }

    fn name(&self) -> &'static str {
        "PorousSubsonicInflow"
    }
}

/// Subsonic back-pressure outlet for volume-averaged `CfdState` (`U_ε = ε U_intr`).
///
/// Equivalent to `VolumeAveragedBc::new(eps, BackPressureOutlet { p_out, r_gas })`.
#[derive(Clone, Copy, Debug)]
pub struct PorousPressureOutlet {
    /// Void fraction `ε` at the boundary face.
    pub eps: f64,
    /// Prescribed intrinsic back pressure `p_out` \[Pa\].
    pub p_out: f64,
    /// Specific gas constant `R` [J/(kg·K)].
    pub r_gas: f64,
}

impl BoundaryCondition for PorousPressureOutlet {
    fn ghost(&self, interior: &ConsVar, side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        VolumeAveragedBc::new(
            self.eps,
            BackPressureOutlet {
                p_out: self.p_out,
                r_gas: self.r_gas,
            },
        )
        .ghost(interior, side, eos)
    }

    fn name(&self) -> &'static str {
        "PorousPressureOutlet"
    }
}

// ─── Field-aware volume-averaged boundary system & plugin ────────────────────

/// `Boundary` system: fill every non-periodic physical boundary ghost cell by
/// unscaling `U_intr = U_ε / ε_owner` using the live [`PorosityField`],
/// evaluating the intrinsic BC from [`BoundaryRegistry`], and rescaling by
/// `ε_owner`.
///
/// Also enforces zero-gradient porosity (`ε_ghost = ε_owner`, `φ_ghost = φ_owner`)
/// on non-periodic boundary faces so the ghost void fraction and ghost gas
/// state are always consistent regardless of system ordering within
/// `MeshScheduleSet::Boundary`.
///
/// The temperature of every isothermal wall face goes into [`WallFaceTemperatures`] when that
/// resource is registered. The viscous operators take the heat flux from it, because the
/// ghost temperature is limited to stay positive.
///
/// # Panics
///
/// On every rank, if a side has a `RadiativeEquilibriumWall` without its fallback conductivity
/// and distance.
pub fn volume_averaged_boundary_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    bcs: Res<BoundaryRegistry>,
    eos: Res<EosResource>,
    mut walls: Option<ResMut<WallFaceTemperatures>>,
) {
    if let Some(walls) = walls.as_deref_mut() {
        walls.clear();
    }
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;

    // For every side, also those without a face on this rank, so that all ranks stop together.
    let probe = eos.prim_to_cons(&PrimVar::new(1.0, 0.0, 0.0, 0.0, 1.0e5, 300.0));
    for side in (0..6).filter_map(BoundarySide::from_index) {
        let bc = bcs.get(side);
        if bc.needs_face_context() {
            ghost_and_wall_temperature_of(bc, &probe, side, eos, None);
        }
    }

    mesh.for_each_face(&mut |f| {
        if let Some(p) = f.patch {
            let side = BoundarySide::from_index(p).expect("valid boundary side");
            if bcs.is_periodic(side) {
                return;
            }
            let eps = por.eps[f.owner];
            por.eps[f.other] = eps;
            por.phi[f.other] = por.phi[f.owner];

            let u_intr = state.u[f.owner] * (1.0 / eps);
            let (ghost_intr, t_wall) =
                bcs.get(side).ghost_and_wall_temperature(&u_intr, side, eos, None);
            let ghost = ghost_intr * eps;
            state.u[f.other] = ghost;
            if let (Some(walls), Some(t)) = (walls.as_deref_mut(), t_wall) {
                walls.insert(f.owner, f.other, ghost, t);
            }
        }
    });
}

/// Drop-in replacement for `cfd_boundary::StructuredBoundaryPlugin<M>` that
/// applies intrinsic [`BoundaryRegistry`] entries directly to volume-averaged
/// `CfdState` using the live [`PorosityField`].
///
/// Periodic axes are wrapped via `cfd_boundary::periodic_wrap_system::<M>`,
/// while all non-periodic physical boundaries are filled by
/// [`volume_averaged_boundary_system`].
pub struct VolumeAveragedBoundaryPlugin<M: StructuredMesh = UniformMesh> {
    registry: BoundaryRegistry,
    _marker: PhantomData<fn() -> M>,
}

impl<M: StructuredMesh> Default for VolumeAveragedBoundaryPlugin<M> {
    fn default() -> Self {
        Self {
            registry: BoundaryRegistry::default(),
            _marker: PhantomData,
        }
    }
}

impl<M: StructuredMesh> VolumeAveragedBoundaryPlugin<M> {
    /// Construct with a registry of **intrinsic** boundary conditions.
    pub fn new(registry: BoundaryRegistry) -> Self {
        Self {
            registry,
            _marker: PhantomData,
        }
    }
}

impl<M: StructuredMesh> Plugin for VolumeAveragedBoundaryPlugin<M> {
    fn build(&self, app: &mut App) {
        self.registry
            .validate_periodic_pairs()
            .unwrap_or_else(|message| {
                panic!("invalid periodic boundary configuration: {message}")
            });
        app.add_resource(self.registry.clone());
        app.add_resource(WallFaceTemperatures::default());
        app.add_update_system(periodic_wrap_system::<M>, MeshScheduleSet::Boundary);
        app.add_update_system(volume_averaged_boundary_system::<M>, MeshScheduleSet::Boundary);
    }

    fn provides(&self) -> Vec<&str> {
        vec!["boundary_conditions"]
    }

    fn requires(&self) -> Vec<&str> {
        vec!["field_efvm_state", "eos", "mesh"]
    }
}
