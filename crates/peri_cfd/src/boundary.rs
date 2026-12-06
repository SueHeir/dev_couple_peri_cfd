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
//! It also provides intrinsic [`SubsonicVelocityTempInflow`] and
//! [`BackPressureOutlet`] (with configurable gas constant `R`), together with
//! the convenience wrappers [`PorousSubsonicInflow`] and
//! [`PorousPressureOutlet`].

use std::marker::PhantomData;

use cfd_boundary::{periodic_wrap_system, BoundaryCondition, BoundaryRegistry};
use cfd_eos::{Eos, EosResource};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::Res;

use crate::deposit::PorosityField;

// ─── Generic volume-averaged BC wrapper ──────────────────────────────────────

/// Wraps any intrinsic [`BoundaryCondition`] `B` for a volume-averaged
/// `CfdState` (`U_ε = ε U_intr`) at a prescribed boundary void fraction `eps`.
///
/// On non-periodic faces, [`ghost`](BoundaryCondition::ghost) unscales the
/// interior state `U_intr = U_ε / eps`, delegates to `inner.ghost(&U_intr, ...)`,
/// and rescales the returned ghost state by `eps`.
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
        let u_intr = *interior * (1.0 / self.eps);
        self.inner.ghost(&u_intr, side, eos) * self.eps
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
        let p = eos.pressure(interior);
        let rho = p / (self.r_gas * self.temp);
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
        prim.t = self.p_out / (prim.rho * self.r_gas);
        eos.prim_to_cons(&prim)
    }

    fn name(&self) -> &'static str {
        "BackPressureOutlet"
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
pub fn volume_averaged_boundary_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    bcs: Res<BoundaryRegistry>,
    eos: Res<EosResource>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let eos: &dyn Eos = &*eos.0;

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
            let ghost_intr = bcs.get(side).ghost(&u_intr, side, eos);
            state.u[f.other] = ghost_intr * eps;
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
        app.add_update_system(periodic_wrap_system::<M>, MeshScheduleSet::Boundary);
        app.add_update_system(volume_averaged_boundary_system::<M>, MeshScheduleSet::Boundary);
    }

    fn provides(&self) -> Vec<&str> {
        vec!["boundary_conditions"]
    }

    fn requires(&self) -> Vec<&str> {
        vec!["cfd_state", "eos", "mesh"]
    }
}
