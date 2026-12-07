//! Volume-averaged compressible Navier–Stokes viscous stress and Fourier gas
//! heat conduction with conservative interface-aware diffusive closure.
//!
//! ## Governing equations
//!
//! Extending [`crate::euler_porous`] with intrinsic viscous stress `τ` and
//! Fourier gas heat conduction `q_g = -k_g ∇T_g`:
//!
//! ```text
//!   ∂(ε ρ)/∂t       + ∇·(ε ρ u)                               = 0
//!   ∂(ε ρ u)/∂t     + ∇·(ε ρ u ⊗ u + ε p I - χ τ)             = p ∇ε - f_d
//!   ∂(ε ρ E)/∂t     + ∇·(ε (ρ E + p) u - χ τ·u_f + χ q_g)     = -p ∂ε/∂t - f_d·u_s - q_gs
//! ```
//!
//! where `U_intr = U_ε / ε` gives the intrinsic velocity `u`, temperature `T_g`,
//! dynamic viscosity `μ(T_g)`, and gas thermal conductivity `k_g = c_p μ / Pr`.
//!
//! ## Conservation
//!
//! Every interior face flux `(τ_f, E_f)` is evaluated once from the canonical
//! `(lo, hi)` cell pair and added with opposite signs to the two adjacent cells,
//! so interior momentum and total energy fluxes telescope identically to
//! floating-point round-off regardless of the choice of [`InterfaceDiffusiveClosure`].
//!
//! ## Interface-aware closure for impermeable/dense fraction-defined bodies
//!
//! In a sharp impermeable limit (`φ_solid -> 1`, `ε_solid -> ε_min << 1`),
//! naive arithmetic face weighting `χ_f = 0.5 (ε_L + ε_R) ≈ 0.5` combined with
//! cell-center temperature/velocity pinning in the solid cell (`Δy` instead of
//! `0.5 Δy`) inflates the wall-face thermal and viscous resistance by `4×`
//! relative to a sharp wall. Diffuse deposition kernels (`Trilinear`,
//! `QuadraticBSpline`) additionally spill `φ > 0` tails into adjacent gas cells.
//!
//! [`InterfaceDiffusiveClosure::InterfaceAwareSubcell`] eliminates both biases
//! conservatively:
//!
//! - On faces straddling the `φ = φ_threshold` isosurface, the volume-conserving
//!   1-D subcell distance from the gas cell centroid to the reconstructed solid
//!   surface is `d_eff / h = (ε_L + ε_R - 0.5).clamp(min_subcell_frac, 1.5)`,
//!   giving `χ_f = h / d_eff` (`χ_f = 2.0` for any face-aligned sharp or
//!   symmetric-kernel wall, matching a sharp isothermal no-slip wall exactly),
//!   and the face velocity for shear work `τ·u_f` uses the solid-side velocity
//!   so a stationary solid absorbs zero spurious shear work.
//! - On gas-side faces adjacent to the solid isosurface (`max(φ_L, φ_R) < φ_threshold`
//!   with a solid-dominated neighbour), `χ_f = 1.0` prevents kernel tails from
//!   throttling gas conduction/viscosity outside the solid surface.
//! - In bulk porous media where `φ < φ_threshold` everywhere, it reduces
//!   identically to `χ_f = 0.5 (ε_L + ε_R)`.

use std::marker::PhantomData;

use cfd_eos::{thermal_conductivity_pr, Eos, IdealGas, Prandtl, Viscosity};
use cfd_solver::{
    axis_centre_coords, viscous_face_flux, RkStage, SolverConfig, SolverState, ViscousCellState,
    ViscousFaceFlux,
};
use cfd_state::{CfdState, ConsVar};
use field_core::{FieldRegistry, MeshScheduleSet, StructuredMesh};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};

use crate::deposit::PorosityField;
use crate::euler_porous::VolumeAveragedConfig;
use crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL;

/// Diffusive face-weighting closure `χ_f` for volume-averaged viscous stress
/// and Fourier heat conduction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum InterfaceDiffusiveClosure {
    /// Standard volume-averaged arithmetic face weighting `χ_f = 0.5 (ε_L + ε_R)`.
    /// Uncorrected baseline for diagnosing smeared-interface thermal resistance.
    #[default]
    Arithmetic,
    /// Harmonic face weighting `χ_f = 2 ε_L ε_R / (ε_L + ε_R)`.
    /// Diagnostic control demonstrating severe throttling as `ε_solid -> ε_min`.
    Harmonic,
    /// Conservative interface-aware subcell-distance closure for dense /
    /// impermeable fraction-defined interfaces (`φ >= phi_threshold`).
    InterfaceAwareSubcell {
        /// Solid-fraction isosurface threshold (typically `0.5`).
        phi_threshold: f64,
        /// Lower clamp on subcell wall distance `d_eff / h` (typically `0.25`,
        /// bounding `χ_f <= 4.0`).
        min_subcell_frac: f64,
    },
}

impl InterfaceDiffusiveClosure {
    /// Recommended interface-aware subcell closure (`phi_threshold = 0.5`,
    /// `min_subcell_frac = 0.25`).
    pub const SUBCELL_DEFAULT: Self = Self::InterfaceAwareSubcell {
        phi_threshold: 0.5,
        min_subcell_frac: 0.25,
    };

    /// Solid-fraction threshold when subcell interface handling is active.
    #[inline]
    pub fn phi_threshold(self) -> Option<f64> {
        match self {
            Self::InterfaceAwareSubcell { phi_threshold, .. } => Some(phi_threshold),
            Self::Arithmetic | Self::Harmonic => None,
        }
    }
}

/// Optional conservative stencil sharpening for impermeable-limit interphase
/// momentum and heat exchange (`φ -> 1`).
///
/// When registered with `phi_threshold > 0.0`, any PD point whose deposition
/// stencil touches at least one solid-dominated cell (`φ_c >= phi_threshold`)
/// restricts its momentum and heat-exchange weights to those solid-dominated
/// cells and renormalizes them so `Σ_c w̃_{p,c} = 1` identically. Points in
/// porous media (`φ_c < phi_threshold` across their entire stencil) fall back
/// to the unmodified adjoint weights `w_{p,c}`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InterfaceSharpeningConfig {
    /// Solid-fraction threshold (`0.0` disables sharpening; `0.5` is standard
    /// for impermeable-limit fraction-defined bodies).
    pub phi_threshold: f64,
}

impl InterfaceSharpeningConfig {
    /// Disabled sharpening (bit-identical to unmodified adjoint weights).
    pub const DISABLED: Self = Self { phi_threshold: 0.0 };

    /// Standard impermeable-interface sharpening at `φ = 0.5`.
    pub const IMPERMEABLE_DEFAULT: Self = Self { phi_threshold: 0.5 };

    /// Whether sharpening is active.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.phi_threshold > 0.0
    }
}

/// Configuration resource for [`VolumeAveragedViscousPlugin`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VolumeAveragedViscousConfig {
    /// Diffusive face-weighting closure `χ_f`.
    pub closure: InterfaceDiffusiveClosure,
    /// Enable diagonal point-implicit viscous/conductive preconditioning inside
    /// solid-dominated cells (`φ >= phi_threshold`, or `ε < 0.5`) so steady-state
    /// runs march at the pure-gas CFL even when `ε_min << 1`. Leave `false` for
    /// time-accurate transient conservation tests.
    pub enable_solid_cell_precond: bool,
}

/// Label for [`solid_cell_diffusive_precond_system`].
pub const SOLID_CELL_DIFFUSIVE_PRECOND_LABEL: &str = "peri_cfd::solid_cell_diffusive_precond";

/// Compute the diffusive face factor `χ_f` and whether this face straddles a
/// solid isosurface (returning `Some(solid_is_lo)` when straddling).
///
/// `normal_proj` is the geometric staircase-projection factor
/// `|n_axis| / (|n_x| + |n_y| + |n_z|) ∈ (0, 1]` derived from the local
/// volume-fraction gradient normal `n̂ = ∇ε / |∇ε|`. It equals `1.0` for any
/// axis-aligned wall and removes the `O(√2)`–`2×` staircase over-conduction
/// bias on curved 2-D/3-D bodies (`Σ_axis n_axis² = 1`).
#[inline]
pub fn face_diffusive_weight_projected(
    eps_lo: f64,
    eps_hi: f64,
    lo_adj_solid: bool,
    hi_adj_solid: bool,
    normal_proj: f64,
    closure: InterfaceDiffusiveClosure,
) -> (f64, Option<bool>) {
    let eps_arith = 0.5 * (eps_lo + eps_hi);
    match closure {
        InterfaceDiffusiveClosure::Arithmetic => (eps_arith, None),
        InterfaceDiffusiveClosure::Harmonic => {
            let denom = eps_lo + eps_hi;
            let h = if denom > 1e-30 {
                2.0 * eps_lo * eps_hi / denom
            } else {
                0.0
            };
            (h, None)
        }
        InterfaceDiffusiveClosure::InterfaceAwareSubcell {
            phi_threshold,
            min_subcell_frac,
        } => {
            let phi_lo = 1.0 - eps_lo;
            let phi_hi = 1.0 - eps_hi;
            let lo_solid = phi_lo >= phi_threshold;
            let hi_solid = phi_hi >= phi_threshold;
            match (lo_solid, hi_solid) {
                (true, false) => {
                    let d_frac = (eps_lo + eps_hi - 0.5).clamp(min_subcell_frac, 1.5);
                    (normal_proj / d_frac, Some(true))
                }
                (false, true) => {
                    let d_frac = (eps_lo + eps_hi - 0.5).clamp(min_subcell_frac, 1.5);
                    (normal_proj / d_frac, Some(false))
                }
                (true, true) => (eps_arith, None),
                (false, false) => {
                    if lo_adj_solid || hi_adj_solid {
                        (1.0, None)
                    } else {
                        (eps_arith, None)
                    }
                }
            }
        }
    }
}

/// Compute the 1-D (axis-aligned, `normal_proj = 1.0`) diffusive face factor
/// `χ_f` and whether this face straddles a solid isosurface.
#[inline]
pub fn face_diffusive_weight(
    eps_lo: f64,
    eps_hi: f64,
    lo_adj_solid: bool,
    hi_adj_solid: bool,
    closure: InterfaceDiffusiveClosure,
) -> (f64, Option<bool>) {
    face_diffusive_weight_projected(eps_lo, eps_hi, lo_adj_solid, hi_adj_solid, 1.0, closure)
}

/// Evaluate the volume-averaged viscous stress, Fourier heat flux, and total
/// viscous energy flux on a single face along `axis` with centre-to-centre
/// spacing `h`.
#[inline]
pub fn volume_averaged_viscous_face_flux(
    axis: usize,
    lo: &ViscousCellState,
    hi: &ViscousCellState,
    h: f64,
    chi_f: f64,
    solid_side: Option<bool>,
) -> ViscousFaceFlux {
    let raw = viscous_face_flux(axis, lo, hi, h);
    let stress = [
        chi_f * raw.stress[0],
        chi_f * raw.stress[1],
        chi_f * raw.stress[2],
    ];
    let heat = chi_f * raw.heat;
    // On a face straddling an impermeable solid isosurface, the no-slip face
    // velocity is the solid-side velocity rather than the midpoint 0.5*(u_lo+u_hi),
    // preventing spurious shear work from leaking into a stationary solid.
    let u_face = match solid_side {
        Some(true) => lo.vel,
        Some(false) => hi.vel,
        None => [
            0.5 * (lo.vel[0] + hi.vel[0]),
            0.5 * (lo.vel[1] + hi.vel[1]),
            0.5 * (lo.vel[2] + hi.vel[2]),
        ],
    };
    let energy = stress[0] * u_face[0] + stress[1] * u_face[1] + stress[2] * u_face[2] - heat;
    ViscousFaceFlux {
        stress,
        heat,
        energy,
    }
}

/// Build intrinsic [`ViscousCellState`] entries for every cell on a structured
/// mesh from volume-averaged conserved state `U_ε = ε U_intr`.
pub fn volume_averaged_viscous_cell_states_pr<M: StructuredMesh>(
    mesh: &M,
    u: &[ConsVar],
    por: &PorosityField,
    gas: &IdealGas,
    visc: &Viscosity,
    pr: Prandtl,
    closure: InterfaceDiffusiveClosure,
) -> Vec<ViscousCellState> {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let coord = axis_centre_coords(mesh);
    let solid_thresh = closure.phi_threshold();

    let mut cells: Vec<ViscousCellState> = u
        .iter()
        .enumerate()
        .map(|(c, uc)| {
            let eps = por.eps[c].max(1e-12);
            let u_intr = *uc * (1.0 / eps);
            let p = gas.cons_to_prim(&u_intr);
            let t = p.t.max(1e-6);
            let mu = visc.mu(t);
            ViscousCellState {
                vel: [p.u, p.v, p.w],
                t,
                mu,
                kappa: thermal_conductivity_pr(mu, gas.gamma, gas.r_gas, pr),
                grad: [[0.0; 3]; 3],
                has_grad: false,
            }
        })
        .collect();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                if let Some(th) = solid_thresh {
                    if 1.0 - por.eps[c] >= th {
                        continue;
                    }
                }
                let mut grad = [[0.0f64; 3]; 3];
                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);
                    let span = coord[axis][raw[axis] + 1] - coord[axis][raw[axis] - 1];
                    for (m, grad_m) in grad.iter_mut().enumerate() {
                        grad_m[axis] = (cells[c_hi].vel[m] - cells[c_lo].vel[m]) / span;
                    }
                }
                cells[c].grad = grad;
                cells[c].has_grad = true;
            }
        }
    }
    cells
}

/// Mark every cell that has `phi < phi_threshold` and at least one axis-adjacent
/// neighbour with `phi >= phi_threshold`.
fn build_solid_adjacent_flags<M: StructuredMesh>(
    mesh: &M,
    por: &PorosityField,
    closure: InterfaceDiffusiveClosure,
) -> Vec<bool> {
    let n_total = mesh.n_cells_total();
    let mut adj = vec![false; n_total];
    let Some(th) = closure.phi_threshold() else {
        return adj;
    };
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                if 1.0 - por.eps[c] >= th {
                    continue;
                }
                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);
                    if 1.0 - por.eps[c_lo] >= th || 1.0 - por.eps[c_hi] >= th {
                        adj[c] = true;
                        break;
                    }
                }
            }
        }
    }
    adj
}

/// Compute central cell-centered `∇ε` for every interior cell so straddling
/// faces can evaluate the geometric normal-projection factor
/// `|n_axis| / (|n_x| + |n_y| + |n_z|)`.
fn build_eps_gradients<M: StructuredMesh>(
    mesh: &M,
    por: &PorosityField,
    coord: &[Vec<f64>],
    closure: InterfaceDiffusiveClosure,
) -> Vec<[f64; 3]> {
    let n_total = mesh.n_cells_total();
    let mut grad = vec![[0.0f64; 3]; n_total];
    if closure.phi_threshold().is_none() {
        return grad;
    }
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let mut g = [0.0f64; 3];
                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);
                    let span = coord[axis][raw[axis] + 1] - coord[axis][raw[axis] - 1];
                    g[axis] = (por.eps[c_hi] - por.eps[c_lo]) / span;
                }
                grad[c] = g;
            }
        }
    }
    grad
}

/// Evaluate `|n_axis| / (|n_x| + |n_y| + |n_z|)` on the canonical face `(c_lo, c_hi)`
/// from the averaged cell gradients `0.5 * (grad[c_lo] + grad[c_hi])`.
#[inline]
fn face_normal_proj(grad_eps: &[[f64; 3]], c_lo: usize, c_hi: usize, axis: usize) -> f64 {
    let gx = (0.5 * (grad_eps[c_lo][0] + grad_eps[c_hi][0])).abs();
    let gy = (0.5 * (grad_eps[c_lo][1] + grad_eps[c_hi][1])).abs();
    let gz = (0.5 * (grad_eps[c_lo][2] + grad_eps[c_hi][2])).abs();
    let l1 = gx + gy + gz;
    if l1 <= 1e-14 {
        return 1.0;
    }
    let ga = match axis {
        0 => gx,
        1 => gy,
        _ => gz,
    };
    (ga / l1).clamp(0.1, 1.0)
}

/// Accumulate conservative volume-averaged viscous stress, shear work, and
/// Fourier heat conduction fluxes into `state.rhs`.
pub fn assemble_volume_averaged_viscous_pr<M: StructuredMesh>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    gas: &IdealGas,
    visc: &Viscosity,
    pr: Prandtl,
    closure: InterfaceDiffusiveClosure,
) {
    let cells = volume_averaged_viscous_cell_states_pr(mesh, &state.u, por, gas, visc, pr, closure);
    let adj_solid = build_solid_adjacent_flags(mesh, por, closure);
    let coord = axis_centre_coords(mesh);
    let grad_eps = build_eps_gradients(mesh, por, &coord, closure);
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
                let adj_c = adj_solid[c];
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

                    let np_lo = face_normal_proj(&grad_eps, c_lo, c, axis);
                    let np_hi = face_normal_proj(&grad_eps, c, c_hi, axis);

                    let (chi_lo, solid_lo) = face_diffusive_weight_projected(
                        por.eps[c_lo],
                        eps_c,
                        adj_solid[c_lo],
                        adj_c,
                        np_lo,
                        closure,
                    );
                    let (chi_hi, solid_hi) = face_diffusive_weight_projected(
                        eps_c,
                        por.eps[c_hi],
                        adj_c,
                        adj_solid[c_hi],
                        np_hi,
                        closure,
                    );

                    let f_lo = volume_averaged_viscous_face_flux(
                        axis,
                        &cells[c_lo],
                        &sc,
                        h_lo,
                        chi_lo,
                        solid_lo,
                    );
                    let f_hi = volume_averaged_viscous_face_flux(
                        axis,
                        &sc,
                        &cells[c_hi],
                        h_hi,
                        chi_hi,
                        solid_hi,
                    );

                    let inv_w = 1.0 / mesh.spacing(axis, interior[axis]);
                    d.rho_u += (f_hi.stress[0] - f_lo.stress[0]) * inv_w;
                    d.rho_v += (f_hi.stress[1] - f_lo.stress[1]) * inv_w;
                    d.rho_w += (f_hi.stress[2] - f_lo.stress[2]) * inv_w;
                    d.rho_e += (f_hi.energy - f_lo.energy) * inv_w;
                }

                state.rhs[c] += d;
            }
        }
    }
}

/// `MeshScheduleSet::Flux` system: add volume-averaged Navier–Stokes viscous
/// and Fourier heat-conduction fluxes to `CfdState.rhs`.
pub fn volume_averaged_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    cfg: Res<VolumeAveragedViscousConfig>,
) {
    let gas = *gas;
    let visc = *visc;
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    assemble_volume_averaged_viscous_pr(&*mesh, &mut state, &por, &gas, &visc, pr, cfg.closure);
}

/// `MeshScheduleSet::Cfl` system for volume-averaged Navier–Stokes: computes
/// `dt = cfl / max_c (λ_inv + λ_diff)` using intrinsic gas states.
///
/// When `cfg.enable_solid_cell_precond` is `true`, solid-dominated cells
/// (`φ >= 0.5`) are stabilized by [`solid_cell_diffusive_precond_system`] and
/// do not restrict the global diffusive CFL via `1 / ε_min`. When `false`
/// (time-accurate explicit integration), every cell's true `1 / ε_c` diffusive
/// rate is included in the CFL bound.
pub fn volume_averaged_viscous_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Res<SolverConfig>,
    visc_cfg: Res<VolumeAveragedViscousConfig>,
    mut solver: ResMut<SolverState>,
) {
    if solver.rk_stage != RkStage::First || solver_cfg.fixed_dt.is_some() {
        return;
    }
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let adj_solid = build_solid_adjacent_flags(&*mesh, &por, visc_cfg.closure);
    let coord = axis_centre_coords(&*mesh);
    let grad_eps = build_eps_gradients(&*mesh, &por, &coord, visc_cfg.closure);
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let cp = gas.gamma * gas.r_gas / (gas.gamma - 1.0);
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    let mut max_rate = 0.0f64;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let eps = por.eps[c].max(1e-12);
                let u_intr = state.u[c] * (1.0 / eps);
                if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
                    continue;
                }
                let p = gas.cons_to_prim(&u_intr);
                let a = gas.sound_speed(&u_intr);
                let hx = mesh.spacing(0, i);
                let hy = mesh.spacing(1, j);
                let hz = mesh.spacing(2, k);

                let inv_rate = (p.u.abs() + a) / hx + (p.v.abs() + a) / hy + (p.w.abs() + a) / hz;

                let mu = visc.mu(p.t.max(1e-6));
                let kappa = thermal_conductivity_pr(mu, gas.gamma, gas.r_gas, pr);
                let nu_mom = (4.0 / 3.0) * mu / p.rho;
                let nu_th = gas.gamma * kappa / (p.rho * cp);
                let nu_max = nu_mom.max(nu_th);

                let is_solid = 1.0 - eps >= visc_cfg.closure.phi_threshold().unwrap_or(0.5);
                let diff_rate = if visc_cfg.enable_solid_cell_precond && (is_solid || adj_solid[c]) {
                    2.0 * nu_max * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz))
                } else {
                    let hs = [hx, hy, hz];
                    let mut geom_diff = 0.0f64;
                    for (axis, &h) in hs.iter().enumerate() {
                        let mut lo_raw = raw;
                        let mut hi_raw = raw;
                        lo_raw[axis] -= 1;
                        hi_raw[axis] += 1;
                        let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                        let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);
                        let np_lo = face_normal_proj(&grad_eps, c_lo, c, axis);
                        let np_hi = face_normal_proj(&grad_eps, c, c_hi, axis);
                        let (chi_lo, _) = face_diffusive_weight_projected(
                            por.eps[c_lo],
                            eps,
                            adj_solid[c_lo],
                            adj_solid[c],
                            np_lo,
                            visc_cfg.closure,
                        );
                        let (chi_hi, _) = face_diffusive_weight_projected(
                            eps,
                            por.eps[c_hi],
                            adj_solid[c],
                            adj_solid[c_hi],
                            np_hi,
                            visc_cfg.closure,
                        );
                        geom_diff += (chi_lo + chi_hi) / (h * h);
                    }
                    (nu_max / eps) * geom_diff
                };

                let rate = inv_rate + diff_rate;
                if rate > max_rate {
                    max_rate = rate;
                }
            }
        }
    }

    if max_rate > 0.0 && max_rate.is_finite() {
        solver.dt = solver_cfg.cfl / max_rate;
    }
}

/// `MeshScheduleSet::PreUpdate` system: diagonal point-implicit viscous and
/// conductive preconditioning inside solid-dominated cells (`φ >= phi_threshold`,
/// or `ε < 0.5`) when `cfg.enable_solid_cell_precond` is `true`.
///
/// Scales momentum RHS by `1 / (1 + α_mom)` and energy RHS by `1 / (1 + α_th)`
/// where `α_mom, α_th` are the diagonal cell-local diffusive eigenvalues
/// divided by `ε_c`. Strictly positive scalar scaling preserves the exact
/// steady-state fixed point (`rhs == 0`) while eliminating the `O(1/ε_min)`
/// explicit diffusive stiffness inside impermeable solid cells.
pub fn solid_cell_diffusive_precond_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    gas: Res<IdealGas>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver: Res<SolverState>,
    cfg: Res<VolumeAveragedViscousConfig>,
    euler_cfg: Option<Res<VolumeAveragedConfig>>,
) {
    if !cfg.enable_solid_cell_precond {
        return;
    }
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let cv = gas.r_gas / (gas.gamma - 1.0);
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let adj_solid = build_solid_adjacent_flags(&*mesh, &por, cfg.closure);
    let coord = axis_centre_coords(&*mesh);
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let phi_th = cfg.closure.phi_threshold().unwrap_or(0.5);
    let imp_th = euler_cfg.and_then(|c| c.impermeable_phi_threshold);

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let eps = por.eps[c].max(1e-12);
                let is_solid = 1.0 - eps >= phi_th;
                if !is_solid && !adj_solid[c] {
                    continue;
                }
                let u_intr = state.u[c] * (1.0 / eps);
                if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
                    continue;
                }
                let p = gas.cons_to_prim(&u_intr);
                let mu = visc.mu(p.t.max(1e-6));
                let kappa = thermal_conductivity_pr(mu, gas.gamma, gas.r_gas, pr);

                if !is_solid {
                    // Interface-adjacent gas cell with `chi_f > 1` or `eps < 1`:
                    // apply diagonal point-implicit diffusive preconditioning only
                    // for the excess diffusive rate above the bulk pure-gas CFL
                    // (preserves exact `rhs == 0` steady state).
                    let mut geom_sum = 0.0f64;
                    let mut geom_bulk = 0.0f64;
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
                        let w = mesh.spacing(axis, interior[axis]);
                        let (chi_lo, _) = face_diffusive_weight(
                            por.eps[c_lo],
                            eps,
                            adj_solid[c_lo],
                            adj_solid[c],
                            cfg.closure,
                        );
                        let (chi_hi, _) = face_diffusive_weight(
                            eps,
                            por.eps[c_hi],
                            adj_solid[c],
                            adj_solid[c_hi],
                            cfg.closure,
                        );
                        geom_sum += (chi_lo / h_lo + chi_hi / h_hi) / w;
                        geom_bulk += (1.0 / h_lo + 1.0 / h_hi) / w;
                    }
                    let excess = (geom_sum / eps - geom_bulk).max(0.0);
                    if excess > 0.0 {
                        let alpha_mom = dt * (4.0 / 3.0) * mu * excess / p.rho;
                        let alpha_th = dt * kappa * excess / (p.rho * cv);
                        let s_m = 1.0 / (1.0 + alpha_mom);
                        let s_t = 1.0 / (1.0 + alpha_th);
                        state.rhs[c].rho_u *= s_m;
                        state.rhs[c].rho_v *= s_m;
                        state.rhs[c].rho_w *= s_m;
                        state.rhs[c].rho_e *= s_t;
                    }
                    continue;
                }

                let mut geom_sum = 0.0f64;
                let mut max_inv_eps_f = eps;
                let mut max_diff_weight = 1.0f64;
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
                    let w = mesh.spacing(axis, interior[axis]);
                    let (chi_lo, _) = face_diffusive_weight(
                        por.eps[c_lo],
                        eps,
                        adj_solid[c_lo],
                        adj_solid[c],
                        cfg.closure,
                    );
                    let (chi_hi, _) = face_diffusive_weight(
                        eps,
                        por.eps[c_hi],
                        adj_solid[c],
                        adj_solid[c_hi],
                        cfg.closure,
                    );
                    max_diff_weight = max_diff_weight.max(chi_lo).max(chi_hi);
                    // Only faces that carry inviscid mass/energy flux into this
                    // solid cell constrain the inviscid capacitance ratio `s_cap`.
                    // When impermeable-face inviscid reflection is enabled, faces
                    // straddling `imp_th` have zero mass/energy flux (`F_ρ = F_ρE = 0`).
                    let lo_straddles_imp = imp_th.is_some_and(|th| 1.0 - por.eps[c_lo] < th);
                    let hi_straddles_imp = imp_th.is_some_and(|th| 1.0 - por.eps[c_hi] < th);
                    if !lo_straddles_imp {
                        max_inv_eps_f = max_inv_eps_f.max(0.5 * (por.eps[c_lo] + eps));
                    }
                    if !hi_straddles_imp {
                        max_inv_eps_f = max_inv_eps_f.max(0.5 * (eps + por.eps[c_hi]));
                    }
                    geom_sum += (chi_lo / h_lo + chi_hi / h_hi) / w;
                }

                // Local capacitance scaling for inviscid stability in low-void-fraction
                // solid cells: when impermeable inviscid reflection seals off gas-solid
                // faces, `max_inv_eps_f ≈ eps` so `s_cap ≈ 1.0` (avoiding 400× artificial
                // slowdown of solid-cell relaxation), while `alpha_mom` and `alpha_th`
                // provide unconditional point-implicit diffusive stabilization.
                let s_cap = if imp_th.is_some() {
                    (eps / max_inv_eps_f).clamp(1.0e-6, 1.0)
                } else {
                    (eps / max_inv_eps_f.max(max_diff_weight)).clamp(1.0e-6, 1.0)
                };
                let alpha_mom = dt * s_cap * (4.0 / 3.0) * mu * geom_sum / (eps * p.rho);
                let alpha_th = dt * s_cap * kappa * geom_sum / (eps * p.rho * cv);

                let s_rho = s_cap;
                let s_mom = s_cap / (1.0 + alpha_mom);
                let s_th = s_cap / (1.0 + alpha_th);

                let mut rhs_new = ConsVar {
                    rho: state.rhs[c].rho * s_rho,
                    rho_u: state.rhs[c].rho_u * s_mom,
                    rho_v: state.rhs[c].rho_v * s_mom,
                    rho_w: state.rhs[c].rho_w * s_mom,
                    rho_e: state.rhs[c].rho_e * s_th,
                };

                // Positivity-preserving under-relaxation on density and internal energy
                // inside low-void-fraction solid cells (preserves `rhs == 0` fixed point).
                let rho_bulk = state.u[c].rho;
                if dt * rhs_new.rho < -0.5 * rho_bulk {
                    let relax = (0.5 * rho_bulk) / (-dt * rhs_new.rho);
                    rhs_new = rhs_new * relax;
                }
                let e_int_bulk = (state.u[c].rho_e - state.u[c].kinetic_energy()).max(0.0);
                if dt * rhs_new.rho_e < -0.5 * e_int_bulk {
                    let relax = (0.5 * e_int_bulk) / (-dt * rhs_new.rho_e);
                    rhs_new = rhs_new * relax;
                }
                // Guard against momentum update consuming remaining internal energy.
                let u_trial = state.u[c] + rhs_new * dt;
                if u_trial.rho > 0.0 {
                    let e_int_trial = u_trial.rho_e - u_trial.kinetic_energy();
                    if e_int_trial < 0.25 * e_int_bulk {
                        rhs_new = rhs_new * 0.25;
                    }
                }

                state.rhs[c] = rhs_new;
            }
        }
    }
}

/// Plugin adding conservative volume-averaged viscous stress, Fourier gas heat
/// conduction, and optional solid-cell diffusive preconditioning to a CFD `App`.
pub struct VolumeAveragedViscousPlugin<M: StructuredMesh = field_core::UniformMesh> {
    /// Diffusive closure and solid-cell preconditioning configuration.
    pub config: VolumeAveragedViscousConfig,
    /// Whether to also install [`volume_averaged_viscous_cfl_system`] in
    /// `MeshScheduleSet::Cfl`. Set `false` if the driver manages `dt` itself.
    pub install_cfl: bool,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh> VolumeAveragedViscousPlugin<M> {
    /// Create a plugin with the given [`VolumeAveragedViscousConfig`].
    pub fn new(config: VolumeAveragedViscousConfig) -> Self {
        Self {
            config,
            install_cfl: true,
            _marker: PhantomData,
        }
    }

    /// Control whether [`volume_averaged_viscous_cfl_system`] is installed.
    pub fn with_cfl(mut self, install_cfl: bool) -> Self {
        self.install_cfl = install_cfl;
        self
    }
}

impl<M: StructuredMesh> Plugin for VolumeAveragedViscousPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        app.add_update_system(volume_averaged_viscous_system::<M>, MeshScheduleSet::Flux);
        if self.install_cfl {
            app.add_update_system(
                volume_averaged_viscous_cfl_system::<M>,
                MeshScheduleSet::PreHalo,
            );
        }
        if self.config.enable_solid_cell_precond {
            app.add_update_system(
                solid_cell_diffusive_precond_system::<M>
                    .label(SOLID_CELL_DIFFUSIVE_PRECOND_LABEL)
                    .after(POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL),
                MeshScheduleSet::PreUpdate,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deposit::{
        deposit_solid_fraction, BoundaryWrap, DepositionKernel, GlobalUniformGrid, PeriPoint,
        PorosityConfig,
    };
    use crate::drag::{
        assemble_darcy_forchheimer_exchange_global_sharpened, DragConfig, PermeabilityLaw,
        PointPermeability,
    };
    use crate::heat::{
        compute_interphase_heat_exchange_global_sharpened, CfdEnergySourceField,
        HeatTransferCorrelation, InterphaseHeatTransfer,
    };
    use cfd_state::PrimVar;
    use field_core::{FvMesh, UniformMesh, UniformMeshConfig};

    #[test]
    fn subcell_closure_exact_for_sharp_offset_and_symmetric_diffuse_walls() {
        let closure = InterfaceDiffusiveClosure::SUBCELL_DEFAULT;

        // Sharp face-aligned wall: eps_lo = 0, eps_hi = 1 -> d_eff = 0.5 h -> chi = 2.0.
        let (chi, side) = face_diffusive_weight(0.0, 1.0, false, true, closure);
        assert!((chi - 2.0).abs() < 1e-14);
        assert_eq!(side, Some(true));

        // Symmetric diffuse kernel (Trilinear): eps_lo = 0.25, eps_hi = 0.75 -> d_eff = 0.5 h -> chi = 2.0.
        let (chi_diff, side_diff) = face_diffusive_weight(0.25, 0.75, false, true, closure);
        assert!((chi_diff - 2.0).abs() < 1e-14);
        assert_eq!(side_diff, Some(true));

        // Subcell wall shifted into solid cell by 0.25 h: eps_lo = 0.25, eps_hi = 1.0 -> d_eff = 0.75 h -> chi = 4/3.
        let (chi_in, _) = face_diffusive_weight(0.25, 1.0, false, true, closure);
        assert!((chi_in - 4.0 / 3.0).abs() < 1e-14);

        // Subcell wall shifted into gas cell by 0.25 h: eps_lo = 0.0, eps_hi = 0.75 -> d_eff = 0.25 h -> chi = 4.0.
        let (chi_out, _) = face_diffusive_weight(0.0, 0.75, false, true, closure);
        assert!((chi_out - 4.0).abs() < 1e-14);

        // Bulk porous medium (phi = 0.14 everywhere, no solid-adjacent cells): chi = 0.86.
        let (chi_por, side_por) = face_diffusive_weight(0.86, 0.86, false, false, closure);
        assert!((chi_por - 0.86).abs() < 1e-14);
        assert_eq!(side_por, None);

        // Gas-side kernel tail face next to solid: chi = 1.0 (unthrottled gas).
        let (chi_tail, side_tail) = face_diffusive_weight(0.75, 1.0, true, false, closure);
        assert!((chi_tail - 1.0).abs() < 1e-14);
        assert_eq!(side_tail, None);
    }

    #[test]
    fn viscous_operator_telescopes_to_roundoff_for_all_closures() {
        let cfg = UniformMeshConfig {
            nx: 6,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.6, 0.8, 0.1],
            ng: 1,
            x_edges: None,
            y_edges: None,
            z_edges: None,
        };
        let mesh = UniformMesh::from_config(&cfg);
        let gas = IdealGas::air();
        let visc = Viscosity::Constant(1.8e-5);
        let pr = Prandtl(0.71);
        let n = mesh.n_cells_total();

        let mut por = PorosityField::default();
        por.reset_pure_gas(n);
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();

        // Populate periodic non-uniform porosity + velocity + temperature.
        let mut state = CfdState {
            u: vec![ConsVar::ZERO; n],
            rhs: vec![ConsVar::ZERO; n],
            u0: vec![ConsVar::ZERO; n],
        };
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    let eps = if j < 3 {
                        0.02
                    } else if j == 3 {
                        0.75
                    } else {
                        1.0
                    };
                    por.eps[c] = eps;
                    por.phi[c] = 1.0 - eps;
                    let u_val = 20.0 * (j as f64 / nj as f64) + 3.0 * (i as f64).sin();
                    let t_val = 300.0 + 120.0 * (j as f64 / nj as f64) + 15.0 * (i as f64).cos();
                    let p_val = 101_325.0;
                    let rho = p_val / (gas.r_gas * t_val);
                    let u_intr = gas.prim_to_cons(&PrimVar::new(rho, u_val, 0.0, 0.0, p_val, t_val));
                    state.u[c] = u_intr * eps;
                }
            }
        }
        // Periodic wrap on all 3 axes so domain boundary fluxes cancel identically.
        for axis in 0..3 {
            let dims = [ni, nj, nk];
            for k in 0..nk + 2 * ng {
                for j in 0..nj + 2 * ng {
                    for i in 0..ni + 2 * ng {
                        let raw = [i, j, k];
                        let d = dims[axis];
                        if raw[axis] < ng {
                            let mut src = raw;
                            src[axis] += d;
                            let dst_c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                            let src_c = mesh.idx_raw(src[0], src[1], src[2]);
                            state.u[dst_c] = state.u[src_c];
                            por.eps[dst_c] = por.eps[src_c];
                            por.phi[dst_c] = por.phi[src_c];
                        } else if raw[axis] >= ng + d {
                            let mut src = raw;
                            src[axis] -= d;
                            let dst_c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                            let src_c = mesh.idx_raw(src[0], src[1], src[2]);
                            state.u[dst_c] = state.u[src_c];
                            por.eps[dst_c] = por.eps[src_c];
                            por.phi[dst_c] = por.phi[src_c];
                        }
                    }
                }
            }
        }

        for closure in [
            InterfaceDiffusiveClosure::Arithmetic,
            InterfaceDiffusiveClosure::Harmonic,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
        ] {
            state.rhs.fill(ConsVar::ZERO);
            assemble_volume_averaged_viscous_pr(&mesh, &mut state, &por, &gas, &visc, pr, closure);

            let mut sum_mom_x = 0.0f64;
            let mut sum_mom_y = 0.0f64;
            let mut sum_e = 0.0f64;
            let mut scale_mom = 0.0f64;
            let mut scale_e = 0.0f64;
            for k in 0..nk {
                for j in 0..nj {
                    for i in 0..ni {
                        let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                        let v = mesh.cell_volume(c);
                        sum_mom_x += v * state.rhs[c].rho_u;
                        sum_mom_y += v * state.rhs[c].rho_v;
                        sum_e += v * state.rhs[c].rho_e;
                        scale_mom += (v * state.rhs[c].rho_u).abs();
                        scale_e += (v * state.rhs[c].rho_e).abs();
                    }
                }
            }
            assert!(
                sum_mom_x.abs() <= 1e-13 * scale_mom.max(1.0),
                "closure={closure:?}: mom_x conservation err = {:.3e}",
                sum_mom_x.abs() / scale_mom.max(1.0)
            );
            assert!(
                sum_mom_y.abs() <= 1e-13 * scale_mom.max(1.0),
                "closure={closure:?}: mom_y conservation err = {:.3e}",
                sum_mom_y.abs() / scale_mom.max(1.0)
            );
            assert!(
                sum_e.abs() <= 1e-13 * scale_e.max(1.0),
                "closure={closure:?}: energy conservation err = {:.3e}",
                sum_e.abs() / scale_e.max(1.0)
            );
        }
    }

    #[test]
    fn sharpened_heat_and_drag_conserve_energy_and_momentum_to_roundoff() {
        let cfg = UniformMeshConfig {
            nx: 4,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.04, 0.08, 0.01],
            ng: 1,
            x_edges: None,
            y_edges: None,
            z_edges: None,
        };
        let mesh = UniformMesh::from_config(&cfg);
        let global = GlobalUniformGrid::from_mesh_config(&cfg);
        let gas = IdealGas::air();
        let dx = 0.01;
        let v_cell = dx * dx * dx;

        // Deposit a dense solid slab in y in [0, 0.04] using Trilinear and QuadraticBSpline.
        let mut points = Vec::new();
        let mut solid_temps = Vec::new();
        let mut point_indices = Vec::new();
        let mut id = 0u64;
        for j in 0..4 {
            for i in 0..4 {
                points.push(PeriPoint {
                    id,
                    pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                    vel: [0.0, 0.0, 0.0],
                    volume: v_cell * 0.99,
                });
                solid_temps.push(300.0);
                point_indices.push(id as usize);
                id += 1;
            }
        }

        for kernel in [
            DepositionKernel::NearestCell,
            DepositionKernel::Trilinear,
            DepositionKernel::QuadraticBSpline,
        ] {
            let por_cfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::PERIODIC_X,
                eps_min: 1e-3,
            };
            let mut por = PorosityField::default();
            deposit_solid_fraction(&mesh, &points, &mut por, por_cfg);

            let n = mesh.n_cells_total();
            let mut state = CfdState {
                u: vec![ConsVar::ZERO; n],
                rhs: vec![ConsVar::ZERO; n],
                u0: vec![ConsVar::ZERO; n],
            };
            for c in 0..n {
                let yc = mesh.cell_centroid(c)[1];
                let t = 300.0 + 100.0 * (yc / 0.08).clamp(0.0, 1.0);
                let u = 50.0 * (yc / 0.08).clamp(0.0, 1.0);
                let p = 101_325.0;
                let rho = p / (gas.r_gas * t);
                state.u[c] = gas.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t)) * por.eps[c];
            }

            // Heat exchange conservation with sharpening enabled.
            let corr = HeatTransferCorrelation::ConstantSurface {
                h_sf: 1.0e5,
                a_s: 1.0e3,
            };
            let mut out_heat = InterphaseHeatTransfer::default();
            let mut out_cfd = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_global_sharpened(
                &mesh,
                &global,
                &state,
                &por,
                &gas,
                &points,
                &solid_temps,
                &point_indices,
                por_cfg,
                &corr,
                0.5,
                &mut out_heat,
                &mut out_cfd,
            );
            let e_err = (out_heat.total_q_watts + out_cfd.total_s_e_watts).abs()
                / out_heat.total_q_watts.abs().max(1.0);
            assert!(
                e_err < 1e-14,
                "kernel={kernel:?}: sharpened heat conservation err = {e_err:.3e}"
            );

            // Drag conservation with sharpening enabled.
            let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
                permeability: 1e-12,
                forchheimer: 0.0,
            });
            let mut forces = Vec::new();
            let totals = assemble_darcy_forchheimer_exchange_global_sharpened(
                &mesh,
                &global,
                &mut state,
                &por,
                &gas,
                &points,
                &perm,
                por_cfg,
                DragConfig::default(),
                1e-6,
                0.5,
                &mut forces,
            );
            let m_err = (totals.cfd_drag_sink[0] + totals.pd_drag_force[0]).abs()
                / totals.pd_drag_force[0].abs().max(1.0);
            assert!(
                m_err < 1e-14,
                "kernel={kernel:?}: sharpened drag conservation err = {m_err:.3e}"
            );
        }
    }

    #[test]
    fn impermeable_inviscid_reflection_blocks_mass_and_enthalpy_and_preserves_quiescent_state() {
        use crate::euler_porous::{
            impermeable_straddling_flux, volume_averaged_flux_system, VolumeAveragedConfig,
        };
        use cfd_riemann::Hllc;

        let gas = IdealGas::air();
        let hllc = Hllc;
        let p_inf = 1000.0;
        let t_inf = 200.0;
        let rho_inf = p_inf / (gas.r_gas * t_inf);
        let a_inf = (gas.gamma * gas.r_gas * t_inf).sqrt();
        let u_m5 = gas.prim_to_cons(&PrimVar::new(rho_inf, 5.0 * a_inf, 0.0, 0.0, p_inf, t_inf));
        let u_sol = gas.prim_to_cons(&PrimVar::new(
            p_inf / (gas.r_gas * 300.0),
            0.0,
            0.0,
            0.0,
            p_inf,
            300.0,
        ));

        // Gas on left (eps=1.0), impermeable solid on right (eps=0.005):
        // Mach 5 normal impact must yield zero mass/energy flux and reflected p_* > p_inf.
        let (fn_gs, ef_gs) = impermeable_straddling_flux(
            1.0,
            0.005,
            u_m5,
            u_sol,
            &gas,
            &hllc,
            [1.0, 0.0, 0.0],
            0.5,
        )
        .expect("straddling face");
        assert_eq!(ef_gs, 1.0);
        assert_eq!(fn_gs.rho, 0.0);
        assert_eq!(fn_gs.rho_e, 0.0);
        assert!(
            fn_gs.rho_u > 10.0 * p_inf,
            "Mach 5 reflected pressure must far exceed p_inf, got {}",
            fn_gs.rho_u
        );

        // Symmetric orientation: solid on left, gas on right moving left (-5 a_inf).
        let u_m5_neg =
            gas.prim_to_cons(&PrimVar::new(rho_inf, -5.0 * a_inf, 0.0, 0.0, p_inf, t_inf));
        let (fn_sg, ef_sg) = impermeable_straddling_flux(
            0.005,
            0.875,
            u_sol,
            u_m5_neg,
            &gas,
            &hllc,
            [1.0, 0.0, 0.0],
            0.5,
        )
        .expect("straddling face");
        assert_eq!(ef_sg, 0.875);
        assert_eq!(fn_sg.rho, 0.0);
        assert_eq!(fn_sg.rho_e, 0.0);
        assert!(
            (fn_sg.rho_u - 0.875 * fn_gs.rho_u).abs() / fn_gs.rho_u < 1e-12,
            "orientation symmetry failed: {} vs {}",
            fn_sg.rho_u,
            0.875 * fn_gs.rho_u
        );

        // Non-straddling faces return None.
        assert!(impermeable_straddling_flux(
            0.9,
            0.8,
            u_m5,
            u_m5,
            &gas,
            &hllc,
            [1.0, 0.0, 0.0],
            0.5
        )
        .is_none());
        assert!(impermeable_straddling_flux(
            0.1,
            0.005,
            u_sol,
            u_sol,
            &gas,
            &hllc,
            [1.0, 0.0, 0.0],
            0.5
        )
        .is_none());

        // Quiescent uniform-pressure preservation across a sharp & diffuse slab.
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 8,
            ny: 1,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.08, 0.01, 0.01],
            ng: 1,
            ..Default::default()
        });
        let p0 = 101_325.0;
        let t0 = 300.0;
        let rho0 = p0 / (gas.r_gas * t0);
        let u0 = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));
        let mut por = PorosityField::default();
        por.reset_pure_gas(mesh.n_cells_total());
        let ng = mesh.n_ghost();
        for i in 0..8 {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let eps = match i {
                0..=2 => 0.005,
                3 => 0.25,
                4 => 0.75,
                _ => 1.0,
            };
            por.eps[c] = eps;
            por.phi[c] = 1.0 - eps;
        }
        // Zero-gradient ghost copy for porosity.
        for side_i in [0usize, 9] {
            let src = if side_i == 0 { 1 } else { 8 };
            let cg = mesh.idx_raw(side_i, ng, ng);
            let ci = mesh.idx_raw(src, ng, ng);
            por.eps[cg] = por.eps[ci];
            por.phi[cg] = por.phi[ci];
        }

        let mut app = App::new();
        app.add_resource(mesh);
        let mut reg = FieldRegistry::default();
        let n = app
            .get_resource_ref::<UniformMesh>()
            .unwrap()
            .n_cells_total();
        let mut u_vec = vec![ConsVar::ZERO; n];
        for c in 0..n {
            u_vec[c] = u0 * por.eps[c];
        }
        reg.register(CfdState {
            u: u_vec,
            rhs: vec![ConsVar::ZERO; n],
            u0: vec![ConsVar::ZERO; n],
        });
        reg.register(por);
        app.add_resource(reg);
        app.add_resource(cfd_eos::EosResource(std::sync::Arc::new(gas)));
        app.add_resource(cfd_solver::RiemannFluxResource(std::sync::Arc::new(Hllc)));
        app.add_resource(VolumeAveragedConfig {
            enable_nozzle_term: true,
            enable_compaction_work: false,
            impermeable_phi_threshold: Some(0.5),
        });
        app.add_update_system(
            volume_averaged_flux_system::<UniformMesh>,
            MeshScheduleSet::Flux,
        );
        app.prepare();
        app.run();

        let mesh_r = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg_r = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg_r.expect::<CfdState>("CfdState");
        let mut max_rhs = 0.0f64;
        for i in 0..8 {
            let c = mesh_r.idx_raw(i + ng, ng, ng);
            let r = st.rhs[c];
            max_rhs = max_rhs
                .max(r.rho.abs())
                .max(r.rho_u.abs())
                .max(r.rho_v.abs())
                .max(r.rho_w.abs())
                .max(r.rho_e.abs());
        }
        assert!(
            max_rhs < 1e-9,
            "quiescent uniform-pressure state must be preserved to round-off, max_rhs = {max_rhs:.3e}"
        );
    }
}
