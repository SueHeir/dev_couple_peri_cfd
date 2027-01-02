//! Darcy–Forchheimer interphase momentum exchange between peridynamic (PD)
//! material points and the volume-averaged compressible Euler solver (Rung F2).
//!
//! ## Formulation
//!
//! In a porous medium with void fraction `ε = 1 - φ`, permeability `K` \[m²\],
//! and Forchheimer inertial coefficient `β_F` [m⁻¹], the steady pressure drop
//! per unit length is
//!
//! ```text
//!   -∇p = (μ / K) u_sup + ρ β_F |u_sup| u_sup,    u_sup = ε (u_g - u_s).
//! ```
//!
//! In the volume-averaged gas momentum equation
//! `∂(ε ρ u_g)/∂t + ∇·(ε ρ u_g ⊗ u_g + ε p I) = p ∇ε - f_d`,
//! steady low-Mach balance gives `f_d = -ε ∇p`, hence the bulk interphase drag
//! density is
//!
//! ```text
//!   f_d = β_DF (u_g - u_s),
//!   β_DF = ε² (μ / K) + ε³ ρ β_F |u_g - u_s|.
//! ```
//!
//! When `K` and `β_F` are chosen from Ergun (1952) for spheres of diameter `d`,
//! `K = ε³ d² / (150 (1 - ε)²)` and `β_F = 1.75 (1 - ε) / (ε³ d)`, `β_DF`
//! reduces identically to the classical Ergun interphase coefficient
//! `150 (1 - ε)² μ / (ε d²) + 1.75 (1 - ε) ρ |u_g - u_s| / d`.
//!
//! ## Discrete conservation and solid forces
//!
//! Each PD point `p` with solid volume `V_p` and local solid fraction
//! `φ_p = 1 - ε_p` represents a bulk parcel `V_bulk,p = V_p / φ_p` and receives:
//! - Drag force: `F_drag,p = V_bulk,p * β_DF,p * (u_g,p - u_s,p)`
//! - Pressure-gradient (buoyancy) force: `F_pgrad,p = -V_p * ∇p_p`
//!
//! The CFD momentum equation receives the exact equal-and-opposite drag sink
//! deposited with the same conservative stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`):
//!
//! ```text
//!   S_mom,c = -(1 / V_c) Σ_p w_{p,c} F_drag,p,
//!   S_e,c   = -(1 / V_c) Σ_p w_{p,c} (F_drag,p · u_s,p).
//! ```
//!
//! Because `Σ_c w_{p,c} = 1`, `Σ_c V_c S_mom,c + Σ_p F_drag,p = 0` holds to
//! floating-point round-off. Moreover, because the well-balanced nozzle term
//! `p ∇_h ε` and the cell pressure gradient `∇_h p` are exact discrete adjoints
//! on uniform periodic meshes, `Σ_c V_c p_c (∇_h ε)_c + Σ_p (-V_p ∇_h p_p) = 0`
//! also holds to round-off, conserving total gas + solid momentum identically.

use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use cfd_boundary::BoundaryCondition;
use cfd_eos::{Eos, EosResource, Viscosity};
use cfd_solver::{RkStage, SolverState};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{BoundarySide, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh, Vec3};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut, SystemExt};

use crate::closure_2d::PorousClosureBundle2D;
use crate::deposit::{
    GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
};
use crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL;
use crate::interp::cell_pressure_gradient;
use crate::quasi_steady::{LowMachPrecond, QuasiSteadySoaBuffers, DUAL_TIME_PRE_UPDATE_LABEL};
use crate::seam::R_GAS;
use crate::viscous_porous::InterfaceSharpeningConfig;

/// Interpolation mode for [`TabulatedPermeability`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TabulatedInterpolation {
    /// Fritsch–Carlson / Fritsch–Butland piecewise-monotone cubic Hermite
    /// (PCHIP) interpolation in `ln(K)` (and `ln(β_F)` when all tabulated
    /// `β_F > 0`, falling back to linear-space PCHIP on `β_F` if any
    /// `β_F == 0`).
    ///
    /// Preserves strict positivity of `K`, non-negativity of `β_F`, `C¹`
    /// smoothness across interior knots, and piecewise monotonicity without
    /// overshoot across multi-decade permeability curves.
    #[default]
    MonotoneCubicLog,
    /// Fritsch–Carlson / Fritsch–Butland piecewise-monotone cubic Hermite
    /// (PCHIP) interpolation directly in linear `(K, β_F)` space.
    MonotoneCubicLinear,
    /// Piecewise-linear interpolation directly in `(K, β_F)` space (`C⁰`,
    /// zero transcendental evaluations).
    PiecewiseLinear,
}

/// Validation errors returned when constructing a [`TabulatedPermeability`].
#[derive(Clone, Debug, PartialEq)]
pub enum TabulatedPermeabilityError {
    /// Input table has zero entries.
    EmptyTable,
    /// Column lengths (`phi`, `permeability`, `forchheimer`) do not match.
    LengthMismatch {
        /// Length of `phi` column.
        phi_len: usize,
        /// Length of `permeability` column.
        permeability_len: usize,
        /// Length of `forchheimer` column.
        forchheimer_len: usize,
    },
    /// A solid-fraction knot is non-finite or outside `[0, 1]`.
    InvalidSolidFraction {
        /// Offending knot index.
        index: usize,
        /// Offending solid-fraction value.
        value: f64,
    },
    /// Solid-fraction knots are not strictly increasing (`phi[i] <= phi[i-1]`).
    NonIncreasingSolidFraction {
        /// Offending knot index (`>= 1`).
        index: usize,
        /// Previous solid-fraction knot `phi[index - 1]`.
        prev: f64,
        /// Current solid-fraction knot `phi[index]`.
        curr: f64,
    },
    /// A permeability entry is non-finite or `<= 0`.
    InvalidPermeability {
        /// Offending knot index.
        index: usize,
        /// Offending permeability value.
        value: f64,
    },
    /// A Forchheimer coefficient entry is non-finite or `< 0`.
    InvalidForchheimer {
        /// Offending knot index.
        index: usize,
        /// Offending Forchheimer value.
        value: f64,
    },
}

impl fmt::Display for TabulatedPermeabilityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyTable => write!(f, "tabulated permeability table must not be empty"),
            Self::LengthMismatch {
                phi_len,
                permeability_len,
                forchheimer_len,
            } => write!(
                f,
                "tabulated permeability column length mismatch: phi={phi_len}, permeability={permeability_len}, forchheimer={forchheimer_len}"
            ),
            Self::InvalidSolidFraction { index, value } => write!(
                f,
                "invalid solid fraction at index {index}: {value} (must be finite and in [0, 1])"
            ),
            Self::NonIncreasingSolidFraction { index, prev, curr } => write!(
                f,
                "solid fraction knots must be strictly increasing: phi[{}]={prev} >= phi[{index}]={curr}",
                index - 1
            ),
            Self::InvalidPermeability { index, value } => write!(
                f,
                "invalid permeability at index {index}: {value} (must be finite and > 0)"
            ),
            Self::InvalidForchheimer { index, value } => write!(
                f,
                "invalid Forchheimer coefficient at index {index}: {value} (must be finite and >= 0)"
            ),
        }
    }
}

impl std::error::Error for TabulatedPermeabilityError {}

/// Compute Fritsch–Carlson / Fritsch–Butland piecewise-monotone cubic Hermite
/// (PCHIP) nodal slopes `d_i` for strictly increasing knots `x` and values `y`.
fn compute_pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0.0];
    }
    if n == 2 {
        let s = (y[1] - y[0]) / (x[1] - x[0]);
        return vec![s, s];
    }

    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        let hi = x[i + 1] - x[i];
        h.push(hi);
        delta.push((y[i + 1] - y[i]) / hi);
    }

    let mut d = vec![0.0; n];

    // Interior knots: weighted harmonic mean (Fritsch & Butland 1984).
    for i in 1..(n - 1) {
        let dm = delta[i - 1];
        let dp = delta[i];
        if dm == 0.0 || dp == 0.0 || (dm > 0.0) != (dp > 0.0) {
            d[i] = 0.0;
        } else {
            let w1 = 2.0 * h[i] + h[i - 1];
            let w2 = h[i] + 2.0 * h[i - 1];
            d[i] = (w1 + w2) / (w1 / dm + w2 / dp);
        }
    }

    // Left endpoint: non-centered three-point shape-preserving slope, clamped
    // to the Fritsch–Carlson monotonicity box [0, 3 * delta_0].
    {
        let h0 = h[0];
        let h1 = h[1];
        let d0_raw = ((2.0 * h0 + h1) * delta[0] - h0 * delta[1]) / (h0 + h1);
        d[0] = clamp_endpoint_slope(d0_raw, delta[0]);
    }

    // Right endpoint: symmetric non-centered three-point shape-preserving slope.
    {
        let hn = h[n - 2];
        let hnm1 = h[n - 3];
        let dn_raw = ((2.0 * hn + hnm1) * delta[n - 2] - hn * delta[n - 3]) / (hn + hnm1);
        d[n - 1] = clamp_endpoint_slope(dn_raw, delta[n - 2]);
    }

    d
}

#[inline]
fn clamp_endpoint_slope(d_raw: f64, secant: f64) -> f64 {
    if secant == 0.0 || (d_raw > 0.0) != (secant > 0.0) {
        0.0
    } else if d_raw.abs() > 3.0 * secant.abs() {
        3.0 * secant
    } else {
        d_raw
    }
}

/// Evaluate cubic Hermite polynomial on `[x0, x1]` with normalized coordinate
/// `t = (x - x0) / h ∈ [0, 1]`, interval width `h = x1 - x0`, nodal values
/// `(y0, y1)`, and nodal slopes `(d0, d1)`.
#[inline]
fn eval_hermite(t: f64, h: f64, y0: f64, y1: f64, d0: f64, d1: f64) -> f64 {
    let om_t = 1.0 - t;
    let t2 = t * t;
    let h01 = t2 * (3.0 - 2.0 * t);
    let h10 = t * om_t * om_t;
    let h11 = -t2 * om_t;
    y0 + h01 * (y1 - y0) + h * (h10 * d0 + h11 * d1)
}

/// Piecewise-monotone `(φ -> K, β_F)` lookup table stored in flat
/// Structure-of-Arrays (SoA) columns for allocation-free CPU hot loops and
/// direct upload to future GPU device buffers.
///
/// Solid volume fraction `φ = 1 - ε` is clamped to `[φ_min, φ_max]` outside
/// the tabulated range (constant boundary clamping).
#[derive(Clone, Debug, PartialEq)]
pub struct TabulatedPermeability {
    phi: Vec<f64>,
    permeability: Vec<f64>,
    inv_k: Vec<f64>,
    forchheimer: Vec<f64>,
    ln_k: Vec<f64>,
    d_k: Vec<f64>,
    ln_beta_f: Vec<f64>,
    d_beta_f: Vec<f64>,
    mode: TabulatedInterpolation,
    use_log_beta: bool,
}

impl TabulatedPermeability {
    /// Validate and construct a piecewise-monotone tabulated permeability law
    /// using the default [`TabulatedInterpolation::MonotoneCubicLog`] mode.
    pub fn try_new(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
    ) -> Result<Self, TabulatedPermeabilityError> {
        Self::try_new_with_mode(
            phi,
            permeability,
            forchheimer,
            TabulatedInterpolation::MonotoneCubicLog,
        )
    }

    /// Construct a piecewise-monotone tabulated permeability law using
    /// [`TabulatedInterpolation::MonotoneCubicLog`], panicking on invalid input.
    pub fn new(phi: Vec<f64>, permeability: Vec<f64>, forchheimer: Vec<f64>) -> Self {
        Self::try_new(phi, permeability, forchheimer).expect("invalid TabulatedPermeability")
    }

    /// Validate and construct a tabulated permeability law with an explicit
    /// [`TabulatedInterpolation`] mode.
    pub fn try_new_with_mode(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
        mode: TabulatedInterpolation,
    ) -> Result<Self, TabulatedPermeabilityError> {
        let n = phi.len();
        if n == 0 {
            return Err(TabulatedPermeabilityError::EmptyTable);
        }
        if permeability.len() != n || forchheimer.len() != n {
            return Err(TabulatedPermeabilityError::LengthMismatch {
                phi_len: n,
                permeability_len: permeability.len(),
                forchheimer_len: forchheimer.len(),
            });
        }
        for i in 0..n {
            let p = phi[i];
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(TabulatedPermeabilityError::InvalidSolidFraction {
                    index: i,
                    value: p,
                });
            }
            if i > 0 && p <= phi[i - 1] {
                return Err(TabulatedPermeabilityError::NonIncreasingSolidFraction {
                    index: i,
                    prev: phi[i - 1],
                    curr: p,
                });
            }
            let k = permeability[i];
            if !k.is_finite() || k <= 0.0 {
                return Err(TabulatedPermeabilityError::InvalidPermeability {
                    index: i,
                    value: k,
                });
            }
            let b = forchheimer[i];
            if !b.is_finite() || b < 0.0 {
                return Err(TabulatedPermeabilityError::InvalidForchheimer {
                    index: i,
                    value: b,
                });
            }
        }

        let inv_k: Vec<f64> = permeability.iter().map(|&k| 1.0 / k).collect();
        let (ln_k, d_k, ln_beta_f, d_beta_f, use_log_beta) = match mode {
            TabulatedInterpolation::PiecewiseLinear => {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), false)
            }
            TabulatedInterpolation::MonotoneCubicLinear => {
                let d_k = compute_pchip_slopes(&phi, &permeability);
                let d_beta = compute_pchip_slopes(&phi, &forchheimer);
                (Vec::new(), d_k, Vec::new(), d_beta, false)
            }
            TabulatedInterpolation::MonotoneCubicLog => {
                let ln_k: Vec<f64> = permeability.iter().map(|&k| k.ln()).collect();
                let d_k = compute_pchip_slopes(&phi, &ln_k);
                let all_beta_pos = forchheimer.iter().all(|&b| b > 0.0);
                if all_beta_pos {
                    let ln_beta: Vec<f64> = forchheimer.iter().map(|&b| b.ln()).collect();
                    let d_beta = compute_pchip_slopes(&phi, &ln_beta);
                    (ln_k, d_k, ln_beta, d_beta, true)
                } else {
                    let d_beta = compute_pchip_slopes(&phi, &forchheimer);
                    (ln_k, d_k, Vec::new(), d_beta, false)
                }
            }
        };

        Ok(Self {
            phi,
            permeability,
            inv_k,
            forchheimer,
            ln_k,
            d_k,
            ln_beta_f,
            d_beta_f,
            mode,
            use_log_beta,
        })
    }

    /// Construct a tabulated permeability law with an explicit
    /// [`TabulatedInterpolation`] mode, panicking on invalid input.
    pub fn new_with_mode(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
        mode: TabulatedInterpolation,
    ) -> Self {
        Self::try_new_with_mode(phi, permeability, forchheimer, mode)
            .expect("invalid TabulatedPermeability")
    }

    /// Number of tabulated knots.
    #[inline]
    pub fn len(&self) -> usize {
        self.phi.len()
    }

    /// Always `false` (tables are validated non-empty at construction).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.phi.is_empty()
    }

    /// Active interpolation mode.
    #[inline]
    pub fn interpolation(&self) -> TabulatedInterpolation {
        self.mode
    }

    /// SoA column of solid-fraction knots `φ_i ∈ [0, 1]`.
    #[inline]
    pub fn phi(&self) -> &[f64] {
        &self.phi
    }

    /// SoA column of tabulated permeabilities `K_i` \[m²\].
    #[inline]
    pub fn permeability(&self) -> &[f64] {
        &self.permeability
    }

    /// SoA column of precomputed inverse permeabilities `1 / K_i` [m⁻²].
    #[inline]
    pub fn inv_k(&self) -> &[f64] {
        &self.inv_k
    }

    /// SoA column of tabulated Forchheimer coefficients `β_F,i` [m⁻¹].
    #[inline]
    pub fn forchheimer(&self) -> &[f64] {
        &self.forchheimer
    }

    /// SoA column of precomputed `ln(K_i)` (non-empty in `MonotoneCubicLog` mode).
    #[inline]
    pub fn ln_k(&self) -> &[f64] {
        &self.ln_k
    }

    /// SoA column of precomputed PCHIP slopes for `K` or `ln(K)`.
    #[inline]
    pub fn d_k(&self) -> &[f64] {
        &self.d_k
    }

    /// SoA column of precomputed `ln(β_F,i)` (non-empty when `use_log_beta` is true).
    #[inline]
    pub fn ln_beta_f(&self) -> &[f64] {
        &self.ln_beta_f
    }

    /// SoA column of precomputed PCHIP slopes for `β_F` or `ln(β_F)`.
    #[inline]
    pub fn d_beta_f(&self) -> &[f64] {
        &self.d_beta_f
    }

    /// Whether `β_F` is interpolated in log-space.
    #[inline]
    pub fn uses_log_beta(&self) -> bool {
        self.use_log_beta
    }

    /// Evaluate `(1 / K, β_F)` at solid volume fraction `φ = 1 - ε`, performing
    /// zero heap allocations. Values outside `[φ_min, φ_max]` are clamped to
    /// the corresponding boundary knot.
    #[inline]
    pub fn inv_k_and_beta_f_at_phi(&self, phi: f64) -> (f64, f64) {
        let n = self.phi.len();
        if n == 1 || phi.is_nan() || phi <= self.phi[0] {
            return (self.inv_k[0], self.forchheimer[0]);
        }
        if phi >= self.phi[n - 1] {
            return (self.inv_k[n - 1], self.forchheimer[n - 1]);
        }

        let i = self.phi.partition_point(|&x| x <= phi) - 1;
        if phi == self.phi[i] {
            return (self.inv_k[i], self.forchheimer[i]);
        }

        let h = self.phi[i + 1] - self.phi[i];
        let t = (phi - self.phi[i]) / h;
        match self.mode {
            TabulatedInterpolation::PiecewiseLinear => {
                let k =
                    self.permeability[i] + t * (self.permeability[i + 1] - self.permeability[i]);
                let beta_f =
                    self.forchheimer[i] + t * (self.forchheimer[i + 1] - self.forchheimer[i]);
                (1.0 / k, beta_f)
            }
            TabulatedInterpolation::MonotoneCubicLinear => {
                let k = eval_hermite(
                    t,
                    h,
                    self.permeability[i],
                    self.permeability[i + 1],
                    self.d_k[i],
                    self.d_k[i + 1],
                );
                let beta_f = eval_hermite(
                    t,
                    h,
                    self.forchheimer[i],
                    self.forchheimer[i + 1],
                    self.d_beta_f[i],
                    self.d_beta_f[i + 1],
                );
                (1.0 / k, beta_f.max(0.0))
            }
            TabulatedInterpolation::MonotoneCubicLog => {
                let ln_k = eval_hermite(
                    t,
                    h,
                    self.ln_k[i],
                    self.ln_k[i + 1],
                    self.d_k[i],
                    self.d_k[i + 1],
                );
                let inv_k = (-ln_k).exp();
                let beta_f = if self.use_log_beta {
                    eval_hermite(
                        t,
                        h,
                        self.ln_beta_f[i],
                        self.ln_beta_f[i + 1],
                        self.d_beta_f[i],
                        self.d_beta_f[i + 1],
                    )
                    .exp()
                } else {
                    eval_hermite(
                        t,
                        h,
                        self.forchheimer[i],
                        self.forchheimer[i + 1],
                        self.d_beta_f[i],
                        self.d_beta_f[i + 1],
                    )
                    .max(0.0)
                };
                (inv_k, beta_f)
            }
        }
    }

    /// Evaluate `(K, β_F)` at solid volume fraction `φ`.
    #[inline]
    pub fn k_and_beta_f_at_phi(&self, phi: f64) -> (f64, f64) {
        let (inv_k, beta_f) = self.inv_k_and_beta_f_at_phi(phi);
        (1.0 / inv_k, beta_f)
    }

    /// Allocation-free SoA batch evaluation of `(1 / K, β_F)` over a slice of
    /// local void fractions `eps`.
    pub fn eval_inv_k_and_beta_f_soa(
        &self,
        eps: &[f64],
        out_inv_k: &mut [f64],
        out_beta_f: &mut [f64],
    ) {
        assert_eq!(eps.len(), out_inv_k.len(), "out_inv_k length mismatch");
        assert_eq!(eps.len(), out_beta_f.len(), "out_beta_f length mismatch");
        for i in 0..eps.len() {
            let e = eps[i].clamp(1e-6, 1.0);
            let phi = (1.0 - e).max(0.0);
            let (ik, bf) = self.inv_k_and_beta_f_at_phi(phi);
            out_inv_k[i] = ik;
            out_beta_f[i] = bf;
        }
    }

    /// Allocation-free SoA batch evaluation of `β_DF` over contiguous slices of
    /// void fraction `eps`, intrinsic gas density `rho`, and relative speed
    /// `rel_speed`.
    pub fn eval_beta_df_soa(
        &self,
        eps: &[f64],
        rho: &[f64],
        mu: f64,
        rel_speed: &[f64],
        out_beta_df: &mut [f64],
    ) {
        let n = eps.len();
        assert_eq!(rho.len(), n, "rho length mismatch");
        assert_eq!(rel_speed.len(), n, "rel_speed length mismatch");
        assert_eq!(out_beta_df.len(), n, "out_beta_df length mismatch");
        for i in 0..n {
            let e = eps[i].clamp(1e-6, 1.0);
            let phi = (1.0 - e).max(0.0);
            let (inv_k, beta_f) = self.inv_k_and_beta_f_at_phi(phi);
            let e2 = e * e;
            out_beta_df[i] = e2 * mu * inv_k + e2 * e * rho[i] * beta_f * rel_speed[i];
        }
    }
}

/// Validation errors returned when constructing a [`PrincipalRotation`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PrincipalRotationError {
    /// One or more input entries are non-finite (`NaN` or `±∞`).
    NonFinite,
    /// Input axis vector has near-zero norm (`<= 1e-14`) or axes are collinear.
    DegenerateAxis,
    /// Matrix columns are not orthonormal (`max |R^T R - I| > tol`).
    NotOrthonormal {
        /// Maximum absolute entry of `R^T R - I`.
        max_error: f64,
    },
    /// Matrix is improper (`det(R) <= 0`, reflection rather than proper rotation).
    NotRightHanded {
        /// Determinant of the input matrix.
        det: f64,
    },
}

impl fmt::Display for PrincipalRotationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NonFinite => write!(f, "principal rotation contains non-finite values"),
            Self::DegenerateAxis => write!(f, "principal rotation axis vector is zero or collinear"),
            Self::NotOrthonormal { max_error } => write!(
                f,
                "principal rotation matrix is not orthonormal (max |R^T R - I| = {max_error:.3e})"
            ),
            Self::NotRightHanded { det } => write!(
                f,
                "principal rotation matrix is not right-handed (det(R) = {det:.6}, expected +1)"
            ),
        }
    }
}

impl std::error::Error for PrincipalRotationError {}

/// Local-to-world proper orthonormal rotation `R ∈ SO(3)` defining the local
/// principal axes `[e_0, e_1, e_2]` of an anisotropic porous medium in global
/// Cartesian coordinates.
///
/// Columns of `R` are the local principal unit vectors expressed in the global
/// frame:
/// - `v_local  = R^T v_global` (`[e_0 · v, e_1 · v, e_2 · v]`)
/// - `v_global = R v_local`
/// - Global permeability tensor: `K = R diag(K_0, K_1, K_2) R^T` (3×3 SPD)
/// - Global inverse permeability tensor: `K^{-1} = R diag(1/K_0, 1/K_1, 1/K_2) R^T`
///
/// Stored as a flat row-major `[f64; 9]` array (`r[3 * i + j] = R_{ij}`) for
/// allocation-free CPU evaluation and direct SoA layout on future GPU paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrincipalRotation {
    r: [f64; 9],
}

impl Default for PrincipalRotation {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PrincipalRotation {
    /// Identity rotation (`R = I`, principal axes aligned with global `(x, y, z)`).
    pub const IDENTITY: Self = Self {
        r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };

    /// Internal unchecked constructor from a validated row-major 3×3 matrix.
    #[cfg(feature = "mpi-routing")]
    #[inline]
    pub(crate) const fn from_row_major_unchecked(r: [f64; 9]) -> Self {
        Self { r }
    }

    /// Validate and construct a [`PrincipalRotation`] from a row-major 3×3
    /// rotation matrix `R` whose columns are the local principal axes in global
    /// coordinates.
    pub fn try_from_matrix(matrix: [[f64; 3]; 3]) -> Result<Self, PrincipalRotationError> {
        let r = [
            matrix[0][0],
            matrix[0][1],
            matrix[0][2],
            matrix[1][0],
            matrix[1][1],
            matrix[1][2],
            matrix[2][0],
            matrix[2][1],
            matrix[2][2],
        ];
        if !r.iter().all(|v| v.is_finite()) {
            return Err(PrincipalRotationError::NonFinite);
        }
        // Check R^T R == I
        let mut max_err = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                let dot = r[i] * r[j] + r[3 + i] * r[3 + j] + r[6 + i] * r[6 + j];
                let target = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((dot - target).abs());
            }
        }
        if max_err > 1.0e-10 {
            return Err(PrincipalRotationError::NotOrthonormal { max_error: max_err });
        }
        let det = r[0] * (r[4] * r[8] - r[5] * r[7])
            - r[1] * (r[3] * r[8] - r[5] * r[6])
            + r[2] * (r[3] * r[7] - r[4] * r[6]);
        if det <= 0.0 || (det - 1.0).abs() > 1.0e-10 {
            return Err(PrincipalRotationError::NotRightHanded { det });
        }
        Ok(Self { r })
    }

    /// Construct a [`PrincipalRotation`] from a row-major 3×3 rotation matrix,
    /// panicking if invalid.
    pub fn from_matrix(matrix: [[f64; 3]; 3]) -> Self {
        Self::try_from_matrix(matrix).expect("invalid PrincipalRotation matrix")
    }

    /// Construct a right-handed [`PrincipalRotation`] by Gram–Schmidt
    /// orthonormalizing two non-collinear principal-axis vectors `(e0, e1)`
    /// (`e2 = e0_hat × e1_hat`).
    pub fn try_from_axes(e0: Vec3, e1: Vec3) -> Result<Self, PrincipalRotationError> {
        if !e0.iter().all(|v| v.is_finite()) || !e1.iter().all(|v| v.is_finite()) {
            return Err(PrincipalRotationError::NonFinite);
        }
        let n0 = (e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2]).sqrt();
        if n0 <= 1.0e-14 {
            return Err(PrincipalRotationError::DegenerateAxis);
        }
        let u0 = [e0[0] / n0, e0[1] / n0, e0[2] / n0];
        let dot01 = u0[0] * e1[0] + u0[1] * e1[1] + u0[2] * e1[2];
        let p1 = [
            e1[0] - dot01 * u0[0],
            e1[1] - dot01 * u0[1],
            e1[2] - dot01 * u0[2],
        ];
        let n1 = (p1[0] * p1[0] + p1[1] * p1[1] + p1[2] * p1[2]).sqrt();
        if n1 <= 1.0e-14 {
            return Err(PrincipalRotationError::DegenerateAxis);
        }
        let u1 = [p1[0] / n1, p1[1] / n1, p1[2] / n1];
        let u2 = [
            u0[1] * u1[2] - u0[2] * u1[1],
            u0[2] * u1[0] - u0[0] * u1[2],
            u0[0] * u1[1] - u0[1] * u1[0],
        ];
        Ok(Self {
            r: [
                u0[0], u1[0], u2[0], u0[1], u1[1], u2[1], u0[2], u1[2], u2[2],
            ],
        })
    }

    /// Construct a right-handed [`PrincipalRotation`] from two non-collinear
    /// principal-axis vectors `(e0, e1)`, panicking on invalid input.
    pub fn from_axes(e0: Vec3, e1: Vec3) -> Self {
        Self::try_from_axes(e0, e1).expect("invalid PrincipalRotation axes")
    }

    /// Construct a [`PrincipalRotation`] from a rotation `axis` and angle
    /// `angle_rad` \[rad\] via Rodrigues' rotation formula.
    pub fn try_from_axis_angle(axis: Vec3, angle_rad: f64) -> Result<Self, PrincipalRotationError> {
        if !axis.iter().all(|v| v.is_finite()) || !angle_rad.is_finite() {
            return Err(PrincipalRotationError::NonFinite);
        }
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if n <= 1.0e-14 {
            return Err(PrincipalRotationError::DegenerateAxis);
        }
        let kx = axis[0] / n;
        let ky = axis[1] / n;
        let kz = axis[2] / n;
        let (s, c) = angle_rad.sin_cos();
        let omc = 1.0 - c;
        Ok(Self {
            r: [
                c + kx * kx * omc,
                kx * ky * omc - kz * s,
                kx * kz * omc + ky * s,
                ky * kx * omc + kz * s,
                c + ky * ky * omc,
                ky * kz * omc - kx * s,
                kz * kx * omc - ky * s,
                kz * ky * omc + kx * s,
                c + kz * kz * omc,
            ],
        })
    }

    /// Construct a [`PrincipalRotation`] from a rotation `axis` and angle
    /// `angle_rad` \[rad\], panicking on invalid input.
    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        Self::try_from_axis_angle(axis, angle_rad).expect("invalid PrincipalRotation axis/angle")
    }

    /// Construct a [`PrincipalRotation`] from a quaternion `[w, x, y, z]`
    /// (normalized automatically).
    pub fn try_from_quaternion(q: [f64; 4]) -> Result<Self, PrincipalRotationError> {
        if !q.iter().all(|v| v.is_finite()) {
            return Err(PrincipalRotationError::NonFinite);
        }
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        if n <= 1.0e-14 {
            return Err(PrincipalRotationError::DegenerateAxis);
        }
        let w = q[0] / n;
        let x = q[1] / n;
        let y = q[2] / n;
        let z = q[3] / n;
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let xz = x * z;
        let yz = y * z;
        let wx = w * x;
        let wy = w * y;
        let wz = w * z;
        Ok(Self {
            r: [
                1.0 - 2.0 * (yy + zz),
                2.0 * (xy - wz),
                2.0 * (xz + wy),
                2.0 * (xy + wz),
                1.0 - 2.0 * (xx + zz),
                2.0 * (yz - wx),
                2.0 * (xz - wy),
                2.0 * (yz + wx),
                1.0 - 2.0 * (xx + yy),
            ],
        })
    }

    /// Construct a [`PrincipalRotation`] from a quaternion `[w, x, y, z]`,
    /// panicking on invalid input.
    pub fn from_quaternion(q: [f64; 4]) -> Self {
        Self::try_from_quaternion(q).expect("invalid PrincipalRotation quaternion")
    }

    /// Rotation about the global x-axis by `angle_rad` \[rad\].
    #[inline]
    pub fn from_rot_x(angle_rad: f64) -> Self {
        assert!(angle_rad.is_finite(), "angle_rad must be finite");
        let (s, c) = angle_rad.sin_cos();
        Self {
            r: [1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c],
        }
    }

    /// Rotation about the global y-axis by `angle_rad` \[rad\].
    #[inline]
    pub fn from_rot_y(angle_rad: f64) -> Self {
        assert!(angle_rad.is_finite(), "angle_rad must be finite");
        let (s, c) = angle_rad.sin_cos();
        Self {
            r: [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c],
        }
    }

    /// Rotation about the global z-axis by `angle_rad` \[rad\].
    #[inline]
    pub fn from_rot_z(angle_rad: f64) -> Self {
        assert!(angle_rad.is_finite(), "angle_rad must be finite");
        let (s, c) = angle_rad.sin_cos();
        Self {
            r: [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Intrinsic ZYX (yaw-pitch-roll) Euler rotation `R = R_z(yaw) R_y(pitch) R_x(roll)`.
    #[inline]
    pub fn from_euler_zyx(yaw: f64, pitch: f64, roll: f64) -> Self {
        Self::from_rot_z(yaw)
            .compose(&Self::from_rot_y(pitch))
            .compose(&Self::from_rot_x(roll))
    }

    /// Return `true` if this rotation is the exact identity matrix.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.r == Self::IDENTITY.r
    }

    /// Return the row-major 3×3 rotation matrix `R`.
    #[inline]
    pub fn matrix(&self) -> [[f64; 3]; 3] {
        [
            [self.r[0], self.r[1], self.r[2]],
            [self.r[3], self.r[4], self.r[5]],
            [self.r[6], self.r[7], self.r[8]],
        ]
    }

    /// Return the flat row-major 9-element representation `[R_00, R_01, ..., R_22]`.
    #[inline]
    pub fn as_row_major(&self) -> [f64; 9] {
        self.r
    }

    /// Return principal axis `axis ∈ {0, 1, 2}` (column `axis` of `R`) in global
    /// coordinates.
    #[inline]
    pub fn axis(&self, axis: usize) -> Vec3 {
        assert!(axis < 3, "axis out of range: {axis} (expected 0, 1, or 2)");
        [self.r[axis], self.r[3 + axis], self.r[6 + axis]]
    }

    /// Return the inverse (transpose) rotation `R^T`.
    #[inline]
    pub fn transpose(&self) -> Self {
        let r = &self.r;
        Self {
            r: [r[0], r[3], r[6], r[1], r[4], r[7], r[2], r[5], r[8]],
        }
    }

    /// Compose two rotations: `R_self * R_rhs`.
    #[inline]
    pub fn compose(&self, rhs: &Self) -> Self {
        let a = &self.r;
        let b = &rhs.r;
        let mut c = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                c[3 * i + j] =
                    a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
            }
        }
        Self { r: c }
    }

    /// Transform a global vector into the local principal frame: `v_loc = R^T v`.
    #[inline]
    pub fn to_local(&self, v: Vec3) -> Vec3 {
        let r = &self.r;
        [
            r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
            r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
            r[2] * v[0] + r[5] * v[1] + r[8] * v[2],
        ]
    }

    /// Transform a local principal-frame vector into the global frame: `v_glob = R v_loc`.
    #[inline]
    pub fn to_global(&self, v_loc: Vec3) -> Vec3 {
        let r = &self.r;
        [
            r[0] * v_loc[0] + r[1] * v_loc[1] + r[2] * v_loc[2],
            r[3] * v_loc[0] + r[4] * v_loc[1] + r[5] * v_loc[2],
            r[6] * v_loc[0] + r[7] * v_loc[1] + r[8] * v_loc[2],
        ]
    }

    /// Rotate a principal-frame diagonal tensor `diag(d0, d1, d2)` into the
    /// global 3×3 symmetric tensor `T = R diag(d0, d1, d2) R^T`, returned in
    /// compact symmetric order `[T_xx, T_yy, T_zz, T_xy, T_xz, T_yz]`.
    #[inline]
    pub fn rotate_diag_tensor(&self, d: [f64; 3]) -> [f64; 6] {
        let r = &self.r;
        let t_xx = d[0] * r[0] * r[0] + d[1] * r[1] * r[1] + d[2] * r[2] * r[2];
        let t_yy = d[0] * r[3] * r[3] + d[1] * r[4] * r[4] + d[2] * r[5] * r[5];
        let t_zz = d[0] * r[6] * r[6] + d[1] * r[7] * r[7] + d[2] * r[8] * r[8];
        let t_xy = d[0] * r[0] * r[3] + d[1] * r[1] * r[4] + d[2] * r[2] * r[5];
        let t_xz = d[0] * r[0] * r[6] + d[1] * r[1] * r[7] + d[2] * r[2] * r[8];
        let t_yz = d[0] * r[3] * r[6] + d[1] * r[4] * r[7] + d[2] * r[5] * r[8];
        [t_xx, t_yy, t_zz, t_xy, t_xz, t_yz]
    }
}

/// Matrix-vector product `A v` for a 3×3 symmetric matrix stored in compact
/// order `[A_xx, A_yy, A_zz, A_xy, A_xz, A_yz]`.
#[inline]
pub(crate) fn sym3_matvec(a: [f64; 6], v: Vec3) -> Vec3 {
    [
        a[0] * v[0] + a[3] * v[1] + a[4] * v[2],
        a[3] * v[0] + a[1] * v[1] + a[5] * v[2],
        a[4] * v[0] + a[5] * v[1] + a[2] * v[2],
    ]
}

/// Solve `A x = b` for a 3×3 symmetric positive definite (SPD) matrix stored in
/// compact order `[A_xx, A_yy, A_zz, A_xy, A_xz, A_yz]` via closed-form
/// Cholesky factorization (`L L^T = A`), with a zero-overhead diagonal fast
/// path when off-diagonals are zero.
#[inline]
pub(crate) fn solve_spd_3x3(a: [f64; 6], b: Vec3) -> Vec3 {
    if a[3] == 0.0 && a[4] == 0.0 && a[5] == 0.0 {
        return [b[0] / a[0], b[1] / a[1], b[2] / a[2]];
    }
    let l00 = a[0].max(1.0e-30).sqrt();
    let inv_l00 = 1.0 / l00;
    let l10 = a[3] * inv_l00;
    let l20 = a[4] * inv_l00;

    let l11 = (a[1] - l10 * l10).max(1.0e-30).sqrt();
    let inv_l11 = 1.0 / l11;
    let l21 = (a[5] - l20 * l10) * inv_l11;

    let l22 = (a[2] - l20 * l20 - l21 * l21).max(1.0e-30).sqrt();
    let inv_l22 = 1.0 / l22;

    // Forward substitution: L y = b
    let y0 = b[0] * inv_l00;
    let y1 = (b[1] - l10 * y0) * inv_l11;
    let y2 = (b[2] - l20 * y0 - l21 * y1) * inv_l22;

    // Backward substitution: L^T x = y
    let x2 = y2 * inv_l22;
    let x1 = (y1 - l21 * x2) * inv_l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) * inv_l00;
    [x0, x1, x2]
}

/// Opt-in anisotropic permeability and Forchheimer tensor parameters, either
/// aligned to the global Cartesian `(x, y, z)` axes or rotated by an optional
/// local principal-axis frame [`PrincipalRotation`] (`R ∈ SO(3)`).
///
/// Stored behind an [`Arc`] inside [`PermeabilityLaw::Anisotropic`] so
/// `PermeabilityLaw` stays compact (`<= 32` bytes) and cloning shares immutable
/// parameters with zero heap duplication.
///
/// For relative velocity `r = u_g - u_s` and local-frame velocity
/// `r_loc = R^T r`, the bulk interphase drag force density is the gradient of
/// the strictly convex, frame-indifferent dissipation potential
/// `J(r) = (1/2) Σ_d β_{D,d} r_{loc,d}² + (1/3) (Σ_d b_d r_{loc,d}²)^(3/2)`
/// with `β_{D,d} = ε² μ / K_d`, `β_{I,d} = ε³ ρ β_{F,d}`, and
/// `b_d = β_{I,d}^(2/3)`:
///
/// ```text
///   f_d(r) = R [ (β_{D,i} + s b_i) r_{loc,i} ] = B_sec(r) r,
///   s = sqrt(Σ_k b_k r_{loc,k}²),
///   B_sec(r) = R diag(β_{D,i} + s b_i) R^T.
/// ```
///
/// Along any principal axis `e_i`, this reduces identically to the 1-D
/// Darcy–Forchheimer law `f_d · e_i = (β_{D,i} + β_{I,i} |r · e_i|) (r · e_i)`.
/// Setting equal values across all three axes recovers the corresponding
/// isotropic [`PermeabilityLaw`] identically for all 3-D velocities and
/// rotations.
#[derive(Clone, Debug, PartialEq)]
pub enum AnisotropicPermeability {
    /// Diagonal constant permeability `K = diag(K_x, K_y, K_z)` \[m²\] and
    /// Forchheimer inertial resistance `β_F = diag(β_F,x, β_F,y, β_F,z)` [m⁻¹].
    Constant {
        /// Per-axis intrinsic permeability `[K_x, K_y, K_z]` \[m²\] (each `> 0`).
        permeability: [f64; 3],
        /// Per-axis Forchheimer inertial resistance `[β_F,x, β_F,y, β_F,z]` [m⁻¹] (each `>= 0`).
        forchheimer: [f64; 3],
    },
    /// Diagonal Kozeny–Carman porosity-scaled Darcy–Forchheimer law around
    /// reference per-axis permeabilities `[K_ref,x, K_ref,y, K_ref,z]` and
    /// Forchheimer coefficients `[β_F,ref,x, β_F,ref,y, β_F,ref,z]` at `ε = ε_ref`.
    KozenyCarman {
        /// Per-axis reference permeability `[K_ref,x, K_ref,y, K_ref,z]` \[m²\] at `ε = ε_ref`.
        k_ref: [f64; 3],
        /// Reference void fraction `ε_ref ∈ (0, 1)`.
        eps_ref: f64,
        /// Per-axis reference Forchheimer coefficient `[β_F,ref,x, β_F,ref,y, β_F,ref,z]` [m⁻¹].
        forchheimer_ref: [f64; 3],
    },
    /// Per-axis piecewise-monotone `(φ -> K_d, β_{F,d})` lookup tables, one
    /// [`TabulatedPermeability`] per principal axis `[0, 1, 2]`.
    Tabulated([Arc<TabulatedPermeability>; 3]),
    /// Unified 2-D `(φ, d_f)` tabulated anisotropic closure (`diag(K_para, K_perp, K_perp)` and `diag(β_para, β_perp, β_perp)`).
    Tabulated2D {
        /// Shared 2-D closure bundle.
        bundle: Arc<PorousClosureBundle2D>,
        /// Nominal characteristic diameter `d_f` \[m\] (`> 0`).
        fiber_diameter: f64,
    },
    /// Rotated anisotropic permeability and Forchheimer tensor with local
    /// principal-axis frame `rotation` (`K_global = R diag(K_0, K_1, K_2) R^T`).
    ///
    /// Shares the underlying principal-axis law via [`Arc`] so curved or
    /// large-rotation porous bodies with spatially varying local frames avoid
    /// duplicating material tables or parameters.
    Rotated {
        /// Base principal-axis anisotropic permeability / Forchheimer law.
        base: Arc<AnisotropicPermeability>,
        /// Local-to-world orthonormal rotation `R ∈ SO(3)`.
        rotation: PrincipalRotation,
    },
}

impl AnisotropicPermeability {
    /// Return the underlying unrotated principal-axis law (peeling any
    /// [`Self::Rotated`] wrapper).
    #[inline]
    pub fn unrotated_base(&self) -> &Self {
        match self {
            Self::Rotated { base, .. } => base.unrotated_base(),
            other => other,
        }
    }

    /// Return the local-to-world principal-axis rotation if this law is wrapped
    /// in [`Self::Rotated`], composing nested rotations if present.
    #[inline]
    pub fn principal_rotation(&self) -> Option<PrincipalRotation> {
        match self {
            Self::Rotated { base, rotation } => match base.principal_rotation() {
                Some(inner) => Some(rotation.compose(&inner)),
                None => Some(*rotation),
            },
            _ => None,
        }
    }

    /// Evaluate principal-axis `([1/K_0, 1/K_1, 1/K_2], [β_{F,0}, β_{F,1}, β_{F,2}])`
    /// at clamped void fraction `eps` and solid fraction `phi = 1 - eps`.
    #[inline]
    pub(crate) fn eval_principal_inv_k_and_beta_f(&self, eps: f64, phi: f64) -> ([f64; 3], [f64; 3]) {
        match self.unrotated_base() {
            &Self::Constant {
                permeability,
                forchheimer,
            } => (
                [
                    1.0 / permeability[0],
                    1.0 / permeability[1],
                    1.0 / permeability[2],
                ],
                forchheimer,
            ),
            &Self::KozenyCarman {
                k_ref,
                eps_ref,
                forchheimer_ref,
            } => {
                let phi_ref = (1.0 - eps_ref).max(1e-12);
                let eps3 = eps * eps * eps;
                let eps_ref3 = eps_ref * eps_ref * eps_ref;
                let k_scale = (eps_ref3 / eps3) * (phi * phi) / (phi_ref * phi_ref);
                let bf_scale = (phi / phi_ref) * (eps_ref3 / eps3);
                (
                    [k_scale / k_ref[0], k_scale / k_ref[1], k_scale / k_ref[2]],
                    [
                        forchheimer_ref[0] * bf_scale,
                        forchheimer_ref[1] * bf_scale,
                        forchheimer_ref[2] * bf_scale,
                    ],
                )
            }
            Self::Tabulated(tables) => {
                let (ik0, bf0) = tables[0].inv_k_and_beta_f_at_phi(phi);
                let (ik1, bf1) = tables[1].inv_k_and_beta_f_at_phi(phi);
                let (ik2, bf2) = tables[2].inv_k_and_beta_f_at_phi(phi);
                ([ik0, ik1, ik2], [bf0, bf1, bf2])
            }
            Self::Tabulated2D {
                bundle,
                fiber_diameter,
            } => {
                let (k_para, k_perp) = bundle.eval_permeability(phi, *fiber_diameter);
                let (b_para, b_perp) = bundle.eval_forchheimer(phi, *fiber_diameter);
                (
                    [1.0 / k_para, 1.0 / k_perp, 1.0 / k_perp],
                    [b_para, b_perp, b_perp],
                )
            }
            Self::Rotated { .. } => unreachable!("unrotated_base peels Rotated"),
        }
    }

    /// Evaluate principal-axis `([1/K_0, 1/K_1, 1/K_2], [β_{F,0}, β_{F,1}, β_{F,2}])`
    /// using an explicit local diameter `d_f` \[m\] for 2-D tabulated closures.
    #[inline]
    pub(crate) fn eval_principal_inv_k_and_beta_f_with_df(
        &self,
        eps: f64,
        phi: f64,
        d_f: f64,
    ) -> ([f64; 3], [f64; 3]) {
        match self.unrotated_base() {
            Self::Tabulated2D { bundle, .. } => {
                let (k_para, k_perp) = bundle.eval_permeability(phi, d_f);
                let (b_para, b_perp) = bundle.eval_forchheimer(phi, d_f);
                (
                    [1.0 / k_para, 1.0 / k_perp, 1.0 / k_perp],
                    [b_para, b_perp, b_perp],
                )
            }
            _ => self.eval_principal_inv_k_and_beta_f(eps, phi),
        }
    }
}

/// Configuration for Klinkenberg (1941) gas-slip permeability enhancement with
/// an optional `C¹`-smooth ramp across the transitional solid-fraction layer
/// at porous–fluid interfaces:
///
/// ```text
///   K_app(φ, p) = K_∞(φ) * f_slip(φ, p),
///   f_slip(φ, p) = min(1 + w(φ) * b / max(p, p_floor), max_slip_factor),
/// ```
///
/// where `w(φ) = s² (3 - 2 s)` is the `C¹` cubic smoothstep on
/// `s = clamp((φ - phi_ramp_lo) / (phi_ramp_hi - phi_ramp_lo), 0, 1)`.
///
/// - Inside the bulk porous region (`φ >= phi_ramp_hi`), `w(φ) = 1` and the
///   exact Klinkenberg relation `K_app = K_∞ (1 + b / p)` is recovered.
/// - In the dilute outer transitional fringe (`φ <= phi_ramp_lo`), `w(φ) = 0`
///   and `f_slip = 1`, preventing abrupt ~100× permeability jumps across
///   partial-stencil porous–fluid shoulder cells at low pressure.
/// - When `phi_ramp_hi <= phi_ramp_lo`, the ramp reduces to a step indicator
///   (`w(φ) = 1` for `φ >= phi_ramp_hi`, `0` otherwise; set both to `0.0` for
///   an unramped Klinkenberg law everywhere).
///
/// Reference:
/// - L. J. Klinkenberg, *The Permeability of Porous Media to Liquids and Gases*,
///   API Drilling and Production Practice (1941), pp. 200–213.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KlinkenbergSlip {
    /// Klinkenberg slip pressure factor `b >= 0` \[Pa\].
    pub b_klinkenberg: f64,
    /// Lower solid-fraction ramp bound `φ_lo ∈ [0, 1]` where `w(φ) = 0`.
    pub phi_ramp_lo: f64,
    /// Upper solid-fraction ramp bound `φ_hi ∈ [φ_lo, 1]` where `w(φ) = 1`.
    pub phi_ramp_hi: f64,
    /// Strictly positive pressure floor `p_floor > 0` \[Pa\] preventing singular
    /// `1 / p` blow-up during low-pressure expansion transients.
    pub p_floor: f64,
    /// Upper cap on the slip multiplier `f_slip >= 1` (`f64::INFINITY` for
    /// uncapped).
    pub max_slip_factor: f64,
}

impl Default for KlinkenbergSlip {
    fn default() -> Self {
        Self {
            b_klinkenberg: 0.0,
            phi_ramp_lo: 0.0,
            phi_ramp_hi: 0.0,
            p_floor: 1.0e-2,
            max_slip_factor: f64::INFINITY,
        }
    }
}

impl KlinkenbergSlip {
    /// Construct an unramped Klinkenberg slip model `K_app = K_∞ (1 + b / max(p, 1e-2))`.
    #[inline]
    pub fn new(b_klinkenberg: f64) -> Self {
        assert!(
            b_klinkenberg >= 0.0 && b_klinkenberg.is_finite(),
            "b_klinkenberg must be finite and >= 0, got {b_klinkenberg}"
        );
        Self {
            b_klinkenberg,
            ..Self::default()
        }
    }

    /// Construct a Klinkenberg slip model whose slip weight `w(φ)` ramps
    /// `C¹`-smoothly from `0` at `φ <= phi_ramp_lo` to `1` at `φ >= phi_ramp_hi`.
    #[inline]
    pub fn with_solid_fraction_ramp(
        b_klinkenberg: f64,
        phi_ramp_lo: f64,
        phi_ramp_hi: f64,
    ) -> Self {
        assert!(
            b_klinkenberg >= 0.0 && b_klinkenberg.is_finite(),
            "b_klinkenberg must be finite and >= 0, got {b_klinkenberg}"
        );
        assert!(
            phi_ramp_lo.is_finite()
                && phi_ramp_hi.is_finite()
                && (0.0..=1.0).contains(&phi_ramp_lo)
                && (0.0..=1.0).contains(&phi_ramp_hi)
                && phi_ramp_lo <= phi_ramp_hi,
            "invalid solid-fraction ramp bounds: [{phi_ramp_lo}, {phi_ramp_hi}]"
        );
        Self {
            b_klinkenberg,
            phi_ramp_lo,
            phi_ramp_hi,
            ..Self::default()
        }
    }

    /// Override the positive pressure floor `p_floor > 0` \[Pa\].
    #[inline]
    pub fn with_pressure_floor(mut self, p_floor: f64) -> Self {
        assert!(
            p_floor > 0.0 && p_floor.is_finite(),
            "p_floor must be finite and > 0, got {p_floor}"
        );
        self.p_floor = p_floor;
        self
    }

    /// Override the upper cap `max_slip_factor >= 1` on `f_slip`.
    #[inline]
    pub fn with_max_slip_factor(mut self, max_slip_factor: f64) -> Self {
        assert!(
            max_slip_factor >= 1.0 && !max_slip_factor.is_nan(),
            "max_slip_factor must be >= 1, got {max_slip_factor}"
        );
        self.max_slip_factor = max_slip_factor;
        self
    }

    /// Evaluate the `C¹` cubic smoothstep solid-fraction ramp weight `w(φ) ∈ [0, 1]`.
    #[inline]
    pub fn ramp_weight(&self, phi: f64) -> f64 {
        let phi = phi.clamp(0.0, 1.0);
        let width = self.phi_ramp_hi - self.phi_ramp_lo;
        if width <= 0.0 {
            if phi >= self.phi_ramp_hi {
                1.0
            } else {
                0.0
            }
        } else {
            let s = ((phi - self.phi_ramp_lo) / width).clamp(0.0, 1.0);
            s * s * (3.0 - 2.0 * s)
        }
    }

    /// Evaluate the Klinkenberg permeability enhancement factor `f_slip(φ, p) >= 1`.
    #[inline]
    pub fn slip_factor(&self, phi: f64, pressure: f64) -> f64 {
        if self.b_klinkenberg <= 0.0 {
            return 1.0;
        }
        let w = self.ramp_weight(phi);
        if w <= 0.0 {
            return 1.0;
        }
        if pressure.is_infinite() && pressure.is_sign_positive() {
            return 1.0;
        }
        let p_floor = self.p_floor.max(1e-30);
        let p_eff = if pressure.is_finite() {
            pressure.max(p_floor)
        } else {
            p_floor
        };
        let f = 1.0 + w * (self.b_klinkenberg / p_eff);
        if self.max_slip_factor.is_finite() {
            f.min(self.max_slip_factor).max(1.0)
        } else {
            f.max(1.0)
        }
    }

    /// Evaluate apparent inverse permeability `1 / K_app = (1 / K_∞) / f_slip(φ, p)`.
    #[inline]
    pub fn apparent_inv_k(&self, inv_k_inf: f64, phi: f64, pressure: f64) -> f64 {
        inv_k_inf / self.slip_factor(phi, pressure)
    }

    /// Evaluate apparent permeability `K_app = K_∞ * f_slip(φ, p)`.
    #[inline]
    pub fn apparent_k(&self, k_inf: f64, phi: f64, pressure: f64) -> f64 {
        k_inf * self.slip_factor(phi, pressure)
    }

    /// Allocation-free SoA batch evaluation of `f_slip(1 - ε_i, p_i)`.
    pub fn eval_slip_factor_soa(&self, eps: &[f64], pressure: &[f64], out: &mut [f64]) {
        let n = eps.len();
        assert_eq!(pressure.len(), n, "pressure length mismatch");
        assert_eq!(out.len(), n, "out length mismatch");
        for i in 0..n {
            let phi = (1.0 - eps[i]).max(0.0);
            out[i] = self.slip_factor(phi, pressure[i]);
        }
    }
}

/// Wrapper pairing any continuum [`PermeabilityLaw`] with a [`KlinkenbergSlip`]
/// gas-slip factor `K_app(φ, p) = K_∞(φ) * f_slip(φ, p)`.
#[derive(Clone, Debug, PartialEq)]
pub struct KlinkenbergPermeability {
    /// Continuum (`p -> ∞`) base permeability / Forchheimer law.
    pub base: PermeabilityLaw,
    /// Klinkenberg slip parameters and transitional solid-fraction ramp.
    pub slip: KlinkenbergSlip,
}

/// Per-point porous permeability and Forchheimer resistance law.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum PermeabilityLaw {
    /// Zero drag (`1/K = 0`, `β_F = 0`).
    #[default]
    Zero,
    /// Constant permeability `K` \[m²\] and Forchheimer coefficient `β_F` [m⁻¹].
    Constant {
        /// Intrinsic permeability `K` \[m²\] (must be `> 0`).
        permeability: f64,
        /// Forchheimer inertial resistance coefficient `β_F` [m⁻¹] (`>= 0`).
        forchheimer: f64,
    },
    /// Kozeny–Carman porosity-scaled Darcy–Forchheimer law around a reference
    /// state `(K_ref, β_F,ref)` at void fraction `ε_ref`.
    KozenyCarman {
        /// Reference permeability `K_ref` \[m²\] at `ε = ε_ref`.
        k_ref: f64,
        /// Reference void fraction `ε_ref ∈ (0, 1)`.
        eps_ref: f64,
        /// Reference Forchheimer coefficient `β_F,ref` [m⁻¹] at `ε = ε_ref`.
        forchheimer_ref: f64,
    },
    /// Ergun (1952) packed-bed closure (150 / 1.75) for spheres of diameter `d` \[m\].
    Ergun {
        /// Characteristic particle/grain diameter `d` \[m\].
        diameter: f64,
    },
    /// MacDonald et al. (1979) packed-bed closure (180 / 1.8) for spheres of
    /// diameter `d` \[m\].
    MacDonald {
        /// Characteristic particle/grain diameter `d` \[m\].
        diameter: f64,
    },
    /// Davies (1952/1953) empirical permeability correlation for random fibrous
    /// porous media (`φ ∈ [0.006, 0.30]`), paired with Ward (1964) Forchheimer
    /// inertial resistance `β_F = c_F / √K`:
    ///
    /// ```text
    ///   1 / K(φ) = 64 φ^(3/2) (1 + 56 φ³) / d_f²
    ///   β_F(φ)   = c_F / √K(φ)
    /// ```
    ///
    /// References:
    /// - C. N. Davies, *The Separation of Airborne Dust and Particles*,
    ///   Proc. Inst. Mech. Eng., Section B, Vol. 1B, No. 5 (1952–1953), pp. 185–213.
    /// - J. C. Ward, *Turbulent Flow in Porous Media*,
    ///   J. Hydraulics Div. ASCE, Vol. 90, No. HY5 (1964), pp. 1–12.
    DaviesFibrous {
        /// Mean fiber diameter `d_f` \[m\].
        fiber_diameter: f64,
        /// Dimensionless Ward Forchheimer coefficient `c_F` (`>= 0`, e.g. `0.05–0.55`).
        forchheimer_cf: f64,
    },
    /// Generic piecewise-monotone `(φ -> K, β_F)` lookup table for non-Kozeny
    /// LBM or experimental permeability and Forchheimer curves.
    ///
    /// Stored behind an [`Arc`] so per-point storage and cloning share the flat
    /// SoA table with zero heap duplication and keep `PermeabilityLaw` compact.
    Tabulated(Arc<TabulatedPermeability>),
    /// Opt-in diagonal anisotropic tensor permeability and Forchheimer law.
    ///
    /// Stored behind an [`Arc`] so `PermeabilityLaw` remains `<= 32` bytes and
    /// cloning shares immutable tensor parameters with zero heap duplication.
    Anisotropic(Arc<AnisotropicPermeability>),
    /// Pressure-dependent Klinkenberg (1941) gas-slip wrapper around any
    /// continuum [`PermeabilityLaw`], with an optional `C¹`-smooth ramp across
    /// the transitional solid-fraction layer at porous–fluid interfaces.
    ///
    /// Stored behind an [`Arc`] so `PermeabilityLaw` remains compact and
    /// cloning shares immutable parameters with zero heap duplication.
    Klinkenberg(Arc<KlinkenbergPermeability>),
}

/// Convert per-axis inertial drag coefficients `β_{I,d} >= 0` into the symmetric
/// Forchheimer tensor weights `b_d = β_{I,d}^(2/3)`.
#[inline]
pub(crate) fn anisotropic_forchheimer_b(bi: [f64; 3]) -> [f64; 3] {
    let c0 = bi[0].max(0.0).cbrt();
    let c1 = bi[1].max(0.0).cbrt();
    let c2 = bi[2].max(0.0).cbrt();
    [c0 * c0, c1 * c1, c2 * c2]
}

/// Compute per-axis secant drag coefficients `[β_x, β_y, β_z]` from diagonal
/// Darcy coefficients `bd` and inertial coefficients `bi` at relative velocity `r`.
///
/// Uses the exact isotropic expression when `bi[0] == bi[1] == bi[2]` so scalar
/// parity holds without `cbrt` rounding.
#[inline]
pub(crate) fn anisotropic_beta_sec(bd: [f64; 3], bi: [f64; 3], r: Vec3) -> [f64; 3] {
    if bi[0] <= 0.0 && bi[1] <= 0.0 && bi[2] <= 0.0 {
        return bd;
    }
    if bi[0] == bi[1] && bi[1] == bi[2] {
        let speed = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let add = bi[0] * speed;
        return [bd[0] + add, bd[1] + add, bd[2] + add];
    }
    let b = anisotropic_forchheimer_b(bi);
    let s = (b[0] * r[0] * r[0] + b[1] * r[1] * r[1] + b[2] * r[2] * r[2]).sqrt();
    [bd[0] + s * b[0], bd[1] + s * b[1], bd[2] + s * b[2]]
}

impl PermeabilityLaw {
    /// Construct a [`PermeabilityLaw::Tabulated`] variant using the default
    /// [`TabulatedInterpolation::MonotoneCubicLog`] mode, panicking on invalid
    /// table input.
    pub fn tabulated(phi: Vec<f64>, permeability: Vec<f64>, forchheimer: Vec<f64>) -> Self {
        Self::Tabulated(Arc::new(TabulatedPermeability::new(
            phi,
            permeability,
            forchheimer,
        )))
    }

    /// Fallible constructor for [`PermeabilityLaw::Tabulated`] using the
    /// default [`TabulatedInterpolation::MonotoneCubicLog`] mode.
    pub fn try_tabulated(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
    ) -> Result<Self, TabulatedPermeabilityError> {
        Ok(Self::Tabulated(Arc::new(TabulatedPermeability::try_new(
            phi,
            permeability,
            forchheimer,
        )?)))
    }

    /// Construct a [`PermeabilityLaw::Tabulated`] variant with an explicit
    /// [`TabulatedInterpolation`] mode, panicking on invalid table input.
    pub fn tabulated_with_mode(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
        mode: TabulatedInterpolation,
    ) -> Self {
        Self::Tabulated(Arc::new(TabulatedPermeability::new_with_mode(
            phi,
            permeability,
            forchheimer,
            mode,
        )))
    }

    /// Fallible constructor for [`PermeabilityLaw::Tabulated`] with an explicit
    /// [`TabulatedInterpolation`] mode.
    pub fn try_tabulated_with_mode(
        phi: Vec<f64>,
        permeability: Vec<f64>,
        forchheimer: Vec<f64>,
        mode: TabulatedInterpolation,
    ) -> Result<Self, TabulatedPermeabilityError> {
        Ok(Self::Tabulated(Arc::new(
            TabulatedPermeability::try_new_with_mode(phi, permeability, forchheimer, mode)?,
        )))
    }

    /// Construct an opt-in diagonal anisotropic constant permeability law.
    #[inline]
    pub fn anisotropic_constant(permeability: [f64; 3], forchheimer: [f64; 3]) -> Self {
        Self::Anisotropic(Arc::new(AnisotropicPermeability::Constant {
            permeability,
            forchheimer,
        }))
    }

    /// Construct an opt-in diagonal anisotropic Kozeny–Carman permeability law.
    #[inline]
    pub fn anisotropic_kozeny_carman(
        k_ref: [f64; 3],
        eps_ref: f64,
        forchheimer_ref: [f64; 3],
    ) -> Self {
        Self::Anisotropic(Arc::new(AnisotropicPermeability::KozenyCarman {
            k_ref,
            eps_ref,
            forchheimer_ref,
        }))
    }

    /// Construct an opt-in diagonal anisotropic tabulated permeability law from
    /// per-axis tables `[x, y, z]`.
    #[inline]
    pub fn anisotropic_tabulated(tables: [Arc<TabulatedPermeability>; 3]) -> Self {
        Self::Anisotropic(Arc::new(AnisotropicPermeability::Tabulated(tables)))
    }

    /// Construct an anisotropic 2-D `(φ, d_f)` tabulated permeability law from a [`PorousClosureBundle2D`].
    ///
    /// # Panics
    /// Panics if `fiber_diameter` is non-finite or `<= 0`.
    #[inline]
    pub fn from_closure_bundle_2d(
        bundle: Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
    ) -> Self {
        assert!(
            fiber_diameter.is_finite() && fiber_diameter > 0.0,
            "fiber_diameter must be finite and > 0"
        );
        Self::Anisotropic(Arc::new(AnisotropicPermeability::Tabulated2D {
            bundle,
            fiber_diameter,
        }))
    }

    /// Construct a rotated anisotropic 2-D `(φ, d_f)` tabulated permeability law from a [`PorousClosureBundle2D`].
    #[inline]
    pub fn from_closure_bundle_2d_rotated(
        bundle: Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
        rotation: PrincipalRotation,
    ) -> Self {
        Self::from_closure_bundle_2d(bundle, fiber_diameter).with_principal_rotation(rotation)
    }

    /// Construct a rotated anisotropic constant permeability law with local
    /// principal-axis frame `rotation` (`K = R diag(K_0, K_1, K_2) R^T`).
    #[inline]
    pub fn anisotropic_constant_rotated(
        permeability: [f64; 3],
        forchheimer: [f64; 3],
        rotation: PrincipalRotation,
    ) -> Self {
        Self::anisotropic_constant(permeability, forchheimer).with_principal_rotation(rotation)
    }

    /// Construct a rotated anisotropic Kozeny–Carman permeability law with
    /// local principal-axis frame `rotation`.
    #[inline]
    pub fn anisotropic_kozeny_carman_rotated(
        k_ref: [f64; 3],
        eps_ref: f64,
        forchheimer_ref: [f64; 3],
        rotation: PrincipalRotation,
    ) -> Self {
        Self::anisotropic_kozeny_carman(k_ref, eps_ref, forchheimer_ref)
            .with_principal_rotation(rotation)
    }

    /// Construct a rotated anisotropic tabulated permeability law with local
    /// principal-axis frame `rotation`.
    #[inline]
    pub fn anisotropic_tabulated_rotated(
        tables: [Arc<TabulatedPermeability>; 3],
        rotation: PrincipalRotation,
    ) -> Self {
        Self::anisotropic_tabulated(tables).with_principal_rotation(rotation)
    }

    /// Attach or replace a [`KlinkenbergSlip`] gas-slip wrapper on this
    /// permeability law.
    ///
    /// - Returns `Self::Zero` unchanged.
    /// - If `slip.b_klinkenberg <= 0.0`, strips any existing Klinkenberg wrapper
    ///   and returns the continuum base law directly (zero overhead).
    #[inline]
    pub fn with_klinkenberg(self, slip: KlinkenbergSlip) -> Self {
        let base = match self {
            Self::Klinkenberg(k) => k.base.clone(),
            other => other,
        };
        if matches!(base, Self::Zero) || slip.b_klinkenberg <= 0.0 {
            return base;
        }
        Self::Klinkenberg(Arc::new(KlinkenbergPermeability { base, slip }))
    }

    /// Return the attached [`KlinkenbergSlip`] parameters if this law is
    /// pressure-dependent via Klinkenberg slip.
    #[inline]
    pub fn klinkenberg_slip(&self) -> Option<KlinkenbergSlip> {
        match self {
            Self::Klinkenberg(k) => Some(k.slip),
            _ => None,
        }
    }

    /// Return `true` if this law depends on local gas pressure (e.g.
    /// [`Self::Klinkenberg`]).
    #[inline]
    pub fn has_pressure_dependence(&self) -> bool {
        matches!(self, Self::Klinkenberg(k) if k.slip.b_klinkenberg > 0.0)
    }

    /// Borrow the underlying continuum base law with any [`Self::Klinkenberg`]
    /// wrapper peeled off.
    #[inline]
    pub fn base_without_klinkenberg(&self) -> &Self {
        match self {
            Self::Klinkenberg(k) => k.base.base_without_klinkenberg(),
            other => other,
        }
    }

    /// Attach or replace the local principal-axis rotation `R ∈ SO(3)` on an
    /// anisotropic permeability law.
    ///
    /// - For [`Self::Anisotropic`], wraps the underlying base law with
    ///   `rotation` (sharing the base law via [`Arc`]). If `rotation` is the
    ///   exact identity, returns the unrotated base law so axis-aligned fast
    ///   paths incur zero overhead.
    /// - For [`Self::Klinkenberg`], applies `rotation` to the wrapped base law
    ///   while preserving the [`KlinkenbergSlip`] wrapper.
    /// - For isotropic laws, returns `self` unchanged (isotropic tensors are
    ///   rotationally invariant).
    #[inline]
    pub fn with_principal_rotation(self, rotation: PrincipalRotation) -> Self {
        match self {
            Self::Klinkenberg(k) => {
                let slip = k.slip;
                let base = k.base.clone().with_principal_rotation(rotation);
                Self::Klinkenberg(Arc::new(KlinkenbergPermeability { base, slip }))
            }
            Self::Anisotropic(aniso) => {
                let base = match aniso.as_ref() {
                    AnisotropicPermeability::Rotated { base, .. } => Arc::clone(base),
                    _ => aniso,
                };
                if rotation.is_identity() {
                    Self::Anisotropic(base)
                } else {
                    Self::Anisotropic(Arc::new(AnisotropicPermeability::Rotated {
                        base,
                        rotation,
                    }))
                }
            }
            isotropic => isotropic,
        }
    }

    /// Return the optional local principal-axis rotation `R ∈ SO(3)` if this
    /// law is a rotated [`Self::Anisotropic`] tensor.
    #[inline]
    pub fn principal_rotation(&self) -> Option<PrincipalRotation> {
        match self {
            Self::Klinkenberg(k) => k.base.principal_rotation(),
            Self::Anisotropic(aniso) => aniso.principal_rotation(),
            _ => None,
        }
    }

    /// Return `true` if this law has a non-identity local principal-axis
    /// rotation.
    #[inline]
    pub fn has_rotation(&self) -> bool {
        self.principal_rotation().is_some_and(|r| !r.is_identity())
    }

    /// Return `true` if this law uses an anisotropic permeability / Forchheimer
    /// tensor (axis-aligned or rotated).
    #[inline]
    pub fn is_anisotropic(&self) -> bool {
        match self {
            Self::Klinkenberg(k) => k.base.is_anisotropic(),
            Self::Anisotropic(_) => true,
            _ => false,
        }
    }

    /// Evaluate principal-axis `([1/K_0, 1/K_1, 1/K_2], [β_{F,0}, β_{F,1}, β_{F,2}])`
    /// at local gas void fraction `ε` with zero heap allocations.
    #[inline]
    pub fn inv_k_and_beta_f_tensor(&self, eps: f64) -> ([f64; 3], [f64; 3]) {
        let eps = eps.clamp(1e-6, 1.0);
        let phi = (1.0 - eps).max(0.0);
        match self {
            Self::Klinkenberg(k) => k.base.inv_k_and_beta_f_tensor(eps),
            Self::Anisotropic(aniso) => aniso.eval_principal_inv_k_and_beta_f(eps, phi),
            _ => {
                let (ik, bf) = self.inv_k_and_beta_f(eps);
                ([ik, ik, ik], [bf, bf, bf])
            }
        }
    }

    /// Evaluate principal-axis `([1/K_0, 1/K_1, 1/K_2], [β_{F,0}, β_{F,1}, β_{F,2}])`
    /// at `(ε, d_f)` for 2-D tabulated closures (identical to [`Self::inv_k_and_beta_f_tensor`] for 1-D laws).
    #[inline]
    pub fn inv_k_and_beta_f_tensor_with_df(&self, eps: f64, d_f: f64) -> ([f64; 3], [f64; 3]) {
        let eps = eps.clamp(1e-6, 1.0);
        let phi = (1.0 - eps).max(0.0);
        match self {
            Self::Klinkenberg(k) => k.base.inv_k_and_beta_f_tensor_with_df(eps, d_f),
            Self::Anisotropic(aniso) => aniso.eval_principal_inv_k_and_beta_f_with_df(eps, phi, d_f),
            _ => self.inv_k_and_beta_f_tensor(eps),
        }
    }

    /// Evaluate principal-axis `([1/K_app,0, 1/K_app,1, 1/K_app,2], [β_{F,0}, β_{F,1}, β_{F,2}])`
    /// at local gas void fraction `ε` and static gas pressure `pressure` \[Pa\].
    ///
    /// For non-Klinkenberg laws, reduces identically to [`Self::inv_k_and_beta_f_tensor`].
    #[inline]
    pub fn inv_k_and_beta_f_tensor_at_pressure(
        &self,
        eps: f64,
        pressure: f64,
    ) -> ([f64; 3], [f64; 3]) {
        match self {
            Self::Klinkenberg(k) => {
                let eps_c = eps.clamp(1e-6, 1.0);
                let phi = (1.0 - eps_c).max(0.0);
                let inv_slip = 1.0 / k.slip.slip_factor(phi, pressure);
                let (ik, bf) = k.base.inv_k_and_beta_f_tensor_at_pressure(eps_c, pressure);
                ([ik[0] * inv_slip, ik[1] * inv_slip, ik[2] * inv_slip], bf)
            }
            _ => self.inv_k_and_beta_f_tensor(eps),
        }
    }

    /// Evaluate scalar `(1 / K_app, β_F)` at local gas void fraction `ε` and
    /// static gas pressure `pressure` \[Pa\].
    ///
    /// For non-Klinkenberg laws, reduces identically to [`Self::inv_k_and_beta_f`].
    #[inline]
    pub fn inv_k_and_beta_f_at_pressure(&self, eps: f64, pressure: f64) -> (f64, f64) {
        match self {
            Self::Klinkenberg(k) => {
                let eps_c = eps.clamp(1e-6, 1.0);
                let phi = (1.0 - eps_c).max(0.0);
                let (ik, bf) = k.base.inv_k_and_beta_f_at_pressure(eps_c, pressure);
                (k.slip.apparent_inv_k(ik, phi, pressure), bf)
            }
            _ => self.inv_k_and_beta_f(eps),
        }
    }

    /// Evaluate the global 3×3 symmetric inverse permeability tensor
    /// `K^{-1} = R diag(1/K_0, 1/K_1, 1/K_2) R^T` [m⁻²] at void fraction `ε`,
    /// returned in compact symmetric order `[xx, yy, zz, xy, xz, yz]`.
    #[inline]
    pub fn inv_k_tensor_global(&self, eps: f64) -> [f64; 6] {
        let (inv_k, _) = self.inv_k_and_beta_f_tensor(eps);
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => rot.rotate_diag_tensor(inv_k),
            _ => [inv_k[0], inv_k[1], inv_k[2], 0.0, 0.0, 0.0],
        }
    }

    /// Evaluate the global 3×3 symmetric permeability tensor
    /// `K = R diag(K_0, K_1, K_2) R^T` \[m²\] at void fraction `ε`, returned in
    /// compact symmetric order `[xx, yy, zz, xy, xz, yz]`.
    #[inline]
    pub fn k_tensor_global(&self, eps: f64) -> [f64; 6] {
        let (inv_k, _) = self.inv_k_and_beta_f_tensor(eps);
        let k = [1.0 / inv_k[0], 1.0 / inv_k[1], 1.0 / inv_k[2]];
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => rot.rotate_diag_tensor(k),
            _ => [k[0], k[1], k[2], 0.0, 0.0, 0.0],
        }
    }

    /// Evaluate `(1 / K_d, β_{F,d})` for principal axis `axis ∈ {0, 1, 2}`
    /// (`x = 0, y = 1, z = 2`) at local gas void fraction `ε`.
    #[inline]
    pub fn inv_k_and_beta_f_axis(&self, eps: f64, axis: usize) -> (f64, f64) {
        assert!(axis < 3, "axis out of range: {axis} (expected 0, 1, or 2)");
        let (inv_k, beta_f) = self.inv_k_and_beta_f_tensor(eps);
        (inv_k[axis], beta_f[axis])
    }

    /// Evaluate scalar `(1 / K, β_F)` at local gas void fraction `ε`.
    ///
    /// For anisotropic tensor variants, returns the conservative stiffest-axis
    /// pair `(max_d(1/K_d), max_d(β_{F,d}))`. Use [`Self::inv_k_and_beta_f_tensor`]
    /// or [`Self::inv_k_and_beta_f_axis`] for per-axis values.
    #[inline]
    pub fn inv_k_and_beta_f(&self, eps: f64) -> (f64, f64) {
        let eps = eps.clamp(1e-6, 1.0);
        let phi = (1.0 - eps).max(0.0);
        match self {
            Self::Zero => (0.0, 0.0),
            &Self::Constant {
                permeability,
                forchheimer,
            } => (1.0 / permeability, forchheimer),
            &Self::KozenyCarman {
                k_ref,
                eps_ref,
                forchheimer_ref,
            } => {
                let phi_ref = (1.0 - eps_ref).max(1e-12);
                let eps3 = eps * eps * eps;
                let eps_ref3 = eps_ref * eps_ref * eps_ref;
                let inv_k = (1.0 / k_ref) * (eps_ref3 / eps3) * (phi * phi) / (phi_ref * phi_ref);
                let beta_f = forchheimer_ref * (phi / phi_ref) * (eps_ref3 / eps3);
                (inv_k, beta_f)
            }
            &Self::Ergun { diameter } => {
                let eps3 = eps * eps * eps;
                let inv_k = 150.0 * phi * phi / (eps3 * diameter * diameter);
                let beta_f = 1.75 * phi / (eps3 * diameter);
                (inv_k, beta_f)
            }
            &Self::MacDonald { diameter } => {
                let eps3 = eps * eps * eps;
                let inv_k = 180.0 * phi * phi / (eps3 * diameter * diameter);
                let beta_f = 1.8 * phi / (eps3 * diameter);
                (inv_k, beta_f)
            }
            &Self::DaviesFibrous {
                fiber_diameter,
                forchheimer_cf,
            } => {
                let phi15 = phi * phi.sqrt();
                let phi3 = phi * phi * phi;
                let inv_k = 64.0 * phi15 * (1.0 + 56.0 * phi3) / (fiber_diameter * fiber_diameter);
                let beta_f = forchheimer_cf * inv_k.sqrt();
                (inv_k, beta_f)
            }
            Self::Tabulated(table) => table.inv_k_and_beta_f_at_phi(phi),
            Self::Anisotropic(_) => {
                let (ik, bf) = self.inv_k_and_beta_f_tensor(eps);
                (ik[0].max(ik[1]).max(ik[2]), bf[0].max(bf[1]).max(bf[2]))
            }
            Self::Klinkenberg(k) => k.base.inv_k_and_beta_f(eps),
        }
    }

    /// Allocation-free SoA batch evaluation of per-axis `(1/K_d, β_{F,d})` over
    /// a slice of local void fractions `eps`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_inv_k_and_beta_f_tensor_soa(
        &self,
        eps: &[f64],
        out_inv_k_x: &mut [f64],
        out_inv_k_y: &mut [f64],
        out_inv_k_z: &mut [f64],
        out_beta_f_x: &mut [f64],
        out_beta_f_y: &mut [f64],
        out_beta_f_z: &mut [f64],
    ) {
        let n = eps.len();
        assert_eq!(out_inv_k_x.len(), n, "out_inv_k_x length mismatch");
        assert_eq!(out_inv_k_y.len(), n, "out_inv_k_y length mismatch");
        assert_eq!(out_inv_k_z.len(), n, "out_inv_k_z length mismatch");
        assert_eq!(out_beta_f_x.len(), n, "out_beta_f_x length mismatch");
        assert_eq!(out_beta_f_y.len(), n, "out_beta_f_y length mismatch");
        assert_eq!(out_beta_f_z.len(), n, "out_beta_f_z length mismatch");
        for i in 0..n {
            let (ik, bf) = self.inv_k_and_beta_f_tensor(eps[i]);
            out_inv_k_x[i] = ik[0];
            out_inv_k_y[i] = ik[1];
            out_inv_k_z[i] = ik[2];
            out_beta_f_x[i] = bf[0];
            out_beta_f_y[i] = bf[1];
            out_beta_f_z[i] = bf[2];
        }
    }

    /// Allocation-free SoA batch evaluation of the global 3×3 symmetric inverse
    /// permeability tensor `K^{-1} = R diag(1/K_0, 1/K_1, 1/K_2) R^T` over a
    /// slice of local void fractions `eps`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_inv_k_tensor_global_soa(
        &self,
        eps: &[f64],
        out_xx: &mut [f64],
        out_yy: &mut [f64],
        out_zz: &mut [f64],
        out_xy: &mut [f64],
        out_xz: &mut [f64],
        out_yz: &mut [f64],
    ) {
        let n = eps.len();
        assert_eq!(out_xx.len(), n, "out_xx length mismatch");
        assert_eq!(out_yy.len(), n, "out_yy length mismatch");
        assert_eq!(out_zz.len(), n, "out_zz length mismatch");
        assert_eq!(out_xy.len(), n, "out_xy length mismatch");
        assert_eq!(out_xz.len(), n, "out_xz length mismatch");
        assert_eq!(out_yz.len(), n, "out_yz length mismatch");
        for i in 0..n {
            let t = self.inv_k_tensor_global(eps[i]);
            out_xx[i] = t[0];
            out_yy[i] = t[1];
            out_zz[i] = t[2];
            out_xy[i] = t[3];
            out_xz[i] = t[4];
            out_yz[i] = t[5];
        }
    }

    /// Allocation-free SoA batch evaluation of `(1 / K, β_F)` over a slice of
    /// local void fractions `eps`.
    pub fn eval_inv_k_and_beta_f_soa(
        &self,
        eps: &[f64],
        out_inv_k: &mut [f64],
        out_beta_f: &mut [f64],
    ) {
        if let Self::Tabulated(table) = self {
            table.eval_inv_k_and_beta_f_soa(eps, out_inv_k, out_beta_f);
            return;
        }
        assert_eq!(eps.len(), out_inv_k.len(), "out_inv_k length mismatch");
        assert_eq!(eps.len(), out_beta_f.len(), "out_beta_f length mismatch");
        for i in 0..eps.len() {
            let (ik, bf) = self.inv_k_and_beta_f(eps[i]);
            out_inv_k[i] = ik;
            out_beta_f[i] = bf;
        }
    }

    /// Interphase momentum-exchange coefficient `β_DF` [kg/(m³·s)] at local
    /// static gas pressure `pressure` \[Pa\] such that `f_d = β_DF (u_g - u_s)`.
    ///
    /// Reduces identically to [`Self::beta_df`] for non-Klinkenberg laws.
    #[inline]
    pub fn beta_df_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        rel_speed: f64,
    ) -> f64 {
        let eps = eps.clamp(1e-6, 1.0);
        let (inv_k, beta_f) = self.inv_k_and_beta_f_at_pressure(eps, pressure);
        let eps2 = eps * eps;
        eps2 * mu * inv_k + eps2 * eps * rho * beta_f * rel_speed
    }

    /// Principal-axis secant interphase momentum-exchange coefficients
    /// `[β_0, β_1, β_2]` [kg/(m³·s)] at local static gas pressure `pressure`
    /// [Pa] and local-frame relative velocity `u_rel_local`.
    #[inline]
    pub(crate) fn beta_df_principal_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        u_rel_local: Vec3,
    ) -> [f64; 3] {
        if !self.has_pressure_dependence() {
            return self.beta_df_principal(eps, rho, mu, u_rel_local);
        }
        if !self.is_anisotropic() {
            let speed = (u_rel_local[0] * u_rel_local[0]
                + u_rel_local[1] * u_rel_local[1]
                + u_rel_local[2] * u_rel_local[2])
                .sqrt();
            let b = self.beta_df_at_pressure(eps, rho, pressure, mu, speed);
            return [b, b, b];
        }
        let eps = eps.clamp(1e-6, 1.0);
        let (inv_k, beta_f) = self.inv_k_and_beta_f_tensor_at_pressure(eps, pressure);
        let eps2 = eps * eps;
        let eps3_rho = eps2 * eps * rho;
        let bd = [
            eps2 * mu * inv_k[0],
            eps2 * mu * inv_k[1],
            eps2 * mu * inv_k[2],
        ];
        let bi = [
            eps3_rho * beta_f[0],
            eps3_rho * beta_f[1],
            eps3_rho * beta_f[2],
        ];
        anisotropic_beta_sec(bd, bi, u_rel_local)
    }

    /// Principal-axis secant interphase momentum-exchange coefficients
    /// `[β_0, β_1, β_2]` [kg/(m³·s)] at local static gas pressure `pressure` \[Pa\].
    #[inline]
    pub fn beta_df_tensor_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        u_rel: Vec3,
    ) -> [f64; 3] {
        let u_loc = match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => rot.to_local(u_rel),
            _ => u_rel,
        };
        self.beta_df_principal_at_pressure(eps, rho, pressure, mu, u_loc)
    }

    /// Global 3×3 symmetric secant drag tensor
    /// `B_sec(u_rel) = R diag(β_0, β_1, β_2) R^T` [kg/(m³·s)] at local static
    /// gas pressure `pressure` \[Pa\] in compact symmetric order
    /// `[xx, yy, zz, xy, xz, yz]`.
    #[inline]
    pub fn beta_df_tensor_global_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        u_rel: Vec3,
    ) -> [f64; 6] {
        if !self.has_pressure_dependence() {
            return self.beta_df_tensor_global(eps, rho, mu, u_rel);
        }
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let beta_loc = self.beta_df_principal_at_pressure(eps, rho, pressure, mu, u_loc);
                rot.rotate_diag_tensor(beta_loc)
            }
            _ => {
                let beta = self.beta_df_principal_at_pressure(eps, rho, pressure, mu, u_rel);
                [beta[0], beta[1], beta[2], 0.0, 0.0, 0.0]
            }
        }
    }

    /// Global 3×3 symmetric tangent drag conductance tensor
    /// `B_tan(u_rel) = R diag(β_{D,d} + 2 s b_d) R^T` [kg/(m³·s)] at local
    /// static gas pressure `pressure` \[Pa\] in compact symmetric order
    /// `[xx, yy, zz, xy, xz, yz]`.
    #[inline]
    pub fn beta_df_tangent_tensor_global_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        u_rel: Vec3,
    ) -> [f64; 6] {
        if !self.has_pressure_dependence() {
            return self.beta_df_tangent_tensor_global(eps, rho, mu, u_rel);
        }
        let eps = eps.clamp(1e-6, 1.0);
        let eps2 = eps * eps;
        if !self.is_anisotropic() {
            let speed = (u_rel[0] * u_rel[0] + u_rel[1] * u_rel[1] + u_rel[2] * u_rel[2]).sqrt();
            let (inv_k, beta_f) = self.inv_k_and_beta_f_at_pressure(eps, pressure);
            let beta_tan = eps2 * mu * inv_k + 2.0 * eps2 * eps * rho * beta_f * speed;
            return [beta_tan, beta_tan, beta_tan, 0.0, 0.0, 0.0];
        }
        let (inv_k, beta_f) = self.inv_k_and_beta_f_tensor_at_pressure(eps, pressure);
        let eps3_rho = eps2 * eps * rho;
        let bd = [
            eps2 * mu * inv_k[0],
            eps2 * mu * inv_k[1],
            eps2 * mu * inv_k[2],
        ];
        let bi = [
            eps3_rho * beta_f[0],
            eps3_rho * beta_f[1],
            eps3_rho * beta_f[2],
        ];
        let b_forch = anisotropic_forchheimer_b(bi);
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let s = (b_forch[0] * u_loc[0] * u_loc[0]
                    + b_forch[1] * u_loc[1] * u_loc[1]
                    + b_forch[2] * u_loc[2] * u_loc[2])
                    .sqrt();
                let beta_loc = [
                    bd[0] + 2.0 * s * b_forch[0],
                    bd[1] + 2.0 * s * b_forch[1],
                    bd[2] + 2.0 * s * b_forch[2],
                ];
                rot.rotate_diag_tensor(beta_loc)
            }
            _ => {
                let s = (b_forch[0] * u_rel[0] * u_rel[0]
                    + b_forch[1] * u_rel[1] * u_rel[1]
                    + b_forch[2] * u_rel[2] * u_rel[2])
                    .sqrt();
                [
                    bd[0] + 2.0 * s * b_forch[0],
                    bd[1] + 2.0 * s * b_forch[1],
                    bd[2] + 2.0 * s * b_forch[2],
                    0.0,
                    0.0,
                    0.0,
                ]
            }
        }
    }

    /// Bulk interphase drag force density `f_d` [N/m³] at local static gas
    /// pressure `pressure` \[Pa\] for global relative velocity `u_rel = u_g - u_s`.
    #[inline]
    pub fn drag_force_density_at_pressure(
        &self,
        eps: f64,
        rho: f64,
        pressure: f64,
        mu: f64,
        u_rel: Vec3,
    ) -> Vec3 {
        if !self.has_pressure_dependence() {
            return self.drag_force_density(eps, rho, mu, u_rel);
        }
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let beta_loc = self.beta_df_principal_at_pressure(eps, rho, pressure, mu, u_loc);
                rot.to_global([
                    beta_loc[0] * u_loc[0],
                    beta_loc[1] * u_loc[1],
                    beta_loc[2] * u_loc[2],
                ])
            }
            _ => {
                let beta = self.beta_df_principal_at_pressure(eps, rho, pressure, mu, u_rel);
                [beta[0] * u_rel[0], beta[1] * u_rel[1], beta[2] * u_rel[2]]
            }
        }
    }

    /// Interphase momentum-exchange coefficient `β_DF` [kg/(m³·s)] such that
    /// `f_d = β_DF (u_g - u_s)`.
    #[inline]
    pub fn beta_df(&self, eps: f64, rho: f64, mu: f64, rel_speed: f64) -> f64 {
        let eps = eps.clamp(1e-6, 1.0);
        let (inv_k, beta_f) = self.inv_k_and_beta_f(eps);
        let eps2 = eps * eps;
        eps2 * mu * inv_k + eps2 * eps * rho * beta_f * rel_speed
    }

    /// Principal-axis secant interphase momentum-exchange coefficients
    /// `[β_0, β_1, β_2]` [kg/(m³·s)] evaluated at local-frame relative velocity
    /// `u_rel_local`.
    #[inline]
    pub(crate) fn beta_df_principal(
        &self,
        eps: f64,
        rho: f64,
        mu: f64,
        u_rel_local: Vec3,
    ) -> [f64; 3] {
        if !self.is_anisotropic() {
            let speed = (u_rel_local[0] * u_rel_local[0]
                + u_rel_local[1] * u_rel_local[1]
                + u_rel_local[2] * u_rel_local[2])
                .sqrt();
            let b = self.beta_df(eps, rho, mu, speed);
            return [b, b, b];
        }
        let eps = eps.clamp(1e-6, 1.0);
        let (inv_k, beta_f) = self.inv_k_and_beta_f_tensor(eps);
        let eps2 = eps * eps;
        let eps3_rho = eps2 * eps * rho;
        let bd = [
            eps2 * mu * inv_k[0],
            eps2 * mu * inv_k[1],
            eps2 * mu * inv_k[2],
        ];
        let bi = [
            eps3_rho * beta_f[0],
            eps3_rho * beta_f[1],
            eps3_rho * beta_f[2],
        ];
        anisotropic_beta_sec(bd, bi, u_rel_local)
    }

    /// Principal-axis secant interphase momentum-exchange coefficients
    /// `[β_0, β_1, β_2]` [kg/(m³·s)] for global relative velocity
    /// `u_rel = u_g - u_s`.
    ///
    /// For axis-aligned laws, `f_{d,i} = β_i u_{rel,i}`. For rotated laws,
    /// `u_rel` is first projected into the local principal frame (`R^T u_rel`)
    /// so `f_d = R diag(β) R^T u_rel`; use [`Self::beta_df_tensor_global`] for
    /// the full 3×3 symmetric global secant tensor.
    ///
    /// Reduces identically to `[beta_df, beta_df, beta_df]` for isotropic laws
    /// and for anisotropic laws with equal per-axis components.
    #[inline]
    pub fn beta_df_tensor(&self, eps: f64, rho: f64, mu: f64, u_rel: Vec3) -> [f64; 3] {
        let u_loc = match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => rot.to_local(u_rel),
            _ => u_rel,
        };
        self.beta_df_principal(eps, rho, mu, u_loc)
    }

    /// Global 3×3 symmetric secant drag tensor
    /// `B_sec(u_rel) = R diag(β_0, β_1, β_2) R^T` [kg/(m³·s)] in compact
    /// symmetric order `[xx, yy, zz, xy, xz, yz]` such that
    /// `f_d = B_sec(u_rel) u_rel`.
    #[inline]
    pub fn beta_df_tensor_global(&self, eps: f64, rho: f64, mu: f64, u_rel: Vec3) -> [f64; 6] {
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let beta_loc = self.beta_df_principal(eps, rho, mu, u_loc);
                rot.rotate_diag_tensor(beta_loc)
            }
            _ => {
                let beta = self.beta_df_principal(eps, rho, mu, u_rel);
                [beta[0], beta[1], beta[2], 0.0, 0.0, 0.0]
            }
        }
    }

    /// Global 3×3 symmetric tangent drag conductance tensor
    /// `B_tan(u_rel) = R diag(β_{D,d} + 2 s b_d) R^T` [kg/(m³·s)] in compact
    /// symmetric order `[xx, yy, zz, xy, xz, yz]` used by point-implicit drag
    /// preconditioning.
    ///
    /// For isotropic laws this reduces identically to
    /// `β_tan = ε² μ / K + 2 ε³ ρ β_F |u_rel|` on the diagonal with zero
    /// off-diagonals.
    #[inline]
    pub fn beta_df_tangent_tensor_global(
        &self,
        eps: f64,
        rho: f64,
        mu: f64,
        u_rel: Vec3,
    ) -> [f64; 6] {
        let eps = eps.clamp(1e-6, 1.0);
        let eps2 = eps * eps;
        if !self.is_anisotropic() {
            let speed = (u_rel[0] * u_rel[0] + u_rel[1] * u_rel[1] + u_rel[2] * u_rel[2]).sqrt();
            let (inv_k, beta_f) = self.inv_k_and_beta_f(eps);
            let beta_tan = eps2 * mu * inv_k + 2.0 * eps2 * eps * rho * beta_f * speed;
            return [beta_tan, beta_tan, beta_tan, 0.0, 0.0, 0.0];
        }
        let (inv_k, beta_f) = self.inv_k_and_beta_f_tensor(eps);
        let eps3_rho = eps2 * eps * rho;
        let bd = [
            eps2 * mu * inv_k[0],
            eps2 * mu * inv_k[1],
            eps2 * mu * inv_k[2],
        ];
        let bi = [
            eps3_rho * beta_f[0],
            eps3_rho * beta_f[1],
            eps3_rho * beta_f[2],
        ];
        let b_forch = anisotropic_forchheimer_b(bi);
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let s = (b_forch[0] * u_loc[0] * u_loc[0]
                    + b_forch[1] * u_loc[1] * u_loc[1]
                    + b_forch[2] * u_loc[2] * u_loc[2])
                    .sqrt();
                let beta_loc = [
                    bd[0] + 2.0 * s * b_forch[0],
                    bd[1] + 2.0 * s * b_forch[1],
                    bd[2] + 2.0 * s * b_forch[2],
                ];
                rot.rotate_diag_tensor(beta_loc)
            }
            _ => {
                let s = (b_forch[0] * u_rel[0] * u_rel[0]
                    + b_forch[1] * u_rel[1] * u_rel[1]
                    + b_forch[2] * u_rel[2] * u_rel[2])
                    .sqrt();
                [
                    bd[0] + 2.0 * s * b_forch[0],
                    bd[1] + 2.0 * s * b_forch[1],
                    bd[2] + 2.0 * s * b_forch[2],
                    0.0,
                    0.0,
                    0.0,
                ]
            }
        }
    }

    /// Bulk interphase drag force density `f_d` [N/m³] for global relative
    /// velocity `u_rel = u_g - u_s`.
    #[inline]
    pub fn drag_force_density(&self, eps: f64, rho: f64, mu: f64, u_rel: Vec3) -> Vec3 {
        match self.principal_rotation() {
            Some(rot) if !rot.is_identity() => {
                let u_loc = rot.to_local(u_rel);
                let beta_loc = self.beta_df_principal(eps, rho, mu, u_loc);
                rot.to_global([
                    beta_loc[0] * u_loc[0],
                    beta_loc[1] * u_loc[1],
                    beta_loc[2] * u_loc[2],
                ])
            }
            _ => {
                let beta = self.beta_df_principal(eps, rho, mu, u_rel);
                [beta[0] * u_rel[0], beta[1] * u_rel[1], beta[2] * u_rel[2]]
            }
        }
    }

    /// Analytic steady incompressible Darcy–Forchheimer pressure gradient
    /// `-dp/dx_d` [Pa/m] along principal axis `axis ∈ {0, 1, 2}` for 1-D
    /// superficial velocity `u_sup = ε (u_g - u_s)` [m/s].
    #[inline]
    pub fn analytic_dp_dx_axis(
        &self,
        axis: usize,
        eps: f64,
        rho: f64,
        mu: f64,
        u_sup: f64,
    ) -> f64 {
        let (inv_k, beta_f) = self.inv_k_and_beta_f_axis(eps, axis);
        mu * inv_k * u_sup + rho * beta_f * u_sup.abs() * u_sup
    }

    /// Analytic steady incompressible Darcy–Forchheimer negative pressure
    /// gradient `-∇p = [-∂p/∂x, -∂p/∂y, -∂p/∂z]` [Pa/m] for a 3-D superficial
    /// velocity `u_sup = ε (u_g - u_s)` [m/s].
    #[inline]
    pub fn analytic_grad_p(&self, eps: f64, rho: f64, mu: f64, u_sup: Vec3) -> Vec3 {
        let eps_c = eps.clamp(1e-6, 1.0);
        let inv_eps = 1.0 / eps_c;
        let u_rel = [u_sup[0] * inv_eps, u_sup[1] * inv_eps, u_sup[2] * inv_eps];
        let fd = self.drag_force_density(eps_c, rho, mu, u_rel);
        [fd[0] * inv_eps, fd[1] * inv_eps, fd[2] * inv_eps]
    }

    /// Analytic steady incompressible Darcy–Forchheimer pressure gradient
    /// `-dp/dx` [Pa/m] for superficial velocity `u_sup = ε (u_g - u_s)` [m/s].
    #[inline]
    pub fn analytic_dp_dx(&self, eps: f64, rho: f64, mu: f64, u_sup: f64) -> f64 {
        let (inv_k, beta_f) = self.inv_k_and_beta_f(eps);
        mu * inv_k * u_sup + rho * beta_f * u_sup.abs() * u_sup
    }

    /// Permeability-based Forchheimer Reynolds number
    /// `Re_K = (ρ β_F K |u_sup|) / μ`, i.e., the ratio of Forchheimer (inertial)
    /// to Darcy (viscous) pressure drop.
    #[inline]
    pub fn forchheimer_number(&self, eps: f64, rho: f64, mu: f64, u_sup: f64) -> f64 {
        let (inv_k, beta_f) = self.inv_k_and_beta_f(eps);
        if inv_k <= 0.0 || mu <= 0.0 {
            return 0.0;
        }
        rho * beta_f * u_sup.abs() / (mu * inv_k)
    }

    /// Exact steady superficial velocity `u_sup >= 0` [m/s] satisfying
    /// `(μ / K) u_sup + ρ β_F u_sup² = dp_dx` for `dp_dx >= 0`.
    #[inline]
    pub fn analytic_u_sup_for_dp_dx(&self, eps: f64, rho: f64, mu: f64, dp_dx: f64) -> f64 {
        if dp_dx <= 0.0 {
            return 0.0;
        }
        let (inv_k, beta_f) = self.inv_k_and_beta_f(eps);
        let a = rho * beta_f;
        let b = mu * inv_k;
        if a <= 1e-30 {
            if b <= 1e-30 {
                0.0
            } else {
                dp_dx / b
            }
        } else {
            (-b + (b * b + 4.0 * a * dp_dx).sqrt()) / (2.0 * a)
        }
    }

    /// Drag relaxation timescale `τ_drag = ε ρ / β_DF` \[s\] (returns `f64::INFINITY`
    /// when `β_DF == 0`).
    #[inline]
    pub fn relaxation_timescale(&self, eps: f64, rho: f64, mu: f64, rel_speed: f64) -> f64 {
        let beta = self.beta_df(eps, rho, mu, rel_speed);
        if beta <= 0.0 {
            f64::INFINITY
        } else {
            eps * rho / beta
        }
    }
}

/// Dimensionless solid-fraction permeability function `f(φ)` in `K(φ, d_f) = d_f² f(φ) g(φ)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FiberPermeabilityCorrelation {
    /// Jackson–James (1986) 3-D random fibrous correlation `f(φ) = (3 / (80 φ)) (-ln φ - 0.931)`.
    JacksonJames,
    /// Kozeny–Carman fibrous correlation `f(φ) = (1 - φ)³ / (16 k_K φ²)`.
    KozenyCarman {
        /// Positive Kozeny constant `k_K` (typically `5.0`).
        kozeny_const: f64,
    },
    /// Davies (1952/1953) random fibrous correlation `f(φ) = 1 / (64 φ^(3/2) (1 + 56 φ³))`.
    Davies,
}

impl FiberPermeabilityCorrelation {
    /// Evaluate dimensionless permeability `f(φ)`; returns `None` outside the correlation's positive domain.
    #[inline]
    pub fn dimensionless_f(self, phi: f64) -> Option<f64> {
        if !phi.is_finite() || phi <= 0.0 || phi >= 1.0 {
            return None;
        }
        match self {
            Self::JacksonJames => {
                let term = -phi.ln() - 0.931;
                if term <= 0.0 {
                    return None;
                }
                Some((3.0 / (80.0 * phi)) * term)
            }
            Self::KozenyCarman { kozeny_const } => {
                if !kozeny_const.is_finite() || kozeny_const <= 0.0 {
                    return None;
                }
                let eps = 1.0 - phi;
                Some((eps * eps * eps) / (16.0 * kozeny_const * phi * phi))
            }
            Self::Davies => {
                let phi15 = phi * phi.sqrt();
                let phi3 = phi * phi * phi;
                Some(1.0 / (64.0 * phi15 * (1.0 + 56.0 * phi3)))
            }
        }
    }
}

/// Optional fiber-contact shielding factor `g(φ) ∈ (0, 1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ContactShielding {
    /// No contact shielding (`g(φ) = 1`).
    #[default]
    None,
    /// Linear contact shielding `g(φ) = clamp(1 - alpha * φ, min_factor, 1)`.
    Linear {
        /// Non-negative shielding slope `alpha >= 0`.
        alpha: f64,
        /// Positive lower floor `min_factor ∈ (0, 1]`.
        min_factor: f64,
    },
    /// Exponential contact shielding `g(φ) = clamp(exp(-alpha * φ), min_factor, 1)`.
    Exponential {
        /// Non-negative decay constant `alpha >= 0`.
        alpha: f64,
        /// Positive lower floor `min_factor ∈ (0, 1]`.
        min_factor: f64,
    },
}

impl ContactShielding {
    /// Evaluate contact-shielding factor `g(φ) ∈ (0, 1]`.
    #[inline]
    pub fn factor(self, phi: f64) -> f64 {
        let p = phi.max(0.0);
        match self {
            Self::None => 1.0,
            Self::Linear { alpha, min_factor } => {
                let floor = min_factor.clamp(1e-12, 1.0);
                (1.0 - alpha.max(0.0) * p).clamp(floor, 1.0)
            }
            Self::Exponential { alpha, min_factor } => {
                let floor = min_factor.clamp(1e-12, 1.0);
                (-alpha.max(0.0) * p).exp().clamp(floor, 1.0)
            }
        }
    }
}

/// Two-state fibrous permeability evaluator `K(φ, d_f) = d_f² f(φ) g(φ)` from cell-projected `(φ, S_v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoStateFiberPermeability {
    /// Dimensionless solid-fraction permeability correlation `f(φ)`.
    pub correlation: FiberPermeabilityCorrelation,
    /// Optional contact-shielding factor `g(φ) <= 1`.
    pub shielding: ContactShielding,
    /// Dimensionless Ward Forchheimer coefficient `c_F >= 0` in `β_F = c_F / √K`.
    pub forchheimer_cf: f64,
}

impl TwoStateFiberPermeability {
    /// Construct a Jackson–James (1986) two-state permeability model with no contact shielding.
    #[inline]
    pub fn jackson_james(forchheimer_cf: f64) -> Self {
        Self {
            correlation: FiberPermeabilityCorrelation::JacksonJames,
            shielding: ContactShielding::None,
            forchheimer_cf: forchheimer_cf.max(0.0),
        }
    }

    /// Construct a Kozeny–Carman two-state permeability model with Kozeny constant `kozeny_const > 0`.
    #[inline]
    pub fn kozeny_carman(kozeny_const: f64, forchheimer_cf: f64) -> Self {
        assert!(
            kozeny_const.is_finite() && kozeny_const > 0.0,
            "kozeny_const must be finite and > 0"
        );
        Self {
            correlation: FiberPermeabilityCorrelation::KozenyCarman { kozeny_const },
            shielding: ContactShielding::None,
            forchheimer_cf: forchheimer_cf.max(0.0),
        }
    }

    /// Construct a Davies (1952/1953) two-state permeability model with no contact shielding.
    #[inline]
    pub fn davies(forchheimer_cf: f64) -> Self {
        Self {
            correlation: FiberPermeabilityCorrelation::Davies,
            shielding: ContactShielding::None,
            forchheimer_cf: forchheimer_cf.max(0.0),
        }
    }

    /// Attach a contact-shielding factor `g(φ) <= 1`.
    #[inline]
    pub fn with_shielding(mut self, shielding: ContactShielding) -> Self {
        self.shielding = shielding;
        self
    }

    /// Evaluate contact-shielding factor `g(φ) ∈ (0, 1]`.
    #[inline]
    pub fn shielding_factor(&self, phi: f64) -> f64 {
        self.shielding.factor(phi)
    }

    /// Evaluate shielded accessible specific surface area `S_{v,eff} = g(φ) S_v` [m²/m³].
    #[inline]
    pub fn effective_surface_area(&self, phi: f64, s_v: f64) -> f64 {
        self.shielding.factor(phi) * s_v.max(0.0)
    }

    /// Evaluate `K(φ, d_f) = d_f² f(φ) g(φ)` \[m²\] directly from `(φ, d_f)`.
    #[inline]
    pub fn permeability_from_phi_df(&self, phi: f64, d_f: f64) -> Option<f64> {
        if !d_f.is_finite() || d_f <= 0.0 {
            return None;
        }
        let f_phi = self.correlation.dimensionless_f(phi)?;
        let k = d_f * d_f * f_phi * self.shielding.factor(phi);
        if k.is_finite() && k > 0.0 {
            Some(k)
        } else {
            None
        }
    }

    /// Evaluate `K(φ, d_f)` \[m²\] from cell-projected `(φ, S_v)` using `d_f = 4 φ / S_v`.
    #[inline]
    pub fn permeability(&self, phi: f64, s_v: f64) -> Option<f64> {
        let d_f = crate::deposit::effective_cylinder_diameter(phi, s_v)?;
        self.permeability_from_phi_df(phi, d_f)
    }

    /// Evaluate `(1 / K, β_F)` from cell-projected `(φ, S_v)`, returning `(0, 0)` for pure-gas cells.
    #[inline]
    pub fn inv_k_and_beta_f(&self, phi: f64, s_v: f64) -> (f64, f64) {
        let Some(k) = self.permeability(phi, s_v) else {
            return (0.0, 0.0);
        };
        let inv_k = 1.0 / k;
        let beta_f = self.forchheimer_cf.max(0.0) * inv_k.sqrt();
        (inv_k, beta_f)
    }

    /// Convert a cell's `(φ, S_v)` state into a constant [`PermeabilityLaw`].
    #[inline]
    pub fn to_constant_law(&self, phi: f64, s_v: f64) -> PermeabilityLaw {
        let Some(k) = self.permeability(phi, s_v) else {
            return PermeabilityLaw::Zero;
        };
        PermeabilityLaw::Constant {
            permeability: k,
            forchheimer: self.forchheimer_cf.max(0.0) / k.sqrt(),
        }
    }

    /// Wrap this isotropic two-state model in an anisotropic tensor evaluator.
    #[inline]
    pub fn anisotropic(self, k_para: f64, k_perp: f64) -> AnisotropicTwoStateFiberPermeability {
        AnisotropicTwoStateFiberPermeability::new(self, k_para, k_perp)
    }

    /// Allocation-free SoA batch evaluation of `(1 / K, β_F)` over slices `(phi, s_v)`.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths do not match.
    pub fn eval_inv_k_and_beta_f_soa(
        &self,
        phi: &[f64],
        s_v: &[f64],
        out_inv_k: &mut [f64],
        out_beta_f: &mut [f64],
    ) {
        let n = phi.len();
        assert_eq!(s_v.len(), n, "s_v length mismatch");
        assert_eq!(out_inv_k.len(), n, "out_inv_k length mismatch");
        assert_eq!(out_beta_f.len(), n, "out_beta_f length mismatch");
        for i in 0..n {
            let (ik, bf) = self.inv_k_and_beta_f(phi[i], s_v[i]);
            out_inv_k[i] = ik;
            out_beta_f[i] = bf;
        }
    }
}

/// Optional deformation-gradient fiber-flattening permeability scaling.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FiberFlatteningScaling {
    /// No deformation-gradient anisotropy scaling (`scale = [1, 1, 1]`).
    #[default]
    None,
    /// Deviatoric principal-stretch power law `s_d = clamp((λ_d / λ_mean)^exponent, min_scale, max_scale)`
    /// with `λ_d = |F^T e_d|` along each current principal axis `e_d`.
    IsochoricStretchPower {
        /// Non-negative stretch exponent (`0.0` disables scaling).
        exponent: f64,
        /// Positive lower clamp on each directional multiplier (`<= 1.0`).
        min_scale: f64,
        /// Upper clamp on each directional multiplier (`>= 1.0`).
        max_scale: f64,
    },
}

impl FiberFlatteningScaling {
    /// Evaluate directional multipliers `[s_0, s_1, s_2]` for `def_grad` in `rotation`'s principal frame.
    #[inline]
    pub fn scales(self, rotation: &PrincipalRotation, def_grad: [[f64; 3]; 3]) -> Option<[f64; 3]> {
        match self {
            Self::None => Some([1.0, 1.0, 1.0]),
            Self::IsochoricStretchPower {
                exponent,
                min_scale,
                max_scale,
            } => {
                if !exponent.is_finite() || exponent <= 0.0 {
                    return Some([1.0, 1.0, 1.0]);
                }
                let f = def_grad;
                let det = f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
                    - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
                    + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
                if !det.is_finite() || det <= 0.0 {
                    return None;
                }
                let mut lam = [0.0; 3];
                for (d, lam_d) in lam.iter_mut().enumerate() {
                    let e = rotation.axis(d);
                    let wx = f[0][0] * e[0] + f[1][0] * e[1] + f[2][0] * e[2];
                    let wy = f[0][1] * e[0] + f[1][1] * e[1] + f[2][1] * e[2];
                    let wz = f[0][2] * e[0] + f[1][2] * e[1] + f[2][2] * e[2];
                    let norm = (wx * wx + wy * wy + wz * wz).sqrt();
                    if !norm.is_finite() || norm <= 0.0 {
                        return None;
                    }
                    *lam_d = norm;
                }
                let lam_mean = (lam[0] * lam[1] * lam[2]).cbrt();
                if !lam_mean.is_finite() || lam_mean <= 0.0 {
                    return None;
                }
                let lo = min_scale.clamp(1e-12, 1.0);
                let hi = max_scale.max(1.0);
                Some([
                    (lam[0] / lam_mean).powf(exponent).clamp(lo, hi),
                    (lam[1] / lam_mean).powf(exponent).clamp(lo, hi),
                    (lam[2] / lam_mean).powf(exponent).clamp(lo, hi),
                ])
            }
        }
    }
}

/// Anisotropic two-state fibrous permeability tensor evaluator
/// `K(φ, d_f, F) = d_f² f(φ) g(φ) R diag(k_para, k_perp, k_perp) S(F) R^T`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnisotropicTwoStateFiberPermeability {
    /// Base isotropic two-state permeability model (`d_f² f(φ) g(φ)` and `c_F`).
    pub base: TwoStateFiberPermeability,
    /// Dimensionless permeability multiplier along principal axis `e_0` (`> 0`).
    pub k_para: f64,
    /// Dimensionless permeability multiplier along transverse axes `e_1, e_2` (`> 0`).
    pub k_perp: f64,
    /// Local-to-world principal-axis rotation `R ∈ SO(3)`.
    pub rotation: PrincipalRotation,
    /// Optional deformation-gradient fiber-flattening scaling.
    pub flattening: FiberFlatteningScaling,
}

impl AnisotropicTwoStateFiberPermeability {
    /// Construct an anisotropic two-state permeability evaluator with identity rotation and no flattening.
    ///
    /// # Panics
    ///
    /// Panics if `k_para` or `k_perp` is non-finite or `<= 0`.
    #[inline]
    pub fn new(base: TwoStateFiberPermeability, k_para: f64, k_perp: f64) -> Self {
        assert!(
            k_para.is_finite() && k_para > 0.0,
            "k_para must be finite and > 0"
        );
        assert!(
            k_perp.is_finite() && k_perp > 0.0,
            "k_perp must be finite and > 0"
        );
        Self {
            base,
            k_para,
            k_perp,
            rotation: PrincipalRotation::IDENTITY,
            flattening: FiberFlatteningScaling::None,
        }
    }

    /// Set the local-to-world principal-axis rotation `R ∈ SO(3)`.
    #[inline]
    pub fn with_rotation(mut self, rotation: PrincipalRotation) -> Self {
        self.rotation = rotation;
        self
    }

    /// Set the optional deformation-gradient fiber-flattening scaling.
    #[inline]
    pub fn with_flattening(mut self, flattening: FiberFlatteningScaling) -> Self {
        self.flattening = flattening;
        self
    }

    /// Evaluate principal-frame permeabilities `[K_0, K_1, K_2]` \[m²\] from `(φ, d_f, F)`.
    #[inline]
    pub fn principal_permeabilities_from_phi_df(
        &self,
        phi: f64,
        d_f: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 3]> {
        let k_iso = self.base.permeability_from_phi_df(phi, d_f)?;
        let scale = match def_grad {
            Some(f) => self.flattening.scales(&self.rotation, f)?,
            None => [1.0, 1.0, 1.0],
        };
        let k = [
            k_iso * self.k_para * scale[0],
            k_iso * self.k_perp * scale[1],
            k_iso * self.k_perp * scale[2],
        ];
        if k.iter().all(|&v| v.is_finite() && v > 0.0) {
            Some(k)
        } else {
            None
        }
    }

    /// Evaluate principal-frame permeabilities `[K_0, K_1, K_2]` \[m²\] from cell-projected `(φ, S_v, F)`.
    #[inline]
    pub fn principal_permeabilities(
        &self,
        phi: f64,
        s_v: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 3]> {
        let d_f = crate::deposit::effective_cylinder_diameter(phi, s_v)?;
        self.principal_permeabilities_from_phi_df(phi, d_f, def_grad)
    }

    /// Evaluate global symmetric SPD tensor `[K_xx, K_yy, K_zz, K_xy, K_xz, K_yz]` \[m²\] from `(φ, d_f, F)`.
    #[inline]
    pub fn permeability_tensor_from_phi_df(
        &self,
        phi: f64,
        d_f: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 6]> {
        let k_diag = self.principal_permeabilities_from_phi_df(phi, d_f, def_grad)?;
        Some(self.rotation.rotate_diag_tensor(k_diag))
    }

    /// Evaluate global symmetric SPD tensor `[K_xx, K_yy, K_zz, K_xy, K_xz, K_yz]` \[m²\] from `(φ, S_v, F)`.
    #[inline]
    pub fn permeability_tensor(
        &self,
        phi: f64,
        s_v: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 6]> {
        let k_diag = self.principal_permeabilities(phi, s_v, def_grad)?;
        Some(self.rotation.rotate_diag_tensor(k_diag))
    }

    /// Evaluate global symmetric inverse permeability tensor `K⁻¹` [m⁻²] from `(φ, S_v, F)`.
    #[inline]
    pub fn inv_permeability_tensor(
        &self,
        phi: f64,
        s_v: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> Option<[f64; 6]> {
        let k_diag = self.principal_permeabilities(phi, s_v, def_grad)?;
        Some(
            self.rotation
                .rotate_diag_tensor([1.0 / k_diag[0], 1.0 / k_diag[1], 1.0 / k_diag[2]]),
        )
    }

    /// Convert a cell's `(φ, S_v, F)` state into an anisotropic constant [`PermeabilityLaw`].
    #[inline]
    pub fn to_permeability_law(
        &self,
        phi: f64,
        s_v: f64,
        def_grad: Option<[[f64; 3]; 3]>,
    ) -> PermeabilityLaw {
        let Some(k_diag) = self.principal_permeabilities(phi, s_v, def_grad) else {
            return PermeabilityLaw::Zero;
        };
        let cf = self.base.forchheimer_cf.max(0.0);
        let beta_f = [
            cf / k_diag[0].sqrt(),
            cf / k_diag[1].sqrt(),
            cf / k_diag[2].sqrt(),
        ];
        if self.rotation.is_identity() {
            PermeabilityLaw::anisotropic_constant(k_diag, beta_f)
        } else {
            PermeabilityLaw::anisotropic_constant_rotated(k_diag, beta_f, self.rotation)
        }
    }

    /// Allocation-free SoA batch evaluation of global permeability tensors over `(phi, s_v, def_grad)`.
    ///
    /// Pure-gas or out-of-domain cells write `[0.0; 6]`.
    ///
    /// # Panics
    ///
    /// Panics if slice lengths do not match.
    pub fn eval_permeability_tensors_soa(
        &self,
        phi: &[f64],
        s_v: &[f64],
        def_grad: Option<&[[[f64; 3]; 3]]>,
        out_k_sym: &mut [[f64; 6]],
    ) {
        let n = phi.len();
        assert_eq!(s_v.len(), n, "s_v length mismatch");
        assert_eq!(out_k_sym.len(), n, "out_k_sym length mismatch");
        if let Some(fg) = def_grad {
            assert_eq!(fg.len(), n, "def_grad length mismatch");
        }
        for i in 0..n {
            let f_i = def_grad.map(|fg| fg[i]);
            out_k_sym[i] = self
                .permeability_tensor(phi[i], s_v[i], f_i)
                .unwrap_or([0.0; 6]);
        }
    }
}

/// Per-point permeability law storage (SoA column alongside `PeriPointSet`).
#[derive(Clone, Debug, Default)]
pub struct PointPermeability {
    /// Optional per-point laws indexed identically to `PeriPointSet::points`.
    pub laws: Vec<PermeabilityLaw>,
    /// Fallback law when `laws` is empty or shorter than `PeriPointSet::points`.
    pub default_law: PermeabilityLaw,
}

impl PointPermeability {
    /// Uniform permeability law applied to every PD point.
    pub fn uniform(law: PermeabilityLaw) -> Self {
        Self {
            laws: Vec::new(),
            default_law: law,
        }
    }

    /// Explicit per-point permeability laws (one per PD point).
    pub fn per_point(laws: Vec<PermeabilityLaw>) -> Self {
        Self {
            laws,
            default_law: PermeabilityLaw::Zero,
        }
    }

    /// Borrow the permeability law for point index `idx` with zero allocation
    /// and zero reference-count overhead in hot loops.
    #[inline]
    pub fn law_ref(&self, idx: usize) -> &PermeabilityLaw {
        self.laws.get(idx).unwrap_or(&self.default_law)
    }

    /// Permeability law for point index `idx`.
    #[inline]
    pub fn law_for(&self, idx: usize) -> PermeabilityLaw {
        self.law_ref(idx).clone()
    }
}

/// Time-integration stage-weight scheme used to accumulate impulse-consistent
/// per-step forces for the PD side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageWeightScheme {
    /// Forward Euler (1 stage, weight `1.0`).
    ForwardEuler,
    /// Shu–Osher 3-stage TVD-RK3 (stage weights `1/6, 1/6, 2/3`).
    #[default]
    TvdRk3,
}

impl StageWeightScheme {
    #[inline]
    pub(crate) fn weight_and_reset(self, stage: RkStage) -> (f64, bool) {
        match self {
            Self::ForwardEuler => (1.0, true),
            Self::TvdRk3 => match stage {
                RkStage::First => (1.0 / 6.0, true),
                RkStage::Second => (1.0 / 6.0, false),
                RkStage::Third => (2.0 / 3.0, false),
            },
        }
    }
}

/// Time-integration treatment for the Darcy–Forchheimer interphase drag source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DragIntegration {
    /// Explicit evaluation at the current stage velocity `u_g - u_s`.
    /// Subject to the explicit drag-stiffness stability limit `dt <= O(τ_drag)`.
    Explicit,
    /// Coupled multi-cell point-implicit (exact backward-Euler) solve for the
    /// Darcy–Forchheimer drag force density on each substage, solving the
    /// strictly convex cell–point system
    /// `m_c^pred V_c (u_c^* - u_c^pred) + dt Σ_p w_{p,c} F_p(u^*) = 0` with
    /// `F_p(u^*) = V_{bulk,p} β_DF(|(W u^*)_p - u_{s,p}|) ((W u^*)_p - u_{s,p})`
    /// via allocation-free SoA Newton + range-projected mass-weighted CG.
    ///
    /// Reduces in zero iterations to the scalar quadratic formula when
    /// `W W^T = I` (non-overlapping single-cell stencils or uniform states),
    /// removes the explicit `τ_drag` timestep restriction, preserves the exact
    /// discrete steady-state fixed point with zero `O(dt β / ρ)` bias for
    /// arbitrary multi-cell overlapping stencils (Trilinear, Quadratic B-spline,
    /// compacted planes) under large `dt_pseudo`, guarantees non-negative drag
    /// dissipation, and conserves total gas + solid momentum to floating-point
    /// round-off for both Forward Euler and TVD-RK3.
    #[default]
    PointImplicit,
    /// Two-pass cell-exact point-implicit Darcy–Forchheimer assembly.
    ///
    /// Pass 1 accumulates the exact cell-local drag conductance
    /// `γ_c = Σ_p (w_{p,c} / V_c) V_{bulk,p} β_DF(ε_c, ρ_c, μ, |u_{g,c}^pred - u_{s,p}|)`
    /// across all points overlapping cell `c`. Pass 2 evaluates each point–cell
    /// contribution with the exact cell-local implicit denominator
    /// `1 / (1 + Δt γ_c / m_{pred,c})`:
    ///
    /// ```text
    ///   F_{p,c} = (w_{p,c} V_{bulk,p} β_{p,c}) / (1 + Δt γ_c / m_{pred,c}) · (u_{g,c}^pred - u_{s,p}),
    ///   F_{drag,p} = Σ_c F_{p,c},
    ///   S_{mom,c}  = -(1 / V_c) Σ_p F_{p,c},
    ///   S_{e,c}    = -(1 / V_c) Σ_p (F_{p,c} · u_{s,p}).
    /// ```
    ///
    /// Works for both standard unsharpened stencils (`phi_threshold == 0`) and
    /// sharpened impermeable-interface stencils (`phi_threshold > 0`), guaranteeing:
    /// 1. Unconditional stability (`λ ∈ (0, 1)`) for arbitrary point-cell overlap
    ///    factors and `K -> 0`.
    /// 2. Exact `u_g -> u_s + O(K)` no-slip limit inside stiff/impermeable cells.
    /// 3. Machine-precision momentum and drag-work conservation
    ///    (`Σ_p F_{drag,p} + Σ_c V_c S_{mom,c} == 0`).
    CellExactPointImplicit,
}

/// Configuration for Darcy–Forchheimer interphase momentum exchange.
#[derive(Clone, Copy, Debug)]
pub struct DragConfig {
    /// Gas dynamic viscosity `μ` [Pa·s].
    pub viscosity: f64,
    /// Whether to include the `-V_p ∇p` pressure-gradient force on PD points.
    /// Always `true` in production; set `false` only for negative-control tests.
    pub include_pressure_grad: bool,
    /// Whether to include the drag work term `-f_d · u_s` in the CFD energy RHS.
    pub include_drag_work: bool,
    /// Stage-weight scheme matching the CFD time integrator.
    pub stage_weights: StageWeightScheme,
    /// Lower floor on local solid fraction `φ_p = 1 - ε_p` when converting
    /// bulk drag density to per-point force `V_p / φ_p`.
    pub phi_min: f64,
    /// Time-integration treatment for the drag source (`PointImplicit` by default).
    pub integration: DragIntegration,
}

impl Default for DragConfig {
    fn default() -> Self {
        Self {
            viscosity: 1.85e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::PointImplicit,
        }
    }
}

impl DragConfig {
    /// Evaluate gas dynamic viscosity `μ(T_g)` [Pa·s] from `law`, or fall back to `self.viscosity`.
    #[inline]
    pub fn mu_at(&self, law: Option<Viscosity>, t_g: f64) -> f64 {
        match law {
            Some(v) => v.mu(t_g.max(1.0)),
            None => self.viscosity,
        }
    }

    /// Constant [`Viscosity`] corresponding to `self.viscosity`.
    #[inline]
    pub const fn viscosity_law(&self) -> Viscosity {
        Viscosity::Constant(self.viscosity)
    }
}

/// Optional ECS resource specifying temperature-dependent gas viscosity `μ(T_g)` for Darcy–Forchheimer drag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragViscosity(pub Viscosity);

impl DragViscosity {
    /// Wrap a [`Viscosity`] law for Darcy–Forchheimer drag.
    #[inline]
    pub const fn new(viscosity: Viscosity) -> Self {
        Self(viscosity)
    }

    /// Standard air Sutherland viscosity `μ(T)`.
    #[inline]
    pub const fn sutherland() -> Self {
        Self(Viscosity::Sutherland)
    }

    /// Fixed dynamic viscosity `μ` [Pa·s].
    #[inline]
    pub const fn constant(mu: f64) -> Self {
        Self(Viscosity::Constant(mu))
    }

    /// Evaluate `μ(max(T_g, 1 K))` [Pa·s].
    #[inline]
    pub fn mu(&self, t_g: f64) -> f64 {
        self.0.mu(t_g.max(1.0))
    }
}

impl From<Viscosity> for DragViscosity {
    #[inline]
    fn from(v: Viscosity) -> Self {
        Self(v)
    }
}

#[inline]
pub(crate) fn eval_cell_drag_mu(
    visc: Option<Viscosity>,
    const_mu: f64,
    eos: &dyn Eos,
    u_c: ConsVar,
    ec: f64,
) -> f64 {
    match visc {
        Some(Viscosity::Sutherland) => {
            let prim = eos.cons_to_prim(&(u_c * (1.0 / ec)));
            Viscosity::Sutherland.mu(prim.t.max(1.0))
        }
        Some(Viscosity::Constant(mu)) => mu,
        None => const_mu,
    }
}

/// Pressure-aware variant of [`point_implicit_darcy_forchheimer`] for
/// [`PermeabilityLaw::Klinkenberg`] laws. Reduces identically to
/// [`point_implicit_darcy_forchheimer`] when the law has no pressure dependence.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn point_implicit_darcy_forchheimer_at_pressure(
    law: impl Borrow<PermeabilityLaw>,
    eps: f64,
    rho: f64,
    pressure: f64,
    mu: f64,
    m_g_pred: f64,
    u_rel_pred: Vec3,
    dt: f64,
) -> PointImplicitDrag {
    let law_ref = law.borrow();
    if !law_ref.has_pressure_dependence() {
        return point_implicit_darcy_forchheimer(law_ref, eps, rho, mu, m_g_pred, u_rel_pred, dt);
    }
    let eps_c = eps.clamp(1e-6, 1.0);
    let (inv_k, beta_f) = law_ref.inv_k_and_beta_f_tensor_at_pressure(eps_c, pressure);
    let eff_law = if law_ref.is_anisotropic() {
        let k = [
            if inv_k[0] > 0.0 { 1.0 / inv_k[0] } else { f64::INFINITY },
            if inv_k[1] > 0.0 { 1.0 / inv_k[1] } else { f64::INFINITY },
            if inv_k[2] > 0.0 { 1.0 / inv_k[2] } else { f64::INFINITY },
        ];
        let base = PermeabilityLaw::anisotropic_constant(k, beta_f);
        match law_ref.principal_rotation() {
            Some(rot) if !rot.is_identity() => base.with_principal_rotation(rot),
            _ => base,
        }
    } else if inv_k[0] > 0.0 {
        PermeabilityLaw::Constant {
            permeability: 1.0 / inv_k[0],
            forchheimer: beta_f[0],
        }
    } else {
        PermeabilityLaw::Zero
    };
    point_implicit_darcy_forchheimer(eff_law, eps_c, rho, mu, m_g_pred, u_rel_pred, dt)
}

/// Compute a positivity-guarded predictor bulk mass `m_pred_c` and velocity
/// `u_pred_c` for point-implicit drag assembly.
///
/// When `m_raw + dt * rhs_rho >= 0.25 * m_raw` (every normal cell), returns
/// the exact unguarded `(m_raw + dt * rhs_rho, (u_mom + dt * rhs_mom) / m_pred)`.
/// When an extreme low-pressure expansion transient drives `m_raw + dt * rhs_rho`
/// below `0.25 * m_raw`, floors `m_pred_c` at `0.25 * m_raw` (instead of `1e-30`)
/// and evaluates the velocity-space predictor increment so `1 / m_pred_c` never
/// blows up by 25 orders of magnitude.
#[inline]
pub(crate) fn safe_predictor_mass_and_vel(
    u_c: &ConsVar,
    rhs_c: &ConsVar,
    dt: f64,
) -> (f64, [f64; 3]) {
    let m_raw = u_c.rho;
    let m_pred_raw = m_raw + dt * rhs_c.rho;
    let m_floor = if m_raw > 0.0 {
        (0.25 * m_raw).max(1e-30)
    } else {
        1e-30
    };
    if m_pred_raw >= m_floor {
        let inv_m = 1.0 / m_pred_raw;
        (
            m_pred_raw,
            [
                (u_c.rho_u + dt * rhs_c.rho_u) * inv_m,
                (u_c.rho_v + dt * rhs_c.rho_v) * inv_m,
                (u_c.rho_w + dt * rhs_c.rho_w) * inv_m,
            ],
        )
    } else {
        let inv_m_raw = 1.0 / m_raw.max(1e-30);
        let ux0 = u_c.rho_u * inv_m_raw;
        let uy0 = u_c.rho_v * inv_m_raw;
        let uz0 = u_c.rho_w * inv_m_raw;
        let dt_inv_m = dt / m_floor;
        (
            m_floor,
            [
                ux0 + dt_inv_m * (rhs_c.rho_u - ux0 * rhs_c.rho),
                uy0 + dt_inv_m * (rhs_c.rho_v - uy0 * rhs_c.rho),
                uz0 + dt_inv_m * (rhs_c.rho_w - uz0 * rhs_c.rho),
            ],
        )
    }
}

/// Output of the exact point-implicit Darcy–Forchheimer quadratic solve at one point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PointImplicitDrag {
    /// Implicit bulk drag force density `f_d = β_DF(|u_rel^*|) u_rel^*` [N/m³].
    pub force_density: Vec3,
    /// Post-drag relative velocity `u_rel^* = u_g^* - u_s` [m/s].
    pub rel_vel: Vec3,
    /// Self-consistent interphase drag coefficient `β_DF(|u_rel^*|)` [kg/(m³·s)].
    pub beta: f64,
}

/// Solve the exact point-implicit Darcy–Forchheimer momentum update for one
/// substage of size `dt` \[s\]:
///
/// ```text
///   (m_g_pred + dt β_DF(|w*|)) w* = m_g_pred w_pred,
///   β_DF(w) = β_D + β_I w,
///   β_D = ε² μ / K,   β_I = ε³ ρ β_F,
/// ```
///
/// where `w_pred = u_g^pred - u_s` is the pre-drag predictor relative velocity
/// and `m_g_pred = (ε ρ)^pred > 0` is the predictor bulk gas mass density.
///
/// Uses the cancellation-free Citardauq root formula so the result is smooth
/// and accurate across both `dt / τ_drag -> 0` (exact explicit limit) and
/// `dt / τ_drag -> ∞` (stiff equilibrium limit).
#[inline]
pub fn point_implicit_darcy_forchheimer(
    law: impl Borrow<PermeabilityLaw>,
    eps: f64,
    rho: f64,
    mu: f64,
    m_g_pred: f64,
    u_rel_pred: Vec3,
    dt: f64,
) -> PointImplicitDrag {
    let law_ref = law.borrow();
    if law_ref.is_anisotropic() {
        return point_implicit_darcy_forchheimer_anisotropic(
            law_ref, eps, rho, mu, m_g_pred, u_rel_pred, dt,
        );
    }
    let eps = eps.clamp(1e-6, 1.0);
    let (inv_k, beta_f) = law_ref.inv_k_and_beta_f(eps);
    let eps2 = eps * eps;
    let beta_d = eps2 * mu * inv_k;
    let beta_i = eps2 * eps * rho * beta_f;

    let w_pred = (u_rel_pred[0] * u_rel_pred[0]
        + u_rel_pred[1] * u_rel_pred[1]
        + u_rel_pred[2] * u_rel_pred[2])
        .sqrt();
    if w_pred == 0.0 || (beta_d <= 0.0 && beta_i <= 0.0) {
        let beta = beta_d + beta_i * w_pred;
        return PointImplicitDrag {
            force_density: [0.0; 3],
            rel_vel: u_rel_pred,
            beta,
        };
    }

    let w_new = if dt <= 0.0 {
        w_pred
    } else {
        let m = m_g_pred.max(1e-30);
        let b = m + dt * beta_d;
        let disc = (b * b + 4.0 * dt * beta_i * m * w_pred).sqrt();
        (2.0 * m * w_pred) / (b + disc)
    };

    let beta = beta_d + beta_i * w_new;
    let scale = w_new / w_pred;
    let rel_vel = [
        scale * u_rel_pred[0],
        scale * u_rel_pred[1],
        scale * u_rel_pred[2],
    ];
    let force_density = [beta * rel_vel[0], beta * rel_vel[1], beta * rel_vel[2]];

    PointImplicitDrag {
        force_density,
        rel_vel,
        beta,
    }
}

/// Solve the exact single-point implicit update for an anisotropic (axis-aligned
/// or locally rotated) Darcy–Forchheimer tensor law:
///
/// ```text
///   (m_g_pred I + dt B_sec(w*)) w* = m_g_pred w_pred,
///   B_sec(w) = R diag(β_{D,i} + s b_i) R^T,
///   s = sqrt(Σ_k b_k (R^T w)_k²),   b_k = β_{I,k}^(2/3).
/// ```
///
/// Because `R^T (m_g_pred I + dt B_sec) R = m_g_pred I + dt diag(β_{D,i} + s b_i)`,
/// the system decouples exactly in the local principal frame `w_loc = R^T w`.
/// Reduces identically to the isotropic Citardauq formula when all three axes
/// share the same `(K, β_F)`, to the exact closed-form per-axis linear update
/// when `β_F == 0`, and solves the strictly monotone 1-D scalar equation for
/// `s ∈ [0, s_0]` by safeguarded Newton with zero heap allocations otherwise.
#[inline]
fn point_implicit_darcy_forchheimer_anisotropic(
    law: &PermeabilityLaw,
    eps: f64,
    rho: f64,
    mu: f64,
    m_g_pred: f64,
    u_rel_pred: Vec3,
    dt: f64,
) -> PointImplicitDrag {
    let rot_opt = law.principal_rotation().filter(|r| !r.is_identity());
    let u_loc_pred = match rot_opt {
        Some(rot) => rot.to_local(u_rel_pred),
        None => u_rel_pred,
    };

    let eps = eps.clamp(1e-6, 1.0);
    let (inv_k, beta_f) = law.inv_k_and_beta_f_tensor(eps);
    let eps2 = eps * eps;
    let eps3_rho = eps2 * eps * rho;
    let bd = [
        eps2 * mu * inv_k[0],
        eps2 * mu * inv_k[1],
        eps2 * mu * inv_k[2],
    ];
    let bi = [
        eps3_rho * beta_f[0],
        eps3_rho * beta_f[1],
        eps3_rho * beta_f[2],
    ];

    // Exact isotropic fast path (guarantees bit-for-bit scalar-K parity).
    if bd[0] == bd[1] && bd[1] == bd[2] && bi[0] == bi[1] && bi[1] == bi[2] {
        let beta_d = bd[0];
        let beta_i = bi[0];
        let w_pred = (u_rel_pred[0] * u_rel_pred[0]
            + u_rel_pred[1] * u_rel_pred[1]
            + u_rel_pred[2] * u_rel_pred[2])
            .sqrt();
        if w_pred == 0.0 || (beta_d <= 0.0 && beta_i <= 0.0) {
            return PointImplicitDrag {
                force_density: [0.0; 3],
                rel_vel: u_rel_pred,
                beta: beta_d + beta_i * w_pred,
            };
        }
        let w_new = if dt <= 0.0 {
            w_pred
        } else {
            let m = m_g_pred.max(1e-30);
            let b = m + dt * beta_d;
            let disc = (b * b + 4.0 * dt * beta_i * m * w_pred).sqrt();
            (2.0 * m * w_pred) / (b + disc)
        };
        let beta = beta_d + beta_i * w_new;
        let scale = w_new / w_pred;
        let rel_vel = [
            scale * u_rel_pred[0],
            scale * u_rel_pred[1],
            scale * u_rel_pred[2],
        ];
        return PointImplicitDrag {
            force_density: [beta * rel_vel[0], beta * rel_vel[1], beta * rel_vel[2]],
            rel_vel,
            beta,
        };
    }

    if dt <= 0.0 {
        let beta = anisotropic_beta_sec(bd, bi, u_loc_pred);
        let f_loc = [
            beta[0] * u_loc_pred[0],
            beta[1] * u_loc_pred[1],
            beta[2] * u_loc_pred[2],
        ];
        let force_density = match rot_opt {
            Some(rot) => rot.to_global(f_loc),
            None => f_loc,
        };
        return PointImplicitDrag {
            force_density,
            rel_vel: u_rel_pred,
            beta: beta[0].max(beta[1]).max(beta[2]),
        };
    }

    let m = m_g_pred.max(1e-30);
    // Pure linear anisotropic Darcy (β_F == 0 on all axes): exact closed form.
    if bi[0] <= 0.0 && bi[1] <= 0.0 && bi[2] <= 0.0 {
        let mut rel_loc = [0.0; 3];
        let mut f_loc = [0.0; 3];
        for d in 0..3 {
            rel_loc[d] = (m * u_loc_pred[d]) / (m + dt * bd[d]);
            f_loc[d] = bd[d] * rel_loc[d];
        }
        let (rel_vel, force_density) = match rot_opt {
            Some(rot) => (rot.to_global(rel_loc), rot.to_global(f_loc)),
            None => (rel_loc, f_loc),
        };
        return PointImplicitDrag {
            force_density,
            rel_vel,
            beta: bd[0].max(bd[1]).max(bd[2]),
        };
    }

    // Nonlinear anisotropic Darcy–Forchheimer: solve strictly increasing
    // h(s) = s - sqrt(Σ_d b_d (m u_loc_pred_d / (m + dt (bd_d + s b_d)))²) = 0
    // on [0, s0] via safeguarded Newton.
    let b = anisotropic_forchheimer_b(bi);
    let mut s0_sq = 0.0;
    for d in 0..3 {
        let w0 = (m * u_loc_pred[d]) / (m + dt * bd[d]);
        s0_sq += b[d] * w0 * w0;
    }
    let s0 = s0_sq.sqrt();
    let s = if s0 <= 1e-30 {
        0.0
    } else {
        let mut lo = 0.0_f64;
        let mut hi = s0;
        let mut sc = 0.5 * s0;
        for _ in 0..32 {
            let mut phi_sq = 0.0;
            let mut dphi_sq_ds = 0.0;
            for d in 0..3 {
                let denom = m + dt * (bd[d] + sc * b[d]);
                let w = (m * u_loc_pred[d]) / denom;
                let term = b[d] * w * w;
                phi_sq += term;
                dphi_sq_ds -= 2.0 * dt * b[d] * term / denom;
            }
            let phi = phi_sq.sqrt();
            let h = sc - phi;
            if h.abs() <= 1e-14 * s0 {
                break;
            }
            if h < 0.0 {
                lo = sc;
            } else {
                hi = sc;
            }
            let dh = if phi > 1e-30 {
                1.0 - 0.5 * dphi_sq_ds / phi
            } else {
                1.0
            };
            let next = sc - h / dh;
            sc = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        }
        sc
    };

    let mut rel_loc = [0.0; 3];
    let mut f_loc = [0.0; 3];
    let mut beta_max = 0.0_f64;
    for d in 0..3 {
        let beta_d = bd[d] + s * b[d];
        rel_loc[d] = (m * u_loc_pred[d]) / (m + dt * beta_d);
        f_loc[d] = beta_d * rel_loc[d];
        beta_max = beta_max.max(beta_d);
    }
    let (rel_vel, force_density) = match rot_opt {
        Some(rot) => (rot.to_global(rel_loc), rot.to_global(f_loc)),
        None => (rel_loc, f_loc),
    };
    PointImplicitDrag {
        force_density,
        rel_vel,
        beta: beta_max,
    }
}

/// Interphase fluid forces acting on one PD material point \[N\].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PointForce {
    /// Darcy–Forchheimer drag force exerted by gas on this PD point \[N\].
    pub drag: Vec3,
    /// Pressure-gradient (buoyancy) force `-V_p ∇p` on this PD point \[N\].
    pub pressure_grad: Vec3,
}

impl PointForce {
    /// Total fluid force `F_drag + F_pgrad` acting on this PD point \[N\].
    #[inline]
    pub fn total(&self) -> Vec3 {
        [
            self.drag[0] + self.pressure_grad[0],
            self.drag[1] + self.pressure_grad[1],
            self.drag[2] + self.pressure_grad[2],
        ]
    }
}

/// Interphase momentum-exchange forces exported across the CFD → PD seam.
#[derive(Clone, Debug, Default)]
pub struct InterphaseForceField {
    /// Instantaneous forces from the latest RHS evaluation (one per PD point).
    pub forces: Vec<PointForce>,
    /// Stage-averaged forces over the current full CFD step (`Σ_s b_s F^{(s)}`),
    /// matching the CFD integrator's stage weights so `ΔP_gas + ΔP_solid = 0`
    /// to machine round-off for both Forward Euler and TVD-RK3.
    pub step_forces: Vec<PointForce>,
    /// Diagnostic: total CFD drag momentum sink `Σ_c V_c S_mom,c` from latest eval \[N\].
    pub total_cfd_drag_sink: Vec3,
    /// Diagnostic: total PD drag force `Σ_p F_drag,p` from latest eval \[N\].
    pub total_pd_drag_force: Vec3,
    /// Diagnostic: total PD pressure-gradient force `Σ_p (-V_p ∇p_p)` from latest eval \[N\].
    pub total_pd_pgrad_force: Vec3,
    /// Reusable flat SoA scratch buffers for allocation-free drag assembly.
    pub(crate) scratch: DragScratchBuffers,
    /// Optional temperature-dependent viscosity law recorded by [`record_drag_viscosity_system`].
    pub(crate) drag_viscosity_law: Option<Viscosity>,
}

impl InterphaseForceField {
    /// Sum of `step_forces[i].drag` over all points \[N\].
    pub fn total_step_drag(&self) -> Vec3 {
        let mut s = [0.0; 3];
        for f in &self.step_forces {
            s[0] += f.drag[0];
            s[1] += f.drag[1];
            s[2] += f.drag[2];
        }
        s
    }

    /// Sum of `step_forces[i].pressure_grad` over all points \[N\].
    pub fn total_step_pgrad(&self) -> Vec3 {
        let mut s = [0.0; 3];
        for f in &self.step_forces {
            s[0] += f.pressure_grad[0];
            s[1] += f.pressure_grad[1];
            s[2] += f.pressure_grad[2];
        }
        s
    }

    /// Sum of `step_forces[i].total()` over all points \[N\].
    pub fn total_step_force(&self) -> Vec3 {
        let d = self.total_step_drag();
        let p = self.total_step_pgrad();
        [d[0] + p[0], d[1] + p[1], d[2] + p[2]]
    }

    /// Whether cell-local deposited drag conductance `gamma_cell*` columns have
    /// been populated for at least `n_cells` cells.
    #[inline]
    pub fn has_deposited_gamma_cell(&self, n_cells: usize) -> bool {
        self.scratch.gamma_cell_valid && self.scratch.gamma_cell.len() >= n_cells
    }

    /// Read the deposited cell-local 3×3 symmetric drag conductance tensor
    /// `[γ_xx, γ_yy, γ_zz, γ_xy, γ_xz, γ_yz]` [kg/(m³·s)] for cell `c`.
    #[inline]
    pub fn deposited_gamma_cell_tensor(&self, c: usize) -> [f64; 6] {
        [
            self.scratch.gamma_cell[c],
            self.scratch.gamma_cell_y[c],
            self.scratch.gamma_cell_z[c],
            self.scratch.gamma_cell_xy[c],
            self.scratch.gamma_cell_xz[c],
            self.scratch.gamma_cell_yz[c],
        ]
    }

    /// Copy deposited cell-local drag conductance SoA columns into
    /// `self.scratch` without heap allocation once sized.
    #[cfg(feature = "mpi-routing")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn copy_gamma_cell_from_slices(
        &mut self,
        xx: &[f64],
        yy: &[f64],
        zz: &[f64],
        xy: &[f64],
        xz: &[f64],
        yz: &[f64],
    ) {
        let n = xx.len();
        if self.scratch.gamma_cell.len() != n {
            self.scratch.gamma_cell.resize(n, 0.0);
            self.scratch.gamma_cell_y.resize(n, 0.0);
            self.scratch.gamma_cell_z.resize(n, 0.0);
            self.scratch.gamma_cell_xy.resize(n, 0.0);
            self.scratch.gamma_cell_xz.resize(n, 0.0);
            self.scratch.gamma_cell_yz.resize(n, 0.0);
        }
        self.scratch.gamma_cell.copy_from_slice(xx);
        self.scratch.gamma_cell_y.copy_from_slice(yy);
        self.scratch.gamma_cell_z.copy_from_slice(zz);
        self.scratch.gamma_cell_xy.copy_from_slice(xy);
        self.scratch.gamma_cell_xz.copy_from_slice(xz);
        self.scratch.gamma_cell_yz.copy_from_slice(yz);
        self.scratch.gamma_cell_valid = true;
    }
}

/// Summary returned by [`assemble_darcy_forchheimer_exchange`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DragExchangeTotals {
    /// Total CFD drag momentum sink `Σ_c V_c S_mom,c` \[N\].
    pub cfd_drag_sink: Vec3,
    /// Total PD drag force `Σ_p F_drag,p` \[N\].
    pub pd_drag_force: Vec3,
    /// Total PD pressure-gradient force `Σ_p (-V_p ∇p_p)` \[N\].
    pub pd_pgrad_force: Vec3,
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` on each PD point and deposit the
/// exact equal-and-opposite drag momentum sink (and optional drag work) into
/// `state.rhs` on a serial [`UniformMesh`] using explicit evaluation (`dt = 0`).
///
/// For point-implicit stiff-drag integration, call
/// [`assemble_darcy_forchheimer_exchange_with_dt`] with the active substage
/// timestep `dt > 0`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange(
    mesh: &UniformMesh,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    assemble_darcy_forchheimer_exchange_with_dt(
        mesh,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        0.0,
        out_forces,
    )
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` on a serial [`UniformMesh`] with
/// substage timestep `dt` \[s\] (used by [`DragIntegration::PointImplicit`]).
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_with_dt(
    mesh: &UniformMesh,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    dt: f64,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    assemble_darcy_forchheimer_exchange_global_with_dt(
        mesh,
        &global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        dt,
        out_forces,
    )
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` on a (possibly MPI-decomposed)
/// [`UniformMesh`] using explicit evaluation (`dt = 0`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    assemble_darcy_forchheimer_exchange_global_with_dt(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        0.0,
        out_forces,
    )
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` on a (possibly MPI-decomposed)
/// [`UniformMesh`] with substage timestep `dt` \[s\], depositing the
/// equal-and-opposite drag sink into `state.rhs` using the exact same
/// conservative stencil weights `w_{p,c}` as deposition and interpolation.
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global_with_dt(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    dt: f64,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    assemble_darcy_forchheimer_exchange_global_sharpened(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        dt,
        0.0,
        out_forces,
    )
}

/// Part of the drag coefficient of a point that answers to the velocity of one cell alone, for the weight `w` of
/// that cell in the coupled multi-cell solve. A spread point feels a mean velocity: its drag follows no single
/// cell and damps none.
#[inline]
pub(crate) fn coupled_rate_share(w: f64) -> f64 {
    if w > 0.999 {
        w
    } else {
        0.0
    }
}

/// Drag on the gas of each cell \[N/m³\] as `at_rest + rate * velocity`, tangent at the last evaluation.
#[derive(Clone, Debug, Default)]
pub(crate) struct GasDrag {
    pub(crate) at_rest: Vec<Vec3>,
    /// \[kg/(m³ s)\]
    pub(crate) rate: Vec<Vec3>,
}

/// Reusable flat Structure-of-Arrays (SoA) scratch buffers for allocation-free
/// Darcy–Forchheimer drag assembly on CPU and future GPU device paths.
///
/// Registered automatically by [`DarcyForchheimerPlugin`]; once sized to the
/// mesh on the first step, subsequent substages reuse existing capacity with
/// zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct DragScratchBuffers {
    /// Buffered cell-local drag momentum sink (x-component) [N/m³].
    pub drag_rhs_u: Vec<f64>,
    /// Buffered cell-local drag momentum sink (y-component) [N/m³].
    pub drag_rhs_v: Vec<f64>,
    /// Buffered cell-local drag momentum sink (z-component) [N/m³].
    pub drag_rhs_w: Vec<f64>,
    /// Buffered cell-local drag work energy sink [W/m³].
    pub drag_rhs_e: Vec<f64>,
    /// Cell-local cumulative x-axis drag conductance `γ_{c,xx}` [kg/(m³·s)] for
    /// [`DragIntegration::CellExactPointImplicit`].
    pub gamma_cell: Vec<f64>,
    /// Cell-local cumulative y-axis drag conductance `γ_{c,yy}` [kg/(m³·s)] for
    /// [`DragIntegration::CellExactPointImplicit`].
    pub gamma_cell_y: Vec<f64>,
    /// Cell-local cumulative z-axis drag conductance `γ_{c,zz}` [kg/(m³·s)] for
    /// [`DragIntegration::CellExactPointImplicit`].
    pub gamma_cell_z: Vec<f64>,
    /// Cell-local cumulative off-diagonal `γ_{c,xy}` [kg/(m³·s)] for rotated
    /// 3×3 SPD [`DragIntegration::CellExactPointImplicit`].
    pub gamma_cell_xy: Vec<f64>,
    /// Cell-local cumulative off-diagonal `γ_{c,xz}` [kg/(m³·s)] for rotated
    /// 3×3 SPD [`DragIntegration::CellExactPointImplicit`].
    pub gamma_cell_xz: Vec<f64>,
    /// Cell-local cumulative off-diagonal `γ_{c,yz}` [kg/(m³·s)] for rotated
    /// 3×3 SPD [`DragIntegration::CellExactPointImplicit`] and deposited
    /// point-implicit drag preconditioning.
    pub gamma_cell_yz: Vec<f64>,
    /// Whether `gamma_cell*` holds freshly deposited cell-local drag
    /// conductance from the latest drag assembly pass.
    pub gamma_cell_valid: bool,
    /// Reusable per-stage point-force buffer for [`darcy_forchheimer_source_system`].
    pub stage_forces: Vec<PointForce>,
    /// Drag of each cell as a function of its velocity, if something asked for it.
    pub(crate) gas_drag: Option<GasDrag>,
    /// Drag coefficient of each cell \[kg/(m³ s)\] along x, y, z from the coupled multi-cell solve, if
    /// something asked for it.
    pub(crate) coupled_rate: Option<Vec<Vec3>>,

    // ── Coupled multi-cell PointImplicit flat SoA scratch (allocation-free) ──
    pub(crate) cell_touched: Vec<u8>,
    pub(crate) active_cells: Vec<usize>,
    pub(crate) cell_mv: Vec<f64>,
    pub(crate) cell_inv_mv: Vec<f64>,
    pub(crate) cell_u0_x: Vec<f64>,
    pub(crate) cell_u0_y: Vec<f64>,
    pub(crate) cell_u0_z: Vec<f64>,
    pub(crate) cell_rhs_fx: Vec<f64>,
    pub(crate) cell_rhs_fy: Vec<f64>,
    pub(crate) cell_rhs_fz: Vec<f64>,
    pub(crate) cell_du_x: Vec<f64>,
    pub(crate) cell_du_y: Vec<f64>,
    pub(crate) cell_du_z: Vec<f64>,
    pub(crate) cell_du_trial_x: Vec<f64>,
    pub(crate) cell_du_trial_y: Vec<f64>,
    pub(crate) cell_du_trial_z: Vec<f64>,
    pub(crate) cell_res_x: Vec<f64>,
    pub(crate) cell_res_y: Vec<f64>,
    pub(crate) cell_res_z: Vec<f64>,
    pub(crate) cell_wt_fx: Vec<f64>,
    pub(crate) cell_wt_fy: Vec<f64>,
    pub(crate) cell_wt_fz: Vec<f64>,
    pub(crate) cg_z_x: Vec<f64>,
    pub(crate) cg_z_y: Vec<f64>,
    pub(crate) cg_z_z: Vec<f64>,
    pub(crate) cg_r_x: Vec<f64>,
    pub(crate) cg_r_y: Vec<f64>,
    pub(crate) cg_r_z: Vec<f64>,
    pub(crate) cg_p_x: Vec<f64>,
    pub(crate) cg_p_y: Vec<f64>,
    pub(crate) cg_p_z: Vec<f64>,
    pub(crate) cg_ap_x: Vec<f64>,
    pub(crate) cg_ap_y: Vec<f64>,
    pub(crate) cg_ap_z: Vec<f64>,
    pub(crate) cg_dfree_x: Vec<f64>,
    pub(crate) cg_dfree_y: Vec<f64>,
    pub(crate) cg_dfree_z: Vec<f64>,
    pub(crate) pt_beta_dx: Vec<f64>,
    pub(crate) pt_beta_dy: Vec<f64>,
    pub(crate) pt_beta_dz: Vec<f64>,
    pub(crate) pt_beta_bx: Vec<f64>,
    pub(crate) pt_beta_by: Vec<f64>,
    pub(crate) pt_beta_bz: Vec<f64>,
    pub(crate) pt_beta_sec_x: Vec<f64>,
    pub(crate) pt_beta_sec_y: Vec<f64>,
    pub(crate) pt_beta_sec_z: Vec<f64>,
    pub(crate) pt_beta_tan_extra: Vec<f64>,
    pub(crate) pt_dir_x: Vec<f64>,
    pub(crate) pt_dir_y: Vec<f64>,
    pub(crate) pt_dir_z: Vec<f64>,
    pub(crate) pt_f_x: Vec<f64>,
    pub(crate) pt_f_y: Vec<f64>,
    pub(crate) pt_f_z: Vec<f64>,
    pub(crate) pt_f_pi_x: Vec<f64>,
    pub(crate) pt_f_pi_y: Vec<f64>,
    pub(crate) pt_f_pi_z: Vec<f64>,
    pub(crate) pt_us_x: Vec<f64>,
    pub(crate) pt_us_y: Vec<f64>,
    pub(crate) pt_us_z: Vec<f64>,
    pub(crate) pt_rotated: Vec<u8>,
    pub(crate) pt_r00: Vec<f64>,
    pub(crate) pt_r01: Vec<f64>,
    pub(crate) pt_r02: Vec<f64>,
    pub(crate) pt_r10: Vec<f64>,
    pub(crate) pt_r11: Vec<f64>,
    pub(crate) pt_r12: Vec<f64>,
    pub(crate) pt_r20: Vec<f64>,
    pub(crate) pt_r21: Vec<f64>,
    pub(crate) pt_r22: Vec<f64>,
    pub(crate) stencil_offsets: Vec<usize>,
    pub(crate) stencil_cells: Vec<usize>,
    pub(crate) stencil_weights: Vec<f64>,
}

impl DragScratchBuffers {
    /// Before the drag: remember the momentum balance of each cell, if the drag is asked for.
    pub(crate) fn before_gas_drag(&mut self, rhs: &[ConsVar]) {
        if self.gas_drag.is_none() {
            self.coupled_rate = None;
        }
        if let Some(drag) = &mut self.gas_drag {
            drag.at_rest.clear();
            drag.at_rest.extend(rhs.iter().map(|r| [r.rho_u, r.rho_v, r.rho_w]));
            let rate = self.coupled_rate.get_or_insert_default();
            rate.clear();
            rate.resize(rhs.len(), [0.0; 3]);
        }
    }

    /// After the drag: what is left of the balance is the drag, at the velocity where it was evaluated.
    pub(crate) fn after_gas_drag(&mut self, state: &CfdState, dt: f64, integration: DragIntegration) {
        let Some(drag) = &mut self.gas_drag else {
            return;
        };
        drag.rate.resize(state.rhs.len(), [0.0; 3]);
        for (c, (u, r)) in state.u.iter().zip(&state.rhs).enumerate() {
            let force = &mut drag.at_rest[c];
            *force = [force[0] - r.rho_u, force[1] - r.rho_v, force[2] - r.rho_w];
            let velocity = if dt > 0.0 && integration != DragIntegration::Explicit {
                safe_predictor_mass_and_vel(u, r, dt).1
            } else {
                [u.rho_u / u.rho, u.rho_v / u.rho, u.rho_w / u.rho]
            };
            let rate = if self.gamma_cell_valid {
                [self.gamma_cell[c], self.gamma_cell_y[c], self.gamma_cell_z[c]]
            } else {
                self.coupled_rate.as_ref().map_or([0.0; 3], |rate| rate[c])
            };
            drag.rate[c] = rate;
            for axis in 0..3 {
                force[axis] -= rate[axis] * velocity[axis];
            }
        }
    }

    /// Drag coefficient of point `p` \[kg/s\] along x, y, z from the coupled multi-cell solve.
    pub(crate) fn coupled_point_rate(&self, p: usize) -> Vec3 {
        let rate = [self.pt_beta_sec_x[p], self.pt_beta_sec_y[p], self.pt_beta_sec_z[p]];
        if self.pt_rotated[p] == 0 {
            return rate;
        }
        [
            [self.pt_r00[p], self.pt_r01[p], self.pt_r02[p]],
            [self.pt_r10[p], self.pt_r11[p], self.pt_r12[p]],
            [self.pt_r20[p], self.pt_r21[p], self.pt_r22[p]],
        ]
        .map(|r| (0..3).map(|d| r[d] * r[d] * rate[d]).sum())
    }

    /// Ensure all SoA cell columns have length `n_cells` and are zeroed without
    /// reallocating once capacity is sufficient.
    #[inline]
    pub fn prepare_cells(&mut self, n_cells: usize, need_drag_rhs: bool, need_gamma: bool) {
        if need_drag_rhs {
            if self.drag_rhs_u.len() != n_cells {
                self.drag_rhs_u.resize(n_cells, 0.0);
                self.drag_rhs_v.resize(n_cells, 0.0);
                self.drag_rhs_w.resize(n_cells, 0.0);
                self.drag_rhs_e.resize(n_cells, 0.0);
            } else {
                self.drag_rhs_u.fill(0.0);
                self.drag_rhs_v.fill(0.0);
                self.drag_rhs_w.fill(0.0);
                self.drag_rhs_e.fill(0.0);
            }
        }
        if need_gamma {
            if self.gamma_cell.len() != n_cells {
                self.gamma_cell.resize(n_cells, 0.0);
                self.gamma_cell_y.resize(n_cells, 0.0);
                self.gamma_cell_z.resize(n_cells, 0.0);
                self.gamma_cell_xy.resize(n_cells, 0.0);
                self.gamma_cell_xz.resize(n_cells, 0.0);
                self.gamma_cell_yz.resize(n_cells, 0.0);
            } else {
                self.gamma_cell.fill(0.0);
                self.gamma_cell_y.fill(0.0);
                self.gamma_cell_z.fill(0.0);
                self.gamma_cell_xy.fill(0.0);
                self.gamma_cell_xz.fill(0.0);
                self.gamma_cell_yz.fill(0.0);
            }
        }
        self.gamma_cell_valid = false;
    }

    /// Ensure coupled multi-cell `PointImplicit` SoA cell and point buffers have
    /// sufficient length without reallocating once sized.
    pub(crate) fn prepare_coupled_pi(&mut self, n_cells: usize, n_pts: usize) {
        self.gamma_cell_valid = false;
        if self.drag_rhs_u.len() != n_cells {
            self.drag_rhs_u.resize(n_cells, 0.0);
            self.drag_rhs_v.resize(n_cells, 0.0);
            self.drag_rhs_w.resize(n_cells, 0.0);
            self.drag_rhs_e.resize(n_cells, 0.0);
        }
        if self.cell_touched.len() != n_cells {
            self.cell_touched.resize(n_cells, 0);
            self.cell_mv.resize(n_cells, 0.0);
            self.cell_inv_mv.resize(n_cells, 0.0);
            self.cell_u0_x.resize(n_cells, 0.0);
            self.cell_u0_y.resize(n_cells, 0.0);
            self.cell_u0_z.resize(n_cells, 0.0);
            self.cell_rhs_fx.resize(n_cells, 0.0);
            self.cell_rhs_fy.resize(n_cells, 0.0);
            self.cell_rhs_fz.resize(n_cells, 0.0);
            self.cell_du_x.resize(n_cells, 0.0);
            self.cell_du_y.resize(n_cells, 0.0);
            self.cell_du_z.resize(n_cells, 0.0);
            self.cell_du_trial_x.resize(n_cells, 0.0);
            self.cell_du_trial_y.resize(n_cells, 0.0);
            self.cell_du_trial_z.resize(n_cells, 0.0);
            self.cell_res_x.resize(n_cells, 0.0);
            self.cell_res_y.resize(n_cells, 0.0);
            self.cell_res_z.resize(n_cells, 0.0);
            self.cell_wt_fx.resize(n_cells, 0.0);
            self.cell_wt_fy.resize(n_cells, 0.0);
            self.cell_wt_fz.resize(n_cells, 0.0);
            self.cg_z_x.resize(n_cells, 0.0);
            self.cg_z_y.resize(n_cells, 0.0);
            self.cg_z_z.resize(n_cells, 0.0);
            self.cg_r_x.resize(n_cells, 0.0);
            self.cg_r_y.resize(n_cells, 0.0);
            self.cg_r_z.resize(n_cells, 0.0);
            self.cg_p_x.resize(n_cells, 0.0);
            self.cg_p_y.resize(n_cells, 0.0);
            self.cg_p_z.resize(n_cells, 0.0);
            self.cg_ap_x.resize(n_cells, 0.0);
            self.cg_ap_y.resize(n_cells, 0.0);
            self.cg_ap_z.resize(n_cells, 0.0);
            self.cg_dfree_x.resize(n_cells, 0.0);
            self.cg_dfree_y.resize(n_cells, 0.0);
            self.cg_dfree_z.resize(n_cells, 0.0);
        }
        self.active_cells.clear();
        self.pt_beta_dx.resize(n_pts, 0.0);
        self.pt_beta_dy.resize(n_pts, 0.0);
        self.pt_beta_dz.resize(n_pts, 0.0);
        self.pt_beta_bx.resize(n_pts, 0.0);
        self.pt_beta_by.resize(n_pts, 0.0);
        self.pt_beta_bz.resize(n_pts, 0.0);
        self.pt_beta_sec_x.resize(n_pts, 0.0);
        self.pt_beta_sec_y.resize(n_pts, 0.0);
        self.pt_beta_sec_z.resize(n_pts, 0.0);
        self.pt_beta_tan_extra.resize(n_pts, 0.0);
        self.pt_dir_x.resize(n_pts, 0.0);
        self.pt_dir_y.resize(n_pts, 0.0);
        self.pt_dir_z.resize(n_pts, 0.0);
        self.pt_f_x.resize(n_pts, 0.0);
        self.pt_f_y.resize(n_pts, 0.0);
        self.pt_f_z.resize(n_pts, 0.0);
        self.pt_f_pi_x.resize(n_pts, 0.0);
        self.pt_f_pi_y.resize(n_pts, 0.0);
        self.pt_f_pi_z.resize(n_pts, 0.0);
        self.pt_us_x.resize(n_pts, 0.0);
        self.pt_us_y.resize(n_pts, 0.0);
        self.pt_us_z.resize(n_pts, 0.0);
        self.pt_rotated.resize(n_pts, 0);
        self.pt_r00.resize(n_pts, 1.0);
        self.pt_r01.resize(n_pts, 0.0);
        self.pt_r02.resize(n_pts, 0.0);
        self.pt_r10.resize(n_pts, 0.0);
        self.pt_r11.resize(n_pts, 1.0);
        self.pt_r12.resize(n_pts, 0.0);
        self.pt_r20.resize(n_pts, 0.0);
        self.pt_r21.resize(n_pts, 0.0);
        self.pt_r22.resize(n_pts, 1.0);
        self.stencil_offsets.clear();
        self.stencil_offsets.reserve(n_pts + 1);
        self.stencil_cells.clear();
        self.stencil_weights.clear();
    }

    /// Return `(cell_cap, point_cap, stencil_cap, active_cap)` capacities of
    /// the coupled `PointImplicit` SoA scratch buffers (useful for verifying
    /// allocation-free reuse across timesteps).
    #[inline]
    pub fn coupled_scratch_capacities(&self) -> (usize, usize, usize, usize) {
        (
            self.cell_mv.capacity(),
            self.pt_beta_dx.capacity(),
            self.stencil_cells.capacity(),
            self.active_cells.capacity(),
        )
    }
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` with optional conservative
/// impermeable-interface stencil sharpening (`phi_threshold > 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global_sharpened(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    dt: f64,
    phi_threshold: f64,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let mut scratch = DragScratchBuffers::default();
    assemble_darcy_forchheimer_exchange_inner(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        None,
        dt,
        phi_threshold,
        false,
        &mut scratch,
        out_forces,
    )
}

/// Evaluate Darcy–Forchheimer drag + `-V_p ∇p` with an optional temperature-dependent [`Viscosity`] law.
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_with_viscosity(
    mesh: &UniformMesh,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    viscosity_law: Option<Viscosity>,
    dt: f64,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity(
        mesh,
        &global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        viscosity_law,
        dt,
        0.0,
        out_forces,
    )
}

/// Evaluate sharpened Darcy–Forchheimer drag + `-V_p ∇p` on a global grid with an optional [`Viscosity`] law.
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    viscosity_law: Option<Viscosity>,
    dt: f64,
    phi_threshold: f64,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let mut scratch = DragScratchBuffers::default();
    assemble_darcy_forchheimer_exchange_inner(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        viscosity_law,
        dt,
        phi_threshold,
        false,
        &mut scratch,
        out_forces,
    )
}

/// Allocation-free variant of [`assemble_darcy_forchheimer_exchange_global_sharpened`]
/// that reuses flat SoA columns inside `scratch` and populates deposited
/// cell-local tangent drag conductance `gamma_cell*`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    dt: f64,
    phi_threshold: f64,
    scratch: &mut DragScratchBuffers,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    assemble_darcy_forchheimer_exchange_inner(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        None,
        dt,
        phi_threshold,
        true,
        scratch,
        out_forces,
    )
}

/// Allocation-free variant of [`assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity`].
#[allow(clippy::too_many_arguments)]
pub fn assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity_and_scratch(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    viscosity_law: Option<Viscosity>,
    dt: f64,
    phi_threshold: f64,
    scratch: &mut DragScratchBuffers,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    assemble_darcy_forchheimer_exchange_inner(
        mesh,
        global,
        state,
        porosity,
        eos,
        points,
        permeability,
        porosity_cfg,
        drag_cfg,
        viscosity_law,
        dt,
        phi_threshold,
        true,
        scratch,
        out_forces,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_darcy_forchheimer_exchange_inner(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    viscosity_law: Option<Viscosity>,
    dt: f64,
    phi_threshold: f64,
    populate_gamma_cell: bool,
    scratch: &mut DragScratchBuffers,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);
    let use_cell_exact = dt > 0.0
        && (drag_cfg.integration == DragIntegration::CellExactPointImplicit
            || (drag_cfg.integration == DragIntegration::PointImplicit && phi_threshold > 0.0));
    let use_point_implicit = dt > 0.0
        && matches!(
            drag_cfg.integration,
            DragIntegration::PointImplicit | DragIntegration::CellExactPointImplicit
        );

    let n_cells = state.rhs.len();
    if use_point_implicit && !use_cell_exact {
        return assemble_coupled_point_implicit_drag(
            mesh,
            global,
            state,
            porosity,
            eos,
            points,
            permeability,
            porosity_cfg,
            drag_cfg,
            viscosity_law,
            dt,
            scratch,
            out_forces,
        );
    }

    // Buffer drag sinks during point-implicit assembly so every point reads the
    // uncontaminated pre-drag inviscid RHS `state.rhs` regardless of point order.
    // Always prepare `gamma_cell*` so `PointImplicitDragPrecondPlugin` and
    // Darcy-diffusion-aware preconditioners can consume exact deposited
    // cell-local drag conductance from `PointPermeability::laws`.
    let need_gamma = use_cell_exact || populate_gamma_cell;
    scratch.prepare_cells(n_cells, use_point_implicit, need_gamma);

    // Pass 1 (cell-exact point-implicit): accumulate exact cell-local drag
    // conductance `gamma_cell[c] = Σ_p (w̃_{p,c} / V_c) v_bulk_p β_{p,c}` so
    // the cell-local denominator `1 / (1 + dt * gamma_cell[c] / m_pred_c)`
    // guarantees unconditional stability (`λ ∈ (0, 1)`), exact `O(K) -> 0`
    // no-slip inside stiff cells, and machine-precision momentum conservation.
    if use_cell_exact {
        for (idx, p) in points.iter().enumerate() {
            let sx = global.axis_stencil(0, p.pos[0], porosity_cfg.wrap.periodic[0], porosity_cfg.kernel);
            let sy = global.axis_stencil(1, p.pos[1], porosity_cfg.wrap.periodic[1], porosity_cfg.kernel);
            let sz = global.axis_stencil(2, p.pos[2], porosity_cfg.wrap.periodic[2], porosity_cfg.kernel);
            let mut sc = [(0usize, 0.0f64); 27];
            let mut ns = 0usize;
            let mut ws = 0.0f64;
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
                        sc[ns] = (c, w);
                        ns += 1;
                        if phi_threshold > 0.0 && 1.0 - porosity.eps[c] >= phi_threshold {
                            ws += w;
                        }
                    }
                }
            }
            if ns == 0 {
                continue;
            }
            if phi_threshold > 0.0 && ws > 1.0e-14 {
                let inv_ws = 1.0 / ws;
                for entry in &mut sc[..ns] {
                    if 1.0 - porosity.eps[entry.0] >= phi_threshold {
                        entry.1 *= inv_ws;
                    } else {
                        entry.1 = 0.0;
                    }
                }
            }
            let mut eps_p = 0.0;
            for &(c, w) in &sc[..ns] {
                if w > 0.0 {
                    eps_p += w * porosity.eps[c];
                }
            }
            let phi_p = (1.0 - eps_p).max(drag_cfg.phi_min);
            let v_bulk = p.volume / phi_p;
            let law = permeability.law_ref(idx);
            for &(c, w) in &sc[..ns] {
                if w > 0.0 {
                    let ec = porosity.eps[c];
                    let rho_c = (state.u[c].rho / ec).max(1e-30);
                    let (_m_pred_c, u_pred_c) =
                        safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                    let ux = u_pred_c[0] - p.vel[0];
                    let uy = u_pred_c[1] - p.vel[1];
                    let uz = u_pred_c[2] - p.vel[2];
                    let mu_c = eval_cell_drag_mu(viscosity_law, drag_cfg.viscosity, eos, state.u[c], ec);
                    let beta_sym = if law.has_pressure_dependence() {
                        let p_c = eos.pressure(&(state.u[c] * (1.0 / ec)));
                        law.beta_df_tensor_global_at_pressure(
                            ec,
                            rho_c,
                            p_c,
                            mu_c,
                            [ux, uy, uz],
                        )
                    } else {
                        law.beta_df_tensor_global(ec, rho_c, mu_c, [ux, uy, uz])
                    };
                    let factor = w * (v_bulk / mesh.cell_volume(c));
                    scratch.gamma_cell[c] += factor * beta_sym[0];
                    scratch.gamma_cell_y[c] += factor * beta_sym[1];
                    scratch.gamma_cell_z[c] += factor * beta_sym[2];
                    scratch.gamma_cell_xy[c] += factor * beta_sym[3];
                    scratch.gamma_cell_xz[c] += factor * beta_sym[4];
                    scratch.gamma_cell_yz[c] += factor * beta_sym[5];
                }
            }
        }
    }

    out_forces.clear();
    out_forces.reserve(points.len());

    let mut totals = DragExchangeTotals::default();

    for (idx, p) in points.iter().enumerate() {
        let sx = global.axis_stencil(0, p.pos[0], porosity_cfg.wrap.periodic[0], porosity_cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], porosity_cfg.wrap.periodic[1], porosity_cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], porosity_cfg.wrap.periodic[2], porosity_cfg.kernel);

        let mut stencil_cells = [(0usize, 0.0f64); 27];
        let mut stencil_ijk = [(0usize, 0usize, 0usize); 27];
        let mut n_stencil = 0usize;
        let mut w_solid_sum = 0.0f64;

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
                    stencil_ijk[n_stencil] = (li, lj, lk);
                    n_stencil += 1;
                    if phi_threshold > 0.0 && 1.0 - porosity.eps[c] >= phi_threshold {
                        w_solid_sum += w;
                    }
                }
            }
        }

        if n_stencil == 0 {
            out_forces.push(PointForce::default());
            continue;
        }

        if phi_threshold > 0.0 && w_solid_sum > 1.0e-14 {
            let inv_ws = 1.0 / w_solid_sum;
            for entry in &mut stencil_cells[..n_stencil] {
                if 1.0 - porosity.eps[entry.0] >= phi_threshold {
                    entry.1 *= inv_ws;
                } else {
                    entry.1 = 0.0;
                }
            }
        }

        // 1. Gather intrinsic gas state and pressure gradient using adjoint weights.
        let mut rho = 0.0;
        let mut p_gas = 0.0;
        let mut t_gas = 0.0;
        let mut u_g = [0.0; 3];
        let mut m_g_pred = 0.0;
        let mut u_g_pred = [0.0; 3];
        let mut eps = 0.0;
        let mut grad_p = [0.0; 3];

        for s in 0..n_stencil {
            let (c, w) = stencil_cells[s];
            if w == 0.0 {
                continue;
            }
            let (li, lj, lk) = stencil_ijk[s];
            let ec = porosity.eps[c];
            let u_intr = state.u[c] * (1.0 / ec);
            let prim = eos.cons_to_prim(&u_intr);
            let gp = cell_pressure_gradient(mesh, state, porosity, eos, li, lj, lk);

            rho += w * prim.rho;
            p_gas += w * prim.p;
            t_gas += w * prim.t;
            u_g[0] += w * prim.u;
            u_g[1] += w * prim.v;
            u_g[2] += w * prim.w;
            eps += w * ec;
            grad_p[0] += w * gp[0];
            grad_p[1] += w * gp[1];
            grad_p[2] += w * gp[2];

            if use_point_implicit {
                let (m_pred_c, u_pred_c) =
                    safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                m_g_pred += w * m_pred_c;
                u_g_pred[0] += w * u_pred_c[0];
                u_g_pred[1] += w * u_pred_c[1];
                u_g_pred[2] += w * u_pred_c[2];
            }
        }

        // 2. Evaluate per-point Darcy–Forchheimer drag + pressure-gradient force,
        //    and deposit exact equal-and-opposite drag sink into CFD cells.
        let law = permeability.law_ref(idx);
        let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
        let v_bulk = p.volume / phi_p;
        let f_pgrad = if drag_cfg.include_pressure_grad {
            [
                -p.volume * grad_p[0],
                -p.volume * grad_p[1],
                -p.volume * grad_p[2],
            ]
        } else {
            [0.0; 3]
        };

        let f_drag = if use_cell_exact {
            // Cell-exact point-implicit drag deposition: each cell `c` uses its
            // own cumulative drag conductance `gamma_cell[c]` and predicted mass
            // `m_pred_c`, driving steady-state solid-cell velocity to `O(K) -> 0`
            // while conserving momentum identically (`Σ f_drag_p + Σ V_c s_c == 0`).
            let mut f_sum = [0.0f64; 3];
            for &(c, w) in &stencil_cells[..n_stencil] {
                if w <= 0.0 {
                    continue;
                }
                let vc = mesh.cell_volume(c);
                let inv_vc = 1.0 / vc;
                let ec = porosity.eps[c];
                let rho_c = (state.u[c].rho / ec).max(1e-30);
                let (m_pred_c, u_pred_c) =
                    safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                let inv_m = 1.0 / m_pred_c;
                let ux = u_pred_c[0] - p.vel[0];
                let uy = u_pred_c[1] - p.vel[1];
                let uz = u_pred_c[2] - p.vel[2];
                let mu_c = eval_cell_drag_mu(viscosity_law, drag_cfg.viscosity, eos, state.u[c], ec);
                let beta_sym = if law.has_pressure_dependence() {
                    let p_c = eos.pressure(&(state.u[c] * (1.0 / ec)));
                    law.beta_df_tensor_global_at_pressure(
                        ec,
                        rho_c,
                        p_c,
                        mu_c,
                        [ux, uy, uz],
                    )
                } else {
                    law.beta_df_tensor_global(ec, rho_c, mu_c, [ux, uy, uz])
                };
                let w_vb = w * v_bulk;
                let dt_inv_m = dt * inv_m;
                let a_sym = [
                    1.0 + dt_inv_m * scratch.gamma_cell[c],
                    1.0 + dt_inv_m * scratch.gamma_cell_y[c],
                    1.0 + dt_inv_m * scratch.gamma_cell_z[c],
                    dt_inv_m * scratch.gamma_cell_xy[c],
                    dt_inv_m * scratch.gamma_cell_xz[c],
                    dt_inv_m * scratch.gamma_cell_yz[c],
                ];
                let u_rel_new = solve_spd_3x3(a_sym, [ux, uy, uz]);
                let f_dens = sym3_matvec(beta_sym, u_rel_new);
                let [fx, fy, fz] = [w_vb * f_dens[0], w_vb * f_dens[1], w_vb * f_dens[2]];
                f_sum[0] += fx;
                f_sum[1] += fy;
                f_sum[2] += fz;
                scratch.drag_rhs_u[c] += fx * inv_vc;
                scratch.drag_rhs_v[c] += fy * inv_vc;
                scratch.drag_rhs_w[c] += fz * inv_vc;
                if drag_cfg.include_drag_work {
                    let dw = fx * p.vel[0] + fy * p.vel[1] + fz * p.vel[2];
                    scratch.drag_rhs_e[c] += dw * inv_vc;
                }
                totals.cfd_drag_sink[0] -= fx;
                totals.cfd_drag_sink[1] -= fy;
                totals.cfd_drag_sink[2] -= fz;
            }
            f_sum
        } else {
            let mu_p = drag_cfg.mu_at(viscosity_law, t_gas);
            let f_drag = if use_point_implicit {
                let u_rel_pred = [
                    u_g_pred[0] - p.vel[0],
                    u_g_pred[1] - p.vel[1],
                    u_g_pred[2] - p.vel[2],
                ];
                let pi = point_implicit_darcy_forchheimer_at_pressure(
                    law,
                    eps,
                    rho,
                    p_gas,
                    mu_p,
                    m_g_pred,
                    u_rel_pred,
                    dt,
                );
                [
                    v_bulk * pi.force_density[0],
                    v_bulk * pi.force_density[1],
                    v_bulk * pi.force_density[2],
                ]
            } else {
                let u_rel = [u_g[0] - p.vel[0], u_g[1] - p.vel[1], u_g[2] - p.vel[2]];
                if law.has_rotation() {
                    let fd = law.drag_force_density_at_pressure(
                        eps,
                        rho,
                        p_gas,
                        mu_p,
                        u_rel,
                    );
                    [v_bulk * fd[0], v_bulk * fd[1], v_bulk * fd[2]]
                } else {
                    let beta = law.beta_df_tensor_at_pressure(
                        eps,
                        rho,
                        p_gas,
                        mu_p,
                        u_rel,
                    );
                    [
                        v_bulk * beta[0] * u_rel[0],
                        v_bulk * beta[1] * u_rel[1],
                        v_bulk * beta[2] * u_rel[2],
                    ]
                }
            };

            let drag_work = if drag_cfg.include_drag_work {
                f_drag[0] * p.vel[0] + f_drag[1] * p.vel[1] + f_drag[2] * p.vel[2]
            } else {
                0.0
            };

            // 3. Deposit exact equal-and-opposite drag sink into CFD cells and
            //    (when reusing scratch) accumulate deposited cell-local tangent
            //    drag conductance `gamma_cell[c] = Σ_p (w_{p,c} / V_c) v_bulk_p B_tan,p`.
            let beta_tan = if populate_gamma_cell {
                let u_rel_tan = [u_g[0] - p.vel[0], u_g[1] - p.vel[1], u_g[2] - p.vel[2]];
                law.beta_df_tangent_tensor_global_at_pressure(
                    eps,
                    rho,
                    p_gas,
                    mu_p,
                    u_rel_tan,
                )
            } else {
                [0.0; 6]
            };
            for &(c, w) in &stencil_cells[..n_stencil] {
                if w <= 0.0 {
                    continue;
                }
                let inv_vc = 1.0 / mesh.cell_volume(c);
                let w_inv_v = w * inv_vc;
                if populate_gamma_cell {
                    let g_fac = w_inv_v * v_bulk;
                    scratch.gamma_cell[c] += g_fac * beta_tan[0];
                    scratch.gamma_cell_y[c] += g_fac * beta_tan[1];
                    scratch.gamma_cell_z[c] += g_fac * beta_tan[2];
                    scratch.gamma_cell_xy[c] += g_fac * beta_tan[3];
                    scratch.gamma_cell_xz[c] += g_fac * beta_tan[4];
                    scratch.gamma_cell_yz[c] += g_fac * beta_tan[5];
                }
                if use_point_implicit {
                    scratch.drag_rhs_u[c] += f_drag[0] * w_inv_v;
                    scratch.drag_rhs_v[c] += f_drag[1] * w_inv_v;
                    scratch.drag_rhs_w[c] += f_drag[2] * w_inv_v;
                    if drag_cfg.include_drag_work {
                        scratch.drag_rhs_e[c] += drag_work * w_inv_v;
                    }
                } else {
                    state.rhs[c].rho_u -= f_drag[0] * w_inv_v;
                    state.rhs[c].rho_v -= f_drag[1] * w_inv_v;
                    state.rhs[c].rho_w -= f_drag[2] * w_inv_v;
                    if drag_cfg.include_drag_work {
                        state.rhs[c].rho_e -= drag_work * w_inv_v;
                    }
                }
                totals.cfd_drag_sink[0] -= w * f_drag[0];
                totals.cfd_drag_sink[1] -= w * f_drag[1];
                totals.cfd_drag_sink[2] -= w * f_drag[2];
            }
            f_drag
        };

        totals.pd_drag_force[0] += f_drag[0];
        totals.pd_drag_force[1] += f_drag[1];
        totals.pd_drag_force[2] += f_drag[2];
        totals.pd_pgrad_force[0] += f_pgrad[0];
        totals.pd_pgrad_force[1] += f_pgrad[1];
        totals.pd_pgrad_force[2] += f_pgrad[2];

        out_forces.push(PointForce {
            drag: f_drag,
            pressure_grad: f_pgrad,
        });
    }

    if use_point_implicit {
        for c in 0..n_cells {
            state.rhs[c].rho_u -= scratch.drag_rhs_u[c];
            state.rhs[c].rho_v -= scratch.drag_rhs_v[c];
            state.rhs[c].rho_w -= scratch.drag_rhs_w[c];
            state.rhs[c].rho_e -= scratch.drag_rhs_e[c];
        }
    }

    scratch.gamma_cell_valid = need_gamma;

    totals
}

/// Evaluate coupled multi-cell point-implicit state at cell velocity increment
/// `du` (`u^* = u_0 + du`), updating per-point drag forces `pt_f`, tangent
/// parameters `(pt_beta_sec, pt_beta_tan_extra, pt_dir)`, scattered forces
/// `cell_wt_f`, and force-unit Newton residuals `cell_res`.
///
/// Returns `(res_norm, f_scale, j_total)` where `j_total` is the strictly
/// convex variational energy whose negative gradient is `cell_res`.
#[allow(clippy::too_many_arguments)]
fn eval_coupled_pi_state(
    scratch: &mut DragScratchBuffers,
    use_trial: bool,
    n_pts: usize,
    dt: f64,
) -> (f64, f64, f64) {
    let active = scratch.active_cells.as_slice();
    for &c in active {
        scratch.cell_wt_fx[c] = 0.0;
        scratch.cell_wt_fy[c] = 0.0;
        scratch.cell_wt_fz[c] = 0.0;
    }

    let (du_x, du_y, du_z) = if use_trial {
        (
            scratch.cell_du_trial_x.as_slice(),
            scratch.cell_du_trial_y.as_slice(),
            scratch.cell_du_trial_z.as_slice(),
        )
    } else {
        (
            scratch.cell_du_x.as_slice(),
            scratch.cell_du_y.as_slice(),
            scratch.cell_du_z.as_slice(),
        )
    };
    let u0_x = scratch.cell_u0_x.as_slice();
    let u0_y = scratch.cell_u0_y.as_slice();
    let u0_z = scratch.cell_u0_z.as_slice();
    let offsets = scratch.stencil_offsets.as_slice();
    let s_cells = scratch.stencil_cells.as_slice();
    let s_weights = scratch.stencil_weights.as_slice();

    let mut j_pts = 0.0f64;
    for p in 0..n_pts {
        let s0 = offsets[p];
        let s1 = offsets[p + 1];
        if s0 == s1 {
            scratch.pt_f_x[p] = 0.0;
            scratch.pt_f_y[p] = 0.0;
            scratch.pt_f_z[p] = 0.0;
            scratch.pt_beta_sec_x[p] = 0.0;
            scratch.pt_beta_sec_y[p] = 0.0;
            scratch.pt_beta_sec_z[p] = 0.0;
            scratch.pt_beta_tan_extra[p] = 0.0;
            scratch.pt_dir_x[p] = 0.0;
            scratch.pt_dir_y[p] = 0.0;
            scratch.pt_dir_z[p] = 0.0;
            continue;
        }
        let mut ugx = 0.0;
        let mut ugy = 0.0;
        let mut ugz = 0.0;
        for s in s0..s1 {
            let c = s_cells[s];
            let w = s_weights[s];
            ugx += w * (u0_x[c] + du_x[c]);
            ugy += w * (u0_y[c] + du_y[c]);
            ugz += w * (u0_z[c] + du_z[c]);
        }
        let rx_g = ugx - scratch.pt_us_x[p];
        let ry_g = ugy - scratch.pt_us_y[p];
        let rz_g = ugz - scratch.pt_us_z[p];
        let rotated = scratch.pt_rotated[p] != 0;
        let (rx, ry, rz) = if rotated {
            (
                scratch.pt_r00[p] * rx_g + scratch.pt_r10[p] * ry_g + scratch.pt_r20[p] * rz_g,
                scratch.pt_r01[p] * rx_g + scratch.pt_r11[p] * ry_g + scratch.pt_r21[p] * rz_g,
                scratch.pt_r02[p] * rx_g + scratch.pt_r12[p] * ry_g + scratch.pt_r22[p] * rz_g,
            )
        } else {
            (rx_g, ry_g, rz_g)
        };
        let bdx = scratch.pt_beta_dx[p];
        let bdy = scratch.pt_beta_dy[p];
        let bdz = scratch.pt_beta_dz[p];
        let bx = scratch.pt_beta_bx[p];
        let by = scratch.pt_beta_by[p];
        let bz = scratch.pt_beta_bz[p];
        let s_sq = bx * rx * rx + by * ry * ry + bz * rz * rz;
        let s_val = s_sq.sqrt();
        let bsec_x = bdx + s_val * bx;
        let bsec_y = bdy + s_val * by;
        let bsec_z = bdz + s_val * bz;
        let fx_l = bsec_x * rx;
        let fy_l = bsec_y * ry;
        let fz_l = bsec_z * rz;
        let (fx, fy, fz) = if rotated {
            (
                scratch.pt_r00[p] * fx_l + scratch.pt_r01[p] * fy_l + scratch.pt_r02[p] * fz_l,
                scratch.pt_r10[p] * fx_l + scratch.pt_r11[p] * fy_l + scratch.pt_r12[p] * fz_l,
                scratch.pt_r20[p] * fx_l + scratch.pt_r21[p] * fy_l + scratch.pt_r22[p] * fz_l,
            )
        } else {
            (fx_l, fy_l, fz_l)
        };

        scratch.pt_f_x[p] = fx;
        scratch.pt_f_y[p] = fy;
        scratch.pt_f_z[p] = fz;
        scratch.pt_beta_sec_x[p] = bsec_x;
        scratch.pt_beta_sec_y[p] = bsec_y;
        scratch.pt_beta_sec_z[p] = bsec_z;
        scratch.pt_beta_tan_extra[p] = s_val;
        if s_val > 1.0e-30 {
            let inv_s = 1.0 / s_val;
            scratch.pt_dir_x[p] = bx * rx * inv_s;
            scratch.pt_dir_y[p] = by * ry * inv_s;
            scratch.pt_dir_z[p] = bz * rz * inv_s;
        } else {
            scratch.pt_dir_x[p] = 0.0;
            scratch.pt_dir_y[p] = 0.0;
            scratch.pt_dir_z[p] = 0.0;
        }
        j_pts += 0.5 * (bdx * rx * rx + bdy * ry * ry + bdz * rz * rz)
            + (1.0 / 3.0) * s_sq * s_val;

        for s in s0..s1 {
            let c = s_cells[s];
            let w = s_weights[s];
            scratch.cell_wt_fx[c] += w * fx;
            scratch.cell_wt_fy[c] += w * fy;
            scratch.cell_wt_fz[c] += w * fz;
        }
    }

    let inv_dt = 1.0 / dt;
    let mut res_sq = 0.0f64;
    let mut rhs_sq = 0.0f64;
    let mut wtf_sq = 0.0f64;
    let mut j_cell = 0.0f64;
    for &c in active {
        let dux = du_x[c];
        let duy = du_y[c];
        let duz = du_z[c];
        let mv_over_dt = scratch.cell_mv[c] * inv_dt;
        let rfx = scratch.cell_rhs_fx[c];
        let rfy = scratch.cell_rhs_fy[c];
        let rfz = scratch.cell_rhs_fz[c];
        let wfx = scratch.cell_wt_fx[c];
        let wfy = scratch.cell_wt_fy[c];
        let wfz = scratch.cell_wt_fz[c];
        let rx = rfx - mv_over_dt * dux - wfx;
        let ry = rfy - mv_over_dt * duy - wfy;
        let rz = rfz - mv_over_dt * duz - wfz;
        scratch.cell_res_x[c] = rx;
        scratch.cell_res_y[c] = ry;
        scratch.cell_res_z[c] = rz;
        res_sq += rx * rx + ry * ry + rz * rz;
        rhs_sq += rfx * rfx + rfy * rfy + rfz * rfz;
        wtf_sq += wfx * wfx + wfy * wfy + wfz * wfz;
        j_cell += 0.5 * mv_over_dt * (dux * dux + duy * duy + duz * duz)
            - (rfx * dux + rfy * duy + rfz * duz);
    }

    let res_norm = res_sq.sqrt();
    let f_scale = rhs_sq.max(wtf_sq).sqrt().max(1.0e-30);
    (res_norm, f_scale, j_cell + j_pts)
}

/// Matrix-free coupled multi-cell point-implicit Darcy–Forchheimer solver.
///
/// Solves the exact strictly convex backward-Euler system
/// ```text
///   (m_c^pred V_c / dt) (u_c^* - u_c) + Σ_p w_{p,c} F_p(u^*) = V_c (R_mom,c^inv - u_c R_rho,c^inv),
///   F_p(u^*) = V_{bulk,p} (β_{D,p} + β_{I,p} |r_p|) r_p,   r_p = (W u^*)_p - u_{s,p},
/// ```
/// using allocation-free flat SoA Newton + range-projected mass-weighted CG
/// with zero `f64` atomics.
///
/// Fast paths:
/// - Exits in 0 iterations when `W W^T = I` (non-overlapping single-cell
///   stencils or uniform states) via the scalar `point_implicit_darcy_forchheimer`
///   initial guess.
/// - Exits in 0 iterations at an exact steady-state fixed point (`du = 0`),
///   eliminating the `O(dt β / ρ)` multi-cell stencil overlap bias completely.
#[allow(clippy::too_many_arguments)]
fn assemble_coupled_point_implicit_drag(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &mut CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    permeability: &PointPermeability,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    viscosity_law: Option<Viscosity>,
    dt: f64,
    scratch: &mut DragScratchBuffers,
    out_forces: &mut Vec<PointForce>,
) -> DragExchangeTotals {
    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);
    let n_cells = state.rhs.len();
    let n_pts = points.len();

    scratch.prepare_coupled_pi(n_cells, n_pts);
    out_forces.clear();
    out_forces.reserve(n_pts);

    let mut totals = DragExchangeTotals::default();
    let mut any_drag = false;

    // Pass 1: gather per-point gas state, cache flat CSR stencil, collect
    // active cells, compute pressure-gradient force and scalar PI initial guess.
    scratch.stencil_offsets.push(0);
    for (idx, p) in points.iter().enumerate() {
        let sx = global.axis_stencil(
            0,
            p.pos[0],
            porosity_cfg.wrap.periodic[0],
            porosity_cfg.kernel,
        );
        let sy = global.axis_stencil(
            1,
            p.pos[1],
            porosity_cfg.wrap.periodic[1],
            porosity_cfg.kernel,
        );
        let sz = global.axis_stencil(
            2,
            p.pos[2],
            porosity_cfg.wrap.periodic[2],
            porosity_cfg.kernel,
        );

        let s_start = scratch.stencil_cells.len();
        let mut rho = 0.0;
        let mut p_gas = 0.0;
        let mut t_gas = 0.0;
        let mut eps = 0.0;
        let mut grad_p = [0.0; 3];
        let mut m_g_pred = 0.0;
        let mut u_g_pred = [0.0; 3];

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
                    if w == 0.0 {
                        continue;
                    }
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    scratch.stencil_cells.push(c);
                    scratch.stencil_weights.push(w);
                    if scratch.cell_touched[c] == 0 {
                        scratch.cell_touched[c] = 1;
                        scratch.active_cells.push(c);
                    }

                    let ec = porosity.eps[c];
                    let u_intr = state.u[c] * (1.0 / ec);
                    let prim = eos.cons_to_prim(&u_intr);
                    let gp = cell_pressure_gradient(mesh, state, porosity, eos, li, lj, lk);

                    rho += w * prim.rho;
                    p_gas += w * prim.p;
                    t_gas += w * prim.t;
                    eps += w * ec;
                    grad_p[0] += w * gp[0];
                    grad_p[1] += w * gp[1];
                    grad_p[2] += w * gp[2];

                    let (m_pred_c, u_pred_c) =
                        safe_predictor_mass_and_vel(&state.u[c], &state.rhs[c], dt);
                    m_g_pred += w * m_pred_c;
                    u_g_pred[0] += w * u_pred_c[0];
                    u_g_pred[1] += w * u_pred_c[1];
                    u_g_pred[2] += w * u_pred_c[2];
                }
            }
        }
        scratch.stencil_offsets.push(scratch.stencil_cells.len());

        if scratch.stencil_cells.len() == s_start {
            scratch.pt_beta_dx[idx] = 0.0;
            scratch.pt_beta_dy[idx] = 0.0;
            scratch.pt_beta_dz[idx] = 0.0;
            scratch.pt_beta_bx[idx] = 0.0;
            scratch.pt_beta_by[idx] = 0.0;
            scratch.pt_beta_bz[idx] = 0.0;
            scratch.pt_us_x[idx] = p.vel[0];
            scratch.pt_us_y[idx] = p.vel[1];
            scratch.pt_us_z[idx] = p.vel[2];
            scratch.pt_rotated[idx] = 0;
            scratch.pt_f_pi_x[idx] = 0.0;
            scratch.pt_f_pi_y[idx] = 0.0;
            scratch.pt_f_pi_z[idx] = 0.0;
            out_forces.push(PointForce::default());
            continue;
        }

        let law = permeability.law_ref(idx);
        let phi_p = (1.0 - eps).max(drag_cfg.phi_min);
        let v_bulk = p.volume / phi_p;
        let eps_c = eps.clamp(1e-6, 1.0);
        let (inv_k, beta_f) = law.inv_k_and_beta_f_tensor_at_pressure(eps_c, p_gas);
        let eps2 = eps_c * eps_c;
        let mu_p = drag_cfg.mu_at(viscosity_law, t_gas);
        let d_scale = v_bulk * eps2 * mu_p;
        let i_scale = v_bulk * eps2 * eps_c * rho;
        let bd = [d_scale * inv_k[0], d_scale * inv_k[1], d_scale * inv_k[2]];
        let bi = [i_scale * beta_f[0], i_scale * beta_f[1], i_scale * beta_f[2]];
        if bd[0] > 0.0 || bd[1] > 0.0 || bd[2] > 0.0 || bi[0] > 0.0 || bi[1] > 0.0 || bi[2] > 0.0 {
            any_drag = true;
        }
        let b_forch = anisotropic_forchheimer_b(bi);
        scratch.pt_beta_dx[idx] = bd[0];
        scratch.pt_beta_dy[idx] = bd[1];
        scratch.pt_beta_dz[idx] = bd[2];
        scratch.pt_beta_bx[idx] = b_forch[0];
        scratch.pt_beta_by[idx] = b_forch[1];
        scratch.pt_beta_bz[idx] = b_forch[2];
        scratch.pt_us_x[idx] = p.vel[0];
        scratch.pt_us_y[idx] = p.vel[1];
        scratch.pt_us_z[idx] = p.vel[2];
        if let Some(rot) = law.principal_rotation().filter(|r| !r.is_identity()) {
            let rm = rot.as_row_major();
            scratch.pt_rotated[idx] = 1;
            scratch.pt_r00[idx] = rm[0];
            scratch.pt_r01[idx] = rm[1];
            scratch.pt_r02[idx] = rm[2];
            scratch.pt_r10[idx] = rm[3];
            scratch.pt_r11[idx] = rm[4];
            scratch.pt_r12[idx] = rm[5];
            scratch.pt_r20[idx] = rm[6];
            scratch.pt_r21[idx] = rm[7];
            scratch.pt_r22[idx] = rm[8];
        } else {
            scratch.pt_rotated[idx] = 0;
        }

        let u_rel_pred = [
            u_g_pred[0] - p.vel[0],
            u_g_pred[1] - p.vel[1],
            u_g_pred[2] - p.vel[2],
        ];
        let pi = point_implicit_darcy_forchheimer_at_pressure(
            law,
            eps,
            rho,
            p_gas,
            mu_p,
            m_g_pred,
            u_rel_pred,
            dt,
        );
        scratch.pt_f_pi_x[idx] = v_bulk * pi.force_density[0];
        scratch.pt_f_pi_y[idx] = v_bulk * pi.force_density[1];
        scratch.pt_f_pi_z[idx] = v_bulk * pi.force_density[2];

        let f_pgrad = if drag_cfg.include_pressure_grad {
            [
                -p.volume * grad_p[0],
                -p.volume * grad_p[1],
                -p.volume * grad_p[2],
            ]
        } else {
            [0.0; 3]
        };
        totals.pd_pgrad_force[0] += f_pgrad[0];
        totals.pd_pgrad_force[1] += f_pgrad[1];
        totals.pd_pgrad_force[2] += f_pgrad[2];
        out_forces.push(PointForce {
            drag: [0.0; 3],
            pressure_grad: f_pgrad,
        });
    }

    if !any_drag || scratch.active_cells.is_empty() {
        for &c in &scratch.active_cells {
            scratch.cell_touched[c] = 0;
        }
        return totals;
    }

    // Pass 2: precompute active-cell bulk masses, pre-drag velocities, and
    // cancellation-free velocity-space inviscid forces.
    for &c in &scratch.active_cells {
        let vc = mesh.cell_volume(c);
        let m_raw = state.u[c].rho;
        let m_c = m_raw.max(1e-30);
        let inv_mc = 1.0 / m_c;
        let ux = state.u[c].rho_u * inv_mc;
        let uy = state.u[c].rho_v * inv_mc;
        let uz = state.u[c].rho_w * inv_mc;

        let m_pred_raw = m_raw + dt * state.rhs[c].rho;
        let m_floor = if m_raw > 0.0 {
            (0.25 * m_raw).max(1e-30)
        } else {
            1e-30
        };
        let m_pred = m_pred_raw.max(m_floor);
        let mv = m_pred * vc;
        scratch.cell_mv[c] = mv;
        scratch.cell_inv_mv[c] = 1.0 / mv;
        scratch.cell_u0_x[c] = ux;
        scratch.cell_u0_y[c] = uy;
        scratch.cell_u0_z[c] = uz;

        scratch.cell_rhs_fx[c] = vc * (state.rhs[c].rho_u - ux * state.rhs[c].rho);
        scratch.cell_rhs_fy[c] = vc * (state.rhs[c].rho_v - uy * state.rhs[c].rho);
        scratch.cell_rhs_fz[c] = vc * (state.rhs[c].rho_w - uz * state.rhs[c].rho);
        scratch.cell_wt_fx[c] = 0.0;
        scratch.cell_wt_fy[c] = 0.0;
        scratch.cell_wt_fz[c] = 0.0;
    }

    // Build scalar-PI initial guess du_pi = dt * (M V)^{-1} (rhs_f - W^T F_pi).
    for p in 0..n_pts {
        let s0 = scratch.stencil_offsets[p];
        let s1 = scratch.stencil_offsets[p + 1];
        let fx = scratch.pt_f_pi_x[p];
        let fy = scratch.pt_f_pi_y[p];
        let fz = scratch.pt_f_pi_z[p];
        for s in s0..s1 {
            let c = scratch.stencil_cells[s];
            let w = scratch.stencil_weights[s];
            scratch.cell_wt_fx[c] += w * fx;
            scratch.cell_wt_fy[c] += w * fy;
            scratch.cell_wt_fz[c] += w * fz;
        }
    }
    for &c in &scratch.active_cells {
        let k = dt * scratch.cell_inv_mv[c];
        scratch.cell_du_trial_x[c] = k * (scratch.cell_rhs_fx[c] - scratch.cell_wt_fx[c]);
        scratch.cell_du_trial_y[c] = k * (scratch.cell_rhs_fy[c] - scratch.cell_wt_fy[c]);
        scratch.cell_du_trial_z[c] = k * (scratch.cell_rhs_fz[c] - scratch.cell_wt_fz[c]);
    }

    let (res_pi, scale_pi, j_pi) = eval_coupled_pi_state(scratch, true, n_pts, dt);

    // Fast path 1: scalar PI is already exact (W W^T = I or uniform state).
    let mut need_newton = res_pi > 1.0e-13 * scale_pi;
    let (mut res_curr, mut scale_curr, mut j_curr) = (res_pi, scale_pi, j_pi);

    if need_newton {
        for &c in &scratch.active_cells {
            scratch.cell_du_x[c] = 0.0;
            scratch.cell_du_y[c] = 0.0;
            scratch.cell_du_z[c] = 0.0;
        }
        let (res_0, scale_0, j_0) = eval_coupled_pi_state(scratch, false, n_pts, dt);
        if res_0 <= 1.0e-13 * scale_0 {
            // Fast path 2: already at exact discrete steady state (du = 0).
            need_newton = false;
        } else if j_pi < j_0 || (j_pi == j_0 && res_pi < res_0) {
            for &c in &scratch.active_cells {
                scratch.cell_du_x[c] = scratch.cell_du_trial_x[c];
                scratch.cell_du_y[c] = scratch.cell_du_trial_y[c];
                scratch.cell_du_z[c] = scratch.cell_du_trial_z[c];
            }
            let (r, s, j) = eval_coupled_pi_state(scratch, false, n_pts, dt);
            res_curr = r;
            scale_curr = s;
            j_curr = j;
        } else {
            res_curr = res_0;
            scale_curr = scale_0;
            j_curr = j_0;
        }
    }

    // Pass 3: Newton + range-projected mass-weighted CG for the strictly convex
    // coupled cell-point system.
    if need_newton {
        let max_cg = (scratch.active_cells.len() * 3).clamp(32, 256);
        for _newton in 0..25 {
            if res_curr <= 1.0e-12 * scale_curr {
                break;
            }

            // Compute free step dfree = dt * (M V)^{-1} res and range-projected
            // RHS b = -dt * W^T (D_tan W dfree) in cg_r.
            for &c in &scratch.active_cells {
                let k = dt * scratch.cell_inv_mv[c];
                scratch.cg_dfree_x[c] = k * scratch.cell_res_x[c];
                scratch.cg_dfree_y[c] = k * scratch.cell_res_y[c];
                scratch.cg_dfree_z[c] = k * scratch.cell_res_z[c];
                scratch.cg_r_x[c] = 0.0;
                scratch.cg_r_y[c] = 0.0;
                scratch.cg_r_z[c] = 0.0;
                scratch.cg_z_x[c] = 0.0;
                scratch.cg_z_y[c] = 0.0;
                scratch.cg_z_z[c] = 0.0;
            }
            for p in 0..n_pts {
                let s0 = scratch.stencil_offsets[p];
                let s1 = scratch.stencil_offsets[p + 1];
                if s0 == s1 {
                    continue;
                }
                let mut qx = 0.0;
                let mut qy = 0.0;
                let mut qz = 0.0;
                for s in s0..s1 {
                    let c = scratch.stencil_cells[s];
                    let w = scratch.stencil_weights[s];
                    qx += w * scratch.cg_dfree_x[c];
                    qy += w * scratch.cg_dfree_y[c];
                    qz += w * scratch.cg_dfree_z[c];
                }
                let bsec_x = scratch.pt_beta_sec_x[p];
                let bsec_y = scratch.pt_beta_sec_y[p];
                let bsec_z = scratch.pt_beta_sec_z[p];
                let bext = scratch.pt_beta_tan_extra[p];
                let (gx, gy, gz) = if scratch.pt_rotated[p] != 0 {
                    let qlx =
                        scratch.pt_r00[p] * qx + scratch.pt_r10[p] * qy + scratch.pt_r20[p] * qz;
                    let qly =
                        scratch.pt_r01[p] * qx + scratch.pt_r11[p] * qy + scratch.pt_r21[p] * qz;
                    let qlz =
                        scratch.pt_r02[p] * qx + scratch.pt_r12[p] * qy + scratch.pt_r22[p] * qz;
                    let dq = scratch.pt_dir_x[p] * qlx
                        + scratch.pt_dir_y[p] * qly
                        + scratch.pt_dir_z[p] * qlz;
                    let glx = -dt * (bsec_x * qlx + bext * dq * scratch.pt_dir_x[p]);
                    let gly = -dt * (bsec_y * qly + bext * dq * scratch.pt_dir_y[p]);
                    let glz = -dt * (bsec_z * qlz + bext * dq * scratch.pt_dir_z[p]);
                    (
                        scratch.pt_r00[p] * glx + scratch.pt_r01[p] * gly + scratch.pt_r02[p] * glz,
                        scratch.pt_r10[p] * glx + scratch.pt_r11[p] * gly + scratch.pt_r12[p] * glz,
                        scratch.pt_r20[p] * glx + scratch.pt_r21[p] * gly + scratch.pt_r22[p] * glz,
                    )
                } else {
                    let dq = scratch.pt_dir_x[p] * qx
                        + scratch.pt_dir_y[p] * qy
                        + scratch.pt_dir_z[p] * qz;
                    (
                        -dt * (bsec_x * qx + bext * dq * scratch.pt_dir_x[p]),
                        -dt * (bsec_y * qy + bext * dq * scratch.pt_dir_y[p]),
                        -dt * (bsec_z * qz + bext * dq * scratch.pt_dir_z[p]),
                    )
                };
                for s in s0..s1 {
                    let c = scratch.stencil_cells[s];
                    let w = scratch.stencil_weights[s];
                    scratch.cg_r_x[c] += w * gx;
                    scratch.cg_r_y[c] += w * gy;
                    scratch.cg_r_z[c] += w * gz;
                }
            }

            // Mass-weighted CG: solve (M V + dt W^T D_tan W) z = b with
            // preconditioner (M V)^{-1}. Because b ∈ range(W^T), ker(W) is
            // orthogonal to the entire Krylov subspace and condition number is
            // bounded independent of dt -> ∞.
            let mut rho_cg = 0.0f64;
            for &c in &scratch.active_cells {
                let imv = scratch.cell_inv_mv[c];
                let yx = imv * scratch.cg_r_x[c];
                let yy = imv * scratch.cg_r_y[c];
                let yz = imv * scratch.cg_r_z[c];
                scratch.cg_p_x[c] = yx;
                scratch.cg_p_y[c] = yy;
                scratch.cg_p_z[c] = yz;
                rho_cg += scratch.cg_r_x[c] * yx
                    + scratch.cg_r_y[c] * yy
                    + scratch.cg_r_z[c] * yz;
            }
            let rho0 = rho_cg;
            if rho0 > 0.0 && rho0.is_finite() {
                let cg_tol_sq = 1.0e-26 * rho0;
                for _cg in 0..max_cg {
                    for &c in &scratch.active_cells {
                        let mv = scratch.cell_mv[c];
                        scratch.cg_ap_x[c] = mv * scratch.cg_p_x[c];
                        scratch.cg_ap_y[c] = mv * scratch.cg_p_y[c];
                        scratch.cg_ap_z[c] = mv * scratch.cg_p_z[c];
                    }
                    for p in 0..n_pts {
                        let s0 = scratch.stencil_offsets[p];
                        let s1 = scratch.stencil_offsets[p + 1];
                        if s0 == s1 {
                            continue;
                        }
                        let mut qx = 0.0;
                        let mut qy = 0.0;
                        let mut qz = 0.0;
                        for s in s0..s1 {
                            let c = scratch.stencil_cells[s];
                            let w = scratch.stencil_weights[s];
                            qx += w * scratch.cg_p_x[c];
                            qy += w * scratch.cg_p_y[c];
                            qz += w * scratch.cg_p_z[c];
                        }
                        let bsec_x = scratch.pt_beta_sec_x[p];
                        let bsec_y = scratch.pt_beta_sec_y[p];
                        let bsec_z = scratch.pt_beta_sec_z[p];
                        let bext = scratch.pt_beta_tan_extra[p];
                        let (gx, gy, gz) = if scratch.pt_rotated[p] != 0 {
                            let qlx = scratch.pt_r00[p] * qx
                                + scratch.pt_r10[p] * qy
                                + scratch.pt_r20[p] * qz;
                            let qly = scratch.pt_r01[p] * qx
                                + scratch.pt_r11[p] * qy
                                + scratch.pt_r21[p] * qz;
                            let qlz = scratch.pt_r02[p] * qx
                                + scratch.pt_r12[p] * qy
                                + scratch.pt_r22[p] * qz;
                            let dq = scratch.pt_dir_x[p] * qlx
                                + scratch.pt_dir_y[p] * qly
                                + scratch.pt_dir_z[p] * qlz;
                            let glx = dt * (bsec_x * qlx + bext * dq * scratch.pt_dir_x[p]);
                            let gly = dt * (bsec_y * qly + bext * dq * scratch.pt_dir_y[p]);
                            let glz = dt * (bsec_z * qlz + bext * dq * scratch.pt_dir_z[p]);
                            (
                                scratch.pt_r00[p] * glx
                                    + scratch.pt_r01[p] * gly
                                    + scratch.pt_r02[p] * glz,
                                scratch.pt_r10[p] * glx
                                    + scratch.pt_r11[p] * gly
                                    + scratch.pt_r12[p] * glz,
                                scratch.pt_r20[p] * glx
                                    + scratch.pt_r21[p] * gly
                                    + scratch.pt_r22[p] * glz,
                            )
                        } else {
                            let dq = scratch.pt_dir_x[p] * qx
                                + scratch.pt_dir_y[p] * qy
                                + scratch.pt_dir_z[p] * qz;
                            (
                                dt * (bsec_x * qx + bext * dq * scratch.pt_dir_x[p]),
                                dt * (bsec_y * qy + bext * dq * scratch.pt_dir_y[p]),
                                dt * (bsec_z * qz + bext * dq * scratch.pt_dir_z[p]),
                            )
                        };
                        for s in s0..s1 {
                            let c = scratch.stencil_cells[s];
                            let w = scratch.stencil_weights[s];
                            scratch.cg_ap_x[c] += w * gx;
                            scratch.cg_ap_y[c] += w * gy;
                            scratch.cg_ap_z[c] += w * gz;
                        }
                    }

                    let mut p_ap = 0.0f64;
                    for &c in &scratch.active_cells {
                        p_ap += scratch.cg_p_x[c] * scratch.cg_ap_x[c]
                            + scratch.cg_p_y[c] * scratch.cg_ap_y[c]
                            + scratch.cg_p_z[c] * scratch.cg_ap_z[c];
                    }
                    if p_ap <= 0.0 || !p_ap.is_finite() {
                        break;
                    }
                    let alpha = rho_cg / p_ap;
                    let mut rho_new = 0.0f64;
                    for &c in &scratch.active_cells {
                        scratch.cg_z_x[c] += alpha * scratch.cg_p_x[c];
                        scratch.cg_z_y[c] += alpha * scratch.cg_p_y[c];
                        scratch.cg_z_z[c] += alpha * scratch.cg_p_z[c];
                        scratch.cg_r_x[c] -= alpha * scratch.cg_ap_x[c];
                        scratch.cg_r_y[c] -= alpha * scratch.cg_ap_y[c];
                        scratch.cg_r_z[c] -= alpha * scratch.cg_ap_z[c];
                        let imv = scratch.cell_inv_mv[c];
                        rho_new += imv
                            * (scratch.cg_r_x[c] * scratch.cg_r_x[c]
                                + scratch.cg_r_y[c] * scratch.cg_r_y[c]
                                + scratch.cg_r_z[c] * scratch.cg_r_z[c]);
                    }
                    if rho_new <= cg_tol_sq || !rho_new.is_finite() {
                        break;
                    }
                    let beta_cg = rho_new / rho_cg;
                    for &c in &scratch.active_cells {
                        let imv = scratch.cell_inv_mv[c];
                        scratch.cg_p_x[c] = imv * scratch.cg_r_x[c] + beta_cg * scratch.cg_p_x[c];
                        scratch.cg_p_y[c] = imv * scratch.cg_r_y[c] + beta_cg * scratch.cg_p_y[c];
                        scratch.cg_p_z[c] = imv * scratch.cg_r_z[c] + beta_cg * scratch.cg_p_z[c];
                    }
                    rho_cg = rho_new;
                }
            }

            // Recombine Newton step = dfree + z into cg_z and compute directional
            // derivative g · step = -res · step < 0.
            let mut dir_deriv = 0.0f64;
            for &c in &scratch.active_cells {
                let sx = scratch.cg_dfree_x[c] + scratch.cg_z_x[c];
                let sy = scratch.cg_dfree_y[c] + scratch.cg_z_y[c];
                let sz = scratch.cg_dfree_z[c] + scratch.cg_z_z[c];
                scratch.cg_z_x[c] = sx;
                scratch.cg_z_y[c] = sy;
                scratch.cg_z_z[c] = sz;
                dir_deriv -= scratch.cell_res_x[c] * sx
                    + scratch.cell_res_y[c] * sy
                    + scratch.cell_res_z[c] * sz;
            }
            if dir_deriv >= 0.0 || !dir_deriv.is_finite() {
                break;
            }

            // Backtracking Armijo line search on the strictly convex objective.
            let mut lambda = 1.0f64;
            let mut accepted = false;
            for _ls in 0..16 {
                for &c in &scratch.active_cells {
                    scratch.cell_du_trial_x[c] = scratch.cell_du_x[c] + lambda * scratch.cg_z_x[c];
                    scratch.cell_du_trial_y[c] = scratch.cell_du_y[c] + lambda * scratch.cg_z_y[c];
                    scratch.cell_du_trial_z[c] = scratch.cell_du_z[c] + lambda * scratch.cg_z_z[c];
                }
                let (res_t, scale_t, j_t) = eval_coupled_pi_state(scratch, true, n_pts, dt);
                if j_t <= j_curr + 1.0e-4 * lambda * dir_deriv || res_t < res_curr {
                    for &c in &scratch.active_cells {
                        scratch.cell_du_x[c] = scratch.cell_du_trial_x[c];
                        scratch.cell_du_y[c] = scratch.cell_du_trial_y[c];
                        scratch.cell_du_z[c] = scratch.cell_du_trial_z[c];
                    }
                    res_curr = res_t;
                    scale_curr = scale_t;
                    j_curr = j_t;
                    accepted = true;
                    break;
                }
                lambda *= 0.5;
            }
            if !accepted {
                let _ = eval_coupled_pi_state(scratch, false, n_pts, dt);
                break;
            }
        }
    }

    // Pass 4: deposit exact equal-and-opposite drag sink & drag work on active
    // cells and record final per-point forces.
    for &c in &scratch.active_cells {
        scratch.drag_rhs_u[c] = 0.0;
        scratch.drag_rhs_v[c] = 0.0;
        scratch.drag_rhs_w[c] = 0.0;
        scratch.drag_rhs_e[c] = 0.0;
    }
    for (p, out_f) in out_forces.iter_mut().enumerate().take(n_pts) {
        let fx = scratch.pt_f_x[p];
        let fy = scratch.pt_f_y[p];
        let fz = scratch.pt_f_z[p];
        out_f.drag = [fx, fy, fz];
        totals.pd_drag_force[0] += fx;
        totals.pd_drag_force[1] += fy;
        totals.pd_drag_force[2] += fz;

        let drag_work = if drag_cfg.include_drag_work {
            fx * scratch.pt_us_x[p] + fy * scratch.pt_us_y[p] + fz * scratch.pt_us_z[p]
        } else {
            0.0
        };
        let s0 = scratch.stencil_offsets[p];
        let s1 = scratch.stencil_offsets[p + 1];
        for s in s0..s1 {
            let c = scratch.stencil_cells[s];
            let w = scratch.stencil_weights[s];
            let w_inv_v = w / mesh.cell_volume(c);
            scratch.drag_rhs_u[c] += fx * w_inv_v;
            scratch.drag_rhs_v[c] += fy * w_inv_v;
            scratch.drag_rhs_w[c] += fz * w_inv_v;
            if drag_cfg.include_drag_work {
                scratch.drag_rhs_e[c] += drag_work * w_inv_v;
            }
            totals.cfd_drag_sink[0] -= w * fx;
            totals.cfd_drag_sink[1] -= w * fy;
            totals.cfd_drag_sink[2] -= w * fz;
        }
    }
    if let Some(mut cell_rate) = scratch.coupled_rate.take() {
        for p in 0..n_pts {
            let rate = scratch.coupled_point_rate(p);
            for s in scratch.stencil_offsets[p]..scratch.stencil_offsets[p + 1] {
                let c = scratch.stencil_cells[s];
                let share = coupled_rate_share(scratch.stencil_weights[s]) / mesh.cell_volume(c);
                for axis in 0..3 {
                    cell_rate[c][axis] += share * rate[axis];
                }
            }
        }
        scratch.coupled_rate = Some(cell_rate);
    }
    for &c in &scratch.active_cells {
        state.rhs[c].rho_u -= scratch.drag_rhs_u[c];
        state.rhs[c].rho_v -= scratch.drag_rhs_v[c];
        state.rhs[c].rho_w -= scratch.drag_rhs_w[c];
        state.rhs[c].rho_e -= scratch.drag_rhs_e[c];
        scratch.drag_rhs_u[c] = 0.0;
        scratch.drag_rhs_v[c] = 0.0;
        scratch.drag_rhs_w[c] = 0.0;
        scratch.drag_rhs_e[c] = 0.0;
        scratch.cell_touched[c] = 0;
    }

    totals
}

/// `PreFlux` system recording [`DragViscosity`] onto [`InterphaseForceField`] for [`darcy_forchheimer_source_system`].
pub fn record_drag_viscosity_system(
    drag_visc: Option<Res<DragViscosity>>,
    mut forces: ResMut<InterphaseForceField>,
) {
    forces.drag_viscosity_law = drag_visc.as_deref().map(|v| v.0);
}

/// `PostFlux` system: apply Darcy–Forchheimer momentum sink (and optional drag
/// work) to `CfdState.rhs`, and accumulate stage-weighted interphase forces for
/// export to the PD sub-App.
#[allow(clippy::too_many_arguments)]
pub fn darcy_forchheimer_source_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    solver: Res<SolverState>,
    points: Res<PeriPointSet>,
    porosity_cfg: Res<PorosityConfig>,
    permeability: Res<PointPermeability>,
    drag_cfg: Res<DragConfig>,
    sharpening: Option<Res<InterfaceSharpeningConfig>>,
    mut forces: ResMut<InterphaseForceField>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let phi_th = sharpening.map_or(0.0, |s| s.phi_threshold);
    let visc_law = forces.drag_viscosity_law;

    let mut stage_forces = std::mem::take(&mut forces.scratch.stage_forces);
    forces.scratch.before_gas_drag(&state.rhs);
    let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity_and_scratch(
        &mesh,
        &global,
        &mut state,
        &por,
        &*eos.0,
        &points.points,
        &permeability,
        *porosity_cfg,
        *drag_cfg,
        visc_law,
        solver.dt,
        phi_th,
        &mut forces.scratch,
        &mut stage_forces,
    );
    forces.scratch.after_gas_drag(&state, solver.dt, drag_cfg.integration);

    let (w_stage, reset) = drag_cfg.stage_weights.weight_and_reset(solver.rk_stage);
    if reset || forces.step_forces.len() != stage_forces.len() {
        forces.step_forces.clear();
        forces.step_forces.resize(stage_forces.len(), PointForce::default());
    }
    for (acc, f) in forces.step_forces.iter_mut().zip(stage_forces.iter()) {
        for d in 0..3 {
            acc.drag[d] += w_stage * f.drag[d];
            acc.pressure_grad[d] += w_stage * f.pressure_grad[d];
        }
    }

    forces.forces.clear();
    forces.forces.extend_from_slice(&stage_forces);
    forces.scratch.stage_forces = stage_forces;
    forces.total_cfd_drag_sink = totals.cfd_drag_sink;
    forces.total_pd_drag_force = totals.pd_drag_force;
    forces.total_pd_pgrad_force = totals.pd_pgrad_force;
}

/// Plugin registering Darcy–Forchheimer interphase momentum exchange in
/// `MeshScheduleSet::PostFlux` on the CFD sub-App.
pub struct DarcyForchheimerPlugin {
    /// Drag exchange configuration.
    pub config: DragConfig,
    /// Per-point permeability law storage.
    pub permeability: PointPermeability,
    /// Optional temperature-dependent viscosity law [`Viscosity`] registered as [`DragViscosity`].
    pub viscosity_law: Option<Viscosity>,
}

impl DarcyForchheimerPlugin {
    /// Create a plugin with a uniform permeability law.
    pub fn uniform(config: DragConfig, law: PermeabilityLaw) -> Self {
        Self {
            config,
            permeability: PointPermeability::uniform(law),
            viscosity_law: None,
        }
    }

    /// Create a plugin with explicit per-point permeability laws.
    pub fn per_point(config: DragConfig, laws: Vec<PermeabilityLaw>) -> Self {
        Self {
            config,
            permeability: PointPermeability::per_point(laws),
            viscosity_law: None,
        }
    }

    /// Configure a temperature-dependent gas viscosity law `μ(T_g)` via [`DragViscosity`].
    pub fn with_viscosity(mut self, viscosity: Viscosity) -> Self {
        self.viscosity_law = Some(viscosity);
        self
    }
}

impl Plugin for DarcyForchheimerPlugin {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config);
        if let Some(visc) = self.viscosity_law {
            app.add_resource(DragViscosity(visc));
        }
        app.add_resource(self.permeability.clone());
        let forces = InterphaseForceField {
            drag_viscosity_law: self.viscosity_law,
            ..Default::default()
        };
        app.add_resource(forces);
        #[cfg(feature = "mpi-routing")]
        {
            if app
                .get_resource_ref::<crate::seam::MpiCouplingBuffers>()
                .is_none()
            {
                app.add_resource(crate::seam::MpiCouplingBuffers::default());
            }
            app.add_update_system(
                crate::seam::sync_unsynced_points_mpi_system,
                MeshScheduleSet::PreFlux,
            );
            app.add_update_system(
                crate::seam::record_drag_sharpening_mpi_system,
                MeshScheduleSet::PreFlux,
            );
            app.add_update_system(
                crate::seam::darcy_forchheimer_source_mpi_system,
                MeshScheduleSet::PostFlux,
            );
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            app.add_update_system(record_drag_viscosity_system, MeshScheduleSet::PreFlux);
            app.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
        }
    }
}

/// Schedule label for [`point_implicit_drag_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
pub const POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL: &str = "peri_cfd_point_implicit_drag_pre_update";

/// Resource holding the cell-local [`PermeabilityLaw`] used by
/// [`point_implicit_drag_pre_update_system`] to evaluate the Darcy–Forchheimer
/// tangent drag Jacobian `β_tan = β_D + 2 β_I |u|`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DragPrecondLaw(pub PermeabilityLaw);

impl DragPrecondLaw {
    /// Wrap a [`PermeabilityLaw`] for use by [`point_implicit_drag_pre_update_system`].
    pub fn new(law: PermeabilityLaw) -> Self {
        Self(law)
    }

    /// Borrow the underlying [`PermeabilityLaw`].
    #[inline]
    pub fn law(&self) -> &PermeabilityLaw {
        &self.0
    }
}

/// Apply the cell-local 3×3 SPD anisotropic point-implicit Darcy–Forchheimer
/// momentum preconditioner to a cell's conserved residual `rhs_in`.
///
/// Solves `(I + alpha_sym) dv_new = r_mom - u r_rho` where `alpha_sym` is the
/// compact symmetric positive semi-definite 3×3 drag stiffness tensor
/// `[axx, ayy, azz, axy, axz, ayz]`, while preserving `r_rho` and the
/// internal-energy / temperature residual `w_T^T r` identically.
#[inline]
pub fn apply_point_implicit_drag_precond_tensor(
    rhs_in: ConsVar,
    u_bulk: &ConsVar,
    alpha_sym: [f64; 6],
) -> ConsVar {
    if u_bulk.rho <= 0.0 || !u_bulk.rho.is_finite() {
        return rhs_in;
    }
    if !alpha_sym.iter().all(|v| v.is_finite()) {
        return rhs_in;
    }
    if alpha_sym[3] == 0.0 && alpha_sym[4] == 0.0 && alpha_sym[5] == 0.0 {
        return apply_point_implicit_drag_precond_anisotropic(
            rhs_in,
            u_bulk,
            [alpha_sym[0], alpha_sym[1], alpha_sym[2]],
        );
    }
    let inv_rho_bulk = 1.0 / u_bulk.rho;
    let ux = u_bulk.rho_u * inv_rho_bulk;
    let uy = u_bulk.rho_v * inv_rho_bulk;
    let uz = u_bulk.rho_w * inv_rho_bulk;

    let dv = [
        rhs_in.rho_u - ux * rhs_in.rho,
        rhs_in.rho_v - uy * rhs_in.rho,
        rhs_in.rho_w - uz * rhs_in.rho,
    ];
    let a_sym = [
        1.0 + alpha_sym[0].max(0.0),
        1.0 + alpha_sym[1].max(0.0),
        1.0 + alpha_sym[2].max(0.0),
        alpha_sym[3],
        alpha_sym[4],
        alpha_sym[5],
    ];
    let dv_new = solve_spd_3x3(a_sym, dv);
    let new_ru = ux * rhs_in.rho + dv_new[0];
    let new_rv = uy * rhs_in.rho + dv_new[1];
    let new_rw = uz * rhs_in.rho + dv_new[2];
    let d_ke = ux * (new_ru - rhs_in.rho_u)
        + uy * (new_rv - rhs_in.rho_v)
        + uz * (new_rw - rhs_in.rho_w);
    ConsVar {
        rho: rhs_in.rho,
        rho_u: new_ru,
        rho_v: new_rv,
        rho_w: new_rw,
        rho_e: rhs_in.rho_e + d_ke,
    }
}

/// Apply the cell-local diagonal anisotropic point-implicit Darcy–Forchheimer
/// momentum preconditioner to a cell's conserved residual `rhs_in`.
///
/// Damps each velocity-space momentum residual component `dv_d = r_mom,d - u_d r_rho`
/// by `scale_d = 1 / (1 + alpha_drag[d])` while preserving `r_rho` and the
/// internal-energy / temperature residual `w_T^T r` identically.
#[inline]
pub fn apply_point_implicit_drag_precond_anisotropic(
    rhs_in: ConsVar,
    u_bulk: &ConsVar,
    alpha_drag: [f64; 3],
) -> ConsVar {
    if u_bulk.rho <= 0.0 || !u_bulk.rho.is_finite() {
        return rhs_in;
    }
    let ax = if alpha_drag[0] > 0.0 && alpha_drag[0].is_finite() {
        alpha_drag[0]
    } else {
        0.0
    };
    let ay = if alpha_drag[1] > 0.0 && alpha_drag[1].is_finite() {
        alpha_drag[1]
    } else {
        0.0
    };
    let az = if alpha_drag[2] > 0.0 && alpha_drag[2].is_finite() {
        alpha_drag[2]
    } else {
        0.0
    };
    if ax == 0.0 && ay == 0.0 && az == 0.0 {
        return rhs_in;
    }
    let inv_rho_bulk = 1.0 / u_bulk.rho;
    let ux = u_bulk.rho_u * inv_rho_bulk;
    let uy = u_bulk.rho_v * inv_rho_bulk;
    let uz = u_bulk.rho_w * inv_rho_bulk;

    let dv_x = rhs_in.rho_u - ux * rhs_in.rho;
    let dv_y = rhs_in.rho_v - uy * rhs_in.rho;
    let dv_z = rhs_in.rho_w - uz * rhs_in.rho;
    let new_ru = ux * rhs_in.rho + dv_x / (1.0 + ax);
    let new_rv = uy * rhs_in.rho + dv_y / (1.0 + ay);
    let new_rw = uz * rhs_in.rho + dv_z / (1.0 + az);
    let d_ke = ux * (new_ru - rhs_in.rho_u)
        + uy * (new_rv - rhs_in.rho_v)
        + uz * (new_rw - rhs_in.rho_w);
    ConsVar {
        rho: rhs_in.rho,
        rho_u: new_ru,
        rho_v: new_rv,
        rho_w: new_rw,
        rho_e: rhs_in.rho_e + d_ke,
    }
}

/// Apply the cell-local point-implicit Darcy–Forchheimer momentum
/// preconditioner to a cell's conserved residual `rhs_in`.
///
/// Given bulk conserved state `u_bulk = [m, m u_x, m u_y, m u_z, E]` with
/// `m = ε ρ > 0`, velocity `u = (m u_x, m u_y, m u_z) / m`, and dimensionless
/// drag stiffness `α_drag = (Δτ_c β_tan / m) / (1 + σ) >= 0`, this damps the
/// velocity-space momentum residual `dv = r_mom - u r_rho` by
/// `scale = 1 / (1 + α_drag)` while preserving both the continuity residual
/// `r_rho` and the internal-energy / temperature residual `w_T^T r`
/// identically:
///
/// ```text
///   r_rho_new = r_rho,
///   r_mom_new = u r_rho + scale (r_mom - u r_rho),
///   r_e_new   = r_e + u · (r_mom_new - r_mom).
/// ```
///
/// Key properties:
/// - **Exact fixed point**: `r_new == 0 ⟺ r_in == 0` for all `α_drag >= 0`
///   (`det = scale³ > 0`), so the steady / dual-time discrete fixed point is
///   strictly independent of `Δτ_c`.
/// - **Orthogonality to LTNE / temperature residual**:
///   `w_T^T (r_new - r_in) = -u · Δr_mom + u · Δr_mom = 0` identically, so
///   composing after [`crate::heat::point_implicit_ltne_pre_update_system`]
///   does not perturb the preconditioned thermal residual.
/// - **Unconditional L-stability**: for linear Darcy drag (`β_tan = β_D`),
///   the single-step amplification factor is `1 / (1 + α_drag) ∈ (0, 1]` and
///   vanishes as `α_drag -> ∞`; for nonlinear Darcy–Forchheimer drag
///   (`β_tan = β_D + 2 β_I |u| >= β_DF`), the velocity update never reverses
///   sign and strictly decays for all `Δτ_c > 0`.
/// - **Identity limit**: returns `rhs_in` unchanged when `α_drag <= 0`.
#[inline]
pub fn apply_point_implicit_drag_precond(
    rhs_in: ConsVar,
    u_bulk: &ConsVar,
    alpha_drag: f64,
) -> ConsVar {
    if alpha_drag <= 0.0 || !alpha_drag.is_finite() || u_bulk.rho <= 0.0 || !u_bulk.rho.is_finite()
    {
        return rhs_in;
    }
    let inv_rho_bulk = 1.0 / u_bulk.rho;
    let ux = u_bulk.rho_u * inv_rho_bulk;
    let uy = u_bulk.rho_v * inv_rho_bulk;
    let uz = u_bulk.rho_w * inv_rho_bulk;
    let scale = 1.0 / (1.0 + alpha_drag);

    let dv_x = rhs_in.rho_u - ux * rhs_in.rho;
    let dv_y = rhs_in.rho_v - uy * rhs_in.rho;
    let dv_z = rhs_in.rho_w - uz * rhs_in.rho;
    let new_ru = ux * rhs_in.rho + scale * dv_x;
    let new_rv = uy * rhs_in.rho + scale * dv_y;
    let new_rw = uz * rhs_in.rho + scale * dv_z;
    // Preserve internal-energy / temperature residual w_T^T rhs identically.
    let d_ke = ux * (new_ru - rhs_in.rho_u)
        + uy * (new_rv - rhs_in.rho_v)
        + uz * (new_rw - rhs_in.rho_w);
    ConsVar {
        rho: rhs_in.rho,
        rho_u: new_ru,
        rho_v: new_rv,
        rho_w: new_rw,
        rho_e: rhs_in.rho_e + d_ke,
    }
}

/// CFD sub-App `MeshScheduleSet::PreUpdate` system: cell-local point-implicit
/// Darcy–Forchheimer momentum preconditioning fused with
/// [`LowMachPrecond::WeissSmith`], dual-time BDF diagonal scaling,
/// [`crate::heat::PointImplicitLtnePlugin`], and local pseudo-time stepping.
///
/// Schedule strictly **after** [`DUAL_TIME_PRE_UPDATE_LABEL`] and
/// [`POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL`] (automatic when registered via
/// [`PointImplicitDragPrecondPlugin`]) so that:
/// 1. [`crate::quasi_steady::dual_time_pre_update_system`] records the unscaled
///    discrete PDE residual norm before any preconditioning and applies
///    `lts * (P(β²) + σ I)^{-1}`;
/// 2. [`crate::heat::point_implicit_ltne_pre_update_system`] (if active)
///    applies the exact Sherman–Morrison rank-1 LTNE inverse; and
/// 3. this system damps the stiff Darcy–Forchheimer momentum mode via
///    [`apply_point_implicit_drag_precond`] without perturbing `rhs.rho` or
///    `w_T^T rhs`.
///
/// Pair with [`DragIntegration::Explicit`] so the discrete steady / dual-time
/// fixed point `R(U) == 0` is strictly independent of `dt_pseudo` (eliminating
/// the `O(dt_pseudo * β / ρ)` multi-cell stencil overlap bias of
/// [`DragIntegration::PointImplicit`] under large pseudo-time CFL) while
/// preserving unconditional drag L-stability under local time stepping
/// (`dt_c = dt * lts`).
///
/// Also operates standalone when [`QuasiSteadySoaBuffers`] is absent or
/// [`LowMachPrecond::None`] is active (`σ = 0` or dual-time BDF `σ`, `lts = 1`).
/// Operates purely cell-locally over flat SoA columns with zero heap
/// allocations and no `f64` atomics, preserving exact MPI decomposition
/// invariance.
#[allow(clippy::too_many_arguments)]
pub fn point_implicit_drag_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    drag_cfg: Res<DragConfig>,
    drag_visc: Option<Res<DragViscosity>>,
    law: Res<DragPrecondLaw>,
    eos: Option<Res<EosResource>>,
    forces: Option<Res<InterphaseForceField>>,
    qs_bufs: Option<Res<QuasiSteadySoaBuffers>>,
) {
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    let mut state_guard = reg.expect_mut::<CfdState>("CfdState not registered");
    let state = &mut *state_guard;
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let n_total = mesh.n_cells_total();

    let (use_lts, use_pi, dt_solid, a0) = if let Some(bufs) = qs_bufs.as_deref() {
        let use_dual =
            bufs.active_dt_solid > 0.0 && bufs.has_u_n && bufs.u_n_rho.len() >= n_total;
        let use_lts = match bufs.active_precond {
            LowMachPrecond::WeissSmith(ws) => ws.local_time_stepping,
            LowMachPrecond::None => false,
        };
        let use_pi = use_dual && bufs.active_point_implicit_scale;
        (use_lts, use_pi, bufs.active_dt_solid, bufs.active_alpha[0])
    } else {
        (false, false, 0.0, 0.0)
    };

    let lts_slice: Option<&[f64]> = if use_lts {
        qs_bufs
            .as_deref()
            .filter(|b| b.local_dt_scale.len() >= n_total)
            .map(|b| b.local_dt_scale.as_slice())
    } else {
        None
    };

    let u_slice = state.u.as_slice();
    let rhs_slice = state.rhs.as_mut_slice();

    // Fast allocation-free SoA path: when `DarcyForchheimerPlugin` has deposited
    // cell-local tangent drag conductance `gamma_cell*` from `PointPermeability::laws`,
    // use it directly. This honors spatially varying per-point laws (such as
    // per-point `PermeabilityLaw::Constant` slip laws) and eliminates the
    // B-spline boundary-cell over-damping factor where `phi_c` is a partial
    // stencil weight.
    if let Some(f_res) = forces
        .as_deref()
        .filter(|f| f.has_deposited_gamma_cell(n_total))
    {
        let g_xx = f_res.scratch.gamma_cell.as_slice();
        let g_yy = f_res.scratch.gamma_cell_y.as_slice();
        let g_zz = f_res.scratch.gamma_cell_z.as_slice();
        let g_xy = f_res.scratch.gamma_cell_xy.as_slice();
        let g_xz = f_res.scratch.gamma_cell_xz.as_slice();
        let g_yz = f_res.scratch.gamma_cell_yz.as_slice();

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let xx = g_xx[c];
            let yy = g_yy[c];
            let zz = g_zz[c];
            if !(xx > 0.0 || yy > 0.0 || zz > 0.0)
                || !xx.is_finite()
                || !yy.is_finite()
                || !zz.is_finite()
            {
                continue;
            }
            let u_bulk = u_slice[c];
            if u_bulk.rho <= 0.0 || !u_bulk.rho.is_finite() {
                continue;
            }
            let inv_rho_bulk = 1.0 / u_bulk.rho;
            let lts = lts_slice.map_or(1.0, |s| s[c]);
            let dt_c = dt * lts;
            let sigma = if use_pi { a0 * dt_c / dt_solid } else { 0.0 };
            let scale_fac = (dt_c * inv_rho_bulk) / (1.0 + sigma);

            let xy = g_xy[c];
            let xz = g_xz[c];
            let yz = g_yz[c];
            let diag_scale = (xx + yy + zz).max(1.0);
            if xy.abs() > 1.0e-14 * diag_scale
                || xz.abs() > 1.0e-14 * diag_scale
                || yz.abs() > 1.0e-14 * diag_scale
            {
                let alpha_sym = [
                    scale_fac * xx,
                    scale_fac * yy,
                    scale_fac * zz,
                    scale_fac * xy,
                    scale_fac * xz,
                    scale_fac * yz,
                ];
                rhs_slice[c] =
                    apply_point_implicit_drag_precond_tensor(rhs_slice[c], &u_bulk, alpha_sym);
            } else if (xx - yy).abs() <= 1.0e-14 * diag_scale
                && (xx - zz).abs() <= 1.0e-14 * diag_scale
            {
                rhs_slice[c] =
                    apply_point_implicit_drag_precond(rhs_slice[c], &u_bulk, scale_fac * xx);
            } else {
                let alpha_drag = [scale_fac * xx, scale_fac * yy, scale_fac * zz];
                rhs_slice[c] =
                    apply_point_implicit_drag_precond_anisotropic(rhs_slice[c], &u_bulk, alpha_drag);
            }
        }
        return;
    }

    let eps_slice = por.eps.as_slice();

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = eps_slice[c];
        let phi = 1.0 - eps;
        if phi <= drag_cfg.phi_min || eps <= 1.0e-12 {
            continue;
        }
        let u_bulk = u_slice[c];
        if u_bulk.rho <= 0.0 || !u_bulk.rho.is_finite() {
            continue;
        }
        let inv_rho_bulk = 1.0 / u_bulk.rho;
        let rho_intr = u_bulk.rho * (1.0 / eps);
        let ux = u_bulk.rho_u * inv_rho_bulk;
        let uy = u_bulk.rho_v * inv_rho_bulk;
        let uz = u_bulk.rho_w * inv_rho_bulk;

        let lts = lts_slice.map_or(1.0, |s| s[c]);
        let dt_c = dt * lts;
        let sigma = if use_pi { a0 * dt_c / dt_solid } else { 0.0 };
        let scale_fac = (dt_c * inv_rho_bulk) / (1.0 + sigma);

        let law_has_p = law.0.has_pressure_dependence();
        let p_cell = if law_has_p {
            eos.as_deref()
                .map_or(f64::INFINITY, |e| e.0.pressure(&(u_bulk * (1.0 / eps))))
        } else {
            f64::INFINITY
        };
        let mu_cell = match drag_visc.as_deref().map(|v| v.0) {
            Some(Viscosity::Sutherland) => {
                let t_c = eos
                    .as_deref()
                    .map_or(300.0, |e| e.0.cons_to_prim(&(u_bulk * (1.0 / eps))).t);
                Viscosity::Sutherland.mu(t_c.max(1.0))
            }
            Some(Viscosity::Constant(mu)) => mu,
            None => drag_cfg.viscosity,
        };

        if law.0.is_anisotropic() {
            let (inv_k, beta_f) = if law_has_p {
                law.0.inv_k_and_beta_f_tensor_at_pressure(eps, p_cell)
            } else {
                law.0.inv_k_and_beta_f_tensor(eps)
            };
            let eps2 = eps * eps;
            let eps3_rho = eps2 * eps * rho_intr;
            let bd = [
                eps2 * mu_cell * inv_k[0],
                eps2 * mu_cell * inv_k[1],
                eps2 * mu_cell * inv_k[2],
            ];
            let bi = [
                eps3_rho * beta_f[0],
                eps3_rho * beta_f[1],
                eps3_rho * beta_f[2],
            ];
            let b_forch = anisotropic_forchheimer_b(bi);
            if let Some(rot) = law.0.principal_rotation().filter(|r| !r.is_identity()) {
                let u_loc = rot.to_local([ux, uy, uz]);
                let s = (b_forch[0] * u_loc[0] * u_loc[0]
                    + b_forch[1] * u_loc[1] * u_loc[1]
                    + b_forch[2] * u_loc[2] * u_loc[2])
                    .sqrt();
                let alpha_loc = [
                    scale_fac * (bd[0] + 2.0 * s * b_forch[0]),
                    scale_fac * (bd[1] + 2.0 * s * b_forch[1]),
                    scale_fac * (bd[2] + 2.0 * s * b_forch[2]),
                ];
                let alpha_sym = rot.rotate_diag_tensor(alpha_loc);
                rhs_slice[c] =
                    apply_point_implicit_drag_precond_tensor(rhs_slice[c], &u_bulk, alpha_sym);
            } else {
                let s = (b_forch[0] * ux * ux + b_forch[1] * uy * uy + b_forch[2] * uz * uz).sqrt();
                let alpha_drag = [
                    scale_fac * (bd[0] + 2.0 * s * b_forch[0]),
                    scale_fac * (bd[1] + 2.0 * s * b_forch[1]),
                    scale_fac * (bd[2] + 2.0 * s * b_forch[2]),
                ];
                rhs_slice[c] =
                    apply_point_implicit_drag_precond_anisotropic(rhs_slice[c], &u_bulk, alpha_drag);
            }
        } else {
            let speed = (ux * ux + uy * uy + uz * uz).sqrt();
            let (inv_k, beta_f) = if law_has_p {
                law.0.inv_k_and_beta_f_at_pressure(eps, p_cell)
            } else {
                law.0.inv_k_and_beta_f(eps)
            };
            let eps2 = eps * eps;
            let beta_d = eps2 * mu_cell * inv_k;
            let beta_i = eps2 * eps * rho_intr * beta_f;
            let beta_tan = beta_d + 2.0 * beta_i * speed;
            if beta_tan <= 0.0 || !beta_tan.is_finite() {
                continue;
            }
            let alpha_drag = scale_fac * beta_tan;
            rhs_slice[c] = apply_point_implicit_drag_precond(rhs_slice[c], &u_bulk, alpha_drag);
        }
    }
}

/// Plugin registering [`DragPrecondLaw`] and
/// [`point_implicit_drag_pre_update_system`] in `MeshScheduleSet::PreUpdate`
/// strictly after [`DUAL_TIME_PRE_UPDATE_LABEL`] and
/// [`POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL`].
///
/// Pair with [`DragIntegration::Explicit`] in [`DarcyForchheimerPlugin`] when
/// marching stiff porous flows under [`LowMachPrecond::WeissSmith`] (with or
/// without [`crate::heat::PointImplicitLtnePlugin`] and local time stepping) to
/// obtain `dt_pseudo`-independent steady / dual-time fixed points and
/// unconditional drag L-stability.
pub struct PointImplicitDragPrecondPlugin<M: FvMesh> {
    /// Permeability / Forchheimer law used for the cell-local drag tangent
    /// Jacobian `β_tan = β_D + 2 β_I |u|`.
    pub law: PermeabilityLaw,
    _marker: PhantomData<M>,
}

impl<M: FvMesh> PointImplicitDragPrecondPlugin<M> {
    /// Create a new [`PointImplicitDragPrecondPlugin`] for the given fallback
    /// [`PermeabilityLaw`]. When [`DarcyForchheimerPlugin`] is registered on
    /// the same CFD App, the preconditioner automatically uses the deposited
    /// cell-local tangent drag conductance `gamma_cell` from
    /// [`PointPermeability::laws`] and only falls back to `law` when no
    /// deposited conductance is present.
    pub fn new(law: PermeabilityLaw) -> Self {
        Self {
            law,
            _marker: PhantomData,
        }
    }

    /// Create a [`PointImplicitDragPrecondPlugin`] that relies purely on the
    /// deposited cell-local drag conductance `gamma_cell` populated by
    /// [`DarcyForchheimerPlugin`] from [`PointPermeability::laws`] (with a
    /// [`PermeabilityLaw::Zero`] fallback when no drag assembly is active).
    pub fn from_deposited() -> Self {
        Self::new(PermeabilityLaw::Zero)
    }
}

impl<M: FvMesh> Plugin for PointImplicitDragPrecondPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(DragPrecondLaw(self.law.clone()));
        app.add_update_system(
            point_implicit_drag_pre_update_system::<M>
                .after(DUAL_TIME_PRE_UPDATE_LABEL)
                .after(POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL)
                .label(POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL),
            MeshScheduleSet::PreUpdate,
        );
    }
}

/// Subsonic pressure inlet boundary condition: prescribed static pressure `p`
/// \[Pa\] and temperature `t` \[K\], with velocity extrapolated from the interior
/// cell (assuming pure gas `ε = 1` at the physical boundary).
pub struct PressureInlet {
    /// Prescribed static pressure `p` \[Pa\].
    pub p: f64,
    /// Prescribed static temperature `T` \[K\].
    pub t: f64,
}

impl BoundaryCondition for PressureInlet {
    fn ghost(&self, interior: &ConsVar, _side: BoundarySide, eos: &dyn Eos) -> ConsVar {
        let prim = eos.cons_to_prim(interior);
        let rho = if prim.p > 0.0 && prim.t > 0.0 {
            eos.isothermal_wall_ghost_density(
                prim.rho * (self.p / prim.p),
                self.p,
                prim.t,
                self.t,
            )
        } else {
            self.p / (eos.r_gas() * self.t)
        };
        eos.prim_to_cons(&PrimVar::new(rho, prim.u, prim.v, prim.w, self.p, self.t))
    }

    fn name(&self) -> &'static str {
        "PressureInlet"
    }
}

/// Exact analytic steady compressible isothermal Darcy–Forchheimer pressure
/// drop `Δp = p_in - p_out` \[Pa\] for a uniform porous slab of length `L` \[m\],
/// void fraction `ε`, mass flux `G = ρ u_sup` [kg/(m²·s)], temperature `T_0`
/// \[K\], and downstream pressure `p_out` \[Pa\].
///
/// Solves the exact 1-D steady momentum integral
/// ```text
///   (p_in² - p_out²) / (2 R T_0) - (G² / ε²) ln(p_in / p_out)
///       = L * ((μ / K) G + β_F G²)
/// ```
/// by Newton iteration from the incompressible estimate.
pub fn compressible_darcy_forchheimer_dp(
    law: impl Borrow<PermeabilityLaw>,
    eps: f64,
    length: f64,
    mass_flux: f64,
    mu: f64,
    t0: f64,
    p_out: f64,
) -> f64 {
    compressible_darcy_forchheimer_dp_axis(law, 0, eps, length, mass_flux, mu, t0, p_out)
}

/// Exact analytic steady compressible isothermal Darcy–Forchheimer pressure
/// drop `Δp = p_in - p_out` \[Pa\] along principal axis `axis ∈ {0, 1, 2}`
/// for a uniform porous slab of length `L` \[m\], void fraction `ε`, mass flux
/// `G = ρ u_sup` [kg/(m²·s)], temperature `T_0` \[K\], and downstream pressure
/// `p_out` \[Pa\].
#[allow(clippy::too_many_arguments)]
pub fn compressible_darcy_forchheimer_dp_axis(
    law: impl Borrow<PermeabilityLaw>,
    axis: usize,
    eps: f64,
    length: f64,
    mass_flux: f64,
    mu: f64,
    t0: f64,
    p_out: f64,
) -> f64 {
    let (inv_k, beta_f) = law.borrow().inv_k_and_beta_f_axis(eps, axis);
    let rhs = length * (mu * inv_k * mass_flux + beta_f * mass_flux.abs() * mass_flux);
    if rhs.abs() <= 1e-30 {
        return 0.0;
    }
    let rt = R_GAS * t0;
    let g2_eps2 = (mass_flux * mass_flux) / (eps * eps);
    // Initial guess from incompressible formula at p_out
    let rho_out = p_out / rt;
    let mut p_in = p_out + rhs / rho_out;
    for _ in 0..50 {
        let f = (p_in * p_in - p_out * p_out) / (2.0 * rt) - g2_eps2 * (p_in / p_out).ln() - rhs;
        let df = p_in / rt - g2_eps2 / p_in;
        let step = f / df;
        p_in -= step;
        if step.abs() <= 1e-13 * p_in.abs() {
            break;
        }
    }
    p_in - p_out
}

/// Exact analytic 0-D relaxation speed `w(t) = |u_g(t) - u_s|` [m/s] for a
/// spatially uniform gas of constant intrinsic density `ρ` and void fraction
/// `ε` decelerating against a stationary porous medium (`∇p = 0`):
///
/// ```text
///   dw/dt = -(β_D / (ε ρ)) w - (β_I / (ε ρ)) w²,    w(0) = w0.
/// ```
#[inline]
pub fn darcy_forchheimer_relaxation_analytic(
    law: impl Borrow<PermeabilityLaw>,
    eps: f64,
    rho: f64,
    mu: f64,
    w0: f64,
    t: f64,
) -> f64 {
    if w0 <= 0.0 || t <= 0.0 {
        return w0.max(0.0);
    }
    let eps = eps.clamp(1e-6, 1.0);
    let m_g = (eps * rho).max(1e-30);
    let (inv_k, beta_f) = law.borrow().inv_k_and_beta_f(eps);
    let eps2 = eps * eps;
    let a1 = (eps2 * mu * inv_k) / m_g;
    let a2 = (eps2 * eps * rho * beta_f) / m_g;
    if a1 <= 1e-30 && a2 <= 1e-30 {
        w0
    } else if a1 <= 1e-30 {
        w0 / (1.0 + a2 * w0 * t)
    } else if a2 <= 1e-30 {
        w0 * (-a1 * t).exp()
    } else {
        let e = (-a1 * t).exp();
        (a1 * w0 * e) / (a1 + a2 * w0 * (1.0 - e))
    }
}
