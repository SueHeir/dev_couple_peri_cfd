//! Generic multi-species porous advection–diffusion–reaction (ADR) transport
//! coupled to [`PorosityField`] (`ε = 1 - φ`) and Darcy–Forchheimer superficial
//! velocity `u_D`.

use std::marker::PhantomData;
use std::sync::Arc;

use cfd_eos::{Eos, EosResource};
use cfd_solver::{OnUnusableState, RkStage, SolverConfig, SolverState, UnusableState};
use cfd_state::{CfdState, ConsVar, SolidMask};
use field_core::{BoundarySide, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::{Local, Res, ResMut, SystemExt};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource, SendRecvOp};

use crate::axisym::{AxisymPorousSoaBuffers, AXISYM_LTS_CFL_LABEL};
use crate::closure_2d::PorousClosureBundle2D;
use crate::deposit::{effective_cylinder_diameter, PorosityField};
use crate::drag::PermeabilityLaw;
use crate::euler_porous::{PorousEulerSoaBuffers, PorousPositivityStats, VolumeAveragedConfig};
use crate::point_source::{PointMassEnergySourceField, SourceFault};
use crate::quasi_steady::HOLD_GAS_DIFFUSION_LIMIT_LABEL;

/// Universal gas constant `R_u` [J/(mol·K)] (CODATA 2018 exact).
pub const UNIVERSAL_GAS_CONSTANT: f64 = 8.314_462_618_153_24;

const EPS_FLOOR: f64 = 1e-12;
const RHO_FLOOR: f64 = 1e-30;
const MASS_FLOOR: f64 = 1e-30;
/// Drift of the species mass from the gas mass of a cell above which a run warns.
const MASS_DRIFT_WARNING: f64 = 0.03;
/// Share of the gas in the domain without its species above which a run warns.
const UNMATCHED_GAS_WARNING: f64 = 0.02;

/// Per-species transport and molecular properties.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeciesProperties {
    /// Human-readable species name (e.g. `"N2"`, `"O2"`, `"CO"`).
    pub name: String,
    /// Molar mass `M_s` [kg/mol] (must be `> 0`).
    pub molar_mass: f64,
    /// Reference binary/molecular diffusivity `D_ref` [m²/s] at `(t_ref, p_ref)`.
    pub d_ref: f64,
    /// Reference temperature `T_ref` \[K\] for binary diffusivity scaling.
    pub t_ref: f64,
    /// Reference pressure `p_ref` \[Pa\] for binary diffusivity scaling.
    pub p_ref: f64,
    /// Temperature power-law exponent `n_T` in `D_AB = D_ref (T/T_ref)^n_T (p_ref/p)^n_p`.
    pub temp_exponent: f64,
    /// Pressure power-law exponent `n_p` in `D_AB = D_ref (T/T_ref)^n_T (p_ref/p)^n_p`.
    pub pres_exponent: f64,
}

impl SpeciesProperties {
    /// Construct a species with Chapman–Enskog-like binary diffusivity scaling (`n_T = 1.75`, `n_p = 1.0`).
    pub fn new(
        name: impl Into<String>,
        molar_mass: f64,
        d_ref: f64,
        t_ref: f64,
        p_ref: f64,
    ) -> Self {
        assert!(molar_mass > 0.0, "molar_mass must be > 0");
        assert!(d_ref >= 0.0, "d_ref must be >= 0");
        assert!(t_ref > 0.0, "t_ref must be > 0");
        assert!(p_ref > 0.0, "p_ref must be > 0");
        Self {
            name: name.into(),
            molar_mass,
            d_ref,
            t_ref,
            p_ref,
            temp_exponent: 1.75,
            pres_exponent: 1.0,
        }
    }

    /// Construct a species with constant molecular diffusivity `d_const` [m²/s].
    pub fn constant_diffusivity(name: impl Into<String>, molar_mass: f64, d_const: f64) -> Self {
        assert!(molar_mass > 0.0, "molar_mass must be > 0");
        assert!(d_const >= 0.0, "d_const must be >= 0");
        Self {
            name: name.into(),
            molar_mass,
            d_ref: d_const,
            t_ref: 300.0,
            p_ref: 101_325.0,
            temp_exponent: 0.0,
            pres_exponent: 0.0,
        }
    }

    /// Evaluate binary molecular diffusivity `D_AB(T, p)` [m²/s].
    #[inline]
    pub fn binary_diffusivity(&self, temp: f64, pressure: f64) -> f64 {
        if self.d_ref <= 0.0 {
            return 0.0;
        }
        let t_fac = if self.temp_exponent == 0.0 {
            1.0
        } else {
            (temp.max(1.0) / self.t_ref).powf(self.temp_exponent)
        };
        let p_fac = if self.pres_exponent == 0.0 {
            1.0
        } else {
            (self.p_ref / pressure.max(1e-12)).powf(self.pres_exponent)
        };
        self.d_ref * t_fac * p_fac
    }

    /// Evaluate Knudsen diffusivity `D_K = (d_p / 3) * sqrt(8 R_u T / (pi M_s))` [m²/s].
    #[inline]
    pub fn knudsen_diffusivity(&self, pore_diameter: f64, temp: f64) -> f64 {
        if pore_diameter <= 0.0 {
            return 0.0;
        }
        let v_bar = (8.0 * UNIVERSAL_GAS_CONSTANT * temp.max(1.0)
            / (std::f64::consts::PI * self.molar_mass))
            .sqrt();
        (pore_diameter / 3.0) * v_bar
    }
}

/// Porous tortuosity closure `τ(ε)` used in `D_eff = (ε / τ) D_B`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TortuosityModel {
    /// Constant tortuosity factor `τ >= 1`.
    Constant(f64),
    /// Bruggeman power law `τ(ε) = ε^{-exponent}` (standard `exponent = 0.5` gives `D_eff = ε^{1.5} D_B`).
    Bruggeman {
        /// Positive exponent `α` in `τ = ε^{-α}`.
        exponent: f64,
    },
    /// Unit effective factor `ε / τ = 1` (bypasses porosity scaling for analytical verification).
    UnitFactor,
}

impl Default for TortuosityModel {
    fn default() -> Self {
        Self::Bruggeman { exponent: 0.5 }
    }
}

impl TortuosityModel {
    /// Evaluate tortuosity `τ(ε)`.
    #[inline]
    pub fn tortuosity(self, eps: f64) -> f64 {
        let e = eps.clamp(EPS_FLOOR, 1.0);
        match self {
            Self::Constant(tau) => tau.max(1e-12),
            Self::Bruggeman { exponent } => e.powf(-exponent),
            Self::UnitFactor => e,
        }
    }

    /// Evaluate the porous geometry factor `ε / τ(ε)`.
    #[inline]
    pub fn porosity_over_tortuosity(self, eps: f64) -> f64 {
        let e = eps.clamp(EPS_FLOOR, 1.0);
        match self {
            Self::Constant(tau) => e / tau.max(1e-12),
            Self::Bruggeman { exponent } => e.powf(1.0 + exponent),
            Self::UnitFactor => 1.0,
        }
    }
}

/// Effective porous diffusivity model `D_eff(ε, τ, d_p, T, p)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PorousDiffusivityModel {
    /// Bosanquet combination of binary molecular and Knudsen diffusion:
    /// `D_eff = (ε / τ(ε)) * (D_AB * D_K) / (D_AB + D_K)`.
    Bosanquet {
        /// Mean pore diameter `d_p` \[m\] (`f64::INFINITY` disables Knudsen resistance).
        pore_diameter: f64,
        /// Tortuosity model `τ(ε)`.
        tortuosity: TortuosityModel,
    },
    /// Direct constant effective diffusivity equal to each species' `d_ref` [m²/s].
    DirectReference,
}

impl Default for PorousDiffusivityModel {
    fn default() -> Self {
        Self::Bosanquet {
            pore_diameter: 1e-4,
            tortuosity: TortuosityModel::default(),
        }
    }
}

/// Evaluate effective porous diffusivity `D_eff(ε, τ, d_p, T, p)` [m²/s] for one species.
#[inline]
pub fn bosanquet_effective_diffusivity(
    species: &SpeciesProperties,
    eps: f64,
    temp: f64,
    pressure: f64,
    model: PorousDiffusivityModel,
) -> f64 {
    match model {
        PorousDiffusivityModel::DirectReference => species.d_ref,
        PorousDiffusivityModel::Bosanquet {
            pore_diameter,
            tortuosity,
        } => {
            let d_ab = species.binary_diffusivity(temp, pressure);
            if d_ab <= 0.0 {
                return 0.0;
            }
            let d_b = if pore_diameter.is_infinite() {
                d_ab
            } else {
                let d_k = species.knudsen_diffusivity(pore_diameter, temp);
                if d_k <= 0.0 {
                    0.0
                } else {
                    (d_ab * d_k) / (d_ab + d_k)
                }
            };
            tortuosity.porosity_over_tortuosity(eps) * d_b
        }
    }
}

/// TVD slope limiter for MUSCL species reconstruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeciesLimiter {
    /// Smooth C¹ van Albada limiter `(r² + r) / (r² + 1)` (default).
    #[default]
    VanAlbada,
    /// Minmod limiter `max(0, min(1, r))`.
    Minmod,
    /// Monotonized central (MC) limiter `max(0, min(2r, (1+r)/2, 2))`.
    Mc,
}

impl SpeciesLimiter {
    /// Evaluate limiter `ψ(r)` for consecutive slope ratio `r`.
    #[inline]
    pub fn eval(self, r: f64) -> f64 {
        if !r.is_finite() || r <= 0.0 {
            return 0.0;
        }
        match self {
            Self::VanAlbada => (r * r + r) / (r * r + 1.0),
            Self::Minmod => r.min(1.0),
            Self::Mc => (2.0 * r).min(0.5 * (1.0 + r)).min(2.0),
        }
    }
}

/// Advective face-reconstruction scheme for species mass fractions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeciesAdvectionScheme {
    /// First-order upwind (monotone, `ng >= 1`).
    Upwind,
    /// Second-order TVD MUSCL reconstruction with mass-fraction normalization (`ng >= 2` for MPI parity).
    Muscl(SpeciesLimiter),
    /// Second-order centered face interpolation.
    Central,
}

impl Default for SpeciesAdvectionScheme {
    fn default() -> Self {
        Self::Muscl(SpeciesLimiter::VanAlbada)
    }
}

/// Physical boundary condition for species transport on a [`BoundarySide`].
#[derive(Clone, Debug, PartialEq)]
pub enum SpeciesBoundaryCondition {
    /// Fixed mass fractions `Y_s` at the boundary face (must sum to `1`).
    /// Gas that leaves faster than diffusion across half a cell has the fractions of the cell instead.
    Dirichlet(Vec<f64>),
    /// Zero normal diffusive gradient (`∂Y_s/∂n = 0`), advective flux uses interior state.
    ZeroGradient,
    /// Impermeable closed wall (`F_s = 0`, zero advective and diffusive flux).
    Impermeable,
    /// Periodic boundary handled by mesh halo exchange.
    Periodic,
}

/// Local thermo-chemical and porous state passed to [`HeterogeneousReactionLaw::evaluate`].
#[derive(Clone, Copy, Debug)]
pub struct ReactionInput<'a> {
    /// Gas void fraction `ε = 1 - φ`.
    pub eps: f64,
    /// Solid volume fraction `φ`.
    pub phi: f64,
    /// Intrinsic gas density `ρ` [kg/m³].
    pub rho: f64,
    /// Gas temperature `T_g` \[K\].
    pub t_gas: f64,
    /// Solid temperature `T_s` \[K\].
    pub t_solid: f64,
    /// Intrinsic gas pressure `p` \[Pa\].
    pub pressure: f64,
    /// Intrinsic solid material density `ρ_s` [kg/m³].
    pub rho_solid: f64,
    /// Specific solid surface area `S_v` [m²/m³] (`0.0` when unset).
    pub specific_surface_area: f64,
    /// Local species mass fractions `Y_s` (`Σ Y_s = 1`).
    pub y_species: &'a [f64],
}

/// Scalar outputs returned by [`HeterogeneousReactionLaw::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReactionRates {
    /// Volumetric solid mass consumption rate `ω_solid` [kg/(m³·s)] (`d(ρ_s φ)/dt = -ω_solid`).
    pub omega_solid: f64,
    /// Volumetric chemical heat release `q_chem` [W/m³] (`> 0` exothermic).
    pub q_chem: f64,
}

/// Generic heterogeneous gas–solid reaction law for porous media.
///
/// Exact mass stoichiometry requires `(-ω_solid) + Σ_s ω_s = 0` (i.e. `Σ_s ω_s = ω_solid`),
/// so solid mass consumed (`d(ρ_s φ)/dt = -ω_solid`) equals net gas mass produced (`Σ_s ω_s`).
pub trait HeterogeneousReactionLaw: Send + Sync {
    /// Evaluate per-species gas production `omega_species` [kg/(m³·s)], solid consumption
    /// `omega_solid` [kg/(m³·s)], and chemical heat release `q_chem` [W/m³].
    fn evaluate(&self, input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates;
}

/// Compute stoichiometry mass-balance residual `|Σ_s ω_s - ω_solid|`.
#[inline]
pub fn stoichiometry_residual(omega_solid: f64, omega_species: &[f64]) -> f64 {
    let sum_gas: f64 = omega_species.iter().copied().sum();
    (sum_gas - omega_solid).abs()
}

/// Inert (zero-reaction) law.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoReaction;

impl HeterogeneousReactionLaw for NoReaction {
    fn evaluate(&self, _input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
        omega_species.fill(0.0);
        ReactionRates::default()
    }
}

/// First-order volumetric reaction `ν_s S(s) + Ox(g) -> (1 + α) Prod(g)` with smooth `φ` scaling.
///
/// When `solid_mass_ratio == 0.0` and `phi_power == 0.0`, this reduces to a constant-rate
/// gas-phase conversion `ω_ox = -ρ k Y_ox`, `ω_prod = +ρ k Y_ox`, `ω_solid = 0`, matching the
/// exact analytical Thiele and advection–diffusion–reaction benchmarks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FirstOrderHeterogeneousReaction {
    /// Species index of the consumed oxidizer.
    pub oxidizer_idx: usize,
    /// Species index of the produced gas species.
    pub product_idx: usize,
    /// Pre-exponential volumetric rate constant `k_0` [1/s] at reference `φ_ref`.
    pub rate_const: f64,
    /// Activation energy `E_a` [J/mol] (`0.0` for isothermal rate).
    pub activation_energy: f64,
    /// Solid mass consumed per unit oxidizer mass consumed (`α >= 0`).
    pub solid_mass_ratio: f64,
    /// Reference solid fraction `φ_ref` (`> 0`) for smooth surface-area scaling `(φ / φ_ref)^phi_power`.
    pub phi_ref: f64,
    /// Smooth exponent `p >= 0` in `(φ / φ_ref)^p` (`p >= 1` vanishes smoothly as `φ -> 0`).
    pub phi_power: f64,
    /// Exothermic heat release per unit solid mass consumed [J/kg_solid].
    pub heat_of_reaction: f64,
}

impl FirstOrderHeterogeneousReaction {
    /// Pure first-order oxidizer-to-product conversion with `ω_solid = 0` for constant-`φ` ADR verification.
    pub fn constant_rate(oxidizer_idx: usize, product_idx: usize, k_rate: f64) -> Self {
        assert_ne!(oxidizer_idx, product_idx, "oxidizer and product must differ");
        assert!(k_rate >= 0.0, "k_rate must be >= 0");
        Self {
            oxidizer_idx,
            product_idx,
            rate_const: k_rate,
            activation_energy: 0.0,
            solid_mass_ratio: 0.0,
            phi_ref: 1.0,
            phi_power: 0.0,
            heat_of_reaction: 0.0,
        }
    }

    /// Smooth solid-consuming Arrhenius reaction with `S_v(φ) ∝ (φ / φ_ref)^phi_power`.
    #[allow(clippy::too_many_arguments)]
    pub fn solid_consuming(
        oxidizer_idx: usize,
        product_idx: usize,
        rate_const: f64,
        activation_energy: f64,
        solid_mass_ratio: f64,
        phi_ref: f64,
        phi_power: f64,
        heat_of_reaction: f64,
    ) -> Self {
        assert_ne!(oxidizer_idx, product_idx, "oxidizer and product must differ");
        assert!(rate_const >= 0.0, "rate_const must be >= 0");
        assert!(solid_mass_ratio >= 0.0, "solid_mass_ratio must be >= 0");
        assert!(phi_ref > 0.0, "phi_ref must be > 0");
        assert!(phi_power >= 0.0, "phi_power must be >= 0");
        Self {
            oxidizer_idx,
            product_idx,
            rate_const,
            activation_energy,
            solid_mass_ratio,
            phi_ref,
            phi_power,
            heat_of_reaction,
        }
    }
}

impl HeterogeneousReactionLaw for FirstOrderHeterogeneousReaction {
    fn evaluate(&self, input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
        omega_species.fill(0.0);
        let y_ox = input.y_species[self.oxidizer_idx].max(0.0);
        if y_ox <= 0.0 || self.rate_const <= 0.0 {
            return ReactionRates::default();
        }
        let phi_fac = if self.phi_power == 0.0 {
            1.0
        } else if input.phi <= 0.0 {
            return ReactionRates::default();
        } else {
            (input.phi / self.phi_ref).powf(self.phi_power)
        };
        let arrh = if self.activation_energy == 0.0 {
            1.0
        } else {
            (-self.activation_energy / (UNIVERSAL_GAS_CONSTANT * input.t_solid.max(1.0))).exp()
        };
        let r_ox = input.rho * self.rate_const * phi_fac * arrh * y_ox;
        let omega_solid = self.solid_mass_ratio * r_ox;
        omega_species[self.oxidizer_idx] = -r_ox;
        omega_species[self.product_idx] = r_ox + omega_solid;
        ReactionRates {
            omega_solid,
            q_chem: self.heat_of_reaction * omega_solid,
        }
    }
}

/// One step in a [`MultiStepHeterogeneousReaction`] network.
#[derive(Clone, Debug, PartialEq)]
pub struct HeterogeneousReactionStep {
    /// Consumed gas reactant species index.
    pub reactant_idx: usize,
    /// Product species `(species_idx, mass_fraction_of_total_product)` summing to `1.0`.
    pub products: Vec<(usize, f64)>,
    /// Pre-exponential volumetric rate factor `A` [1/(s·K^beta)].
    pub pre_exponential: f64,
    /// Temperature exponent `β` in `A T_s^β exp(-E_a / (R_u T_s))`.
    pub temp_exponent: f64,
    /// Activation energy `E_a` [J/mol].
    pub activation_energy: f64,
    /// Solid mass consumed per unit reactant gas mass consumed (`α >= 0`).
    pub solid_mass_ratio: f64,
    /// Reference solid fraction `φ_ref` (`> 0`).
    pub phi_ref: f64,
    /// Smooth solid-fraction exponent `p >= 0`.
    pub phi_power: f64,
    /// Heat release per unit solid mass consumed [J/kg_solid].
    pub heat_of_reaction: f64,
}

/// Arbitrary-species network of heterogeneous gas–solid reactions with exact mass stoichiometry.
#[derive(Clone, Debug, Default)]
pub struct MultiStepHeterogeneousReaction {
    /// Reaction steps summed additively at every cell.
    pub steps: Vec<HeterogeneousReactionStep>,
}

impl HeterogeneousReactionLaw for MultiStepHeterogeneousReaction {
    fn evaluate(&self, input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
        omega_species.fill(0.0);
        let mut total_solid = 0.0;
        let mut total_q = 0.0;
        let t_s = input.t_solid.max(1.0);
        for step in &self.steps {
            let y_r = input.y_species[step.reactant_idx].max(0.0);
            if y_r <= 0.0 || step.pre_exponential <= 0.0 {
                continue;
            }
            let phi_fac = if step.phi_power == 0.0 {
                1.0
            } else if input.phi <= 0.0 {
                continue;
            } else {
                (input.phi / step.phi_ref).powf(step.phi_power)
            };
            let t_fac = if step.temp_exponent == 0.0 {
                1.0
            } else {
                t_s.powf(step.temp_exponent)
            };
            let arrh = if step.activation_energy == 0.0 {
                1.0
            } else {
                (-step.activation_energy / (UNIVERSAL_GAS_CONSTANT * t_s)).exp()
            };
            let r_gas = input.rho * step.pre_exponential * t_fac * arrh * phi_fac * y_r;
            let w_solid = step.solid_mass_ratio * r_gas;
            let total_prod = r_gas + w_solid;
            omega_species[step.reactant_idx] -= r_gas;
            let split_sum: f64 = step.products.iter().map(|&(_, f)| f).sum();
            if split_sum > 0.0 {
                for &(p_idx, frac) in &step.products {
                    omega_species[p_idx] += total_prod * (frac / split_sum);
                }
            }
            total_solid += w_solid;
            total_q += step.heat_of_reaction * w_solid;
        }
        ReactionRates {
            omega_solid: total_solid,
            q_chem: total_q,
        }
    }
}

/// Anisotropic 2-D `(φ, d_f)` tabulated tortuosity binding for [`PorousSpeciesConfig`].
#[derive(Clone, Debug, PartialEq)]
pub struct PorousSpeciesClosure2D {
    /// Shared 2-D closure bundle supplying `(τ_para, τ_perp)`.
    pub bundle: Arc<PorousClosureBundle2D>,
    /// Fallback characteristic diameter `d_f` \[m\] when `specific_surface_area` is unavailable.
    pub fiber_diameter: f64,
    /// Coordinate axis (`0 = x`, `1 = y`, `2 = z`) aligned with `τ_para`; orthogonal axes use `τ_perp`.
    pub parallel_axis: usize,
}

impl PorousSpeciesClosure2D {
    /// Evaluate tortuosity `τ(φ, d_f)` along `axis ∈ {0, 1, 2}` from local `(φ, S_v)`.
    #[inline]
    pub fn tortuosity_for_axis(&self, axis: usize, phi: f64, s_v: f64) -> f64 {
        let d_f = effective_cylinder_diameter(phi, s_v).unwrap_or(self.fiber_diameter);
        if axis == self.parallel_axis {
            self.bundle.tau_para.eval(phi, d_f)
        } else {
            self.bundle.tau_perp.eval(phi, d_f)
        }
    }
}

/// Configuration for multi-species porous advection–diffusion–reaction transport.
#[derive(Clone)]
pub struct PorousSpeciesConfig {
    /// Per-species transport and molecular properties (arbitrary `N_s >= 1`).
    pub species: Vec<SpeciesProperties>,
    /// Effective porous diffusivity model (Bosanquet or direct reference).
    pub diffusivity: PorousDiffusivityModel,
    /// Optional 2-D `(φ, d_f)` tabulated anisotropic tortuosity closure overriding scalar tortuosity.
    pub closure_bundle: Option<PorousSpeciesClosure2D>,
    /// Advective face-reconstruction scheme (`Upwind`, `Muscl`, or `Central`).
    pub advection: SpeciesAdvectionScheme,
    /// Boundary conditions indexed by `BoundarySide::as_index()` (`[XLo, XHi, YLo, YHi, ZLo, ZHi]`).
    pub boundaries: [SpeciesBoundaryCondition; 6],
    /// Intrinsic solid material density `ρ_s` [kg/m³] used in `d(ρ_s φ)/dt = -ω_solid`.
    pub rho_solid: f64,
    /// Whether to update [`PorosityField`] (`φ`, `ε = 1 - φ`) from `ω_solid`.
    pub update_solid_fraction: bool,
    /// Whether to apply Hirschfelder–Curtiss diffusive correction velocity so `Σ j_s = 0`.
    pub diffusive_mass_correction: bool,
    /// Safety CFL number for [`species_cfl_dt`].
    pub cfl: f64,
    /// Minimum gas void fraction floor `ε_min`.
    pub eps_min: f64,
    /// Maximum tolerated stoichiometry residual `|Σ ω_s - ω_solid|` relative to `max(1, Σ |ω_s|)`.
    pub stoichiometry_tol: f64,
    /// Heterogeneous gas–solid reaction law.
    pub reaction: Arc<dyn HeterogeneousReactionLaw>,
    /// Initial uniform mass fractions used by [`init_porous_species_system`].
    pub initial_y: Vec<f64>,
}

#[inline]
fn side_index(side: BoundarySide) -> usize {
    match side {
        BoundarySide::XLo => 0,
        BoundarySide::XHi => 1,
        BoundarySide::YLo => 2,
        BoundarySide::YHi => 3,
        BoundarySide::ZLo => 4,
        BoundarySide::ZHi => 5,
    }
}

impl PorousSpeciesConfig {
    /// Construct a configuration for `species` with `initial_y` mass fractions and [`NoReaction`].
    pub fn new(species: Vec<SpeciesProperties>, initial_y: Vec<f64>) -> Self {
        assert!(!species.is_empty(), "at least one species is required");
        assert_eq!(
            species.len(),
            initial_y.len(),
            "initial_y length must match species count"
        );
        let sum_y: f64 = initial_y.iter().copied().sum();
        assert!(
            (sum_y - 1.0).abs() < 1e-10,
            "initial_y must sum to 1 (got {sum_y})"
        );
        Self {
            species,
            diffusivity: PorousDiffusivityModel::default(),
            closure_bundle: None,
            advection: SpeciesAdvectionScheme::default(),
            boundaries: [
                SpeciesBoundaryCondition::ZeroGradient,
                SpeciesBoundaryCondition::ZeroGradient,
                SpeciesBoundaryCondition::ZeroGradient,
                SpeciesBoundaryCondition::ZeroGradient,
                SpeciesBoundaryCondition::ZeroGradient,
                SpeciesBoundaryCondition::ZeroGradient,
            ],
            rho_solid: 1500.0,
            update_solid_fraction: true,
            diffusive_mass_correction: true,
            cfl: 0.4,
            eps_min: 1e-6,
            stoichiometry_tol: 1e-11,
            reaction: Arc::new(NoReaction),
            initial_y,
        }
    }

    /// Number of transported species `N_s`.
    #[inline]
    pub fn n_species(&self) -> usize {
        self.species.len()
    }

    /// Set the boundary condition on `side`.
    pub fn with_boundary(mut self, side: BoundarySide, bc: SpeciesBoundaryCondition) -> Self {
        if let SpeciesBoundaryCondition::Dirichlet(ref y) = bc {
            assert_eq!(y.len(), self.species.len(), "Dirichlet BC species count mismatch");
            let s: f64 = y.iter().copied().sum();
            assert!((s - 1.0).abs() < 1e-10, "Dirichlet BC Y_s must sum to 1 (got {s})");
        }
        self.boundaries[side_index(side)] = bc;
        self
    }

    /// Set the heterogeneous reaction law.
    pub fn with_reaction(mut self, reaction: impl HeterogeneousReactionLaw + 'static) -> Self {
        self.reaction = Arc::new(reaction);
        self
    }

    /// Set the diffusivity model.
    pub fn with_diffusivity(mut self, diffusivity: PorousDiffusivityModel) -> Self {
        self.diffusivity = diffusivity;
        self
    }

    /// Attach a 2-D `(φ, d_f)` tabulated [`PorousClosureBundle2D`] for anisotropic tortuosity (`τ_para` along axis 0, `τ_perp` along axes 1–2).
    ///
    /// # Panics
    /// Panics if `fiber_diameter` is non-finite or `<= 0`.
    pub fn with_closure_bundle(
        self,
        bundle: Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
    ) -> Self {
        self.with_closure_bundle_parallel_axis(bundle, fiber_diameter, 0)
    }

    /// Attach a 2-D `(φ, d_f)` tabulated [`PorousClosureBundle2D`] with an explicit parallel axis (`0 = x`, `1 = y`, `2 = z`).
    ///
    /// # Panics
    /// Panics if `fiber_diameter` is non-finite or `<= 0`, or if `parallel_axis >= 3`.
    pub fn with_closure_bundle_parallel_axis(
        mut self,
        bundle: Arc<PorousClosureBundle2D>,
        fiber_diameter: f64,
        parallel_axis: usize,
    ) -> Self {
        assert!(
            fiber_diameter.is_finite() && fiber_diameter > 0.0,
            "fiber_diameter must be finite and > 0"
        );
        assert!(parallel_axis < 3, "parallel_axis must be 0, 1, or 2");
        self.closure_bundle = Some(PorousSpeciesClosure2D {
            bundle,
            fiber_diameter,
            parallel_axis,
        });
        self
    }

    /// Evaluate effective porous diffusivity `D_eff` [m²/s] for `species_idx` along `axis ∈ {0, 1, 2}`.
    #[inline]
    pub fn effective_diffusivity_axis(
        &self,
        species_idx: usize,
        axis: usize,
        eps: f64,
        s_v: f64,
        temp: f64,
        pressure: f64,
    ) -> f64 {
        let sp = &self.species[species_idx];
        match &self.closure_bundle {
            None => bosanquet_effective_diffusivity(sp, eps, temp, pressure, self.diffusivity),
            Some(cb) => {
                let eps_c = eps.clamp(EPS_FLOOR, 1.0);
                let phi = (1.0 - eps_c).max(0.0);
                let tau = cb.tortuosity_for_axis(axis, phi, s_v).max(1e-12);
                match self.diffusivity {
                    PorousDiffusivityModel::Bosanquet { pore_diameter, .. } => {
                        bosanquet_effective_diffusivity(
                            sp,
                            eps_c,
                            temp,
                            pressure,
                            PorousDiffusivityModel::Bosanquet {
                                pore_diameter,
                                tortuosity: TortuosityModel::Constant(tau),
                            },
                        )
                    }
                    PorousDiffusivityModel::DirectReference => (eps_c / tau) * sp.d_ref,
                }
            }
        }
    }

    /// Set the advection scheme.
    pub fn with_advection(mut self, advection: SpeciesAdvectionScheme) -> Self {
        self.advection = advection;
        self
    }

    /// Set solid density `ρ_s` [kg/m³] and whether `φ` evolves from `ω_solid`.
    pub fn with_solid_evolution(mut self, rho_solid: f64, update_solid_fraction: bool) -> Self {
        assert!(rho_solid > 0.0, "rho_solid must be > 0");
        self.rho_solid = rho_solid;
        self.update_solid_fraction = update_solid_fraction;
        self
    }
}

/// Marks an app in which [`PorousSpeciesPlugin`] advances the species.
#[derive(Default)]
pub(crate) struct SpeciesInTimeSteps {
    /// Whether a run was told that the gas is steady and the species are not.
    pub(crate) told_unsteady: bool,
}

/// What the gas solver tells [`PorousSpeciesPlugin`] about a time step.
#[derive(Clone, Debug, Default)]
struct GasMotion {
    /// Mass flux through the high face of each cell along x, y, z [kg/(m²·s)], averaged over the stages.
    flux: [Vec<f64>; 3],
    /// Whether every stage of the time step gave a flux.
    known: bool,
    /// Whether a step of the plugin is running, which uses all this.
    active: bool,
    /// Cells inside immersed bodies; empty without bodies.
    body: Vec<bool>,
    /// Solid fraction from which on the gas solver seals the faces to other cells.
    sealed_from: Option<f64>,
    /// Whether y is the radius of an axisymmetric mesh.
    axisymmetric: bool,
    /// Mass that the gas solver adds to each cell for the radial flow [kg/(m³·s)], averaged over the
    /// stages; empty without.
    radial: Vec<f64>,
    /// Species that sources add with the gas [kg/(m³·s)], indexed `s * n_cells + c`; empty without.
    added: Vec<f64>,
    /// Largest time step of the species that [`porous_species_cfl_system`] found; zero without.
    largest_dt: f64,
}

impl GasMotion {
    fn in_body(&self, c: usize) -> bool {
        self.active && self.body.get(c) == Some(&true)
    }

    /// Whether the gas solver seals cell `c` against open cells.
    fn sealed(&self, por: &PorosityField, c: usize) -> bool {
        self.active && self.sealed_from.is_some_and(|phi| 1.0 - por.eps[c] >= phi)
    }
}

/// Flat Structure-of-Arrays (SoA) state for multi-species porous ADR transport.
#[derive(Clone, Debug, Default)]
pub struct PorousSpeciesState {
    n_species: usize,
    n_cells: usize,
    /// Conserved volume-averaged species density `C_s = ε ρ Y_s` [kg/m³], indexed `s * n_cells + c`.
    pub rho_eps_y: Vec<f64>,
    /// Species mass fractions `Y_s` (`Σ_s Y_s = 1`), indexed `s * n_cells + c`.
    pub y: Vec<f64>,
    /// Conserved species RHS `∂(ε ρ Y_s)/∂t` [kg/(m³·s)], indexed `s * n_cells + c`.
    pub rhs: Vec<f64>,
    /// RK stage backup of `rho_eps_y`.
    u0: Vec<f64>,
    /// RK stage backup of `PorosityField::phi`.
    phi0: Vec<f64>,
    /// Last-evaluated volumetric solid consumption `ω_solid` [kg/(m³·s)] per cell.
    pub omega_solid: Vec<f64>,
    /// Last-evaluated volumetric chemical heat release `q_chem` [W/m³] per cell.
    pub q_chem: Vec<f64>,
    /// Superficial velocity `u_D = ε u_g` [m/s] per cell (`[u_Dx, u_Dy, u_Dz]`).
    pub u_darcy: Vec<[f64; 3]>,
    /// Intrinsic gas density `ρ` [kg/m³] per cell.
    pub rho: Vec<f64>,
    /// Gas temperature `T_g` \[K\] per cell.
    pub temp: Vec<f64>,
    /// Solid temperature `T_s` \[K\] per cell.
    pub temp_solid: Vec<f64>,
    /// Intrinsic gas pressure `p` \[Pa\] per cell.
    pub pressure: Vec<f64>,
    /// Specific solid surface area `S_v` [m²/m³] per cell (defaults to `0.0`).
    pub specific_surface_area: Vec<f64>,
    /// Largest relative gap, over all ranks, that the last step of [`PorousSpeciesPlugin`] opened
    /// between the species mass and the gas mass of a cell, before it set the one to the other.
    pub mass_gap: f64,
    /// Sum of these gaps per cell, forgotten as fast as the flow replaces the gas of the cell.
    mass_drift: Vec<f64>,
    /// Share of the gas in the whole domain that [`PorousSpeciesPlugin`] found without its species, as
    /// when an app adds gas alone; negative for species without gas.
    pub unmatched_gas: f64,
    gas: GasMotion,
    /// Scratch effective diffusivity `D_eff,s` [m²/s], indexed `s * n_cells + c`.
    d_eff: Vec<f64>,
    omega_scratch: Vec<f64>,
    j_raw_scratch: Vec<f64>,
    y_l_scratch: Vec<f64>,
    y_r_scratch: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_send_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_recv_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_ops: crate::mpi_util::SendRecvOpsStore,
}

impl PorousSpeciesState {
    /// Allocate and initialize uniform species state for `n_species` and `n_cells`.
    pub fn new(n_species: usize, n_cells: usize) -> Self {
        let mut s = Self::default();
        s.resize(n_species, n_cells);
        s
    }

    /// Resize all SoA buffers to `(n_species, n_cells)` without reallocating if capacity suffices.
    pub fn resize(&mut self, n_species: usize, n_cells: usize) {
        self.n_species = n_species;
        self.n_cells = n_cells;
        let ns_nc = n_species * n_cells;
        self.rho_eps_y.resize(ns_nc, 0.0);
        self.y.resize(ns_nc, 0.0);
        self.rhs.resize(ns_nc, 0.0);
        self.u0.resize(ns_nc, 0.0);
        self.phi0.resize(n_cells, 0.0);
        self.omega_solid.resize(n_cells, 0.0);
        self.q_chem.resize(n_cells, 0.0);
        self.u_darcy.resize(n_cells, [0.0; 3]);
        self.rho.resize(n_cells, 1.0);
        self.temp.resize(n_cells, 300.0);
        self.temp_solid.resize(n_cells, 300.0);
        self.pressure.resize(n_cells, 101_325.0);
        self.specific_surface_area.resize(n_cells, 0.0);
        self.mass_drift.resize(n_cells, 0.0);
        self.d_eff.resize(ns_nc, 0.0);
        self.omega_scratch.resize(n_species, 0.0);
        self.j_raw_scratch.resize(n_species, 0.0);
        self.y_l_scratch.resize(n_species, 0.0);
        self.y_r_scratch.resize(n_species, 0.0);
    }

    /// Number of species `N_s`.
    #[inline]
    pub fn n_species(&self) -> usize {
        self.n_species
    }

    /// Number of cells (owned + ghosts).
    #[inline]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Mass flux of the gas solver in the last time step [kg/(m²·s)], averaged over its stages, through
    /// the face between raw cell `c` and the next one along `axis`.
    ///
    /// `None` unless [`PorousSpeciesPlugin`] and one of the volume-averaged flux plugins are in the app.
    pub fn gas_mass_flux(&self, axis: usize, c: usize) -> Option<f64> {
        self.gas.known.then(|| self.gas.flux[axis][c])
    }

    /// Read species mass fraction `Y_{s,c}`.
    #[inline]
    pub fn y_at(&self, species: usize, cell: usize) -> f64 {
        self.y[species * self.n_cells + cell]
    }

    /// Read conserved species density `C_{s,c} = ε_c ρ_c Y_{s,c}`.
    #[inline]
    pub fn rho_eps_y_at(&self, species: usize, cell: usize) -> f64 {
        self.rho_eps_y[species * self.n_cells + cell]
    }

    /// Initialize uniform intrinsic state `(ρ, u_D, T, p, Y_s)` on all cells using `por.eps`.
    pub fn init_uniform(
        &mut self,
        por: &PorosityField,
        rho: f64,
        u_darcy: [f64; 3],
        temp: f64,
        pressure: f64,
        y_init: &[f64],
    ) {
        let n_cells = por.eps.len();
        let n_species = y_init.len();
        self.resize(n_species, n_cells);
        let sum_y: f64 = y_init.iter().copied().sum();
        assert!(sum_y > 0.0, "y_init sum must be > 0");
        self.rho.fill(rho);
        self.u_darcy.fill(u_darcy);
        self.temp.fill(temp);
        self.temp_solid.fill(temp);
        self.pressure.fill(pressure);
        self.specific_surface_area.fill(0.0);
        self.omega_solid.fill(0.0);
        self.q_chem.fill(0.0);
        for c in 0..n_cells {
            let eps = por.eps[c].max(EPS_FLOOR);
            for (s, &ys) in y_init.iter().enumerate() {
                let yn = ys / sum_y;
                self.y[s * n_cells + c] = yn;
                self.rho_eps_y[s * n_cells + c] = eps * rho * yn;
            }
        }
    }

    /// Reconstruct normalized mass fractions `Y_s = C_s / Σ_k C_k` and intrinsic `ρ = (Σ_k C_k) / ε`.
    pub fn sync_mass_fractions_from_conserved(&mut self, por: &PorosityField, update_rho: bool) {
        let nc = self.n_cells;
        let ns = self.n_species;
        for c in 0..nc {
            let mut sum_c = 0.0;
            for s in 0..ns {
                let v = self.rho_eps_y[s * nc + c].max(0.0);
                self.rho_eps_y[s * nc + c] = v;
                sum_c += v;
            }
            if sum_c > MASS_FLOOR {
                let inv = 1.0 / sum_c;
                for s in 0..ns {
                    self.y[s * nc + c] = self.rho_eps_y[s * nc + c] * inv;
                }
                if update_rho {
                    self.rho[c] = (sum_c / por.eps[c].max(EPS_FLOOR)).max(RHO_FLOOR);
                }
            }
        }
    }

    /// Populate `(ρ, u_D, T, p)` from `CfdState` and `Eos` using `PorosityField`.
    pub fn sync_flow_from_cfd<E: Eos + ?Sized>(
        &mut self,
        cfd: &CfdState,
        por: &PorosityField,
        eos: &E,
    ) {
        let nc = cfd.u.len();
        assert_eq!(nc, self.n_cells, "CfdState length mismatch");
        for c in 0..nc {
            let eps = por.eps[c].max(EPS_FLOOR);
            let u_intr = cfd.u[c] * (1.0 / eps);
            let prim = eos.cons_to_prim(&u_intr);
            self.rho[c] = prim.rho.max(RHO_FLOOR);
            // Without pores and gas the velocity is 0/0. Any other gas state shows its faults here.
            self.u_darcy[c] = if por.eps[c] <= EPS_FLOOR && cfd.u[c] == ConsVar::ZERO {
                [0.0; 3]
            } else {
                [eps * prim.u, eps * prim.v, eps * prim.w]
            };
            self.pressure[c] = prim.p.max(1e-12);
            self.temp[c] = prim.t.max(1.0);
        }
    }

    /// Compute total owned species mass `Σ_c V_c (ε ρ Y_s)` for each species `s` \[kg\].
    pub fn owned_species_masses<M: StructuredMesh>(&self, mesh: &M) -> Vec<f64> {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let nc = self.n_cells;
        let mut totals = vec![0.0; self.n_species];
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    let vol = mesh.cell_volume(c);
                    for (s, tot) in totals.iter_mut().enumerate() {
                        *tot += vol * self.rho_eps_y[s * nc + c];
                    }
                }
            }
        }
        totals
    }

    /// Compute total owned gas mass `Σ_c V_c Σ_s C_{s,c}` \[kg\].
    pub fn owned_total_gas_mass<M: StructuredMesh>(&self, mesh: &M) -> f64 {
        self.owned_species_masses(mesh).into_iter().sum()
    }

    /// Compute total owned solid mass `Σ_c V_c ρ_s φ_c` \[kg\].
    pub fn owned_total_solid_mass<M: StructuredMesh>(
        mesh: &M,
        por: &PorosityField,
        rho_solid: f64,
    ) -> f64 {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let mut total = 0.0;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    total += mesh.cell_volume(c) * rho_solid * por.phi[c];
                }
            }
        }
        total
    }

    /// Maximum `|Σ_s Y_{s,c} - 1|` over all owned cells.
    pub fn max_mass_fraction_sum_error<M: StructuredMesh>(&self, mesh: &M) -> f64 {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let nc = self.n_cells;
        let mut max_err = 0.0f64;
        for k in 0..nk {
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    let mut s_y = 0.0;
                    for s in 0..self.n_species {
                        s_y += self.y[s * nc + c];
                    }
                    max_err = max_err.max((s_y - 1.0).abs());
                }
            }
        }
        max_err
    }
}

/// Detect which of `[XLo, XHi, YLo, YHi, ZLo, ZHi]` are physical boundaries on this rank.
#[inline]
pub fn detect_physical_sides<M: StructuredMesh>(mesh: &M) -> [bool; 6] {
    let mut phys = [false; 6];
    mesh.for_each_face(&mut |f| {
        if let Some(patch) = f.patch {
            if let Some(side) = BoundarySide::from_index(patch) {
                phys[side_index(side)] = true;
            }
        }
    });
    phys
}

/// Exchange species mass fractions, conserved densities, flow scalars, and porosity across
/// periodic local copies and (under `mpi-routing`) MPI rank-cut halo links.
pub fn exchange_species_halos<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    let plan = mesh.halo_plan();
    let ns = state.n_species;
    let nc = state.n_cells;

    for copy in &plan.local_copies {
        for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
            for s in 0..ns {
                state.y[s * nc + dst] = state.y[s * nc + src];
                state.rho_eps_y[s * nc + dst] = state.rho_eps_y[s * nc + src];
            }
            state.rho[dst] = state.rho[src];
            state.u_darcy[dst] = state.u_darcy[src];
            state.temp[dst] = state.temp[src];
            state.temp_solid[dst] = state.temp_solid[src];
            state.pressure[dst] = state.pressure[src];
            por.eps[dst] = por.eps[src];
            por.phi[dst] = por.phi[src];
        }
    }

    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm {
        if !plan.is_serial() && !plan.links.is_empty() {
            let stride = 2 * ns + 9;
            let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
            let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
            state.halo_send_buf.resize(total_send * stride, 0.0);
            state.halo_recv_buf.resize(total_recv * stride, 0.0);

            let mut cursor = 0usize;
            for link in &plan.links {
                for &c in &link.send_cells {
                    for s in 0..ns {
                        state.halo_send_buf[cursor + s] = state.y[s * nc + c];
                        state.halo_send_buf[cursor + ns + s] = state.rho_eps_y[s * nc + c];
                    }
                    let base = cursor + 2 * ns;
                    state.halo_send_buf[base] = state.rho[c];
                    state.halo_send_buf[base + 1] = state.u_darcy[c][0];
                    state.halo_send_buf[base + 2] = state.u_darcy[c][1];
                    state.halo_send_buf[base + 3] = state.u_darcy[c][2];
                    state.halo_send_buf[base + 4] = state.temp[c];
                    state.halo_send_buf[base + 5] = state.temp_solid[c];
                    state.halo_send_buf[base + 6] = state.pressure[c];
                    state.halo_send_buf[base + 7] = por.eps[c];
                    state.halo_send_buf[base + 8] = por.phi[c];
                    cursor += stride;
                }
            }

            {
                let mut ops: Vec<SendRecvOp<'_>> = state.halo_ops.take();
                let mut send_rest = state.halo_send_buf.as_slice();
                let mut recv_rest = state.halo_recv_buf.as_mut_slice();
                for link in &plan.links {
                    let s_len = link.send_cells.len() * stride;
                    let r_len = link.recv_cells.len() * stride;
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
                state.halo_ops.restore(ops);
            }

            let mut rcursor = 0usize;
            for link in &plan.links {
                for &c in &link.recv_cells {
                    for s in 0..ns {
                        state.y[s * nc + c] = state.halo_recv_buf[rcursor + s];
                        state.rho_eps_y[s * nc + c] = state.halo_recv_buf[rcursor + ns + s];
                    }
                    let base = rcursor + 2 * ns;
                    state.rho[c] = state.halo_recv_buf[base];
                    state.u_darcy[c] = [
                        state.halo_recv_buf[base + 1],
                        state.halo_recv_buf[base + 2],
                        state.halo_recv_buf[base + 3],
                    ];
                    state.temp[c] = state.halo_recv_buf[base + 4];
                    state.temp_solid[c] = state.halo_recv_buf[base + 5];
                    state.pressure[c] = state.halo_recv_buf[base + 6];
                    por.eps[c] = state.halo_recv_buf[base + 7];
                    por.phi[c] = state.halo_recv_buf[base + 8];
                    rcursor += stride;
                }
            }
        }
    }
}

/// Populate physical-boundary ghost cells for species mass fractions and flow scalars.
fn fill_physical_boundary_ghosts<M: StructuredMesh>(
    mesh: &M,
    phys_sides: [bool; 6],
    state: &mut PorousSpeciesState,
    por: &PorosityField,
    cfg: &PorousSpeciesConfig,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = state.n_species;
    let nc = state.n_cells;
    if ng == 0 {
        return;
    }

    let apply_cell = |state: &mut PorousSpeciesState,
                      por: &PorosityField,
                      bc: &SpeciesBoundaryCondition,
                      c_int: usize,
                      c_ghost: usize,
                      layer: usize| {
        state.rho[c_ghost] = state.rho[c_int];
        state.u_darcy[c_ghost] = state.u_darcy[c_int];
        state.temp[c_ghost] = state.temp[c_int];
        state.temp_solid[c_ghost] = state.temp_solid[c_int];
        state.pressure[c_ghost] = state.pressure[c_int];
        let eps = por.eps[c_int].max(EPS_FLOOR);
        match bc {
            SpeciesBoundaryCondition::Dirichlet(y_bc) => {
                // Linear reflection across the boundary face at layer 0 preserves 2nd-order slopes.
                let factor = (2 * layer + 1) as f64;
                for s in 0..ns {
                    let y_g = if layer == 0 {
                        2.0 * y_bc[s] - state.y[s * nc + c_int]
                    } else {
                        (1.0 + factor) * y_bc[s] - factor * state.y[s * nc + c_int]
                    };
                    state.y[s * nc + c_ghost] = y_g;
                    state.rho_eps_y[s * nc + c_ghost] = eps * state.rho[c_int] * y_g;
                }
            }
            SpeciesBoundaryCondition::ZeroGradient | SpeciesBoundaryCondition::Impermeable => {
                for s in 0..ns {
                    let y_i = state.y[s * nc + c_int];
                    state.y[s * nc + c_ghost] = y_i;
                    state.rho_eps_y[s * nc + c_ghost] = eps * state.rho[c_int] * y_i;
                }
            }
            SpeciesBoundaryCondition::Periodic => {}
        }
    };

    if phys_sides[side_index(BoundarySide::XLo)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::XLo)];
        for k in 0..nk {
            for j in 0..nj {
                let c_int = mesh.idx_raw(ng, j + ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(ng - 1 - g, j + ng, k + ng);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::XHi)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::XHi)];
        for k in 0..nk {
            for j in 0..nj {
                let c_int = mesh.idx_raw(ng + ni - 1, j + ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(ng + ni + g, j + ng, k + ng);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::YLo)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::YLo)];
        for k in 0..nk {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, ng - 1 - g, k + ng);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::YHi)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::YHi)];
        for k in 0..nk {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, ng + nj - 1, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, ng + nj + g, k + ng);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::ZLo)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::ZLo)];
        for j in 0..nj {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, j + ng, ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, j + ng, ng - 1 - g);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::ZHi)] {
        let bc = &cfg.boundaries[side_index(BoundarySide::ZHi)];
        for j in 0..nj {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, j + ng, ng + nk - 1);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, j + ng, ng + nk + g);
                    apply_cell(state, por, bc, c_int, c_ghost, g);
                }
            }
        }
    }
}

#[inline]
fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        0.0
    } else {
        2.0 * a * b / (a + b)
    }
}

#[inline]
fn normalize_mass_fractions_in_place(y: &mut [f64]) {
    let mut sum = 0.0;
    for v in y.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
        sum += *v;
    }
    if sum > MASS_FLOOR {
        let inv = 1.0 / sum;
        for v in y.iter_mut() {
            *v *= inv;
        }
    }
}

/// Takes gas out of cell `c` through a side with the fixed fractions `y_bc`, and returns true, if the
/// gas moves faster than diffusion across the half cell can hold them for some species.
///
/// All species move with a common flux `m`, and diffuse with the conductance `g` of each. A species has
/// the fixed fraction at the side while `g >= m`, and that of the cell beyond; both give the same flux
/// at `g = m`, and neither takes out a species that the cell does not have. `m` is the mass flux `m_out`
/// of the gas plus the correction that makes the species fluxes add up to it (without the correction,
/// `m_out` itself). `conductance` times the diffusivity is `g`, `scale` the face area over the volume.
fn fast_outflow(
    rhs: &mut [f64],
    y: &[f64],
    d_eff: &[f64],
    [c, nc]: [usize; 2],
    y_bc: &[f64],
    [m_out, conductance, scale]: [f64; 3],
    correct: bool,
) -> bool {
    let species = || (0..y_bc.len()).map(|s| (conductance * d_eff[s * nc + c], y[s * nc + c], y_bc[s]));
    let flux = |m: f64, (g, y, fixed): (f64, f64, f64)| {
        if g >= m { m * fixed + g * (y - fixed) } else { m * y }
    };
    let total = |m: f64| species().map(|one| flux(m, one)).sum::<f64>();
    // The total grows with `m` and is linear between the conductances.
    let m = if correct {
        let below = species().map(|(g, ..)| g).filter(|&g| total(g) <= m_out);
        let start = below.fold(f64::NEG_INFINITY, f64::max);
        if start == f64::NEG_INFINITY {
            return false;
        }
        let slope: f64 = species().map(|(g, y, fixed)| if g > start { fixed } else { y }).sum();
        let rest = m_out - total(start);
        if rest > 0.0 && slope > 0.0 { start + rest / slope } else { start }
    } else {
        m_out
    };
    if species().all(|(g, ..)| g >= m) {
        return false;
    }
    for (s, one) in species().enumerate() {
        rhs[s * nc + c] -= flux(m, one) * scale;
    }
    true
}

/// Assemble conservative FVM species RHS `∂(ε ρ Y_s)/∂t = -∇·(ρ u_D Y_s - ρ D_eff ∇Y_s) + ω_s`
/// and evaluate `omega_solid` and `q_chem` on all owned cells.
pub fn assemble_porous_species_rhs<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    cfg: &PorousSpeciesConfig,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = cfg.n_species();
    let nc = mesh.n_cells_total();
    assert_eq!(state.n_species, ns, "species count mismatch");
    assert_eq!(state.n_cells, nc, "cell count mismatch");

    let phys_sides = detect_physical_sides(mesh);
    let shared = state.gas.active && state.gas.known;
    let axisymmetric = state.gas.active && state.gas.axisymmetric;

    exchange_species_halos(
        mesh,
        state,
        por,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    fill_physical_boundary_ghosts(mesh, phys_sides, state, por, cfg);

    // Precompute effective porous diffusivity D_eff once when isotropic (no 2-D anisotropic bundle).
    if cfg.closure_bundle.is_none() {
        for c in 0..nc {
            let eps = por.eps[c].clamp(cfg.eps_min, 1.0);
            let t = state.temp[c];
            let p = state.pressure[c];
            for s in 0..ns {
                state.d_eff[s * nc + c] =
                    bosanquet_effective_diffusivity(&cfg.species[s], eps, t, p, cfg.diffusivity);
            }
        }
    }

    state.rhs.fill(0.0);

    // Canonical face sweep along each axis (x=0, y=1, z=2) so interior and MPI-cut faces
    // are evaluated bit-identically from the same (lo, hi) cell pair.
    let dims = [ni, nj, nk];
    let lo_sides = [BoundarySide::XLo, BoundarySide::YLo, BoundarySide::ZLo];
    let hi_sides = [BoundarySide::XHi, BoundarySide::YHi, BoundarySide::ZHi];

    for axis in 0..3 {
        if cfg.closure_bundle.is_some() {
            for c in 0..nc {
                let eps = por.eps[c].clamp(cfg.eps_min, 1.0);
                let t = state.temp[c];
                let p = state.pressure[c];
                let s_v = state.specific_surface_area.get(c).copied().unwrap_or(0.0);
                for s in 0..ns {
                    state.d_eff[s * nc + c] =
                        cfg.effective_diffusivity_axis(s, axis, eps, s_v, t, p);
                }
            }
        }
        let n_ax = dims[axis];
        let n_other1 = dims[(axis + 1) % 3];
        let n_other2 = dims[(axis + 2) % 3];
        let ax1 = (axis + 1) % 3;
        let ax2 = (axis + 2) % 3;
        let phys_lo = phys_sides[side_index(lo_sides[axis])];
        let phys_hi = phys_sides[side_index(hi_sides[axis])];
        let bc_lo = &cfg.boundaries[side_index(lo_sides[axis])];
        let bc_hi = &cfg.boundaries[side_index(hi_sides[axis])];

        for i2 in 0..n_other2 {
            for i1 in 0..n_other1 {
                for ia in 0..=n_ax {
                    let lo_owned = ia > 0;
                    let hi_owned = ia < n_ax;
                    let is_phys_lo = ia == 0
                        && phys_lo
                        && !matches!(bc_lo, SpeciesBoundaryCondition::Periodic);
                    let is_phys_hi = ia == n_ax
                        && phys_hi
                        && !matches!(bc_hi, SpeciesBoundaryCondition::Periodic);

                    let mut raw_lo = [0usize; 3];
                    let mut raw_hi = [0usize; 3];
                    raw_lo[axis] = ng + ia - 1;
                    raw_lo[ax1] = ng + i1;
                    raw_lo[ax2] = ng + i2;
                    raw_hi[axis] = ng + ia;
                    raw_hi[ax1] = ng + i1;
                    raw_hi[ax2] = ng + i2;

                    let c_lo = mesh.idx_raw(raw_lo[0], raw_lo[1], raw_lo[2]);
                    let c_hi = mesh.idx_raw(raw_hi[0], raw_hi[1], raw_hi[2]);

                    let h_ax1 = mesh.spacing(ax1, i1);
                    let h_ax2 = mesh.spacing(ax2, i2);
                    let area = h_ax1 * h_ax2;
                    let inv_v_lo = if lo_owned {
                        1.0 / mesh.cell_volume(c_lo)
                    } else {
                        0.0
                    };
                    let inv_v_hi = if hi_owned {
                        1.0 / mesh.cell_volume(c_hi)
                    } else {
                        0.0
                    };

                    // Radius of the face over that of the cells: the gas solver adds the rest of the radial
                    // advection as a source, but diffusion has none.
                    let (wide_lo, wide_hi) = if axisymmetric && axis == 1 {
                        let radius = |c: usize| mesh.cell_centroid(c)[1];
                        let face = if hi_owned {
                            radius(c_hi) - 0.5 * mesh.spacing(1, ia)
                        } else {
                            radius(c_lo) + 0.5 * mesh.spacing(1, ia - 1)
                        };
                        (face / radius(c_lo), face / radius(c_hi))
                    } else {
                        (1.0, 1.0)
                    };

                    if is_phys_lo {
                        if matches!(bc_lo, SpeciesBoundaryCondition::Impermeable)
                            || state.gas.sealed(por, c_hi)
                            || state.gas.in_body(c_hi)
                        {
                            continue;
                        }
                        let rho_f = state.rho[c_hi];
                        let u_n = state.u_darcy[c_hi][axis];
                        let m_dot = if shared { state.gas.flux[axis][c_lo] } else { rho_f * u_n };
                        let dx_half = 0.5 * mesh.spacing(axis, 0);

                        let mut j_sum = 0.0;
                        match bc_lo {
                            SpeciesBoundaryCondition::Dirichlet(y_bc) => {
                                if fast_outflow(
                                    &mut state.rhs,
                                    &state.y,
                                    &state.d_eff,
                                    [c_hi, nc],
                                    y_bc,
                                    [-m_dot, rho_f / dx_half * wide_hi, area * inv_v_hi],
                                    cfg.diffusive_mass_correction,
                                ) {
                                    continue;
                                }
                                for s in 0..ns {
                                    let d_f = state.d_eff[s * nc + c_hi];
                                    let j_raw =
                                        -rho_f * d_f * (state.y[s * nc + c_hi] - y_bc[s]) / dx_half * wide_hi;
                                    state.j_raw_scratch[s] = j_raw;
                                    j_sum += j_raw;
                                }
                                let j_corr = if cfg.diffusive_mass_correction {
                                    -j_sum
                                } else {
                                    0.0
                                };
                                for s in 0..ns {
                                    let f_s = m_dot * y_bc[s]
                                        + state.j_raw_scratch[s]
                                        + y_bc[s] * j_corr;
                                    state.rhs[s * nc + c_hi] += f_s * area * inv_v_hi;
                                }
                            }
                            SpeciesBoundaryCondition::ZeroGradient => {
                                for s in 0..ns {
                                    let f_s = m_dot * state.y[s * nc + c_hi];
                                    state.rhs[s * nc + c_hi] += f_s * area * inv_v_hi;
                                }
                            }
                            SpeciesBoundaryCondition::Impermeable
                            | SpeciesBoundaryCondition::Periodic => {}
                        }
                        continue;
                    }

                    if is_phys_hi {
                        if matches!(bc_hi, SpeciesBoundaryCondition::Impermeable)
                            || state.gas.sealed(por, c_lo)
                            || state.gas.in_body(c_lo)
                        {
                            continue;
                        }
                        let rho_f = state.rho[c_lo];
                        let u_n = state.u_darcy[c_lo][axis];
                        let m_dot = if shared { state.gas.flux[axis][c_lo] } else { rho_f * u_n };
                        let dx_half = 0.5 * mesh.spacing(axis, n_ax - 1);

                        let mut j_sum = 0.0;
                        match bc_hi {
                            SpeciesBoundaryCondition::Dirichlet(y_bc) => {
                                if fast_outflow(
                                    &mut state.rhs,
                                    &state.y,
                                    &state.d_eff,
                                    [c_lo, nc],
                                    y_bc,
                                    [m_dot, rho_f / dx_half * wide_lo, area * inv_v_lo],
                                    cfg.diffusive_mass_correction,
                                ) {
                                    continue;
                                }
                                for s in 0..ns {
                                    let d_f = state.d_eff[s * nc + c_lo];
                                    let j_raw =
                                        -rho_f * d_f * (y_bc[s] - state.y[s * nc + c_lo]) / dx_half * wide_lo;
                                    state.j_raw_scratch[s] = j_raw;
                                    j_sum += j_raw;
                                }
                                let j_corr = if cfg.diffusive_mass_correction {
                                    -j_sum
                                } else {
                                    0.0
                                };
                                for s in 0..ns {
                                    let f_s = m_dot * y_bc[s]
                                        + state.j_raw_scratch[s]
                                        + y_bc[s] * j_corr;
                                    state.rhs[s * nc + c_lo] -= f_s * area * inv_v_lo;
                                }
                            }
                            SpeciesBoundaryCondition::ZeroGradient => {
                                for s in 0..ns {
                                    let f_s = m_dot * state.y[s * nc + c_lo];
                                    state.rhs[s * nc + c_lo] -= f_s * area * inv_v_lo;
                                }
                            }
                            SpeciesBoundaryCondition::Impermeable
                            | SpeciesBoundaryCondition::Periodic => {}
                        }
                        continue;
                    }

                    // Interior or MPI/periodic halo face between c_lo and c_hi.
                    let x_lo = mesh.cell_centroid(c_lo)[axis];
                    let x_hi = mesh.cell_centroid(c_hi)[axis];
                    let dist = (x_hi - x_lo).abs().max(1e-30);

                    let m_dot = if shared {
                        state.gas.flux[axis][c_lo]
                    } else {
                        0.5 * (state.rho[c_lo] * state.u_darcy[c_lo][axis]
                            + state.rho[c_hi] * state.u_darcy[c_hi][axis])
                    };

                    // The gas solver leaves periodic sides open.
                    let open = shared && m_dot != 0.0;
                    if state.gas.sealed(por, c_lo) != state.gas.sealed(por, c_hi) && !open {
                        continue;
                    }
                    let (body_lo, body_hi) = (state.gas.in_body(c_lo), state.gas.in_body(c_hi));
                    if body_lo || body_hi {
                        // What little gas crosses the wall of a body keeps its composition.
                        if body_lo != body_hi {
                            let c = if body_lo { c_hi } else { c_lo };
                            for s in 0..ns {
                                let flow = m_dot * state.y[s * nc + c] * area;
                                if lo_owned && body_hi {
                                    state.rhs[s * nc + c] -= flow * inv_v_lo;
                                } else if hi_owned && body_lo {
                                    state.rhs[s * nc + c] += flow * inv_v_hi;
                                }
                            }
                        }
                        continue;
                    }

                    // Advective face mass fractions (normalized so Σ Y_face = 1 identically).
                    match cfg.advection {
                        SpeciesAdvectionScheme::Upwind => {
                            for s in 0..ns {
                                state.y_l_scratch[s] = state.y[s * nc + c_lo];
                                state.y_r_scratch[s] = state.y[s * nc + c_hi];
                            }
                        }
                        SpeciesAdvectionScheme::Central => {
                            for s in 0..ns {
                                let y_c = 0.5 * (state.y[s * nc + c_lo] + state.y[s * nc + c_hi]);
                                state.y_l_scratch[s] = y_c;
                                state.y_r_scratch[s] = y_c;
                            }
                        }
                        SpeciesAdvectionScheme::Muscl(limiter) => {
                            let has_lo2 = raw_lo[axis] >= 1;
                            let has_hi2 = raw_hi[axis] + 1 < dims[axis] + 2 * ng;
                            if has_lo2 && has_hi2 {
                                let mut raw_lo2 = raw_lo;
                                raw_lo2[axis] -= 1;
                                let mut raw_hi2 = raw_hi;
                                raw_hi2[axis] += 1;
                                let c_lo2 = mesh.idx_raw(raw_lo2[0], raw_lo2[1], raw_lo2[2]);
                                let c_hi2 = mesh.idx_raw(raw_hi2[0], raw_hi2[1], raw_hi2[2]);

                                for s in 0..ns {
                                    let ym = state.y[s * nc + c_lo2];
                                    let yl = state.y[s * nc + c_lo];
                                    let yr = state.y[s * nc + c_hi];
                                    let yp = state.y[s * nc + c_hi2];

                                    let d_mid = yr - yl;
                                    let d_lo = yl - ym;
                                    let d_hi = yp - yr;

                                    let psi_l = if d_mid.abs() > 1e-30 {
                                        limiter.eval(d_lo / d_mid)
                                    } else {
                                        0.0
                                    };
                                    let psi_r = if d_mid.abs() > 1e-30 {
                                        limiter.eval(d_hi / d_mid)
                                    } else {
                                        0.0
                                    };
                                    state.y_l_scratch[s] = yl + 0.5 * psi_l * d_mid;
                                    state.y_r_scratch[s] = yr - 0.5 * psi_r * d_mid;
                                }
                                normalize_mass_fractions_in_place(&mut state.y_l_scratch);
                                normalize_mass_fractions_in_place(&mut state.y_r_scratch);
                            } else {
                                for s in 0..ns {
                                    state.y_l_scratch[s] = state.y[s * nc + c_lo];
                                    state.y_r_scratch[s] = state.y[s * nc + c_hi];
                                }
                            }
                        }
                    }

                    // Diffusive fluxes with harmonic conductance and optional Hirschfelder-Curtiss correction.
                    let mut j_sum = 0.0;
                    for s in 0..ns {
                        let rd_lo = state.rho[c_lo] * state.d_eff[s * nc + c_lo];
                        let rd_hi = state.rho[c_hi] * state.d_eff[s * nc + c_hi];
                        let rd_f = harmonic_mean(rd_lo, rd_hi);
                        let j_raw =
                            -rd_f * (state.y[s * nc + c_hi] - state.y[s * nc + c_lo]) / dist;
                        state.j_raw_scratch[s] = j_raw;
                        j_sum += j_raw;
                    }
                    let j_corr = if cfg.diffusive_mass_correction {
                        -j_sum
                    } else {
                        0.0
                    };

                    for s in 0..ns {
                        let y_adv = if m_dot >= 0.0 {
                            state.y_l_scratch[s]
                        } else {
                            state.y_r_scratch[s]
                        };
                        let y_mid = 0.5 * (state.y[s * nc + c_lo] + state.y[s * nc + c_hi]);
                        let f_s = |wide: f64| {
                            m_dot * y_adv + state.j_raw_scratch[s] * wide + y_mid * (j_corr * wide)
                        };
                        let (f_lo, f_hi) = (f_s(wide_lo), f_s(wide_hi));
                        if lo_owned {
                            state.rhs[s * nc + c_lo] -= f_lo * area * inv_v_lo;
                        }
                        if hi_owned {
                            state.rhs[s * nc + c_hi] += f_hi * area * inv_v_hi;
                        }
                    }
                }
            }
        }
    }

    // Heterogeneous chemical source evaluation on owned cells with stoichiometry verification.
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                if state.gas.in_body(c) {
                    state.omega_solid[c] = 0.0;
                    state.q_chem[c] = 0.0;
                    continue;
                }
                for s in 0..ns {
                    state.y_l_scratch[s] = state.y[s * nc + c];
                }
                let input = ReactionInput {
                    eps: por.eps[c].clamp(cfg.eps_min, 1.0),
                    phi: por.phi[c].max(0.0),
                    rho: state.rho[c],
                    t_gas: state.temp[c],
                    t_solid: state.temp_solid[c],
                    pressure: state.pressure[c],
                    rho_solid: cfg.rho_solid,
                    specific_surface_area: state
                        .specific_surface_area
                        .get(c)
                        .copied()
                        .unwrap_or(0.0),
                    y_species: &state.y_l_scratch[..ns],
                };
                let rates = cfg.reaction.evaluate(&input, &mut state.omega_scratch[..ns]);
                let abs_scale: f64 = state
                    .omega_scratch
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
                    .max(rates.omega_solid.abs())
                    .max(1.0);
                let resid = stoichiometry_residual(rates.omega_solid, &state.omega_scratch[..ns]);
                assert!(
                    resid <= cfg.stoichiometry_tol * abs_scale,
                    "HeterogeneousReactionLaw stoichiometry violation at cell {c}: |sum(omega_s) - omega_solid| = {resid:.3e} (scale {abs_scale:.3e})"
                );

                state.omega_solid[c] = rates.omega_solid;
                state.q_chem[c] = rates.q_chem;
                for s in 0..ns {
                    state.rhs[s * nc + c] += state.omega_scratch[s];
                    if let (true, Some(rate)) = (state.gas.active, state.gas.radial.get(c)) {
                        state.rhs[s * nc + c] += rate * state.y[s * nc + c];
                    }
                    if state.gas.active {
                        state.rhs[s * nc + c] += state.gas.added.get(s * nc + c).unwrap_or(&0.0);
                    }
                }
            }
        }
    }
}

/// An input of a species timestep limit that can be non-finite.
#[derive(Clone, Copy)]
pub(crate) enum CflQuantity {
    Velocity,
    Diffusivity,
    ReactionRate,
    Porosity,
    SpeciesMass,
    Temperature,
    Pressure,
    TotalRate,
}

impl CflQuantity {
    /// Names in the order of the variants.
    const NAMES: [&'static str; 8] = [
        "velocity",
        "diffusivity",
        "reaction rate",
        "porosity",
        "species mass",
        "temperature",
        "pressure",
        "total rate",
    ];
}

/// Owned cell and quantity of the first non-finite input of a rank.
pub(crate) type CflFault = Option<([usize; 3], CflQuantity)>;

/// Lowest rank with a fault and that rank's cell and value, on every rank. Collective.
fn first_fault(
    fault: Option<([usize; 3], usize)>,
    comm: &dyn soil_core::CommBackend,
) -> Option<(i32, [usize; 3], usize)> {
    let rank = f64::from(comm.rank());
    let owner = comm.all_reduce_min_f64(if fault.is_some() { rank } else { f64::INFINITY });
    if owner.is_infinite() {
        return None;
    }
    let (cell, value) = fault.filter(|_| rank == owner).unwrap_or_default();
    let share = |value: usize| comm.all_reduce_sum_f64(value as f64) as usize;
    Some((owner as i32, cell.map(share), share(value)))
}

/// Panics on every rank if any rank has a fault.
pub(crate) fn check_species_cfl(fault: CflFault, comm: Option<&dyn soil_core::CommBackend>) {
    let serial = soil_core::SingleProcessComm::new();
    let fault = fault.map(|(cell, quantity)| (cell, quantity as usize));
    if let Some((rank, cell, quantity)) = first_fault(fault, comm.unwrap_or(&serial)) {
        let name = CflQuantity::NAMES[quantity];
        panic!("non-finite {name} in species CFL on rank {rank}, cell {cell:?}");
    }
}

/// Records a fault as the first unusable state of a run that records them; true if this run does.
fn record_species_fault<M: StructuredMesh>(
    fault: CflFault,
    mesh: &M,
    cfd: Option<&CfdState>,
    comm: Option<&dyn soil_core::CommBackend>,
    solver: &mut SolverState,
) -> bool {
    let (step, time) = (solver.step, solver.time);
    let OnUnusableState::Record(first) = &mut solver.on_unusable else {
        return false;
    };
    if first.is_some() {
        return true;
    }
    let serial = soil_core::SingleProcessComm::new();
    let comm = comm.unwrap_or(&serial);
    let shared = first_fault(fault.map(|(cell, quantity)| (cell, quantity as usize)), comm);
    if let Some((rank, cell, quantity)) = shared {
        let mine = fault.zip(cfd).map(|(([i, j, k], _), cfd)| {
            let ng = mesh.n_ghost();
            let c = mesh.idx_raw(i + ng, j + ng, k + ng);
            (mesh.cell_centroid(c), cfd.u[c])
        });
        *first = Some(UnusableState { step, time, cell: mine });
        if comm.rank() == 0 {
            eprintln!(
                "unusable species state at step {step}, t = {time:e}: non-finite {} on rank {rank}, \
                 cell {cell:?}; this run counts as diverged",
                CflQuantity::NAMES[quantity]
            );
        }
    }
    true
}

/// Compute global explicit stability time step `dt` \[s\] for porous species ADR transport.
///
/// # Panics
/// On every rank of `comm`, if an owned cell of any rank has a non-finite input or rate.
pub fn species_cfl_dt<M: StructuredMesh>(
    mesh: &M,
    state: &PorousSpeciesState,
    por: &PorosityField,
    cfg: &PorousSpeciesConfig,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    #[cfg(not(feature = "mpi-routing"))]
    let comm = None;
    let (lambda_max, fault) = scan_species_cfl(mesh, state, por, cfg);
    check_species_cfl(fault, comm);
    species_time_step(lambda_max, cfg.cfl, comm)
}

/// [`species_cfl_dt`] of a run: a fault is recorded if the run records them.
fn species_run_dt<M: StructuredMesh>(
    mesh: &M,
    reg: &FieldRegistry,
    state: &PorousSpeciesState,
    por: &PorosityField,
    cfg: &PorousSpeciesConfig,
    comm: Option<&dyn soil_core::CommBackend>,
    solver: Option<&mut SolverState>,
) -> f64 {
    let (lambda_max, fault) = scan_species_cfl(mesh, state, por, cfg);
    let recorded = solver.is_some_and(|solver| {
        record_species_fault(fault, mesh, reg.get::<CfdState>().as_deref(), comm, solver)
    });
    if !recorded {
        check_species_cfl(fault, comm);
    }
    species_time_step(lambda_max, cfg.cfl, comm)
}

/// Time step of the largest rate over all ranks of `comm`.
fn species_time_step(
    lambda_max: f64,
    cfl: f64,
    comm: Option<&dyn soil_core::CommBackend>,
) -> f64 {
    let dt = if lambda_max > 0.0 {
        cfl / lambda_max
    } else {
        f64::INFINITY
    };
    comm.map_or(dt, |comm| comm.all_reduce_min_f64(dt))
}

/// Largest rate over the owned cells, and the first non-finite input.
fn scan_species_cfl<M: StructuredMesh>(
    mesh: &M,
    state: &PorousSpeciesState,
    por: &PorosityField,
    cfg: &PorousSpeciesConfig,
) -> (f64, CflFault) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = cfg.n_species();
    let nc = state.n_cells;
    let mut fault = None;
    let mut lambda_max = 0.0f64;
    let mut y_buf = vec![0.0; ns];
    let mut omega_buf = vec![0.0; ns];

    for k in 0..nk {
        let dz = mesh.spacing(2, k);
        for j in 0..nj {
            let dy = mesh.spacing(1, j);
            for i in 0..ni {
                let dx = mesh.spacing(0, i);
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let u = state.u_darcy[c];
                if por.eps[c] <= EPS_FLOOR && state.rho[c] <= RHO_FLOOR && u == [0.0; 3] {
                    continue;
                }
                let eps = por.eps[c].clamp(cfg.eps_min, 1.0);
                let mut check = |finite: bool, quantity| {
                    if !finite {
                        fault.get_or_insert(([i, j, k], quantity));
                    }
                };
                // Floors and maxima below hide a non-finite input.
                check(u.iter().all(|v| v.is_finite()), CflQuantity::Velocity);
                check(por.eps[c].is_finite() && por.phi[c].is_finite(), CflQuantity::Porosity);
                check(
                    (0..ns).all(|s| state.rho_eps_y[s * nc + c].is_finite()),
                    CflQuantity::SpeciesMass,
                );
                check(
                    state.temp[c].is_finite() && state.temp_solid[c].is_finite(),
                    CflQuantity::Temperature,
                );
                check(state.pressure[c].is_finite(), CflQuantity::Pressure);
                let mut d_max = [0.0f64; 3];
                let s_v = state
                    .specific_surface_area
                    .get(c)
                    .copied()
                    .unwrap_or(0.0);
                for s in 0..ns {
                    y_buf[s] = state.y[s * nc + c];
                    for (axis, d_ax) in d_max.iter_mut().enumerate() {
                        let d = cfg.effective_diffusivity_axis(
                            s,
                            axis,
                            eps,
                            s_v,
                            state.temp[c],
                            state.pressure[c],
                        );
                        check(d.is_finite(), CflQuantity::Diffusivity);
                        *d_ax = d_ax.max(d);
                    }
                }
                let lam_adv = (u[0].abs() / dx + u[1].abs() / dy + u[2].abs() / dz) / eps;
                let lam_diff = 2.0
                    * (d_max[0] / (dx * dx) + d_max[1] / (dy * dy) + d_max[2] / (dz * dz))
                    / eps;

                let input = ReactionInput {
                    eps,
                    phi: por.phi[c].max(0.0),
                    rho: state.rho[c],
                    t_gas: state.temp[c],
                    t_solid: state.temp_solid[c],
                    pressure: state.pressure[c],
                    rho_solid: cfg.rho_solid,
                    specific_surface_area: state
                        .specific_surface_area
                        .get(c)
                        .copied()
                        .unwrap_or(0.0),
                    y_species: &y_buf,
                };
                let rates = cfg.reaction.evaluate(&input, &mut omega_buf);
                check(rates.omega_solid.is_finite(), CflQuantity::ReactionRate);
                let mut lam_rxn = 0.0f64;
                for (s, &w) in omega_buf.iter().enumerate() {
                    check(w.is_finite(), CflQuantity::ReactionRate);
                    if w < 0.0 {
                        let c_s = state.rho_eps_y[s * nc + c];
                        if c_s > MASS_FLOOR {
                            lam_rxn = lam_rxn.max(-w / c_s);
                        }
                    }
                }
                if cfg.update_solid_fraction && rates.omega_solid > 0.0 && por.phi[c] > 1e-12 {
                    lam_rxn = lam_rxn.max(rates.omega_solid / (cfg.rho_solid * por.phi[c]));
                }

                let lam = lam_adv + lam_diff + lam_rxn;
                check(lam.is_finite(), CflQuantity::TotalRate);
                lambda_max = lambda_max.max(lam);
            }
        }
    }

    (lambda_max, fault)
}

/// Apply one forward-Euler stage update to conserved species densities and solid fraction `φ`.
fn apply_owned_update<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    cfg: &PorousSpeciesConfig,
    dt: f64,
    weights: [f64; 3],
    update_rho_from_conserved: bool,
) {
    let [alpha_u0, alpha_u, alpha_dt] = weights;
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = state.n_species;
    let nc = state.n_cells;
    let inv_rho_s = 1.0 / cfg.rho_solid;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let mut sum_c = 0.0;
                for s in 0..ns {
                    let idx = s * nc + c;
                    let c_new = (alpha_u0 * state.u0[idx]
                        + alpha_u * state.rho_eps_y[idx]
                        + alpha_dt * dt * state.rhs[idx])
                        .max(0.0);
                    state.rho_eps_y[idx] = c_new;
                    sum_c += c_new;
                }
                if cfg.update_solid_fraction {
                    let phi_new = (alpha_u0 * state.phi0[c]
                        + alpha_u * por.phi[c]
                        - alpha_dt * dt * state.omega_solid[c] * inv_rho_s)
                        .clamp(0.0, 1.0 - cfg.eps_min);
                    por.phi[c] = phi_new;
                    por.eps[c] = (1.0 - phi_new).clamp(cfg.eps_min, 1.0);
                    por.solid_vol[c] = phi_new * mesh.cell_volume(c);
                }
                if sum_c > MASS_FLOOR {
                    let inv_sum = 1.0 / sum_c;
                    for s in 0..ns {
                        state.y[s * nc + c] = state.rho_eps_y[s * nc + c] * inv_sum;
                    }
                    if update_rho_from_conserved {
                        state.rho[c] = (sum_c / por.eps[c].max(cfg.eps_min)).max(RHO_FLOOR);
                    }
                }
            }
        }
    }
}

/// Advance species and solid fraction by one Forward-Euler step of size `dt` \[s\].
pub fn step_porous_species_euler<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    cfg: &PorousSpeciesConfig,
    dt: f64,
    update_rho_from_conserved: bool,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    assemble_porous_species_rhs(
        mesh,
        state,
        por,
        cfg,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    apply_owned_update(
        mesh,
        state,
        por,
        cfg,
        dt,
        [0.0, 1.0, 1.0],
        update_rho_from_conserved,
    );
}

/// Advance species and solid fraction by one 3-stage SSP-RK3 step of size `dt` \[s\].
pub fn step_porous_species_rk3<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    cfg: &PorousSpeciesConfig,
    dt: f64,
    update_rho_from_conserved: bool,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    state.u0.copy_from_slice(&state.rho_eps_y);
    state.phi0.copy_from_slice(&por.phi);

    // Stage 1: u1 = u0 + dt * L(u0)
    assemble_porous_species_rhs(
        mesh,
        state,
        por,
        cfg,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    apply_owned_update(
        mesh,
        state,
        por,
        cfg,
        dt,
        [1.0, 0.0, 1.0],
        update_rho_from_conserved,
    );

    // Stage 2: u2 = 3/4 u0 + 1/4 u1 + 1/4 dt * L(u1)
    assemble_porous_species_rhs(
        mesh,
        state,
        por,
        cfg,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    apply_owned_update(
        mesh,
        state,
        por,
        cfg,
        dt,
        [0.75, 0.25, 0.25],
        update_rho_from_conserved,
    );

    // Stage 3: u^{n+1} = 1/3 u0 + 2/3 u2 + 2/3 dt * L(u2)
    assemble_porous_species_rhs(
        mesh,
        state,
        por,
        cfg,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    apply_owned_update(
        mesh,
        state,
        por,
        cfg,
        dt,
        [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0],
        update_rho_from_conserved,
    );
}

/// Exact Darcy–Forchheimer superficial velocity `u_D` [m/s] for a local pressure gradient `grad_p` [Pa/m].
///
/// Solves `-grad_p = (mu / K(eps)) u_D + rho * beta_F(eps) * |u_D| u_D` in closed form.
#[inline]
pub fn darcy_forchheimer_superficial_velocity(
    grad_p: [f64; 3],
    eps: f64,
    rho: f64,
    viscosity: f64,
    perm_law: &PermeabilityLaw,
) -> [f64; 3] {
    let g = [-grad_p[0], -grad_p[1], -grad_p[2]];
    let g_mag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    if g_mag <= 1e-30 {
        return [0.0; 3];
    }
    let (inv_k, beta_f) = perm_law.inv_k_and_beta_f(eps);
    let a = viscosity * inv_k;
    let b = rho * beta_f;
    if a <= 0.0 && b <= 0.0 {
        return [0.0; 3];
    }
    let u_mag = if b <= 0.0 {
        g_mag / a
    } else {
        (2.0 * g_mag) / (a + (a * a + 4.0 * b * g_mag).sqrt())
    };
    let scale = u_mag / g_mag;
    [g[0] * scale, g[1] * scale, g[2] * scale]
}

/// Update 1-D x-axis Darcy–Forchheimer superficial velocity `u_D,x` from an imposed pressure drop
/// `delta_p = p_inlet - p_outlet` \[Pa\] across the current `PorosityField` profile.
///
/// Integrates `∫ (mu / K(ε(x))) dx` and `∫ (ρ β_F(ε(x))) dx` across all owned x-cells (with MPI
/// sum reduction when `comm` is provided) and solves the exact quadratic Darcy–Forchheimer balance.
pub fn update_1d_darcy_forchheimer_velocity<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &PorosityField,
    delta_p: f64,
    viscosity: f64,
    perm_law: &PermeabilityLaw,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut r_darcy = 0.0;
    let mut r_forch = 0.0;
    let n_yz = (nj * nk).max(1) as f64;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let dx = mesh.spacing(0, i);
                let (inv_k, beta_f) = perm_law.inv_k_and_beta_f(por.eps[c]);
                r_darcy += viscosity * inv_k * dx / n_yz;
                r_forch += state.rho[c] * beta_f * dx / n_yz;
            }
        }
    }

    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm {
        if comm.size() > 1 {
            // Note: valid for 1-D X decompositions where each rank owns a disjoint X-slab.
            r_darcy = comm.all_reduce_sum_f64(r_darcy);
            r_forch = comm.all_reduce_sum_f64(r_forch);
        }
    }

    let dp_abs = delta_p.abs();
    let u_mag = if dp_abs <= 1e-30 || (r_darcy <= 0.0 && r_forch <= 0.0) {
        0.0
    } else if r_forch <= 0.0 {
        dp_abs / r_darcy
    } else {
        (2.0 * dp_abs) / (r_darcy + (r_darcy * r_darcy + 4.0 * r_forch * dp_abs).sqrt())
    };
    let u_x = u_mag.copysign(delta_p);

    state.u_darcy.fill([u_x, 0.0, 0.0]);
    u_x
}

/// Exact analytical steady 1-D Thiele pure-diffusion profile (`Pe = 0`):
/// `Y(x) = Y_0 * cosh(Phi * (1 - x/L)) / cosh(Phi)`.
#[inline]
pub fn analytical_thiele_profile(x: f64, length: f64, phi_thiele: f64, y0: f64) -> f64 {
    let xi = (x / length).clamp(0.0, 1.0);
    if phi_thiele <= 0.0 {
        return y0;
    }
    // Overflow-safe form: cosh(a)/cosh(b) = (e^{a-b} + e^{-a-b}) / (1 + e^{-2b}).
    let a = phi_thiele * (1.0 - xi);
    let b = phi_thiele;
    y0 * ((a - b).exp() + (-a - b).exp()) / (1.0 + (-2.0 * b).exp())
}

/// Exact analytical dimensionless inverse penetration depth `L / l_ox = sqrt((Pe/2)^2 + Phi^2) - Pe/2`.
#[inline]
pub fn analytical_adr_inverse_penetration_depth(peclet: f64, phi_thiele: f64) -> f64 {
    let half_pe = 0.5 * peclet;
    (half_pe * half_pe + phi_thiele * phi_thiele).sqrt() - half_pe
}

/// Exact analytical steady 1-D advection–diffusion–reaction profile on `[0, L]` with
/// `Y(0) = Y_0` and `Y'(L) = 0`, where `Pe = u_D L / D_eff` and `Phi = L sqrt(k / D_eff)`.
#[inline]
pub fn analytical_adr_profile(x: f64, length: f64, peclet: f64, phi_thiele: f64, y0: f64) -> f64 {
    let xi = (x / length).clamp(0.0, 1.0);
    if phi_thiele <= 0.0 {
        return y0;
    }
    let half_pe = 0.5 * peclet;
    let disc = (half_pe * half_pe + phi_thiele * phi_thiele).sqrt();
    let lam_p = half_pe + disc;
    let lam_m = half_pe - disc;
    let d_lam = lam_m - lam_p; // strictly negative
    let num = lam_p * (lam_m * xi).exp() - lam_m * (d_lam + lam_p * xi).exp();
    let den = lam_p - lam_m * d_lam.exp();
    y0 * (num / den)
}

/// Panics on every rank if an owned cell with pore space has no gas.
pub(crate) fn check_gas_at_start<M: StructuredMesh>(
    plugin: &str,
    mesh: &M,
    cfd: &CfdState,
    por: &PorosityField,
    comm: Option<&dyn soil_core::CommBackend>,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut cells = (0..nk).flat_map(|k| (0..nj).flat_map(move |j| (0..ni).map(move |i| [i, j, k])));
    let empty = cells.find(|&[i, j, k]| {
        let c = mesh.idx_raw(i + ng, j + ng, k + ng);
        // `max` makes a NaN density count as empty.
        por.eps[c] > EPS_FLOOR && (cfd.u[c].rho / por.eps[c]).max(RHO_FLOOR) <= RHO_FLOOR
    });
    let serial = soil_core::SingleProcessComm::new();
    let empty = first_fault(empty.map(|cell| (cell, 0)), comm.unwrap_or(&serial));
    if let Some((rank, cell, _)) = empty {
        panic!(
            "{plugin} found no gas at the start: the density is zero on rank {rank}, cell {cell:?}. \
             Add CfdStatePlugin before {plugin}, and start every cell with pore space with gas, also \
             the cells inside immersed bodies"
        );
    }
}

/// Setup system initializing [`PorousSpeciesState`] from [`PorousSpeciesConfig`] and [`PorosityField`].
///
/// # Panics
/// On every rank, if an owned cell with pore space has no gas, also inside an immersed body.
#[allow(clippy::too_many_arguments)]
pub fn init_porous_species_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    cfg: Res<PorousSpeciesConfig>,
    mut state: ResMut<PorousSpeciesState>,
    eos: Option<Res<EosResource>>,
    mut buffers: Option<ResMut<PorousEulerSoaBuffers>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if let Some(buffers) = buffers.as_deref_mut() {
        buffers.keep_mass_flux();
    }
    #[cfg(feature = "mpi-routing")]
    let comm = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm: Option<&dyn soil_core::CommBackend> = None;
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let nc = mesh.n_cells_total();
    state.resize(cfg.n_species(), nc);
    if let (Some(cfd), Some(eos_res)) = (reg.get::<CfdState>(), eos.as_deref()) {
        state.sync_flow_from_cfd(&cfd, &por, eos_res.0.as_ref());
        check_gas_at_start("PorousSpeciesPlugin", &*mesh, &cfd, &por, comm);
        let sum_y: f64 = cfg.initial_y.iter().copied().sum();
        for c in 0..nc {
            for (s, &ys) in cfg.initial_y.iter().enumerate() {
                let yn = ys / sum_y;
                state.y[s * nc + c] = yn;
                state.rho_eps_y[s * nc + c] = cfd.u[c].rho * yn;
            }
        }
    } else {
        state.init_uniform(&por, 1.0, [0.0; 3], 300.0, 101_325.0, &cfg.initial_y);
    }
}

/// `MeshScheduleSet::Setup` system tightening `SolverState::dt` by the species ADR CFL bound.
///
/// Like the gas solver's limit it acts only at the first Runge–Kutta stage of a time step.
/// [`PorousSpeciesPlugin`] holds the limit against systems that set a new time step later.
///
/// # Panics
/// On every rank, if an owned cell of any rank has a non-finite input or rate, unless
/// `cfd_solver::record_unusable_states` was called.
pub fn porous_species_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    cfg: Res<PorousSpeciesConfig>,
    mut state: ResMut<PorousSpeciesState>,
    solver_cfg: Option<Res<SolverConfig>>,
    mut sstate: Option<ResMut<SolverState>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let Some(sstate) = sstate.as_deref_mut() else {
        return;
    };
    if sstate.rk_stage != RkStage::First {
        return;
    }
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut cfg_eff = cfg.clone();
    if let Some(sc) = solver_cfg.as_deref() {
        cfg_eff.cfl = cfg.cfl.min(sc.cfl);
    }
    #[cfg(feature = "mpi-routing")]
    let comm = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm = None;
    let dt_sp = species_run_dt(&*mesh, &reg, &state, &por, &cfg_eff, comm, Some(&mut *sstate));
    state.gas.largest_dt = 0.0;
    if dt_sp.is_finite() && dt_sp > 0.0 {
        state.gas.largest_dt = dt_sp;
        if sstate.dt <= 0.0 || dt_sp < sstate.dt {
            sstate.dt = dt_sp;
        }
    }
}

/// `MeshScheduleSet::PreFlux` system that applies the limit of [`porous_species_cfl_system`] again.
///
/// Preconditioning, local time steps and the viscous limit at interfaces set a new time step after it.
fn hold_species_limit_system(state: Res<PorousSpeciesState>, solver: Option<ResMut<SolverState>>) {
    let limit = state.gas.largest_dt;
    if let Some(mut solver) = solver {
        if solver.rk_stage == RkStage::First && limit > 0.0 && solver.dt > limit {
            solver.dt = limit;
        }
    }
}

/// Rates of the species that `sources` add, at `s * n_cells + c`; empty if no rank says anything about
/// them. Panics on every rank, and names the cell, if they do not add up to the gas. Collective.
fn named_gas<M: StructuredMesh>(
    mesh: &M,
    sources: &PointMassEnergySourceField,
    ns: usize,
    comm: &dyn soil_core::CommBackend,
) -> Vec<f64> {
    if comm.all_reduce_sum_f64(f64::from(u8::from(sources.has_species()))) == 0.0 {
        return Vec::new();
    }
    let rates = sources.species_rates(ns, mesh.n_cells_total(), |c| mesh.is_local_cell(c));
    let fault = rates.as_ref().err().map(|&(c, fault)| {
        let size = mesh.dims().map(|n| n + 2 * mesh.n_ghost());
        let cells = (0..size[0] * size[1] * size[2])
            .map(|n| [n % size[0], n / size[0] % size[1], n / size[0] / size[1]]);
        let raw = cells.into_iter().find(|at| mesh.idx_raw(at[0], at[1], at[2]) == c);
        (raw.unwrap_or_default(), fault as usize)
    });
    if let Some((rank, raw, fault)) = first_fault(fault, comm) {
        let cell = raw.map(|i| i as i64 - mesh.n_ghost() as i64);
        let message = SourceFault::MESSAGES[fault];
        panic!("gas source of PointMassEnergySourceField on rank {rank}, cell {cell:?}: {message}");
    }
    rates.unwrap_or_default()
}

/// `MeshScheduleSet::PostFlux` system averaging the mass flux of the gas over the stages of a time step
/// and taking the species that sources add in it.
///
/// The weights are those of the Shu–Osher TVD-RK3, and one for the single stage of forward Euler.
fn follow_gas_stages<M: StructuredMesh>(
    mesh: Res<M>,
    mut state: ResMut<PorousSpeciesState>,
    mut buffers: Option<ResMut<PorousEulerSoaBuffers>>,
    solver: Option<Res<SolverState>>,
    sources: Option<Res<PointMassEnergySourceField>>,
    axisym: Option<Res<AxisymPorousSoaBuffers>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let stage = solver.map_or(RkStage::First, |solver| solver.rk_stage);
    if stage == RkStage::First {
        state.gas.added.clear();
        if let Some(sources) = sources {
            let serial = soil_core::SingleProcessComm::new();
            #[cfg(feature = "mpi-routing")]
            let comm = comm.as_deref().map_or(&serial as _, |comm| comm.0.as_ref());
            #[cfg(not(feature = "mpi-routing"))]
            let comm: &dyn soil_core::CommBackend = &serial;
            state.gas.added = named_gas(&*mesh, &sources, state.n_species, comm);
        }
    }
    let gas = &mut state.gas;
    let weight = match stage {
        RkStage::First => 1.0,
        RkStage::Second => 0.25,
        RkStage::Third => 2.0 / 3.0,
    };
    gas.axisymmetric = axisym.is_some();
    if stage == RkStage::First {
        gas.radial.clear();
    }
    if let Some(axisym) = axisym {
        gas.radial.resize(axisym.mass_source.len(), 0.0);
        for (mean, rate) in gas.radial.iter_mut().zip(&axisym.mass_source) {
            *mean = weight * (*mean + rate);
        }
    }
    let Some(flux) = buffers.as_deref_mut().and_then(PorousEulerSoaBuffers::mass_flux_mut) else {
        gas.known = false;
        return;
    };
    if stage == RkStage::First {
        // The flux systems write every face again, so the old values can go.
        std::mem::swap(&mut gas.flux, flux);
        gas.known = true;
        for (old, new) in flux.iter_mut().zip(&gas.flux) {
            old.resize(new.len(), 0.0);
        }
        return;
    }
    for (mean, flux) in gas.flux.iter_mut().zip(flux) {
        for (mean, flux) in mean.iter_mut().zip(flux) {
            *mean = weight * (*mean + *flux);
        }
    }
}

/// Gives the cells that a body has left since `before` the mean mass fractions of their open face
/// neighbours, as the gas solver does with the gas. Cells without any follow from those already done.
fn refill_uncovered_cells<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    cfg: &PorousSpeciesConfig,
    before: &[bool],
    comm: &dyn soil_core::CommBackend,
    mut exchange: impl FnMut(&mut PorousSpeciesState),
) {
    let (dims, ng, ns, nc) = (mesh.dims(), mesh.n_ghost(), state.n_species, state.n_cells);
    let raw = |at: [usize; 3]| mesh.idx_raw(at[0] + ng, at[1] + ng, at[2] + ng);
    let physical = detect_physical_sides(mesh);
    let periodic = |side: usize| matches!(cfg.boundaries[side], SpeciesBoundaryCondition::Periodic);
    let mut left: Vec<[usize; 3]> = (0..dims[0] * dims[1] * dims[2])
        .map(|n| [n % dims[0], n / dims[0] % dims[1], n / dims[0] / dims[1]])
        .filter(|&at| before.get(raw(at)) == Some(&true) && !state.gas.body[raw(at)])
        .collect();
    // NaN marks a cell that is open but not filled yet, also to the other ranks.
    left.iter().for_each(|&at| state.y[raw(at)] = f64::NAN);
    while comm.all_reduce_sum_f64(left.len() as f64) > 0.0 {
        exchange(state);
        let mean = |at: [usize; 3]| {
            let neighbours = (0..6).filter_map(|side| {
                let (axis, up) = (side / 2, side % 2 == 1);
                let last = if up { dims[axis] - 1 } else { 0 };
                let mut next = at.map(|i| i + ng);
                next[axis] = if up { next[axis] + 1 } else { next[axis] - 1 };
                let n = mesh.idx_raw(next[0], next[1], next[2]);
                let inside = at[axis] != last || !physical[side] || periodic(side);
                (inside && !state.gas.body[n] && !state.y[n].is_nan()).then_some(n)
            });
            let open: Vec<usize> = neighbours.collect();
            let mean = |s| open.iter().map(|n| state.y[s * nc + n]).sum::<f64>() / open.len() as f64;
            (!open.is_empty()).then(|| (0..ns).map(mean).collect::<Vec<f64>>())
        };
        let means: Vec<_> = left.iter().map(|&at| (raw(at), mean(at))).collect();
        // A pocket without any open neighbour starts anew, as its gas does.
        let done = means.iter().filter(|(_, mean)| mean.is_some()).count();
        let pocket = comm.all_reduce_sum_f64(done as f64) == 0.0;
        for (c, mean) in &means {
            if let Some(y) = mean.as_ref().or(pocket.then_some(&cfg.initial_y)) {
                let mass: f64 = (0..ns).map(|s| state.rho_eps_y[s * nc + c]).sum();
                for s in 0..ns {
                    state.y[s * nc + c] = y[s];
                    state.rho_eps_y[s * nc + c] = mass * y[s];
                }
            }
        }
        left.retain(|&at| state.y[raw(at)].is_nan());
    }
}

/// Distance of the species mass from the gas mass on one rank.
#[derive(Default)]
struct MassGap {
    /// Largest relative gap of a cell.
    gap: f64,
    /// Largest drift of a cell, and that cell.
    drift: f64,
    cell: [usize; 3],
    /// Gas mass without species, whole gas mass, and gas mass that left through the sides.
    unmatched: f64,
    gas: f64,
    outflow: f64,
}

/// Sets the species masses of the owned cells to the gas mass times their mass fractions.
///
/// Returns how far apart the two masses were.
fn follow_gas_mass<M: StructuredMesh>(
    mesh: &M,
    state: &mut PorousSpeciesState,
    por: &PorosityField,
    cfd: &CfdState,
    cfg: &PorousSpeciesConfig,
    dt: f64,
) -> MassGap {
    let ([ni, nj, nk], ng) = (mesh.dims(), mesh.n_ghost());
    let (ns, nc) = (state.n_species, state.n_cells);
    let dims = [ni, nj, nk];
    let physical = detect_physical_sides(mesh);
    let open = |side: usize| {
        physical[side] && !matches!(cfg.boundaries[side], SpeciesBoundaryCondition::Periodic)
    };
    let mut found = MassGap::default();
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                // The porosity can be newer than this mass, so the mass is not computed from it.
                let gas = cfd.u[c].rho;
                // A recording run carries on with unusable gas.
                if !(0.0..f64::INFINITY).contains(&gas) {
                    continue;
                }
                let mut sum = 0.0;
                for s in 0..ns {
                    let idx = s * nc + c;
                    sum += state.rho_eps_y[idx];
                    state.rho_eps_y[idx] = gas * state.y[idx];
                }
                // The solid evolution lifts cells without pores to the porosity floor. The gas in a body
                // only mirrors the gas around it.
                if gas == 0.0 || por.eps[c] < 2.0 * cfg.eps_min || state.gas.in_body(c) {
                    continue;
                }
                let u = state.u_darcy[c];
                let h = [mesh.spacing(0, i), mesh.spacing(1, j), mesh.spacing(2, k)];
                let rate = (0..3).map(|a| u[a].abs() / h[a]).sum::<f64>() / por.eps[c];
                let here = sum / gas - 1.0;
                state.mass_drift[c] = state.mass_drift[c] * (1.0 - (dt * rate).min(1.0)) + here;
                found.gap = found.gap.max(here.abs());
                if state.mass_drift[c].abs() > found.drift {
                    found.drift = state.mass_drift[c].abs();
                    found.cell = [i, j, k];
                }
                let volume = mesh.cell_volume(c);
                found.unmatched += volume * (gas - sum);
                found.gas += volume * gas;
                for (axis, at) in [i, j, k].into_iter().enumerate() {
                    let flow = dt * volume / h[axis] * state.rho[c] * u[axis];
                    if at == 0 && open(2 * axis) {
                        found.outflow += (-flow).max(0.0);
                    }
                    if at + 1 == dims[axis] && open(2 * axis + 1) {
                        found.outflow += flow.max(0.0);
                    }
                }
            }
        }
    }
    found
}

/// Says that the species do not follow the gas mass by themselves. Collective.
fn warn_mass_drift(
    drift: f64,
    step: u64,
    cell: Option<[usize; 3]>,
    [dt, stable_dt]: [f64; 2],
    comm: &dyn soil_core::CommBackend,
) {
    let place = first_fault(cell.map(|cell| (cell, 0)), comm);
    if let (Some((rank, cell, _)), 0) = (place, comm.rank()) {
        let unstable = if dt > stable_dt {
            format!(
                "The time step of {dt:.1e} s is too long for the species, they are stable up to \
                 {stable_dt:.1e} s: PorousSpeciesPlugin::with_cfl(false) switched their limit off, or the \
                 app sets the time step itself. "
            )
        } else {
            String::new()
        };
        eprintln!(
            "warning: until step {step} species mass and gas mass drifted {:.1} % apart on rank {rank}, \
             cell {cell:?}. {unstable}The species are set to the gas mass, so the budget of each species is not \
             conserved. Usual causes: gas added to a few cells without its species, a moving body, an \
             axisymmetric gas whose radial source the app adds itself, or a gas flux that the species do \
             not share. This is printed once per run; see \
             PorousSpeciesState::mass_gap",
            100.0 * drift
        );
    }
}

/// `MeshScheduleSet::PostUpdate` system advancing multi-species porous ADR transport by `SolverState::dt`.
///
/// It acts once per time step, after the last Runge–Kutta stage of the gas, and then sets the species
/// masses to the gas mass. [`PorousSpeciesPlugin`] says what that means for species budgets.
///
/// Without a usable `SolverState::dt` it computes the limit of [`porous_species_cfl_system`] itself.
#[allow(clippy::too_many_arguments)]
pub fn porous_species_step_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    cfg: Res<PorousSpeciesConfig>,
    mut state: ResMut<PorousSpeciesState>,
    mut sstate: Option<ResMut<SolverState>>,
    eos: Option<Res<EosResource>>,
    volume_averaged: Option<Res<VolumeAveragedConfig>>,
    positivity: Option<Res<PorousPositivityStats>>,
    mut warned: Local<[bool; 3]>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if sstate.as_deref().is_some_and(|s| s.rk_stage != RkStage::First) {
        return;
    }
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let coupled_cfd = if let (Some(cfd), Some(eos_res)) = (reg.get::<CfdState>(), eos.as_deref()) {
        state.sync_flow_from_cfd(&cfd, &por, eos_res.0.as_ref());
        true
    } else {
        false
    };
    #[cfg(feature = "mpi-routing")]
    let comm_ref = comm.as_deref().map(|c| c.0.as_ref());
    let serial = soil_core::SingleProcessComm::new();
    #[cfg(feature = "mpi-routing")]
    let comm_all = comm_ref.unwrap_or(&serial);
    #[cfg(not(feature = "mpi-routing"))]
    let comm_all: &dyn soil_core::CommBackend = &serial;

    let dt = sstate
        .as_deref()
        .map(|s| s.dt)
        .filter(|&d| d.is_finite() && d > 0.0)
        .unwrap_or_else(|| {
            #[cfg(feature = "mpi-routing")]
            let comm = comm_ref;
            #[cfg(not(feature = "mpi-routing"))]
            let comm = None;
            species_run_dt(&*mesh, &reg, &state, &por, &cfg, comm, sstate.as_deref_mut())
        });

    if dt.is_finite() && dt > 0.0 {
        state.gas.active = coupled_cfd;
        state.gas.sealed_from = volume_averaged.and_then(|config| config.impermeable_phi_threshold);
        if let Some(mask) = reg.get::<SolidMask>() {
            let before = std::mem::replace(&mut state.gas.body, mask.solid.clone());
            refill_uncovered_cells(&*mesh, &mut state, &cfg, &before, comm_all, |state| {
                exchange_species_halos(
                    &*mesh,
                    state,
                    &mut por,
                    #[cfg(feature = "mpi-routing")]
                    comm_ref,
                )
            });
        }
        step_porous_species_rk3(
            &*mesh,
            &mut state,
            &mut por,
            &cfg,
            dt,
            !coupled_cfd,
            #[cfg(feature = "mpi-routing")]
            comm_ref,
        );
        if coupled_cfd {
            let cfd = reg.expect::<CfdState>("CfdState not registered");
            let found = follow_gas_mass(&*mesh, &mut state, &por, &cfd, &cfg, dt);
            let comm = comm_all;
            let step = sstate.as_deref().map_or(0, |s| s.step);
            state.mass_gap = -comm.all_reduce_min_f64(-found.gap);
            let [unmatched, gas, outflow] =
                [found.unmatched, found.gas, found.outflow].map(|mass| comm.all_reduce_sum_f64(mass));
            if gas > 0.0 {
                let kept = 1.0 - (outflow / gas).min(1.0);
                state.unmatched_gas = state.unmatched_gas * kept + unmatched / gas;
            }
            // The masses say nothing once a recording run has met an unusable state.
            let recorded = sstate
                .as_deref()
                .is_some_and(|s| matches!(s.on_unusable, OnUnusableState::Record(Some(_))));
            if recorded {
                *warned = [true; 3];
            }
            if !warned[0] {
                let largest = -comm.all_reduce_min_f64(-found.drift);
                if largest > MASS_DRIFT_WARNING {
                    warned[0] = true;
                    let here = (found.drift == largest).then_some(found.cell);
                    let (rate, _) = scan_species_cfl(&*mesh, &state, &por, &cfg);
                    let stable_dt = species_time_step(rate, 1.0, Some(comm));
                    warn_mass_drift(largest, step, here, [dt, stable_dt], comm);
                }
            }
            if let (Some(limiter), false) = (positivity, warned[2]) {
                let cuts = comm.all_reduce_sum_f64(limiter.total_limited_cell_stages as f64);
                if cuts > 0.0 {
                    warned[2] = true;
                    if comm.rank() == 0 {
                        eprintln!(
                            "warning: until step {step} the positivity limiter cut the gas of a cell in \
                             {cuts} stages. The mass fractions of such cells are not usable. This is \
                             printed once per run; see PorousPositivityStats for the number at the end"
                        );
                    }
                }
            }
            if !warned[1] && state.unmatched_gas.abs() > UNMATCHED_GAS_WARNING {
                warned[1] = true;
                if comm.rank() == 0 {
                    eprintln!(
                        "warning: at step {step}, {:.1} % of the gas in the domain came without its \
                         species (negative: species without gas), so the mass fractions are wrong. \
                         An app that adds gas mass must say what it consists of, see \
                         PointMassEnergySourceField::add_gas. Other causes: differences between the \
                         sides of gas and species, a moving body, or an axisymmetric gas \
                         whose radial source the app adds itself. This is printed once per run; \
                         see PorousSpeciesState::unmatched_gas",
                        100.0 * state.unmatched_gas
                    );
                }
            }
        }
        state.gas.active = false;
    }
}

/// Plugin registering [`PorousSpeciesConfig`], [`PorousSpeciesState`], and porous species ADR systems.
///
/// The set-up panics on every rank if a cell with pore space has no gas, also inside a body.
///
/// # Species mass
/// The gas mass of `CfdState` leads. The species advance once per time step, after the gas, and then
/// each cell's species masses are set to its gas mass times the mass fractions.
/// - With [`VolumeAveragedFluxPlugin`](crate::euler_porous::VolumeAveragedFluxPlugin) or
///   [`VolumeAveragedMusclPlugin`](crate::euler_porous::VolumeAveragedMusclPlugin) the species move with
///   the mass flux of the gas solver, so both masses agree to round-off. Faces sealed for the gas and
///   the walls of immersed bodies are sealed for the species too. A cell that a moving body leaves
///   gets the mean mass fractions of its open neighbours. If it has none, also through other such
///   cells, it gets those of the set-up ([`PorousSpeciesConfig::initial_y`]). There is no species
///   budget with a moving body, because it takes gas away and gives gas back.
/// - With another gas flux the species use the mean flux of the two cells. The mass of each species
///   then has an error of first order in the cell size at jumps in porosity and at gradients of
///   temperature or density. Do not quote species budgets from such runs.
/// - Some options change the gas mass of a cell after the flux: the positivity limiter
///   (`PorousPositivityPlugin`), local time steps, the preconditioner for nearly solid cells
///   (`solid_cell_diffusive_precond_system`) and the Darcy pressure smoother. The difference gets the
///   composition of the cell, so there is no species budget. With local time steps and with
///   `PorousFlowAdvanceMode::QuasiSteady` only the steady state counts; dual time is refused.
///   `QuasiSteadyReport::species_change` says how far the species are from it.
/// - The time step stays within the limit of the species ([`porous_species_cfl_system`]), also with
///   preconditioning and local time steps of the gas. Fast diffusion then sets the pace of both.
/// - Where the positivity limiter acts, the fractions are not usable. A run says so once.
/// - [`PorousSpeciesState::mass_gap`] shows the largest gap of the last step. A run warns once if the
///   gaps of a cell add up to 3 % of its gas before the flow replaces that gas.
/// - An app that adds gas mass must say what it consists of, with
///   [`PointMassEnergySourceField::add_gas`] or [`PointMassEnergySourceField::set_composition`]. If it
///   does so for some gas only, the run stops and names the cell. If it does not at all, that gas gets
///   the composition of its cell, which is wrong. A run warns once if such gas makes up 2 % of the gas
///   in the domain ([`PorousSpeciesState::unmatched_gas`]). This check does not notice less, as for a
///   release in a small part of a large flow, however wrong the fractions there are, nor a release that
///   an equal sink cancels. The drift warning notices such a release only if it is strong in single
///   cells.
/// - Mass that the reaction law takes from the solid is in the species already. An app that names its
///   other gas adds it with [`PointMassEnergySourceField::add_reaction_gas`].
/// - With [`AxisymPorousPlugin`](crate::axisym::AxisymPorousPlugin) y is the radius. Species diffuse
///   through the true face areas and take part in the radial source of the gas solver, so both masses
///   agree. That source does not conserve the gas exactly in the volume of revolution, so the radial
///   budget of a flowing gas and its species has an error of the size of the cells.
pub struct PorousSpeciesPlugin<M: StructuredMesh = UniformMesh> {
    /// Multi-species porous ADR configuration.
    pub config: PorousSpeciesConfig,
    /// Whether to install [`porous_species_cfl_system`] in `MeshScheduleSet::Setup`.
    pub install_cfl: bool,
    _marker: PhantomData<fn() -> M>,
}

impl<M: StructuredMesh> PorousSpeciesPlugin<M> {
    /// Construct the plugin with an explicit [`PorousSpeciesConfig`].
    pub fn new(config: PorousSpeciesConfig) -> Self {
        Self {
            config,
            install_cfl: true,
            _marker: PhantomData,
        }
    }

    /// Control whether [`porous_species_cfl_system`] is installed.
    ///
    /// Without it the time step can exceed the limit of the species, and their fractions become wrong.
    pub fn with_cfl(mut self, install_cfl: bool) -> Self {
        self.install_cfl = install_cfl;
        self
    }
}

impl<M: StructuredMesh> Plugin for PorousSpeciesPlugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["porous_species"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(self.config.clone());
        app.add_resource(PorousSpeciesState::default());
        app.add_resource(SpeciesInTimeSteps::default());
        app.add_update_system(follow_gas_stages::<M>, MeshScheduleSet::PostFlux);
        app.add_setup_system(
            init_porous_species_system::<M>,
            grass_app::ScheduleSetupSet::PostSetup,
        );
        if self.install_cfl {
            app.add_update_system(porous_species_cfl_system::<M>, MeshScheduleSet::Setup);
            app.add_update_system(
                hold_species_limit_system
                    .after(AXISYM_LTS_CFL_LABEL)
                    .after(HOLD_GAS_DIFFUSION_LIMIT_LABEL),
                MeshScheduleSet::PreFlux,
            );
        }
        app.add_update_system(porous_species_step_system::<M>, MeshScheduleSet::PostUpdate);
    }
}
