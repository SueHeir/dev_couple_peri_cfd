//! Opt-in reacting multi-species compressible coupling between `cfd_eos`
//! (`MultiSpeciesMixtureEos`, `HomogeneousReactionNetwork`) and `peri_cfd`'s
//! volume-averaged Euler + [`PorousSpeciesPlugin`](crate::porous_species::PorousSpeciesPlugin) solver.

use std::marker::PhantomData;
use std::sync::Arc;

use cfd_eos::{HomogeneousReactionNetwork, IdealGas, MultiSpeciesMixtureEos, StiffIntegratorConfig};
use cfd_solver::{CflScan, OnUnusableState, SolverState};
use cfd_state::{CfdState, ConsVar};
use field_core::{BoundarySide, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource, SendRecvOp};

use crate::deposit::PorosityField;
use crate::porous_species::{
    check_gas_at_start, check_species_cfl, detect_physical_sides, stoichiometry_residual, CflFault,
    CflQuantity, PorousSpeciesConfig, PorousSpeciesState, ReactionInput, SpeciesAdvectionScheme,
    SpeciesProperties,
};
use crate::viscous_porous::set_time_step_from_scan;

const EPS_FLOOR: f64 = 1e-12;
const MASS_FLOOR: f64 = 1e-30;

/// Inviscid multi-species Riemann flux scheme for [`ReactingMultiSpeciesCoupling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultiSpeciesRiemannFlux {
    /// Multi-species HLLC flux with exact contact-upwinded species mass fluxes (default).
    #[default]
    Hllc,
    /// Multi-species local Lax–Friedrichs (Rusanov) flux.
    Rusanov,
}

/// Explicit time integrator for the transport + heterogeneous source step of [`ReactingMultiSpeciesCoupling`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReactingTimeIntegrator {
    /// First-order Forward Euler with Lie operator splitting for homogeneous kinetics.
    Euler,
    /// Third-order SSP-RK3 with second-order Strang operator splitting for homogeneous kinetics (default).
    #[default]
    SspRk3,
}

/// Physical boundary condition for coupled reacting multi-species compressible flow.
#[derive(Clone, Debug, PartialEq)]
pub enum ReactingBoundaryCondition {
    /// Periodic boundary handled by mesh halo exchange.
    Periodic,
    /// Impermeable slip wall (zero normal mass, species, and energy flux).
    SlipWall,
    /// Zero-gradient transmissive outflow for gas state and species mass fractions.
    ZeroGradient,
    /// Prescribed primitive inflow/reservoir state `(rho, velocity, temperature, y_species)`.
    FixedState {
        /// Intrinsic gas density `ρ` [kg/m³].
        rho: f64,
        /// Intrinsic gas velocity `[u, v, w]` [m/s].
        velocity: [f64; 3],
        /// Static gas temperature `T` (K).
        temperature: f64,
        /// Species mass fractions `Y_k` (`Σ Y_k = 1`).
        y_species: Vec<f64>,
    },
    /// Subsonic static back-pressure outlet with extrapolated density, velocity, and composition.
    PressureOutlet {
        /// Prescribed static pressure `p_out` (Pa).
        pressure: f64,
    },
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

/// Opt-in configuration coupling [`MultiSpeciesMixtureEos`] and [`HomogeneousReactionNetwork`]
/// into `peri_cfd`'s volume-averaged compressible Euler + porous species solver.
#[derive(Clone, Debug)]
pub struct ReactingMultiSpeciesCoupling {
    /// Multi-species thermally-perfect gas EOS providing `R(Y)`, `gamma(Y, T)`, `mu(Y, T)`, `k(Y, T)`.
    pub eos: Arc<MultiSpeciesMixtureEos>,
    /// Optional homogeneous gas-phase reaction network evaluated in both free-gas (`φ = 0`) and porous (`φ > 0`) cells.
    pub homogeneous_network: Option<Arc<HomogeneousReactionNetwork>>,
    /// Point-implicit stiff integrator settings for homogeneous gas-phase kinetics.
    pub stiff_config: StiffIntegratorConfig,
    /// Multi-species Riemann flux scheme (`Hllc` or `Rusanov`).
    pub riemann_flux: MultiSpeciesRiemannFlux,
    /// Time integration scheme (`SspRk3` or `Euler`).
    pub time_integrator: ReactingTimeIntegrator,
    /// Coupled physical boundary conditions indexed by `[XLo, XHi, YLo, YHi, ZLo, ZHi]`.
    pub boundaries: [ReactingBoundaryCondition; 6],
    /// Include the well-balanced `p ∇ε` nozzle source term (default `true`).
    pub enable_nozzle_term: bool,
    /// Include the compaction work term `-p ∂ε/∂t` (default `true`).
    pub enable_compaction_work: bool,
    /// Include conservative species enthalpy diffusion `Σ_s h_s(T) J_s` in the energy flux (default `true`).
    pub enable_enthalpy_diffusion: bool,
    /// Safety CFL number for [`reacting_multispecies_cfl_dt`].
    pub cfl: f64,
    /// Positive intrinsic gas density floor [kg/m³].
    pub rho_min: f64,
    /// Positive static gas temperature floor (K).
    pub t_min: f64,
    /// Positive void-fraction floor `ε_min`.
    pub eps_min: f64,
}

impl ReactingMultiSpeciesCoupling {
    /// Construct an opt-in multi-species coupling configuration with no homogeneous reactions.
    pub fn new(eos: Arc<MultiSpeciesMixtureEos>) -> Self {
        Self {
            eos,
            homogeneous_network: None,
            stiff_config: StiffIntegratorConfig::default(),
            riemann_flux: MultiSpeciesRiemannFlux::Hllc,
            time_integrator: ReactingTimeIntegrator::SspRk3,
            boundaries: [
                ReactingBoundaryCondition::ZeroGradient,
                ReactingBoundaryCondition::ZeroGradient,
                ReactingBoundaryCondition::ZeroGradient,
                ReactingBoundaryCondition::ZeroGradient,
                ReactingBoundaryCondition::ZeroGradient,
                ReactingBoundaryCondition::ZeroGradient,
            ],
            enable_nozzle_term: true,
            enable_compaction_work: true,
            enable_enthalpy_diffusion: true,
            cfl: 0.4,
            rho_min: 1e-12,
            t_min: 50.0,
            eps_min: 1e-6,
        }
    }

    /// Construct a reacting multi-species coupling configuration from a [`HomogeneousReactionNetwork`].
    pub fn with_network(network: Arc<HomogeneousReactionNetwork>) -> Self {
        let eos = Arc::new(network.eos().clone());
        Self::new(eos).with_homogeneous_network(network)
    }

    /// Attach a [`HomogeneousReactionNetwork`] matching [`Self::eos`].
    ///
    /// # Panics
    /// Panics if the network's species count does not match `self.eos.num_species()`.
    pub fn with_homogeneous_network(mut self, network: Arc<HomogeneousReactionNetwork>) -> Self {
        assert_eq!(
            network.eos().num_species(),
            self.eos.num_species(),
            "HomogeneousReactionNetwork species count mismatch with MultiSpeciesMixtureEos"
        );
        self.homogeneous_network = Some(network);
        self
    }

    /// Override stiff integrator settings for homogeneous kinetics.
    pub fn with_stiff_config(mut self, cfg: StiffIntegratorConfig) -> Self {
        self.stiff_config = cfg;
        self
    }

    /// Set the multi-species Riemann flux scheme.
    pub fn with_riemann_flux(mut self, flux: MultiSpeciesRiemannFlux) -> Self {
        self.riemann_flux = flux;
        self
    }

    /// Set the explicit time integrator.
    pub fn with_time_integrator(mut self, integrator: ReactingTimeIntegrator) -> Self {
        self.time_integrator = integrator;
        self
    }

    /// Set the physical boundary condition on `side`.
    pub fn with_boundary(mut self, side: BoundarySide, bc: ReactingBoundaryCondition) -> Self {
        if let ReactingBoundaryCondition::FixedState {
            rho,
            temperature,
            ref y_species,
            ..
        } = bc
        {
            assert!(rho.is_finite() && rho > 0.0, "FixedState rho must be > 0");
            assert!(
                temperature.is_finite() && temperature > 0.0,
                "FixedState temperature must be > 0"
            );
            assert_eq!(
                y_species.len(),
                self.eos.num_species(),
                "FixedState y_species length mismatch"
            );
            let s: f64 = y_species.iter().copied().sum();
            assert!(
                (s - 1.0).abs() < 1e-10,
                "FixedState y_species must sum to 1 (got {s})"
            );
        }
        self.boundaries[side_index(side)] = bc;
        self
    }

    /// Set the safety CFL number.
    pub fn with_cfl(mut self, cfl: f64) -> Self {
        assert!(cfl.is_finite() && cfl > 0.0, "cfl must be > 0");
        self.cfl = cfl;
        self
    }

    /// Toggle conservative species enthalpy diffusion in the energy equation.
    pub fn with_enthalpy_diffusion(mut self, enabled: bool) -> Self {
        self.enable_enthalpy_diffusion = enabled;
        self
    }
}

/// Build a [`PorousSpeciesConfig`] whose species list and molar masses match `eos` 1-to-1.
pub fn porous_species_config_from_eos(
    eos: &MultiSpeciesMixtureEos,
    initial_y: Vec<f64>,
    d_ref: f64,
    t_ref: f64,
    p_ref: f64,
) -> PorousSpeciesConfig {
    let species = eos
        .species()
        .iter()
        .map(|sp| SpeciesProperties::new(sp.name.clone(), sp.molar_mass, d_ref, t_ref, p_ref))
        .collect();
    PorousSpeciesConfig::new(species, initial_y)
}

/// Per-step conservative energy and mass budget increments for exact closure diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReactingStepBudget {
    /// Net gas mass added by heterogeneous reactions `∫ ω_solid dV dt` (kg).
    pub het_mass_added: f64,
    /// Net gas energy added by heterogeneous reactions `∫ q_chem dV dt` (J).
    pub het_energy_added: f64,
    /// Net gas mass leaving through physical boundaries `∫ F_ρ · dA dt` (kg).
    pub boundary_mass_out: f64,
    /// Net gas energy leaving through physical boundaries `∫ F_ρE · dA dt` (J).
    pub boundary_energy_out: f64,
    /// Net compaction work `-∫ p (∂ε/∂t) dV dt` (J).
    pub compaction_work: f64,
}

impl ReactingStepBudget {
    /// Accumulate another step's budget into `self`.
    #[inline]
    pub fn accumulate(&mut self, other: &Self) {
        self.het_mass_added += other.het_mass_added;
        self.het_energy_added += other.het_energy_added;
        self.boundary_mass_out += other.boundary_mass_out;
        self.boundary_energy_out += other.boundary_energy_out;
        self.compaction_work += other.compaction_work;
    }

    #[inline]
    fn add_weighted(&mut self, stage: &Self, w: f64) {
        self.het_mass_added += w * stage.het_mass_added;
        self.het_energy_added += w * stage.het_energy_added;
        self.boundary_mass_out += w * stage.boundary_mass_out;
        self.boundary_energy_out += w * stage.boundary_energy_out;
        self.compaction_work += w * stage.compaction_work;
    }
}

/// Flat Structure-of-Arrays (SoA) per-cell mixture thermodynamics, Wilke transport, and reusable scratch.
#[derive(Clone, Debug, Default)]
pub struct MixtureThermodynamicState {
    n_cells: usize,
    n_species: usize,
    /// Local mixture specific gas constant `R(Y)` [J/(kg·K)].
    pub r_mix: Vec<f64>,
    /// Local mixture ratio of specific heats `γ(Y, T)`.
    pub gamma: Vec<f64>,
    /// Local mixture isobaric specific heat `c_p(Y, T)` [J/(kg·K)].
    pub cp: Vec<f64>,
    /// Local Wilke mixture dynamic viscosity `μ(Y, T)` [Pa·s].
    pub mu: Vec<f64>,
    /// Local Wilke mixture thermal conductivity `k(Y, T)` [W/(m·K)].
    pub k_thermal: Vec<f64>,
    /// Local gas temperature `T` (K).
    pub temperature: Vec<f64>,
    /// Local intrinsic gas pressure `p` (Pa).
    pub pressure: Vec<f64>,
    /// Local frozen sound speed `a = sqrt(γ R T)` [m/s].
    pub sound_speed: Vec<f64>,
    /// Cumulative energy and mass budget tracked across steps.
    pub budget: ReactingStepBudget,

    // Persistent scratch buffers (zero per-step heap allocations once warmed).
    u0: Vec<ConsVar>,
    c0: Vec<f64>,
    phi0: Vec<f64>,
    grad_eps_x: Vec<f64>,
    grad_eps_y: Vec<f64>,
    grad_eps_z: Vec<f64>,
    d_eff: Vec<f64>,
    y_l: Vec<f64>,
    y_r: Vec<f64>,
    y_cell: Vec<f64>,
    rho_s_cell: Vec<f64>,
    omega_het: Vec<f64>,
    j_raw: Vec<f64>,
    f_species: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_send_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_recv_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_ops: crate::mpi_util::SendRecvOpsStore,
}

impl MixtureThermodynamicState {
    /// Allocate SoA buffers for `(n_species, n_cells)`.
    pub fn new(n_species: usize, n_cells: usize) -> Self {
        let mut s = Self::default();
        s.resize(n_species, n_cells);
        s
    }

    /// Resize all SoA columns and scratch buffers without reallocating when capacity suffices.
    pub fn resize(&mut self, n_species: usize, n_cells: usize) {
        self.n_species = n_species;
        self.n_cells = n_cells;
        let ns_nc = n_species * n_cells;
        self.r_mix.resize(n_cells, 287.0);
        self.gamma.resize(n_cells, 1.4);
        self.cp.resize(n_cells, 1004.5);
        self.mu.resize(n_cells, 1.8e-5);
        self.k_thermal.resize(n_cells, 0.025);
        self.temperature.resize(n_cells, 300.0);
        self.pressure.resize(n_cells, 101_325.0);
        self.sound_speed.resize(n_cells, 347.0);

        self.u0.resize(n_cells, ConsVar::ZERO);
        self.c0.resize(ns_nc, 0.0);
        self.phi0.resize(n_cells, 0.0);
        self.grad_eps_x.resize(n_cells, 0.0);
        self.grad_eps_y.resize(n_cells, 0.0);
        self.grad_eps_z.resize(n_cells, 0.0);
        self.d_eff.resize(ns_nc, 0.0);
        self.y_l.resize(n_species, 0.0);
        self.y_r.resize(n_species, 0.0);
        self.y_cell.resize(n_species, 0.0);
        self.rho_s_cell.resize(n_species, 0.0);
        self.omega_het.resize(n_species, 0.0);
        self.j_raw.resize(n_species, 0.0);
        self.f_species.resize(n_species, 0.0);
    }

    /// Number of cells (owned + ghosts).
    #[inline]
    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    /// Number of species.
    #[inline]
    pub fn n_species(&self) -> usize {
        self.n_species
    }

    /// Recompute `R(Y)`, `gamma(Y, T)`, `cp(Y, T)`, `mu(Y, T)`, `k(Y, T)`, `T`, `p`, and `a`
    /// on all cells from `(CfdState, PorousSpeciesState, PorosityField)`.
    pub fn sync_from_state(
        &mut self,
        cfd: &CfdState,
        sp_state: &mut PorousSpeciesState,
        por: &PorosityField,
        coupling: &ReactingMultiSpeciesCoupling,
    ) {
        let nc = cfd.u.len();
        let ns = coupling.eos.num_species();
        if self.n_cells != nc || self.n_species != ns {
            self.resize(ns, nc);
        }
        let eos = &*coupling.eos;

        for c in 0..nc {
            let eps = por.eps[c].clamp(coupling.eps_min, 1.0);
            let u_eps = cfd.u[c];
            let rho_eps = u_eps.rho.max(eps * coupling.rho_min);
            let rho = (rho_eps / eps).max(coupling.rho_min);

            let mut sum_c = 0.0;
            for s in 0..ns {
                let cs = sp_state.rho_eps_y[s * nc + c].max(0.0);
                self.y_cell[s] = cs;
                sum_c += cs;
            }
            if sum_c > MASS_FLOOR {
                let inv = 1.0 / sum_c;
                for s in 0..ns {
                    let ys = self.y_cell[s] * inv;
                    self.y_cell[s] = ys;
                    sp_state.y[s * nc + c] = ys;
                }
            } else {
                for s in 0..ns {
                    self.y_cell[s] = sp_state.y[s * nc + c];
                }
            }

            let inv_rho_eps = 1.0 / rho_eps;
            let vx = u_eps.rho_u * inv_rho_eps;
            let vy = u_eps.rho_v * inv_rho_eps;
            let vz = u_eps.rho_w * inv_rho_eps;
            let ke = 0.5 * (vx * vx + vy * vy + vz * vz);
            let e_int = u_eps.rho_e * inv_rho_eps - ke;

            let t_guess = if self.temperature[c].is_finite() && self.temperature[c] > coupling.t_min
            {
                self.temperature[c]
            } else {
                sp_state.temp[c].max(coupling.t_min)
            };
            let t = eos
                .temperature_from_internal_energy(e_int, &self.y_cell[..ns], t_guess)
                .max(coupling.t_min);

            let r_mix = eos.r_mix(&self.y_cell[..ns]);
            let cp = eos.cp_mix(&self.y_cell[..ns], t);
            let gamma = eos.gamma(&self.y_cell[..ns], t);
            let p = (rho * r_mix * t).max(1e-12);
            let a = (gamma * r_mix * t).sqrt();
            let (mu, k_th) = eos.wilke_transport(&self.y_cell[..ns], t);

            self.r_mix[c] = r_mix;
            self.gamma[c] = gamma;
            self.cp[c] = cp;
            self.mu[c] = mu;
            self.k_thermal[c] = k_th;
            self.temperature[c] = t;
            self.pressure[c] = p;
            self.sound_speed[c] = a;

            sp_state.rho[c] = rho;
            sp_state.u_darcy[c] = [eps * vx, eps * vy, eps * vz];
            sp_state.temp[c] = t;
            sp_state.pressure[c] = p;
        }
    }
}

/// Build an intrinsic [`ConsVar`] from `(rho, velocity, temperature, y_species)` using `eos`.
#[inline]
pub fn cons_from_primitive_mixture(
    eos: &MultiSpeciesMixtureEos,
    rho: f64,
    velocity: [f64; 3],
    temperature: f64,
    y_species: &[f64],
) -> ConsVar {
    let e_int = eos.internal_energy_mix(y_species, temperature);
    let ke = 0.5 * (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]);
    ConsVar::new(
        rho,
        rho * velocity[0],
        rho * velocity[1],
        rho * velocity[2],
        rho * (e_int + ke),
    )
}

/// Initialize cell `c` consistently in both `CfdState` and `PorousSpeciesState` from primitive state.
#[allow(clippy::too_many_arguments)]
pub fn init_reacting_cell(
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &PorosityField,
    eos: &MultiSpeciesMixtureEos,
    cell: usize,
    rho: f64,
    velocity: [f64; 3],
    temperature: f64,
    y_species: &[f64],
) {
    let nc = cfd.u.len();
    let ns = eos.num_species();
    assert_eq!(y_species.len(), ns, "y_species length mismatch");
    let eps = por.eps[cell].max(EPS_FLOOR);
    let sum_y: f64 = y_species.iter().copied().sum();
    assert!(sum_y > 0.0, "y_species sum must be > 0");

    let mut y_norm = vec![0.0; ns];
    for s in 0..ns {
        y_norm[s] = (y_species[s] / sum_y).max(0.0);
        sp_state.y[s * nc + cell] = y_norm[s];
        sp_state.rho_eps_y[s * nc + cell] = eps * rho * y_norm[s];
    }
    let u_intr = cons_from_primitive_mixture(eos, rho, velocity, temperature, &y_norm);
    cfd.u[cell] = u_intr * eps;
    sp_state.rho[cell] = rho;
    sp_state.u_darcy[cell] = [eps * velocity[0], eps * velocity[1], eps * velocity[2]];
    sp_state.temp[cell] = temperature;
    sp_state.temp_solid[cell] = temperature;
    sp_state.pressure[cell] = eos.pressure(rho, &y_norm, temperature);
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
fn normalize_mass_fractions(y: &mut [f64]) {
    let mut sum = 0.0;
    for v in y.iter_mut() {
        if *v < 0.0 || !v.is_finite() {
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

/// Evaluate intrinsic temperature, pressure, and frozen sound speed from `(u_intr, y)`.
#[inline]
fn intrinsic_thermo(
    eos: &MultiSpeciesMixtureEos,
    u: ConsVar,
    y: &[f64],
    t_guess: f64,
    rho_min: f64,
    t_min: f64,
) -> (f64, f64, f64) {
    let rho = u.rho.max(rho_min);
    let inv_rho = 1.0 / rho;
    let vx = u.rho_u * inv_rho;
    let vy = u.rho_v * inv_rho;
    let vz = u.rho_w * inv_rho;
    let e_int = u.rho_e * inv_rho - 0.5 * (vx * vx + vy * vy + vz * vz);
    let t = eos
        .temperature_from_internal_energy(e_int, y, t_guess.max(t_min))
        .max(t_min);
    let r_mix = eos.r_mix(y);
    let gamma = eos.gamma(y, t);
    let p = (rho * r_mix * t).max(1e-12);
    let a = (gamma * r_mix * t).sqrt();
    (t, p, a)
}

/// Multi-species HLLC or Rusanov numerical flux with exact species sum consistency `Σ F_s = F_ρ`.
#[allow(clippy::too_many_arguments)]
fn multispecies_riemann_flux(
    scheme: MultiSpeciesRiemannFlux,
    u_l: ConsVar,
    y_l: &[f64],
    p_l: f64,
    a_l: f64,
    u_r: ConsVar,
    y_r: &[f64],
    p_r: f64,
    a_r: f64,
    axis: usize,
    f_species_out: &mut [f64],
) -> ConsVar {
    let ns = y_l.len();
    let rho_l = u_l.rho.max(MASS_FLOOR);
    let rho_r = u_r.rho.max(MASS_FLOOR);
    let vel_l = [u_l.rho_u / rho_l, u_l.rho_v / rho_l, u_l.rho_w / rho_l];
    let vel_r = [u_r.rho_u / rho_r, u_r.rho_v / rho_r, u_r.rho_w / rho_r];
    let un_l = vel_l[axis];
    let un_r = vel_r[axis];

    let mut n = [0.0; 3];
    n[axis] = 1.0;

    let f_l = ConsVar::new(
        u_l.rho * un_l,
        u_l.rho_u * un_l + p_l * n[0],
        u_l.rho_v * un_l + p_l * n[1],
        u_l.rho_w * un_l + p_l * n[2],
        (u_l.rho_e + p_l) * un_l,
    );
    let f_r = ConsVar::new(
        u_r.rho * un_r,
        u_r.rho_u * un_r + p_r * n[0],
        u_r.rho_v * un_r + p_r * n[1],
        u_r.rho_w * un_r + p_r * n[2],
        (u_r.rho_e + p_r) * un_r,
    );

    match scheme {
        MultiSpeciesRiemannFlux::Rusanov => {
            let lam = (un_l.abs() + a_l).max(un_r.abs() + a_r);
            let f_euler = (f_l + f_r) * 0.5 - (u_r - u_l) * (0.5 * lam);
            for s in 0..ns {
                let fl_s = rho_l * un_l * y_l[s];
                let fr_s = rho_r * un_r * y_r[s];
                f_species_out[s] = 0.5 * (fl_s + fr_s) - 0.5 * lam * (rho_r * y_r[s] - rho_l * y_l[s]);
            }
            f_euler
        }
        MultiSpeciesRiemannFlux::Hllc => {
            let s_l = (un_l - a_l).min(un_r - a_r);
            let s_r = (un_l + a_l).max(un_r + a_r);

            if s_l >= 0.0 {
                for s in 0..ns {
                    f_species_out[s] = f_l.rho * y_l[s];
                }
                return f_l;
            }
            if s_r <= 0.0 {
                for s in 0..ns {
                    f_species_out[s] = f_r.rho * y_r[s];
                }
                return f_r;
            }

            let denom = rho_l * (s_l - un_l) - rho_r * (s_r - un_r);
            let s_star = if denom.abs() > 1e-30 {
                (p_r - p_l + rho_l * un_l * (s_l - un_l) - rho_r * un_r * (s_r - un_r)) / denom
            } else {
                0.5 * (un_l + un_r)
            };

            let f_euler = if s_star >= 0.0 {
                let d_l = s_l - s_star;
                let fac = if d_l.abs() > 1e-30 {
                    rho_l * (s_l - un_l) / d_l
                } else {
                    rho_l
                };
                let mut v_star = vel_l;
                v_star[axis] = s_star;
                let e_star = u_l.rho_e / rho_l
                    + (s_star - un_l) * (s_star + p_l / (rho_l * (s_l - un_l)).min(-1e-30));
                let u_star = ConsVar::new(
                    fac,
                    fac * v_star[0],
                    fac * v_star[1],
                    fac * v_star[2],
                    fac * e_star,
                );
                f_l + (u_star - u_l) * s_l
            } else {
                let d_r = s_r - s_star;
                let fac = if d_r.abs() > 1e-30 {
                    rho_r * (s_r - un_r) / d_r
                } else {
                    rho_r
                };
                let mut v_star = vel_r;
                v_star[axis] = s_star;
                let e_star = u_r.rho_e / rho_r
                    + (s_star - un_r) * (s_star + p_r / (rho_r * (s_r - un_r)).max(1e-30));
                let u_star = ConsVar::new(
                    fac,
                    fac * v_star[0],
                    fac * v_star[1],
                    fac * v_star[2],
                    fac * e_star,
                );
                f_r + (u_star - u_r) * s_r
            };

            let y_up = if f_euler.rho >= 0.0 { y_l } else { y_r };
            for s in 0..ns {
                f_species_out[s] = f_euler.rho * y_up[s];
            }
            f_euler
        }
    }
}

/// Forward-exchange coupled `(CfdState, PorousSpeciesState, PorosityField)` across periodic and MPI halos.
pub fn exchange_reacting_halos<M: StructuredMesh>(
    mesh: &M,
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    thermo: &mut MixtureThermodynamicState,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    let plan = mesh.halo_plan();
    let ns = sp_state.n_species();
    let nc = sp_state.n_cells();

    for copy in &plan.local_copies {
        for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
            cfd.u[dst] = cfd.u[src];
            for s in 0..ns {
                sp_state.y[s * nc + dst] = sp_state.y[s * nc + src];
                sp_state.rho_eps_y[s * nc + dst] = sp_state.rho_eps_y[s * nc + src];
            }
            sp_state.rho[dst] = sp_state.rho[src];
            sp_state.temp[dst] = sp_state.temp[src];
            sp_state.temp_solid[dst] = sp_state.temp_solid[src];
            sp_state.pressure[dst] = sp_state.pressure[src];
            sp_state.specific_surface_area[dst] = sp_state.specific_surface_area[src];
            por.eps[dst] = por.eps[src];
            por.phi[dst] = por.phi[src];
            thermo.temperature[dst] = thermo.temperature[src];
        }
    }

    #[cfg(feature = "mpi-routing")]
    if let Some(comm) = comm {
        if !plan.is_serial() && !plan.links.is_empty() {
            let stride = 5 + 2 * ns + 7;
            let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
            let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
            thermo.halo_send_buf.resize(total_send * stride, 0.0);
            thermo.halo_recv_buf.resize(total_recv * stride, 0.0);

            let mut cursor = 0usize;
            for link in &plan.links {
                for &c in &link.send_cells {
                    let u = cfd.u[c];
                    thermo.halo_send_buf[cursor] = u.rho;
                    thermo.halo_send_buf[cursor + 1] = u.rho_u;
                    thermo.halo_send_buf[cursor + 2] = u.rho_v;
                    thermo.halo_send_buf[cursor + 3] = u.rho_w;
                    thermo.halo_send_buf[cursor + 4] = u.rho_e;
                    for s in 0..ns {
                        thermo.halo_send_buf[cursor + 5 + s] = sp_state.y[s * nc + c];
                        thermo.halo_send_buf[cursor + 5 + ns + s] = sp_state.rho_eps_y[s * nc + c];
                    }
                    let base = cursor + 5 + 2 * ns;
                    thermo.halo_send_buf[base] = sp_state.rho[c];
                    thermo.halo_send_buf[base + 1] = sp_state.temp[c];
                    thermo.halo_send_buf[base + 2] = sp_state.temp_solid[c];
                    thermo.halo_send_buf[base + 3] = sp_state.pressure[c];
                    thermo.halo_send_buf[base + 4] = sp_state.specific_surface_area[c];
                    thermo.halo_send_buf[base + 5] = por.eps[c];
                    thermo.halo_send_buf[base + 6] = por.phi[c];
                    cursor += stride;
                }
            }

            {
                let mut ops: Vec<SendRecvOp<'_>> = thermo.halo_ops.take();
                let mut send_rest = thermo.halo_send_buf.as_slice();
                let mut recv_rest = thermo.halo_recv_buf.as_mut_slice();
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
                thermo.halo_ops.restore(ops);
            }

            let mut rcursor = 0usize;
            for link in &plan.links {
                for &c in &link.recv_cells {
                    cfd.u[c] = ConsVar::new(
                        thermo.halo_recv_buf[rcursor],
                        thermo.halo_recv_buf[rcursor + 1],
                        thermo.halo_recv_buf[rcursor + 2],
                        thermo.halo_recv_buf[rcursor + 3],
                        thermo.halo_recv_buf[rcursor + 4],
                    );
                    for s in 0..ns {
                        sp_state.y[s * nc + c] = thermo.halo_recv_buf[rcursor + 5 + s];
                        sp_state.rho_eps_y[s * nc + c] = thermo.halo_recv_buf[rcursor + 5 + ns + s];
                    }
                    let base = rcursor + 5 + 2 * ns;
                    sp_state.rho[c] = thermo.halo_recv_buf[base];
                    sp_state.temp[c] = thermo.halo_recv_buf[base + 1];
                    sp_state.temp_solid[c] = thermo.halo_recv_buf[base + 2];
                    sp_state.pressure[c] = thermo.halo_recv_buf[base + 3];
                    sp_state.specific_surface_area[c] = thermo.halo_recv_buf[base + 4];
                    por.eps[c] = thermo.halo_recv_buf[base + 5];
                    por.phi[c] = thermo.halo_recv_buf[base + 6];
                    thermo.temperature[c] = sp_state.temp[c];
                    rcursor += stride;
                }
            }
        }
    }
    #[cfg(not(feature = "mpi-routing"))]
    let _ = thermo;
}

/// Populate physical-boundary ghost cells for coupled `(CfdState, PorousSpeciesState, PorosityField)`.
fn fill_reacting_physical_ghosts<M: StructuredMesh>(
    mesh: &M,
    phys_sides: [bool; 6],
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    coupling: &ReactingMultiSpeciesCoupling,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = coupling.eos.num_species();
    let nc = cfd.u.len();
    if ng == 0 {
        return;
    }
    let eos = &*coupling.eos;

    let apply_ghost = |cfd: &mut CfdState,
                       sp_state: &mut PorousSpeciesState,
                       por: &mut PorosityField,
                       bc: &ReactingBoundaryCondition,
                       axis: usize,
                       c_int: usize,
                       c_ghost: usize| {
        if matches!(bc, ReactingBoundaryCondition::Periodic) {
            return;
        }
        let eps = por.eps[c_int].clamp(coupling.eps_min, 1.0);
        por.eps[c_ghost] = eps;
        por.phi[c_ghost] = por.phi[c_int];
        sp_state.temp_solid[c_ghost] = sp_state.temp_solid[c_int];
        sp_state.specific_surface_area[c_ghost] = sp_state.specific_surface_area[c_int];

        match bc {
            ReactingBoundaryCondition::Periodic => {}
            ReactingBoundaryCondition::ZeroGradient => {
                cfd.u[c_ghost] = cfd.u[c_int];
                sp_state.rho[c_ghost] = sp_state.rho[c_int];
                sp_state.temp[c_ghost] = sp_state.temp[c_int];
                sp_state.pressure[c_ghost] = sp_state.pressure[c_int];
                for s in 0..ns {
                    sp_state.y[s * nc + c_ghost] = sp_state.y[s * nc + c_int];
                    sp_state.rho_eps_y[s * nc + c_ghost] = sp_state.rho_eps_y[s * nc + c_int];
                }
            }
            ReactingBoundaryCondition::SlipWall => {
                let mut u_g = cfd.u[c_int];
                match axis {
                    0 => u_g.rho_u = -u_g.rho_u,
                    1 => u_g.rho_v = -u_g.rho_v,
                    _ => u_g.rho_w = -u_g.rho_w,
                }
                cfd.u[c_ghost] = u_g;
                sp_state.rho[c_ghost] = sp_state.rho[c_int];
                sp_state.temp[c_ghost] = sp_state.temp[c_int];
                sp_state.pressure[c_ghost] = sp_state.pressure[c_int];
                for s in 0..ns {
                    sp_state.y[s * nc + c_ghost] = sp_state.y[s * nc + c_int];
                    sp_state.rho_eps_y[s * nc + c_ghost] = sp_state.rho_eps_y[s * nc + c_int];
                }
            }
            ReactingBoundaryCondition::FixedState {
                rho,
                velocity,
                temperature,
                y_species,
            } => {
                let u_intr =
                    cons_from_primitive_mixture(eos, *rho, *velocity, *temperature, y_species);
                cfd.u[c_ghost] = u_intr * eps;
                sp_state.rho[c_ghost] = *rho;
                sp_state.temp[c_ghost] = *temperature;
                sp_state.pressure[c_ghost] = eos.pressure(*rho, y_species, *temperature);
                for s in 0..ns {
                    sp_state.y[s * nc + c_ghost] = y_species[s];
                    sp_state.rho_eps_y[s * nc + c_ghost] = eps * (*rho) * y_species[s];
                }
            }
            ReactingBoundaryCondition::PressureOutlet { pressure } => {
                let u_int = cfd.u[c_int] * (1.0 / eps);
                let rho = u_int.rho.max(coupling.rho_min);
                let vel = [u_int.rho_u / rho, u_int.rho_v / rho, u_int.rho_w / rho];
                let mut y_buf = vec![0.0; ns];
                for s in 0..ns {
                    y_buf[s] = sp_state.y[s * nc + c_int];
                    sp_state.y[s * nc + c_ghost] = y_buf[s];
                    sp_state.rho_eps_y[s * nc + c_ghost] = eps * rho * y_buf[s];
                }
                let r_mix = eos.r_mix(&y_buf);
                let t_g = (pressure / (rho * r_mix)).max(coupling.t_min);
                let u_g = cons_from_primitive_mixture(eos, rho, vel, t_g, &y_buf);
                cfd.u[c_ghost] = u_g * eps;
                sp_state.rho[c_ghost] = rho;
                sp_state.temp[c_ghost] = t_g;
                sp_state.pressure[c_ghost] = *pressure;
            }
        }
    };

    if phys_sides[side_index(BoundarySide::XLo)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::XLo)];
        for k in 0..nk {
            for j in 0..nj {
                let c_int = mesh.idx_raw(ng, j + ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(ng - 1 - g, j + ng, k + ng);
                    apply_ghost(cfd, sp_state, por, bc, 0, c_int, c_ghost);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::XHi)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::XHi)];
        for k in 0..nk {
            for j in 0..nj {
                let c_int = mesh.idx_raw(ng + ni - 1, j + ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(ng + ni + g, j + ng, k + ng);
                    apply_ghost(cfd, sp_state, por, bc, 0, c_int, c_ghost);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::YLo)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::YLo)];
        for k in 0..nk {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, ng, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, ng - 1 - g, k + ng);
                    apply_ghost(cfd, sp_state, por, bc, 1, c_int, c_ghost);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::YHi)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::YHi)];
        for k in 0..nk {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, ng + nj - 1, k + ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, ng + nj + g, k + ng);
                    apply_ghost(cfd, sp_state, por, bc, 1, c_int, c_ghost);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::ZLo)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::ZLo)];
        for j in 0..nj {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, j + ng, ng);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, j + ng, ng - 1 - g);
                    apply_ghost(cfd, sp_state, por, bc, 2, c_int, c_ghost);
                }
            }
        }
    }
    if phys_sides[side_index(BoundarySide::ZHi)] {
        let bc = &coupling.boundaries[side_index(BoundarySide::ZHi)];
        for j in 0..nj {
            for i in 0..ni {
                let c_int = mesh.idx_raw(i + ng, j + ng, ng + nk - 1);
                for g in 0..ng {
                    let c_ghost = mesh.idx_raw(i + ng, j + ng, ng + nk + g);
                    apply_ghost(cfd, sp_state, por, bc, 2, c_int, c_ghost);
                }
            }
        }
    }
}

/// Assemble coupled volume-averaged multi-species Euler + species ADR + heterogeneous reaction RHS.
#[allow(clippy::too_many_arguments)]
fn assemble_coupled_rhs<M: StructuredMesh>(
    mesh: &M,
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    thermo: &mut MixtureThermodynamicState,
    sp_cfg: &PorousSpeciesConfig,
    coupling: &ReactingMultiSpeciesCoupling,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> ReactingStepBudget {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = coupling.eos.num_species();
    let nc = mesh.n_cells_total();
    assert_eq!(sp_cfg.n_species(), ns, "PorousSpeciesConfig species count mismatch");
    assert_eq!(sp_state.n_species(), ns, "PorousSpeciesState species count mismatch");
    assert_eq!(cfd.u.len(), nc, "CfdState cell count mismatch");

    let phys_sides = detect_physical_sides(mesh);
    exchange_reacting_halos(
        mesh,
        cfd,
        sp_state,
        por,
        thermo,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    fill_reacting_physical_ghosts(mesh, phys_sides, cfd, sp_state, por, coupling);
    thermo.sync_from_state(cfd, sp_state, por, coupling);

    cfd.rhs.fill(ConsVar::ZERO);
    sp_state.rhs.fill(0.0);
    thermo.grad_eps_x.fill(0.0);
    thermo.grad_eps_y.fill(0.0);
    thermo.grad_eps_z.fill(0.0);

    let eos = &*coupling.eos;
    let dims = [ni, nj, nk];
    let lo_sides = [BoundarySide::XLo, BoundarySide::YLo, BoundarySide::ZLo];
    let hi_sides = [BoundarySide::XHi, BoundarySide::YHi, BoundarySide::ZHi];
    let mut stage_budget = ReactingStepBudget::default();

    for axis in 0..3 {
        for c in 0..nc {
            let eps = por.eps[c].clamp(coupling.eps_min, 1.0);
            let t = thermo.temperature[c];
            let p = thermo.pressure[c];
            let s_v = sp_state.specific_surface_area[c];
            for s in 0..ns {
                thermo.d_eff[s * nc + c] = sp_cfg.effective_diffusivity_axis(s, axis, eps, s_v, t, p);
            }
        }

        let n_ax = dims[axis];
        let n_other1 = dims[(axis + 1) % 3];
        let n_other2 = dims[(axis + 2) % 3];
        let ax1 = (axis + 1) % 3;
        let ax2 = (axis + 2) % 3;
        let phys_lo = phys_sides[side_index(lo_sides[axis])];
        let phys_hi = phys_sides[side_index(hi_sides[axis])];
        let bc_lo = &coupling.boundaries[side_index(lo_sides[axis])];
        let bc_hi = &coupling.boundaries[side_index(hi_sides[axis])];

        for i2 in 0..n_other2 {
            for i1 in 0..n_other1 {
                for ia in 0..=n_ax {
                    let lo_owned = ia > 0;
                    let hi_owned = ia < n_ax;
                    let is_phys_lo =
                        ia == 0 && phys_lo && !matches!(bc_lo, ReactingBoundaryCondition::Periodic);
                    let is_phys_hi = ia == n_ax
                        && phys_hi
                        && !matches!(bc_hi, ReactingBoundaryCondition::Periodic);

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

                    let area = mesh.spacing(ax1, i1) * mesh.spacing(ax2, i2);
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

                    let eps_l = por.eps[c_lo].clamp(coupling.eps_min, 1.0);
                    let eps_r = por.eps[c_hi].clamp(coupling.eps_min, 1.0);
                    let eps_f = 0.5 * (eps_l + eps_r);

                    // Reconstruct intrinsic (U, Y) at face using configured advection scheme.
                    let u_lo_intr = cfd.u[c_lo] * (1.0 / eps_l);
                    let u_hi_intr = cfd.u[c_hi] * (1.0 / eps_r);
                    let (mut u_l, mut u_r) = (u_lo_intr, u_hi_intr);

                    let use_muscl = !is_phys_lo
                        && !is_phys_hi
                        && matches!(sp_cfg.advection, SpeciesAdvectionScheme::Muscl(_))
                        && raw_lo[axis] >= 1
                        && raw_hi[axis] + 1 < dims[axis] + 2 * ng;

                    if let (true, SpeciesAdvectionScheme::Muscl(limiter)) =
                        (use_muscl, sp_cfg.advection)
                    {
                        let mut raw_lo2 = raw_lo;
                        raw_lo2[axis] -= 1;
                        let mut raw_hi2 = raw_hi;
                        raw_hi2[axis] += 1;
                        let c_lo2 = mesh.idx_raw(raw_lo2[0], raw_lo2[1], raw_lo2[2]);
                        let c_hi2 = mesh.idx_raw(raw_hi2[0], raw_hi2[1], raw_hi2[2]);
                        let eps_lo2 = por.eps[c_lo2].clamp(coupling.eps_min, 1.0);
                        let eps_hi2 = por.eps[c_hi2].clamp(coupling.eps_min, 1.0);
                        let u_lo2 = cfd.u[c_lo2] * (1.0 / eps_lo2);
                        let u_hi2 = cfd.u[c_hi2] * (1.0 / eps_hi2);

                        let lim_pair = |um: f64, ul: f64, ur: f64, up: f64| -> (f64, f64) {
                            let dm = ur - ul;
                            if dm.abs() <= 1e-30 {
                                return (ul, ur);
                            }
                            let psi_l = limiter.eval((ul - um) / dm);
                            let psi_r = limiter.eval((up - ur) / dm);
                            (ul + 0.5 * psi_l * dm, ur - 0.5 * psi_r * dm)
                        };

                        let (rho_l_rec, rho_r_rec) =
                            lim_pair(u_lo2.rho, u_lo_intr.rho, u_hi_intr.rho, u_hi2.rho);
                        let (ru_l, ru_r) =
                            lim_pair(u_lo2.rho_u, u_lo_intr.rho_u, u_hi_intr.rho_u, u_hi2.rho_u);
                        let (rv_l, rv_r) =
                            lim_pair(u_lo2.rho_v, u_lo_intr.rho_v, u_hi_intr.rho_v, u_hi2.rho_v);
                        let (rw_l, rw_r) =
                            lim_pair(u_lo2.rho_w, u_lo_intr.rho_w, u_hi_intr.rho_w, u_hi2.rho_w);
                        let (re_l, re_r) =
                            lim_pair(u_lo2.rho_e, u_lo_intr.rho_e, u_hi_intr.rho_e, u_hi2.rho_e);

                        for s in 0..ns {
                            let (yl, yr) = lim_pair(
                                sp_state.y[s * nc + c_lo2],
                                sp_state.y[s * nc + c_lo],
                                sp_state.y[s * nc + c_hi],
                                sp_state.y[s * nc + c_hi2],
                            );
                            thermo.y_l[s] = yl;
                            thermo.y_r[s] = yr;
                        }
                        normalize_mass_fractions(&mut thermo.y_l[..ns]);
                        normalize_mass_fractions(&mut thermo.y_r[..ns]);

                        if rho_l_rec > coupling.rho_min && rho_r_rec > coupling.rho_min {
                            u_l = ConsVar::new(rho_l_rec, ru_l, rv_l, rw_l, re_l);
                            u_r = ConsVar::new(rho_r_rec, ru_r, rv_r, rw_r, re_r);
                        } else {
                            for s in 0..ns {
                                thermo.y_l[s] = sp_state.y[s * nc + c_lo];
                                thermo.y_r[s] = sp_state.y[s * nc + c_hi];
                            }
                        }
                    } else {
                        for s in 0..ns {
                            thermo.y_l[s] = sp_state.y[s * nc + c_lo];
                            thermo.y_r[s] = sp_state.y[s * nc + c_hi];
                        }
                    }

                    let (t_l, p_l, a_l) = if use_muscl {
                        intrinsic_thermo(
                            eos,
                            u_l,
                            &thermo.y_l[..ns],
                            thermo.temperature[c_lo],
                            coupling.rho_min,
                            coupling.t_min,
                        )
                    } else {
                        (
                            thermo.temperature[c_lo],
                            thermo.pressure[c_lo],
                            thermo.sound_speed[c_lo],
                        )
                    };
                    let (t_r, p_r, a_r) = if use_muscl {
                        intrinsic_thermo(
                            eos,
                            u_r,
                            &thermo.y_r[..ns],
                            thermo.temperature[c_hi],
                            coupling.rho_min,
                            coupling.t_min,
                        )
                    } else {
                        (
                            thermo.temperature[c_hi],
                            thermo.pressure[c_hi],
                            thermo.sound_speed[c_hi],
                        )
                    };

                    let mut f_euler = multispecies_riemann_flux(
                        coupling.riemann_flux,
                        u_l,
                        &thermo.y_l[..ns],
                        p_l,
                        a_l,
                        u_r,
                        &thermo.y_r[..ns],
                        p_r,
                        a_r,
                        axis,
                        &mut thermo.f_species[..ns],
                    ) * eps_f;
                    for f_s in thermo.f_species.iter_mut().take(ns) {
                        *f_s *= eps_f;
                    }

                    // Porous species diffusion (zero across SlipWall or ZeroGradient physical boundaries).
                    let allow_diffusion = !(is_phys_lo
                        && matches!(
                            bc_lo,
                            ReactingBoundaryCondition::SlipWall
                                | ReactingBoundaryCondition::ZeroGradient
                        ))
                        && !(is_phys_hi
                            && matches!(
                                bc_hi,
                                ReactingBoundaryCondition::SlipWall
                                    | ReactingBoundaryCondition::ZeroGradient
                            ));

                    if allow_diffusion {
                        let dist = if is_phys_lo {
                            mesh.spacing(axis, 0).max(1e-30)
                        } else if is_phys_hi {
                            mesh.spacing(axis, n_ax - 1).max(1e-30)
                        } else {
                            (mesh.cell_centroid(c_hi)[axis] - mesh.cell_centroid(c_lo)[axis])
                                .abs()
                                .max(1e-30)
                        };
                        let mut j_sum = 0.0;
                        for s in 0..ns {
                            let rd_lo = sp_state.rho[c_lo] * thermo.d_eff[s * nc + c_lo];
                            let rd_hi = sp_state.rho[c_hi] * thermo.d_eff[s * nc + c_hi];
                            let rd_f = harmonic_mean(rd_lo, rd_hi);
                            let j_raw =
                                -rd_f * (sp_state.y[s * nc + c_hi] - sp_state.y[s * nc + c_lo])
                                    / dist;
                            thermo.j_raw[s] = j_raw;
                            j_sum += j_raw;
                        }
                        let j_corr = if sp_cfg.diffusive_mass_correction {
                            -j_sum
                        } else {
                            0.0
                        };
                        let t_face = 0.5 * (t_l + t_r);
                        let mut q_diff = 0.0;
                        for s in 0..ns {
                            let y_mid =
                                0.5 * (sp_state.y[s * nc + c_lo] + sp_state.y[s * nc + c_hi]);
                            let j_s = thermo.j_raw[s] + y_mid * j_corr;
                            thermo.f_species[s] += j_s;
                            if coupling.enable_enthalpy_diffusion && j_s != 0.0 {
                                q_diff += eos.species()[s].enthalpy(t_face) * j_s;
                            }
                        }
                        if coupling.enable_enthalpy_diffusion {
                            f_euler.rho_e += q_diff;
                        }
                    }

                    // Scatter conservative fluxes and consistent ∇_h ε.
                    if lo_owned {
                        cfd.rhs[c_lo] -= f_euler * (area * inv_v_lo);
                        for s in 0..ns {
                            sp_state.rhs[s * nc + c_lo] -= thermo.f_species[s] * (area * inv_v_lo);
                        }
                        match axis {
                            0 => thermo.grad_eps_x[c_lo] += eps_f * area * inv_v_lo,
                            1 => thermo.grad_eps_y[c_lo] += eps_f * area * inv_v_lo,
                            _ => thermo.grad_eps_z[c_lo] += eps_f * area * inv_v_lo,
                        }
                    }
                    if hi_owned {
                        cfd.rhs[c_hi] += f_euler * (area * inv_v_hi);
                        for s in 0..ns {
                            sp_state.rhs[s * nc + c_hi] += thermo.f_species[s] * (area * inv_v_hi);
                        }
                        match axis {
                            0 => thermo.grad_eps_x[c_hi] -= eps_f * area * inv_v_hi,
                            1 => thermo.grad_eps_y[c_hi] -= eps_f * area * inv_v_hi,
                            _ => thermo.grad_eps_z[c_hi] -= eps_f * area * inv_v_hi,
                        }
                    }

                    // Track outward physical boundary fluxes for exact energy & mass closure.
                    if is_phys_lo {
                        stage_budget.boundary_mass_out -= f_euler.rho * area;
                        stage_budget.boundary_energy_out -= f_euler.rho_e * area;
                    }
                    if is_phys_hi {
                        stage_budget.boundary_mass_out += f_euler.rho * area;
                        stage_budget.boundary_energy_out += f_euler.rho_e * area;
                    }
                }
            }
        }
    }

    // Owned-cell volume sources: well-balanced p ∇ε, compaction work, and heterogeneous reactions.
    let has_deps_dt = coupling.enable_compaction_work && por.deps_dt.len() >= nc;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vol = mesh.cell_volume(c);
                let p = thermo.pressure[c];

                if coupling.enable_nozzle_term {
                    cfd.rhs[c].rho_u += p * thermo.grad_eps_x[c];
                    cfd.rhs[c].rho_v += p * thermo.grad_eps_y[c];
                    cfd.rhs[c].rho_w += p * thermo.grad_eps_z[c];
                }
                if has_deps_dt {
                    let w_comp = -p * por.deps_dt[c];
                    cfd.rhs[c].rho_e += w_comp;
                    stage_budget.compaction_work += w_comp * vol;
                }

                for s in 0..ns {
                    thermo.y_cell[s] = sp_state.y[s * nc + c];
                }
                let input = ReactionInput {
                    eps: por.eps[c].clamp(coupling.eps_min, 1.0),
                    phi: por.phi[c].max(0.0),
                    rho: sp_state.rho[c],
                    t_gas: thermo.temperature[c],
                    t_solid: sp_state.temp_solid[c],
                    pressure: p,
                    rho_solid: sp_cfg.rho_solid,
                    specific_surface_area: sp_state.specific_surface_area[c],
                    y_species: &thermo.y_cell[..ns],
                };
                let rates = sp_cfg
                    .reaction
                    .evaluate(&input, &mut thermo.omega_het[..ns]);
                let abs_scale = thermo.omega_het[..ns]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
                    .max(rates.omega_solid.abs())
                    .max(1.0);
                let resid = stoichiometry_residual(rates.omega_solid, &thermo.omega_het[..ns]);
                assert!(
                    resid <= sp_cfg.stoichiometry_tol * abs_scale,
                    "HeterogeneousReactionLaw stoichiometry violation at cell {c}: residual={resid:.3e}"
                );

                sp_state.omega_solid[c] = rates.omega_solid;
                sp_state.q_chem[c] = rates.q_chem;

                // Feed heterogeneous sources conservatively into total gas mass, species mass, and energy.
                cfd.rhs[c].rho += rates.omega_solid;
                cfd.rhs[c].rho_e += rates.q_chem;
                for s in 0..ns {
                    sp_state.rhs[s * nc + c] += thermo.omega_het[s];
                }
                stage_budget.het_mass_added += rates.omega_solid * vol;
                stage_budget.het_energy_added += rates.q_chem * vol;
            }
        }
    }

    stage_budget
}

/// Apply one SSP-RK / Euler stage update to owned cells for `(CfdState, PorousSpeciesState, PorosityField)`.
#[allow(clippy::too_many_arguments)]
fn apply_coupled_stage_update<M: StructuredMesh>(
    mesh: &M,
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    thermo: &MixtureThermodynamicState,
    sp_cfg: &PorousSpeciesConfig,
    coupling: &ReactingMultiSpeciesCoupling,
    dt: f64,
    weights: [f64; 3],
) {
    let [a0, au, adt] = weights;
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = coupling.eos.num_species();
    let nc = cfd.u.len();
    let inv_rho_s = 1.0 / sp_cfg.rho_solid;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let u_new = thermo.u0[c] * a0 + cfd.u[c] * au + cfd.rhs[c] * (adt * dt);
                cfd.u[c] = u_new;

                let mut sum_c = 0.0;
                for s in 0..ns {
                    let idx = s * nc + c;
                    let c_new = (a0 * thermo.c0[idx]
                        + au * sp_state.rho_eps_y[idx]
                        + adt * dt * sp_state.rhs[idx])
                        .max(0.0);
                    sp_state.rho_eps_y[idx] = c_new;
                    sum_c += c_new;
                }

                if sp_cfg.update_solid_fraction {
                    let phi_new = (a0 * thermo.phi0[c]
                        + au * por.phi[c]
                        - adt * dt * sp_state.omega_solid[c] * inv_rho_s)
                        .clamp(0.0, 1.0 - coupling.eps_min);
                    por.phi[c] = phi_new;
                    por.eps[c] = (1.0 - phi_new).clamp(coupling.eps_min, 1.0);
                    por.solid_vol[c] = phi_new * mesh.cell_volume(c);
                }

                if sum_c > MASS_FLOOR {
                    let inv_sum = 1.0 / sum_c;
                    for s in 0..ns {
                        sp_state.y[s * nc + c] = sp_state.rho_eps_y[s * nc + c] * inv_sum;
                    }
                }
            }
        }
    }
}

/// Advance homogeneous gas-phase kinetics adiabatically in all owned cells (`φ = 0` and `φ > 0`).
///
/// Conserves `ε ρ`, `ε ρ u`, `ε ρ E`, and every chemical element exactly while updating species
/// mass fractions `Y_k` and gas temperature `T(e_int, Y)`.
pub fn advance_homogeneous_kinetics<M: StructuredMesh>(
    mesh: &M,
    cfd: &CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &PorosityField,
    thermo: &mut MixtureThermodynamicState,
    coupling: &ReactingMultiSpeciesCoupling,
    dt: f64,
) {
    let Some(ref net) = coupling.homogeneous_network else {
        return;
    };
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = coupling.eos.num_species();
    let nc = cfd.u.len();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let eps = por.eps[c].clamp(coupling.eps_min, 1.0);
                let inv_eps = 1.0 / eps;
                let mut rho_tot = 0.0;
                for s in 0..ns {
                    let rs = (sp_state.rho_eps_y[s * nc + c] * inv_eps).max(0.0);
                    thermo.rho_s_cell[s] = rs;
                    rho_tot += rs;
                }
                if rho_tot <= coupling.rho_min {
                    continue;
                }

                let mut t = thermo.temperature[c].max(coupling.t_min);
                net.advance_adiabatic(&mut thermo.rho_s_cell[..ns], &mut t, dt, &coupling.stiff_config);

                let inv_rho = 1.0 / rho_tot;
                for s in 0..ns {
                    let rs = thermo.rho_s_cell[s].max(0.0);
                    sp_state.rho_eps_y[s * nc + c] = eps * rs;
                    sp_state.y[s * nc + c] = rs * inv_rho;
                }
                thermo.temperature[c] = t;
                sp_state.temp[c] = t;
            }
        }
    }
}

/// Compute global explicit stability timestep `dt` (s) for the coupled reacting multi-species solver.
///
/// # Panics
/// On every rank of `comm`, if an owned cell has a non-finite or non-positive state.
#[allow(clippy::too_many_arguments)]
pub fn reacting_multispecies_cfl_dt<M: StructuredMesh>(
    mesh: &M,
    cfd: &CfdState,
    sp_state: &PorousSpeciesState,
    por: &PorosityField,
    thermo: &MixtureThermodynamicState,
    sp_cfg: &PorousSpeciesConfig,
    coupling: &ReactingMultiSpeciesCoupling,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> f64 {
    let mut solver = SolverState::default();
    #[cfg(not(feature = "mpi-routing"))]
    let comm = None;
    set_reacting_time_step(
        mesh, cfd, sp_state, por, thermo, sp_cfg, coupling, comm, &mut solver,
    );
    solver.dt
}

/// Set `solver.dt` to the stability timestep over all ranks of `comm`.
#[allow(clippy::too_many_arguments)]
fn set_reacting_time_step<M: StructuredMesh>(
    mesh: &M,
    cfd: &CfdState,
    sp_state: &PorousSpeciesState,
    por: &PorosityField,
    thermo: &MixtureThermodynamicState,
    sp_cfg: &PorousSpeciesConfig,
    coupling: &ReactingMultiSpeciesCoupling,
    comm: Option<&dyn soil_core::CommBackend>,
    solver: &mut SolverState,
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = coupling.eos.num_species();
    let nc = cfd.u.len();
    let mut fault: CflFault = None;
    let mut scan = CflScan::default();
    let mut faulty_gas = IdealGas::air();
    let mut y_buf = vec![0.0; ns];
    let mut omega_buf = vec![0.0; ns];

    for k in 0..nk {
        let dz = mesh.spacing(2, k);
        for j in 0..nj {
            let dy = mesh.spacing(1, j);
            for i in 0..ni {
                let dx = mesh.spacing(0, i);
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let eps = por.eps[c].clamp(coupling.eps_min, 1.0);
                let u_eps = cfd.u[c];
                let rho_eps = u_eps.rho.max(eps * coupling.rho_min);
                let vx = (u_eps.rho_u / rho_eps).abs();
                let vy = (u_eps.rho_v / rho_eps).abs();
                let vz = (u_eps.rho_w / rho_eps).abs();
                let a = thermo.sound_speed[c];

                let lam_euler = (vx + a) / dx + (vy + a) / dy + (vz + a) / dz;

                let mut finite = true;
                let mut check = |value: f64, quantity| {
                    if !value.is_finite() {
                        finite = false;
                        fault.get_or_insert(([i, j, k], quantity));
                    }
                };
                let mut d_max = [0.0f64; 3];
                let s_v = sp_state.specific_surface_area[c];
                for s in 0..ns {
                    y_buf[s] = sp_state.y[s * nc + c];
                    for (axis, d_ax) in d_max.iter_mut().enumerate() {
                        let d = sp_cfg.effective_diffusivity_axis(
                            s,
                            axis,
                            eps,
                            s_v,
                            thermo.temperature[c],
                            thermo.pressure[c],
                        );
                        check(d, CflQuantity::Diffusivity);
                        *d_ax = d_ax.max(d);
                    }
                }
                let lam_diff = 2.0
                    * (d_max[0] / (dx * dx) + d_max[1] / (dy * dy) + d_max[2] / (dz * dz))
                    / eps;

                let input = ReactionInput {
                    eps,
                    phi: por.phi[c].max(0.0),
                    rho: (rho_eps / eps).max(coupling.rho_min),
                    t_gas: thermo.temperature[c],
                    t_solid: sp_state.temp_solid[c],
                    pressure: thermo.pressure[c],
                    rho_solid: sp_cfg.rho_solid,
                    specific_surface_area: s_v,
                    y_species: &y_buf,
                };
                let rates = sp_cfg.reaction.evaluate(&input, &mut omega_buf);
                check(rates.omega_solid, CflQuantity::ReactionRate);
                let mut lam_rxn = 0.0f64;
                for (s, &w) in omega_buf.iter().enumerate() {
                    check(w, CflQuantity::ReactionRate);
                    if w < 0.0 {
                        let cs = sp_state.rho_eps_y[s * nc + c];
                        if cs > MASS_FLOOR {
                            lam_rxn = lam_rxn.max(-w / cs);
                        }
                    }
                }
                if sp_cfg.update_solid_fraction && rates.omega_solid > 0.0 && por.phi[c] > 1e-12 {
                    lam_rxn = lam_rxn.max(rates.omega_solid / (sp_cfg.rho_solid * por.phi[c]));
                }

                // The mixture state floors hide a non-finite energy or species content.
                let finite = finite
                    && u_eps.rho_e.is_finite()
                    && (0..ns).all(|s| sp_state.rho_eps_y[s * nc + c].is_finite());
                let lambda = if finite {
                    lam_euler + lam_diff + lam_rxn
                } else {
                    f64::NAN
                };
                scan.add(&(u_eps * (1.0 / eps)), a, lambda, false, || {
                    faulty_gas = IdealGas {
                        gamma: thermo.gamma[c],
                        r_gas: thermo.r_mix[c],
                    };
                    mesh.cell_centroid(c)
                });
            }
        }
    }

    if let OnUnusableState::Stop = solver.on_unusable {
        check_species_cfl(fault, comm);
    }
    set_time_step_from_scan(scan, coupling.cfl, &faulty_gas, comm, solver);
}

/// Advance the coupled reacting multi-species Euler + porous species system by one step `dt` (s).
///
/// Returns the step's exact conservative mass and energy budget and accumulates it into `thermo.budget`.
#[allow(clippy::too_many_arguments)]
pub fn step_reacting_multispecies<M: StructuredMesh>(
    mesh: &M,
    cfd: &mut CfdState,
    sp_state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    thermo: &mut MixtureThermodynamicState,
    sp_cfg: &PorousSpeciesConfig,
    coupling: &ReactingMultiSpeciesCoupling,
    dt: f64,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) -> ReactingStepBudget {
    if dt <= 0.0 || !dt.is_finite() {
        return ReactingStepBudget::default();
    }
    let ns = coupling.eos.num_species();
    let nc = mesh.n_cells_total();
    if thermo.n_cells != nc || thermo.n_species != ns {
        thermo.resize(ns, nc);
    }

    thermo.sync_from_state(cfd, sp_state, por, coupling);

    let mut step_budget = ReactingStepBudget::default();
    match coupling.time_integrator {
        ReactingTimeIntegrator::Euler => {
            thermo.u0.copy_from_slice(&cfd.u);
            thermo.c0.copy_from_slice(&sp_state.rho_eps_y);
            thermo.phi0.copy_from_slice(&por.phi);
            let b1 = assemble_coupled_rhs(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                #[cfg(feature = "mpi-routing")]
                comm,
            );
            apply_coupled_stage_update(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                dt,
                [1.0, 0.0, 1.0],
            );
            step_budget.add_weighted(&b1, dt);
            thermo.sync_from_state(cfd, sp_state, por, coupling);
            advance_homogeneous_kinetics(mesh, cfd, sp_state, por, thermo, coupling, dt);
            thermo.sync_from_state(cfd, sp_state, por, coupling);
        }
        ReactingTimeIntegrator::SspRk3 => {
            // Strang splitting: half-step homogeneous kinetics -> SSP-RK3 transport + heterogeneous -> half-step kinetics.
            advance_homogeneous_kinetics(mesh, cfd, sp_state, por, thermo, coupling, 0.5 * dt);
            thermo.sync_from_state(cfd, sp_state, por, coupling);

            thermo.u0.copy_from_slice(&cfd.u);
            thermo.c0.copy_from_slice(&sp_state.rho_eps_y);
            thermo.phi0.copy_from_slice(&por.phi);

            // Stage 1
            let b1 = assemble_coupled_rhs(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                #[cfg(feature = "mpi-routing")]
                comm,
            );
            apply_coupled_stage_update(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                dt,
                [1.0, 0.0, 1.0],
            );
            step_budget.add_weighted(&b1, dt / 6.0);

            // Stage 2
            let b2 = assemble_coupled_rhs(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                #[cfg(feature = "mpi-routing")]
                comm,
            );
            apply_coupled_stage_update(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                dt,
                [0.75, 0.25, 0.25],
            );
            step_budget.add_weighted(&b2, dt / 6.0);

            // Stage 3
            let b3 = assemble_coupled_rhs(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                #[cfg(feature = "mpi-routing")]
                comm,
            );
            apply_coupled_stage_update(
                mesh,
                cfd,
                sp_state,
                por,
                thermo,
                sp_cfg,
                coupling,
                dt,
                [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0],
            );
            step_budget.add_weighted(&b3, (2.0 / 3.0) * dt);

            thermo.sync_from_state(cfd, sp_state, por, coupling);
            advance_homogeneous_kinetics(mesh, cfd, sp_state, por, thermo, coupling, 0.5 * dt);
            thermo.sync_from_state(cfd, sp_state, por, coupling);
        }
    }

    thermo.budget.accumulate(&step_budget);
    step_budget
}

/// Compute total owned gas-phase elemental masses `Σ_c V_c ρ_{e,gas,c}` (kg) for each element in `eos`.
pub fn owned_elemental_gas_masses<M: StructuredMesh>(
    mesh: &M,
    sp_state: &PorousSpeciesState,
    eos: &MultiSpeciesMixtureEos,
) -> Vec<f64> {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let ns = eos.num_species();
    let ne = eos.num_elements();
    let nc = sp_state.n_cells();
    let mut totals = vec![0.0; ne];
    let mut rho_s_eps = vec![0.0; ns];
    let mut elem_cell = vec![0.0; ne];

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vol = mesh.cell_volume(c);
                for s in 0..ns {
                    rho_s_eps[s] = sp_state.rho_eps_y[s * nc + c];
                }
                eos.elemental_densities(&rho_s_eps, &mut elem_cell);
                for e in 0..ne {
                    totals[e] += vol * elem_cell[e];
                }
            }
        }
    }
    totals
}

/// Compute total owned gas + solid elemental masses (kg) for each element in `eos`.
pub fn owned_elemental_total_masses<M: StructuredMesh>(
    mesh: &M,
    sp_state: &PorousSpeciesState,
    por: &PorosityField,
    eos: &MultiSpeciesMixtureEos,
    rho_solid: f64,
    solid_elem_mass_fractions: &[f64],
) -> Vec<f64> {
    let mut totals = owned_elemental_gas_masses(mesh, sp_state, eos);
    assert_eq!(
        solid_elem_mass_fractions.len(),
        totals.len(),
        "solid_elem_mass_fractions length must match eos.num_elements()"
    );
    let m_solid = PorousSpeciesState::owned_total_solid_mass(mesh, por, rho_solid);
    for (tot, &ye) in totals.iter_mut().zip(solid_elem_mass_fractions.iter()) {
        *tot += m_solid * ye;
    }
    totals
}

/// Compute total owned volume-averaged gas energy `Σ_c V_c (ε_c ρ_c E_c)` (J).
pub fn owned_total_gas_energy<M: StructuredMesh>(mesh: &M, cfd: &CfdState) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let mut total = 0.0;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                total += mesh.cell_volume(c) * cfd.u[c].rho_e;
            }
        }
    }
    total
}

/// Setup system initializing [`PorousSpeciesState`] and [`MixtureThermodynamicState`] from `CfdState`.
///
/// # Panics
/// On every rank, if an owned cell with pore space has no gas, also inside an immersed body.
pub fn init_reacting_multispecies_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    sp_cfg: Res<PorousSpeciesConfig>,
    coupling: Res<ReactingMultiSpeciesCoupling>,
    mut sp_state: ResMut<PorousSpeciesState>,
    mut thermo: ResMut<MixtureThermodynamicState>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let nc = mesh.n_cells_total();
    let ns = coupling.eos.num_species();
    assert_eq!(
        sp_cfg.n_species(),
        ns,
        "PorousSpeciesConfig species count must match MultiSpeciesMixtureEos"
    );
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let cfd = reg.expect::<CfdState>("CfdState not registered");
    #[cfg(feature = "mpi-routing")]
    let comm = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm = None;
    check_gas_at_start("ReactingMultiSpeciesPlugin", &*mesh, &cfd, &por, comm);
    sp_state.resize(ns, nc);
    thermo.resize(ns, nc);

    let sum_y: f64 = sp_cfg.initial_y.iter().copied().sum();
    for c in 0..nc {
        let rho_eps = cfd.u[c].rho.max(por.eps[c].max(coupling.eps_min) * coupling.rho_min);
        for (s, &ys) in sp_cfg.initial_y.iter().enumerate() {
            let yn = ys / sum_y;
            sp_state.y[s * nc + c] = yn;
            sp_state.rho_eps_y[s * nc + c] = rho_eps * yn;
        }
        sp_state.temp_solid[c] = 300.0;
    }
    thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);
    for c in 0..nc {
        sp_state.temp_solid[c] = thermo.temperature[c];
    }
}

/// `MeshScheduleSet::Setup` system computing the coupled reacting multi-species CFL timestep.
///
/// # Panics
/// On every rank, if an owned cell has a non-finite or non-positive state, unless
/// `cfd_solver::record_unusable_states` was called.
#[allow(clippy::too_many_arguments)]
pub fn reacting_multispecies_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    sp_cfg: Res<PorousSpeciesConfig>,
    coupling: Res<ReactingMultiSpeciesCoupling>,
    sp_state: Res<PorousSpeciesState>,
    thermo: Res<MixtureThermodynamicState>,
    mut sstate: ResMut<SolverState>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let cfd = reg.expect::<CfdState>("CfdState not registered");
    #[cfg(feature = "mpi-routing")]
    let comm_ref = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm_ref = None;
    set_reacting_time_step(
        &*mesh, &cfd, &sp_state, &por, &thermo, &sp_cfg, &coupling, comm_ref, &mut sstate,
    );
}

/// `MeshScheduleSet::Update` system advancing the coupled reacting multi-species solver by `SolverState::dt`.
#[allow(clippy::too_many_arguments)]
pub fn reacting_multispecies_step_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    sp_cfg: Res<PorousSpeciesConfig>,
    coupling: Res<ReactingMultiSpeciesCoupling>,
    mut sp_state: ResMut<PorousSpeciesState>,
    mut thermo: ResMut<MixtureThermodynamicState>,
    mut sstate: ResMut<SolverState>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
    let mut cfd = reg.expect_mut::<CfdState>("CfdState not registered");
    let dt = sstate.dt;
    if dt.is_finite() && dt > 0.0 {
        step_reacting_multispecies(
            &*mesh,
            &mut cfd,
            &mut sp_state,
            &mut por,
            &mut thermo,
            &sp_cfg,
            &coupling,
            dt,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref().map(|c| c.0.as_ref()),
        );
        sstate.time += dt;
        sstate.step += 1;
    }
}

/// Plugin wiring [`ReactingMultiSpeciesCoupling`] into a `grass_app::App` for volume-averaged
/// compressible reacting multi-species flow with heterogeneous porous reactions.
///
/// The transport does not treat immersed bodies as walls: species pass through them.
/// The set-up panics on every rank if a cell with pore space has no gas, also inside a body.
pub struct ReactingMultiSpeciesPlugin<M: StructuredMesh = UniformMesh> {
    /// Porous species transport and heterogeneous reaction configuration.
    pub species_config: PorousSpeciesConfig,
    /// Multi-species EOS, homogeneous reaction network, and compressible coupling configuration.
    pub coupling: ReactingMultiSpeciesCoupling,
    _marker: PhantomData<fn() -> M>,
}

impl<M: StructuredMesh> ReactingMultiSpeciesPlugin<M> {
    /// Construct the opt-in coupled reacting multi-species plugin.
    pub fn new(
        species_config: PorousSpeciesConfig,
        coupling: ReactingMultiSpeciesCoupling,
    ) -> Self {
        assert_eq!(
            species_config.n_species(),
            coupling.eos.num_species(),
            "species_config species count must match coupling.eos"
        );
        Self {
            species_config,
            coupling,
            _marker: PhantomData,
        }
    }
}

impl<M: StructuredMesh> Plugin for ReactingMultiSpeciesPlugin<M> {
    fn provides(&self) -> Vec<&str> {
        vec!["reacting_multispecies", "porous_species"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(self.species_config.clone());
        app.add_resource(self.coupling.clone());
        app.add_resource(PorousSpeciesState::default());
        app.add_resource(MixtureThermodynamicState::default());
        app.add_resource(SolverState::default());
        app.add_setup_system(
            init_reacting_multispecies_system::<M>,
            grass_app::ScheduleSetupSet::PostSetup,
        );
        app.add_update_system(
            reacting_multispecies_cfl_system::<M>,
            MeshScheduleSet::Setup,
        );
        app.add_update_system(
            reacting_multispecies_step_system::<M>,
            MeshScheduleSet::Update,
        );
    }
}
