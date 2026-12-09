//! Quasi-steady and dual-time sub-cycled porous-flow advance driver for
//! coupled peridynamics ↔ compressible CFD simulations.
//!
//! ## Motivation: acoustic-vs-solid timescale disparity
//!
//! In volume-fraction porous-flow coupling, the explicit compressible Euler
//! solver is restricted by the acoustic CFL timestep
//! `Δt_acoustic ~ CFL · Δx / (|u| + c)`, whereas macroscopic solid evolution
//! timesteps `Δt_solid` (thermal conduction, quasi-static deformation, or slow
//! source evolution) can be `10²–10⁴+` times larger (`Δt_solid >> Δt_acoustic`).
//!
//! This module provides a generic, application-neutral advance driver that
//! evolves the porous gas state across a macroscopic solid timestep `Δt_solid`
//! while holding solid porosity, geometry, temperature, and point sources
//! fixed:
//!
//! - [`PorousFlowAdvanceMode::QuasiSteady`]: marches the volume-averaged
//!   compressible gas equations in pseudo-time `τ` until the discrete residual
//!   `R(U_ε) = 0` and dimensionless state change fall below user tolerances,
//!   then synchronizes the CFD physical clock by `Δt_solid`.
//! - [`PorousFlowAdvanceMode::DualTime`]: Jameson (1991) dual-time stepping
//!   with BDF1 or variable-step BDF2 physical-time discretization over
//!   `Δt_solid`,
//!
//!   ```text
//!     ∂U_ε/∂τ = R(U_ε) - (α_0 U_ε + α_1 U_ε^n + α_2 U_ε^{n-1}) / Δt_solid,
//!   ```
//!
//!   with optional Melson–Sanetrik–Atkins (1993) point-implicit diagonal
//!   scaling `1 / (1 + α_0 Δτ / Δt_solid)` for unconditional pseudo-time
//!   stability across arbitrary `Δt_solid / Δτ`. As `Δt_solid >> τ_acoustic`,
//!   dual-time stepping smoothly recovers exact quasi-steady equilibrium; as
//!   `Δt_solid` is refined, it recovers time-accurate transient trajectories.
//!
//! ## Convergence: residual test and opt-in physical criterion
//!
//! By default a `QuasiSteady` advance stops when the normalised L2 residual
//! and per-step state change meet the [`QuasiSteadyConfig`] tolerances. That
//! test is normalised, so it can be met far from steady state: a slow
//! reservoir-filling mode has a small per-cell residual while mass is still
//! accumulating, and a cold first macro step can stop before a pressure
//! difference has formed. Registering [`QuasiSteadyPhysicalConvergence`] on
//! the CFD App adds physical checks (steady up/downstream mass-flux balance,
//! steady pressure spread, and a first-step `Δp ≈ 0` refusal). The report
//! records where the residual test alone would have stopped
//! ([`QuasiSteadyReport::residual_criterion_met_at`]) and how often the
//! physical criterion refused, and flags any step that used more than half of
//! `max_substeps` ([`QuasiSteadyReport::headroom_exceeded`]).
//!
//! ## GPU-aware memory layout
//!
//! All scratch and physical-time history buffers live in
//! [`QuasiSteadySoaBuffers`] as flat Structure-of-Arrays (SoA) `Vec<f64>`
//! columns (`prev_*`, `u_n_*`, `u_nm1_*`). Once sized to the mesh on the first
//! advance, subsequent pseudo-time iterations and macroscopic solid steps
//! perform **zero heap allocations** and use **no `f64` atomics**.

use std::any::TypeId;
use std::fmt;
use std::marker::PhantomData;

use cfd_boundary::BoundaryRegistry;
use cfd_eos::{Eos, EosResource};
use cfd_riemann::RiemannFlux;
use cfd_solver::{
    RiemannFluxResource, RkStage, SolverConfig, SolverState, TimeIntegratorResource,
};
use cfd_state::{CfdState, ConsVar};
use field_core::{
    BoundarySide, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use grass_multi::{tick_n_times, MultiAppExt, SubApps};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource, SendRecvOp};

use crate::deposit::{
    deposit_solid_fraction_global, DepositionStats, GlobalUniformGrid, PeriPointSet,
    PorosityConfig, PorosityField,
};
#[cfg(not(feature = "mpi-routing"))]
use crate::drag::darcy_forchheimer_source_system;
use crate::drag::{
    DragConfig, DragPrecondLaw, InterphaseForceField, PointPermeability,
};
use crate::euler_porous::IntrinsicLimiter;
#[cfg(not(feature = "mpi-routing"))]
use crate::heat::compute_heat_exchange_system;
use crate::heat::{
    cfd_energy_source_system, export_peri_points_thermal, import_heat_exchange,
    CfdEnergySourceField, HeatExchangeConfig, HeatTransferCorrelation, InterphaseHeatTransfer,
    PeriPointThermal,
};
use crate::interp::InterpolatedGasField;
use crate::mpi_util::CommHandle;
use crate::redeposit::rescale_conserved_preserve_intrinsic;
#[cfg(feature = "mpi-routing")]
use crate::seam::{
    compute_heat_exchange_mpi_system, darcy_forchheimer_source_mpi_system, sync_mpi_thermal_system,
    MpiCouplingBuffers,
};
use crate::seam::{
    deposit_points_system, export_peri_points, import_gas_state, import_interphase_forces,
    inspect_subapp_resource, interpolate_gas_system, CfdNs, CouplePhase, PeriNs, PeriSolidFraction,
    PorosityRateTracker,
};

// ─── Configuration & mode types ──────────────────────────────────────────────

/// Physical-time backward-difference order used by [`PorousFlowAdvanceMode::DualTime`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DualTimeOrder {
    /// First-order backward Euler (`α_0 = 1, α_1 = -1, α_2 = 0`).
    Bdf1,
    /// Second-order variable-step backward difference (automatically uses
    /// `Bdf1` on the first macroscopic step before `U^{n-1}` is populated).
    #[default]
    Bdf2,
}

/// Time-advance strategy for relaxing the porous gas state over a macroscopic
/// solid timestep `dt_solid`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PorousFlowAdvanceMode {
    /// Relax directly to quasi-steady equilibrium (`R(U_ε) = 0`) at fixed
    /// solid porosity, geometry, temperature, and point sources.
    #[default]
    QuasiSteady,
    /// Jameson (1991) dual-time stepping with BDF1/BDF2 physical-time
    /// derivative over `dt_solid`, marched to pseudo-steady state in
    /// pseudo-time `τ`.
    DualTime {
        /// Physical-time BDF order (`Bdf1` or `Bdf2`).
        order: DualTimeOrder,
        /// Apply Melson–Sanetrik–Atkins (1993) point-implicit diagonal scaling
        /// `1 / (1 + α_0 Δτ / Δt_solid)` in `MeshScheduleSet::PreUpdate` for
        /// unconditional pseudo-time stability at any `dt_solid / dt_acoustic`.
        point_implicit_scale: bool,
    },
}

/// Configuration for Weiss–Smith (1995) low-Mach pseudo-time preconditioning,
/// optional cell-local pseudo-time stepping, and optional Anderson acceleration.
///
/// Preconditioning scales the pseudo-time acoustic wave speeds from `O(c)` down
/// to `O(U_r)` where `U_r = min(c, max(|u|, min_velocity, min_mach * c))`, and
/// matrix-free Anderson acceleration (Walker & Ni 2011) accelerates both
/// convective flushing and porous pressure diffusion, cutting cold-start
/// low-Mach relaxation from `O(10⁴)` to `O(10²)` pseudo-steps while leaving
/// the discrete steady-state residual `R(U_ε) = 0` unchanged.
#[derive(Clone, Copy, Debug)]
pub struct WeissSmithPrecondConfig {
    /// Minimum cutoff Mach number `M_cut ∈ (0, 1]` used to bound the
    /// preconditioning reference velocity `U_r = min(c, max(|u|, M_cut * c))`
    /// near stagnation points (default `0.05`).
    pub min_mach: f64,
    /// Optional physical velocity floor [m/s] included in `U_r` (default `0.0`).
    pub min_velocity: f64,
    /// Optional pseudo-time CFL override. When `None`, uses `SolverConfig.cfl`
    /// (default `Some(1.0)` for TVD-RK3 pseudo-time marching).
    pub cfl_pseudo: Option<f64>,
    /// When `true`, scale each cell's RHS by `Δτ_c / Δτ_global` (capped by
    /// `max_local_dt_ratio`) using an allocation-free SoA column so stretched
    /// or non-uniform-speed meshes advance at their local preconditioned CFL
    /// limit.
    pub local_time_stepping: bool,
    /// Upper bound on `Δτ_c / Δτ_global` when `local_time_stepping` is `true`
    /// (default `4.0`).
    pub max_local_dt_ratio: f64,
    /// History depth `m` (`0..=8`) for allocation-free SoA Type-II Anderson
    /// acceleration applied every `anderson_interval` pseudo-steps (`0`
    /// disables Anderson acceleration; default `8`).
    pub anderson_depth: usize,
    /// Number of pseudo-time steps between Anderson acceleration updates
    /// (default `10`).
    pub anderson_interval: usize,
    /// Relative Tikhonov regularization for the `m × m` Anderson normal
    /// equations (default `1e-10`).
    pub anderson_reg: f64,
    /// When `true`, include a cell-local viscous and Darcy-stiffness Peclet
    /// cutoff in `β²` (`U_r = min(c, max(|u|, U_min, M_cut c, μ/(ρ h), c St_D/(1 + St_D)))`)
    /// so low-pressure, low-Mach porous flows do not over-damp Darcy pressure
    /// diffusion or viscous cell-Peclet modes (default `false`).
    pub darcy_peclet_cutoff: bool,
    /// Target implicit Darcy pressure-diffusion CFL number for the optional
    /// ADI / tridiagonal pressure-diffusion residual smoother in `PreUpdate`
    /// (`0.0` disables the smoother; typical values `10.0..=200.0` for
    /// low-pressure, low-Mach stiff Darcy porous flows; default `0.0`).
    pub darcy_pressure_smoother_cfl: f64,
    /// Upper bound on the per-cell pressure-diffusion timestep amplification
    /// factor `η_c >= 1.0` used by the tridiagonal pressure-diffusion smoother
    /// (default `100.0`).
    pub darcy_pressure_smoother_max_eta: f64,
    /// When `true`, [`weiss_smith_preconditioned_flux_normal`] uses
    /// the full Weiss–Smith preconditioned acoustic wave speeds
    /// `u'_n ± c'` (Luo, Baum & Löhner 2005) for `s_l`, `s_r`, the contact
    /// speed `s_star`, and the star pressure `p_star`, so the mass-flux
    /// pressure dissipation scales as `Δp / (ρ β c)` and the momentum
    /// velocity-jump dissipation as `ρ β c Δu`, consistently with the
    /// preconditioned pseudo-time operator `P⁻¹ = M Γ⁻¹`. When `false`
    /// (default, bit-identical to the earlier behavior), only `p_star` is
    /// β-scaled with physical wave speeds (the Fleischmann-style HLLC-LM form,
    /// [`weiss_smith_pstar_only_flux_normal`]).
    ///
    /// Opt-in: the full form is validated with a moderate cutoff
    /// (`min_mach = 0.5`) on low-Mach `SubsonicInflow` porous channels at
    /// `p_out = 334..10000 Pa`. Inside `VolumeAveragedMusclPlugin` the face
    /// `β²` is floored by the halo-exchanged cell `β²` used in `P⁻¹`, each
    /// cell's pseudo-time step is taken at its neighbor face `β²`, and
    /// physical boundary faces keep the `p_star`-only form; this removes the
    /// `inf` blow-up at small cutoffs, but at `min_mach <= 0.2` the full form
    /// can still settle into a non-physical odd-even state (density collapse
    /// at `min_mach = 1e-3`, `p_out = 1000..3000 Pa`), so do not enable it
    /// with small cutoffs.
    pub preconditioned_flux_wave_speeds: bool,
    /// Optional MPI-invariant cell-to-cell bound on the local pseudo-time
    /// scale `Δτ_c / Δτ_global` when `local_time_stepping` is `true`: after the
    /// `max_local_dt_ratio` clamp, each owned cell is limited to
    /// `max(1, ratio * min(neighbor scales))`, one Jacobi pass reading the
    /// clamped-but-unbounded, halo-exchanged neighbor scales (so the result is
    /// independent of face order and MPI decomposition). Values `<= 1.0` disable the bound (default `0.0`).
    /// Use together with a larger `max_local_dt_ratio` (e.g. `16..=64`) so
    /// pure-gas cells march at their local preconditioned CFL limit without
    /// abrupt pseudo-time jumps next to stiff porous cells.
    pub max_local_dt_neighbor_ratio: f64,
    /// When `true` (and `darcy_peclet_cutoff` is `true`), floor `β²` of every
    /// pure-gas cell (no deposited / law Darcy coefficient, `γ_cell == 0`) by
    /// the largest Darcy-Peclet `β_Darcy²` of any porous cell (one MPI
    /// max-reduction, so the result is decomposition-invariant).
    ///
    /// Why: a pure-gas plenum upstream of a stiff Darcy slab must fill (its
    /// pressure must rise by the Darcy drop) before the flow can settle. Under
    /// `P⁻¹` its pressure moves at `β_gas² c²` per unit pseudo-time, so with a
    /// small cutoff (`β_gas² ~ M_cut²`) the filling mode relaxes in pseudo-time
    /// `∝ 1/β_gas²`, orders of magnitude slower than the slab's own Darcy
    /// pressure diffusion, and no flux form or LTS ratio removes it. Carrying
    /// the slab's Darcy-Peclet `β²` into the gas makes the plenum's pressure
    /// respond on the slab's pseudo-timescale. `β²` only scales the
    /// pseudo-time operator `P⁻¹` and the local pseudo-time step (the
    /// default `p_star`-only flux does not read it), so the discrete steady
    /// state `R(U) = 0` is unchanged. Default `false` (bit-identical to the
    /// earlier behavior).
    pub darcy_beta_gas_carry: bool,
    /// Relaxation factor `ω ∈ [0, 1]` of the global plenum pressure correction
    /// (`0.0` disables it, the default; requires `darcy_peclet_cutoff`).
    ///
    /// The *plenum* is the set of pure-gas cells (`γ_cell == 0`) that are not
    /// connected through pure gas to a physical boundary side whose
    /// registered condition prescribes pressure (an outlet, outflow, far
    /// field or pressure condition; see `BoundaryCondition::name`); it is labelled by an
    /// MPI-invariant flood fill at the first RK stage of every
    /// [`advance_porous_flow_quasi_steady`] call.
    ///
    /// The correction is a one-unknown Galerkin (two-level) Newton step on
    /// the raw (unpreconditioned) mass balance, with the coarse basis
    /// function `w` = the series Darcy path potential from the plenum to the
    /// pinned gas (`w = 1` on the plenum, the harmonic `φ` of
    /// [`solve_plenum_path_conductance`] on porous cells, `0` elsewhere):
    /// the restricted imbalance `Ṁ_w = Σ_c w_c V_c R_ρ,c` is all-reduced, the
    /// coarse operator is `wᵀ A w = G` (the series path conductance), and
    /// every cell with `w_c > 0` receives the isentropic pressure-subspace
    /// increment `w_c δp`, `δp = ω Ṁ_w / G` (capped at `±20 %` of the cell
    /// pressure) on top of its preconditioned residual. The cadence is set
    /// by [`Self::plenum_correction_interval`].
    ///
    /// Why: a plenum upstream of a stiff Darcy slab is an RC filling mode with
    /// time constant `C R` (gas capacitance `V / c²`, slab resistance), and an
    /// explicit pseudo-time march needs `O(C R c / h)` steps for it however
    /// `β` is chosen (measured: 0/4 macro steps in 180 000 substeps at
    /// `p_out = 1000-10000 Pa` with `M_cut = 1e-3`). `G` is the correct
    /// Newton denominator only if the whole slab profile moves with the
    /// plenum; raising the plenum alone against the path `G` overshoots
    /// (the slab outflow lags), and against the half-cell conductance of the
    /// smeared slab-edge cell (`≈ 340×` the path `G` on the 10 kPa channel)
    /// the step is orders of magnitude too small. `Ṁ_w = 0` at a steady
    /// state, so the discrete fixed point `R(U) = 0` is unchanged.
    ///
    /// Measured stability (1-D channel, `M_cut = 1e-3`, 2026-12-09): stable
    /// for `ω ∈ [0.05, 1]` at `p_out = 10 kPa` and `ω = 0.5` at 3 kPa; not
    /// yet stable at `p_out <= 1000 Pa` (use
    /// [`Self::plenum_half_cell_step`] there). Without
    /// [`Self::darcy_beta_gas_carry`] the path step alone takes the 10 kPa
    /// channel from 0/4 (no correction) to 4/4 at `ω = 0.05`,
    /// `plenum_correction_interval >= 20`. Per-stage steps or `ω >= 0.2`
    /// oscillate there, so [`Self::assert_plenum_correction_stable`] rejects
    /// them (measured on the Macs, 2026-12-09).
    pub plenum_pressure_correction: f64,
    /// Cadence of the plenum correction (only read when
    /// `plenum_pressure_correction > 0`).
    ///
    /// `0` (default): `δp = ω Ṁ_w / G` from the instantaneous `Ṁ_w` on every
    /// RK stage. `K > 0`: `Ṁ_w` is averaged over the first RK stages of `K`
    /// pseudo-time substeps and `δp` is applied once, held over the RK
    /// stages of every `K`-th substep (filters the acoustic transients of
    /// the instantaneous `Ṁ_w`).
    pub plenum_correction_interval: usize,
    /// Ablation only (default `false`): use the earlier plenum-only step
    /// (`w = 1` on the plenum, `0` elsewhere) with the plenum / porous
    /// interface half-cell conductance `Σ_f ρ_b ε_b² / γ_b · |A_f| / d_fb` as
    /// `G`, instead of the path profile and path conductance. Kept so the
    /// two can be compared with the same command.
    pub plenum_half_cell_step: bool,
}

/// Largest plenum relaxation `ω` accepted without
/// [`WeissSmithPrecondConfig::darcy_beta_gas_carry`] (see
/// [`WeissSmithPrecondConfig::assert_plenum_correction_stable`]).
pub const PLENUM_NO_CARRY_MAX_OMEGA: f64 = 0.05;
/// Smallest plenum correction window `K` accepted without
/// [`WeissSmithPrecondConfig::darcy_beta_gas_carry`].
pub const PLENUM_NO_CARRY_MIN_INTERVAL: usize = 20;

impl WeissSmithPrecondConfig {
    /// Reject a plenum correction configuration that is measured to be
    /// unstable: `plenum_pressure_correction > 0` without
    /// `darcy_beta_gas_carry` needs `ω <= PLENUM_NO_CARRY_MAX_OMEGA` (0.05)
    /// and a windowed step `plenum_correction_interval >=
    /// PLENUM_NO_CARRY_MIN_INTERVAL` (20).
    ///
    /// Why: without the carry the plenum gas keeps `β² ≈ M_cut²`, so its
    /// pseudo-acoustic speed `β c` is of the order of the flow speed and the
    /// plenum sloshes on a pseudo-timescale comparable to the whole substep
    /// budget. A per-stage step (`K = 0`) or a large `ω` feeds that sloshing
    /// back through the instantaneous `Ṁ_w` and the plenum pressure
    /// oscillates by several kPa (measured on the 10 kPa channel, 2026-12-09:
    /// 0/4 for `ω ∈ {0.2, 0.5}` at `K ∈ {0, 20, 200, 1000}` and for
    /// `ω = 0.05, K = 0`; 4/4 for `ω = 0.05, K ∈ {20, 200, 1000}`).
    ///
    /// # Panics
    /// If the plenum correction is enabled outside that envelope.
    pub fn assert_plenum_correction_stable(&self) {
        let omega = self.plenum_pressure_correction;
        if omega > 0.0 && self.darcy_peclet_cutoff && !self.darcy_beta_gas_carry {
            assert!(
                omega <= PLENUM_NO_CARRY_MAX_OMEGA
                    && self.plenum_correction_interval >= PLENUM_NO_CARRY_MIN_INTERVAL,
                "WeissSmithPrecondConfig: plenum_pressure_correction = {omega} with \
                 plenum_correction_interval = {} and darcy_beta_gas_carry = false is \
                 unstable; without the carry use omega <= {PLENUM_NO_CARRY_MAX_OMEGA} and \
                 plenum_correction_interval >= {PLENUM_NO_CARRY_MIN_INTERVAL}, or enable \
                 darcy_beta_gas_carry",
                self.plenum_correction_interval
            );
        }
    }
}

impl Default for WeissSmithPrecondConfig {
    fn default() -> Self {
        Self {
            min_mach: 0.05,
            min_velocity: 0.0,
            cfl_pseudo: Some(1.0),
            local_time_stepping: true,
            max_local_dt_ratio: 4.0,
            anderson_depth: 8,
            anderson_interval: 10,
            anderson_reg: 1e-10,
            darcy_peclet_cutoff: false,
            darcy_pressure_smoother_cfl: 0.0,
            darcy_pressure_smoother_max_eta: 100.0,
            preconditioned_flux_wave_speeds: false,
            max_local_dt_neighbor_ratio: 0.0,
            darcy_beta_gas_carry: false,
            plenum_pressure_correction: 0.0,
            plenum_correction_interval: 0,
            plenum_half_cell_step: false,
        }
    }
}

/// Pseudo-time convergence acceleration strategy for [`QuasiSteadyConfig`].
#[derive(Clone, Copy, Debug, Default)]
pub enum LowMachPrecond {
    /// Unpreconditioned global acoustic CFL pseudo-time marching.
    #[default]
    None,
    /// Weiss–Smith (1995) low-Mach preconditioning with optional cell-local
    /// pseudo-time stepping.
    WeissSmith(WeissSmithPrecondConfig),
}

/// Configuration for the quasi-steady / dual-time porous-flow advance driver.
#[derive(Clone, Copy, Debug)]
pub struct QuasiSteadyConfig {
    /// Advance mode (`QuasiSteady` or `DualTime`).
    pub mode: PorousFlowAdvanceMode,
    /// Pseudo-time low-Mach preconditioning / local pseudo-time stepping.
    pub preconditioning: LowMachPrecond,
    /// Hard safety cap on pseudo-time steps per macroscopic solid step.
    pub max_substeps: usize,
    /// Minimum pseudo-time steps before convergence may be declared.
    pub min_substeps: usize,
    /// Number of pseudo-time steps between convergence-norm evaluations.
    pub check_interval: usize,
    /// Number of consecutive passing checks required to declare convergence.
    pub consecutive_checks: usize,
    /// Relative L2 PDE residual reduction target (`||R*||_k / ||R*||_0 <= tol`).
    pub rel_residual_tol: f64,
    /// Absolute dimensionless L2 PDE residual target (`||R*||_k / scale <= tol`).
    /// Allows immediate convergence when warm-started near equilibrium.
    pub abs_residual_tol: f64,
    /// Dimensionless per-step L2 state-change tolerance
    /// (`||U^k - U^{k-m}|| / (m * scale) <= tol`).
    pub state_change_tol: f64,
    /// When `true` (default), advance `SolverState.time` to
    /// `t_start + dt_solid` after relaxation so CFD and solid clocks remain
    /// synchronized.
    pub sync_physical_clock: bool,
    /// When `true` (default), hold `PorosityField.deps_dt = 0.0` during
    /// fixed-solid pseudo-time relaxation so pseudo-time ticks do not inject
    /// spurious compaction work.
    pub zero_porosity_rate: bool,
}

impl Default for QuasiSteadyConfig {
    fn default() -> Self {
        Self {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: LowMachPrecond::None,
            max_substeps: 20_000,
            min_substeps: 4,
            check_interval: 10,
            consecutive_checks: 2,
            rel_residual_tol: 1e-5,
            abs_residual_tol: 1e-8,
            state_change_tol: 1e-6,
            sync_physical_clock: true,
            zero_porosity_rate: true,
        }
    }
}

// ─── Physical convergence criterion (opt-in CFD-App resource) ───────────────

/// Through-flow part of [`QuasiSteadyPhysicalConvergence`]: the integrated
/// axial mass flux entering the control volume at `spec.i_up` must match the
/// flux leaving at `spec.i_dn`, and both must have stopped changing.
///
/// Choose the two sampling planes so the control volume encloses every gas
/// reservoir that can fill or drain (for example one cell inside the inlet
/// and one cell inside the outlet). A reservoir outside the control volume can
/// fill slowly while the fluxes through the control volume already agree.
///
/// When the CFD App carries [`RiemannFluxResource`] and [`IntrinsicLimiter`]
/// (registered by [`crate::euler_porous::VolumeAveragedMusclPlugin`]) the
/// fluxes are the solver's own MUSCL + Riemann face fluxes at faces
/// `i_up - 1/2` and `i_dn - 1/2`, so the mismatch equals the rate of change of
/// the control-volume mass and vanishes at the discrete steady state. Use
/// `i_up >= 2` and `i_dn <= n - 2` so the face stencils stay inside the
/// domain. Otherwise the cell-centred physical fluxes `ε ρ u_n` on planes
/// `i_up` and `i_dn` are used; these differ from the face fluxes by the
/// discretisation error, so a steady state can show a small residual mismatch.
/// Fluxes are all-reduced over ranks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThroughFlowCriterion {
    /// Control volume whose upstream/downstream planes are sampled.
    pub spec: OpenChannelCvSpec,
    /// Upper bound on [`OpenChannelCvFluxes::steady_mass_rel_imbalance`],
    /// `|F_dn - F_up| / max(|F_up|, |F_dn|)`.
    pub mass_imbalance_tol: f64,
    /// Upper bound on the change of the fluxes between two consecutive
    /// convergence checks, `(|ΔF_up| + |ΔF_dn|) / max(|F_up|, |F_dn|)`.
    pub flux_steadiness_tol: f64,
    /// Absolute floor (kg/s) on the flux scale `max(|F_up|, |F_dn|)` used by
    /// both relative measures. `0.0` (default) means purely relative; set it
    /// to a small fraction of the expected through-flow when a state with no
    /// flow at all must be accepted, otherwise round-off fluxes of a gas at
    /// rest make the relative mismatch `O(1)`.
    pub flux_floor: f64,
}

impl ThroughFlowCriterion {
    /// Through-flow criterion on `spec` with the default tolerances
    /// (`mass_imbalance_tol = 1e-3`, `flux_steadiness_tol = 1e-4`).
    pub fn new(spec: OpenChannelCvSpec) -> Self {
        Self {
            spec,
            mass_imbalance_tol: 1.0e-3,
            flux_steadiness_tol: 1.0e-4,
            flux_floor: 0.0,
        }
    }
}

/// Physical convergence criterion for [`PorousFlowAdvanceMode::QuasiSteady`].
///
/// Register this as a resource on the CFD App to make the quasi-steady driver
/// require physical steadiness in addition to the normalised residual and
/// state-change tolerances of [`QuasiSteadyConfig`]. The residual test alone
/// can be met far from steady state: a slow reservoir-filling mode has a small
/// per-cell residual and a small per-step state change while mass is still
/// accumulating, and on a cold first macro step the test can pass before any
/// pressure difference has formed. Each enabled check below must hold at the
/// same convergence check as the residual test, for `consecutive_checks`
/// checks in a row:
///
/// - `through_flow`: up/downstream mass-flux mismatch below a tolerance and
///   steady between checks ([`ThroughFlowCriterion`]).
/// - `dp_change_tol`: the global intrinsic pressure spread
///   `Δp = p_max - p_min` changes by at most
///   `dp_change_tol · max(Δp, 1e-9 · p_max)` between consecutive checks (the
///   floor keeps round-off in a gas at rest from failing the check).
/// - `first_step_min_rel_dp`: on the first macro step advanced with these
///   buffers, convergence is refused while `Δp / p_max` is below this value.
///
/// With the resource absent the driver behaves exactly as before. The checks
/// are opt-in because a problem without through-flow (a closed box relaxing to
/// rest, for instance) has `Δp ≈ 0` and no flux at its true steady state. They
/// apply only in `QuasiSteady` mode: a `DualTime` physical step is a transient
/// in which the flux mismatch is legitimately non-zero.
///
/// The first-step detection uses [`QuasiSteadySoaBuffers::macro_steps_completed`];
/// without [`QuasiSteadyAdvancePlugin`] every advance is treated as a first step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuasiSteadyPhysicalConvergence {
    /// Up/downstream mass-flux mismatch criterion.
    pub through_flow: Option<ThroughFlowCriterion>,
    /// Relative tolerance on the change of the pressure spread between checks.
    pub dp_change_tol: Option<f64>,
    /// Minimum `Δp / p_max` before convergence may be declared on the first
    /// macro step.
    pub first_step_min_rel_dp: Option<f64>,
}

impl QuasiSteadyPhysicalConvergence {
    /// All three checks for a through-flow problem: [`ThroughFlowCriterion::new`]
    /// on `spec`, `dp_change_tol = 1e-4` and `first_step_min_rel_dp = 1e-6`.
    /// For an `n`-cell axis, `OpenChannelCvSpec::new(axis, 2, n - 2)` encloses
    /// everything but the two cells next to each boundary.
    pub fn through_flow(spec: OpenChannelCvSpec) -> Self {
        Self {
            through_flow: Some(ThroughFlowCriterion::new(spec)),
            dp_change_tol: Some(1.0e-4),
            first_step_min_rel_dp: Some(1.0e-6),
        }
    }

    /// A criterion with every check disabled (equivalent to not registering it).
    pub fn disabled() -> Self {
        Self {
            through_flow: None,
            dp_change_tol: None,
            first_step_min_rel_dp: None,
        }
    }

    fn any_enabled(&self) -> bool {
        self.through_flow.is_some()
            || self.dp_change_tol.is_some()
            || self.first_step_min_rel_dp.is_some()
    }
}

/// Global intrinsic pressure extrema `(p_min, p_max)` over owned cells.
fn local_pressure_extrema<M: FvMesh>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &dyn Eos,
) -> (f64, f64) {
    let mut p_min = f64::INFINITY;
    let mut p_max = f64::NEG_INFINITY;
    for (c, &u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0);
        if !(eps.is_finite() && eps > 0.0) {
            continue;
        }
        let p = eos.pressure(&(u_c * (1.0 / eps)));
        if p.is_finite() {
            p_min = p_min.min(p);
            p_max = p_max.max(p);
        }
    }
    (p_min, p_max)
}

/// Values of the physical criterion measured at one convergence check.
#[derive(Clone, Copy, Debug)]
struct PhysicalSample {
    mass_flux_up: f64,
    mass_flux_dn: f64,
    dp: f64,
    p_max: f64,
}

// ─── Weiss–Smith (1995) low-Mach preconditioning math ────────────────────────

/// Compute the Weiss–Smith preconditioning parameter `β² = (U_r / c)² ∈ (0, 1]`
/// from squared velocity magnitude `speed_sq`, sound speed `c`, and `cfg`.
#[inline]
pub fn weiss_smith_beta_sq(speed_sq: f64, c: f64, cfg: &WeissSmithPrecondConfig) -> f64 {
    let c_safe = c.max(1e-12);
    let m_cut = cfg.min_mach.clamp(1e-4, 1.0);
    let u_mag = speed_sq.max(0.0).sqrt();
    let u_r = u_mag
        .max(cfg.min_velocity.max(0.0))
        .max(m_cut * c_safe)
        .min(c_safe);
    let beta = (u_r / c_safe).clamp(1e-4, 1.0);
    beta * beta
}

/// Compute the Weiss–Smith preconditioning parameter `β² = (U_r / c)² ∈ (0, 1]`
/// augmented with the cell-local viscous and Darcy-stiffness Peclet cutoff
/// (Venkateswaran & Merkle 1999; Darcy-damped acoustic dispersion).
///
/// - Viscous diffusion speed `u_visc = μ / (ρ h)` prevents under-damping cell
///   viscous modes at low pressure (`p ~ 10²–10³ Pa`).
/// - Darcy-diffusion Peclet cutoff `β_Darcy = St_D / (1 + St_D²)` with
///   `St_D = γ_cell h / (ε ρ c)` vanishes in pure gas (`St_D -> 0`), peaks at
///   critical damping (`St_D = 1`), and asymptotically equals the exact Darcy
///   pressure-diffusion Mach number `D_p / (c h) = 1 / St_D` for stiff porous
///   cells (`St_D >> 1`), preserving large low-Mach pseudo-timesteps while
///   stabilizing Darcy pressure diffusion.
///
/// Reduces identically to [`weiss_smith_beta_sq`] when `cfg.darcy_peclet_cutoff`
/// is `false` or when `mu <= 0` and `gamma_cell <= 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn weiss_smith_beta_sq_darcy_viscous(
    speed_sq: f64,
    c: f64,
    rho_intr: f64,
    eps: f64,
    h_cell: f64,
    mu: f64,
    gamma_cell: f64,
    cfg: &WeissSmithPrecondConfig,
) -> f64 {
    if !cfg.darcy_peclet_cutoff {
        return weiss_smith_beta_sq(speed_sq, c, cfg);
    }
    let c_safe = c.max(1e-12);
    let m_cut = cfg.min_mach.clamp(1e-4, 1.0);
    let u_mag = speed_sq.max(0.0).sqrt();
    let h_safe = h_cell.max(1e-30);
    let rho_safe = rho_intr.max(1e-30);
    let eps_safe = eps.max(1e-12);

    let u_visc = if mu > 0.0 && h_cell > 0.0 && rho_intr > 0.0 {
        mu / (rho_safe * h_safe)
    } else {
        0.0
    };
    let u_darcy = if gamma_cell > 0.0 && h_cell > 0.0 {
        let st_d = (gamma_cell * h_safe) / (eps_safe * rho_safe * c_safe);
        let beta_darcy = st_d / (1.0 + st_d * st_d);
        beta_darcy * c_safe
    } else {
        0.0
    };

    let u_r = u_mag
        .max(cfg.min_velocity.max(0.0))
        .max(m_cut * c_safe)
        .max(u_visc)
        .max(u_darcy)
        .min(c_safe);
    let beta = (u_r / c_safe).clamp(1e-4, 1.0);
    beta * beta
}

/// Darcy-Peclet preconditioning parameter `β_Darcy² = (St_D / (1 + St_D²))²`
/// with `St_D = γ_cell h / (ε ρ c)` (the Darcy term of
/// [`weiss_smith_beta_sq_darcy_viscous`]); `0.0` in pure gas (`γ_cell <= 0`).
#[inline]
pub fn darcy_peclet_beta_sq(c: f64, rho_intr: f64, eps: f64, h_cell: f64, gamma_cell: f64) -> f64 {
    if !(gamma_cell > 0.0 && h_cell > 0.0) {
        return 0.0;
    }
    let st_d = (gamma_cell * h_cell) / (eps.max(1e-12) * rho_intr.max(1e-30) * c.max(1e-12));
    let beta = (st_d / (1.0 + st_d * st_d)).clamp(0.0, 1.0);
    beta * beta
}

/// Maximum preconditioned characteristic speed `|u'_n| + c'` for normal
/// velocity `un`, sound speed `c`, and Weiss–Smith parameter `beta_sq`.
#[inline]
pub fn weiss_smith_max_wave_speed(un: f64, c: f64, beta_sq: f64) -> f64 {
    let u_prime = 0.5 * (1.0 + beta_sq) * un;
    let diff = (1.0 - beta_sq) * un;
    let c_prime = 0.5 * (diff * diff + 4.0 * beta_sq * c * c).sqrt();
    u_prime.abs() + c_prime
}

/// Apply the inverse Weiss–Smith preconditioning matrix `P⁻¹ = M Γ⁻¹` to a
/// conserved residual `rhs` at intrinsic state `u_intr`:
///
/// ```text
///   P⁻¹ R = R - (1 - β²) (R_p / c²) [1, u, v, w, H]^T,
///   R_p   = (γ_s - 1) [R_{ρE} - u·R_{ρu} + (½ |u|² - e + p/(ρ (γ_s - 1))) R_ρ].
/// ```
///
/// The `p/(ρ (γ_s - 1)) - e` correction vanishes identically for a calorically
/// perfect ideal gas (`e = p / (ρ (γ - 1))`) and guarantees `w_p^T v = c²`,
/// `det(P⁻¹) = β² > 0`, and `P · P⁻¹ = I` to machine precision for thermally
/// perfect (`ThermallyPerfectGas`) and equilibrium real-gas (`EquilibriumAir`)
/// equations of state.
///
/// Exact rank-1 analytic operator: `P⁻¹ R = 0 ⟺ R = 0` for all `β² > 0`, and
/// `P⁻¹ = I` identically at `β² = 1`.
#[inline]
pub fn apply_weiss_smith_precond_inv(
    rhs: ConsVar,
    u_intr: &ConsVar,
    eos: &dyn Eos,
    beta_sq: f64,
) -> ConsVar {
    if beta_sq >= 1.0 - 1e-12 {
        return rhs;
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
    let e_ideal = p * inv_rho / (gamma - 1.0);
    let h_total = (u_intr.rho_e + p) * inv_rho;

    let r_p = (gamma - 1.0)
        * (rhs.rho_e
            - (ux * rhs.rho_u + uy * rhs.rho_v + uz * rhs.rho_w)
            + (0.5 * q2 - e_int + e_ideal) * rhs.rho);
    let delta_rho = -(1.0 - beta_sq) * (r_p / c2);
    ConsVar {
        rho: rhs.rho + delta_rho,
        rho_u: rhs.rho_u + ux * delta_rho,
        rho_v: rhs.rho_v + uy * delta_rho,
        rho_w: rhs.rho_w + uz * delta_rho,
        rho_e: rhs.rho_e + h_total * delta_rho,
    }
}

/// Apply the forward Weiss–Smith preconditioning matrix `P = Γ M⁻¹` to a
/// conserved state jump `du` at intrinsic state `u_intr`:
///
/// ```text
///   P ΔU = ΔU + ((1 - β²) / β²) (ΔU_p / c²) [1, u, v, w, H]^T,
///   ΔU_p = (γ_s - 1) [Δ(ρE) - u·Δ(ρu) + (½ |u|² - e + p/(ρ (γ_s - 1))) Δρ].
/// ```
#[inline]
pub fn apply_weiss_smith_precond_fwd(
    du: ConsVar,
    u_intr: &ConsVar,
    eos: &dyn Eos,
    beta_sq: f64,
) -> ConsVar {
    if beta_sq >= 1.0 - 1e-12 {
        return du;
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
    let e_ideal = p * inv_rho / (gamma - 1.0);
    let h_total = (u_intr.rho_e + p) * inv_rho;

    let du_p = (gamma - 1.0)
        * (du.rho_e
            - (ux * du.rho_u + uy * du.rho_v + uz * du.rho_w)
            + (0.5 * q2 - e_int + e_ideal) * du.rho);
    let delta_rho = ((1.0 - beta_sq) / beta_sq.max(1e-8)) * (du_p / c2);
    ConsVar {
        rho: du.rho + delta_rho,
        rho_u: du.rho_u + ux * delta_rho,
        rho_v: du.rho_v + uy * delta_rho,
        rho_w: du.rho_w + uz * delta_rho,
        rho_e: du.rho_e + h_total * delta_rho,
    }
}

#[inline]
fn euler_physical_normal_flux(u: &ConsVar, p: f64, nhat: [f64; 3]) -> ConsVar {
    let inv_rho = 1.0 / u.rho.max(1e-30);
    let ux = u.rho_u * inv_rho;
    let uy = u.rho_v * inv_rho;
    let uz = u.rho_w * inv_rho;
    let un = ux * nhat[0] + uy * nhat[1] + uz * nhat[2];
    ConsVar {
        rho: u.rho * un,
        rho_u: u.rho_u * un + p * nhat[0],
        rho_v: u.rho_v * un + p * nhat[1],
        rho_w: u.rho_w * un + p * nhat[2],
        rho_e: (u.rho_e + p) * un,
    }
}

/// Weiss–Smith (1995) low-Mach preconditioned HLLC normal flux for intrinsic
/// states `(u_l, u_r)`.
///
/// When `cfg.preconditioned_flux_wave_speeds` is `true` (opt-in) this is the
/// full preconditioned HLLC of Luo, Baum & Löhner (2005, AIAA J. 43(6)): the
/// standard HLLC contact speed `s_star` and star pressure `p_star` are built
/// from the Weiss–Smith preconditioned acoustic wave speeds
///
/// ```text
///   λ± = u'_n ± c',   u'_n = ½ (1 + β²) u_n,
///   c' = ½ sqrt((1 - β²)² u_n² + 4 β² c²),
/// ```
///
/// so that at low Mach number the mass-flux pressure dissipation in `s_star`
/// scales as `Δp / (2 ρ β c)` (instead of the unpreconditioned `Δp / (2 ρ c)`,
/// which leaves pressure / odd-even modes under-damped by a factor `β` under
/// `P⁻¹` pseudo-time marching) while the momentum velocity-jump dissipation in
/// `p_star` scales as `ρ β c Δu` (instead of `ρ c Δu`). The face parameter is
/// `β² = max(β²_L, β²_R, |p_R - p_L| / min(ρ_L c_L², ρ_R c_R²))`, i.e. the
/// Weiss–Smith (1995) Eq. (17) pressure-jump cutoff evaluated face-locally
/// (no halo data), which keeps `s_l < s_star < s_r` across strong Darcy
/// pressure jumps. Should a pathological state still place `s_star` outside
/// `(s_l, s_r)`, the face falls back to [`weiss_smith_pstar_only_flux_normal`]
/// (physical wave bounds, positivity-preserving).
///
/// Both forms recover standard HLLC identically at `β = 1`, preserve strict
/// `L ↔ R` symmetry (`F(U_L, U_R; n̂) = -F(U_R, U_L; -n̂)`, MPI rank-boundary
/// invariance), and exact well-balancing (`F(U, U; n̂) = F_phys(U) · n̂`).
#[inline]
pub fn weiss_smith_preconditioned_flux_normal(
    u_l: &ConsVar,
    u_r: &ConsVar,
    eos: &dyn Eos,
    nhat: [f64; 3],
    cfg: &WeissSmithPrecondConfig,
) -> ConsVar {
    weiss_smith_preconditioned_flux_normal_with_beta(u_l, u_r, eos, nhat, cfg, 0.0)
}

/// [`weiss_smith_preconditioned_flux_normal`] with an additional face floor
/// `beta_sq_floor` on the Weiss–Smith parameter used for the full
/// preconditioned wave speeds.
///
/// The pseudo-time operator applies `P⁻¹(β_c²)` with the *cell* parameter
/// `β_c²` from [`precond_cfl_system`], which includes the Darcy-Peclet /
/// viscous cutoff and the Weiss–Smith Eq. (17) neighbor pressure-jump cutoff.
/// The full-form mass-flux dissipation `Δp / (2 ρ β_f c)` contributes
/// `β_c² c / β_f` to the pressure-mode eigenvalue of a cell, which is bounded by
/// the cell's preconditioned wave speed `β_c c` only if `β_f >= β_c`. Passing
/// `beta_sq_floor = max(β²_owner, β²_other)` (the cell columns, halo-exchanged)
/// therefore makes the face flux consistent with `P⁻¹` and the local
/// pseudo-time step for any cutoff `min_mach`; a face `β_f` built from the
/// face-local Mach number alone can be orders of magnitude below a porous
/// cell's Darcy `β_c` and diverges at small cutoffs. The floor is symmetric in
/// `L ↔ R`, so conservation and MPI invariance are unaffected. Ignored (and
/// the function reduces to [`weiss_smith_pstar_only_flux_normal`]) when
/// `cfg.preconditioned_flux_wave_speeds` is `false`.
#[inline]
pub fn weiss_smith_preconditioned_flux_normal_with_beta(
    u_l: &ConsVar,
    u_r: &ConsVar,
    eos: &dyn Eos,
    nhat: [f64; 3],
    cfg: &WeissSmithPrecondConfig,
    beta_sq_floor: f64,
) -> ConsVar {
    if !cfg.preconditioned_flux_wave_speeds {
        return weiss_smith_pstar_only_flux_normal(u_l, u_r, eos, nhat, cfg);
    }
    let p_l = eos.pressure(u_l).max(1e-30);
    let p_r = eos.pressure(u_r).max(1e-30);
    let rho_l = u_l.rho.max(1e-30);
    let rho_r = u_r.rho.max(1e-30);
    let inv_rho_l = 1.0 / rho_l;
    let inv_rho_r = 1.0 / rho_r;

    let ul = [
        u_l.rho_u * inv_rho_l,
        u_l.rho_v * inv_rho_l,
        u_l.rho_w * inv_rho_l,
    ];
    let ur = [
        u_r.rho_u * inv_rho_r,
        u_r.rho_v * inv_rho_r,
        u_r.rho_w * inv_rho_r,
    ];
    let q2_l = ul[0] * ul[0] + ul[1] * ul[1] + ul[2] * ul[2];
    let q2_r = ur[0] * ur[0] + ur[1] * ur[1] + ur[2] * ur[2];
    let c_l = eos.sound_speed(u_l).max(1e-12);
    let c_r = eos.sound_speed(u_r).max(1e-12);

    // Face-local Weiss–Smith Eq. (17) pressure-jump cutoff (symmetric in L/R).
    let rho_c2_min = (rho_l * c_l * c_l).min(rho_r * c_r * c_r).max(1e-30);
    let dp_beta_sq = ((p_r - p_l).abs() / rho_c2_min).min(1.0);
    let beta_sq = weiss_smith_beta_sq(q2_l, c_l, cfg)
        .max(weiss_smith_beta_sq(q2_r, c_r, cfg))
        .max(dp_beta_sq)
        .max(if beta_sq_floor.is_finite() { beta_sq_floor } else { 1.0 })
        .min(1.0);
    let un_l = ul[0] * nhat[0] + ul[1] * nhat[1] + ul[2] * nhat[2];
    let un_r = ur[0] * nhat[0] + ur[1] * nhat[1] + ur[2] * nhat[2];

    // Preconditioned acoustic eigenvalues λ± = u'_n ± c' on each side.
    let half_1p = 0.5 * (1.0 + beta_sq);
    let one_m = 1.0 - beta_sq;
    let cp_l = 0.5 * ((one_m * un_l) * (one_m * un_l) + 4.0 * beta_sq * c_l * c_l).sqrt();
    let cp_r = 0.5 * ((one_m * un_r) * (one_m * un_r) + 4.0 * beta_sq * c_r * c_r).sqrt();
    let up_l = half_1p * un_l;
    let up_r = half_1p * un_r;
    let s_l = (up_l - cp_l).min(up_r - cp_r);
    let s_r = (up_l + cp_l).max(up_r + cp_r);

    let f_l = euler_physical_normal_flux(u_l, p_l, nhat);
    if s_l >= 0.0 {
        return f_l;
    }
    let f_r = euler_physical_normal_flux(u_r, p_r, nhat);
    if s_r <= 0.0 {
        return f_r;
    }

    // λ- <= u_n <= λ+ holds identically for β > 0, so dl < 0 < dr.
    let dl = rho_l * (s_l - un_l);
    let dr = rho_r * (s_r - un_r);
    let denom = dl - dr;
    if denom.is_nan() || denom >= -1e-30 {
        return weiss_smith_pstar_only_flux_normal(u_l, u_r, eos, nhat, cfg);
    }
    let s_star = (p_r - p_l + dl * un_l - dr * un_r) / denom;
    if !(s_star > s_l && s_star < s_r) {
        return weiss_smith_pstar_only_flux_normal(u_l, u_r, eos, nhat, cfg);
    }
    let p_star = 0.5 * (p_l + p_r) + 0.5 * (dl * (s_star - un_l) + dr * (s_star - un_r));

    if s_star >= 0.0 {
        let factor = dl / (s_l - s_star);
        let e_l = u_l.rho_e * inv_rho_l;
        let u_star_u = ul[0] + (s_star - un_l) * nhat[0];
        let u_star_v = ul[1] + (s_star - un_l) * nhat[1];
        let u_star_w = ul[2] + (s_star - un_l) * nhat[2];
        let u_star_e = factor * (e_l + (s_star - un_l) * (s_star + p_l / dl));
        ConsVar {
            rho: factor * s_star,
            rho_u: factor * u_star_u * s_star + p_star * nhat[0],
            rho_v: factor * u_star_v * s_star + p_star * nhat[1],
            rho_w: factor * u_star_w * s_star + p_star * nhat[2],
            rho_e: (u_star_e + p_star) * s_star,
        }
    } else {
        let factor = dr / (s_r - s_star);
        let e_r = u_r.rho_e * inv_rho_r;
        let u_star_u = ur[0] + (s_star - un_r) * nhat[0];
        let u_star_v = ur[1] + (s_star - un_r) * nhat[1];
        let u_star_w = ur[2] + (s_star - un_r) * nhat[2];
        let u_star_e = factor * (e_r + (s_star - un_r) * (s_star + p_r / dr));
        ConsVar {
            rho: factor * s_star,
            rho_u: factor * u_star_u * s_star + p_star * nhat[0],
            rho_v: factor * u_star_v * s_star + p_star * nhat[1],
            rho_w: factor * u_star_w * s_star + p_star * nhat[2],
            rho_e: (u_star_e + p_star) * s_star,
        }
    }
}

/// Weiss–Smith (1995) / Fleischmann–Adami–Adams (2020) low-Mach HLLC-LM
/// normal flux scaling only the star-pressure dissipation.
///
/// Retains the physical acoustic wave bounds `s_l, s_r` and contact speed
/// `s_star` (guaranteeing `s_l < s_star < s_r` and positivity even across
/// strong Darcy pressure gradients), while scaling the acoustic velocity-jump
/// dissipation in the star pressure `p_star` by `β = U_r / c ∈ [M_cut, 1]`.
/// This reduces low-Mach momentum dissipation from `O(ρ c Δu)` to `O(ρ U_r Δu)`
/// but leaves the `s_star` mass-flux pressure dissipation unpreconditioned at
/// `O(Δp / c)`. Recovers standard HLLC identically at `β = 1`, preserves strict
/// `L ↔ R` symmetry, and exact well-balancing. Used by
/// [`weiss_smith_preconditioned_flux_normal`] when
/// `cfg.preconditioned_flux_wave_speeds` is `false` and as its robust fallback.
#[inline]
pub fn weiss_smith_pstar_only_flux_normal(
    u_l: &ConsVar,
    u_r: &ConsVar,
    eos: &dyn Eos,
    nhat: [f64; 3],
    cfg: &WeissSmithPrecondConfig,
) -> ConsVar {
    let p_l = eos.pressure(u_l).max(1e-30);
    let p_r = eos.pressure(u_r).max(1e-30);
    let rho_l = u_l.rho.max(1e-30);
    let rho_r = u_r.rho.max(1e-30);
    let inv_rho_l = 1.0 / rho_l;
    let inv_rho_r = 1.0 / rho_r;

    let ul = [
        u_l.rho_u * inv_rho_l,
        u_l.rho_v * inv_rho_l,
        u_l.rho_w * inv_rho_l,
    ];
    let ur = [
        u_r.rho_u * inv_rho_r,
        u_r.rho_v * inv_rho_r,
        u_r.rho_w * inv_rho_r,
    ];
    let q2_l = ul[0] * ul[0] + ul[1] * ul[1] + ul[2] * ul[2];
    let q2_r = ur[0] * ur[0] + ur[1] * ur[1] + ur[2] * ur[2];
    let c_l = eos.sound_speed(u_l).max(1e-12);
    let c_r = eos.sound_speed(u_r).max(1e-12);

    let beta_sq = weiss_smith_beta_sq(q2_l, c_l, cfg).max(weiss_smith_beta_sq(q2_r, c_r, cfg));
    let beta = beta_sq.sqrt();
    let un_l = ul[0] * nhat[0] + ul[1] * nhat[1] + ul[2] * nhat[2];
    let un_r = ur[0] * nhat[0] + ur[1] * nhat[1] + ur[2] * nhat[2];

    let s_l = (un_l - c_l).min(un_r - c_r);
    let s_r = (un_l + c_l).max(un_r + c_r);

    let f_l = euler_physical_normal_flux(u_l, p_l, nhat);
    if s_l >= 0.0 {
        return f_l;
    }
    let f_r = euler_physical_normal_flux(u_r, p_r, nhat);
    if s_r <= 0.0 {
        return f_r;
    }

    let dl = rho_l * (s_l - un_l);
    let dr = rho_r * (s_r - un_r);
    let denom = dl - dr;
    if denom.abs() < 1e-30 {
        return (f_l + f_r) * 0.5;
    }
    let s_star = (p_r - p_l + dl * un_l - dr * un_r) / denom;

    let p_avg = 0.5 * (p_l + p_r);
    let p_star_std = p_avg + 0.5 * (dl * (s_star - un_l) + dr * (s_star - un_r));
    let p_star = p_avg + beta * (p_star_std - p_avg);

    if s_star >= 0.0 {
        let d_star = (s_l - s_star).abs().max(1e-30) * if s_l - s_star < 0.0 { -1.0 } else { 1.0 };
        let factor = dl / d_star;
        let e_l = u_l.rho_e * inv_rho_l;
        let u_star_u = ul[0] + (s_star - un_l) * nhat[0];
        let u_star_v = ul[1] + (s_star - un_l) * nhat[1];
        let u_star_w = ul[2] + (s_star - un_l) * nhat[2];
        let u_star_e = factor * (e_l + (s_star - un_l) * (s_star + p_l / dl));
        ConsVar {
            rho: factor * s_star,
            rho_u: factor * u_star_u * s_star + p_star * nhat[0],
            rho_v: factor * u_star_v * s_star + p_star * nhat[1],
            rho_w: factor * u_star_w * s_star + p_star * nhat[2],
            rho_e: (u_star_e + p_star) * s_star,
        }
    } else {
        let d_star = (s_r - s_star).abs().max(1e-30) * if s_r - s_star < 0.0 { -1.0 } else { 1.0 };
        let factor = dr / d_star;
        let e_r = u_r.rho_e * inv_rho_r;
        let u_star_u = ur[0] + (s_star - un_r) * nhat[0];
        let u_star_v = ur[1] + (s_star - un_r) * nhat[1];
        let u_star_w = ur[2] + (s_star - un_r) * nhat[2];
        let u_star_e = factor * (e_r + (s_star - un_r) * (s_star + p_r / dr));
        ConsVar {
            rho: factor * s_star,
            rho_u: factor * u_star_u * s_star + p_star * nhat[0],
            rho_v: factor * u_star_v * s_star + p_star * nhat[1],
            rho_w: factor * u_star_w * s_star + p_star * nhat[2],
            rho_e: (u_star_e + p_star) * s_star,
        }
    }
}

/// Diagnostic summary returned by each macroscopic porous-flow advance.
#[derive(Clone, Copy, Debug, Default)]
pub struct QuasiSteadyReport {
    /// Whether both residual and state-change tolerances were satisfied before
    /// `max_substeps`.
    pub converged: bool,
    /// Whether NaN/Inf or non-positive intrinsic density/pressure was detected.
    pub diverged: bool,
    /// Number of full pseudo-time steps executed.
    pub substeps: usize,
    /// Total pseudo-time `Σ Δτ` (s) integrated during relaxation.
    pub pseudo_time_elapsed: f64,
    /// Mean acoustic CFL pseudo-timestep `Δτ_mean` (s).
    pub dt_acoustic_mean: f64,
    /// Macroscopic solid timestep `Δt_solid` (s) requested.
    pub dt_solid: f64,
    /// Effective timestep ratio `Δt_solid / Δτ_mean`.
    pub timestep_ratio: f64,
    /// Dimensionless L2 discrete PDE residual at the first pseudo-step.
    pub initial_residual_l2: f64,
    /// Dimensionless L2 discrete PDE residual at exit.
    pub final_residual_l2: f64,
    /// Ratio `final_residual_l2 / initial_residual_l2.max(1e-30)`.
    pub residual_ratio: f64,
    /// Dimensionless per-step L2 state change at exit.
    pub final_state_change_l2: f64,
    /// Minimum intrinsic cell pressure (Pa) over local cells at exit.
    pub min_pressure: f64,
    /// Minimum intrinsic cell density (kg/m³) over local cells at exit.
    pub min_density: f64,
    /// Maximum owned-cell void-fraction change `max_c |ε_new - ε_old|` across
    /// which intrinsic gas-state preservation (`U_ε *= ε_new / ε_old`) was
    /// applied before pseudo-time relaxation (`0.0` if porosity did not change).
    pub max_eps_change_rescaled: f64,
    /// Zero-based index of this macro step among advances that used the same
    /// [`QuasiSteadySoaBuffers`] (always `0` without [`QuasiSteadyAdvancePlugin`]).
    pub macro_step_index: usize,
    /// Pseudo-step at which the residual/state-change criterion alone first
    /// held for `consecutive_checks` checks, i.e. where the driver would have
    /// stopped without [`QuasiSteadyPhysicalConvergence`]. `None` if it never did.
    pub residual_criterion_met_at: Option<usize>,
    /// Number of convergence checks at which the residual/state-change test
    /// passed but the physical criterion refused convergence.
    pub physical_refusals: usize,
    /// `|F_dn - F_up| / max(|F_up|, |F_dn|)` at the last check (`NaN` when the
    /// through-flow criterion is not configured).
    pub mass_flux_rel_imbalance: f64,
    /// `(|ΔF_up| + |ΔF_dn|) / max(|F_up|, |F_dn|)` between the last two checks
    /// (`NaN` when not configured or fewer than two checks ran).
    pub mass_flux_rel_change: f64,
    /// Global intrinsic pressure spread `p_max - p_min` (Pa) at the last check
    /// (`NaN` when no physical criterion is configured).
    pub pressure_spread: f64,
    /// `Δp / p_max` at the last check (`NaN` when not configured).
    pub pressure_spread_rel: f64,
    /// Soft headroom check: `true` when the advance used more than half of
    /// `max_substeps`. A converged step with this set is still converged, but
    /// the run is approaching the hard cap.
    pub headroom_exceeded: bool,
}

// ─── Allocation-free SoA scratch & history buffers ───────────────────────────

/// Flat Structure-of-Arrays (SoA) buffers for allocation-free residual
/// monitoring and dual-time physical-history storage on `CfdNs`.
///
/// Once resized to `mesh.n_cells_total()` on the first advance, repeated
/// pseudo-time iterations and macroscopic solid steps reuse existing capacity
/// with zero heap allocations and no atomic operations.
#[derive(Clone, Debug, Default)]
pub struct QuasiSteadySoaBuffers {
    // Previous-check conserved state snapshot (for state-change norm).
    pub prev_rho: Vec<f64>,
    pub prev_rho_u: Vec<f64>,
    pub prev_rho_v: Vec<f64>,
    pub prev_rho_w: Vec<f64>,
    pub prev_rho_e: Vec<f64>,

    // Physical-time level `n` conserved state `U_ε^n` (for BDF1/BDF2).
    pub u_n_rho: Vec<f64>,
    pub u_n_rho_u: Vec<f64>,
    pub u_n_rho_v: Vec<f64>,
    pub u_n_rho_w: Vec<f64>,
    pub u_n_rho_e: Vec<f64>,

    // Physical-time level `n - 1` conserved state `U_ε^{n-1}` (for BDF2).
    pub u_nm1_rho: Vec<f64>,
    pub u_nm1_rho_u: Vec<f64>,
    pub u_nm1_rho_v: Vec<f64>,
    pub u_nm1_rho_w: Vec<f64>,
    pub u_nm1_rho_e: Vec<f64>,

    // Per-cell Weiss–Smith preconditioning & local pseudo-time stepping SoA columns.
    pub cell_beta_sq: Vec<f64>,
    pub local_dt_scale: Vec<f64>,
    /// Scratch copy of `local_dt_scale` (owned + halo-exchanged ghosts) used by
    /// the optional `max_local_dt_neighbor_ratio` Jacobi bound.
    pub lts_scale_scratch: Vec<f64>,
    /// Per-cell `β²` used for the pseudo-time step when the full
    /// preconditioned-wave-speed flux is active: the max over the cell's
    /// interior faces of `max(β²_owner, β²_other)`.
    pub cell_beta_sq_dt: Vec<f64>,
    /// Per-cell Darcy-Peclet `β_Darcy²` (`-1.0` marks a pure-gas cell), filled
    /// only when `WeissSmithPrecondConfig::darcy_beta_gas_carry` is active.
    pub cell_darcy_beta_sq: Vec<f64>,
    /// Darcy-Peclet `β²` carried into pure-gas cells on the last first RK
    /// stage (`0.0` when the carry is inactive or there is no porous cell).
    pub last_carried_beta_sq: f64,
    /// Plenum flood-fill label (`1.0` = plenum gas cell, `0.0` otherwise),
    /// valid while `plenum_labeled` is `true`.
    pub plenum_mask: Vec<f64>,
    /// Per-cell Darcy conductivity `ρ ε² / γ` of porous cells (`0.0` in gas).
    pub cell_darcy_cond: Vec<f64>,
    /// `true` once the plenum has been labelled for the current advance call.
    pub plenum_labeled: bool,
    /// Number of plenum cells (global) of the current label.
    pub plenum_n_cells: usize,
    /// Newton denominator `G` \[kg/(s Pa)\] of the plenum correction (global):
    /// the series path conductance, or the half-cell conductance when
    /// `WeissSmithPrecondConfig::plenum_half_cell_step` is set.
    pub plenum_conductance: f64,
    /// Last applied plenum pressure increment `δp = ω Ṁ / G` \[Pa\] (global).
    pub last_plenum_dp: f64,
    /// Plenum pressure increment `δp` \[Pa\] of the current RK stage, applied
    /// by [`plenum_correction_pre_update_system`].
    pub plenum_stage_dp: f64,
    /// Whether the current stage's increment uses the path profile `w`.
    pub plenum_stage_profile: bool,
    /// Last measured (first-stage) restricted plenum mass imbalance `Ṁ_w`
    /// \[kg/s\] (global).
    pub last_plenum_mdot: f64,
    /// Plenum / porous interface half-cell conductance
    /// `Σ_f ρ_b ε_b² / γ_b · |A_f| / d_fb` \[kg/(s Pa)\] (global, diagnostic
    /// only; the previous, too large Newton denominator).
    pub plenum_half_cell_conductance: f64,
    /// Number of Jacobi-preconditioned CG iterations of the last plenum path
    /// conductance solve.
    pub plenum_path_cg_iters: usize,
    /// Relative residual `‖r‖ / ‖b‖` reached by the last path conductance solve.
    pub plenum_path_cg_rel_res: f64,
    /// Calls of the plenum update since the last path conductance solve.
    pub plenum_path_age: usize,
    /// Unit-potential Darcy pressure `φ` of the path conductance solve
    /// (`1` on the plenum, `0` on gas connected to a pressure-pinning side).
    pub plenum_phi: Vec<f64>,
    /// Path conductance CG scratch columns (residual, search direction,
    /// operator product, Jacobi diagonal), allocation-free after first use.
    pub plenum_cg_r: Vec<f64>,
    pub plenum_cg_p: Vec<f64>,
    pub plenum_cg_ap: Vec<f64>,
    pub plenum_cg_diag: Vec<f64>,
    /// Pseudo-time substeps since the plenum was labelled (first RK stages).
    pub plenum_substep_count: usize,
    /// Plenum increment held over the RK stages of the current substep \[Pa\].
    pub plenum_dp_hold: f64,
    /// Sum of the (first-stage) plenum mass imbalance over the current window.
    pub plenum_mdot_acc: f64,
    pub inv_hx: Vec<f64>,
    pub inv_hy: Vec<f64>,
    pub inv_hz: Vec<f64>,
    /// Whether `inv_h*` geometry inverse spacings have been cached for the
    /// current mesh size.
    pub geom_initialized: bool,

    // Flat SoA Anderson Acceleration scratch & history columns (allocation-free
    // after initial sizing to `n_cells` and `aa_max_depth`).
    pub aa_x_prev: Vec<f64>,
    pub aa_g_prev: Vec<f64>,
    pub aa_f_prev: Vec<f64>,
    pub aa_f_curr: Vec<f64>,
    pub aa_cand: Vec<f64>,
    /// Ring buffer of `Δg` columns (`aa_max_depth * 5 * n_cells`).
    pub aa_dg: Vec<f64>,
    /// Ring buffer of `Δf` columns (`aa_max_depth * 5 * n_cells`).
    pub aa_df: Vec<f64>,
    pub aa_max_depth: usize,
    pub aa_count: usize,
    pub aa_head: usize,
    pub aa_has_prev: bool,

    /// Whether `u_n_*` holds a valid physical-time snapshot.
    pub has_u_n: bool,
    /// Whether `u_nm1_*` holds a valid physical-time snapshot.
    pub has_u_nm1: bool,
    /// Previous macroscopic solid timestep `Δt_{n-1}` (s) (for variable-step BDF2).
    pub prev_dt_solid: f64,

    /// Active macroscopic solid timestep `Δt_solid` (s) (`0.0` when dual-time
    /// source is inactive).
    pub active_dt_solid: f64,
    /// Active BDF coefficients `[α_0, α_1, α_2]` satisfying `α_0 + α_1 + α_2 = 0`.
    pub active_alpha: [f64; 3],
    /// Whether to apply Melson–Sanetrik–Atkins point-implicit scaling in `PreUpdate`.
    pub active_point_implicit_scale: bool,
    /// Active low-Mach preconditioning configuration (disarmed outside driver).
    pub active_precond: LowMachPrecond,
    /// Active CFL number for preconditioned pseudo-time stepping.
    pub active_cfl: f64,
    /// Last unpreconditioned acoustic CFL timestep `Δt_acoustic` (s) captured
    /// before preconditioned CFL override (used for invariant residual scaling
    /// and `QuasiSteadyReport::dt_acoustic_mean`).
    pub last_dt_acoustic: f64,
    /// Last pseudo-timestep `Δτ` (s) used to advance the step.
    pub last_dt_pseudo: f64,

    /// Reference scales `[rho_ref, mom_ref, e_ref]` used to nondimensionalize
    /// state changes and residuals.
    pub ref_scales: [f64; 3],
    /// Characteristic acoustic timescale `Δx_min / c_ref` (s) used to
    /// nondimensionalize PDE residuals `||R*|| * τ_ref / scale`.
    pub ref_timescale: f64,
    /// Latest unscaled dimensionless L2 PDE residual recorded in `PreUpdate`
    /// on `RkStage::First`.
    pub last_residual_l2: f64,
    /// Latest unscaled dimensionless L∞ PDE residual recorded in `PreUpdate`
    /// on `RkStage::First`.
    pub last_residual_linf: f64,
    /// Whether [`dual_time_pre_update_system`] has run at least once.
    pub pre_update_active: bool,

    // Pre-update void-fraction snapshot `ε_old` (flat SoA column) used to
    // preserve intrinsic gas states (`U_ε *= ε_new / ε_old`) across moving-bed
    // and deforming porosity refreshes without heap allocations.
    pub prev_eps: Vec<f64>,
    /// Whether `PorosityField` has been populated by a prior advance/deposition.
    pub has_deposited_eps: bool,
    /// Number of macro-step advances completed with these buffers (used by
    /// [`QuasiSteadyPhysicalConvergence::first_step_min_rel_dp`]).
    pub macro_steps_completed: usize,

    // Flat SoA scratch columns for the Darcy-diffusion-aware implicit
    // tridiagonal pressure-diffusion smoother (allocation-free after first use).
    pub cell_p_scratch: Vec<f64>,
    pub cell_max_dp: Vec<f64>,
    pub dps_rp: Vec<f64>,
    pub dps_eta: Vec<f64>,
    pub dps_dt_diff: Vec<f64>,
    pub dps_sigma_diff: Vec<f64>,
    pub dps_diff_x: Vec<f64>,
    pub dps_diff_y: Vec<f64>,
    pub dps_diff_z: Vec<f64>,
    pub dps_c2: Vec<f64>,
    pub dps_ux: Vec<f64>,
    pub dps_uy: Vec<f64>,
    pub dps_uz: Vec<f64>,
    pub dps_h_tot: Vec<f64>,
    pub dps_sub: Vec<f64>,
    pub dps_diag: Vec<f64>,
    pub dps_sup: Vec<f64>,
    pub dps_rhs: Vec<f64>,
    pub dps_cprime: Vec<f64>,
    pub dps_y: Vec<f64>,
    pub dps_v: Vec<f64>,
    pub dps_w: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_halo_send: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_halo_recv: Vec<f64>,
    /// Recycled `SendRecvOp` list for every cell-halo batch of this module
    /// (Peclet-cutoff pressure halo, smoother conductance halo and the scalar
    /// columns exchanged by `exchange_cell_scalar_halo`), so the op list is
    /// not reallocated on every pseudo-time stage or plenum CG iteration.
    #[cfg(feature = "mpi-routing")]
    pub halo_ops: crate::mpi_util::SendRecvOpsStore,
    #[cfg(feature = "mpi-routing")]
    pub dps_line_y: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_line_v: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_line_w: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_y0: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_v0: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_w0: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_yn: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_vn: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_wn: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_y0_tilde: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_w0_tilde: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_alpha_prev: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_rhs_prev: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_send: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_recv: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_xl: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    pub dps_mpi_xr: Vec<f64>,
}

impl QuasiSteadySoaBuffers {
    /// Pre-allocate all SoA columns for `n_cells` cells.
    pub fn with_capacity(n_cells: usize) -> Self {
        let mut b = Self::default();
        b.ensure_size(n_cells);
        b
    }

    /// Resize all SoA columns to `n_cells` without reallocating if capacity is
    /// already sufficient.
    pub fn ensure_size(&mut self, n_cells: usize) {
        if self.prev_rho.len() != n_cells {
            self.prev_rho.resize(n_cells, 0.0);
            self.prev_rho_u.resize(n_cells, 0.0);
            self.prev_rho_v.resize(n_cells, 0.0);
            self.prev_rho_w.resize(n_cells, 0.0);
            self.prev_rho_e.resize(n_cells, 0.0);

            self.u_n_rho.resize(n_cells, 0.0);
            self.u_n_rho_u.resize(n_cells, 0.0);
            self.u_n_rho_v.resize(n_cells, 0.0);
            self.u_n_rho_w.resize(n_cells, 0.0);
            self.u_n_rho_e.resize(n_cells, 0.0);

            self.u_nm1_rho.resize(n_cells, 0.0);
            self.u_nm1_rho_u.resize(n_cells, 0.0);
            self.u_nm1_rho_v.resize(n_cells, 0.0);
            self.u_nm1_rho_w.resize(n_cells, 0.0);
            self.u_nm1_rho_e.resize(n_cells, 0.0);

            self.cell_beta_sq.resize(n_cells, 1.0);
            self.local_dt_scale.resize(n_cells, 1.0);
            self.lts_scale_scratch.resize(n_cells, 1.0);
            self.cell_beta_sq_dt.resize(n_cells, 1.0);
            self.inv_hx.resize(n_cells, 0.0);
            self.inv_hy.resize(n_cells, 0.0);
            self.inv_hz.resize(n_cells, 0.0);
            self.prev_eps.resize(n_cells, 1.0);
            self.geom_initialized = false;
        }
    }

    /// Cache per-cell inverse directional spacings `inv_h_d = (0.5 Σ |A_f,d|) / V_c`
    /// into flat SoA columns once per mesh size (allocation-free after first call,
    /// works for any `FvMesh` and is identical across MPI decompositions).
    pub fn ensure_mesh_geometry<M: FvMesh>(&mut self, mesh: &M) {
        let n_total = mesh.n_cells_total();
        self.ensure_size(n_total);
        if self.geom_initialized {
            return;
        }
        self.inv_hx[..n_total].fill(0.0);
        self.inv_hy[..n_total].fill(0.0);
        self.inv_hz[..n_total].fill(0.0);
        // Track which axes have at least one interior face (including MPI halo
        // faces) so 1-cell-thick degenerate axes on 1-D/2-D slabs do not
        // artificially restrict the pseudo-time CFL.
        let mut active_x = false;
        let mut active_y = false;
        let mut active_z = false;
        mesh.for_each_face(&mut |f| {
            let ax = f.area_normal[0].abs();
            let ay = f.area_normal[1].abs();
            let az = f.area_normal[2].abs();
            if f.patch.is_none() {
                if ax > 0.0 {
                    active_x = true;
                }
                if ay > 0.0 {
                    active_y = true;
                }
                if az > 0.0 {
                    active_z = true;
                }
            }
            let inv_2vo = 0.5 / mesh.cell_volume(f.owner).max(1e-30);
            self.inv_hx[f.owner] += ax * inv_2vo;
            self.inv_hy[f.owner] += ay * inv_2vo;
            self.inv_hz[f.owner] += az * inv_2vo;
            if f.patch.is_none() && mesh.is_local_cell(f.other) {
                let inv_2vr = 0.5 / mesh.cell_volume(f.other).max(1e-30);
                self.inv_hx[f.other] += ax * inv_2vr;
                self.inv_hy[f.other] += ay * inv_2vr;
                self.inv_hz[f.other] += az * inv_2vr;
            }
        });
        if !active_x && (active_y || active_z) {
            self.inv_hx[..n_total].fill(0.0);
        }
        if !active_y && (active_x || active_z) {
            self.inv_hy[..n_total].fill(0.0);
        }
        if !active_z && (active_x || active_y) {
            self.inv_hz[..n_total].fill(0.0);
        }
        self.geom_initialized = true;
    }

    /// Schedule label for [`darcy_pressure_smoother_pre_update_system`] in
    /// `MeshScheduleSet::PreUpdate`.
    pub fn ensure_dps_size(&mut self, n_cells: usize, max_line: usize) {
        if self.dps_rp.len() != n_cells {
            self.dps_rp.resize(n_cells, 0.0);
            self.dps_eta.resize(n_cells, 1.0);
            self.dps_dt_diff.resize(n_cells, 0.0);
            self.dps_sigma_diff.resize(n_cells, 0.0);
            self.dps_diff_x.resize(n_cells, 0.0);
            self.dps_diff_y.resize(n_cells, 0.0);
            self.dps_diff_z.resize(n_cells, 0.0);
            self.dps_c2.resize(n_cells, 1.0);
            self.dps_ux.resize(n_cells, 0.0);
            self.dps_uy.resize(n_cells, 0.0);
            self.dps_uz.resize(n_cells, 0.0);
            self.dps_h_tot.resize(n_cells, 0.0);
        }
        let line_len = max_line.max(1);
        if self.dps_sub.len() < line_len {
            self.dps_sub.resize(line_len, 0.0);
            self.dps_diag.resize(line_len, 1.0);
            self.dps_sup.resize(line_len, 0.0);
            self.dps_rhs.resize(line_len, 0.0);
            self.dps_cprime.resize(line_len, 0.0);
            self.dps_y.resize(line_len, 0.0);
            self.dps_v.resize(line_len, 0.0);
            self.dps_w.resize(line_len, 0.0);
        }
    }

    /// Pre-size flat Anderson Acceleration SoA scratch and ring-buffer columns
    /// once per `(n_cells, depth)` pair (allocation-free on all subsequent steps).
    pub fn ensure_aa_size(&mut self, n_cells: usize, depth: usize) {
        let m = depth.min(8);
        let vec_len = 5 * n_cells;
        if self.aa_x_prev.len() != vec_len {
            self.aa_x_prev.resize(vec_len, 0.0);
            self.aa_g_prev.resize(vec_len, 0.0);
            self.aa_f_prev.resize(vec_len, 0.0);
            self.aa_f_curr.resize(vec_len, 0.0);
            self.aa_cand.resize(vec_len, 0.0);
        }
        let hist_len = m * vec_len;
        if self.aa_dg.len() != hist_len || self.aa_max_depth != m {
            self.aa_dg.resize(hist_len, 0.0);
            self.aa_df.resize(hist_len, 0.0);
            self.aa_max_depth = m;
        }
    }

    /// Reset Anderson Acceleration history and seed `aa_x_prev` from `state.u`
    /// without allocating.
    pub fn reset_aa_from_state(&mut self, state: &CfdState, n_cells: usize, depth: usize) {
        self.ensure_aa_size(n_cells, depth);
        self.aa_count = 0;
        self.aa_head = 0;
        self.aa_has_prev = false;
        copy_state_to_flat(state, n_cells, &mut self.aa_x_prev);
    }

    /// Current column length.
    #[inline]
    pub fn len(&self) -> usize {
        self.prev_rho.len()
    }

    /// Whether the SoA columns are currently empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.prev_rho.is_empty()
    }

    /// Copy `state.u[..n_cells]` into the `prev_*` SoA columns (allocation-free).
    pub fn snapshot_prev(&mut self, state: &CfdState, n_cells: usize) {
        self.ensure_size(n_cells);
        for c in 0..n_cells {
            let u = state.u[c];
            self.prev_rho[c] = u.rho;
            self.prev_rho_u[c] = u.rho_u;
            self.prev_rho_v[c] = u.rho_v;
            self.prev_rho_w[c] = u.rho_w;
            self.prev_rho_e[c] = u.rho_e;
        }
    }

    /// Rotate physical-time history (`u_n -> u_nm1`, `state.u -> u_n`) using
    /// allocation-free slice copies and return the active BDF weights
    /// `[α_0, α_1, α_2]`.
    pub fn begin_dual_time_step(
        &mut self,
        state: &CfdState,
        n_cells: usize,
        dt_solid: f64,
        order: DualTimeOrder,
    ) -> [f64; 3] {
        self.ensure_size(n_cells);
        if self.has_u_n {
            self.u_nm1_rho[..n_cells].copy_from_slice(&self.u_n_rho[..n_cells]);
            self.u_nm1_rho_u[..n_cells].copy_from_slice(&self.u_n_rho_u[..n_cells]);
            self.u_nm1_rho_v[..n_cells].copy_from_slice(&self.u_n_rho_v[..n_cells]);
            self.u_nm1_rho_w[..n_cells].copy_from_slice(&self.u_n_rho_w[..n_cells]);
            self.u_nm1_rho_e[..n_cells].copy_from_slice(&self.u_n_rho_e[..n_cells]);
            self.has_u_nm1 = true;
        }
        for c in 0..n_cells {
            let u = state.u[c];
            self.u_n_rho[c] = u.rho;
            self.u_n_rho_u[c] = u.rho_u;
            self.u_n_rho_v[c] = u.rho_v;
            self.u_n_rho_w[c] = u.rho_w;
            self.u_n_rho_e[c] = u.rho_e;
        }
        self.has_u_n = true;

        let alpha = match order {
            DualTimeOrder::Bdf1 => [1.0, -1.0, 0.0],
            DualTimeOrder::Bdf2 => {
                if self.has_u_nm1 && self.prev_dt_solid > 0.0 {
                    let r = dt_solid / self.prev_dt_solid;
                    let a0 = (1.0 + 2.0 * r) / (1.0 + r);
                    let a1 = -(1.0 + r);
                    let a2 = (r * r) / (1.0 + r);
                    [a0, a1, a2]
                } else {
                    [1.0, -1.0, 0.0]
                }
            }
        };
        self.prev_dt_solid = dt_solid;
        alpha
    }

    /// Reset physical-time history (e.g., after a discontinuous re-initialization).
    pub fn reset_history(&mut self) {
        self.has_u_n = false;
        self.has_u_nm1 = false;
        self.prev_dt_solid = 0.0;
        self.active_dt_solid = 0.0;
        self.active_alpha = [0.0; 3];
    }

    /// Compute raw local sums `(rho_sum, c_sum, e_sum, v_min, n_local)` for
    /// reference scaling so MPI callers can all-reduce before calling
    /// [`Self::set_ref_scales_from_totals`].
    pub fn ref_scale_local_totals<M: FvMesh>(
        mesh: &M,
        state: &CfdState,
        por: &PorosityField,
        eos: &dyn Eos,
    ) -> (f64, f64, f64, f64, usize) {
        let n_total = mesh.n_cells_total();
        let mut rho_sum = 0.0;
        let mut c_sum = 0.0;
        let mut e_sum = 0.0;
        let mut v_min = f64::INFINITY;
        let mut n_local = 0usize;

        for (c, &u_c) in state.u.iter().enumerate().take(n_total) {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
            let u_intr = u_c * (1.0 / eps);
            let rho = u_intr.rho.abs().max(1e-12);
            let c_snd = eos.sound_speed(&u_intr).abs().max(1.0);
            let e = u_intr.rho_e.abs().max(1.0);
            rho_sum += rho;
            c_sum += c_snd;
            e_sum += e;
            v_min = v_min.min(mesh.cell_volume(c));
            n_local += 1;
        }

        (rho_sum, c_sum, e_sum, v_min, n_local)
    }

    /// Finalize `ref_scales` and `ref_timescale` from (possibly MPI-reduced)
    /// domain totals.
    pub fn set_ref_scales_from_totals(
        &mut self,
        rho_sum: f64,
        c_sum: f64,
        e_sum: f64,
        v_min: f64,
        n_cells: usize,
    ) {
        let denom = n_cells.max(1) as f64;
        let rho_ref = (rho_sum / denom).max(1e-6);
        let c_ref = (c_sum / denom).max(1.0);
        let e_ref = (e_sum / denom).max(1.0);
        let dx_ref = if v_min.is_finite() && v_min > 0.0 {
            v_min.cbrt()
        } else {
            1.0
        };

        self.ref_scales = [rho_ref, rho_ref * c_ref, e_ref];
        self.ref_timescale = (dx_ref / c_ref).max(1e-15);
    }

    /// Compute reference scales `[rho_ref, mom_ref, e_ref]` and characteristic
    /// acoustic timescale `ref_timescale = Δx_min / c_ref` from the current
    /// CFD state.
    ///
    /// When compiled with `mpi-routing` and given a multi-rank communicator,
    /// reduces `(rho_sum, c_sum, e_sum, n_local)` via `all_reduce_sum_f64` and
    /// `v_min` via `all_reduce_min_f64` so `ref_scales` and `ref_timescale` are
    /// globally identical across CFD MPI ranks (allocation-free, no `f64`
    /// atomics).
    pub fn update_ref_scales<M: FvMesh>(
        &mut self,
        mesh: &M,
        state: &CfdState,
        por: &PorosityField,
        eos: &dyn Eos,
        #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
    ) {
        #[allow(unused_mut)]
        let (mut rho_sum, mut c_sum, mut e_sum, mut v_min, mut n_local) =
            Self::ref_scale_local_totals(mesh, state, por, eos);
        #[cfg(feature = "mpi-routing")]
        if let Some(c) = comm {
            if c.size() > 1 {
                rho_sum = c.all_reduce_sum_f64(rho_sum);
                c_sum = c.all_reduce_sum_f64(c_sum);
                e_sum = c.all_reduce_sum_f64(e_sum);
                v_min = c.all_reduce_min_f64(v_min);
                n_local = c.all_reduce_sum_f64(n_local as f64).round() as usize;
            }
        }
        self.set_ref_scales_from_totals(rho_sum, c_sum, e_sum, v_min, n_local);
    }

    /// Compute dimensionless L2 and L∞ norms of `state.u - prev_*` over local
    /// cells (allocation-free).
    #[inline]
    pub fn compute_state_change_norms<M: FvMesh>(
        &self,
        mesh: &M,
        state: &CfdState,
    ) -> (f64, f64, usize) {
        let inv_rho = 1.0 / self.ref_scales[0].max(1e-30);
        let inv_mom = 1.0 / self.ref_scales[1].max(1e-30);
        let inv_e = 1.0 / self.ref_scales[2].max(1e-30);

        let n_total = mesh.n_cells_total().min(self.prev_rho.len());
        let mut sum_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut n_local = 0usize;

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u = state.u[c];
            let d0 = (u.rho - self.prev_rho[c]) * inv_rho;
            let d1 = (u.rho_u - self.prev_rho_u[c]) * inv_mom;
            let d2 = (u.rho_v - self.prev_rho_v[c]) * inv_mom;
            let d3 = (u.rho_w - self.prev_rho_w[c]) * inv_mom;
            let d4 = (u.rho_e - self.prev_rho_e[c]) * inv_e;
            sum_sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4;
            max_abs = max_abs
                .max(d0.abs())
                .max(d1.abs())
                .max(d2.abs())
                .max(d3.abs())
                .max(d4.abs());
            n_local += 1;
        }

        (sum_sq, max_abs, n_local)
    }

    /// Compute dimensionless L2 and L∞ norms of `state.rhs` over local cells
    /// (scaled by `timescale / ref_scales`, allocation-free).
    #[inline]
    pub fn compute_rhs_norms<M: FvMesh>(
        &self,
        mesh: &M,
        state: &CfdState,
        timescale: f64,
    ) -> (f64, f64, usize) {
        let dt_scale = if timescale > 0.0 {
            timescale
        } else {
            self.ref_timescale
        };
        let s_rho = dt_scale / self.ref_scales[0].max(1e-30);
        let s_mom = dt_scale / self.ref_scales[1].max(1e-30);
        let s_e = dt_scale / self.ref_scales[2].max(1e-30);

        let n_total = mesh.n_cells_total();
        let mut sum_sq = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut n_local = 0usize;

        for (c, &r) in state.rhs.iter().enumerate().take(n_total) {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let r0 = r.rho * s_rho;
            let r1 = r.rho_u * s_mom;
            let r2 = r.rho_v * s_mom;
            let r3 = r.rho_w * s_mom;
            let r4 = r.rho_e * s_e;
            sum_sq += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4;
            max_abs = max_abs
                .max(r0.abs())
                .max(r1.abs())
                .max(r2.abs())
                .max(r3.abs())
                .max(r4.abs());
            n_local += 1;
        }

        (sum_sq, max_abs, n_local)
    }
}

// ─── PreHalo preconditioned CFL & local pseudo-time stepping system ──────────

/// `MeshScheduleSet::PreHalo` system that records the unpreconditioned acoustic
/// CFL timestep (`bufs.last_dt_acoustic`) and, when Weiss–Smith low-Mach
/// preconditioning is active, computes per-cell `β_c²`, global preconditioned
/// pseudo-timestep `Δτ`, and optional cell-local pseudo-time step multipliers
/// `Δτ_c / Δτ_global` in allocation-free SoA columns.
#[allow(clippy::too_many_arguments)]
pub fn precond_cfl_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Option<Res<EosResource>>,
    drag_cfg: Option<Res<DragConfig>>,
    drag_law: Option<Res<DragPrecondLaw>>,
    forces: Option<Res<InterphaseForceField>>,
    bcs: Option<Res<BoundaryRegistry>>,
    mut solver: ResMut<SolverState>,
    mut bufs: ResMut<QuasiSteadySoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if solver.rk_stage != RkStage::First {
        return;
    }

    // Always capture the acoustic CFL timestep computed by `cfl_system` in `Setup`.
    bufs.last_dt_acoustic = solver.dt;
    bufs.last_dt_pseudo = solver.dt;

    let LowMachPrecond::WeissSmith(ws) = bufs.active_precond else {
        return;
    };
    let Some(eos_res) = eos else {
        return;
    };
    let eos: &dyn Eos = &*eos_res.0;
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let n_total = mesh.n_cells_total();
    bufs.ensure_mesh_geometry(&*mesh);

    let cfl = ws
        .cfl_pseudo
        .unwrap_or(if bufs.active_cfl > 0.0 {
            bufs.active_cfl
        } else {
            0.4
        })
        .max(1e-3);

    let mu = drag_cfg.as_deref().map_or(0.0, |dc| dc.viscosity.max(0.0));
    let phi_min = drag_cfg.as_deref().map_or(1e-6, |dc| dc.phi_min);
    let deposited_forces = forces
        .as_deref()
        .filter(|f| f.has_deposited_gamma_cell(n_total));
    let fallback_law = drag_law.as_deref();

    if ws.darcy_peclet_cutoff {
        if bufs.cell_p_scratch.len() < n_total {
            bufs.cell_p_scratch.resize(n_total, 0.0);
        } else {
            bufs.cell_p_scratch[..n_total].fill(0.0);
        }
        if bufs.cell_max_dp.len() < n_total {
            bufs.cell_max_dp.resize(n_total, 0.0);
        } else {
            bufs.cell_max_dp[..n_total].fill(0.0);
        }
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
            let u_intr = state.u[c] * (1.0 / eps);
            if u_intr.rho > 0.0 && u_intr.rho.is_finite() {
                bufs.cell_p_scratch[c] = eos.pressure(&u_intr).max(0.0);
            }
        }
        // Populate physical-boundary ghost pressures and halo-exchange across
        // periodic and MPI rank cuts so `cell_max_dp` is exact on step 1, stage 1.
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                let eps_g = por.eps.get(f.other).copied().unwrap_or(1.0).max(1e-12);
                let u_g = state.u[f.other] * (1.0 / eps_g);
                if u_g.rho > 0.0 && u_g.rho.is_finite() {
                    bufs.cell_p_scratch[f.other] = eos.pressure(&u_g).max(0.0);
                } else {
                    bufs.cell_p_scratch[f.other] = bufs.cell_p_scratch[f.owner];
                }
            }
        });
        {
            let b = &mut *bufs;
            exchange_cell_scalar_halo(
                &*mesh,
                &mut b.cell_p_scratch,
                #[cfg(feature = "mpi-routing")]
                comm.as_deref(),
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_send,
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_recv,
                #[cfg(feature = "mpi-routing")]
                &mut b.halo_ops,
            );
        }
        mesh.for_each_face(&mut |f| {
            let p_l = bufs.cell_p_scratch[f.owner];
            let p_r = bufs.cell_p_scratch[f.other];
            if p_l > 0.0 && p_r > 0.0 {
                let dp = (p_l - p_r).abs();
                if dp > bufs.cell_max_dp[f.owner] {
                    bufs.cell_max_dp[f.owner] = dp;
                }
                if f.patch.is_none() && mesh.is_local_cell(f.other) && dp > bufs.cell_max_dp[f.other] {
                    bufs.cell_max_dp[f.other] = dp;
                }
            }
        });
    }

    #[allow(unused_mut)]
    let mut dt_min = f64::INFINITY;
    let full_flux = ws.preconditioned_flux_wave_speeds;
    let carry = ws.darcy_beta_gas_carry && ws.darcy_peclet_cutoff;
    let plenum = ws.plenum_pressure_correction > 0.0 && ws.darcy_peclet_cutoff;
    let flag_gas = carry || plenum;
    if plenum {
        if bufs.cell_darcy_cond.len() < n_total {
            bufs.cell_darcy_cond.resize(n_total, 0.0);
        }
        bufs.cell_darcy_cond[..n_total].fill(0.0);
    }
    // Pseudo-time steps are deferred to a second pass whenever β² of a cell
    // depends on other cells (face β for the full flux, carried Darcy β²).
    let deferred = full_flux || carry;
    if flag_gas {
        if bufs.cell_darcy_beta_sq.len() < n_total {
            bufs.cell_darcy_beta_sq.resize(n_total, -1.0);
        }
        // Non-local (halo / ghost) entries are neither gas nor porous until
        // they are halo-exchanged.
        bufs.cell_darcy_beta_sq[..n_total].fill(0.0);
    }
    #[allow(unused_mut)]
    let mut carried_beta_sq = 0.0_f64;

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            bufs.cell_beta_sq[c] = 1.0;
            bufs.local_dt_scale[c] = 1.0;
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
        let u_intr = state.u[c] * (1.0 / eps);
        if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
            bufs.cell_beta_sq[c] = 1.0;
            bufs.local_dt_scale[c] = 1.0;
            continue;
        }
        let inv_rho = 1.0 / u_intr.rho;
        let ux = u_intr.rho_u * inv_rho;
        let uy = u_intr.rho_v * inv_rho;
        let uz = u_intr.rho_w * inv_rho;
        let q2 = ux * ux + uy * uy + uz * uz;
        let c_snd = eos.sound_speed(&u_intr).max(1e-12);

        let beta_sq = if ws.darcy_peclet_cutoff {
            let inv_h_max = bufs.inv_hx[c].max(bufs.inv_hy[c]).max(bufs.inv_hz[c]);
            let h_c = if inv_h_max > 0.0 {
                1.0 / inv_h_max
            } else {
                0.0
            };
            let gamma_c = if let Some(f_res) = deposited_forces {
                let g = f_res.deposited_gamma_cell_tensor(c);
                g[0].max(g[1]).max(g[2]).max(0.0)
            } else if let Some(law) = fallback_law {
                if 1.0 - eps > phi_min && mu > 0.0 {
                    let g = law.0.beta_df_tangent_tensor_global(
                        eps,
                        u_intr.rho,
                        mu,
                        [ux, uy, uz],
                    );
                    g[0].max(g[1]).max(g[2]).max(0.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            if flag_gas {
                // `-1` marks a pure-gas cell (no Darcy coefficient).
                bufs.cell_darcy_beta_sq[c] = if gamma_c > 0.0 {
                    let bd = darcy_peclet_beta_sq(c_snd, u_intr.rho, eps, h_c, gamma_c);
                    carried_beta_sq = carried_beta_sq.max(bd);
                    if plenum {
                        bufs.cell_darcy_cond[c] = u_intr.rho * eps * eps / gamma_c;
                    }
                    bd
                } else {
                    -1.0
                };
            }
            let mut b_sq = weiss_smith_beta_sq_darcy_viscous(
                q2,
                c_snd,
                u_intr.rho,
                eps,
                h_c,
                mu,
                gamma_c,
                &ws,
            );
            // Weiss–Smith (1995) Eq. (17) local pressure-gradient cutoff
            // `U_r >= sqrt(|Δp_max| / ρ)` prevents pure-gas cells adjacent to
            // compaction or boundary pressure jumps from taking an overly large
            // pseudo-timestep on step 1.
            let max_dp = bufs.cell_max_dp[c];
            if max_dp > 0.0 {
                let dp_beta_sq = (max_dp / (u_intr.rho * c_snd * c_snd).max(1e-30)).clamp(0.0, 1.0);
                b_sq = b_sq.max(dp_beta_sq);
            }
            b_sq
        } else {
            weiss_smith_beta_sq(q2, c_snd, &ws)
        };
        bufs.cell_beta_sq[c] = beta_sq;
        if deferred {
            // Deferred: the pseudo-time step needs the neighbor face β or the
            // carried Darcy β² (below).
            continue;
        }

        let lam_x = weiss_smith_max_wave_speed(ux, c_snd, beta_sq);
        let lam_y = weiss_smith_max_wave_speed(uy, c_snd, beta_sq);
        let lam_z = weiss_smith_max_wave_speed(uz, c_snd, beta_sq);
        let lam_c = lam_x * bufs.inv_hx[c] + lam_y * bufs.inv_hy[c] + lam_z * bufs.inv_hz[c];
        if lam_c > 0.0 && lam_c.is_finite() {
            let dt_c = cfl / lam_c;
            bufs.local_dt_scale[c] = dt_c;
            dt_min = dt_min.min(dt_c);
        } else {
            bufs.local_dt_scale[c] = 0.0;
        }
    }

    if carry {
        // Plenum-filling mode: floor pure-gas β² by the largest porous-cell
        // Darcy-Peclet β² (global max, so 1/2/4-rank results are identical).
        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm.as_deref() {
            if comm_res.size() > 1 {
                carried_beta_sq = -comm_res.0.all_reduce_min_f64(-carried_beta_sq);
            }
        }
        let carried = carried_beta_sq.min(1.0);
        bufs.last_carried_beta_sq = carried;
        if carried > 0.0 {
            let b = &mut *bufs;
            for c in 0..n_total {
                if mesh.is_local_cell(c)
                    && b.cell_darcy_beta_sq[c] < 0.0
                    && b.cell_beta_sq[c] < carried
                {
                    b.cell_beta_sq[c] = carried;
                }
            }
        }
    }

    if plenum {
        let pinned = pressure_pinned_sides(bcs.as_deref());
        update_plenum_label_and_conductance(
            &*mesh,
            pinned,
            !ws.plenum_half_cell_step,
            &mut bufs,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref(),
        );
    }

    if deferred && !full_flux {
        let b = &mut *bufs;
        if b.cell_beta_sq_dt.len() < n_total {
            b.cell_beta_sq_dt.resize(n_total, 1.0);
        }
        b.cell_beta_sq_dt[..n_total].copy_from_slice(&b.cell_beta_sq[..n_total]);
    }

    if full_flux {
        // Full preconditioned-wave-speed flux: the face flux uses
        // `β_f² = max(β²_owner, β²_other, ...)` (see
        // `weiss_smith_preconditioned_flux_normal_with_beta`), so (i) the cell
        // `β²` column is halo-exchanged across periodic / MPI cuts for the flux
        // system, and (ii) each cell's pseudo-time step is taken at
        // `β_dt² = max over interior faces of β_f²`, which bounds the
        // `ρ β_f c Δu` momentum dissipation of every face by the cell's
        // preconditioned CFL. One Jacobi pass over the halo-exchanged column:
        // independent of face order and MPI decomposition.
        let b = &mut *bufs;
        exchange_cell_scalar_halo(
            &*mesh,
            &mut b.cell_beta_sq,
            #[cfg(feature = "mpi-routing")]
            comm.as_deref(),
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_send,
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_recv,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_ops,
        );
        if b.cell_beta_sq_dt.len() < n_total {
            b.cell_beta_sq_dt.resize(n_total, 1.0);
        }
        b.cell_beta_sq_dt[..n_total].copy_from_slice(&b.cell_beta_sq[..n_total]);
        {
            let beta = &b.cell_beta_sq;
            let beta_dt = &mut b.cell_beta_sq_dt;
            mesh.for_each_face(&mut |f| {
                if f.patch.is_some() {
                    return;
                }
                let bf = beta[f.owner].max(beta[f.other]);
                if mesh.is_local_cell(f.owner) && bf > beta_dt[f.owner] {
                    beta_dt[f.owner] = bf;
                }
                if mesh.is_local_cell(f.other) && bf > beta_dt[f.other] {
                    beta_dt[f.other] = bf;
                }
            });
        }
    }

    if deferred {
        let b = &mut *bufs;
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
            let u_intr = state.u[c] * (1.0 / eps);
            if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
                b.local_dt_scale[c] = 1.0;
                continue;
            }
            let inv_rho = 1.0 / u_intr.rho;
            let ux = u_intr.rho_u * inv_rho;
            let uy = u_intr.rho_v * inv_rho;
            let uz = u_intr.rho_w * inv_rho;
            let c_snd = eos.sound_speed(&u_intr).max(1e-12);
            let beta_sq = b.cell_beta_sq_dt[c];
            let lam_x = weiss_smith_max_wave_speed(ux, c_snd, beta_sq);
            let lam_y = weiss_smith_max_wave_speed(uy, c_snd, beta_sq);
            let lam_z = weiss_smith_max_wave_speed(uz, c_snd, beta_sq);
            let lam_c = lam_x * b.inv_hx[c] + lam_y * b.inv_hy[c] + lam_z * b.inv_hz[c];
            if lam_c > 0.0 && lam_c.is_finite() {
                let dt_c = cfl / lam_c;
                b.local_dt_scale[c] = dt_c;
                dt_min = dt_min.min(dt_c);
            } else {
                b.local_dt_scale[c] = 0.0;
            }
        }
    }

    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            dt_min = comm_res.0.all_reduce_min_f64(dt_min);
        }
    }

    if !dt_min.is_finite() || dt_min <= 0.0 {
        bufs.local_dt_scale[..n_total].fill(1.0);
        return;
    }

    solver.dt = dt_min;
    bufs.last_dt_pseudo = dt_min;

    if ws.local_time_stepping {
        let max_ratio = ws.max_local_dt_ratio.max(1.0);
        let inv_dt_min = 1.0 / dt_min;
        for (c, scale) in bufs.local_dt_scale.iter_mut().enumerate().take(n_total) {
            if mesh.is_local_cell(c) && *scale > 0.0 {
                *scale = (*scale * inv_dt_min).clamp(1.0, max_ratio);
            } else {
                *scale = 1.0;
            }
        }
        let nbr_ratio = ws.max_local_dt_neighbor_ratio;
        if nbr_ratio > 1.0 && nbr_ratio.is_finite() && max_ratio > 1.0 {
            let b = &mut *bufs;
            if b.lts_scale_scratch.len() < n_total {
                b.lts_scale_scratch.resize(n_total, 1.0);
            }
            b.lts_scale_scratch[..n_total].copy_from_slice(&b.local_dt_scale[..n_total]);
            exchange_cell_scalar_halo(
                &*mesh,
                &mut b.lts_scale_scratch,
                #[cfg(feature = "mpi-routing")]
                comm.as_deref(),
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_send,
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_recv,
                #[cfg(feature = "mpi-routing")]
                &mut b.halo_ops,
            );
            limit_local_dt_scale_by_neighbors(
                &*mesh,
                &b.lts_scale_scratch,
                &mut b.local_dt_scale,
                nbr_ratio,
            );
        }
    } else {
        bufs.local_dt_scale[..n_total].fill(1.0);
    }
}

/// Physical boundary sides (indexed by `BoundarySide as usize`, which is the
/// structured-mesh `PatchId`) whose registered condition prescribes pressure:
/// outlets, outflows, far fields and pressure conditions (matched on
/// `BoundaryCondition::name()`). Periodic sides never pin. Without a
/// registry every side is treated as pinning, which disables the plenum
/// correction (the safe direction).
fn pressure_pinned_sides(bcs: Option<&BoundaryRegistry>) -> [bool; 6] {
    let Some(reg) = bcs else {
        return [true; 6];
    };
    let sides = [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ];
    let mut out = [true; 6];
    for (i, side) in sides.into_iter().enumerate() {
        if reg.is_periodic(side) {
            out[i] = false;
            continue;
        }
        let name = reg.get(side).name();
        out[i] = ["Outlet", "Outflow", "FarField", "Pressure"]
            .iter()
            .any(|k| name.contains(k));
    }
    out
}

/// Label the plenum (pure-gas cells not connected through pure gas to an
/// outflow boundary face) by an MPI-invariant Jacobi flood fill (only when
/// `bufs.plenum_labeled` is `false`), then recompute the global plenum /
/// porous interface half-cell Darcy conductance and, when `path` is `true`,
/// the series path conductance `G` ([`solve_plenum_path_conductance`]). Reads `cell_darcy_beta_sq`
/// (`< 0` = pure gas) and `cell_darcy_cond` of owned cells; allocation-free
/// after the first call.
fn update_plenum_label_and_conductance<M: FvMesh>(
    mesh: &M,
    pinned: [bool; 6],
    path: bool,
    bufs: &mut QuasiSteadySoaBuffers,
    #[cfg(feature = "mpi-routing")] comm: Option<&CommResource>,
) {
    let n_total = mesh.n_cells_total();
    if bufs.plenum_mask.len() < n_total {
        bufs.plenum_mask.resize(n_total, 0.0);
    }
    let b = bufs;
    exchange_cell_scalar_halo(
        mesh,
        &mut b.cell_darcy_beta_sq,
        #[cfg(feature = "mpi-routing")]
        comm,
        #[cfg(feature = "mpi-routing")]
        &mut b.dps_halo_send,
        #[cfg(feature = "mpi-routing")]
        &mut b.dps_halo_recv,
        #[cfg(feature = "mpi-routing")]
        &mut b.halo_ops,
    );
    exchange_cell_scalar_halo(
        mesh,
        &mut b.cell_darcy_cond,
        #[cfg(feature = "mpi-routing")]
        comm,
        #[cfg(feature = "mpi-routing")]
        &mut b.dps_halo_send,
        #[cfg(feature = "mpi-routing")]
        &mut b.dps_halo_recv,
        #[cfg(feature = "mpi-routing")]
        &mut b.halo_ops,
    );
    let is_gas = |flag: &[f64], c: usize| flag[c] < 0.0;

    let relabeled = !b.plenum_labeled;
    if relabeled {
        // Seed: every owned gas cell is a plenum candidate unless it owns a
        // physical boundary face on a pressure-pinning side.
        for c in 0..n_total {
            b.plenum_mask[c] = if mesh.is_local_cell(c) && is_gas(&b.cell_darcy_beta_sq, c) {
                1.0
            } else {
                0.0
            };
        }
        {
            let flag = &b.cell_darcy_beta_sq;
            let mask = &mut b.plenum_mask;
            mesh.for_each_face(&mut |f| {
                let Some(patch) = f.patch else {
                    return;
                };
                if !mesh.is_local_cell(f.owner) || !is_gas(flag, f.owner) {
                    return;
                }
                // Unknown patch ids count as pinning (no correction there).
                if pinned.get(patch as usize).copied().unwrap_or(true) {
                    mask[f.owner] = 0.0;
                }
            });
        }
        // Jacobi flood fill of the "pinned" (mask 0) label through gas-gas
        // faces until no owned cell changes on any rank.
        for _ in 0..n_total.max(1) * 4 {
            exchange_cell_scalar_halo(
                mesh,
                &mut b.plenum_mask,
                #[cfg(feature = "mpi-routing")]
                comm,
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_send,
                #[cfg(feature = "mpi-routing")]
                &mut b.dps_halo_recv,
                #[cfg(feature = "mpi-routing")]
                &mut b.halo_ops,
            );
            let mut changed = 0.0_f64;
            {
                let flag = &b.cell_darcy_beta_sq;
                let mask = &mut b.plenum_mask;
                // Read the halo-exchanged column into the change test only;
                // pinning is monotone (1 -> 0), so in-place updates within a
                // pass only speed propagation and the fixed point is unique.
                mesh.for_each_face(&mut |f| {
                    if f.patch.is_some() || !is_gas(flag, f.owner) || !is_gas(flag, f.other) {
                        return;
                    }
                    let (a, o) = (mask[f.owner], mask[f.other]);
                    if a > 0.0 && o == 0.0 && mesh.is_local_cell(f.owner) {
                        mask[f.owner] = 0.0;
                        changed += 1.0;
                    }
                    if o > 0.0 && a == 0.0 && mesh.is_local_cell(f.other) {
                        mask[f.other] = 0.0;
                        changed += 1.0;
                    }
                });
            }
            #[cfg(feature = "mpi-routing")]
            if let Some(comm_res) = comm {
                if comm_res.size() > 1 {
                    changed = comm_res.0.all_reduce_sum_f64(changed);
                }
            }
            if changed == 0.0 {
                break;
            }
        }
        exchange_cell_scalar_halo(
            mesh,
            &mut b.plenum_mask,
            #[cfg(feature = "mpi-routing")]
            comm,
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_send,
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_recv,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_ops,
        );
        #[allow(unused_mut)]
        let mut n_plenum = (0..n_total)
            .filter(|&c| mesh.is_local_cell(c) && b.plenum_mask[c] > 0.0)
            .count() as f64;
        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm {
            if comm_res.size() > 1 {
                n_plenum = comm_res.0.all_reduce_sum_f64(n_plenum);
            }
        }
        b.plenum_n_cells = n_plenum.round() as usize;
        // Until the Darcy coefficients are deposited every cell looks like
        // gas; keep relabelling until at least one porous cell exists.
        #[allow(unused_mut)]
        let mut n_porous = (0..n_total)
            .filter(|&c| mesh.is_local_cell(c) && b.cell_darcy_beta_sq[c] >= 0.0)
            .count() as f64;
        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm {
            if comm_res.size() > 1 {
                n_porous = comm_res.0.all_reduce_sum_f64(n_porous);
            }
        }
        b.plenum_labeled = n_porous > 0.0;
    }

    // Plenum / porous interface half-cell conductance (diagnostic only), each
    // face counted once on the rank that owns its plenum cell.
    #[allow(unused_mut)]
    let mut g_half = 0.0_f64;
    {
        let mask = &b.plenum_mask;
        let cond = &b.cell_darcy_cond;
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                return;
            }
            let (pl, pb) = if mask[f.owner] > 0.0 && cond[f.other] > 0.0 {
                (f.owner, f.other)
            } else if mask[f.other] > 0.0 && cond[f.owner] > 0.0 {
                (f.other, f.owner)
            } else {
                return;
            };
            if !mesh.is_local_cell(pl) {
                return;
            }
            let (area, _, d_pb) = face_area_and_half_distances(mesh, f, pl, pb);
            if area > 0.0 && d_pb > 0.0 {
                g_half += cond[pb] * area / d_pb;
            }
        });
    }
    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm {
        if comm_res.size() > 1 {
            g_half = comm_res.0.all_reduce_sum_f64(g_half);
        }
    }
    b.plenum_half_cell_conductance = g_half;
    if !path {
        b.plenum_conductance = g_half;
        return;
    }

    // Series path conductance from the plenum to the pinned gas: refreshed
    // whenever the plenum is (re)labelled and every
    // `PLENUM_PATH_REFRESH_CALLS` calls (the Darcy mobility `ρ ε² / γ` drifts
    // only with the slowly varying intrinsic density).
    b.plenum_path_age += 1;
    if !b.plenum_labeled {
        b.plenum_conductance = 0.0;
        return;
    }
    if relabeled || b.plenum_conductance <= 0.0 || b.plenum_path_age >= PLENUM_PATH_REFRESH_CALLS {
        b.plenum_path_age = 0;
        b.plenum_conductance = solve_plenum_path_conductance(
            mesh,
            pinned,
            b,
            #[cfg(feature = "mpi-routing")]
            comm,
        );
    }
}

/// Number of plenum-update calls between two path conductance solves.
const PLENUM_PATH_REFRESH_CALLS: usize = 50;
/// Relative residual target of the path conductance CG solve.
const PLENUM_PATH_CG_RTOL: f64 = 1e-10;
/// Iteration cap of the path conductance CG solve.
const PLENUM_PATH_CG_MAX_ITERS: usize = 4000;

/// `(|A_f|, |x_f - x_a|, |x_f - x_b|)` of a face between cells `a` and `b`.
fn face_area_and_half_distances<M: FvMesh>(
    mesh: &M,
    f: &field_core::Face,
    a: usize,
    b: usize,
) -> (f64, f64, f64) {
    let n = f.area_normal;
    let area = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let dist = |c: usize| {
        let x = mesh.cell_centroid(c);
        let d = [f.centroid[0] - x[0], f.centroid[1] - x[1], f.centroid[2] - x[2]];
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
    };
    (area, dist(a), dist(b))
}

/// Series Darcy path conductance `G = dṀ_out / dp_plenum` \[kg/(s Pa)\] from the
/// plenum to the gas connected to a pressure-pinning side.
///
/// Solves the linearised steady Darcy mass balance `∇·(λ ∇φ) = 0` over the
/// porous cells (`λ = ρ ε² / γ = cell_darcy_cond`) with `φ = 1` in the plenum
/// and `φ = 0` in non-plenum gas and on pressure-pinning boundary faces of
/// porous cells (all other boundary faces are no-flux). The two-point face
/// transmissibility is the series (harmonic) form
/// `T_f = |A_f| / (d_a / λ_a + d_b / λ_b)` between porous cells and
/// `|A_f| λ_b / d_b` between a porous cell and gas, whose own resistance is
/// neglected. Then `G = Σ_{plenum faces} T_f (1 - φ_b)`.
///
/// Why: the half-cell `λ_b |A_f| / d_b` of the first porous cell measures only
/// the smeared, weakly porous slab edge cell and over-estimates `G` by the
/// ratio of the whole slab's resistance to that half cell's (measured `≈ 340×`
/// on the 10 kPa channel), so the Newton step `ω Ṁ / G` was that much too
/// small. The series solve includes every cell on the path.
///
/// Jacobi-preconditioned CG (the operator is symmetric positive definite on
/// every porous component that touches a Dirichlet cell; a floating
/// component has zero right-hand side and stays at `φ = 0`). Matrix-free over
/// `for_each_face`, one halo exchange of the search direction and three
/// all-reduced dot products per iteration, so 1/2/4-rank results agree to
/// round-off. SoA; after the first call (which sizes the CG columns and the
/// halo staging columns) this crate's code does not allocate: the halo batch
/// is built on the stack (see `exchange_cell_scalar_halo`). The MPI
/// backend's own `sendrecv_batch_f64_into` still builds its request list
/// inside `grass_mpi`, which is outside this crate.
///
/// Inputs are the `QuasiSteadySoaBuffers` columns `cell_darcy_cond` (`> 0`
/// marks a porous cell), `cell_darcy_beta_sq` (`< 0` marks pure gas) and
/// `plenum_mask` (`> 0` marks the plenum); `pinned[side]` says whether a
/// physical boundary side prescribes pressure. Public so the solve can be
/// checked in isolation; the quasi-steady driver calls it itself.
pub fn solve_plenum_path_conductance<M: FvMesh>(
    mesh: &M,
    pinned: [bool; 6],
    b: &mut QuasiSteadySoaBuffers,
    #[cfg(feature = "mpi-routing")] comm: Option<&CommResource>,
) -> f64 {
    let n_total = mesh.n_cells_total();
    for col in [
        &mut b.plenum_phi,
        &mut b.plenum_cg_r,
        &mut b.plenum_cg_p,
        &mut b.plenum_cg_ap,
        &mut b.plenum_cg_diag,
    ] {
        if col.len() < n_total {
            col.resize(n_total, 0.0);
        }
        col[..n_total].fill(0.0);
    }
    #[cfg(feature = "mpi-routing")]
    let all_sum = |x: f64| -> f64 {
        match comm {
            Some(c) if c.size() > 1 => c.0.all_reduce_sum_f64(x),
            _ => x,
        }
    };
    #[cfg(not(feature = "mpi-routing"))]
    let all_sum = |x: f64| -> f64 { x };

    // Assemble the Jacobi diagonal and the right-hand side (into `r`).
    {
        let flag = &b.cell_darcy_beta_sq;
        let mask = &b.plenum_mask;
        let cond = &b.cell_darcy_cond;
        let diag = &mut b.plenum_cg_diag;
        let rhs = &mut b.plenum_cg_r;
        mesh.for_each_face(&mut |f| {
            let (o, n) = (f.owner, f.other);
            let po = cond[o] > 0.0;
            if let Some(patch) = f.patch {
                // Pressure-pinning boundary face of a porous cell: φ = 0.
                if po && pinned.get(patch as usize).copied().unwrap_or(true) {
                    let (area, d_o, _) = face_area_and_half_distances(mesh, f, o, o);
                    if area > 0.0 && d_o > 0.0 {
                        diag[o] += cond[o] * area / d_o;
                    }
                }
                return;
            }
            let pn = cond[n] > 0.0;
            if po && pn {
                let (area, d_o, d_n) = face_area_and_half_distances(mesh, f, o, n);
                let res = d_o / cond[o] + d_n / cond[n];
                if area > 0.0 && res > 0.0 {
                    let t = area / res;
                    if mesh.is_local_cell(o) {
                        diag[o] += t;
                    }
                    if mesh.is_local_cell(n) {
                        diag[n] += t;
                    }
                }
                return;
            }
            let (pb, g) = if po {
                (o, n)
            } else if pn {
                (n, o)
            } else {
                return;
            };
            if !mesh.is_local_cell(pb) || flag[g] >= 0.0 {
                return;
            }
            let (area, _, d_b) = face_area_and_half_distances(mesh, f, g, pb);
            if area > 0.0 && d_b > 0.0 {
                let t = area * cond[pb] / d_b;
                diag[pb] += t;
                if mask[g] > 0.0 {
                    rhs[pb] += t;
                }
            }
        });
    }

    // Jacobi-preconditioned CG from φ = 0 (so r = rhs): p = z = r / diag.
    let mut b_sq = 0.0_f64;
    let mut rz = 0.0_f64;
    for c in 0..n_total {
        let d = b.plenum_cg_diag[c];
        if !mesh.is_local_cell(c) || d <= 0.0 {
            b.plenum_cg_r[c] = 0.0;
            continue;
        }
        let r = b.plenum_cg_r[c];
        let z = r / d;
        b.plenum_cg_p[c] = z;
        b_sq += r * r;
        rz += r * z;
    }
    let b_sq = all_sum(b_sq);
    let mut rz = all_sum(rz);
    b.plenum_path_cg_iters = 0;
    b.plenum_path_cg_rel_res = 0.0;
    if !(b_sq > 0.0 && b_sq.is_finite()) {
        return 0.0;
    }
    let tol_sq = PLENUM_PATH_CG_RTOL * PLENUM_PATH_CG_RTOL * b_sq;
    let mut r_sq = b_sq;
    for it in 0..PLENUM_PATH_CG_MAX_ITERS {
        exchange_cell_scalar_halo(
            mesh,
            &mut b.plenum_cg_p,
            #[cfg(feature = "mpi-routing")]
            comm,
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_send,
            #[cfg(feature = "mpi-routing")]
            &mut b.dps_halo_recv,
            #[cfg(feature = "mpi-routing")]
            &mut b.halo_ops,
        );
        // ap = A p: diagonal part, then the porous-porous off-diagonals.
        for c in 0..n_total {
            b.plenum_cg_ap[c] = if mesh.is_local_cell(c) {
                b.plenum_cg_diag[c] * b.plenum_cg_p[c]
            } else {
                0.0
            };
        }
        {
            let cond = &b.cell_darcy_cond;
            let pv = &b.plenum_cg_p;
            let ap = &mut b.plenum_cg_ap;
            mesh.for_each_face(&mut |f| {
                let (o, n) = (f.owner, f.other);
                if f.patch.is_some() || !(cond[o] > 0.0 && cond[n] > 0.0) {
                    return;
                }
                let (area, d_o, d_n) = face_area_and_half_distances(mesh, f, o, n);
                let res = d_o / cond[o] + d_n / cond[n];
                if !(area > 0.0 && res > 0.0) {
                    return;
                }
                let t = area / res;
                if mesh.is_local_cell(o) {
                    ap[o] -= t * pv[n];
                }
                if mesh.is_local_cell(n) {
                    ap[n] -= t * pv[o];
                }
            });
        }
        let mut p_ap = 0.0_f64;
        for c in 0..n_total {
            if mesh.is_local_cell(c) {
                p_ap += b.plenum_cg_p[c] * b.plenum_cg_ap[c];
            }
        }
        let p_ap = all_sum(p_ap);
        if !(p_ap > 0.0 && p_ap.is_finite()) {
            break;
        }
        let alpha = rz / p_ap;
        let mut r_sq_l = 0.0_f64;
        let mut rz_l = 0.0_f64;
        for c in 0..n_total {
            let d = b.plenum_cg_diag[c];
            if !mesh.is_local_cell(c) || d <= 0.0 {
                continue;
            }
            b.plenum_phi[c] += alpha * b.plenum_cg_p[c];
            let r = b.plenum_cg_r[c] - alpha * b.plenum_cg_ap[c];
            b.plenum_cg_r[c] = r;
            r_sq_l += r * r;
            rz_l += r * r / d;
        }
        r_sq = all_sum(r_sq_l);
        let rz_new = all_sum(rz_l);
        b.plenum_path_cg_iters = it + 1;
        if r_sq <= tol_sq {
            break;
        }
        let beta = rz_new / rz;
        rz = rz_new;
        for c in 0..n_total {
            let d = b.plenum_cg_diag[c];
            b.plenum_cg_p[c] = if mesh.is_local_cell(c) && d > 0.0 {
                b.plenum_cg_r[c] / d + beta * b.plenum_cg_p[c]
            } else {
                0.0
            };
        }
    }
    b.plenum_path_cg_rel_res = (r_sq / b_sq).sqrt();

    // G = Σ_{plenum faces} T_f (1 - φ_b), on the rank owning the porous cell.
    let mut g = 0.0_f64;
    {
        let flag = &b.cell_darcy_beta_sq;
        let mask = &b.plenum_mask;
        let cond = &b.cell_darcy_cond;
        let phi = &b.plenum_phi;
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() {
                return;
            }
            let (o, n) = (f.owner, f.other);
            let (pb, pl) = if cond[o] > 0.0 && flag[n] < 0.0 && mask[n] > 0.0 {
                (o, n)
            } else if cond[n] > 0.0 && flag[o] < 0.0 && mask[o] > 0.0 {
                (n, o)
            } else {
                return;
            };
            if !mesh.is_local_cell(pb) {
                return;
            }
            let (area, _, d_b) = face_area_and_half_distances(mesh, f, pl, pb);
            if area > 0.0 && d_b > 0.0 {
                g += area * cond[pb] / d_b * (1.0 - phi[pb]);
            }
        });
    }
    let g = all_sum(g);
    if g.is_finite() && g > 0.0 {
        g
    } else {
        0.0
    }
}

/// Fill periodic (`local_copies`) and MPI rank-cut halo ghosts of a per-cell
/// scalar SoA column from their owning cells. Allocation-free after the first
/// call: the send / receive staging columns are reused and the `SendRecvOp`
/// list is recycled through `ops` ([`crate::mpi_util::halo_sendrecv_batch`]),
/// so a call per CG iteration of the plenum path solve does not touch the heap.
fn exchange_cell_scalar_halo<M: FvMesh>(
    mesh: &M,
    column: &mut [f64],
    #[cfg(feature = "mpi-routing")] comm: Option<&CommResource>,
    #[cfg(feature = "mpi-routing")] send: &mut Vec<f64>,
    #[cfg(feature = "mpi-routing")] recv: &mut Vec<f64>,
    #[cfg(feature = "mpi-routing")] ops: &mut crate::mpi_util::SendRecvOpsStore,
) {
    let plan = mesh.halo_plan();
    for copy in &plan.local_copies {
        for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
            column[dst] = column[src];
        }
    }
    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm {
        if !plan.is_serial() && !plan.links.is_empty() {
            let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
            let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
            send.resize(total_send, 0.0);
            recv.resize(total_recv, 0.0);
            let mut cursor = 0usize;
            for link in &plan.links {
                for &c in &link.send_cells {
                    send[cursor] = column[c];
                    cursor += 1;
                }
            }
            crate::mpi_util::halo_sendrecv_batch(&*comm_res.0, &plan.links, ops, 1, send, recv);
            let mut rcursor = 0usize;
            for link in &plan.links {
                for &c in &link.recv_cells {
                    column[c] = recv[rcursor];
                    rcursor += 1;
                }
            }
        }
    }
}

/// One Jacobi pass bounding each owned cell's local pseudo-time scale by
/// `ratio * min(neighbor scales)` across every non-boundary face, reading the
/// unmodified, halo-exchanged `scratch` column so the result is independent of
/// face ordering and of the MPI decomposition. Scales never drop below `1.0`.
fn limit_local_dt_scale_by_neighbors<M: FvMesh>(
    mesh: &M,
    scratch: &[f64],
    scale: &mut [f64],
    ratio: f64,
) {
    mesh.for_each_face(&mut |f| {
        if f.patch.is_some() {
            return;
        }
        let s_o = scratch[f.owner];
        let s_n = scratch[f.other];
        if mesh.is_local_cell(f.owner) {
            let cap = (ratio * s_n).max(1.0);
            if scale[f.owner] > cap {
                scale[f.owner] = cap;
            }
        }
        if mesh.is_local_cell(f.other) {
            let cap = (ratio * s_o).max(1.0);
            if scale[f.other] > cap {
                scale[f.other] = cap;
            }
        }
    });
}

// ─── PreUpdate dual-time source & residual-monitoring system ─────────────────

/// Schedule label for [`dual_time_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
///
/// Downstream `PreUpdate` preconditioners (such as
/// [`crate::heat::point_implicit_ltne_pre_update_system`]) order themselves
/// `.after(DUAL_TIME_PRE_UPDATE_LABEL)` so that unscaled discrete PDE residual
/// norms are recorded before any preconditioning and Weiss–Smith / BDF
/// operators compose cleanly.
pub const DUAL_TIME_PRE_UPDATE_LABEL: &str = "peri_cfd_dual_time_pre_update";

/// `MeshScheduleSet::PreUpdate` system for dual-time stepping, exact unscaled
/// PDE residual monitoring, and Weiss–Smith low-Mach preconditioning.
///
/// Runs after all flux (`Flux`) and interphase source (`PostFlux`) systems and
/// immediately before `Update`:
/// 1. When `bufs.active_dt_solid > 0.0`, subtracts the BDF1/BDF2 physical-time
///    derivative `(α_0 U_ε + α_1 U_ε^n + α_2 U_ε^{n-1}) / Δt_solid` from
///    `CfdState.rhs`.
/// 2. On `RkStage::First`, records the exact unscaled dimensionless L2 and L∞
///    norms of `CfdState.rhs` into `bufs.last_residual_l2` /
///    `bufs.last_residual_linf` (scaled by the acoustic timescale so residual
///    magnitudes are directly comparable with or without preconditioning).
/// 3. Applies Weiss–Smith `P⁻¹ = M Γ⁻¹` preconditioning (when active),
///    Melson–Sanetrik–Atkins (1993) diagonal scaling (when dual-time point-
///    implicit scaling is active), and optional cell-local pseudo-timestep
///    scaling `Δτ_c / Δτ_global`.
pub fn dual_time_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Option<Res<EosResource>>,
    solver: Res<SolverState>,
    mut bufs: ResMut<QuasiSteadySoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    let n_total = mesh.n_cells_total();
    bufs.pre_update_active = true;

    let dt_solid = bufs.active_dt_solid;
    let use_dual = dt_solid > 0.0 && bufs.has_u_n && bufs.u_n_rho.len() >= n_total;

    if use_dual {
        let inv_dt = 1.0 / dt_solid;
        let [a0, a1, a2] = bufs.active_alpha;
        let has_nm1 = a2 != 0.0 && bufs.has_u_nm1 && bufs.u_nm1_rho.len() >= n_total;

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u = state.u[c];
            let dt_term = if has_nm1 {
                ConsVar {
                    rho: (a0 * u.rho + a1 * bufs.u_n_rho[c] + a2 * bufs.u_nm1_rho[c]) * inv_dt,
                    rho_u: (a0 * u.rho_u + a1 * bufs.u_n_rho_u[c] + a2 * bufs.u_nm1_rho_u[c])
                        * inv_dt,
                    rho_v: (a0 * u.rho_v + a1 * bufs.u_n_rho_v[c] + a2 * bufs.u_nm1_rho_v[c])
                        * inv_dt,
                    rho_w: (a0 * u.rho_w + a1 * bufs.u_n_rho_w[c] + a2 * bufs.u_nm1_rho_w[c])
                        * inv_dt,
                    rho_e: (a0 * u.rho_e + a1 * bufs.u_n_rho_e[c] + a2 * bufs.u_nm1_rho_e[c])
                        * inv_dt,
                }
            } else {
                ConsVar {
                    rho: (a0 * u.rho + a1 * bufs.u_n_rho[c]) * inv_dt,
                    rho_u: (a0 * u.rho_u + a1 * bufs.u_n_rho_u[c]) * inv_dt,
                    rho_v: (a0 * u.rho_v + a1 * bufs.u_n_rho_v[c]) * inv_dt,
                    rho_w: (a0 * u.rho_w + a1 * bufs.u_n_rho_w[c]) * inv_dt,
                    rho_e: (a0 * u.rho_e + a1 * bufs.u_n_rho_e[c]) * inv_dt,
                }
            };
            state.rhs[c] -= dt_term;
        }
    }

    if solver.rk_stage == RkStage::First && bufs.ref_scales[0] > 0.0 {
        let dt_res_scale = if bufs.last_dt_acoustic > 0.0 {
            bufs.last_dt_acoustic
        } else {
            solver.dt
        };
        #[allow(unused_mut)]
        let (mut sum_sq, mut max_abs, mut n_local) =
            bufs.compute_rhs_norms(&*mesh, &state, dt_res_scale);
        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm.as_deref() {
            if comm_res.size() > 1 {
                sum_sq = comm_res.0.all_reduce_sum_f64(sum_sq);
                max_abs = -comm_res.0.all_reduce_min_f64(-max_abs);
                n_local = comm_res.0.all_reduce_sum_f64(n_local as f64).round() as usize;
            }
        }
        let denom = (5 * n_local.max(1)) as f64;
        bufs.last_residual_l2 = (sum_sq / denom).sqrt();
        bufs.last_residual_linf = max_abs;
    }

    // Global plenum pressure correction: relaxed one-unknown Newton step on
    // the raw (unpreconditioned) plenum mass balance, see
    // `WeissSmithPrecondConfig::plenum_pressure_correction` and
    // `plenum_correction_interval`.
    let plenum_omega = match bufs.active_precond {
        LowMachPrecond::WeissSmith(ws)
            if ws.plenum_pressure_correction > 0.0
                && ws.darcy_peclet_cutoff
                && bufs.plenum_labeled
                && bufs.plenum_conductance > 0.0
                && bufs.plenum_mask.len() >= n_total
                && eos.is_some()
                && solver.dt > 0.0 =>
        {
            ws.plenum_pressure_correction.min(1.0)
        }
        _ => 0.0,
    };
    let mut plenum_dp = 0.0_f64;
    let (plenum_interval, use_profile) = match bufs.active_precond {
        LowMachPrecond::WeissSmith(ws) => (
            ws.plenum_correction_interval,
            !ws.plenum_half_cell_step && bufs.plenum_phi.len() >= n_total,
        ),
        LowMachPrecond::None => (0, false),
    };
    if plenum_omega > 0.0 {
        #[allow(unused_mut)]
        let mut m_dot = 0.0_f64;
        let first = solver.rk_stage == RkStage::First;
        if plenum_interval == 0 || first {
            for (c, r) in state.rhs.iter().enumerate().take(n_total) {
                if mesh.is_local_cell(c) {
                    let w = plenum_weight(&bufs, use_profile, c);
                    if w > 0.0 {
                        m_dot += w * mesh.cell_volume(c) * r.rho;
                    }
                }
            }
            #[cfg(feature = "mpi-routing")]
            if let Some(comm_res) = comm.as_deref() {
                if comm_res.size() > 1 {
                    m_dot = comm_res.0.all_reduce_sum_f64(m_dot);
                }
            }
        }
        if first {
            bufs.last_plenum_mdot = m_dot;
        }
        if plenum_interval == 0 {
            // Per-stage step from the instantaneous restricted imbalance.
            if m_dot.is_finite() {
                plenum_dp = plenum_omega * m_dot / bufs.plenum_conductance;
            }
            bufs.last_plenum_dp = plenum_dp;
        } else {
            // Window-averaged step, applied once
            // (held over every RK stage of the firing substep, so the
            // SSP-RK3 stage weights sum to one) every `plenum_interval`
            // substeps.
            if first {
                bufs.plenum_substep_count += 1;
                bufs.plenum_dp_hold = 0.0;
                bufs.plenum_mdot_acc += m_dot;
                if bufs.plenum_substep_count.is_multiple_of(plenum_interval) {
                    let m_mean = bufs.plenum_mdot_acc / plenum_interval as f64;
                    bufs.plenum_mdot_acc = 0.0;
                    if m_mean.is_finite() {
                        bufs.plenum_dp_hold = plenum_omega * m_mean / bufs.plenum_conductance;
                    }
                    bufs.last_plenum_dp = bufs.plenum_dp_hold;
                }
            }
            plenum_dp = bufs.plenum_dp_hold;
        }
    }

    let use_ws = matches!(bufs.active_precond, LowMachPrecond::WeissSmith(_)) && eos.is_some();
    let use_lts = match bufs.active_precond {
        LowMachPrecond::WeissSmith(ws) => ws.local_time_stepping,
        LowMachPrecond::None => false,
    };
    let use_pi = use_dual && bufs.active_point_implicit_scale;

    if use_ws {
        let eos_ref: &dyn Eos = &*eos.as_deref().unwrap().0;
        let a0 = bufs.active_alpha[0];
        let has_beta = bufs.cell_beta_sq.len() >= n_total;
        let has_lts = use_lts && bufs.local_dt_scale.len() >= n_total;

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let eps = por
                .as_ref()
                .and_then(|p| p.eps.get(c).copied())
                .unwrap_or(1.0)
                .max(1e-12);
            let u_intr = state.u[c] * (1.0 / eps);
            let beta_sq = if has_beta { bufs.cell_beta_sq[c] } else { 1.0 };
            let lts = if has_lts { bufs.local_dt_scale[c] } else { 1.0 };

            if use_pi {
                let sigma = a0 * (solver.dt * lts) / dt_solid;
                let beta_eff_sq = (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0);
                let factor = lts / (1.0 + sigma);
                let r_prec = apply_weiss_smith_precond_inv(state.rhs[c], &u_intr, eos_ref, beta_eff_sq);
                state.rhs[c] = r_prec * factor;
            } else {
                let r_prec = apply_weiss_smith_precond_inv(state.rhs[c], &u_intr, eos_ref, beta_sq);
                state.rhs[c] = if has_lts { r_prec * lts } else { r_prec };
            }
        }
    } else if use_pi {
        let a0 = bufs.active_alpha[0];
        let factor = 1.0 / (1.0 + a0 * solver.dt / dt_solid);
        for (c, rhs_c) in state.rhs.iter_mut().enumerate().take(n_total) {
            if !mesh.is_local_cell(c) {
                continue;
            }
            *rhs_c = *rhs_c * factor;
        }
    }

    // Applied by `plenum_correction_pre_update_system`, after every
    // downstream PreUpdate preconditioner (see its doc comment).
    bufs.plenum_stage_dp = plenum_dp;
    bufs.plenum_stage_profile = use_profile;
}

/// Schedule label for [`plenum_correction_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
pub const PLENUM_CORRECTION_LABEL: &str = "peri_cfd_plenum_correction";

/// `MeshScheduleSet::PreUpdate` system applying the plenum correction
/// increment `w_c δp` computed by [`dual_time_pre_update_system`]
/// (`bufs.plenum_stage_dp`; see
/// `WeissSmithPrecondConfig::plenum_pressure_correction`) to `CfdState.rhs`.
///
/// Runs after [`DUAL_TIME_PRE_UPDATE_LABEL`], [`DARCY_PRESSURE_SMOOTHER_LABEL`],
/// [`crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL`] and
/// [`crate::drag::POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL`]. Why: the increment
/// is already a Newton update, not a residual. On porous cells the Darcy
/// pressure smoother rescales the pressure residual (by up to
/// `darcy_pressure_smoother_max_eta`) and the point-implicit preconditioners
/// rescale the rows, so an increment injected before them is amplified and
/// the profile step diverges even at `ω = 0.002` (measured, 10 kPa channel).
/// Gas cells are untouched by those operators, so the plenum-only ablation
/// step is unaffected by the move.
pub fn plenum_correction_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Option<Res<EosResource>>,
    solver: Res<SolverState>,
    bufs: Res<QuasiSteadySoaBuffers>,
) {
    let plenum_dp = bufs.plenum_stage_dp;
    let use_profile = bufs.plenum_stage_profile;
    let n_total = mesh.n_cells_total();
    if plenum_dp == 0.0 || eos.is_none() || solver.dt <= 0.0 || solver.dt.is_nan() || bufs.plenum_mask.len() < n_total {
        return;
    }
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.get::<PorosityField>();
    if plenum_dp != 0.0 {
        // Isentropic pressure-subspace increment `δU_ε = ε δp / c² [1, u, v, w, H]`
        // spread over this RK stage (`Δτ = solver.dt`), capped at ±20 % of p.
        let eos_ref: &dyn Eos = &*eos.as_deref().unwrap().0;
        let inv_dt = 1.0 / solver.dt;
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let w = plenum_weight(&bufs, use_profile, c);
            if w <= 0.0 {
                continue;
            }
            let eps = por
                .as_ref()
                .and_then(|p| p.eps.get(c).copied())
                .unwrap_or(1.0)
                .max(1e-12);
            let u_intr = state.u[c] * (1.0 / eps);
            if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
                continue;
            }
            let p = eos_ref.pressure(&u_intr).max(0.0);
            let c2 = eos_ref.sound_speed(&u_intr).powi(2);
            if !(p > 0.0 && c2 > 0.0) {
                continue;
            }
            let dp = (w * plenum_dp).clamp(-0.2 * p, 0.2 * p);
            let a = eps * dp / c2 * inv_dt;
            let inv_rho = 1.0 / u_intr.rho;
            let h_tot = (u_intr.rho_e + p) * inv_rho;
            let r = &mut state.rhs[c];
            r.rho += a;
            r.rho_u += a * u_intr.rho_u * inv_rho;
            r.rho_v += a * u_intr.rho_v * inv_rho;
            r.rho_w += a * u_intr.rho_w * inv_rho;
            r.rho_e += a * h_tot;
        }
    }
}

/// Coarse basis weight `w_c` of the plenum correction: `1` on the plenum,
/// the path potential `φ_c ∈ [0, 1]` on porous cells when `profile`, `0`
/// elsewhere (see `WeissSmithPrecondConfig::plenum_pressure_correction`).
#[inline]
fn plenum_weight(bufs: &QuasiSteadySoaBuffers, profile: bool, c: usize) -> f64 {
    if bufs.plenum_mask[c] > 0.0 {
        1.0
    } else if profile {
        bufs.plenum_phi[c].clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Schedule label for [`darcy_pressure_smoother_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate`.
///
/// Runs strictly after [`DUAL_TIME_PRE_UPDATE_LABEL`] and strictly before
/// [`crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL`] when
/// `WeissSmithPrecondConfig::darcy_pressure_smoother_cfl > 0.0`, so that
/// [`crate::heat::PointImplicitLtnePlugin`] observes the current-stage
/// `dps_dt_diff` and `dps_sigma_diff` on every RK stage (including step 1).
pub const DARCY_PRESSURE_SMOOTHER_LABEL: &str = "peri_cfd_darcy_pressure_smoother";

/// In-place single-RHS Thomas tridiagonal solver for a strictly diagonally
/// dominant system `sub[i] x[i-1] + diag[i] x[i] + sup[i] x[i+1] = rhs[i]`
/// of length `n` (`x` written into `out`). Zero heap allocations.
#[inline]
pub fn solve_tridiagonal_thomas_in_place(
    n: usize,
    sub: &[f64],
    diag: &[f64],
    sup: &[f64],
    rhs: &[f64],
    cprime: &mut [f64],
    out: &mut [f64],
) {
    if n == 0 {
        return;
    }
    let inv_b0 = 1.0 / diag[0].max(1e-30);
    cprime[0] = if n > 1 { sup[0] * inv_b0 } else { 0.0 };
    out[0] = rhs[0] * inv_b0;
    for i in 1..n {
        let denom = (diag[i] - sub[i] * cprime[i - 1]).max(1e-30);
        let inv_d = 1.0 / denom;
        cprime[i] = if i + 1 < n { sup[i] * inv_d } else { 0.0 };
        out[i] = (rhs[i] - sub[i] * out[i - 1]) * inv_d;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        out[i] -= cprime[i] * out[i + 1];
    }
}

/// Three-RHS local Thomas solve for exact MPI-partitioned tridiagonal
/// substructuring (`A_r y = rhs`, `A_r v = -a0 e_0`, `A_r w = -cnm1 e_{n-1}`).
#[cfg(feature = "mpi-routing")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn solve_tridiagonal_thomas_3rhs(
    n: usize,
    sub: &[f64],
    diag: &[f64],
    sup: &[f64],
    rhs: &[f64],
    a0: f64,
    cnm1: f64,
    cprime: &mut [f64],
    y: &mut [f64],
    v: &mut [f64],
    w: &mut [f64],
) {
    if n == 0 {
        return;
    }
    let inv_b0 = 1.0 / diag[0].max(1e-30);
    cprime[0] = if n > 1 { sup[0] * inv_b0 } else { 0.0 };
    y[0] = rhs[0] * inv_b0;
    v[0] = (-a0) * inv_b0;
    w[0] = if n == 1 { (-cnm1) * inv_b0 } else { 0.0 };
    for i in 1..n {
        let denom = (diag[i] - sub[i] * cprime[i - 1]).max(1e-30);
        let inv_d = 1.0 / denom;
        cprime[i] = if i + 1 < n { sup[i] * inv_d } else { 0.0 };
        y[i] = (rhs[i] - sub[i] * y[i - 1]) * inv_d;
        v[i] = (-sub[i] * v[i - 1]) * inv_d;
        let w_rhs = if i + 1 == n { -cnm1 } else { 0.0 };
        w[i] = (w_rhs - sub[i] * w[i - 1]) * inv_d;
    }
    for i in (0..n.saturating_sub(1)).rev() {
        let cp = cprime[i];
        y[i] -= cp * y[i + 1];
        v[i] -= cp * v[i + 1];
        w[i] -= cp * w[i + 1];
    }
}

#[inline]
fn harmonic_diff(a: f64, b: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        2.0 * a * b / (a + b)
    } else {
        0.0
    }
}

/// `MeshScheduleSet::PreUpdate` system implementing the Darcy-diffusion-aware
/// implicit ADI / tridiagonal pressure-diffusion residual smoother for
/// low-pressure, low-Mach stiff porous flows.
///
/// Acts strictly on the scalar pressure residual subspace
/// `R_p = w_p^T R` along `v_p = [1, u, v, w, H]^T`, solving the strictly
/// diagonally dominant ADI tridiagonal operator
/// `(I - Δτ_diff ∇·(D_lhs ∇)) R_p* = η_c R_p` on active porous cells while
/// acting as the exact identity on pure-gas cells (`γ_cell == 0`).
///
/// Guarantees:
/// 1. Exact steady-state and dual-time fixed-point preservation (`R == 0 => R* == 0`).
/// 2. Zero perturbation of the velocity subspace (`r_mom - u r_rho` unchanged).
/// 3. Exact 1/2/4-rank MPI decomposition invariance via exact partitioned
///    tridiagonal substructuring along split axes.
/// 4. Allocation-free SoA hot loops with no `f64` atomics.
#[allow(clippy::too_many_arguments)]
pub fn darcy_pressure_smoother_pre_update_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Option<Res<EosResource>>,
    solver: Res<SolverState>,
    drag_cfg: Option<Res<DragConfig>>,
    drag_law: Option<Res<DragPrecondLaw>>,
    forces: Option<Res<InterphaseForceField>>,
    mut bufs: ResMut<QuasiSteadySoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let LowMachPrecond::WeissSmith(ws) = bufs.active_precond else {
        return;
    };
    if !(ws.darcy_pressure_smoother_cfl > 0.0 && ws.darcy_pressure_smoother_cfl.is_finite()) {
        return;
    }
    let Some(eos_res) = eos else {
        return;
    };
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }

    let eos_ref: &dyn Eos = &*eos_res.0;
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let bufs = &mut *bufs;
    let n_total = mesh.n_cells_total();
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let max_line = ni.max(nj).max(nk).max(1);

    bufs.ensure_mesh_geometry(&*mesh);
    bufs.ensure_dps_size(n_total, max_line);

    let use_lts = ws.local_time_stepping && bufs.local_dt_scale.len() >= n_total;
    let has_beta = bufs.cell_beta_sq.len() >= n_total;
    let dt_solid = bufs.active_dt_solid;
    let use_pi = dt_solid > 0.0
        && bufs.has_u_n
        && bufs.u_n_rho.len() >= n_total
        && bufs.active_point_implicit_scale;
    let a0 = bufs.active_alpha[0];
    let cfl_diff = ws.darcy_pressure_smoother_cfl;
    let eta_max = ws.darcy_pressure_smoother_max_eta.max(1.0);

    let mu = drag_cfg.as_deref().map_or(0.0, |dc| dc.viscosity.max(0.0));
    let phi_min = drag_cfg.as_deref().map_or(1e-6, |dc| dc.phi_min);
    let deposited_forces = forces
        .as_deref()
        .filter(|f| f.has_deposited_gamma_cell(n_total));
    let fallback_law = drag_law.as_deref();

    bufs.dps_diff_x[..n_total].fill(0.0);
    bufs.dps_diff_y[..n_total].fill(0.0);
    bufs.dps_diff_z[..n_total].fill(0.0);

    let mut any_active_local = false;

    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            bufs.dps_rp[c] = 0.0;
            bufs.dps_eta[c] = 1.0;
            bufs.dps_dt_diff[c] = 0.0;
            bufs.dps_sigma_diff[c] = 0.0;
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
        let u_intr = state.u[c] * (1.0 / eps);
        if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
            bufs.dps_rp[c] = 0.0;
            bufs.dps_eta[c] = 1.0;
            bufs.dps_dt_diff[c] = 0.0;
            bufs.dps_sigma_diff[c] = 0.0;
            continue;
        }
        let inv_rho = 1.0 / u_intr.rho;
        let ux = u_intr.rho_u * inv_rho;
        let uy = u_intr.rho_v * inv_rho;
        let uz = u_intr.rho_w * inv_rho;
        let q2 = ux * ux + uy * uy + uz * uz;
        let p = eos_ref.pressure(&u_intr).max(1e-30);
        let c_snd = eos_ref.sound_speed(&u_intr).max(1e-12);
        let c2 = c_snd * c_snd;
        let gamma = (c2 * u_intr.rho / p).clamp(1.01, 3.0);
        let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
        let e_ideal = p * inv_rho / (gamma - 1.0);
        let h_total = (u_intr.rho_e + p) * inv_rho;

        let rhs = state.rhs[c];
        let r_p = (gamma - 1.0)
            * (rhs.rho_e
                - (ux * rhs.rho_u + uy * rhs.rho_v + uz * rhs.rho_w)
                + (0.5 * q2 - e_int + e_ideal) * rhs.rho);

        bufs.dps_rp[c] = r_p;
        bufs.dps_c2[c] = c2;
        bufs.dps_ux[c] = ux;
        bufs.dps_uy[c] = uy;
        bufs.dps_uz[c] = uz;
        bufs.dps_h_tot[c] = h_total;

        let g_diag = if let Some(f_res) = deposited_forces {
            let g = f_res.deposited_gamma_cell_tensor(c);
            [g[0].max(0.0), g[1].max(0.0), g[2].max(0.0)]
        } else if let Some(law) = fallback_law {
            if 1.0 - eps > phi_min && mu > 0.0 {
                let g = law.0.beta_df_tangent_tensor_global(
                    eps,
                    u_intr.rho,
                    mu,
                    [ux, uy, uz],
                );
                [g[0].max(0.0), g[1].max(0.0), g[2].max(0.0)]
            } else {
                [0.0; 3]
            }
        } else {
            [0.0; 3]
        };

        let gamma_max = g_diag[0].max(g_diag[1]).max(g_diag[2]);
        let inv_h_max = bufs.inv_hx[c].max(bufs.inv_hy[c]).max(bufs.inv_hz[c]);
        if gamma_max <= 0.0 || !gamma_max.is_finite() || inv_h_max <= 0.0 {
            bufs.dps_eta[c] = 1.0;
            bufs.dps_dt_diff[c] = 0.0;
            bufs.dps_sigma_diff[c] = 0.0;
            continue;
        }

        let h_c = 1.0 / inv_h_max;
        let st_d = (gamma_max * h_c) / (eps * u_intr.rho * c_snd);
        let blend = (st_d * st_d) / (1.0 + st_d * st_d);
        if blend <= 1e-6 {
            bufs.dps_eta[c] = 1.0;
            bufs.dps_dt_diff[c] = 0.0;
            bufs.dps_sigma_diff[c] = 0.0;
            continue;
        }

        let beta_sq = if has_beta { bufs.cell_beta_sq[c] } else { 1.0 };
        let lts = if use_lts { bufs.local_dt_scale[c] } else { 1.0 };
        let dt_c = dt * lts;
        let sigma = if use_pi { a0 * dt_c / dt_solid } else { 0.0 };
        let beta_eff_sq = if use_pi {
            (beta_sq * (1.0 + sigma) / (1.0 + sigma * beta_sq)).clamp(1e-8, 1.0)
        } else {
            beta_sq
        };
        let dt_base = (beta_eff_sq * dt_c) / (1.0 + sigma);

        // Isentropic Darcy pressure diffusivity upper bound per axis plus HLLC
        // numerical pressure diffusivity `0.5 * c * h_d` for unconditional
        // implicit stability.
        let eps_rho_c2 = eps * u_intr.rho * c2;
        let d_p_min = eps_rho_c2 / gamma_max;
        let nu_d = (dt_base * d_p_min) * (inv_h_max * inv_h_max);
        let eta_raw = if nu_d > 0.0 { cfl_diff / nu_d } else { 1.0 };

        // Convective CFL cap on `dt_diff = eta * dt_base` so advective pressure
        // transport remains stable at any Mach number.
        let u_mag = q2.sqrt();
        let dt_conv_cap = 0.5 * h_c / (u_mag + 1e-12);
        let eta_conv = if dt_base > 0.0 {
            (dt_conv_cap / dt_base).max(1.0)
        } else {
            1.0
        };

        // Positivity guard on cold-start / acoustic-jump transients: cap `eta`
        // so the amplified cell pressure step never exceeds 20% of static
        // pressure `p`, preventing negative pressure on initial discontinuities
        // while allowing full amplification once velocity relaxes to Darcy balance.
        let dp_step = (dt * r_p).abs();
        let eta_pos = if dp_step > 0.0 {
            (0.2 * p / dp_step).max(1.0)
        } else {
            eta_max
        };

        let eta_capped = eta_raw.min(eta_conv).min(eta_pos).min(eta_max).max(1.0);
        let eta = 1.0 + blend * (eta_capped - 1.0);
        if eta <= 1.0 + 1e-9 {
            bufs.dps_eta[c] = 1.0;
            bufs.dps_dt_diff[c] = 0.0;
            bufs.dps_sigma_diff[c] = 0.0;
            continue;
        }

        let dt_diff = eta * dt_base;
        let sigma_diff = if use_pi {
            // Extra BDF diagonal beyond the `1/(1 + sigma)` already applied in
            // `dual_time_pre_update_system`: `(1 + sigma_diff) / (1 + sigma) - 1`.
            (a0 * dt_diff / dt_solid - sigma).max(0.0) / (1.0 + sigma)
        } else {
            0.0
        };

        bufs.dps_eta[c] = eta;
        bufs.dps_dt_diff[c] = dt_diff;
        bufs.dps_sigma_diff[c] = sigma_diff;

        if bufs.inv_hx[c] > 0.0 {
            let hx = 1.0 / bufs.inv_hx[c];
            let dp_x = if g_diag[0] > 0.0 {
                eps_rho_c2 / g_diag[0]
            } else {
                d_p_min
            };
            bufs.dps_diff_x[c] = dp_x + 0.5 * c_snd * hx;
        }
        if bufs.inv_hy[c] > 0.0 {
            let hy = 1.0 / bufs.inv_hy[c];
            let dp_y = if g_diag[1] > 0.0 {
                eps_rho_c2 / g_diag[1]
            } else {
                d_p_min
            };
            bufs.dps_diff_y[c] = dp_y + 0.5 * c_snd * hy;
        }
        if bufs.inv_hz[c] > 0.0 {
            let hz = 1.0 / bufs.inv_hz[c];
            let dp_z = if g_diag[2] > 0.0 {
                eps_rho_c2 / g_diag[2]
            } else {
                d_p_min
            };
            bufs.dps_diff_z[c] = dp_z + 0.5 * c_snd * hz;
        }
        any_active_local = true;
    }

    #[allow(unused_mut)]
    let mut any_active = any_active_local;
    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if comm_res.size() > 1 {
            let g = comm_res
                .0
                .all_reduce_sum_f64(if any_active_local { 1.0 } else { 0.0 });
            any_active = g > 0.0;
        }
    }
    if !any_active {
        return;
    }

    // Exchange 1-cell halo of `(dps_diff_x, dps_diff_y, dps_diff_z)` so
    // inter-rank face conductances match 1-rank serial identically.
    let plan = mesh.halo_plan();
    for copy in &plan.local_copies {
        for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
            bufs.dps_diff_x[dst] = bufs.dps_diff_x[src];
            bufs.dps_diff_y[dst] = bufs.dps_diff_y[src];
            bufs.dps_diff_z[dst] = bufs.dps_diff_z[src];
        }
    }
    #[cfg(feature = "mpi-routing")]
    let mut axis_neighbors: [(Option<i32>, Option<i32>); 3] = [(None, None); 3];
    #[cfg(feature = "mpi-routing")]
    if let Some(comm_res) = comm.as_deref() {
        if !plan.is_serial() && !plan.links.is_empty() {
            const STRIDE: usize = 3;
            let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
            let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
            bufs.dps_halo_send.resize(total_send * STRIDE, 0.0);
            bufs.dps_halo_recv.resize(total_recv * STRIDE, 0.0);
            let mut cursor = 0usize;
            for link in &plan.links {
                for &c in &link.send_cells {
                    bufs.dps_halo_send[cursor] = bufs.dps_diff_x[c];
                    bufs.dps_halo_send[cursor + 1] = bufs.dps_diff_y[c];
                    bufs.dps_halo_send[cursor + 2] = bufs.dps_diff_z[c];
                    cursor += STRIDE;
                }
            }
            crate::mpi_util::halo_sendrecv_batch(
                &*comm_res.0,
                &plan.links,
                &mut bufs.halo_ops,
                STRIDE,
                &bufs.dps_halo_send,
                &mut bufs.dps_halo_recv,
            );
            let mut rcursor = 0usize;
            for link in &plan.links {
                for &c in &link.recv_cells {
                    bufs.dps_diff_x[c] = bufs.dps_halo_recv[rcursor];
                    bufs.dps_diff_y[c] = bufs.dps_halo_recv[rcursor + 1];
                    bufs.dps_diff_z[c] = bufs.dps_halo_recv[rcursor + 2];
                    rcursor += STRIDE;
                }
            }

            // Detect per-axis MPI neighbor ranks from the halo plan.
            let my_rank = comm_res.rank();
            let probe = [
                (mesh.idx_raw(ng - 1, ng, ng), mesh.idx_raw(ng + ni, ng, ng)),
                (mesh.idx_raw(ng, ng - 1, ng), mesh.idx_raw(ng, ng + nj, ng)),
                (mesh.idx_raw(ng, ng, ng - 1), mesh.idx_raw(ng, ng, ng + nk)),
            ];
            for (axis, &(c_lo, c_hi)) in probe.iter().enumerate() {
                for link in &plan.links {
                    if link.rank == my_rank {
                        continue;
                    }
                    if link.recv_cells.contains(&c_lo) {
                        axis_neighbors[axis].0 = Some(link.rank);
                    }
                    if link.recv_cells.contains(&c_hi) {
                        axis_neighbors[axis].1 = Some(link.rank);
                    }
                }
            }
        }
    }

    // Apply amplification `η_c` once before ADI coordinate line sweeps.
    for c in 0..n_total {
        if mesh.is_local_cell(c) {
            bufs.dps_rp[c] *= bufs.dps_eta[c];
        }
    }

    // ADI coordinate-line tridiagonal sweeps over active axes.
    let dims = [ni, nj, nk];
    for (axis, &n_line) in dims.iter().enumerate() {
        #[cfg(feature = "mpi-routing")]
        let (lo_rank, hi_rank) = axis_neighbors[axis];
        #[cfg(not(feature = "mpi-routing"))]
        let (lo_rank, hi_rank): (Option<i32>, Option<i32>) = (None, None);

        let is_split = lo_rank.is_some() || hi_rank.is_some();
        if n_line <= 1 && !is_split {
            continue;
        }

        let (t1_len, t2_len) = match axis {
            0 => (nj, nk),
            1 => (ni, nk),
            _ => (ni, nj),
        };
        #[cfg(feature = "mpi-routing")]
        let n_lines = t1_len * t2_len;

        let cell_at = |a: usize, t1: usize, t2: usize| -> usize {
            match axis {
                0 => mesh.idx_raw(a + ng, t1 + ng, t2 + ng),
                1 => mesh.idx_raw(t1 + ng, a + ng, t2 + ng),
                _ => mesh.idx_raw(t1 + ng, t2 + ng, a + ng),
            }
        };
        #[cfg(feature = "mpi-routing")]
        let ghost_lo_at = |t1: usize, t2: usize| -> usize {
            match axis {
                0 => mesh.idx_raw(ng - 1, t1 + ng, t2 + ng),
                1 => mesh.idx_raw(t1 + ng, ng - 1, t2 + ng),
                _ => mesh.idx_raw(t1 + ng, t2 + ng, ng - 1),
            }
        };
        #[cfg(feature = "mpi-routing")]
        let ghost_hi_at = |t1: usize, t2: usize| -> usize {
            match axis {
                0 => mesh.idx_raw(ng + ni, t1 + ng, t2 + ng),
                1 => mesh.idx_raw(t1 + ng, ng + nj, t2 + ng),
                _ => mesh.idx_raw(t1 + ng, t2 + ng, ng + nk),
            }
        };

        if !is_split {
            // Fast serial / unsplit-axis Thomas sweep (zero MPI comm).
            for t2 in 0..t2_len {
                for t1 in 0..t1_len {
                    for a in 0..n_line {
                        let c = cell_at(a, t1, t2);
                        let diff_c = match axis {
                            0 => bufs.dps_diff_x[c],
                            1 => bufs.dps_diff_y[c],
                            _ => bufs.dps_diff_z[c],
                        };
                        let inv_h = match axis {
                            0 => bufs.inv_hx[c],
                            1 => bufs.inv_hy[c],
                            _ => bufs.inv_hz[c],
                        };
                        let dt_diff = bufs.dps_dt_diff[c];
                        if diff_c <= 0.0 || dt_diff <= 0.0 || inv_h <= 0.0 {
                            bufs.dps_sub[a] = 0.0;
                            bufs.dps_diag[a] = 1.0;
                            bufs.dps_sup[a] = 0.0;
                            bufs.dps_rhs[a] = bufs.dps_rp[c];
                            continue;
                        }
                        let fac = dt_diff * inv_h * inv_h;
                        let (g_lo, sub_a) = if a > 0 {
                            let c_lo = cell_at(a - 1, t1, t2);
                            let d_lo = match axis {
                                0 => bufs.dps_diff_x[c_lo],
                                1 => bufs.dps_diff_y[c_lo],
                                _ => bufs.dps_diff_z[c_lo],
                            };
                            if d_lo > 0.0 {
                                let g = fac * harmonic_diff(diff_c, d_lo);
                                (g, -g)
                            } else {
                                (fac * diff_c, 0.0)
                            }
                        } else {
                            (fac * diff_c, 0.0)
                        };
                        let (g_hi, sup_a) = if a + 1 < n_line {
                            let c_hi = cell_at(a + 1, t1, t2);
                            let d_hi = match axis {
                                0 => bufs.dps_diff_x[c_hi],
                                1 => bufs.dps_diff_y[c_hi],
                                _ => bufs.dps_diff_z[c_hi],
                            };
                            if d_hi > 0.0 {
                                let g = fac * harmonic_diff(diff_c, d_hi);
                                (g, -g)
                            } else {
                                (fac * diff_c, 0.0)
                            }
                        } else {
                            (fac * diff_c, 0.0)
                        };
                        bufs.dps_sub[a] = sub_a;
                        bufs.dps_diag[a] = 1.0 + bufs.dps_sigma_diff[c] + g_lo + g_hi;
                        bufs.dps_sup[a] = sup_a;
                        bufs.dps_rhs[a] = bufs.dps_rp[c];
                    }

                    solve_tridiagonal_thomas_in_place(
                        n_line,
                        &bufs.dps_sub,
                        &bufs.dps_diag,
                        &bufs.dps_sup,
                        &bufs.dps_rhs,
                        &mut bufs.dps_cprime,
                        &mut bufs.dps_y,
                    );
                    for a in 0..n_line {
                        let c = cell_at(a, t1, t2);
                        bufs.dps_rp[c] = bufs.dps_y[a];
                    }
                }
            }
        } else {
            // Exact MPI-partitioned tridiagonal substructuring (matches 1-rank
            // serial Thomas to machine precision for any rank count).
            #[cfg(feature = "mpi-routing")]
            if let Some(comm_res) = comm.as_deref() {
                if bufs.dps_line_y.len() != n_total {
                    bufs.dps_line_y.resize(n_total, 0.0);
                    bufs.dps_line_v.resize(n_total, 0.0);
                    bufs.dps_line_w.resize(n_total, 0.0);
                }
                if bufs.dps_mpi_y0.len() < n_lines {
                    bufs.dps_mpi_y0.resize(n_lines, 0.0);
                    bufs.dps_mpi_v0.resize(n_lines, 0.0);
                    bufs.dps_mpi_w0.resize(n_lines, 0.0);
                    bufs.dps_mpi_yn.resize(n_lines, 0.0);
                    bufs.dps_mpi_vn.resize(n_lines, 0.0);
                    bufs.dps_mpi_wn.resize(n_lines, 0.0);
                    bufs.dps_mpi_y0_tilde.resize(n_lines, 0.0);
                    bufs.dps_mpi_w0_tilde.resize(n_lines, 0.0);
                    bufs.dps_mpi_alpha_prev.resize(n_lines, 0.0);
                    bufs.dps_mpi_rhs_prev.resize(n_lines, 0.0);
                    bufs.dps_mpi_xl.resize(n_lines, 0.0);
                    bufs.dps_mpi_xr.resize(n_lines, 0.0);
                }
                if bufs.dps_mpi_send.len() < 2 * n_lines {
                    bufs.dps_mpi_send.resize(2 * n_lines, 0.0);
                    bufs.dps_mpi_recv.resize(2 * n_lines, 0.0);
                }

                // Step 1: local 3-RHS Thomas factorization for every transverse line.
                let mut line_idx = 0usize;
                for t2 in 0..t2_len {
                    for t1 in 0..t1_len {
                        let mut a0 = 0.0f64;
                        let mut cnm1 = 0.0f64;
                        for a in 0..n_line {
                            let c = cell_at(a, t1, t2);
                            let diff_c = match axis {
                                0 => bufs.dps_diff_x[c],
                                1 => bufs.dps_diff_y[c],
                                _ => bufs.dps_diff_z[c],
                            };
                            let inv_h = match axis {
                                0 => bufs.inv_hx[c],
                                1 => bufs.inv_hy[c],
                                _ => bufs.inv_hz[c],
                            };
                            let dt_diff = bufs.dps_dt_diff[c];
                            if diff_c <= 0.0 || dt_diff <= 0.0 || inv_h <= 0.0 {
                                bufs.dps_sub[a] = 0.0;
                                bufs.dps_diag[a] = 1.0;
                                bufs.dps_sup[a] = 0.0;
                                bufs.dps_rhs[a] = bufs.dps_rp[c];
                                continue;
                            }
                            let fac = dt_diff * inv_h * inv_h;
                            let (g_lo, sub_a) = if a > 0 {
                                let c_lo = cell_at(a - 1, t1, t2);
                                let d_lo = match axis {
                                    0 => bufs.dps_diff_x[c_lo],
                                    1 => bufs.dps_diff_y[c_lo],
                                    _ => bufs.dps_diff_z[c_lo],
                                };
                                if d_lo > 0.0 {
                                    let g = fac * harmonic_diff(diff_c, d_lo);
                                    (g, -g)
                                } else {
                                    (fac * diff_c, 0.0)
                                }
                            } else if lo_rank.is_some() {
                                let c_lo = ghost_lo_at(t1, t2);
                                let d_lo = match axis {
                                    0 => bufs.dps_diff_x[c_lo],
                                    1 => bufs.dps_diff_y[c_lo],
                                    _ => bufs.dps_diff_z[c_lo],
                                };
                                if d_lo > 0.0 {
                                    let g = fac * harmonic_diff(diff_c, d_lo);
                                    a0 = -g;
                                    (g, 0.0)
                                } else {
                                    (fac * diff_c, 0.0)
                                }
                            } else {
                                (fac * diff_c, 0.0)
                            };
                            let (g_hi, sup_a) = if a + 1 < n_line {
                                let c_hi = cell_at(a + 1, t1, t2);
                                let d_hi = match axis {
                                    0 => bufs.dps_diff_x[c_hi],
                                    1 => bufs.dps_diff_y[c_hi],
                                    _ => bufs.dps_diff_z[c_hi],
                                };
                                if d_hi > 0.0 {
                                    let g = fac * harmonic_diff(diff_c, d_hi);
                                    (g, -g)
                                } else {
                                    (fac * diff_c, 0.0)
                                }
                            } else if hi_rank.is_some() {
                                let c_hi = ghost_hi_at(t1, t2);
                                let d_hi = match axis {
                                    0 => bufs.dps_diff_x[c_hi],
                                    1 => bufs.dps_diff_y[c_hi],
                                    _ => bufs.dps_diff_z[c_hi],
                                };
                                if d_hi > 0.0 {
                                    let g = fac * harmonic_diff(diff_c, d_hi);
                                    cnm1 = -g;
                                    (g, 0.0)
                                } else {
                                    (fac * diff_c, 0.0)
                                }
                            } else {
                                (fac * diff_c, 0.0)
                            };
                            bufs.dps_sub[a] = sub_a;
                            bufs.dps_diag[a] = 1.0 + bufs.dps_sigma_diff[c] + g_lo + g_hi;
                            bufs.dps_sup[a] = sup_a;
                            bufs.dps_rhs[a] = bufs.dps_rp[c];
                        }

                        solve_tridiagonal_thomas_3rhs(
                            n_line,
                            &bufs.dps_sub,
                            &bufs.dps_diag,
                            &bufs.dps_sup,
                            &bufs.dps_rhs,
                            a0,
                            cnm1,
                            &mut bufs.dps_cprime,
                            &mut bufs.dps_y,
                            &mut bufs.dps_v,
                            &mut bufs.dps_w,
                        );
                        for a in 0..n_line {
                            let c = cell_at(a, t1, t2);
                            bufs.dps_line_y[c] = bufs.dps_y[a];
                            bufs.dps_line_v[c] = bufs.dps_v[a];
                            bufs.dps_line_w[c] = bufs.dps_w[a];
                        }
                        bufs.dps_mpi_y0[line_idx] = bufs.dps_y[0];
                        bufs.dps_mpi_v0[line_idx] = bufs.dps_v[0];
                        bufs.dps_mpi_w0[line_idx] = bufs.dps_w[0];
                        bufs.dps_mpi_yn[line_idx] = bufs.dps_y[n_line - 1];
                        bufs.dps_mpi_vn[line_idx] = bufs.dps_v[n_line - 1];
                        bufs.dps_mpi_wn[line_idx] = bufs.dps_w[n_line - 1];
                        line_idx += 1;
                    }
                }

                // Step 2: batched forward interface elimination along rank chain.
                if let Some(lo) = lo_rank {
                    let mut ops = [SendRecvOp {
                        dest: -1,
                        send_buf: &[],
                        source: lo,
                        recv_buf: &mut bufs.dps_mpi_recv[..2 * n_lines],
                    }];
                    comm_res.0.sendrecv_batch_f64_into(&mut ops);
                    for l in 0..n_lines {
                        bufs.dps_mpi_alpha_prev[l] = bufs.dps_mpi_recv[2 * l];
                        bufs.dps_mpi_rhs_prev[l] = bufs.dps_mpi_recv[2 * l + 1];
                    }
                } else {
                    bufs.dps_mpi_alpha_prev[..n_lines].fill(0.0);
                    bufs.dps_mpi_rhs_prev[..n_lines].fill(0.0);
                }

                for l in 0..n_lines {
                    let alpha_p = bufs.dps_mpi_alpha_prev[l];
                    let rhs_p = bufs.dps_mpi_rhs_prev[l];
                    let v0 = bufs.dps_mpi_v0[l];
                    let inv_d = 1.0 / (1.0 - v0 * alpha_p).max(1e-30);
                    let y0_t = (bufs.dps_mpi_y0[l] + v0 * rhs_p) * inv_d;
                    let w0_t = bufs.dps_mpi_w0[l] * inv_d;
                    bufs.dps_mpi_y0_tilde[l] = y0_t;
                    bufs.dps_mpi_w0_tilde[l] = w0_t;

                    let vn = bufs.dps_mpi_vn[l];
                    let alpha_out = bufs.dps_mpi_wn[l] + vn * alpha_p * w0_t;
                    let rhs_out = bufs.dps_mpi_yn[l] + vn * (rhs_p + alpha_p * y0_t);
                    bufs.dps_mpi_send[2 * l] = alpha_out;
                    bufs.dps_mpi_send[2 * l + 1] = rhs_out;
                }

                if let Some(hi) = hi_rank {
                    let mut ops = [SendRecvOp {
                        dest: hi,
                        send_buf: &bufs.dps_mpi_send[..2 * n_lines],
                        source: -1,
                        recv_buf: &mut [],
                    }];
                    comm_res.0.sendrecv_batch_f64_into(&mut ops);
                }

                // Step 3: batched backward interface substitution along rank chain.
                if let Some(hi) = hi_rank {
                    let mut ops = [SendRecvOp {
                        dest: -1,
                        send_buf: &[],
                        source: hi,
                        recv_buf: &mut bufs.dps_mpi_xr[..n_lines],
                    }];
                    comm_res.0.sendrecv_batch_f64_into(&mut ops);
                } else {
                    bufs.dps_mpi_xr[..n_lines].fill(0.0);
                }

                for l in 0..n_lines {
                    let xr = bufs.dps_mpi_xr[l];
                    let x0 = bufs.dps_mpi_y0_tilde[l] + bufs.dps_mpi_w0_tilde[l] * xr;
                    bufs.dps_mpi_xl[l] =
                        bufs.dps_mpi_rhs_prev[l] + bufs.dps_mpi_alpha_prev[l] * x0;
                    bufs.dps_mpi_send[l] = x0;
                }

                if let Some(lo) = lo_rank {
                    let mut ops = [SendRecvOp {
                        dest: lo,
                        send_buf: &bufs.dps_mpi_send[..n_lines],
                        source: -1,
                        recv_buf: &mut [],
                    }];
                    comm_res.0.sendrecv_batch_f64_into(&mut ops);
                }

                // Step 4: local reconstruction `x = y + v * x_L + w * x_R`.
                let mut line_idx = 0usize;
                for t2 in 0..t2_len {
                    for t1 in 0..t1_len {
                        let xl = bufs.dps_mpi_xl[line_idx];
                        let xr = bufs.dps_mpi_xr[line_idx];
                        for a in 0..n_line {
                            let c = cell_at(a, t1, t2);
                            bufs.dps_rp[c] = bufs.dps_line_y[c]
                                + bufs.dps_line_v[c] * xl
                                + bufs.dps_line_w[c] * xr;
                        }
                        line_idx += 1;
                    }
                }
            }
        }
    }

    // Reconstruct smoothed conserved RHS along the pressure eigenvector
    // `v_p = [1, u, v, w, H]^T`, leaving `r_mom - u r_rho` untouched.
    for c in 0..n_total {
        if !mesh.is_local_cell(c) || bufs.dps_dt_diff[c] <= 0.0 {
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
        let u_intr = state.u[c] * (1.0 / eps);
        if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
            continue;
        }
        let inv_rho = 1.0 / u_intr.rho;
        let ux = bufs.dps_ux[c];
        let uy = bufs.dps_uy[c];
        let uz = bufs.dps_uz[c];
        let c2 = bufs.dps_c2[c];
        let h_total = bufs.dps_h_tot[c];
        let p = eos_ref.pressure(&u_intr).max(1e-30);
        let gamma = (c2 * u_intr.rho / p).clamp(1.01, 3.0);
        let q2 = ux * ux + uy * uy + uz * uz;
        let e_int = u_intr.rho_e * inv_rho - 0.5 * q2;
        let e_ideal = p * inv_rho / (gamma - 1.0);
        let rhs = state.rhs[c];
        let rp_old = (gamma - 1.0)
            * (rhs.rho_e
                - (ux * rhs.rho_u + uy * rhs.rho_v + uz * rhs.rho_w)
                + (0.5 * q2 - e_int + e_ideal) * rhs.rho);
        let rp_new = bufs.dps_rp[c];
        let delta_rho = (rp_new - rp_old) / c2;
        if delta_rho.is_finite() {
            state.rhs[c].rho += delta_rho;
            state.rhs[c].rho_u += ux * delta_rho;
            state.rhs[c].rho_v += uy * delta_rho;
            state.rhs[c].rho_w += uz * delta_rho;
            state.rhs[c].rho_e += h_total * delta_rho;
        }
    }
}

/// Plugin registering [`QuasiSteadySoaBuffers`], [`precond_cfl_system`] in
/// `MeshScheduleSet::PreHalo`, and [`dual_time_pre_update_system`] in
/// `MeshScheduleSet::PreUpdate` on a CFD sub-App.
///
/// Required for [`PorousFlowAdvanceMode::DualTime`] and
/// [`LowMachPrecond::WeissSmith`], and recommended for
/// [`PorousFlowAdvanceMode::QuasiSteady`] (enables exact `RkStage::First`
/// discrete PDE residual monitoring with zero heap allocations).
pub struct QuasiSteadyAdvancePlugin<M: FvMesh> {
    _marker: PhantomData<M>,
}

impl<M: FvMesh> Default for QuasiSteadyAdvancePlugin<M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M: FvMesh> QuasiSteadyAdvancePlugin<M> {
    /// Create a new [`QuasiSteadyAdvancePlugin`].
    pub fn new() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> Plugin for QuasiSteadyAdvancePlugin<M> {
    fn build(&self, app: &mut App) {
        if app.get_resource_ref::<QuasiSteadySoaBuffers>().is_none() {
            app.add_resource(QuasiSteadySoaBuffers::default());
        }
        app.add_update_system(precond_cfl_system::<M>, MeshScheduleSet::PreHalo);
        app.add_update_system(
            dual_time_pre_update_system::<M>.label(DUAL_TIME_PRE_UPDATE_LABEL),
            MeshScheduleSet::PreUpdate,
        );
        if TypeId::of::<M>() == TypeId::of::<UniformMesh>() {
            app.add_update_system(
                darcy_pressure_smoother_pre_update_system::<UniformMesh>
                    .after(DUAL_TIME_PRE_UPDATE_LABEL)
                    .label(DARCY_PRESSURE_SMOOTHER_LABEL),
                MeshScheduleSet::PreUpdate,
            );
        }
        app.add_update_system(
            plenum_correction_pre_update_system::<M>
                .after(DUAL_TIME_PRE_UPDATE_LABEL)
                .after(DARCY_PRESSURE_SMOOTHER_LABEL)
                .after(crate::heat::POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL)
                .after(crate::drag::POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL)
                .label(PLENUM_CORRECTION_LABEL),
            MeshScheduleSet::PreUpdate,
        );
    }
}

// ─── Unified advance driver ──────────────────────────────────────────────────

trait CfdAdvanceHost {
    fn with_res<T: 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Option<R>;
    fn with_res_mut<T: 'static, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R>;
    fn tick(&mut self);
}

impl CfdAdvanceHost for App {
    fn with_res<T: 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let cell = self.resource_cell(TypeId::of::<T>())?;
        let r = cell.borrow();
        Some(f(r.downcast_ref::<T>().expect("resource type mismatch")))
    }

    fn with_res_mut<T: 'static, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let cell = self.resource_cell(TypeId::of::<T>())?;
        let mut r = cell.borrow_mut();
        Some(f(r.downcast_mut::<T>().expect("resource type mismatch")))
    }

    fn tick(&mut self) {
        self.run();
    }
}

struct SubAppHost<'a> {
    subs: &'a mut SubApps,
    ns: &'a str,
}

impl CfdAdvanceHost for SubAppHost<'_> {
    fn with_res<T: 'static, R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let part = self.subs.find(self.ns)?;
        let cell = part.resource_cell(TypeId::of::<T>())?;
        let r = cell.borrow();
        Some(f(r.downcast_ref::<T>().expect("resource type mismatch")))
    }

    fn with_res_mut<T: 'static, R>(&self, f: impl FnOnce(&mut T) -> R) -> Option<R> {
        let part = self.subs.find(self.ns)?;
        let cell = part.resource_cell(TypeId::of::<T>())?;
        let mut r = cell.borrow_mut();
        Some(f(r.downcast_mut::<T>().expect("resource type mismatch")))
    }

    fn tick(&mut self) {
        self.subs.tick(self.ns);
    }
}

fn copy_state_to_flat(state: &CfdState, n_cells: usize, dst: &mut [f64]) {
    for (c, &u) in state.u.iter().enumerate().take(n_cells) {
        let base = 5 * c;
        dst[base] = u.rho;
        dst[base + 1] = u.rho_u;
        dst[base + 2] = u.rho_v;
        dst[base + 3] = u.rho_w;
        dst[base + 4] = u.rho_e;
    }
}

/// Solve an `m × m` (`m <= 8`) linear system `A x = b` via Gaussian elimination
/// with partial pivoting on fixed-size stack arrays (zero heap allocations).
fn solve_small_linear(m: usize, a_in: &[[f64; 8]; 8], b_in: &[f64; 8]) -> Option<[f64; 8]> {
    let mut a = *a_in;
    let mut b = *b_in;
    for k in 0..m {
        let mut piv = k;
        let mut max_val = a[k][k].abs();
        for (i, row) in a.iter().enumerate().take(m).skip(k + 1) {
            if row[k].abs() > max_val {
                max_val = row[k].abs();
                piv = i;
            }
        }
        if !max_val.is_finite() || max_val < 1e-30 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let inv_diag = 1.0 / a[k][k];
        let (head, tail) = a.split_at_mut(k + 1);
        let pivot_row = &head[k];
        for (i_off, row) in tail.iter_mut().enumerate().take(m - (k + 1)) {
            let i = k + 1 + i_off;
            let factor = row[k] * inv_diag;
            for (aij, &akj) in row[k..m].iter_mut().zip(&pivot_row[k..m]) {
                *aij -= factor * akj;
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = [0.0f64; 8];
    for i in (0..m).rev() {
        let mut sum = b[i];
        for j in (i + 1)..m {
            sum -= a[i][j] * x[j];
        }
        let val = sum / a[i][i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

/// Perform one allocation-free, MPI-consistent, positivity-guarded Type-II
/// Anderson Acceleration update on `CfdState.u` using the flat SoA buffers in
/// `QuasiSteadySoaBuffers`. Returns `true` if `state.u` was updated.
fn apply_anderson_step<H: CfdAdvanceHost>(host: &mut H, reg_rel: f64) -> bool {
    let n_total = host
        .with_res::<UniformMesh, usize>(|m| m.n_cells_total())
        .unwrap_or(0);
    if n_total == 0 {
        return false;
    }

    // Phase 1: compute f_curr = g_k - x_k, update ring buffer, and assemble
    // local normal matrix H and RHS b on stack arrays.
    let (m_cur, h_local, b_local) = host
        .with_res::<UniformMesh, (usize, [[f64; 8]; 8], [f64; 8])>(|mesh| {
            host.with_res::<FieldRegistry, (usize, [[f64; 8]; 8], [f64; 8])>(|reg| {
                let state = reg.expect::<CfdState>("CfdState");
                host.with_res_mut::<QuasiSteadySoaBuffers, (usize, [[f64; 8]; 8], [f64; 8])>(
                    |bufs| {
                        let m_max = bufs.aa_max_depth.min(8);
                        let vec_len = 5 * n_total;
                        if m_max == 0 || bufs.aa_x_prev.len() < vec_len {
                            return (0, [[0.0; 8]; 8], [0.0; 8]);
                        }
                        // Compute f_curr = g_k - x_k (stored in aa_f_curr) and copy g_k into aa_cand.
                        for (c, &u) in state.u.iter().enumerate().take(n_total) {
                            let base = 5 * c;
                            bufs.aa_cand[base] = u.rho;
                            bufs.aa_cand[base + 1] = u.rho_u;
                            bufs.aa_cand[base + 2] = u.rho_v;
                            bufs.aa_cand[base + 3] = u.rho_w;
                            bufs.aa_cand[base + 4] = u.rho_e;
                            for k in 0..5 {
                                bufs.aa_f_curr[base + k] =
                                    bufs.aa_cand[base + k] - bufs.aa_x_prev[base + k];
                            }
                        }

                        if !bufs.aa_has_prev {
                            bufs.aa_f_prev[..vec_len].copy_from_slice(&bufs.aa_f_curr[..vec_len]);
                            bufs.aa_g_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);
                            bufs.aa_x_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);
                            bufs.aa_has_prev = true;
                            return (0, [[0.0; 8]; 8], [0.0; 8]);
                        }

                        // Push Δf = f_k - f_{k-1} and Δg = g_k - g_{k-1} into ring slot.
                        let slot = bufs.aa_head;
                        let off = slot * vec_len;
                        for idx in 0..vec_len {
                            bufs.aa_df[off + idx] = bufs.aa_f_curr[idx] - bufs.aa_f_prev[idx];
                            bufs.aa_dg[off + idx] = bufs.aa_cand[idx] - bufs.aa_g_prev[idx];
                        }
                        bufs.aa_head = (slot + 1) % m_max;
                        if bufs.aa_count < m_max {
                            bufs.aa_count += 1;
                        }
                        let m_cur = bufs.aa_count;

                        let w = [
                            1.0 / bufs.ref_scales[0].max(1e-30),
                            1.0 / bufs.ref_scales[1].max(1e-30),
                            1.0 / bufs.ref_scales[1].max(1e-30),
                            1.0 / bufs.ref_scales[1].max(1e-30),
                            1.0 / bufs.ref_scales[2].max(1e-30),
                        ];
                        let w2 = [w[0] * w[0], w[1] * w[1], w[2] * w[2], w[3] * w[3], w[4] * w[4]];

                        let mut h_mat = [[0.0f64; 8]; 8];
                        let mut b_vec = [0.0f64; 8];
                        for c in 0..n_total {
                            if !mesh.is_local_cell(c) {
                                continue;
                            }
                            let base = 5 * c;
                            for i in 0..m_cur {
                                let off_i = i * vec_len + base;
                                let mut bi = 0.0;
                                for (k, &w2_k) in w2.iter().enumerate() {
                                    bi += w2_k * bufs.aa_df[off_i + k] * bufs.aa_f_curr[base + k];
                                }
                                b_vec[i] += bi;
                                for (j, hij_slot) in
                                    h_mat[i].iter_mut().enumerate().take(m_cur).skip(i)
                                {
                                    let off_j = j * vec_len + base;
                                    let mut hij = 0.0;
                                    for (k, &w2_k) in w2.iter().enumerate() {
                                        hij += w2_k
                                            * bufs.aa_df[off_i + k]
                                            * bufs.aa_df[off_j + k];
                                    }
                                    *hij_slot += hij;
                                }
                            }
                        }
                        for i in 0..m_cur {
                            let (upper, lower) = h_mat.split_at_mut(i);
                            for (j, row_j) in upper.iter().enumerate() {
                                lower[0][j] = row_j[i];
                            }
                        }
                        (m_cur, h_mat, b_vec)
                    },
                )
                .unwrap()
            })
            .unwrap()
        })
        .unwrap();

    if m_cur == 0 {
        return false;
    }

    // Phase 2: MPI all-reduce of the tiny m_cur × m_cur normal matrix and RHS.
    #[allow(unused_mut)]
    let mut h_mat = h_local;
    #[allow(unused_mut)]
    let mut b_vec = b_local;
    #[cfg(feature = "mpi-routing")]
    {
        let _ = host.with_res::<CommResource, ()>(|comm_res| {
            if comm_res.size() > 1 {
                for i in 0..m_cur {
                    b_vec[i] = comm_res.0.all_reduce_sum_f64(b_vec[i]);
                    let g_ii = comm_res.0.all_reduce_sum_f64(h_mat[i][i]);
                    h_mat[i][i] = g_ii;
                    let (top, bot) = h_mat.split_at_mut(i + 1);
                    let row_i = &mut top[i];
                    for (j_off, row_j) in bot.iter_mut().enumerate().take(m_cur - (i + 1)) {
                        let j = i + 1 + j_off;
                        let g = comm_res.0.all_reduce_sum_f64(row_i[j]);
                        row_i[j] = g;
                        row_j[i] = g;
                    }
                }
            }
        });
    }

    // Add relative Tikhonov regularization and solve for weights γ.
    let mut trace = 0.0;
    for (i, row) in h_mat.iter().enumerate().take(m_cur) {
        trace += row[i].abs();
    }
    let reg = reg_rel.max(1e-14) * (trace / m_cur as f64).max(1e-30);
    for (i, row) in h_mat.iter_mut().enumerate().take(m_cur) {
        row[i] += reg;
    }

    let gamma = solve_small_linear(m_cur, &h_mat, &b_vec);

    // Phase 3: form candidate x_cand = g_k - Σ γ_j Δg_j and check positivity.
    #[allow(unused_mut)]
    let mut ok_local = if let Some(g) = gamma {
        host.with_res::<UniformMesh, bool>(|mesh| {
            host.with_res::<FieldRegistry, bool>(|reg| {
                host.with_res::<EosResource, bool>(|eos| {
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos_ref: &dyn Eos = &*eos.0;
                    host.with_res_mut::<QuasiSteadySoaBuffers, bool>(|bufs| {
                        let vec_len = 5 * n_total;
                        // Save f_prev, g_prev BEFORE mutating aa_cand.
                        bufs.aa_f_prev[..vec_len].copy_from_slice(&bufs.aa_f_curr[..vec_len]);
                        bufs.aa_g_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);

                        let mut ok = true;
                        for c in 0..n_total {
                            if !mesh.is_local_cell(c) {
                                continue;
                            }
                            let base = 5 * c;
                            for (j, &gj) in g.iter().enumerate().take(m_cur) {
                                let off_j = j * vec_len + base;
                                for k in 0..5 {
                                    bufs.aa_cand[base + k] -= gj * bufs.aa_dg[off_j + k];
                                }
                            }
                            let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
                            let u_cand = ConsVar {
                                rho: bufs.aa_cand[base],
                                rho_u: bufs.aa_cand[base + 1],
                                rho_v: bufs.aa_cand[base + 2],
                                rho_w: bufs.aa_cand[base + 3],
                                rho_e: bufs.aa_cand[base + 4],
                            };
                            let u_intr = u_cand * (1.0 / eps);
                            let p = eos_ref.pressure(&u_intr);
                            if !u_intr.rho.is_finite()
                                || !u_intr.rho_e.is_finite()
                                || !p.is_finite()
                                || u_intr.rho <= 0.0
                                || p <= 0.0
                            {
                                ok = false;
                            }
                        }
                        ok
                    })
                    .unwrap()
                })
                .unwrap()
            })
            .unwrap()
        })
        .unwrap()
    } else {
        // Singular solve: update f_prev, g_prev, x_prev to g_k and reset history.
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            let vec_len = 5 * n_total;
            bufs.aa_f_prev[..vec_len].copy_from_slice(&bufs.aa_f_curr[..vec_len]);
            bufs.aa_g_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);
            bufs.aa_x_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);
            bufs.aa_count = 0;
            bufs.aa_head = 0;
        });
        return false;
    };

    #[cfg(feature = "mpi-routing")]
    {
        if let Some(bad_global) = host.with_res::<CommResource, f64>(|comm_res| {
            if comm_res.size() > 1 {
                comm_res.0.all_reduce_sum_f64(if ok_local { 0.0 } else { 1.0 })
            } else if ok_local {
                0.0
            } else {
                1.0
            }
        }) {
            if bad_global > 0.0 {
                ok_local = false;
            }
        }
    }

    // Phase 4: commit candidate to CfdState.u if globally positive, else fall back.
    if ok_local {
        host.with_res::<UniformMesh, ()>(|mesh| {
            host.with_res::<FieldRegistry, ()>(|reg| {
                let mut state = reg.expect_mut::<CfdState>("CfdState");
                host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                    let vec_len = 5 * n_total;
                    for (c, u_c) in state.u.iter_mut().enumerate().take(n_total) {
                        if !mesh.is_local_cell(c) {
                            continue;
                        }
                        let base = 5 * c;
                        *u_c = ConsVar {
                            rho: bufs.aa_cand[base],
                            rho_u: bufs.aa_cand[base + 1],
                            rho_v: bufs.aa_cand[base + 2],
                            rho_w: bufs.aa_cand[base + 3],
                            rho_e: bufs.aa_cand[base + 4],
                        };
                    }
                    bufs.aa_x_prev[..vec_len].copy_from_slice(&bufs.aa_cand[..vec_len]);
                });
            });
        });
        true
    } else {
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            let vec_len = 5 * n_total;
            bufs.aa_x_prev[..vec_len].copy_from_slice(&bufs.aa_g_prev[..vec_len]);
            bufs.aa_count = 0;
            bufs.aa_head = 0;
        });
        false
    }
}

fn check_positivity<M: FvMesh>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &dyn Eos,
) -> (bool, f64, f64) {
    let mut ok = true;
    let mut min_p = f64::INFINITY;
    let mut min_rho = f64::INFINITY;
    for (c, &u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0);
        if !eps.is_finite() || eps <= 0.0 {
            ok = false;
            continue;
        }
        let u_intr = u_c * (1.0 / eps);
        let rho = u_intr.rho;
        let p = eos.pressure(&u_intr);
        if !rho.is_finite()
            || !u_intr.rho_u.is_finite()
            || !u_intr.rho_v.is_finite()
            || !u_intr.rho_w.is_finite()
            || !u_intr.rho_e.is_finite()
            || !p.is_finite()
            || rho <= 0.0
            || p <= 0.0
        {
            ok = false;
        }
        min_rho = min_rho.min(rho);
        min_p = min_p.min(p);
    }
    (ok, min_p, min_rho)
}

/// Re-deposit [`PeriPointSet`] into [`PorosityField`] on `host` (if registered
/// and previously deposited) while storing the pre-update void fraction `ε_old`
/// into the flat SoA slice `prev_eps`.
///
/// Returns `Some(eps_floor)` if a deposition occurred and `prev_eps` now holds
/// `ε_old` while `PorosityField::eps` holds `ε_new`, or `None` if no prior
/// deposition had occurred yet (preserving step-0 `PorosityPlugin::pure_gas()`
/// initialization semantics) or if `PeriPointSet` / `PorosityConfig` /
/// `DepositionStats` are not registered.
fn redeposit_host_saving_old_eps<H: CfdAdvanceHost>(
    host: &mut H,
    prev_eps: &mut [f64],
    has_deposited_eps: bool,
) -> Option<f64> {
    let por_cfg = host.with_res::<PorosityConfig, PorosityConfig>(|c| *c)?;
    let has_points = host.with_res::<PeriPointSet, bool>(|_| true).unwrap_or(false);
    let stats_deposited = host.with_res::<DepositionStats, bool>(|s| s.deposited_volume_local > 0.0)?;
    if !has_points {
        return None;
    }
    let tracker_initialized = host
        .with_res::<PorosityRateTracker, bool>(|tr| tr.initialized)
        .unwrap_or(false);
    let local_should = has_deposited_eps || tracker_initialized || stats_deposited;
    #[cfg(feature = "mpi-routing")]
    let should_redeposit = host
        .with_res::<CommResource, bool>(|comm_res| {
            if comm_res.size() > 1 {
                comm_res
                    .0
                    .all_reduce_sum_f64(if local_should { 1.0 } else { 0.0 })
                    > 0.0
            } else {
                local_should
            }
        })
        .unwrap_or(local_should);
    #[cfg(not(feature = "mpi-routing"))]
    let should_redeposit = local_should;
    if !should_redeposit {
        return None;
    }

    let global_from_cfg =
        host.with_res::<UniformMeshConfig, GlobalUniformGrid>(GlobalUniformGrid::from_mesh_config);
    let stats_new = host.with_res::<UniformMesh, Option<DepositionStats>>(|mesh| {
        let global = global_from_cfg.unwrap_or_else(|| GlobalUniformGrid::from_serial_mesh(mesh));
        host.with_res::<FieldRegistry, Option<DepositionStats>>(|reg| {
            let mut por = reg.get_mut::<PorosityField>()?;
            let n_copy = prev_eps.len().min(por.eps.len());
            prev_eps[..n_copy].copy_from_slice(&por.eps[..n_copy]);

            host.with_res::<PeriPointSet, DepositionStats>(|points| {
                #[cfg(feature = "mpi-routing")]
                {
                    let mpi_done = host.with_res::<CommResource, Option<DepositionStats>>(|comm_res| {
                        host.with_res_mut::<MpiCouplingBuffers, DepositionStats>(|mpi_bufs| {
                            mpi_bufs.configure_subdomain(mesh, &global, por_cfg);
                            mpi_bufs.sync_points(comm_res.0.as_ref(), &points.points);
                            deposit_solid_fraction_global(
                                mesh,
                                &global,
                                mpi_bufs.global_points(),
                                &mut por,
                                por_cfg,
                            )
                        })
                    });
                    if let Some(Some(st)) = mpi_done {
                        return st;
                    }
                }
                deposit_solid_fraction_global(mesh, &global, &points.points, &mut por, por_cfg)
            })
        })
        .flatten()
    })??;

    let _ = host.with_res_mut::<DepositionStats, ()>(|st| {
        *st = stats_new;
    });
    Some(por_cfg.eps_min.max(1e-12))
}

fn advance_host<H: CfdAdvanceHost>(
    host: &mut H,
    dt_solid: f64,
    cfg: &QuasiSteadyConfig,
) -> QuasiSteadyReport {
    assert!(
        dt_solid.is_finite() && dt_solid > 0.0,
        "dt_solid must be finite and positive, got {dt_solid}"
    );
    assert!(
        cfg.max_substeps > 0,
        "QuasiSteadyConfig::max_substeps must be >= 1"
    );
    if let LowMachPrecond::WeissSmith(ws) = cfg.preconditioning {
        ws.assert_plenum_correction_stable();
    }

    let has_bufs = host.with_res::<QuasiSteadySoaBuffers, bool>(|_| true).unwrap_or(false);
    if matches!(cfg.mode, PorousFlowAdvanceMode::DualTime { .. }) {
        assert!(
            has_bufs,
            "PorousFlowAdvanceMode::DualTime requires QuasiSteadyAdvancePlugin::<UniformMesh> on the CFD App"
        );
    }
    if matches!(cfg.preconditioning, LowMachPrecond::WeissSmith(_)) {
        assert!(
            has_bufs,
            "LowMachPrecond::WeissSmith requires QuasiSteadyAdvancePlugin::<UniformMesh> on the CFD App"
        );
    }

    let solver_cfl = host
        .with_res::<SolverConfig, f64>(|c| c.cfl)
        .unwrap_or(0.4);

    let n_stages = host
        .with_res::<TimeIntegratorResource, usize>(|ti| ti.integrator().n_substeps() as usize)
        .unwrap_or(1)
        .max(1);

    let t_start = host
        .with_res::<SolverState, f64>(|s| s.time)
        .unwrap_or(0.0);

    let n_total = host
        .with_res::<UniformMesh, usize>(|m| m.n_cells_total())
        .expect("UniformMesh not registered on CFD App");

    // Prepare SoA buffers (allocation-free after first advance) and optional
    // fallback scratch if the caller did not register QuasiSteadyAdvancePlugin.
    let mut fallback_bufs = if has_bufs {
        host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            bufs.ensure_size(n_total);
            // Porosity may have changed since the last call: relabel the plenum.
            bufs.plenum_labeled = false;
            bufs.plenum_substep_count = 0;
            bufs.plenum_dp_hold = 0.0;
            bufs.plenum_mdot_acc = 0.0;
        });
        None
    } else {
        Some(QuasiSteadySoaBuffers::with_capacity(n_total))
    };

    // In DualTime mode, rotate physical-time history (`U_ε^n` at `ε_old`)
    // BEFORE rescaling the warm-start iterate `state.u` to `ε_new`, so the
    // physical BDF time derivative `(α_0 U_ε + α_1 U_ε^n + α_2 U_ε^{n-1}) / Δt`
    // retains the true conserved state at time level `n`.
    if let PorousFlowAdvanceMode::DualTime {
        order,
        point_implicit_scale,
    } = cfg.mode
    {
        host.with_res::<FieldRegistry, ()>(|reg| {
            let state = reg.expect::<CfdState>("CfdState not registered");
            host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                let alpha = bufs.begin_dual_time_step(&state, n_total, dt_solid, order);
                bufs.active_dt_solid = dt_solid;
                bufs.active_alpha = alpha;
                bufs.active_point_implicit_scale = point_implicit_scale;
            });
        });
    } else if has_bufs {
        host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            bufs.active_dt_solid = 0.0;
            bufs.active_alpha = [0.0; 3];
            bufs.active_point_implicit_scale = false;
        });
    }

    // Intrinsic gas-state preservation across moving-bed / deforming porosity
    // updates: snapshot `ε_old` into the flat SoA `prev_eps` column, re-deposit
    // `PeriPointSet` -> `ε_new`, and rescale `U_ε *= ε_new / ε_old` on owned
    // cells before pseudo-time relaxation so refreshes never inject artificial
    // `Δp = -(Δε / ε) p` pressure shocks.
    let has_deposited_eps = if let Some(ref fb) = fallback_bufs {
        fb.has_deposited_eps
    } else {
        host.with_res::<QuasiSteadySoaBuffers, bool>(|b| b.has_deposited_eps)
            .unwrap_or(false)
    };
    let mut prev_eps_buf = if let Some(ref mut fb) = fallback_bufs {
        std::mem::take(&mut fb.prev_eps)
    } else {
        host.with_res_mut::<QuasiSteadySoaBuffers, Vec<f64>>(|b| std::mem::take(&mut b.prev_eps))
            .unwrap_or_else(|| vec![1.0; n_total])
    };
    if prev_eps_buf.len() != n_total {
        prev_eps_buf.resize(n_total, 1.0);
    }

    #[allow(unused_mut)]
    let mut max_eps_change_rescaled = 0.0f64;
    if let Some(eps_floor) =
        redeposit_host_saving_old_eps(host, &mut prev_eps_buf, has_deposited_eps)
    {
        max_eps_change_rescaled = host
            .with_res::<UniformMesh, f64>(|mesh| {
                host.with_res::<FieldRegistry, f64>(|reg| {
                    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
                    let por = reg.expect::<PorosityField>("PorosityField not registered");
                    rescale_conserved_preserve_intrinsic(
                        mesh,
                        &mut state,
                        &prev_eps_buf,
                        &por.eps,
                        eps_floor,
                    )
                })
                .unwrap_or(0.0)
            })
            .unwrap_or(0.0);
    }

    if let Some(ref mut fb) = fallback_bufs {
        fb.prev_eps = prev_eps_buf;
    } else {
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|b| {
            b.prev_eps = prev_eps_buf;
        });
    }

    #[cfg(feature = "mpi-routing")]
    {
        if let Some(g_max_eps) = host.with_res::<CommResource, f64>(|comm_res| {
            if comm_res.size() > 1 {
                -comm_res.0.all_reduce_min_f64(-max_eps_change_rescaled)
            } else {
                max_eps_change_rescaled
            }
        }) {
            max_eps_change_rescaled = g_max_eps;
        }
    }

    // Optionally hold `deps_dt = 0.0` during fixed-solid pseudo-time relaxation;
    // otherwise lock `PorosityRateTracker` to the macroscopic interval `dt_solid`
    // so live `deps_dt = (ε_curr - ε_prev) / dt_solid` persists across all
    // pseudo-time substeps of this exchange.
    if cfg.zero_porosity_rate {
        let _ = host.with_res::<FieldRegistry, ()>(|reg| {
            if let Some(mut por) = reg.get_mut::<PorosityField>() {
                por.deps_dt.fill(0.0);
                let _ = host.with_res_mut::<PorosityRateTracker, ()>(|tr| {
                    if tr.initialized && tr.eps_prev.len() == por.eps.len() {
                        tr.eps_prev.copy_from_slice(&por.eps);
                        tr.eps_curr.copy_from_slice(&por.eps);
                        tr.step_dt = 0.0;
                    }
                });
            }
        });
    } else if dt_solid > 0.0 {
        let _ = host.with_res_mut::<PorosityRateTracker, ()>(|tr| {
            tr.begin_macro_step(dt_solid);
        });
    }

    // Compute MPI-consistent reference scales via `update_ref_scales` and set
    // up preconditioning / convergence-monitoring snapshots from the preserved state.
    host.with_res::<UniformMesh, ()>(|mesh| {
        host.with_res::<FieldRegistry, ()>(|reg| {
            host.with_res::<EosResource, ()>(|eos| {
                let state = reg.expect::<CfdState>("CfdState not registered");
                let por = reg.expect::<PorosityField>("PorosityField not registered");
                let update_scales = |bufs: &mut QuasiSteadySoaBuffers| {
                    #[cfg(feature = "mpi-routing")]
                    {
                        let reduced = host.with_res::<CommResource, ()>(|comm_res| {
                            bufs.update_ref_scales(mesh, &state, &por, &*eos.0, Some(&*comm_res.0));
                        });
                        if reduced.is_none() {
                            bufs.update_ref_scales(mesh, &state, &por, &*eos.0, None);
                        }
                    }
                    #[cfg(not(feature = "mpi-routing"))]
                    bufs.update_ref_scales(mesh, &state, &por, &*eos.0);
                };
                if let Some(ref mut fb) = fallback_bufs {
                    update_scales(fb);
                    fb.snapshot_prev(&state, n_total);
                } else {
                    host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                        bufs.ensure_size(n_total);
                        update_scales(bufs);
                        bufs.snapshot_prev(&state, n_total);
                        bufs.active_precond = cfg.preconditioning;
                        bufs.active_cfl = solver_cfl;
                        bufs.last_dt_acoustic = 0.0;
                        bufs.last_dt_pseudo = 0.0;
                        if let LowMachPrecond::WeissSmith(ws) = cfg.preconditioning {
                            if ws.anderson_depth > 0 {
                                bufs.reset_aa_from_state(&state, n_total, ws.anderson_depth);
                            }
                        }
                    });
                }
            });
        });
    });

    let check_interval = cfg.check_interval.max(1);
    let consecutive_needed = cfg.consecutive_checks.max(1);

    // Optional physical convergence criterion (QuasiSteady mode only).
    let physical = if matches!(cfg.mode, PorousFlowAdvanceMode::QuasiSteady) {
        host.with_res::<QuasiSteadyPhysicalConvergence, QuasiSteadyPhysicalConvergence>(|c| *c)
            .filter(QuasiSteadyPhysicalConvergence::any_enabled)
    } else {
        None
    };
    let macro_step_index = if fallback_bufs.is_some() {
        0
    } else {
        host.with_res::<QuasiSteadySoaBuffers, usize>(|b| b.macro_steps_completed)
            .unwrap_or(0)
    };
    // Built once per advance (not in the pseudo-step loop).
    let physical_grid = physical
        .and_then(|p| p.through_flow)
        .map(|_| {
            host.with_res::<UniformMeshConfig, GlobalUniformGrid>(GlobalUniformGrid::from_mesh_config)
                .or_else(|| host.with_res::<UniformMesh, GlobalUniformGrid>(GlobalUniformGrid::from_serial_mesh))
                .expect("UniformMesh not registered on CFD App")
        });
    let mut prev_sample: Option<PhysicalSample> = None;
    let mut legacy_streak = 0usize;
    let mut residual_criterion_met_at: Option<usize> = None;
    let mut physical_refusals = 0usize;
    let mut mass_flux_rel_imbalance = f64::NAN;
    let mut mass_flux_rel_change = f64::NAN;
    let mut pressure_spread = f64::NAN;
    let mut pressure_spread_rel = f64::NAN;

    let mut substeps = 0usize;
    let mut pseudo_time_elapsed = 0.0f64;
    let mut acoustic_time_elapsed = 0.0f64;
    let mut initial_residual_l2 = f64::NAN;
    let mut final_residual_l2 = f64::NAN;
    let mut final_state_change_l2 = f64::NAN;
    let mut converged = false;
    let mut diverged = false;
    let mut pass_streak = 0usize;
    let mut steps_since_check = 0usize;

    for step in 1..=cfg.max_substeps {
        for _ in 0..n_stages {
            host.tick();
        }
        substeps = step;
        steps_since_check += 1;

        let dt_pseudo = host.with_res::<SolverState, f64>(|s| s.dt).unwrap_or(0.0);
        let dt_ac = host
            .with_res::<QuasiSteadySoaBuffers, f64>(|b| {
                if b.last_dt_acoustic > 0.0 {
                    b.last_dt_acoustic
                } else {
                    dt_pseudo
                }
            })
            .unwrap_or(dt_pseudo);
        pseudo_time_elapsed += dt_pseudo;
        acoustic_time_elapsed += dt_ac;

        if cfg.zero_porosity_rate && step == 1 {
            // Ensure deps_dt stays zero if deposit_points_system updated tracker on step 1.
            let _ = host.with_res::<FieldRegistry, ()>(|reg| {
                if let Some(mut por) = reg.get_mut::<PorosityField>() {
                    por.deps_dt.fill(0.0);
                }
            });
        }

        // Capture initial residual on step 1.
        if step == 1 {
            initial_residual_l2 = read_current_residual(host, fallback_bufs.as_ref());
            final_residual_l2 = initial_residual_l2;
        }

        let should_check = (step % check_interval == 0)
            || (step == cfg.min_substeps)
            || (step == cfg.max_substeps);

        if should_check {
            // Positivity & finiteness guard.
            #[allow(unused_mut)]
            let (mut ok_local, _min_p, _min_rho) = host
                .with_res::<UniformMesh, (bool, f64, f64)>(|mesh| {
                    host.with_res::<FieldRegistry, (bool, f64, f64)>(|reg| {
                        host.with_res::<EosResource, (bool, f64, f64)>(|eos| {
                            let state = reg.expect::<CfdState>("CfdState");
                            let por = reg.expect::<PorosityField>("PorosityField");
                            check_positivity(mesh, &state, &por, &*eos.0)
                        })
                        .unwrap()
                    })
                    .unwrap()
                })
                .unwrap();

            #[cfg(feature = "mpi-routing")]
            {
                if let Some(bad_global) = host.with_res::<CommResource, f64>(|comm_res| {
                    if comm_res.size() > 1 {
                        comm_res.0.all_reduce_sum_f64(if ok_local { 0.0 } else { 1.0 })
                    } else if ok_local {
                        0.0
                    } else {
                        1.0
                    }
                }) {
                    if bad_global > 0.0 {
                        ok_local = false;
                    }
                }
            }

            if !ok_local {
                diverged = true;
                break;
            }

            // State-change norm over `steps_since_check` steps.
            #[allow(unused_mut)]
            let (mut sum_sq, _max_abs, mut n_local) = host
                .with_res::<UniformMesh, (f64, f64, usize)>(|mesh| {
                    host.with_res::<FieldRegistry, (f64, f64, usize)>(|reg| {
                        let state = reg.expect::<CfdState>("CfdState");
                        if let Some(ref fb) = fallback_bufs {
                            fb.compute_state_change_norms(mesh, &state)
                        } else {
                            host.with_res::<QuasiSteadySoaBuffers, (f64, f64, usize)>(|bufs| {
                                bufs.compute_state_change_norms(mesh, &state)
                            })
                            .unwrap()
                        }
                    })
                    .unwrap()
                })
                .unwrap();

            #[cfg(feature = "mpi-routing")]
            {
                if let Some((g_sq, g_n)) = host.with_res::<CommResource, (f64, usize)>(|comm_res| {
                    if comm_res.size() > 1 {
                        (
                            comm_res.0.all_reduce_sum_f64(sum_sq),
                            comm_res.0.all_reduce_sum_f64(n_local as f64).round() as usize,
                        )
                    } else {
                        (sum_sq, n_local)
                    }
                }) {
                    sum_sq = g_sq;
                    n_local = g_n;
                }
            }

            let du_l2 = (sum_sq / (5 * n_local.max(1)) as f64).sqrt();
            let du_per_step = du_l2 / (steps_since_check.max(1) as f64);
            final_state_change_l2 = du_per_step;

            // Update `prev_*` snapshot (allocation-free).
            host.with_res::<FieldRegistry, ()>(|reg| {
                let state = reg.expect::<CfdState>("CfdState");
                if let Some(ref mut fb) = fallback_bufs {
                    fb.snapshot_prev(&state, n_total);
                } else {
                    host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                        bufs.snapshot_prev(&state, n_total);
                    });
                }
            });
            steps_since_check = 0;

            let res_l2 = read_current_residual(host, fallback_bufs.as_ref());
            final_residual_l2 = res_l2;

            let res_ok = res_l2.is_finite()
                && (res_l2 <= cfg.abs_residual_tol
                    || (initial_residual_l2 > 0.0
                        && res_l2 / initial_residual_l2 <= cfg.rel_residual_tol));
            let du_ok = du_per_step.is_finite() && du_per_step <= cfg.state_change_tol;

            let legacy_ok = step >= cfg.min_substeps && res_ok && du_ok;
            if legacy_ok {
                legacy_streak += 1;
                if legacy_streak >= consecutive_needed && residual_criterion_met_at.is_none() {
                    residual_criterion_met_at = Some(step);
                }
            } else {
                legacy_streak = 0;
            }

            let physical_ok = match physical {
                None => true,
                Some(phys) => {
                    let sample = measure_physical_sample(
                        host,
                        phys.through_flow.as_ref().map(|t| &t.spec),
                        physical_grid.as_ref(),
                    );
                    let mut ok = true;
                    pressure_spread = sample.dp;
                    pressure_spread_rel = sample.dp / sample.p_max.abs().max(1.0e-300);
                    if let Some(tf) = phys.through_flow {
                        let scale = sample
                            .mass_flux_up
                            .abs()
                            .max(sample.mass_flux_dn.abs())
                            .max(tf.flux_floor)
                            .max(1.0e-30);
                        mass_flux_rel_imbalance =
                            (sample.mass_flux_dn - sample.mass_flux_up).abs() / scale;
                        ok &= mass_flux_rel_imbalance.is_finite()
                            && mass_flux_rel_imbalance <= tf.mass_imbalance_tol;
                        match prev_sample {
                            Some(prev) => {
                                mass_flux_rel_change = ((sample.mass_flux_up - prev.mass_flux_up)
                                    .abs()
                                    + (sample.mass_flux_dn - prev.mass_flux_dn).abs())
                                    / scale;
                                ok &= mass_flux_rel_change.is_finite()
                                    && mass_flux_rel_change <= tf.flux_steadiness_tol;
                            }
                            None => ok = false,
                        }
                    }
                    if let Some(tol) = phys.dp_change_tol {
                        match prev_sample {
                            Some(prev) => {
                                let floor = sample.dp.abs().max(1.0e-9 * sample.p_max.abs());
                                let change = (sample.dp - prev.dp).abs();
                                ok &= change.is_finite() && change <= tol * floor;
                            }
                            None => ok = false,
                        }
                    }
                    if let Some(min_rel) = phys.first_step_min_rel_dp {
                        if macro_step_index == 0 {
                            ok &= pressure_spread_rel.is_finite() && pressure_spread_rel >= min_rel;
                        }
                    }
                    prev_sample = Some(sample);
                    ok
                }
            };
            if legacy_ok && !physical_ok {
                physical_refusals += 1;
            }

            if legacy_ok && physical_ok {
                pass_streak += 1;
                if pass_streak >= consecutive_needed {
                    converged = true;
                    break;
                }
            } else {
                pass_streak = 0;
            }
        }

        // Optional Anderson Acceleration update (after convergence check so
        // residual and state-change norms are never distorted by an AA jump).
        if fallback_bufs.is_none() {
            if let LowMachPrecond::WeissSmith(ws) = cfg.preconditioning {
                let aa_int = ws.anderson_interval.max(1);
                if ws.anderson_depth > 0
                    && step % aa_int == 0
                    && step < cfg.max_substeps
                    && apply_anderson_step(host, ws.anderson_reg)
                {
                    host.with_res::<FieldRegistry, ()>(|reg| {
                        let state = reg.expect::<CfdState>("CfdState");
                        host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                            bufs.snapshot_prev(&state, n_total);
                        });
                    });
                    steps_since_check = 0;
                }
            }
        }
    }

    if !cfg.zero_porosity_rate && dt_solid > 0.0 {
        let _ = host.with_res_mut::<PorosityRateTracker, ()>(|tr| {
            tr.end_macro_step();
        });
    }

    // Disarm dual-time source and preconditioning outside the driver so any
    // subsequent manual ticks behave normally, and mark `has_deposited_eps`
    // so subsequent porosity refreshes preserve intrinsic gas states.
    if fallback_bufs.is_none() {
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            bufs.active_dt_solid = 0.0;
            bufs.active_precond = LowMachPrecond::None;
            bufs.has_deposited_eps = true;
            bufs.macro_steps_completed += 1;
        });
    }

    // Soft headroom check: a step that needs more than half of the hard cap is
    // flagged (and reported once on rank 0) before a run reaches the cap.
    let headroom_exceeded = substeps.saturating_mul(2) > cfg.max_substeps;
    if headroom_exceeded && converged {
        #[allow(unused_mut)]
        let mut is_root = true;
        #[cfg(feature = "mpi-routing")]
        if let Some(r) = host.with_res::<CommResource, i32>(|c| c.rank()) {
            is_root = r == 0;
        }
        if is_root {
            eprintln!(
                "[peri_cfd::quasi_steady] WARNING: macro step {macro_step_index} converged in {substeps} of max_substeps = {} pseudo-steps (more than half); convergence headroom is shrinking",
                cfg.max_substeps
            );
        }
    }

    // Synchronize physical CFD clock to `t_start + dt_solid`.
    if cfg.sync_physical_clock {
        let _ = host.with_res_mut::<SolverState, ()>(|s| {
            s.time = t_start + dt_solid;
        });
    }

    // Final positivity diagnostics (MPI-reduced across ranks when multi-rank).
    #[allow(unused_mut)]
    let (mut ok_end, mut min_pressure, mut min_density) = host
        .with_res::<UniformMesh, (bool, f64, f64)>(|mesh| {
            host.with_res::<FieldRegistry, (bool, f64, f64)>(|reg| {
                host.with_res::<EosResource, (bool, f64, f64)>(|eos| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    check_positivity(mesh, &state, &por, &*eos.0)
                })
                .unwrap()
            })
            .unwrap()
        })
        .unwrap();

    #[cfg(feature = "mpi-routing")]
    {
        if let Some((g_bad, g_min_p, g_min_rho)) =
            host.with_res::<CommResource, (f64, f64, f64)>(|comm_res| {
                if comm_res.size() > 1 {
                    (
                        comm_res.0.all_reduce_sum_f64(if ok_end { 0.0 } else { 1.0 }),
                        comm_res.0.all_reduce_min_f64(min_pressure),
                        comm_res.0.all_reduce_min_f64(min_density),
                    )
                } else {
                    (if ok_end { 0.0 } else { 1.0 }, min_pressure, min_density)
                }
            })
        {
            if g_bad > 0.0 {
                ok_end = false;
            }
            min_pressure = g_min_p;
            min_density = g_min_rho;
        }
    }

    if !ok_end {
        diverged = true;
        converged = false;
    }

    let dt_acoustic_mean = if substeps > 0 {
        acoustic_time_elapsed / substeps as f64
    } else {
        0.0
    };
    let timestep_ratio = if dt_acoustic_mean > 0.0 {
        dt_solid / dt_acoustic_mean
    } else {
        0.0
    };
    let residual_ratio = if initial_residual_l2.is_finite() && initial_residual_l2 > 0.0 {
        final_residual_l2 / initial_residual_l2
    } else {
        0.0
    };

    QuasiSteadyReport {
        converged,
        diverged,
        substeps,
        pseudo_time_elapsed,
        dt_acoustic_mean,
        dt_solid,
        timestep_ratio,
        initial_residual_l2,
        final_residual_l2,
        residual_ratio,
        final_state_change_l2,
        min_pressure,
        min_density,
        max_eps_change_rescaled,
        macro_step_index,
        residual_criterion_met_at,
        physical_refusals,
        mass_flux_rel_imbalance,
        mass_flux_rel_change,
        pressure_spread,
        pressure_spread_rel,
        headroom_exceeded,
    }
}

/// Measure the global pressure spread and (if `spec` is given) the
/// up/downstream integrated mass fluxes, all-reduced over ranks.
fn measure_physical_sample<H: CfdAdvanceHost>(
    host: &H,
    spec: Option<&OpenChannelCvSpec>,
    grid: Option<&GlobalUniformGrid>,
) -> PhysicalSample {
    let (p_min_l, p_max_l, f_up_l, f_dn_l) = host
        .with_res::<UniformMesh, (f64, f64, f64, f64)>(|mesh| {
            host.with_res::<FieldRegistry, (f64, f64, f64, f64)>(|reg| {
                host.with_res::<EosResource, (f64, f64, f64, f64)>(|eos| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let (p_min, p_max) = local_pressure_extrema(mesh, &state, &por, &*eos.0);
                    let (f_up, f_dn) = match (spec, grid) {
                        (Some(spec), Some(grid)) => {
                            let muscl = host.with_res::<RiemannFluxResource, Option<_>>(|fl| {
                                host.with_res::<IntrinsicLimiter, _>(|lim| {
                                    measure_open_channel_cv_fluxes_muscl_local(
                                        mesh,
                                        &state,
                                        &por,
                                        &*eos.0,
                                        fl.0.as_ref(),
                                        *lim,
                                        grid,
                                        spec,
                                    )
                                })
                            });
                            let f = match muscl.flatten() {
                                Some(f) => f,
                                None => measure_open_channel_cv_fluxes_local(
                                    mesh, &state, &por, &*eos.0, grid, spec,
                                ),
                            };
                            (f.mass_flux_up, f.mass_flux_dn)
                        }
                        _ => (0.0, 0.0),
                    };
                    (p_min, p_max, f_up, f_dn)
                })
                .expect("EosResource not registered on CFD App")
            })
            .expect("FieldRegistry not registered on CFD App")
        })
        .expect("UniformMesh not registered on CFD App");

    #[allow(unused_mut)]
    let (mut p_min, mut p_max, mut f_up, mut f_dn) = (p_min_l, p_max_l, f_up_l, f_dn_l);
    #[cfg(feature = "mpi-routing")]
    if let Some(g) = host.with_res::<CommResource, (f64, f64, f64, f64)>(|comm_res| {
        if comm_res.size() > 1 {
            let c = &comm_res.0;
            (
                c.all_reduce_min_f64(p_min_l),
                -c.all_reduce_min_f64(-p_max_l),
                c.all_reduce_sum_f64(f_up_l),
                c.all_reduce_sum_f64(f_dn_l),
            )
        } else {
            (p_min_l, p_max_l, f_up_l, f_dn_l)
        }
    }) {
        (p_min, p_max, f_up, f_dn) = g;
    }
    PhysicalSample {
        mass_flux_up: f_up,
        mass_flux_dn: f_dn,
        dp: p_max - p_min,
        p_max,
    }
}

fn read_current_residual<H: CfdAdvanceHost>(
    host: &H,
    fallback_bufs: Option<&QuasiSteadySoaBuffers>,
) -> f64 {
    let dt_scale = host.with_res::<SolverState, f64>(|s| s.dt).unwrap_or(0.0);
    if let Some(fb) = fallback_bufs {
        #[allow(unused_mut)]
        let (mut sum_sq, _max_abs, mut n_local) = host
            .with_res::<UniformMesh, (f64, f64, usize)>(|mesh| {
                host.with_res::<FieldRegistry, (f64, f64, usize)>(|reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    fb.compute_rhs_norms(mesh, &state, dt_scale)
                })
                .unwrap()
            })
            .unwrap();
        #[cfg(feature = "mpi-routing")]
        if let Some((g_sq, g_n)) = host.with_res::<CommResource, (f64, usize)>(|comm_res| {
            if comm_res.size() > 1 {
                (
                    comm_res.0.all_reduce_sum_f64(sum_sq),
                    comm_res.0.all_reduce_sum_f64(n_local as f64).round() as usize,
                )
            } else {
                (sum_sq, n_local)
            }
        }) {
            sum_sq = g_sq;
            n_local = g_n;
        }
        (sum_sq / (5 * n_local.max(1)) as f64).sqrt()
    } else {
        host.with_res::<QuasiSteadySoaBuffers, f64>(|bufs| {
            if bufs.pre_update_active {
                bufs.last_residual_l2
            } else {
                #[allow(unused_mut)]
                let (mut sum_sq, _max_abs, mut n_local) = host
                    .with_res::<UniformMesh, (f64, f64, usize)>(|mesh| {
                        host.with_res::<FieldRegistry, (f64, f64, usize)>(|reg| {
                            let state = reg.expect::<CfdState>("CfdState");
                            bufs.compute_rhs_norms(mesh, &state, dt_scale)
                        })
                        .unwrap()
                    })
                    .unwrap();
                #[cfg(feature = "mpi-routing")]
                if let Some((g_sq, g_n)) =
                    host.with_res::<CommResource, (f64, usize)>(|comm_res| {
                        if comm_res.size() > 1 {
                            (
                                comm_res.0.all_reduce_sum_f64(sum_sq),
                                comm_res.0.all_reduce_sum_f64(n_local as f64).round() as usize,
                            )
                        } else {
                            (sum_sq, n_local)
                        }
                    })
                {
                    sum_sq = g_sq;
                    n_local = g_n;
                }
                (sum_sq / (5 * n_local.max(1)) as f64).sqrt()
            }
        })
        .unwrap_or(f64::NAN)
    }
}

/// Preserve the intrinsic gas state `U_intr = U_ε / ε` across a cell-wise
/// void-fraction update `ε_old -> ε_new` by rescaling `U_ε *= ε_new / ε_old`
/// on every owned cell of `mesh`.
///
/// Allocation-free, mesh-generic, and bit-exact no-op on cells where
/// `ε_new == ε_old`. Returns the maximum local `|ε_new - ε_old|` across owned
/// cells.
#[inline]
pub fn preserve_intrinsic_gas_state_on_porosity_update<M: FvMesh>(
    mesh: &M,
    state: &mut CfdState,
    old_eps: &[f64],
    new_eps: &[f64],
    eps_floor: f64,
) -> f64 {
    rescale_conserved_preserve_intrinsic(mesh, state, old_eps, new_eps, eps_floor)
}

/// Update [`PorosityField::eps`] on a standalone CFD [`App`] to `new_eps` while
/// rescaling `CfdState::u` (`U_ε *= ε_new / ε_old`) on owned cells in a single
/// allocation-free pass so intrinsic `(ρ, u, p, T)` is preserved to machine
/// precision.
///
/// Returns the maximum local `|ε_new - ε_old|` across owned cells.
pub fn update_app_porosity_preserve_intrinsic(
    cfd: &mut App,
    new_eps: &[f64],
    eps_floor: f64,
) -> f64 {
    update_host_porosity_preserve_intrinsic(cfd, new_eps, eps_floor)
}

/// Update [`PorosityField::eps`] on a named CFD sub-App inside `grass_multi`
/// [`SubApps`] to `new_eps` while rescaling `CfdState::u`
/// (`U_ε *= ε_new / ε_old`) on owned cells in a single allocation-free pass
/// before calling [`advance_subapp_quasi_steady`].
///
/// Returns the maximum local `|ε_new - ε_old|` across owned cells.
pub fn update_subapp_porosity_preserve_intrinsic(
    subs: &mut SubApps,
    ns: &str,
    new_eps: &[f64],
    eps_floor: f64,
) -> f64 {
    subs.prepare(ns);
    let mut host = SubAppHost { subs, ns };
    update_host_porosity_preserve_intrinsic(&mut host, new_eps, eps_floor)
}

fn update_host_porosity_preserve_intrinsic<H: CfdAdvanceHost>(
    host: &mut H,
    new_eps: &[f64],
    eps_floor: f64,
) -> f64 {
    let floor = eps_floor.max(1e-30);
    let max_delta = host
        .with_res::<UniformMesh, f64>(|mesh| {
            host.with_res::<FieldRegistry, f64>(|reg| {
                let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
                let mut por = reg.expect_mut::<PorosityField>("PorosityField not registered");
                let n = mesh
                    .n_cells_total()
                    .min(state.u.len())
                    .min(por.eps.len())
                    .min(new_eps.len());
                let mut local_max = 0.0f64;
                for (c, &e_new) in new_eps.iter().enumerate().take(n) {
                    let e_old = por.eps[c];
                    por.eps[c] = e_new;
                    if !mesh.is_local_cell(c) {
                        continue;
                    }
                    let eo = e_old.max(floor);
                    let en = e_new.max(floor);
                    let delta = (en - eo).abs();
                    if delta > local_max {
                        local_max = delta;
                    }
                    if delta > 0.0 {
                        state.u[c] = state.u[c] * (en / eo);
                    }
                }
                local_max
            })
            .unwrap_or(0.0)
        })
        .unwrap_or(0.0);

    let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
        bufs.has_deposited_eps = true;
    });
    max_delta
}

/// Re-deposit [`PeriPointSet`] on a named CFD sub-App inside `grass_multi`
/// [`SubApps`] and preserve the intrinsic gas state (`U_ε *= ε_new / ε_old`)
/// using the flat SoA [`QuasiSteadySoaBuffers::prev_eps`] scratch column
/// (allocation-free once sized).
///
/// Returns the maximum local `|ε_new - ε_old|` across owned cells.
pub fn redeposit_subapp_preserve_intrinsic(subs: &mut SubApps, ns: &str) -> f64 {
    subs.prepare(ns);
    let mut host = SubAppHost { subs, ns };
    let n_total = host
        .with_res::<UniformMesh, usize>(|m| m.n_cells_total())
        .expect("UniformMesh not registered on CFD sub-App");

    let has_bufs = host
        .with_res::<QuasiSteadySoaBuffers, bool>(|_| true)
        .unwrap_or(false);
    let mut prev_eps_buf = if has_bufs {
        host.with_res_mut::<QuasiSteadySoaBuffers, Vec<f64>>(|b| {
            b.ensure_size(n_total);
            std::mem::take(&mut b.prev_eps)
        })
        .unwrap_or_else(|| vec![1.0; n_total])
    } else {
        vec![1.0; n_total]
    };

    let max_delta = if let Some(eps_floor) =
        redeposit_host_saving_old_eps(&mut host, &mut prev_eps_buf, true)
    {
        host.with_res::<UniformMesh, f64>(|mesh| {
            host.with_res::<FieldRegistry, f64>(|reg| {
                let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
                let por = reg.expect::<PorosityField>("PorosityField not registered");
                rescale_conserved_preserve_intrinsic(
                    mesh,
                    &mut state,
                    &prev_eps_buf,
                    &por.eps,
                    eps_floor,
                )
            })
            .unwrap_or(0.0)
        })
        .unwrap_or(0.0)
    } else {
        0.0
    };

    if has_bufs {
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|b| {
            b.prev_eps = prev_eps_buf;
            b.has_deposited_eps = true;
        });
    }
    max_delta
}

/// Advance a standalone prepared CFD [`App`] over a macroscopic solid timestep
/// `dt_solid` using quasi-steady relaxation or Jameson dual-time stepping.
pub fn advance_porous_flow_quasi_steady(
    cfd: &mut App,
    dt_solid: f64,
    cfg: &QuasiSteadyConfig,
) -> QuasiSteadyReport {
    advance_host(cfd, dt_solid, cfg)
}

/// Advance a named CFD sub-App inside a `grass_multi` [`SubApps`] registry over
/// a macroscopic solid timestep `dt_solid`.
pub fn advance_subapp_quasi_steady(
    subs: &mut SubApps,
    ns: &str,
    dt_solid: f64,
    cfg: &QuasiSteadyConfig,
) -> QuasiSteadyReport {
    subs.prepare(ns);
    let mut host = SubAppHost { subs, ns };
    advance_host(&mut host, dt_solid, cfg)
}

// ─── grass_multi parent-App integration ──────────────────────────────────────

/// Parent-App resource controlling [`tick_cfd_quasi_steady_system`] and
/// recording cumulative convergence statistics across macroscopic solid steps.
#[derive(Clone, Copy, Debug)]
pub struct QuasiSteadyDriverState {
    /// Macroscopic solid timestep `Δt_solid` (s) for the next `TickCfd` phase.
    pub dt_solid: f64,
    /// Diagnostic report from the most recent `TickCfd` advance.
    pub last_report: Option<QuasiSteadyReport>,
    /// Total macroscopic solid steps completed.
    pub total_macro_steps: usize,
    /// Cumulative pseudo-time CFD steps executed across all macroscopic steps.
    pub total_substeps: usize,
}

impl QuasiSteadyDriverState {
    /// Create a driver state with the given macroscopic solid timestep `dt_solid` (s).
    pub fn new(dt_solid: f64) -> Self {
        Self {
            dt_solid,
            last_report: None,
            total_macro_steps: 0,
            total_substeps: 0,
        }
    }
}

/// Parent `CouplePhase::TickCfd` system: relax the `"cfd"` sub-App over
/// `state.dt_solid` using [`advance_subapp_quasi_steady`] and record the
/// resulting [`QuasiSteadyReport`].
pub fn tick_cfd_quasi_steady_system(
    mut subs: ResMut<SubApps>,
    cfg: Res<QuasiSteadyConfig>,
    mut state: ResMut<QuasiSteadyDriverState>,
) {
    let report = advance_subapp_quasi_steady(&mut subs, "cfd", state.dt_solid, &cfg);
    state.last_report = Some(report);
    state.total_macro_steps += 1;
    state.total_substeps += report.substeps;
}

/// Prepare both coupled sub-Apps (`"peri"` and `"cfd"`) through
/// `grass_multi::SubApps::prepare` so their `Setup` schedules run exactly once
/// before the first `CouplePhase::Export`, and `tick_n_times` /
/// `advance_subapp_quasi_steady` see `ParticipantState::Prepared` without
/// re-running setup.
fn prepare_coupled_subapps(parent: &App) {
    if let Some(cell) = parent.resource_cell(TypeId::of::<SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<SubApps>() {
            subs.prepare("peri");
            subs.prepare("cfd");
        }
    }
}

/// Assemble a `grass_multi` parent [`App`] for two-way Rung F2 momentum
/// coupling using quasi-steady / dual-time sub-cycled porous-flow advancement.
///
/// Mirrors [`crate::seam::couple_peri_cfd_momentum`], replacing fixed
/// `tick_n_times::<CfdNs>(cfd_substeps)` in `CouplePhase::TickCfd` with
/// [`tick_cfd_quasi_steady_system`] and registering
/// [`QuasiSteadyAdvancePlugin::<UniformMesh>`] on `CfdNs`.
#[allow(clippy::too_many_arguments)]
pub fn couple_peri_cfd_momentum_quasi_steady(
    mut peri: App,
    mut cfd: App,
    porosity_cfg: PorosityConfig,
    drag_cfg: DragConfig,
    permeability: PointPermeability,
    dt_solid: f64,
    qs_cfg: QuasiSteadyConfig,
) -> App {
    peri.add_resource(InterpolatedGasField::default());
    peri.add_resource(InterphaseForceField::default());
    if peri.get_resource_ref::<PeriSolidFraction>().is_none() {
        peri.add_resource(PeriSolidFraction::default());
    }

    cfd.add_resource(porosity_cfg);
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    if cfd.get_resource_ref::<PorosityRateTracker>().is_none() {
        cfd.add_resource(PorosityRateTracker::default());
    }
    cfd.add_resource(drag_cfg);
    cfd.add_resource(permeability);
    cfd.add_resource(InterphaseForceField::default());
    #[cfg(feature = "mpi-routing")]
    if cfd.get_resource_ref::<MpiCouplingBuffers>().is_none() {
        cfd.add_resource(MpiCouplingBuffers::default());
    }
    cfd.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    #[cfg(feature = "mpi-routing")]
    {
        cfd.add_update_system(
            crate::seam::record_drag_sharpening_mpi_system,
            MeshScheduleSet::PreFlux,
        );
        cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    }
    #[cfg(not(feature = "mpi-routing"))]
    cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    // Note: do not call `peri.prepare()` / `cfd.prepare()` before
    // `parent.add_subapp_typed` — preparing beforehand causes sub-App `Setup`
    // systems (such as `PeriLatticePlugin::peri_lattice_insert`) to execute twice.
    let mut parent = App::new();
    parent.add_resource(qs_cfg);
    parent.add_resource(QuasiSteadyDriverState::new(dt_solid));
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points, CouplePhase::Export);
    parent.add_update_system(tick_cfd_quasi_steady_system, CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_interphase_forces, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();
    prepare_coupled_subapps(&parent);
    parent
}

/// Assemble a `grass_multi` parent [`App`] for two-temperature (LTNE) coupled
/// PD ↔ CFD simulations using quasi-steady / dual-time sub-cycled porous-flow
/// advancement.
///
/// Mirrors [`crate::heat::couple_peri_cfd_thermal`], relaxing the gas state to
/// quasi-steady (or dual-time) equilibrium at fixed solid temperature on each
/// macroscopic solid thermal step `dt_solid`, then importing the converged
/// interphase heat transfer `Q̇_{gs}` into `PeriNs` and advancing `PeriNs` by
/// `peri_ticks_per_step` solid steps.
#[allow(clippy::too_many_arguments)]
pub fn couple_peri_cfd_thermal_quasi_steady(
    mut peri: App,
    mut cfd: App,
    cfg: PorosityConfig,
    correlation: HeatTransferCorrelation,
    dt_solid: f64,
    qs_cfg: QuasiSteadyConfig,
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
    cfd.add_resource(DepositionStats::default());
    if cfd.get_resource_ref::<PorosityRateTracker>().is_none() {
        cfd.add_resource(PorosityRateTracker::default());
    }
    #[cfg(feature = "mpi-routing")]
    if cfd.get_resource_ref::<MpiCouplingBuffers>().is_none() {
        cfd.add_resource(MpiCouplingBuffers::default());
    }

    cfd.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
    cfd.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    #[cfg(feature = "mpi-routing")]
    {
        cfd.add_update_system(
            sync_mpi_thermal_system.before("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
        cfd.add_update_system(
            compute_heat_exchange_mpi_system.label("peri_cfd_heat_exchange"),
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
    // `parent.add_subapp_typed` — preparing beforehand causes sub-App `Setup`
    // systems (such as `PeriLatticePlugin::peri_lattice_insert`) to execute twice.
    let mut parent = App::new();
    parent.add_resource(qs_cfg);
    parent.add_resource(QuasiSteadyDriverState::new(dt_solid));
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points_thermal, CouplePhase::Export);
    parent.add_update_system(tick_cfd_quasi_steady_system, CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_heat_exchange, CouplePhase::Import);
    parent.add_update_system(
        tick_n_times::<PeriNs>(peri_ticks_per_step),
        CouplePhase::TickPeri,
    );
    parent.prepare();
    prepare_coupled_subapps(&parent);
    parent
}

// ─── Open-channel control-volume mass & energy flux diagnostic ───────────────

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

#[inline]
fn axial_momentum(u: &ConsVar, axis: usize) -> f64 {
    match axis {
        0 => u.rho_u,
        1 => u.rho_v,
        2 => u.rho_w,
        _ => unreachable!("OpenChannelCvSpec axis must be 0, 1, or 2"),
    }
}

/// Specification of an axis-aligned open-channel control volume `[i_up, i_dn)`
/// on a [`GlobalUniformGrid`].
///
/// The control volume contains all interior cells whose global index `g` along
/// `axis` (`0` = x, `1` = y, `2` = z) satisfies `i_up <= g < i_dn`. Upstream
/// and downstream axial mass and total-enthalpy fluxes are sampled on the
/// transverse cell planes at global indices `i_up` and `i_dn` respectively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpenChannelCvSpec {
    /// Channel flow axis (`0` = x, `1` = y, `2` = z).
    pub axis: usize,
    /// Inclusive global upstream cell index along `axis` (also the upstream
    /// flux sampling plane).
    pub i_up: usize,
    /// Exclusive global downstream cell index along `axis` (also the
    /// downstream flux sampling plane).
    pub i_dn: usize,
}

impl OpenChannelCvSpec {
    /// Construct a control volume spanning global cell indices `[i_up, i_dn)`
    /// along `axis` (`0` = x, `1` = y, `2` = z).
    ///
    /// # Panics
    /// Panics if `axis >= 3` or `i_up >= i_dn`.
    pub fn new(axis: usize, i_up: usize, i_dn: usize) -> Self {
        assert!(
            axis < 3,
            "OpenChannelCvSpec axis must be 0, 1, or 2, got {axis}"
        );
        assert!(
            i_up < i_dn,
            "OpenChannelCvSpec requires i_up < i_dn, got [{i_up}, {i_dn})"
        );
        Self { axis, i_up, i_dn }
    }

    /// Shorthand for an x-aligned control volume spanning `[i_up, i_dn)`.
    pub fn x_span(i_up: usize, i_dn: usize) -> Self {
        Self::new(0, i_up, i_dn)
    }

    /// Construct a control volume from physical coordinates `[coord_up, coord_dn]`
    /// along `axis`, keeping at least `margin_cells` interior cells between
    /// each sampling plane and the domain boundaries whenever the mesh permits.
    ///
    /// # Panics
    /// Panics if `axis >= 3` or `grid.dims[axis] < 2`.
    pub fn from_coords(
        grid: &GlobalUniformGrid,
        axis: usize,
        coord_up: f64,
        coord_dn: f64,
        margin_cells: usize,
    ) -> Self {
        assert!(
            axis < 3,
            "OpenChannelCvSpec axis must be 0, 1, or 2, got {axis}"
        );
        let n_axis = grid.dims[axis];
        assert!(
            n_axis >= 2,
            "OpenChannelCvSpec requires at least 2 cells along axis {axis}, got {n_axis}"
        );
        let min_i = margin_cells.min(n_axis - 2);
        let max_i = n_axis
            .saturating_sub(1 + margin_cells)
            .max(min_i + 1)
            .min(n_axis - 1);

        let (raw_up, raw_dn) = if let Some(ref edges) = grid.edges[axis] {
            let idx_of = |coord: f64| -> f64 {
                edges
                    .partition_point(|&e| e <= coord + 1.0e-12)
                    .saturating_sub(1)
                    .min(n_axis - 1) as f64
            };
            (idx_of(coord_up), idx_of(coord_dn))
        } else {
            let dx = grid.spacing(axis);
            let lo = grid.bounds_lo[axis];
            (
                ((coord_up - lo) / dx + 1.0e-12).floor(),
                ((coord_dn - lo) / dx + 1.0e-12).floor(),
            )
        };

        let i_up = if raw_up <= min_i as f64 {
            min_i
        } else if raw_up >= (max_i - 1) as f64 {
            max_i - 1
        } else {
            raw_up as usize
        };

        let i_dn = if raw_dn <= (i_up + 1) as f64 {
            i_up + 1
        } else if raw_dn >= max_i as f64 {
            max_i
        } else {
            raw_dn as usize
        };

        Self { axis, i_up, i_dn }
    }
}

/// Instantaneous gas inventory and boundary fluxes for an open-channel control
/// volume `[i_up, i_dn)`.
///
/// All fluxes are cross-sectionally integrated (`[kg/s]` and `[W]`), so they
/// work uniformly across 1-D, 2-D, and 3-D uniform channel meshes and arbitrary
/// 3-D Cartesian MPI decompositions. Per-area flux densities are available via
/// [`Self::mass_flux_density_up`], [`Self::mass_flux_density_dn`],
/// [`Self::energy_flux_density_up`], and [`Self::energy_flux_density_dn`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenChannelCvFluxes {
    /// Total gas mass inside `[i_up, i_dn)`: `∫_{CV} ε ρ_g dV` \[kg\].
    pub mass_cv: f64,
    /// Total gas energy inside `[i_up, i_dn)`: `∫_{CV} ε ρ_g E_g dV` \[J\].
    pub energy_cv: f64,
    /// Integrated axial gas mass flux at `i_up`: `∫_{A_up} ε ρ_g u_n dA` [kg/s].
    pub mass_flux_up: f64,
    /// Integrated axial gas mass flux at `i_dn`: `∫_{A_dn} ε ρ_g u_n dA` [kg/s].
    pub mass_flux_dn: f64,
    /// Integrated axial gas total-enthalpy flux at `i_up`:
    /// `∫_{A_up} ε (ρ_g E_g + p) u_n dA` \[W\].
    pub energy_flux_up: f64,
    /// Integrated axial gas total-enthalpy flux at `i_dn`:
    /// `∫_{A_dn} ε (ρ_g E_g + p) u_n dA` \[W\].
    pub energy_flux_dn: f64,
    /// Cross-sectional area sampled at `i_up` \[m²\].
    pub area_up: f64,
    /// Cross-sectional area sampled at `i_dn` \[m²\].
    pub area_dn: f64,
}

impl OpenChannelCvFluxes {
    /// Net axial gas mass outflow rate `F_{m,dn} - F_{m,up}` [kg/s].
    #[inline]
    pub fn net_mass_outflow_rate(&self) -> f64 {
        self.mass_flux_dn - self.mass_flux_up
    }

    /// Net axial gas total-enthalpy outflow rate `F_{e,dn} - F_{e,up}` \[W\].
    #[inline]
    pub fn net_energy_outflow_rate(&self) -> f64 {
        self.energy_flux_dn - self.energy_flux_up
    }

    /// Area-averaged axial gas mass flux density at `i_up` [kg/(m²·s)].
    #[inline]
    pub fn mass_flux_density_up(&self) -> f64 {
        self.mass_flux_up / self.area_up.max(1.0e-30)
    }

    /// Area-averaged axial gas mass flux density at `i_dn` [kg/(m²·s)].
    #[inline]
    pub fn mass_flux_density_dn(&self) -> f64 {
        self.mass_flux_dn / self.area_dn.max(1.0e-30)
    }

    /// Area-averaged axial gas total-enthalpy flux density at `i_up` [W/m²].
    #[inline]
    pub fn energy_flux_density_up(&self) -> f64 {
        self.energy_flux_up / self.area_up.max(1.0e-30)
    }

    /// Area-averaged axial gas total-enthalpy flux density at `i_dn` [W/m²].
    #[inline]
    pub fn energy_flux_density_dn(&self) -> f64 {
        self.energy_flux_dn / self.area_dn.max(1.0e-30)
    }

    /// Dimensionless steady-state mass flux imbalance
    /// `|F_{m,dn} - F_{m,up}| / max(|F_{m,up}|, |F_{m,dn}|, 1e-30)`.
    #[inline]
    pub fn steady_mass_rel_imbalance(&self) -> f64 {
        let scale = self
            .mass_flux_up
            .abs()
            .max(self.mass_flux_dn.abs())
            .max(1.0e-30);
        self.net_mass_outflow_rate().abs() / scale
    }

    /// Dimensionless steady-state total-enthalpy flux imbalance
    /// `|F_{e,dn} - F_{e,up}| / max(|F_{e,up}|, |F_{e,dn}|, 1e-30)`.
    #[inline]
    pub fn steady_energy_rel_imbalance(&self) -> f64 {
        let scale = self
            .energy_flux_up
            .abs()
            .max(self.energy_flux_dn.abs())
            .max(1.0e-30);
        self.net_energy_outflow_rate().abs() / scale
    }
}

/// Flux-sampling scheme for open-channel control-volume diagnostics over
/// `[spec.i_up, spec.i_dn)`.
#[derive(Clone, Copy)]
pub enum OpenChannelCvFluxSampling<'a> {
    /// Sample cell-centered physical Euler fluxes `ε ρ u_n` and
    /// `ε (ρ E + p) u_n` on interior cell planes `spec.i_up` and `spec.i_dn`.
    CellCentered,
    /// Sample discrete volume-averaged MUSCL + Riemann numerical fluxes
    /// `ε_f F_num(U_{intr,L}, U_{intr,R}; +ê_axis)` at the control-volume
    /// bounding faces `spec.i_up - 1/2` (between `i_up - 1` and `i_up`) and
    /// `spec.i_dn - 1/2` (between `i_dn - 1` and `i_dn`).
    ///
    /// Matches [`crate::euler_porous::VolumeAveragedMusclPlugin`] term-for-term
    /// so steady-state fluxes telescope to solver residual precision.
    MusclRiemann {
        /// Riemann flux scheme (e.g. `Hllc`, `Rusanov`) matching the CFD solver.
        flux: &'a dyn RiemannFlux,
        /// Intrinsic slope limiter matching
        /// [`crate::euler_porous::VolumeAveragedMusclPlugin`].
        limiter: IntrinsicLimiter,
    },
}

impl fmt::Debug for OpenChannelCvFluxSampling<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CellCentered => f.write_str("OpenChannelCvFluxSampling::CellCentered"),
            Self::MusclRiemann { limiter, .. } => f
                .debug_struct("OpenChannelCvFluxSampling::MusclRiemann")
                .field("limiter", limiter)
                .finish_non_exhaustive(),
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
fn reduce_open_channel_cv_fluxes(
    comm: &CommHandle,
    loc: OpenChannelCvFluxes,
) -> OpenChannelCvFluxes {
    OpenChannelCvFluxes {
        mass_cv: comm.all_reduce_sum(loc.mass_cv),
        energy_cv: comm.all_reduce_sum(loc.energy_cv),
        mass_flux_up: comm.all_reduce_sum(loc.mass_flux_up),
        mass_flux_dn: comm.all_reduce_sum(loc.mass_flux_dn),
        energy_flux_up: comm.all_reduce_sum(loc.energy_flux_up),
        energy_flux_dn: comm.all_reduce_sum(loc.energy_flux_dn),
        area_up: comm.all_reduce_sum(loc.area_up),
        area_dn: comm.all_reduce_sum(loc.area_dn),
    }
}

/// Rank-local allocation-free SoA scan computing gas mass & total-energy
/// inventories inside `[spec.i_up, spec.i_dn)` and integrated axial fluxes
/// using the requested [`OpenChannelCvFluxSampling`] scheme.
///
/// - [`OpenChannelCvFluxSampling::CellCentered`] samples cell-centered physical
///   Euler fluxes on planes `spec.i_up` and `spec.i_dn`.
/// - [`OpenChannelCvFluxSampling::MusclRiemann`] samples discrete
///   volume-averaged MUSCL + Riemann fluxes on faces `spec.i_up - 1/2` and
///   `spec.i_dn - 1/2` directly from flat `state.u` and `porosity.eps` slices,
///   matching [`crate::euler_porous::VolumeAveragedMusclPlugin`] term-for-term.
///   Ghost/halo layers of `state.u` and `porosity.eps` must be populated
///   (`ng >= 2` for full 2nd-order reconstruction across MPI rank boundaries).
///
/// Uses Neumaier compensated summation with zero heap allocations and no `f64`
/// atomics (GPU-friendly reduction pattern). In multi-rank runs, call
/// [`measure_open_channel_cv_fluxes_with_sampling`] to reduce across all ranks
/// via [`CommHandle`].
///
/// # Panics
/// Panics if `spec.axis >= 3`, `spec.i_up >= spec.i_dn`,
/// `spec.i_dn >= global_grid.dims[spec.axis]`, or (for `MusclRiemann`)
/// `mesh.n_ghost() < 1`.
pub fn measure_open_channel_cv_fluxes_with_sampling_local(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
    sampling: OpenChannelCvFluxSampling<'_>,
) -> OpenChannelCvFluxes {
    assert!(
        spec.axis < 3,
        "OpenChannelCvSpec axis must be 0, 1, or 2, got {}",
        spec.axis
    );
    let n_axis = global_grid.dims[spec.axis];
    assert!(
        spec.i_up < spec.i_dn && spec.i_dn < n_axis,
        "OpenChannelCvSpec [{}, {}) out of bounds for global_grid.dims[{}]={n_axis}",
        spec.i_up,
        spec.i_dn,
        spec.axis
    );

    let ng = mesh.n_ghost();
    let ldims = mesh.dims();
    let offset = global_grid.local_offset(mesh);
    let u_col = &state.u;
    let eps_col = &porosity.eps;

    let g_lo = offset[spec.axis];
    let g_hi = g_lo + ldims[spec.axis];

    // 1. Control-volume mass and total-energy inventory over [i_up, i_dn).
    let l_start = spec.i_up.saturating_sub(g_lo).min(ldims[spec.axis]);
    let l_end = spec.i_dn.saturating_sub(g_lo).min(ldims[spec.axis]);

    let mut m_sum = 0.0_f64;
    let mut m_comp = 0.0_f64;
    let mut e_sum = 0.0_f64;
    let mut e_comp = 0.0_f64;

    if l_start < l_end {
        let mut ranges = [0..ldims[0], 0..ldims[1], 0..ldims[2]];
        ranges[spec.axis] = l_start..l_end;
        for lk in ranges[2].clone() {
            for lj in ranges[1].clone() {
                for li in ranges[0].clone() {
                    let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                    let vol = mesh.cell_volume(c);
                    let u_cell = u_col[c];
                    neumaier_add(&mut m_sum, &mut m_comp, u_cell.rho * vol);
                    neumaier_add(&mut e_sum, &mut e_comp, u_cell.rho_e * vol);
                }
            }
        }
    }

    // 2. Axial boundary fluxes at upstream and downstream planes/faces.
    let (mass_flux_up, energy_flux_up, area_up, mass_flux_dn, energy_flux_dn, area_dn) =
        match sampling {
            OpenChannelCvFluxSampling::CellCentered => {
                let sample_plane = |g_plane: usize| -> (f64, f64, f64) {
                    if g_plane < g_lo || g_plane >= g_hi {
                        return (0.0, 0.0, 0.0);
                    }
                    let l_plane = g_plane - g_lo;
                    let h_axis = mesh.spacing(spec.axis, l_plane);
                    let mut ranges = [0..ldims[0], 0..ldims[1], 0..ldims[2]];
                    ranges[spec.axis] = l_plane..(l_plane + 1);

                    let mut fm_sum = 0.0_f64;
                    let mut fm_comp = 0.0_f64;
                    let mut fe_sum = 0.0_f64;
                    let mut fe_comp = 0.0_f64;
                    let mut a_sum = 0.0_f64;
                    let mut a_comp = 0.0_f64;

                    for lk in ranges[2].clone() {
                        for lj in ranges[1].clone() {
                            for li in ranges[0].clone() {
                                let c = mesh.idx_raw(li + ng, lj + ng, lk + ng);
                                let da = mesh.cell_volume(c) / h_axis;
                                let eps = eps_col[c].max(1.0e-12);
                                let u_cell = u_col[c];
                                let u_intr = u_cell * (1.0 / eps);
                                let p = eos.pressure(&u_intr);
                                let mom_n = axial_momentum(&u_cell, spec.axis);
                                let v_n =
                                    axial_momentum(&u_intr, spec.axis) / u_intr.rho.max(1.0e-30);
                                let fe_density = (u_cell.rho_e + eps * p) * v_n;

                                neumaier_add(&mut fm_sum, &mut fm_comp, mom_n * da);
                                neumaier_add(&mut fe_sum, &mut fe_comp, fe_density * da);
                                neumaier_add(&mut a_sum, &mut a_comp, da);
                            }
                        }
                    }

                    (fm_sum + fm_comp, fe_sum + fe_comp, a_sum + a_comp)
                };

                let (fm_up, fe_up, a_up) = sample_plane(spec.i_up);
                let (fm_dn, fe_dn, a_dn) = sample_plane(spec.i_dn);
                (fm_up, fe_up, a_up, fm_dn, fe_dn, a_dn)
            }
            OpenChannelCvFluxSampling::MusclRiemann { flux, limiter } => {
                assert!(
                    ng >= 1,
                    "MusclRiemann face-flux sampling requires at least 1 ghost layer, got ng={ng}"
                );
                let mut nhat = [0.0_f64; 3];
                nhat[spec.axis] = 1.0;

                let raw_idx = |base: [usize; 3], axis_raw: usize| -> usize {
                    let mut idx = base;
                    idx[spec.axis] = axis_raw;
                    mesh.idx_raw(idx[0], idx[1], idx[2])
                };

                // Face `g_face - 1/2` separates cell `g_face - 1` (left) and
                // cell `g_face` (right), owned uniquely by the rank containing
                // interior cell `g_face`.
                let sample_face = |g_face: usize| -> (f64, f64, f64) {
                    if g_face < g_lo || g_face >= g_hi {
                        return (0.0, 0.0, 0.0);
                    }
                    let l_r = g_face - g_lo;
                    let ir_r = l_r + ng;
                    let ir_l = ir_r - 1;
                    let ir_rr = ir_r + 1;
                    let h_axis = mesh.spacing(spec.axis, l_r);
                    let mut ranges = [0..ldims[0], 0..ldims[1], 0..ldims[2]];
                    ranges[spec.axis] = l_r..(l_r + 1);

                    let mut fm_sum = 0.0_f64;
                    let mut fm_comp = 0.0_f64;
                    let mut fe_sum = 0.0_f64;
                    let mut fe_comp = 0.0_f64;
                    let mut a_sum = 0.0_f64;
                    let mut a_comp = 0.0_f64;

                    for lk in ranges[2].clone() {
                        for lj in ranges[1].clone() {
                            for li in ranges[0].clone() {
                                let base = [li + ng, lj + ng, lk + ng];
                                let c_r = raw_idx(base, ir_r);
                                let c_l = raw_idx(base, ir_l);
                                let eps_l = eps_col[c_l].max(1.0e-12);
                                let eps_r = eps_col[c_r].max(1.0e-12);
                                let eps_f = 0.5 * (eps_l + eps_r);
                                let u_l = u_col[c_l] * (1.0 / eps_l);
                                let u_r = u_col[c_r] * (1.0 / eps_r);

                                let (u_face_l, u_face_r) = if g_face == 0 {
                                    // Non-periodic global -axis boundary face:
                                    // matches VolumeAveragedMusclPlugin (no slope reconstruction).
                                    (u_l, u_r)
                                } else {
                                    let c_rr = raw_idx(base, ir_rr);
                                    let eps_rr = eps_col[c_rr].max(1.0e-12);
                                    let u_rr = u_col[c_rr] * (1.0 / eps_rr);
                                    let slope_r =
                                        limited_slope_cons(u_rr - u_r, u_r - u_l, limiter);
                                    let u_face_r = u_r - slope_r * 0.5;

                                    let u_face_l = if ir_l >= 1 {
                                        let c_ll = raw_idx(base, ir_l - 1);
                                        let eps_ll = eps_col[c_ll].max(1.0e-12);
                                        let u_ll = u_col[c_ll] * (1.0 / eps_ll);
                                        let slope_l =
                                            limited_slope_cons(u_r - u_l, u_l - u_ll, limiter);
                                        u_l + slope_l * 0.5
                                    } else {
                                        u_l
                                    };
                                    (u_face_l, u_face_r)
                                };

                                let fn_ = flux.flux_normal(&u_face_l, &u_face_r, eos, nhat) * eps_f;
                                let da = mesh.cell_volume(c_r) / h_axis;

                                neumaier_add(&mut fm_sum, &mut fm_comp, fn_.rho * da);
                                neumaier_add(&mut fe_sum, &mut fe_comp, fn_.rho_e * da);
                                neumaier_add(&mut a_sum, &mut a_comp, da);
                            }
                        }
                    }

                    (fm_sum + fm_comp, fe_sum + fe_comp, a_sum + a_comp)
                };

                let (fm_up, fe_up, a_up) = sample_face(spec.i_up);
                let (fm_dn, fe_dn, a_dn) = sample_face(spec.i_dn);
                (fm_up, fe_up, a_up, fm_dn, fe_dn, a_dn)
            }
        };

    OpenChannelCvFluxes {
        mass_cv: m_sum + m_comp,
        energy_cv: e_sum + e_comp,
        mass_flux_up,
        mass_flux_dn,
        energy_flux_up,
        energy_flux_dn,
        area_up,
        area_dn,
    }
}

/// MPI-safe open-channel control-volume diagnostic using the requested
/// [`OpenChannelCvFluxSampling`] scheme.
///
/// Evaluates [`measure_open_channel_cv_fluxes_with_sampling_local`] on each
/// rank and reduces all inventory, flux, and plane-area totals via
/// [`CommHandle::all_reduce_sum`] so every rank receives the identical global
/// [`OpenChannelCvFluxes`].
#[allow(clippy::too_many_arguments)]
pub fn measure_open_channel_cv_fluxes_with_sampling(
    comm: &CommHandle,
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
    sampling: OpenChannelCvFluxSampling<'_>,
) -> OpenChannelCvFluxes {
    let loc = measure_open_channel_cv_fluxes_with_sampling_local(
        mesh,
        state,
        porosity,
        eos,
        global_grid,
        spec,
        sampling,
    );
    reduce_open_channel_cv_fluxes(comm, loc)
}

/// Rank-local allocation-free SoA scan computing gas mass & total-energy
/// inventories inside `[spec.i_up, spec.i_dn)` and cell-centered physical axial
/// fluxes on planes `spec.i_up` and `spec.i_dn`.
///
/// Uses Neumaier compensated summation over flat `state.u` and `porosity.eps`
/// slices with zero heap allocations and no `f64` atomics (GPU-friendly
/// reduction pattern). In multi-rank runs, call
/// [`measure_open_channel_cv_fluxes`] to reduce across all ranks via
/// [`CommHandle`]. For discrete MUSCL + Riemann face-flux sampling at faces
/// `i_up - 1/2` and `i_dn - 1/2`, see
/// [`measure_open_channel_cv_fluxes_muscl_local`].
///
/// # Panics
/// Panics if `spec.axis >= 3` or `spec.i_dn >= global_grid.dims[spec.axis]`.
pub fn measure_open_channel_cv_fluxes_local(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    measure_open_channel_cv_fluxes_with_sampling_local(
        mesh,
        state,
        porosity,
        eos,
        global_grid,
        spec,
        OpenChannelCvFluxSampling::CellCentered,
    )
}

/// Rank-local allocation-free SoA scan computing gas mass & total-energy
/// inventories inside `[spec.i_up, spec.i_dn)` and discrete volume-averaged
/// MUSCL + Riemann numerical fluxes at faces `spec.i_up - 1/2` and
/// `spec.i_dn - 1/2`.
///
/// Matches [`crate::euler_porous::VolumeAveragedMusclPlugin`] term-for-term
/// using `limiter` and `flux` directly over flat `state.u` and `porosity.eps`
/// slices with zero heap allocations and no `f64` atomics. In multi-rank runs,
/// call [`measure_open_channel_cv_fluxes_muscl`] to reduce across all ranks via
/// [`CommHandle`].
///
/// # Panics
/// Panics if `spec.axis >= 3`, `spec.i_up >= spec.i_dn`,
/// `spec.i_dn >= global_grid.dims[spec.axis]`, or `mesh.n_ghost() < 1`.
#[allow(clippy::too_many_arguments)]
pub fn measure_open_channel_cv_fluxes_muscl_local(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    flux: &dyn RiemannFlux,
    limiter: IntrinsicLimiter,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    measure_open_channel_cv_fluxes_with_sampling_local(
        mesh,
        state,
        porosity,
        eos,
        global_grid,
        spec,
        OpenChannelCvFluxSampling::MusclRiemann { flux, limiter },
    )
}

/// MPI-safe open-channel control-volume mass and energy flux diagnostic
/// (cell-centered physical flux path).
///
/// Evaluates [`measure_open_channel_cv_fluxes_local`] on each rank and reduces
/// all inventory, flux, and plane-area totals via [`CommHandle::all_reduce_sum`]
/// so every rank receives the identical global [`OpenChannelCvFluxes`]. For
/// discrete MUSCL + Riemann face-flux sampling at faces `i_up - 1/2` and
/// `i_dn - 1/2`, see [`measure_open_channel_cv_fluxes_muscl`].
pub fn measure_open_channel_cv_fluxes(
    comm: &CommHandle,
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    measure_open_channel_cv_fluxes_with_sampling(
        comm,
        mesh,
        state,
        porosity,
        eos,
        global_grid,
        spec,
        OpenChannelCvFluxSampling::CellCentered,
    )
}

/// MPI-safe open-channel control-volume mass and energy flux diagnostic using
/// discrete MUSCL + Riemann face-flux sampling at faces `spec.i_up - 1/2` and
/// `spec.i_dn - 1/2`.
///
/// Evaluates [`measure_open_channel_cv_fluxes_muscl_local`] on each rank and
/// reduces all inventory, flux, and face-area totals via
/// [`CommHandle::all_reduce_sum`] so every rank receives the identical global
/// [`OpenChannelCvFluxes`].
#[allow(clippy::too_many_arguments)]
pub fn measure_open_channel_cv_fluxes_muscl(
    comm: &CommHandle,
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    flux: &dyn RiemannFlux,
    limiter: IntrinsicLimiter,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    measure_open_channel_cv_fluxes_with_sampling(
        comm,
        mesh,
        state,
        porosity,
        eos,
        global_grid,
        spec,
        OpenChannelCvFluxSampling::MusclRiemann { flux, limiter },
    )
}

/// Convenience wrapper around [`measure_open_channel_cv_fluxes`] for a
/// standalone CFD [`App`] holding [`UniformMesh`], [`FieldRegistry`] (with
/// [`CfdState`] and [`PorosityField`]), and [`EosResource`].
pub fn measure_app_open_channel_cv_fluxes(
    comm: &CommHandle,
    cfd_app: &App,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    let mesh = cfd_app
        .get_resource_ref::<UniformMesh>()
        .expect("UniformMesh resource required for open-channel CV flux diagnostic");
    let reg = cfd_app
        .get_resource_ref::<FieldRegistry>()
        .expect("FieldRegistry resource required for open-channel CV flux diagnostic");
    let eos = cfd_app
        .get_resource_ref::<EosResource>()
        .expect("EosResource required for open-channel CV flux diagnostic");
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    measure_open_channel_cv_fluxes(comm, &mesh, &st, &por, eos.0.as_ref(), global_grid, spec)
}

/// Convenience wrapper around [`measure_open_channel_cv_fluxes_muscl`] for a
/// standalone CFD [`App`] holding [`UniformMesh`], [`FieldRegistry`] (with
/// [`CfdState`] and [`PorosityField`]), [`EosResource`],
/// [`RiemannFluxResource`], and [`IntrinsicLimiter`].
pub fn measure_app_open_channel_cv_fluxes_muscl(
    comm: &CommHandle,
    cfd_app: &App,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    let mesh = cfd_app
        .get_resource_ref::<UniformMesh>()
        .expect("UniformMesh resource required for open-channel CV flux diagnostic");
    let reg = cfd_app
        .get_resource_ref::<FieldRegistry>()
        .expect("FieldRegistry resource required for open-channel CV flux diagnostic");
    let eos = cfd_app
        .get_resource_ref::<EosResource>()
        .expect("EosResource required for open-channel CV flux diagnostic");
    let flux = cfd_app
        .get_resource_ref::<RiemannFluxResource>()
        .expect("RiemannFluxResource required for discrete MUSCL open-channel CV flux diagnostic");
    let limiter = cfd_app
        .get_resource_ref::<IntrinsicLimiter>()
        .expect("IntrinsicLimiter required for discrete MUSCL open-channel CV flux diagnostic");
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    measure_open_channel_cv_fluxes_muscl(
        comm,
        &mesh,
        &st,
        &por,
        eos.0.as_ref(),
        flux.0.as_ref(),
        *limiter,
        global_grid,
        spec,
    )
}

/// Convenience wrapper around [`measure_open_channel_cv_fluxes`] for a
/// `grass_multi` parent [`App`] containing a named CFD sub-App (e.g. `"cfd"`).
pub fn measure_subapp_open_channel_cv_fluxes(
    comm: &CommHandle,
    parent: &App,
    cfd_ns: &str,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    let loc = inspect_subapp_resource::<UniformMesh, _>(parent, cfd_ns, |mesh| {
        inspect_subapp_resource::<FieldRegistry, _>(parent, cfd_ns, |reg| {
            inspect_subapp_resource::<EosResource, _>(parent, cfd_ns, |eos| {
                let st = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                measure_open_channel_cv_fluxes_local(
                    mesh,
                    &st,
                    &por,
                    eos.0.as_ref(),
                    global_grid,
                    spec,
                )
            })
        })
    });
    reduce_open_channel_cv_fluxes(comm, loc)
}

/// Convenience wrapper around [`measure_open_channel_cv_fluxes_muscl`] for a
/// `grass_multi` parent [`App`] containing a named CFD sub-App (e.g. `"cfd"`)
/// configured with [`crate::euler_porous::VolumeAveragedMusclPlugin`].
pub fn measure_subapp_open_channel_cv_fluxes_muscl(
    comm: &CommHandle,
    parent: &App,
    cfd_ns: &str,
    global_grid: &GlobalUniformGrid,
    spec: &OpenChannelCvSpec,
) -> OpenChannelCvFluxes {
    let loc = inspect_subapp_resource::<UniformMesh, _>(parent, cfd_ns, |mesh| {
        inspect_subapp_resource::<FieldRegistry, _>(parent, cfd_ns, |reg| {
            inspect_subapp_resource::<EosResource, _>(parent, cfd_ns, |eos| {
                inspect_subapp_resource::<RiemannFluxResource, _>(parent, cfd_ns, |flux| {
                    inspect_subapp_resource::<IntrinsicLimiter, _>(parent, cfd_ns, |limiter| {
                        let st = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        measure_open_channel_cv_fluxes_muscl_local(
                            mesh,
                            &st,
                            &por,
                            eos.0.as_ref(),
                            flux.0.as_ref(),
                            *limiter,
                            global_grid,
                            spec,
                        )
                    })
                })
            })
        })
    });
    reduce_open_channel_cv_fluxes(comm, loc)
}

/// Cumulative open-channel control-volume mass and energy conservation tracker
/// across macroscopic time steps.
///
/// Tracks the discrete integral balance
///
/// ```text
///   ΔM_cv + Σ_n Δt_n (F_{m,dn}^n - F_{m,up}^n) = Σ_n ΔM_{src}^n,
///   ΔE_cv + Σ_n Δt_n (F_{e,dn}^n - F_{e,up}^n) = Σ_n ΔE_{src}^n,
/// ```
///
/// with zero heap allocations and Neumaier-compensated accumulation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OpenChannelCvBalanceTracker {
    /// Initial control-volume snapshot at `t = t_0`.
    pub initial: OpenChannelCvFluxes,
    /// Most recently recorded control-volume snapshot.
    pub latest: OpenChannelCvFluxes,
    /// Cumulative net mass outflow `Σ Δt (F_{m,dn} - F_{m,up})` \[kg\].
    pub cum_mass_flux_net: f64,
    /// Cumulative gross upstream mass inflow `Σ Δt |F_{m,up}|` \[kg\].
    pub cum_mass_flux_in: f64,
    /// Cumulative net total-enthalpy outflow `Σ Δt (F_{e,dn} - F_{e,up})` \[J\].
    pub cum_energy_flux_net: f64,
    /// Cumulative gross upstream total-enthalpy inflow `Σ Δt |F_{e,up}|` \[J\].
    pub cum_energy_flux_in: f64,
    /// Cumulative internal gas mass source `Σ ΔM_src` \[kg\].
    pub cum_mass_source: f64,
    /// Cumulative internal gas energy source `Σ ΔE_src` \[J\].
    pub cum_energy_source: f64,
    /// Number of recorded macroscopic steps.
    pub steps: usize,
    mass_net_comp: f64,
    mass_in_comp: f64,
    energy_net_comp: f64,
    energy_in_comp: f64,
    mass_src_comp: f64,
    energy_src_comp: f64,
}

impl OpenChannelCvBalanceTracker {
    /// Initialize a tracker from the control-volume snapshot at `t = t_0`.
    pub fn new(initial: OpenChannelCvFluxes) -> Self {
        Self {
            initial,
            latest: initial,
            ..Self::default()
        }
    }

    /// Record one macroscopic step of duration `dt` \[s\] with snapshot `snap`
    /// and optional internal gas mass source `mass_source_step` \[kg\] and
    /// internal gas energy source `energy_source_step` \[J\] integrated over
    /// `dt` inside the control volume.
    pub fn record_step(
        &mut self,
        snap: OpenChannelCvFluxes,
        dt: f64,
        mass_source_step: f64,
        energy_source_step: f64,
    ) {
        neumaier_add(
            &mut self.cum_mass_flux_net,
            &mut self.mass_net_comp,
            dt * snap.net_mass_outflow_rate(),
        );
        neumaier_add(
            &mut self.cum_mass_flux_in,
            &mut self.mass_in_comp,
            dt * snap.mass_flux_up.abs(),
        );
        neumaier_add(
            &mut self.cum_energy_flux_net,
            &mut self.energy_net_comp,
            dt * snap.net_energy_outflow_rate(),
        );
        neumaier_add(
            &mut self.cum_energy_flux_in,
            &mut self.energy_in_comp,
            dt * snap.energy_flux_up.abs(),
        );
        neumaier_add(
            &mut self.cum_mass_source,
            &mut self.mass_src_comp,
            mass_source_step,
        );
        neumaier_add(
            &mut self.cum_energy_source,
            &mut self.energy_src_comp,
            energy_source_step,
        );
        self.latest = snap;
        self.steps += 1;
    }

    /// Compensated cumulative net mass outflow \[kg\].
    #[inline]
    pub fn total_mass_flux_net(&self) -> f64 {
        self.cum_mass_flux_net + self.mass_net_comp
    }

    /// Compensated cumulative gross upstream mass inflow \[kg\].
    #[inline]
    pub fn total_mass_flux_in(&self) -> f64 {
        self.cum_mass_flux_in + self.mass_in_comp
    }

    /// Compensated cumulative net total-enthalpy outflow \[J\].
    #[inline]
    pub fn total_energy_flux_net(&self) -> f64 {
        self.cum_energy_flux_net + self.energy_net_comp
    }

    /// Compensated cumulative gross upstream total-enthalpy inflow \[J\].
    #[inline]
    pub fn total_energy_flux_in(&self) -> f64 {
        self.cum_energy_flux_in + self.energy_in_comp
    }

    /// Compensated cumulative internal gas mass source \[kg\].
    #[inline]
    pub fn total_mass_source(&self) -> f64 {
        self.cum_mass_source + self.mass_src_comp
    }

    /// Compensated cumulative internal gas energy source \[J\].
    #[inline]
    pub fn total_energy_source(&self) -> f64 {
        self.cum_energy_source + self.energy_src_comp
    }

    /// Signed open-channel mass conservation residual
    /// `(M_cv - M_cv0) + cum_mass_flux_net - cum_mass_source` \[kg\].
    #[inline]
    pub fn mass_residual(&self) -> f64 {
        (self.latest.mass_cv - self.initial.mass_cv) + self.total_mass_flux_net()
            - self.total_mass_source()
    }

    /// Signed open-channel energy conservation residual
    /// `(E_cv - E_cv0) + cum_energy_flux_net - cum_energy_source` \[J\].
    #[inline]
    pub fn energy_residual(&self) -> f64 {
        (self.latest.energy_cv - self.initial.energy_cv) + self.total_energy_flux_net()
            - self.total_energy_source()
    }

    /// Relative open-channel mass balance error normalized by
    /// `max(|cum_mass_source|, cum_mass_flux_in, |extra_scale|, 1e-30)`.
    #[inline]
    pub fn mass_rel_error(&self, extra_scale: f64) -> f64 {
        let scale = self
            .total_mass_source()
            .abs()
            .max(self.total_mass_flux_in())
            .max(extra_scale.abs())
            .max(1.0e-30);
        self.mass_residual().abs() / scale
    }

    /// Relative open-channel energy balance error normalized by
    /// `max(|cum_energy_source|, cum_energy_flux_in, |extra_scale|, 1e-30)`.
    #[inline]
    pub fn energy_rel_error(&self, extra_scale: f64) -> f64 {
        let scale = self
            .total_energy_source()
            .abs()
            .max(self.total_energy_flux_in())
            .max(extra_scale.abs())
            .max(1.0e-30);
        self.energy_residual().abs() / scale
    }
}

