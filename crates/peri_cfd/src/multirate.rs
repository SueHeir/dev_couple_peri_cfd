//! Generic multirate coupling schedule for long-duration porous-solid heating
//! in compressible flow.
//!
//! ## Physical motivation
//!
//! In porous-media gas–solid coupling, the compressible gas phase reaches
//! quasi-steady equilibrium on the acoustic / convective flushing timescale
//! (`~ms`), whereas the porous solid evolves thermally, mechanically, and
//! chemically over `10–100+ s`. Marching both phases at the explicit acoustic
//! CFL timestep (`Δt_acoustic ~ 10⁻⁶–10⁻⁵ s`) requires `10⁶–10⁸` steps for a
//! `40+ s` solid transient.
//!
//! This module builds on [`crate::quasi_steady`] (low-Mach Weiss–Smith
//! preconditioning, Anderson acceleration, Jameson dual-time stepping) and
//! [`crate::boundary`] (non-reflecting characteristic inflow/outlet BCs) to
//! alternate:
//!
//! 1. **Solid → CFD export** of solid volume fraction `φ`, solid temperature
//!    `T_s`, and optional per-point gas mass/energy release rates `(ṁ_p, Ė_p)`.
//! 2. **CFD pseudo-steady or dual-time sub-cycled solve** over the macroscopic
//!    exchange interval `Δt_exch`, warm-started from the previous gas state.
//! 3. **CFD → Solid import** of interpolated gas state, Darcy–Forchheimer +
//!    pressure-gradient forces, and interphase heat transfer `Q̇_{gs,p}`.
//! 4. **Long solid advance** over `Δt_exch`, subdivided into
//!    `n_solid = ceil(Δt_exch / Δt_{solid,max})` uniform solid steps
//!    `Δt_solid = Δt_exch / n_solid` so the solid integrator stays strictly
//!    within its own stability limit while landing exactly on `t + Δt_exch`.
//! 5. **Adaptive exchange-interval update** driven by measured solid-state
//!    change rates (`|ΔT_s|`, `|Δφ|`, `|Δṁ|`), smoothly refining `Δt_exch`
//!    during rapid heating or source transients and expanding `Δt_exch` as the
//!    solid approaches slow diffusion or steady state.
//!
//! ## GPU-aware memory layout
//!
//! All state-change snapshots ([`MultirateSolidSnapshot`]) and mass-source
//! exchange buffers ([`PeriPointMassSource`]) use flat Structure-of-Arrays
//! (SoA) `Vec<f64>` columns with zero heap allocations in the hot loop once
//! sized, and no `f64` atomics.

use std::any::TypeId;

use cfd_eos::EosResource;
use cfd_solver::{RiemannFluxResource, SolverState};
use cfd_state::{CfdState, ConsVar};
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_app::prelude::*;
#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;
use grass_multi::{MultiAppExt, MultiRes, MultiResMut, SubApps};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::PeriAtom;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, Real};

use crate::deposit::{
    DepositionStats, GlobalUniformGrid, PeriPointSet, PorosityConfig, PorosityField,
};
#[cfg(not(feature = "mpi-routing"))]
use crate::drag::darcy_forchheimer_source_system;
use crate::drag::{DragConfig, InterphaseForceField, PointPermeability};
use crate::euler_porous::IntrinsicLimiter;
#[cfg(feature = "mpi-routing")]
use crate::heat::compute_heat_exchange_all_stages_mpi_system;
#[cfg(not(feature = "mpi-routing"))]
use crate::heat::{compute_heat_exchange_all_stages_system, compute_heat_exchange_system};
use crate::heat::{
    cfd_energy_source_system, export_peri_points_thermal, import_heat_exchange,
    total_solid_energy, try_subapp_peri_thermal_stable_dt, BackPlaneFlux, CfdEnergySourceField,
    HeatExchangeConfig, HeatTransferCorrelation, InterphaseHeatTransfer, PeriPointThermal,
    PointImplicitLtnePlugin, PERI_THERMAL_SUBCYCLE_CFL,
};
use crate::interp::{cell_intrinsic_pressure, InterpolatedGasField};
use crate::mpi_util::CommHandle;
use crate::point_source::{
    deposit_point_mass_energy_rates_global, PointMassEnergySourceField,
    PointMassEnergySourcePlugin,
};
use crate::quasi_steady::{
    advance_subapp_quasi_steady, measure_subapp_open_channel_cv_fluxes,
    measure_subapp_open_channel_cv_fluxes_muscl, OpenChannelCvBalanceTracker, OpenChannelCvFluxes,
    OpenChannelCvSpec, PorousFlowAdvanceMode, QuasiSteadyAdvancePlugin, QuasiSteadyConfig,
    QuasiSteadyDriverState, QuasiSteadyReport,
};
#[cfg(feature = "mpi-routing")]
use crate::seam::{
    compute_heat_exchange_mpi_system, darcy_forchheimer_source_mpi_system,
    deposit_point_mass_energy_rates_mpi, sync_mpi_thermal_system, MpiCouplingBuffers,
};
use crate::seam::{
    deposit_points_system, export_peri_points, import_gas_state, import_interphase_forces,
    inspect_subapp_resource, interpolate_gas_system, with_subapp_resource, CfdNs, CouplePhase,
    PeriNs, PeriSolidFraction, PorosityRateTracker,
};

/// Safely inspect an optional resource `T` on a named `grass_multi` sub-App.
fn try_inspect_subapp_resource<T: 'static, R>(
    parent: &App,
    sub: &str,
    f: impl FnOnce(&T) -> R,
) -> Option<R> {
    let subs = parent.get_resource_ref::<SubApps>()?;
    let participant = subs.find(sub)?;
    let cell = participant.resource_cell(TypeId::of::<T>())?;
    let borrow = cell.borrow();
    borrow.downcast_ref::<T>().map(f)
}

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

// ─── Per-point gas mass & energy source seam resource ────────────────────────

/// Flat SoA per-point gas mass and energy release rates exchanged from
/// `PeriNs` to `CfdNs` alongside [`PeriPointSet`] and [`PeriPointThermal`].
///
/// On `PeriNs`, entries are indexed by local atom index `0..atoms.nlocal()`.
/// During [`CouplePhase::Export`], [`export_peri_point_mass_sources`] filters
/// and copies active (non-fictitious) point rates into `CfdNs` so indices
/// match `PeriPointSet.points` 1-to-1. Leaving `mdot` and `edot` empty
/// disables mass/energy injection with zero overhead.
#[derive(Clone, Debug, Default)]
pub struct PeriPointMassSource {
    /// Per-point gas mass injection rate `ṁ_p` [kg/s] (positive = solid → gas).
    pub mdot: Vec<f64>,
    /// Per-point gas total-energy injection rate `Ė_p` \[W\] (positive = solid → gas).
    pub edot: Vec<f64>,
    /// Compensated total mass injection rate `Σ_p ṁ_p` [kg/s].
    pub total_mdot_kg_s: f64,
    /// Compensated total energy injection rate `Σ_p Ė_p` \[W\].
    pub total_edot_watts: f64,
}

impl PeriPointMassSource {
    /// Pre-allocate SoA buffers for `n` points initialized to zero.
    pub fn with_capacity(n: usize) -> Self {
        Self {
            mdot: vec![0.0; n],
            edot: vec![0.0; n],
            total_mdot_kg_s: 0.0,
            total_edot_watts: 0.0,
        }
    }

    /// Clear all per-point rates (disables injection without deallocating).
    pub fn clear(&mut self) {
        self.mdot.clear();
        self.edot.clear();
        self.total_mdot_kg_s = 0.0;
        self.total_edot_watts = 0.0;
    }

    /// Resize buffers to `n` and zero all entries without reallocating if
    /// capacity is already sufficient.
    pub fn reset(&mut self, n: usize) {
        self.mdot.resize(n, 0.0);
        self.mdot.fill(0.0);
        self.edot.resize(n, 0.0);
        self.edot.fill(0.0);
        self.total_mdot_kg_s = 0.0;
        self.total_edot_watts = 0.0;
    }

    /// Populate from explicit per-point mass (`mdot` [kg/s]) and energy
    /// (`edot` \[W\]) rates and update compensated totals.
    ///
    /// # Panics
    /// Panics if `mdot.len() != edot.len()`.
    pub fn set_rates(&mut self, mdot: &[f64], edot: &[f64]) {
        assert_eq!(
            mdot.len(),
            edot.len(),
            "PeriPointMassSource::set_rates requires equal slice lengths"
        );
        self.mdot.clear();
        self.mdot.extend_from_slice(mdot);
        self.edot.clear();
        self.edot.extend_from_slice(edot);
        self.recompute_totals();
    }

    /// Populate from per-point mass rates `mdot` [kg/s] and specific injected
    /// total enthalpy/energy `e_inj` [J/kg] (`edot[k] = mdot[k] * e_inj[k]`).
    ///
    /// # Panics
    /// Panics if `mdot.len() != e_inj.len()`.
    pub fn set_mass_and_specific_energy(&mut self, mdot: &[f64], e_inj: &[f64]) {
        assert_eq!(
            mdot.len(),
            e_inj.len(),
            "PeriPointMassSource::set_mass_and_specific_energy requires equal slice lengths"
        );
        self.mdot.clear();
        self.mdot.extend_from_slice(mdot);
        self.edot.clear();
        self.edot.reserve(mdot.len());
        for (&m, &e) in mdot.iter().zip(e_inj.iter()) {
            self.edot.push(m * e);
        }
        self.recompute_totals();
    }

    /// Recompute Neumaier-compensated `total_mdot_kg_s` and `total_edot_watts`
    /// from the current `mdot` and `edot` slices.
    pub fn recompute_totals(&mut self) {
        let mut ms = 0.0;
        let mut mc = 0.0;
        let mut es = 0.0;
        let mut ec = 0.0;
        let n = self.mdot.len().min(self.edot.len());
        for i in 0..n {
            neumaier_add(&mut ms, &mut mc, self.mdot[i]);
            neumaier_add(&mut es, &mut ec, self.edot[i]);
        }
        self.total_mdot_kg_s = ms + mc;
        self.total_edot_watts = es + ec;
    }

    /// Number of point entries currently populated.
    #[inline]
    pub fn len(&self) -> usize {
        self.mdot.len().min(self.edot.len())
    }

    /// Whether no point mass/energy sources are currently active.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Parent `CouplePhase::Export` system: copy per-point gas mass and energy
/// release rates from `PeriNs` to `CfdNs`, filtering through
/// `PeriPointThermal.point_indices` when present so indices match
/// `PeriPointSet.points` 1-to-1.
pub fn export_peri_point_mass_sources(
    src: MultiRes<PeriPointMassSource, PeriNs>,
    point_th: MultiRes<PeriPointThermal, CfdNs>,
    mut dst: MultiResMut<PeriPointMassSource, CfdNs>,
) {
    dst.clear();
    if src.is_empty() {
        return;
    }
    let mut ms = 0.0;
    let mut mc = 0.0;
    let mut es = 0.0;
    let mut ec = 0.0;
    if !point_th.point_indices.is_empty() {
        dst.mdot.reserve(point_th.point_indices.len());
        dst.edot.reserve(point_th.point_indices.len());
        for &idx in &point_th.point_indices {
            let m = src.mdot.get(idx).copied().unwrap_or(0.0);
            let e = src.edot.get(idx).copied().unwrap_or(0.0);
            dst.mdot.push(m);
            dst.edot.push(e);
            neumaier_add(&mut ms, &mut mc, m);
            neumaier_add(&mut es, &mut ec, e);
        }
    } else {
        let n = src.len();
        dst.mdot.extend_from_slice(&src.mdot[..n]);
        dst.edot.extend_from_slice(&src.edot[..n]);
        for i in 0..n {
            neumaier_add(&mut ms, &mut mc, dst.mdot[i]);
            neumaier_add(&mut es, &mut ec, dst.edot[i]);
        }
    }
    dst.total_mdot_kg_s = ms + mc;
    dst.total_edot_watts = es + ec;
}

/// CFD sub-App `PreFlux` system: conservatively deposit `PeriPointMassSource`
/// onto `PointMassEnergySourceField` using the exact [`PorosityConfig`]
/// deposition stencil (`axis_stencil`).
///
/// Under `feature = "mpi-routing"`, routes local per-point rates across ranks
/// via `deposit_point_mass_energy_rates_mpi` so all ranks participate in the
/// collective exchange even if a rank owns zero local PD points.
/// When `src` is empty in serial mode, zeroes `out` without allocating.
#[allow(clippy::too_many_arguments)]
pub fn deposit_point_mass_sources_system(
    mesh: Res<UniformMesh>,
    points: Res<PeriPointSet>,
    por_cfg: Res<PorosityConfig>,
    src: Res<PeriPointMassSource>,
    mut out: ResMut<PointMassEnergySourceField>,
    solver: Option<Res<SolverState>>,
    mesh_cfg: Option<Res<UniformMeshConfig>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    #[cfg(feature = "mpi-routing")] mut mpi_bufs: Option<ResMut<MpiCouplingBuffers>>,
) {
    // Hold deposited point mass/energy sources fixed across RK stages of a step
    // (mirrors `sync_mpi_thermal_system` and `compute_heat_exchange_mpi_system`).
    if let Some(s) = solver.as_deref() {
        if s.rk_stage != cfd_solver::RkStage::First && out.s_rho.len() == mesh.n_cells_total() {
            return;
        }
    }

    let global = match mesh_cfg.as_deref() {
        Some(c) => GlobalUniformGrid::from_mesh_config(c),
        None => GlobalUniformGrid::from_serial_mesh(&mesh),
    };
    let n = points.points.len().min(src.len());

    #[cfg(feature = "mpi-routing")]
    {
        if let (Some(comm_res), Some(bufs)) = (comm.as_deref(), mpi_bufs.as_deref_mut()) {
            if comm_res.size() > 1 {
                let global_active = comm_res.0.all_reduce_sum_f64(n as f64);
                if global_active == 0.0 {
                    out.reset(mesh.n_cells_total());
                    return;
                }
                let n_pts = points.points.len();
                let mut mdot_pad;
                let mut edot_pad;
                let (mdot_slice, edot_slice): (&[f64], &[f64]) =
                    if src.mdot.len() >= n_pts && src.edot.len() >= n_pts {
                        (&src.mdot[..n_pts], &src.edot[..n_pts])
                    } else {
                        mdot_pad = vec![0.0; n_pts];
                        edot_pad = vec![0.0; n_pts];
                        mdot_pad[..n].copy_from_slice(&src.mdot[..n]);
                        edot_pad[..n].copy_from_slice(&src.edot[..n]);
                        (&mdot_pad, &edot_pad)
                    };
                let _ = deposit_point_mass_energy_rates_mpi(
                    &mesh,
                    &global,
                    &points.points,
                    mdot_slice,
                    edot_slice,
                    *por_cfg,
                    comm_res.0.as_ref(),
                    bufs,
                    &mut out,
                );
                return;
            }
        }
    }

    if n == 0 {
        out.reset(mesh.n_cells_total());
        return;
    }
    deposit_point_mass_energy_rates_global(
        &mesh,
        &global,
        &points.points[..n],
        &src.mdot[..n],
        &src.edot[..n],
        *por_cfg,
        &mut out,
    );
}

// ─── Exchange-interval policy & adaptive controller ──────────────────────────

/// Configuration for adaptive multirate exchange-interval selection driven by
/// solid-state change rates.
///
/// After each exchange interval `Δt_exch`, the controller evaluates the
/// dimensionless state-change indicator
///
/// ```text
///   η = max( ΔT_max / ΔT_tol,  ΔT_rel / ΔT_rel_tol,  Δφ_max / Δφ_tol,  Δṁ_rel / Δṁ_rel_tol )
/// ```
///
/// and updates the next exchange interval via
///
/// ```text
///   Δt_{exch,next} = clamp(Δt_exch · clamp(safety / η^p, min_shrink, max_grow), dt_min, dt_max).
/// ```
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveExchangeConfig {
    /// Initial exchange interval `Δt_{exch,0}` \[s\].
    pub dt_exch_init: f64,
    /// Lower bound on the exchange interval `Δt_{exch,min}` \[s\].
    pub dt_exch_min: f64,
    /// Upper bound on the exchange interval `Δt_{exch,max}` \[s\].
    pub dt_exch_max: f64,
    /// Target maximum absolute solid temperature change `ΔT_tol` \[K\] per
    /// exchange interval (`<= 0.0` disables this check; default `2.0 K`).
    pub max_temp_change_k: f64,
    /// Optional target maximum relative solid temperature change
    /// `max_p |ΔT_p| / max(|T_p|, 1)` (`<= 0.0` disables; default `0.0`).
    pub max_rel_temp_change: f64,
    /// Target maximum solid volume fraction change `Δφ_tol` per exchange
    /// interval (`<= 0.0` disables; default `1e-3`).
    pub max_phi_change: f64,
    /// Target maximum relative mass-source rate change per exchange interval
    /// (`<= 0.0` disables; default `0.05`).
    pub max_rel_mass_source_change: f64,
    /// Floor [kg/s] used to normalize mass-source rate changes when `|ṁ|` is
    /// near zero (default `1e-12`).
    pub mass_source_floor: f64,
    /// Controller safety factor in `(0, 1]` (default `0.9`).
    pub safety_factor: f64,
    /// Controller exponent `p ∈ (0, 1]` (default `0.85`).
    pub growth_exponent: f64,
    /// Minimum multiplicative shrink factor per exchange step (default `0.5`).
    pub min_shrink_factor: f64,
    /// Maximum multiplicative growth factor per exchange step (default `1.5`).
    pub max_grow_factor: f64,
}

impl Default for AdaptiveExchangeConfig {
    fn default() -> Self {
        Self {
            dt_exch_init: 0.25,
            dt_exch_min: 1.0e-3,
            dt_exch_max: 2.0,
            max_temp_change_k: 2.0,
            max_rel_temp_change: 0.0,
            max_phi_change: 1.0e-3,
            max_rel_mass_source_change: 0.05,
            mass_source_floor: 1.0e-12,
            safety_factor: 0.9,
            growth_exponent: 0.85,
            min_shrink_factor: 0.5,
            max_grow_factor: 1.5,
        }
    }
}

/// Strategy for selecting the macroscopic exchange interval `Δt_exch` between
/// CFD quasi-steady/dual-time solves.
#[derive(Clone, Copy, Debug)]
pub enum ExchangeIntervalPolicy {
    /// Constant exchange interval `dt_exch` \[s\] (useful for halving-based
    /// exchange-interval convergence studies).
    Fixed {
        /// Fixed exchange interval `Δt_exch` \[s\].
        dt_exch: f64,
    },
    /// Adaptive exchange interval driven by solid-state change rates.
    Adaptive(AdaptiveExchangeConfig),
}

impl ExchangeIntervalPolicy {
    /// Initial exchange interval `Δt_{exch,0}` \[s\].
    #[inline]
    pub fn initial_dt_exch(&self) -> f64 {
        match *self {
            Self::Fixed { dt_exch } => dt_exch,
            Self::Adaptive(cfg) => cfg.dt_exch_init.clamp(cfg.dt_exch_min, cfg.dt_exch_max),
        }
    }
}

/// Top-level configuration for [`MultirateDriver`].
#[derive(Clone, Copy, Debug)]
pub struct MultirateConfig {
    /// Fixed or adaptive macroscopic exchange-interval policy.
    pub policy: ExchangeIntervalPolicy,
    /// Maximum allowed solid sub-step size `Δt_{solid,max}` \[s\].
    ///
    /// Each exchange interval `Δt_exch` is subdivided into
    /// `n_solid = ceil(Δt_exch / Δt_{solid,max}).max(1)` uniform solid steps
    /// `Δt_solid = Δt_exch / n_solid`.
    pub dt_solid_max: f64,
    /// Configuration for the CFD pseudo-steady / dual-time relaxation inside
    /// each exchange step.
    pub quasi_steady: QuasiSteadyConfig,
}

impl Default for MultirateConfig {
    fn default() -> Self {
        Self {
            policy: ExchangeIntervalPolicy::Adaptive(AdaptiveExchangeConfig::default()),
            dt_solid_max: 0.05,
            quasi_steady: QuasiSteadyConfig::default(),
        }
    }
}

/// Measured solid-state change magnitudes and rates across one exchange
/// interval `Δt_exch`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolidChangeRates {
    /// Exchange interval duration `Δt_exch` \[s\].
    pub dt_exch: f64,
    /// Maximum absolute solid temperature change `max_p |ΔT_{s,p}|` \[K\].
    pub max_delta_temp_k: f64,
    /// Maximum relative solid temperature change `max_p |ΔT_{s,p}| / max(|T_{s,p}|, 1)`.
    pub max_rel_delta_temp: f64,
    /// Maximum solid temperature rate `max_p |ΔT_{s,p}| / Δt_exch` [K/s].
    pub max_temp_rate_k_s: f64,
    /// Maximum solid volume fraction change `max_c |Δφ_c|`.
    pub max_delta_phi: f64,
    /// Maximum solid volume fraction rate `max_c |Δφ_c| / Δt_exch` [1/s].
    pub max_phi_rate_s: f64,
    /// Maximum relative per-point mass-source rate change.
    pub max_rel_delta_mdot: f64,
    /// Dimensionless combined change indicator `η = max(δ_T, δ_φ, δ_ṁ)`.
    /// Values `<= 1.0` are within all configured tolerances.
    pub indicator: f64,
}

/// Compute the dimensionless combined indicator `η` and next exchange interval
/// `Δt_{exch,next}` from measured [`SolidChangeRates`] and
/// [`AdaptiveExchangeConfig`].
///
/// Pure function suitable for unit testing and deterministic replay.
pub fn compute_next_exchange_interval(
    dt_curr: f64,
    rates: &mut SolidChangeRates,
    cfg: &AdaptiveExchangeConfig,
) -> f64 {
    let mut eta = 0.0_f64;
    if cfg.max_temp_change_k > 0.0 {
        eta = eta.max(rates.max_delta_temp_k / cfg.max_temp_change_k);
    }
    if cfg.max_rel_temp_change > 0.0 {
        eta = eta.max(rates.max_rel_delta_temp / cfg.max_rel_temp_change);
    }
    if cfg.max_phi_change > 0.0 {
        eta = eta.max(rates.max_delta_phi / cfg.max_phi_change);
    }
    if cfg.max_rel_mass_source_change > 0.0 {
        eta = eta.max(rates.max_rel_delta_mdot / cfg.max_rel_mass_source_change);
    }
    rates.indicator = eta;

    let factor = if eta <= 1.0e-12 || !eta.is_finite() {
        cfg.max_grow_factor
    } else {
        let p = cfg.growth_exponent.clamp(0.1, 1.0);
        let raw = cfg.safety_factor / eta.powf(p);
        raw.clamp(cfg.min_shrink_factor, cfg.max_grow_factor)
    };
    (dt_curr * factor).clamp(cfg.dt_exch_min, cfg.dt_exch_max)
}

// ─── Allocation-free SoA solid-state snapshot ────────────────────────────────

/// Allocation-free SoA snapshot of the solid state at the previous exchange
/// point, used to measure `SolidChangeRates` across each macroscopic interval.
#[derive(Clone, Debug, Default)]
pub struct MultirateSolidSnapshot {
    prev_temp: Vec<f64>,
    prev_phi: Vec<f64>,
    prev_mdot: Vec<f64>,
    initialized: bool,
}

impl MultirateSolidSnapshot {
    /// Capture current `(T_s, φ, ṁ)` slices into internal SoA buffers without
    /// reallocating once sized.
    pub fn capture(&mut self, temps: &[f64], phi: &[f64], mdot: &[f64]) {
        self.prev_temp.clear();
        self.prev_temp.extend_from_slice(temps);
        self.prev_phi.clear();
        self.prev_phi.extend_from_slice(phi);
        self.prev_mdot.clear();
        self.prev_mdot.extend_from_slice(mdot);
        self.initialized = true;
    }

    /// Measure solid-state changes between the stored snapshot and the current
    /// `(temps, phi, mdot)` slices, then overwrite the stored snapshot in place
    /// (zero allocations after first call).
    pub fn measure_and_update(
        &mut self,
        dt_exch: f64,
        temps: &[f64],
        phi: &[f64],
        mdot: &[f64],
        mass_source_floor: f64,
    ) -> SolidChangeRates {
        if !self.initialized {
            self.capture(temps, phi, mdot);
            return SolidChangeRates {
                dt_exch,
                ..SolidChangeRates::default()
            };
        }

        let inv_dt = 1.0 / dt_exch.max(1.0e-30);
        let mut max_dt = 0.0_f64;
        let mut max_rel_dt = 0.0_f64;
        for (&t_cur, &t_prev) in temps.iter().zip(self.prev_temp.iter()) {
            let d = (t_cur - t_prev).abs();
            max_dt = max_dt.max(d);
            let scale = t_cur.abs().max(t_prev.abs()).max(1.0);
            max_rel_dt = max_rel_dt.max(d / scale);
        }

        let mut max_dphi = 0.0_f64;
        for (&p_cur, &p_prev) in phi.iter().zip(self.prev_phi.iter()) {
            max_dphi = max_dphi.max((p_cur - p_prev).abs());
        }

        let mut max_rel_dmdot = 0.0_f64;
        let floor = mass_source_floor.max(1.0e-30);
        for (&m_cur, &m_prev) in mdot.iter().zip(self.prev_mdot.iter()) {
            let d = (m_cur - m_prev).abs();
            let scale = m_cur.abs().max(m_prev.abs()).max(floor);
            if d > 0.0 {
                max_rel_dmdot = max_rel_dmdot.max(d / scale);
            }
        }

        self.capture(temps, phi, mdot);

        SolidChangeRates {
            dt_exch,
            max_delta_temp_k: max_dt,
            max_rel_delta_temp: max_rel_dt,
            max_temp_rate_k_s: max_dt * inv_dt,
            max_delta_phi: max_dphi,
            max_phi_rate_s: max_dphi * inv_dt,
            max_rel_delta_mdot: max_rel_dmdot,
            indicator: 0.0,
        }
    }
}

// ─── Global mass & energy conservation tracker ───────────────────────────────

/// Cumulative global mass and energy conservation tracker for long-duration
/// multirate porous-solid heating in an open compressible channel.
///
/// Tracks:
/// - **Gas mass conservation**:
///   `ΔM_{gas,cv} + Σ Δt (F_{m,dn} - F_{m,up}) - Σ Δt ṁ_{src} = 0`
/// - **Gas energy conservation**:
///   `ΔE_{gas,cv} + Σ Δt (F_{e,dn} - F_{e,up}) + Σ Δt Q̇_{gs} - Σ Δt Ė_{src} = 0`
/// - **Solid energy conservation**:
///   `ΔE_{solid} - Σ Δt Q̇_{gs} - Σ Δt Q̇_{solid,bc} = 0`
/// - **Coupled global energy conservation** (gas CV + solid):
///   `ΔE_{solid} + ΔE_{gas,cv} + Σ Δt (F_{e,dn} - F_{e,up}) - Σ Δt Ė_{src} - Σ Δt Q̇_{solid,bc} = 0`
///
/// All accumulations use Neumaier compensated summation with zero heap
/// allocations and no `f64` atomics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MultirateConservationTracker {
    /// Open-channel gas CV flux & inventory balance tracker.
    pub cv: OpenChannelCvBalanceTracker,
    /// Initial solid thermal energy `E_solid(t_0)` \[J\].
    pub initial_solid_energy_j: f64,
    /// Most recent solid thermal energy `E_solid(t_n)` \[J\].
    pub latest_solid_energy_j: f64,
    /// Cumulative interphase heat transferred gas → solid `Σ Δt Q̇_{gs}` \[J\].
    cum_q_gs_j: f64,
    cum_q_gs_comp: f64,
    /// Cumulative solid boundary conductive heat input `Σ Δt Q̇_{solid,bc}` \[J\].
    cum_q_solid_bc_j: f64,
    cum_q_solid_bc_comp: f64,
    /// Cumulative point mass source `Σ Δt ṁ_{src}` \[kg\].
    cum_mass_src_kg: f64,
    cum_mass_src_comp: f64,
    /// Cumulative point energy source `Σ Δt Ė_{src}` \[J\].
    cum_energy_src_j: f64,
    cum_energy_src_comp: f64,
    /// Cumulative compaction work done by the deforming solid on the gas
    /// `Σ Δt (-Σ_{c ∈ CV} V_c p_c ∂ε/∂t)` \[J\].
    cum_compaction_work_j: f64,
    cum_compaction_work_comp: f64,
}

impl MultirateConservationTracker {
    /// Initialize from the `t = t_0` control-volume gas snapshot and solid
    /// thermal energy.
    pub fn new(initial_cv: OpenChannelCvFluxes, initial_solid_energy_j: f64) -> Self {
        Self {
            cv: OpenChannelCvBalanceTracker::new(initial_cv),
            initial_solid_energy_j,
            latest_solid_energy_j: initial_solid_energy_j,
            ..Self::default()
        }
    }

    /// Record one completed multirate exchange interval of duration `dt_exch` \[s\]
    /// with zero compaction work (stationary skeleton).
    #[allow(clippy::too_many_arguments)]
    pub fn record_exchange(
        &mut self,
        cv_snap: OpenChannelCvFluxes,
        solid_energy_j: f64,
        dt_exch: f64,
        q_gs_watts: f64,
        q_solid_bc_watts: f64,
        mdot_src_kg_s: f64,
        edot_src_watts: f64,
    ) {
        self.record_exchange_with_work(
            cv_snap,
            solid_energy_j,
            dt_exch,
            q_gs_watts,
            q_solid_bc_watts,
            mdot_src_kg_s,
            edot_src_watts,
            0.0,
        );
    }

    /// Record one completed multirate exchange interval of duration `dt_exch` \[s\],
    /// including optional compaction work rate `compaction_work_watts = -Σ_{c ∈ CV} V_c p_c ∂ε/∂t`
    /// \[W\] done by a deforming skeleton on the gas phase.
    #[allow(clippy::too_many_arguments)]
    pub fn record_exchange_with_work(
        &mut self,
        cv_snap: OpenChannelCvFluxes,
        solid_energy_j: f64,
        dt_exch: f64,
        q_gs_watts: f64,
        q_solid_bc_watts: f64,
        mdot_src_kg_s: f64,
        edot_src_watts: f64,
        compaction_work_watts: f64,
    ) {
        let dm_src = dt_exch * mdot_src_kg_s;
        let de_src = dt_exch * edot_src_watts;
        let dq_gs = dt_exch * q_gs_watts;
        let dq_bc = dt_exch * q_solid_bc_watts;
        let dw_comp = dt_exch * compaction_work_watts;

        // Gas CV receives mass source `dm_src` and net energy source
        // `de_src - dq_gs + dw_comp`.
        self.cv
            .record_step(cv_snap, dt_exch, dm_src, de_src - dq_gs + dw_comp);

        neumaier_add(&mut self.cum_q_gs_j, &mut self.cum_q_gs_comp, dq_gs);
        neumaier_add(
            &mut self.cum_q_solid_bc_j,
            &mut self.cum_q_solid_bc_comp,
            dq_bc,
        );
        neumaier_add(&mut self.cum_mass_src_kg, &mut self.cum_mass_src_comp, dm_src);
        neumaier_add(
            &mut self.cum_energy_src_j,
            &mut self.cum_energy_src_comp,
            de_src,
        );
        neumaier_add(
            &mut self.cum_compaction_work_j,
            &mut self.cum_compaction_work_comp,
            dw_comp,
        );
        self.latest_solid_energy_j = solid_energy_j;
    }

    /// Change in solid thermal energy `E_solid(t) - E_solid(t_0)` \[J\].
    #[inline]
    pub fn solid_energy_change_j(&self) -> f64 {
        self.latest_solid_energy_j - self.initial_solid_energy_j
    }

    /// Cumulative interphase heat transferred gas → solid `Σ Δt Q̇_{gs}` \[J\].
    #[inline]
    pub fn cum_interphase_heat_j(&self) -> f64 {
        self.cum_q_gs_j + self.cum_q_gs_comp
    }

    /// Cumulative solid boundary conductive heat input `Σ Δt Q̇_{solid,bc}` \[J\].
    #[inline]
    pub fn cum_solid_bc_heat_j(&self) -> f64 {
        self.cum_q_solid_bc_j + self.cum_q_solid_bc_comp
    }

    /// Cumulative point mass source `Σ Δt ṁ_{src}` \[kg\].
    #[inline]
    pub fn cum_mass_source_kg(&self) -> f64 {
        self.cum_mass_src_kg + self.cum_mass_src_comp
    }

    /// Cumulative point energy source `Σ Δt Ė_{src}` \[J\].
    #[inline]
    pub fn cum_energy_source_j(&self) -> f64 {
        self.cum_energy_src_j + self.cum_energy_src_comp
    }

    /// Cumulative compaction work done by the deforming solid on the gas
    /// `Σ Δt (-Σ_{c ∈ CV} V_c p_c ∂ε/∂t)` \[J\].
    #[inline]
    pub fn cum_compaction_work_j(&self) -> f64 {
        self.cum_compaction_work_j + self.cum_compaction_work_comp
    }

    /// Global gas CV mass conservation residual
    /// `ΔM_{gas,cv} + Σ Δt (F_{m,dn} - F_{m,up}) - Σ Δt ṁ_{src}` \[kg\].
    #[inline]
    pub fn mass_balance_residual_kg(&self) -> f64 {
        self.cv.mass_residual()
    }

    /// Relative global mass conservation error normalized by cumulative mass
    /// throughput + initial inventory + cumulative mass source.
    #[inline]
    pub fn rel_mass_balance_error(&self) -> f64 {
        let scale = (self.cv.initial.mass_cv.abs()
            + self.cv.total_mass_flux_in()
            + self.cum_mass_source_kg().abs())
        .max(1.0e-30);
        self.mass_balance_residual_kg().abs() / scale
    }

    /// Solid-only energy conservation residual
    /// `ΔE_{solid} - Σ Δt Q̇_{gs} - Σ Δt Q̇_{solid,bc}` \[J\].
    #[inline]
    pub fn solid_energy_balance_residual_j(&self) -> f64 {
        self.solid_energy_change_j() - self.cum_interphase_heat_j() - self.cum_solid_bc_heat_j()
    }

    /// Relative solid energy conservation error.
    #[inline]
    pub fn rel_solid_energy_balance_error(&self) -> f64 {
        let scale = self
            .initial_solid_energy_j
            .abs()
            .max(self.cum_interphase_heat_j().abs())
            .max(1.0e-30);
        self.solid_energy_balance_residual_j().abs() / scale
    }

    /// Coupled global (gas CV + solid) energy conservation residual
    /// `ΔE_{solid} + ΔE_{gas,cv} + Σ Δt (F_{e,dn} - F_{e,up}) - Σ Δt Ė_{src} - Σ Δt Q̇_{solid,bc}` \[J\].
    #[inline]
    pub fn coupled_energy_balance_residual_j(&self) -> f64 {
        self.cv.energy_residual() + self.solid_energy_balance_residual_j()
    }

    /// Relative coupled global energy conservation error normalized by
    /// cumulative gas enthalpy throughput + initial gas & solid energies +
    /// cumulative external/mass energy sources.
    #[inline]
    pub fn rel_coupled_energy_balance_error(&self) -> f64 {
        let scale = (self.cv.initial.energy_cv.abs()
            + self.initial_solid_energy_j.abs()
            + self.cv.total_energy_flux_in()
            + self.cum_energy_source_j().abs()
            + self.cum_solid_bc_heat_j().abs()
            + self.cum_compaction_work_j().abs())
        .max(1.0e-30);
        self.coupled_energy_balance_residual_j().abs() / scale
    }
}

// ─── Parent-App step control & systems ───────────────────────────────────────

/// Parent-App resource controlling the active exchange interval and solid
/// sub-step subdivision during each `parent.run()` tick of a multirate coupled
/// simulation.
#[derive(Clone, Copy, Debug)]
pub struct MultirateStepControl {
    /// Macroscopic exchange interval `Δt_exch` \[s\] for the active step.
    pub dt_exch: f64,
    /// Number of uniform solid sub-steps inside `Δt_exch`.
    pub solid_substeps: usize,
    /// Uniform solid sub-step size `Δt_solid = Δt_exch / solid_substeps` \[s\].
    pub dt_solid: f64,
    /// Mean inward solid boundary conductive heat rate \[W\] recorded over the
    /// `solid_substeps` of the most recent `TickPeri` (when `BackPlaneFlux` is
    /// registered on `PeriNs`; `0.0` otherwise).
    pub last_solid_bc_watts: f64,
}

impl Default for MultirateStepControl {
    fn default() -> Self {
        Self {
            dt_exch: 0.1,
            solid_substeps: 1,
            dt_solid: 0.1,
            last_solid_bc_watts: 0.0,
        }
    }
}

/// Parent `CouplePhase::TickCfd` system for multirate coupling: relax the
/// `"cfd"` sub-App over `ctrl.dt_exch` using [`advance_subapp_quasi_steady`]
/// and record the resulting [`QuasiSteadyReport`].
pub fn tick_cfd_multirate_system(
    mut subs: ResMut<SubApps>,
    cfg: Res<QuasiSteadyConfig>,
    ctrl: Res<MultirateStepControl>,
    mut state: ResMut<QuasiSteadyDriverState>,
) {
    state.dt_solid = ctrl.dt_exch;
    let report = advance_subapp_quasi_steady(&mut subs, "cfd", ctrl.dt_exch, &cfg);
    state.last_report = Some(report);
    state.total_macro_steps += 1;
    state.total_substeps += report.substeps;
}

/// Parent `CouplePhase::TickPeri` system for multirate coupling: set
/// `Atom.dt = ctrl.dt_solid` and `ThermalConfig.dt = Some(ctrl.dt_solid)` on
/// `"peri"`, advance `"peri"` by `ctrl.solid_substeps` uniform sub-steps, and
/// average any `BackPlaneFlux` recorded across those sub-steps.
#[allow(clippy::unnecessary_cast)]
pub fn tick_peri_multirate_system(
    mut subs: ResMut<SubApps>,
    mut ctrl: ResMut<MultirateStepControl>,
) {
    if ctrl.solid_substeps == 0 {
        ctrl.last_solid_bc_watts = 0.0;
        return;
    }

    subs.prepare("peri");
    let dt_solid = ctrl.dt_solid;
    let n_solid = ctrl.solid_substeps;

    if let Some(participant) = subs.find("peri") {
        if let Some(cell) = participant.resource_cell(TypeId::of::<Atom>()) {
            if let Ok(mut b) = cell.try_borrow_mut() {
                if let Some(atoms) = b.downcast_mut::<Atom>() {
                    atoms.dt = dt_solid as Real;
                }
            }
        }
        if let Some(cell) = participant.resource_cell(TypeId::of::<ThermalConfig>()) {
            if let Ok(mut b) = cell.try_borrow_mut() {
                if let Some(th_cfg) = b.downcast_mut::<ThermalConfig>() {
                    th_cfg.dt = Some(dt_solid);
                }
            }
        }
    }

    let mut bc_sum = 0.0_f64;
    let mut bc_comp = 0.0_f64;
    let mut has_bc = false;

    for _ in 0..n_solid {
        subs.tick("peri");
        if let Some(participant) = subs.find("peri") {
            if let Some(cell) = participant.resource_cell(TypeId::of::<BackPlaneFlux>()) {
                if let Ok(b) = cell.try_borrow() {
                    if let Some(bf) = b.downcast_ref::<BackPlaneFlux>() {
                        has_bc = true;
                        neumaier_add(&mut bc_sum, &mut bc_comp, bf.local_inward_watts);
                    }
                }
            }
        }
    }

    ctrl.last_solid_bc_watts = if has_bc {
        (bc_sum + bc_comp) / n_solid as f64
    } else {
        0.0
    };
}

/// Feature selection flags for [`couple_peri_cfd_multirate`].
#[derive(Clone, Debug)]
pub struct MultirateExchangeSpec {
    /// Porosity deposition configuration (always active).
    pub porosity: PorosityConfig,
    /// Optional Darcy–Forchheimer drag + pressure-gradient exchange.
    pub drag: Option<DragConfig>,
    /// Optional two-temperature (LTNE) interphase heat-transfer correlation.
    pub heat: Option<HeatTransferCorrelation>,
    /// When `true` and `heat.is_some()`, enable [`PointImplicitLtnePlugin`]
    /// and all-stage heat-exchange evaluation on `CfdNs` for L-stable
    /// convergence in stiff high-`h_v` porous solids.
    pub point_implicit_ltne: bool,
    /// When `true`, wire [`PeriPointMassSource`] → [`PointMassEnergySourcePlugin`]
    /// exchange across the seam.
    pub mass_source: bool,
}

fn prepare_coupled_subapps(parent: &App) {
    if let Some(cell) = parent.resource_cell(TypeId::of::<SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<SubApps>() {
            subs.prepare("peri");
            subs.prepare("cfd");
        }
    }
}

/// Assemble a `grass_multi` parent [`App`] for generic multirate coupling
/// between a peridynamic solid (`PeriNs`) and a compressible porous-flow CFD
/// solver (`CfdNs`).
///
/// Exchanges solid volume fraction `φ`, optional Darcy–Forchheimer drag +
/// pressure-gradient forces, optional two-temperature (LTNE) heat transfer,
/// and optional per-point gas mass & energy sources at the interval selected
/// by [`MultirateDriver`].
///
/// Both `peri` and `cfd` must be passed **unprepared**; this function calls
/// `parent.prepare()` and prepares both sub-Apps once through `SubApps`.
///
/// # Panics
///
/// Under `feature = "mpi-routing"`, with `spec.heat.is_some()` and
/// `spec.point_implicit_ltne`, panics with
/// `peri_cfd::seam::SurfaceOnlyGhostLayerError` if `cfd` carries an
/// `InterfaceSharpeningConfig` with surface-only heat exchange and its mesh
/// has no ghost layer (`UniformMeshConfig::ng == 0`); see
/// `peri_cfd::seam::check_surface_only_heat_ghost_layers`. Register the
/// sharpening resource on `cfd` before calling this function so the check
/// sees it.
pub fn couple_peri_cfd_multirate(
    mut peri: App,
    mut cfd: App,
    spec: MultirateExchangeSpec,
    permeability: Option<PointPermeability>,
    qs_cfg: QuasiSteadyConfig,
) -> App {
    // ── Build-time configuration checks ──────────────────────────────────────
    #[cfg(feature = "mpi-routing")]
    if spec.heat.is_some() && spec.point_implicit_ltne {
        if let Err(e) = crate::seam::check_surface_only_heat_ghost_layers(&cfd) {
            panic!("couple_peri_cfd_multirate: {e}");
        }
    }

    // ── PeriNs resources ─────────────────────────────────────────────────────
    if peri.get_resource_ref::<InterpolatedGasField>().is_none() {
        peri.add_resource(InterpolatedGasField::default());
    }
    if peri.get_resource_ref::<PeriSolidFraction>().is_none() {
        peri.add_resource(PeriSolidFraction::default());
    }
    if spec.drag.is_some() && peri.get_resource_ref::<InterphaseForceField>().is_none() {
        peri.add_resource(InterphaseForceField::default());
    }
    if spec.heat.is_some() && peri.get_resource_ref::<InterphaseHeatTransfer>().is_none() {
        peri.add_resource(InterphaseHeatTransfer::default());
    }
    if spec.mass_source && peri.get_resource_ref::<PeriPointMassSource>().is_none() {
        peri.add_resource(PeriPointMassSource::default());
    }

    // ── CfdNs resources & plugins ────────────────────────────────────────────
    cfd.add_resource(spec.porosity);
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(PeriPointThermal::default());
    cfd.add_resource(InterpolatedGasField::default());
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

    if let Some(drag_cfg) = spec.drag {
        cfd.add_resource(drag_cfg);
        cfd.add_resource(permeability.unwrap_or_default());
        cfd.add_resource(InterphaseForceField::default());
        #[cfg(feature = "mpi-routing")]
        {
            cfd.add_update_system(
                crate::seam::record_drag_sharpening_mpi_system,
                MeshScheduleSet::PreFlux,
            );
            cfd.add_update_system(
                darcy_forchheimer_source_mpi_system,
                MeshScheduleSet::PostFlux,
            );
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            cfd.add_update_system(
                crate::drag::record_drag_viscosity_system,
                MeshScheduleSet::PreFlux,
            );
            cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
        }
    }

    if let Some(correlation) = spec.heat.clone() {
        cfd.add_resource(HeatExchangeConfig { correlation });
        cfd.add_resource(InterphaseHeatTransfer::default());
        cfd.add_resource(CfdEnergySourceField::default());

        #[cfg(feature = "mpi-routing")]
        {
            cfd.add_update_system(
                sync_mpi_thermal_system
                    .label("peri_cfd_sync_thermal")
                    .before("peri_cfd_heat_exchange"),
                MeshScheduleSet::PreFlux,
            );
            if spec.point_implicit_ltne {
                cfd.add_update_system(
                    compute_heat_exchange_all_stages_mpi_system.label("peri_cfd_heat_exchange"),
                    MeshScheduleSet::PreFlux,
                );
            } else {
                cfd.add_update_system(
                    compute_heat_exchange_mpi_system.label("peri_cfd_heat_exchange"),
                    MeshScheduleSet::PreFlux,
                );
            }
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            if spec.point_implicit_ltne {
                cfd.add_update_system(
                    compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
                    MeshScheduleSet::PreFlux,
                );
            } else {
                cfd.add_update_system(
                    compute_heat_exchange_system.label("peri_cfd_heat_exchange"),
                    MeshScheduleSet::PreFlux,
                );
            }
        }
        cfd.add_update_system(
            cfd_energy_source_system::<UniformMesh>,
            MeshScheduleSet::PostFlux,
        );
        if spec.point_implicit_ltne {
            cfd.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
        }
    }

    if spec.mass_source {
        cfd.add_resource(PeriPointMassSource::default());
        cfd.add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());
        #[cfg(feature = "mpi-routing")]
        if spec.heat.is_some() {
            cfd.add_update_system(
                deposit_point_mass_sources_system.before("peri_cfd_sync_thermal"),
                MeshScheduleSet::PreFlux,
            );
        } else {
            cfd.add_update_system(deposit_point_mass_sources_system, MeshScheduleSet::PreFlux);
        }
        #[cfg(not(feature = "mpi-routing"))]
        cfd.add_update_system(deposit_point_mass_sources_system, MeshScheduleSet::PreFlux);
    }

    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    // ── Parent grass_multi App ───────────────────────────────────────────────
    let mut parent = App::new();
    parent.add_resource(qs_cfg);
    parent.add_resource(QuasiSteadyDriverState::new(0.1));
    parent.add_resource(MultirateStepControl::default());
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);

    if spec.heat.is_some() {
        parent.add_update_system(
            export_peri_points_thermal.label("multirate_export_pts"),
            CouplePhase::Export,
        );
    } else {
        parent.add_update_system(
            export_peri_points.label("multirate_export_pts"),
            CouplePhase::Export,
        );
    }
    if spec.mass_source {
        parent.add_update_system(
            export_peri_point_mass_sources.after("multirate_export_pts"),
            CouplePhase::Export,
        );
    }

    parent.add_update_system(tick_cfd_multirate_system, CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    if spec.drag.is_some() {
        parent.add_update_system(import_interphase_forces, CouplePhase::Import);
    }
    if spec.heat.is_some() {
        parent.add_update_system(import_heat_exchange, CouplePhase::Import);
    }
    parent.add_update_system(tick_peri_multirate_system, CouplePhase::TickPeri);

    parent.prepare();
    prepare_coupled_subapps(&parent);
    parent
}

/// Snapshot the conservative gas state vector `CfdState.u` from the `"cfd"`
/// sub-App of a `grass_multi` coupled parent [`App`].
///
/// Useful together with [`relax_initial_gas_equilibrium`] and
/// [`seed_cfd_state`] when running multiple coupled trajectories (for example
/// an explicit RK3 reference and a multirate sweep) from the identical
/// converged `t = 0` gas equilibrium state.
pub fn snapshot_cfd_state(parent: &App) -> Vec<ConsVar> {
    inspect_subapp_resource::<FieldRegistry, Vec<ConsVar>>(parent, "cfd", |reg| {
        reg.expect::<CfdState>("CfdState not registered on cfd sub-App")
            .u
            .clone()
    })
}

/// Seed the `"cfd"` sub-App of a `grass_multi` coupled parent [`App`] with a
/// previously computed conservative gas state `u_init` and reset
/// `SolverState.time` to `0.0`.
///
/// # Panics
/// Panics if `u_init.len()` does not match the `"cfd"` sub-App's `CfdState.u`
/// length, or if `"cfd"`, `FieldRegistry`, `CfdState`, or `SolverState` is
/// missing.
pub fn seed_cfd_state(parent: &App, u_init: &[ConsVar]) {
    with_subapp_resource::<FieldRegistry>(parent, "cfd", |reg| {
        let mut st = reg.expect_mut::<CfdState>("CfdState not registered on cfd sub-App");
        assert_eq!(
            st.u.len(),
            u_init.len(),
            "seed_cfd_state: length mismatch (cfd has {}, u_init has {})",
            st.u.len(),
            u_init.len()
        );
        st.u.copy_from_slice(u_init);
    });
    with_subapp_resource::<SolverState>(parent, "cfd", |s| {
        s.time = 0.0;
    });
}

/// Relax the `"cfd"` sub-App of a [`couple_peri_cfd_multirate`] parent [`App`]
/// to quasi-steady gas equilibrium at the frozen initial solid state (`t = 0`)
/// without advancing `"peri"`.
///
/// Executes one `Export → TickCfd → Import` pass in
/// [`PorousFlowAdvanceMode::QuasiSteady`] with `solid_substeps = 0` so solid
/// temperatures, positions, velocities, and thermal energy remain strictly
/// untouched. After convergence, `"cfd"`'s `SolverState.time` is restored to
/// its pre-relaxation value (`0.0` at `t = 0`), and the parent's
/// [`QuasiSteadyConfig`], [`MultirateStepControl`], and
/// [`QuasiSteadyDriverState`] are restored so [`MultirateDriver`] starts
/// cleanly at `t = 0`.
///
/// Callers can either continue directly with [`MultirateDriver`] on `parent`
/// or copy the converged equilibrium state to additional coupled Apps via
/// [`snapshot_cfd_state`] and [`seed_cfd_state`].
pub fn relax_initial_gas_equilibrium(
    parent: &mut App,
    qs_cfg: &QuasiSteadyConfig,
) -> QuasiSteadyReport {
    let saved_qs = parent.get_resource_ref::<QuasiSteadyConfig>().map(|r| *r);
    let saved_ctrl = parent
        .get_resource_ref::<MultirateStepControl>()
        .map(|r| *r);
    let saved_driver_state = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .map(|r| *r);
    let saved_cfd_time =
        try_inspect_subapp_resource::<SolverState, f64>(parent, "cfd", |s| s.time).unwrap_or(0.0);

    let mut init_qs = *qs_cfg;
    init_qs.mode = PorousFlowAdvanceMode::QuasiSteady;
    init_qs.sync_physical_clock = false;
    init_qs.zero_porosity_rate = true;

    if let Some(cell) = parent.resource_cell(TypeId::of::<QuasiSteadyConfig>()) {
        let mut b = cell.borrow_mut();
        if let Some(qs) = b.downcast_mut::<QuasiSteadyConfig>() {
            *qs = init_qs;
        }
    }
    if let Some(cell) = parent.resource_cell(TypeId::of::<MultirateStepControl>()) {
        let mut b = cell.borrow_mut();
        if let Some(ctrl) = b.downcast_mut::<MultirateStepControl>() {
            ctrl.dt_exch = 1.0e-9;
            ctrl.solid_substeps = 0;
            ctrl.dt_solid = 1.0e-9;
            ctrl.last_solid_bc_watts = 0.0;
        }
    }

    parent.run();

    let report = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .and_then(|s| s.last_report)
        .unwrap_or_default();

    with_subapp_resource::<SolverState>(parent, "cfd", |s| {
        s.time = saved_cfd_time;
    });
    if let (Some(prev), Some(cell)) = (
        saved_qs,
        parent.resource_cell(TypeId::of::<QuasiSteadyConfig>()),
    ) {
        let mut b = cell.borrow_mut();
        if let Some(qs) = b.downcast_mut::<QuasiSteadyConfig>() {
            *qs = prev;
        }
    }
    if let (Some(prev), Some(cell)) = (
        saved_ctrl,
        parent.resource_cell(TypeId::of::<MultirateStepControl>()),
    ) {
        let mut b = cell.borrow_mut();
        if let Some(ctrl) = b.downcast_mut::<MultirateStepControl>() {
            *ctrl = prev;
        }
    }
    if let (Some(prev), Some(cell)) = (
        saved_driver_state,
        parent.resource_cell(TypeId::of::<QuasiSteadyDriverState>()),
    ) {
        let mut b = cell.borrow_mut();
        if let Some(st) = b.downcast_mut::<QuasiSteadyDriverState>() {
            *st = prev;
        }
    }

    report
}

// ─── Multirate step report & outer driver ────────────────────────────────────

/// Per-exchange diagnostic summary returned by [`MultirateDriver::step`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MultirateStepReport {
    /// 1-based exchange step index.
    pub exchange_index: usize,
    /// Physical solid time at the start of the exchange interval \[s\].
    pub t_start: f64,
    /// Physical solid time at the end of the exchange interval \[s\].
    pub t_end: f64,
    /// Exchange interval duration `Δt_exch` \[s\].
    pub dt_exch: f64,
    /// Number of uniform solid sub-steps executed during `Δt_exch`.
    pub solid_substeps: usize,
    /// Uniform solid sub-step size `Δt_solid` \[s\].
    pub dt_solid: f64,
    /// CFD quasi-steady / dual-time convergence report for this exchange.
    pub cfd_report: QuasiSteadyReport,
    /// Measured solid-state change magnitudes and rates across `Δt_exch`.
    pub change_rates: SolidChangeRates,
    /// Exchange interval selected for the *next* step \[s\].
    pub next_dt_exch: f64,
    /// Interphase heat transfer rate `Q̇_{gs}` (gas → solid) \[W\].
    pub q_gs_watts: f64,
    /// Solid boundary conductive heat input `Q̇_{solid,bc}` \[W\].
    pub q_solid_bc_watts: f64,
    /// Point gas mass injection rate `ṁ_{src}` (solid → gas) [kg/s].
    pub mdot_src_kg_s: f64,
    /// Point gas energy injection rate `Ė_{src}` (solid → gas) \[W\].
    pub edot_src_watts: f64,
    /// Total fluid-to-solid axial force `F_drag + F_pgrad` along x \[N\].
    pub axial_force_x: f64,
    /// Total solid thermal energy at `t_end` \[J\].
    pub solid_energy_j: f64,
    /// Compaction work rate `-Σ_{c ∈ CV} V_c p_c (∂ε/∂t)_c` \[W\] done by the
    /// deforming solid on the gas phase (`0.0` when `zero_porosity_rate = true`).
    pub compaction_work_watts: f64,
    /// Global maximum `|∂ε/∂t|` [1/s] across owned CFD cells (`0.0` when
    /// `zero_porosity_rate = true`).
    pub max_abs_deps_dt: f64,
    /// Open-channel gas CV fluxes sampled at `t_end` (when configured).
    pub gas_cv: Option<OpenChannelCvFluxes>,
}

/// Generic multirate coupling driver orchestrating alternating CFD
/// quasi-steady/dual-time solves and long solid sub-step advances with
/// fixed or adaptive exchange intervals and global conservation tracking.
pub struct MultirateDriver {
    /// Multirate schedule configuration.
    pub config: MultirateConfig,
    /// Current physical time \[s\].
    pub t_current: f64,
    /// Active exchange interval for the next step \[s\].
    pub dt_exch_current: f64,
    /// Number of completed exchange intervals.
    pub exchange_count: usize,
    /// Cumulative CFD pseudo-time steps across all exchanges.
    pub total_cfd_substeps: usize,
    /// Cumulative solid sub-steps across all exchanges.
    pub total_solid_substeps: usize,
    comm: CommHandle,
    snapshot: MultirateSolidSnapshot,
    cv_spec: Option<(GlobalUniformGrid, OpenChannelCvSpec)>,
    /// Global mass & energy conservation tracker (populated when an open-channel
    /// CV is attached via [`Self::with_open_channel_cv`]).
    pub conservation: Option<MultirateConservationTracker>,
    // Reusable scratch vectors for snapshot extraction (zero hot-loop allocs).
    scratch_temps: Vec<f64>,
    scratch_phi: Vec<f64>,
    scratch_mdot: Vec<f64>,
}

impl MultirateDriver {
    /// Create a new multirate driver starting at `t = 0.0`.
    ///
    /// Attaches to `MPI_COMM_WORLD` when built with `--features mpi-routing`,
    /// or uses a single-rank serial handle otherwise.
    pub fn new(config: MultirateConfig) -> Self {
        Self::new_with_comm(config, CommHandle::new())
    }

    /// Create a new multirate driver with an explicit single-rank serial
    /// communicator (never touches MPI state even under `--features mpi-routing`).
    pub fn new_serial(config: MultirateConfig) -> Self {
        Self::new_with_comm(config, CommHandle::serial())
    }

    /// Create a new multirate driver using the provided [`CommHandle`].
    pub fn new_with_comm(config: MultirateConfig, comm: CommHandle) -> Self {
        let dt0 = config.policy.initial_dt_exch();
        assert!(
            dt0.is_finite() && dt0 > 0.0,
            "MultirateDriver requires finite positive initial dt_exch, got {dt0}"
        );
        assert!(
            config.dt_solid_max.is_finite() && config.dt_solid_max > 0.0,
            "MultirateDriver requires finite positive dt_solid_max, got {}",
            config.dt_solid_max
        );
        Self {
            config,
            t_current: 0.0,
            dt_exch_current: dt0,
            exchange_count: 0,
            total_cfd_substeps: 0,
            total_solid_substeps: 0,
            comm,
            snapshot: MultirateSolidSnapshot::default(),
            cv_spec: None,
            conservation: None,
            scratch_temps: Vec::new(),
            scratch_phi: Vec::new(),
            scratch_mdot: Vec::new(),
        }
    }

    /// Replace the communicator handle used for global reductions.
    pub fn with_comm(mut self, comm: CommHandle) -> Self {
        self.comm = comm;
        self
    }

    /// Borrow the driver's communicator handle.
    #[inline]
    pub fn comm(&self) -> &CommHandle {
        &self.comm
    }

    /// Attach an open-channel control volume for global mass & energy
    /// conservation tracking across the entire multirate trajectory.
    pub fn with_open_channel_cv(
        mut self,
        global_grid: GlobalUniformGrid,
        spec: OpenChannelCvSpec,
    ) -> Self {
        self.cv_spec = Some((global_grid, spec));
        self
    }

    /// Read solid temperatures, cell solid fractions, and mass-source rates
    /// into reusable scratch buffers (zero heap allocations after first call).
    fn extract_solid_state(&mut self, parent: &App) {
        self.scratch_temps.clear();
        self.scratch_phi.clear();
        self.scratch_mdot.clear();

        // Solid temperatures (non-fictitious points if ThermalConfig present).
        let _ = try_inspect_subapp_resource::<Atom, ()>(parent, "peri", |atoms| {
            let n = atoms.nlocal() as usize;
            let _ = try_inspect_subapp_resource::<AtomDataRegistry, ()>(parent, "peri", |reg| {
                if let Some(th) = reg.get::<PeriThermalAtom>() {
                    self.scratch_temps.extend_from_slice(&th.temperature[..n]);
                }
            });
        });

        // Cell solid fractions `phi = 1 - eps` from CfdNs.
        let _ = try_inspect_subapp_resource::<FieldRegistry, ()>(parent, "cfd", |reg| {
            if let Some(por) = reg.get::<PorosityField>() {
                self.scratch_phi.reserve(por.eps.len());
                for &e in &por.eps {
                    self.scratch_phi.push(1.0 - e);
                }
            }
        });

        // Point mass-source rates from PeriNs (if registered).
        let _ = try_inspect_subapp_resource::<PeriPointMassSource, ()>(parent, "peri", |src| {
            if !src.is_empty() {
                self.scratch_mdot.extend_from_slice(&src.mdot);
            }
        });
    }

    fn measure_solid_energy(&self, parent: &App) -> f64 {
        let local = try_inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
            let n = atoms.nlocal() as usize;
            try_inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
                let Some(pd) = reg.get::<PeriAtom>() else {
                    return 0.0;
                };
                let Some(th) = reg.get::<PeriThermalAtom>() else {
                    return 0.0;
                };
                if let Some(cfg) = try_inspect_subapp_resource::<ThermalConfig, ThermalConfig>(
                    parent,
                    "peri",
                    |c| c.clone(),
                ) {
                    let mut sum = 0.0;
                    let mut comp = 0.0;
                    for i in 0..n {
                        if cfg.fixed_layers.iter().any(|l| l.contains(pd.ref_pos[i])) {
                            continue;
                        }
                        neumaier_add(
                            &mut sum,
                            &mut comp,
                            th.heat_capacity[i] * pd.volume[i] * th.temperature[i],
                        );
                    }
                    sum + comp
                } else {
                    total_solid_energy(&pd, &th, n)
                }
            })
            .unwrap_or(0.0)
        })
        .unwrap_or(0.0);
        self.comm.all_reduce_sum(local)
    }

    fn measure_porosity_rate_diagnostics(&self, parent: &App) -> (f64, f64) {
        let (w_local, max_local) =
            try_inspect_subapp_resource::<UniformMesh, (f64, f64)>(parent, "cfd", |mesh| {
                try_inspect_subapp_resource::<FieldRegistry, (f64, f64)>(parent, "cfd", |reg| {
                    let Some(por) = reg.get::<PorosityField>() else {
                        return (0.0, 0.0);
                    };
                    if por.deps_dt.len() < mesh.n_cells_total() {
                        return (0.0, 0.0);
                    }
                    let state = reg.get::<CfdState>();
                    let ng = mesh.n_ghost();
                    let [lni, lnj, lnk] = mesh.dims();
                    let offset = self
                        .cv_spec
                        .as_ref()
                        .map(|(grid, _)| grid.local_offset(mesh))
                        .unwrap_or([0, 0, 0]);
                    let mut w_sum = 0.0_f64;
                    let mut w_comp = 0.0_f64;
                    let mut max_abs = 0.0_f64;

                    let compute_work = |eos: &dyn cfd_eos::Eos,
                                        st: &CfdState,
                                        w_sum: &mut f64,
                                        w_comp: &mut f64,
                                        max_abs: &mut f64| {
                        for k in 0..lnk {
                            for j in 0..lnj {
                                for i in 0..lni {
                                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                                    let rate = por.deps_dt[c];
                                    *max_abs = (*max_abs).max(rate.abs());
                                    if rate == 0.0 {
                                        continue;
                                    }
                                    let in_cv = match self.cv_spec {
                                        Some((_, ref spec)) => {
                                            let gidx = match spec.axis {
                                                0 => offset[0] + i,
                                                1 => offset[1] + j,
                                                _ => offset[2] + k,
                                            };
                                            gidx >= spec.i_up && gidx < spec.i_dn
                                        }
                                        None => true,
                                    };
                                    if in_cv {
                                        let p = cell_intrinsic_pressure(st, &por, eos, c);
                                        neumaier_add(
                                            w_sum,
                                            w_comp,
                                            -mesh.cell_volume(c) * p * rate,
                                        );
                                    }
                                }
                            }
                        }
                    };

                    if let Some(ref st) = state {
                        let used_eos = try_inspect_subapp_resource::<EosResource, bool>(
                            parent,
                            "cfd",
                            |eos| {
                                compute_work(&*eos.0, st, &mut w_sum, &mut w_comp, &mut max_abs);
                                true
                            },
                        )
                        .unwrap_or(false);
                        if !used_eos {
                            for k in 0..lnk {
                                for j in 0..lnj {
                                    for i in 0..lni {
                                        let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                                        max_abs = max_abs.max(por.deps_dt[c].abs());
                                    }
                                }
                            }
                        }
                    } else {
                        for k in 0..lnk {
                            for j in 0..lnj {
                                for i in 0..lni {
                                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                                    max_abs = max_abs.max(por.deps_dt[c].abs());
                                }
                            }
                        }
                    }

                    (w_sum + w_comp, max_abs)
                })
                .unwrap_or((0.0, 0.0))
            })
            .unwrap_or((0.0, 0.0));
        (
            self.comm.all_reduce_sum(w_local),
            self.comm.all_reduce_max(max_local),
        )
    }

    fn measure_cv(
        &self,
        parent: &App,
        global_grid: &GlobalUniformGrid,
        spec: &OpenChannelCvSpec,
    ) -> OpenChannelCvFluxes {
        let has_muscl =
            try_inspect_subapp_resource::<RiemannFluxResource, bool>(parent, "cfd", |_| true)
                .unwrap_or(false)
                && try_inspect_subapp_resource::<IntrinsicLimiter, bool>(parent, "cfd", |_| true)
                    .unwrap_or(false);
        if has_muscl {
            measure_subapp_open_channel_cv_fluxes_muscl(
                &self.comm,
                parent,
                "cfd",
                global_grid,
                spec,
            )
        } else {
            measure_subapp_open_channel_cv_fluxes(&self.comm, parent, "cfd", global_grid, spec)
        }
    }

    /// Effective maximum solid substep size, capping `self.config.dt_solid_max`
    /// by `PERI_THERMAL_SUBCYCLE_CFL * peri_thermal_stable_dt` (accounting for
    /// `surface_correction` scaling and globally reduced across MPI ranks) when
    /// the `"peri"` sub-App carries `peri_thermal` resources.
    fn effective_dt_solid_max(&self, parent: &App) -> f64 {
        let mut cap = self.config.dt_solid_max;
        if let Some(dt_pd) = try_subapp_peri_thermal_stable_dt(parent, "peri") {
            let dt_pd_global = self.comm.all_reduce_min(dt_pd);
            if dt_pd_global.is_finite() && dt_pd_global > 0.0 {
                cap = cap.min(PERI_THERMAL_SUBCYCLE_CFL * dt_pd_global);
            }
        }
        cap
    }

    /// Execute one multirate exchange interval up to `t_limit` (clamping
    /// `dt_exch` so `t_end <= t_limit`).
    pub fn step(&mut self, parent: &mut App, t_limit: f64) -> MultirateStepReport {
        // Initialize snapshot & conservation baseline before the first step.
        if !self.snapshot.initialized {
            self.extract_solid_state(parent);
            self.snapshot
                .capture(&self.scratch_temps, &self.scratch_phi, &self.scratch_mdot);
        }
        if self.conservation.is_none() {
            if let Some((grid, spec)) = self.cv_spec.as_ref() {
                let cv0 = self.measure_cv(parent, grid, spec);
                let es0 = self.measure_solid_energy(parent);
                self.conservation = Some(MultirateConservationTracker::new(cv0, es0));
            }
        }

        let remaining = (t_limit - self.t_current).max(0.0);
        let dt_exch = self.dt_exch_current.min(remaining).max(1.0e-15);
        let dt_solid_cap = self.effective_dt_solid_max(parent);
        let n_solid = (dt_exch / dt_solid_cap).ceil().max(1.0) as usize;
        let dt_solid = dt_exch / n_solid as f64;

        // Write step control & quasi-steady config into parent App.
        if let Some(cell) = parent.resource_cell(TypeId::of::<MultirateStepControl>()) {
            let mut b = cell.borrow_mut();
            if let Some(ctrl) = b.downcast_mut::<MultirateStepControl>() {
                ctrl.dt_exch = dt_exch;
                ctrl.solid_substeps = n_solid;
                ctrl.dt_solid = dt_solid;
            }
        }
        if let Some(cell) = parent.resource_cell(TypeId::of::<QuasiSteadyConfig>()) {
            let mut b = cell.borrow_mut();
            if let Some(qs) = b.downcast_mut::<QuasiSteadyConfig>() {
                *qs = self.config.quasi_steady;
            }
        }

        let t_start = self.t_current;
        parent.run();
        let t_end = t_start + dt_exch;

        // Read CFD convergence & interphase exchange diagnostics.
        let cfd_report = parent
            .get_resource_ref::<QuasiSteadyDriverState>()
            .and_then(|s| s.last_report)
            .unwrap_or_default();
        let q_solid_bc_watts_local = parent
            .get_resource_ref::<MultirateStepControl>()
            .map(|c| c.last_solid_bc_watts)
            .unwrap_or(0.0);
        let q_solid_bc_watts = self.comm.all_reduce_sum(q_solid_bc_watts_local);

        let q_gs_watts = try_inspect_subapp_resource::<InterphaseHeatTransfer, f64>(
            parent,
            "cfd",
            |h| h.total_q_watts,
        )
        .unwrap_or(0.0);
        let (mdot_local, edot_local) =
            try_inspect_subapp_resource::<PointMassEnergySourceField, (f64, f64)>(
                parent,
                "cfd",
                |s| (s.total_mdot_kg_s, s.total_e_watts),
            )
            .unwrap_or((0.0, 0.0));
        let mdot_src_kg_s = self.comm.all_reduce_sum(mdot_local);
        let edot_src_watts = self.comm.all_reduce_sum(edot_local);

        let axial_force_x =
            try_inspect_subapp_resource::<InterphaseForceField, f64>(parent, "cfd", |f| {
                f.total_pd_drag_force[0] + f.total_pd_pgrad_force[0]
            })
            .unwrap_or(0.0);
        let solid_energy_j = self.measure_solid_energy(parent);
        let (compaction_work_watts, max_abs_deps_dt) = self.measure_porosity_rate_diagnostics(parent);

        let gas_cv = self
            .cv_spec
            .as_ref()
            .map(|(grid, spec)| self.measure_cv(parent, grid, spec));

        if let (Some(tracker), Some(cv_snap)) = (self.conservation.as_mut(), gas_cv) {
            tracker.record_exchange_with_work(
                cv_snap,
                solid_energy_j,
                dt_exch,
                q_gs_watts,
                q_solid_bc_watts,
                mdot_src_kg_s,
                edot_src_watts,
                compaction_work_watts,
            );
        }

        // Measure solid-state change rates and select next exchange interval.
        self.extract_solid_state(parent);
        let floor = match self.config.policy {
            ExchangeIntervalPolicy::Adaptive(cfg) => cfg.mass_source_floor,
            ExchangeIntervalPolicy::Fixed { .. } => 1.0e-12,
        };
        let mut rates = self.snapshot.measure_and_update(
            dt_exch,
            &self.scratch_temps,
            &self.scratch_phi,
            &self.scratch_mdot,
            floor,
        );
        // Globally reduce solid-state change rates across MPI ranks so every
        // rank computes the exact same adaptive exchange interval.
        if self.comm.size() > 1 {
            let inv_dt = 1.0 / dt_exch.max(1.0e-30);
            rates.max_delta_temp_k = self.comm.all_reduce_max(rates.max_delta_temp_k);
            rates.max_rel_delta_temp = self.comm.all_reduce_max(rates.max_rel_delta_temp);
            rates.max_temp_rate_k_s = rates.max_delta_temp_k * inv_dt;
            rates.max_delta_phi = self.comm.all_reduce_max(rates.max_delta_phi);
            rates.max_phi_rate_s = rates.max_delta_phi * inv_dt;
            rates.max_rel_delta_mdot = self.comm.all_reduce_max(rates.max_rel_delta_mdot);
        }
        // Before exchange 1, `PorosityField` on `CfdNs` may still hold its
        // pre-deposition default (`PorosityPlugin::pure_gas()`), so ignore the
        // one-time initial deposition jump in `max_delta_phi`.
        if self.exchange_count == 0 {
            rates.max_delta_phi = 0.0;
            rates.max_phi_rate_s = 0.0;
        }

        let next_dt_exch = match self.config.policy {
            ExchangeIntervalPolicy::Fixed { dt_exch: fixed } => fixed,
            ExchangeIntervalPolicy::Adaptive(cfg) => {
                // Only adapt when the step was not truncated by `t_limit`.
                let base_dt = if dt_exch < self.dt_exch_current * 0.999 {
                    self.dt_exch_current
                } else {
                    dt_exch
                };
                compute_next_exchange_interval(base_dt, &mut rates, &cfg)
            }
        };

        self.t_current = t_end;
        self.dt_exch_current = next_dt_exch;
        self.exchange_count += 1;
        self.total_cfd_substeps += cfd_report.substeps;
        self.total_solid_substeps += n_solid;

        MultirateStepReport {
            exchange_index: self.exchange_count,
            t_start,
            t_end,
            dt_exch,
            solid_substeps: n_solid,
            dt_solid,
            cfd_report,
            change_rates: rates,
            next_dt_exch,
            q_gs_watts,
            q_solid_bc_watts,
            mdot_src_kg_s,
            edot_src_watts,
            axial_force_x,
            solid_energy_j,
            compaction_work_watts,
            max_abs_deps_dt,
            gas_cv,
        }
    }

    /// Advance the coupled simulation from `self.t_current` to `t_end`,
    /// invoking `on_step` after every completed exchange interval.
    pub fn advance_to(
        &mut self,
        parent: &mut App,
        t_end: f64,
        mut on_step: impl FnMut(&MultirateStepReport),
    ) {
        let tol = 1.0e-12 * t_end.abs().max(1.0);
        while self.t_current + tol < t_end {
            let rep = self.step(parent, t_end);
            on_step(&rep);
            if rep.cfd_report.diverged {
                break;
            }
        }
    }

    /// Inspect `CfdNs` cell temperatures or other resources cleanly via
    /// [`inspect_subapp_resource`] (re-exported convenience).
    #[inline]
    pub fn total_solid_time(&self) -> f64 {
        self.t_current
    }
}
