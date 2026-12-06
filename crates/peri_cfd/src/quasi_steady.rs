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
//! ## GPU-aware memory layout
//!
//! All scratch and physical-time history buffers live in
//! [`QuasiSteadySoaBuffers`] as flat Structure-of-Arrays (SoA) `Vec<f64>`
//! columns (`prev_*`, `u_n_*`, `u_nm1_*`). Once sized to the mesh on the first
//! advance, subsequent pseudo-time iterations and macroscopic solid steps
//! perform **zero heap allocations** and use **no `f64` atomics**.

use std::any::TypeId;
use std::marker::PhantomData;

use cfd_eos::{Eos, EosResource};
use cfd_solver::{RkStage, SolverState, TimeIntegratorResource};
use cfd_state::{CfdState, ConsVar};
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, UniformMesh};
use grass_app::prelude::*;
use grass_multi::{tick_n_times, MultiAppExt, SubApps};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommResource;

use crate::deposit::{DepositionStats, PeriPointSet, PorosityConfig, PorosityField};
#[cfg(not(feature = "mpi-routing"))]
use crate::drag::darcy_forchheimer_source_system;
use crate::drag::{DragConfig, InterphaseForceField, PointPermeability};
#[cfg(not(feature = "mpi-routing"))]
use crate::heat::compute_heat_exchange_system;
use crate::heat::{
    cfd_energy_source_system, export_peri_points_thermal, import_heat_exchange,
    CfdEnergySourceField, HeatExchangeConfig, HeatTransferCorrelation, InterphaseHeatTransfer,
    PeriPointThermal,
};
use crate::interp::InterpolatedGasField;
#[cfg(feature = "mpi-routing")]
use crate::seam::{
    compute_heat_exchange_mpi_system, darcy_forchheimer_source_mpi_system, sync_mpi_thermal_system,
    MpiCouplingBuffers,
};
use crate::seam::{
    deposit_points_system, export_peri_points, import_gas_state, import_interphase_forces,
    interpolate_gas_system, CfdNs, CouplePhase, PeriNs, PeriSolidFraction, PorosityRateTracker,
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

/// Configuration for the quasi-steady / dual-time porous-flow advance driver.
#[derive(Clone, Copy, Debug)]
pub struct QuasiSteadyConfig {
    /// Advance mode (`QuasiSteady` or `DualTime`).
    pub mode: PorousFlowAdvanceMode,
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
        }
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

    /// Compute reference scales `[rho_ref, mom_ref, e_ref]` and characteristic
    /// acoustic timescale `ref_timescale = Δx_min / c_ref` from the current
    /// local CFD state.
    pub fn update_ref_scales<M: FvMesh>(
        &mut self,
        mesh: &M,
        state: &CfdState,
        por: &PorosityField,
        eos: &dyn Eos,
    ) {
        let n_total = mesh.n_cells_total();
        let mut rho_sum = 0.0;
        let mut c_sum = 0.0;
        let mut e_sum = 0.0;
        let mut v_min = f64::INFINITY;
        let mut n_local = 0usize;

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let eps = por.eps.get(c).copied().unwrap_or(1.0).max(1e-12);
            let u_intr = state.u[c] * (1.0 / eps);
            let rho = u_intr.rho.abs().max(1e-12);
            let c_snd = eos.sound_speed(&u_intr).abs().max(1.0);
            let e = u_intr.rho_e.abs().max(1.0);
            rho_sum += rho;
            c_sum += c_snd;
            e_sum += e;
            v_min = v_min.min(mesh.cell_volume(c));
            n_local += 1;
        }

        let denom = n_local.max(1) as f64;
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

        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let r = state.rhs[c];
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

// ─── PreUpdate dual-time source & residual-monitoring system ─────────────────

/// `MeshScheduleSet::PreUpdate` system for dual-time stepping and exact
/// unscaled PDE residual monitoring.
///
/// Runs after all flux (`Flux`) and interphase source (`PostFlux`) systems and
/// immediately before `Update`:
/// 1. When `bufs.active_dt_solid > 0.0`, subtracts the BDF1/BDF2 physical-time
///    derivative `(α_0 U_ε + α_1 U_ε^n + α_2 U_ε^{n-1}) / Δt_solid` from
///    `CfdState.rhs`.
/// 2. On `RkStage::First`, records the exact unscaled dimensionless L2 and L∞
///    norms of `CfdState.rhs` into `bufs.last_residual_l2` /
///    `bufs.last_residual_linf`.
/// 3. When `bufs.active_dt_solid > 0.0 && bufs.active_point_implicit_scale`,
///    applies Melson–Sanetrik–Atkins (1993) diagonal scaling
///    `1 / (1 + α_0 Δτ / Δt_solid)` to `CfdState.rhs` for unconditional
///    pseudo-time stability.
pub fn dual_time_pre_update_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    solver: Res<SolverState>,
    mut bufs: ResMut<QuasiSteadySoaBuffers>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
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
        #[allow(unused_mut)]
        let (mut sum_sq, max_abs, mut n_local) = bufs.compute_rhs_norms(&*mesh, &state, solver.dt);
        #[cfg(feature = "mpi-routing")]
        if let Some(comm_res) = comm.as_deref() {
            if comm_res.size() > 1 {
                sum_sq = comm_res.0.all_reduce_sum_f64(sum_sq);
                n_local = comm_res.0.all_reduce_sum_f64(n_local as f64).round() as usize;
            }
        }
        let denom = (5 * n_local.max(1)) as f64;
        bufs.last_residual_l2 = (sum_sq / denom).sqrt();
        bufs.last_residual_linf = max_abs;
    }

    if use_dual && bufs.active_point_implicit_scale {
        let a0 = bufs.active_alpha[0];
        let factor = 1.0 / (1.0 + a0 * solver.dt / dt_solid);
        for c in 0..n_total {
            if !mesh.is_local_cell(c) {
                continue;
            }
            state.rhs[c] = state.rhs[c] * factor;
        }
    }
}

/// Plugin registering [`QuasiSteadySoaBuffers`] and
/// [`dual_time_pre_update_system`] in `MeshScheduleSet::PreUpdate` on a CFD
/// sub-App.
///
/// Required for [`PorousFlowAdvanceMode::DualTime`] and recommended for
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
        app.add_update_system(dual_time_pre_update_system::<M>, MeshScheduleSet::PreUpdate);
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

fn check_positivity<M: FvMesh>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &dyn Eos,
) -> (bool, f64, f64) {
    let mut ok = true;
    let mut min_p = f64::INFINITY;
    let mut min_rho = f64::INFINITY;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps.get(c).copied().unwrap_or(1.0);
        if !eps.is_finite() || eps <= 0.0 {
            ok = false;
            continue;
        }
        let u_intr = state.u[c] * (1.0 / eps);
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

    let has_bufs = host.with_res::<QuasiSteadySoaBuffers, bool>(|_| true).unwrap_or(false);
    if matches!(cfg.mode, PorousFlowAdvanceMode::DualTime { .. }) {
        assert!(
            has_bufs,
            "PorousFlowAdvanceMode::DualTime requires QuasiSteadyAdvancePlugin::<UniformMesh> on the CFD App"
        );
    }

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

    // Optionally hold `deps_dt = 0.0` during fixed-solid pseudo-time relaxation.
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
    }

    // Prepare SoA buffers (allocation-free after first advance) and optional
    // fallback scratch if the caller did not register QuasiSteadyAdvancePlugin.
    let mut fallback_bufs = if has_bufs {
        None
    } else {
        Some(QuasiSteadySoaBuffers::with_capacity(n_total))
    };

    // Compute reference scales and set up dual-time history if active.
    host.with_res::<UniformMesh, ()>(|mesh| {
        host.with_res::<FieldRegistry, ()>(|reg| {
            host.with_res::<EosResource, ()>(|eos| {
                let state = reg.expect::<CfdState>("CfdState not registered");
                let por = reg.expect::<PorosityField>("PorosityField not registered");
                if let Some(ref mut fb) = fallback_bufs {
                    fb.update_ref_scales(mesh, &state, &por, &*eos.0);
                    fb.snapshot_prev(&state, n_total);
                } else {
                    host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
                        bufs.ensure_size(n_total);
                        bufs.update_ref_scales(mesh, &state, &por, &*eos.0);
                        bufs.snapshot_prev(&state, n_total);
                        match cfg.mode {
                            PorousFlowAdvanceMode::QuasiSteady => {
                                bufs.active_dt_solid = 0.0;
                                bufs.active_alpha = [0.0; 3];
                                bufs.active_point_implicit_scale = false;
                            }
                            PorousFlowAdvanceMode::DualTime {
                                order,
                                point_implicit_scale,
                            } => {
                                let alpha =
                                    bufs.begin_dual_time_step(&state, n_total, dt_solid, order);
                                bufs.active_dt_solid = dt_solid;
                                bufs.active_alpha = alpha;
                                bufs.active_point_implicit_scale = point_implicit_scale;
                            }
                        }
                    });
                }
            });
        });
    });

    let check_interval = cfg.check_interval.max(1);
    let consecutive_needed = cfg.consecutive_checks.max(1);

    let mut substeps = 0usize;
    let mut pseudo_time_elapsed = 0.0f64;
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
        pseudo_time_elapsed += dt_pseudo;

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

            if step >= cfg.min_substeps && res_ok && du_ok {
                pass_streak += 1;
                if pass_streak >= consecutive_needed {
                    converged = true;
                    break;
                }
            } else {
                pass_streak = 0;
            }
        }
    }

    // Disarm dual-time source outside the driver so any subsequent manual ticks
    // behave normally.
    if fallback_bufs.is_none() {
        let _ = host.with_res_mut::<QuasiSteadySoaBuffers, ()>(|bufs| {
            bufs.active_dt_solid = 0.0;
        });
    }

    // Synchronize physical CFD clock to `t_start + dt_solid`.
    if cfg.sync_physical_clock {
        let _ = host.with_res_mut::<SolverState, ()>(|s| {
            s.time = t_start + dt_solid;
        });
    }

    // Final positivity diagnostics.
    let (ok_end, min_pressure, min_density) = host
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
    if !ok_end {
        diverged = true;
        converged = false;
    }

    let dt_acoustic_mean = if substeps > 0 {
        pseudo_time_elapsed / substeps as f64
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
    }
}

fn read_current_residual<H: CfdAdvanceHost>(
    host: &H,
    fallback_bufs: Option<&QuasiSteadySoaBuffers>,
) -> f64 {
    let dt_scale = host.with_res::<SolverState, f64>(|s| s.dt).unwrap_or(0.0);
    if let Some(fb) = fallback_bufs {
        let (sum_sq, _max_abs, n_local) = host
            .with_res::<UniformMesh, (f64, f64, usize)>(|mesh| {
                host.with_res::<FieldRegistry, (f64, f64, usize)>(|reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    fb.compute_rhs_norms(mesh, &state, dt_scale)
                })
                .unwrap()
            })
            .unwrap();
        (sum_sq / (5 * n_local.max(1)) as f64).sqrt()
    } else {
        host.with_res::<QuasiSteadySoaBuffers, f64>(|bufs| {
            if bufs.pre_update_active {
                bufs.last_residual_l2
            } else {
                let (sum_sq, _max_abs, n_local) = host
                    .with_res::<UniformMesh, (f64, f64, usize)>(|mesh| {
                        host.with_res::<FieldRegistry, (f64, f64, usize)>(|reg| {
                            let state = reg.expect::<CfdState>("CfdState");
                            bufs.compute_rhs_norms(mesh, &state, dt_scale)
                        })
                        .unwrap()
                    })
                    .unwrap();
                (sum_sq / (5 * n_local.max(1)) as f64).sqrt()
            }
        })
        .unwrap_or(f64::NAN)
    }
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
    cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    #[cfg(not(feature = "mpi-routing"))]
    cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    peri.prepare();
    cfd.prepare();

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

    peri.prepare();
    cfd.prepare();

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
    parent
}
