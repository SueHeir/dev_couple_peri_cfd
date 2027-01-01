//! Conservative point-to-cell volumetric mass and energy source injection onto
//! a finite-volume CFD mesh.
//!
//! ## Governing equations
//!
//! For a volume-averaged compressible gas phase occupying void fraction
//! `ε(x, t) = 1 - φ(x, t)`:
//!
//! ```text
//!   Mass:    ∂(ε ρ)/∂t   + ∇·(ε ρ u)         = S_ρ
//!   Energy:  ∂(ε ρ E)/∂t + ∇·(ε (ρ E + p) u) = S_E
//! ```
//!
//! Each Lagrangian material point `p` injects mass at rate `ṁ_p` [kg/s] and
//! total energy at rate `Ė_p` \[W\] (for example `Ė_p = ṁ_p · e_{inj,p}` with
//! specific injected total energy `e_{inj,p}` [J/kg]). Using the exact same
//! conservative stencil weights `w_{p,c} >= 0` (`Σ_c w_{p,c} = 1` identically,
//! including at periodic and non-periodic domain boundaries and across MPI
//! decompositions) from [`crate::deposit::axis_stencil`], the volumetric cell
//! sources are
//!
//! ```text
//!   S_{ρ,c} = (1 / V_c) Σ_p w_{p,c} ṁ_p      [kg/(m³·s)]
//!   S_{E,c} = (1 / V_c) Σ_p w_{p,c} Ė_p      [W/m³]
//! ```
//!
//! so that
//!
//! ```text
//!   Σ_c V_c S_{ρ,c} = Σ_p ṁ_p    and    Σ_c V_c S_{E,c} = Σ_p Ė_p
//! ```
//!
//! hold to floating-point round-off. When [`PointMassEnergySourceField`] is
//! held constant across the stages of an explicit Runge–Kutta step (Forward
//! Euler or Shu–Osher TVD-RK3), the discrete gas mass and energy added over
//! one time step `Δt` equal `Δt · Σ_p ṁ_p` and `Δt · Σ_p Ė_p` to machine
//! round-off.
//!
//! ## Layout and performance
//!
//! Cell source buffers are stored in Structure-of-Arrays (SoA) layout inside
//! [`PointMassEnergySourceField`]. Once sized to the mesh, repeated deposition
//! passes reuse existing capacity with zero heap allocations and no atomic
//! operations.

use std::marker::PhantomData;

use cfd_state::CfdState;
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_scheduler::Res;

use crate::deposit::{GlobalUniformGrid, PeriPoint, PorosityConfig};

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

// ─── SoA per-cell source resource ────────────────────────────────────────────

/// Per-cell volumetric gas mass and energy sources deposited from material
/// points onto a finite-volume CFD mesh using [`GlobalUniformGrid::axis_stencil`].
///
/// Stored in Structure-of-Arrays (SoA) layout with reusable buffers so
/// repeated deposition passes perform zero heap allocations once sized.
/// Held constant across the sub-stages of an explicit Runge–Kutta step so that
/// the discrete gas mass and energy added over one step equal `dt · Σ_p ṁ_p`
/// and `dt · Σ_p Ė_p` to floating-point round-off.
#[derive(Clone, Debug, Default)]
pub struct PointMassEnergySourceField {
    /// Volumetric gas mass source `S_{ρ,c}` [kg/(m³·s)].
    pub s_rho: Vec<f64>,
    /// Volumetric gas energy source `S_{E,c}` [W/m³].
    pub s_e: Vec<f64>,
    /// Compensated total local mass injection rate `Σ_{c local} V_c S_{ρ,c}` [kg/s].
    pub total_mdot_kg_s: f64,
    /// Compensated total local energy injection rate `Σ_{c local} V_c S_{E,c}` \[W\].
    pub total_e_watts: f64,
    /// Part of `s_rho` from [`Self::add_gas`] per species [kg/(m³·s)], at `s * n_cells + c`, or empty.
    s_species: Vec<f64>,
    /// Part of `s_rho` from [`Self::add_gas`] and [`Self::add_reaction_gas`] per cell [kg/(m³·s)], or
    /// empty. It sums up in the same order as `s_rho`, so both have the same round-off.
    s_named: Vec<f64>,
    /// Mass fractions of the rest of `s_rho`, or empty if nothing is known about them.
    composition: Vec<f64>,
}

/// Why a [`PointMassEnergySourceField`] does not say what its gas consists of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SourceFault {
    Halo,
    NotFinite,
    Mismatch,
    Size,
}

impl SourceFault {
    pub(crate) const MESSAGES: [&'static str; 4] = [
        "add_gas or add_reaction_gas was called for a halo cell, whose gas would be lost",
        "a source rate is not finite",
        "s_rho is not the sum of what add_gas and add_reaction_gas added. Use them for all gas, or \
         give the rest mass fractions with set_composition",
        "the field does not have one entry for each cell of the mesh, halo cells included. Call reset \
         with n_cells_total of the mesh",
    ];
}

impl PointMassEnergySourceField {
    /// Pre-allocate SoA source buffers for `n_cells` cells (initialized to zero).
    pub fn with_capacity(n_cells: usize) -> Self {
        Self {
            s_rho: vec![0.0; n_cells],
            s_e: vec![0.0; n_cells],
            total_mdot_kg_s: 0.0,
            total_e_watts: 0.0,
            s_species: Vec::new(),
            s_named: Vec::new(),
            composition: Vec::new(),
        }
    }

    /// Resize buffers to `n_cells` (without reallocating if capacity is already
    /// sufficient) and zero all entries and totals. The mass fractions of
    /// [`Self::set_composition`] stay.
    pub fn reset(&mut self, n_cells: usize) {
        self.s_rho.resize(n_cells, 0.0);
        self.s_rho.fill(0.0);
        self.s_e.resize(n_cells, 0.0);
        self.s_e.fill(0.0);
        self.total_mdot_kg_s = 0.0;
        self.total_e_watts = 0.0;
        self.s_species.clear();
        self.s_named.clear();
    }

    /// Add gas to the owned cell `c`: `rates` of each species [kg/(m³·s)] and `energy` [W/m³]. Negative
    /// rates take gas out. The gas source is the sum of `rates`. The totals of the field do not change.
    ///
    /// # Panics
    /// If a rate is not finite, or the number of species changes before [`Self::reset`].
    pub fn add_gas(&mut self, c: usize, rates: &[f64], energy: f64) {
        assert!(
            rates.iter().chain([&energy]).all(|rate| rate.is_finite()),
            "add_gas needs finite rates in cell {c}, not {rates:?} and {energy}"
        );
        let n = self.s_rho.len();
        if self.s_species.is_empty() {
            self.s_species.resize(rates.len() * n, 0.0);
        }
        assert_eq!(self.s_species.len(), rates.len() * n, "the number of species changed");
        self.s_named.resize(n, 0.0);
        for (s, rate) in rates.iter().enumerate() {
            self.s_species[s * n + c] += rate;
            self.s_named[c] += rate;
            self.s_rho[c] += rate;
        }
        self.s_e[c] += energy;
    }

    /// Add gas that the reaction law of the species takes from the solid to the owned cell `c`: `rate`
    /// [kg/(m³·s)] and `energy` [W/m³]. The species have this mass already, from the law.
    ///
    /// # Panics
    /// If a rate is not finite.
    pub fn add_reaction_gas(&mut self, c: usize, rate: f64, energy: f64) {
        assert!(
            rate.is_finite() && energy.is_finite(),
            "add_reaction_gas needs finite rates in cell {c}, not {rate} and {energy}"
        );
        self.s_named.resize(self.s_rho.len(), 0.0);
        self.s_named[c] += rate;
        self.s_rho[c] += rate;
        self.s_e[c] += energy;
    }

    /// Give the mass fractions `y` to all gas in `s_rho` that [`Self::add_gas`] and
    /// [`Self::add_reaction_gas`] did not add. They hold for every later deposition, until they are set
    /// again.
    ///
    /// With this, all gas has a composition, so the run cannot notice mistakes:
    /// - A wrong `s_rho` passes, and the difference gets these fractions.
    /// - Gas of the reaction law that is not added with [`Self::add_reaction_gas`] gets these fractions
    ///   too, although the species hold its mass already.
    /// - Gas that the coupled driver deposits from `PeriPointMassSource` cannot be marked. Send only
    ///   released gas that way, or only gas of the reaction law and then set no composition.
    ///
    /// # Panics
    /// If a fraction is outside 0 to 1 or they do not sum to 1.
    pub fn set_composition(&mut self, y: &[f64]) {
        let sum: f64 = y.iter().sum();
        assert!(
            y.iter().all(|y| (0.0..=1.0).contains(y)) && (sum - 1.0).abs() < 1e-12,
            "the mass fractions must lie between 0 and 1 and sum to 1, not {y:?} with the sum {sum}"
        );
        self.composition = y.to_vec();
    }

    /// Whether anything says what the gas of this rank consists of.
    pub(crate) fn has_species(&self) -> bool {
        !(self.s_named.is_empty() && self.composition.is_empty())
    }

    /// Rates of the `ns` species in the `n` cells of the mesh, at `s * n + c`, or the first faulty cell.
    /// Nothing at all if the field is still empty.
    ///
    /// # Panics
    /// If the rates or mass fractions are for another number of species.
    pub(crate) fn species_rates(
        &self,
        ns: usize,
        n: usize,
        owned: impl Fn(usize) -> bool,
    ) -> Result<Vec<f64>, (usize, SourceFault)> {
        if self.s_rho.is_empty() && self.s_named.is_empty() {
            return Ok(Vec::new());
        }
        let named = self.s_named.len();
        if self.s_rho.len() != n || ![0, n].contains(&named) {
            return Err((0, SourceFault::Size));
        }
        assert!(
            [0, ns * n].contains(&self.s_species.len()) && [0, ns].contains(&self.composition.len()),
            "PointMassEnergySourceField must name the {ns} species of PorousSpeciesPlugin"
        );
        let mut rates = self.s_species.clone();
        rates.resize(ns * n, 0.0);
        for c in 0..n {
            let named = self.s_named.get(c).copied().unwrap_or(0.0);
            if !owned(c) {
                if named != 0.0 || (0..ns).any(|s| rates[s * n + c] != 0.0) {
                    return Err((c, SourceFault::Halo));
                }
                continue;
            }
            let rest = self.s_rho[c] - named;
            if !rest.is_finite() {
                return Err((c, SourceFault::NotFinite));
            }
            if rest.abs() <= 1e-12 * (named.abs() + self.s_rho[c].abs()) {
                continue;
            }
            if self.composition.is_empty() {
                return Err((c, SourceFault::Mismatch));
            }
            for (s, y) in self.composition.iter().enumerate() {
                rates[s * n + c] += rest * y;
            }
        }
        Ok(rates)
    }

    /// Number of cell entries currently sized in the source buffers.
    #[inline]
    pub fn len(&self) -> usize {
        self.s_rho.len().min(self.s_e.len())
    }

    /// Whether the source buffers currently have zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ─── Conservative point-to-cell deposition kernels ───────────────────────────

/// Shared allocation-free deposition kernel parameterized by per-point
/// `(mdot, edot)` rate evaluation.
#[inline]
fn deposit_impl(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    points: &[PeriPoint],
    cfg: PorosityConfig,
    out: &mut PointMassEnergySourceField,
    rate_at: impl Fn(usize) -> (f64, f64),
) {
    let n_total = mesh.n_cells_total();
    out.reset(n_total);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    // Scatter raw point rates (kg/s and W) onto owned local cells using
    // conservative partition-of-unity stencil weights.
    for (k, p) in points.iter().enumerate() {
        let (mdot, edot) = rate_at(k);
        if mdot == 0.0 && edot == 0.0 {
            continue;
        }

        let sx = global.axis_stencil(0, p.pos[0], cfg.wrap.periodic[0], cfg.kernel);
        let sy = global.axis_stencil(1, p.pos[1], cfg.wrap.periodic[1], cfg.kernel);
        let sz = global.axis_stencil(2, p.pos[2], cfg.wrap.periodic[2], cfg.kernel);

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
                    out.s_rho[c] += mdot * w;
                    out.s_e[c] += edot * w;
                }
            }
        }
    }

    // Convert accumulated cell rates to volumetric densities (dividing once per
    // cell) and accumulate Neumaier-compensated discrete totals.
    let mut m_sum = 0.0f64;
    let mut m_comp = 0.0f64;
    let mut e_sum = 0.0f64;
    let mut e_comp = 0.0f64;

    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let vc = mesh.cell_volume(c);
                out.s_rho[c] /= vc;
                out.s_e[c] /= vc;
                neumaier_add(&mut m_sum, &mut m_comp, out.s_rho[c] * vc);
                neumaier_add(&mut e_sum, &mut e_comp, out.s_e[c] * vc);
            }
        }
    }

    out.total_mdot_kg_s = m_sum + m_comp;
    out.total_e_watts = e_sum + e_comp;
}

/// Deposit per-point mass injection rates `mdot_pts` [kg/s] and specific
/// injected total energies `e_inj_pts` [J/kg] (energy rate `mdot_p * e_inj_p`
/// \[W\]) conservatively onto a serial [`UniformMesh`].
///
/// Uses the exact same [`GlobalUniformGrid::axis_stencil`] weights `w_{p,c}` (`Σ_c w_{p,c} = 1`)
/// as [`crate::deposit::deposit_solid_fraction`]. Performs zero heap
/// allocations once `out` is sized for `mesh`.
///
/// # Panics
///
/// Panics if `points`, `mdot_pts`, and `e_inj_pts` do not all have the same
/// length.
pub fn deposit_point_mass_energy_sources(
    mesh: &UniformMesh,
    points: &[PeriPoint],
    mdot_pts: &[f64],
    e_inj_pts: &[f64],
    cfg: PorosityConfig,
    out: &mut PointMassEnergySourceField,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_point_mass_energy_sources_global(mesh, &global, points, mdot_pts, e_inj_pts, cfg, out);
}

/// Deposit per-point mass injection rates `mdot_pts` [kg/s] and specific
/// injected total energies `e_inj_pts` [J/kg] (energy rate `mdot_p * e_inj_p`
/// \[W\]) conservatively onto a (possibly MPI-decomposed) [`UniformMesh`] using
/// global grid coordinates.
///
/// Each rank accumulates only stencil entries falling inside its owned global
/// index box `[offset .. offset + local_dims)`, so summing
/// `out.total_mdot_kg_s` and `out.total_e_watts` across ranks recovers
/// `Σ_p ṁ_p` and `Σ_p ṁ_p e_{inj,p}` to machine round-off.
///
/// # Panics
///
/// Panics if `points`, `mdot_pts`, and `e_inj_pts` do not all have the same
/// length.
pub fn deposit_point_mass_energy_sources_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    points: &[PeriPoint],
    mdot_pts: &[f64],
    e_inj_pts: &[f64],
    cfg: PorosityConfig,
    out: &mut PointMassEnergySourceField,
) {
    assert_eq!(
        points.len(),
        mdot_pts.len(),
        "points and mdot_pts must have equal length"
    );
    assert_eq!(
        points.len(),
        e_inj_pts.len(),
        "points and e_inj_pts must have equal length"
    );
    deposit_impl(mesh, global, points, cfg, out, |k| {
        let mdot = mdot_pts[k];
        (mdot, mdot * e_inj_pts[k])
    });
}

/// Deposit independent per-point mass injection rates `mdot_pts` [kg/s] and
/// energy injection rates `edot_pts` \[W\] conservatively onto a serial
/// [`UniformMesh`].
///
/// Unlike [`deposit_point_mass_energy_sources`], `edot_pts[k]` is treated
/// directly as a power in Watts rather than multiplied by `mdot_pts[k]`,
/// allowing pure energy injection when `mdot_pts[k] == 0.0`.
///
/// # Panics
///
/// Panics if `points`, `mdot_pts`, and `edot_pts` do not all have the same
/// length.
pub fn deposit_point_mass_energy_rates(
    mesh: &UniformMesh,
    points: &[PeriPoint],
    mdot_pts: &[f64],
    edot_pts: &[f64],
    cfg: PorosityConfig,
    out: &mut PointMassEnergySourceField,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    deposit_point_mass_energy_rates_global(mesh, &global, points, mdot_pts, edot_pts, cfg, out);
}

/// Deposit independent per-point mass injection rates `mdot_pts` [kg/s] and
/// energy injection rates `edot_pts` \[W\] conservatively onto a (possibly
/// MPI-decomposed) [`UniformMesh`] using global grid coordinates.
///
/// # Panics
///
/// Panics if `points`, `mdot_pts`, and `edot_pts` do not all have the same
/// length.
pub fn deposit_point_mass_energy_rates_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    points: &[PeriPoint],
    mdot_pts: &[f64],
    edot_pts: &[f64],
    cfg: PorosityConfig,
    out: &mut PointMassEnergySourceField,
) {
    assert_eq!(
        points.len(),
        mdot_pts.len(),
        "points and mdot_pts must have equal length"
    );
    assert_eq!(
        points.len(),
        edot_pts.len(),
        "points and edot_pts must have equal length"
    );
    deposit_impl(mesh, global, points, cfg, out, |k| {
        (mdot_pts[k], edot_pts[k])
    });
}

// ─── Conservation diagnostic ─────────────────────────────────────────────────

/// Total gas mass `Σ_{c local} V_c (ε ρ)_c` \[kg\] using Neumaier compensated
/// summation.
pub fn total_gas_mass<M: FvMesh>(mesh: &M, state: &CfdState) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for (c, u) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            neumaier_add(&mut sum, &mut comp, u.rho * mesh.cell_volume(c));
        }
    }
    sum + comp
}

// ─── GRASS system & plugin ───────────────────────────────────────────────────

/// CFD sub-App `PostFlux` system: add deposited volumetric gas mass and energy
/// sources (`S_{ρ,c}`, `S_{E,c}`) into `CfdState.rhs` for every local cell.
pub fn point_mass_energy_source_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    src: Res<PointMassEnergySourceField>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let n = mesh.n_cells_total().min(src.s_rho.len()).min(src.s_e.len());
    for c in 0..n {
        if mesh.is_local_cell(c) {
            state.rhs[c].rho += src.s_rho[c];
            state.rhs[c].rho_e += src.s_e[c];
        }
    }
}

/// Plugin registering [`PointMassEnergySourceField`] and the `PostFlux`
/// source-injection system [`point_mass_energy_source_system`] on a CFD
/// sub-App.
///
/// Populate [`PointMassEnergySourceField`] once per coupling step via
/// [`deposit_point_mass_energy_sources`] (or
/// [`deposit_point_mass_energy_rates`]); the registered `PostFlux` system then
/// applies the deposited volumetric mass and energy sources across every
/// Runge–Kutta stage.
pub struct PointMassEnergySourcePlugin<M: FvMesh = UniformMesh> {
    _marker: PhantomData<fn() -> M>,
}

impl<M: FvMesh> Default for PointMassEnergySourcePlugin<M> {
    fn default() -> Self {
        Self {
            _marker: PhantomData,
        }
    }
}

impl<M: FvMesh> PointMassEnergySourcePlugin<M> {
    /// Construct a new point mass/energy source plugin for mesh type `M`.
    pub fn new() -> Self {
        Self::default()
    }
}

impl<M: FvMesh> Plugin for PointMassEnergySourcePlugin<M> {
    fn build(&self, app: &mut App) {
        // A field that is there already can hold the mass fractions of the gas.
        if app.get_resource_ref::<PointMassEnergySourceField>().is_none() {
            app.add_resource(PointMassEnergySourceField::default());
        }
        app.add_update_system(
            point_mass_energy_source_system::<M>,
            MeshScheduleSet::PostFlux,
        );
    }
}
