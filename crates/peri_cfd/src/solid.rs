//! Compressible state-based linear peridynamic solid (LPS) coupling helpers
//! bridging `dev_soil_peri::peri_state` with `peri_cfd` inside a `grass_multi`
//! `PeriNs` sub-App.
//!
//! All constitutive physics (weighted volume, dilatation `θ`, deviatoric/bulk
//! force states, energy and directional surface corrections) come directly from
//! `peri_state` — nothing is duplicated here. This module only provides:
//! - Programmatic initialization of `BondStore` and `PeriStateAtom` on a serial
//!   in-process `PeriNs` sub-App (using `peri_state`'s public probe and surface
//!   correction functions) so coupled drivers need no external TOML files.
//! - [`ClampCollar`] boundary-condition and relaxation systems (clamped collar
//!   with exact reaction-force recording, optional prescribed body force for
//!   one-way verification, viscous damping, and quickmin velocity quenching).

use std::any::TypeId;

use field_core::Vec3;
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::{
    FamilyQuadrature, PeriAtom, PeriMaterial, PeriMaterialTable, PlaneCondition,
};
use peri_state::{
    directional_moment_matrix, probe_reference_family, solve_directional_weights,
    state_based_force, state_dilatation, PeriStateAtom, RefBond, StateConfig, StateWorkspace,
    SurfaceCorrection, WeightedVolumeMode, BOND_INTACT,
};
use peri_thermal::boundary::correction_factors as thermal_correction_factors;
use peri_thermal::kernel::micro_conductivity;
use peri_thermal::{
    thermal_heat_rate, thermal_integrate, PeriThermalAtom, PeriThermalState, ThermalConfig,
};
use soil_core::{
    Atom, AtomDataRegistry, BondEntry, BondStore, BoundaryType, CommBuffers, CommConfig,
    CommResource, CommTopology, Domain, ParticleSimScheduleSet, Real, RunConfig, SingleProcessComm,
};
use soil_verlet::VelocityVerletPlugin;

use crate::deposit::PeriPoint;
use crate::heat::{
    apply_interphase_heat_source_system, InterphaseHeatTransfer, APPLY_INTERPHASE_HEAT_SOURCE_LABEL,
};
use crate::seam::{add_interphase_forces_system, push_peri_points, PeriSolidFraction};

/// Material, discretization, and domain specification for a compressible
/// state-based LPS porous solid on `PeriNs`.
#[derive(Clone, Debug)]
pub struct StateSolidSpec {
    /// Effective bulk Young's modulus `E` of the porous skeleton \[Pa\].
    pub youngs_mod: f64,
    /// Effective Poisson's ratio `ν ∈ (-1, 0.5)` of the porous skeleton
    /// (well below 0.5 so the skeleton compacts under flow).
    pub poisson_ratio: f64,
    /// Bulk mass density `ρ_bulk = φ_0 ρ_solid` [kg/m³].
    pub bulk_density: f64,
    /// Reference solid volume fraction `φ_0 ∈ (0, 1]` of the undeformed solid.
    pub phi0: f64,
    /// Peridynamic horizon `δ` \[m\].
    pub horizon: f64,
    /// State-based LPS quadrature and surface-correction options.
    pub state_cfg: StateConfig,
    /// Simulation box lower corner `[x_lo, y_lo, z_lo]` \[m\].
    pub box_lo: Vec3,
    /// Simulation box upper corner `[x_hi, y_hi, z_hi]` \[m\].
    pub box_hi: Vec3,
    /// Per-axis periodicity flags `[px, py, pz]` for bond family and minimum-image.
    pub periodic: [bool; 3],
    /// PD integration timestep `dt` \[s\].
    pub dt: f64,
}

impl StateSolidSpec {
    /// Bulk modulus `K = E / (3 (1 - 2 ν))` \[Pa\].
    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.youngs_mod / (3.0 * (1.0 - 2.0 * self.poisson_ratio))
    }

    /// Shear modulus `μ = E / (2 (1 + ν))` \[Pa\].
    #[inline]
    pub fn shear_modulus(&self) -> f64 {
        self.youngs_mod / (2.0 * (1.0 + self.poisson_ratio))
    }

    /// Oedometric (uniaxial-strain) modulus `M = K + 4μ/3 = E(1-ν)/((1+ν)(1-2ν))` \[Pa\].
    #[inline]
    pub fn oedometric_modulus(&self) -> f64 {
        self.bulk_modulus() + (4.0 / 3.0) * self.shear_modulus()
    }

    /// Longitudinal (P-wave) speed `c_p = sqrt(M / ρ_bulk)` [m/s].
    #[inline]
    pub fn p_wave_speed(&self) -> f64 {
        (self.oedometric_modulus() / self.bulk_density).sqrt()
    }
}

/// Clamped collar, external body force, damping, and reaction-force resource on
/// `PeriNs`.
#[derive(Clone, Debug, Default)]
pub struct ClampCollar {
    /// Per-point clamp mask (`true` = pinned to reference position `ref_pos`).
    pub clamped: Vec<bool>,
    /// Optional uniform external body force density `[b_x, b_y, b_z]` [N/m³]
    /// applied to **free** points only (scaled by bulk cell volume `PeriAtom.volume[i]`).
    /// Used for Gate 2 one-way analytic verification; `[0, 0, 0]` in coupled runs.
    pub body_force_density: Vec3,
    /// Optional per-point fluid force multiplier (default `1.0`; set `0.0` to
    /// disable CFD interphase forces during pure-solid one-way tests).
    pub fluid_force_scale: f64,
    /// Linear viscous damping rate `γ` [1/s] applied to free points
    /// (`F_damp = -γ m v`), which vanishes identically at steady state (`v = 0`).
    pub damping: f64,
    /// When `true`, apply quickmin velocity quenching (`v = 0` when `v · F < 0`,
    /// else project `v` onto `F`) after final integration for rapid static
    /// equilibrium convergence.
    pub quickmin: bool,
    /// When `true`, constrain `u_y = u_z = 0` on all points (pure 1-D uniaxial
    /// strain when lateral faces are periodic).
    pub uniaxial_x_only: bool,
    /// Diagnostic: exact clamp reaction force `R_clamp = -Σ_{i ∈ C} (F_int + F_ext)` \[N\]
    /// exerted by the clamp on the solid.
    pub clamp_reaction: Vec3,
    /// Diagnostic: total external fluid + body force summed over all points \[N\].
    pub total_external_force: Vec3,
    /// Diagnostic: maximum residual force magnitude on free points \[N\].
    pub max_free_force: f64,
    /// Diagnostic: total kinetic energy of free points \[J\].
    pub kinetic_energy: f64,
}

impl ClampCollar {
    /// Construct a clamp configuration with default `fluid_force_scale = 1.0`.
    pub fn new(clamped: Vec<bool>) -> Self {
        Self {
            clamped,
            body_force_density: [0.0; 3],
            fluid_force_scale: 1.0,
            damping: 0.0,
            quickmin: false,
            uniaxial_x_only: false,
            clamp_reaction: [0.0; 3],
            total_external_force: [0.0; 3],
            max_free_force: 0.0,
            kinetic_energy: 0.0,
        }
    }
}

/// `PostInitialIntegration` system: zero `atoms.force` between Velocity-Verlet
/// initial drift and the force evaluation phase (matching `soil_core`).
#[allow(clippy::unnecessary_cast)]
pub fn zero_forces_system(mut atoms: ResMut<Atom>) {
    for f in atoms.force.iter_mut() {
        *f = [0.0 as Real; 3];
    }
}

/// System key label for [`apply_body_and_fluid_forces_system`].
pub const SOLID_EXT_FORCE_LABEL: &str = "peri_cfd_solid_ext_force";
/// System key label for [`clamp_and_damp_post_force_system`].
pub const SOLID_CLAMP_FORCE_LABEL: &str = "peri_cfd_solid_clamp_force";

/// `PostForce` system: add optional uniform body force on free points and
/// (when `fluid_force_scale != 0`) stage-averaged interphase fluid forces.
#[allow(clippy::unnecessary_cast)]
pub fn apply_body_and_fluid_forces_system(
    mut atoms: ResMut<Atom>,
    reg: Res<AtomDataRegistry>,
    forces: Option<Res<crate::drag::InterphaseForceField>>,
    mut clamp: ResMut<ClampCollar>,
) {
    let n = atoms.nlocal() as usize;
    let pd = reg.expect::<PeriAtom>("apply_body_and_fluid_forces_system");
    let bx = clamp.body_force_density;
    let has_body = bx[0] != 0.0 || bx[1] != 0.0 || bx[2] != 0.0;
    let scale = clamp.fluid_force_scale;

    let mut ext_sum = [0.0; 3];
    for i in 0..n {
        let is_clamped = clamp.clamped.get(i).copied().unwrap_or(false);
        if has_body && !is_clamped {
            let vb = pd.volume[i];
            let fb = [bx[0] * vb, bx[1] * vb, bx[2] * vb];
            atoms.force[i][0] += fb[0] as Real;
            atoms.force[i][1] += fb[1] as Real;
            atoms.force[i][2] += fb[2] as Real;
            ext_sum[0] += fb[0];
            ext_sum[1] += fb[1];
            ext_sum[2] += fb[2];
        }
        if scale != 0.0 {
            if let Some(ref fl) = forces {
                if i < fl.step_forces.len() {
                    let f = fl.step_forces[i].total();
                    let fs = [scale * f[0], scale * f[1], scale * f[2]];
                    atoms.force[i][0] += fs[0] as Real;
                    atoms.force[i][1] += fs[1] as Real;
                    atoms.force[i][2] += fs[2] as Real;
                    ext_sum[0] += fs[0];
                    ext_sum[1] += fs[1];
                    ext_sum[2] += fs[2];
                }
            }
        }
    }
    clamp.total_external_force = ext_sum;
}

/// `PostForce` system (runs after `apply_body_and_fluid_forces_system`):
/// records the exact clamp reaction force `R_clamp = -Σ_{i ∈ C} F_i`, zeroes
/// forces on clamped points, applies linear viscous damping to free points, and
/// tracks `max_free_force`.
#[allow(clippy::unnecessary_cast)]
pub fn clamp_and_damp_post_force_system(
    mut atoms: ResMut<Atom>,
    mut clamp: ResMut<ClampCollar>,
) {
    let n = atoms.nlocal() as usize;
    let damp = clamp.damping;
    let uniaxial = clamp.uniaxial_x_only;

    let mut reaction = [0.0; 3];
    let mut max_free = 0.0f64;

    for i in 0..n {
        let is_clamped = clamp.clamped.get(i).copied().unwrap_or(false);
        if is_clamped {
            reaction[0] -= atoms.force[i][0] as f64;
            reaction[1] -= atoms.force[i][1] as f64;
            reaction[2] -= atoms.force[i][2] as f64;
            atoms.force[i] = [0.0 as Real; 3];
        } else {
            if uniaxial {
                atoms.force[i][1] = 0.0 as Real;
                atoms.force[i][2] = 0.0 as Real;
            }
            let fx = atoms.force[i][0] as f64;
            let fy = atoms.force[i][1] as f64;
            let fz = atoms.force[i][2] as f64;
            let fmag = (fx * fx + fy * fy + fz * fz).sqrt();
            if fmag > max_free {
                max_free = fmag;
            }
            if damp > 0.0 {
                let m = atoms.mass[i] as f64;
                atoms.force[i][0] -= (damp * m * atoms.vel[i][0] as f64) as Real;
                if !uniaxial {
                    atoms.force[i][1] -= (damp * m * atoms.vel[i][1] as f64) as Real;
                    atoms.force[i][2] -= (damp * m * atoms.vel[i][2] as f64) as Real;
                }
            }
        }
    }

    clamp.clamp_reaction = reaction;
    clamp.max_free_force = max_free;
}

/// `PostFinalIntegration` system: pins clamped points at `ref_pos` with zero
/// velocity, applies optional quickmin velocity quenching on free points, and
/// records total kinetic energy.
#[allow(clippy::unnecessary_cast)]
pub fn clamp_and_quench_post_integration_system(
    mut atoms: ResMut<Atom>,
    reg: Res<AtomDataRegistry>,
    mut clamp: ResMut<ClampCollar>,
) {
    let n = atoms.nlocal() as usize;
    let pd = reg.expect::<PeriAtom>("clamp_and_quench_post_integration_system");
    let quickmin = clamp.quickmin;
    let uniaxial = clamp.uniaxial_x_only;

    // Global dot product v · F for quickmin if enabled.
    let mut vf_global = 0.0f64;
    let mut ff_global = 0.0f64;
    if quickmin {
        for i in 0..n {
            if clamp.clamped.get(i).copied().unwrap_or(false) {
                continue;
            }
            let vx = atoms.vel[i][0] as f64;
            let vy = if uniaxial { 0.0 } else { atoms.vel[i][1] as f64 };
            let vz = if uniaxial { 0.0 } else { atoms.vel[i][2] as f64 };
            let fx = atoms.force[i][0] as f64;
            let fy = if uniaxial { 0.0 } else { atoms.force[i][1] as f64 };
            let fz = if uniaxial { 0.0 } else { atoms.force[i][2] as f64 };
            vf_global += vx * fx + vy * fy + vz * fz;
            ff_global += fx * fx + fy * fy + fz * fz;
        }
    }

    let mut ke = 0.0f64;
    for i in 0..n {
        if clamp.clamped.get(i).copied().unwrap_or(false) {
            atoms.pos[i] = [
                pd.ref_pos[i][0] as Real,
                pd.ref_pos[i][1] as Real,
                pd.ref_pos[i][2] as Real,
            ];
            atoms.vel[i] = [0.0 as Real; 3];
            continue;
        }
        if uniaxial {
            atoms.pos[i][1] = pd.ref_pos[i][1] as Real;
            atoms.pos[i][2] = pd.ref_pos[i][2] as Real;
            atoms.vel[i][1] = 0.0 as Real;
            atoms.vel[i][2] = 0.0 as Real;
        }
        if quickmin {
            if vf_global <= 0.0 || ff_global <= 1e-60 {
                atoms.vel[i] = [0.0 as Real; 3];
            } else {
                let scale = vf_global / ff_global;
                atoms.vel[i][0] = (scale * atoms.force[i][0] as f64) as Real;
                if !uniaxial {
                    atoms.vel[i][1] = (scale * atoms.force[i][1] as f64) as Real;
                    atoms.vel[i][2] = (scale * atoms.force[i][2] as f64) as Real;
                }
            }
        }
        let vx = atoms.vel[i][0] as f64;
        let vy = atoms.vel[i][1] as f64;
        let vz = atoms.vel[i][2] as f64;
        ke += 0.5 * (atoms.mass[i] as f64) * (vx * vx + vy * vy + vz * vz);
    }
    clamp.kinetic_energy = ke;
}

/// Minimum-image displacement `x_j - x_i` respecting periodic axes.
#[inline]
fn min_image_diff(xi: [f64; 3], xj: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    let mut d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    for k in 0..3 {
        if pflags[k] && box_size[k] > 0.0 {
            let l = box_size[k];
            if d[k] > 0.5 * l {
                d[k] -= l;
            } else if d[k] < -0.5 * l {
                d[k] += l;
            }
        }
    }
    d
}

/// Panics if a neighbour at the minimum-image separation `d` also has weight through its next periodic image, because a bond names its partner by tag and holds one image only; `d = 0` checks the point's own images.
#[inline]
pub(crate) fn assert_one_periodic_image(
    d: [f64; 3],
    pflags: [bool; 3],
    box_size: [f64; 3],
    horizon: f64,
    volume: f64,
    family: FamilyQuadrature,
) {
    const EDGE: f64 = 1.0 - 1.0e-9;
    let weight = |r: f64| {
        let scheme = family.partial_volume;
        scheme.fraction_for_volume(r * EDGE, horizon, volume, family.dim)
    };
    for axis in 0..3 {
        if !pflags[axis] || box_size[axis] <= 0.0 {
            continue;
        }
        let mut image = d;
        image[axis] = box_size[axis] - d[axis].abs();
        let r = image.iter().map(|c| c * c).sum::<f64>().sqrt();
        if weight(r) > 1.0e-6 {
            let search = family
                .partial_volume
                .search_radius_for_volume(horizon, volume, family.dim);
            panic!(
                "periodic {} axis is too narrow: its width is {:.6e} m, and a neighbour is within the search radius {search:.6e} m through two images, so one bond would be lost; the minimum safe width is {:.6e} m, twice the search radius",
                ["x", "y", "z"][axis],
                box_size[axis],
                2.0 * search,
            );
        }
    }
}

/// Quadrature rule of the families [`init_state_families_serial`] builds, reused by conduction.
fn family_quadrature(cfg: &StateConfig) -> FamilyQuadrature {
    FamilyQuadrature {
        partial_volume: cfg.partial_volume,
        dim: cfg.dim,
    }
}

/// Build the reference bond family, weighted volumes, and surface-correction
/// factors on a serial `Atom` + `AtomDataRegistry` using `peri_state`'s exact
/// quadrature and surface-correction functions; panics on a 2-D directional correction
/// or a periodic axis too narrow for the family.
///
/// Only the reference shape is checked: a bond flips to the wrong image once its ends move apart sideways by more than half the width less its length along that axis (`0.5 dx` at 5 cells and `1 dx` at 6, for a horizon of `2.01 dx`).
pub fn init_state_families_serial(
    atoms: &Atom,
    reg: &AtomDataRegistry,
    table: &PeriMaterialTable,
    cfg: &StateConfig,
    domain: &Domain,
) {
    assert!(
        cfg.dim != 2 || cfg.surface_correction != SurfaceCorrection::Directional,
        "directional surface correction has no 2-D form; use `Energy` or `None`"
    );
    let n = atoms.nlocal() as usize;
    let mut bond_store = reg.expect_mut::<BondStore>("init_state_families_serial");
    let mut pd = reg.expect_mut::<PeriAtom>("init_state_families_serial");
    let mut st = reg.expect_mut::<PeriStateAtom>("init_state_families_serial");

    bond_store.bonds.resize_with(n, Vec::new);
    let delta = table.horizon;
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    let family = family_quadrature(cfg);

    let mut probes = vec![peri_state::ProbeResponse::default(); n];
    let mut dir_matrices = if cfg.surface_correction == SurfaceCorrection::Directional {
        vec![[[0.0f64; 3]; 3]; n]
    } else {
        Vec::new()
    };
    let mut m_max = 0.0f64;
    let mut scratch: Vec<RefBond> = Vec::with_capacity(512);

    // Spatial hash grid for O(N) family discovery instead of O(N²).
    let max_volume = pd.volume.iter().take(n).copied().fold(0.0f64, f64::max);
    let max_search = cfg
        .partial_volume
        .search_radius_for_volume(delta, max_volume, cfg.dim);
    let cell_w = max_search.max(1e-12);
    let nbx = ((box_size[0] / cell_w).floor() as usize).max(1);
    let nby = ((box_size[1] / cell_w).floor() as usize).max(1);
    let nbz = ((box_size[2] / cell_w).floor() as usize).max(1);
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); nbx * nby * nbz];
    let bin_coord = |x: f64, lo: f64, l: f64, nb: usize, per: bool| -> usize {
        let mut s = if l > 0.0 { (x - lo) / l } else { 0.0 };
        if per {
            s = s.rem_euclid(1.0);
        } else {
            s = s.clamp(0.0, 1.0 - 1e-15);
        }
        ((s * nb as f64).floor() as usize).min(nb - 1)
    };
    for (i, pos) in pd.ref_pos.iter().enumerate().take(n) {
        let ix = bin_coord(pos[0], domain.boundaries_low[0], box_size[0], nbx, pflags[0]);
        let iy = bin_coord(pos[1], domain.boundaries_low[1], box_size[1], nby, pflags[1]);
        let iz = bin_coord(pos[2], domain.boundaries_low[2], box_size[2], nbz, pflags[2]);
        bins[(ix * nby + iy) * nbz + iz].push(i);
    }

    for i in 0..n {
        let search = cfg
            .partial_volume
            .search_radius_for_volume(delta, pd.volume[i], cfg.dim);
        let search2 = search * search;
        bond_store.bonds[i].clear();
        scratch.clear();

        let ix0 = bin_coord(pd.ref_pos[i][0], domain.boundaries_low[0], box_size[0], nbx, pflags[0]);
        let iy0 = bin_coord(pd.ref_pos[i][1], domain.boundaries_low[1], box_size[1], nby, pflags[1]);
        let iz0 = bin_coord(pd.ref_pos[i][2], domain.boundaries_low[2], box_size[2], nbz, pflags[2]);

        let rx = if nbx <= 3 { nbx as isize } else { 1 };
        let ry = if nby <= 3 { nby as isize } else { 1 };
        let rz = if nbz <= 3 { nbz as isize } else { 1 };

        // Collect unique neighbor bins to visit.
        let axis_bins = |c0: usize, nb: usize, r: isize, per: bool| -> Vec<usize> {
            if nb <= 3 {
                return (0..nb).collect();
            }
            let mut out = Vec::with_capacity(3);
            for d in -r..=r {
                let raw = c0 as isize + d;
                if per {
                    let b = raw.rem_euclid(nb as isize) as usize;
                    if !out.contains(&b) {
                        out.push(b);
                    }
                } else if raw >= 0 && raw < nb as isize {
                    out.push(raw as usize);
                }
            }
            out
        };
        let bxs = axis_bins(ix0, nbx, rx, pflags[0]);
        let bys = axis_bins(iy0, nby, ry, pflags[1]);
        let bzs = axis_bins(iz0, nbz, rz, pflags[2]);

        for &bx in &bxs {
            for &by in &bys {
                for &bz in &bzs {
                    for &j in &bins[(bx * nby + by) * nbz + bz] {
                        let d = min_image_diff(pd.ref_pos[i], pd.ref_pos[j], pflags, box_size);
                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if r2 > search2 {
                            continue;
                        }
                        assert_one_periodic_image(d, pflags, box_size, delta, pd.volume[j], family);
                        if i == j || r2 <= 0.0 {
                            continue;
                        }
                        let r0 = r2.sqrt();
                        bond_store.bonds[i].push(BondEntry {
                            partner_tag: atoms.tag[j],
                            bond_type: BOND_INTACT,
                            r0,
                        });
                        let vj = pd.volume[j];
                        let frac = cfg
                            .partial_volume
                            .fraction_for_volume(r0, delta, vj, cfg.dim);
                        if frac > 0.0 {
                            scratch.push(RefBond {
                                xi: d,
                                r0,
                                weight: frac * vj,
                            });
                        }
                    }
                }
            }
        }

        pd.n0[i] = bond_store.bonds[i].len() as f64;
        let m_discrete_raw: f64 = scratch
            .iter()
            .map(|b| cfg.influence.omega(b.r0, delta) * b.r0 * b.r0 * b.weight)
            .sum();
        let m_used = match cfg.weighted_volume {
            WeightedVolumeMode::Discrete => m_discrete_raw,
            WeightedVolumeMode::Analytic => {
                cfg.influence.analytic_weighted_volume_for_dim(delta, cfg.dim)
            }
        };
        st.weighted_volume[i] = m_used;
        st.ref_weighted_volume[i] = m_used;
        st.intact_weighted_volume[i] = m_discrete_raw;
        st.surface_dilatation[i] = 1.0;
        st.surface_deviatoric[i] = 1.0;
        st.surface_directional[i] = [1.0; 3];

        if m_discrete_raw > m_max {
            m_max = m_discrete_raw;
        }
        match cfg.surface_correction {
            SurfaceCorrection::None => {}
            SurfaceCorrection::Energy => {
                probes[i] = probe_reference_family(&scratch, cfg.influence, delta, m_used);
            }
            SurfaceCorrection::Directional => {
                dir_matrices[i] = directional_moment_matrix(&scratch, cfg.influence, delta);
            }
        }
    }

    const INTERIOR_SLACK: f64 = 1.0e-9;
    match cfg.surface_correction {
        SurfaceCorrection::None => {}
        SurfaceCorrection::Energy => {
            let mut dil_sum = 0.0;
            let mut dev_sum = 0.0;
            let mut count = 0.0;
            for probe in probes.iter().take(n) {
                if probe.m_discrete >= (1.0 - INTERIOR_SLACK) * m_max {
                    dil_sum += probe.dilatational;
                    dev_sum += probe.deviatoric;
                    count += 1.0;
                }
            }
            if count > 0.0 {
                let dil_ref = dil_sum / count;
                let dev_ref = dev_sum / count;
                for (i, probe) in probes.iter().enumerate().take(n) {
                    if probe.dilatational > 0.0 && dil_ref > 0.0 {
                        st.surface_dilatation[i] = dil_ref / probe.dilatational;
                    }
                    if probe.deviatoric > 0.0 && dev_ref > 0.0 {
                        st.surface_deviatoric[i] = dev_ref / probe.deviatoric;
                    }
                }
            }
        }
        SurfaceCorrection::Directional => {
            for (dst, &dm) in st
                .surface_directional
                .iter_mut()
                .zip(dir_matrices.iter())
                .take(n)
            {
                if m_max > 0.0 {
                    *dst = solve_directional_weights(dm, m_max);
                }
            }
        }
    }
}

/// Build an in-process `PeriNs` sub-App running compressible state-based LPS
/// peridynamics (`peri_state`) + [`VelocityVerletPlugin`] + [`ClampCollar`].
///
/// `points[i].volume` MUST be the **bulk** peridynamic cell volume `Δx³` \[m³\];
/// [`PeriSolidFraction`] is registered with `spec.phi0` so [`crate::seam::export_peri_points`]
/// exports the physical solid material volume `V_solid = φ_0 Δx³` to the CFD
/// sub-App.
pub fn build_state_peri_subapp(
    points: &[PeriPoint],
    spec: &StateSolidSpec,
    clamp: ClampCollar,
) -> App {
    let mut app = App::new();
    let mut atoms = Atom::new();
    atoms.dt = spec.dt as Real;
    let registry = AtomDataRegistry::default();
    app.add_resource(atoms);
    app.add_resource(registry);
    soil_core::register_atom_data!(&mut app, PeriAtom::new());
    soil_core::register_atom_data!(&mut app, BondStore::new());
    soil_core::register_atom_data!(&mut app, PeriStateAtom::new());

    let k_bulk = spec.bulk_modulus();
    let mu_shear = spec.shear_modulus();
    let k_bb = 2.0 * spec.youngs_mod / 3.0;
    let c_bb = 18.0 * k_bb / (std::f64::consts::PI * spec.horizon.powi(4));
    let table = PeriMaterialTable {
        horizon: spec.horizon,
        materials: vec![PeriMaterial {
            name: "porous_lps".to_string(),
            density: spec.bulk_density,
            youngs_mod: spec.youngs_mod,
            poisson_ratio: spec.poisson_ratio,
            bulk_modulus: k_bulk,
            shear_modulus: mu_shear,
            micromodulus: c_bb,
            critical_stretch: f64::INFINITY,
        }],
        family: Some(family_quadrature(&spec.state_cfg)),
        planar: (spec.state_cfg.dim == 2).then_some(PlaneCondition::Strain),
        ..Default::default()
    };
    let size = [
        spec.box_hi[0] - spec.box_lo[0],
        spec.box_hi[1] - spec.box_lo[1],
        spec.box_hi[2] - spec.box_lo[2],
    ];
    let domain = Domain {
        boundaries_low: spec.box_lo,
        boundaries_high: spec.box_hi,
        sub_domain_low: spec.box_lo,
        sub_domain_high: spec.box_hi,
        sub_length: size,
        volume: size[0] * size[1] * size[2],
        size,
        boundary_type: [
            if spec.periodic[0] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
            if spec.periodic[1] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
            if spec.periodic[2] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
        ],
        shrink_wrap_padding: 0.0,
        bounds_changed: false,
        ghost_cutoff: 0.0,
        tilt: [0.0; 3],
        ..Domain::default()
    };

    // Populate atoms and build reference families synchronously before first tick.
    {
        let atoms_cell = app.resource_cell(TypeId::of::<Atom>()).unwrap();
        let reg_cell = app.resource_cell(TypeId::of::<AtomDataRegistry>()).unwrap();
        let mut atoms_ref = atoms_cell.borrow_mut();
        let reg_ref = reg_cell.borrow();
        let atoms_mut = atoms_ref.downcast_mut::<Atom>().unwrap();
        let reg_imm = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
        push_peri_points(atoms_mut, reg_imm, points, spec.bulk_density);
        init_state_families_serial(atoms_mut, reg_imm, &table, &spec.state_cfg, &domain);
    }

    let mut per_point_phi0 = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let is_clamped = clamp.clamped.get(i).copied().unwrap_or(false);
        per_point_phi0.push(if is_clamped { 0.0 } else { spec.phi0 });
    }

    app.add_resource(table);
    app.add_resource(spec.state_cfg);
    app.add_resource(StateWorkspace::default());
    app.add_resource(domain);
    app.add_resource(PeriSolidFraction::per_point(spec.phi0, per_point_phi0));
    app.add_resource(clamp);

    app.add_plugins(VelocityVerletPlugin::new());
    app.add_update_system(
        zero_forces_system,
        ParticleSimScheduleSet::PostInitialIntegration,
    );
    app.add_update_system(state_dilatation, ParticleSimScheduleSet::PreForce);
    app.add_update_system(state_based_force, ParticleSimScheduleSet::Force);
    app.add_update_system(
        apply_body_and_fluid_forces_system.label(SOLID_EXT_FORCE_LABEL),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        clamp_and_damp_post_force_system
            .after(SOLID_EXT_FORCE_LABEL)
            .label(SOLID_CLAMP_FORCE_LABEL),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        clamp_and_quench_post_integration_system,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    // Silence unused import warning when add_interphase_forces_system is used by callers.
    let _ = add_interphase_forces_system;

    app
}

/// Build an in-process `PeriNs` sub-App combining compressible state-based LPS
/// mechanics (`peri_state` + [`VelocityVerletPlugin`] + [`ClampCollar`]) with
/// nonlocal peridynamic heat conduction (`peri_thermal`) on the shared
/// `PeriAtom` + `BondStore` particle set.
///
/// ## Volume & property convention
/// - `points[i].volume` MUST be the **bulk** peridynamic cell volume `V_bulk = Δx^d`
///   \[m³\], as required by `peri_state`.
/// - [`PeriSolidFraction`] is registered with `spec.phi0` on free points and
///   `0.0` on clamped collar points so [`crate::heat::export_peri_points_thermal`]
///   exports physical solid volume `V_solid = φ_0 V_bulk` to `CfdNs` and
///   [`crate::heat::apply_interphase_heat_source_system`] scales `q_dot_solid`
///   by `φ_0` into bulk power density `Q̇_{gs,i} / V_bulk` for `peri_thermal`.
/// - `thermal_cfg.conductivity` should be the effective bulk conductivity
///   `k_eff = φ_0 k_s` [W/(m·K)] and `thermal_cfg.heat_capacity` (when `Some`)
///   should be the effective bulk volumetric heat capacity `φ_0 ρ_s c_s`
///   [J/(m³_bulk·K)], so `Σ_i (φ_0 ρ_s c_s) V_bulk T_i = Σ_i (ρ_s c_s) V_solid T_i`
///   closes discrete solid energy conservation to machine round-off.
///
/// # Panics
/// If `spec.state_cfg.dim` and `thermal_cfg.dim` differ.
#[allow(clippy::unnecessary_cast)]
pub fn build_thermo_mechanical_peri_subapp(
    points: &[PeriPoint],
    spec: &StateSolidSpec,
    clamp: ClampCollar,
    mut thermal_cfg: ThermalConfig,
) -> App {
    assert_eq!(
        spec.state_cfg.dim,
        thermal_cfg.dim.n(),
        "state_cfg.dim and thermal_cfg.dim must be the same number of dimensions"
    );
    if thermal_cfg.dt.is_none() {
        thermal_cfg.dt = Some(spec.dt);
    }

    let mut app = App::new();
    let mut atoms = Atom::new();
    atoms.dt = spec.dt as Real;
    let registry = AtomDataRegistry::default();
    app.add_resource(atoms);
    app.add_resource(registry);
    soil_core::register_atom_data!(&mut app, PeriAtom::new());
    soil_core::register_atom_data!(&mut app, BondStore::new());
    soil_core::register_atom_data!(&mut app, PeriStateAtom::new());
    soil_core::register_atom_data!(&mut app, PeriThermalAtom::new());

    let k_bulk = spec.bulk_modulus();
    let mu_shear = spec.shear_modulus();
    let k_bb = 2.0 * spec.youngs_mod / 3.0;
    let c_bb = 18.0 * k_bb / (std::f64::consts::PI * spec.horizon.powi(4));
    let table = PeriMaterialTable {
        horizon: spec.horizon,
        materials: vec![PeriMaterial {
            name: "thermo_mech_porous_lps".to_string(),
            density: spec.bulk_density,
            youngs_mod: spec.youngs_mod,
            poisson_ratio: spec.poisson_ratio,
            bulk_modulus: k_bulk,
            shear_modulus: mu_shear,
            micromodulus: c_bb,
            critical_stretch: f64::INFINITY,
        }],
        family: Some(family_quadrature(&spec.state_cfg)),
        planar: (spec.state_cfg.dim == 2).then_some(PlaneCondition::Strain),
        ..Default::default()
    };
    let size = [
        spec.box_hi[0] - spec.box_lo[0],
        spec.box_hi[1] - spec.box_lo[1],
        spec.box_hi[2] - spec.box_lo[2],
    ];
    let domain = Domain {
        boundaries_low: spec.box_lo,
        boundaries_high: spec.box_hi,
        sub_domain_low: spec.box_lo,
        sub_domain_high: spec.box_hi,
        sub_length: size,
        volume: size[0] * size[1] * size[2],
        size,
        boundary_type: [
            if spec.periodic[0] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
            if spec.periodic[1] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
            if spec.periodic[2] {
                BoundaryType::Periodic
            } else {
                BoundaryType::Fixed
            },
        ],
        shrink_wrap_padding: 0.0,
        bounds_changed: false,
        ghost_cutoff: 0.0,
        tilt: [0.0; 3],
        ..Domain::default()
    };

    // Populate atoms, mechanical families, and thermal columns synchronously.
    {
        let atoms_cell = app.resource_cell(TypeId::of::<Atom>()).unwrap();
        let reg_cell = app.resource_cell(TypeId::of::<AtomDataRegistry>()).unwrap();
        let mut atoms_ref = atoms_cell.borrow_mut();
        let reg_ref = reg_cell.borrow();
        let atoms_mut = atoms_ref.downcast_mut::<Atom>().unwrap();
        let reg_imm = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
        push_peri_points(atoms_mut, reg_imm, points, spec.bulk_density);
        init_state_families_serial(atoms_mut, reg_imm, &table, &spec.state_cfg, &domain);

        let n = points.len();
        let rc = thermal_cfg.volumetric_heat_capacity(spec.bulk_density);
        let k0 = thermal_cfg.conductivity_at(thermal_cfg.initial_temperature);
        let pflags = domain.periodic_flags();
        let box_size = domain.size;
        let kappa_unit = micro_conductivity(1.0, spec.horizon, thermal_cfg.dim);

        let pd = reg_imm.expect::<PeriAtom>("build_thermo_mechanical_peri_subapp");
        let bs = reg_imm.expect::<BondStore>("build_thermo_mechanical_peri_subapp");
        let mut th = reg_imm.expect_mut::<PeriThermalAtom>("build_thermo_mechanical_peri_subapp");

        let mut tag_to_idx = std::collections::HashMap::with_capacity(n);
        for i in 0..n {
            tag_to_idx.insert(atoms_mut.tag[i], i);
        }

        let mut geom: Vec<([f64; 3], f64)> = Vec::with_capacity(64);
        for i in 0..n {
            th.temperature[i] = thermal_cfg.initial_temperature;
            th.conductivity[i] = k0;
            th.heat_capacity[i] = rc;
            th.heat_source[i] = 0.0;
            th.heat_rate[i] = 0.0;
            th.surface_correction[i] = [1.0, 1.0, 1.0];
            th.eigenstrain[i] = thermal_cfg.eigenstrain;
            th.inelastic_theta[i] = 0.0;

            if thermal_cfg.surface_correction && spec.horizon > 0.0 {
                geom.clear();
                let pos_i = pd.ref_pos[i];
                for bond in &bs.bonds[i] {
                    if let Some(&j) = tag_to_idx.get(&bond.partner_tag) {
                        let mut xi = [
                            pd.ref_pos[j][0] - pos_i[0],
                            pd.ref_pos[j][1] - pos_i[1],
                            pd.ref_pos[j][2] - pos_i[2],
                        ];
                        for a in 0..3 {
                            if pflags[a] && box_size[a] > 0.0 {
                                xi[a] -= (xi[a] / box_size[a]).round() * box_size[a];
                            }
                        }
                        let weight = table.pair_fraction(bond.r0, pd.volume[i], pd.volume[j]);
                        geom.push((xi, weight * pd.volume[j]));
                    }
                }
                if !geom.is_empty() {
                    th.surface_correction[i] = thermal_correction_factors(1.0, kappa_unit, &geom);
                }
            }
        }
        for layer in &thermal_cfg.fixed_layers {
            layer.apply(&pd.ref_pos[..n], &mut th.temperature[..n]);
        }
    }

    let mut per_point_phi0 = Vec::with_capacity(points.len());
    for i in 0..points.len() {
        let is_clamped = clamp.clamped.get(i).copied().unwrap_or(false);
        per_point_phi0.push(if is_clamped { 0.0 } else { spec.phi0 });
    }

    app.add_resource(table);
    app.add_resource(spec.state_cfg);
    app.add_resource(StateWorkspace::default());
    app.add_resource(domain);
    app.add_resource(RunConfig::default());
    app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    app.add_resource(CommConfig::default());
    app.add_resource(CommTopology {
        swap_directions: [[-1, -1, -1], [-1, -1, -1]],
        periodic_swap: [[0.0; 3], [0.0; 3]],
        swap_data: Vec::new(),
        maxneed: [0, 0, 0],
    });
    app.add_resource(CommBuffers::default());
    app.add_resource(PeriThermalState {
        families_initialized: true,
        ..Default::default()
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(thermal_cfg);
    app.add_resource(PeriSolidFraction::per_point(spec.phi0, per_point_phi0));
    app.add_resource(clamp);

    // Mechanical (peri_state + VelocityVerlet + ClampCollar) systems
    app.add_plugins(VelocityVerletPlugin::new());
    app.add_update_system(
        zero_forces_system,
        ParticleSimScheduleSet::PostInitialIntegration,
    );
    app.add_update_system(state_dilatation, ParticleSimScheduleSet::PreForce);
    app.add_update_system(state_based_force, ParticleSimScheduleSet::Force);
    app.add_update_system(
        apply_body_and_fluid_forces_system.label(SOLID_EXT_FORCE_LABEL),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        clamp_and_damp_post_force_system
            .after(SOLID_EXT_FORCE_LABEL)
            .label(SOLID_CLAMP_FORCE_LABEL),
        ParticleSimScheduleSet::PostForce,
    );
    app.add_update_system(
        clamp_and_quench_post_integration_system,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    // Thermal (peri_thermal + LTNE heat source) systems
    app.add_update_system(
        apply_interphase_heat_source_system.label(APPLY_INTERPHASE_HEAT_SOURCE_LABEL),
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(thermal_heat_rate, ParticleSimScheduleSet::Force);
    app.add_update_system(thermal_integrate, ParticleSimScheduleSet::FinalIntegration);

    app
}
