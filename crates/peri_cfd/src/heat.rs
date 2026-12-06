//! Local thermal non-equilibrium (LTNE) two-temperature gas ↔ solid heat
//! exchange coupled with peridynamic solid heat conduction (`peri_thermal`).
//!
//! ## Governing equations
//!
//! For a gas phase occupying void fraction `ε(x) = 1 - φ(x)` and a peridynamic
//! solid phase occupying volume fraction `φ(x)`:
//!
//! ```text
//!   Gas energy:    ∂(ε ρ E)/∂t + ∇·(ε (ρ E + p) u) = -q_gs
//!   Solid energy:  (ρ_s c_s)_p dT_{s,p}/dt         = q̇_{cond,p} + Q̇_{gs,p} / V_p
//! ```
//!
//! where `q̇_{cond,p}` is the nonlocal peridynamic conductive heat rate density
//! evaluated by `peri_thermal::compute_heat_rates`, and the interphase heat
//! transfer rate into point `p` (gas → solid) is
//!
//! ```text
//!   Q̇_{gs,p} = (h_sf · a_s)_p · V_p · (T_{g,p} - T_{s,p})   [W]
//! ```
//!
//! with `T_{g,p} = Σ_c w_{p,c} T_{g,c}` interpolated using the exact adjoint
//! stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`) from [`crate::deposit`].
//! The equal-and-opposite volumetric source deposited onto CFD cell `c` is
//!
//! ```text
//!   S_{E,c} = -(1 / V_c) Σ_p w_{p,c} Q̇_{gs,p}               [W/m³]
//! ```
//!
//! Because `Σ_c w_{p,c} = 1` identically and `peri_thermal`'s bond-based
//! conduction is strictly pairwise antisymmetric (`V_i q_{ij} = -V_j q_{ji}`),
//! total energy `E_gas + E_solid` is conserved to floating-point round-off on
//! closed/periodic domains for both Forward Euler and Shu–Osher TVD-RK3 (when
//! `S_{E,c}` is held constant across the three RK3 stages of a coupling step).

use std::any::TypeId;

use cfd_eos::{Eos, EosResource};
use cfd_solver::{RkStage, SolverState};
use cfd_state::CfdState;
use field_core::{FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh, UniformMesh};
use grass_app::prelude::*;
use grass_multi::{tick_n_times, MultiAppExt, MultiRes, MultiResMut};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_thermal::boundary::{correction_factors, FixedLayer};
use peri_thermal::kernel::micro_conductivity;
use peri_thermal::{
    thermal_heat_rate, thermal_integrate, PeriThermalAtom, PeriThermalState, ThermalConfig,
    BOND_INTACT,
};
use soil_core::{
    Atom, AtomDataRegistry, BondEntry, BondStore, CommBuffers, CommConfig, CommResource,
    CommTopology, Domain, ParticleSimScheduleSet, Real, RunConfig, SingleProcessComm,
};

use crate::deposit::{
    axis_stencil, GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
};
use crate::interp::InterpolatedGasField;
use crate::seam::{
    deposit_points_system, import_gas_state, interpolate_gas_system, push_peri_points, CfdNs,
    CouplePhase, PeriNs,
};

// ─── Interphase heat-transfer correlations ───────────────────────────────────

/// Volumetric gas ↔ solid interphase heat-transfer closure for porous media.
///
/// Each variant returns the heat-transfer coefficient per unit **solid**
/// volume `h_sf * a_s` [W/(m³_solid · K)], where `a_s = a_sf / φ` is the
/// interfacial surface area per unit solid volume (`6 / d_p` for equivalent
/// spheres of diameter `d_p`). Multiplying by solid fraction `φ = 1 - ε` yields
/// the classical bulk volumetric heat-transfer coefficient `h_v = h_sf * a_sf`
/// [W/(m³_bulk · K)].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HeatTransferCorrelation {
    /// Wakao, Kaguei & Funazkri (1979), *Chem. Eng. Sci.* 34(3), 325–336,
    /// doi:10.1016/0009-2509(79)85064-2:
    ///
    /// ```text
    ///   Nu = 2.0 + 1.1 · Re_p^0.6 · Pr^(1/3)
    ///   Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g   (superficial-velocity Re)
    ///   h_sf = Nu · k_g / d_p,   a_s = 6 / d_p
    /// ```
    ///
    /// Validated over `15 <= Re_p <= 8500` and smoothly recovers the stagnant
    /// spherical conduction limit `Nu = 2` as `Re_p -> 0`.
    WakaoKaguei {
        /// Characteristic solid length scale (equivalent sphere diameter) `d_p` [m].
        d_p: f64,
        /// Gas dynamic viscosity `μ_g` [Pa·s].
        mu_g: f64,
        /// Gas thermal conductivity `k_g` [W/(m·K)].
        k_g: f64,
        /// Gas Prandtl number `Pr = μ_g c_{p,g} / k_g` (dimensionless).
        pr: f64,
    },
    /// Gunn (1978), *Int. J. Heat Mass Transf.* 21(4), 467–476,
    /// doi:10.1016/0017-9310(78)90080-7:
    ///
    /// ```text
    ///   Nu = (7 - 10 ε + 5 ε²)(1 + 0.7 Re_p^0.2 Pr^(1/3))
    ///      + (1.33 - 2.4 ε + 1.2 ε²) Re_p^0.7 Pr^(1/3)
    ///   Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g
    ///   h_sf = Nu · k_g / d_p,   a_s = 6 / d_p
    /// ```
    ///
    /// Validated over `0.35 <= ε <= 1.0` and `Re_p <= 1e5`.
    Gunn {
        /// Characteristic solid length scale `d_p` [m].
        d_p: f64,
        /// Gas dynamic viscosity `μ_g` [Pa·s].
        mu_g: f64,
        /// Gas thermal conductivity `k_g` [W/(m·K)].
        k_g: f64,
        /// Gas Prandtl number `Pr` (dimensionless).
        pr: f64,
    },
    /// Constant interfacial heat-transfer coefficient `h_sf` [W/(m²·K)] and
    /// surface-to-solid-volume ratio `a_s` [m⁻¹], yielding `h_v = φ · h_sf · a_s`.
    /// Useful for exact verification against constant-`h_v` analytical solutions.
    ConstantSurface {
        /// Interfacial heat-transfer coefficient `h_sf` [W/(m²·K)].
        h_sf: f64,
        /// Interfacial surface area per unit solid volume `a_s` [m⁻¹].
        a_s: f64,
    },
}

impl HeatTransferCorrelation {
    /// Superficial-velocity particle Reynolds number
    /// `Re_p = ε · ρ_g · |u_g - u_s| · d_p / μ_g` (returns `None` for
    /// [`Self::ConstantSurface`]).
    ///
    /// Values below `1e-12` (sub-round-off quiescent noise) are snapped to
    /// `0.0` so the non-Lipschitz fractional powers (`Re_p^0.6`, `Re_p^0.2`)
    /// at `Re_p = 0` do not amplify floating-point round-off into spurious
    /// thermo-acoustic waves.
    #[inline]
    pub fn reynolds_p(&self, rho_g: f64, rel_speed: f64, eps: f64) -> Option<f64> {
        match *self {
            Self::WakaoKaguei { d_p, mu_g, .. } | Self::Gunn { d_p, mu_g, .. } => {
                let re = (eps * rho_g * rel_speed * d_p / mu_g).max(0.0);
                Some(if re < 1e-12 { 0.0 } else { re })
            }
            Self::ConstantSurface { .. } => None,
        }
    }

    /// Interphase Nusselt number `Nu = h_sf · d_p / k_g` (returns `None` for
    /// [`Self::ConstantSurface`]).
    #[inline]
    pub fn nusselt(&self, rho_g: f64, rel_speed: f64, eps: f64) -> Option<f64> {
        match *self {
            Self::WakaoKaguei { pr, .. } => {
                let re_p = self.reynolds_p(rho_g, rel_speed, eps).unwrap();
                Some(2.0 + 1.1 * re_p.powf(0.6) * pr.cbrt())
            }
            Self::Gunn { pr, .. } => {
                let re_p = self.reynolds_p(rho_g, rel_speed, eps).unwrap();
                let pr_13 = pr.cbrt();
                let c1 = 7.0 - 10.0 * eps + 5.0 * eps * eps;
                let c2 = 1.33 - 2.4 * eps + 1.2 * eps * eps;
                Some(c1 * (1.0 + 0.7 * re_p.powf(0.2) * pr_13) + c2 * re_p.powf(0.7) * pr_13)
            }
            Self::ConstantSurface { .. } => None,
        }
    }

    /// Volumetric heat-transfer coefficient per unit **solid** volume
    /// `h_sf · a_s` [W/(m³_solid · K)].
    #[inline]
    pub fn h_per_solid_vol(&self, rho_g: f64, rel_speed: f64, eps: f64) -> f64 {
        match *self {
            Self::WakaoKaguei { d_p, k_g, .. } | Self::Gunn { d_p, k_g, .. } => {
                let nu = self.nusselt(rho_g, rel_speed, eps).unwrap();
                let h_sf = nu * k_g / d_p;
                let a_s = 6.0 / d_p;
                h_sf * a_s
            }
            Self::ConstantSurface { h_sf, a_s } => h_sf * a_s,
        }
    }

    /// Bulk volumetric heat-transfer coefficient `h_v = (1 - ε) · h_sf · a_s`
    /// [W/(m³_bulk · K)].
    #[inline]
    pub fn bulk_hv(&self, rho_g: f64, rel_speed: f64, eps: f64) -> f64 {
        (1.0 - eps) * self.h_per_solid_vol(rho_g, rel_speed, eps)
    }
}

// ─── Seam & source resources ─────────────────────────────────────────────────

/// Resource configuring the active interphase heat-transfer correlation on `CfdNs`.
#[derive(Clone, Copy, Debug)]
pub struct HeatExchangeConfig {
    /// Interphase heat-transfer correlation.
    pub correlation: HeatTransferCorrelation,
}

/// Per-point solid temperatures exported from `PeriNs` to `CfdNs` alongside
/// [`PeriPointSet`].
///
/// `point_indices[k]` records the local row index in `PeriNs`'s `Atom` /
/// `PeriThermalAtom` arrays corresponding to `PeriPointSet.points[k]`, so
/// fictitious boundary points (e.g. `peri_thermal::FixedLayer` outside the
/// physical domain) can be excluded from fluid coupling without losing index
/// alignment.
#[derive(Clone, Debug, Default)]
pub struct PeriPointThermal {
    /// Local `PeriNs` atom index for each coupled point.
    pub point_indices: Vec<usize>,
    /// Solid temperature `T_s` [K] for each coupled point.
    pub temps: Vec<f64>,
}

/// Per-point interphase heat transfer computed on `CfdNs` and imported to `PeriNs`.
#[derive(Clone, Debug, Default)]
pub struct InterphaseHeatTransfer {
    /// Local `PeriNs` atom index for each coupled point.
    pub point_indices: Vec<usize>,
    /// Per-point volumetric heat source `q_ext,p = Q̇_{gs,p} / V_p` [W/m³_solid]
    /// written into `PeriThermalAtom.heat_source`.
    pub q_dot_solid: Vec<f64>,
    /// Per-point heat transfer rate `Q̇_{gs,p}` [W] (positive = gas → solid).
    pub q_watts: Vec<f64>,
    /// Compensated sum `Σ_p Q̇_{gs,p}` [W] over all coupled points.
    pub total_q_watts: f64,
}

/// Per-cell volumetric gas energy source `S_{E,c}` [W/m³_bulk] deposited on
/// `CfdNs` and added to `CfdState.rhs[c].rho_e` during `PostFlux`.
#[derive(Clone, Debug, Default)]
pub struct CfdEnergySourceField {
    /// Volumetric gas energy source `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_{gs,p}` [W/m³].
    pub s_e: Vec<f64>,
    /// Compensated sum `Σ_c V_c S_{E,c}` [W] over all local cells (equals
    /// `-total_q_watts` to floating-point round-off).
    pub total_s_e_watts: f64,
}

// ─── Conservative interphase heat exchange kernel ────────────────────────────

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

/// Evaluate conservative gas ↔ solid interphase heat exchange on a serial
/// [`UniformMesh`].
///
/// Uses the exact adjoint stencil weights `w_{p,c}` (`Σ_c w_{p,c} = 1`) from
/// [`axis_stencil`] to both interpolate the intrinsic gas state to each PD
/// point and deposit the equal-and-opposite volumetric energy source
/// `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_{gs,p}` onto CFD cells.
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange(
    mesh: &UniformMesh,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    let global = GlobalUniformGrid::from_serial_mesh(mesh);
    compute_interphase_heat_exchange_global(
        mesh,
        &global,
        state,
        porosity,
        eos,
        points,
        solid_temps,
        point_indices,
        cfg,
        corr,
        out_heat,
        out_cfd_source,
    );
}

/// Evaluate conservative gas ↔ solid interphase heat exchange on a (possibly
/// MPI-decomposed) [`UniformMesh`].
#[allow(clippy::too_many_arguments)]
pub fn compute_interphase_heat_exchange_global(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    state: &CfdState,
    porosity: &PorosityField,
    eos: &dyn Eos,
    points: &[PeriPoint],
    solid_temps: &[f64],
    point_indices: &[usize],
    cfg: PorosityConfig,
    corr: &HeatTransferCorrelation,
    out_heat: &mut InterphaseHeatTransfer,
    out_cfd_source: &mut CfdEnergySourceField,
) {
    assert_eq!(
        points.len(),
        solid_temps.len(),
        "points and solid_temps must have equal length"
    );
    assert_eq!(
        points.len(),
        point_indices.len(),
        "points and point_indices must have equal length"
    );

    let n_total = mesh.n_cells_total();
    out_cfd_source.s_e.resize(n_total, 0.0);
    out_cfd_source.s_e.fill(0.0);

    let n_pts = points.len();
    out_heat.point_indices.clear();
    out_heat.point_indices.extend_from_slice(point_indices);
    out_heat.q_dot_solid.resize(n_pts, 0.0);
    out_heat.q_watts.resize(n_pts, 0.0);

    let local_dims = mesh.dims();
    let ng = mesh.n_ghost();
    let offset = global.local_offset(mesh);

    let mut q_sum = 0.0f64;
    let mut q_comp = 0.0f64;

    for (k, p) in points.iter().enumerate() {
        let sx = axis_stencil(
            p.pos[0],
            global.bounds_lo[0],
            global.bounds_hi[0],
            global.dims[0],
            cfg.wrap.periodic[0],
            cfg.kernel,
        );
        let sy = axis_stencil(
            p.pos[1],
            global.bounds_lo[1],
            global.bounds_hi[1],
            global.dims[1],
            cfg.wrap.periodic[1],
            cfg.kernel,
        );
        let sz = axis_stencil(
            p.pos[2],
            global.bounds_lo[2],
            global.bounds_hi[2],
            global.dims[2],
            cfg.wrap.periodic[2],
            cfg.kernel,
        );

        // Pass 1: interpolate intrinsic gas state (rho, vel, T, eps) at point p.
        let mut rho_g = 0.0;
        let mut vel_g = [0.0; 3];
        let mut t_g = 0.0;
        let mut eps_g = 0.0;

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
                    let eps = porosity.eps[c];
                    let u_intr = state.u[c] * (1.0 / eps);
                    let prim = eos.cons_to_prim(&u_intr);
                    rho_g += w * prim.rho;
                    vel_g[0] += w * prim.u;
                    vel_g[1] += w * prim.v;
                    vel_g[2] += w * prim.w;
                    t_g += w * prim.t;
                    eps_g += w * eps;
                }
            }
        }

        let du = vel_g[0] - p.vel[0];
        let dv = vel_g[1] - p.vel[1];
        let dw = vel_g[2] - p.vel[2];
        let rel_speed = (du * du + dv * dv + dw * dw).sqrt();

        let h_solid = corr.h_per_solid_vol(rho_g, rel_speed, eps_g);
        let q_dot_solid = h_solid * (t_g - solid_temps[k]);
        let q_w = q_dot_solid * p.volume;

        out_heat.q_dot_solid[k] = q_dot_solid;
        out_heat.q_watts[k] = q_w;
        neumaier_add(&mut q_sum, &mut q_comp, q_w);

        // Pass 2: deposit equal-and-opposite volumetric source -Q_p * w_{p,c} / V_c
        // onto CFD cells using the exact same stencil weights.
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
                    out_cfd_source.s_e[c] -= q_w * w / mesh.cell_volume(c);
                }
            }
        }
    }

    out_heat.total_q_watts = q_sum + q_comp;

    let mut se_sum = 0.0f64;
    let mut se_comp = 0.0f64;
    for k in 0..local_dims[2] {
        for j in 0..local_dims[1] {
            for i in 0..local_dims[0] {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                neumaier_add(&mut se_sum, &mut se_comp, out_cfd_source.s_e[c] * mesh.cell_volume(c));
            }
        }
    }
    out_cfd_source.total_s_e_watts = se_sum + se_comp;
}

// ─── Energy conservation diagnostics ─────────────────────────────────────────

/// Total gas energy `Σ_{c local} V_c (ε ρ E)_c` [J] using Neumaier compensated
/// summation.
pub fn total_gas_energy<M: FvMesh>(mesh: &M, state: &CfdState) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for (c, u) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            neumaier_add(&mut sum, &mut comp, u.rho_e * mesh.cell_volume(c));
        }
    }
    sum + comp
}

/// Total solid thermal energy `Σ_{p=0..nlocal} (ρ_s c_s)_p V_p T_{s,p}` [J]
/// using Neumaier compensated summation.
pub fn total_solid_energy(pd: &PeriAtom, th: &PeriThermalAtom, nlocal: usize) -> f64 {
    let mut sum = 0.0f64;
    let mut comp = 0.0f64;
    for i in 0..nlocal {
        neumaier_add(
            &mut sum,
            &mut comp,
            th.heat_capacity[i] * pd.volume[i] * th.temperature[i],
        );
    }
    sum + comp
}

// ─── Analytical LTNE reference solutions ─────────────────────────────────────

/// Exact analytical solution of the spatially uniform two-temperature thermal
/// equilibration ODE:
///
/// ```text
///   C_g dT_g/dt = -h_v (T_g - T_s)
///   C_s dT_s/dt = +h_v (T_g - T_s)
/// ```
///
/// Returns `(T_g(t), T_s(t), T_eq, tau_eq)`.
#[inline]
pub fn equilibration_analytic(
    t: f64,
    t_g0: f64,
    t_s0: f64,
    c_g: f64,
    c_s: f64,
    h_v: f64,
) -> (f64, f64, f64, f64) {
    let t_eq = (c_g * t_g0 + c_s * t_s0) / (c_g + c_s);
    let tau_eq = (c_g * c_s) / (h_v * (c_g + c_s));
    let decay = (-t / tau_eq).exp();
    let t_g = t_eq + (t_g0 - t_eq) * decay;
    let t_s = t_eq + (t_s0 - t_eq) * decay;
    (t_g, t_s, t_eq, tau_eq)
}

/// Classical 1-D steady two-temperature (LTNE) porous-slab throughflow
/// analytical solution with finite solid conduction (Amiri & Vafai 1994,
/// *Int. J. Heat Mass Transf.* 37(6), 939–954; Nield & Bejan 2017,
/// *Convection in Porous Media*, 5th ed., §2.2):
///
/// ```text
///   ṁ'' c_p dT_g/dx     = -h_v (T_g - T_s)
///   -k_{eff,s} d²T_s/dx² = +h_v (T_g - T_s)
/// ```
///
/// on `x ∈ [0, L]` with boundary conditions:
/// - Gas inlet temperature: `T_g(0) = T_in`
/// - Solid front face adiabatic: `T_s'(0) = 0`
/// - Solid back face fixed: `T_s(L) = T_hot`
///
/// Returns `(T_g(x), T_s(x))`.
#[inline]
pub fn steady_ltne_slab_analytic(
    x: f64,
    length: f64,
    t_in: f64,
    t_hot: f64,
    mdot_cp: f64,
    k_eff_s: f64,
    h_v: f64,
) -> (f64, f64) {
    let alpha = h_v / mdot_cp;
    let beta2 = h_v / k_eff_s;
    let disc = (alpha * alpha + 4.0 * beta2).sqrt();
    let r1 = 0.5 * (-alpha + disc);
    let r2 = 0.5 * (-alpha - disc);

    let f1 = 1.0 + r1 / alpha;
    let f2 = 1.0 + r2 / alpha;
    let denom = f1 * (r1 * length).exp() - f2 * (r2 * length).exp();
    let c1 = (t_hot - t_in) / denom;

    let e1 = (r1 * x).exp();
    let e2 = (r2 * x).exp();
    let t_g = t_in + c1 * (e1 - e2);
    let t_s = t_in + c1 * (f1 * e1 - f2 * e2);
    (t_g, t_s)
}

// ─── GRASS sub-App builder & coupling systems ────────────────────────────────

/// Minimum-image displacement vector `xj - xi` respecting periodic `Domain` flags.
#[inline]
fn min_image_disp(xi: [f64; 3], xj: [f64; 3], pflags: [bool; 3], box_size: [f64; 3]) -> [f64; 3] {
    let mut d = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    for a in 0..3 {
        if pflags[a] && box_size[a] > 0.0 {
            d[a] -= box_size[a] * (d[a] / box_size[a]).round();
        }
    }
    d
}

/// Build an in-process PD thermal sub-App wired with `peri_thermal` nonlocal
/// heat conduction (`thermal_heat_rate` + `thermal_integrate`) and interphase
/// heat-source injection (`apply_interphase_heat_source_system`).
///
/// Builds symmetric reference peridynamic bonds within `horizon` (respecting
/// `domain.periodic_flags()`), computes axis-wise `correction_factors` when
/// `thermal_cfg.surface_correction` is enabled, and applies any configured
/// `thermal_cfg.fixed_layers`.
#[allow(clippy::unnecessary_cast)]
pub fn build_peri_thermal_subapp(
    points: &[PeriPoint],
    density: f64,
    dt: f64,
    mut thermal_cfg: ThermalConfig,
    horizon: f64,
    domain: Domain,
) -> App {
    if thermal_cfg.dt.is_none() {
        thermal_cfg.dt = Some(dt);
    }

    let mut app = App::new();
    let mut atoms = Atom::new();
    atoms.dt = dt as Real;
    let registry = AtomDataRegistry::default();
    app.add_resource(atoms);
    app.add_resource(registry);
    soil_core::register_atom_data!(&mut app, PeriAtom::new());
    soil_core::register_atom_data!(&mut app, BondStore::new());
    soil_core::register_atom_data!(&mut app, PeriThermalAtom::new());

    let table = PeriMaterialTable {
        horizon,
        materials: Vec::new(),
    };
    let pflags = domain.periodic_flags();
    let box_size = domain.size;
    app.add_resource(table);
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
    let th_state = PeriThermalState {
        families_initialized: true,
        ..Default::default()
    };
    app.add_resource(th_state);
    app.add_resource(InterphaseHeatTransfer::default());

    // Populate points and thermal columns synchronously before first parent tick.
    {
        let atoms_ptr = app.resource_cell(TypeId::of::<Atom>()).unwrap();
        let reg_ptr = app
            .resource_cell(TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let mut atoms_ref = atoms_ptr.borrow_mut();
        let reg_ref = reg_ptr.borrow();
        let atoms_mut = atoms_ref.downcast_mut::<Atom>().unwrap();
        let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();

        push_peri_points(atoms_mut, reg, points, density);
        let n = points.len();
        let rc = thermal_cfg.volumetric_heat_capacity(density);
        let k0 = thermal_cfg.conductivity_at(thermal_cfg.initial_temperature);

        {
            let pd = reg.expect::<PeriAtom>("build_peri_thermal_subapp");
            let mut th = reg.expect_mut::<PeriThermalAtom>("build_peri_thermal_subapp");
            for i in 0..n {
                th.temperature[i] = thermal_cfg.initial_temperature;
                th.conductivity[i] = k0;
                th.heat_capacity[i] = rc;
                th.heat_source[i] = 0.0;
                th.heat_rate[i] = 0.0;
                th.surface_correction[i] = [1.0, 1.0, 1.0];
                th.eigenstrain[i] = thermal_cfg.eigenstrain;
                th.inelastic_theta[i] = 0.0;
            }
            for layer in &thermal_cfg.fixed_layers {
                layer.apply(&pd.ref_pos[..n], &mut th.temperature[..n]);
            }
        }

        // Build symmetric reference thermal bonds within `horizon` and compute
        // axis-wise surface correction factors.
        if horizon > 0.0 {
            let delta_sq = horizon * horizon;
            let kappa_unit = micro_conductivity(1.0, horizon, thermal_cfg.dim);

            let mut pd = reg.expect_mut::<PeriAtom>("build_peri_thermal_subapp");
            let mut th = reg.expect_mut::<PeriThermalAtom>("build_peri_thermal_subapp");
            let mut bond_store = reg.expect_mut::<BondStore>("build_peri_thermal_subapp");
            while bond_store.bonds.len() < n {
                bond_store.bonds.push(Vec::new());
            }

            let mut geom: Vec<([f64; 3], f64)> = Vec::with_capacity(64);
            for i in 0..n {
                geom.clear();
                let pos_i = pd.ref_pos[i];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let xi = min_image_disp(pos_i, pd.ref_pos[j], pflags, box_size);
                    let r2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2];
                    if r2 > 0.0 && r2 <= delta_sq {
                        let r0 = r2.sqrt();
                        bond_store.bonds[i].push(BondEntry {
                            partner_tag: atoms_mut.tag[j],
                            bond_type: BOND_INTACT,
                            r0,
                        });
                        geom.push((xi, pd.volume[j]));
                    }
                }
                pd.n0[i] = bond_store.bonds[i].len() as f64;
                if thermal_cfg.surface_correction {
                    th.surface_correction[i] = correction_factors(1.0, kappa_unit, &geom);
                }
            }
        }
    }

    app.add_resource(thermal_cfg);
    app.add_update_system(
        apply_interphase_heat_source_system,
        ParticleSimScheduleSet::PreForce,
    );
    app.add_update_system(thermal_heat_rate, ParticleSimScheduleSet::Force);
    app.add_update_system(thermal_integrate, ParticleSimScheduleSet::FinalIntegration);

    app
}

/// Returns `true` if `pos` lies inside any configured [`FixedLayer`].
#[inline]
fn in_any_fixed_layer(pos: [f64; 3], layers: &[FixedLayer]) -> bool {
    layers.iter().any(|l| l.contains(pos))
}

/// Parent `CouplePhase::Export` system: export physical (non-fictitious) PD
/// points (`Atom` + `PeriAtom.volume`) and solid temperatures
/// (`PeriThermalAtom.temperature`) from `PeriNs` to `CfdNs`.
///
/// Points inside `ThermalConfig::fixed_layers` are treated as fictitious
/// Dirichlet boundary points outside the fluid domain and excluded from
/// fluid-solid deposition and interphase heat exchange.
#[allow(clippy::unnecessary_cast)]
pub fn export_peri_points_thermal(
    atoms: MultiRes<Atom, PeriNs>,
    reg: MultiRes<AtomDataRegistry, PeriNs>,
    thermal_cfg: MultiRes<ThermalConfig, PeriNs>,
    mut out_pts: MultiResMut<PeriPointSet, CfdNs>,
    mut out_th: MultiResMut<PeriPointThermal, CfdNs>,
) {
    let n = atoms.nlocal() as usize;
    let peri = reg
        .get::<PeriAtom>()
        .expect("PeriAtom not registered on peri sub-App");
    let th = reg
        .get::<PeriThermalAtom>()
        .expect("PeriThermalAtom not registered on peri sub-App");

    out_pts.points.clear();
    out_th.point_indices.clear();
    out_th.temps.clear();
    out_pts.points.reserve(n);
    out_th.point_indices.reserve(n);
    out_th.temps.reserve(n);

    for i in 0..n {
        if in_any_fixed_layer(peri.ref_pos[i], &thermal_cfg.fixed_layers) {
            continue;
        }
        out_pts.points.push(PeriPoint {
            id: atoms.tag[i] as u64,
            pos: [
                atoms.pos[i][0] as f64,
                atoms.pos[i][1] as f64,
                atoms.pos[i][2] as f64,
            ],
            vel: [
                atoms.vel[i][0] as f64,
                atoms.vel[i][1] as f64,
                atoms.vel[i][2] as f64,
            ],
            volume: peri.volume[i],
        });
        out_th.point_indices.push(i);
        out_th.temps.push(th.temperature[i]);
    }
}

/// CFD sub-App `PreFlux` system: compute conservative interphase heat transfer
/// and deposit `CfdEnergySourceField` at `RkStage::First` of each step.
///
/// Holding `CfdEnergySourceField` constant across the stages of TVD-RK3
/// guarantees that the total energy removed from the gas in one step equals
/// `dt · Σ_p Q̇_{gs,p}` identically, matching the solid's energy gain to
/// machine round-off.
#[allow(clippy::too_many_arguments)]
pub fn compute_heat_exchange_system(
    mesh: Res<UniformMesh>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    solver: Res<SolverState>,
    points: Res<PeriPointSet>,
    point_th: Res<PeriPointThermal>,
    por_cfg: Res<PorosityConfig>,
    heat_cfg: Res<HeatExchangeConfig>,
    mut out_heat: ResMut<InterphaseHeatTransfer>,
    mut out_cfd_source: ResMut<CfdEnergySourceField>,
) {
    if solver.rk_stage != RkStage::First {
        return;
    }
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    compute_interphase_heat_exchange(
        &mesh,
        &state,
        &por,
        &*eos.0,
        &points.points,
        &point_th.temps,
        &point_th.point_indices,
        *por_cfg,
        &heat_cfg.correlation,
        &mut out_heat,
        &mut out_cfd_source,
    );
}

/// CFD sub-App `PostFlux` system: add the deposited volumetric energy source
/// `S_{E,c}` [W/m³] to `CfdState.rhs[c].rho_e` for every local cell.
pub fn cfd_energy_source_system<M: FvMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    source: Res<CfdEnergySourceField>,
) {
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) && c < source.s_e.len() {
            state.rhs[c].rho_e += source.s_e[c];
        }
    }
}

/// Parent `CouplePhase::Import` system: copy [`InterphaseHeatTransfer`] from
/// `CfdNs` to `PeriNs`.
pub fn import_heat_exchange(
    src: MultiRes<InterphaseHeatTransfer, CfdNs>,
    mut dst: MultiResMut<InterphaseHeatTransfer, PeriNs>,
) {
    dst.point_indices.clear();
    dst.point_indices.extend_from_slice(&src.point_indices);
    dst.q_dot_solid.clear();
    dst.q_dot_solid.extend_from_slice(&src.q_dot_solid);
    dst.q_watts.clear();
    dst.q_watts.extend_from_slice(&src.q_watts);
    dst.total_q_watts = src.total_q_watts;
}

/// PD sub-App `PreForce` system: write imported interphase heat sources into
/// `PeriThermalAtom.heat_source` (zeroing any uncoupled / fictitious points).
pub fn apply_interphase_heat_source_system(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    heat: Res<InterphaseHeatTransfer>,
) {
    let nlocal = atoms.nlocal() as usize;
    let mut th = reg.expect_mut::<PeriThermalAtom>("PeriThermalAtom not registered");
    for s in th.heat_source[..nlocal].iter_mut() {
        *s = 0.0;
    }
    for (&idx, &q_dot) in heat.point_indices.iter().zip(heat.q_dot_solid.iter()) {
        if idx < nlocal {
            th.heat_source[idx] = q_dot;
        }
    }
}

/// Assemble a `grass_multi` parent [`App`] for two-temperature (LTNE) coupled
/// PD ↔ CFD simulations with `peri_thermal` solid conduction.
///
/// Four-phase schedule per parent tick:
/// `Export -> TickCfd (cfd_ticks_per_step) -> Import -> TickPeri (peri_ticks_per_step)`.
///
/// Set `cfd_ticks_per_step = 1` when `cfd` uses `EulerIntegrator`, or `3` when
/// `cfd` uses `Rk3Integrator` (so one parent tick completes one full CFD step
/// and one PD thermal step of matching `dt`).
pub fn couple_peri_cfd_thermal(
    mut peri: App,
    mut cfd: App,
    cfg: PorosityConfig,
    correlation: HeatTransferCorrelation,
    cfd_ticks_per_step: usize,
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
    cfd.add_resource(crate::deposit::DepositionStats::default());
    if cfd
        .get_resource_ref::<crate::seam::PorosityRateTracker>()
        .is_none()
    {
        cfd.add_resource(crate::seam::PorosityRateTracker::default());
    }

    cfd.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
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
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(export_peri_points_thermal, CouplePhase::Export);
    parent.add_update_system(
        tick_n_times::<CfdNs>(cfd_ticks_per_step),
        CouplePhase::TickCfd,
    );
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_heat_exchange, CouplePhase::Import);
    parent.add_update_system(
        tick_n_times::<PeriNs>(peri_ticks_per_step),
        CouplePhase::TickPeri,
    );
    parent.prepare();
    parent
}
