//! Volume-averaged Navier–Stokes viscous/conductive flux operator and
//! combined inviscid + diffusive CFL time-step bound for porous-overlap CFD.
//!
//! ## Governing equations
//!
//! For a compressible ideal gas occupying void fraction `ε(x, t) = 1 - φ(x, t)`
//! (`0 < ε ≤ 1`), the volume-averaged viscous stress divergence, shear work,
//! and Fourier heat conduction enter the momentum and total-energy equations as
//!
//! ```text
//!   RHS_mom,visc = ∇ · (f_ε τ)
//!   RHS_eng,visc = ∇ · (f_ε (τ · u - q))
//! ```
//!
//! where `τ` is the Newtonian viscous stress tensor under Stokes' hypothesis,
//! `q = -k ∇T` is the Fourier heat flux with `k = c_p μ / Pr`, and `f_ε` is the
//! symmetric face porosity factor controlled by [`ViscousPorosityScaling`].
//!
//! Because `CfdState.u` stores volume-averaged conserved variables
//! `U_ε = ε U_intr`, every cell is unscaled to its intrinsic state
//! `U_intr = U_ε / ε` before evaluating the equation of state
//! (`eos.cons_to_prim`, `eos.cp_state`, `eos.gamma_state`), so calorically
//! perfect, thermally perfect (`ThermallyPerfectGas`), and real-gas
//! (`EquilibriumAir`) models all evaluate at the true intrinsic density and
//! internal energy. Hot loops reuse flat SoA scratch columns in
//! [`ViscousPorousSoaBuffers`] with zero per-step heap allocations and no `f64`
//! atomics.
//!
//! ## Key properties
//!
//! - **Exact conservation**: each interior face is evaluated from the canonical
//!   `(lo, hi)` cell pair with a symmetric `f_ε(ε_lo, ε_hi)`, so `Σ_c V_c RHS_c`
//!   telescopes bit-identically to the physical boundary fluxes.
//! - **Free-stream preservation**: for any uniform intrinsic state
//!   `(ρ_∞, u_∞, T_∞)` and any spatially varying porosity field `ε(x)` (smooth
//!   or discontinuous), all velocity and temperature differences vanish, so the
//!   viscous/conductive RHS is zero to machine precision.
//! - **Uniform-porosity limit**: at uniform `ε = 1` the operator matches
//!   [`cfd_solver::assemble_viscous_pr`] to machine precision for all scaling
//!   modes; at uniform `ε = ε_0` the `FaceEps` and `InterfaceAware` modes match
//!   `ε_0` times [`cfd_solver::assemble_viscous_pr`].
//! - **Diffusive CFL bound**: [`volume_averaged_cfl_system`] enforces the
//!   combined inviscid + volume-averaged diffusive stability bound, accounting
//!   for the face-to-cell porosity ratio `max_f(f_ε) / ε_c` and (optionally)
//!   point-implicit Darcy–Forchheimer drag and point-implicit LTNE damping in
//!   porous cells, with MPI global minimum reduction when `mpi-routing` is
//!   enabled.
//!
//! ## MPI note
//!
//! Under `--features mpi-routing`, when `grass_mpi::CommResource` is
//! registered, [`volume_averaged_viscous_system`],
//! [`volume_averaged_viscous_cfl_system`], and
//! [`solid_cell_diffusive_precond_system`] halo-exchange owned-cell velocity
//! gradients (and subcell interface geometry `∇ε` / `adj_solid`) across all
//! MPI rank cuts and periodic `local_copies` using reusable flat scratch
//! buffers, and read partition-invariant ghost cell centroids directly from
//! `mesh.cell_centroid`. Normal and tangential velocity derivatives, Fourier
//! heat conduction, discrete conservation, and the global CFL time step are
//! therefore rank-count invariant to machine precision on both uniform and
//! stretched meshes, for both `HaloTopology::FaceOnly` and `Full26` and both
//! `ng = 1` and `ng >= 2`.

use std::marker::PhantomData;

use cfd_eos::{thermal_conductivity_cp, Eos, EosResource, Prandtl, Viscosity};
use cfd_solver::{
    apply_wall_temperature, axis_centre_coords, inviscid_lambda, viscous_face_flux, CflScan,
    RkStage, SolverConfig, SolverState, ViscousCellState, ViscousFaceFlux,
};
use cfd_state::{CfdState, ConsVar, SolidMask, WallFaceTemperatures};
use field_core::{FieldRegistry, MeshScheduleSet, StructuredMesh};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{CommBackend, CommResource, SendRecvOp};

use crate::deposit::PorosityField;
use crate::drag::PermeabilityLaw;
use crate::euler_porous::VolumeAveragedConfig;
use crate::heat::{HeatExchangeConfig, POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL};
use crate::quasi_steady::{QuasiSteadySoaBuffers, HOLD_GAS_DIFFUSION_LIMIT_LABEL};

/// Floor applied to cell void fraction `ε` when computing intrinsic states and
/// porosity ratios in the CFL bound.
const EPS_FLOOR: f64 = 1e-12;

/// Floor applied to intrinsic gas density `ρ` when forming kinematic viscosity
/// and damping rates in the CFL bound.
const RHO_FLOOR: f64 = 1e-30;

/// Face porosity scaling `f_ε(ε_lo, ε_hi)` for the volume-averaged viscous and
/// conductive face fluxes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViscousPorosityScaling {
    /// Arithmetic-mean volume-averaged face porosity
    /// `f_ε = 0.5 * (ε_lo + ε_hi)`, matching the face porosity used in
    /// [`crate::euler_porous::volume_averaged_flux_system`].
    #[default]
    FaceEps,
    /// Parallel-path geometric interface conductance:
    /// `f_ε = ε_min + 2 * (ε_max - ε_min) = 2 * ε_max - ε_min`.
    ///
    /// Across a cell face between porosities `(ε_lo, ε_hi)`, the common
    /// open-pore area `ε_min` conducts across the full cell spacing `h`, while
    /// the exposed fluid–solid step area `|ε_lo - ε_hi|` conducts across the
    /// fluid half-cell `h / 2` to the solid interface at the face. Recovers
    /// `1.0` in pure fluid, `ε` in uniform porous interiors, and
    /// `2 - ε_solid → 2.0` at a sharp impermeable fluid–solid jump.
    InterfaceAware,
    /// Unscaled intrinsic flux (`f_ε = 1.0`) for diagnostic comparison.
    Intrinsic,
}

/// Evaluate the symmetric face porosity factor `f_ε(ε_lo, ε_hi)` for the given
/// [`ViscousPorosityScaling`].
#[inline]
pub fn face_viscous_factor(eps_lo: f64, eps_hi: f64, scaling: ViscousPorosityScaling) -> f64 {
    match scaling {
        ViscousPorosityScaling::FaceEps => 0.5 * (eps_lo + eps_hi),
        ViscousPorosityScaling::InterfaceAware => 2.0 * eps_lo.max(eps_hi) - eps_lo.min(eps_hi),
        ViscousPorosityScaling::Intrinsic => 1.0,
    }
}

/// Configuration resource for [`volume_averaged_viscous_system`] and
/// [`volume_averaged_cfl_system`].
#[derive(Clone, Debug)]
pub struct VolumeAveragedViscousConfig {
    /// Face porosity scaling applied to viscous stress and heat conduction.
    pub scaling: ViscousPorosityScaling,
    /// Optional CFL override for [`volume_averaged_cfl_system`]. When `None`,
    /// uses [`SolverConfig::cfl`] if registered (or `0.4` as a fallback).
    pub cfl: Option<f64>,
    /// Optional permeability law used to subtract the point-implicit
    /// Darcy–Forchheimer momentum damping rate in porous cells from the
    /// explicit momentum-diffusion CFL rate. When `None`, no drag damping
    /// reduction is assumed (conservative explicit bound).
    pub perm_law: Option<PermeabilityLaw>,
    /// When `true` and [`HeatExchangeConfig`] is registered as a resource,
    /// subtracts the point-implicit LTNE volumetric heat-transfer damping rate
    /// in porous cells from the explicit energy-diffusion CFL rate.
    pub include_ltne_damping: bool,
    /// Optional subcell interface diffusive closure `χ_f`. When `Some(closure)`,
    /// [`volume_averaged_viscous_system`] uses [`assemble_volume_averaged_viscous_pr`]
    /// with geometric normal projection and subcell distance reconstruction.
    /// When `None` (default), uses [`Self::scaling`] via [`assemble_volume_averaged_viscous`].
    pub closure: Option<InterfaceDiffusiveClosure>,
    /// Enable diagonal point-implicit viscous/conductive preconditioning inside
    /// solid-dominated cells (`φ >= phi_threshold`, or `ε < 0.5`) and
    /// interface-adjacent gas cells so steady-state runs march at the pure-gas
    /// CFL even when `ε_min << 1`. Leave `false` for time-accurate transient
    /// conservation tests.
    pub enable_solid_cell_precond: bool,
}

impl Default for VolumeAveragedViscousConfig {
    fn default() -> Self {
        Self {
            scaling: ViscousPorosityScaling::FaceEps,
            cfl: None,
            perm_law: None,
            include_ltne_damping: true,
            closure: None,
            enable_solid_cell_precond: false,
        }
    }
}

impl VolumeAveragedViscousConfig {
    /// Create a configuration with the specified face porosity scaling and
    /// conservative default CFL settings.
    pub fn new(scaling: ViscousPorosityScaling) -> Self {
        Self {
            scaling,
            ..Self::default()
        }
    }

    /// Override the CFL number used by [`volume_averaged_cfl_system`].
    pub fn with_cfl(mut self, cfl: f64) -> Self {
        self.cfl = Some(cfl);
        self
    }

    /// Supply a [`PermeabilityLaw`] to credit point-implicit Darcy–Forchheimer
    /// drag damping in porous cells.
    pub fn with_perm_law(mut self, perm_law: PermeabilityLaw) -> Self {
        self.perm_law = Some(perm_law);
        self
    }

    /// Enable or disable crediting point-implicit LTNE heat-transfer damping
    /// (when [`HeatExchangeConfig`] is registered) in porous cells.
    pub fn with_ltne_damping(mut self, enabled: bool) -> Self {
        self.include_ltne_damping = enabled;
        self
    }

    /// Construct a configuration using [`InterfaceDiffusiveClosure`] and
    /// optional solid/interface-cell diffusive preconditioning.
    pub fn with_subcell_closure(
        closure: InterfaceDiffusiveClosure,
        enable_solid_cell_precond: bool,
    ) -> Self {
        Self {
            closure: Some(closure),
            enable_solid_cell_precond,
            ..Self::default()
        }
    }
}

/// Plugin registering [`VolumeAveragedViscousConfig`],
/// [`volume_averaged_cfl_system`] (in `MeshScheduleSet::Setup`), and
/// [`volume_averaged_viscous_system`] (in `MeshScheduleSet::Flux`).
///
/// Add this plugin **after** [`cfd_solver::SolverPlugin`] with
/// `SolverConfig { viscous: false, .. }` so that `cfd_solver`'s non-porous
/// viscous operator is disabled while `volume_averaged_cfl_system` tightens the
/// step computed by `cfl_system` when viscous/conductive diffusion controls the
/// stability limit.
pub struct VolumeAveragedViscousPlugin<M: StructuredMesh = field_core::UniformMesh> {
    /// Configuration for viscous flux scaling/closure and CFL/preconditioning.
    pub config: VolumeAveragedViscousConfig,
    /// Whether to install the diffusive CFL system. Defaults to `true`.
    pub install_cfl: bool,
    _marker: PhantomData<M>,
}

impl<M: StructuredMesh> Default for VolumeAveragedViscousPlugin<M> {
    fn default() -> Self {
        Self::new(VolumeAveragedViscousConfig::default())
    }
}

impl<M: StructuredMesh> VolumeAveragedViscousPlugin<M> {
    /// Construct the plugin with an explicit [`VolumeAveragedViscousConfig`].
    pub fn new(config: VolumeAveragedViscousConfig) -> Self {
        Self {
            config,
            install_cfl: true,
            _marker: PhantomData,
        }
    }

    /// Control whether the diffusive CFL system is installed.
    pub fn with_cfl(mut self, install_cfl: bool) -> Self {
        self.install_cfl = install_cfl;
        self
    }

    /// Construct with arithmetic-mean [`ViscousPorosityScaling::FaceEps`].
    pub fn face_eps() -> Self {
        Self::new(VolumeAveragedViscousConfig::new(
            ViscousPorosityScaling::FaceEps,
        ))
    }

    /// Construct with parallel-path [`ViscousPorosityScaling::InterfaceAware`].
    pub fn interface_aware() -> Self {
        Self::new(VolumeAveragedViscousConfig::new(
            ViscousPorosityScaling::InterfaceAware,
        ))
    }
}

/// Persistent flat Structure-of-Arrays (SoA) scratch columns reused across
/// calls to [`volume_averaged_viscous_system`],
/// [`volume_averaged_viscous_cfl_system`], and
/// [`solid_cell_diffusive_precond_system`] with zero per-step heap allocations
/// and no `f64` atomics.
#[derive(Clone, Debug, Default)]
pub struct ViscousPorousSoaBuffers {
    vel_u: Vec<f64>,
    vel_v: Vec<f64>,
    vel_w: Vec<f64>,
    temp: Vec<f64>,
    mu: Vec<f64>,
    kappa: Vec<f64>,
    grad_ux: Vec<f64>,
    grad_uy: Vec<f64>,
    grad_uz: Vec<f64>,
    grad_vx: Vec<f64>,
    grad_vy: Vec<f64>,
    grad_vz: Vec<f64>,
    grad_wx: Vec<f64>,
    grad_wy: Vec<f64>,
    grad_wz: Vec<f64>,
    has_grad: Vec<u8>,
    pub(crate) adj_solid: Vec<u8>,
    grad_eps_x: Vec<f64>,
    grad_eps_y: Vec<f64>,
    grad_eps_z: Vec<f64>,
    coord_x: Vec<f64>,
    coord_y: Vec<f64>,
    coord_z: Vec<f64>,
    /// Largest stable step of viscosity and conduction \[s\] per cell, from [`volume_averaged_viscous_cfl_system`].
    diffusion_dt: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_send_buf: Vec<f64>,
    #[cfg(feature = "mpi-routing")]
    halo_recv_buf: Vec<f64>,
    /// Recycled per-link `SendRecvOp` list for the MPI halo exchanges (only
    /// its capacity persists, so the batch allocates nothing once warmed).
    #[cfg(feature = "mpi-routing")]
    halo_ops: crate::mpi_util::SendRecvOpsStore,
}

impl ViscousPorousSoaBuffers {
    /// Ensure all SoA columns match the current mesh dimensions (allocates only
    /// on first use or mesh resize).
    pub fn ensure_size(&mut self, n_tot: usize, nx_tot: usize, ny_tot: usize, nz_tot: usize) {
        if self.vel_u.len() != n_tot {
            self.vel_u.resize(n_tot, 0.0);
            self.vel_v.resize(n_tot, 0.0);
            self.vel_w.resize(n_tot, 0.0);
            self.temp.resize(n_tot, 0.0);
            self.mu.resize(n_tot, 0.0);
            self.kappa.resize(n_tot, 0.0);
            self.grad_ux.resize(n_tot, 0.0);
            self.grad_uy.resize(n_tot, 0.0);
            self.grad_uz.resize(n_tot, 0.0);
            self.grad_vx.resize(n_tot, 0.0);
            self.grad_vy.resize(n_tot, 0.0);
            self.grad_vz.resize(n_tot, 0.0);
            self.grad_wx.resize(n_tot, 0.0);
            self.grad_wy.resize(n_tot, 0.0);
            self.grad_wz.resize(n_tot, 0.0);
            self.has_grad.resize(n_tot, 0);
            self.adj_solid.resize(n_tot, 0);
            self.grad_eps_x.resize(n_tot, 0.0);
            self.grad_eps_y.resize(n_tot, 0.0);
            self.grad_eps_z.resize(n_tot, 0.0);
        }
        if self.coord_x.len() != nx_tot {
            self.coord_x.resize(nx_tot, 0.0);
        }
        if self.coord_y.len() != ny_tot {
            self.coord_y.resize(ny_tot, 0.0);
        }
        if self.coord_z.len() != nz_tot {
            self.coord_z.resize(nz_tot, 0.0);
        }
    }

    /// Populate per-axis cell-centre coordinates (owned + ghost) in place from
    /// `mesh.cell_centroid`, preserving partition-invariant ghost coordinates
    /// across MPI subdomain cuts on both uniform and stretched meshes.
    fn populate_axis_coords<M: StructuredMesh>(&mut self, mesh: &M) {
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let nx_tot = ni + 2 * ng;
        let ny_tot = nj + 2 * ng;
        let nz_tot = nk + 2 * ng;
        self.ensure_size(mesh.n_cells_total(), nx_tot, ny_tot, nz_tot);

        for (ir, cx) in self.coord_x.iter_mut().enumerate().take(nx_tot) {
            *cx = mesh.cell_centroid(mesh.idx_raw(ir, ng, ng))[0];
        }
        for (jr, cy) in self.coord_y.iter_mut().enumerate().take(ny_tot) {
            *cy = mesh.cell_centroid(mesh.idx_raw(ng, jr, ng))[1];
        }
        for (kr, cz) in self.coord_z.iter_mut().enumerate().take(nz_tot) {
            *cz = mesh.cell_centroid(mesh.idx_raw(ng, ng, kr))[2];
        }
    }

    /// Halo-exchange owned-cell centred velocity gradients (`grad_{u,v,w}{x,y,z}`)
    /// and `has_grad` across periodic local copies and (under `mpi-routing`)
    /// MPI rank-cut halo links using reusable flat scratch buffers.
    pub(crate) fn exchange_velocity_gradients<M: StructuredMesh>(
        &mut self,
        mesh: &M,
        #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
    ) {
        let plan = mesh.halo_plan();
        for copy in &plan.local_copies {
            for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
                self.grad_ux[dst] = self.grad_ux[src];
                self.grad_uy[dst] = self.grad_uy[src];
                self.grad_uz[dst] = self.grad_uz[src];
                self.grad_vx[dst] = self.grad_vx[src];
                self.grad_vy[dst] = self.grad_vy[src];
                self.grad_vz[dst] = self.grad_vz[src];
                self.grad_wx[dst] = self.grad_wx[src];
                self.grad_wy[dst] = self.grad_wy[src];
                self.grad_wz[dst] = self.grad_wz[src];
                self.has_grad[dst] = self.has_grad[src];
            }
        }
        #[cfg(feature = "mpi-routing")]
        if let Some(comm) = comm {
            if !plan.is_serial() && !plan.links.is_empty() {
                const STRIDE: usize = 10;
                let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
                let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
                self.halo_send_buf.resize(total_send * STRIDE, 0.0);
                self.halo_recv_buf.resize(total_recv * STRIDE, 0.0);
                let mut cursor = 0usize;
                for link in &plan.links {
                    for &c in &link.send_cells {
                        self.halo_send_buf[cursor] = self.grad_ux[c];
                        self.halo_send_buf[cursor + 1] = self.grad_uy[c];
                        self.halo_send_buf[cursor + 2] = self.grad_uz[c];
                        self.halo_send_buf[cursor + 3] = self.grad_vx[c];
                        self.halo_send_buf[cursor + 4] = self.grad_vy[c];
                        self.halo_send_buf[cursor + 5] = self.grad_vz[c];
                        self.halo_send_buf[cursor + 6] = self.grad_wx[c];
                        self.halo_send_buf[cursor + 7] = self.grad_wy[c];
                        self.halo_send_buf[cursor + 8] = self.grad_wz[c];
                        self.halo_send_buf[cursor + 9] = f64::from(self.has_grad[c]);
                        cursor += STRIDE;
                    }
                }
                {
                    let mut ops: Vec<SendRecvOp<'_>> = self.halo_ops.take();
                    let mut send_rest = self.halo_send_buf.as_slice();
                    let mut recv_rest = self.halo_recv_buf.as_mut_slice();
                    for link in &plan.links {
                        let s_len = link.send_cells.len() * STRIDE;
                        let r_len = link.recv_cells.len() * STRIDE;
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
                    self.halo_ops.restore(ops);
                }
                let mut rcursor = 0usize;
                for link in &plan.links {
                    for &c in &link.recv_cells {
                        self.grad_ux[c] = self.halo_recv_buf[rcursor];
                        self.grad_uy[c] = self.halo_recv_buf[rcursor + 1];
                        self.grad_uz[c] = self.halo_recv_buf[rcursor + 2];
                        self.grad_vx[c] = self.halo_recv_buf[rcursor + 3];
                        self.grad_vy[c] = self.halo_recv_buf[rcursor + 4];
                        self.grad_vz[c] = self.halo_recv_buf[rcursor + 5];
                        self.grad_wx[c] = self.halo_recv_buf[rcursor + 6];
                        self.grad_wy[c] = self.halo_recv_buf[rcursor + 7];
                        self.grad_wz[c] = self.halo_recv_buf[rcursor + 8];
                        self.has_grad[c] = u8::from(self.halo_recv_buf[rcursor + 9] > 0.5);
                        rcursor += STRIDE;
                    }
                }
            }
        }
    }

    /// Halo-exchange owned-cell `grad_eps_{x,y,z}` and `adj_solid` across
    /// periodic local copies and (under `mpi-routing`) MPI rank-cut halo links
    /// using reusable flat scratch buffers.
    pub(crate) fn exchange_interface_geometry<M: StructuredMesh>(
        &mut self,
        mesh: &M,
        #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
    ) {
        let plan = mesh.halo_plan();
        for copy in &plan.local_copies {
            for (&src, &dst) in copy.src_cells.iter().zip(copy.dst_cells.iter()) {
                self.grad_eps_x[dst] = self.grad_eps_x[src];
                self.grad_eps_y[dst] = self.grad_eps_y[src];
                self.grad_eps_z[dst] = self.grad_eps_z[src];
                self.adj_solid[dst] = self.adj_solid[src];
            }
        }
        #[cfg(feature = "mpi-routing")]
        if let Some(comm) = comm {
            if !plan.is_serial() && !plan.links.is_empty() {
                const STRIDE: usize = 4;
                let total_send: usize = plan.links.iter().map(|l| l.send_cells.len()).sum();
                let total_recv: usize = plan.links.iter().map(|l| l.recv_cells.len()).sum();
                self.halo_send_buf.resize(total_send * STRIDE, 0.0);
                self.halo_recv_buf.resize(total_recv * STRIDE, 0.0);
                let mut cursor = 0usize;
                for link in &plan.links {
                    for &c in &link.send_cells {
                        self.halo_send_buf[cursor] = self.grad_eps_x[c];
                        self.halo_send_buf[cursor + 1] = self.grad_eps_y[c];
                        self.halo_send_buf[cursor + 2] = self.grad_eps_z[c];
                        self.halo_send_buf[cursor + 3] = f64::from(self.adj_solid[c]);
                        cursor += STRIDE;
                    }
                }
                {
                    let mut ops: Vec<SendRecvOp<'_>> = self.halo_ops.take();
                    let mut send_rest = self.halo_send_buf.as_slice();
                    let mut recv_rest = self.halo_recv_buf.as_mut_slice();
                    for link in &plan.links {
                        let s_len = link.send_cells.len() * STRIDE;
                        let r_len = link.recv_cells.len() * STRIDE;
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
                    self.halo_ops.restore(ops);
                }
                let mut rcursor = 0usize;
                for link in &plan.links {
                    for &c in &link.recv_cells {
                        self.grad_eps_x[c] = self.halo_recv_buf[rcursor];
                        self.grad_eps_y[c] = self.halo_recv_buf[rcursor + 1];
                        self.grad_eps_z[c] = self.halo_recv_buf[rcursor + 2];
                        self.adj_solid[c] = u8::from(self.halo_recv_buf[rcursor + 3] > 0.5);
                        rcursor += STRIDE;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn axis_coord(&self, axis: usize) -> &[f64] {
        match axis {
            0 => &self.coord_x,
            1 => &self.coord_y,
            _ => &self.coord_z,
        }
    }

    /// Populate intrinsic primitives, transport coefficients, and interior
    /// centred velocity gradients in place with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn populate_cell_states<M: StructuredMesh, E: Eos + ?Sized>(
        &mut self,
        mesh: &M,
        u: &[ConsVar],
        por: &PorosityField,
        eos: &E,
        visc: &Viscosity,
        pr: Prandtl,
        solid_thresh: Option<f64>,
    ) {
        self.populate_axis_coords(mesh);
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let n_tot = mesh.n_cells_total();

        for (c, uc) in u.iter().enumerate().take(n_tot) {
            let eps = por.eps[c].max(EPS_FLOOR);
            let u_intr = *uc * (1.0 / eps);
            let p = eos.cons_to_prim(&u_intr);
            let t = p.t.max(1e-6);
            let mu = visc.mu(t);
            let cp = eos.cp_state(&u_intr);
            self.vel_u[c] = p.u;
            self.vel_v[c] = p.v;
            self.vel_w[c] = p.w;
            self.temp[c] = t;
            self.mu[c] = mu;
            self.kappa[c] = thermal_conductivity_cp(mu, cp, pr);
            self.has_grad[c] = 0;
        }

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
                    let cmx = mesh.idx_raw(raw[0] - 1, raw[1], raw[2]);
                    let cpx = mesh.idx_raw(raw[0] + 1, raw[1], raw[2]);
                    let cmy = mesh.idx_raw(raw[0], raw[1] - 1, raw[2]);
                    let cpy = mesh.idx_raw(raw[0], raw[1] + 1, raw[2]);
                    let cmz = mesh.idx_raw(raw[0], raw[1], raw[2] - 1);
                    let cpz = mesh.idx_raw(raw[0], raw[1], raw[2] + 1);
                    let inv_sx = 1.0 / (self.coord_x[raw[0] + 1] - self.coord_x[raw[0] - 1]);
                    let inv_sy = 1.0 / (self.coord_y[raw[1] + 1] - self.coord_y[raw[1] - 1]);
                    let inv_sz = 1.0 / (self.coord_z[raw[2] + 1] - self.coord_z[raw[2] - 1]);

                    self.grad_ux[c] = (self.vel_u[cpx] - self.vel_u[cmx]) * inv_sx;
                    self.grad_uy[c] = (self.vel_u[cpy] - self.vel_u[cmy]) * inv_sy;
                    self.grad_uz[c] = (self.vel_u[cpz] - self.vel_u[cmz]) * inv_sz;
                    self.grad_vx[c] = (self.vel_v[cpx] - self.vel_v[cmx]) * inv_sx;
                    self.grad_vy[c] = (self.vel_v[cpy] - self.vel_v[cmy]) * inv_sy;
                    self.grad_vz[c] = (self.vel_v[cpz] - self.vel_v[cmz]) * inv_sz;
                    self.grad_wx[c] = (self.vel_w[cpx] - self.vel_w[cmx]) * inv_sx;
                    self.grad_wy[c] = (self.vel_w[cpy] - self.vel_w[cmy]) * inv_sy;
                    self.grad_wz[c] = (self.vel_w[cpz] - self.vel_w[cmz]) * inv_sz;
                    self.has_grad[c] = 1;
                }
            }
        }
    }

    /// Populate `adj_solid` and `grad_eps_{x,y,z}` on owned cells + 1st ghost
    /// ring (when `ng >= 2`) in place with zero heap allocations.
    pub(crate) fn populate_interface_geometry<M: StructuredMesh>(
        &mut self,
        mesh: &M,
        por: &PorosityField,
        closure: InterfaceDiffusiveClosure,
    ) {
        self.adj_solid.fill(0);
        let Some(th) = closure.phi_threshold() else {
            return;
        };
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let pad = usize::from(ng >= 2);
        for kr in (ng - pad)..(ng + nk + pad) {
            let inv_sz = 1.0 / (self.coord_z[kr + 1] - self.coord_z[kr - 1]);
            for jr in (ng - pad)..(ng + nj + pad) {
                let inv_sy = 1.0 / (self.coord_y[jr + 1] - self.coord_y[jr - 1]);
                for ir in (ng - pad)..(ng + ni + pad) {
                    let inv_sx = 1.0 / (self.coord_x[ir + 1] - self.coord_x[ir - 1]);
                    let c = mesh.idx_raw(ir, jr, kr);
                    let cmx = mesh.idx_raw(ir - 1, jr, kr);
                    let cpx = mesh.idx_raw(ir + 1, jr, kr);
                    let cmy = mesh.idx_raw(ir, jr - 1, kr);
                    let cpy = mesh.idx_raw(ir, jr + 1, kr);
                    let cmz = mesh.idx_raw(ir, jr, kr - 1);
                    let cpz = mesh.idx_raw(ir, jr, kr + 1);

                    self.grad_eps_x[c] = (por.eps[cpx] - por.eps[cmx]) * inv_sx;
                    self.grad_eps_y[c] = (por.eps[cpy] - por.eps[cmy]) * inv_sy;
                    self.grad_eps_z[c] = (por.eps[cpz] - por.eps[cmz]) * inv_sz;

                    if 1.0 - por.eps[c] < th
                        && (1.0 - por.eps[cmx] >= th
                            || 1.0 - por.eps[cpx] >= th
                            || 1.0 - por.eps[cmy] >= th
                            || 1.0 - por.eps[cpy] >= th
                            || 1.0 - por.eps[cmz] >= th
                            || 1.0 - por.eps[cpz] >= th)
                    {
                        self.adj_solid[c] = 1;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn cell_state(&self, c: usize) -> ViscousCellState {
        let has_grad = self.has_grad[c] != 0;
        let grad = if has_grad {
            [
                [self.grad_ux[c], self.grad_uy[c], self.grad_uz[c]],
                [self.grad_vx[c], self.grad_vy[c], self.grad_vz[c]],
                [self.grad_wx[c], self.grad_wy[c], self.grad_wz[c]],
            ]
        } else {
            [[0.0; 3]; 3]
        };
        ViscousCellState {
            vel: [self.vel_u[c], self.vel_v[c], self.vel_w[c]],
            t: self.temp[c],
            mu: self.mu[c],
            kappa: self.kappa[c],
            grad,
            has_grad,
        }
    }

    #[inline]
    pub(crate) fn face_normal_proj(&self, c_lo: usize, c_hi: usize, axis: usize) -> f64 {
        let gx = (0.5 * (self.grad_eps_x[c_lo] + self.grad_eps_x[c_hi])).abs();
        let gy = (0.5 * (self.grad_eps_y[c_lo] + self.grad_eps_y[c_hi])).abs();
        let gz = (0.5 * (self.grad_eps_z[c_lo] + self.grad_eps_z[c_hi])).abs();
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
}

impl<M: StructuredMesh> Plugin for VolumeAveragedViscousPlugin<M> {
    fn build(&self, app: &mut App) {
        app.add_resource(self.config.clone());
        app.add_resource(ViscousPorousSoaBuffers::default());
        app.add_update_system(volume_averaged_viscous_system::<M>, MeshScheduleSet::Flux);
        if self.config.closure.is_some() {
            if self.install_cfl {
                app.add_update_system(
                    volume_averaged_viscous_cfl_system::<M>,
                    MeshScheduleSet::PreHalo,
                );
                app.add_update_system(
                    limit_preconditioned_interfaces_system.before(HOLD_GAS_DIFFUSION_LIMIT_LABEL),
                    MeshScheduleSet::PreFlux,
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
        } else if self.install_cfl {
            add_volume_averaged_cfl::<M>(app);
        }
    }
}

/// Molecular viscosity and conductivity of the gas at the temperature of a wall.
pub(crate) fn wall_transport<E: Eos + ?Sized>(
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    t_wall: f64,
) -> (f64, f64) {
    let mu = visc.mu(t_wall);
    (mu, thermal_conductivity_cp(mu, eos.cp(t_wall), pr))
}

#[allow(clippy::too_many_arguments)]
fn assemble_volume_averaged_viscous_core<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
    bufs: &mut ViscousPorousSoaBuffers,
    walls: Option<&WallFaceTemperatures>,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    bufs.populate_cell_states(mesh, &state.u, por, eos, visc, pr, None);
    bufs.exchange_velocity_gradients(
        mesh,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    let dims = mesh.dims();
    let [ni, nj, nk] = dims;
    let ng = mesh.n_ghost();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let sc = bufs.cell_state(c);
                let eps_c = por.eps[c];
                let mut d = ConsVar::ZERO;

                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);

                    let r = raw[axis];
                    let coord = bufs.axis_coord(axis);
                    let h_lo = coord[r] - coord[r - 1];
                    let h_hi = coord[r + 1] - coord[r];
                    let mut s_lo = bufs.cell_state(c_lo);
                    let mut s_hi = bufs.cell_state(c_hi);
                    let width = mesh.spacing(axis, interior[axis]);
                    if interior[axis] == 0 {
                        if let Some(tw) = walls.and_then(|w| w.get(c, c_lo, &state.u[c_lo])) {
                            let transport = wall_transport(eos, visc, pr, tw);
                            apply_wall_temperature(&mut s_lo, sc.t, tw, h_lo, width, transport);
                        }
                    }
                    if interior[axis] + 1 == dims[axis] {
                        if let Some(tw) = walls.and_then(|w| w.get(c, c_hi, &state.u[c_hi])) {
                            let transport = wall_transport(eos, visc, pr, tw);
                            apply_wall_temperature(&mut s_hi, sc.t, tw, h_hi, width, transport);
                        }
                    }
                    let f_lo = viscous_face_flux(axis, &s_lo, &sc, h_lo);
                    let f_hi = viscous_face_flux(axis, &sc, &s_hi, h_hi);

                    let ef_lo = face_viscous_factor(por.eps[c_lo], eps_c, scaling);
                    let ef_hi = face_viscous_factor(eps_c, por.eps[c_hi], scaling);

                    let inv_w = 1.0 / width;
                    d.rho_u += (ef_hi * f_hi.stress[0] - ef_lo * f_lo.stress[0]) * inv_w;
                    d.rho_v += (ef_hi * f_hi.stress[1] - ef_lo * f_lo.stress[1]) * inv_w;
                    d.rho_w += (ef_hi * f_hi.stress[2] - ef_lo * f_lo.stress[2]) * inv_w;
                    d.rho_e += (ef_hi * f_hi.energy - ef_lo * f_lo.energy) * inv_w;
                }

                state.rhs[c] += d;
            }
        }
    }
}

/// Allocation-free SoA core of [`assemble_volume_averaged_viscous`]: accumulate
/// conservative volume-averaged viscous stress divergence, shear work, and
/// Fourier heat conduction (`∇·(f_ε τ)`, `∇·(f_ε (τ·u - q))`) into `state.rhs`
/// across all three coordinate axes of a [`StructuredMesh`] for any [`Eos`].
#[allow(clippy::too_many_arguments)]
pub fn assemble_volume_averaged_viscous_with_buffers<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
    bufs: &mut ViscousPorousSoaBuffers,
) {
    assemble_volume_averaged_viscous_core(
        mesh,
        state,
        por,
        eos,
        visc,
        pr,
        scaling,
        bufs,
        None,
        #[cfg(feature = "mpi-routing")]
        None,
    );
}

/// Plain-reference core of [`volume_averaged_viscous_system`]: accumulate
/// conservative volume-averaged viscous stress divergence, shear work, and
/// Fourier heat conduction (`∇·(f_ε τ)`, `∇·(f_ε (τ·u - q))`) into `state.rhs`
/// across all three coordinate axes of a [`StructuredMesh`] for any [`Eos`].
pub fn assemble_volume_averaged_viscous<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    scaling: ViscousPorosityScaling,
) {
    let mut bufs = ViscousPorousSoaBuffers::default();
    assemble_volume_averaged_viscous_with_buffers(
        mesh, state, por, eos, visc, pr, scaling, &mut bufs,
    );
}

/// `MeshScheduleSet::Flux` system: adds conservative volume-averaged viscous
/// stress divergence, shear work, and Fourier heat conduction
/// (`∇·(f_ε τ)`, `∇·(f_ε (τ·u - q))`) to `CfdState.rhs`.
///
/// Reads [`PorosityField`] and [`CfdState`] from [`FieldRegistry`], equation of
/// state from [`EosResource`], transport properties from [`Viscosity`] and
/// optional [`Prandtl`] (defaulting to [`Prandtl::AIR`]), and scaling/closure
/// mode from [`VolumeAveragedViscousConfig`]. Reuses [`ViscousPorousSoaBuffers`]
/// when registered (allocation-free hot loop).
///
/// The flux at a wall with a temperature in [`WallFaceTemperatures`] follows from that
/// temperature instead of the ghost cell.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_viscous_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    vcfg: Res<VolumeAveragedViscousConfig>,
    mut bufs: Option<ResMut<ViscousPorousSoaBuffers>>,
    mut walls: Option<ResMut<WallFaceTemperatures>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    if let Some(walls) = walls.as_deref_mut() {
        walls.apply(&state.u);
    }
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let eos_ref: &dyn Eos = eos.0.as_ref();
    #[cfg(feature = "mpi-routing")]
    let comm_ref = comm.as_deref().map(|c| c.0.as_ref());
    let mut local_bufs;
    let b: &mut ViscousPorousSoaBuffers = match bufs.as_deref_mut() {
        Some(b) => b,
        None => {
            local_bufs = ViscousPorousSoaBuffers::default();
            &mut local_bufs
        }
    };
    if let Some(closure) = vcfg.closure {
        assemble_volume_averaged_viscous_pr_core(
            &*mesh,
            &mut state,
            &por,
            eos_ref,
            &visc,
            pr,
            closure,
            b,
            walls.as_deref(),
            #[cfg(feature = "mpi-routing")]
            comm_ref,
        );
    } else {
        assemble_volume_averaged_viscous_core(
            &*mesh,
            &mut state,
            &por,
            eos_ref,
            &visc,
            pr,
            vcfg.scaling,
            b,
            walls.as_deref(),
            #[cfg(feature = "mpi-routing")]
            comm_ref,
        );
    }
}

/// Compute the local maximum combined inviscid + volume-averaged diffusive
/// stability rate `λ_max` \[1/s\] over all owned cells of `mesh`.
///
/// For each owned cell `c` with intrinsic state `U_intr = U_ε / ε_c`, cell
/// spacings `h = [dx, dy, dz]`, kinematic viscosity `ν = μ(T) / ρ`, and
/// worst-case face-to-cell porosity ratio
/// `r_ε = max_{f ∈ ∂c} f_ε(ε_c, ε_nbr) / ε_c`:
///
/// ```text
///   λ_inv      = inviscid_lambda(u, a, h)
///   inv_h2     = 2 * (1/dx² + 1/dy² + 1/dz²)
///   λ_mom_diff = max(0, (4/3) ν r_ε inv_h2 - λ_drag)
///   λ_eng_diff = max(0, (γ/Pr) ν r_ε inv_h2 - λ_ltne)
///   λ(c)       = λ_inv + max(λ_mom_diff, λ_eng_diff)
/// ```
///
/// where `λ_drag = ε_c μ K⁻¹ / ρ` (when `vcfg.perm_law` is `Some` and
/// `φ_c > 1e-12`) and `λ_ltne = h_v / (ε_c ρ c_v)` (when
/// `vcfg.include_ltne_damping` is `true`, `heat_cfg` is `Some`, and
/// `φ_c > 1e-12`). At uniform `ε = 1` with no porous damping, this equals
/// `inviscid_lambda + cfd_solver::diffusive_lambda` identically.
///
/// Returns NaN if any owned cell has a non-positive density or sound speed, or a non-finite rate.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_cfl_lambda_max<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    vcfg: &VolumeAveragedViscousConfig,
    heat_cfg: Option<&HeatExchangeConfig>,
) -> f64 {
    let mut lambda_max = 0.0_f64;
    let mut usable = true;
    for_each_volume_averaged_cfl_rate(
        mesh,
        state,
        por,
        eos,
        visc,
        pr,
        vcfg,
        heat_cfg,
        |_, _, _, lam, _| {
            usable &= lam.is_finite();
            lambda_max = lambda_max.max(lam);
        },
    );
    if usable {
        lambda_max
    } else {
        f64::NAN
    }
}

/// Larger of zero and `x`, keeping NaN.
#[inline]
fn positive_part(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        x
    }
}

/// Call `visit(cell, intrinsic state, sound speed, rate, diffusive rate)` for every owned cell, with NaN rates for an
/// unusable state. The first rate contains the second.
#[allow(clippy::too_many_arguments)]
fn for_each_volume_averaged_cfl_rate<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    vcfg: &VolumeAveragedViscousConfig,
    heat_cfg: Option<&HeatExchangeConfig>,
    mut visit: impl FnMut(usize, &ConsVar, f64, f64, f64),
) {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    let eps_at = |idx: usize| -> f64 { por.eps.get(idx).copied().unwrap_or(1.0) };

    for k in 0..nk {
        let kr = k + ng;
        let dz = mesh.spacing(2, k);
        for j in 0..nj {
            let jr = j + ng;
            let dy = mesh.spacing(1, j);
            for i in 0..ni {
                let ir = i + ng;
                let dx = mesh.spacing(0, i);
                let c = mesh.idx_raw(ir, jr, kr);
                let eps_c = eps_at(c).max(EPS_FLOOR);
                let phi_c = (1.0 - eps_c).max(0.0);
                let u_intr = state.u[c] * (1.0 / eps_c);
                let vel = u_intr.velocity();
                let a = eos.sound_speed(&u_intr);
                if !(u_intr.rho > 0.0 && a > 0.0) {
                    visit(c, &u_intr, a, f64::NAN, f64::NAN);
                    continue;
                }
                let h = [dx, dy, dz];
                let lam_inv = inviscid_lambda(vel, a, h);

                let prim = eos.cons_to_prim(&u_intr);
                let rho_safe = prim.rho.max(RHO_FLOOR);
                let mu = visc.mu(prim.t.max(1e-6));
                let nu_intr = mu / rho_safe;
                let gamma_c = eos.gamma_state(&u_intr).clamp(1.01, 3.0);
                let cp_c = eos.cp_state(&u_intr);

                let f_xm = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir - 1, jr, kr)), vcfg.scaling);
                let f_xp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir + 1, jr, kr)), vcfg.scaling);
                let f_ym = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr - 1, kr)), vcfg.scaling);
                let f_yp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr + 1, kr)), vcfg.scaling);
                let f_zm = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr, kr - 1)), vcfg.scaling);
                let f_zp = face_viscous_factor(eps_c, eps_at(mesh.idx_raw(ir, jr, kr + 1)), vcfg.scaling);
                let f_max = f_xm.max(f_xp).max(f_ym).max(f_yp).max(f_zm).max(f_zp);
                let eps_ratio = f_max / eps_c;

                let inv_h2 = 2.0 * (1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz));

                let lam_drag = if phi_c > EPS_FLOOR {
                    if let Some(ref perm_law) = vcfg.perm_law {
                        let (inv_k, _) = perm_law.inv_k_and_beta_f(eps_c);
                        eps_c * mu * inv_k / rho_safe
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let lam_ltne = if phi_c > EPS_FLOOR && vcfg.include_ltne_damping {
                    if let Some(hcfg) = heat_cfg {
                        let speed =
                            (prim.u * prim.u + prim.v * prim.v + prim.w * prim.w).sqrt();
                        let h_v = hcfg
                            .correlation
                            .bulk_hv_state(prim.rho, speed, eps_c, prim.t, cp_c);
                        let cv_tan = crate::heat::tangent_cv_state(eos, &u_intr);
                        h_v / (eps_c * rho_safe * cv_tan)
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                let lam_mom_diff =
                    positive_part((4.0 / 3.0) * nu_intr * eps_ratio * inv_h2 - lam_drag);
                let lam_eng_diff =
                    positive_part((gamma_c / pr.0) * nu_intr * eps_ratio * inv_h2 - lam_ltne);
                let lam_diff = if lam_mom_diff > lam_eng_diff || lam_mom_diff.is_nan() {
                    lam_mom_diff
                } else {
                    lam_eng_diff
                };
                visit(c, &u_intr, a, lam_inv + lam_diff, lam_diff);
            }
        }
    }
}

/// Set `solver.dt` from `scan` over all ranks of `comm`, or on this rank alone without one.
pub(crate) fn set_time_step_from_scan(
    scan: CflScan,
    cfl: f64,
    eos: &dyn Eos,
    comm: Option<&dyn soil_core::CommBackend>,
    solver: &mut SolverState,
) {
    let serial = soil_core::SingleProcessComm::new();
    scan.set_time_step(cfl, eos, comm.unwrap_or(&serial), solver);
}

/// `MeshScheduleSet::Setup` system (run after [`cfd_solver::cfl_system`]):
/// enforces the combined inviscid + volume-averaged diffusive CFL time step,
/// tightening `SolverState::dt` whenever the viscous/conductive bound is more
/// restrictive than the existing `dt` (and respecting `SolverConfig::fixed_dt`).
///
/// Under `--features mpi-routing`, performs an `all_reduce_min_f64` across all
/// ranks via `grass_mpi::CommResource` so every rank steps with the identical
/// global time step.
///
/// # Panics
/// On every rank, if an owned fluid cell has a non-finite or non-positive state,
/// unless `cfd_solver::record_unusable_states` was called.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Option<Res<SolverConfig>>,
    vcfg: Res<VolumeAveragedViscousConfig>,
    heat_cfg: Option<Res<HeatExchangeConfig>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut sstate: ResMut<SolverState>,
) {
    if sstate.rk_stage != RkStage::First {
        return;
    }
    if let Some(cfg) = solver_cfg.as_deref() {
        if cfg.fixed_dt.is_some() {
            return;
        }
    }

    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let cfl = vcfg
        .cfl
        .or_else(|| solver_cfg.as_deref().map(|c| c.cfl))
        .unwrap_or(0.4);

    let mask = reg.get::<SolidMask>();
    let mut scan = CflScan::default();
    for_each_volume_averaged_cfl_rate(
        &*mesh,
        &state,
        &por,
        eos.0.as_ref(),
        &visc,
        pr,
        &vcfg,
        heat_cfg.as_deref(),
        |c, u_intr, a, lam, _| {
            let solid = mask.as_ref().is_some_and(|m| m.solid[c]);
            scan.add(u_intr, a, lam, solid, || mesh.cell_centroid(c));
        },
    );

    let previous = sstate.dt;
    #[cfg(feature = "mpi-routing")]
    let comm_ref = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm_ref = None;
    set_time_step_from_scan(scan, cfl, eos.0.as_ref(), comm_ref, &mut sstate);
    if previous > 0.0 {
        sstate.dt = sstate.dt.min(previous);
    }
}


/// Registers [`volume_averaged_cfl_system`] and hands its viscous and conductive part to preconditioned steps.
pub(crate) fn add_volume_averaged_cfl<M: StructuredMesh>(app: &mut App) {
    app.add_update_system(volume_averaged_cfl_system::<M>, MeshScheduleSet::Setup);
    app.add_update_system(
        limit_preconditioned_diffusion_system::<M>.before(HOLD_GAS_DIFFUSION_LIMIT_LABEL),
        MeshScheduleSet::PreFlux,
    );
}

/// `MeshScheduleSet::PreFlux` system that tells preconditioning the viscous and conductive limit of each cell,
/// as [`volume_averaged_cfl_system`] has it.
#[allow(clippy::too_many_arguments)]
fn limit_preconditioned_diffusion_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Option<Res<SolverConfig>>,
    solver: Res<SolverState>,
    vcfg: Res<VolumeAveragedViscousConfig>,
    heat_cfg: Option<Res<HeatExchangeConfig>>,
    bufs: Option<ResMut<QuasiSteadySoaBuffers>>,
) {
    let Some(mut bufs) = bufs.filter(|bufs| bufs.preconditioned() && solver.rk_stage == RkStage::First) else {
        return;
    };
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mask = reg.get::<SolidMask>();
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let cfl = vcfg.cfl.or_else(|| solver_cfg.as_deref().map(|c| c.cfl)).unwrap_or(0.4);
    let eos = eos.0.as_ref();
    let heat_cfg = heat_cfg.as_deref();
    for_each_volume_averaged_cfl_rate(&*mesh, &state, &por, eos, &visc, pr, &vcfg, heat_cfg, |c, _, _, _, rate| {
        if !mask.as_ref().is_some_and(|mask| mask.solid[c]) {
            bufs.limit_diffusion(c, cfl / rate);
        }
    });
}

/// The same for the limit of [`volume_averaged_viscous_cfl_system`].
fn limit_preconditioned_interfaces_system(
    solver: Res<SolverState>,
    viscous: Res<ViscousPorousSoaBuffers>,
    bufs: Option<ResMut<QuasiSteadySoaBuffers>>,
) {
    let Some(mut bufs) = bufs.filter(|bufs| bufs.preconditioned() && solver.rk_stage == RkStage::First) else {
        return;
    };
    for (c, &dt) in viscous.diffusion_dt.iter().enumerate() {
        bufs.limit_diffusion(c, dt);
    }
}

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
    /// When `true` (and `phi_threshold > 0.0`), restrict interphase heat
    /// exchange to solid cells adjacent to at least one gas cell
    /// (`1 - eps < phi_threshold`), setting `Q_gs = 0` for deep-interior solid
    /// points. Eliminates spurious trapped-gas thermal short-circuiting across
    /// interior solid cells during conjugate solid conduction while preserving
    /// exact machine-precision interphase energy conservation.
    pub surface_only_heat_exchange: bool,
}

impl InterfaceSharpeningConfig {
    /// Disabled sharpening (bit-identical to unmodified adjoint weights).
    pub const DISABLED: Self = Self {
        phi_threshold: 0.0,
        surface_only_heat_exchange: false,
    };

    /// Standard impermeable-interface sharpening at `φ = 0.5`.
    pub const IMPERMEABLE_DEFAULT: Self = Self {
        phi_threshold: 0.5,
        surface_only_heat_exchange: false,
    };

    /// Impermeable-interface sharpening with surface-only interphase heat
    /// exchange (`φ = 0.5`), preventing trapped-gas thermal short-circuiting
    /// inside conjugate conducting solids.
    pub const CONJUGATE_IMPERMEABLE: Self = Self {
        phi_threshold: 0.5,
        surface_only_heat_exchange: true,
    };

    /// Whether sharpening is active.
    #[inline]
    pub fn is_enabled(self) -> bool {
        self.phi_threshold > 0.0
    }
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
/// mesh from volume-averaged conserved state `U_ε = ε U_intr` for any [`Eos`].
pub fn volume_averaged_viscous_cell_states_pr<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    u: &[ConsVar],
    por: &PorosityField,
    eos: &E,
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
            let p = eos.cons_to_prim(&u_intr);
            let t = p.t.max(1e-6);
            let mu = visc.mu(t);
            let cp = eos.cp_state(&u_intr);
            ViscousCellState {
                vel: [p.u, p.v, p.w],
                t,
                mu,
                kappa: thermal_conductivity_cp(mu, cp, pr),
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

#[allow(clippy::too_many_arguments)]
fn assemble_volume_averaged_viscous_pr_core<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    closure: InterfaceDiffusiveClosure,
    bufs: &mut ViscousPorousSoaBuffers,
    walls: Option<&WallFaceTemperatures>,
    #[cfg(feature = "mpi-routing")] comm: Option<&dyn CommBackend>,
) {
    bufs.populate_cell_states(mesh, &state.u, por, eos, visc, pr, closure.phi_threshold());
    bufs.exchange_velocity_gradients(
        mesh,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    bufs.populate_interface_geometry(mesh, por, closure);
    bufs.exchange_interface_geometry(
        mesh,
        #[cfg(feature = "mpi-routing")]
        comm,
    );
    let dims = mesh.dims();
    let [ni, nj, nk] = dims;
    let ng = mesh.n_ghost();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let sc = bufs.cell_state(c);
                let eps_c = por.eps[c];
                let adj_c = bufs.adj_solid[c] != 0;
                let mut d = ConsVar::ZERO;

                for axis in 0..3 {
                    let mut lo_raw = raw;
                    let mut hi_raw = raw;
                    lo_raw[axis] -= 1;
                    hi_raw[axis] += 1;
                    let c_lo = mesh.idx_raw(lo_raw[0], lo_raw[1], lo_raw[2]);
                    let c_hi = mesh.idx_raw(hi_raw[0], hi_raw[1], hi_raw[2]);

                    let r = raw[axis];
                    let coord = bufs.axis_coord(axis);
                    let h_lo = coord[r] - coord[r - 1];
                    let h_hi = coord[r + 1] - coord[r];

                    let np_lo = bufs.face_normal_proj(c_lo, c, axis);
                    let np_hi = bufs.face_normal_proj(c, c_hi, axis);

                    let (chi_lo, solid_lo) = face_diffusive_weight_projected(
                        por.eps[c_lo],
                        eps_c,
                        bufs.adj_solid[c_lo] != 0,
                        adj_c,
                        np_lo,
                        closure,
                    );
                    let (chi_hi, solid_hi) = face_diffusive_weight_projected(
                        eps_c,
                        por.eps[c_hi],
                        adj_c,
                        bufs.adj_solid[c_hi] != 0,
                        np_hi,
                        closure,
                    );

                    let mut s_lo = bufs.cell_state(c_lo);
                    let mut s_hi = bufs.cell_state(c_hi);
                    let width = mesh.spacing(axis, interior[axis]);
                    if interior[axis] == 0 {
                        if let Some(tw) = walls.and_then(|w| w.get(c, c_lo, &state.u[c_lo])) {
                            let transport = wall_transport(eos, visc, pr, tw);
                            apply_wall_temperature(&mut s_lo, sc.t, tw, h_lo, width, transport);
                        }
                    }
                    if interior[axis] + 1 == dims[axis] {
                        if let Some(tw) = walls.and_then(|w| w.get(c, c_hi, &state.u[c_hi])) {
                            let transport = wall_transport(eos, visc, pr, tw);
                            apply_wall_temperature(&mut s_hi, sc.t, tw, h_hi, width, transport);
                        }
                    }
                    let f_lo = volume_averaged_viscous_face_flux(
                        axis, &s_lo, &sc, h_lo, chi_lo, solid_lo,
                    );
                    let f_hi = volume_averaged_viscous_face_flux(
                        axis, &sc, &s_hi, h_hi, chi_hi, solid_hi,
                    );

                    let inv_w = 1.0 / width;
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

/// Allocation-free SoA core of [`assemble_volume_averaged_viscous_pr`]:
/// accumulate conservative volume-averaged viscous stress, shear work, and
/// Fourier heat conduction fluxes into `state.rhs` for any [`Eos`].
#[allow(clippy::too_many_arguments)]
pub fn assemble_volume_averaged_viscous_pr_with_buffers<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    closure: InterfaceDiffusiveClosure,
    bufs: &mut ViscousPorousSoaBuffers,
) {
    assemble_volume_averaged_viscous_pr_core(
        mesh,
        state,
        por,
        eos,
        visc,
        pr,
        closure,
        bufs,
        None,
        #[cfg(feature = "mpi-routing")]
        None,
    );
}

/// Accumulate conservative volume-averaged viscous stress, shear work, and
/// Fourier heat conduction fluxes into `state.rhs` for any [`Eos`].
pub fn assemble_volume_averaged_viscous_pr<M: StructuredMesh, E: Eos + ?Sized>(
    mesh: &M,
    state: &mut CfdState,
    por: &PorosityField,
    eos: &E,
    visc: &Viscosity,
    pr: Prandtl,
    closure: InterfaceDiffusiveClosure,
) {
    let mut bufs = ViscousPorousSoaBuffers::default();
    assemble_volume_averaged_viscous_pr_with_buffers(
        mesh, state, por, eos, visc, pr, closure, &mut bufs,
    );
}


/// `MeshScheduleSet::PreHalo` CFL system for volume-averaged Navier–Stokes with
/// [`InterfaceDiffusiveClosure`]: computes `dt = cfl / max_c (λ_inv + λ_diff)`
/// using intrinsic gas states.
///
/// When `visc_cfg.enable_solid_cell_precond` is `true`, solid-dominated cells
/// (`φ >= phi_threshold`) and interface-adjacent gas cells are stabilized by
/// [`solid_cell_diffusive_precond_system`] and do not restrict the global
/// diffusive CFL via `1 / ε_min`. When `false` (time-accurate explicit
/// integration), every cell's true `1 / ε_c` diffusive rate is included in the
/// CFL bound.
///
/// Under `--features mpi-routing`, performs an `all_reduce_min_f64` across all
/// ranks via `grass_mpi::CommResource` so every rank steps with the identical
/// global time step.
///
/// # Panics
/// On every rank, if an owned fluid cell has a non-finite or non-positive state,
/// unless `cfd_solver::record_unusable_states` was called.
#[allow(clippy::too_many_arguments)]
pub fn volume_averaged_viscous_cfl_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver_cfg: Res<SolverConfig>,
    visc_cfg: Res<VolumeAveragedViscousConfig>,
    mut bufs: Option<ResMut<ViscousPorousSoaBuffers>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
    mut solver: ResMut<SolverState>,
) {
    if solver.rk_stage != RkStage::First || solver_cfg.fixed_dt.is_some() {
        return;
    }
    let state = reg.expect::<CfdState>("CfdState not registered");
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let closure = visc_cfg.closure.unwrap_or_default();
    let mut local_bufs;
    let b: &mut ViscousPorousSoaBuffers = match bufs.as_deref_mut() {
        Some(b) => b,
        None => {
            local_bufs = ViscousPorousSoaBuffers::default();
            &mut local_bufs
        }
    };
    b.populate_axis_coords(&*mesh);
    b.populate_interface_geometry(&*mesh, &por, closure);
    b.exchange_interface_geometry(
        &*mesh,
        #[cfg(feature = "mpi-routing")]
        comm.as_deref().map(|c| c.0.as_ref()),
    );
    b.diffusion_dt.resize(mesh.n_cells_total(), f64::INFINITY);
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let eos_ref: &dyn Eos = eos.0.as_ref();
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();

    let mask = reg.get::<SolidMask>();
    let mut scan = CflScan::default();

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let eps = por.eps[c].max(1e-12);
                let u_intr = state.u[c] * (1.0 / eps);
                let solid = mask.as_ref().is_some_and(|m| m.solid[c]);
                let a = eos_ref.sound_speed(&u_intr);
                if !(u_intr.rho > 0.0 && a > 0.0) {
                    scan.add(&u_intr, a, f64::NAN, solid, || mesh.cell_centroid(c));
                    continue;
                }
                let p = eos_ref.cons_to_prim(&u_intr);
                let hx = mesh.spacing(0, i);
                let hy = mesh.spacing(1, j);
                let hz = mesh.spacing(2, k);

                let inv_rate = (p.u.abs() + a) / hx + (p.v.abs() + a) / hy + (p.w.abs() + a) / hz;

                let mu = visc.mu(p.t.max(1e-6));
                let cp = eos_ref.cp_state(&u_intr);
                let gamma = eos_ref.gamma_state(&u_intr).clamp(1.01, 3.0);
                let kappa = thermal_conductivity_cp(mu, cp, pr);
                let nu_mom = (4.0 / 3.0) * mu / p.rho;
                let nu_th = gamma * kappa / (p.rho * cp.max(1.0));
                let nu_max = nu_mom.max(nu_th);

                let is_solid = 1.0 - eps >= closure.phi_threshold().unwrap_or(0.5);
                let diff_rate =
                    if visc_cfg.enable_solid_cell_precond && (is_solid || b.adj_solid[c] != 0) {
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
                            let np_lo = b.face_normal_proj(c_lo, c, axis);
                            let np_hi = b.face_normal_proj(c, c_hi, axis);
                            let (chi_lo, _) = face_diffusive_weight_projected(
                                por.eps[c_lo],
                                eps,
                                b.adj_solid[c_lo] != 0,
                                b.adj_solid[c] != 0,
                                np_lo,
                                closure,
                            );
                            let (chi_hi, _) = face_diffusive_weight_projected(
                                eps,
                                por.eps[c_hi],
                                b.adj_solid[c] != 0,
                                b.adj_solid[c_hi] != 0,
                                np_hi,
                                closure,
                            );
                            geom_diff += (chi_lo + chi_hi) / (h * h);
                        }
                        (nu_max / eps) * geom_diff
                    };

                b.diffusion_dt[c] = if solid { f64::INFINITY } else { solver_cfg.cfl / diff_rate };
                scan.add(&u_intr, a, inv_rate + diff_rate, solid, || {
                    mesh.cell_centroid(c)
                });
            }
        }
    }

    #[cfg(feature = "mpi-routing")]
    let comm_ref = comm.as_deref().map(|c| c.0.as_ref());
    #[cfg(not(feature = "mpi-routing"))]
    let comm_ref = None;
    set_time_step_from_scan(scan, solver_cfg.cfl, eos_ref, comm_ref, &mut solver);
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
#[allow(clippy::too_many_arguments)]
pub fn solid_cell_diffusive_precond_system<M: StructuredMesh>(
    mesh: Res<M>,
    reg: Res<FieldRegistry>,
    eos: Res<EosResource>,
    visc: Res<Viscosity>,
    prandtl: Option<Res<Prandtl>>,
    solver: Res<SolverState>,
    cfg: Res<VolumeAveragedViscousConfig>,
    euler_cfg: Option<Res<VolumeAveragedConfig>>,
    mut bufs: Option<ResMut<ViscousPorousSoaBuffers>>,
    #[cfg(feature = "mpi-routing")] comm: Option<Res<CommResource>>,
) {
    if !cfg.enable_solid_cell_precond {
        return;
    }
    let dt = solver.dt;
    if dt <= 0.0 || !dt.is_finite() {
        return;
    }
    let pr = prandtl.as_deref().copied().unwrap_or(Prandtl::AIR);
    let eos_ref: &dyn Eos = eos.0.as_ref();
    let por = reg.expect::<PorosityField>("PorosityField not registered");
    let mut state = reg.expect_mut::<CfdState>("CfdState not registered");
    let closure = cfg.closure.unwrap_or_default();
    let mut local_bufs;
    let b: &mut ViscousPorousSoaBuffers = match bufs.as_deref_mut() {
        Some(b) => b,
        None => {
            local_bufs = ViscousPorousSoaBuffers::default();
            &mut local_bufs
        }
    };
    b.populate_axis_coords(&*mesh);
    b.populate_interface_geometry(&*mesh, &por, closure);
    b.exchange_interface_geometry(
        &*mesh,
        #[cfg(feature = "mpi-routing")]
        comm.as_deref().map(|c| c.0.as_ref()),
    );
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let phi_th = closure.phi_threshold().unwrap_or(0.5);
    let imp_th = euler_cfg.and_then(|c| c.impermeable_phi_threshold);

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let interior = [i, j, k];
                let raw = [i + ng, j + ng, k + ng];
                let c = mesh.idx_raw(raw[0], raw[1], raw[2]);
                let eps = por.eps[c].max(1e-12);
                let is_solid = 1.0 - eps >= phi_th;
                if !is_solid && b.adj_solid[c] == 0 {
                    continue;
                }
                let u_intr = state.u[c] * (1.0 / eps);
                if u_intr.rho <= 0.0 || !u_intr.rho.is_finite() {
                    continue;
                }
                let p = eos_ref.cons_to_prim(&u_intr);
                let mu = visc.mu(p.t.max(1e-6));
                let cp = eos_ref.cp_state(&u_intr);
                let gamma = eos_ref.gamma_state(&u_intr).clamp(1.01, 3.0);
                let cv = (cp / gamma).max(1.0);
                let kappa = thermal_conductivity_cp(mu, cp, pr);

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
                        let coord = b.axis_coord(axis);
                        let h_lo = coord[r] - coord[r - 1];
                        let h_hi = coord[r + 1] - coord[r];
                        let w = mesh.spacing(axis, interior[axis]);
                        let (chi_lo, _) = face_diffusive_weight(
                            por.eps[c_lo],
                            eps,
                            b.adj_solid[c_lo] != 0,
                            b.adj_solid[c] != 0,
                            closure,
                        );
                        let (chi_hi, _) = face_diffusive_weight(
                            eps,
                            por.eps[c_hi],
                            b.adj_solid[c] != 0,
                            b.adj_solid[c_hi] != 0,
                            closure,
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
                    let coord = b.axis_coord(axis);
                    let h_lo = coord[r] - coord[r - 1];
                    let h_hi = coord[r + 1] - coord[r];
                    let w = mesh.spacing(axis, interior[axis]);
                    let (chi_lo, _) = face_diffusive_weight(
                        por.eps[c_lo],
                        eps,
                        b.adj_solid[c_lo] != 0,
                        b.adj_solid[c] != 0,
                        closure,
                    );
                    let (chi_hi, _) = face_diffusive_weight(
                        eps,
                        por.eps[c_hi],
                        b.adj_solid[c] != 0,
                        b.adj_solid[c_hi] != 0,
                        closure,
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
    use cfd_eos::IdealGas;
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
        let u_vec: Vec<ConsVar> = por.eps.iter().take(n).map(|&eps| u0 * eps).collect();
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

    #[test]
    fn ghost_ring_eps_gradients_and_solid_adjacent_flags_populated_when_ng_ge_2() {
        let closure = InterfaceDiffusiveClosure::SUBCELL_DEFAULT;
        let eps_fn = |x: [f64; 3]| -> f64 {
            let dx = x[0] - 0.0042;
            let dy = x[1] - 0.0038;
            let r = (dx * dx + dy * dy).sqrt();
            if r <= 0.0015 {
                0.05
            } else if r >= 0.0035 {
                1.0
            } else {
                0.05 + 0.95 * (r - 0.0015) / 0.0020
            }
        };

        // Full 8x8x1 mesh (ng = 2) vs left/right 4x8x1 split subdomains (ng = 2):
        // first-ghost-ring gradients and solid-adjacent flags across the split
        // seam (i = 3 | 4) must match the unsplit mesh identically.
        let full_mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 8,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.008, 0.008, 0.001],
            ng: 2,
            ..Default::default()
        });
        let left_mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 4,
            ny: 8,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.004, 0.008, 0.001],
            ng: 2,
            ..Default::default()
        });

        let mut full_por = PorosityField::default();
        full_por.set_prescribed(&full_mesh, eps_fn);
        let mut left_por = PorosityField::default();
        left_por.set_prescribed(&left_mesh, eps_fn);

        let mut full_bufs = ViscousPorousSoaBuffers::default();
        full_bufs.populate_axis_coords(&full_mesh);
        full_bufs.populate_interface_geometry(&full_mesh, &full_por, closure);
        let mut left_bufs = ViscousPorousSoaBuffers::default();
        left_bufs.populate_axis_coords(&left_mesh);
        left_bufs.populate_interface_geometry(&left_mesh, &left_por, closure);

        let ng = 2usize;
        let mut saw_nonzero_ghost_grad = false;
        let mut saw_true_ghost_adj = false;
        for j in 0..8 {
            // Seam ghost cell on left_mesh is raw i = ng + 4 (= 6), which
            // corresponds to interior cell i = 4 (raw 6) on full_mesh.
            let c_full = full_mesh.idx_raw(4 + ng, j + ng, ng);
            let c_left_ghost = left_mesh.idx_raw(4 + ng, j + ng, ng);
            let c_full_lo = full_mesh.idx_raw(3 + ng, j + ng, ng);
            let c_left_lo = left_mesh.idx_raw(3 + ng, j + ng, ng);

            assert_eq!(left_bufs.adj_solid[c_left_ghost], full_bufs.adj_solid[c_full]);
            if left_bufs.adj_solid[c_left_ghost] != 0 {
                saw_true_ghost_adj = true;
            }
            let left_g = [
                left_bufs.grad_eps_x[c_left_ghost],
                left_bufs.grad_eps_y[c_left_ghost],
                left_bufs.grad_eps_z[c_left_ghost],
            ];
            let full_g = [
                full_bufs.grad_eps_x[c_full],
                full_bufs.grad_eps_y[c_full],
                full_bufs.grad_eps_z[c_full],
            ];
            for axis in 0..3 {
                let diff = (left_g[axis] - full_g[axis]).abs();
                assert!(
                    diff < 1e-12,
                    "j={j} axis={axis}: ghost grad mismatch {diff:.3e}"
                );
                if left_g[axis].abs() > 1e-6 {
                    saw_nonzero_ghost_grad = true;
                }
            }

            let np_full = full_bufs.face_normal_proj(c_full_lo, c_full, 0);
            let np_left = left_bufs.face_normal_proj(c_left_lo, c_left_ghost, 0);
            assert!(
                (np_left - np_full).abs() < 1e-14,
                "j={j}: face_normal_proj mismatch {np_left} vs {np_full}"
            );
            let (chi_full, s_full) = face_diffusive_weight_projected(
                full_por.eps[c_full_lo],
                full_por.eps[c_full],
                full_bufs.adj_solid[c_full_lo] != 0,
                full_bufs.adj_solid[c_full] != 0,
                np_full,
                closure,
            );
            let (chi_left, s_left) = face_diffusive_weight_projected(
                left_por.eps[c_left_lo],
                left_por.eps[c_left_ghost],
                left_bufs.adj_solid[c_left_lo] != 0,
                left_bufs.adj_solid[c_left_ghost] != 0,
                np_left,
                closure,
            );
            assert_eq!(s_left, s_full);
            assert!(
                (chi_left - chi_full).abs() < 1e-14,
                "j={j}: chi mismatch {chi_left} vs {chi_full}"
            );
        }
        assert!(
            saw_nonzero_ghost_grad,
            "expected non-zero ghost-ring eps gradient on curved seam"
        );
        assert!(
            saw_true_ghost_adj,
            "expected solid-adjacent gas cell in first ghost ring on curved seam"
        );

        // Verify ng == 1 stays safely in bounds (interior-only).
        let ng1_mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 4,
            ny: 4,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.004, 0.004, 0.001],
            ng: 1,
            ..Default::default()
        });
        let mut ng1_por = PorosityField::default();
        ng1_por.set_prescribed(&ng1_mesh, eps_fn);
        let mut ng1_bufs = ViscousPorousSoaBuffers::default();
        ng1_bufs.populate_axis_coords(&ng1_mesh);
        ng1_bufs.populate_interface_geometry(&ng1_mesh, &ng1_por, closure);
    }

    #[test]
    fn sutherland_uniform_porosity_and_conservation() {
        use cfd_solver::assemble_viscous_pr;
        use cfd_eos::IdealGas;
        use cfd_state::PrimVar;
        use field_core::{UniformMesh, UniformMeshConfig};

        let gas = IdealGas::air();
        let visc = Viscosity::Sutherland;
        let pr = Prandtl(0.71);
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: 6,
            ny: 6,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [0.06, 0.06, 0.01],
            ng: 1,
            ..Default::default()
        });
        let n_tot = mesh.n_cells_total();
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();

        // Spatially varying temperature (300 K -> 1200 K) and velocity so
        // Sutherland mu(T) and k(T) vary by > 2.5x across interior faces.
        let mut u_pure = vec![ConsVar::ZERO; n_tot];
        let mut por_uni = PorosityField::default();
        por_uni.reset_pure_gas(n_tot);
        let mut por_var = PorosityField::default();
        por_var.reset_pure_gas(n_tot);

        for k in 0..(nk + 2 * ng) {
            for j in 0..(nj + 2 * ng) {
                for i in 0..(ni + 2 * ng) {
                    let c = mesh.idx_raw(i, j, k);
                    let pos = mesh.cell_centroid(c);
                    let t = 300.0 + 900.0 * (pos[0] / 0.06).clamp(0.0, 1.0)
                        + 150.0 * (pos[1] / 0.06).clamp(0.0, 1.0);
                    let u = 120.0 * (pos[1] / 0.06);
                    let v = -40.0 * (pos[0] / 0.06);
                    let p = 1000.0;
                    let rho = p / (gas.r_gas * t);
                    u_pure[c] = gas.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t));

                    let eps_v = if i <= ng + 1 { 0.005 } else { 1.0 };
                    por_var.eps[c] = eps_v;
                    por_var.phi[c] = 1.0 - eps_v;
                }
            }
        }

        // 1. At uniform eps = 1, assemble_volume_averaged_viscous_pr matches
        //    cfd_solver::assemble_viscous_pr to machine precision under Sutherland.
        let mut state_ref = CfdState {
            u: u_pure.clone(),
            rhs: vec![ConsVar::ZERO; n_tot],
            u0: vec![ConsVar::ZERO; n_tot],
        };
        assemble_viscous_pr(&mesh, &mut state_ref, None, &gas, &visc, pr);

        let mut state_por = CfdState {
            u: u_pure.clone(),
            rhs: vec![ConsVar::ZERO; n_tot],
            u0: vec![ConsVar::ZERO; n_tot],
        };
        assemble_volume_averaged_viscous_pr(
            &mesh,
            &mut state_por,
            &por_uni,
            &gas,
            &visc,
            pr,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
        );

        let mut max_diff = 0.0f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                let a = state_ref.rhs[c];
                let b = state_por.rhs[c];
                max_diff = max_diff
                    .max((a.rho_u - b.rho_u).abs())
                    .max((a.rho_v - b.rho_v).abs())
                    .max((a.rho_e - b.rho_e).abs());
            }
        }
        assert!(
            max_diff < 1e-11,
            "Sutherland uniform eps=1 must match cfd_solver::assemble_viscous_pr, max_diff={max_diff:.3e}"
        );

        // 2. Freestream preservation across an impermeable Sutherland jump:
        //    uniform (rho, u, T) produces identically zero RHS.
        let u_uni = gas.prim_to_cons(&PrimVar::new(0.01, 50.0, -20.0, 0.0, 1000.0, 600.0));
        let u_fs: Vec<ConsVar> = por_var.eps.iter().map(|&eps| u_uni * eps).collect();
        let mut state_fs = CfdState {
            u: u_fs,
            rhs: vec![ConsVar::ZERO; n_tot],
            u0: vec![ConsVar::ZERO; n_tot],
        };
        assemble_volume_averaged_viscous_pr(
            &mesh,
            &mut state_fs,
            &por_var,
            &gas,
            &visc,
            pr,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
        );
        let mut max_fs = 0.0f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                let r = state_fs.rhs[c];
                max_fs = max_fs
                    .max(r.rho_u.abs())
                    .max(r.rho_v.abs())
                    .max(r.rho_e.abs());
            }
        }
        assert!(
            max_fs < 1e-12,
            "Sutherland freestream preservation across phi jump failed: max_fs={max_fs:.3e}"
        );
    }
}
