//! Volume-fraction (porous overlap) coupling between peridynamic (PD) material
//! points (`dev_soil_peri`) and a compressible finite-volume flow solver
//! (`dev_field_efvm`).
//!
//! ## Design
//!
//! - The flow solver covers the **whole domain**.
//! - PD material points occupy flow cells only through a conservative **solid
//!   volume fraction** `φ = 1 - ε` deposited from the points ([`deposit`]).
//! - Intrinsic gas state and pressure gradients are interpolated back to PD
//!   points using the exact discrete adjoint stencil ([`interp`]).
//! - All gas flow — including flow through a porous solid — is solved by the
//!   volume-averaged compressible Euler operator ([`euler_porous`]), with a
//!   well-balanced `p ∇ε` nozzle term that preserves uniform free streams.
//! - The PD and CFD sub-Apps are joined through a `grass_multi` host ([`seam`]).
//!
//! Modules are added along the coupling ladder documented in the repository
//! README (this crate currently implements Rung F1).
#![forbid(unsafe_code)]

#[cfg(feature = "dem-closures")]
pub use dem_cfd;

pub mod deposit;
pub mod euler_porous;
pub mod interp;
pub mod seam;

/// Common imports for coupled PD ↔ CFD drivers and verification benchmarks.
pub mod prelude {
    pub use crate::deposit::{
        axis_stencil, deposit_solid_fraction, deposit_solid_fraction_global, relative_volume_error,
        total_solid_volume, AxisStencil, BoundaryWrap, DepositionKernel, DepositionStats,
        GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
    };
    pub use crate::euler_porous::{
        init_porosity_system, mms_source_system, porosity_boundary_system, rk_stage_time,
        volume_averaged_flux_system, volume_averaged_muscl_flux_system, IntrinsicLimiter,
        IntrinsicMusclSlopes, MmsSourceFn, MmsSourcePlugin, PorosityPlugin, PrescribedPorosity,
        VolumeAveragedConfig, VolumeAveragedFluxPlugin, VolumeAveragedMusclPlugin,
    };
    pub use crate::interp::{
        cell_intrinsic_pressure, cell_pressure_gradient, interpolate_gas_to_points,
        interpolate_gas_to_points_global, GasStateAtPoint, InterpolatedGasField,
    };
    pub use crate::seam::{
        build_peri_subapp, couple_peri_cfd, deposit_points_system, export_peri_points,
        import_gas_state, init_peri_points_system, inspect_subapp_resource,
        interpolate_gas_system, push_peri_points, read_subapp_resource, with_subapp_resource,
        CfdNs, CouplePhase, InitialPeriPoints, PeriNs, R_GAS,
    };
}
