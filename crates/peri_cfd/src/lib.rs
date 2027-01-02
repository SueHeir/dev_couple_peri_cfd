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
//! README (this crate currently implements Rungs F1–F3).
#![forbid(unsafe_code)]

pub mod axisym;
pub mod boundary;
pub mod closure_2d;
pub mod deposit;
pub mod drag;
pub mod euler_porous;
mod fixed_sum;
pub mod heat;
pub mod interface_flux;
pub mod interp;
pub mod mpi_util;
pub mod multirate;
pub mod point_source;
pub mod porous_species;
pub mod quasi_steady;
pub mod radiation_p1;
pub mod reacting_multispecies;
pub mod redeposit;
pub mod seam;
pub mod snapshot;
pub mod solid;
pub mod viscous_porous;

/// Common imports for coupled PD ↔ CFD drivers and verification benchmarks.
pub mod prelude {
    pub use crate::axisym::{
        apply_axisym_lts_rhs_scale, assemble_axisym_inviscid_source,
        assemble_axisym_porous_viscous, assemble_axisym_tp_viscous,
        assemble_axisym_tp_viscous_closure, assemble_axisym_tp_viscous_thermal,
        axisym_inviscid_source_system, axisym_lts_cfl_system, axisym_lts_clamp_porous_system,
        axisym_lts_pre_update_system, axisym_porous_viscous_system, axisym_tp_viscous_cfl_dt,
        axisym_tp_viscous_cfl_system, axisym_tp_viscous_system,
        clamp_axisym_lts_porous_interface_scales, clamp_axisym_lts_porous_scales,
        compute_axisym_lts_local_dt, compute_axisym_lts_local_dt_with_closure,
        compute_axisym_porous_rhs_norms, compute_axisym_rhs_norms, fill_axisym_corner_ghost_bcs,
        fill_axisym_corner_ghost_bcs_system, finalize_axisym_lts_scales, smooth_axisym_lts_scales,
        AxisymInterfaceClosure, AxisymLtsConfig, AxisymPorousPlugin, AxisymPorousSoaBuffers,
        AxisymPorousViscousConfig, AxisymViscousConfig, AXISYM_CORNER_GHOST_BCS_LABEL,
        AXISYM_LTS_CLAMP_POROUS_LABEL, AXISYM_LTS_PRE_UPDATE_LABEL,
    };
    pub use crate::boundary::{
        volume_averaged_boundary_system, BackPressureOutlet, CharacteristicFarField,
        CharacteristicInflowSpec, CharacteristicPressureOutlet, CharacteristicSubsonicInflow,
        PorousPressureOutlet, PorousSubsonicInflow, SubsonicVelocityTempInflow, VolumeAveragedBc,
        VolumeAveragedBoundaryPlugin,
    };
    pub use crate::closure_2d::{
        Closure2DError, ClosureInterpolationOverrides, ClosureScalarDefaults,
        PorousClosureBundle2D, PorousClosureManifest2D, Tabulated2DClosure,
        Tabulated2DInterpolation,
    };
    pub use crate::deposit::{
        axis_stencil, axis_stencil_stretched, deposit_extensive_scalar,
        deposit_extensive_scalar_global, deposit_extensive_scalar_soa,
        deposit_extensive_scalar_soa_global, deposit_solid_fraction,
        deposit_solid_fraction_global, deposit_solid_fraction_soa,
        deposit_solid_fraction_soa_global, effective_cylinder_diameter, make_block_points,
        make_box_domain, make_mesh_cfg, make_slab_domain, relative_volume_error,
        total_solid_volume, AxisStencil, BoundaryWrap, DepositionKernel, DepositionStats,
        GlobalUniformGrid, PeriPoint, PeriPointSet, PorosityConfig, PorosityField,
    };
    pub use crate::drag::{
        apply_point_implicit_drag_precond, apply_point_implicit_drag_precond_anisotropic,
        apply_point_implicit_drag_precond_tensor, assemble_darcy_forchheimer_exchange,
        assemble_darcy_forchheimer_exchange_global,
        assemble_darcy_forchheimer_exchange_global_sharpened,
        assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch,
        assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity,
        assemble_darcy_forchheimer_exchange_global_sharpened_with_viscosity_and_scratch,
        assemble_darcy_forchheimer_exchange_global_with_dt,
        assemble_darcy_forchheimer_exchange_with_dt,
        assemble_darcy_forchheimer_exchange_with_viscosity, compressible_darcy_forchheimer_dp,
        compressible_darcy_forchheimer_dp_axis, darcy_forchheimer_relaxation_analytic,
        darcy_forchheimer_source_system, point_implicit_darcy_forchheimer,
        point_implicit_darcy_forchheimer_at_pressure, point_implicit_drag_pre_update_system,
        record_drag_viscosity_system,
        AnisotropicPermeability, AnisotropicTwoStateFiberPermeability, ContactShielding,
        DarcyForchheimerPlugin, DragConfig, DragExchangeTotals, DragIntegration, DragPrecondLaw,
        DragScratchBuffers, DragViscosity, FiberFlatteningScaling, FiberPermeabilityCorrelation,
        InterphaseForceField, KlinkenbergPermeability, KlinkenbergSlip, PermeabilityLaw,
        PointForce, PointImplicitDrag, PointImplicitDragPrecondPlugin, PointPermeability,
        PressureInlet, PrincipalRotation, PrincipalRotationError, StageWeightScheme,
        TabulatedInterpolation, TabulatedPermeability, TabulatedPermeabilityError,
        TwoStateFiberPermeability, POINT_IMPLICIT_DRAG_PRE_UPDATE_LABEL,
    };
    pub use crate::euler_porous::{
        drag_loss_number, DragLossWatch, init_porosity_system, mms_source_system, porosity_boundary_system,
        porosity_transient_system, porous_positivity_pre_update_system,
        positivity_preserving_increment_scale, rk_stage_time, volume_averaged_flux_system,
        volume_averaged_muscl_flux_system, IntrinsicLimiter, IntrinsicMusclSlopes, LowMachFluxMode,
        MmsSourceFn, MmsSourcePlugin, PorosityPlugin, PorousEulerSoaBuffers,
        PorousPositivityConfig, PorousPositivityPlugin, PorousPositivityStats, PrescribedPorosity,
        PrescribedPorosityTransient, VolumeAveragedConfig, VolumeAveragedFluxPlugin,
        VolumeAveragedMusclPlugin, POROUS_POSITIVITY_PRE_UPDATE_LABEL,
    };
    #[cfg(feature = "mpi-routing")]
    pub use crate::heat::compute_heat_exchange_all_stages_mpi_system;
    pub use crate::heat::{
        apply_interphase_heat_source_system, apply_point_implicit_ltne_precond,
        apply_solid_point_implicit_ltne_soa, apply_solid_point_implicit_ltne_system,
        bessel_i_scaled_all, build_conjugate_thermal_subapp, build_peri_thermal_plugin_subapp,
        build_peri_thermal_subapp, cfd_energy_source_system,
        compute_heat_exchange_all_stages_system, compute_heat_exchange_system,
        compute_interphase_heat_exchange, compute_interphase_heat_exchange_global,
        couple_peri_cfd_thermal, equilibration_analytic, export_peri_points_thermal,
        import_heat_exchange, peri_thermal_stable_dt, peri_thermal_stable_dt_from_resources,
        point_implicit_ltne_pre_update_system, read_peri_temperatures, record_back_plane_flux,
        schumann_analytic, set_peri_solid_fraction, set_peri_temperatures, solve_wakao_dp_for_hv,
        steady_ltne_slab_analytic, step_conjugate_thermal_and_sync, step_peri_thermal_subcycled,
        sync_solid_point_implicit_ltne_system, tangent_cv_state, total_gas_energy,
        total_solid_energy,
        try_peri_thermal_stable_dt, try_subapp_peri_thermal_stable_dt, BackPlaneFlux,
        CfdEnergySourceField, HeatExchangeConfig, HeatTransferCorrelation, InterphaseHeatTransfer,
        PeriPointThermal, PointImplicitLtnePlugin, SolidPointImplicitLtnePlugin,
        SolidPointImplicitLtneSoa, TabulatedHeatTransfer, APPLY_INTERPHASE_HEAT_SOURCE_LABEL,
        PERI_THERMAL_SUBCYCLE_CFL,
        POINT_IMPLICIT_LTNE_PRE_UPDATE_LABEL, SOLID_POINT_IMPLICIT_LTNE_LABEL,
    };
    #[cfg(feature = "mpi-routing")]
    pub use crate::interface_flux::compute_interface_face_flux_mpi;
    pub use crate::interface_flux::{
        compute_interface_face_flux, interface_face_flux_config_system, interface_face_flux_system,
        InterfaceFaceFlux,
        InterfaceFaceFluxConfig, InterfaceFaceFluxPlugin, InterfaceFluxInputs,
        INTERFACE_FACE_FLUX_CONFIG_LABEL, INTERFACE_FACE_FLUX_LABEL,
    };
    pub use crate::interp::{
        cell_intrinsic_pressure, cell_pressure_gradient, interpolate_gas_to_points,
        interpolate_gas_to_points_global, interpolate_gas_to_points_global_into,
        interpolate_gas_to_points_into, interpolate_gas_to_points_soa_global_into,
        interpolate_gas_to_points_soa_into, GasStateAtPoint, InterpolatedGasField,
        InterpolatedGasSoa,
    };
    pub use crate::mpi_util::CommHandle;
    pub use crate::multirate::{
        compute_next_exchange_interval, couple_peri_cfd_multirate,
        deposit_point_mass_sources_system, export_peri_point_mass_sources,
        relax_initial_gas_equilibrium, seed_cfd_state, snapshot_cfd_state,
        tick_cfd_multirate_system, tick_peri_multirate_system, AdaptiveExchangeConfig,
        ExchangeIntervalPolicy, MultirateConfig, MultirateConservationTracker, MultirateDriver,
        MultirateExchangeSpec, MultirateSolidSnapshot, MultirateStepControl, MultirateStepReport,
        PeriPointMassSource, SolidChangeRates,
    };
    pub use crate::point_source::{
        deposit_point_mass_energy_rates, deposit_point_mass_energy_rates_global,
        deposit_point_mass_energy_sources, deposit_point_mass_energy_sources_global,
        point_mass_energy_source_system, total_gas_mass, PointMassEnergySourceField,
        PointMassEnergySourcePlugin,
    };
    pub use crate::porous_species::{
        analytical_adr_inverse_penetration_depth, analytical_adr_profile,
        analytical_thiele_profile, assemble_porous_species_rhs, bosanquet_effective_diffusivity,
        darcy_forchheimer_superficial_velocity, detect_physical_sides, exchange_species_halos,
        init_porous_species_system, porous_species_cfl_system, porous_species_step_system,
        species_cfl_dt, step_porous_species_euler, step_porous_species_rk3,
        stoichiometry_residual, update_1d_darcy_forchheimer_velocity,
        FirstOrderHeterogeneousReaction, HeterogeneousReactionLaw, HeterogeneousReactionStep,
        MultiStepHeterogeneousReaction, NoReaction, PorousDiffusivityModel,
        PorousSpeciesClosure2D, PorousSpeciesConfig,
        PorousSpeciesPlugin, PorousSpeciesState, ReactionInput, ReactionRates,
        SpeciesAdvectionScheme, SpeciesBoundaryCondition, SpeciesLimiter, SpeciesProperties,
        TortuosityModel, UNIVERSAL_GAS_CONSTANT,
    };
    pub use crate::quasi_steady::{
        advance_porous_flow_quasi_steady, advance_subapp_quasi_steady,
        apply_weiss_smith_precond_fwd, apply_weiss_smith_precond_inv,
        couple_peri_cfd_momentum_quasi_steady, couple_peri_cfd_thermal_quasi_steady,
        darcy_pressure_smoother_pre_update_system, dual_time_pre_update_system,
        measure_app_open_channel_cv_fluxes, measure_app_open_channel_cv_fluxes_muscl,
        measure_open_channel_cv_fluxes, measure_open_channel_cv_fluxes_local,
        measure_open_channel_cv_fluxes_muscl, measure_open_channel_cv_fluxes_muscl_local,
        measure_open_channel_cv_fluxes_with_sampling,
        measure_open_channel_cv_fluxes_with_sampling_local,
        measure_subapp_open_channel_cv_fluxes, measure_subapp_open_channel_cv_fluxes_muscl,
        precond_cfl_system, preserve_intrinsic_gas_state_on_porosity_update,
        redeposit_subapp_preserve_intrinsic, solve_tridiagonal_thomas_in_place,
        tick_cfd_quasi_steady_system, update_app_porosity_preserve_intrinsic,
        update_subapp_porosity_preserve_intrinsic, weiss_smith_beta_sq,
        weiss_smith_beta_sq_darcy_viscous, weiss_smith_max_wave_speed,
        weiss_smith_preconditioned_flux_normal, DualTimeOrder, LowMachPrecond,
        OpenChannelCvBalanceTracker, OpenChannelCvFluxSampling, OpenChannelCvFluxes,
        OpenChannelCvSpec, PorousFlowAdvanceMode, QuasiSteadyAdvancePlugin, QuasiSteadyConfig,
        QuasiSteadyDriverState, QuasiSteadyPhysicalConvergence, QuasiSteadyReport,
        QuasiSteadySoaBuffers, ThroughFlowCriterion,
        WeissSmithPrecondConfig, DARCY_PRESSURE_SMOOTHER_LABEL, DUAL_TIME_PRE_UPDATE_LABEL,
    };
    pub use crate::radiation_p1::{
        analytical_1d_slab_p1, cell_radiative_flux, exchange_scalar_halo, init_radiation_p1_system,
        marshak_factor, net_boundary_radiative_power, radiation_p1_solve_system,
        rosseland_conductivity, rosseland_flux_1d, solve_radiation_p1,
        total_volumetric_radiative_heating, FibrousOpticalClosure, OpticalClosure,
        OpticalProperties, RadiationBc, RadiationP1Config, RadiationP1Plugin, RadiationP1Report,
        RadiationP1State, STEFAN_BOLTZMANN,
    };
    pub use crate::reacting_multispecies::{
        advance_homogeneous_kinetics, cons_from_primitive_mixture, exchange_reacting_halos,
        init_reacting_cell, init_reacting_multispecies_system, owned_elemental_gas_masses,
        owned_elemental_total_masses, owned_total_gas_energy, porous_species_config_from_eos,
        reacting_multispecies_cfl_dt, reacting_multispecies_cfl_system,
        reacting_multispecies_step_system, step_reacting_multispecies, MixtureThermodynamicState,
        MultiSpeciesRiemannFlux, ReactingBoundaryCondition, ReactingMultiSpeciesCoupling,
        ReactingMultiSpeciesPlugin, ReactingStepBudget, ReactingTimeIntegrator,
    };
    pub use crate::redeposit::{
        redeposit_and_preserve_intrinsic, redeposit_and_preserve_intrinsic_ramped,
        redeposit_and_preserve_intrinsic_ramped_with_config,
        rescale_conserved_preserve_intrinsic, RampedRedepositBuffers, RampedRedepositConfig,
        RampedRedepositPlugin, RampedRedepositReport,
    };
    #[cfg(feature = "mpi-routing")]
    pub use crate::seam::{
        assemble_darcy_forchheimer_exchange_mpi_sharpened_with_dt,
        assemble_darcy_forchheimer_exchange_mpi_sharpened_with_viscosity,
        assemble_darcy_forchheimer_exchange_mpi_with_dt, compute_heat_exchange_mpi_system,
        compute_interphase_heat_exchange_mpi, compute_interphase_heat_exchange_mpi_with_config,
        darcy_forchheimer_source_mpi_system,
        deposit_point_mass_energy_rates_mpi, deposit_point_mass_energy_sources_mpi,
        deposit_solid_fraction_mpi, interpolate_gas_to_points_mpi_into,
        check_surface_only_heat_ghost_layers, record_drag_sharpening_mpi_system,
        resync_points_if_stale, sync_mpi_thermal_system, MpiCouplingBuffers,
        SurfaceOnlyGhostLayerError,
    };
    pub use crate::seam::{
        add_interphase_forces_system, apply_interphase_forces_system,
        apply_interphase_velocity_kick_system, build_peri_subapp, couple_peri_cfd,
        couple_peri_cfd_momentum, deposit_points_system, export_peri_points, import_gas_state,
        import_interphase_forces, init_peri_points_system, inspect_subapp_resource,
        interpolate_gas_system, push_peri_points, read_subapp_resource, with_subapp_resource,
        CfdNs, CouplePhase, InitialPeriPoints, PeriNs, PeriSolidFraction, PorosityRateTracker,
        R_GAS,
    };
    pub use crate::snapshot::{
        frame_path, read_f64_frame, read_f64_slice, write_f64_frame, write_f64_slice,
        CfdCell2DSample, CfdSlice2D, PdPoint2DSample, PdSlice2D, SnapshotSeriesReader,
        SnapshotSeriesWriter, CFD_2D_STRIDE, DEFAULT_CFD_PREFIX, DEFAULT_META_FILENAME,
        DEFAULT_PD_PREFIX, DEFAULT_TIMESERIES_FILENAME, PD_2D_STRIDE,
    };
    pub use crate::solid::{
        apply_body_and_fluid_forces_system, build_state_peri_subapp,
        build_thermo_mechanical_peri_subapp, clamp_and_damp_post_force_system,
        clamp_and_quench_post_integration_system, init_state_families_serial, ClampCollar,
        StateSolidSpec, SOLID_CLAMP_FORCE_LABEL, SOLID_EXT_FORCE_LABEL,
    };
    pub use crate::viscous_porous::{
        assemble_volume_averaged_viscous, assemble_volume_averaged_viscous_pr,
        assemble_volume_averaged_viscous_pr_with_buffers,
        assemble_volume_averaged_viscous_with_buffers, face_diffusive_weight,
        face_diffusive_weight_projected, face_viscous_factor, solid_cell_diffusive_precond_system,
        volume_averaged_cfl_lambda_max, volume_averaged_cfl_system,
        volume_averaged_viscous_cell_states_pr, volume_averaged_viscous_cfl_system,
        volume_averaged_viscous_face_flux, volume_averaged_viscous_system,
        InterfaceDiffusiveClosure, InterfaceSharpeningConfig, ViscousPorosityScaling,
        ViscousPorousSoaBuffers, VolumeAveragedViscousConfig, VolumeAveragedViscousPlugin,
        SOLID_CELL_DIFFUSIVE_PRECOND_LABEL,
    };
}
