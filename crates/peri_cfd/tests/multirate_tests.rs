//! Unit and integration tests for generic multirate coupling
//! (`crates/peri_cfd/src/multirate.rs`).
//!
//! Covers:
//! 1. Adaptive exchange-interval controller math (`compute_next_exchange_interval`):
//!    shrink on rapid temperature/fraction/mass-source change, smooth growth near
//!    steady state, strict `[dt_min, dt_max]` clamping, and zero-allocation
//!    `MultirateSolidSnapshot`.
//! 2. `PeriPointMassSource` seam export + conservative deposition onto
//!    `PointMassEnergySourceField` (round-off mass and energy conservation).
//! 3. `MultirateConservationTracker` exact algebraic balance checks.
//! 4. End-to-end coupled multirate porous-slab heating test combining
//!    fraction deposition, Darcy–Forchheimer drag, LTNE heat transfer with
//!    `PointImplicitLtnePlugin`, `PeriPointMassSource` injection, characteristic
//!    inflow/outlet BCs, adaptive exchange intervals, and global mass/energy
//!    conservation.
//! 5. Initial quasi-steady gas equilibrium relaxation (`relax_initial_gas_equilibrium`)
//!    and state transfer (`snapshot_cfd_state`, `seed_cfd_state`), verifying
//!    convergence without advancing the solid, clean restoration of driver/clock
//!    state, exact state seeding, and length-mismatch rejection.

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_state::{StateConfig, SurfaceCorrection, WeightedVolumeMode};
use peri_thermal::kernel::Dim;
use soil_core::Atom;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{AtomDataRegistry, BoundaryType, Domain};

#[test]
fn adaptive_controller_shrinks_grows_and_clamps() {
    let _mpi = mpi_test_guard();
    let cfg = AdaptiveExchangeConfig {
        dt_exch_init: 0.2,
        dt_exch_min: 0.02,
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
    };

    // Rapid temperature jump (4× tolerance) -> shrink to min_shrink_factor * dt.
    let mut r_fast = SolidChangeRates {
        dt_exch: 0.2,
        max_delta_temp_k: 8.0,
        ..SolidChangeRates::default()
    };
    let dt_fast = compute_next_exchange_interval(0.2, &mut r_fast, &cfg);
    assert!((r_fast.indicator - 4.0).abs() < 1e-12);
    assert!((0.1 - 1e-12..0.2).contains(&dt_fast));

    // Near steady state (tiny change) -> grow by max_grow_factor = 1.5.
    let mut r_slow = SolidChangeRates {
        dt_exch: 0.2,
        max_delta_temp_k: 0.05,
        ..SolidChangeRates::default()
    };
    let dt_slow = compute_next_exchange_interval(0.2, &mut r_slow, &cfg);
    assert!((dt_slow - 0.3).abs() < 1e-12);

    // Zero change -> grow by max_grow_factor, clamped at dt_exch_max.
    let mut r_zero = SolidChangeRates {
        dt_exch: 1.6,
        ..SolidChangeRates::default()
    };
    let dt_clamped_hi = compute_next_exchange_interval(1.6, &mut r_zero, &cfg);
    assert!((dt_clamped_hi - cfg.dt_exch_max).abs() < 1e-12);

    // Extreme porosity change -> clamped at dt_exch_min.
    let mut r_phi = SolidChangeRates {
        dt_exch: 0.025,
        max_delta_phi: 0.05,
        ..SolidChangeRates::default()
    };
    let dt_clamped_lo = compute_next_exchange_interval(0.025, &mut r_phi, &cfg);
    assert!((dt_clamped_lo - cfg.dt_exch_min).abs() < 1e-12);
}

#[test]
fn solid_snapshot_measures_temp_phi_and_mdot_changes() {
    let _mpi = mpi_test_guard();
    let mut snap = MultirateSolidSnapshot::default();
    let t0 = [300.0, 310.0, 320.0];
    let phi0 = [0.14, 0.14, 0.14];
    let m0 = [1.0e-5, 2.0e-5, 0.0];

    let r0 = snap.measure_and_update(0.5, &t0, &phi0, &m0, 1e-12);
    assert_eq!(r0.max_delta_temp_k, 0.0);

    let t1 = [303.0, 311.5, 320.0];
    let phi1 = [0.142, 0.14, 0.14];
    let m1 = [1.2e-5, 2.0e-5, 0.0];
    let r1 = snap.measure_and_update(0.5, &t1, &phi1, &m1, 1e-12);

    assert!((r1.max_delta_temp_k - 3.0).abs() < 1e-12);
    assert!((r1.max_temp_rate_k_s - 6.0).abs() < 1e-12);
    assert!((r1.max_delta_phi - 0.002).abs() < 1e-12);
    assert!((r1.max_phi_rate_s - 0.004).abs() < 1e-12);
    assert!((r1.max_rel_delta_mdot - (0.2e-5 / 1.2e-5)).abs() < 1e-12);
}

#[test]
fn conservation_tracker_closes_exact_synthetic_budget() {
    let _mpi = mpi_test_guard();
    let cv0 = OpenChannelCvFluxes {
        mass_cv: 0.10,
        energy_cv: 2.5e4,
        mass_flux_up: 0.05,
        mass_flux_dn: 0.05,
        energy_flux_up: 1.5e4,
        energy_flux_dn: 1.5e4,
        area_up: 1.0,
        area_dn: 1.0,
    };
    let mut tr = MultirateConservationTracker::new(cv0, 1.0e6);

    // Step 1: dt = 0.5 s, q_gs = 1000 W, mdot_src = 2e-3 kg/s, edot_src = 600 W.
    // Gas CV gains 1e-4 kg and 50 J; net mass outflow = mdot_src - dM_cv/dt,
    // net energy outflow = edot_src - q_gs - dE_cv/dt.
    // Solid gains q_gs * dt = 500 J.
    let dt = 0.5;
    let q_gs = 1000.0;
    let mdot_src = 2.0e-3;
    let edot_src = 600.0;
    let dm_cv = 1.0e-4;
    let de_cv = 50.0;
    let cv1 = OpenChannelCvFluxes {
        mass_cv: cv0.mass_cv + dm_cv,
        energy_cv: cv0.energy_cv + de_cv,
        mass_flux_up: 0.05,
        mass_flux_dn: 0.05 + mdot_src - dm_cv / dt,
        energy_flux_up: 1.5e4,
        energy_flux_dn: 1.5e4 + edot_src - q_gs - de_cv / dt,
        area_up: 1.0,
        area_dn: 1.0,
    };
    tr.record_exchange(cv1, 1.0e6 + q_gs * dt, dt, q_gs, 0.0, mdot_src, edot_src);

    assert!(tr.rel_mass_balance_error() < 1e-14);
    assert!(tr.rel_solid_energy_balance_error() < 1e-14);
    assert!(tr.rel_coupled_energy_balance_error() < 1e-14);
}

#[test]
fn multirate_coupled_slab_exchanges_fraction_drag_heat_and_mass_sources() {
    let _mpi = mpi_test_guard();
    // End-to-end integration test: porous slab in hot compressible flow with
    // characteristic BCs, Darcy-Forchheimer drag, LTNE heat transfer (with
    // PointImplicitLtnePlugin), solid conduction, and non-zero point mass &
    // energy release, driven by MultirateDriver with DualTime BDF1.
    let nx = 24usize;
    let lx = 0.24;
    let dx = lx / nx as f64;
    let slab_i0 = 6usize;
    let slab_i1 = 18usize;
    let n_pts = slab_i1 - slab_i0;

    let phi = 0.14;
    let eps_slab = 1.0 - phi;
    let t_s0 = 300.0;
    let t_in = 500.0;
    let p_out = 101_325.0;
    let u_in = 4.0;
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let rho_in = p_out / (R_GAS * t_in);
    let mu_g = 2.0e-5;

    // Characteristic inflow stagnation state corresponding to (p_out, t_in, u_in).
    let t0_in = t_in + 0.5 * u_in * u_in / c_p;
    let p0_in = p_out * (t0_in / t_in).powf(gamma / (gamma - 1.0)) + 200.0;

    let points: Vec<PeriPoint> = (slab_i0..slab_i1)
        .map(|i| PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: phi * dx,
        })
        .collect();

    let domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [lx, 1.0, 1.0],
        size: [lx, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    };

    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: 5.0,
        heat_capacity: Some(1.5e6),
        initial_temperature: t_s0,
        surface_correction: true,
        dt: Some(0.05),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let mut peri = build_peri_thermal_subapp(&points, 1200.0, 0.05, th_cfg, 2.01 * dx, domain);

    // Attach a non-zero point gas mass & energy source (solid -> gas).
    let mut msrc = PeriPointMassSource::with_capacity(n_pts);
    let mdot_per_pt = 2.0e-4; // kg/s per point
    let h_inj = c_p * 400.0;
    msrc.set_mass_and_specific_energy(&vec![mdot_per_pt; n_pts], &vec![h_inj; n_pts]);
    peri.add_resource(msrc);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        CharacteristicSubsonicInflow::isentropic(p0_in, t0_in, gamma, R_GAS),
    );
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(p_out, R_GAS, 0.25),
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let x0 = slab_i0 as f64 * dx;
    let x1 = slab_i1 as f64 * dx;
    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let e = if x[0] >= x0 && x[0] <= x1 {
                eps_slab
            } else {
                1.0
            };
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t_in)) * e
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu_g,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 50.0,
    });
    let heat_corr = HeatTransferCorrelation::ConstantSurface {
        h_sf: 200.0,
        a_s: 200.0,
    };
    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 6_000,
        min_substeps: 10,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-7,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let spec = MultirateExchangeSpec {
        porosity: por_cfg,
        drag: Some(drag_cfg),
        heat: Some(heat_corr),
        point_implicit_ltne: true,
        mass_source: true,
    };

    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(perm), qs_cfg);

    let global_grid = GlobalUniformGrid::uniform([nx, 1, 1], [0.0, 0.0, 0.0], [lx, 1.0, 1.0]);
    let cv_spec = OpenChannelCvSpec::x_span(2, nx - 2);

    let mr_cfg = MultirateConfig {
        policy: ExchangeIntervalPolicy::Adaptive(AdaptiveExchangeConfig {
            dt_exch_init: 0.25,
            dt_exch_min: 0.05,
            dt_exch_max: 1.0,
            max_temp_change_k: 4.0,
            ..AdaptiveExchangeConfig::default()
        }),
        dt_solid_max: 0.05,
        quasi_steady: qs_cfg,
    };

    let mut driver = MultirateDriver::new(mr_cfg).with_open_channel_cv(global_grid, cv_spec);
    let mut reports = Vec::new();
    driver.advance_to(&mut parent, 2.0, |rep| reports.push(*rep));

    assert!(
        (driver.total_solid_time() - 2.0).abs() < 1e-9,
        "did not reach t_end=2.0: {}",
        driver.total_solid_time()
    );
    assert!(!reports.is_empty());
    for rep in &reports {
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "exchange {} failed to converge: {:?}",
            rep.exchange_index,
            rep.cfd_report
        );
        assert!(rep.q_gs_watts > 0.0, "expected positive heating into solid");
        assert!(
            (rep.mdot_src_kg_s - n_pts as f64 * mdot_per_pt).abs() < 1e-12,
            "mass source mismatch: {} vs {}",
            rep.mdot_src_kg_s,
            n_pts as f64 * mdot_per_pt
        );
        assert!(rep.axial_force_x > 0.0, "expected positive axial drag force");
    }

    // Solid must have heated up cleanly.
    let ts_mean: f64 = inspect_subapp_resource::<AtomDataRegistry, f64>(&parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
        th.temperature[..n_pts].iter().sum::<f64>() / n_pts as f64
    });
    assert!(
        ts_mean > t_s0 + 1.0 && ts_mean < t_in,
        "unexpected final solid mean temperature: {ts_mean} K"
    );

    // Check global mass and coupled energy conservation over the full run.
    let cons = driver.conservation.expect("conservation tracker active");
    assert!(
        cons.rel_mass_balance_error() < 1e-4,
        "mass conservation error too large: {:.3e}",
        cons.rel_mass_balance_error()
    );
    assert!(
        cons.rel_solid_energy_balance_error() < 1e-12,
        "solid energy conservation error too large: {:.3e}",
        cons.rel_solid_energy_balance_error()
    );
    assert!(
        cons.rel_coupled_energy_balance_error() < 1e-4,
        "coupled energy conservation error too large: {:.3e}",
        cons.rel_coupled_energy_balance_error()
    );

    // Verify gas state stayed physical everywhere.
    let min_t_gas = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            (0..nx)
                .map(|i| {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c]))).t
                })
                .fold(f64::INFINITY, f64::min)
        })
    });
    assert!(min_t_gas > 250.0 && min_t_gas < 600.0, "unphysical gas T={min_t_gas}");
}

fn build_test_coupled_slab(nx: usize, slab_i0: usize, slab_i1: usize, qs_cfg: QuasiSteadyConfig) -> App {
    build_releasing_slab(nx, slab_i0, slab_i1, qs_cfg, None)
}

/// The same slab; with `release` [kg/s] each point releases gas, and the gas has two species: 0.3 of A
/// enters, and the released gas holds 0.1 of A.
fn build_releasing_slab(
    nx: usize,
    slab_i0: usize,
    slab_i1: usize,
    qs_cfg: QuasiSteadyConfig,
    release: Option<f64>,
) -> App {
    let lx = 0.24;
    let dx = lx / nx as f64;
    let phi = 0.14;
    let eps_slab = 1.0 - phi;
    let t_s0 = 300.0;
    let t_in = 500.0;
    let p_out = 101_325.0;
    let u_in = 4.0;
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let rho_in = p_out / (R_GAS * t_in);
    let mu_g = 2.0e-5;
    let t0_in = t_in + 0.5 * u_in * u_in / c_p;
    let p0_in = p_out * (t0_in / t_in).powf(gamma / (gamma - 1.0)) + 200.0;

    let points: Vec<PeriPoint> = (slab_i0..slab_i1)
        .map(|i| PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: phi * dx,
        })
        .collect();

    let domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [lx, 1.0, 1.0],
        size: [lx, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    };

    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: 5.0,
        heat_capacity: Some(1.5e6),
        initial_temperature: t_s0,
        surface_correction: true,
        dt: Some(0.05),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let mut peri = build_peri_thermal_subapp(&points, 1200.0, 0.05, th_cfg, 2.01 * dx, domain);
    if let Some(rate) = release {
        let n = points.len();
        let mut source = PeriPointMassSource::with_capacity(n);
        source.set_mass_and_specific_energy(&vec![rate; n], &vec![c_p * t_in; n]);
        peri.add_resource(source);
    }

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        CharacteristicSubsonicInflow::isentropic(p0_in, t0_in, gamma, R_GAS),
    );
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(p_out, R_GAS, 0.25),
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let x0 = slab_i0 as f64 * dx;
    let x1 = slab_i1 as f64 * dx;
    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let e = if x[0] >= x0 && x[0] <= x1 {
                eps_slab
            } else {
                1.0
            };
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t_in)) * e
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    if release.is_some() {
        let kind = |name| SpeciesProperties::constant_diffusivity(name, 0.030, 1e-5);
        let mut species = PorousSpeciesConfig::new(vec![kind("A"), kind("B")], vec![0.3, 0.7])
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_solid_evolution(1200.0, false)
            .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Dirichlet(vec![0.3, 0.7]))
            .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient);
        species.boundaries[2..].fill(SpeciesBoundaryCondition::Periodic);
        let mut source = PointMassEnergySourceField::default();
        source.set_composition(&[0.1, 0.9]);
        cfd.add_resource(source);
        cfd.add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(species));
    }

    let spec = MultirateExchangeSpec {
        porosity: PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap {
                periodic: [false, true, true],
            },
            eps_min: 1e-6,
        },
        drag: Some(DragConfig {
            viscosity: mu_g,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::PointImplicit,
        }),
        heat: Some(HeatTransferCorrelation::ConstantSurface {
            h_sf: 200.0,
            a_s: 200.0,
        }),
        point_implicit_ltne: true,
        mass_source: release.is_some(),
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 50.0,
    });

    couple_peri_cfd_multirate(peri, cfd, spec, Some(perm), qs_cfg)
}

/// The driver deposits the released gas anew in every step; its composition holds all the same.
#[test]
fn released_gas_keeps_its_composition_in_the_driver() {
    let _mpi = mpi_test_guard();
    let (nx, rate) = (24, 2.0e-2);
    let relax = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        max_substeps: 40_000,
        min_substeps: 40_000,
        ..Default::default()
    };
    let mut parent = build_releasing_slab(nx, 6, 18, relax, Some(rate));
    let mut driver = MultirateDriver::new(MultirateConfig {
        policy: ExchangeIntervalPolicy::Fixed { dt_exch: 0.05 },
        dt_solid_max: 0.05,
        quasi_steady: relax,
    });
    for _ in 0..2 {
        driver.step(&mut parent, 0.05);
    }
    let last = inspect_subapp_resource::<UniformMesh, usize>(&parent, "cfd", |mesh| {
        let ng = mesh.n_ghost();
        mesh.idx_raw(nx - 1 + ng, ng, ng)
    });
    let outflow = inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
        reg.expect::<CfdState>("CfdState").u[last].rho_u
    });
    let released = 12.0 * rate / outflow;
    assert!(released > 0.05 && released < 0.9, "{released} of the outflow is released gas");
    inspect_subapp_resource::<PorousSpeciesState, ()>(&parent, "cfd", |state| {
        let (y, mixed) = (state.y_at(0, last), 0.3 - 0.2 * released);
        assert!((y - mixed).abs() < 2e-3, "outflow with {y} of A, not {mixed}");
        assert!(state.unmatched_gas.abs() < 1e-9, "{:e} without species", state.unmatched_gas);
    });
}

#[test]
fn relax_initial_gas_equilibrium_converges_without_advancing_solid_and_seeds_cleanly() {
    let _mpi = mpi_test_guard();
    let nx = 24usize;
    let slab_i0 = 6usize;
    let slab_i1 = 18usize;
    let n_pts = slab_i1 - slab_i0;

    let qs_dual = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 6_000,
        min_substeps: 10,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-4,
        abs_residual_tol: 1e-9,
        state_change_tol: 1e-8,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let mut parent = build_test_coupled_slab(nx, slab_i0, slab_i1, qs_dual);

    let ts_before: Vec<f64> =
        inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(&parent, "peri", |reg| {
            reg.expect::<PeriThermalAtom>("PeriThermalAtom").temperature[..n_pts].to_vec()
        });
    let u_before = snapshot_cfd_state(&parent);

    // Even when passed a DualTime config, `relax_initial_gas_equilibrium` must
    // relax in QuasiSteady mode and leave solid state, CFD clock, and parent
    // driver state completely untouched.
    let report = relax_initial_gas_equilibrium(&mut parent, &qs_dual);
    assert!(
        report.converged && !report.diverged,
        "initial gas equilibrium failed to converge: {:?}",
        report
    );
    assert!(report.substeps > 0);

    // Solid temperatures must be bit-for-bit unchanged (zero solid advance).
    let ts_after: Vec<f64> =
        inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(&parent, "peri", |reg| {
            reg.expect::<PeriThermalAtom>("PeriThermalAtom").temperature[..n_pts].to_vec()
        });
    assert_eq!(ts_before, ts_after, "solid temperature changed during t=0 gas relaxation");

    // CFD clock must remain at 0.0 and parent driver counters must be restored.
    let cfd_time = inspect_subapp_resource::<SolverState, f64>(&parent, "cfd", |s| s.time);
    assert_eq!(cfd_time, 0.0, "CFD clock shifted during initial equilibrium relaxation");
    {
        let ds = parent
            .get_resource_ref::<QuasiSteadyDriverState>()
            .expect("QuasiSteadyDriverState present");
        assert_eq!(ds.total_macro_steps, 0);
        assert_eq!(ds.total_substeps, 0);
        let restored_qs = parent
            .get_resource_ref::<QuasiSteadyConfig>()
            .expect("QuasiSteadyConfig present");
        assert!(matches!(
            restored_qs.mode,
            PorousFlowAdvanceMode::DualTime {
                order: DualTimeOrder::Bdf1,
                point_implicit_scale: true
            }
        ));
    }

    // Gas field must have relaxed from the uniform initial guess into a
    // physical steady profile (positive pressure drop across the slab).
    let u_eq = snapshot_cfd_state(&parent);
    assert_ne!(u_before, u_eq, "gas state did not evolve during relaxation");
    let dp_slab = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            let c_up = mesh.idx_raw(slab_i0 - 2 + ng, ng, ng);
            let c_dn = mesh.idx_raw(slab_i1 + 2 + ng, ng, ng);
            cell_intrinsic_pressure(&st, &por, &eos, c_up)
                - cell_intrinsic_pressure(&st, &por, &eos, c_dn)
        })
    });
    assert!(dp_slab > 10.0, "expected positive slab pressure drop after relaxation, got {dp_slab} Pa");

    // Seed a second freshly built coupled App and verify exact state transfer
    // and clock reset to 0.0.
    let parent2 = build_test_coupled_slab(nx, slab_i0, slab_i1, qs_dual);
    with_subapp_resource::<SolverState>(&parent2, "cfd", |s| {
        s.time = 1.25;
    });
    seed_cfd_state(&parent2, &u_eq);
    assert_eq!(snapshot_cfd_state(&parent2), u_eq);
    let cfd_time2 = inspect_subapp_resource::<SolverState, f64>(&parent2, "cfd", |s| s.time);
    assert_eq!(cfd_time2, 0.0);

    // Continuing with MultirateDriver on the relaxed parent must converge
    // cleanly and advance the solid.
    let mut driver = MultirateDriver::new(MultirateConfig {
        policy: ExchangeIntervalPolicy::Fixed { dt_exch: 0.1 },
        dt_solid_max: 0.05,
        quasi_steady: qs_dual,
    });
    let step_rep = driver.step(&mut parent, 0.1);
    assert!(step_rep.cfd_report.converged && !step_rep.cfd_report.diverged);
    assert!(step_rep.q_gs_watts > 0.0);
}

#[test]
#[should_panic(expected = "seed_cfd_state: length mismatch")]
fn seed_cfd_state_panics_on_length_mismatch() {
    let _mpi = mpi_test_guard();
    let qs_cfg = QuasiSteadyConfig::default();
    let parent = build_test_coupled_slab(16, 4, 12, qs_cfg);
    let wrong = vec![ConsVar::new(0.0, 0.0, 0.0, 0.0, 0.0); 3];
    seed_cfd_state(&parent, &wrong);
}

#[test]
fn porosity_rate_tracker_locks_macro_deps_dt_across_pseudo_substeps() {
    let _mpi = mpi_test_guard();
    let mut tr = PorosityRateTracker::default();
    let mut por = PorosityField::default();
    por.reset_pure_gas(4);
    por.eps = vec![0.86, 0.86, 0.86, 0.86];

    // Step 0: initialize snapshot -> deps_dt = 0.
    tr.record_and_update(&mut por, 0.0, true);
    assert!(por.deps_dt.iter().all(|&r| r == 0.0));

    // Macro step 1 of dt = 0.2 s where porosity compacts from 0.86 -> 0.84.
    tr.begin_macro_step(0.2);
    por.eps = vec![0.84, 0.84, 0.84, 0.84];
    for pseudo_step in 0..10 {
        tr.record_and_update(&mut por, 0.0 + 1e-5 * pseudo_step as f64, true);
        for &r in &por.deps_dt {
            assert!(
                (r - (-0.1)).abs() < 1e-14,
                "pseudo_step {pseudo_step}: expected locked deps_dt = -0.1, got {r}"
            );
        }
    }
    tr.end_macro_step();
}

/// Helper building a 2-D or 3-D deforming thermo-mechanical porous skeleton
/// (`peri_state` + `peri_thermal`) coupled to compressible Euler via
/// `couple_peri_cfd_multirate` with live `deps_dt != 0`.
fn run_deforming_thermo_mechanical_case(
    nx: usize,
    ny: usize,
    nz: usize,
    t_end: f64,
    dt_exch: f64,
) -> (f64, f64, f64, f64, f64, f64, f64) {
    let lx = 0.24;
    let dx = lx / nx as f64;
    let dy = if ny > 1 { dx } else { 1.0 };
    let dz = if nz > 1 { dx } else { 1.0 };
    let ly = ny as f64 * dy;
    let lz = nz as f64 * dz;
    let v_bulk = dx * dy * dz;

    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let clamp_layers = 2usize; // downstream clamped support collar
    let phi0 = 0.14;
    let eps0 = 1.0 - phi0;
    let gamma = 1.4;
    let cp = gamma * R_GAS / (gamma - 1.0);
    let p_out = 101_325.0;
    let t_s0 = 300.0;
    let t_in = 550.0;
    let u_in = 5.0;
    let dp_drive = 1500.0;
    let t0 = t_in + 0.5 * u_in * u_in / cp;
    let p0 = p_out * (t0 / t_in).powf(gamma / (gamma - 1.0)) + dp_drive;
    let rho_in = p_out / (R_GAS * t_in);

    let mut points = Vec::new();
    let mut clamped = Vec::new();
    let mut id = 1u64;
    for k in 0..nz {
        for j in 0..ny {
            for i in slab_i0..(slab_i1 + clamp_layers) {
                points.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * dx,
                        (j as f64 + 0.5) * dy,
                        (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(i >= slab_i1);
                id += 1;
            }
        }
    }

    let dim = if nz > 1 {
        Dim::Three
    } else if ny > 1 {
        Dim::Two
    } else {
        Dim::One
    };
    let horizon = 2.01 * dx;
    let spec_solid = StateSolidSpec {
        youngs_mod: 15_000.0,
        poisson_ratio: 0.20,
        bulk_density: phi0 * 1200.0,
        phi0,
        horizon,
        state_cfg: StateConfig {
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: if dim == Dim::Two {
                SurfaceCorrection::None
            } else {
                SurfaceCorrection::Directional
            },
            dim: dim.n(),
            ..Default::default()
        },
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx, ly, lz],
        periodic: [false, ny > 1, nz > 1],
        dt: 2.0e-4,
    };

    let mut collar = ClampCollar::new(clamped);
    collar.damping = 40.0;
    collar.uniaxial_x_only = false;

    let th_cfg = ThermalConfig {
        dim,
        conductivity: phi0 * 10.0,
        heat_capacity: Some(phi0 * 1.5e6),
        initial_temperature: t_s0,
        surface_correction: true,
        dt: Some(spec_solid.dt),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let peri = build_thermo_mechanical_peri_subapp(&points, &spec_solid, collar, th_cfg);

    let x0 = slab_i0 as f64 * dx;
    let x1 = slab_i1 as f64 * dx;
    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        CharacteristicSubsonicInflow::isentropic(p0, t0, gamma, R_GAS),
    );
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(p_out, R_GAS, 0.25),
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let e = if x[0] >= x0 && x[0] <= x1 { eps0 } else { 1.0 };
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t_in)) * e
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 6_000,
        min_substeps: 10,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-4,
        abs_residual_tol: 1e-5,
        state_change_tol: 1e-7,
        sync_physical_clock: true,
        zero_porosity_rate: false,
    };

    let spec = MultirateExchangeSpec {
        porosity: PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap {
                periodic: [false, ny > 1, nz > 1],
            },
            eps_min: 1e-6,
        },
        drag: Some(DragConfig {
            viscosity: 2.0e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::PointImplicit,
        }),
        heat: Some(HeatTransferCorrelation::WakaoKaguei {
            d_p: 4.0e-3,
            mu_g: 2.0e-5,
            k_g: 0.032,
            pr: 0.71,
        }),
        point_implicit_ltne: true,
        mass_source: false,
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 50.0,
    });

    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(perm), qs_cfg);
    let init_rep = relax_initial_gas_equilibrium(&mut parent, &qs_cfg);
    assert!(init_rep.converged && !init_rep.diverged);

    let global_grid = GlobalUniformGrid::uniform([nx, ny, nz], [0.0, 0.0, 0.0], [lx, ly, lz]);
    let mut driver = MultirateDriver::new_serial(MultirateConfig {
        policy: ExchangeIntervalPolicy::Fixed { dt_exch },
        dt_solid_max: spec_solid.dt,
        quasi_steady: qs_cfg,
    })
    .with_open_channel_cv(global_grid, OpenChannelCvSpec::x_span(2, nx - 2));

    let mut peak_deps_dt = 0.0_f64;
    let mut peak_w_comp = 0.0_f64;
    driver.advance_to(&mut parent, t_end, |rep| {
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "deforming exchange {} failed: {:?}",
            rep.exchange_index,
            rep.cfd_report
        );
        peak_deps_dt = peak_deps_dt.max(rep.max_abs_deps_dt);
        peak_w_comp = peak_w_comp.max(rep.compaction_work_watts.abs());
    });

    // Measure axial displacement & heating of free points.
    let (max_ux, mean_dts) = inspect_subapp_resource::<Atom, (f64, f64)>(&parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, (f64, f64)>(&parent, "peri", |reg| {
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            let n = atoms.nlocal() as usize;
            let mut max_u = 0.0_f64;
            let mut sum_dt = 0.0_f64;
            let mut n_free = 0usize;
            for i in 0..n {
                let ux = atoms.pos[i][0] - pd.ref_pos[i][0];
                max_u = max_u.max(ux);
                if pd.ref_pos[i][0] < x1 {
                    sum_dt += th.temperature[i] - t_s0;
                    n_free += 1;
                }
            }
            (max_u, sum_dt / n_free.max(1) as f64)
        })
    });

    let cons = driver.conservation.unwrap();
    (
        peak_deps_dt,
        peak_w_comp,
        max_ux,
        mean_dts,
        cons.rel_mass_balance_error(),
        cons.rel_solid_energy_balance_error(),
        cons.rel_coupled_energy_balance_error(),
    )
}

#[test]
fn thermo_mechanical_2d_deforming_multirate_live_deps_dt() {
    let _mpi = mpi_test_guard();
    let (peak_deps_dt, peak_w_comp, max_ux, mean_dts, mass_err, solid_e_err, coupled_e_err) =
        run_deforming_thermo_mechanical_case(16, 6, 1, 0.20, 0.04);
    assert!(
        peak_deps_dt > 1e-4,
        "expected live deps_dt != 0 during 2-D compaction, got {peak_deps_dt:.3e}"
    );
    assert!(
        peak_w_comp > 0.0,
        "expected nonzero compaction work rate, got {peak_w_comp:.3e}"
    );
    assert!(
        max_ux > 1e-4,
        "expected positive downstream compaction displacement, got {max_ux:.3e} m"
    );
    assert!(
        mean_dts > 0.5,
        "expected solid heating during 2-D coupled run, got {mean_dts:.3e} K"
    );
    assert!(
        mass_err < 1e-4,
        "2-D deforming mass balance error too large: {mass_err:.3e}"
    );
    assert!(
        solid_e_err < 1e-12,
        "2-D deforming solid energy balance error too large: {solid_e_err:.3e}"
    );
    assert!(
        coupled_e_err < 1e-3,
        "2-D deforming coupled energy balance error too large: {coupled_e_err:.3e}"
    );
}

#[test]
fn thermo_mechanical_3d_deforming_multirate_live_deps_dt() {
    let _mpi = mpi_test_guard();
    let (peak_deps_dt, peak_w_comp, max_ux, mean_dts, mass_err, solid_e_err, coupled_e_err) =
        run_deforming_thermo_mechanical_case(16, 6, 6, 0.16, 0.04);
    assert!(
        peak_deps_dt > 1e-4,
        "expected live deps_dt != 0 during 3-D compaction, got {peak_deps_dt:.3e}"
    );
    assert!(
        peak_w_comp > 0.0,
        "expected nonzero 3-D compaction work rate, got {peak_w_comp:.3e}"
    );
    assert!(
        max_ux > 1e-4,
        "expected positive 3-D downstream compaction displacement, got {max_ux:.3e} m"
    );
    assert!(
        mean_dts > 0.5,
        "expected solid heating during 3-D coupled run, got {mean_dts:.3e} K"
    );
    assert!(
        mass_err < 1e-4,
        "3-D deforming mass balance error too large: {mass_err:.3e}"
    );
    assert!(
        solid_e_err < 1e-12,
        "3-D deforming solid energy balance error too large: {solid_e_err:.3e}"
    );
    assert!(
        coupled_e_err < 1e-3,
        "3-D deforming coupled energy balance error too large: {coupled_e_err:.3e}"
    );
}
