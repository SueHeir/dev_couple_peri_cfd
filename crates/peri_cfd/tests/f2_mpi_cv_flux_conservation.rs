#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration tests for the open-channel control-volume
//! mass and energy flux conservation diagnostic in `peri_cfd::quasi_steady`.
//!
//! Verifies across 1, 2, and 4 ranks that:
//! 1. `measure_open_channel_cv_fluxes` on a 3-D MPI-decomposed mesh with
//!    spatially varying porosity and 3-D velocity/pressure profiles matches a
//!    serial 1-rank oracle to machine precision on every rank along all 3 axes.
//! 2. `measure_subapp_open_channel_cv_fluxes` + `OpenChannelCvBalanceTracker`
//!    on a live converged quasi-steady porous-slab channel flow (adiabatic
//!    Darcy-Forchheimer drag) is rank-invariant and conserves mass and total
//!    enthalpy across 1, 2, and 4 ranks.
//! 3. With a steady internal volumetric mass & energy source (`PointMassEnergySourceField`)
//!    inside the control volume, the net downstream-minus-upstream mass and
//!    total-enthalpy fluxes match the injected rates so the open-channel
//!    conservation budget closes cleanly across 1, 2, and 4 ranks.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_cv_flux_conservation`

use std::any::TypeId;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::PrimVar;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, MeshScheduleSet,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_multi::{MultiAppExt, SubApps};
use peri_cfd::prelude::*;

struct SerialCommPlugin;

impl Plugin for SerialCommPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    }
}

fn assert_fluxes_close(
    label: &str,
    rank: i32,
    size: i32,
    got: &OpenChannelCvFluxes,
    exp: &OpenChannelCvFluxes,
    tol: f64,
) {
    let check = |name: &str, a: f64, b: f64| {
        let rel = (a - b).abs() / b.abs().max(1e-30);
        assert!(
            rel <= tol,
            "rank {rank}/{size} {label} {name} mismatch: got={a:.12e}, exp={b:.12e}, rel={rel:.3e} > {tol:.1e}"
        );
    };
    check("mass_cv", got.mass_cv, exp.mass_cv);
    check("energy_cv", got.energy_cv, exp.energy_cv);
    check("mass_flux_up", got.mass_flux_up, exp.mass_flux_up);
    check("mass_flux_dn", got.mass_flux_dn, exp.mass_flux_dn);
    check("energy_flux_up", got.energy_flux_up, exp.energy_flux_up);
    check("energy_flux_dn", got.energy_flux_dn, exp.energy_flux_dn);
    check("area_up", got.area_up, exp.area_up);
    check("area_dn", got.area_dn, exp.area_dn);
}

#[allow(clippy::too_many_arguments)]
fn build_porous_channel_parent(
    cfg_mesh: UniformMeshConfig,
    pts: Vec<PeriPoint>,
    law: PermeabilityLaw,
    u_in: f64,
    p_out: f64,
    t0: f64,
    phi: f64,
    use_mpi: bool,
    point_sources: Option<(Vec<PeriPoint>, Vec<f64>, Vec<f64>)>,
) -> App {
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let eps = 1.0 - phi;
    let rho_in = p_out / (R_GAS * t0);
    let global_grid = GlobalUniformGrid::from_mesh_config(&cfg_mesh);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho_in,
            u: u_in,
            v: 0.0,
            w: 0.0,
            t: t0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    if use_mpi {
        cfd.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        });
    } else {
        cfd.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(cfg_mesh));
    }

    cfd.add_plugins(CfdStatePlugin::new(init_gas))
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
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

    if point_sources.is_some() {
        cfd.add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());
    }

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    cfd.add_resource(porosity_cfg);
    cfd.add_resource(PeriPointSet { points: pts.clone() });
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    cfd.add_resource(PorosityRateTracker::default());
    cfd.add_resource(DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    });
    cfd.add_resource(PointPermeability::uniform(law));
    cfd.add_resource(InterphaseForceField::default());
    cfd.add_resource(MpiCouplingBuffers::default());

    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    let mut parent = App::new();
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.prepare();
    if let Some(cell) = parent.resource_cell(TypeId::of::<SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<SubApps>() {
            subs.prepare("cfd");
        }
    }

    // Deposit steady point mass/energy rates into the CFD field if requested.
    if let Some((all_pts, mass_rates, energy_rates)) = point_sources {
        inspect_subapp_resource::<UniformMesh, ()>(&parent, "cfd", |mesh| {
            with_subapp_resource::<PointMassEnergySourceField>(&parent, "cfd", |src| {
                deposit_point_mass_energy_rates_global(
                    mesh,
                    &global_grid,
                    &all_pts,
                    &mass_rates,
                    &energy_rates,
                    porosity_cfg,
                    src,
                );
            });
        });
    }

    parent
}

#[test]
fn mpi_cv_flux_conservation_all_checks() {
    let comm = CommHandle::new();
    let rank = comm.rank();
    let size = comm.size();
    let serial_comm = CommHandle::serial();

    // ── Part 1: 3-D analytic spatially varying field, all 3 axes ─────────────
    let cfg_3d = UniformMeshConfig {
        nx: 16,
        ny: 4,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, -0.4, 0.2],
        bounds_hi: [1.6, 0.4, 1.0],
        ..Default::default()
    };
    let grid_3d = GlobalUniformGrid::from_mesh_config(&cfg_3d);

    let init_3d = |x: Vec3| {
        let eos = IdealGas::air();
        let eps = 0.60 + 0.12 * x[0] - 0.08 * x[1] + 0.06 * x[2];
        let rho = 1.15 + 0.15 * x[0] + 0.08 * x[1] - 0.05 * x[2];
        let u = 10.0 + 2.5 * x[0] - 1.5 * x[1] + 0.7 * x[2];
        let v = -3.0 + 1.2 * x[1] + 0.4 * x[2];
        let w = 2.0 + 0.9 * x[2] - 0.3 * x[0];
        let p = 1.01e5 + 3.0e3 * x[0] - 8.0e2 * x[1] + 4.0e2 * x[2];
        let t = p / (rho * R_GAS);
        eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t)) * eps
    };
    let por_3d = |x: Vec3| 0.60 + 0.12 * x[0] - 0.08 * x[1] + 0.06 * x[2];

    let mut mpi_app = App::new();
    mpi_app
        .add_plugins(FieldDefaultPlugins {
            mesh: cfg_3d.clone(),
        })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(init_3d))
        .add_plugins(PorosityPlugin::prescribed(por_3d))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    mpi_app.prepare();
    {
        let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        por.set_prescribed(&*mesh, por_3d);
    }

    let mut serial_app = App::new();
    serial_app
        .add_plugins(SerialCommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(cfg_3d))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(init_3d))
        .add_plugins(PorosityPlugin::prescribed(por_3d))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    serial_app.prepare();
    {
        let mesh = serial_app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = serial_app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        por.set_prescribed(&*mesh, por_3d);
    }

    let specs_3d = [
        OpenChannelCvSpec::new(0, 2, 13),
        OpenChannelCvSpec::new(0, 4, 12), // faces sit directly on 2/4-rank x boundaries
        OpenChannelCvSpec::new(1, 1, 3),
        OpenChannelCvSpec::new(2, 0, 3),
    ];
    for spec in &specs_3d {
        let got = measure_app_open_channel_cv_fluxes(&comm, &mpi_app, &grid_3d, spec);
        let oracle = measure_app_open_channel_cv_fluxes(&serial_comm, &serial_app, &grid_3d, spec);
        assert_fluxes_close(
            &format!("3d_axis_{}", spec.axis),
            rank,
            size,
            &got,
            &oracle,
            1e-12,
        );

        let got_muscl = measure_app_open_channel_cv_fluxes_muscl(&comm, &mpi_app, &grid_3d, spec);
        let oracle_muscl =
            measure_app_open_channel_cv_fluxes_muscl(&serial_comm, &serial_app, &grid_3d, spec);
        assert_fluxes_close(
            &format!("3d_muscl_axis_{}_[{},{})", spec.axis, spec.i_up, spec.i_dn),
            rank,
            size,
            &got_muscl,
            &oracle_muscl,
            1e-12,
        );

        // Cross-rank bitwise/roundoff consensus check.
        let min_m = comm.all_reduce_min(got.mass_cv);
        let max_m = comm.all_reduce_max(got.mass_cv);
        assert!(
            (max_m - min_m).abs() <= 1e-13 * oracle.mass_cv.abs().max(1.0),
            "rank {rank}/{size} axis={} mass_cv rank disagreement: min={min_m}, max={max_m}",
            spec.axis
        );
        let min_fm = comm.all_reduce_min(got_muscl.mass_flux_up);
        let max_fm = comm.all_reduce_max(got_muscl.mass_flux_up);
        assert!(
            (max_fm - min_fm).abs() <= 1e-13 * oracle_muscl.mass_flux_up.abs().max(1.0),
            "rank {rank}/{size} axis={} muscl mass_flux_up rank disagreement: min={min_fm}, max={max_fm}",
            spec.axis
        );
    }

    // ── Part 2: Live quasi-steady adiabatic porous-slab flow (1/2/4 ranks) ───
    let nx = 40;
    let lx = 0.20;
    let ly = 0.02;
    let lz = 0.02;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let phi = 0.14;
    let u_in = 30.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let dt_solid = 1.0e-3;

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    let cfg_1d = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let grid_1d = GlobalUniformGrid::from_mesh_config(&cfg_1d);
    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-6,
        forchheimer: 50.0,
    };

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.05,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 8_000,
        min_substeps: 20,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: 1e-10,
        abs_residual_tol: 1e-11,
        state_change_tol: 1e-10,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let local_pts: Vec<PeriPoint> = pts
        .iter()
        .enumerate()
        .filter(|(idx, _)| (*idx as i32 % size) == rank)
        .map(|(_, p)| *p)
        .collect();

    let parent_mpi = build_porous_channel_parent(
        cfg_1d.clone(),
        local_pts.clone(),
        law.clone(),
        u_in,
        p_out,
        t0,
        phi,
        true,
        None,
    );
    let parent_ser = build_porous_channel_parent(
        cfg_1d.clone(),
        pts.clone(),
        law.clone(),
        u_in,
        p_out,
        t0,
        phi,
        false,
        None,
    );

    let advance = |parent: &App| {
        let cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let mut br = cell.borrow_mut();
        let subs = br.downcast_mut::<SubApps>().unwrap();
        advance_subapp_quasi_steady(subs, "cfd", dt_solid, &qs_cfg)
    };

    let rep_mpi = advance(&parent_mpi);
    let rep_ser = advance(&parent_ser);
    assert!(
        rep_mpi.converged && rep_ser.converged,
        "rank {rank}/{size}: adiabatic porous slab did not converge: mpi={rep_mpi:?}, ser={rep_ser:?}"
    );

    let spec_1d = OpenChannelCvSpec::from_coords(&grid_1d, 0, 0.03, 0.17, 2);
    let f0_mpi =
        measure_subapp_open_channel_cv_fluxes(&comm, &parent_mpi, "cfd", &grid_1d, &spec_1d);
    let f0_ser = measure_subapp_open_channel_cv_fluxes(
        &serial_comm,
        &parent_ser,
        "cfd",
        &grid_1d,
        &spec_1d,
    );

    assert_fluxes_close("adiabatic_slab", rank, size, &f0_mpi, &f0_ser, 1e-10);
    assert!(
        f0_mpi.steady_mass_rel_imbalance() < 5e-3,
        "rank {rank}/{size}: adiabatic steady mass imbalance {}",
        f0_mpi.steady_mass_rel_imbalance()
    );
    assert!(
        f0_mpi.steady_energy_rel_imbalance() < 5e-3,
        "rank {rank}/{size}: adiabatic steady energy imbalance {}",
        f0_mpi.steady_energy_rel_imbalance()
    );

    // Discrete MUSCL + Riemann face-flux sampling on the same converged
    // adiabatic porous-slab flow: must match serial oracle and telescope to
    // solver residual precision (~O(N_cv * (c/u) * abs_residual_tol)),
    // including when faces sit directly on 4-rank MPI boundaries
    // (i_up = 10, i_dn = 30 on nx = 40).
    for (label, cv_spec) in [
        ("adiabatic_slab_muscl", spec_1d),
        (
            "adiabatic_slab_muscl_rank_seam",
            OpenChannelCvSpec::x_span(slab_i0, slab_i1),
        ),
    ] {
        let fm_mpi = measure_subapp_open_channel_cv_fluxes_muscl(
            &comm,
            &parent_mpi,
            "cfd",
            &grid_1d,
            &cv_spec,
        );
        let fm_ser = measure_subapp_open_channel_cv_fluxes_muscl(
            &serial_comm,
            &parent_ser,
            "cfd",
            &grid_1d,
            &cv_spec,
        );
        assert_fluxes_close(label, rank, size, &fm_mpi, &fm_ser, 1e-10);
        assert!(
            fm_mpi.steady_mass_rel_imbalance() < 1e-7,
            "rank {rank}/{size}: {label} steady mass imbalance {}",
            fm_mpi.steady_mass_rel_imbalance()
        );
        assert!(
            fm_mpi.steady_energy_rel_imbalance() < 1e-7,
            "rank {rank}/{size}: {label} steady energy imbalance {}",
            fm_mpi.steady_energy_rel_imbalance()
        );
    }

    let f0_muscl_mpi =
        measure_subapp_open_channel_cv_fluxes_muscl(&comm, &parent_mpi, "cfd", &grid_1d, &spec_1d);
    let mut tracker = OpenChannelCvBalanceTracker::new(f0_mpi);
    let mut muscl_tracker = OpenChannelCvBalanceTracker::new(f0_muscl_mpi);
    for _ in 0..2 {
        let r = advance(&parent_mpi);
        assert!(r.converged);
        let snap =
            measure_subapp_open_channel_cv_fluxes(&comm, &parent_mpi, "cfd", &grid_1d, &spec_1d);
        tracker.record_step(snap, dt_solid, 0.0, 0.0);
        let snap_muscl = measure_subapp_open_channel_cv_fluxes_muscl(
            &comm,
            &parent_mpi,
            "cfd",
            &grid_1d,
            &spec_1d,
        );
        muscl_tracker.record_step(snap_muscl, dt_solid, 0.0, 0.0);
    }
    assert!(
        tracker.mass_rel_error(0.0) < 5e-3,
        "rank {rank}/{size}: adiabatic tracker mass_rel_error={}",
        tracker.mass_rel_error(0.0)
    );
    assert!(
        tracker.energy_rel_error(0.0) < 5e-3,
        "rank {rank}/{size}: adiabatic tracker energy_rel_error={}",
        tracker.energy_rel_error(0.0)
    );
    assert!(
        muscl_tracker.mass_rel_error(0.0) < 1e-7,
        "rank {rank}/{size}: adiabatic MUSCL tracker mass_rel_error={}",
        muscl_tracker.mass_rel_error(0.0)
    );
    assert!(
        muscl_tracker.energy_rel_error(0.0) < 1e-7,
        "rank {rank}/{size}: adiabatic MUSCL tracker energy_rel_error={}",
        muscl_tracker.energy_rel_error(0.0)
    );

    // ── Part 3: Live porous-slab flow with internal mass & energy source ─────
    // Inject 5% of incoming mass flux and corresponding enthalpy uniformly
    // across the porous slab (all points lie strictly inside [i_up, i_dn)).
    let total_m_dot_inj = 0.05 * f0_ser.mass_flux_up;
    let h_inj = 1004.5 * 450.0; // J/kg
    let total_e_dot_inj = total_m_dot_inj * h_inj;
    let n_pts = pts.len() as f64;
    let m_rates = vec![total_m_dot_inj / n_pts; pts.len()];
    let e_rates = vec![total_e_dot_inj / n_pts; pts.len()];

    let parent_src_mpi = build_porous_channel_parent(
        cfg_1d.clone(),
        local_pts,
        law.clone(),
        u_in,
        p_out,
        t0,
        phi,
        true,
        Some((pts.clone(), m_rates.clone(), e_rates.clone())),
    );
    let parent_src_ser = build_porous_channel_parent(
        cfg_1d,
        pts.clone(),
        law,
        u_in,
        p_out,
        t0,
        phi,
        false,
        Some((pts, m_rates, e_rates)),
    );

    let rep_src_mpi = advance(&parent_src_mpi);
    let rep_src_ser = advance(&parent_src_ser);
    assert!(
        rep_src_mpi.converged && rep_src_ser.converged,
        "rank {rank}/{size}: source porous slab did not converge: mpi={rep_src_mpi:?}, ser={rep_src_ser:?}"
    );

    let fs0_mpi =
        measure_subapp_open_channel_cv_fluxes(&comm, &parent_src_mpi, "cfd", &grid_1d, &spec_1d);
    let fs0_ser = measure_subapp_open_channel_cv_fluxes(
        &serial_comm,
        &parent_src_ser,
        "cfd",
        &grid_1d,
        &spec_1d,
    );
    assert_fluxes_close("source_slab", rank, size, &fs0_mpi, &fs0_ser, 1e-10);

    // Net outflow rate must match the injected mass and energy rates.
    let rel_m_src = (fs0_mpi.net_mass_outflow_rate() - total_m_dot_inj).abs()
        / f0_ser.mass_flux_up.abs().max(1e-30);
    let rel_e_src = (fs0_mpi.net_energy_outflow_rate() - total_e_dot_inj).abs()
        / f0_ser.energy_flux_up.abs().max(1e-30);
    assert!(
        rel_m_src < 5e-3,
        "rank {rank}/{size}: steady mass source balance rel_err={rel_m_src:.3e} (net={}, inj={})",
        fs0_mpi.net_mass_outflow_rate(),
        total_m_dot_inj
    );
    assert!(
        rel_e_src < 5e-3,
        "rank {rank}/{size}: steady energy source balance rel_err={rel_e_src:.3e} (net={}, inj={})",
        fs0_mpi.net_energy_outflow_rate(),
        total_e_dot_inj
    );

    // Discrete MUSCL + Riemann face-flux sampling with internal volumetric
    // mass & energy sources: net outflow must telescope to the exact injected
    // rates to solver residual precision across 1/2/4 ranks.
    let fs0_muscl_mpi = measure_subapp_open_channel_cv_fluxes_muscl(
        &comm,
        &parent_src_mpi,
        "cfd",
        &grid_1d,
        &spec_1d,
    );
    let fs0_muscl_ser = measure_subapp_open_channel_cv_fluxes_muscl(
        &serial_comm,
        &parent_src_ser,
        "cfd",
        &grid_1d,
        &spec_1d,
    );
    assert_fluxes_close(
        "source_slab_muscl",
        rank,
        size,
        &fs0_muscl_mpi,
        &fs0_muscl_ser,
        1e-10,
    );
    let rel_m_src_muscl = (fs0_muscl_mpi.net_mass_outflow_rate() - total_m_dot_inj).abs()
        / f0_ser.mass_flux_up.abs().max(1e-30);
    let rel_e_src_muscl = (fs0_muscl_mpi.net_energy_outflow_rate() - total_e_dot_inj).abs()
        / f0_ser.energy_flux_up.abs().max(1e-30);
    assert!(
        rel_m_src_muscl < 1e-7,
        "rank {rank}/{size}: MUSCL steady mass source balance rel_err={rel_m_src_muscl:.3e} (net={}, inj={})",
        fs0_muscl_mpi.net_mass_outflow_rate(),
        total_m_dot_inj
    );
    assert!(
        rel_e_src_muscl < 1e-7,
        "rank {rank}/{size}: MUSCL steady energy source balance rel_err={rel_e_src_muscl:.3e} (net={}, inj={})",
        fs0_muscl_mpi.net_energy_outflow_rate(),
        total_e_dot_inj
    );

    let mut src_tracker = OpenChannelCvBalanceTracker::new(fs0_mpi);
    let mut src_muscl_tracker = OpenChannelCvBalanceTracker::new(fs0_muscl_mpi);
    for _ in 0..2 {
        let r = advance(&parent_src_mpi);
        assert!(r.converged);
        let snap = measure_subapp_open_channel_cv_fluxes(
            &comm,
            &parent_src_mpi,
            "cfd",
            &grid_1d,
            &spec_1d,
        );
        src_tracker.record_step(
            snap,
            dt_solid,
            total_m_dot_inj * dt_solid,
            total_e_dot_inj * dt_solid,
        );
        let snap_muscl = measure_subapp_open_channel_cv_fluxes_muscl(
            &comm,
            &parent_src_mpi,
            "cfd",
            &grid_1d,
            &spec_1d,
        );
        src_muscl_tracker.record_step(
            snap_muscl,
            dt_solid,
            total_m_dot_inj * dt_solid,
            total_e_dot_inj * dt_solid,
        );
    }
    assert!(
        src_tracker.mass_rel_error(0.0) < 5e-3,
        "rank {rank}/{size}: source tracker mass_rel_error={}",
        src_tracker.mass_rel_error(0.0)
    );
    assert!(
        src_tracker.energy_rel_error(0.0) < 5e-3,
        "rank {rank}/{size}: source tracker energy_rel_error={}",
        src_tracker.energy_rel_error(0.0)
    );
    assert!(
        src_muscl_tracker.mass_rel_error(0.0) < 1e-7,
        "rank {rank}/{size}: source MUSCL tracker mass_rel_error={}",
        src_muscl_tracker.mass_rel_error(0.0)
    );
    assert!(
        src_muscl_tracker.energy_rel_error(0.0) < 1e-7,
        "rank {rank}/{size}: source MUSCL tracker energy_rel_error={}",
        src_muscl_tracker.energy_rel_error(0.0)
    );

    comm.barrier();
    comm.finalize();
}
