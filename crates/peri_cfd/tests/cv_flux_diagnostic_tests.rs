//! Unit and serial integration tests for the open-channel control-volume mass
//! and energy flux conservation diagnostic in `peri_cfd::quasi_steady`.

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

#[test]
fn cv_spec_from_coords_maps_and_clamps_safely() {
    let grid = GlobalUniformGrid {
        dims: [40, 10, 6],
        bounds_lo: [0.0, -1.0, 2.0],
        bounds_hi: [0.20, 1.0, 5.0],
    };

    // Axis 0: dx = 0.005, x_up = 0.03 -> 6, x_dn = 0.17 -> 34.
    let spec_x = OpenChannelCvSpec::from_coords(&grid, 0, 0.03, 0.17, 2);
    assert_eq!(spec_x, OpenChannelCvSpec::x_span(6, 34));

    // Out-of-range coordinates clamp to [margin, n_axis - 1 - margin].
    let clamped = OpenChannelCvSpec::from_coords(&grid, 0, -5.0, 5.0, 2);
    assert_eq!(clamped, OpenChannelCvSpec::x_span(2, 37));

    // Axis 1: dy = 0.2, y_up = -0.6 -> 2, y_dn = 0.4 -> 7.
    let spec_y = OpenChannelCvSpec::from_coords(&grid, 1, -0.6, 0.4, 1);
    assert_eq!(spec_y, OpenChannelCvSpec::new(1, 2, 7));

    // Axis 2: dz = 0.5, z_up = 2.5 -> 1, z_dn = 4.0 -> 4.
    let spec_z = OpenChannelCvSpec::from_coords(&grid, 2, 2.5, 4.0, 1);
    assert_eq!(spec_z, OpenChannelCvSpec::new(2, 1, 4));

    // Tiny grid still yields valid i_up < i_dn < n_axis without panicking.
    let tiny = GlobalUniformGrid {
        dims: [2, 3, 4],
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
    };
    let s0 = OpenChannelCvSpec::from_coords(&tiny, 0, 0.0, 1.0, 2);
    assert!(s0.i_up < s0.i_dn && s0.i_dn < tiny.dims[0]);
    let s1 = OpenChannelCvSpec::from_coords(&tiny, 1, 0.5, 0.5, 2);
    assert!(s1.i_up < s1.i_dn && s1.i_dn < tiny.dims[1]);
}

#[test]
fn cv_fluxes_exact_analytic_3d_all_axes_and_porosity() {
    let cfg = UniformMeshConfig {
        nx: 12,
        ny: 4,
        nz: 3,
        ng: 2,
        bounds_lo: [0.0, -0.2, 0.1],
        bounds_hi: [1.2, 0.6, 0.7],
        ..Default::default()
    };
    let global_grid = GlobalUniformGrid::from_mesh_config(&cfg);
    let eos = IdealGas::air();

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg.clone() })
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(|x: Vec3| {
            let eos = IdealGas::air();
            let eps = 0.65 + 0.15 * x[0] - 0.1 * x[1] + 0.05 * x[2];
            let rho = 1.1 + 0.2 * x[0] + 0.1 * x[1];
            let u = 12.0 + 3.0 * x[0] - 2.0 * x[1] + x[2];
            let v = -4.0 + 1.5 * x[1] + 0.5 * x[2];
            let w = 2.5 + 0.8 * x[2] - 0.4 * x[0];
            let p = 1.0e5 + 2.5e3 * x[0] - 1.0e3 * x[1] + 5.0e2 * x[2];
            let t = p / (rho * R_GAS);
            eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t)) * eps
        }))
        .add_plugins(PorosityPlugin::prescribed(|x: Vec3| {
            0.65 + 0.15 * x[0] - 0.1 * x[1] + 0.05 * x[2]
        }));
    app.prepare();
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        por.set_prescribed(&*mesh, |x: Vec3| {
            0.65 + 0.15 * x[0] - 0.1 * x[1] + 0.05 * x[2]
        });
    }

    let comm = CommHandle::serial();
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ng = mesh.n_ghost();
    let dims = mesh.dims();

    let specs = [
        OpenChannelCvSpec::new(0, 2, 9),
        OpenChannelCvSpec::new(1, 1, 3),
        OpenChannelCvSpec::new(2, 0, 2),
    ];

    for spec in &specs {
        let got = measure_open_channel_cv_fluxes(&comm, &mesh, &st, &por, &eos, &global_grid, spec);
        let got_app = measure_app_open_channel_cv_fluxes(&comm, &app, &global_grid, spec);
        assert_eq!(got, got_app, "app wrapper must match direct measurement");

        // Independent brute-force reference over all interior cells.
        let mut exp_m = 0.0;
        let mut exp_e = 0.0;
        let mut exp_fm_up = 0.0;
        let mut exp_fm_dn = 0.0;
        let mut exp_fe_up = 0.0;
        let mut exp_fe_dn = 0.0;
        let mut exp_a_up = 0.0;
        let mut exp_a_dn = 0.0;

        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let idx = [i, j, k];
                    let g = idx[spec.axis];
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    let vol = mesh.cell_volume(c);
                    let u_cell = st.u[c];
                    if g >= spec.i_up && g < spec.i_dn {
                        exp_m += u_cell.rho * vol;
                        exp_e += u_cell.rho_e * vol;
                    }
                    if g == spec.i_up || g == spec.i_dn {
                        let da = vol / mesh.spacing(spec.axis, g);
                        let eps = por.eps[c];
                        let u_intr = u_cell * (1.0 / eps);
                        let p = eos.pressure(&u_intr);
                        let mom = match spec.axis {
                            0 => u_cell.rho_u,
                            1 => u_cell.rho_v,
                            _ => u_cell.rho_w,
                        };
                        let vn = match spec.axis {
                            0 => u_intr.rho_u / u_intr.rho,
                            1 => u_intr.rho_v / u_intr.rho,
                            _ => u_intr.rho_w / u_intr.rho,
                        };
                        let fe = (u_cell.rho_e + eps * p) * vn;
                        if g == spec.i_up {
                            exp_fm_up += mom * da;
                            exp_fe_up += fe * da;
                            exp_a_up += da;
                        } else {
                            exp_fm_dn += mom * da;
                            exp_fe_dn += fe * da;
                            exp_a_dn += da;
                        }
                    }
                }
            }
        }

        let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-30);
        assert!(rel(got.mass_cv, exp_m) < 1e-13, "axis={} mass_cv", spec.axis);
        assert!(rel(got.energy_cv, exp_e) < 1e-13, "axis={} energy_cv", spec.axis);
        assert!(rel(got.mass_flux_up, exp_fm_up) < 1e-13, "axis={} fm_up", spec.axis);
        assert!(rel(got.mass_flux_dn, exp_fm_dn) < 1e-13, "axis={} fm_dn", spec.axis);
        assert!(rel(got.energy_flux_up, exp_fe_up) < 1e-13, "axis={} fe_up", spec.axis);
        assert!(rel(got.energy_flux_dn, exp_fe_dn) < 1e-13, "axis={} fe_dn", spec.axis);
        assert!(rel(got.area_up, exp_a_up) < 1e-13, "axis={} area_up", spec.axis);
        assert!(rel(got.area_dn, exp_a_dn) < 1e-13, "axis={} area_dn", spec.axis);
        assert!(
            rel(got.mass_flux_density_up(), exp_fm_up / exp_a_up) < 1e-13,
            "axis={} mass_flux_density_up",
            spec.axis
        );
        assert!(
            rel(got.energy_flux_density_dn(), exp_fe_dn / exp_a_dn) < 1e-13,
            "axis={} energy_flux_density_dn",
            spec.axis
        );
    }
}

#[test]
fn cv_balance_tracker_exact_conservation_and_imbalance_detection() {
    let f0 = OpenChannelCvFluxes {
        mass_cv: 1.5,
        energy_cv: 2.0e5,
        mass_flux_up: 0.4,
        mass_flux_dn: 0.4,
        energy_flux_up: 1.2e5,
        energy_flux_dn: 1.2e5,
        area_up: 0.01,
        area_dn: 0.01,
    };
    assert!(f0.steady_mass_rel_imbalance() < 1e-15);
    assert!(f0.steady_energy_rel_imbalance() < 1e-15);

    let mut tracker = OpenChannelCvBalanceTracker::new(f0);
    // Step 1: transient storage + net outflow balanced by internal sources.
    // dm_cv = +0.05, dt = 0.5, net_m_out = 0.10 -> dt*net = +0.05 => S_m = 0.10
    // de_cv = +1.0e4, dt = 0.5, net_e_out = 2.0e4 -> dt*net = +1.0e4 => S_e = 2.0e4
    let f1 = OpenChannelCvFluxes {
        mass_cv: 1.55,
        energy_cv: 2.1e5,
        mass_flux_up: 0.4,
        mass_flux_dn: 0.5,
        energy_flux_up: 1.2e5,
        energy_flux_dn: 1.4e5,
        area_up: 0.01,
        area_dn: 0.01,
    };
    tracker.record_step(f1, 0.5, 0.10, 2.0e4);
    assert_eq!(tracker.steps, 1);
    assert!(tracker.mass_residual().abs() < 1e-14);
    assert!(tracker.energy_residual().abs() < 1e-10);
    assert!(tracker.mass_rel_error(0.0) < 1e-14);
    assert!(tracker.energy_rel_error(0.0) < 1e-14);

    // Step 2: introduce a deliberate 10% uncompensated mass loss and verify detection.
    let f2 = OpenChannelCvFluxes {
        mass_cv: 1.55,
        energy_cv: 2.1e5,
        mass_flux_up: 0.4,
        mass_flux_dn: 0.4,
        energy_flux_up: 1.2e5,
        energy_flux_dn: 1.2e5,
        area_up: 0.01,
        area_dn: 0.01,
    };
    tracker.record_step(f2, 0.5, 0.04, 0.0);
    assert_eq!(tracker.steps, 2);
    assert!((tracker.mass_residual() - (-0.04)).abs() < 1e-14);
    assert!(tracker.mass_rel_error(0.0) > 0.05);
    assert!(tracker.energy_rel_error(0.0) < 1e-14);
}

#[test]
fn cv_fluxes_steady_porous_slab_mass_and_energy_conservation() {
    let nx = 40;
    let lx = 0.20;
    let ly = 0.02;
    let lz = 0.02;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let phi = 0.14;
    let eps = 1.0 - phi;
    let u_in = 30.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let rho_in = p_out / (R_GAS * t0);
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

    let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
    peri.add_update_system(
        apply_interphase_forces_system,
        ParticleSimScheduleSet::Force,
    );

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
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
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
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

    let mut parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        },
        DragConfig {
            viscosity: 1.85e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::PointImplicit,
        },
        PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 1.0e-6,
            forchheimer: 50.0,
        }),
        dt_solid,
        qs_cfg,
    );

    let comm = CommHandle::serial();
    let spec = OpenChannelCvSpec::from_coords(&global_grid, 0, 0.03, 0.17, 2);

    // Relax to quasi-steady equilibrium first, then track 3 macro steps.
    parent.run();
    let rep0 = parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .unwrap()
        .last_report
        .expect("quasi-steady report recorded");
    assert!(rep0.converged, "porous slab did not converge: {rep0:?}");
    let f0 = measure_subapp_open_channel_cv_fluxes(&comm, &parent, "cfd", &global_grid, &spec);
    assert!(
        f0.mass_flux_up > 0.0 && f0.energy_flux_up > 0.0,
        "expected positive axial mass/energy fluxes, got {f0:?}"
    );
    assert!(
        f0.steady_mass_rel_imbalance() < 5e-3,
        "steady mass flux imbalance too large: {}",
        f0.steady_mass_rel_imbalance()
    );
    assert!(
        f0.steady_energy_rel_imbalance() < 5e-3,
        "steady total-enthalpy flux imbalance too large: {}",
        f0.steady_energy_rel_imbalance()
    );

    let mut tracker = OpenChannelCvBalanceTracker::new(f0);
    for _ in 0..3 {
        parent.run();
        let snap =
            measure_subapp_open_channel_cv_fluxes(&comm, &parent, "cfd", &global_grid, &spec);
        tracker.record_step(snap, dt_solid, 0.0, 0.0);
    }

    assert!(
        tracker.mass_rel_error(0.0) < 5e-3,
        "open-channel mass balance error too large: {}",
        tracker.mass_rel_error(0.0)
    );
    assert!(
        tracker.energy_rel_error(0.0) < 5e-3,
        "open-channel energy balance error too large: {}",
        tracker.energy_rel_error(0.0)
    );
}
