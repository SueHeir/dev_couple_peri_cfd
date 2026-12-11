#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance tests for [`peri_cfd::radiation_p1`].
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_radiation_p1`

use std::f64::consts::TAU;

use field_core::{
    BoundarySide, CommPlugin, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    HaloTopology, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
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

fn build_mpi_app_and_serial_mesh(
    mesh_cfg: &UniformMeshConfig,
    periodicity: HaloPeriodicity,
) -> (App, UniformMesh, CommResource) {
    let mut mpi_app = App::new();
    mpi_app
        .add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()).with_halo_periodicity(periodicity));
    mpi_app.prepare();
    let mpi_comm = CommResource(Box::new(grass_mpi::MpiCommBackend::new(
        grass_mpi::get_mpi_world(),
    )));
    let ser_mesh =
        UniformMesh::from_config_periodic(mesh_cfg, HaloTopology::FaceOnly, periodicity);
    (mpi_app, ser_mesh, mpi_comm)
}

fn run_2d_fibrous_marshak_mpi_invariance(comm: &CommHandle) {
    let mesh_cfg = UniformMeshConfig {
        nx: 24,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.024, 0.016, 0.01],
        ..Default::default()
    };
    let (mpi_app, ser_mesh, mpi_comm) =
        build_mpi_app_and_serial_mesh(&mesh_cfg, HaloPeriodicity::on([false, true, false]));
    let mpi_mesh_ref = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_mesh: &UniformMesh = &mpi_mesh_ref;

    let eps_fn = |p: Vec3| -> f64 {
        // Solid fraction varies smoothly from 0.02 near x=0 to ~0.16 inside, with Y modulation.
        let x_norm = p[0] / 0.024;
        let phi = 0.02 + 0.12 * x_norm + 0.02 * (TAU * p[1] / 0.016).sin();
        1.0 - phi
    };
    let ts_fn = |p: Vec3| -> f64 {
        900.0 + 400.0 * (1.0 - p[0] / 0.024) + 80.0 * (TAU * p[1] / 0.016).cos()
    };

    let closure = FibrousOpticalClosure::new(1.6, 0.8, 0.2).with_gas_floor(1e-4, 0.0);
    let cfg = RadiationP1Config::new(OpticalClosure::Fibrous {
        closure,
        fiber_diameter: 15e-6,
    })
    .with_boundary(
        BoundarySide::XLo,
        RadiationBc::MarshakTemperature {
            temperature: 2000.0,
            emissivity: 0.9,
        },
    )
    .with_boundary(
        BoundarySide::XHi,
        RadiationBc::MarshakTemperature {
            temperature: 450.0,
            emissivity: 0.75,
        },
    )
    .with_boundary(BoundarySide::YLo, RadiationBc::Periodic)
    .with_boundary(BoundarySide::YHi, RadiationBc::Periodic)
    .with_boundary(BoundarySide::ZLo, RadiationBc::Symmetry)
    .with_boundary(BoundarySide::ZHi, RadiationBc::Symmetry)
    .with_tolerances(1e-13, 1e-30);

    let init_state = |mesh: &UniformMesh| -> RadiationP1State {
        let mut por = PorosityField::default();
        por.set_prescribed(mesh, eps_fn);
        let mut st = RadiationP1State::new(mesh.n_cells_total());
        for c in 0..mesh.n_cells_total() {
            let ts = ts_fn(mesh.cell_centroid(c));
            st.temp_solid[c] = ts;
            st.g[c] = 4.0 * STEFAN_BOLTZMANN * ts.powi(4);
        }
        st.populate_optical_properties(&por, cfg.closure.clone());
        st
    };

    let mut mpi_st = init_state(mpi_mesh);
    let mut ser_st = init_state(&ser_mesh);

    let rep_mpi = solve_radiation_p1(mpi_mesh, &mut mpi_st, &cfg, None, Some(mpi_comm.0.as_ref()));
    let rep_ser = solve_radiation_p1(&ser_mesh, &mut ser_st, &cfg, None, None);
    assert!(rep_mpi.converged, "MPI P1 solve did not converge: {rep_mpi:?}");
    assert!(rep_ser.converged, "Serial P1 solve did not converge: {rep_ser:?}");

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();

    let mut max_g_rel = 0.0f64;
    let mut max_q_rel = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c_m = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_s = ser_mesh.idx_raw(
                    offset[0] + i + ng_s,
                    offset[1] + j + ng_s,
                    offset[2] + k + ng_s,
                );
                let g_scale = ser_st.g[c_s].abs().max(1.0);
                let q_scale = ser_st.q_rad[c_s].abs().max(1.0);
                max_g_rel = max_g_rel.max((mpi_st.g[c_m] - ser_st.g[c_s]).abs() / g_scale);
                max_q_rel = max_q_rel.max((mpi_st.q_rad[c_m] - ser_st.q_rad[c_s]).abs() / q_scale);
            }
        }
    }

    let g_err = comm.all_reduce_max(max_g_rel);
    let q_err = comm.all_reduce_max(max_q_rel);
    assert!(g_err < 1e-11, "MPI vs serial G rel diff {g_err:.3e} >= 1e-11");
    assert!(
        q_err < 1e-11,
        "MPI vs serial q_rad rel diff {q_err:.3e} >= 1e-11"
    );

    // Global radiative energy balance under MPI.
    let q_vol = total_volumetric_radiative_heating(mpi_mesh, &mpi_st, Some(mpi_comm.0.as_ref()));
    let q_bnd = net_boundary_radiative_power(mpi_mesh, &mpi_st, &cfg, Some(mpi_comm.0.as_ref()));
    let bal_rel = (q_vol + q_bnd).abs() / q_vol.abs().max(1.0);
    assert!(
        bal_rel < 1e-11,
        "MPI global radiative energy balance error {bal_rel:.3e} >= 1e-11"
    );
}

fn run_plugin_app_mpi_invariance(comm: &CommHandle) {
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.02, 0.01, 0.01],
        ..Default::default()
    };
    let rad_cfg = RadiationP1Config::new(OpticalClosure::Fibrous {
        closure: FibrousOpticalClosure::opaque_isotropic(0.85),
        fiber_diameter: 12e-6,
    })
    .with_boundary(
        BoundarySide::XLo,
        RadiationBc::MarshakTemperature {
            temperature: 1800.0,
            emissivity: 1.0,
        },
    )
    .with_boundary(
        BoundarySide::XHi,
        RadiationBc::MarshakTemperature {
            temperature: 400.0,
            emissivity: 0.8,
        },
    )
    .with_tolerances(1e-13, 1e-30);

    let eps_fn = |p: Vec3| -> f64 { 0.88 + 0.08 * (TAU * p[0] / 0.02).sin() };

    let mut mpi_app = App::new();
    mpi_app
        .add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(RadiationP1Plugin::<UniformMesh>::new(rad_cfg.clone()))
        .add_setup_system(
            init_porosity_system::<UniformMesh>,
            grass_app::ScheduleSetupSet::PreSetup,
        );
    mpi_app.prepare();

    let mut ser_app = App::new();
    ser_app
        .add_plugins(SerialCommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(RadiationP1Plugin::<UniformMesh>::new(rad_cfg))
        .add_setup_system(
            init_porosity_system::<UniformMesh>,
            grass_app::ScheduleSetupSet::PreSetup,
        );
    ser_app.prepare();

    for app in [&mut mpi_app, &mut ser_app] {
        app.run();
    }

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_st = mpi_app.get_resource_ref::<RadiationP1State>().unwrap();
    let ser_st = ser_app.get_resource_ref::<RadiationP1State>().unwrap();

    assert!(mpi_st.last_report.converged);
    assert!(ser_st.last_report.converged);

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();
    let mut max_rel = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c_m = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_s = ser_mesh.idx_raw(
                    offset[0] + i + ng_s,
                    offset[1] + j + ng_s,
                    offset[2] + k + ng_s,
                );
                let g_scale = ser_st.g[c_s].abs().max(1.0);
                max_rel = max_rel.max((mpi_st.g[c_m] - ser_st.g[c_s]).abs() / g_scale);
            }
        }
    }
    let err = comm.all_reduce_max(max_rel);
    assert!(err < 1e-11, "RadiationP1Plugin App MPI rel diff {err:.3e}");
}

#[test]
fn mpi_radiation_p1_invariance() {
    let comm = CommHandle::new();
    run_2d_fibrous_marshak_mpi_invariance(&comm);
    run_plugin_app_mpi_invariance(&comm);
    comm.barrier();
    comm.finalize();
}
