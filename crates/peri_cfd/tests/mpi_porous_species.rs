#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance tests for [`peri_cfd::porous_species`].
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_porous_species`

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::PrimVar;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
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
    let ser_mesh = UniformMesh::from_config_periodic(
        mesh_cfg,
        field_core::HaloTopology::FaceOnly,
        periodicity,
    );
    (mpi_app, ser_mesh, mpi_comm)
}

fn run_2d_muscl_bosanquet_adr_mpi(comm: &CommHandle) {
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.032, 0.024, 0.01],
        ..Default::default()
    };
    let (mpi_app, ser_mesh, mpi_comm) =
        build_mpi_app_and_serial_mesh(&mesh_cfg, HaloPeriodicity::on([false, true, false]));
    let mpi_mesh_ref = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_mesh: &UniformMesh = &mpi_mesh_ref;

    let eps_fn = |p: Vec3| -> f64 {
        0.72 + 0.12 * (TAU * p[0] / 0.032).sin() * (TAU * p[1] / 0.024).cos()
    };

    let species = vec![
        SpeciesProperties::new("O2", 0.032, 1.9e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO", 0.028, 2.1e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO2", 0.044, 1.6e-5, 300.0, 101_325.0),
        SpeciesProperties::new("N2", 0.028, 2.0e-5, 300.0, 101_325.0),
    ];
    let y_init = vec![0.18, 0.05, 0.07, 0.70];
    let cfg = PorousSpeciesConfig::new(species, y_init.clone())
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 3e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
        .with_boundary(
            BoundarySide::XLo,
            SpeciesBoundaryCondition::Dirichlet(vec![0.25, 0.0, 0.0, 0.75]),
        )
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Periodic)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Periodic)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            0, 1, 25.0, 0.0, 0.75, 0.28, 1.0, 9.2e6,
        ))
        .with_solid_evolution(800.0, true);

    let init_pair = |mesh: &UniformMesh| -> (PorousSpeciesState, PorosityField) {
        let mut por = PorosityField::default();
        por.set_prescribed(mesh, eps_fn);
        let mut st = PorousSpeciesState::new(4, mesh.n_cells_total());
        st.init_uniform(&por, 0.4, [0.15, -0.06, 0.0], 1100.0, 20_000.0, &y_init);
        let nc = mesh.n_cells_total();
        for c in 0..nc {
            let p = mesh.cell_centroid(c);
            let dy = 0.04 * (TAU * p[0] / 0.032).cos() * (TAU * p[1] / 0.024).sin();
            let mut y = y_init.clone();
            y[0] += dy;
            y[3] -= dy;
            for s in 0..4 {
                st.y[s * nc + c] = y[s];
                st.rho_eps_y[s * nc + c] = por.eps[c] * st.rho[c] * y[s];
            }
        }
        (st, por)
    };

    let (mut mpi_st, mut mpi_por) = init_pair(mpi_mesh);
    let (mut ser_st, mut ser_por) = init_pair(&ser_mesh);

    for _ in 0..15 {
        let dt_mpi = species_cfl_dt(mpi_mesh, &mpi_st, &mpi_por, &cfg, Some(mpi_comm.0.as_ref()));
        let dt_ser = species_cfl_dt(&ser_mesh, &ser_st, &ser_por, &cfg, None);
        let dt_rel = (dt_mpi - dt_ser).abs() / dt_ser.max(1e-30);
        assert!(
            comm.all_reduce_max(dt_rel) < 1e-14,
            "MPI dt mismatch vs serial: {dt_rel:.3e}"
        );

        step_porous_species_rk3(
            mpi_mesh,
            &mut mpi_st,
            &mut mpi_por,
            &cfg,
            dt_mpi,
            true,
            Some(mpi_comm.0.as_ref()),
        );
        step_porous_species_rk3(&ser_mesh, &mut ser_st, &mut ser_por, &cfg, dt_ser, true, None);
    }

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();

    let mut max_y_diff = 0.0f64;
    let mut max_phi_diff = 0.0f64;
    let mut max_q_diff = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c_m = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_s = ser_mesh.idx_raw(offset[0] + i + ng_s, offset[1] + j + ng_s, offset[2] + k + ng_s);
                for s in 0..4 {
                    max_y_diff = max_y_diff.max((mpi_st.y_at(s, c_m) - ser_st.y_at(s, c_s)).abs());
                }
                max_phi_diff = max_phi_diff.max((mpi_por.phi[c_m] - ser_por.phi[c_s]).abs());
                let q_scale = ser_st.q_chem[c_s].abs().max(1.0);
                max_q_diff = max_q_diff.max((mpi_st.q_chem[c_m] - ser_st.q_chem[c_s]).abs() / q_scale);
            }
        }
    }

    assert!(
        comm.all_reduce_max(max_y_diff) < 1e-12,
        "2D MUSCL Bosanquet ADR MPI Y_s diff {:.3e} >= 1e-12",
        comm.all_reduce_max(max_y_diff)
    );
    assert!(
        comm.all_reduce_max(max_phi_diff) < 1e-12,
        "2D MUSCL Bosanquet ADR MPI phi diff {:.3e} >= 1e-12",
        comm.all_reduce_max(max_phi_diff)
    );
    assert!(
        comm.all_reduce_max(max_q_diff) < 1e-12,
        "2D MUSCL Bosanquet ADR MPI q_chem diff {:.3e} >= 1e-12",
        comm.all_reduce_max(max_q_diff)
    );
    assert!(comm.all_reduce_max(mpi_st.max_mass_fraction_sum_error(mpi_mesh)) < 1e-14);
}

fn run_closed_box_global_conservation_mpi(comm: &CommHandle) {
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.024, 0.016, 0.01],
        ..Default::default()
    };
    let (mpi_app, ser_mesh, mpi_comm) =
        build_mpi_app_and_serial_mesh(&mesh_cfg, HaloPeriodicity::on([false, false, false]));
    let mpi_mesh_ref = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_mesh: &UniformMesh = &mpi_mesh_ref;

    let species = vec![
        SpeciesProperties::new("O2", 0.032, 1.9e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO2", 0.044, 1.6e-5, 300.0, 101_325.0),
        SpeciesProperties::new("N2", 0.028, 2.0e-5, 300.0, 101_325.0),
    ];
    let rho_solid = 500.0;
    let y_init = vec![0.30, 0.10, 0.60];
    let cfg = PorousSpeciesConfig::new(species, y_init.clone())
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 2e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            0, 1, 20.0, 0.0, 0.375, 0.30, 1.0, 3.28e7,
        ))
        .with_solid_evolution(rho_solid, true);

    let mut mpi_por = PorosityField::default();
    mpi_por.set_prescribed(mpi_mesh, |p| 0.65 + 0.10 * (p[0] / 0.024));
    let mut mpi_st = PorousSpeciesState::new(3, mpi_mesh.n_cells_total());
    mpi_st.init_uniform(&mpi_por, 0.5, [0.0; 3], 1200.0, 30_000.0, &y_init);

    let mut ser_por = PorosityField::default();
    ser_por.set_prescribed(&ser_mesh, |p| 0.65 + 0.10 * (p[0] / 0.024));
    let mut ser_st = PorousSpeciesState::new(3, ser_mesh.n_cells_total());
    ser_st.init_uniform(&ser_por, 0.5, [0.0; 3], 1200.0, 30_000.0, &y_init);

    let m0 = comm.all_reduce_sum(
        mpi_st.owned_total_gas_mass(mpi_mesh)
            + PorousSpeciesState::owned_total_solid_mass(mpi_mesh, &mpi_por, rho_solid),
    );

    for _ in 0..15 {
        let dt = species_cfl_dt(mpi_mesh, &mpi_st, &mpi_por, &cfg, Some(mpi_comm.0.as_ref()));
        step_porous_species_rk3(
            mpi_mesh,
            &mut mpi_st,
            &mut mpi_por,
            &cfg,
            dt,
            true,
            Some(mpi_comm.0.as_ref()),
        );
        step_porous_species_rk3(&ser_mesh, &mut ser_st, &mut ser_por, &cfg, dt, true, None);
    }

    let m1 = comm.all_reduce_sum(
        mpi_st.owned_total_gas_mass(mpi_mesh)
            + PorousSpeciesState::owned_total_solid_mass(mpi_mesh, &mpi_por, rho_solid),
    );
    let rel_err = (m1 - m0).abs() / m0;
    assert!(
        rel_err < 1e-13,
        "MPI closed-box global solid+gas mass conservation failed: rel_err={rel_err:.3e}"
    );
}

fn run_plugin_app_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let u_intr = gas.prim_to_cons(&PrimVar::new(1.0, 8.0, -3.0, 0.0, 101_325.0, 350.0));
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.12, 0.08, 0.01],
        ..Default::default()
    };
    let eps_fn = |p: Vec3| -> f64 { 0.78 + 0.05 * (TAU * p[0] / 0.12).sin() };

    let build_app = |use_mpi: bool| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let species = vec![
            SpeciesProperties::constant_diffusivity("O2", 0.032, 2e-4),
            SpeciesProperties::constant_diffusivity("CO2", 0.044, 2e-4),
            SpeciesProperties::constant_diffusivity("N2", 0.028, 2e-4),
        ];
        let sp_cfg = PorousSpeciesConfig::new(species, vec![0.22, 0.0, 0.78])
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
            .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
            .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
                0, 1, 10.0, 0.0, 0.375, 0.22, 1.0, 1.0e7,
            ))
            .with_solid_evolution(1200.0, true);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin);
        } else {
            app.add_plugins(SerialCommPlugin);
        }
        app.add_plugins(FieldRegistryPlugin)
            .add_plugins(mesh_plugin)
            .add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(IntegratorPlugin::euler())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(sp_cfg));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..5 {
        mpi_app.run();
        ser_app.run();
    }

    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let ser_dt = ser_app.get_resource_ref::<SolverState>().unwrap().dt;
    assert!(
        comm.all_reduce_max((mpi_dt - ser_dt).abs() / ser_dt.max(1e-30)) < 1e-13,
        "PorousSpeciesPlugin App dt diverged under MPI"
    );

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_sp = mpi_app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let ser_sp = ser_app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_por = mpi_reg.expect::<PorosityField>("por");
    let ser_por = ser_reg.expect::<PorosityField>("por");

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();
    let mut max_diff = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c_m = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_s = ser_mesh.idx_raw(offset[0] + i + ng_s, offset[1] + j + ng_s, offset[2] + k + ng_s);
                for s in 0..3 {
                    max_diff = max_diff.max((mpi_sp.y_at(s, c_m) - ser_sp.y_at(s, c_s)).abs());
                }
                max_diff = max_diff.max((mpi_por.phi[c_m] - ser_por.phi[c_s]).abs());
            }
        }
    }
    assert!(
        comm.all_reduce_max(max_diff) < 1e-11,
        "PorousSpeciesPlugin App MPI invariance diff {:.3e} >= 1e-11",
        comm.all_reduce_max(max_diff)
    );
}

#[test]
fn mpi_porous_species_invariance() {
    let comm = CommHandle::new();
    run_2d_muscl_bosanquet_adr_mpi(&comm);
    run_closed_box_global_conservation_mpi(&comm);
    run_plugin_app_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
