#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance, elemental conservation, and energy closure tests
//! for [`peri_cfd::reacting_multispecies`].
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_reacting_multispecies`

use std::f64::consts::TAU;
use std::sync::Arc;

use cfd_eos::{HomogeneousReactionNetwork, M_ATOM_C, M_ATOM_O};
use cfd_solver::{CfdStatePlugin, SolverState};
use cfd_state::{CfdState, ConsVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistryPlugin, FvMesh, HaloPeriodicity, StructuredMesh,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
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

fn make_cfd(nc: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::ZERO; nc],
        u0: vec![ConsVar::ZERO; nc],
        rhs: vec![ConsVar::ZERO; nc],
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

fn run_1d_reacting_shock_and_porous_oxidation_mpi(comm: &CommHandle) {
    let mesh_cfg = UniformMeshConfig {
        nx: 32,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.032, 0.01, 0.01],
        ..Default::default()
    };
    let (mpi_app, ser_mesh, mpi_comm) =
        build_mpi_app_and_serial_mesh(&mesh_cfg, HaloPeriodicity::on([false, false, false]));
    let mpi_mesh_ref = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_mesh: &UniformMesh = &mpi_mesh_ref;

    let net = Arc::new(HomogeneousReactionNetwork::air_carbon_9_species());
    let eos = Arc::new(net.eos().clone());
    let y_air = vec![0.77, 0.23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let rho_solid = 1200.0;

    let sp_cfg = porous_species_config_from_eos(&eos, y_air.clone(), 2.0e-5, 300.0, 101_325.0)
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 5.0e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            1,
            5,
            2000.0,
            0.0,
            M_ATOM_C / M_ATOM_O,
            0.25,
            1.0,
            2.5e6,
        ))
        .with_solid_evolution(rho_solid, true);

    let coupling = ReactingMultiSpeciesCoupling::with_network(net)
        .with_riemann_flux(MultiSpeciesRiemannFlux::Hllc)
        .with_cfl(0.35)
        .with_boundary(
            BoundarySide::XLo,
            ReactingBoundaryCondition::FixedState {
                rho: 0.30,
                velocity: [1500.0, 0.0, 0.0],
                temperature: 4100.0,
                y_species: y_air.clone(),
            },
        )
        .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

    let init_state = |mesh: &UniformMesh| {
        let nc = mesh.n_cells_total();
        let mut por = PorosityField::default();
        por.set_prescribed(mesh, |p| if p[0] < 0.016 { 1.0 } else { 0.75 });
        let mut cfd = make_cfd(nc);
        let mut sp = PorousSpeciesState::new(9, nc);
        let mut th = MixtureThermodynamicState::new(9, nc);
        for c in 0..nc {
            let x = mesh.cell_centroid(c)[0];
            if x < 0.010 {
                init_reacting_cell(
                    &mut cfd,
                    &mut sp,
                    &por,
                    &eos,
                    c,
                    0.30,
                    [1500.0, 0.0, 0.0],
                    4100.0,
                    &y_air,
                );
            } else {
                init_reacting_cell(
                    &mut cfd,
                    &mut sp,
                    &por,
                    &eos,
                    c,
                    0.08,
                    [0.0; 3],
                    1200.0,
                    &y_air,
                );
            }
        }
        th.sync_from_state(&cfd, &mut sp, &por, &coupling);
        (cfd, sp, por, th)
    };

    let (mut mpi_cfd, mut mpi_sp, mut mpi_por, mut mpi_th) = init_state(mpi_mesh);
    let (mut ser_cfd, mut ser_sp, mut ser_por, mut ser_th) = init_state(&ser_mesh);

    let e0_mpi = comm.all_reduce_sum(owned_total_gas_energy(mpi_mesh, &mpi_cfd));

    for _ in 0..25 {
        let dt_mpi = reacting_multispecies_cfl_dt(
            mpi_mesh,
            &mpi_cfd,
            &mpi_sp,
            &mpi_por,
            &mpi_th,
            &sp_cfg,
            &coupling,
            Some(mpi_comm.0.as_ref()),
        );
        let dt_ser = reacting_multispecies_cfl_dt(
            &ser_mesh,
            &ser_cfd,
            &ser_sp,
            &ser_por,
            &ser_th,
            &sp_cfg,
            &coupling,
            None,
        );
        let dt_rel = (dt_mpi - dt_ser).abs() / dt_ser.max(1e-30);
        assert!(
            comm.all_reduce_max(dt_rel) < 1e-14,
            "1-D reacting shock MPI dt mismatch: {dt_rel:.3e}"
        );

        step_reacting_multispecies(
            mpi_mesh,
            &mut mpi_cfd,
            &mut mpi_sp,
            &mut mpi_por,
            &mut mpi_th,
            &sp_cfg,
            &coupling,
            dt_mpi,
            Some(mpi_comm.0.as_ref()),
        );
        step_reacting_multispecies(
            &ser_mesh,
            &mut ser_cfd,
            &mut ser_sp,
            &mut ser_por,
            &mut ser_th,
            &sp_cfg,
            &coupling,
            dt_ser,
            None,
        );
    }

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();

    let mut max_u_rel = 0.0f64;
    let mut max_y_diff = 0.0f64;
    let mut max_phi_diff = 0.0f64;
    let mut max_mu_rel = 0.0f64;

    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let cm = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let cs = ser_mesh.idx_raw(
                    offset[0] + i + ng_s,
                    offset[1] + j + ng_s,
                    offset[2] + k + ng_s,
                );
                let um = mpi_cfd.u[cm];
                let us = ser_cfd.u[cs];
                max_u_rel = max_u_rel
                    .max((um.rho - us.rho).abs() / us.rho.abs().max(1e-30))
                    .max((um.rho_u - us.rho_u).abs() / us.rho_u.abs().max(1.0))
                    .max((um.rho_e - us.rho_e).abs() / us.rho_e.abs().max(1.0));
                for s in 0..9 {
                    max_y_diff = max_y_diff.max((mpi_sp.y_at(s, cm) - ser_sp.y_at(s, cs)).abs());
                }
                max_phi_diff = max_phi_diff.max((mpi_por.phi[cm] - ser_por.phi[cs]).abs());
                max_mu_rel = max_mu_rel
                    .max((mpi_th.mu[cm] - ser_th.mu[cs]).abs() / ser_th.mu[cs].abs().max(1e-30));
            }
        }
    }

    assert!(comm.all_reduce_max(max_u_rel) < 1e-12, "MPI U diff {:.3e}", comm.all_reduce_max(max_u_rel));
    assert!(comm.all_reduce_max(max_y_diff) < 1e-12, "MPI Y diff {:.3e}", comm.all_reduce_max(max_y_diff));
    assert!(comm.all_reduce_max(max_phi_diff) < 1e-12, "MPI phi diff {:.3e}", comm.all_reduce_max(max_phi_diff));
    assert!(comm.all_reduce_max(max_mu_rel) < 1e-12, "MPI mu diff {:.3e}", comm.all_reduce_max(max_mu_rel));

    // Global MPI energy closure.
    let e1_mpi = comm.all_reduce_sum(owned_total_gas_energy(mpi_mesh, &mpi_cfd));
    let q_het = comm.all_reduce_sum(mpi_th.budget.het_energy_added);
    let f_bndry = comm.all_reduce_sum(mpi_th.budget.boundary_energy_out);
    let w_comp = comm.all_reduce_sum(mpi_th.budget.compaction_work);
    let e_scale = e0_mpi.abs().max(e1_mpi.abs()).max(1.0);
    let e_err = ((e1_mpi - e0_mpi) - (q_het - f_bndry + w_comp)).abs() / e_scale;
    assert!(e_err < 1e-12, "MPI 1-D shock energy closure err={e_err:.3e}");
}

fn run_2d_closed_box_elemental_conservation_mpi(comm: &CommHandle) {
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

    let net = Arc::new(HomogeneousReactionNetwork::air_carbon_9_species());
    let eos = Arc::new(net.eos().clone());
    let y0 = vec![0.75, 0.22, 0.0, 0.0, 0.01, 0.02, 0.0, 0.0, 0.0];
    let rho_solid = 900.0;
    let solid_elem_y = [0.0, 0.0, 1.0];

    let sp_cfg = porous_species_config_from_eos(&eos, y0.clone(), 2.0e-5, 300.0, 101_325.0)
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 3.0e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            1,
            5,
            500.0,
            0.0,
            M_ATOM_C / M_ATOM_O,
            0.25,
            1.0,
            2.0e6,
        ))
        .with_solid_evolution(rho_solid, true);

    let coupling = ReactingMultiSpeciesCoupling::with_network(net)
        .with_cfl(0.35)
        .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

    let init_state = |mesh: &UniformMesh| {
        let nc = mesh.n_cells_total();
        let mut por = PorosityField::default();
        por.set_prescribed(mesh, |p| {
            if p[0] < 0.012 {
                1.0
            } else {
                0.72 + 0.06 * (TAU * p[1] / 0.016).sin()
            }
        });
        let mut cfd = make_cfd(nc);
        let mut sp = PorousSpeciesState::new(9, nc);
        let mut th = MixtureThermodynamicState::new(9, nc);
        for c in 0..nc {
            let p = mesh.cell_centroid(c);
            let t = 2200.0 + 1400.0 * (TAU * p[0] / 0.024).cos();
            let vx = 120.0 * (TAU * p[1] / 0.016).sin();
            let vy = -60.0 * (TAU * p[0] / 0.024).sin();
            init_reacting_cell(&mut cfd, &mut sp, &por, &eos, c, 0.3, [vx, vy, 0.0], t, &y0);
        }
        th.sync_from_state(&cfd, &mut sp, &por, &coupling);
        (cfd, sp, por, th)
    };

    let (mut mpi_cfd, mut mpi_sp, mut mpi_por, mut mpi_th) = init_state(mpi_mesh);
    let (mut ser_cfd, mut ser_sp, mut ser_por, mut ser_th) = init_state(&ser_mesh);

    let elem0_local =
        owned_elemental_total_masses(mpi_mesh, &mpi_sp, &mpi_por, &eos, rho_solid, &solid_elem_y);
    let elem0: Vec<f64> = elem0_local.iter().map(|&v| comm.all_reduce_sum(v)).collect();
    let e0 = comm.all_reduce_sum(owned_total_gas_energy(mpi_mesh, &mpi_cfd));

    for _ in 0..12 {
        let dt = reacting_multispecies_cfl_dt(
            mpi_mesh,
            &mpi_cfd,
            &mpi_sp,
            &mpi_por,
            &mpi_th,
            &sp_cfg,
            &coupling,
            Some(mpi_comm.0.as_ref()),
        );
        step_reacting_multispecies(
            mpi_mesh,
            &mut mpi_cfd,
            &mut mpi_sp,
            &mut mpi_por,
            &mut mpi_th,
            &sp_cfg,
            &coupling,
            dt,
            Some(mpi_comm.0.as_ref()),
        );
        step_reacting_multispecies(
            &ser_mesh,
            &mut ser_cfd,
            &mut ser_sp,
            &mut ser_por,
            &mut ser_th,
            &sp_cfg,
            &coupling,
            dt,
            None,
        );
    }

    let elem1_local =
        owned_elemental_total_masses(mpi_mesh, &mpi_sp, &mpi_por, &eos, rho_solid, &solid_elem_y);
    let elem1: Vec<f64> = elem1_local.iter().map(|&v| comm.all_reduce_sum(v)).collect();
    for (idx, (a, b)) in elem0.iter().zip(elem1.iter()).enumerate() {
        let rel = (b - a).abs() / a.max(1e-30);
        assert!(rel < 1e-12, "MPI 2-D closed-box element {idx} drift: {rel:.3e}");
    }

    let e1 = comm.all_reduce_sum(owned_total_gas_energy(mpi_mesh, &mpi_cfd));
    let q_het = comm.all_reduce_sum(mpi_th.budget.het_energy_added);
    let e_rel = ((e1 - e0) - q_het).abs() / e0.abs().max(e1.abs()).max(1.0);
    assert!(e_rel < 1e-12, "MPI 2-D closed-box energy closure err={e_rel:.3e}");

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();
    let mut max_diff = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let cm = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let cs = ser_mesh.idx_raw(
                    offset[0] + i + ng_s,
                    offset[1] + j + ng_s,
                    offset[2] + k + ng_s,
                );
                for s in 0..9 {
                    max_diff = max_diff.max((mpi_sp.y_at(s, cm) - ser_sp.y_at(s, cs)).abs());
                }
                max_diff = max_diff.max((mpi_por.phi[cm] - ser_por.phi[cs]).abs());
            }
        }
    }
    assert!(
        comm.all_reduce_max(max_diff) < 1e-12,
        "MPI 2-D closed-box invariance diff {:.3e}",
        comm.all_reduce_max(max_diff)
    );
}

fn run_plugin_app_mpi(comm: &CommHandle) {
    let net = Arc::new(HomogeneousReactionNetwork::air_5_species_park());
    let eos = Arc::new(net.eos().clone());
    let y0 = vec![0.77, 0.23, 0.0, 0.0, 0.0];
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.024, 0.016, 0.01],
        ..Default::default()
    };
    let eps_fn = |p: Vec3| -> f64 { 0.80 + 0.08 * (TAU * p[0] / 0.024).sin() };
    let u_intr = cons_from_primitive_mixture(&eos, 0.25, [120.0, -40.0, 0.0], 3500.0, &y0);

    let build_app = |use_mpi: bool| -> App {
        let sp_cfg = porous_species_config_from_eos(&eos, y0.clone(), 2.0e-5, 300.0, 101_325.0)
            .with_solid_evolution(1200.0, false);
        let coupling = ReactingMultiSpeciesCoupling::with_network(Arc::clone(&net))
            .with_cfl(0.35)
            .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::Periodic)
            .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin);
        } else {
            app.add_plugins(SerialCommPlugin);
        }
        app.add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg.clone())
                    .with_halo_periodicity(HaloPeriodicity::on([true, true, false])),
            )
            .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(ReactingMultiSpeciesPlugin::<UniformMesh>::new(sp_cfg, coupling));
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
        "ReactingMultiSpeciesPlugin App dt diverged under MPI"
    );

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_sp = mpi_app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let ser_sp = ser_app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let mpi_th = mpi_app.get_resource_ref::<MixtureThermodynamicState>().unwrap();
    let ser_th = ser_app.get_resource_ref::<MixtureThermodynamicState>().unwrap();

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let [ni, nj, nk] = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_s = ser_mesh.n_ghost();
    let mut max_diff = 0.0f64;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let cm = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let cs = ser_mesh.idx_raw(
                    offset[0] + i + ng_s,
                    offset[1] + j + ng_s,
                    offset[2] + k + ng_s,
                );
                for s in 0..5 {
                    max_diff = max_diff.max((mpi_sp.y_at(s, cm) - ser_sp.y_at(s, cs)).abs());
                }
                max_diff = max_diff
                    .max((mpi_th.temperature[cm] - ser_th.temperature[cs]).abs() / ser_th.temperature[cs]);
            }
        }
    }
    assert!(
        comm.all_reduce_max(max_diff) < 1e-12,
        "ReactingMultiSpeciesPlugin App MPI invariance diff {:.3e}",
        comm.all_reduce_max(max_diff)
    );
}

#[test]
fn mpi_reacting_multispecies_invariance() {
    let comm = CommHandle::new();
    run_1d_reacting_shock_and_porous_oxidation_mpi(&comm);
    run_2d_closed_box_elemental_conservation_mpi(&comm);
    run_plugin_app_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
