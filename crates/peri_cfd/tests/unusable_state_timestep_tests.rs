//! Every timestep limit stops on every rank when one rank owns an unusable cell.
//!
//! Run on several ranks with:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test unusable_state_timestep_tests`

use std::any::TypeId;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use cfd_eos::{Eos, HomogeneousReactionNetwork, IdealGas};
use cfd_solver::{
    record_unusable_states, unusable_state, CfdStatePlugin, IdealGasPlugin, SolverConfig,
    SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    CommPlugin, FieldRegistry, FieldRegistryPlugin, MeshScheduleSet, StructuredMesh, UniformMesh,
    UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_app::ScheduleSetupSet;
use peri_cfd::prelude::*;

const DT_LARGE: f64 = 1.0;

#[derive(Clone, Copy, Debug)]
enum Limit {
    VolumeAveraged,
    InterfaceClosure,
    Reacting,
}

#[derive(Clone, Copy, Debug)]
enum Fault {
    NanDensity,
    NanMomentum,
    NanEnergy,
    NegativeDensity,
}

impl Fault {
    fn apply(self, u: &mut ConsVar) {
        match self {
            Fault::NanDensity => u.rho = f64::NAN,
            Fault::NanMomentum => u.rho_u = f64::NAN,
            Fault::NanEnergy => u.rho_e = f64::NAN,
            Fault::NegativeDensity => u.rho = -u.rho,
        }
    }
}

/// A uniform gas whose only timestep limit is the one under test.
fn build(limit: Limit) -> App {
    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: 8,
            ny: 4,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [0.08, 0.04, 0.01],
            ..Default::default()
        }));
    match limit {
        Limit::VolumeAveraged | Limit::InterfaceClosure => {
            let state = IdealGas::air().prim_to_cons(&PrimVar::new(1.2, 10.0, 0.0, 0.0, 1e5, 290.0));
            app.add_plugins(IdealGasPlugin)
                .add_plugins(CfdStatePlugin::new(move |_| state))
                .add_plugins(PorosityPlugin::pure_gas())
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(cfd_riemann::Hllc));
            app.add_resource(VolumeAveragedViscousConfig::default());
            app.add_resource(SolverConfig::default());
            app.add_resource(SolverState::default());
            if matches!(limit, Limit::VolumeAveraged) {
                app.add_update_system(
                    volume_averaged_cfl_system::<UniformMesh>,
                    MeshScheduleSet::Setup,
                );
            } else {
                app.add_update_system(
                    volume_averaged_viscous_cfl_system::<UniformMesh>,
                    MeshScheduleSet::Setup,
                );
            }
        }
        Limit::Reacting => {
            let net = Arc::new(HomogeneousReactionNetwork::air_5_species_park());
            let eos = Arc::new(net.eos().clone());
            let y = vec![0.77, 0.23, 0.0, 0.0, 0.0];
            let state = cons_from_primitive_mixture(&eos, 0.25, [120.0, 0.0, 0.0], 1500.0, &y);
            let species = porous_species_config_from_eos(&eos, y, 2.0e-5, 300.0, 101_325.0);
            let coupling = ReactingMultiSpeciesCoupling::with_network(net).with_cfl(0.35);
            app.add_plugins(CfdStatePlugin::new(move |_| state))
                .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
                .add_plugins(ReactingMultiSpeciesPlugin::<UniformMesh>::new(species, coupling));
            app.add_setup_system(
                peri_cfd::euler_porous::init_porosity_system::<UniformMesh>,
                ScheduleSetupSet::Setup,
            );
        }
    }
    app.prepare();
    app
}

/// Index of the owned cell farthest from the origin.
fn last_owned_cell(app: &App) -> usize {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let ng = mesh.n_ghost();
    let [ni, nj, nk] = mesh.dims();
    mesh.idx_raw(ni - 1 + ng, nj - 1 + ng, nk - 1 + ng)
}

fn poison(app: &App, fault: Fault) {
    let cell = last_owned_cell(app);
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    fault.apply(&mut reg.expect_mut::<CfdState>("CfdState").u[cell]);
}

fn stops(app: &mut App) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        app.run();
    }))
    .is_err()
}

#[test]
fn one_unusable_cell_stops_every_rank() {
    let comm = CommHandle::new();
    let (rank, size) = (comm.rank(), comm.size());
    let everywhere = |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(size);

    for limit in [
        Limit::VolumeAveraged,
        Limit::InterfaceClosure,
        Limit::Reacting,
    ] {
        let mut clean = build(limit);
        assert!(everywhere(!stops(&mut clean)), "{limit:?}: a clean run stopped");
        let dt = clean.get_resource_ref::<SolverState>().unwrap().dt;
        assert!(dt > 0.0 && dt < DT_LARGE, "{limit:?}: dt = {dt:e}");

        for fault in [
            Fault::NanDensity,
            Fault::NanMomentum,
            Fault::NanEnergy,
            Fault::NegativeDensity,
        ] {
            let mut app = build(limit);
            if rank == size - 1 {
                poison(&app, fault);
            }
            assert!(
                everywhere(stops(&mut app)),
                "{limit:?} with {fault:?} on rank {}: rank {rank} did not stop",
                size - 1
            );
        }
    }

    let mut app = build(Limit::Reacting);
    if rank == size - 1 {
        let cell = last_owned_cell(&app);
        app.get_mut_resource(TypeId::of::<PorousSpeciesState>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<PorousSpeciesState>()
            .unwrap()
            .rho_eps_y[cell] = f64::NAN;
    }
    assert!(everywhere(stops(&mut app)), "NaN species: rank {rank} did not stop");

    let mut app = build(Limit::VolumeAveraged);
    record_unusable_states(&mut app);
    if rank == size - 1 {
        poison(&app, Fault::NanEnergy);
    }
    assert!(everywhere(!stops(&mut app)), "a recording run stopped");
    assert!(
        everywhere(unusable_state(&app).is_some()),
        "rank {rank} did not record the unusable state"
    );

    comm.barrier();
    comm.finalize();
}
