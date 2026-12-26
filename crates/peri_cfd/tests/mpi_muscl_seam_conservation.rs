#![cfg(feature = "mpi-routing")]

//! Mass and energy conservation of the MUSCL flux across rank seams, with one and two ghost layers.
//!
//! Run with:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test mpi_muscl_seam_conservation`

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use peri_cfd::prelude::*;

const STEPS: usize = 300;

struct SerialCommPlugin;

impl Plugin for SerialCommPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    }
}

fn mesh_config(ng: usize) -> UniformMeshConfig {
    UniformMeshConfig {
        nx: 32,
        ny: 16,
        nz: 1,
        ng,
        bounds_lo: [0.0; 3],
        bounds_hi: [0.032, 0.016, 0.001],
        ..Default::default()
    }
}

fn void_fraction(x: [f64; 3]) -> f64 {
    0.8 + 0.1 * (x[0] / 0.032)
}

/// A pressure pulse at rest in a graded porous box.
fn build(mpi: bool, ng: usize, periodic: bool) -> App {
    let mut bcs = BoundaryRegistry::default();
    for side in [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
    ] {
        if periodic {
            bcs.set(side, Periodic);
        } else {
            bcs.set(side, SlipWall);
        }
    }
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    if mpi {
        app.add_plugins(CommPlugin);
    } else {
        app.add_plugins(SerialCommPlugin);
    }
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(
            UniformMeshPlugin::new(mesh_config(ng))
                .with_halo_periodicity(HaloPeriodicity::on([periodic, periodic, false])),
        )
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(|x| {
            let gas = IdealGas::air();
            let r2 = ((x[0] - 0.013) / 0.004).powi(2) + ((x[1] - 0.006) / 0.004).powi(2);
            let p = 1.0e5 * (1.0 + 0.5 * (-r2).exp());
            let rho = p / (gas.r_gas * 300.0);
            gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p, 300.0)) * void_fraction(x)
        }))
        .add_plugins(PorosityPlugin::prescribed(void_fraction))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            ..Default::default()
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    app.prepare();
    app
}

/// Mass and energy summed over the owned cells of this rank.
fn totals(app: &App) -> [f64; 2] {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .fold([0.0; 2], |t, c| {
            [t[0] + state.u[c].rho, t[1] + state.u[c].rho_e]
        })
}

/// Largest relative density difference from the same cells of a one-rank run.
fn max_density_difference(mpi: &App, serial: &App, ng: usize) -> f64 {
    let grid = GlobalUniformGrid::from_mesh_config(&mesh_config(ng));
    let (mm, sm) = (
        mpi.get_resource_ref::<UniformMesh>().unwrap(),
        serial.get_resource_ref::<UniformMesh>().unwrap(),
    );
    let (mr, sr) = (
        mpi.get_resource_ref::<FieldRegistry>().unwrap(),
        serial.get_resource_ref::<FieldRegistry>().unwrap(),
    );
    let (mu, su) = (
        mr.expect::<CfdState>("CfdState"),
        sr.expect::<CfdState>("CfdState"),
    );
    let offset = grid.local_offset(&mm);
    let [ni, nj, _] = mm.dims();
    let mut worst = 0.0f64;
    for j in 0..nj {
        for i in 0..ni {
            let a = mu.u[mm.idx_raw(i + ng, j + ng, ng)].rho;
            let b = su.u[sm.idx_raw(offset[0] + i + ng, offset[1] + j + ng, ng)].rho;
            worst = worst.max(((a - b) / b).abs());
        }
    }
    worst
}

#[test]
fn muscl_conserves_mass_and_energy_across_rank_seams() {
    let comm = CommHandle::new();
    for periodic in [false, true] {
        for ng in [1, 2] {
            let mut app = build(true, ng, periodic);
            let mut serial = build(false, ng, periodic);
            let sum = |app: &App| totals(app).map(|v| comm.all_reduce_sum(v));
            let before = sum(&app);
            for _ in 0..STEPS {
                app.run();
                serial.run();
            }
            let after = sum(&app);
            let drift = [0, 1].map(|m| ((after[m] - before[m]) / before[m]).abs());
            let parity = comm.all_reduce_max(max_density_difference(&app, &serial, ng));
            let label = format!("ranks={} periodic={periodic} ng={ng}", comm.size());
            if comm.rank() == 0 {
                println!(
                    "{label}: mass {:.2e}, energy {:.2e}, parity {parity:.2e}",
                    drift[0], drift[1]
                );
            }
            assert!(
                drift.iter().all(|d| *d < 1.0e-12),
                "{label}: relative mass and energy drift {drift:?}"
            );
            assert!(
                parity < 1.0e-11,
                "{label}: density differs from one rank by {parity:.3e}"
            );
        }
    }
    comm.barrier();
    comm.finalize();
}
