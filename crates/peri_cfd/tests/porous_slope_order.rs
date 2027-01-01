//! Second-order porous slopes use the wall and ghost cells of the same Runge-Kutta stage,
//! whatever the order in which the plugins are added: the flow is the same bit for bit.
//!
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test porous_slope_order`

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_ibm::moving_body::{
    MovingBodyIbmPlugin, MovingRigidBody, PrescribedMotion, RigidBodyShape,
};
use cfd_ibm::{Cylinder, CylinderIbmPlugin, GhostCellIbmPlugin};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, MeshScheduleSet,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_cfd::prelude::*;

const STAGES: usize = 30;
const ORDERS: u64 = 12;
/// Fixed [s]: the CFL step depends on whether the solver or the cylinder is added first.
const DT: f64 = 1.2e-5;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Late {
    Body,
    MovingBody,
    /// A program writes the state and the porosity beyond the low x side itself.
    Ghosts,
}

fn void_fraction(x: Vec3) -> f64 {
    0.8 + 0.15 * (5.0 * x[0]).sin() * (4.0 * x[1]).cos()
}

fn gas(x: Vec3) -> ConsVar {
    let bump = (-((x[0] - 0.4).powi(2) + (x[1] - 0.45).powi(2)) / 0.02).exp();
    let (rho, p) = (1.0 + 0.5 * bump, 1e5 * (1.0 + 0.8 * bump));
    let air = IdealGas::air();
    air.prim_to_cons(&PrimVar::new(
        rho,
        120.0,
        30.0 * (6.0 * x[0]).sin(),
        0.0,
        p,
        0.0,
    ))
}

/// Mirrors the first cell of each row with a part of its velocity, in denser solid.
fn write_ghosts(mesh: Res<UniformMesh>, reg: Res<FieldRegistry>) {
    let mut state = reg.expect_mut::<CfdState>("CfdState");
    let mut porosity = reg.expect_mut::<PorosityField>("PorosityField");
    mesh.for_each_face(&mut |f| {
        if f.patch == Some(BoundarySide::XLo as usize as _) {
            let (u, eps) = (state.u[f.owner], porosity.eps[f.owner]);
            porosity.eps[f.other] = 0.7 * eps;
            state.u[f.other] = ConsVar {
                rho_u: -0.5 * u.rho_u,
                ..u
            } * 0.7;
        }
    });
}

fn drop_slopes(mut slopes: ResMut<IntrinsicMusclSlopes>) {
    slopes.cells_mut().fill([ConsVar::ZERO; 3]);
}

struct Ghosts;

impl Plugin for Ghosts {
    fn build(&self, app: &mut App) {
        app.add_update_system(write_ghosts, MeshScheduleSet::PreFlux);
    }
}

#[derive(Clone, Copy, Debug)]
enum Flux {
    First,
    Second(IntrinsicLimiter),
    /// Second order with a system that drops all slopes.
    Dropped,
}

impl Flux {
    fn add(self, app: &mut App) {
        type Muscl = VolumeAveragedMusclPlugin<UniformMesh>;
        match self {
            Flux::First => app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc)),
            Flux::Second(limiter) => app.add_plugins(Muscl::new(Hllc, limiter)),
            Flux::Dropped => {
                let muscl = Muscl::new(Hllc, IntrinsicLimiter::Minmod);
                app.add_plugins(muscl.with_slope_edit(|app| {
                    app.add_update_system(drop_slopes, MeshScheduleSet::Flux);
                }))
            }
        };
    }
}

type Add = Box<dyn Fn(&mut App)>;

/// The flow after some stages. Order 0 adds the writers of the ghosts before the flux.
fn flow(late: Late, flux: Flux, order: u64) -> Vec<[u64; 5]> {
    let still = gas([9.0, 0.0, 0.0]);
    let center = [0.53, 0.47];
    let mut plugins: Vec<Add> = match late {
        Late::Body => vec![
            Box::new(|app| {
                app.add_plugins(GhostCellIbmPlugin);
            }),
            Box::new(move |app| {
                let cylinder = Cylinder {
                    center_xy: center,
                    radius: 0.16,
                };
                app.add_plugins(CylinderIbmPlugin::new(cylinder, still));
            }),
        ],
        Late::MovingBody => vec![Box::new(move |app| {
            let motion = PrescribedMotion::ConstantVelocity {
                x0: [center[0], center[1], 0.0],
                velocity: [300.0, 200.0, 0.0],
                angle_z: 0.0,
                omega_z: 0.0,
            };
            let shape = RigidBodyShape::Cylinder2D { radius: 0.16 };
            let body = MovingRigidBody::new(0, shape, motion);
            app.add_plugins(MovingBodyIbmPlugin::<UniformMesh>::new(vec![body], still));
        })],
        Late::Ghosts => vec![Box::new(|app| {
            app.add_plugins(Ghosts);
        })],
    };
    plugins.extend([
        Box::new(move |app: &mut App| flux.add(app)) as Add,
        Box::new(|app| {
            app.add_plugins(IdealGasPlugin);
        }),
        Box::new(|app| {
            app.add_plugins(PorosityPlugin::prescribed(void_fraction));
        }),
        Box::new(|app| {
            let walls = (0..3).fold(BoundaryRegistry::default(), |b, a| b.with_axis(a, SlipWall));
            app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(walls));
        }),
        Box::new(|app| {
            app.add_plugins(IntegratorPlugin::rk3());
        }),
        Box::new(|app| {
            let config = SolverConfig {
                fixed_dt: Some(DT),
                ..Default::default()
            };
            app.add_plugins(SolverPlugin::<UniformMesh>::new(config));
        }),
    ]);
    // A shuffle that is the same on every rank.
    let mut random = order;
    for i in (1..plugins.len()).rev().filter(|_| order > 0) {
        random = random
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        plugins.swap(i, (random >> 33) as usize % (i + 1));
    }

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx: 32,
            ny: 32,
            nz: 1,
            ng: 3,
            bounds_lo: [0.0; 3],
            bounds_hi: [1.0, 1.0, 1.0 / 32.0],
            ..Default::default()
        }))
        .add_plugins(CfdStatePlugin::new(|x| gas(x) * void_fraction(x)));
    plugins.iter().for_each(|add| add(&mut app));
    app.prepare();
    for _ in 0..STAGES {
        app.run();
    }
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    (0..mesh.n_cells_total())
        .filter(|&c| mesh.is_local_cell(c))
        .map(|c| state.u[c])
        .map(|u| [u.rho, u.rho_u, u.rho_v, u.rho_w, u.rho_e].map(f64::to_bits))
        .collect()
}

#[test]
fn slopes_do_not_depend_on_the_plugin_order() {
    let comm = CommHandle::new();
    let mut wrong = Vec::new();
    for late in [Late::Body, Late::MovingBody, Late::Ghosts] {
        let first = flow(late, Flux::First, 0);
        for order in 0..4 {
            let dropped = flow(late, Flux::Dropped, order);
            assert!(
                dropped == first,
                "{late:?}, order {order}: the slopes were not dropped"
            );
        }
        for limiter in [IntrinsicLimiter::Minmod, IntrinsicLimiter::VanAlbada] {
            let flux = Flux::Second(limiter);
            let right = flow(late, flux, 0);
            assert!(right != first);
            assert!(right
                .iter()
                .flatten()
                .all(|&b| f64::from_bits(b).is_finite()));
            // To compare with another build: a hash of the order that was always right.
            let hash = right.iter().flatten().fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ b).wrapping_mul(0x100000001b3)
            });
            println!("FLOW {} {late:?} {limiter:?} {hash:016x}", comm.rank());
            let other = (1..=ORDERS)
                .filter(|&order| flow(late, flux, order) != right)
                .count();
            if comm.all_reduce_sum(other as f64) > 0.0 {
                wrong.push(format!("{late:?} {limiter:?}: {other} of {ORDERS} orders"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "the plugin order changes the flow: {wrong:#?}"
    );
    comm.finalize();
}
