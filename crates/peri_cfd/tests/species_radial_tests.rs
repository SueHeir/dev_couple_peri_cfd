//! Species of [`PorousSpeciesPlugin`] on an axisymmetric mesh, where y is the radius.
//!
//! The radius is the long axis, so 2 and 4 ranks cut it:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test species_radial_tests`

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, RkStage, SolverConfig, SolverPlugin,
    SolverState,
};
use cfd_state::{ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistryPlugin, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_app::ScheduleSetupSet;
use peri_cfd::prelude::*;

const P: f64 = 1e5;
const T: f64 = 300.0;
const RHO: f64 = 1.2;
/// Outer radius.
const R: f64 = 0.01;

#[derive(Clone)]
struct Case {
    cells: [usize; 2],
    /// Inner radius.
    inner: f64,
    /// Cells grow outwards.
    stretched: bool,
    /// Mass fractions of the gas at the start, and fixed ones at the inner and the outer side.
    start: Vec<f64>,
    sides: [Option<Vec<f64>>; 2],
    diffusivity: Vec<f64>,
    /// Every rank holds the whole mesh.
    alone: bool,
}

/// Adds the communicator of all ranks, or of this one only.
fn add_comm(app: &mut App, alone: bool) {
    #[cfg(feature = "mpi-routing")]
    if alone {
        struct Alone;
        impl Plugin for Alone {
            fn provides(&self) -> Vec<&str> {
                vec!["comm"]
            }
            fn build(&self, app: &mut App) {
                let comm = grass_mpi::SingleProcessComm::new();
                app.add_resource(grass_mpi::CommResource(Box::new(comm)));
            }
        }
        app.add_plugins(Alone);
        return;
    }
    let _ = alone;
    app.add_plugins(CommPlugin);
}

fn state(temperature: f64, rho: f64, u: [f64; 2]) -> ConsVar {
    let p = rho * IdealGas::air().r_gas * temperature;
    IdealGas::air().prim_to_cons(&PrimVar::new(rho, u[0], u[1], 0.0, p, temperature))
}

/// A cylinder or a shell with the gas `gas`, which moves only with `solver`.
fn app(
    case: &Case,
    solver: bool,
    gas: impl Fn([f64; 3]) -> ConsVar + Send + Sync + 'static,
) -> App {
    let [nx, ny] = case.cells;
    let edges: Vec<f64> = (0..=ny)
        .map(|n| n as f64 / ny as f64)
        .map(|x| case.inner + (R - case.inner) * (0.5 * x + 0.5 * x * x))
        .collect();
    let mut app = App::new();
    add_comm(&mut app, case.alone);
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(UniformMeshConfig {
            nx,
            ny,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, case.inner, 0.0],
            bounds_hi: [0.002 * nx as f64, R, 0.01],
            y_edges: case.stretched.then_some(edges),
            ..Default::default()
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(gas))
        .add_plugins(PorosityPlugin::prescribed(|_| 1.0));
    if solver {
        let mut walls = BoundaryRegistry::default();
        for side in 0..6 {
            walls.set(BoundarySide::from_index(side).unwrap(), SlipWall);
        }
        app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(walls))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    } else {
        app.add_resource(SolverState::default());
        app.add_setup_system(
            peri_cfd::euler_porous::init_porosity_system::<UniformMesh>,
            ScheduleSetupSet::Setup,
        );
    }
    app.add_plugins(AxisymPorousPlugin::<UniformMesh>::new(
        AxisymPorousViscousConfig::default(),
    ));
    app.add_resource(Viscosity::Constant(1e-9));
    let species = case.diffusivity.iter();
    let species = species
        .map(|&d| SpeciesProperties::constant_diffusivity("X", 0.03, d))
        .collect();
    let mut config = PorousSpeciesConfig::new(species, case.start.clone())
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_solid_evolution(1500.0, false);
    config
        .boundaries
        .fill(SpeciesBoundaryCondition::Impermeable);
    for (side, fixed) in [BoundarySide::YLo, BoundarySide::YHi]
        .into_iter()
        .zip(&case.sides)
    {
        if let Some(y) = fixed {
            config = config.with_boundary(side, SpeciesBoundaryCondition::Dirichlet(y.clone()));
        }
    }
    app.add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(config));
    app.prepare();
    app
}

fn still(_: [f64; 3]) -> ConsVar {
    state(T, RHO, [0.0; 2])
}

fn with<Q: 'static, O>(app: &App, f: impl FnOnce(&mut Q) -> O) -> O {
    let cell = app.resource_cell(TypeId::of::<Q>()).unwrap();
    let mut resource = cell.borrow_mut();
    f(resource.downcast_mut::<Q>().unwrap())
}

fn step(app: &mut App) {
    app.run();
    while app.get_resource_ref::<SolverState>().unwrap().rk_stage != RkStage::First {
        app.run();
    }
}

/// Takes species steps until `end`. Without a gas solver nothing else sets the time.
fn diffuse(app: &mut App, end: f64) {
    let mut time = 0.0;
    while time < end {
        app.run();
        let dt = with::<SolverState, _>(app, |solver| solver.dt);
        assert!(dt > 0.0 && dt.is_finite(), "{dt}");
        time += dt;
    }
    assert!(
        time < 1.05 * end,
        "the last step was too long: {time:e}, {end:e}"
    );
}

/// Owned cells with their radius and height.
fn owned(app: &App) -> Vec<(usize, f64, f64)> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let ([ni, nj, _], ng) = (mesh.dims(), mesh.n_ghost());
    (0..ni * nj)
        .map(|n| (mesh.idx_raw(n % ni + ng, n / ni + ng, ng), n / ni))
        .map(|(c, j)| (c, mesh.cell_centroid(c)[1], mesh.spacing(1, j)))
        .collect()
}

/// Sets the mass fraction of the first of two species.
fn set_fraction(app: &App, y: impl Fn(f64) -> f64) {
    let cells = owned(app);
    with::<PorousSpeciesState, _>(app, |state| {
        let n = state.n_cells();
        for (c, r, _) in cells {
            let mass = state.rho_eps_y[c] + state.rho_eps_y[n + c];
            (state.y[c], state.y[n + c]) = (y(r), 1.0 - y(r));
            (state.rho_eps_y[c], state.rho_eps_y[n + c]) = (mass * y(r), mass * (1.0 - y(r)));
        }
    });
}

/// Sum of `f(cell, radius)` over the volume of revolution.
fn integral(app: &App, comm: &CommHandle, f: impl Fn(usize, f64) -> f64) -> f64 {
    comm.all_reduce_sum(
        owned(app)
            .into_iter()
            .map(|(c, r, h)| r * h * f(c, r))
            .sum(),
    )
}

/// Root mean square distance of species `s` from `exact` in the volume of revolution.
fn error(app: &App, comm: &CommHandle, s: usize, exact: impl Fn(f64) -> f64) -> f64 {
    let y = with::<PorousSpeciesState, _>(app, |state| {
        let n = state.n_cells();
        state.y[s * n..(s + 1) * n].to_vec()
    });
    let volume = integral(app, comm, |_, _| 1.0);
    (integral(app, comm, |c, r| (y[c] - exact(r)).powi(2)) / volume).sqrt()
}

fn mass_gap(app: &App) -> f64 {
    app.get_resource_ref::<PorousSpeciesState>()
        .unwrap()
        .mass_gap
}

/// Checks that doubling the cells divides the error by `2^order`, and prints it on request.
fn check_order(name: &str, comm: &CommHandle, order: f64, errors: [f64; 3]) {
    let orders = [errors[0] / errors[1], errors[1] / errors[2]].map(f64::log2);
    if std::env::var("SPECIES_RADIAL_ORDERS").is_ok() {
        if comm.is_root() {
            println!(
                "ORDER {name}: errors {}, orders {orders:.2?}",
                errors.map(|e| format!("{e:.2e}")).join(" ")
            );
        }
        return;
    }
    assert!(
        orders[1] > order,
        "{name}: errors {errors:?}, orders {orders:?}"
    );
}

/// Steady diffusion through a shell between two fixed sides: a logarithm of the radius.
fn diffusion_through_a_shell(comm: &CommHandle) {
    for stretched in [false, true] {
        let errors = [8, 16, 32].map(|ny| {
            let (inner, d) = (0.1 * R, 1e-3);
            let case = Case {
                cells: [2, ny],
                inner,
                stretched,
                start: vec![0.5, 0.5],
                sides: [Some(vec![0.9, 0.1]), Some(vec![0.1, 0.9])],
                diffusivity: vec![d; 2],
                alone: false,
            };
            let mut app = app(&case, false, still);
            diffuse(&mut app, 2.0 * R * R / d);
            error(&app, comm, 0, |r| {
                0.9 - 0.8 * (r / inner).ln() / (R / inner).ln()
            })
        });
        check_order(&format!("shell, stretched {stretched}"), comm, 1.8, errors);
    }
}

/// Bessel function of the first kind and order zero.
fn j0(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..30 {
        term *= -0.25 * x * x / f64::from(k * k);
        sum += term;
    }
    sum
}

/// The first radial mode of a cylinder decays at its exact rate, with a closed outer side and with
/// fixed fractions there. A closed cylinder keeps the mass of each species.
fn radial_modes_decay(comm: &CommHandle) {
    for (name, root, side) in [
        ("closed", 3.831_705_970_207_512, None),
        ("fixed", 2.404_825_557_695_773, Some(vec![0.3, 0.7])),
    ] {
        let errors = [8, 16, 32].map(|ny| {
            let d = 1e-3;
            let case = Case {
                cells: [2, ny],
                inner: 0.0,
                stretched: false,
                start: vec![0.3, 0.7],
                sides: [None, side.clone()],
                diffusivity: vec![d; 2],
                alone: false,
            };
            let mut app = app(&case, false, still);
            let mode = |r: f64| j0(root * r / R);
            set_fraction(&app, |r| 0.3 + 0.2 * mode(r));
            let amplitude = |app: &App| {
                let y = with::<PorousSpeciesState, _>(app, |state| state.y.clone());
                let part = integral(app, comm, |c, r| (y[c] - 0.3) * mode(r));
                part / integral(app, comm, |_, r| mode(r).powi(2))
            };
            let mass = |app: &App| {
                let masses = with::<PorousSpeciesState, _>(app, |state| state.rho_eps_y.clone());
                integral(app, comm, |c, _| masses[c])
            };
            let (a, m) = (amplitude(&app), mass(&app));
            let mut time = 0.0;
            let rate = d * (root / R).powi(2);
            while time * rate < 1.0 {
                app.run();
                time += with::<SolverState, _>(&app, |solver| solver.dt);
            }
            if side.is_none() && std::env::var("SPECIES_RADIAL_ORDERS").is_err() {
                let lost = mass(&app) / m - 1.0;
                assert!(
                    lost.abs() < 1e-12,
                    "{ny} cells: the closed cylinder lost {lost:e}"
                );
            }
            (-(amplitude(&app) / a).ln() / (time * rate) - 1.0).abs()
        });
        check_order(&format!("radial mode, {name}"), comm, 1.8, errors);
    }
}

/// Steady radial flow `rho u r = const` through a shell against fixed fractions: a power of the radius.
fn radial_flow_through_a_shell(comm: &CommHandle) {
    for peclet in [4.0, -4.0] {
        let errors = [16, 32, 64].map(|ny| {
            let (inner, d) = (0.2 * R, 1e-3);
            let case = Case {
                cells: [2, ny],
                inner,
                stretched: false,
                start: vec![0.5, 0.5],
                sides: [Some(vec![0.9, 0.1]), Some(vec![0.1, 0.9])],
                diffusivity: vec![d; 2],
                alone: false,
            };
            let mut app = app(&case, false, move |x| {
                state(T, RHO, [0.0, peclet * d / x[1]])
            });
            diffuse(&mut app, 2.0 * R * R / d);
            let shape =
                |r: f64| ((r / inner).powf(peclet) - 1.0) / ((R / inner).powf(peclet) - 1.0);
            error(&app, comm, 0, |r| 0.9 - 0.8 * shape(r))
        });
        check_order(
            &format!("radial flow, Peclet number {peclet}"),
            comm,
            1.8,
            errors,
        );
    }
}

/// With very different diffusivities the species still add up to the gas, none turns negative, and the
/// fixed fractions at both sides act through their true areas.
fn unequal_diffusivities_add_up(comm: &CommHandle) {
    let shell = |ny| {
        let case = Case {
            cells: [2, ny],
            inner: 0.1 * R,
            stretched: true,
            start: vec![0.2, 0.3, 0.5],
            sides: [Some(vec![0.6, 0.0, 0.4]), Some(vec![0.1, 0.5, 0.4])],
            diffusivity: vec![1e-3, 2e-4, 5e-4],
            alone: false,
        };
        let mut app = app(&case, false, still);
        for _ in 0..200 {
            app.run();
            assert!(
                mass_gap(&app) < 1e-12,
                "{ny} cells: gap {:e}",
                mass_gap(&app)
            );
        }
        diffuse(&mut app, 1.0 * R * R / 2e-4);
        let cells = owned(&app);
        let y = with::<PorousSpeciesState, _>(&app, |state| state.y.clone());
        let n = app
            .get_resource_ref::<UniformMesh>()
            .unwrap()
            .n_cells_total();
        let all = cells
            .iter()
            .flat_map(|&(c, ..)| [y[c], y[n + c], y[2 * n + c]]);
        let least = comm.all_reduce_min(all.fold(f64::INFINITY, f64::min));
        assert!(least >= 0.0, "{ny} cells: a fraction of {least:e}");
        // Each species crosses every shell with the same flux in the steady state. Its correction
        // velocity makes the profiles differ from a logarithm, so compare the means of two meshes.
        let volume = integral(&app, comm, |_, _| 1.0);
        [0, 1, 2].map(|s| integral(&app, comm, |c, _| y[s * n + c]) / volume)
    };
    let means = [8, 16, 32].map(shell);
    for s in 0..3 {
        let steps = [means[0][s] - means[1][s], means[1][s] - means[2][s]].map(f64::abs);
        assert!(
            steps[1] < 0.45 * steps[0] + 1e-6,
            "species {s} does not converge: {means:?}"
        );
    }
}

/// A gas that swirls through the cylinder and its species keep one mass, and a uniform composition stays
/// uniform.
fn moving_gas_and_species_keep_one_mass(comm: &CommHandle) {
    let case = Case {
        cells: [8, 32],
        inner: 0.0,
        stretched: true,
        start: vec![0.3, 0.7],
        sides: [None, None],
        diffusivity: vec![2e-5; 2],
        alone: false,
    };
    let gas = |x: [f64; 3]| {
        let wave = std::f64::consts::TAU;
        let u = [
            30.0 * (wave * x[1] / R).cos(),
            40.0 * (0.5 * wave * x[1] / R).sin(),
        ];
        let t = T * (1.0 + 0.3 * (0.5 * wave * x[0] / 0.016).cos());
        state(t, P / (IdealGas::air().r_gas * t), u)
    };
    for uniform in [true, false] {
        let mut app = app(&case, true, gas);
        if !uniform {
            set_fraction(&app, |r| 0.1 + 0.6 * r / R);
        }
        let mut gap = 0.0f64;
        for _ in 0..300 {
            step(&mut app);
            gap = gap.max(mass_gap(&app));
        }
        assert!(gap < 1e-13, "uniform {uniform}: gap {gap:e}");
        let unmatched = with::<PorousSpeciesState, _>(&app, |state| state.unmatched_gas);
        assert!(
            unmatched.abs() < 1e-12,
            "uniform {uniform}: {unmatched:e} without species"
        );
        if uniform {
            let off = error(&app, comm, 0, |_| 0.3);
            assert!(off < 1e-13, "uniform fractions are off by {off:e}");
        }
        let moved = with::<AxisymPorousSoaBuffers, _>(&app, |buffers| {
            buffers
                .mass_source
                .iter()
                .fold(0.0f64, |a, b| a.max(b.abs()))
        });
        assert!(comm.all_reduce_max(moved) > 100.0, "no radial flow");
    }
}

/// All ranks together get the result of one rank with the whole mesh.
fn results_do_not_depend_on_the_ranks(comm: &CommHandle) {
    let runs = [false, true].map(|alone| {
        let case = Case {
            cells: [4, 32],
            inner: 0.0,
            stretched: true,
            start: vec![0.3, 0.7],
            sides: [None, Some(vec![0.8, 0.2])],
            diffusivity: vec![1e-3, 2e-4],
            alone,
        };
        let gas = |x: [f64; 3]| {
            state(
                T,
                RHO,
                [0.0, 40.0 * (std::f64::consts::PI * x[1] / R).sin()],
            )
        };
        let mut app = app(&case, true, gas);
        set_fraction(&app, |r| 0.1 + 0.6 * r / R);
        for _ in 0..200 {
            step(&mut app);
        }
        app
    });
    let [shared, alone] = &runs;
    let whole = owned(alone);
    let y = with::<PorousSpeciesState, _>(alone, |state| state.y.clone());
    let here = with::<PorousSpeciesState, _>(shared, |state| state.y.clone());
    let mesh = app_x(alone);
    let mut off = 0.0f64;
    for ((c, r, _), x) in owned(shared).into_iter().zip(app_x(shared)) {
        let same = |((_, r2, _), x2): (&(usize, f64, f64), &f64)| {
            (r - r2).abs() < 1e-12 && (x - x2).abs() < 1e-12
        };
        let there = whole.iter().zip(&mesh).position(same).unwrap();
        off = off.max((here[c] - y[whole[there].0]).abs());
    }
    let off = comm.all_reduce_max(off);
    assert!(off < 1e-12, "the ranks differ by {off:e}");
    let cut = owned(shared).len() < whole.len();
    assert!(comm.size() == 1 || cut, "the mesh was not cut");
}

/// Height along the axis of each owned cell.
fn app_x(app: &App) -> Vec<f64> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    owned(app)
        .into_iter()
        .map(|(c, ..)| mesh.cell_centroid(c)[0])
        .collect()
}

#[test]
fn species_on_an_axisymmetric_mesh() {
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(
        comm.size(),
        launched,
        "the communicator does not hold every launched process"
    );
    diffusion_through_a_shell(&comm);
    radial_modes_decay(&comm);
    radial_flow_through_a_shell(&comm);
    if std::env::var("SPECIES_RADIAL_ORDERS").is_err() {
        unequal_diffusivities_add_up(&comm);
        moving_gas_and_species_keep_one_mass(&comm);
        results_do_not_depend_on_the_ranks(&comm);
    }
    comm.barrier();
    comm.finalize();
}
