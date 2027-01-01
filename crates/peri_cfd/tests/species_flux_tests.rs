//! The species of [`PorousSpeciesPlugin`] move with the mass flux of the gas solver.
//!
//! The critical face of each case lies in the middle of the domain, where 2 and 4 ranks meet:
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test species_flux_tests`

use std::any::TypeId;
use std::f64::consts::TAU;
use std::panic::{catch_unwind, AssertUnwindSafe};

use cfd_boundary::{BoundaryRegistry, Periodic, PressureOutlet, SlipWall};
use cfd_eos::{Eos, IdealGas, Viscosity};
use cfd_ibm::moving_body::{
    FreshCellPolicy, MovingBodyIbmPlugin, MovingRigidBody, PrescribedMotion, RigidBodyShape,
};
use cfd_ibm::{AxisBox, BoxIbmPlugin, GhostCellIbmPlugin};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, RkStage, SolverConfig, SolverPlugin,
    SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar, SolidMask};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const P: f64 = 1e5;
const T: f64 = 300.0;
const LENGTH: f64 = 0.12;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Flux {
    First,
    Muscl,
    LowMach,
}

const FLUXES: [Flux; 3] = [Flux::First, Flux::Muscl, Flux::LowMach];

#[derive(Clone, Copy, Debug)]
enum Ends {
    Periodic,
    Walls,
    /// Pressure difference along x.
    Open(f64),
    /// The same, with fixed species fractions at both sides.
    Fixed(f64),
}

#[derive(Clone, Copy)]
struct Case {
    cells: [usize; 2],
    flux: Flux,
    rk3: bool,
    ends: Ends,
    diffusivity: f64,
    species: bool,
    /// Every rank holds the whole mesh.
    alone: bool,
}

const CASE: Case = Case {
    cells: [48, 1],
    flux: Flux::First,
    rk3: true,
    ends: Ends::Periodic,
    diffusivity: 2e-5,
    species: true,
    alone: false,
};

fn state(pressure: f64, temperature: f64, u: f64) -> ConsVar {
    let air = IdealGas::air();
    let rho = pressure / (air.r_gas * temperature);
    air.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, pressure, temperature))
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

/// Gas `gas` at porosity `eps`; `extra` adds plugins between the solver and the species.
fn app(
    case: Case,
    eps: impl Fn(f64) -> f64 + Copy + Send + Sync + 'static,
    gas: impl Fn(f64) -> ConsVar + Send + Sync + 'static,
    extra: impl FnOnce(&mut App),
) -> App {
    let mut sides = BoundaryRegistry::default();
    for side in [
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        sides.set(side, SlipWall);
    }
    let (lo, hi) = (BoundarySide::XLo, BoundarySide::XHi);
    let side = match case.ends {
        Ends::Periodic => {
            sides.set(lo, Periodic);
            sides.set(hi, Periodic);
            SpeciesBoundaryCondition::Periodic
        }
        Ends::Walls => {
            sides.set(lo, SlipWall);
            sides.set(hi, SlipWall);
            SpeciesBoundaryCondition::Impermeable
        }
        Ends::Open(drop) | Ends::Fixed(drop) => {
            sides.set(lo, PressureOutlet { p: P + drop });
            sides.set(hi, PressureOutlet { p: P });
            match case.ends {
                Ends::Fixed(_) => SpeciesBoundaryCondition::Dirichlet(vec![0.3, 0.7]),
                _ => SpeciesBoundaryCondition::ZeroGradient,
            }
        }
    };
    let periodic = HaloPeriodicity::on([matches!(case.ends, Ends::Periodic), false, false]);
    let mut app = App::new();
    add_comm(&mut app, case.alone);
    app.add_plugins(FieldRegistryPlugin)
        .add_plugins(
            UniformMeshPlugin::new(UniformMeshConfig {
                nx: case.cells[0],
                ny: case.cells[1],
                nz: 1,
                ng: 2,
                bounds_lo: [0.0; 3],
                bounds_hi: [LENGTH, LENGTH / 4.0, 0.01],
                ..Default::default()
            })
            .with_halo_periodicity(periodic),
        )
        .add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| gas(x[0]) * eps(x[0])))
        .add_plugins(PorosityPlugin::prescribed(move |x| eps(x[0])))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(sides))
        .add_plugins(if case.rk3 {
            IntegratorPlugin::rk3()
        } else {
            IntegratorPlugin::euler()
        })
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }));
    if case.flux == Flux::First {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    } else {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    }
    if case.flux == Flux::LowMach {
        let mode = LowMachFluxMode::WeissSmith(WeissSmithPrecondConfig::default());
        with::<PorousEulerSoaBuffers, _>(&app, |buffers| buffers.set_low_mach_flux(mode));
    }
    extra(&mut app);
    if case.species {
        let kind = |name| SpeciesProperties::constant_diffusivity(name, 0.030, case.diffusivity);
        let wall = SpeciesBoundaryCondition::Impermeable;
        let config = PorousSpeciesConfig::new(vec![kind("A"), kind("B")], vec![0.3, 0.7])
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_solid_evolution(1500.0, false)
            .with_boundary(lo, side.clone())
            .with_boundary(hi, side)
            .with_boundary(BoundarySide::YLo, wall.clone())
            .with_boundary(BoundarySide::YHi, wall);
        app.add_plugins(PorousSpeciesPlugin::<UniformMesh>::new(config));
    }
    app
}

fn with<R: 'static, O>(app: &App, f: impl FnOnce(&mut R) -> O) -> O {
    let cell = app.resource_cell(TypeId::of::<R>()).unwrap();
    let mut resource = cell.borrow_mut();
    f(resource.downcast_mut::<R>().unwrap())
}

fn time(app: &App) -> f64 {
    app.get_resource_ref::<SolverState>().unwrap().time
}

fn step(app: &mut App) {
    app.run();
    while app.get_resource_ref::<SolverState>().unwrap().rk_stage != RkStage::First {
        app.run();
    }
}

/// Owned cells and their centres.
fn owned(app: &App) -> Vec<(usize, [f64; 3])> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let ([ni, nj, _], ng) = (mesh.dims(), mesh.n_ghost());
    (0..ni * nj)
        .map(|n| mesh.idx_raw(n % ni + ng, n / ni + ng, ng))
        .map(|c| (c, mesh.cell_centroid(c)))
        .collect()
}

/// Checks that ranks meet in the middle of the domain.
fn check_seam(app: &App, comm: &CommHandle) {
    let first = owned(app)[0].1[0];
    let h = app.get_resource_ref::<UniformMesh>().unwrap().spacing(0, 0);
    let here = (first - 0.5 * h - 0.5 * LENGTH).abs() < 1e-9;
    let seams = comm.all_reduce_sum(f64::from(u8::from(here)));
    assert!(
        comm.size() == 1 || seams > 0.0,
        "no rank seam in the middle"
    );
}

/// Sets the mass fraction of A.
fn set_fraction(app: &App, y: impl Fn([f64; 3]) -> f64) {
    let cells = owned(app);
    with::<PorousSpeciesState, _>(app, |state| {
        let n = state.n_cells();
        for (c, x) in cells {
            let mass = state.rho_eps_y[c] + state.rho_eps_y[n + c];
            for (s, y) in [y(x), 1.0 - y(x)].into_iter().enumerate() {
                state.y[s * n + c] = y;
                state.rho_eps_y[s * n + c] = mass * y;
            }
        }
    });
}

/// Sets the mass fraction of A by cell and centre.
fn set_fraction_by_cell(app: &App, y: impl Fn(usize, [f64; 3]) -> f64) {
    let cells = owned(app);
    set_fraction(app, |x| {
        y(cells.iter().find(|(_, other)| *other == x).unwrap().0, x)
    });
}

fn solid_cells(app: &App) -> Vec<bool> {
    let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
    let solid = registry.expect::<SolidMask>("mask").solid.clone();
    solid
}

fn pulse(x: [f64; 3]) -> f64 {
    0.1 + 0.6 * (-((x[0] - 0.4 * LENGTH) / 0.012).powi(2)).exp()
}

/// Mass of A on all ranks.
fn mass(app: &App, comm: &CommHandle) -> f64 {
    let cells = owned(app);
    comm.all_reduce_sum(with::<PorousSpeciesState, _>(app, |state| {
        cells.iter().map(|&(c, _)| state.rho_eps_y[c]).sum()
    }))
}

fn mass_gap(app: &App) -> f64 {
    app.get_resource_ref::<PorousSpeciesState>()
        .unwrap()
        .mass_gap
}

/// Largest distance of the fraction of A from `y`, over the cells that `pick` names.
fn fraction_error(app: &App, comm: &CommHandle, y: f64, pick: impl Fn(usize) -> bool) -> f64 {
    let cells = owned(app);
    comm.all_reduce_max(with::<PorousSpeciesState, _>(app, |state| {
        let errors = cells
            .iter()
            .filter(|(c, _)| pick(*c))
            .map(|&(c, _)| (state.y[c] - y).abs());
        errors.fold(
            0.0,
            |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) },
        )
    }))
}

fn block(x: f64) -> f64 {
    if x > 0.5 * LENGTH && x < 0.75 * LENGTH {
        0.3
    } else {
        1.0
    }
}

/// A closed box keeps the mass of each species, across porosity jumps and temperature gradients.
fn species_mass_is_conserved(comm: &CommHandle) {
    let warm = |x: f64| state(P, T * (1.0 + 0.5 * (TAU * x / LENGTH).sin()), 60.0);
    for flux in FLUXES {
        for rk3 in [false, true] {
            let case = Case { flux, rk3, ..CASE };
            let jump = app(case, block, |_| state(P, T, 30.0), |_| {});
            let gradient = app(case, |_| 0.8, warm, |_| {});
            for (name, mut app) in [("jump", jump), ("450 to 150 K", gradient)] {
                app.prepare();
                check_seam(&app, comm);
                set_fraction(&app, pulse);
                let start = mass(&app, comm);
                let mut gap = 0.0f64;
                for _ in 0..600 {
                    step(&mut app);
                    gap = gap.max(mass_gap(&app));
                }
                let error = mass(&app, comm) / start - 1.0;
                assert!(gap < 1e-13, "{name}, {flux:?}, rk3 {rk3}: gap {gap:e}");
                assert!(
                    error.abs() < 1e-12,
                    "{name}, {flux:?}, rk3 {rk3}: mass off by {error:e}"
                );
            }
        }
    }
}

/// Seals cells with a solid fraction of 0.9 for the gas.
fn seal(app: &mut App) {
    app.add_resource(VolumeAveragedConfig {
        impermeable_phi_threshold: Some(0.9),
        ..Default::default()
    });
}

/// Faces that are sealed for the gas are sealed for the species.
fn sealed_slabs_take_no_species(comm: &CommHandle) {
    let slab = |x: f64| {
        if x > 0.5 * LENGTH && x < 0.75 * LENGTH {
            0.05
        } else {
            1.0
        }
    };
    for flux in FLUXES {
        let case = Case {
            flux,
            ends: Ends::Open(100.0),
            diffusivity: 1e-3,
            ..CASE
        };
        let mut app = app(case, slab, |_| state(P, T, 0.0), seal);
        app.prepare();
        check_seam(&app, comm);
        set_fraction(&app, |x| if slab(x[0]) < 0.5 { 0.0 } else { 0.3 });
        for _ in 0..600 {
            step(&mut app);
        }
        let cells = owned(&app);
        let inside = |c: usize| cells.iter().any(|&(i, x)| i == c && slab(x[0]) < 0.5);
        let leak = fraction_error(&app, comm, 0.0, inside);
        assert_eq!(leak, 0.0, "{flux:?}: species in the slab");
        let outside = fraction_error(&app, comm, 0.3, |c| !inside(c));
        assert!(
            outside < 1e-12,
            "{flux:?}: the gas outside changed by {outside:e}"
        );
    }
}

/// The same for a slab that touches a side with fixed fractions.
fn slabs_at_a_side_take_no_species(comm: &CommHandle) {
    let slab = |x: f64| if x > 0.5 * LENGTH { 0.05 } else { 1.0 };
    for flux in FLUXES {
        let case = Case {
            flux,
            ends: Ends::Fixed(100.0),
            diffusivity: 1e-3,
            ..CASE
        };
        let mut app = app(case, slab, |_| state(P, T, 0.0), seal);
        app.prepare();
        check_seam(&app, comm);
        set_fraction(&app, |x| if slab(x[0]) < 0.5 { 0.0 } else { 0.3 });
        for _ in 0..600 {
            step(&mut app);
        }
        let cells = owned(&app);
        let inside = |c: usize| cells.iter().any(|&(i, x)| i == c && slab(x[0]) < 0.5);
        let leak = fraction_error(&app, comm, 0.0, inside);
        assert_eq!(leak, 0.0, "{flux:?}: species in the slab");
    }
}

/// Species do not pass through an immersed body.
fn bodies_are_walls(comm: &CommHandle) {
    for flux in FLUXES {
        let case = Case {
            cells: [48, 12],
            flux,
            diffusivity: 1e-3,
            ..CASE
        };
        let gas = state(P, T, 20.0);
        let mut app = app(
            case,
            |_| 1.0,
            move |_| gas,
            |app| {
                let body = AxisBox::new([0.5 * LENGTH, 0.01, -1.0], [0.75 * LENGTH, 0.02, 1.0]);
                app.add_plugins(GhostCellIbmPlugin)
                    .add_plugins(BoxIbmPlugin::<UniformMesh>::new(body, gas));
            },
        );
        app.prepare();
        check_seam(&app, comm);
        let solid = {
            let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mask = registry.expect::<SolidMask>("mask");
            mask.solid.clone()
        };
        let cells = owned(&app);
        set_fraction(&app, |x| {
            let c = cells.iter().find(|(_, y)| *y == x).unwrap().0;
            if solid[c] {
                0.0
            } else {
                0.3
            }
        });
        for _ in 0..300 {
            step(&mut app);
        }
        let leak = fraction_error(&app, comm, 0.3, |c| !solid[c]);
        assert!(
            leak < 1e-12,
            "{flux:?}: the body changed the gas around it by {leak:e}"
        );
        let inside = fraction_error(&app, comm, 0.0, |c| solid[c]);
        assert_eq!(inside, 0.0, "{flux:?}: species in the body");
    }
}

/// The same for a body that touches sides with fixed fractions.
fn bodies_at_a_side_take_no_species(comm: &CommHandle) {
    for flux in FLUXES {
        let case = Case {
            cells: [48, 12],
            flux,
            ends: Ends::Fixed(100.0),
            diffusivity: 1e-3,
            ..CASE
        };
        let gas = state(P, T, 0.0);
        let mut app = app(
            case,
            |_| 1.0,
            move |_| gas,
            |app| {
                let body = AxisBox::new([0.5 * LENGTH, 0.01, -1.0], [2.0 * LENGTH, 0.02, 1.0]);
                app.add_plugins(GhostCellIbmPlugin)
                    .add_plugins(BoxIbmPlugin::<UniformMesh>::new(body, gas));
            },
        );
        app.prepare();
        check_seam(&app, comm);
        let solid = solid_cells(&app);
        set_fraction_by_cell(&app, |c, _| if solid[c] { 0.0 } else { 0.3 });
        for _ in 0..300 {
            step(&mut app);
        }
        let inside = fraction_error(&app, comm, 0.0, |c| solid[c]);
        assert_eq!(inside, 0.0, "{flux:?}: species in the body");
    }
}

/// Largest distance of the fraction of A between an app on all ranks and one with the whole mesh.
fn rank_error(shared: &App, alone: &App, comm: &CommHandle) -> f64 {
    let whole = owned(alone);
    let fractions = with::<PorousSpeciesState, _>(alone, |state| state.y.clone());
    let mut error = 0.0f64;
    for (c, x) in owned(shared) {
        let near = |y: &[f64; 3]| (0..2).all(|a| (x[a] - y[a]).abs() < 1e-9);
        let there = whole.iter().find(|(_, y)| near(y)).unwrap().0;
        let here = with::<PorousSpeciesState, _>(shared, |state| state.y[c]);
        error = error.max((here - fractions[there]).abs());
    }
    comm.all_reduce_max(error)
}

/// A large block that opens at once is filled from its edge inwards, on any rank count.
fn large_openings_are_filled_from_the_edge(comm: &CommHandle) {
    let block = |x: [f64; 3]| (x[0] / LENGTH - 0.5).abs() < 0.12 && (x[1] - 0.015).abs() < 0.01;
    let runs = [false, true].map(|alone| {
        let case = Case {
            cells: [48, 12],
            alone,
            ..CASE
        };
        let mut app = app(
            case,
            |_| 1.0,
            |_| state(P, T, 0.0),
            |app| {
                field_core::register_field_data!(app, SolidMask::default());
            },
        );
        app.prepare();
        let mark = |app: &App, solid: bool| {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut mask = registry.expect_mut::<SolidMask>("mask");
            for (c, flag) in mask.solid.iter_mut().enumerate() {
                *flag = solid && block(mesh.cell_centroid(c));
            }
        };
        mark(&app, true);
        step(&mut app);
        set_fraction(&app, |x| {
            if block(x) {
                0.0
            } else {
                0.45 + x[0] + 5.0 * x[1]
            }
        });
        mark(&app, false);
        step(&mut app);
        app
    });
    let error = rank_error(&runs[0], &runs[1], comm);
    assert!(error < 1e-12, "the ranks differ by {error:e}");
    // Every cell now lies within the range of the gas around the block, 0.45 to 0.72. The fractions
    // inside the block (0) and those of the set-up (0.3) do not.
    let error = fraction_error(&runs[0], comm, 0.585, |_| true);
    assert!(
        error < 0.135,
        "fractions are up to {error} from the middle of their range"
    );
}

/// Cells that a moving body leaves get the composition of the gas around them, on any rank count.
fn uncovered_cells_take_the_gas_around_them(comm: &CommHandle) {
    let moving = |flux, policy, alone| {
        let gas = state(P, T, 0.0);
        let case = Case {
            cells: [48, 24],
            flux,
            alone,
            ..CASE
        };
        let app = app(
            case,
            |_| 1.0,
            move |_| gas,
            |app| {
                let shape = RigidBodyShape::RoundedBox2D {
                    half_extents: [0.012, 0.006],
                    corner_radius: 0.0,
                };
                let motion = PrescribedMotion::ConstantVelocity {
                    x0: [0.4 * LENGTH, 0.015, 0.0],
                    velocity: [60.0, 10.0, 0.0],
                    angle_z: 0.0,
                    omega_z: 0.0,
                };
                let body = MovingRigidBody::new(0, shape, motion);
                let plugin = MovingBodyIbmPlugin::<UniformMesh>::new(vec![body], gas);
                app.add_plugins(plugin.with_fresh_cell_policy(policy));
            },
        );
        app
    };
    for flux in [Flux::First, Flux::Muscl] {
        for policy in [
            FreshCellPolicy::NormalInterpolated,
            FreshCellPolicy::ConservativeRedistribute,
        ] {
            let mut app = moving(flux, policy, false);
            app.prepare();
            let start = solid_cells(&app);
            set_fraction_by_cell(&app, |c, _| if start[c] { 0.0 } else { 0.3 });
            while time(&app) < 3e-4 {
                step(&mut app);
            }
            let now = solid_cells(&app);
            let left = owned(&app)
                .iter()
                .filter(|(c, _)| start[*c] && !now[*c])
                .count();
            assert!(
                comm.all_reduce_sum(left as f64) > 20.0,
                "the body hardly moved"
            );
            let error = fraction_error(&app, comm, 0.3, |c| !now[c]);
            assert!(
                error < 1e-12,
                "{flux:?}, {policy:?}: the gas is off by {error:e}"
            );
        }
        // Uneven fractions, against one rank with the whole mesh.
        let policy = FreshCellPolicy::NormalInterpolated;
        let runs = [false, true].map(|alone| {
            let mut app = moving(flux, policy, alone);
            app.prepare();
            set_fraction(&app, |x| pulse(x) + 5.0 * x[1]);
            while time(&app) < 3e-4 {
                step(&mut app);
            }
            app
        });
        let error = rank_error(&runs[0], &runs[1], comm);
        assert!(error < 1e-12, "{flux:?}: the ranks differ by {error:e}");
    }
}

/// Mass of each species on all ranks.
fn masses(app: &App, comm: &CommHandle) -> [f64; 2] {
    let cells = owned(app);
    [0, 1].map(|s| {
        comm.all_reduce_sum(with::<PorousSpeciesState, _>(app, |state| {
            cells.iter().map(|&(c, _)| state.rho_eps_y_at(s, c)).sum()
        }))
    })
}

fn unmatched_gas(app: &App) -> f64 {
    app.get_resource_ref::<PorousSpeciesState>()
        .unwrap()
        .unmatched_gas
}

/// Released gas brings its own composition, everywhere or in a part of one row at the rank seam.
fn released_gas_brings_its_species(comm: &CommHandle) {
    let (rate, energy) = (60.0, 60.0 * 1004.5 * T);
    for flux in FLUXES {
        for (local, by_cell) in [(false, false), (false, true), (true, true)] {
            let case = Case {
                cells: [48, 12],
                flux,
                ends: Ends::Walls,
                ..CASE
            };
            let mut app = app(
                case,
                |_| 0.8,
                |_| state(P, T, 0.0),
                |app| {
                    app.add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());
                },
            );
            app.prepare();
            check_seam(&app, comm);
            let (h, row) = (LENGTH / 48.0, LENGTH / 4.0 / 12.0);
            let hit = |x: [f64; 3]| {
                let middle = (x[0] - 0.5 * LENGTH).abs() < 3.0 * h;
                !local || (middle && x[1] > 5.0 * row && x[1] < 6.0 * row)
            };
            let cells = owned(&app);
            let n = app
                .get_resource_ref::<UniformMesh>()
                .unwrap()
                .n_cells_total();
            with::<PointMassEnergySourceField, _>(&app, |field| {
                field.reset(n);
                for &(c, _) in cells.iter().filter(|(_, x)| hit(*x)) {
                    if by_cell {
                        field.add_gas(c, &[0.1 * rate, 0.9 * rate], energy);
                    } else {
                        field.s_rho[c] = rate;
                        field.s_e[c] = energy;
                    }
                }
                if !by_cell {
                    field.set_composition(&[0.1, 0.9]);
                }
            });
            let count = comm.all_reduce_sum(cells.iter().filter(|(_, x)| hit(*x)).count() as f64);
            let start = masses(&app, comm);
            let mut gap = 0.0f64;
            for _ in 0..200 {
                step(&mut app);
                gap = gap.max(mass_gap(&app));
            }
            let name = format!("{flux:?}, local {local}, by cell {by_cell}");
            let added = count * rate * time(&app);
            assert!(
                added / (start[0] + start[1]) > 1e-4,
                "{name}: hardly any gas released"
            );
            for (s, (mass, share)) in masses(&app, comm).into_iter().zip([0.1, 0.9]).enumerate() {
                let error = mass / (start[s] + share * added) - 1.0;
                assert!(
                    error.abs() < 1e-12,
                    "{name}: mass of species {s} is off by {error:e}"
                );
            }
            assert!(gap < 1e-13, "{name}: gap {gap:e}");
            assert!(
                unmatched_gas(&app).abs() < 1e-12,
                "{name}: {:e}",
                unmatched_gas(&app)
            );
        }
    }
}

/// Gas at rest in walls, and its source field filled by `fill` with the owned cells and a halo cell.
fn with_source(fill: impl FnOnce(&mut PointMassEnergySourceField, &[usize], usize)) -> App {
    let case = Case {
        ends: Ends::Walls,
        ..CASE
    };
    let mut app = app(
        case,
        |_| 0.8,
        |_| state(P, T, 0.0),
        |app| {
            app.add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());
        },
    );
    app.prepare();
    let cells: Vec<usize> = owned(&app).into_iter().map(|(c, _)| c).collect();
    let n = app
        .get_resource_ref::<UniformMesh>()
        .unwrap()
        .n_cells_total();
    with::<PointMassEnergySourceField, _>(&app, |field| {
        field.reset(n);
        fill(field, &cells, 0);
    });
    app
}

/// A source that names its gas wrongly in one cell, which only the last rank holds, stops every rank.
fn sources_must_add_up(comm: &CommHandle) {
    type Fill = fn(&mut PointMassEnergySourceField, &[usize], usize, bool);
    let here = comm.rank() + 1 == comm.size();
    let faults: [(&str, &str, Fill); 5] = [
        ("gas twice", "is not the sum", |field, cells, _, here| {
            cells
                .iter()
                .for_each(|&c| field.add_gas(c, &[1.0, 9.0], 0.0));
            field.s_rho[cells[2]] *= if here { 2.0 } else { 1.0 };
        }),
        (
            "gas in another cell",
            "is not the sum",
            |field, cells, _, here| {
                if here {
                    field.add_gas(cells[1], &[1.0, 9.0], 0.0);
                    field.s_rho.swap(cells[1], cells[2]);
                }
            },
        ),
        (
            "unmarked reaction gas",
            "is not the sum",
            |field, cells, _, here| {
                cells
                    .iter()
                    .for_each(|&c| field.add_gas(c, &[1.0, 9.0], 0.0));
                field.s_rho[cells[2]] += if here { 3.0 } else { 0.0 };
            },
        ),
        ("NaN", "is not finite", |field, cells, _, here| {
            field.set_composition(&[0.1, 0.9]);
            field.s_rho[cells[2]] = if here { f64::NAN } else { 1.0 };
        }),
        ("halo cell", "halo cell", |field, _, halo, here| {
            if here {
                field.add_gas(halo, &[1.0, 9.0], 0.0);
            }
        }),
    ];
    for (name, text, fill) in faults {
        let mut app = with_source(|field, cells, halo| fill(field, cells, halo, here));
        let run = catch_unwind(AssertUnwindSafe(|| {
            app.run();
        }));
        let message = run
            .err()
            .and_then(|p| p.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let place = format!("on rank {}, cell [", comm.size() - 1);
        let right = message.contains(text) && message.contains(&place);
        let ranks = comm.all_reduce_sum(f64::from(u8::from(right)));
        assert_eq!(
            ranks,
            f64::from(comm.size()),
            "{name}, rank {}: {message:?}",
            comm.rank()
        );
    }
    // A field for another mesh on the last rank, too short and too long.
    for change in [-3, 3] {
        let mut app = with_source(|field, _, _| {
            let n = field.s_rho.len() as i64 + if here { change } else { 0 };
            field.reset(n as usize);
            field.s_rho.fill(10.0);
            field.set_composition(&[0.1, 0.9]);
        });
        let run = catch_unwind(AssertUnwindSafe(|| {
            app.run();
        }));
        let message = run
            .err()
            .and_then(|p| p.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        let right = message.contains("one entry for each cell of the mesh");
        let ranks = comm.all_reduce_sum(f64::from(u8::from(right)));
        assert_eq!(
            ranks,
            f64::from(comm.size()),
            "{change}, rank {}: {message:?}",
            comm.rank()
        );
    }
    // Release and uptake that cancel but for round-off are right, also with reaction gas and again after
    // a reset. So is a field that nobody has filled yet.
    let calls: [&[[f64; 2]]; 3] = [
        &[[0.1, 0.7], [0.2, 0.1], [-0.3, -0.8]],
        &[[60.1, 600.3], [-60.099, -600.291]],
        &[[1e-3, 1e5], [3.3, -1e5], [-3.3, 1e-9]],
    ];
    for reaction in [None, Some(0.7)] {
        for calls in calls {
            let mut app = with_source(|field, cells, _| {
                let fill = |field: &mut PointMassEnergySourceField| {
                    for &c in cells {
                        for (n, rates) in calls.iter().enumerate() {
                            field.add_gas(c, rates, 0.0);
                            if let Some(rate) = reaction {
                                field.add_reaction_gas(
                                    c,
                                    if n == 0 { rate } else { -rate / 2.1 },
                                    0.0,
                                );
                            }
                        }
                    }
                };
                fill(field);
                field.reset(field.s_rho.len());
                fill(field);
            });
            step(&mut app);
        }
    }
    let mut app = with_source(|field, _, _| {
        field.reset(0);
        field.set_composition(&[0.1, 0.9]);
    });
    step(&mut app);
    // Released gas, gas from the reaction law, and a sink in the same cell are all told apart.
    let mut app = with_source(|field, cells, _| {
        for &c in cells {
            field.add_gas(c, &[2.0, 8.0], 0.0);
            field.add_reaction_gas(c, 3.0, 0.0);
            field.add_gas(c, &[-1.0, -1.0], 0.0);
        }
    });
    let start = masses(&app, comm);
    for _ in 0..50 {
        step(&mut app);
    }
    // No reaction law puts the 3 kg/(m³·s) into the species here, so the gas exceeds them by that.
    let added = 48.0 * time(&app);
    let total = start[0] + start[1];
    let expected = 3.0 * added / (total + 11.0 * added);
    assert!(
        (unmatched_gas(&app) / expected - 1.0).abs() < 1e-2,
        "{:e}",
        unmatched_gas(&app)
    );
}

/// Gas that leaves fast through a side with fixed fractions takes the composition of the cell with it.
fn outflow_ignores_fixed_fractions(comm: &CommHandle) {
    for flux in FLUXES {
        // Through the low side, then through the high one.
        for drop in [-3_000.0, 3_000.0] {
            let case = Case {
                flux,
                ends: Ends::Fixed(drop),
                diffusivity: 1e-9,
                ..CASE
            };
            let mut app = app(case, |_| 0.8, move |_| state(P, T, 0.02 * drop), |_| {});
            app.prepare();
            set_fraction(&app, |_| 0.05);
            for _ in 0..400 {
                step(&mut app);
            }
            // The gas that came in with 0.3 has not reached the outflow half yet.
            let cells = owned(&app);
            let out = |c: usize| {
                let x = cells.iter().find(|(i, _)| *i == c).unwrap().1[0];
                (x < 0.5 * LENGTH) == (drop < 0.0)
            };
            let error = fraction_error(&app, comm, 0.05, out);
            assert!(
                error < 1e-3,
                "{flux:?}, {drop} Pa: fractions near the outflow off by {error:e}"
            );
            let unmatched = unmatched_gas(&app);
            assert!(
                unmatched.abs() < 1e-12,
                "{flux:?}, {drop} Pa: {unmatched:e} unmatched"
            );
        }
    }
}

/// Where the positivity limiter cuts the change of a cell, uniform fractions stay uniform.
fn limited_cells_keep_their_composition(comm: &CommHandle) {
    for flux in [Flux::First, Flux::Muscl] {
        let case = Case {
            flux,
            ends: Ends::Walls,
            ..CASE
        };
        let burst = |x: f64| state(if x < 0.5 * LENGTH { 100.0 * P } else { P }, T, 0.0);
        let mut app = app(
            case,
            |_| 0.8,
            burst,
            |app| {
                app.add_plugins(PorousPositivityPlugin::<UniformMesh>::new(
                    PorousPositivityConfig {
                        rho_floor_frac: 0.95,
                        e_int_floor_frac: 0.95,
                        check_eos_pressure: true,
                    },
                ));
            },
        );
        app.prepare();
        check_seam(&app, comm);
        for _ in 0..300 {
            step(&mut app);
        }
        let limited = with::<PorousPositivityStats, _>(&app, |s| s.total_limited_cell_stages);
        let limited = comm.all_reduce_sum(limited as f64);
        assert!(limited > 0.0, "{flux:?}: the limiter did not act");
        let error = fraction_error(&app, comm, 0.3, |_| true);
        assert!(
            error < 1e-12,
            "{flux:?}: fractions off by {error:e} after {limited} cuts"
        );
    }
}

/// With local time steps the masses meet once the gas is steady.
fn local_time_steps_end_without_a_gap(comm: &CommHandle) {
    let mild = |x: f64| 1.0 - 0.3 * (1.0 + ((x - 0.5 * LENGTH) / 0.006).tanh());
    let case = Case {
        cells: [48, 2],
        ends: Ends::Open(10_000.0),
        ..CASE
    };
    let mut app = app(
        case,
        mild,
        |_| state(P, T, 5.0),
        |app| {
            let axisymmetric = AxisymPorousViscousConfig {
                include_inviscid_source: false,
                ..Default::default()
            };
            app.add_plugins(
                AxisymPorousPlugin::<UniformMesh>::new(axisymmetric)
                    .with_lts(AxisymLtsConfig::default()),
            );
            app.add_resource(Viscosity::Constant(1e-6));
        },
    );
    app.prepare();
    check_seam(&app, comm);
    let mut largest = 0.0f64;
    let mut ratio = 0.0f64;
    for _ in 0..40_000 {
        step(&mut app);
        if largest > 0.0 && mass_gap(&app) < 1e-10 {
            break;
        }
        largest = largest.max(mass_gap(&app));
        ratio = ratio.max(with::<AxisymPorousSoaBuffers, _>(&app, |b| b.lts_max_ratio));
    }
    let gap = mass_gap(&app);
    assert!(
        ratio > 1.1 && largest > 1e-5,
        "local steps up to {ratio}, gap up to {largest:e}"
    );
    assert!(gap < 1e-9, "gap {gap:e} at the end, largest {largest:e}");
    assert!(fraction_error(&app, comm, 0.3, |_| true) < 1e-12);
}

/// Dual time is refused with species on every rank; quasi-steady relaxation runs.
fn dual_time_refuses_species(comm: &CommHandle) {
    let everywhere =
        |flag: bool| comm.all_reduce_sum(f64::from(u8::from(flag))) == f64::from(comm.size());
    let dual = PorousFlowAdvanceMode::DualTime {
        order: DualTimeOrder::Bdf2,
        point_implicit_scale: true,
    };
    for (mode, species) in [
        (dual, true),
        (dual, false),
        (PorousFlowAdvanceMode::QuasiSteady, true),
        (PorousFlowAdvanceMode::QuasiSteady, false),
    ] {
        let case = Case {
            species,
            ends: Ends::Open(50.0),
            ..CASE
        };
        let mut app = app(
            case,
            |_| 0.8,
            |_| state(P, T, 5.0),
            |app| {
                app.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());
            },
        );
        app.prepare();
        // An app may put a species state of its own in place of that of the plugin.
        if species {
            let own = with::<PorousSpeciesState, _>(&app, |state| {
                PorousSpeciesState::new(state.n_species(), state.n_cells())
            });
            with::<PorousSpeciesState, _>(&app, |state| *state = own);
        }
        let config = QuasiSteadyConfig {
            mode,
            max_substeps: 20,
            ..Default::default()
        };
        let run = catch_unwind(AssertUnwindSafe(|| {
            advance_porous_flow_quasi_steady(&mut app, 1e-4, &config);
        }));
        let message = run
            .err()
            .map(|p| *p.downcast_ref::<&str>().unwrap_or(&"another payload"));
        let refused = message
            .as_ref()
            .is_some_and(|m| m.contains("cannot advance species"));
        let expected = species && mode != PorousFlowAdvanceMode::QuasiSteady;
        let right = refused == expected && message.is_some() == expected;
        assert!(
            everywhere(right),
            "{mode:?}, species {species}: {message:?}"
        );
    }
}

/// The species leave every bit of the gas as it is.
fn species_do_not_touch_the_gas() {
    for flux in FLUXES {
        let mut runs = [true, false].map(|species| {
            let case = Case {
                flux,
                species,
                ends: Ends::Open(300.0),
                ..CASE
            };
            let mut app = app(case, block, |_| state(P, T, 5.0), |_| {});
            app.prepare();
            app
        });
        for _ in 0..300 {
            runs.iter_mut().for_each(step);
        }
        assert_eq!(
            time(&runs[0]).to_bits(),
            time(&runs[1]).to_bits(),
            "{flux:?}"
        );
        let [a, b] = [&runs[0], &runs[1]].map(|app| {
            let registry = app.get_resource_ref::<FieldRegistry>().unwrap();
            let gas = registry.expect::<CfdState>("gas");
            owned(app)
                .iter()
                .map(|&(c, _)| gas.u[c])
                .collect::<Vec<_>>()
        });
        assert_eq!(a, b, "{flux:?}");
    }
}

#[test]
fn species_move_with_the_gas() {
    let comm = CommHandle::new();
    let launched = std::env::var("OMPI_COMM_WORLD_SIZE").map_or(1, |n| n.parse().unwrap());
    assert_eq!(
        comm.size(),
        launched,
        "the communicator does not hold every launched process"
    );
    species_mass_is_conserved(&comm);
    sealed_slabs_take_no_species(&comm);
    slabs_at_a_side_take_no_species(&comm);
    bodies_are_walls(&comm);
    bodies_at_a_side_take_no_species(&comm);
    uncovered_cells_take_the_gas_around_them(&comm);
    large_openings_are_filled_from_the_edge(&comm);
    released_gas_brings_its_species(&comm);
    sources_must_add_up(&comm);
    outflow_ignores_fixed_fractions(&comm);
    limited_cells_keep_their_composition(&comm);
    local_time_steps_end_without_a_gap(&comm);
    dual_time_refuses_species(&comm);
    species_do_not_touch_the_gas();
    comm.barrier();
    comm.finalize();
}
