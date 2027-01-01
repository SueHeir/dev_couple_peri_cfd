//! Heat flux and shear at isothermal and radiating domain walls follow from the wall temperature,
//! also where the gas is much hotter than the wall and the ghost temperature is limited, and on
//! every number of ranks.
//!
//! `mpirun -np 4 cargo test -p peri_cfd --features mpi-routing --test porous_wall_temperature`

use std::panic::{catch_unwind, AssertUnwindSafe};

use cfd_boundary::{
    boundary_system, BoundaryCondition, BoundaryRegistry, IsothermalWall, Periodic,
    RadiativeEquilibriumWall, SlipWall, StructuredBoundaryPlugin,
};
use cfd_eos::{
    thermal_conductivity_cp, Eos, EquilibriumAir, IdealGas, Prandtl, Viscosity, STEFAN_BOLTZMANN,
};
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar, WallFaceTemperatures};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    HaloTopology, MeshScheduleSet, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const T_WALL: f64 = 300.0;
const EPS: f64 = 0.6;
const EMISSIVITY: f64 = 0.8;
const WALLS: [BoundarySide; 3] = [BoundarySide::XLo, BoundarySide::XHi, BoundarySide::YHi];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Operator {
    Scaled,
    InterfaceClosure,
    Axisymmetric,
    /// Axisymmetric without porosity, behind the boundary plugin of the flow solver.
    AxisymmetricGas,
    /// Porosity given by a [`VolumeAveragedBc`] on each wall.
    WrappedWall,
    /// The same with the axisymmetric operator.
    AxisymmetricWrappedWall,
}

const OPERATORS: [Operator; 6] = [
    Operator::Scaled,
    Operator::InterfaceClosure,
    Operator::Axisymmetric,
    Operator::AxisymmetricGas,
    Operator::WrappedWall,
    Operator::AxisymmetricWrappedWall,
];

impl Operator {
    fn axisymmetric(self) -> bool {
        use Operator::*;
        matches!(self, Axisymmetric | AxisymmetricGas | AxisymmetricWrappedWall)
    }

    fn wrapped(self) -> bool {
        matches!(self, Operator::WrappedWall | Operator::AxisymmetricWrappedWall)
    }

    fn porosity(self) -> f64 {
        if self == Operator::AxisymmetricGas { 1.0 } else { EPS }
    }
}

/// Uniform gas at the temperature `t` with the speed `v` along z, between three walls `wall`.
fn app<B>(op: Operator, wall: B, visc: Viscosity, t: f64, v: f64) -> App
where
    B: BoundaryCondition + Copy + 'static,
{
    let air = IdealGas::air();
    let u = air.prim_to_cons(&PrimVar::new(1.0, 0.0, 0.0, v, air.r_gas * t, t)) * op.porosity();
    let mut app = App::new();
    app.add_plugins(CommPlugin).add_plugins(FieldRegistryPlugin).add_plugins(
        UniformMeshPlugin::new(UniformMeshConfig {
            nx: 8,
            ny: 8,
            nz: 2,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [8.4, 8.0, 2.0],
            x_edges: Some(vec![0.0, 1.0, 2.5, 3.5, 4.2, 5.0, 6.0, 7.1, 8.4]),
            y_edges: None,
            z_edges: None,
        })
        .with_halo_topology(HaloTopology::Full26)
        .with_halo_periodicity(HaloPeriodicity::on([false, false, true])),
    );
    app.add_plugins(CfdStatePlugin::new(move |_| u))
        .add_plugins(IdealGasPlugin)
        .add_plugins(IntegratorPlugin::euler());
    // Built directly: the test has no inviscid flux.
    SolverPlugin::<UniformMesh>::new(SolverConfig {
        fixed_dt: Some(1e-9),
        viscous: false,
        ..Default::default()
    })
    .build(&mut app);
    app.add_resource(visc);
    let mut bcs = BoundaryRegistry::default();
    for side in WALLS {
        if op.wrapped() {
            bcs.set(side, VolumeAveragedBc::new(EPS, wall));
        } else {
            bcs.set(side, wall);
        }
    }
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);
    if op != Operator::AxisymmetricGas {
        app.add_plugins(PorosityPlugin::prescribed(|_| EPS));
        app.add_setup_system(init_porosity_system::<UniformMesh>, grass_app::ScheduleSetupSet::Setup);
    }
    if op == Operator::AxisymmetricGas {
        app.add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs));
    } else if op.wrapped() {
        app.add_resource(bcs);
        app.add_resource(WallFaceTemperatures::default());
        app.add_update_system(boundary_system::<UniformMesh>, MeshScheduleSet::Boundary);
    } else {
        app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));
    }
    match op {
        Operator::Scaled | Operator::WrappedWall => {
            app.add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
                VolumeAveragedViscousConfig::default(),
            ));
        }
        Operator::InterfaceClosure => {
            app.add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
                VolumeAveragedViscousConfig {
                    closure: Some(InterfaceDiffusiveClosure::SUBCELL_DEFAULT),
                    ..Default::default()
                },
            ));
        }
        Operator::Axisymmetric | Operator::AxisymmetricWrappedWall => {
            app.add_plugins(AxisymPorousPlugin::<UniformMesh>::new(Default::default()));
        }
        Operator::AxisymmetricGas => {
            app.add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                AxisymViscousConfig { scaling: None, ..Default::default() },
            ));
        }
    }
    app.prepare();
    app
}

/// What the gas loses at each wall face: `given(half width of the cell)` is `[heat, shear]` per
/// area. Returns the cells where the operator gives something else.
fn compare(app: &App, op: Operator, given: impl Fn(f64) -> [f64; 2]) -> Vec<String> {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let mut want = vec![[0.0; 2]; mesh.n_cells_total()];
    mesh.for_each_face(&mut |f| {
        let Some(side) = f.patch.and_then(BoundarySide::from_index) else { return };
        if !WALLS.contains(&side) {
            return;
        }
        let axis = side as usize / 2;
        let centre = mesh.cell_centroid(f.owner);
        let half = (f.centroid[axis] - centre[axis]).abs();
        // Area of the face over the volume of the cell.
        let ring = if op.axisymmetric() { f.centroid[1] / centre[1] } else { 1.0 };
        for (sum, q) in want[f.owner].iter_mut().zip(given(half)) {
            *sum += op.porosity() * ring / (2.0 * half) * q;
        }
    });
    let largest = want.iter().map(|w| w[0].abs()).fold(0.0, f64::max);
    let mut wrong = Vec::new();
    for c in (0..mesh.n_cells_total()).filter(|&c| mesh.is_local_cell(c)) {
        let (rhs, [heat, shear]) = (state.rhs[c], want[c]);
        let heat_ok = (rhs.rho_e + heat).abs() <= 1e-11 * largest;
        let shear_ok = op.axisymmetric() || (rhs.rho_w + shear).abs() <= 1e-11 * (1.0 + shear.abs());
        if !(heat_ok && shear_ok) {
            wrong.push(format!(
                "{:?}: energy {:e}, expected {:e}; shear {:e}, expected {:e}",
                mesh.cell_centroid(c),
                -rhs.rho_e,
                heat,
                -rhs.rho_w,
                shear
            ));
        }
    }
    wrong
}

fn a_cold_wall_takes_the_heat_of_its_temperature(wrong: &mut Vec<String>) {
    let gas = IdealGas::air();
    let constant = Viscosity::Constant(1e-5);
    for op in OPERATORS {
        for (t, visc, v) in [
            (500.0, constant, 0.0),
            (900.0, constant, 0.0),
            (3000.0, constant, 0.0),
            (900.0, Viscosity::Sutherland, 2.0),
        ] {
            let mut app = app(op, IsothermalWall::stationary(T_WALL), visc, t, v);
            app.run();
            let k = |t| thermal_conductivity_cp(visc.mu(t), gas.cp(t), Prandtl::AIR);
            let cells = compare(&app, op, |half| {
                let k = 0.5 * (k(t) + k(T_WALL));
                let mu = 0.5 * (visc.mu(t) + visc.mu(T_WALL));
                [k * (t - T_WALL) / half, mu * v / half]
            });
            wrong.extend(cells.iter().map(|cell| format!("{op:?} {visc:?} T={t} {cell}")));
        }
    }
}

const T_GAS: f64 = 900.0;

/// The heat that a radiating wall at the distance `half` from gas of the conductivity `kappa`
/// takes and emits.
fn radiated(kappa: f64, half: f64) -> f64 {
    let wall = RadiativeEquilibriumWall::new(EMISSIVITY);
    EMISSIVITY * STEFAN_BOLTZMANN * wall.surface_temperature(T_GAS, kappa, half).powi(4)
}

/// Runs one stage with radiating walls; returns the message if it stops.
fn radiating(op: Operator, wall: RadiativeEquilibriumWall) -> Result<App, String> {
    let mut app = app(op, wall, Viscosity::Constant(1e-5), T_GAS, 0.0);
    let run = AssertUnwindSafe(|| {
        app.run();
    });
    match catch_unwind(run) {
        Ok(()) => Ok(app),
        Err(why) => Err(why.downcast_ref::<String>().cloned().unwrap_or_default()),
    }
}

fn a_radiating_wall_takes_the_heat_that_it_emits(wrong: &mut Vec<String>) {
    let air = IdealGas::air();
    let kappa = thermal_conductivity_cp(1e-5, air.cp(T_GAS), Prandtl::AIR);
    // The flow solver gives a wrapped wall the conductivity and the distance of each face.
    for op in [Operator::WrappedWall, Operator::AxisymmetricWrappedWall] {
        match radiating(op, RadiativeEquilibriumWall::new(EMISSIVITY)) {
            Ok(app) => {
                let cells = compare(&app, op, |half| [radiated(kappa, half), 0.0]);
                wrong.extend(cells.iter().map(|cell| format!("{op:?} radiating {cell}")));
            }
            Err(why) => wrong.push(format!("{op:?} radiating stopped: {why}")),
        }
    }
    // The porous plugin does not, so that the wall needs its own values. Every wall cell then has
    // the distance 0.5: only the cells of that half width are in balance.
    let given = RadiativeEquilibriumWall::new(EMISSIVITY).with_fallback_geometry(kappa, 0.5);
    match radiating(Operator::Scaled, given) {
        Ok(app) => {
            let t_wall = given.surface_temperature(T_GAS, kappa, 0.5);
            let op = Operator::Scaled;
            let cells = compare(&app, op, |half| [kappa * (T_GAS - t_wall) / half, 0.0]);
            wrong.extend(cells.iter().map(|cell| format!("radiating with values {cell}")));
        }
        Err(why) => wrong.push(format!("radiating with values stopped: {why}")),
    }
}

fn a_radiating_wall_without_its_values_is_refused(wrong: &mut Vec<String>) {
    let wall = RadiativeEquilibriumWall::new(EMISSIVITY);
    // All ranks together, also those without a wall.
    match radiating(Operator::Scaled, wall) {
        Err(why) if why.contains("with_fallback_geometry") => {}
        Err(why) => wrong.push(format!("refused with another message: {why}")),
        Ok(_) => wrong.push("the plugin accepts a radiating wall without values".into()),
    }
}

/// The conductivity that the flow solver offers a wrapped wall belongs to the temperature of
/// the state times the porosity. That is the temperature of the gas in an ideal gas only.
fn a_wrapped_radiating_wall_of_real_gas_needs_its_values(wrong: &mut Vec<String>) {
    let eos = EquilibriumAir::air();
    let wall = RadiativeEquilibriumWall::new(EMISSIVITY);
    let t = 3500.0;
    let u = eos.prim_to_cons(&PrimVar::new(0.01, 0.0, 0.0, 0.0, 0.01 * eos.r_gas() * t, t));
    let context = cfd_boundary::BoundaryFaceContext {
        dn_wall: 1e-3,
        kappa: Some(0.1),
        face_centroid: [0.0; 3],
        time: 0.0,
    };
    let ask = |eps: f64, wall| {
        let wrapped = VolumeAveragedBc::new(eps, wall);
        let state = u * eps;
        catch_unwind(AssertUnwindSafe(|| {
            wrapped.ghost_and_wall_temperature(&state, BoundarySide::XLo, &eos, Some(&context)).1
        }))
    };
    if ask(EPS, wall).is_ok() {
        wrong.push("real gas: the wall uses a conductivity at another temperature".into());
    }
    let t_gas = eos.cons_to_prim(&u).t;
    let with_values = ask(EPS, wall.with_fallback_geometry(0.2, 1e-3)).ok().flatten();
    if with_values != Some(wall.surface_temperature(t_gas, 0.2, 1e-3)) {
        wrong.push(format!("real gas with values: wall at {with_values:?}"));
    }
    if ask(1.0, wall).ok().flatten() != Some(wall.surface_temperature(t_gas, 0.1, 1e-3)) {
        wrong.push("real gas without porosity: the offered conductivity is not used".into());
    }
}

#[test]
fn walls_take_the_heat_of_their_temperature() {
    let comm = CommHandle::new();
    let mut wrong = Vec::new();
    a_cold_wall_takes_the_heat_of_its_temperature(&mut wrong);
    a_radiating_wall_takes_the_heat_that_it_emits(&mut wrong);
    a_radiating_wall_without_its_values_is_refused(&mut wrong);
    a_wrapped_radiating_wall_of_real_gas_needs_its_values(&mut wrong);
    let failed = comm.all_reduce_max(wrong.len() as f64);
    let rank = comm.rank();
    comm.barrier();
    comm.finalize();
    assert!(failed == 0.0, "rank {rank}, {} wrong\n{}", wrong.len(), wrong.join("\n"));
}
