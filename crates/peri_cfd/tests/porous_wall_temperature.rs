//! Heat flux and shear at isothermal domain walls follow from the wall temperature, also where
//! the gas is much hotter than the wall and the ghost temperature is limited.

use cfd_boundary::{
    boundary_system, periodic_wrap_system, BoundaryRegistry, IsothermalWall, Periodic, SlipWall,
    StructuredBoundaryPlugin,
};
use cfd_eos::{thermal_conductivity_cp, Eos, IdealGas, Prandtl, Viscosity};
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar, WallFaceTemperatures};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const T_WALL: f64 = 300.0;
const EPS: f64 = 0.6;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Operator {
    Scaled,
    InterfaceClosure,
    Axisymmetric,
    /// Axisymmetric without porosity, behind the boundary plugin of the flow solver.
    AxisymmetricGas,
    /// Porosity given by a [`VolumeAveragedBc`] on each wall.
    WrappedWall,
}

fn app(op: Operator, visc: Viscosity, t: f64, v: f64) -> App {
    let gas = IdealGas::air();
    let eps = if op == Operator::AxisymmetricGas { 1.0 } else { EPS };
    let u = gas.prim_to_cons(&PrimVar::new(1.0, 0.0, 0.0, v, gas.r_gas * t, t)) * eps;
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins {
        mesh: UniformMeshConfig {
            nx: 4,
            ny: 3,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0; 3],
            bounds_hi: [4.2, 3.0, 1.0],
            x_edges: Some(vec![0.0, 1.0, 2.5, 3.5, 4.2]),
            y_edges: None,
            z_edges: None,
        },
    })
    .add_plugins(CfdStatePlugin::new(move |_| u))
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
    let wall = IsothermalWall::stationary(T_WALL);
    let mut bcs = BoundaryRegistry::default();
    for side in [BoundarySide::XLo, BoundarySide::XHi, BoundarySide::YHi] {
        if op == Operator::WrappedWall {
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
    match op {
        Operator::AxisymmetricGas => {
            app.add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs));
        }
        Operator::WrappedWall => {
            app.add_resource(bcs);
            app.add_resource(WallFaceTemperatures::default());
            app.add_update_system(periodic_wrap_system::<UniformMesh>, MeshScheduleSet::Boundary);
            app.add_update_system(boundary_system::<UniformMesh>, MeshScheduleSet::Boundary);
        }
        _ => {
            app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs));
        }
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
        Operator::Axisymmetric => {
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

#[test]
fn heat_flux_at_a_cold_wall_follows_the_wall_temperature() {
    let gas = IdealGas::air();
    let constant = Viscosity::Constant(1e-5);
    let mut failures = Vec::new();
    for op in [
        Operator::Scaled,
        Operator::InterfaceClosure,
        Operator::Axisymmetric,
        Operator::AxisymmetricGas,
        Operator::WrappedWall,
    ] {
        for (t, visc, v) in [
            (500.0, constant, 0.0),
            (900.0, constant, 0.0),
            (3000.0, constant, 0.0),
            (900.0, Viscosity::Sutherland, 2.0),
        ] {
            let mut app = app(op, visc, t, v);
            app.run();
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let axisym = matches!(op, Operator::Axisymmetric | Operator::AxisymmetricGas);
            let eps = if op == Operator::AxisymmetricGas { 1.0 } else { EPS };
            let k = |t| thermal_conductivity_cp(visc.mu(t), gas.cp(t), Prandtl::AIR);
            for (side, i, j) in [("x low", 0, 1), ("x high", 3, 1), ("y high", 1, 2)] {
                let axis = usize::from(side == "y high");
                let width = mesh.spacing(axis, [i, j][axis]);
                // Area of the outer face over the cell volume, in units of 1 / width.
                let radial = if axisym && axis == 1 { 3.0 / 2.5 } else { 1.0 };
                let scale = eps * radial / (0.5 * width * width);
                let rhs: ConsVar = state.rhs[mesh.idx(i, j, 0)];
                let mut compare = |quantity: &str, got: f64, want: f64| {
                    if !got.is_finite() || (got - want).abs() > 1e-11 * want.abs() {
                        failures.push(format!(
                            "{op:?} {visc:?} T={t} {side} {quantity}: {got:e}, expected {want:e}"
                        ));
                    }
                };
                compare("energy", -rhs.rho_e, scale * 0.5 * (k(t) + k(T_WALL)) * (t - T_WALL));
                // The axisymmetric operator has no swirl.
                if !axisym {
                    let mu = 0.5 * (visc.mu(t) + visc.mu(T_WALL));
                    compare("shear", -rhs.rho_w, scale * mu * v);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
