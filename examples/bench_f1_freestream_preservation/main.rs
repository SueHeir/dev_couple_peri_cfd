//! Rung F1 Gate 2: Free-stream preservation for a still porous block in uniform
//! flow, documenting the well-balanced `p * grad(eps)` treatment, with an
//! explicit negative control (`enable_nozzle_term = false`) and a quasi-1D
//! normal-flow nozzle diagnostic.
//!
//! Emits structured CSV rows prefixed by `FREESTREAM,` and `NOZZLE,`.

use cfd_boundary::{
    BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin, SupersonicInflow,
    SupersonicOutflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

#[allow(clippy::too_many_arguments)]
fn run_freestream_case(
    name: &str,
    nx: usize,
    ny: usize,
    u_inf: f64,
    enable_nozzle: bool,
    muscl: bool,
    n_steps: usize,
    eps_fn: impl Fn(Vec3) -> f64 + Send + Sync + Copy + 'static,
) {
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 0.1],
        ..Default::default()
    };
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    let init = move |x: Vec3| {
        let eos = IdealGas::air();
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho0, u_inf, 0.0, 0.0, p0, t0));
        u_intr * eps_fn(x)
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }));
    if muscl {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    } else {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
    }
    {
        let cfg_cell = app
            .get_mut_resource(std::any::TypeId::of::<VolumeAveragedConfig>())
            .unwrap();
        cfg_cell
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .enable_nozzle_term = enable_nozzle;
    }

    app.prepare();
    // 3 RK3 substeps per full step
    for _ in 0..(3 * n_steps) {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();

    let mut max_drho = 0.0f64;
    let mut max_du = 0.0f64;
    let mut max_dp = 0.0f64;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let u_intr = state.u[c] * (1.0 / por.eps[c]);
        let prim = eos.cons_to_prim(&u_intr);
        max_drho = max_drho.max((prim.rho - rho0).abs() / rho0);
        let du = ((prim.u - u_inf).powi(2) + prim.v.powi(2) + prim.w.powi(2)).sqrt();
        max_du = max_du.max(du);
        max_dp = max_dp.max((prim.p - p0).abs() / p0);
    }

    let order = if muscl { "muscl2" } else { "order1" };
    println!(
        "FREESTREAM,{name},{nx},{order},{enable_nozzle},{max_drho:.6e},{max_du:.6e},{max_dp:.6e}"
    );
}

/// Companion diagnostic: supersonic flow (M=2.0) normal to a smooth 1-D porous
/// bump `eps(x) = 1 - 0.14 * exp(-((x - 0.5)/0.12)^2)`. Because `u . grad(eps) != 0`,
/// the volume-averaged Euler equations act as a quasi-1D variable-area nozzle
/// (`A(x) = eps(x)`), so steady flow obeys `eps*rho*u = const`, `h0 = const`,
/// and `p/rho^gamma = const` — NOT constant primitive state inside the bump.
fn run_quasi1d_nozzle_diagnostic() {
    let nx = 128;
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.1, 0.1],
        ..Default::default()
    };
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let c0 = (1.4 * p0 / rho0).sqrt();
    let u0 = 2.0 * c0; // Supersonic M=2 so SupersonicInflow/Outflow BCs are exact

    let eps_fn = |x: Vec3| {
        let r = (x[0] - 0.5) / 0.12;
        1.0 - 0.14 * (-r * r).exp()
    };
    let init = move |x: Vec3| {
        let eos = IdealGas::air();
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0));
        u_intr * eps_fn(x)
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho0,
            u: u0,
            v: 0.0,
            w: 0.0,
            p: p0,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    app.prepare();

    // Run to steady state (~4 flow-through times)
    for _ in 0..(3 * 800) {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();

    let mdot0 = rho0 * u0;
    let h0_ref = 0.5 * u0 * u0 + (1.4 / 0.4) * p0 / rho0;
    let s0_ref = p0 / rho0.powf(1.4);

    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let x = mesh.cell_centroid(c)[0];
        let eps = por.eps[c];
        let u_intr = state.u[c] * (1.0 / eps);
        let prim = eos.cons_to_prim(&u_intr);
        let mdot = eps * prim.rho * prim.u;
        let h0 = 0.5 * prim.u * prim.u + (1.4 / 0.4) * prim.p / prim.rho;
        let s = prim.p / prim.rho.powf(1.4);
        println!(
            "NOZZLE,{x:.6},{eps:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e}",
            prim.u / u0,
            prim.p / p0,
            (mdot - mdot0).abs() / mdot0,
            (h0 - h0_ref).abs() / h0_ref,
            (s - s0_ref).abs() / s0_ref
        );
    }
}

fn main() {
    let block_2d = |x: Vec3| {
        if x[0] >= 0.25 && x[0] <= 0.75 && x[1] >= 0.25 && x[1] <= 0.75 {
            0.70
        } else {
            1.0
        }
    };
    let parallel_slab = |x: Vec3| {
        if x[1] >= 0.25 && x[1] <= 0.75 {
            0.75
        } else {
            1.0
        }
    };
    let uniform_porous = |_x: Vec3| 0.86;

    for &n in &[16usize, 32, 64] {
        for &muscl in &[false, true] {
            run_freestream_case("quiescent_block", n, n, 0.0, true, muscl, 100, block_2d);
            run_freestream_case("parallel_slab", n, n, 50.0, true, muscl, 100, parallel_slab);
        }
    }
    run_freestream_case("uniform_porous", 32, 32, 50.0, true, true, 100, uniform_porous);

    // Negative controls (nozzle term disabled)
    run_freestream_case("neg_ctrl_quiescent", 32, 32, 0.0, false, true, 100, block_2d);
    run_freestream_case("neg_ctrl_parallel", 32, 32, 50.0, false, true, 100, parallel_slab);

    run_quasi1d_nozzle_diagnostic();
}
