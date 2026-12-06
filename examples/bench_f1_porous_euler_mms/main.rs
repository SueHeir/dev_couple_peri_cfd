//! Rung F1 Gate 3: Method of Manufactured Solutions (MMS) for the
//! volume-averaged compressible Euler equations with prescribed smooth
//! spatially-varying void fraction `eps(x) = eps0 + A_eps * sin(2*pi*x)`.
//!
//! Sweeps `N in {16, 32, 64, 128, 256}` for both 1st-order
//! (`VolumeAveragedFluxPlugin`) and 2nd-order (`VolumeAveragedMusclPlugin` with
//! `MonotonizedCentral`) + TVD-RK3, emitting CSV rows prefixed by `MMS,`.

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_riemann::Rusanov;
use cfd_solver::{
    advance_to_time_target, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig,
    SolverPlugin, TimeTargetPlugin,
};
use cfd_state::{CfdState, ConsVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const GAMMA: f64 = 1.4;
const K: f64 = 2.0 * PI;
const OMEGA: f64 = 200.0;

const EPS0: f64 = 0.85;
const A_EPS: f64 = 0.10;

const RHO0: f64 = 1.2;
const A_RHO: f64 = 0.15;

const U0: f64 = 40.0;
const A_U: f64 = 10.0;

const P0: f64 = 100_000.0;
const A_P: f64 = 5_000.0;

#[inline]
fn eps_and_dx(x: f64) -> (f64, f64) {
    (EPS0 + A_EPS * (K * x).sin(), A_EPS * K * (K * x).cos())
}

#[inline]
fn mms_exact_cons(x: f64, t: f64) -> ConsVar {
    let (eps, _) = eps_and_dx(x);
    let rho = RHO0 + A_RHO * (K * x - OMEGA * t).sin();
    let u = U0 + A_U * (K * x - OMEGA * t).cos();
    let p = P0 + A_P * (K * x + OMEGA * t).sin();
    let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
    ConsVar::new(eps * rho, eps * rho * u, 0.0, 0.0, eps * rho_e)
}

#[inline]
fn mms_source(x: f64, t: f64) -> ConsVar {
    let (eps, deps_dx) = eps_and_dx(x);

    let phi_m = K * x - OMEGA * t;
    let phi_p = K * x + OMEGA * t;

    let rho = RHO0 + A_RHO * phi_m.sin();
    let drho_dt = -A_RHO * OMEGA * phi_m.cos();
    let drho_dx = A_RHO * K * phi_m.cos();

    let u = U0 + A_U * phi_m.cos();
    let du_dt = A_U * OMEGA * phi_m.sin();
    let du_dx = -A_U * K * phi_m.sin();

    let p = P0 + A_P * phi_p.sin();
    let dp_dt = A_P * OMEGA * phi_p.cos();
    let dp_dx = A_P * K * phi_p.cos();

    let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
    let drhoe_dt = dp_dt / (GAMMA - 1.0) + 0.5 * drho_dt * u * u + rho * u * du_dt;
    let drhoe_dx = dp_dx / (GAMMA - 1.0) + 0.5 * drho_dx * u * u + rho * u * du_dx;

    // 1. Mass: d(eps*rho)/dt + d(eps*rho*u)/dx = S_rho
    let s_rho = eps * drho_dt + deps_dx * rho * u + eps * (drho_dx * u + rho * du_dx);

    // 2. Momentum: d(eps*rho*u)/dt + d(eps*rho*u^2 + eps*p)/dx - p*deps/dx = S_rhou
    let d_rhou_dt = drho_dt * u + rho * du_dt;
    let d_rhou2_dx = drho_dx * u * u + 2.0 * rho * u * du_dx;
    let s_rhou = eps * d_rhou_dt + deps_dx * rho * u * u + eps * d_rhou2_dx + eps * dp_dx;

    // 3. Energy: d(eps*rhoE)/dt + d(eps*(rhoE + p)*u)/dx = S_rhoe
    let h = rho_e + p;
    let dh_dx = drhoe_dx + dp_dx;
    let s_rhoe = eps * drhoe_dt + deps_dx * h * u + eps * (dh_dx * u + h * du_dx);

    ConsVar::new(s_rho, s_rhou, 0.0, 0.0, s_rhoe)
}

fn run_mms_case(nx: usize, scheme: &str, t_end: f64) {
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.1, 0.1],
        ..Default::default()
    };

    let init = |x: Vec3| mms_exact_cons(x[0], 0.0);
    let eps_fn = |x: Vec3| eps_and_dx(x[0]).0;
    let src_fn = |x: Vec3, t: f64| mms_source(x[0], t);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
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
        .add_plugins(TimeTargetPlugin::new(t_end))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(MmsSourcePlugin::<UniformMesh>::new(src_fn));

    match scheme {
        "order1" => {
            app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
        }
        "muscl2_mc" => {
            app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::MonotonizedCentral,
            ));
        }
        "muscl2" => {
            app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::Unlimited,
            ));
        }
        other => panic!("unknown scheme {other}"),
    }

    app.prepare();
    let _steps = advance_to_time_target(&mut app);

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let solver = app.get_resource_ref::<cfd_solver::SolverState>().unwrap();
    let t_final = solver.time;

    let (mut l1_rho, mut l1_rhou, mut l1_rhoe) = (0.0, 0.0, 0.0);
    let (mut l2_rho, mut l2_rhou, mut l2_rhoe) = (0.0, 0.0, 0.0);
    let mut n_local = 0usize;
    for (c, &u) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let x = mesh.cell_centroid(c)[0];
        let exact = mms_exact_cons(x, t_final);
        let er = (u.rho - exact.rho).abs();
        let em = (u.rho_u - exact.rho_u).abs();
        let ee = (u.rho_e - exact.rho_e).abs();
        l1_rho += er;
        l1_rhou += em;
        l1_rhoe += ee;
        l2_rho += er * er;
        l2_rhou += em * em;
        l2_rhoe += ee * ee;
        n_local += 1;
    }
    let nf = n_local as f64;
    println!(
        "MMS,{scheme},{nx},{t_final:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
        l1_rho / nf,
        l1_rhou / nf,
        l1_rhoe / nf,
        (l2_rho / nf).sqrt(),
        (l2_rhou / nf).sqrt(),
        (l2_rhoe / nf).sqrt(),
    );
}

fn main() {
    let t_end = 1.0e-3;
    for &scheme in &["order1", "muscl2_mc", "muscl2"] {
        for &nx in &[16usize, 32, 64, 128, 256] {
            run_mms_case(nx, scheme, t_end);
        }
    }
}
