#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance tests for [`CharacteristicFarField`]
//! (`peri_cfd::boundary`).
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions against a
//! 1-rank serial oracle that:
//!
//! 1. **2-D transverse far-field free-stream preservation**: uniform porous
//!    subsonic flow (`eps = 0.80`) with `CharacteristicSubsonicInflow` on `XLo`,
//!    `CharacteristicPressureOutlet` on `XHi`, and `CharacteristicFarField` on
//!    transverse `YLo`/`YHi` faces preserves the free stream to `< 1e-12` and
//!    matches the serial oracle cell-by-cell to `< 1e-12`.
//! 2. **2-D oblique perturbed porous flow**: `CharacteristicFarField` on all
//!    four `X`/`Y` boundaries with an oblique subsonic free stream, off-center
//!    acoustic/entropy/velocity perturbation, and spatially varying porosity
//!    `eps(x, y)` matches the serial oracle cell-by-cell to `< 1e-11` across
//!    rank cuts.
//! 3. **3-D six-face far-field flow**: `CharacteristicFarField` on all six
//!    [`BoundarySide`] faces with a 3-D oblique perturbed flow matches the
//!    serial oracle cell-by-cell to `< 1e-11`.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_characteristic_farfield`

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, StructuredMesh, UniformMesh,
    UniformMeshConfig, UniformMeshPlugin, Vec3,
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

fn max_cons_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    let comps = [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ];
    comps
        .into_iter()
        .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
        .fold(0.0_f64, f64::max)
}

fn isentropic_total_state(p: f64, t: f64, speed: f64, gamma: f64, r_gas: f64) -> (f64, f64) {
    let c = (gamma * r_gas * t).sqrt();
    let m = speed / c;
    let factor = 1.0 + 0.5 * (gamma - 1.0) * m * m;
    let t0 = t * factor;
    let p0 = p * factor.powf(gamma / (gamma - 1.0));
    (p0, t0)
}

fn compare_mpi_vs_serial(
    comm: &CommHandle,
    label: &str,
    mesh_cfg: &UniformMeshConfig,
    mpi_app: &App,
    ser_app: &App,
    tol: f64,
) {
    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");

    let global = GlobalUniformGrid::from_mesh_config(mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();

    let mut local_max_diff = 0.0_f64;
    for k in 0..ldims[2] {
        for j in 0..ldims[1] {
            for i in 0..ldims[0] {
                let gi = offset[0] + i;
                let gj = offset[1] + j;
                let gk = offset[2] + k;
                let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                local_max_diff =
                    local_max_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
            }
        }
    }

    let global_max_diff = comm.all_reduce_max(local_max_diff);
    assert!(
        global_max_diff <= tol,
        "rank {}/{}: {label} MPI vs serial max_cons_rel_diff={global_max_diff:.3e} > {tol:.1e}",
        comm.rank(),
        comm.size()
    );
}

fn run_2d_transverse_freestream_mpi(comm: &CommHandle) {
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (R_GAS * t_inf);
    let c_inf = (1.4 * R_GAS * t_inf).sqrt();
    let u_inf = 0.25 * c_inf;
    let (p0, t0) = isentropic_total_state(p_inf, t_inf, u_inf, 1.4, R_GAS);
    let eps = 0.80;

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.75, 0.1],
        ..Default::default()
    };

    let build_app = |use_mpi: bool| -> App {
        let far = CharacteristicFarField::air(p_inf, t_inf, [u_inf, 0.0, 0.0]);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            CharacteristicSubsonicInflow::isentropic_air(p0, t0),
        );
        bcs.set(
            BoundarySide::XHi,
            CharacteristicPressureOutlet::air(p_inf, 0.15),
        );
        bcs.set(BoundarySide::YLo, far);
        bcs.set(BoundarySide::YHi, far);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        }

        app.add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..30 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "2d_transverse_freestream",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
    );

    // Also verify free-stream preservation on every MPI rank.
    let eos = IdealGas::air();
    let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ldims = mesh.dims();
    let ng = mesh.n_ghost();
    let mut local_max_err = 0.0_f64;
    for j in 0..ldims[1] {
        for i in 0..ldims[0] {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            let prim = eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
            local_max_err = local_max_err
                .max((prim.p - p_inf).abs() / p_inf)
                .max((prim.rho - rho_inf).abs() / rho_inf)
                .max((prim.u - u_inf).abs() / u_inf)
                .max(prim.v.abs() / u_inf);
        }
    }
    let global_max_err = comm.all_reduce_max(local_max_err);
    assert!(
        global_max_err < 1e-12,
        "rank {}/{}: 2d_transverse_freestream drift={global_max_err:.3e}",
        comm.rank(),
        comm.size()
    );
}

fn run_2d_oblique_perturbed_porous_mpi(comm: &CommHandle) {
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (R_GAS * t_inf);
    let vel_inf = [75.0, 35.0, 0.0];

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 1.0, 0.1],
        ..Default::default()
    };

    let eps_fn = |x: Vec3| -> f64 {
        let rx = (x[0] - 0.5) / 0.22;
        let ry = (x[1] - 0.5) / 0.22;
        1.0 - 0.22 * (-(rx * rx + ry * ry)).exp()
    };

    let build_app = |use_mpi: bool| -> App {
        let far = CharacteristicFarField::air(p_inf, t_inf, vel_inf);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, far);
        bcs.set(BoundarySide::XHi, far);
        bcs.set(BoundarySide::YLo, far);
        bcs.set(BoundarySide::YHi, far);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        }

        app.add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let rx = (x[0] - 0.42) / 0.18;
            let ry = (x[1] - 0.58) / 0.18;
            let bump = (-(rx * rx + ry * ry)).exp();
            let p = p_inf + 1_200.0 * bump;
            let t = t_inf + 12.0 * bump;
            let rho = p / (R_GAS * t);
            let u = vel_inf[0] + 15.0 * bump;
            let v = vel_inf[1] - 10.0 * bump;
            let eps = eps_fn(x);
            eos.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    // 30 RK3 stages = 10 full steps, enough for waves to interact with all 4 far-field faces.
    for _ in 0..30 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "2d_oblique_perturbed_porous",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
    );

    // Sanity check that the perturbation actually evolved non-trivially from uniform free stream.
    let eos = IdealGas::air();
    let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ldims = mesh.dims();
    let ng = mesh.n_ghost();
    let mut local_max_drho = 0.0_f64;
    for j in 0..ldims[1] {
        for i in 0..ldims[0] {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            let prim = eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
            local_max_drho = local_max_drho.max((prim.rho - rho_inf).abs() / rho_inf);
        }
    }
    let global_max_drho = comm.all_reduce_max(local_max_drho);
    assert!(
        global_max_drho > 1e-3,
        "2d_oblique_perturbed_porous should retain non-trivial flow variation"
    );
}

fn run_3d_six_face_farfield_mpi(comm: &CommHandle) {
    let p_inf = 95_000.0;
    let t_inf = 310.0;
    let vel_inf = [60.0, -30.0, 25.0];

    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 8,
        nz: 8,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.8, 0.8],
        ..Default::default()
    };

    let build_app = |use_mpi: bool| -> App {
        let far = CharacteristicFarField::air(p_inf, t_inf, vel_inf);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, far);
        bcs.set(BoundarySide::XHi, far);
        bcs.set(BoundarySide::YLo, far);
        bcs.set(BoundarySide::YHi, far);
        bcs.set(BoundarySide::ZLo, far);
        bcs.set(BoundarySide::ZHi, far);

        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
        }

        app.add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let rx = (x[0] - 0.35) / 0.2;
            let ry = (x[1] - 0.45) / 0.2;
            let rz = (x[2] - 0.40) / 0.2;
            let bump = (-(rx * rx + ry * ry + rz * rz)).exp();
            let p = p_inf + 900.0 * bump;
            let t = t_inf + 8.0 * bump;
            let rho = p / (R_GAS * t);
            let u = vel_inf[0] + 10.0 * bump;
            let v = vel_inf[1] - 8.0 * bump;
            let w = vel_inf[2] + 6.0 * bump;
            eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t))
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..15 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "3d_six_face_farfield",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
    );
}

#[test]
fn mpi_characteristic_farfield_invariance() {
    let comm = CommHandle::new();
    run_2d_transverse_freestream_mpi(&comm);
    run_2d_oblique_perturbed_porous_mpi(&comm);
    run_3d_six_face_farfield_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
