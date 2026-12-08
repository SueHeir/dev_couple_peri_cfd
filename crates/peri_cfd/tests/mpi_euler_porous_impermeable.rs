#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI rank-invariance regression tests for
//! [`peri_cfd::euler_porous`] with `impermeable_phi_threshold: Some(...)`.
//!
//! When a curved solid boundary (`φ = φ_imp`) coincides with an MPI subdomain
//! cut, `volume_averaged_flux_system` and `volume_averaged_muscl_flux_system`
//! evaluate [`peri_cfd::euler_porous::interface_reflection_normal`] on the
//! seam face using cell-centered `∇ε` from both the local owner cell and the
//! remote ghost cell. Halo-exchanging `∇ε` in `compute_cell_eps_gradients`
//! guarantees exact rank-count invariance across `1×1×1`, `2×1×1`, and `2×2×1`
//! decompositions for both uniform and stretched grids and for both `ng = 1`
//! (1st-order) and `ng = 2` (1st-order and 2nd-order MUSCL).
//!
//! Verifies against a 1-rank serial oracle:
//! 1. **1st-order `VolumeAveragedFluxPlugin` (`ng = 1` and `ng = 2`)** with
//!    high-speed oblique flow past a curved circular solid disk straddling both
//!    X and Y rank cuts (`state.u <= 1e-12`, `dt <= 1e-13`).
//! 2. **2nd-order `VolumeAveragedMusclPlugin` (`ng = 2`, `VanAlbada` and
//!    `MonotonizedCentral`)** on the same curved solid disk straddling both X
//!    and Y rank cuts (`state.u <= 1e-12`, `dt <= 1e-13`).
//! 3. **Stretched-Y mesh (`ng = 2`)** with both 1st-order and MUSCL fluxes on a
//!    curved solid disk straddling both X and Y rank cuts (`state.u <= 1e-12`,
//!    `dt <= 1e-13`).
//! 4. **Quiescent uniform-pressure preservation** across the curved solid seam
//!    under MPI (`<= 1e-12`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_euler_porous_impermeable`

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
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

/// Smooth-banded circular solid disk whose curved `φ = 0.5` isosurface
/// (`r ≈ 0.00362`) obliquely straddles both the X rank cut (`x = 0.008`) and
/// the Y rank cut (`y = 0.008` uniform, `y = 0.007` stretched) on 2- and
/// 4-rank runs.
fn curved_disk_eps(x: Vec3) -> f64 {
    let dx = x[0] - 0.0050;
    let dy = x[1] - 0.0048;
    let r = (dx * dx + dy * dy).sqrt();
    if r <= 0.0022 {
        0.05
    } else if r >= 0.0052 {
        1.0
    } else {
        0.05 + 0.95 * (r - 0.0022) / 0.0030
    }
}

#[derive(Clone, Copy)]
enum FluxMode {
    FirstOrder,
    Muscl(IntrinsicLimiter),
}

fn compare_mpi_vs_serial(
    comm: &CommHandle,
    label: &str,
    mesh_cfg: &UniformMeshConfig,
    mpi_app: &App,
    ser_app: &App,
    state_tol: f64,
    dt_tol: f64,
) {
    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let ser_dt = ser_app.get_resource_ref::<SolverState>().unwrap().dt;
    let dt_rel = (mpi_dt - ser_dt).abs() / ser_dt.abs().max(1e-30);
    let global_dt_rel = comm.all_reduce_max(dt_rel);
    assert!(
        global_dt_rel <= dt_tol,
        "rank {}/{}: {label} MPI vs serial dt_rel={global_dt_rel:.3e} > {dt_tol:.1e} (mpi_dt={mpi_dt:.12e}, ser_dt={ser_dt:.12e})",
        comm.rank(),
        comm.size()
    );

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
        global_max_diff <= state_tol,
        "rank {}/{}: {label} MPI vs serial max_cons_rel_diff={global_max_diff:.3e} > {state_tol:.1e}",
        comm.rank(),
        comm.size()
    );
}

fn build_curved_impermeable_app(
    use_mpi: bool,
    mesh_cfg: &UniformMeshConfig,
    flux_mode: FluxMode,
    u_gas_intr: ConsVar,
    u_sol_intr: ConsVar,
    phi_th: f64,
    fixed_dt: Option<f64>,
) -> App {
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
        .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));

    let mut app = App::new();
    if use_mpi {
        app.add_plugins(CommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(mesh_plugin);
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(mesh_plugin);
    }

    app.add_plugins(IdealGasPlugin)
        .add_plugins(CfdStatePlugin::new(move |x| {
            let eps = curved_disk_eps(x);
            let u_intr = if 1.0 - eps >= phi_th {
                u_sol_intr
            } else {
                u_gas_intr
            };
            u_intr * eps
        }))
        .add_plugins(PorosityPlugin::prescribed(curved_disk_eps))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt,
            ..Default::default()
        }));

    match flux_mode {
        FluxMode::FirstOrder => {
            app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
        }
        FluxMode::Muscl(limiter) => {
            app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, limiter));
        }
    }

    app.add_resource(VolumeAveragedConfig {
        enable_nozzle_term: true,
        enable_compaction_work: true,
        impermeable_phi_threshold: Some(phi_th),
    });
    app.prepare();
    app
}

fn verify_seam_straddling_faces_exist(comm: &CommHandle, app: &App, phi_th: f64, label: &str) {
    if comm.size() <= 1 {
        return;
    }
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let mut local_seam_straddling = 0usize;
    mesh.for_each_face(&mut |f| {
        if f.patch.is_none() && !mesh.is_local_cell(f.other) {
            let lo_solid = 1.0 - por.eps[f.owner] >= phi_th;
            let hi_solid = 1.0 - por.eps[f.other] >= phi_th;
            if lo_solid != hi_solid {
                local_seam_straddling += 1;
            }
        }
    });
    let global_count = comm.all_reduce_sum(local_seam_straddling as f64);
    assert!(
        global_count >= 1.0,
        "rank {}/{}: {label} expected at least one impermeable-straddling face on an MPI rank cut",
        comm.rank(),
        comm.size()
    );
}

fn run_oblique_flow_case(
    comm: &CommHandle,
    label: &str,
    mesh_cfg: &UniformMeshConfig,
    flux_mode: FluxMode,
    n_steps: usize,
) {
    let gas = IdealGas::air();
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (gas.r_gas * t0);
    let u_gas_intr = gas.prim_to_cons(&PrimVar::new(rho0, 620.0, 260.0, 0.0, p0, t0));
    let u_sol_intr = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));
    let phi_th = 0.5;

    let mut mpi_app = build_curved_impermeable_app(
        true,
        mesh_cfg,
        flux_mode,
        u_gas_intr,
        u_sol_intr,
        phi_th,
        None,
    );
    let mut ser_app = build_curved_impermeable_app(
        false,
        mesh_cfg,
        flux_mode,
        u_gas_intr,
        u_sol_intr,
        phi_th,
        None,
    );

    verify_seam_straddling_faces_exist(comm, &mpi_app, phi_th, label);

    for _ in 0..n_steps {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(comm, label, mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
}

fn run_quiescent_preservation_case(comm: &CommHandle, mesh_cfg: &UniformMeshConfig) {
    let gas = IdealGas::air();
    let p0 = 101_325.0;
    let t0 = 350.0;
    let rho0 = p0 / (gas.r_gas * t0);
    let u_rest = gas.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));
    let phi_th = 0.5;

    let mut mpi_app = build_curved_impermeable_app(
        true,
        mesh_cfg,
        FluxMode::Muscl(IntrinsicLimiter::MonotonizedCentral),
        u_rest,
        u_rest,
        phi_th,
        Some(1.0e-7),
    );
    let mut ser_app = build_curved_impermeable_app(
        false,
        mesh_cfg,
        FluxMode::Muscl(IntrinsicLimiter::MonotonizedCentral),
        u_rest,
        u_rest,
        phi_th,
        Some(1.0e-7),
    );

    for _ in 0..5 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "quiescent_curved_impermeable",
        mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
        1e-13,
    );

    // Also verify quiescent state itself is preserved to machine round-off.
    let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let mut local_err = 0.0_f64;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let target = u_rest * por.eps[c];
        local_err = local_err.max(max_cons_rel_diff(st.u[c], target));
    }
    let global_err = comm.all_reduce_max(local_err);
    assert!(
        global_err <= 1e-12,
        "rank {}/{}: quiescent uniform-pressure preservation err={global_err:.3e} > 1e-12",
        comm.rank(),
        comm.size()
    );
}

#[test]
fn mpi_euler_porous_impermeable_curved_seam_invariance() {
    let comm = CommHandle::new();

    let uniform_ng1 = UniformMeshConfig {
        nx: 16,
        ny: 16,
        nz: 1,
        ng: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.016, 0.001],
        ..Default::default()
    };
    let uniform_ng2 = UniformMeshConfig {
        ng: 2,
        ..uniform_ng1.clone()
    };

    // Gently stretched Y coordinates spanning [0, 0.016] with 16 cells.
    let ny = 16usize;
    let y_edges: Vec<f64> = (0..=ny)
        .map(|j| {
            let xi = j as f64 / ny as f64;
            0.016 * (0.75 * xi + 0.25 * xi * xi)
        })
        .collect();
    let stretched_ng2 = UniformMeshConfig {
        y_edges: Some(y_edges),
        ..uniform_ng2.clone()
    };

    run_oblique_flow_case(
        &comm,
        "first_order_ng1_uniform",
        &uniform_ng1,
        FluxMode::FirstOrder,
        5,
    );
    run_oblique_flow_case(
        &comm,
        "first_order_ng2_uniform",
        &uniform_ng2,
        FluxMode::FirstOrder,
        5,
    );
    run_oblique_flow_case(
        &comm,
        "muscl_vanalbada_ng2_uniform",
        &uniform_ng2,
        FluxMode::Muscl(IntrinsicLimiter::VanAlbada),
        5,
    );
    run_oblique_flow_case(
        &comm,
        "muscl_mc_ng2_uniform",
        &uniform_ng2,
        FluxMode::Muscl(IntrinsicLimiter::MonotonizedCentral),
        5,
    );
    run_oblique_flow_case(
        &comm,
        "first_order_ng2_stretched_y",
        &stretched_ng2,
        FluxMode::FirstOrder,
        5,
    );
    run_oblique_flow_case(
        &comm,
        "muscl_vanalbada_ng2_stretched_y",
        &stretched_ng2,
        FluxMode::Muscl(IntrinsicLimiter::VanAlbada),
        5,
    );
    run_quiescent_preservation_case(&comm, &uniform_ng2);

    comm.barrier();
    comm.finalize();
}
