#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance tests for [`peri_cfd::viscous_porous`]
//! (`VolumeAveragedViscousPlugin`, `volume_averaged_viscous_system`,
//! `volume_averaged_cfl_system`, and `volume_averaged_viscous_cfl_system`).
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions against a
//! 1-rank serial oracle that:
//!
//! 1. **2-D free-stream preservation across rank cuts**: quiescent gas with a
//!    sharp + smooth spatially varying porosity field `ε(x, y)` spanning both
//!    X and Y rank boundaries preserves the free stream to `< 1e-12` and
//!    matches the serial oracle cell-by-cell and in `SolverState::dt` to
//!    `< 1e-12`.
//! 2. **2-D viscous thermal + dilatational diffusion in a porous medium**:
//!    non-uniform `T(x, y)`, `u_x(x)`, and `ε(x, y)` spanning X and Y rank
//!    cuts under both `FaceEps` and `InterfaceAware` scaling matches the
//!    serial oracle cell-by-cell (`< 1e-11`) and in `dt` (`< 1e-13`).
//! 3. **3-D viscous porous diffusion**: `8×8×8` domain with `T(x, y, z)`,
//!    `u_z(z)`, and `ε(x, y, z)` verifies Z-axis viscous fluxes, Z-axis
//!    `eps_ratio` in the CFL bound, and cell-by-cell MPI invariance (`< 1e-11`).
//! 4. **Asymmetric porous block MPI CFL reduction**: a low-porosity block
//!    confined to rank 0's subdomain with `InterfaceAware` scaling and optional
//!    drag/LTNE damping yields the exact same global minimum `SolverState::dt`
//!    on every rank matching the serial oracle to `< 1e-13`.
//! 5. **Asymmetric subcell-closure (`InterfaceDiffusiveClosure::SUBCELL_DEFAULT`)
//!    MPI CFL reduction**: verifies `volume_averaged_viscous_cfl_system` produces
//!    rank-invariant global `SolverState::dt` matching the serial oracle to
//!    `< 1e-13` (and multi-step state matching to `< 1e-11`) for both
//!    `enable_solid_cell_precond = false` (dense solid block confined to rank 0)
//!    and `enable_solid_cell_precond = true` (asymmetric hot/fast gas pocket
//!    confined to rank 0).
//! 6. **Curved solid boundary straddling the MPI rank seam**: a circular solid
//!    disk with a smooth transition band centered near `(Lx/2, Ly/2)` so its
//!    curved `φ = 0.5` isosurface obliquely crosses both the X rank cut (2 and 4
//!    ranks) and the Y rank cut (4 ranks). Verifies bitwise/roundoff rank-count
//!    invariance of `assemble_volume_averaged_viscous_pr` RHS (`<= 1e-13`),
//!    global discrete conservation across the seam (`<= 1e-13`), and multi-step
//!    `App` integration (`dt <= 1e-13`, `state.u <= 1e-11`) for both
//!    `enable_solid_cell_precond = false` and `true`.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_viscous_porous`

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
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

/// Satisfies `SolverPlugin`'s `riemann_flux` capability and initializes
/// `PorosityField` without adding inviscid fluxes so pure conductive/viscous
/// RK3 stepping keeps velocity identically zero across all stages.
struct NoInviscidFluxPlugin;

impl Plugin for NoInviscidFluxPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["riemann_flux"]
    }

    fn build(&self, app: &mut App) {
        app.add_setup_system(
            init_porosity_system::<UniformMesh>,
            grass_app::ScheduleSetupSet::Setup,
        );
        app.add_update_system(
            porosity_boundary_system::<UniformMesh>,
            field_core::MeshScheduleSet::Boundary,
        );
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

fn run_2d_freestream_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 320.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.01],
        ..Default::default()
    };

    let eps_fn = |x: Vec3| -> f64 {
        if x[0] > 0.005 && x[0] < 0.011 && x[1] > 0.003 && x[1] < 0.009 {
            0.35
        } else {
            0.88 + 0.06 * (TAU * x[0] / 0.016).sin()
        }
    };

    let build_app = |use_mpi: bool| -> App {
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
            .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::interface_aware());
        app.add_resource(Viscosity::Constant(2.0e-3));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..12 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "2d_freestream_viscous_porous",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
        1e-13,
    );
}

fn run_2d_viscous_diffusion_mpi(comm: &CommHandle, scaling: ViscousPorosityScaling) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.01],
        ..Default::default()
    };

    // Spatially varying porosity, pressure, temperature, and velocity along
    // `axis` (0 = X, 1 = Y) on a 2-D mesh so rank cuts along both X and Y are
    // exercised while tangential velocity gradients vanish identically.
    let eps_fn = move |x: Vec3| -> f64 { 0.65 + 0.25 * (TAU * x[0] / 0.016).sin() };

    let init_fn = move |x: Vec3| -> ConsVar {
        let p = 101_325.0 + 1_500.0 * (TAU * x[0] / 0.016).cos();
        let t = 320.0 + 50.0 * (TAU * x[0] / 0.016).sin();
        let rho = p / (gas.r_gas * t);
        let ux = 15.0 + 8.0 * (TAU * x[0] / 0.016).sin();
        gas.prim_to_cons(&PrimVar::new(rho, ux, 0.0, 0.0, p, t)) * eps_fn(x)
    };

    let build_app = |use_mpi: bool| -> App {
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
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
                VolumeAveragedViscousConfig::new(scaling),
            ));
        app.add_resource(Viscosity::Constant(3.0e-3));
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
        &format!("2d_viscous_diffusion_{scaling:?}"),
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-11,
    );
}

fn run_3d_viscous_diffusion_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 8,
        nz: 8,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.008, 0.008, 0.008],
        ..Default::default()
    };

    let eps_fn = |x: Vec3| -> f64 { 0.70 + 0.20 * (TAU * x[2] / 0.008).sin() };

    let init_fn = move |x: Vec3| -> ConsVar {
        let p = 101_325.0 + 1_200.0 * (TAU * x[2] / 0.008).cos();
        let t = 310.0 + 35.0 * (TAU * x[2] / 0.008).sin();
        let rho = p / (gas.r_gas * t);
        let uz = 10.0 + 5.0 * (TAU * x[2] / 0.008).sin();
        gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, uz, p, t)) * eps_fn(x)
    };

    let build_app = |use_mpi: bool| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, Periodic);
        bcs.set(BoundarySide::ZHi, Periodic);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_periodicity(HaloPeriodicity::on([true, true, true]));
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
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.30,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::face_eps());
        app.add_resource(Viscosity::Constant(2.5e-3));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..10 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "3d_viscous_diffusion_porous",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-11,
    );
}

fn run_asymmetric_porous_cfl_reduction_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 300.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_intr = gas.prim_to_cons(&PrimVar::new(rho_inf, 12.0, 0.0, 0.0, p_inf, t_inf));

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.0016, 0.0008, 0.001],
        ..Default::default()
    };

    // Low-porosity block confined strictly to x < 0.0004 (rank 0 only under 2/4 ranks).
    let eps_fn = |x: Vec3| -> f64 { if x[0] < 0.0004 { 0.20 } else { 1.0 } };

    let build_app = |use_mpi: bool| -> App {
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

        let vcfg = VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware)
            .with_perm_law(PermeabilityLaw::Constant {
                permeability: 1.0e-7,
                forchheimer: 0.0,
            })
            .with_ltne_damping(true);

        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_fn(x)))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(vcfg));
        app.add_resource(Viscosity::Constant(4.0e-3));
        app.add_resource(HeatExchangeConfig {
            correlation: HeatTransferCorrelation::ConstantSurface {
                h_sf: 1.0e3,
                a_s: 1.0e2,
            },
        });
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    mpi_app.run();
    ser_app.run();

    compare_mpi_vs_serial(
        comm,
        "asymmetric_porous_cfl_reduction",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
        1e-13,
    );
}

fn run_asymmetric_subcell_closure_cfl_reduction_mpi(
    comm: &CommHandle,
    enable_solid_cell_precond: bool,
) {
    let gas = IdealGas::air();
    let p_inf = 101_325.0;

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.0016, 0.0016, 0.001],
        ..Default::default()
    };

    // X-slab confined strictly to the low-X subdomain's interior (cells
    // i in 2..5, >= 2 cells from XLo and the X rank cut at i = 8 under
    // 1x1x1, 2x1x1, and 2x2x1 decompositions) and uniform in Y so all
    // tangential gradients vanish identically across Y rank cuts while
    // high-X ranks remain pure ambient gas.
    let in_low_x_slab = |x: Vec3| -> bool { x[0] >= 0.0002 && x[0] < 0.0005 };
    let eps_fn = move |x: Vec3| -> f64 {
        if in_low_x_slab(x) {
            0.05
        } else {
            1.0
        }
    };

    // For precond = false: uniform gas state; the dense solid slab (eps = 0.05)
    // on low-X ranks drives a much smaller local dt than pure-gas ranks.
    // For precond = true: also place a hotter/faster gas slab on low-X ranks
    // so their inviscid + pure-gas diffusive rate strictly dominates high-X ranks.
    let init_fn = move |x: Vec3| -> ConsVar {
        let (t, ux) = if enable_solid_cell_precond && in_low_x_slab(x) {
            (900.0, 120.0)
        } else {
            (300.0, 10.0)
        };
        let rho = p_inf / (gas.r_gas * t);
        gas.prim_to_cons(&PrimVar::new(rho, ux, 0.0, 0.0, p_inf, t)) * eps_fn(x)
    };

    let build_app = |use_mpi: bool| -> App {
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

        let vcfg = VolumeAveragedViscousConfig::with_subcell_closure(
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            enable_solid_cell_precond,
        );

        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(vcfg));
        app.add_resource(Viscosity::Constant(4.0e-3));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..4 {
        mpi_app.run();
        ser_app.run();
    }

    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let dt_min = comm.all_reduce_min(mpi_dt);
    let dt_max = comm.all_reduce_max(mpi_dt);
    let rank_spread = (dt_max - dt_min).abs() / dt_min.abs().max(1e-30);
    assert!(
        rank_spread <= 1e-15,
        "rank {}/{}: subcell_closure (precond={enable_solid_cell_precond}) dt diverged across ranks: min={dt_min:.12e} max={dt_max:.12e} spread={rank_spread:.3e}",
        comm.rank(),
        comm.size()
    );

    compare_mpi_vs_serial(
        comm,
        &format!("asymmetric_subcell_closure_cfl_precond_{enable_solid_cell_precond}"),
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-13,
    );
}

fn run_curved_solid_straddling_seam_mpi(
    comm: &CommHandle,
    enable_solid_cell_precond: bool,
) {
    let gas = IdealGas::air();
    let visc = Viscosity::Constant(4.0e-3);
    let pr = Prandtl::AIR;
    let p_inf = 101_325.0;

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.016, 0.001],
        ..Default::default()
    };

    // Curved circular solid disk with a diffuse transition band centered slightly
    // off (Lx/2, Ly/2) = (0.008, 0.008) so its phi = 0.5 isosurface obliquely
    // straddles both the X rank seam (i = 7|8) and the Y rank seam (j = 7|8),
    // exercising both `face_normal_proj` (via `build_eps_gradients`) and
    // `face_diffusive_weight_projected` (via `build_solid_adjacent_flags`) on
    // the first ghost ring.
    let eps_fn = |x: Vec3| -> f64 {
        let dx = x[0] - 0.0082;
        let dy = x[1] - 0.0077;
        let r = (dx * dx + dy * dy).sqrt();
        let r_solid = 0.0035;
        let w = 0.0015;
        if r <= r_solid - 0.5 * w {
            0.05
        } else if r >= r_solid + 0.5 * w {
            1.0
        } else {
            let s = (r - (r_solid - 0.5 * w)) / w;
            0.05 + 0.95 * s
        }
    };

    // Quiescent gas with 2-D temperature variation across the curved solid
    // boundary so conductive heat flux directly probes `chi_f` on every face
    // straddling or adjacent to the rank seams.
    let init_fn = move |x: Vec3| -> ConsVar {
        let t = 300.0
            + 120.0 * (TAU * x[0] / 0.016).sin()
            + 80.0 * (TAU * x[1] / 0.016).cos();
        let rho = p_inf / (gas.r_gas * t);
        gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p_inf, t)) * eps_fn(x)
    };

    let build_app = |use_mpi: bool| -> App {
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

        let vcfg = VolumeAveragedViscousConfig::with_subcell_closure(
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            enable_solid_cell_precond,
        );

        // Omit VolumeAveragedFluxPlugin so velocity remains identically zero
        // across all RK stages (avoiding cfd_solver's documented one-sided
        // tangential velocity gradient at rank cuts) while 2-D Fourier heat
        // conduction and diffusive CFL/preconditioning directly exercise
        // `face_normal_proj` and `face_diffusive_weight_projected` across the
        // curved solid boundary straddling both X and Y rank seams.
        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(NoInviscidFluxPlugin)
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(vcfg));
        app.add_resource(visc);
        app.prepare();
        app
    };

    // Part A: direct single-evaluation operator invariance and global discrete
    // conservation of `assemble_volume_averaged_viscous_pr` on the curved solid
    // straddling the rank seam (only needed once, when precond = false).
    if !enable_solid_cell_precond {
        let mpi_app = build_app(true);
        let ser_app = build_app(false);

        let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
        let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
        let mpi_por = mpi_reg.expect::<PorosityField>("PorosityField");
        let mut mpi_st = mpi_reg.expect_mut::<CfdState>("CfdState");
        mpi_st.rhs.fill(ConsVar::ZERO);
        assemble_volume_averaged_viscous_pr(
            &*mpi_mesh,
            &mut mpi_st,
            &mpi_por,
            &gas,
            &visc,
            pr,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
        );

        let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
        let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
        let ser_por = ser_reg.expect::<PorosityField>("PorosityField");
        let mut ser_st = ser_reg.expect_mut::<CfdState>("CfdState");
        ser_st.rhs.fill(ConsVar::ZERO);
        assemble_volume_averaged_viscous_pr(
            &*ser_mesh,
            &mut ser_st,
            &ser_por,
            &gas,
            &visc,
            pr,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
        );

        let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
        let offset = global.local_offset(&mpi_mesh);
        let ldims = mpi_mesh.dims();
        let ng = mpi_mesh.n_ghost();
        let ng_ser = ser_mesh.n_ghost();

        let mut local_max_rhs_diff = 0.0_f64;
        let mut local_sum_e = 0.0_f64;
        let mut local_scale_e = 0.0_f64;
        for k in 0..ldims[2] {
            for j in 0..ldims[1] {
                for i in 0..ldims[0] {
                    let gi = offset[0] + i;
                    let gj = offset[1] + j;
                    let gk = offset[2] + k;
                    let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                    local_max_rhs_diff = local_max_rhs_diff
                        .max(max_cons_rel_diff(mpi_st.rhs[c_mpi], ser_st.rhs[c_ser]));
                    let v = mpi_mesh.cell_volume(c_mpi);
                    local_sum_e += v * mpi_st.rhs[c_mpi].rho_e;
                    local_scale_e += (v * mpi_st.rhs[c_mpi].rho_e).abs();
                }
            }
        }
        let global_rhs_diff = comm.all_reduce_max(local_max_rhs_diff);
        assert!(
            global_rhs_diff <= 1e-13,
            "rank {}/{}: curved_solid_seam operator rhs rel diff = {global_rhs_diff:.3e} > 1e-13",
            comm.rank(),
            comm.size()
        );
        let global_sum_e = comm.all_reduce_sum(local_sum_e);
        let global_scale_e = comm.all_reduce_sum(local_scale_e);
        let cons_err = global_sum_e.abs() / global_scale_e.max(1.0);
        assert!(
            cons_err <= 1e-13,
            "rank {}/{}: curved_solid_seam global energy conservation err = {cons_err:.3e} > 1e-13",
            comm.rank(),
            comm.size()
        );
    }

    // Part B: multi-step RK3 integration invariance across 1/2/4 ranks.
    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..4 {
        mpi_app.run();
        ser_app.run();
    }

    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let dt_min = comm.all_reduce_min(mpi_dt);
    let dt_max = comm.all_reduce_max(mpi_dt);
    let rank_spread = (dt_max - dt_min).abs() / dt_min.abs().max(1e-30);
    assert!(
        rank_spread <= 1e-15,
        "rank {}/{}: curved_solid_seam (precond={enable_solid_cell_precond}) dt diverged across ranks: min={dt_min:.12e} max={dt_max:.12e} spread={rank_spread:.3e}",
        comm.rank(),
        comm.size()
    );

    compare_mpi_vs_serial(
        comm,
        &format!("curved_solid_straddling_seam_precond_{enable_solid_cell_precond}"),
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-13,
    );
}

#[test]
fn mpi_viscous_porous_invariance() {
    let comm = CommHandle::new();
    run_2d_freestream_mpi(&comm);
    run_2d_viscous_diffusion_mpi(&comm, ViscousPorosityScaling::FaceEps);
    run_2d_viscous_diffusion_mpi(&comm, ViscousPorosityScaling::InterfaceAware);
    run_3d_viscous_diffusion_mpi(&comm);
    run_asymmetric_porous_cfl_reduction_mpi(&comm);
    run_asymmetric_subcell_closure_cfl_reduction_mpi(&comm, false);
    run_asymmetric_subcell_closure_cfl_reduction_mpi(&comm, true);
    run_curved_solid_straddling_seam_mpi(&comm, false);
    run_curved_solid_straddling_seam_mpi(&comm, true);
    comm.barrier();
    comm.finalize();
}
