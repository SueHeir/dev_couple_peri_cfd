#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI verification tests for [`peri_cfd::axisym`]
//! (`axisym_inviscid_source_system`, `axisym_porous_viscous_system`,
//! `AxisymPorousSoaBuffers`, and `AxisymPorousPlugin`).
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions against a
//! 1-rank serial oracle and analytic solutions that:
//!
//! 1. **Axisymmetric free-stream preservation across rank cuts**: uniform
//!    axial flow over a smooth + sharp-jump porosity field `ε(x, r)` spanning
//!    both X and Y rank cuts preserves the free stream to `< 1e-12` and
//!    matches the serial oracle cell-by-cell (`< 1e-12`) and in `dt`
//!    (`< 1e-13`).
//! 2. **Geometric radial source balance**: non-uniform axisymmetric flow with
//!    nonzero `u_r(x, r)` and spatially varying `ε(x, r)` reproduces the exact
//!    analytic geometric source (`< 1e-14`) on every rank and matches the
//!    serial oracle cell-by-cell after multi-step RK3 integration (`< 1e-12`).
//! 3. **Porous viscous-diffusion accuracy and 1st-ghost-ring (`ng >= 2`)
//!    subdomain cut invariance**: non-constant 2-D `(u_x, u_r, T)` shear and
//!    thermal diffusion with Sutherland transport and spatially varying
//!    `ε(x, r)` spanning X and Y rank cuts under both `InterfaceAware` and
//!    `FaceEps` scaling matches the serial oracle cell-by-cell to `< 1e-12`
//!    (proving machine-exact tangential gradients across rank cuts).
//! 4. **Cylindrical Poiseuille & radial Fourier conduction under MPI**:
//!    quadratic radial `u_x(r)` and `T(r)` across Y-rank cuts match the exact
//!    analytic cylindrical diffusion rates on every owned cell (`< 1e-11`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_axisym_porous`

use std::f64::consts::TAU;

use cfd_boundary::{BoundaryRegistry, IsothermalWall, Periodic, SlipWall};
use cfd_eos::{
    thermal_conductivity_pr, Eos, IdealGas, Prandtl, ThermallyPerfectGas, Viscosity,
};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
    ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar, SolidMask, SolidWallThermal};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    HaloTopology, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::{Res, ResMut};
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
    let mut worst_ij = (0usize, 0usize);
    for k in 0..ldims[2] {
        for j in 0..ldims[1] {
            for i in 0..ldims[0] {
                let gi = offset[0] + i;
                let gj = offset[1] + j;
                let gk = offset[2] + k;
                let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                let d = max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]);
                if d > local_max_diff {
                    local_max_diff = d;
                    worst_ij = (gi, gj);
                }
            }
        }
    }

    let global_max_diff = comm.all_reduce_max(local_max_diff);
    assert!(
        global_max_diff <= state_tol,
        "rank {}/{}: {label} MPI vs serial max_cons_rel_diff={global_max_diff:.3e} > {state_tol:.1e} (local={local_max_diff:.3e} at global ({},{}), pgrid={:?})",
        comm.rank(),
        comm.size(),
        worst_ij.0,
        worst_ij.1,
        mpi_mesh.process_grid()
    );
}

fn run_axisym_freestream_mpi(comm: &CommHandle) {
    let gas = IdealGas::air();
    let p_inf = 101_325.0;
    let t_inf = 340.0;
    let rho_inf = p_inf / (gas.r_gas * t_inf);
    let u_inf = 90.0;

    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.016, 0.012, 0.01],
        ..Default::default()
    };

    // Case A: Quiescent free stream over smooth + sharp-jump spatially varying eps(x, r).
    let u_quiescent = gas.prim_to_cons(&PrimVar::new(rho_inf, 0.0, 0.0, 0.0, p_inf, t_inf));
    let eps_var = |x: Vec3| -> f64 {
        if x[0] > 0.005 && x[0] < 0.011 && x[1] > 0.003 && x[1] < 0.009 {
            0.35
        } else {
            0.88 + 0.06 * (TAU * x[0] / 0.016).sin()
        }
    };

    // Case B: Moving uniform axial free stream (u_x = 90 m/s, u_r = 0) in uniform porous medium.
    let u_axial = gas.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, p_inf, t_inf));
    let eps_unif = |_x: Vec3| -> f64 { 0.65 };

    for (label, u_intr, is_moving) in [
        ("axisym_freestream_quiescent_varying_eps", u_quiescent, false),
        ("axisym_freestream_moving_axial_uniform_eps", u_axial, true),
    ] {
        let build_app = |use_mpi: bool| -> App {
            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, SlipWall);
            bcs.set(BoundarySide::YHi, SlipWall);
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
                .with_halo_periodicity(HaloPeriodicity::on([true, false, false]));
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

            app.add_plugins(IdealGasPlugin);
            if is_moving {
                app.add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_unif(x)))
                    .add_plugins(PorosityPlugin::prescribed(eps_unif));
            } else {
                app.add_plugins(CfdStatePlugin::new(move |x| u_intr * eps_var(x)))
                    .add_plugins(PorosityPlugin::prescribed(eps_var));
            }
            app.add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.3,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(
                    AxisymPorousPlugin::<UniformMesh>::interface_aware().with_cfl_config(
                        VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware),
                    ),
                );
            app.add_resource(Viscosity::Sutherland);
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..12 {
            mpi_app.run();
            ser_app.run();
        }

        // Check free-stream preservation directly on MPI ranks.
        let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let u_expected = if is_moving { u_inf } else { 0.0 };
        let [ni, nj, _] = mesh.dims();
        let mut local_drift = 0.0_f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let prm = gas.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
                local_drift = local_drift
                    .max((prm.rho - rho_inf).abs() / rho_inf)
                    .max((prm.u - u_expected).abs() / u_inf)
                    .max(prm.v.abs() / u_inf)
                    .max((prm.p - p_inf).abs() / p_inf)
                    .max((prm.t - t_inf).abs() / t_inf);
            }
        }
        let global_drift = comm.all_reduce_max(local_drift);
        assert!(
            global_drift < 1e-12,
            "rank {}/{}: {label} drift={global_drift:.3e} >= 1e-12",
            comm.rank(),
            comm.size()
        );

        compare_mpi_vs_serial(comm, label, &mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
    }
}

fn run_axisym_porous_diffusion_and_source_mpi(
    comm: &CommHandle,
    scaling: ViscousPorosityScaling,
) {
    let gas = IdealGas::air();
    let lx = 0.016;
    let r_lo = 0.004;
    let r_hi = 0.016;
    let lr = r_hi - r_lo;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    let eps_fn = move |x: Vec3| -> f64 {
        0.70 + 0.20 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos()
    };

    let init_fn = move |x: Vec3| -> ConsVar {
        let eps = eps_fn(x);
        let p = 101_325.0;
        let t = 330.0 + 45.0 * (TAU * x[0] / lx).cos() * (TAU * (x[1] - r_lo) / lr).cos();
        let rho = p / (gas.r_gas * t);
        let ux = 25.0 + 12.0 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos();
        let ur =
            8.0 * (TAU * (x[1] - r_lo) / lr).sin() * (1.0 + 0.3 * (TAU * x[0] / lx).cos());
        gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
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
            .with_halo_topology(HaloTopology::Full26)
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
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::new(AxisymPorousViscousConfig::new(scaling))
                    .with_cfl_config(VolumeAveragedViscousConfig::new(scaling)),
            );
        app.add_resource(Viscosity::Constant(2.0e-3));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);

    // Direct single-step analytic verification of axisym_inviscid_source on each rank.
    {
        let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut probe = CfdState {
            u: st.u.clone(),
            rhs: vec![ConsVar::ZERO; mesh.n_cells_total()],
            u0: vec![ConsVar::ZERO; mesh.n_cells_total()],
        };
        assemble_axisym_inviscid_source(&*mesh, &mut probe, Some(&*por), None, &gas);
        let [ni, nj, _] = mesh.dims();
        let mut local_src_err = 0.0_f64;
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx(i, j, 0);
                let r = mesh.cell_centroid(c)[1];
                let eps = por.eps[c];
                let u_intr = probe.u[c] * (1.0 / eps);
                let prm = gas.cons_to_prim(&u_intr);
                let expected = ConsVar {
                    rho: -(eps * prm.rho * prm.v) / r,
                    rho_u: -(eps * prm.rho * prm.u * prm.v) / r,
                    rho_v: -(eps * prm.rho * prm.v * prm.v) / r,
                    rho_w: 0.0,
                    rho_e: -(eps * (u_intr.rho_e + prm.p) * prm.v) / r,
                };
                local_src_err = local_src_err.max(max_cons_rel_diff(probe.rhs[c], expected));
            }
        }
        let global_src_err = comm.all_reduce_max(local_src_err);
        assert!(
            global_src_err < 1e-14,
            "rank {}/{}: analytic geometric source err={global_src_err:.3e} >= 1e-14",
            comm.rank(),
            comm.size()
        );
    }

    for _ in 0..10 {
        mpi_app.run();
        ser_app.run();
    }

    // With ng = 2 1st-ghost-ring centred gradients, even non-constant 2-D
    // tangential velocity gradients match the serial oracle to machine precision.
    let label = format!("axisym_2d_shear_diffusion_{scaling:?}");
    compare_mpi_vs_serial(comm, &label, &mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
}

fn run_axisym_poiseuille_and_fourier_mpi(comm: &CommHandle) {
    // Verify exact cylindrical radial diffusion rates on a multi-rank
    // decomposition with Y-rank cuts:
    //   u_x(r) = U0 * (1 - (r/R)^2), T(r) = T0 + dT * (r/R)^2
    let gas = IdealGas::air();
    let mu0 = 1.5e-3;
    let visc = Viscosity::Constant(mu0);
    let pr = Prandtl::AIR;
    let k0 = thermal_conductivity_pr(mu0, gas.gamma, gas.r_gas, pr);
    let eps0 = 0.65;

    let lx = 0.08;
    let r_max = 0.08;
    let u0 = 20.0;
    let t0 = 320.0;
    let dt_rad = 100.0;
    let p0 = 101_325.0;

    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_max, 0.01],
        ..Default::default()
    };

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg))
        .add_plugins(IdealGasPlugin);
    app.prepare();

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();

    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dy = mesh.spacing(1, 0);
    let y0_local = mesh.cell_centroid(mesh.idx(0, 0, 0))[1] - 0.5 * dy;

    let mut por = PorosityField::default();
    por.reset_pure_gas(n_tot);
    por.eps.fill(eps0);

    let mut st_mom = CfdState {
        u: vec![ConsVar::ZERO; n_tot],
        rhs: vec![ConsVar::ZERO; n_tot],
        u0: vec![ConsVar::ZERO; n_tot],
    };
    let mut st_th = CfdState {
        u: vec![ConsVar::ZERO; n_tot],
        rhs: vec![ConsVar::ZERO; n_tot],
        u0: vec![ConsVar::ZERO; n_tot],
    };

    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = y0_local + ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            let r_hat = r / r_max;
            let ux = u0 * (1.0 - r_hat * r_hat);
            let t = t0 + dt_rad * r_hat * r_hat;
            let rho = p0 / (gas.r_gas * t);
            let u_mom = gas.prim_to_cons(&PrimVar::new(rho, ux, 0.0, 0.0, p0, t)) * eps0;
            let u_th = gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t)) * eps0;
            for ir in 0..tot[0] {
                let c = mesh.idx_raw(ir, jr, kr);
                st_mom.u[c] = u_mom;
                st_th.u[c] = u_th;
            }
        }
    }

    let mut bufs = AxisymPorousSoaBuffers::default();
    assemble_axisym_porous_viscous(
        &*mesh,
        &mut st_mom,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );
    assemble_axisym_porous_viscous(
        &*mesh,
        &mut st_th,
        Some(&por),
        &gas,
        &visc,
        pr,
        ViscousPorosityScaling::InterfaceAware,
        &mut bufs,
    );

    let expected_mom = -4.0 * eps0 * mu0 * u0 / (r_max * r_max);
    let expected_cond = 4.0 * eps0 * k0 * dt_rad / (r_max * r_max);

    let [ni, nj, _] = mesh.dims();
    let mut local_err = 0.0_f64;
    for j in 0..nj {
        for i in 0..ni {
            let c = mesh.idx(i, j, 0);
            local_err = local_err
                .max((st_mom.rhs[c].rho_u - expected_mom).abs() / expected_mom.abs())
                .max((st_th.rhs[c].rho_e - expected_cond).abs() / expected_cond.abs());
        }
    }
    let global_err = comm.all_reduce_max(local_err);
    assert!(
        global_err < 1e-11,
        "rank {}/{}: MPI Poiseuille/Fourier analytic err={global_err:.3e} >= 1e-11",
        comm.rank(),
        comm.size()
    );
}

fn run_axisym_tp_viscous_porous_mpi(comm: &CommHandle, scaling: ViscousPorosityScaling) {
    // High-temperature 2-D axisymmetric (u_x, u_r, T) shear + thermal diffusion
    // with ThermallyPerfectGas::air(), Viscosity::Sutherland, and spatially
    // varying porosity spanning X and Y rank cuts under AxisymPorousPlugin::thermally_perfect.
    let lx = 0.16;
    let r_lo = 0.04;
    let r_hi = 0.16;
    let lr = r_hi - r_lo;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    let eps_fn = move |x: Vec3| -> f64 {
        0.72 + 0.18 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos()
    };

    let build_app = |use_mpi: bool| -> App {
        let gas = ThermallyPerfectGas::air();
        let init_fn = move |x: Vec3| -> ConsVar {
            let eps = eps_fn(x);
            let p = 25_000.0;
            let t = 1800.0 + 450.0 * (TAU * x[0] / lx).cos() * (TAU * (x[1] - r_lo) / lr).cos();
            let rho = p / (gas.r_gas() * t);
            let ux = 120.0 + 35.0 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos();
            let ur =
                25.0 * (TAU * (x[1] - r_lo) / lr).sin() * (1.0 + 0.25 * (TAU * x[0] / lx).cos());
            gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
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

        app.add_plugins(ThermallyPerfectGasPlugin::air())
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.25,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                AxisymViscousConfig::porous(scaling, 0.25),
            ));
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);

    for _ in 0..6 {
        mpi_app.run();
        ser_app.run();
    }

    let label = format!("axisym_tp_sutherland_porous_{scaling:?}");
    compare_mpi_vs_serial(comm, &label, &mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
}

fn setup_block_solid_mask(mesh: Res<UniformMesh>, mut reg: ResMut<FieldRegistry>) {
    let n_tot = mesh.n_cells_total();
    let tot = mesh.total_dims();
    let ng = mesh.n_ghost();
    let dx = mesh.spacing(0, 0);
    let dy = mesh.spacing(1, 0);
    let x0_local = mesh.cell_centroid(mesh.idx(0, 0, 0))[0] - 0.5 * dx;
    let y0_local = mesh.cell_centroid(mesh.idx(0, 0, 0))[1] - 0.5 * dy;
    let mut solid = vec![false; n_tot];
    for kr in 0..tot[2] {
        for jr in 0..tot[1] {
            let r = y0_local + ((jr as isize - ng as isize) as f64 + 0.5) * dy;
            for ir in 0..tot[0] {
                let x = x0_local + ((ir as isize - ng as isize) as f64 + 0.5) * dx;
                if (0.06..=0.10).contains(&x) && (0.08..=0.12).contains(&r) {
                    solid[mesh.idx_raw(ir, jr, kr)] = true;
                }
            }
        }
    }
    reg.register(SolidMask { solid });
}

fn run_axisym_tp_viscous_pure_fluid_solid_mask_mpi(comm: &CommHandle) {
    // Pure-fluid / sharp-wall mode (scaling = None, respecting SolidMask)
    // with ThermallyPerfectGas::air() + Viscosity::Sutherland across X/Y rank cuts.
    let lx = 0.16;
    let r_lo = 0.04;
    let r_hi = 0.16;
    let lr = r_hi - r_lo;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    let build_app = |use_mpi: bool| -> App {
        let gas = ThermallyPerfectGas::air();
        let init_fn = move |x: Vec3| -> ConsVar {
            let p = 20_000.0;
            let t = 1600.0 + 350.0 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos();
            let rho = p / (gas.r_gas() * t);
            let ux = 80.0 + 20.0 * (TAU * x[0] / lx).cos();
            let ur = 15.0 * (TAU * (x[1] - r_lo) / lr).sin();
            gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t))
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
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

        app.add_plugins(ThermallyPerfectGasPlugin::air())
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(cfd_boundary::StructuredBoundaryPlugin::<UniformMesh>::new(
                bcs,
            ))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.25,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(cfd_solver::FluxPlugin::<UniformMesh>::hllc())
            .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                AxisymViscousConfig::pure_fluid(0.25),
            ));
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));
        app.add_setup_system(setup_block_solid_mask, ScheduleSetupSet::PostSetup);
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);

    for _ in 0..4 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "axisym_tp_sutherland_pure_fluid_solid_mask",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
        1e-13,
    );
}

fn stretched_wall_edges_mpi(n: usize, len: f64, ratio: f64) -> Vec<f64> {
    assert!(n >= 2);
    let q = ratio.powf(1.0 / ((n - 1) as f64));
    let mut raw = Vec::with_capacity(n);
    let mut sum = 0.0;
    for j in 0..n {
        let w = q.powi((n - 1 - j) as i32);
        raw.push(w);
        sum += w;
    }
    let mut edges = Vec::with_capacity(n + 1);
    edges.push(0.0);
    let mut acc = 0.0;
    for (j, w) in raw.into_iter().enumerate() {
        acc += len * (w / sum);
        edges.push(if j + 1 == n { len } else { acc });
    }
    edges
}

fn compare_lts_diagnostics(
    comm: &CommHandle,
    label: &str,
    mpi_app: &App,
    ser_app: &App,
    ratio_tol: f64,
    res_tol: f64,
) {
    let mpi_b = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap();
    let ser_b = ser_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap();

    let rel_ratio = (mpi_b.lts_max_ratio - ser_b.lts_max_ratio).abs()
        / ser_b.lts_max_ratio.abs().max(1.0);
    let rel_l2 =
        (mpi_b.lts_rhs_l2 - ser_b.lts_rhs_l2).abs() / ser_b.lts_rhs_l2.abs().max(1e-30);
    let rel_linf =
        (mpi_b.lts_rhs_linf - ser_b.lts_rhs_linf).abs() / ser_b.lts_rhs_linf.abs().max(1e-30);
    let rel_pl2 = (mpi_b.lts_porous_rhs_l2 - ser_b.lts_porous_rhs_l2).abs()
        / ser_b.lts_porous_rhs_l2.abs().max(1e-30);
    let rel_plinf = (mpi_b.lts_porous_rhs_linf - ser_b.lts_porous_rhs_linf).abs()
        / ser_b.lts_porous_rhs_linf.abs().max(1e-30);

    let g_ratio = comm.all_reduce_max(rel_ratio);
    let g_l2 = comm.all_reduce_max(rel_l2);
    let g_linf = comm.all_reduce_max(rel_linf);
    let g_pl2 = comm.all_reduce_max(rel_pl2);
    let g_plinf = comm.all_reduce_max(rel_plinf);

    assert!(
        g_ratio <= ratio_tol
            && g_l2 <= res_tol
            && g_linf <= res_tol
            && g_pl2 <= res_tol
            && g_plinf <= res_tol,
        "rank {}/{}: {label} LTS diagnostics mismatch vs serial: ratio_rel={g_ratio:.3e} (tol={ratio_tol:.1e}), l2_rel={g_l2:.3e}, linf_rel={g_linf:.3e}, porous_l2_rel={g_pl2:.3e}, porous_linf_rel={g_plinf:.3e} (res_tol={res_tol:.1e})",
        comm.rank(),
        comm.size()
    );
}

fn run_axisym_lts_stretched_porous_steady_state_mpi(comm: &CommHandle) {
    // Stretched-grid axisymmetric viscous porous thermal-relaxation channel with
    // LTS enabled, verified across 1/2/4 MPI ranks (1×1×1, 1×2×1, 2×2×1) against
    // the serial oracle. Uses SlipWall on XLo/XHi, SlipWall on axis YLo, and
    // IsothermalWall on YHi with 12× radial clustering toward YHi.
    let gas = IdealGas::air();
    let mu_const = 5.0e-2;
    let rho0 = 1.0;
    let t_wall = 300.0;
    let t_core_init = 550.0;
    let p0 = rho0 * gas.r_gas * t_wall;
    let r_pipe = 0.01;
    let lx = 0.02;
    let eps_unif = 0.8;

    let y_edges = stretched_wall_edges_mpi(16, r_pipe, 12.0);
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_pipe, 0.01],
        x_edges: None,
        y_edges: Some(y_edges),
        z_edges: None,
    };

    let build_app = |use_mpi: bool| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_wall));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
            .with_halo_periodicity(HaloPeriodicity::on([true, false, false]));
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

        let init_fn = move |x: Vec3| -> ConsVar {
            let frac = (1.0 - (x[1] / r_pipe).powi(2)).max(0.0);
            let t = t_wall + (t_core_init - t_wall) * frac;
            let rho = p0 / (gas.r_gas * t);
            gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t)) * eps_unif
        };
        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(move |_x: Vec3| eps_unif))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                    ViscousPorosityScaling::FaceEps,
                    0.4,
                ))
                .with_lts(
                    AxisymLtsConfig::new(150.0)
                        .with_cfl_inv(0.4)
                        .with_cfl_visc(0.4),
                ),
            );
        app.add_resource(Viscosity::Constant(mu_const));
        app.add_resource(Prandtl::AIR);
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);

    mpi_app.run();
    ser_app.run();
    let rhs_0 = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap()
        .lts_rhs_l2;

    for _ in 1..(3 * 2500) {
        mpi_app.run();
        ser_app.run();
    }

    let bufs = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap();
    assert!(
        bufs.lts_max_ratio > 8.0,
        "rank {}/{}: stretched LTS ratio should exceed 8, got {:.2}",
        comm.rank(),
        comm.size(),
        bufs.lts_max_ratio
    );
    let rel_res = bufs.lts_rhs_l2 / rhs_0.max(1e-30);
    assert!(
        rel_res < 5e-2,
        "rank {}/{}: stretched LTS steady-state residual should decay < 5e-2, got {rel_res:.3e}",
        comm.rank(),
        comm.size()
    );

    // Compare MPI vs serial across 1/2/4 ranks after 2500 RK3 steps (7500 stages).
    // Note: Halo runs before Boundary, so Full26 corner ghosts at an interior
    // X-cut abutting physical YLo/YHi walls are 1 stage lagged by O(dt * dU/dt)
    // (~4.5e-5 while rel_res ~ 1e-2) and vanish identically at steady state.
    compare_mpi_vs_serial(
        comm,
        "axisym_lts_stretched_porous_steady_state",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-4,
        1e-6,
    );
    compare_lts_diagnostics(
        comm,
        "axisym_lts_stretched_porous_steady_state",
        &mpi_app,
        &ser_app,
        1e-6,
        1e-4,
    );
}

fn run_axisym_lts_stretched_periodic_exact_mpi(comm: &CommHandle) {
    // Machine-exact (< 1e-12) 1/2/4-rank MPI invariance check for LTS on a
    // stretched 2-D axisymmetric annulus (periodic in both X and Y so there are
    // no physical wall corner ghosts) with ThermallyPerfectGas + Sutherland +
    // spatially varying porosity spanning X and Y rank cuts.
    let lx = 0.08;
    let r_lo = 0.02;
    let r_hi = 0.06;
    let lr = r_hi - r_lo;
    let y_edges: Vec<f64> = stretched_wall_edges_mpi(12, lr, 6.0)
        .into_iter()
        .map(|y| r_lo + y)
        .collect();
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        x_edges: None,
        y_edges: Some(y_edges),
        z_edges: None,
    };

    let eps_fn = move |x: Vec3| -> f64 {
        0.65 + 0.25 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos()
    };

    let build_app = |use_mpi: bool| -> App {
        let eos_init = ThermallyPerfectGas::air();
        let init_fn = move |x: Vec3| -> ConsVar {
            let e = eps_fn(x);
            let p = 25_000.0;
            let t = 1400.0 + 300.0 * (TAU * x[0] / lx).cos() * (TAU * (x[1] - r_lo) / lr).cos();
            let rho = p / (eos_init.r_gas() * t);
            let ux = 60.0 + 15.0 * (TAU * x[0] / lx).sin();
            let ur = 10.0 * (TAU * (x[1] - r_lo) / lr).sin();
            eos_init.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * e
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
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

        app.add_plugins(ThermallyPerfectGasPlugin::air())
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                    ViscousPorosityScaling::InterfaceAware,
                    0.3,
                ))
                .with_lts(AxisymLtsConfig::new(50.0).with_cfl_ramp(5, 0.4)),
            );
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..(3 * 8) {
        mpi_app.run();
        ser_app.run();
    }

    let bufs = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap();
    assert!(
        bufs.lts_max_ratio > 3.0,
        "rank {}/{}: periodic stretched LTS ratio should exceed 3, got {:.2}",
        comm.rank(),
        comm.size(),
        bufs.lts_max_ratio
    );

    compare_mpi_vs_serial(
        comm,
        "axisym_lts_stretched_periodic_exact",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-12,
        1e-13,
    );
    compare_lts_diagnostics(
        comm,
        "axisym_lts_stretched_periodic_exact",
        &mpi_app,
        &ser_app,
        1e-12,
        1e-11,
    );
}

fn run_axisym_lts_impermeable_limit_mpi(comm: &CommHandle) {
    // Impermeable-limit axisymmetric porous interface (eps = 0.01 for r > 0.65 R,
    // eps = 1.0 for r <= 0.65 R) with ThermallyPerfectGas + Sutherland + LTS
    // + CFL ramp across 1/2/4 MPI ranks.
    let eos = ThermallyPerfectGas::air();
    let rho0 = 0.25;
    let t_wall = 400.0;
    let t_core_init = 700.0;
    let p0 = rho0 * eos.r_gas() * t_wall;
    let r_pipe = 0.02;
    let r_if = 0.65 * r_pipe;

    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 16,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, r_pipe, 0.01],
        ..Default::default()
    };

    let build_app = |use_mpi: bool| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(t_wall));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let eps_fn = move |x: Vec3| -> f64 {
            if x[1] > r_if {
                0.01
            } else {
                1.0
            }
        };
        let eos_init = ThermallyPerfectGas::air();
        let init_fn = move |x: Vec3| -> ConsVar {
            let e = eps_fn(x);
            let frac = (1.0 - (x[1] / r_pipe).powi(2)).max(0.0);
            let t = t_wall + (t_core_init - t_wall) * frac;
            let rho = p0 / (eos_init.r_gas() * t);
            eos_init.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p0, t)) * e
        };

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
            .with_halo_periodicity(HaloPeriodicity::on([true, false, false]));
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

        app.add_plugins(ThermallyPerfectGasPlugin::air())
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
            .add_plugins(
                AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig::porous(
                    ViscousPorosityScaling::InterfaceAware,
                    0.35,
                ))
                .with_lts(
                    AxisymLtsConfig::new(200.0)
                        .with_cfl_inv(0.35)
                        .with_cfl_visc(0.35)
                        .with_cfl_ramp(10, 0.5),
                ),
            );
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);

    mpi_app.run();
    ser_app.run();
    let rhs_0 = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap()
        .lts_rhs_l2;

    for _ in 1..(3 * 150) {
        mpi_app.run();
        ser_app.run();
    }

    let bufs = mpi_app
        .get_resource_ref::<AxisymPorousSoaBuffers>()
        .unwrap();
    assert!(
        bufs.lts_max_ratio > 10.0,
        "rank {}/{}: impermeable-limit LTS ratio should exceed 10, got {:.2}",
        comm.rank(),
        comm.size(),
        bufs.lts_max_ratio
    );
    assert!(
        bufs.lts_rhs_l2 < rhs_0,
        "rank {}/{}: impermeable-limit LTS residual should decrease: {:.3e} vs {:.3e}",
        comm.rank(),
        comm.size(),
        bufs.lts_rhs_l2,
        rhs_0
    );

    compare_mpi_vs_serial(
        comm,
        "axisym_lts_impermeable_limit_interface",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-5,
        1e-8,
    );
    compare_lts_diagnostics(
        comm,
        "axisym_lts_impermeable_limit_interface",
        &mpi_app,
        &ser_app,
        1e-8,
        1e-5,
    );
}

fn run_axisym_lts_clamp_porous_mpi(comm: &CommHandle) {
    // Machine-exact (< 1e-12) 1/2/4-rank MPI invariance check for opt-in
    // AxisymLtsConfig::clamp_porous_cells (both default threshold 0.0 and
    // explicit threshold 1e-2) on a stretched periodic axisymmetric annulus
    // spanning X and Y rank cuts with ThermallyPerfectGas + Sutherland.
    let lx = 0.08;
    let r_lo = 0.02;
    let r_hi = 0.06;
    let lr = r_hi - r_lo;
    let y_edges: Vec<f64> = stretched_wall_edges_mpi(12, lr, 8.0)
        .into_iter()
        .map(|y| r_lo + y)
        .collect();
    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        x_edges: None,
        y_edges: Some(y_edges),
        z_edges: None,
    };

    // Three radial bands:
    // - r < r_lo + 0.35 * lr: strongly porous (phi = 0.35, eps = 0.65)
    // - r_lo + 0.35 * lr <= r < r_lo + 0.55 * lr: low-phi tail (phi = 1e-4, eps = 1 - 1e-4)
    // - r >= r_lo + 0.55 * lr: pure fluid (phi = 0.0, eps = 1.0, clustered near r_hi)
    let r_por = r_lo + 0.35 * lr;
    let r_tail = r_lo + 0.55 * lr;
    let eps_fn = move |x: Vec3| -> f64 {
        if x[1] < r_por {
            0.65
        } else if x[1] < r_tail {
            1.0 - 1e-4
        } else {
            1.0
        }
    };

    for (label, threshold, iface_rings, smooth_ratio, taper_steps) in [
        ("axisym_lts_clamp_porous_zero_thresh", 0.0_f64, 0usize, 0.0_f64, 0usize),
        ("axisym_lts_clamp_porous_nonzero_thresh", 1e-2_f64, 0usize, 0.0_f64, 0usize),
        ("axisym_lts_clamp_interface_smooth_taper", 0.0_f64, 1usize, 1.5_f64, 4usize),
    ] {
        let build_app = |use_mpi: bool| -> App {
            let eos_init = ThermallyPerfectGas::air();
            let init_fn = move |x: Vec3| -> ConsVar {
                let e = eps_fn(x);
                let p = 25_000.0;
                let t =
                    1200.0 + 200.0 * (TAU * x[0] / lx).cos() * (TAU * (x[1] - r_lo) / lr).cos();
                let rho = p / (eos_init.r_gas() * t);
                let ux = 40.0 + 10.0 * (TAU * x[0] / lx).sin();
                let ur = 5.0 * (TAU * (x[1] - r_lo) / lr).sin();
                eos_init.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * e
            };

            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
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

            let mut lts_cfg = if threshold == 0.0 {
                AxisymLtsConfig::new(50.0)
                    .with_cfl_ramp(4, 0.5)
                    .with_clamp_porous_cells(true)
            } else {
                AxisymLtsConfig::new(50.0)
                    .with_cfl_ramp(4, 0.5)
                    .with_clamp_porous_above(threshold)
            };
            if iface_rings > 0 {
                lts_cfg = lts_cfg.with_porous_interface_rings(iface_rings);
            }
            if smooth_ratio > 1.0 {
                lts_cfg = lts_cfg.with_max_neighbor_ratio(smooth_ratio);
            }
            if taper_steps > 0 {
                lts_cfg = lts_cfg.with_lts_taper(3, taper_steps);
            }

            app.add_plugins(ThermallyPerfectGasPlugin::air())
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(PorosityPlugin::prescribed(eps_fn))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.3,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(
                    AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                        AxisymViscousConfig::porous(ViscousPorosityScaling::FaceEps, 0.3),
                    )
                    .with_lts(lts_cfg),
                );
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..(3 * 6) {
            mpi_app.run();
            ser_app.run();
        }

        // Verify porous cells above threshold are clamped to 1.0 on every rank,
        // while pure-fluid cells retain lts_scale > 1.0 and global max_ratio > 2.0.
        {
            let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
            let por = reg.expect::<PorosityField>("PorosityField");
            let bufs = mpi_app
                .get_resource_ref::<AxisymPorousSoaBuffers>()
                .unwrap();
            let [ni, nj, _] = mesh.dims();
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, 0);
                    if por.phi[c] > threshold {
                        assert!(
                            (bufs.lts_scale[c] - 1.0).abs() < 1e-14,
                            "{label} rank {}/{}: porous cell ({i},{j}) phi={:.2e} > thresh={threshold:.2e} must have lts_scale==1.0, got {}",
                            comm.rank(),
                            comm.size(),
                            por.phi[c],
                            bufs.lts_scale[c]
                        );
                    }
                }
            }
            assert!(
                bufs.lts_max_ratio > 2.0,
                "{label} rank {}/{}: post-clamp pure-fluid lts_max_ratio should exceed 2.0, got {:.2}",
                comm.rank(),
                comm.size(),
                bufs.lts_max_ratio
            );
        }

        compare_mpi_vs_serial(comm, label, &mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
        compare_lts_diagnostics(comm, label, &mpi_app, &ser_app, 1e-12, 1e-11);
    }
}

fn run_axisym_tp_viscous_isothermal_ibm_mpi(comm: &CommHandle) {
    // 1/2/4-rank MPI invariance for SolidWallThermal::Isothermal at T_fluid / T_wall = 10
    // (3000 K vs 300 K) with ThermallyPerfectGas::air() + Viscosity::Sutherland across
    // an immersed solid block straddling both X and Y rank cuts, on both uniform and
    // stretched meshes.
    let lx = 0.16;
    let r_lo = 0.04;
    let r_hi = 0.16;
    let lr = r_hi - r_lo;
    let t_wall = 300.0;
    let t_fluid_nom = 3000.0;

    let uniform_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    let x_edges = stretched_wall_edges_mpi(16, lx, 3.0);
    let y_edges: Vec<f64> = stretched_wall_edges_mpi(12, lr, 3.0)
        .into_iter()
        .map(|y| r_lo + y)
        .collect();
    let stretched_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        x_edges: Some(x_edges),
        y_edges: Some(y_edges),
        z_edges: None,
    };

    for (label, mesh_cfg) in [
        ("axisym_tp_isothermal_ibm_t10_uniform", uniform_cfg),
        ("axisym_tp_isothermal_ibm_t10_stretched", stretched_cfg),
    ] {
        let build_app = |use_mpi: bool| -> App {
            let gas = ThermallyPerfectGas::air();
            let init_fn = move |x: Vec3| -> ConsVar {
                let p = 20_000.0;
                let t = t_fluid_nom
                    + 180.0 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos();
                let rho = p / (gas.r_gas() * t);
                let ux = 60.0 + 15.0 * (TAU * x[0] / lx).cos();
                let ur = 12.0 * (TAU * (x[1] - r_lo) / lr).sin();
                gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t))
            };

            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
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

            app.add_plugins(ThermallyPerfectGasPlugin::air())
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(cfd_boundary::StructuredBoundaryPlugin::<UniformMesh>::new(
                    bcs,
                ))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.25,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(cfd_solver::FluxPlugin::<UniformMesh>::hllc())
                .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                    AxisymViscousConfig::pure_fluid(0.25),
                ));
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));
            app.add_resource(SolidWallThermal::Isothermal(t_wall));
            app.add_setup_system(setup_block_solid_mask, ScheduleSetupSet::PostSetup);
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);

        for _ in 0..(3 * 4) {
            mpi_app.run();
            ser_app.run();
        }

        // Verify positivity (no underflow at T_fluid / T_wall = 10) on every owned fluid cell.
        {
            let eos = ThermallyPerfectGas::air();
            let mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
            let st = reg.expect::<CfdState>("CfdState");
            let mask = reg.expect::<SolidMask>("SolidMask");
            let [ni, nj, _] = mesh.dims();
            let mut local_min_t = f64::MAX;
            for j in 0..nj {
                for i in 0..ni {
                    let c = mesh.idx(i, j, 0);
                    if mask.solid[c] {
                        continue;
                    }
                    let prm = eos.cons_to_prim(&st.u[c]);
                    assert!(
                        prm.rho > 0.0 && prm.rho.is_finite()
                            && prm.p > 0.0 && prm.p.is_finite()
                            && prm.t > 0.0 && prm.t.is_finite(),
                        "{label} rank {}/{}: non-positive/non-finite state at ({i},{j}): {:?}",
                        comm.rank(),
                        comm.size(),
                        prm
                    );
                    local_min_t = local_min_t.min(prm.t);
                }
            }
            let global_min_t = -comm.all_reduce_max(-local_min_t);
            assert!(
                global_min_t >= t_wall - 1.0 && global_min_t < t_fluid_nom - 1.0,
                "{label}: expected positive wall cooling without underflow, got global_min_T={global_min_t:.3} K"
            );
        }

        compare_mpi_vs_serial(comm, label, &mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
    }
}

/// Verify 1/2/4-rank MPI decomposition invariance for [`AxisymInterfaceClosure`]
/// (half-cell / subcell volume-fraction interface closure) on BOTH uniform and
/// stretched axisymmetric meshes, under both global diffusive CFL and LTS, with
/// a high-porosity impermeable-limit body (`φ_bulk = 0.10`, `ε_bulk = 0.90`)
/// straddling X and Y rank cuts.
fn run_axisym_interface_closure_mpi(comm: &CommHandle) {
    let nx = 16usize;
    let ny = 12usize;
    let lx = 0.16;
    let r_lo = 0.04;
    let r_hi = 0.16;
    let lr = r_hi - r_lo;
    let phi_bulk = 0.10;
    let eps_solid = 1.0 - phi_bulk;
    let closure = AxisymInterfaceClosure::for_bulk_solid_fraction(phi_bulk);

    let uniform_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    let mut x_faces = Vec::with_capacity(nx + 1);
    for i in 0..=nx {
        let s = i as f64 / nx as f64;
        x_faces.push(lx * (s + 0.12 * (TAU * s).sin() / TAU));
    }
    x_faces[0] = 0.0;
    x_faces[nx] = lx;
    let mut y_faces = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        let s = j as f64 / ny as f64;
        y_faces.push(r_lo + lr * (s - 0.10 * (TAU * s).sin() / TAU));
    }
    y_faces[0] = r_lo;
    y_faces[ny] = r_hi;
    let stretched_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        x_edges: Some(x_faces),
        y_edges: Some(y_faces),
        ..Default::default()
    };

    let cases: [(&str, &UniformMeshConfig, bool); 3] = [
        ("axisym_interface_closure_uniform_cfl", &uniform_cfg, false),
        ("axisym_interface_closure_stretched_cfl", &stretched_cfg, false),
        ("axisym_interface_closure_stretched_lts", &stretched_cfg, true),
    ];

    for (label, mesh_cfg, use_lts) in cases {
        let build_app = |use_mpi: bool| -> App {
            let eps_fn = move |x: Vec3| -> f64 {
                // Porous/impermeable body spanning both X (x = 0.08) and Y (r = 0.10)
                // rank cuts, including a diagonal corner to exercise face_normal_proj.
                let in_body = x[0] >= 0.055
                    && x[0] <= 0.115
                    && x[1] >= 0.070
                    && x[1] <= 0.125
                    && (x[0] - 0.055 + x[1] - 0.070) >= 0.025;
                if in_body {
                    eps_solid
                } else {
                    1.0
                }
            };

            let init_fn = move |x: Vec3| -> ConsVar {
                let gas = ThermallyPerfectGas::air();
                let eps = eps_fn(x);
                let p = 50_000.0 + 1_500.0 * (TAU * x[0] / lx).sin();
                let t = if eps < 0.95 {
                    350.0
                } else {
                    1800.0 + 250.0 * (TAU * (x[1] - r_lo) / lr).cos()
                };
                let rho = p / (gas.r_gas() * t);
                let ux = if eps < 0.95 {
                    0.0
                } else {
                    40.0 + 10.0 * (TAU * x[0] / lx).cos()
                };
                let ur = if eps < 0.95 {
                    0.0
                } else {
                    8.0 * (TAU * (x[1] - r_lo) / lr).sin()
                };
                gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
            };

            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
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

            let tp_cfg = AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.25)
                .with_interface_closure(closure);
            let mut axisym_plugin = AxisymPorousPlugin::<UniformMesh>::thermally_perfect(tp_cfg);
            if use_lts {
                axisym_plugin = axisym_plugin.with_lts(AxisymLtsConfig::new(15.0));
            }

            app.add_plugins(ThermallyPerfectGasPlugin::air())
                .add_plugins(PorosityPlugin::prescribed(eps_fn))
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.25,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(axisym_plugin);
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);

        for _ in 0..(3 * 4) {
            mpi_app.run();
            ser_app.run();
        }

        compare_mpi_vs_serial(comm, label, mesh_cfg, &mpi_app, &ser_app, 1e-12, 1e-13);
    }
}

fn run_axisym_corner_ghost_bcs_nonperiodic_2x2_mpi(comm: &CommHandle) {
    // Non-periodic physical boundaries on all four sides (XLo inflow, XHi outlet,
    // YLo symmetry axis, YHi isothermal wall) intersecting 2-D Px x Py (2x2) MPI
    // seams. Relies exclusively on AxisymPorousPlugin's auto-registered
    // fill_axisym_corner_ghost_bcs_system in MeshScheduleSet::PreFlux paired with
    // HaloTopology::Full26 to achieve machine-precision (<= 1e-12) MPI invariance
    // across uniform porous, stretched thermally-perfect porous, and stretched
    // pure-fluid (no PorosityField) configurations.
    let lx = 0.08;
    let r_hi = 0.06;
    let uniform_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    };

    // Stretched mesh in both x and r so corner stencils exercise non-uniform
    // spacings across every 2x2 MPI seam and physical boundary.
    let mut x_edges = Vec::with_capacity(17);
    let mut y_edges = Vec::with_capacity(13);
    for i in 0..=16 {
        let s = i as f64 / 16.0;
        x_edges.push(lx * (0.75 * s + 0.25 * s * s));
    }
    for j in 0..=12 {
        let s = j as f64 / 12.0;
        y_edges.push(r_hi * (0.7 * s + 0.3 * s * s));
    }
    let stretched_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        x_edges: Some(x_edges),
        y_edges: Some(y_edges),
        z_edges: None,
    };

    let make_nonperiodic_bcs = |r_gas: f64| -> BoundaryRegistry {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            SubsonicVelocityTempInflow {
                vel: [45.0, 3.0, 0.0],
                temp: 420.0,
                r_gas,
            },
        );
        bcs.set(
            BoundarySide::XHi,
            BackPressureOutlet {
                p_out: 95_000.0,
                r_gas,
            },
        );
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, IsothermalWall::stationary(310.0));
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);
        bcs
    };

    // Case 1: Uniform porous mesh (IdealGas + AxisymPorousPlugin::interface_aware).
    {
        let gas = IdealGas::air();
        let eps_fn = move |x: Vec3| -> f64 {
            0.72 + 0.14 * (TAU * x[0] / lx).sin() * (TAU * x[1] / r_hi).cos()
        };
        let init_fn = move |x: Vec3| -> ConsVar {
            let eps = eps_fn(x);
            let p = 98_000.0 + 1_200.0 * (1.0 - x[0] / lx);
            let t = 340.0 + 70.0 * (x[1] / r_hi) + 25.0 * (TAU * x[0] / lx).cos();
            let rho = p / (gas.r_gas * t);
            let ux = 35.0 + 10.0 * (1.0 - (x[1] / r_hi).powi(2));
            let ur = 6.0 * (x[1] / r_hi) * (TAU * x[0] / lx).sin();
            gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
        };

        let build_app = |use_mpi: bool| -> App {
            let bcs = make_nonperiodic_bcs(gas.r_gas);
            let mesh_plugin = UniformMeshPlugin::new(uniform_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
                .with_halo_periodicity(HaloPeriodicity::on([false, false, false]));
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
                .add_plugins(PorosityPlugin::prescribed(eps_fn))
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.25,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(
                    AxisymPorousPlugin::<UniformMesh>::interface_aware().with_cfl_config(
                        VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware),
                    ),
                );
            app.add_resource(Viscosity::Sutherland);
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..(3 * 4) {
            mpi_app.run();
            ser_app.run();
        }
        compare_mpi_vs_serial(
            comm,
            "axisym_corner_ghost_nonperiodic_porous_uniform",
            &uniform_cfg,
            &mpi_app,
            &ser_app,
            1e-12,
            1e-13,
        );
    }

    // Case 2: Stretched porous mesh (ThermallyPerfectGas + Sutherland + InterfaceClosure).
    {
        let gas = ThermallyPerfectGas::air();
        let r_gas = gas.r_gas();
        let eps_fn = move |x: Vec3| -> f64 {
            if x[0] >= 0.025 && x[0] <= 0.055 && x[1] >= 0.015 && x[1] <= 0.045 {
                0.45
            } else {
                0.90 + 0.06 * (TAU * x[0] / lx).cos()
            }
        };
        let init_fn = move |x: Vec3| -> ConsVar {
            let g = ThermallyPerfectGas::air();
            let eps = eps_fn(x);
            let p = 97_000.0 + 1_500.0 * (1.0 - x[0] / lx);
            let t = 400.0 + 140.0 * (x[1] / r_hi) + 40.0 * (TAU * x[0] / lx).sin();
            let rho = p / (g.r_gas() * t);
            let ux = 40.0 + 8.0 * (TAU * x[1] / r_hi).cos();
            let ur = 7.0 * (x[1] / r_hi) * (TAU * x[0] / lx).cos();
            g.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
        };

        let build_app = |use_mpi: bool| -> App {
            let bcs = make_nonperiodic_bcs(r_gas);
            let mesh_plugin = UniformMeshPlugin::new(stretched_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
                .with_halo_periodicity(HaloPeriodicity::on([false, false, false]));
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
            let tp_cfg = AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.25)
                .with_interface_closure(AxisymInterfaceClosure::for_bulk_solid_fraction(0.55));
            app.add_plugins(ThermallyPerfectGasPlugin::air())
                .add_plugins(PorosityPlugin::prescribed(eps_fn))
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.25,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(tp_cfg));
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..(3 * 4) {
            mpi_app.run();
            ser_app.run();
        }
        compare_mpi_vs_serial(
            comm,
            "axisym_corner_ghost_nonperiodic_porous_stretched_tp",
            &stretched_cfg,
            &mpi_app,
            &ser_app,
            1e-12,
            1e-13,
        );
    }

    // Case 3: Stretched pure-fluid mesh (no PorosityField, StructuredBoundaryPlugin).
    {
        let gas = ThermallyPerfectGas::air();
        let r_gas = gas.r_gas();
        let init_fn = move |x: Vec3| -> ConsVar {
            let g = ThermallyPerfectGas::air();
            let p = 98_000.0 + 1_000.0 * (1.0 - x[0] / lx);
            let t = 380.0 + 120.0 * (x[1] / r_hi) + 30.0 * (TAU * x[0] / lx).sin();
            let rho = p / (g.r_gas() * t);
            let ux = 42.0 + 12.0 * (1.0 - (x[1] / r_hi).powi(2));
            let ur = 5.0 * (x[1] / r_hi) * (TAU * x[0] / lx).cos();
            g.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t))
        };

        let build_app = |use_mpi: bool| -> App {
            let bcs = make_nonperiodic_bcs(r_gas);
            let mesh_plugin = UniformMeshPlugin::new(stretched_cfg.clone())
                .with_halo_topology(HaloTopology::Full26)
                .with_halo_periodicity(HaloPeriodicity::on([false, false, false]));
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
            app.add_plugins(ThermallyPerfectGasPlugin::air())
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(cfd_boundary::StructuredBoundaryPlugin::<UniformMesh>::new(
                    bcs,
                ))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.25,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(cfd_solver::FluxPlugin::<UniformMesh>::hllc())
                .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                    AxisymViscousConfig::pure_fluid(0.25),
                ));
            app.add_resource(Viscosity::Sutherland);
            app.add_resource(Prandtl(0.71));
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..(3 * 4) {
            mpi_app.run();
            ser_app.run();
        }
        compare_mpi_vs_serial(
            comm,
            "axisym_corner_ghost_nonperiodic_pure_fluid_stretched",
            &stretched_cfg,
            &mpi_app,
            &ser_app,
            1e-12,
            1e-13,
        );
    }
}

#[test]
fn mpi_axisym_porous_invariance() {
    let comm = CommHandle::new();
    run_axisym_freestream_mpi(&comm);
    run_axisym_porous_diffusion_and_source_mpi(&comm, ViscousPorosityScaling::InterfaceAware);
    run_axisym_porous_diffusion_and_source_mpi(&comm, ViscousPorosityScaling::FaceEps);
    run_axisym_poiseuille_and_fourier_mpi(&comm);
    run_axisym_tp_viscous_porous_mpi(&comm, ViscousPorosityScaling::InterfaceAware);
    run_axisym_tp_viscous_porous_mpi(&comm, ViscousPorosityScaling::FaceEps);
    run_axisym_tp_viscous_pure_fluid_solid_mask_mpi(&comm);
    run_axisym_tp_viscous_isothermal_ibm_mpi(&comm);
    run_axisym_interface_closure_mpi(&comm);
    run_axisym_corner_ghost_bcs_nonperiodic_2x2_mpi(&comm);
    run_axisym_lts_stretched_periodic_exact_mpi(&comm);
    run_axisym_lts_stretched_porous_steady_state_mpi(&comm);
    run_axisym_lts_impermeable_limit_mpi(&comm);
    run_axisym_lts_clamp_porous_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
