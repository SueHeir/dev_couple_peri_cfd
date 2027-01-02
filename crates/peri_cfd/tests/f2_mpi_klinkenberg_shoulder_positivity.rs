#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI verification tests for:
//! 1. [`KlinkenbergSlip`] and [`PermeabilityLaw::Klinkenberg`] with `C¹`-smooth
//!    transitional solid-fraction ramp across a low-pressure (`p02 = 334 Pa`,
//!    `p_inf = 1.01 Pa`, `p_init = 16.5 Pa`) axisymmetric porous–fluid shoulder
//!    with >100× Klinkenberg slip jump.
//! 2. [`PorousPositivityPlugin`] / [`porous_positivity_pre_update_system`] and
//!    positivity-preserving MUSCL face reconstruction under `1×1×1`, `2×1×1`,
//!    and `2×2×1` MPI decompositions cutting directly across the shoulder.
//! 3. Exact serial-vs-MPI invariance across `DragIntegration::CellExactPointImplicit`,
//!    `DragIntegration::PointImplicit`, and `DragIntegration::Explicit` (with
//!    deposited `PointImplicitDragPrecondPlugin::from_deposited()`), including
//!    rotated anisotropic Klinkenberg permeability tensors.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_klinkenberg_shoulder_positivity`

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloTopology,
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

#[allow(clippy::too_many_arguments)]
fn make_axisym_porous_plug_points(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    x_lo: f64,
    x_hi: f64,
    r_hi: f64,
    phi_bulk: f64,
) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let v_cell = dx * dy * lz;
    let mut pts = Vec::new();
    for j in 0..ny {
        let yc = (j as f64 + 0.5) * dy;
        if yc > r_hi {
            continue;
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= x_lo && xc <= x_hi {
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [xc, yc, 0.5 * lz],
                    vel: [0.0; 3],
                    volume: phi_bulk * v_cell,
                });
            }
        }
    }
    pts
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

fn check_local_positivity(app: &App) -> usize {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let mut n_bad = 0usize;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let u_intr = state.u[c] * (1.0 / por.eps[c]);
        let rho = u_intr.rho;
        let e_int = if rho > 0.0 && rho.is_finite() {
            u_intr.rho_e - u_intr.kinetic_energy()
        } else {
            f64::NEG_INFINITY
        };
        let p = if rho > 0.0 && e_int > 0.0 && u_intr.rho_e.is_finite() {
            eos.pressure(&u_intr)
        } else {
            f64::NEG_INFINITY
        };
        if !(rho > 0.0 && e_int > 0.0 && p > 0.0 && rho.is_finite() && p.is_finite()) {
            n_bad += 1;
        }
    }
    n_bad
}

#[allow(clippy::too_many_arguments)]
fn build_shoulder_app(
    mesh_cfg: UniformMeshConfig,
    all_pts: &[PeriPoint],
    law: PermeabilityLaw,
    integration: DragIntegration,
    use_viscous: bool,
    use_drag_precond: bool,
    balanced: bool,
    use_mpi: bool,
    rank: usize,
    size: usize,
) -> App {
    let p02 = 334.0;
    let p_inf = 1.01;
    let p_init = 16.5;
    let t0 = 300.0;

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p02, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_inf });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, PressureOutlet { p: p_inf });
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        let rho = p_init / (R_GAS * t0);
        eos.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p_init, t0))
    };

    let mut app = App::new();
    if use_mpi {
        app.add_plugins(CommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg.clone()).with_halo_topology(HaloTopology::Full26),
            );
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg.clone()).with_halo_topology(HaloTopology::Full26),
            );
    }

    app.add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins({
            let plugin = VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada);
            if balanced { plugin.with_drag_balanced_faces() } else { plugin }
        });

    if use_viscous {
        app.add_resource(Viscosity::Sutherland)
            .add_resource(Prandtl::AIR)
            .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                AxisymViscousConfig {
                    cfl: 0.4,
                    scaling: Some(ViscousPorosityScaling::InterfaceAware),
                    ..Default::default()
                },
            ));
    }

    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        integration,
        ..Default::default()
    };

    let local_pts: Vec<PeriPoint> = if use_mpi {
        all_pts
            .iter()
            .enumerate()
            .filter(|(i, _)| i % size == rank)
            .map(|(_, p)| *p)
            .collect()
    } else {
        all_pts.to_vec()
    };

    app.add_resource(mesh_cfg.clone());
    app.add_plugins(DarcyForchheimerPlugin::uniform(drag_cfg, law));
    app.add_resource(PeriPointSet { points: local_pts });

    if use_drag_precond {
        app.add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
    }
    app.add_plugins(PorousPositivityPlugin::<UniformMesh>::default());

    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_setup_system(
        deposit_points_system,
        grass_app::ScheduleSetupSet::PostSetup,
    );

    app.prepare();

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(c) {
                st.u[c] = st.u[c] * por.eps[c];
            }
        }
    }

    app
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
        "rank {}/{}: {label} dt_rel={global_dt_rel:.3e} > {dt_tol:.1e} (mpi={mpi_dt:.12e}, ser={ser_dt:.12e})",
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
                let cm = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let cs = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                let diff = max_cons_rel_diff(mpi_st.u[cm], ser_st.u[cs]);
                if diff > local_max_diff {
                    local_max_diff = diff;
                }
            }
        }
    }
    let global_max_diff = comm.all_reduce_max(local_max_diff);
    assert!(
        global_max_diff <= state_tol,
        "rank {}/{}: {label} MPI vs serial max_rel_diff={global_max_diff:.3e} > {state_tol:.1e}",
        comm.rank(),
        comm.size()
    );
}

#[test]
fn mpi_klinkenberg_shoulder_positivity_and_serial_invariance() {
    let comm = CommHandle::new();
    let rank = comm.rank();
    let size = comm.size();

    let nx = 24;
    let ny = 16;
    let lx = 0.08;
    let ly = 0.06;
    let lz = 0.01;
    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let all_pts = make_axisym_porous_plug_points(nx, ny, lx, ly, lz, 0.02, 0.06, 0.025, 0.15);
    let slip = KlinkenbergSlip::with_solid_fraction_ramp(200.0, 0.02, 0.12);

    let iso_law = PermeabilityLaw::Constant {
        permeability: 1.0e-10,
        forchheimer: 0.0,
    }
    .with_klinkenberg(slip);

    let rot = PrincipalRotation::from_axis_angle([0.0, 0.0, 1.0], 0.35);
    let rot_aniso_law =
        PermeabilityLaw::anisotropic_constant_rotated([1.0e-10, 2.5e-10, 1.5e-10], [0.0; 3], rot)
            .with_klinkenberg(slip);

    // 1. Machine-exact (< 1e-12) MPI-vs-serial invariance on inviscid porous
    //    shoulder across all three DragIntegration modes + rotated anisotropic
    //    Klinkenberg slip + PorousPositivityPlugin.
    // 2. Full axisymmetric viscous porous shoulder (`AxisymPorousPlugin` +
    //    `HaloTopology::Full26`), where physical-boundary X-cut corner ghosts
    //    are 1 stage lagged by O(dt * dU/dt) (~1e-4, matching mpi_axisym_porous).
    let cases = [
        (
            "inviscid_cellexact_klinkenberg_iso",
            iso_law.clone(),
            DragIntegration::CellExactPointImplicit,
            false,
            false,
            1e-12,
            1e-12,
        ),
        (
            "inviscid_point_implicit_klinkenberg_iso",
            iso_law.clone(),
            DragIntegration::PointImplicit,
            false,
            false,
            1e-12,
            1e-12,
        ),
        (
            "inviscid_explicit_precond_klinkenberg_rot_aniso",
            rot_aniso_law.clone(),
            DragIntegration::Explicit,
            false,
            true,
            1e-12,
            1e-12,
        ),
        (
            "axisym_viscous_cellexact_klinkenberg_iso",
            iso_law,
            DragIntegration::CellExactPointImplicit,
            true,
            false,
            1e-3,
            1e-6,
        ),
    ];

    for (case, balanced) in cases.into_iter().flat_map(|case| [(case.clone(), false), (case, true)]) {
        let (label, law, integration, use_viscous, use_precond, state_tol, dt_tol) = case;
        let label = &format!("{label}, balanced {balanced}");
        let mut mpi_app = build_shoulder_app(
            mesh_cfg.clone(),
            &all_pts,
            law.clone(),
            integration,
            use_viscous,
            use_precond,
            balanced,
            true,
            rank as usize,
            size as usize,
        );
        let mut ser_app = build_shoulder_app(
            mesh_cfg.clone(),
            &all_pts,
            law,
            integration,
            use_viscous,
            use_precond,
            balanced,
            false,
            0,
            1,
        );

        for step in 0..10 {
            for stage in 0..3 {
                mpi_app.run();
                ser_app.run();
                let bad_local = check_local_positivity(&mpi_app) as f64;
                let bad_global = comm.all_reduce_max(bad_local);
                assert_eq!(
                    bad_global, 0.0,
                    "rank {rank}/{size}: [{label}] MPI positivity failure at step={step} stage={stage}"
                );
                assert_eq!(
                    check_local_positivity(&ser_app),
                    0,
                    "[{label}] serial positivity failure at step={step} stage={stage}"
                );
            }
        }

        compare_mpi_vs_serial(&comm, label, &mesh_cfg, &mpi_app, &ser_app, state_tol, dt_tol);
    }
    grass_mpi::finalize_mpi();
}
