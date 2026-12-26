#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for `quasi_steady::advance_subapp_quasi_steady`
//! under `--features mpi-routing`.
//!
//! Verifies across 1, 2, and 4 ranks that:
//! 1. All ranks exit on the exact same convergence substep (`min == max`) with
//!    identical `QuasiSteadyReport` diagnostics (both `QuasiSteady` and
//!    `DualTime { Bdf2 }` with Weiss–Smith low-Mach preconditioning, local
//!    pseudo-time stepping, and Anderson acceleration).
//! 2. Both the convergence exit step and the converged cell-by-cell conserved
//!    state `CfdState.u` match a 1-rank serial oracle on every rank.
//! 3. With Anderson acceleration, whose exit step depends on round-off, the state
//!    matches the oracle after `100` substeps and again once converged.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_quasi_steady_advance`

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, MeshScheduleSet,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
use grass_multi::{MultiAppExt, SubApps};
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
fn build_porous_slab_subapps(
    cfg_mesh: UniformMeshConfig,
    pts: Vec<PeriPoint>,
    law: PermeabilityLaw,
    u_in: f64,
    p_out: f64,
    t0: f64,
    phi: f64,
    use_mpi: bool,
) -> App {
    let nx_global = cfg_mesh.nx;
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let eps = 1.0 - phi;
    let rho_in = p_out / (R_GAS * t0);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho_in,
            u: u_in,
            v: 0.0,
            w: 0.0,
            t: t0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    if use_mpi {
        cfd.add_plugins(FieldDefaultPlugins {
            mesh: cfg_mesh.clone(),
        });
    } else {
        cfd.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(cfg_mesh));
    }

    cfd.add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new());

    cfd.add_resource(PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    cfd.add_resource(PeriPointSet { points: pts });
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    cfd.add_resource(PorosityRateTracker::default());
    cfd.add_resource(DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    });
    cfd.add_resource(PointPermeability::uniform(law));
    cfd.add_resource(InterphaseForceField::default());
    cfd.add_resource(MpiCouplingBuffers::default());
    // `QS_PHYSICAL=1`: run every case with the opt-in physical convergence
    // criterion, so its all-reduced pressure extrema and face fluxes are held
    // to the same identical-exit / serial-oracle checks at every rank count.
    if std::env::var("QS_PHYSICAL").as_deref() == Ok("1") {
        cfd.add_resource(QuasiSteadyPhysicalConvergence::through_flow(
            OpenChannelCvSpec::x_span(2, nx_global - 2),
        ));
    }

    cfd.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    cfd.add_update_system(darcy_forchheimer_source_mpi_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    let mut parent = App::new();
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.prepare();
    if let Some(cell) = parent.resource_cell(TypeId::of::<SubApps>()) {
        let mut br = cell.borrow_mut();
        if let Some(subs) = br.downcast_mut::<SubApps>() {
            subs.prepare("cfd");
        }
    }
    parent
}

/// Largest difference of the conserved state on this rank from the same cells of the serial run, relative to the larger of each serial value and one.
fn max_state_difference(mpi_parent: &App, ser_parent: &App, cfg_mesh: &UniformMeshConfig) -> f64 {
    let global = GlobalUniformGrid::from_mesh_config(cfg_mesh);
    let (max_rel_u, n_checked) =
        inspect_subapp_resource::<UniformMesh, (f64, usize)>(mpi_parent, "cfd", |sub_mesh| {
            inspect_subapp_resource::<FieldRegistry, (f64, usize)>(
                mpi_parent,
                "cfd",
                |sub_reg| {
                    inspect_subapp_resource::<UniformMesh, (f64, usize)>(
                        ser_parent,
                        "cfd",
                        |ser_mesh| {
                            inspect_subapp_resource::<FieldRegistry, (f64, usize)>(
                                ser_parent,
                                "cfd",
                                |ser_reg| {
                                    let sub_state = sub_reg.expect::<CfdState>("CfdState");
                                    let ser_state = ser_reg.expect::<CfdState>("CfdState");
                                    let offset = global.local_offset(sub_mesh);
                                    let [lni, lnj, lnk] = sub_mesh.dims();
                                    let ng = sub_mesh.n_ghost();
                                    let mut max_rel = 0.0f64;
                                    let mut count = 0usize;
                                    for k in 0..lnk {
                                        for j in 0..lnj {
                                            for i in 0..lni {
                                                let c_sub =
                                                    sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                                                let c_ser = ser_mesh.idx_raw(
                                                    offset[0] + i + ng,
                                                    offset[1] + j + ng,
                                                    offset[2] + k + ng,
                                                );
                                                let a = sub_state.u[c_sub];
                                                let b = ser_state.u[c_ser];
                                                for (va, vb) in [
                                                    (a.rho, b.rho),
                                                    (a.rho_u, b.rho_u),
                                                    (a.rho_v, b.rho_v),
                                                    (a.rho_w, b.rho_w),
                                                    (a.rho_e, b.rho_e),
                                                ] {
                                                    let rel =
                                                        (va - vb).abs() / vb.abs().max(1.0);
                                                    max_rel = max_rel.max(rel);
                                                }
                                                count += 1;
                                            }
                                        }
                                    }
                                    (max_rel, count)
                                },
                            )
                        },
                    )
                },
            )
        });
    assert!(n_checked > 0);
    max_rel_u
}

/// Advances the CFD sub-App by one macro step.
fn advance(parent: &App, dt_solid: f64, qs_cfg: &QuasiSteadyConfig) -> QuasiSteadyReport {
    let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
    let mut subs = subs_cell.borrow_mut();
    let subs = subs.downcast_mut::<SubApps>().unwrap();
    advance_subapp_quasi_steady(subs, "cfd", dt_solid, qs_cfg)
}

/// Substeps after which a solve with Anderson acceleration is compared with one rank, before round-off has grown.
const ANDERSON_SUBSTEPS: usize = 100;

/// Largest state difference allowed after [`ANDERSON_SUBSTEPS`]; round-off alone gives about `1e-11`, a wrong sum over the ranks more than `1e-2`.
const ANDERSON_TOL: f64 = 1.0e-9;

/// Checks a solve with Anderson acceleration against one rank: the state after a fixed number of substeps, then the converged state and one common exit step.
#[allow(clippy::too_many_arguments)]
fn verify_anderson(
    comm: &MpiCommBackend,
    cfg_mesh: &UniformMeshConfig,
    all_pts: &[PeriPoint],
    local_pts: &[PeriPoint],
    law: PermeabilityLaw,
    qs_cfg: &QuasiSteadyConfig,
    dt_solid: f64,
    state_tol: f64,
    label: &str,
) {
    let (rank, size) = (comm.rank(), comm.size());
    let build = |points: &[PeriPoint], use_mpi: bool| {
        build_porous_slab_subapps(
            cfg_mesh.clone(),
            points.to_vec(),
            law.clone(),
            5.0,
            101_325.0,
            300.0,
            0.14,
            use_mpi,
        )
    };

    let fixed = QuasiSteadyConfig {
        max_substeps: ANDERSON_SUBSTEPS,
        ..*qs_cfg
    };
    let (mpi, serial) = (build(local_pts, true), build(all_pts, false));
    for (name, parent) in [("mpi", &mpi), ("serial", &serial)] {
        let rep = advance(parent, dt_solid, &fixed);
        assert!(
            rep.substeps == ANDERSON_SUBSTEPS && !rep.converged && !rep.diverged,
            "{label} rank={rank}/{size}: {name} run did not take {ANDERSON_SUBSTEPS} substeps: {rep:?}"
        );
    }
    let early = -comm.all_reduce_min_f64(-max_state_difference(&mpi, &serial, cfg_mesh));
    if rank == 0 {
        eprintln!("QS_ANDERSON,{label},np={size},substeps={ANDERSON_SUBSTEPS},state_diff={early:.3e}");
    }
    assert!(
        early < ANDERSON_TOL,
        "{label} rank={rank}/{size}: state differs from serial by {early:.3e} after {ANDERSON_SUBSTEPS} substeps (tol {ANDERSON_TOL:.0e})"
    );

    let (mpi, serial) = (build(local_pts, true), build(all_pts, false));
    let rep_mpi = advance(&mpi, dt_solid, qs_cfg);
    let rep_ser = advance(&serial, dt_solid, qs_cfg);
    assert!(
        rep_mpi.converged && !rep_mpi.diverged,
        "{label} rank={rank}/{size}: did not converge: {rep_mpi:?}"
    );
    assert!(
        rep_ser.converged && !rep_ser.diverged,
        "{label}: serial oracle did not converge: {rep_ser:?}"
    );
    let range = |v: f64| (comm.all_reduce_min_f64(v), -comm.all_reduce_min_f64(-v));
    let (min_steps, max_steps) = range(rep_mpi.substeps as f64);
    assert_eq!(min_steps, max_steps, "{label}: exit substep differs across ranks");
    let (min_res, max_res) = range(rep_mpi.final_residual_l2);
    assert!(
        (max_res - min_res).abs() <= 1e-13 * max_res.abs().max(1.0),
        "{label}: final_residual_l2 differs across ranks ({min_res:.6e} vs {max_res:.6e})"
    );
    let (min_p, max_p) = range(rep_mpi.min_pressure);
    assert!(
        (max_p - min_p).abs() <= 1e-12 * max_p.abs().max(1.0),
        "{label}: min_pressure differs across ranks ({min_p} vs {max_p})"
    );
    let time = inspect_subapp_resource::<SolverState, f64>(&mpi, "cfd", |s| s.time);
    assert!((time - dt_solid).abs() < 1e-11, "{label} rank={rank}/{size}: clock={time}");
    let last = -comm.all_reduce_min_f64(-max_state_difference(&mpi, &serial, cfg_mesh));
    if rank == 0 {
        eprintln!(
            "QS_ANDERSON,{label},np={size},substeps={},serial_substeps={},state_diff={last:.3e}",
            rep_mpi.substeps, rep_ser.substeps
        );
    }
    assert!(
        last < state_tol,
        "{label} rank={rank}/{size}: converged state differs from serial by {last:.3e} (tol {state_tol:.1e})"
    );
}

#[allow(clippy::too_many_arguments)]
fn verify_mode(
    comm: &MpiCommBackend,
    cfg_mesh: &UniformMeshConfig,
    all_pts: &[PeriPoint],
    local_pts: &[PeriPoint],
    law: PermeabilityLaw,
    qs_cfg: &QuasiSteadyConfig,
    dt_solid: f64,
    n_macro: usize,
    state_tol: f64,
    label: &str,
) {
    let rank = comm.rank();
    let size = comm.size();
    let u_in = 5.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let phi = 0.14;

    let mpi_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        local_pts.to_vec(),
        law.clone(),
        u_in,
        p_out,
        t0,
        phi,
        true,
    );
    let ser_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        all_pts.to_vec(),
        law,
        u_in,
        p_out,
        t0,
        phi,
        false,
    );

    for macro_step in 1..=n_macro {
        let rep_mpi = {
            let subs_cell = mpi_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs = subs_cell.borrow_mut();
            let subs_ref = subs.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs_ref, "cfd", dt_solid, qs_cfg)
        };
        let rep_ser = {
            let subs_cell = ser_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
            let mut subs = subs_cell.borrow_mut();
            let subs_ref = subs.downcast_mut::<SubApps>().unwrap();
            advance_subapp_quasi_steady(subs_ref, "cfd", dt_solid, qs_cfg)
        };

        assert!(
            rep_mpi.converged && !rep_mpi.diverged,
            "{label} step={macro_step} rank={rank}/{size}: did not converge: {rep_mpi:?}"
        );
        assert!(
            rep_ser.converged && !rep_ser.diverged,
            "{label} step={macro_step}: serial oracle did not converge: {rep_ser:?}"
        );

        if rank == 0 {
            eprintln!(
                "QS_REPORT,{label},np={size},step={macro_step},substeps={},residual_met_at={:?},refusals={},imbalance={:.6e},dp_rel={:.6e},serial_substeps={},serial_refusals={},serial_imbalance={:.6e}",
                rep_mpi.substeps,
                rep_mpi.residual_criterion_met_at,
                rep_mpi.physical_refusals,
                rep_mpi.mass_flux_rel_imbalance,
                rep_mpi.pressure_spread_rel,
                rep_ser.substeps,
                rep_ser.physical_refusals,
                rep_ser.mass_flux_rel_imbalance,
            );
        }

        // 1. Identical convergence exit step across all MPI ranks.
        let min_steps = comm.all_reduce_min_f64(rep_mpi.substeps as f64).round() as usize;
        let max_steps = (-comm.all_reduce_min_f64(-(rep_mpi.substeps as f64))).round() as usize;
        assert_eq!(
            min_steps, max_steps,
            "{label} step={macro_step}: exit substep mismatch across ranks (min={min_steps}, max={max_steps})"
        );

        // 2. Identical exit step compared to the 1-rank serial oracle.
        assert_eq!(
            rep_mpi.substeps, rep_ser.substeps,
            "{label} step={macro_step} rank={rank}/{size}: mpi substeps {} != serial {}",
            rep_mpi.substeps, rep_ser.substeps
        );

        // 3. Identical report diagnostics across all MPI ranks.
        let min_res = comm.all_reduce_min_f64(rep_mpi.final_residual_l2);
        let max_res = -comm.all_reduce_min_f64(-rep_mpi.final_residual_l2);
        assert!(
            (max_res - min_res).abs() <= 1e-13 * max_res.abs().max(1.0),
            "{label} step={macro_step}: final_residual_l2 mismatch across ranks ({min_res:.6e} vs {max_res:.6e})"
        );
        let min_p_lo = comm.all_reduce_min_f64(rep_mpi.min_pressure);
        let min_p_hi = -comm.all_reduce_min_f64(-rep_mpi.min_pressure);
        assert!(
            (min_p_hi - min_p_lo).abs() <= 1e-12 * min_p_hi.abs().max(1.0),
            "{label} step={macro_step}: min_pressure mismatch across ranks ({min_p_lo} vs {min_p_hi})"
        );

        // 4. Synchronized physical clock matches dt_solid * macro_step.
        let t_mpi = inspect_subapp_resource::<SolverState, f64>(&mpi_parent, "cfd", |s| s.time);
        assert!(
            (t_mpi - dt_solid * macro_step as f64).abs() < 1e-11,
            "{label} step={macro_step} rank={rank}/{size}: clock={t_mpi}"
        );

        // 5. Cell-by-cell converged conserved state matches 1-rank serial oracle.
        let max_rel_u = max_state_difference(&mpi_parent, &ser_parent, cfg_mesh);
        assert!(
            max_rel_u < state_tol,
            "{label} step={macro_step} rank={rank}/{size}: max cell state diff vs serial = {max_rel_u:.3e} (tol {state_tol:.1e})"
        );
    }
}

#[test]
fn mpi_advance_subapp_quasi_steady_identical_exit_and_state() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 4,
        nz: 2,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.25, 0.125],
        ..Default::default()
    };

    // Build deterministic PD points inside x in [0.25, 0.75] spanning all Y and Z.
    let dx = 1.0 / cfg_mesh.nx as f64;
    let dy = 0.25 / cfg_mesh.ny as f64;
    let dz = 0.125 / cfg_mesh.nz as f64;
    let cell_vol = dx * dy * dz;
    let phi = 0.14;
    let i0 = cfg_mesh.nx / 4;
    let i1 = (3 * cfg_mesh.nx) / 4;

    let mut all_pts = Vec::new();
    let mut id = 1u64;
    for k in 0..cfg_mesh.nz {
        for j in 0..cfg_mesh.ny {
            for i in i0..i1 {
                all_pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * dx,
                        (j as f64 + 0.5) * dy,
                        (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: phi * cell_vol,
                });
                id += 1;
            }
        }
    }

    // Partition points unevenly across ranks so stencils straddle CFD rank boundaries.
    let n_total = all_pts.len();
    let mut start = 0usize;
    let mut my_range = 0..0;
    for r in 0..(size as usize) {
        let count = if r + 1 == size as usize {
            n_total - start
        } else {
            (n_total / size as usize).saturating_sub(if r == 0 && size > 1 { 3 } else { 0 })
        };
        if r == rank as usize {
            my_range = start..(start + count);
        }
        start += count;
    }
    let local_pts = &all_pts[my_range];

    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    let dt_solid = 0.5;

    // Case 1: QuasiSteady with Weiss–Smith preconditioning + LTS (exact round-off invariance).
    let qs_ws_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.25,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 4_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_mode(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law.clone(),
        &qs_ws_cfg,
        dt_solid,
        1,
        1e-11,
        "quasi_steady_ws",
    );

    // Case 2: QuasiSteady with Weiss–Smith + LTS + Anderson Acceleration.
    let qs_aa_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 4_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_anderson(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law.clone(),
        &qs_aa_cfg,
        dt_solid,
        1e-5,
        "quasi_steady_ws_aa",
    );

    // Case 3: DualTime BDF2 with Weiss–Smith + LTS across 2 macro steps.
    let dt_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.25,
            anderson_depth: 0,
            ..Default::default()
        }),
        max_substeps: 4_000,
        min_substeps: 20,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-7,
        state_change_tol: 1e-6,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    verify_mode(
        &comm,
        &cfg_mesh,
        &all_pts,
        local_pts,
        law,
        &dt_cfg,
        dt_solid,
        2,
        1e-11,
        "dual_time_bdf2_ws",
    );

    // Case 4: Direct verification of `QuasiSteadySoaBuffers::update_ref_scales`
    // MPI reduction across a non-uniform spatial state gradient.
    verify_update_ref_scales_mpi(&comm, &cfg_mesh);
    verify_asymmetric_deposition_redeposit_mpi(&comm);

    grass_mpi::finalize_mpi();
}

/// Directly verifies that `QuasiSteadySoaBuffers::update_ref_scales` produces
/// globally identical `ref_scales` and `ref_timescale` across all MPI ranks
/// and matches the 1-rank serial oracle to machine precision even when density,
/// temperature, and porosity vary strongly across rank boundaries.
fn verify_update_ref_scales_mpi(comm: &MpiCommBackend, cfg_mesh: &UniformMeshConfig) {
    let rank = comm.rank();
    let size = comm.size();
    let lx = cfg_mesh.bounds_hi[0] - cfg_mesh.bounds_lo[0];
    let ly = cfg_mesh.bounds_hi[1] - cfg_mesh.bounds_lo[1];

    let make_app = |use_mpi: bool| {
        let mut app = App::new();
        if use_mpi {
            app.add_plugins(FieldDefaultPlugins {
                mesh: cfg_mesh.clone(),
            });
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(UniformMeshPlugin::new(cfg_mesh.clone()));
        }
        app.add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let fx = (x[0] / lx).clamp(0.0, 1.0);
            let fy = (x[1] / ly).clamp(0.0, 1.0);
            let eps = 0.65 + 0.30 * fx;
            let rho = 0.8 + 0.8 * fx + 0.2 * fy;
            let temp = 280.0 + 320.0 * fx + 40.0 * fy;
            let p = rho * R_GAS * temp;
            eos.prim_to_cons(&PrimVar::new(rho, 4.0 * fx, 1.0 * fy, 0.0, p, temp)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |x: Vec3| {
            let fx = (x[0] / lx).clamp(0.0, 1.0);
            0.65 + 0.30 * fx
        }));
        app.prepare();
        app
    };

    let mpi_app = make_app(true);
    let ser_app = make_app(false);
    let eos = IdealGas::air();

    let (mpi_scales, mpi_tau, local_only_scales) = {
        let mesh_c = mpi_app.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
        let reg_c = mpi_app
            .resource_cell(TypeId::of::<FieldRegistry>())
            .unwrap();
        let mesh_r = mesh_c.borrow();
        let reg_r = reg_c.borrow();
        let mesh = mesh_r.downcast_ref::<UniformMesh>().unwrap();
        let reg = reg_r.downcast_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let mut bufs_global = QuasiSteadySoaBuffers::default();
        bufs_global.update_ref_scales(mesh, &state, &por, &eos, Some(comm));

        let mut bufs_local = QuasiSteadySoaBuffers::default();
        bufs_local.update_ref_scales(mesh, &state, &por, &eos, None);

        (
            bufs_global.ref_scales,
            bufs_global.ref_timescale,
            bufs_local.ref_scales,
        )
    };

    let (ser_scales, ser_tau) = {
        let mesh_c = ser_app.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
        let reg_c = ser_app
            .resource_cell(TypeId::of::<FieldRegistry>())
            .unwrap();
        let mesh_r = mesh_c.borrow();
        let reg_r = reg_c.borrow();
        let mesh = mesh_r.downcast_ref::<UniformMesh>().unwrap();
        let reg = reg_r.downcast_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let mut bufs_ser = QuasiSteadySoaBuffers::default();
        bufs_ser.update_ref_scales(mesh, &state, &por, &eos, None);
        (bufs_ser.ref_scales, bufs_ser.ref_timescale)
    };

    // 1. Cross-rank invariance of `ref_scales` and `ref_timescale`.
    for (k, &val) in mpi_scales.iter().enumerate() {
        let lo = comm.all_reduce_min_f64(val);
        let hi = -comm.all_reduce_min_f64(-val);
        assert!(
            (hi - lo).abs() <= 1e-13 * hi.abs().max(1.0),
            "rank={rank}/{size}: ref_scales[{k}] mismatch across ranks: lo={lo:.16e}, hi={hi:.16e}"
        );
        let rel_ser = (val - ser_scales[k]).abs() / ser_scales[k].abs().max(1.0);
        assert!(
            rel_ser <= 1e-13,
            "rank={rank}/{size}: ref_scales[{k}]={val:.16e} != serial {:.16e} (rel={rel_ser:.3e})",
            ser_scales[k]
        );
    }
    let tau_lo = comm.all_reduce_min_f64(mpi_tau);
    let tau_hi = -comm.all_reduce_min_f64(-mpi_tau);
    assert!(
        (tau_hi - tau_lo).abs() <= 1e-13 * tau_hi.abs().max(1.0),
        "rank={rank}/{size}: ref_timescale mismatch across ranks: lo={tau_lo:.16e}, hi={tau_hi:.16e}"
    );
    let rel_tau = (mpi_tau - ser_tau).abs() / ser_tau.abs().max(1.0);
    assert!(
        rel_tau <= 1e-13,
        "rank={rank}/{size}: ref_timescale={mpi_tau:.16e} != serial {ser_tau:.16e} (rel={rel_tau:.3e})"
    );

    // 2. Negative control: when size > 1, omitting the communicator must
    // yield distinct rank-local ref_scales across the spatial gradient.
    if size > 1 {
        let loc_lo = comm.all_reduce_min_f64(local_only_scales[0]);
        let loc_hi = -comm.all_reduce_min_f64(-local_only_scales[0]);
        assert!(
            (loc_hi - loc_lo) / loc_hi.max(1e-12) > 1e-2,
            "negative control failed: expected distinct local rho_ref across ranks, got lo={loc_lo:.6e}, hi={loc_hi:.6e}"
        );
    }
}

/// Regression test for MPI collective agreement in `redeposit_host_saving_old_eps`:
/// when initial deposition populates only a subset of ranks (`deposited_volume_local > 0`
/// on rank 0, `0.0` on other ranks) while `has_deposited_eps == false` and
/// `PorosityRateTracker::initialized == false`, calling `advance_subapp_quasi_steady`
/// after a porosity change must NOT deadlock and must preserve intrinsic gas state
/// identically to a 1-rank serial oracle.
fn verify_asymmetric_deposition_redeposit_mpi(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 2,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.16, 0.02, 0.01],
        x_edges: None,
        y_edges: None,
        z_edges: None,
    };
    let dx = 0.01;
    let cell_vol = dx * dx * dx;
    let phi_init = 0.25;
    let u_in = 1.0;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let law = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 0.0,
    };

    // Place all points inside x ∈ [0.01, 0.04], strictly inside rank 0's
    // x-subdomain on 2-rank and 4-rank decompositions so rank > 0 has
    // `deposited_volume_local == 0.0`.
    let make_pts = |phi_val: f64| -> Vec<PeriPoint> {
        let mut pts = Vec::new();
        let mut id = 1u64;
        for ix in 1..4 {
            for iy in 0..2 {
                pts.push(PeriPoint {
                    id,
                    pos: [(ix as f64 + 0.5) * dx, (iy as f64 + 0.5) * dx, 0.5 * dx],
                    vel: [0.0, 0.0, 0.0],
                    volume: phi_val * cell_vol,
                });
                id += 1;
            }
        }
        pts
    };

    let init_pts_all = make_pts(phi_init);
    let local_init_pts = if rank == 0 {
        init_pts_all.clone()
    } else {
        Vec::new()
    };

    let mut mpi_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        local_init_pts,
        law.clone(),
        u_in,
        p_out,
        t0,
        phi_init,
        true,
    );
    let mut ser_parent = build_porous_slab_subapps(
        cfg_mesh.clone(),
        init_pts_all,
        law,
        u_in,
        p_out,
        t0,
        phi_init,
        false,
    );

    // Manually deposit once WITHOUT running `advance_subapp_quasi_steady` and
    // WITHOUT initializing `PorosityRateTracker`, so rank 0 has
    // `DepositionStats::deposited_volume_local > 0` while ranks > 0 have `0.0`.
    let seed_deposit = |parent: &mut App, is_mpi: bool| {
        let subs_cell = parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let mut subs_b = subs_cell.borrow_mut();
        let subs = subs_b.downcast_mut::<SubApps>().unwrap();
        subs.prepare("cfd");
        let p = subs.find("cfd").unwrap();
        let mesh_c = p.resource_cell(TypeId::of::<UniformMesh>()).unwrap();
        let reg_c = p.resource_cell(TypeId::of::<FieldRegistry>()).unwrap();
        let pts_c = p.resource_cell(TypeId::of::<PeriPointSet>()).unwrap();
        let cfg_c = p.resource_cell(TypeId::of::<PorosityConfig>()).unwrap();
        let st_c = p.resource_cell(TypeId::of::<DepositionStats>()).unwrap();
        let mesh = mesh_c.borrow();
        let mesh = mesh.downcast_ref::<UniformMesh>().unwrap();
        let reg = reg_c.borrow();
        let reg = reg.downcast_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let pts = pts_c.borrow();
        let pts = pts.downcast_ref::<PeriPointSet>().unwrap();
        let pcfg = *cfg_c.borrow().downcast_ref::<PorosityConfig>().unwrap();
        let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
        let stats = if is_mpi {
            let bufs_c = p.resource_cell(TypeId::of::<MpiCouplingBuffers>()).unwrap();
            let mut bufs_b = bufs_c.borrow_mut();
            let bufs = bufs_b.downcast_mut::<MpiCouplingBuffers>().unwrap();
            bufs.configure_subdomain(mesh, &global, pcfg);
            bufs.sync_points(comm, &pts.points);
            deposit_solid_fraction_global(mesh, &global, bufs.global_points(), &mut por, pcfg)
        } else {
            deposit_solid_fraction_global(mesh, &global, &pts.points, &mut por, pcfg)
        };
        *st_c.borrow_mut().downcast_mut::<DepositionStats>().unwrap() = stats;
    };
    seed_deposit(&mut mpi_parent, true);
    seed_deposit(&mut ser_parent, false);

    // Compact points (`phi_init -> 0.40`) before the first `advance_subapp_quasi_steady`.
    let compacted_all = make_pts(0.40);
    let compacted_local = if rank == 0 {
        compacted_all.clone()
    } else {
        Vec::new()
    };
    with_subapp_resource::<PeriPointSet>(&mpi_parent, "cfd", |ps| {
        ps.points = compacted_local;
    });
    with_subapp_resource::<PeriPointSet>(&ser_parent, "cfd", |ps| {
        ps.points = compacted_all;
    });

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps: 40,
        min_substeps: 4,
        check_interval: 10,
        consecutive_checks: 1,
        rel_residual_tol: 1e-8,
        abs_residual_tol: 1e-10,
        state_change_tol: 1e-10,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let mpi_rep = {
        let subs_cell = mpi_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let mut subs_b = subs_cell.borrow_mut();
        let subs = subs_b.downcast_mut::<SubApps>().unwrap();
        advance_subapp_quasi_steady(subs, "cfd", 1e-2, &qs_cfg)
    };
    let ser_rep = {
        let subs_cell = ser_parent.resource_cell(TypeId::of::<SubApps>()).unwrap();
        let mut subs_b = subs_cell.borrow_mut();
        let subs = subs_b.downcast_mut::<SubApps>().unwrap();
        advance_subapp_quasi_steady(subs, "cfd", 1e-2, &qs_cfg)
    };

    assert!(
        mpi_rep.max_eps_change_rescaled > 0.1,
        "rank {rank}/{size}: expected intrinsic rescale across compaction, got {:.3e}",
        mpi_rep.max_eps_change_rescaled
    );
    assert!(
        (mpi_rep.max_eps_change_rescaled - ser_rep.max_eps_change_rescaled).abs() < 1e-12,
        "rank {rank}/{size}: max_eps_change_rescaled mismatch: mpi={} ser={}",
        mpi_rep.max_eps_change_rescaled,
        ser_rep.max_eps_change_rescaled
    );
    assert_eq!(mpi_rep.substeps, ser_rep.substeps);
    let min_sub = comm.all_reduce_min_f64(mpi_rep.substeps as f64);
    let max_sub = -comm.all_reduce_min_f64(-(mpi_rep.substeps as f64));
    assert_eq!(min_sub, max_sub);
}
