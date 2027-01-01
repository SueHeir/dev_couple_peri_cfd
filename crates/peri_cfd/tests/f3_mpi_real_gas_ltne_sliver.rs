#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI invariance test for real-gas LTNE hardening:
//! - `EquilibriumAir` with tangent `c_v = (∂e/∂T)_ρ` in `PointImplicitLtnePlugin`,
//! - `HeatTransferCorrelation::WakaoKagueiRealGas` (`d_p = 30 μm`, real-gas
//!   `k_g(T, ρ, e) = μ(T) c_p(ρ, e) / Pr`), and
//! - cell-consistent deposited `CfdEnergySourceField::h_v` across moving
//!   low-`φ` `QuadraticBSpline` redeposit sliver cells.
//!
//! Runs on `1×1×1`, `2×1×1`, and `2×2×1` decompositions, comparing against a
//! 1-rank serial oracle for cell-by-cell conserved state `CfdState::u` and
//! deposited `CfdEnergySourceField::h_v` invariance, interphase energy-pair
//! conservation, positivity across ramped redeposition, and transverse
//! `y`-uniformity across rank cuts.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test -p peri_cfd --features mpi-routing --test f3_mpi_real_gas_ltne_sliver`

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, EquilibriumAir, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, EquilibriumAirPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    MeshScheduleSet, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::prelude::*;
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

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("f3_mpi_real_gas_ltne_sliver supports 1, 2, or 4 ranks; got {other}"),
    }
}

fn state_from_p_t_vel(eos: &dyn Eos, p: f64, t: f64, vel: [f64; 3]) -> (PrimVar, ConsVar) {
    let rho_ideal = p / (eos.r_gas() * t);
    let rho = eos.isothermal_wall_ghost_density(rho_ideal, p, t, t);
    let prim = PrimVar::new(rho, vel[0], vel[1], vel[2], p, t);
    let cons = eos.prim_to_cons(&prim);
    (prim, cons)
}

/// Largest difference of the components. Momenta are measured against `sqrt(ρ · ρE)`, of the
/// order of `ρ` times the speed of sound: the transverse momentum is zero but for the
/// round-off of the pressure, which has no scale of its own.
fn max_cons_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    let momentum = (b.rho * b.rho_e).sqrt();
    let comps = [
        (a.rho, b.rho, 1.0),
        (a.rho_u, b.rho_u, momentum),
        (a.rho_v, b.rho_v, momentum),
        (a.rho_w, b.rho_w, momentum),
        (a.rho_e, b.rho_e, 1.0),
    ];
    comps
        .into_iter()
        .map(|(va, vb, scale)| (va - vb).abs() / vb.abs().max(scale))
        .fold(0.0_f64, f64::max)
}

fn heat_pair_rel_error(app: &App) -> f64 {
    let q_pd = app
        .get_resource_ref::<InterphaseHeatTransfer>()
        .unwrap()
        .total_q_watts;
    let s_e = app
        .get_resource_ref::<CfdEnergySourceField>()
        .unwrap()
        .total_s_e_watts;
    (q_pd + s_e).abs() / q_pd.abs().max(1.0e-30)
}

fn partition_points_for_rank(
    all_pts: &[PeriPoint],
    all_temps: &[f64],
    rank: i32,
    size: i32,
) -> (Vec<PeriPoint>, Vec<usize>, Vec<f64>) {
    let mut pts = Vec::new();
    let mut idxs = Vec::new();
    let mut temps = Vec::new();
    for (k, (&p, &t)) in all_pts.iter().zip(all_temps.iter()).enumerate() {
        if (k as i32) % size == rank {
            pts.push(p);
            idxs.push(pts.len() - 1);
            temps.push(t);
        }
    }
    (pts, idxs, temps)
}

#[allow(clippy::too_many_arguments)]
fn build_real_gas_sliver_app(
    nx: usize,
    ny: usize,
    dx: f64,
    p_out: f64,
    t_in: f64,
    u_in: f64,
    corr: HeatTransferCorrelation,
    por_cfg: PorosityConfig,
    all_pts: &[PeriPoint],
    all_temps: &[f64],
    mpi_decomp: Option<([i32; 3], i32, i32)>,
) -> App {
    let eq = EquilibriumAir::air();
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let (_, u_intr_in) = state_from_p_t_vel(&eq, p_out, t_in, [u_in, 0.0, 0.0]);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, dx],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: eq.r_gas(),
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out,
            r_gas: eq.r_gas(),
        },
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    if mpi_decomp.is_some() {
        app.add_plugins(CommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(
                UniformMeshPlugin::new(mesh_cfg.clone())
                    .with_halo_periodicity(HaloPeriodicity::on([false, true, false])),
            );
    } else {
        app.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
    }
    app.add_resource(mesh_cfg);

    app.add_plugins(CfdStatePlugin::new(move |_| u_intr_in))
        .add_plugins(EquilibriumAirPlugin::air())
        .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new())
        .add_plugins(RampedRedepositPlugin::new(
            RampedRedepositConfig::new(4, 5).with_max_cell_displacement(0.25),
        ));

    let (pts, idxs, temps) = if let Some((_decomp, rank, size)) = mpi_decomp {
        partition_points_for_rank(all_pts, all_temps, rank, size)
    } else {
        (
            all_pts.to_vec(),
            (0..all_pts.len()).collect(),
            all_temps.to_vec(),
        )
    };

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(PeriPointThermal {
        point_indices: idxs,
        temps,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_resource(MpiCouplingBuffers::default());

    app.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    if mpi_decomp.is_some() {
        app.add_update_system(
            sync_mpi_thermal_system.before("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            compute_heat_exchange_all_stages_mpi_system.label("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
    } else {
        app.add_update_system(
            compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
            MeshScheduleSet::PreFlux,
        );
    }
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();
    app
}

fn run_real_gas_sliver_mpi(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);

    let nx = 14usize;
    let ny = 4usize;
    let dx = 2.0e-3;
    let vc = dx * dx * dx;
    let p_out = 1.0e5;
    let t_in = 3100.0;
    let t_solid = 2600.0;
    let u_in = 15.0;

    let make_slab = |x_shift: f64| -> (Vec<PeriPoint>, Vec<f64>) {
        let mut pts = Vec::new();
        let mut temps = Vec::new();
        let mut id = 1u64;
        for j in 0..ny {
            for i in 4..10 {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * dx + x_shift,
                        (j as f64 + 0.5) * dx,
                        0.5 * dx,
                    ],
                    vel: [0.0; 3],
                    volume: 0.15 * vc,
                });
                temps.push(t_solid);
                id += 1;
            }
        }
        (pts, temps)
    };

    let (pts_0, temps_0) = make_slab(0.0);
    let (pts_shifted, temps_shifted) = make_slab(0.85 * dx);
    let (mpi_pts_0, _, _) = partition_points_for_rank(&pts_0, &temps_0, rank, size);
    let (mpi_pts_shifted, mpi_idxs_shifted, mpi_temps_shifted) =
        partition_points_for_rank(&pts_shifted, &temps_shifted, rank, size);

    let corr = HeatTransferCorrelation::wakao_kaguei_real_gas(30.0e-6, Viscosity::Sutherland, 0.72);
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap {
            periodic: [false, true, false],
        },
        eps_min: 0.10,
    };

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
            min_mach: 0.2,
            min_velocity: 0.0,
            local_time_stepping: true,
            max_local_dt_ratio: 8.0,
            cfl_pseudo: Some(0.35),
            ..Default::default()
        }),
        max_substeps: 8000,
        min_substeps: 10,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: 1.0e-12,
        abs_residual_tol: 1.0e-12,
        state_change_tol: 1.0e-12,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let mut mpi_app = build_real_gas_sliver_app(
        nx,
        ny,
        dx,
        p_out,
        t_in,
        u_in,
        corr.clone(),
        por_cfg,
        &pts_0,
        &temps_0,
        Some((decomp, rank, size)),
    );
    let mut ser_app = build_real_gas_sliver_app(
        nx,
        ny,
        dx,
        p_out,
        t_in,
        u_in,
        corr.clone(),
        por_cfg,
        &pts_0,
        &temps_0,
        None,
    );

    // Initial deposition preserving intrinsic state on both MPI and serial oracle.
    let rep_init_mpi =
        redeposit_and_preserve_intrinsic(&mut mpi_app, PeriPointSet { points: mpi_pts_0 }, None);
    assert!(
        rep_init_mpi.all_positive,
        "rank {rank}/{size}: initial MPI deposition lost positivity: {rep_init_mpi:?}"
    );
    let rep_init_ser =
        redeposit_and_preserve_intrinsic(&mut ser_app, PeriPointSet { points: pts_0 }, None);
    assert!(rep_init_ser.all_positive);

    // Step 1: initial stiff d_p = 30 um EquilibriumAir dual-time step.
    let rep0_mpi = advance_porous_flow_quasi_steady(&mut mpi_app, 1.0e-4, &qs_cfg);
    assert!(
        rep0_mpi.converged,
        "rank {rank}/{size}: initial real-gas LTNE MPI did not converge: {rep0_mpi:?}"
    );
    let rep0_ser = advance_porous_flow_quasi_steady(&mut ser_app, 1.0e-4, &qs_cfg);
    assert!(rep0_ser.converged);

    // Step 2: ramped redeposition shifting slab by 0.85 * dx across MPI rank cuts.
    let redep_mpi = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut mpi_app,
        PeriPointSet {
            points: mpi_pts_shifted,
        },
        Some(PeriPointThermal {
            point_indices: mpi_idxs_shifted,
            temps: mpi_temps_shifted,
        }),
    );
    assert!(
        redep_mpi.all_positive,
        "rank {rank}/{size}: MPI ramped redeposit lost positivity: {redep_mpi:?}"
    );
    let ser_idxs_shifted: Vec<usize> = (0..pts_shifted.len()).collect();
    let redep_ser = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut ser_app,
        PeriPointSet {
            points: pts_shifted,
        },
        Some(PeriPointThermal {
            point_indices: ser_idxs_shifted,
            temps: temps_shifted,
        }),
    );
    assert!(redep_ser.all_positive);
    assert_eq!(redep_mpi.n_substeps_executed, redep_ser.n_substeps_executed);

    // Step 3: post-redeposit stiff d_p = 30 um EquilibriumAir dual-time convergence.
    let rep1_mpi = advance_porous_flow_quasi_steady(&mut mpi_app, 1.0e-4, &qs_cfg);
    assert!(
        rep1_mpi.converged,
        "rank {rank}/{size}: post-redeposit real-gas LTNE MPI did not converge: {rep1_mpi:?}"
    );
    let rep1_ser = advance_porous_flow_quasi_steady(&mut ser_app, 1.0e-4, &qs_cfg);
    assert!(rep1_ser.converged);

    // Interphase heat-exchange pair conservation on MPI.
    let pair_err = heat_pair_rel_error(&mpi_app);
    assert!(
        pair_err < 1.0e-12,
        "rank {rank}/{size}: real-gas LTNE interphase pair error {pair_err:.3e}"
    );

    // Cell-by-cell comparison of conserved state `u` and deposited `h_v` against
    // the 1-rank serial oracle, plus transverse y-uniformity check.
    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
    let mpi_src = mpi_app.get_resource_ref::<CfdEnergySourceField>().unwrap();

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");
    let ser_src = ser_app.get_resource_ref::<CfdEnergySourceField>().unwrap();

    let global = GlobalUniformGrid::uniform(
        [nx, ny, 1],
        [0.0, 0.0, 0.0],
        [nx as f64 * dx, ny as f64 * dx, dx],
    );
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();

    let mut local_max_u_diff = 0.0_f64;
    let mut local_max_hv_diff = 0.0_f64;
    let mut local_max_y_spread = 0.0_f64;

    for j in 0..ldims[1] {
        for i in 0..ldims[0] {
            let gi = offset[0] + i;
            let gj = offset[1] + j;
            let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, ng);
            let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, ng_ser);
            let c_ser_j0 = ser_mesh.idx_raw(gi + ng_ser, ng_ser, ng_ser);

            local_max_u_diff =
                local_max_u_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
            let hv_rel = (mpi_src.h_v[c_mpi] - ser_src.h_v[c_ser]).abs()
                / ser_src.h_v[c_ser].abs().max(1.0);
            local_max_hv_diff = local_max_hv_diff.max(hv_rel);
            local_max_y_spread =
                local_max_y_spread.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser_j0]));
        }
    }

    let global_max_u_diff = comm.all_reduce_max(local_max_u_diff);
    let global_max_hv_diff = comm.all_reduce_max(local_max_hv_diff);
    let global_max_y_spread = comm.all_reduce_max(local_max_y_spread);

    assert!(
        global_max_u_diff < 1.0e-7,
        "rank {rank}/{size}: MPI vs serial conserved-state invariance failed: {global_max_u_diff:.3e}"
    );
    assert!(
        global_max_hv_diff < 1.0e-7,
        "rank {rank}/{size}: MPI vs serial deposited h_v invariance failed: {global_max_hv_diff:.3e}"
    );
    assert!(
        global_max_y_spread < 1.0e-7,
        "rank {rank}/{size}: transverse y-uniformity across rank cuts failed: {global_max_y_spread:.3e}"
    );
}

/// 1/2/4-rank MPI parity and positivity test for cross-cell LTNE energy
/// deposition across a hot shock cell (`i < nx/2`) and a cold low-pressure
/// expansion-fan sliver cell (`i == nx/2`, `phi ~ 1e-3..2.5e-2`, straddling
/// the x-rank boundary on `2x1x1` and `2x2x1` decompositions) on both
/// `QuadraticBSpline` and `Trilinear` kernels with `EquilibriumAir` and
/// `WakaoKagueiRealGas(d_p = 30 um)`.
fn run_cross_cell_sliver_mpi(comm: &CommHandle) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);

    let eq = EquilibriumAir::air();
    let nx = 8usize;
    let ny = 4usize;
    let dx = 2.0e-3;
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let vc = dx * dx * dx;
    let t_solid = 300.0;
    let corr = HeatTransferCorrelation::wakao_kaguei_real_gas(30.0e-6, Viscosity::Sutherland, 0.72);

    let global = GlobalUniformGrid::uniform([nx, ny, 1], [0.0, 0.0, 0.0], [lx, ly, dx]);

    for (kernel, x_pos) in [
        // x = 3.28*dx puts host cell at i = 3 (left rank, xi = -0.22) and a
        // low-phi B2 tail (phi = 9.8e-3) at i = 4 (right rank on 2x1x1 / 2x2x1).
        (DepositionKernel::QuadraticBSpline, 3.28 * dx),
        // x = 3.55*dx puts 0.95 weight at i = 3 (left rank) and 0.05 weight
        // (phi = 0.0125) at i = 4 (right rank on 2x1x1 / 2x2x1).
        (DepositionKernel::Trilinear, 3.55 * dx),
    ] {
        let mut all_pts = Vec::new();
        let mut all_temps = Vec::new();
        for j in 0..ny {
            all_pts.push(PeriPoint {
                id: (j + 1) as u64,
                pos: [x_pos, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: 0.25 * vc,
            });
            all_temps.push(t_solid);
        }

        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap {
                periodic: [false, true, false],
            },
            eps_min: 0.05,
        };

        let mut mpi_app = build_real_gas_sliver_app(
            nx,
            ny,
            dx,
            1.5e5,
            4200.0,
            50.0,
            corr.clone(),
            por_cfg,
            &all_pts,
            &all_temps,
            Some((decomp, rank, size)),
        );
        let mut ser_app = build_real_gas_sliver_app(
            nx, ny, dx, 1.5e5, 4200.0, 50.0, corr.clone(), por_cfg, &all_pts, &all_temps, None,
        );

        // Deposit porosity on both apps.
        let init_mpi_pts = mpi_app.get_resource_ref::<PeriPointSet>().unwrap().clone();
        assert!(redeposit_and_preserve_intrinsic(&mut mpi_app, init_mpi_pts, None).all_positive);
        let init_ser_pts = ser_app.get_resource_ref::<PeriPointSet>().unwrap().clone();
        assert!(redeposit_and_preserve_intrinsic(&mut ser_app, init_ser_pts, None).all_positive);

        // Initialize sharp shock (i <= 3) -> cold low-pressure expansion-fan (i >= 4)
        // jump across the x-rank boundary.
        let init_jump = |app: &mut App, is_mpi: bool| {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let por = reg.expect::<PorosityField>("PorosityField");
            let mut state = reg.expect_mut::<CfdState>("CfdState");
            let ldims = mesh.dims();
            let ng = mesh.n_ghost();
            let off = if is_mpi {
                global.local_offset(&mesh)
            } else {
                [0, 0, 0]
            };
            for j in 0..ldims[1] {
                for i in 0..ldims[0] {
                    let gi = off[0] + i;
                    let c = mesh.idx_raw(i + ng, j + ng, ng);
                    let (p_c, t_c, u_c) = if gi <= 3 {
                        (1.5e5, 4200.0, 50.0)
                    } else {
                        (500.0, 220.0, 10.0)
                    };
                    let (_, u_intr) = state_from_p_t_vel(&eq, p_c, t_c, [u_c, 0.0, 0.0]);
                    state.u[c] = u_intr * por.eps[c];
                }
            }
        };
        init_jump(&mut mpi_app, true);
        init_jump(&mut ser_app, false);

        // Verify i = 4 is a genuine low-phi sliver cell in [1e-3, 2.5e-2].
        {
            let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
            let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
            let ser_por = ser_reg.expect::<PorosityField>("PorosityField");
            let ng_ser = ser_mesh.n_ghost();
            let phi_sliver = 1.0 - ser_por.eps[ser_mesh.idx_raw(4 + ng_ser, ng_ser, ng_ser)];
            assert!(
                (1.0e-3..=2.5e-2).contains(&phi_sliver),
                "rank {rank}/{size} {kernel:?}: expected sliver phi in [1e-3, 2.5e-2], got {phi_sliver:.4e}"
            );
        }

        // Advance 10 full RK3 steps (30 stages) on both MPI and serial apps.
        for step in 0..10 {
            for _ in 0..3 {
                mpi_app.run();
                ser_app.run();
            }

            let pair_err = heat_pair_rel_error(&mpi_app);
            assert!(
                pair_err < 1.0e-12,
                "rank {rank}/{size} {kernel:?} step {step}: interphase pair conservation error {pair_err:.3e}"
            );

            // Check positivity on every local cell of the MPI rank.
            let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
            let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
            let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
            let mpi_por = mpi_reg.expect::<PorosityField>("PorosityField");
            for c in 0..mpi_mesh.n_cells_total() {
                if !mpi_mesh.is_local_cell(c) {
                    continue;
                }
                let u_intr = mpi_st.u[c] * (1.0 / mpi_por.eps[c]);
                let prim = eq.cons_to_prim(&u_intr);
                assert!(
                    prim.rho > 0.0
                        && prim.rho.is_finite()
                        && prim.p > 0.0
                        && prim.p.is_finite()
                        && prim.t > 150.0
                        && prim.t.is_finite(),
                    "rank {rank}/{size} {kernel:?} step {step} cell {c}: non-finite/non-positive state {prim:?}"
                );
            }
        }

        // Cell-by-cell parity against the 1-rank serial oracle for conserved
        // state `u`, deposited `s_e`, and deposited `h_v`.
        let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
        let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
        let mpi_st = mpi_reg.expect::<CfdState>("CfdState");
        let mpi_src = mpi_app.get_resource_ref::<CfdEnergySourceField>().unwrap();

        let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
        let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
        let ser_st = ser_reg.expect::<CfdState>("CfdState");
        let ser_src = ser_app.get_resource_ref::<CfdEnergySourceField>().unwrap();

        let offset = global.local_offset(&mpi_mesh);
        let ldims = mpi_mesh.dims();
        let ng = mpi_mesh.n_ghost();
        let ng_ser = ser_mesh.n_ghost();

        let mut local_max_u_diff = 0.0_f64;
        let mut local_max_se_diff = 0.0_f64;
        let mut local_max_hv_diff = 0.0_f64;

        for j in 0..ldims[1] {
            for i in 0..ldims[0] {
                let gi = offset[0] + i;
                let gj = offset[1] + j;
                let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, ng);
                let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, ng_ser);

                local_max_u_diff =
                    local_max_u_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
                let se_rel = (mpi_src.s_e[c_mpi] - ser_src.s_e[c_ser]).abs()
                    / ser_src.s_e[c_ser].abs().max(1.0);
                local_max_se_diff = local_max_se_diff.max(se_rel);
                let hv_rel = (mpi_src.h_v[c_mpi] - ser_src.h_v[c_ser]).abs()
                    / ser_src.h_v[c_ser].abs().max(1.0);
                local_max_hv_diff = local_max_hv_diff.max(hv_rel);
            }
        }

        let global_max_u_diff = comm.all_reduce_max(local_max_u_diff);
        let global_max_se_diff = comm.all_reduce_max(local_max_se_diff);
        let global_max_hv_diff = comm.all_reduce_max(local_max_hv_diff);

        assert!(
            global_max_u_diff < 1.0e-10,
            "rank {rank}/{size} {kernel:?}: MPI vs serial conserved-state parity failed: {global_max_u_diff:.3e}"
        );
        assert!(
            global_max_se_diff < 1.0e-10,
            "rank {rank}/{size} {kernel:?}: MPI vs serial s_e parity failed: {global_max_se_diff:.3e}"
        );
        assert!(
            global_max_hv_diff < 1.0e-10,
            "rank {rank}/{size} {kernel:?}: MPI vs serial h_v parity failed: {global_max_hv_diff:.3e}"
        );
    }
}

#[test]
fn mpi_real_gas_ltne_tangent_cv_wakao_sliver_invariance() {
    let comm = CommHandle::new();
    run_real_gas_sliver_mpi(&comm);
    run_cross_cell_sliver_mpi(&comm);
    comm.barrier();
    comm.finalize();
}
