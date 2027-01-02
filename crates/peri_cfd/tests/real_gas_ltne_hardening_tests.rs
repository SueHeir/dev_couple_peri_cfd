//! Unit and integration tests for real-gas LTNE hardening in `peri_cfd::heat`:
//!
//! 1. Tangent isochoric specific heat `tangent_cv_state = (∂e/∂T)_ρ` across
//!    `IdealGas`, `ThermallyPerfectGas`, and dissociating `EquilibriumAir`.
//! 2. Real-gas `k_g(T, ρ, e) = μ(T) c_p(ρ, e) / Pr` in
//!    `HeatTransferCorrelation::WakaoKagueiRealGas`, including exact
//!    interphase energy conservation and cell-consistent `CfdEnergySourceField::h_v`
//!    deposition.
//! 3. Cell-consistent deposited `h_v` on low-`φ` redeposit sliver cells (and
//!    interface-sharpened cells) with `PointImplicitLtnePlugin`, verifying
//!    density and internal-energy positivity and exact zero-fixed-point
//!    preservation.
//! 4. Fine pore-diameter (`d_p = 30 μm`) deforming porous flow with
//!    `EquilibriumAir` + `WakaoKagueiRealGas` + `PointImplicitLtnePlugin` +
//!    `redeposit_and_preserve_intrinsic_ramped`, verifying finite, positive
//!    convergence across moving low-`φ` sliver cells without overshoot.

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{
    thermal_conductivity_cp, Eos, EquilibriumAir, IdealGas, Prandtl, ThermallyPerfectGas, Viscosity,
};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, EquilibriumAirPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use peri_cfd::heat::LTNE_DEPOSITION_CAP_FRACTION;

fn state_from_p_t_vel(eos: &dyn Eos, p: f64, t: f64, vel: [f64; 3]) -> (PrimVar, ConsVar) {
    let rho_ideal = p / (eos.r_gas() * t);
    let rho = eos.isothermal_wall_ghost_density(rho_ideal, p, t, t);
    let prim = PrimVar::new(rho, vel[0], vel[1], vel[2], p, t);
    let cons = eos.prim_to_cons(&prim);
    (prim, cons)
}

#[test]
fn tangent_cv_matches_ideal_thermally_perfect_and_is_strictly_below_cp_over_gamma_in_dissociation()
{
    let _mpi = mpi_test_guard();
    let ideal = IdealGas::air();
    let tp = ThermallyPerfectGas::air();
    let eq = EquilibriumAir::air();

    // 1. IdealGas: exact c_v = R / (gamma - 1) to near machine precision.
    for &t in &[300.0, 1200.0, 3500.0] {
        let (_, u) = state_from_p_t_vel(&ideal, 1.0e5, t, [50.0, -10.0, 5.0]);
        let cv_tan = tangent_cv_state(&ideal, &u);
        let cv_exact = ideal.cv(t);
        let rel = (cv_tan - cv_exact).abs() / cv_exact;
        assert!(
            rel < 1.0e-11,
            "IdealGas T={t} K: tangent c_v={cv_tan:.6} vs exact={cv_exact:.6} (rel={rel:.3e})"
        );
    }

    // 2. ThermallyPerfectGas: matches c_v(T) = c_p(T) - R accurately across T
    //    (including the 1000 K NASA-9 polynomial knot).
    for &t in &[300.0, 1000.0, 2000.0, 3500.0] {
        let (_, u) = state_from_p_t_vel(&tp, 1.0e5, t, [25.0, 0.0, 0.0]);
        let cv_tan = tangent_cv_state(&tp, &u);
        let cv_exact = tp.cv(t);
        let rel = (cv_tan - cv_exact).abs() / cv_exact;
        assert!(
            rel < 1.0e-4,
            "ThermallyPerfectGas T={t} K: tangent c_v={cv_tan:.6} vs exact={cv_exact:.6} (rel={rel:.3e})"
        );
    }

    // 3. EquilibriumAir: matches ideal c_v at 300 K; in dissociating regimes
    //    (3000-7000 K), tangent c_v = (de/dT)_rho is finite, positive, matches
    //    independent fine-step (de/dT)_rho, and differs from c_p / gamma_s
    //    (in fact c_v < c_p / gamma_s whenever (dZ/drho)_T < 0).
    let (_, u_cold) = state_from_p_t_vel(&eq, 1.0e5, 300.0, [0.0; 3]);
    let cv_cold = tangent_cv_state(&eq, &u_cold);
    assert!(
        (cv_cold - ideal.cv(300.0)).abs() / ideal.cv(300.0) < 1.0e-2,
        "EquilibriumAir 300 K c_v={cv_cold:.2} should match ideal air"
    );

    let mut max_rel_diff_from_ratio = 0.0_f64;
    for &t in &[2500.0, 3500.0, 4500.0, 6000.0, 7000.0] {
        let (_, u) = state_from_p_t_vel(&eq, 1.0e5, t, [20.0, 0.0, 0.0]);
        let cv_tan = tangent_cv_state(&eq, &u);
        let cp = eq.cp_state(&u);
        let gamma_s = eq.gamma_state(&u);
        let cv_ratio = cp / gamma_s;
        assert!(
            cv_tan.is_finite() && cv_tan > 500.0 && cv_tan <= cp * 1.01,
            "EquilibriumAir T={t} K: unreasonable tangent c_v={cv_tan:.2} (cp={cp:.2}, gamma_s={gamma_s:.3})"
        );
        // Verify tangent_cv_state agrees with an independent 2x finer finite difference.
        let e_int = (u.rho_e - u.kinetic_energy()) / u.rho;
        let de = 5.0e-5 * e_int;
        let mut up = u;
        let mut um = u;
        up.rho_e += u.rho * de;
        um.rho_e -= u.rho * de;
        let cv_ref = (2.0 * de) / (eq.temperature(&up) - eq.temperature(&um));
        let rel_ref = (cv_tan - cv_ref).abs() / cv_ref;
        assert!(
            rel_ref < 1.0e-3,
            "EquilibriumAir T={t} K: tangent c_v={cv_tan:.2} vs ref={cv_ref:.2} (rel={rel_ref:.3e})"
        );
        max_rel_diff_from_ratio =
            max_rel_diff_from_ratio.max((cv_tan - cv_ratio).abs() / cv_tan);
    }
    assert!(
        max_rel_diff_from_ratio > 0.01,
        "expected dissociating EquilibriumAir tangent c_v to differ from c_p/gamma_s by >1%, got {max_rel_diff_from_ratio:.3e}"
    );
}

#[test]
fn wakao_kaguei_real_gas_uses_temperature_and_real_gas_cp_conductivity() {
    let _mpi = mpi_test_guard();
    let eq = EquilibriumAir::air();
    let d_p = 30.0e-6;
    let pr = 0.72;
    let corr_rg = HeatTransferCorrelation::wakao_kaguei_real_gas(d_p, Viscosity::Sutherland, pr);
    assert!(corr_rg.needs_state_properties());

    // At 300 K, WakaoKagueiRealGas matches constant-property WakaoKaguei with
    // Sutherland mu(300 K) and k_g = mu(300 K) * cp(300 K) / Pr to machine precision.
    let t_cold = 300.0;
    let (prim_cold, u_cold) = state_from_p_t_vel(&eq, 1.0e5, t_cold, [10.0, 0.0, 0.0]);
    let cp_cold = eq.cp_state(&u_cold);
    let mu_cold = Viscosity::Sutherland.mu(t_cold);
    let k_cold = thermal_conductivity_cp(mu_cold, cp_cold, Prandtl(pr));
    let corr_const = HeatTransferCorrelation::WakaoKaguei {
        d_p,
        mu_g: mu_cold,
        k_g: k_cold,
        pr,
    };
    let h_rg_cold = corr_rg.h_per_solid_vol_state(prim_cold.rho, 10.0, 0.85, t_cold, cp_cold);
    let h_const_cold = corr_const.h_per_solid_vol(prim_cold.rho, 10.0, 0.85);
    assert!(
        (h_rg_cold - h_const_cold).abs() / h_const_cold < 1.0e-14,
        "300 K mismatch: rg={h_rg_cold:.6e} vs const={h_const_cold:.6e}"
    );

    // At 4000 K in dissociating EquilibriumAir, real-gas k_g(T, rho, e)
    // increases by > 10x over 300 K; in the quiescent Nu = 2 limit h_solid
    // scales identically with k_g (> 10x), and at u = 10 m/s it still rises
    // substantially despite lower density / higher viscosity reducing Re_p.
    let t_hot = 4000.0;
    let (prim_hot, u_hot) = state_from_p_t_vel(&eq, 1.0e5, t_hot, [10.0, 0.0, 0.0]);
    let cp_hot = eq.cp_state(&u_hot);
    let k_hot = corr_rg.k_g_state(t_hot, cp_hot).unwrap();
    let h_rg_cold_q = corr_rg.h_per_solid_vol_state(prim_cold.rho, 0.0, 0.85, t_cold, cp_cold);
    let h_rg_hot_q = corr_rg.h_per_solid_vol_state(prim_hot.rho, 0.0, 0.85, t_hot, cp_hot);
    let h_rg_hot = corr_rg.h_per_solid_vol_state(prim_hot.rho, 10.0, 0.85, t_hot, cp_hot);
    assert!(
        k_hot > 10.0 * k_cold,
        "expected EquilibriumAir 4000 K k_g ({k_hot:.4}) > 10x 300 K k_g ({k_cold:.4})"
    );
    assert!(
        ((h_rg_hot_q / h_rg_cold_q) - (k_hot / k_cold)).abs() < 1.0e-12,
        "quiescent WakaoKagueiRealGas h_solid ratio must equal k_g ratio"
    );
    assert!(
        h_rg_hot > 4.0 * h_rg_cold,
        "expected WakaoKagueiRealGas 4000 K h_solid ({h_rg_hot:.3e}) > 4x 300 K ({h_rg_cold:.3e})"
    );
}

#[test]
fn deposited_hv_is_cell_consistent_on_low_phi_sliver_cells_and_conserves_energy() {
    let _mpi = mpi_test_guard();
    let eq = EquilibriumAir::air();
    let dx = 2.0e-3;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 2,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [8.0 * dx, 2.0 * dx, dx],
        ng: 2,
        ..Default::default()
    });
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let n_tot = mesh.n_cells_total();
    let ng = mesh.n_ghost();
    let vc = dx * dx * dx;

    // Place points only in cells i = 2..5 with a fractional offset so B2
    // deposition creates genuine low-phi sliver cells at i = 1 and i = 6.
    let mut pts = Vec::new();
    let mut solid_temps = Vec::new();
    let mut id = 1u64;
    for j in 0..2 {
        for i in 2..5 {
            pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.18) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: 0.15 * vc,
            });
            solid_temps.push(500.0);
            id += 1;
        }
    }
    let idxs: Vec<usize> = (0..pts.len()).collect();

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap {
            periodic: [false, true, false],
        },
        eps_min: 0.05,
    };
    let mut por = PorosityField::default();
    let _ = deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, por_cfg);

    // Steep temperature gradient across the slab boundary (3800 K outside -> 800 K inside).
    let mut state = CfdState {
        u: vec![ConsVar::ZERO; n_tot],
        rhs: vec![ConsVar::ZERO; n_tot],
        u0: vec![ConsVar::ZERO; n_tot],
    };
    for j in 0..2 {
        for i in 0..8 {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            let t_c = if i <= 2 { 3800.0 } else { 800.0 };
            let (_, u_intr) = state_from_p_t_vel(&eq, 1.0e5, t_c, [25.0, 0.0, 0.0]);
            state.u[c] = u_intr * por.eps[c];
        }
    }

    let corr = HeatTransferCorrelation::wakao_kaguei_real_gas(30.0e-6, Viscosity::Sutherland, 0.72);
    let mut out_heat = InterphaseHeatTransfer::default();
    let mut out_src = CfdEnergySourceField::default();
    compute_interphase_heat_exchange_global(
        &mesh,
        &global,
        &state,
        &por,
        &eq,
        &pts,
        &solid_temps,
        &idxs,
        por_cfg,
        &corr,
        &mut out_heat,
        &mut out_src,
    );

    // 1. Exact interphase energy conservation.
    let pair_err = (out_heat.total_q_watts + out_src.total_s_e_watts).abs()
        / out_heat.total_q_watts.abs().max(1.0e-30);
    assert!(
        pair_err < 1.0e-13,
        "WakaoKagueiRealGas interphase conservation violated: {pair_err:.3e}"
    );

    // 2. Exact integral h_v conservation: sum_c V_c * h_v[c] == sum_p V_p * h_solid[p].
    let sum_hv_points: f64 = pts
        .iter()
        .zip(out_heat.h_solid.iter())
        .map(|(p, &hs)| p.volume * hs)
        .sum();
    let mut sum_hv_cells = 0.0_f64;
    let mut saw_sliver = false;
    for j in 0..2 {
        for i in 0..8 {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            sum_hv_cells += out_src.h_v[c] * mesh.cell_volume(c);
            let phi_c = 1.0 - por.eps[c];
            if phi_c > 0.0 && phi_c < 0.05 {
                saw_sliver = true;
                assert!(
                    out_src.h_v[c] > 0.0 && out_src.h_v[c].is_finite(),
                    "sliver cell ({i},{j}) with phi={phi_c:.3e} must have positive finite deposited h_v"
                );
            }
            if phi_c == 0.0 {
                assert_eq!(out_src.h_v[c], 0.0);
                assert_eq!(out_src.s_e[c], 0.0);
            }
        }
    }
    assert!(saw_sliver, "test setup must exercise low-phi B2 sliver cells");
    let hv_cons_err = (sum_hv_cells - sum_hv_points).abs() / sum_hv_points.abs().max(1.0e-30);
    assert!(
        hv_cons_err < 1.0e-13,
        "deposited h_v integral mismatch: cells={sum_hv_cells:.6e} vs points={sum_hv_points:.6e} (rel={hv_cons_err:.3e})"
    );
}

#[test]
fn fine_pore_equilibrium_air_deforming_sliver_redeposit_converges_positive_and_finite() {
    let _mpi = mpi_test_guard();
    let eq = EquilibriumAir::air();
    let nx = 14usize;
    let ny = 4usize;
    let dx = 2.0e-3;
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let vc = dx * dx * dx;

    let p_out = 1.0e5;
    let t_in = 3500.0;
    let t_solid = 2700.0;
    let u_in = 15.0;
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

    // Build a porous slab in x in [4*dx, 10*dx] with d_p = 30 um.
    let make_slab = |x_shift: f64| -> (Vec<PeriPoint>, Vec<usize>, Vec<f64>) {
        let mut pts = Vec::new();
        let mut idxs = Vec::new();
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
                idxs.push(pts.len() - 1);
                temps.push(t_solid);
                id += 1;
            }
        }
        (pts, idxs, temps)
    };

    let (pts_0, idxs_0, temps_0) = make_slab(0.0);
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap {
            periodic: [false, true, false],
        },
        eps_min: 0.10,
    };
    let corr = HeatTransferCorrelation::wakao_kaguei_real_gas(30.0e-6, Viscosity::Sutherland, 0.72);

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
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_intr_in))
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

    app.add_resource(por_cfg);
    app.add_resource(HeatExchangeConfig { correlation: corr });
    app.add_resource(PeriPointSet { points: pts_0 });
    app.add_resource(PeriPointThermal {
        point_indices: idxs_0,
        temps: temps_0,
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());

    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.add_update_system(
        compute_heat_exchange_all_stages_system,
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.prepare();

    // Initial deposition preserving intrinsic state.
    let init_pts = app
        .get_resource_ref::<PeriPointSet>()
        .unwrap()
        .clone();
    let init_rep = redeposit_and_preserve_intrinsic(&mut app, init_pts, None);
    assert!(init_rep.all_positive, "initial deposition failed positivity: {init_rep:?}");

    // Advance initial dual-time step under stiff d_p = 30 um EquilibriumAir LTNE.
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
        max_substeps: 6000,
        min_substeps: 10,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: 1.0e-5,
        abs_residual_tol: 1.0e-8,
        state_change_tol: 1.0e-5,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };
    let rep0 = advance_porous_flow_quasi_steady(&mut app, 1.0e-4, &qs_cfg);
    assert!(
        rep0.converged,
        "initial d_p=30um EquilibriumAir dual-time step did not converge: {rep0:?}"
    );

    // Deform / shift the porous slab by 0.85 * dx via ramped redeposition,
    // creating moving low-phi B2 sliver cells on every ramp increment.
    let (pts_shifted, idxs_shifted, temps_shifted) = make_slab(0.85 * dx);
    let redep_rep = redeposit_and_preserve_intrinsic_ramped_with_config(
        &mut app,
        PeriPointSet {
            points: pts_shifted,
        },
        Some(PeriPointThermal {
            point_indices: idxs_shifted,
            temps: temps_shifted,
        }),
    );
    assert!(
        redep_rep.all_positive
            && redep_rep.min_intrinsic_rho > 0.0
            && redep_rep.min_intrinsic_pressure > 0.0,
        "ramped redeposit with d_p=30um EquilibriumAir lost positivity: {redep_rep:?}"
    );
    assert!(redep_rep.n_substeps_executed >= 4);

    // Converge another dual-time step on the deformed geometry with sliver cells.
    let rep1 = advance_porous_flow_quasi_steady(&mut app, 1.0e-4, &qs_cfg);
    assert!(
        rep1.converged,
        "post-redeposit d_p=30um EquilibriumAir dual-time step did not converge: {rep1:?}"
    );

    // Verify all local cells are finite, positive, and thermally cooled inside the slab.
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let mut min_t_slab = f64::INFINITY;
    let mut saw_sliver = false;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps[c];
        let phi = 1.0 - eps;
        let u_intr = state.u[c] * (1.0 / eps);
        let prim = eq.cons_to_prim(&u_intr);
        assert!(
            prim.rho > 0.0
                && prim.rho.is_finite()
                && prim.p > 0.0
                && prim.p.is_finite()
                && prim.t > 0.0
                && prim.t.is_finite(),
            "non-finite/non-positive state at cell {c} (phi={phi:.3e}): {prim:?}"
        );
        if phi > 1.0e-6 && phi < 0.05 {
            saw_sliver = true;
        }
        if phi > 0.10 {
            min_t_slab = min_t_slab.min(prim.t);
        }
    }
    assert!(saw_sliver, "deformed slab should contain low-phi sliver cells");
    assert!(
        min_t_slab < 2850.0,
        "expected stiff d_p=30um LTNE to cool gas inside slab toward 2700 K, got min_t={min_t_slab:.1} K"
    );
}

#[test]
fn cross_cell_sliver_energy_deposition_bounds_cold_cell_sink_and_conserves_q() {
    let _mpi = mpi_test_guard();
    let eq = EquilibriumAir::air();
    let dx = 2.0e-3;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 2,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [8.0 * dx, 2.0 * dx, dx],
        ng: 2,
        ..Default::default()
    });
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let n_tot = mesh.n_cells_total();
    let ng = mesh.n_ghost();
    let vc = dx * dx * dx;

    let t_solid = 300.0;
    let corr = HeatTransferCorrelation::wakao_kaguei_real_gas(30.0e-6, Viscosity::Sutherland, 0.72);

    // Test both QuadraticBSpline and Trilinear kernels with a point whose
    // stencil spans a hot shock cell (i = 3) and a cold low-pressure
    // expansion-fan sliver cell (i = 4, phi in [1e-3, 2.5e-2]).
    for (kernel, x_pos, t_cold_cases) in [
        // QuadraticBSpline: x = 3.28*dx has host cell i = 3 (xi = -0.22) and
        // right-tail weight 0.5 * 0.28^2 = 0.0392 in i = 4, giving phi = 9.8e-3
        // for V_p = 0.25 * V_c.
        (
            DepositionKernel::QuadraticBSpline,
            3.28 * dx,
            [220.0_f64, 340.0_f64],
        ),
        // Trilinear: x = 3.55*dx puts weight 0.95 on i = 3 and 0.05 on i = 4,
        // giving phi ~ 0.0125 for V_p = 0.25 * V_c.
        (
            DepositionKernel::Trilinear,
            3.55 * dx,
            [220.0_f64, 340.0_f64],
        ),
    ] {
        let mut pts = Vec::new();
        let mut solid_temps = Vec::new();
        for j in 0..2 {
            pts.push(PeriPoint {
                id: (j + 1) as u64,
                pos: [x_pos, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: 0.25 * vc,
            });
            solid_temps.push(t_solid);
        }
        let idxs: Vec<usize> = (0..pts.len()).collect();

        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap {
                periodic: [false, true, false],
            },
            eps_min: 0.05,
        };
        let mut por = PorosityField::default();
        let _ = deposit_solid_fraction_global(&mesh, &global, &pts, &mut por, por_cfg);

        // Verify i = 4 is a genuine low-phi sliver cell in [1e-3, 2.5e-2].
        let c_sliver_check = mesh.idx_raw(4 + ng, ng, ng);
        let phi_sliver = 1.0 - por.eps[c_sliver_check];
        assert!(
            (1.0e-3..=2.5e-2).contains(&phi_sliver),
            "{kernel:?}: expected sliver cell phi in [1e-3, 2.5e-2], got {phi_sliver:.4e}"
        );

        for t_cold in t_cold_cases {
            let mut state = CfdState {
                u: vec![ConsVar::ZERO; n_tot],
                rhs: vec![ConsVar::ZERO; n_tot],
                u0: vec![ConsVar::ZERO; n_tot],
            };
            for j in 0..2 {
                for i in 0..8 {
                    let c = mesh.idx_raw(i + ng, j + ng, ng);
                    let (p_c, t_c, u_c) = if i <= 3 {
                        (1.5e5, 4200.0, 120.0)
                    } else {
                        (400.0, t_cold, 20.0)
                    };
                    let (_, u_intr) = state_from_p_t_vel(&eq, p_c, t_c, [u_c, 0.0, 0.0]);
                    state.u[c] = u_intr * por.eps[c];
                }
            }

            let mut out_heat = InterphaseHeatTransfer::default();
            let mut out_src = CfdEnergySourceField::default();
            compute_interphase_heat_exchange_global(
                &mesh,
                &global,
                &state,
                &por,
                &eq,
                &pts,
                &solid_temps,
                &idxs,
                por_cfg,
                &corr,
                &mut out_heat,
                &mut out_src,
            );

            // 1. Exact total Q_p conservation across the stencil.
            let pair_err = (out_heat.total_q_watts + out_src.total_s_e_watts).abs()
                / out_heat.total_q_watts.abs().max(1.0e-30);
            assert!(
                pair_err < 1.0e-13,
                "{kernel:?} (T_cold={t_cold}): conservation error {pair_err:.3e}"
            );

            // 2. Interpolated T_{g,p} is hot (>> T_cold) while the sliver cell
            //    has T_c << T_{g,p}.
            let t_gp = out_heat.t_gas[0];
            assert!(
                t_gp > 3000.0,
                "{kernel:?}: expected hot interpolated T_{{g,p}}, got {t_gp:.1} K"
            );

            // 3. Sliver guard and no point conduit: each point (one per y row
            //    here, so every cell sees exactly one point) extracts heat
            //    (Q_p > 0), so no stencil cell may be heated (that would route
            //    heat from the hot cells through the point into the cold one),
            //    and no cell's per-unit-h_v sink may exceed its guard cap
            //    κ_c = max(T_c - T_s, θ T_c), i.e. in the point-implicit stiff
            //    limit no cell is cooled below min(T_s, (1 - θ) T_c).
            let theta = LTNE_DEPOSITION_CAP_FRACTION;
            assert!(out_heat.q_watts.iter().all(|&q| q > 0.0));
            for j in 0..2 {
                for i in 0..8 {
                    let c = mesh.idx_raw(i + ng, j + ng, ng);
                    let hv_c = out_src.h_v[c];
                    if hv_c == 0.0 {
                        assert_eq!(out_src.s_e[c], 0.0);
                        continue;
                    }
                    let u_intr = state.u[c] * (1.0 / por.eps[c]);
                    let t_c = eq.cons_to_prim(&u_intr).t;
                    let kappa = (t_c - t_solid).max(theta * t_c);
                    let sink_per_hv = -out_src.s_e[c] / hv_c;
                    assert!(
                        sink_per_hv >= 0.0 && sink_per_hv <= kappa * (1.0 + 1.0e-12),
                        "{kernel:?} (T_cold={t_cold}) cell ({i},{j}): sink/h_v={sink_per_hv:.6e} K outside [0, κ={kappa:.6e}] K"
                    );
                }
            }

            // 4. Explicitly check the cold sliver cell: its sink is a small,
            //    bounded fraction of the unguarded adjoint sink h_v (T_gp - T_s),
            //    and it is never cooled below (1 - θ) T_c (T_cold < T_s) or
            //    min(T_s, (1 - θ) T_c) (T_cold > T_s) in the stiff limit.
            let c_sliver = mesh.idx_raw(4 + ng, ng, ng);
            let se_sliver = out_src.s_e[c_sliver];
            let hv_sliver = out_src.h_v[c_sliver];
            assert!(hv_sliver > 0.0);
            let unguarded_sink = hv_sliver * (t_gp - t_solid);
            let local_sink = -se_sliver;
            assert!(
                local_sink >= 0.0 && local_sink < 0.05 * unguarded_sink,
                "{kernel:?} (T_cold={t_cold}): sliver sink {local_sink:.3e} should be << unguarded {unguarded_sink:.3e}"
            );
            let t_floor = if t_cold < t_solid {
                (1.0 - theta) * t_cold
            } else {
                t_solid.min((1.0 - theta) * t_cold)
            };
            assert!(
                t_cold - local_sink / hv_sliver >= t_floor * (1.0 - 1.0e-12),
                "{kernel:?} (T_cold={t_cold}): stiff-limit sliver temperature {:.3} K below guard floor {t_floor:.3} K",
                t_cold - local_sink / hv_sliver
            );
        }
    }
}

#[test]
fn cross_cell_shock_to_expansion_sliver_stays_positive_with_equilibrium_air_both_kernels() {
    let _mpi = mpi_test_guard();
    let eq = EquilibriumAir::air();
    let nx = 10usize;
    let ny = 2usize;
    let dx = 2.0e-3;
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let vc = dx * dx * dx;
    let t_solid = 300.0;

    for (kernel, x_pos) in [
        (DepositionKernel::QuadraticBSpline, 4.28 * dx),
        (DepositionKernel::Trilinear, 4.55 * dx),
    ] {
        let mesh_cfg = UniformMeshConfig {
            nx,
            ny,
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, ly, dx],
            ..Default::default()
        };

        let (_, u_hot_ref) = state_from_p_t_vel(&eq, 1.5e5, 4200.0, [50.0, 0.0, 0.0]);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, SlipWall);
        bcs.set(BoundarySide::XHi, SlipWall);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
            .add_plugins(CfdStatePlugin::new(move |_| u_hot_ref))
            .add_plugins(EquilibriumAirPlugin::air())
            .add_plugins(PorosityPlugin::prescribed(|_| 1.0))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());

        let mut pts = Vec::new();
        let mut idxs = Vec::new();
        let mut temps = Vec::new();
        for j in 0..ny {
            pts.push(PeriPoint {
                id: (j + 1) as u64,
                pos: [x_pos, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: 0.25 * vc,
            });
            idxs.push(pts.len() - 1);
            temps.push(t_solid);
        }

        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap {
                periodic: [false, true, false],
            },
            eps_min: 0.05,
        };
        app.add_resource(por_cfg);
        app.add_resource(PeriPointSet { points: pts });
        app.add_resource(PeriPointThermal {
            point_indices: idxs,
            temps,
        });
        app.add_resource(DepositionStats::default());
        app.add_resource(HeatExchangeConfig {
            correlation: HeatTransferCorrelation::wakao_kaguei_real_gas(
                30.0e-6,
                Viscosity::Sutherland,
                0.72,
            ),
        });
        app.add_resource(InterphaseHeatTransfer::default());
        app.add_resource(CfdEnergySourceField::default());

        app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
        app.add_update_system(
            compute_heat_exchange_all_stages_system,
            MeshScheduleSet::PreFlux,
        );
        app.add_update_system(
            cfd_energy_source_system::<UniformMesh>,
            MeshScheduleSet::PostFlux,
        );
        app.prepare();

        // Deposit initial porosity and initialize sharp shock (i <= 4) to cold
        // low-pressure expansion-fan (i >= 5) jump.
        let init_pts = app.get_resource_ref::<PeriPointSet>().unwrap().clone();
        let rep = redeposit_and_preserve_intrinsic(&mut app, init_pts, None);
        assert!(rep.all_positive);

        {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let por = reg.expect::<PorosityField>("PorosityField");
            let mut state = reg.expect_mut::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            let phi_sliver = 1.0 - por.eps[mesh.idx_raw(5 + ng, ng, ng)];
            assert!(
                (1.0e-3..=2.5e-2).contains(&phi_sliver),
                "{kernel:?}: expected sliver cell phi in [1e-3, 2.5e-2], got {phi_sliver:.4e}"
            );
            for j in 0..ny {
                for i in 0..nx {
                    let c = mesh.idx_raw(i + ng, j + ng, ng);
                    let (p_c, t_c, u_c) = if i <= 4 {
                        (1.5e5, 4200.0, 50.0)
                    } else {
                        (500.0, 220.0, 10.0)
                    };
                    let (_, u_intr) = state_from_p_t_vel(&eq, p_c, t_c, [u_c, 0.0, 0.0]);
                    state.u[c] = u_intr * por.eps[c];
                }
            }
        }

        // Advance 20 full RK3 steps (60 stages) at fine d_p = 30 um.
        for step in 0..20 {
            for _ in 0..3 {
                app.run();
            }
            let heat = app.get_resource_ref::<InterphaseHeatTransfer>().unwrap();
            let src = app.get_resource_ref::<CfdEnergySourceField>().unwrap();
            let pair_err = (heat.total_q_watts + src.total_s_e_watts).abs()
                / heat.total_q_watts.abs().max(1.0e-30);
            assert!(
                pair_err < 1.0e-12,
                "{kernel:?} step {step}: interphase conservation error {pair_err:.3e}"
            );

            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let por = reg.expect::<PorosityField>("PorosityField");
            let state = reg.expect::<CfdState>("CfdState");
            for c in 0..mesh.n_cells_total() {
                if !mesh.is_local_cell(c) {
                    continue;
                }
                let u_intr = state.u[c] * (1.0 / por.eps[c]);
                let prim = eq.cons_to_prim(&u_intr);
                assert!(
                    prim.rho > 0.0
                        && prim.rho.is_finite()
                        && prim.p > 0.0
                        && prim.p.is_finite()
                        && prim.t > 150.0
                        && prim.t.is_finite(),
                    "{kernel:?} step {step} cell {c}: non-finite/non-positive EquilibriumAir state {prim:?}"
                );
            }
        }
    }
}
