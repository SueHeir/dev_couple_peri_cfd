//! Regression tests for global mass conservation and grid convergence in a
//! 1-D whole-domain porous slab + pure-gas plenum driven by dual-time BDF2 +
//! Weiss–Smith low-Mach preconditioning + Darcy pressure-diffusion smoother +
//! `PointMassEnergySourcePlugin`.

mod common;

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, SlipWall};
use cfd_eos::{Eos, IdealGas, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

/// Analytical 1-D isothermal compressible Darcy pressure profile for a porous
/// slab `x in [0, l_slab]` with impermeable back wall (`x = 0`), open outlet
/// `p(l_slab) = p_out`, uniform permeability `k_perm`, viscosity `mu`,
/// temperature `t0`, gas constant `r_gas`, and uniform volumetric mass source
/// `s_rho` [kg/(m^3*s)]:
///
///   p(x) = sqrt(p_out^2 + (mu * r_gas * t0 * s_rho / k_perm) * (l_slab^2 - x^2)).
fn analytical_darcy_pressure(
    x: f64,
    l_slab: f64,
    p_out: f64,
    s_rho: f64,
    mu: f64,
    k_perm: f64,
    t0: f64,
) -> f64 {
    let xc = x.clamp(0.0, l_slab);
    let coeff = (mu * R_GAS * t0 * s_rho) / k_perm;
    (p_out * p_out + coeff * (l_slab * l_slab - xc * xc)).sqrt()
}

/// Evaluate outward mass flux [kg/s] across `XHi` using the solver's exact
/// Weiss–Smith preconditioned HLLC face flux.
fn xhi_outlet_mass_flux(
    mesh: &UniformMesh,
    state: &CfdState,
    por: &PorosityField,
    eos: &dyn Eos,
    ws_cfg: &WeissSmithPrecondConfig,
) -> f64 {
    let mut mdot_out = 0.0;
    mesh.for_each_face(&mut |f| {
        if f.patch.and_then(BoundarySide::from_index) != Some(BoundarySide::XHi) {
            return;
        }
        let an = f.area_normal;
        let area = (an[0] * an[0] + an[1] * an[1] + an[2] * an[2]).sqrt();
        if area == 0.0 {
            return;
        }
        let nhat = [an[0] / area, an[1] / area, an[2] / area];
        let eps_l = por.eps[f.owner];
        let eps_r = por.eps[f.other];
        let eps_f = 0.5 * (eps_l + eps_r);
        let u_l = state.u[f.owner] * (1.0 / eps_l);
        let u_r = state.u[f.other] * (1.0 / eps_r);
        let fn_ = weiss_smith_preconditioned_flux_normal(&u_l, &u_r, eos, nhat, ws_cfg) * eps_f;
        mdot_out += fn_.rho * area;
    });
    mdot_out
}

struct SlabGridMetrics {
    nx: usize,
    max_step_mass_rel_err: f64,
    cum_mass_rel_err: f64,
    dp0_num: f64,
    dp0_ana: f64,
    dp0_rel_err: f64,
    profile_l2_rel_err: f64,
}

fn run_wholedomain_darcy_bdf2(nx: usize, abs_tol: f64, rel_tol: f64, n_steps: usize) -> SlabGridMetrics {
    run_wholedomain_darcy_slab(
        nx,
        abs_tol,
        rel_tol,
        n_steps,
        PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf2,
            point_implicit_scale: true,
        },
        None,
        300.0,
    )
}

fn run_wholedomain_darcy_slab(
    nx: usize,
    abs_tol: f64,
    rel_tol: f64,
    n_steps: usize,
    mode: PorousFlowAdvanceMode,
    drag_visc: Option<DragViscosity>,
    t0: f64,
) -> SlabGridMetrics {
    let l_slab = 0.02;
    let l_dom = 0.025;
    let ly = 0.005;
    let lz = 0.005;
    let dx = l_dom / nx as f64;
    let v_cell = dx * ly * lz;
    let phi = 0.15;
    let k_perm = 2.0e-9;
    let mu_const = 1.85e-5;
    let mu_eff = drag_visc.map_or(mu_const, |v| v.mu(t0));
    let p_out = 20_000.0;
    let rho0 = p_out / (R_GAS * t0);
    let s_rho = 84.0;
    let eos = IdealGas::air();
    let u0_cons = eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p_out, t0));
    let h_inj = (u0_cons.rho_e + p_out) / rho0;

    let mut pts = Vec::new();
    let mut mdot_pts = Vec::new();
    let mut e_inj_pts = Vec::new();
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc <= l_slab {
            pts.push(PeriPoint {
                id: pts.len() as u64,
                pos: [xc, 0.5 * ly, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * v_cell,
            });
            mdot_pts.push(s_rho * v_cell);
            e_inj_pts.push(h_inj);
        }
    }

    let laws = vec![
        PermeabilityLaw::Constant {
            permeability: k_perm,
            forchheimer: 0.0,
        };
        pts.len()
    ];

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [l_dom, ly, lz],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, SlipWall);
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(p_out, R_GAS, 0.5),
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p_out, t0))
    };

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(
            VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada)
                .with_weiss_smith_flux(),
        )
        .add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new())
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: mu_const,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());

    if let Some(visc) = drag_visc {
        app.add_resource(visc);
    }

    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points: pts.clone() });
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.prepare();

    let m0;
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            state.u[c] = state.u[c] * por.eps[c];
        }
        m0 = total_gas_mass(&*mesh, &state);
    }

    let mdot_injected_rate;
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let cell = app
            .resource_cell(TypeId::of::<PointMassEnergySourceField>())
            .unwrap();
        let mut guard = cell.borrow_mut();
        let src = guard.downcast_mut::<PointMassEnergySourceField>().unwrap();
        deposit_point_mass_energy_sources(&mesh, &pts, &mdot_pts, &e_inj_pts, por_cfg, src);
        mdot_injected_rate = src.total_mdot_kg_s;
    }

    let ws_cfg = WeissSmithPrecondConfig {
        min_mach: 0.05,
        cfl_pseudo: Some(0.8),
        local_time_stepping: true,
        max_local_dt_ratio: 4.0,
        anderson_depth: 8,
        anderson_interval: 10,
        darcy_peclet_cutoff: true,
        darcy_pressure_smoother_cfl: 50.0,
        darcy_pressure_smoother_max_eta: 400.0,
        ..Default::default()
    };

    let dt_solid = 5.0e-4;
    let qs_cfg = QuasiSteadyConfig {
        mode,
        preconditioning: LowMachPrecond::WeissSmith(ws_cfg),
        max_substeps: 20_000,
        min_substeps: 10,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: rel_tol,
        abs_residual_tol: abs_tol,
        state_change_tol: (abs_tol * 10.0).min(1e-6),
        ..Default::default()
    };

    let is_qs = matches!(mode, PorousFlowAdvanceMode::QuasiSteady);
    let mut m_prev = m0;
    let mut m_prev2 = m0;
    let mut m1 = m0;
    let mut m_out_cum = 0.0;
    let mut m_inj_cum = 0.0;
    let mut max_step_mass_rel_err = 0.0f64;

    for step in 1..=n_steps {
        let rep = advance_porous_flow_quasi_steady(&mut app, dt_solid, &qs_cfg);
        assert!(
            rep.converged && !rep.diverged,
            "nx={nx} step={step} mode={mode:?} failed to converge: {rep:?}"
        );

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");

        let m_now = total_gas_mass(&*mesh, &state);
        let mdot_out = xhi_outlet_mass_flux(&mesh, &state, &por, &eos, &ws_cfg);
        let dm_dt = if is_qs {
            0.0
        } else if step == 1 {
            m1 = m_now;
            (m_now - m_prev) / dt_solid
        } else {
            (1.5 * m_now - 2.0 * m_prev + 0.5 * m_prev2) / dt_solid
        };
        let step_rel_err = (dm_dt + mdot_out - mdot_injected_rate).abs() / mdot_injected_rate;
        max_step_mass_rel_err = max_step_mass_rel_err.max(step_rel_err);

        m_out_cum += mdot_out * dt_solid;
        m_inj_cum += mdot_injected_rate * dt_solid;
        m_prev2 = m_prev;
        m_prev = m_now;
    }

    let cum_mass_rel_err = if is_qs {
        (m_out_cum - m_inj_cum).abs() / m_inj_cum
    } else {
        // Exact discrete telescoping sum of BDF1 (step 1) + BDF2 (steps 2..=N):
        //   m_stored_bdf2 = 1.5 m^N - 0.5 m^{N-1} - 0.5 m^1 - 0.5 m^0.
        let m_stored_bdf2 = 1.5 * m_prev - 0.5 * m_prev2 - 0.5 * m1 - 0.5 * m0;
        (m_stored_bdf2 + m_out_cum - m_inj_cum).abs() / m_inj_cum
    };

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let ng = mesh.n_ghost();

    let c0 = mesh.idx_raw(ng, ng, ng);
    let p0_num = eos.pressure(&(state.u[c0] * (1.0 / por.eps[c0])));
    let p0_ana = analytical_darcy_pressure(0.5 * dx, l_slab, p_out, s_rho, mu_eff, k_perm, t0);
    let dp0_num = p0_num - p_out;
    let dp0_ana = p0_ana - p_out;
    let dp0_rel_err = (dp0_num - dp0_ana).abs() / dp0_ana;

    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc > l_slab {
            break;
        }
        let c = mesh.idx_raw(i + ng, ng, ng);
        let dp_num = eos.pressure(&(state.u[c] * (1.0 / por.eps[c]))) - p_out;
        let dp_ana =
            analytical_darcy_pressure(xc, l_slab, p_out, s_rho, mu_eff, k_perm, t0) - p_out;
        err_sq += (dp_num - dp_ana).powi(2);
        ref_sq += dp_ana.powi(2);
    }
    let profile_l2_rel_err = (err_sq / ref_sq).sqrt();

    SlabGridMetrics {
        nx,
        max_step_mass_rel_err,
        cum_mass_rel_err,
        dp0_num,
        dp0_ana,
        dp0_rel_err,
        profile_l2_rel_err,
    }
}

#[test]
fn wholedomain_porous_slab_dual_time_bdf2_mass_conservation_and_darcy_convergence() {
    let _mpi = mpi_test_guard();
    let results: Vec<SlabGridMetrics> = [50, 100, 200]
        .into_iter()
        .map(|nx| run_wholedomain_darcy_bdf2(nx, 1.0e-11, 1.0e-5, 5))
        .collect();

    for m in &results {
        assert!(
            m.max_step_mass_rel_err < 1e-10,
            "nx={} single-step BDF2 mass error {:.3e} >= 1e-10",
            m.nx,
            m.max_step_mass_rel_err
        );
        assert!(
            m.cum_mass_rel_err < 1e-10,
            "nx={} cumulative BDF2 mass error {:.3e} >= 1e-10",
            m.nx,
            m.cum_mass_rel_err
        );
    }

    // Monotonic grid convergence against the analytical 1-D compressible Darcy profile.
    assert!(
        results[1].dp0_rel_err < results[0].dp0_rel_err
            && results[2].dp0_rel_err < results[1].dp0_rel_err,
        "peak overpressure must converge monotonically: nx=50 ({:.4}%), nx=100 ({:.4}%), nx=200 ({:.4}%)",
        100.0 * results[0].dp0_rel_err,
        100.0 * results[1].dp0_rel_err,
        100.0 * results[2].dp0_rel_err,
    );
    assert!(
        results[1].profile_l2_rel_err < results[0].profile_l2_rel_err
            && results[2].profile_l2_rel_err < results[1].profile_l2_rel_err,
        "Darcy pressure profile L2 error must decrease monotonically: nx=50 ({:.4}%), nx=100 ({:.4}%), nx=200 ({:.4}%)",
        100.0 * results[0].profile_l2_rel_err,
        100.0 * results[1].profile_l2_rel_err,
        100.0 * results[2].profile_l2_rel_err,
    );
    assert!(
        results[2].dp0_rel_err < 3e-2 && results[2].profile_l2_rel_err < 3e-2,
        "nx=200 Darcy profile mismatch: dp0={:.2}/{:.2} Pa (rel={:.3e}), L2_rel={:.3e}",
        results[2].dp0_num,
        results[2].dp0_ana,
        results[2].dp0_rel_err,
        results[2].profile_l2_rel_err,
    );
}

#[test]
fn dual_time_residual_scaling_prevents_grid_dependent_mass_drift() {
    let _mpi = mpi_test_guard();
    // Under default-style `abs_residual_tol = 1e-8`, normalizing the dual-time
    // residual by `dt_solid` (not `dt_acoustic ~ dx/c`) keeps per-step and
    // cumulative BDF2 mass error uniformly bounded across nx = 50, 100, 200.
    for nx in [50, 100, 200] {
        let m = run_wholedomain_darcy_bdf2(nx, 1.0e-8, 1.0e-5, 3);
        assert!(
            m.max_step_mass_rel_err < 1e-6,
            "nx={nx} single-step BDF2 mass error {:.3e} >= 1e-6 under abs_tol=1e-8",
            m.max_step_mass_rel_err
        );
        assert!(
            m.cum_mass_rel_err < 1e-6,
            "nx={nx} cumulative BDF2 mass error {:.3e} >= 1e-6 under abs_tol=1e-8",
            m.cum_mass_rel_err
        );
    }
}

#[test]
fn dual_time_bdf2_sutherland_viscosity_mass_conservation_sub_1e10() {
    let _mpi = mpi_test_guard();
    // Loose `rel_residual_tol = 1e-3` paired with `abs_residual_tol = 1e-11`
    // under high-temperature Sutherland viscosity verifies the driver requires
    // both criteria and does not stop early on relative reduction alone.
    let suth = Some(DragViscosity(Viscosity::Sutherland));
    for nx in [50, 100] {
        let m = run_wholedomain_darcy_slab(
            nx,
            1.0e-11,
            1.0e-3,
            4,
            PorousFlowAdvanceMode::DualTime {
                order: DualTimeOrder::Bdf2,
                point_implicit_scale: true,
            },
            suth,
            1200.0,
        );
        assert!(
            m.max_step_mass_rel_err < 1e-10,
            "nx={nx} Sutherland BDF2 single-step mass error {:.3e} >= 1e-10",
            m.max_step_mass_rel_err
        );
        assert!(
            m.cum_mass_rel_err < 1e-10,
            "nx={nx} Sutherland BDF2 cumulative mass error {:.3e} >= 1e-10",
            m.cum_mass_rel_err
        );
        assert!(
            m.profile_l2_rel_err < 5e-2,
            "nx={nx} Sutherland BDF2 Darcy profile mismatch {:.3e}",
            m.profile_l2_rel_err
        );
    }
}

#[test]
fn quasi_steady_sutherland_viscosity_mass_conservation_sub_1e10() {
    let _mpi = mpi_test_guard();
    // Quasi-steady mode with dt_solid residual normalization and both-criteria
    // guard under DragViscosity(Sutherland) achieves <1e-10 mass conservation
    // uniformly across grid refinement.
    let suth = Some(DragViscosity(Viscosity::Sutherland));
    for nx in [50, 100] {
        let m = run_wholedomain_darcy_slab(
            nx,
            1.0e-11,
            1.0e-3,
            2,
            PorousFlowAdvanceMode::QuasiSteady,
            suth,
            1200.0,
        );
        assert!(
            m.max_step_mass_rel_err < 1e-10,
            "nx={nx} Sutherland QS single-step mass error {:.3e} >= 1e-10",
            m.max_step_mass_rel_err
        );
        assert!(
            m.cum_mass_rel_err < 1e-10,
            "nx={nx} Sutherland QS cumulative mass error {:.3e} >= 1e-10",
            m.cum_mass_rel_err
        );
        assert!(
            m.profile_l2_rel_err < 5e-2,
            "nx={nx} Sutherland QS Darcy profile mismatch {:.3e}",
            m.profile_l2_rel_err
        );
    }
}
