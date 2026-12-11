//! Rung F2 Addendum Verification & Validation: Quasi-steady and dual-time
//! sub-cycled porous-flow advance driver (`crates/peri_cfd/src/quasi_steady.rs`).
//!
//! Gates the driver across a `10^4x` macroscopic-to-acoustic timestep ratio
//! (`dt_solid / dt_acoustic in [1, 10^4]`) against:
//! 1. Exact compressible 1-D Darcy–Forchheimer analytical solution + explicit
//!    RK3 steady reference (`DF_EXP_REF`, `DF_RATIO_SWEEP`, `DF_GRID_CONV`).
//! 2. Exact steady 1-D two-temperature (LTNE) analytical solution (Amiri &
//!    Vafai 1994; Nield & Bejan 2017, §2.2) + explicit RK3 coupled reference
//!    (`LTNE_EXP_REF`, `LTNE_QUASI_STEADY`, `LTNE_PROFILE`).
//! 3. Time-accurate transient Darcy–Forchheimer relaxation: Dual-Time BDF1 and
//!    BDF2 temporal convergence against explicit RK3 and exact analytical ODE
//!    (`DUAL_TIME_TRANSIENT`).
//! 4. Truncated-substep negative control (`NEG_CTRL`).

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::boundary::{FixedLayer, Side};
use peri_thermal::kernel::Dim;
use peri_thermal::{plane_crossing_heat_flux, PeriThermalAtom, ThermalConfig};
use soil_core::{AtomDataRegistry, ParticleSimScheduleSet};

// ─── Gate 1: 1-D Darcy–Forchheimer porous slab ───────────────────────────────

struct DfSlabOut {
    dp_sim: f64,
    dp_analytic: f64,
    rel_err_analytic: f64,
    load_ratio: f64,
    dt_acoustic: f64,
    substeps_cold: usize,
    substeps_warm: usize,
    converged: bool,
    res_ratio: f64,
    ratio_actual: f64,
    p_profile: Vec<f64>,
}

/// `QS_PHYSICAL=1` re-runs the ladder with the opt-in physical convergence
/// criterion (`QuasiSteadyPhysicalConvergence::through_flow` on a control
/// volume two cells inside the inlet and the outlet). Unset: legacy driver.
fn physical_criterion(nx: usize) -> Option<QuasiSteadyPhysicalConvergence> {
    match std::env::var("QS_PHYSICAL").as_deref() {
        Ok("1") => Some(QuasiSteadyPhysicalConvergence::through_flow(
            OpenChannelCvSpec::x_span(2, nx - 2),
        )),
        _ => None,
    }
}

/// Per-row audit of the convergence criterion, printed to stderr so the
/// stdout CSV consumed by `sweep.py` is unchanged.
#[derive(Default)]
struct ConvAudit {
    macro_steps: usize,
    unconverged: usize,
    /// Macro steps where the residual test alone would have stopped earlier
    /// than the driver actually did (or the driver never converged).
    residual_only_early: usize,
    refusals: usize,
    headroom_exceeded: usize,
    max_imbalance: f64,
    first_step_dp_rel: f64,
}

impl ConvAudit {
    fn record(&mut self, rep: &QuasiSteadyReport) {
        if self.macro_steps == 0 {
            self.first_step_dp_rel = rep.pressure_spread_rel;
        }
        self.macro_steps += 1;
        self.unconverged += usize::from(!rep.converged);
        let early = match rep.residual_criterion_met_at {
            Some(k) => k < rep.substeps || !rep.converged,
            None => false,
        };
        self.residual_only_early += usize::from(early);
        self.refusals += rep.physical_refusals;
        self.headroom_exceeded += usize::from(rep.headroom_exceeded);
        if rep.mass_flux_rel_imbalance.is_finite() {
            self.max_imbalance = self.max_imbalance.max(rep.mass_flux_rel_imbalance);
        }
    }

    fn print(&self, tag: &str) {
        eprintln!(
            "AUDIT,{tag},physical={},macro_steps={},unconverged={},residual_only_early={},refusals={},headroom_exceeded={},max_imbalance={:.3e},first_step_dp_rel={:.3e}",
            u8::from(std::env::var("QS_PHYSICAL").as_deref() == Ok("1")),
            self.macro_steps,
            self.unconverged,
            self.residual_only_early,
            self.refusals,
            self.headroom_exceeded,
            self.max_imbalance,
            self.first_step_dp_rel,
        );
    }
}

fn build_df_cfd_and_peri(
    nx: usize,
    phi: f64,
    u_in: f64,
    p_out: f64,
    t0: f64,
    dt_solid: f64,
) -> (App, App, usize, usize, f64, f64) {
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let eps = 1.0 - phi;
    let rho_in = p_out / (R_GAS * t0);

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
    peri.add_update_system(apply_interphase_forces_system, ParticleSimScheduleSet::Force);

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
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
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0)) * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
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
        ));

    (peri, cfd, slab_i0, slab_i1, slab_len, area)
}

#[allow(clippy::too_many_arguments)]
fn measure_df_slab(
    parent: &App,
    nx: usize,
    slab_i0: usize,
    slab_i1: usize,
    slab_len: f64,
    area: f64,
    phi: f64,
    law: PermeabilityLaw,
    mu: f64,
) -> (f64, f64, f64, f64, Vec<f64>) {
    let eps = 1.0 - phi;
    let (dp_sim, p_dn, mdot_mid, t_slab, p_profile) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64, f64, Vec<f64>)>(parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, (f64, f64, f64, f64, Vec<f64>)>(
                parent,
                "cfd",
                |reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let pad = 3.min(slab_i0 - 1);
                    let c_up = mesh.idx_raw(slab_i0 - pad + ng, ng, ng);
                    let c_dn = mesh.idx_raw(slab_i1 + pad + ng, ng, ng);
                    let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                    let p_u = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                    let p_d = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                    let mut t_sum = 0.0;
                    for i in slab_i0..slab_i1 {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let pr = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                        t_sum += pr.p / (pr.rho * R_GAS);
                    }
                    let t_slab = t_sum / (slab_i1 - slab_i0) as f64;
                    let mut prof = Vec::with_capacity(nx);
                    for i in 0..nx {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        prof.push(cell_intrinsic_pressure(&state, &por, &eos, c));
                    }
                    (p_u - p_d, p_d, state.u[c_mid].rho_u, t_slab, prof)
                },
            )
        });

    let f_total = inspect_subapp_resource::<InterphaseForceField, f64>(parent, "cfd", |f| {
        f.total_pd_drag_force[0] + f.total_pd_pgrad_force[0]
    });
    let dp_analytic =
        compressible_darcy_forchheimer_dp(law, eps, slab_len, mdot_mid, mu, t_slab, p_dn);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-12);
    let load_ratio = f_total / (dp_sim * area).max(1e-12);
    (dp_sim, dp_analytic, rel_err, load_ratio, p_profile)
}

fn run_df_explicit_ref(nx: usize, phi: f64, law: PermeabilityLaw, u_in: f64, mu: f64, p_out: f64, t0: f64) -> DfSlabOut {
    let (peri, cfd, slab_i0, slab_i1, slab_len, area) =
        build_df_cfd_and_peri(nx, phi, u_in, p_out, t0, 1e-5);
    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    let max_steps = 25_000usize;
    let mut prev_dp = f64::NAN;
    let mut streak = 0usize;
    let mut steps = 0usize;
    while steps < max_steps {
        for _ in 0..200 {
            parent.run();
        }
        steps += 200;
        let (dp_now, _, _, _, _) =
            measure_df_slab(&parent, nx, slab_i0, slab_i1, slab_len, area, phi, law.clone(), mu);
        if prev_dp.is_finite() && (dp_now - prev_dp).abs() <= 1e-6 * dp_now.abs().max(1.0) {
            streak += 1;
            if streak >= 3 {
                break;
            }
        } else {
            streak = 0;
        }
        prev_dp = dp_now;
    }

    let dt_cfl = inspect_subapp_resource::<SolverState, f64>(&parent, "cfd", |s| s.dt);
    let (dp_sim, dp_analytic, rel_err_analytic, load_ratio, p_profile) =
        measure_df_slab(&parent, nx, slab_i0, slab_i1, slab_len, area, phi, law, mu);

    DfSlabOut {
        dp_sim,
        dp_analytic,
        rel_err_analytic,
        load_ratio,
        dt_acoustic: dt_cfl,
        substeps_cold: steps,
        substeps_warm: 0,
        converged: streak >= 3,
        res_ratio: 0.0,
        ratio_actual: 1.0,
        p_profile,
    }
}

#[allow(clippy::too_many_arguments)]
fn run_df_quasi_steady(
    nx: usize,
    phi: f64,
    law: PermeabilityLaw,
    u_in: f64,
    mu: f64,
    p_out: f64,
    t0: f64,
    dt_solid: f64,
    mode: PorousFlowAdvanceMode,
    n_macro_cold: usize,
    max_substeps: usize,
) -> DfSlabOut {
    let (peri, mut cfd, slab_i0, slab_i1, slab_len, area) =
        build_df_cfd_and_peri(nx, phi, u_in, p_out, t0, dt_solid);
    if let Some(p) = physical_criterion(nx) {
        cfd.add_resource(p);
    }
    let mut audit = ConvAudit::default();
    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let qs_cfg = QuasiSteadyConfig {
        mode,
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps,
        min_substeps: 20,
        check_interval: 25,
        consecutive_checks: 2,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-7,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let mut parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        dt_solid,
        qs_cfg,
    );

    let mut total_cold_substeps = 0usize;
    let mut last_rep = QuasiSteadyReport::default();
    for _ in 0..n_macro_cold {
        parent.run();
        last_rep = parent
            .get_resource_ref::<QuasiSteadyDriverState>()
            .unwrap()
            .last_report
            .unwrap();
        audit.record(&last_rep);
        total_cold_substeps += last_rep.substeps;
    }

    // Measure warm-start substeps on one additional macroscopic step at fixed solid state.
    let substeps_warm = if max_substeps > 50 {
        parent.run();
        let rep = parent
            .get_resource_ref::<QuasiSteadyDriverState>()
            .unwrap()
            .last_report
            .unwrap();
        audit.record(&rep);
        rep.substeps
    } else {
        0
    };
    audit.print(&format!("df,{mode:?},nx={nx},dt_solid={dt_solid:.6e},max_substeps={max_substeps}"));

    let (dp_sim, dp_analytic, rel_err_analytic, load_ratio, p_profile) =
        measure_df_slab(&parent, nx, slab_i0, slab_i1, slab_len, area, phi, law, mu);

    DfSlabOut {
        dp_sim,
        dp_analytic,
        rel_err_analytic,
        load_ratio,
        dt_acoustic: last_rep.dt_acoustic_mean,
        substeps_cold: total_cold_substeps,
        substeps_warm,
        converged: last_rep.converged && !last_rep.diverged,
        res_ratio: last_rep.residual_ratio,
        ratio_actual: last_rep.timestep_ratio,
        p_profile,
    }
}

fn l2_rel_profile(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        num += (x - y) * (x - y);
        den += y * y;
    }
    (num / den.max(1e-30)).sqrt()
}

// ─── Gate 2: Steady 1-D LTNE throughflow slab ────────────────────────────────

struct LtneSlabOut {
    l2_tg: f64,
    l2_ts: f64,
    flux_bal_err: f64,
    macro_steps: usize,
    total_substeps: usize,
    dt_solid: f64,
    ratio_actual: f64,
    x_coords: Vec<f64>,
    tg_profile: Vec<f64>,
    ts_profile: Vec<f64>,
    tg_analytic: Vec<f64>,
    ts_analytic: Vec<f64>,
}

fn run_ltne_slab(nx: usize, ratio_target: Option<f64>) -> LtneSlabOut {
    let length = 0.1;
    let dx = length / nx as f64;
    let m_ratio = 3usize;
    let horizon = (m_ratio as f64 + 0.01) * dx;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let t_in = 300.0;
    let t_hot = 400.0;
    let p_out = 101_325.0;
    let u_in = 5.0;
    let rho_in = p_out / (R_GAS * t_in);
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let mu_g = 1.85e-5;
    let k_g = 0.026;
    let pr = 0.71;
    let d_p = 4.0e-3;
    let k_eff_s = 80.0;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p,
        mu_g,
        k_g,
        pr,
    };
    let k_s = k_eff_s / phi;

    // Acoustic CFL timestep for compressible gas.
    let c_max = (gamma * R_GAS * t_hot).sqrt();
    let dt_acoustic = 0.35 * dx / (u_in * (t_hot / t_in) + c_max);
    let dt_solid = match ratio_target {
        Some(r) => r * dt_acoustic,
        None => dt_acoustic,
    };

    // Scale solid volumetric heat capacity rho_s * c_s so the explicit PD
    // thermal step is strictly stable at `dt_solid` (steady-state LTNE BVP is
    // independent of rho_s * c_s).
    let h_solid_est = corr.h_per_solid_vol(rho_in, u_in, eps);
    let rc_cond = 2.5 * k_s * dt_solid / (dx * dx);
    let rc_exch = 15.0 * h_solid_est * dt_solid;
    let rho_s_cs = rc_cond.max(rc_exch);

    let n_phys = nx;
    let n_fict = 2 * m_ratio;
    let mut points = Vec::with_capacity(n_phys + n_fict);
    for i in 0..(n_phys + n_fict) {
        points.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0, 0.0, 0.0],
            volume: phi * dx,
        });
    }

    let fixed_back = FixedLayer::mirror(0, Side::High, length, 2.0 * horizon, t_hot);
    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: k_s,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_in,
        surface_correction: true,
        dt: Some(dt_solid),
        fixed_layers: vec![fixed_back],
        ..Default::default()
    };
    let domain = make_slab_domain(length + (n_fict as f64 + 1.0) * dx);
    let peri = build_peri_thermal_subapp(&points, 1000.0, dt_solid, th_cfg, horizon, domain);
    {
        let reg_c = peri
            .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let reg_ref = reg_c.borrow();
        let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("init_ramp");
        let mut th = reg.expect_mut::<PeriThermalAtom>("init_ramp");
        for i in 0..n_phys {
            let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
            th.temperature[i] = t_in + (t_hot - t_in) * frac;
        }
        fixed_back.apply(&pd.ref_pos[..n_phys + n_fict], &mut th.temperature[..n_phys + n_fict]);
    }

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        PorousSubsonicInflow {
            eps,
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        PorousPressureOutlet {
            eps,
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt_acoustic),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    if ratio_target.is_some() {
        if let Some(p) = physical_criterion(nx) {
            cfd.add_resource(p);
        }
    }
    let mut audit = ConvAudit::default();

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };

    let mut parent = if ratio_target.is_some() {
        let qs_cfg = QuasiSteadyConfig {
            mode: PorousFlowAdvanceMode::QuasiSteady,
            preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
            max_substeps: 6_000,
            min_substeps: 4,
            check_interval: 10,
            consecutive_checks: 2,
            rel_residual_tol: 1e-4,
            abs_residual_tol: 1e-6,
            state_change_tol: 1e-6,
            sync_physical_clock: true,
            zero_porosity_rate: true,
        };
        couple_peri_cfd_thermal_quasi_steady(peri, cfd, por_cfg, corr.clone(), dt_solid, qs_cfg, 1)
    } else {
        couple_peri_cfd_thermal(peri, cfd, por_cfg, corr.clone(), 3, 1)
    };

    let max_macro = if ratio_target.is_some() {
        (40 * nx * nx).clamp(8_000, 120_000)
    } else {
        (80 * nx * nx).clamp(30_000, 300_000)
    };
    let check_every = if ratio_target.is_some() { 50 } else { 500 };
    let steady_tol = (1e-6 * (32.0 / nx as f64).powi(2)).min(1e-6);

    let mut prev_ts = vec![0.0; n_phys];
    let mut macro_steps = 0usize;
    let mut streak = 0usize;
    while macro_steps < max_macro {
        let todo = check_every.min(max_macro - macro_steps);
        for _ in 0..todo {
            parent.run();
            if ratio_target.is_some() {
                if let Some(rep) = parent
                    .get_resource_ref::<QuasiSteadyDriverState>()
                    .and_then(|st| st.last_report)
                {
                    audit.record(&rep);
                }
            }
        }
        macro_steps += todo;

        let max_dts = inspect_subapp_resource::<AtomDataRegistry, f64>(&parent, "peri", |reg| {
            let th = reg.expect::<PeriThermalAtom>("check");
            let mut m = 0.0f64;
            for (&t_cur, t_prev) in th.temperature.iter().zip(prev_ts.iter_mut()).take(n_phys) {
                m = m.max((t_cur - *t_prev).abs());
                *t_prev = t_cur;
            }
            m
        });
        let rel_change = max_dts / ((t_hot - t_in) * todo as f64);
        if macro_steps >= 2 * check_every && rel_change < steady_tol {
            streak += 1;
            if streak >= 3 {
                break;
            }
        } else {
            streak = 0;
        }
    }

    if let Some(r) = ratio_target {
        audit.print(&format!("ltne,nx={nx},ratio_target={r:.1}"));
    }
    let (total_substeps, ratio_actual) = if ratio_target.is_some() {
        let st = parent.get_resource_ref::<QuasiSteadyDriverState>().unwrap();
        let r = st.last_report.map(|rep| rep.timestep_ratio).unwrap_or(0.0);
        (st.total_substeps, r)
    } else {
        (macro_steps, 1.0)
    };

    // Extract converged gas & solid temperature profiles and compare to exact steady LTNE BVP.
    let (x_coords, tg_profile, mdot_mean, hv_mean) =
        inspect_subapp_resource::<UniformMesh, (Vec<f64>, Vec<f64>, f64, f64)>(
            &parent,
            "cfd",
            |mesh| {
                inspect_subapp_resource::<FieldRegistry, (Vec<f64>, Vec<f64>, f64, f64)>(
                    &parent,
                    "cfd",
                    |reg| {
                        let state = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        let mut xs = Vec::with_capacity(nx);
                        let mut tgs = Vec::with_capacity(nx);
                        let mut mdot_sum = 0.0;
                        let mut hv_sum = 0.0;
                        for i in 0..nx {
                            let c = mesh.idx_raw(i + ng, ng, ng);
                            let u_intr = state.u[c] * (1.0 / por.eps[c]);
                            let pr = eos.cons_to_prim(&u_intr);
                            let tg = pr.p / (pr.rho * R_GAS);
                            xs.push((i as f64 + 0.5) * dx);
                            tgs.push(tg);
                            mdot_sum += state.u[c].rho_u;
                            hv_sum += corr.bulk_hv(pr.rho, pr.u.abs(), por.eps[c]);
                        }
                        (xs, tgs, mdot_sum / nx as f64, hv_sum / nx as f64)
                    },
                )
            },
        );

    let ts_profile = inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(&parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("ts_prof");
        th.temperature[..n_phys].to_vec()
    });

    // Global steady heat flux balance: gas enthalpy gain vs solid conduction entering at x = L.
    let q_gas_gain = mdot_mean * c_p * (tg_profile[nx - 1] - t_in);
    let q_cond_back = inspect_subapp_resource::<soil_core::Atom, f64>(&parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(&parent, "peri", |reg| {
            inspect_subapp_resource::<ThermalConfig, f64>(&parent, "peri", |tcfg| {
                inspect_subapp_resource::<peri_atom::PeriMaterialTable, f64>(&parent, "peri", |table| {
                    let pd = reg.expect::<PeriAtom>("flux");
                    let th = reg.expect::<PeriThermalAtom>("flux");
                    let bs = reg.expect::<soil_core::BondStore>("flux");
                    let map = peri_thermal::ThermalTagIndex::build(atoms);
                    // Plane crossing flux at x = L (hot back face), positive into slab.
                    let q_plane = plane_crossing_heat_flux(
                        0,
                        length,
                        atoms,
                        &pd,
                        &th,
                        &bs,
                        table,
                        tcfg,
                        &map,
                    );
                    q_plane.abs()
                })
            })
        })
    });
    let flux_bal_err = (q_gas_gain - q_cond_back).abs() / q_gas_gain.abs().max(1e-12);

    let mut tg_analytic = Vec::with_capacity(nx);
    let mut ts_analytic = Vec::with_capacity(nx);
    let mut err_tg_sq = 0.0;
    let mut err_ts_sq = 0.0;
    let dt_span = t_hot - t_in;
    for i in 0..nx {
        let (tg_a, ts_a) = steady_ltne_slab_analytic(
            x_coords[i],
            length,
            t_in,
            t_hot,
            mdot_mean * c_p,
            k_eff_s,
            hv_mean,
        );
        tg_analytic.push(tg_a);
        ts_analytic.push(ts_a);
        err_tg_sq += ((tg_profile[i] - tg_a) / dt_span).powi(2);
        err_ts_sq += ((ts_profile[i] - ts_a) / dt_span).powi(2);
    }
    let l2_tg = (err_tg_sq / nx as f64).sqrt();
    let l2_ts = (err_ts_sq / nx as f64).sqrt();

    LtneSlabOut {
        l2_tg,
        l2_ts,
        flux_bal_err,
        macro_steps,
        total_substeps,
        dt_solid,
        ratio_actual,
        x_coords,
        tg_profile,
        ts_profile,
        tg_analytic,
        ts_analytic,
    }
}

// ─── Gate 3: Time-accurate Dual-Time BDF1/BDF2 vs explicit RK3 ───────────────

#[allow(clippy::too_many_arguments)]
fn run_transient_relaxation(
    order: Option<DualTimeOrder>,
    n_macro: usize,
    t_end: f64,
    dt_pseudo: f64,
    phi: f64,
    law: PermeabilityLaw,
    u0: f64,
    rho0: f64,
    p0: f64,
    mu: f64,
) -> (f64, usize, f64) {
    let nx = 4;
    let lx = 0.4;
    let dx = lx / nx as f64;
    let eps = 1.0 - phi;
    let t0 = p0 / (rho0 * R_GAS);
    let dt_solid = t_end / n_macro as f64;

    let mut pts = Vec::with_capacity(nx);
    for i in 0..nx {
        pts.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: phi * dx,
        });
    }
    let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
    peri.add_update_system(apply_interphase_forces_system, ParticleSimScheduleSet::Force);

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(dt_pseudo),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [true, false, false],
        },
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad: true,
        include_drag_work: false,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::Explicit,
    };

    let (parent, total_substeps, ratio_actual) = match order {
        Some(ord) => {
            let qs_cfg = QuasiSteadyConfig {
                mode: PorousFlowAdvanceMode::DualTime {
                    order: ord,
                    point_implicit_scale: true,
                },
                preconditioning: LowMachPrecond::None,
                max_substeps: 2_000,
                min_substeps: 4,
                check_interval: 5,
                consecutive_checks: 2,
                rel_residual_tol: 1e-10,
                abs_residual_tol: 1e-12,
                state_change_tol: 1e-11,
                sync_physical_clock: true,
                zero_porosity_rate: true,
            };
            let mut p = couple_peri_cfd_momentum_quasi_steady(
                peri,
                cfd,
                porosity_cfg,
                drag_cfg,
                PointPermeability::uniform(law),
                dt_solid,
                qs_cfg,
            );
            for _ in 0..n_macro {
                p.run();
            }
            let (sub, rat) = {
                let st = p.get_resource_ref::<QuasiSteadyDriverState>().unwrap();
                (
                    st.total_substeps,
                    st.last_report.map(|r| r.timestep_ratio).unwrap_or(0.0),
                )
            };
            (p, sub, rat)
        }
        None => {
            let mut p = couple_peri_cfd_momentum(
                peri,
                cfd,
                porosity_cfg,
                drag_cfg,
                PointPermeability::uniform(law),
                3,
            );
            let n_exp = (t_end / dt_pseudo).round() as usize;
            for _ in 0..n_exp {
                p.run();
            }
            (p, n_exp, 1.0)
        }
    };

    let u_end = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            let c = mesh.idx_raw(ng, ng, ng);
            eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c]))).u
        })
    });

    (u_end, total_substeps, ratio_actual)
}

fn main() {
    // ── Gate 1: 1-D Darcy–Forchheimer 10^4x timestep-ratio sweep ────────────
    let nx_df = 80usize;
    let phi_df = 0.14;
    let u_in_df = 5.0;
    let p_out_df = 101_325.0;
    let t0_df = 300.0;
    let mu_df = 1.85e-5;
    let law_df = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };

    let exp_ref = run_df_explicit_ref(nx_df, phi_df, law_df.clone(), u_in_df, mu_df, p_out_df, t0_df);
    println!(
        "DF_EXP_REF,{nx_df},{:.6},{:.6},{:.6e},{},{:.6e},{:.6}",
        exp_ref.dp_sim,
        exp_ref.dp_analytic,
        exp_ref.rel_err_analytic,
        exp_ref.substeps_cold,
        exp_ref.dt_acoustic,
        exp_ref.load_ratio,
    );

    let ratios = [1.0, 10.0, 100.0, 1_000.0, 10_000.0];
    for &r in &ratios {
        let dt_solid = r * exp_ref.dt_acoustic;
        let out = run_df_quasi_steady(
            nx_df,
            phi_df,
            law_df.clone(),
            u_in_df,
            mu_df,
            p_out_df,
            t0_df,
            dt_solid,
            PorousFlowAdvanceMode::QuasiSteady,
            1,
            25_000,
        );
        let rel_vs_rk3 = (out.dp_sim - exp_ref.dp_sim).abs() / exp_ref.dp_sim.abs().max(1e-12);
        let prof_l2 = l2_rel_profile(&out.p_profile, &exp_ref.p_profile);
        let speedup = out.ratio_actual / (out.substeps_cold.max(1) as f64);
        println!(
            "DF_RATIO_SWEEP,quasi_steady,{r:.1},{:.3},{:.6e},{:.6e},{},{},{:.4e},{},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.3e}",
            out.ratio_actual,
            dt_solid,
            out.dt_acoustic,
            out.substeps_cold,
            out.substeps_warm,
            speedup,
            usize::from(out.converged),
            out.dp_sim,
            out.dp_analytic,
            out.rel_err_analytic,
            rel_vs_rk3,
            prof_l2,
            out.load_ratio,
            out.res_ratio,
        );
    }

    // Dual-time BDF2 steady-state recovery across large ratios {100, 1000, 10000}.
    // Advance physical time to t_phys >= 0.25 s so startup acoustics fully decay.
    for &(r, n_macro) in &[(100.0, 220usize), (1_000.0, 25usize), (10_000.0, 4usize)] {
        let dt_solid = r * exp_ref.dt_acoustic;
        let out = run_df_quasi_steady(
            nx_df,
            phi_df,
            law_df.clone(),
            u_in_df,
            mu_df,
            p_out_df,
            t0_df,
            dt_solid,
            PorousFlowAdvanceMode::DualTime {
                order: DualTimeOrder::Bdf2,
                point_implicit_scale: true,
            },
            n_macro,
            25_000,
        );
        let rel_vs_rk3 = (out.dp_sim - exp_ref.dp_sim).abs() / exp_ref.dp_sim.abs().max(1e-12);
        let prof_l2 = l2_rel_profile(&out.p_profile, &exp_ref.p_profile);
        let speedup = (n_macro as f64 * out.ratio_actual) / (out.substeps_cold.max(1) as f64);
        println!(
            "DF_RATIO_SWEEP,dual_time_bdf2,{r:.1},{:.3},{:.6e},{:.6e},{},{},{:.4e},{},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.3e}",
            out.ratio_actual,
            dt_solid,
            out.dt_acoustic,
            out.substeps_cold,
            out.substeps_warm,
            speedup,
            usize::from(out.converged),
            out.dp_sim,
            out.dp_analytic,
            out.rel_err_analytic,
            rel_vs_rk3,
            prof_l2,
            out.load_ratio,
            out.res_ratio,
        );
    }

    // Grid convergence at dt_solid / dt_acoustic = 10^4.
    for &nx_g in &[40usize, 80, 160] {
        let dx_g = 1.0 / nx_g as f64;
        let c0 = (1.4 * R_GAS * t0_df).sqrt();
        let dt_ac_est = 0.4 * dx_g / (u_in_df + c0);
        let dt_solid = 10_000.0 * dt_ac_est;
        let out = run_df_quasi_steady(
            nx_g,
            phi_df,
            law_df.clone(),
            u_in_df,
            mu_df,
            p_out_df,
            t0_df,
            dt_solid,
            PorousFlowAdvanceMode::QuasiSteady,
            1,
            30_000,
        );
        println!(
            "DF_GRID_CONV,{nx_g},{:.3},{},{:.6},{:.6},{:.6e}",
            out.ratio_actual,
            out.substeps_cold,
            out.dp_sim,
            out.dp_analytic,
            out.rel_err_analytic,
        );
    }

    // Negative control: truncated max_substeps = 5 must report converged = 0.
    let neg = run_df_quasi_steady(
        nx_df,
        phi_df,
        law_df,
        u_in_df,
        mu_df,
        p_out_df,
        t0_df,
        10_000.0 * exp_ref.dt_acoustic,
        PorousFlowAdvanceMode::QuasiSteady,
        1,
        5,
    );
    println!(
        "NEG_CTRL,5,{},{:.6},{:.6},{:.6e}",
        usize::from(neg.converged),
        neg.dp_sim,
        neg.dp_analytic,
        neg.rel_err_analytic,
    );

    // ── Gate 2: Steady 1-D LTNE throughflow slab ────────────────────────────
    let ltne_ref = run_ltne_slab(64, None);
    println!(
        "LTNE_EXP_REF,64,{:.6e},{:.6e},{:.6e},{}",
        ltne_ref.l2_tg, ltne_ref.l2_ts, ltne_ref.flux_bal_err, ltne_ref.macro_steps
    );

    let mut prof_emitted = false;
    for &r in &[100.0, 1_000.0, 10_000.0] {
        let out = run_ltne_slab(64, Some(r));
        let dt_span = 100.0;
        let l2_tg_vs_rk3 = (out
            .tg_profile
            .iter()
            .zip(ltne_ref.tg_profile.iter())
            .map(|(a, b)| ((a - b) / dt_span).powi(2))
            .sum::<f64>()
            / out.tg_profile.len() as f64)
            .sqrt();
        let l2_ts_vs_rk3 = (out
            .ts_profile
            .iter()
            .zip(ltne_ref.ts_profile.iter())
            .map(|(a, b)| ((a - b) / dt_span).powi(2))
            .sum::<f64>()
            / out.ts_profile.len() as f64)
            .sqrt();
        let mean_sub = out.total_substeps as f64 / out.macro_steps.max(1) as f64;
        println!(
            "LTNE_QUASI_STEADY,64,{r:.1},{:.3},{:.6e},{},{},{:.3},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            out.ratio_actual,
            out.dt_solid,
            out.macro_steps,
            out.total_substeps,
            mean_sub,
            out.l2_tg,
            out.l2_ts,
            l2_tg_vs_rk3,
            l2_ts_vs_rk3,
            out.flux_bal_err,
        );
        if !prof_emitted && (r - 10_000.0).abs() < 1.0 {
            for i in 0..out.x_coords.len() {
                println!(
                    "LTNE_PROFILE,{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    out.x_coords[i],
                    out.tg_profile[i],
                    out.ts_profile[i],
                    ltne_ref.tg_profile[i],
                    ltne_ref.ts_profile[i],
                    out.tg_analytic[i],
                    out.ts_analytic[i],
                );
            }
            prof_emitted = true;
        }
    }

    // ── Gate 3: Time-accurate Dual-Time BDF1/BDF2 vs explicit RK3 ───────────
    let phi_tr = 0.25;
    let eps_tr = 1.0 - phi_tr;
    let u0_tr = 8.0;
    let rho0_tr = 1.2;
    let p0_tr = 101_325.0;
    let mu_tr = 1.85e-5;
    let law_tr = PermeabilityLaw::Constant {
        permeability: 1e-6,
        forchheimer: 10.0,
    };
    let tau_tr = law_tr.relaxation_timescale(eps_tr, rho0_tr, mu_tr, u0_tr);
    let t_end_tr = 1.0 * tau_tr;
    let dt_pseudo_tr = 1.0e-4;
    let u_ana_tr =
        darcy_forchheimer_relaxation_analytic(&law_tr, eps_tr, rho0_tr, mu_tr, u0_tr, t_end_tr);
    let (u_rk3_tr, _, _) = run_transient_relaxation(
        None,
        1,
        t_end_tr,
        dt_pseudo_tr,
        phi_tr,
        law_tr.clone(),
        u0_tr,
        rho0_tr,
        p0_tr,
        mu_tr,
    );

    for &(name, ord) in &[("bdf1", DualTimeOrder::Bdf1), ("bdf2", DualTimeOrder::Bdf2)] {
        for &n_macro in &[4usize, 8, 16, 32] {
            let dt_solid = t_end_tr / n_macro as f64;
            let (u_sim, sub, rat) = run_transient_relaxation(
                Some(ord),
                n_macro,
                t_end_tr,
                dt_pseudo_tr,
                phi_tr,
                law_tr.clone(),
                u0_tr,
                rho0_tr,
                p0_tr,
                mu_tr,
            );
            let err_rk3 = (u_sim - u_rk3_tr).abs() / u_rk3_tr.abs().max(1e-12);
            let err_ana = (u_sim - u_ana_tr).abs() / u_ana_tr.abs().max(1e-12);
            println!(
                "DUAL_TIME_TRANSIENT,{name},{n_macro},{dt_solid:.6e},{rat:.3},{u_sim:.8},{u_rk3_tr:.8},{u_ana_tr:.8},{err_rk3:.6e},{err_ana:.6e},{sub}",
            );
        }
    }
}
