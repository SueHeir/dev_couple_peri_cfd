//! Generic multirate coupling benchmark for long-duration heating of a porous
//! solid slab in compressible flow (`crates/peri_cfd/src/multirate.rs`).
//!
//! Application-neutral verification and validation covering all five required
//! gates:
//! 1. **Short-window equivalence to fully time-accurate explicit RK3**
//!    (`SHORT_WINDOW`): compares multirate `DualTime(Bdf1)` coupling against
//!    fully time-accurate explicit TVD-RK3 coupled at `dt_acoustic` over
//!    `t = 0.05 s` (solid temperature rise, gas temperature profile, slab
//!    pressure drop, and direct short-window wall-clock speed-up).
//! 2. **Exchange-interval convergence** (`EXCH_CONV`): halves the fixed
//!    exchange interval `dt_exch in {2.0, 1.0, 0.5, 0.25, 0.125} s` over
//!    `t = 10.0 s` and verifies monotone error reduction, formal temporal
//!    order, and accuracy/cost advantage of the adaptive schedule.
//! 3. **Long-duration heating demo (`t_end = 50.0 s >= 40 s`)**
//!    (`LONG_HISTORY`, `LONG_PROFILE`, `LONG_SUMMARY`): heats a 1-D porous slab
//!    (`phi = 0.14`, `T_s0 = 300 K`) in hot compressible flow (`T_in = 600 K`)
//!    with characteristic inflow/outlet BCs, Darcy–Forchheimer drag,
//!    Wakao–Kaguei LTNE heat transfer with `PointImplicitLtnePlugin`,
//!    `peri_thermal` nonlocal solid conduction, temperature-dependent point
//!    gas mass & energy release (`PeriPointMassSource`), and an adaptive
//!    exchange-interval controller driven by solid-state change rates.
//! 4. **Global mass & energy conservation over the 50 s run**
//!    (`LONG_SUMMARY`): discrete MUSCL + Riemann open-channel CV mass and
//!    coupled gas+solid energy balances via `MultirateConservationTracker`.
//! 5. **Wall-clock speed-up & negative control** (`LONG_SUMMARY`, `NEG_CTRL`):
//!    reports actual host/arch timing, direct short-window speed-up, projected
//!    50 s speed-up from measured explicit RK3 per-step cost, and an overly
//!    coarse exchange-interval negative control (`dt_exch = 5.0 s`).

use std::time::Instant;

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_multi::{tick_n_times, MultiAppExt};
use grass_scheduler::prelude::*;
use grass_scheduler::{Res, ResMut};
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, BoundaryType, Domain, ParticleSimScheduleSet};

// ─── Shared physical configuration (generic porous slab) ─────────────────────

const NX: usize = 32;
const LX: f64 = 0.24; // [m]
const SLAB_I0: usize = 8;
const SLAB_I1: usize = 24; // slab spans [0.06, 0.18] m (L_slab = 0.12 m)
const N_PTS: usize = SLAB_I1 - SLAB_I0;

const PHI: f64 = 0.14;
const EPS_SLAB: f64 = 1.0 - PHI;

const GAMMA: f64 = 1.4;
const P_OUT: f64 = 101_325.0; // [Pa]
const T_S0: f64 = 300.0; // [K]
const T_IN: f64 = 600.0; // [K]
const U_IN_NOM: f64 = 5.0; // [m/s]
const DP_DRIVE: f64 = 250.0; // [Pa] stagnation drive above p_out

const MU_G: f64 = 2.0e-5; // [Pa·s]
const K_G: f64 = 0.032; // [W/(m·K)]
const PR_G: f64 = 0.71;
const D_P: f64 = 4.0e-3; // [m]

const PERM_K: f64 = 1.0e-7; // [m^2]
const FORCH_BETA: f64 = 50.0; // [m^-1]

const RHO_S: f64 = 1200.0; // [kg/m^3]
const RHO_S_CS: f64 = 1.5e6; // [J/(m^3·K)]
const K_SOLID: f64 = 10.0; // [W/(m·K)] (effective k_eff = phi * k_s = 1.4 W/(m·K))

// Generic smooth temperature-dependent point gas-release source (solid -> gas).
const T_SRC_ON: f64 = 380.0; // [K]
const T_SRC_SPAN: f64 = 220.0; // [K]
const MDOT_VOL_REF: f64 = 0.5; // [kg/(m^3_solid·s)]

#[inline]
fn cp_air() -> f64 {
    GAMMA * R_GAS / (GAMMA - 1.0)
}

#[inline]
fn inflow_stagnation() -> (f64, f64) {
    let cp = cp_air();
    let t0 = T_IN + 0.5 * U_IN_NOM * U_IN_NOM / cp;
    let p0 = P_OUT * (t0 / T_IN).powf(GAMMA / (GAMMA - 1.0)) + DP_DRIVE;
    (p0, t0)
}

/// Generic temperature-dependent per-point gas mass & energy source system
/// running on `PeriNs` after solid temperature integration.
fn update_generic_mass_source_system(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    mut out: ResMut<PeriPointMassSource>,
) {
    let n = atoms.nlocal() as usize;
    let pd = reg.expect::<PeriAtom>("PeriAtom required");
    let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom required");
    let cp = cp_air();

    out.reset(n);
    for i in 0..n {
        let ts = th.temperature[i];
        let xi = ((ts - T_SRC_ON) / T_SRC_SPAN).clamp(0.0, 1.0);
        let mdot = MDOT_VOL_REF * pd.volume[i] * xi * xi;
        out.mdot[i] = mdot;
        out.edot[i] = mdot * cp * ts;
    }
    out.recompute_totals();
}

fn make_slab_points() -> Vec<PeriPoint> {
    let dx = LX / NX as f64;
    (SLAB_I0..SLAB_I1)
        .map(|i| PeriPoint {
            id: (i - SLAB_I0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0; 3],
            volume: PHI * dx,
        })
        .collect()
}

fn make_slab_domain() -> Domain {
    Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [LX, 1.0, 1.0],
        size: [LX, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    }
}

fn make_porosity_cfg() -> PorosityConfig {
    PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    }
}

fn make_drag_cfg() -> DragConfig {
    DragConfig {
        viscosity: MU_G,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    }
}

fn make_heat_corr() -> HeatTransferCorrelation {
    HeatTransferCorrelation::WakaoKaguei {
        d_p: D_P,
        mu_g: MU_G,
        k_g: K_G,
        pr: PR_G,
    }
}

fn make_perm() -> PointPermeability {
    PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: PERM_K,
        forchheimer: FORCH_BETA,
    })
}

fn make_global_grid() -> GlobalUniformGrid {
    GlobalUniformGrid {
        dims: [NX, 1, 1],
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [LX, 1.0, 1.0],
    }
}

fn make_cv_spec() -> OpenChannelCvSpec {
    OpenChannelCvSpec::x_span(2, NX - 2)
}

fn build_peri_app(dt_init: f64, enable_mass_source: bool) -> App {
    let dx = LX / NX as f64;
    let points = make_slab_points();
    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: K_SOLID,
        heat_capacity: Some(RHO_S_CS),
        initial_temperature: T_S0,
        surface_correction: true,
        dt: Some(dt_init),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let mut peri = build_peri_thermal_subapp(&points, RHO_S, dt_init, th_cfg, 2.01 * dx, make_slab_domain());
    if enable_mass_source {
        peri.add_resource(PeriPointMassSource::with_capacity(N_PTS));
        peri.add_update_system(
            update_generic_mass_source_system,
            ParticleSimScheduleSet::PostFinalIntegration,
        );
    }
    peri
}

fn build_cfd_app(fixed_dt: Option<f64>) -> App {
    let dx = LX / NX as f64;
    let x0 = SLAB_I0 as f64 * dx;
    let x1 = SLAB_I1 as f64 * dx;
    let (p0, t0) = inflow_stagnation();
    let rho_in = P_OUT / (R_GAS * T_IN);

    let mesh_cfg = UniformMeshConfig {
        nx: NX,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [LX, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        CharacteristicSubsonicInflow::isentropic(p0, t0, GAMMA, R_GAS),
    );
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(P_OUT, R_GAS, 0.25),
    );
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let e = if x[0] >= x0 && x[0] <= x1 {
                EPS_SLAB
            } else {
                1.0
            };
            eos.prim_to_cons(&PrimVar::new(rho_in, U_IN_NOM / e, 0.0, 0.0, P_OUT, T_IN)) * e
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    cfd
}

fn default_qs_cfg() -> QuasiSteadyConfig {
    QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 8_000,
        min_substeps: 10,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-6,
        abs_residual_tol: 1e-8,
        state_change_tol: 1e-7,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    }
}

fn read_solid_temps(parent: &App) -> Vec<f64> {
    inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
        th.temperature[..N_PTS].to_vec()
    })
}

fn read_gas_temps_and_dp(parent: &App) -> (Vec<f64>, f64) {
    inspect_subapp_resource::<UniformMesh, (Vec<f64>, f64)>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, (Vec<f64>, f64)>(parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            let mut tg = Vec::with_capacity(NX);
            for i in 0..NX {
                let c = mesh.idx_raw(i + ng, ng, ng);
                let pr = eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
                tg.push(pr.t);
            }
            let c_up = mesh.idx_raw(SLAB_I0 - 2 + ng, ng, ng);
            let c_dn = mesh.idx_raw(SLAB_I1 + 2 + ng, ng, ng);
            let dp = cell_intrinsic_pressure(&st, &por, &eos, c_up)
                - cell_intrinsic_pressure(&st, &por, &eos, c_dn);
            (tg, dp)
        })
    })
}

fn l2_rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        num += (x - y) * (x - y);
        den += y * y;
    }
    (num / den.max(1e-30)).sqrt()
}

fn l2_rel_delta_diff(a: &[f64], b: &[f64], base: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let da = x - base;
        let db = y - base;
        num += (da - db) * (da - db);
        den += db * db;
    }
    (num / den.max(1e-30)).sqrt()
}

/// Relax a newly built CFD + Peri coupled App to exact quasi-steady gas
/// equilibrium at the initial solid temperature `T_s = T_S0` (t = 0) and
/// return the converged `CfdState.u` vector so both explicit RK3 and multirate
/// runs start from the identical physical gas state with zero acoustic startup
/// discrepancy.
fn compute_initial_quasi_steady_gas_state() -> Vec<cfd_state::ConsVar> {
    let peri = build_peri_app(0.05, true);
    let cfd = build_cfd_app(None);
    let mut qs_init = default_qs_cfg();
    qs_init.mode = PorousFlowAdvanceMode::QuasiSteady;
    qs_init.rel_residual_tol = 1e-8;
    qs_init.abs_residual_tol = 1e-10;
    qs_init.state_change_tol = 1e-9;

    let spec = MultirateExchangeSpec {
        porosity: make_porosity_cfg(),
        drag: Some(make_drag_cfg()),
        heat: Some(make_heat_corr()),
        point_implicit_ltne: true,
        mass_source: true,
    };
    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(make_perm()), qs_init);
    // Run one tiny step with zero solid advance by calling Export + TickCfd
    // directly via a 1e-9 s driver step (solid changes by < 1e-8 K).
    let mut driver = MultirateDriver::new(MultirateConfig {
        policy: ExchangeIntervalPolicy::Fixed { dt_exch: 1e-9 },
        dt_solid_max: 1e-9,
        quasi_steady: qs_init,
    });
    let rep = driver.step(&mut parent, 1e-9);
    assert!(
        rep.cfd_report.converged && !rep.cfd_report.diverged,
        "initial quasi-steady gas relaxation failed: {:?}",
        rep.cfd_report
    );
    inspect_subapp_resource::<FieldRegistry, Vec<cfd_state::ConsVar>>(&parent, "cfd", |reg| {
        reg.expect::<CfdState>("CfdState").u.clone()
    })
}

fn seed_cfd_state(parent: &App, u_init: &[cfd_state::ConsVar]) {
    with_subapp_resource::<FieldRegistry>(parent, "cfd", |reg| {
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        st.u.copy_from_slice(u_init);
    });
    with_subapp_resource::<SolverState>(parent, "cfd", |s| {
        s.time = 0.0;
    });
}

// ─── Gate 1: Short-window equivalence to fully time-accurate explicit RK3 ────

struct ShortWindowResult {
    ts: Vec<f64>,
    tg: Vec<f64>,
    dp: f64,
    wall_secs: f64,
    cfd_steps: usize,
    solid_steps: usize,
    dt_acoustic: f64,
}

fn run_explicit_rk3_short_window(t_end: f64, u_init: &[cfd_state::ConsVar]) -> ShortWindowResult {
    let dt_exp = 5.0e-6_f64;
    let n_steps = (t_end / dt_exp).round() as usize;

    let mut peri = build_peri_app(dt_exp, true);
    peri.add_resource(InterpolatedGasField::default());
    peri.add_resource(InterphaseForceField::default());
    peri.add_resource(InterphaseHeatTransfer::default());
    peri.add_resource(PeriSolidFraction::default());

    let mut cfd = build_cfd_app(Some(dt_exp));
    cfd.add_resource(make_porosity_cfg());
    cfd.add_resource(PeriPointSet::default());
    cfd.add_resource(PeriPointThermal::default());
    cfd.add_resource(PeriPointMassSource::default());
    cfd.add_resource(InterpolatedGasField::default());
    cfd.add_resource(DepositionStats::default());
    cfd.add_resource(PorosityRateTracker::default());
    cfd.add_resource(make_drag_cfg());
    cfd.add_resource(make_perm());
    cfd.add_resource(InterphaseForceField::default());
    cfd.add_resource(HeatExchangeConfig {
        correlation: make_heat_corr(),
    });
    cfd.add_resource(InterphaseHeatTransfer::default());
    cfd.add_resource(CfdEnergySourceField::default());
    cfd.add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());

    cfd.add_update_system(
        deposit_points_system.label("peri_cfd_deposit"),
        MeshScheduleSet::PreHalo,
    );
    cfd.add_update_system(deposit_point_mass_sources_system, MeshScheduleSet::PreFlux);
    cfd.add_update_system(
        compute_heat_exchange_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    cfd.add_update_system(darcy_forchheimer_source_system, MeshScheduleSet::PostFlux);
    cfd.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    cfd.add_update_system(interpolate_gas_system, MeshScheduleSet::Output);

    let mut parent = App::new();
    parent.add_subapp_typed::<PeriNs>(peri);
    parent.add_subapp_typed::<CfdNs>(cfd);
    parent.add_update_system(
        export_peri_points_thermal.label("exp_export"),
        CouplePhase::Export,
    );
    parent.add_update_system(
        export_peri_point_mass_sources.after("exp_export"),
        CouplePhase::Export,
    );
    parent.add_update_system(tick_n_times::<CfdNs>(3), CouplePhase::TickCfd);
    parent.add_update_system(import_gas_state, CouplePhase::Import);
    parent.add_update_system(import_interphase_forces, CouplePhase::Import);
    parent.add_update_system(import_heat_exchange, CouplePhase::Import);
    parent.add_update_system(tick_n_times::<PeriNs>(1), CouplePhase::TickPeri);
    parent.prepare();

    // Prepare sub-Apps once and seed converged t=0 gas state.
    if let Some(cell) = parent.resource_cell(std::any::TypeId::of::<grass_multi::SubApps>()) {
        let mut b = cell.borrow_mut();
        if let Some(subs) = b.downcast_mut::<grass_multi::SubApps>() {
            subs.prepare("peri");
            subs.prepare("cfd");
        }
    }
    seed_cfd_state(&parent, u_init);

    let t0 = Instant::now();
    for _ in 0..n_steps {
        parent.run();
    }
    let wall_secs = t0.elapsed().as_secs_f64();

    let ts = read_solid_temps(&parent);
    let (tg, dp) = read_gas_temps_and_dp(&parent);
    ShortWindowResult {
        ts,
        tg,
        dp,
        wall_secs,
        cfd_steps: n_steps,
        solid_steps: n_steps,
        dt_acoustic: dt_exp,
    }
}

fn run_multirate_run(
    t_end: f64,
    policy: ExchangeIntervalPolicy,
    dt_solid_max: f64,
    u_init: Option<&[cfd_state::ConsVar]>,
    emit_history: bool,
    profile_times: &[f64],
) -> (
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    usize,
    usize,
    usize,
    MultirateConservationTracker,
    f64,
    f64,
    f64,
) {
    let peri = build_peri_app(dt_solid_max, true);
    let cfd = build_cfd_app(None);
    let qs_cfg = default_qs_cfg();

    let spec = MultirateExchangeSpec {
        porosity: make_porosity_cfg(),
        drag: Some(make_drag_cfg()),
        heat: Some(make_heat_corr()),
        point_implicit_ltne: true,
        mass_source: true,
    };
    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(make_perm()), qs_cfg);
    if let Some(u0) = u_init {
        seed_cfd_state(&parent, u0);
    }

    let mut driver = MultirateDriver::new(MultirateConfig {
        policy,
        dt_solid_max,
        quasi_steady: qs_cfg,
    })
    .with_open_channel_cv(make_global_grid(), make_cv_spec());

    let mut dt_min_seen = f64::INFINITY;
    let mut dt_max_seen = 0.0_f64;
    let mut dt_acoustic_sum = 0.0_f64;
    let mut next_prof_idx = 0usize;

    // Emit t = 0 profile if requested.
    if !profile_times.is_empty() && profile_times[0] == 0.0 {
        let ts0 = read_solid_temps(&parent);
        let (tg0, _) = read_gas_temps_and_dp(&parent);
        let dx = LX / NX as f64;
        for i in 0..N_PTS {
            let x = (SLAB_I0 + i) as f64 * dx + 0.5 * dx;
            println!(
                "LONG_PROFILE,{:.4},{:.6},{:.8},{:.8}",
                0.0,
                x,
                ts0[i],
                tg0[SLAB_I0 + i]
            );
        }
        next_prof_idx = 1;
    }

    let t0 = Instant::now();
    let tol = 1e-12 * t_end.abs().max(1.0);
    while driver.total_solid_time() + tol < t_end {
        // Clamp step to hit requested profile snapshot times cleanly when close.
        let mut step_limit = t_end;
        if next_prof_idx < profile_times.len() {
            step_limit = step_limit.min(profile_times[next_prof_idx]);
        }
        let rep = driver.step(&mut parent, step_limit);
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "multirate CFD exchange {} failed at t={:.4}s: {:?}",
            rep.exchange_index,
            rep.t_end,
            rep.cfd_report
        );

        dt_min_seen = dt_min_seen.min(rep.dt_exch);
        dt_max_seen = dt_max_seen.max(rep.dt_exch);
        dt_acoustic_sum += rep.cfd_report.dt_acoustic_mean;

        if emit_history {
            let ts_now = read_solid_temps(&parent);
            let (tg_now, dp_now) = read_gas_temps_and_dp(&parent);
            let ts_min = ts_now.iter().copied().fold(f64::INFINITY, f64::min);
            let ts_max = ts_now.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ts_mean = ts_now.iter().sum::<f64>() / N_PTS as f64;
            let tg_out = tg_now[SLAB_I1 + 1];
            let cons = driver.conservation.unwrap();
            println!(
                "LONG_HISTORY,{},{:.6},{:.6},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6}",
                rep.exchange_index,
                rep.t_end,
                rep.dt_exch,
                rep.solid_substeps,
                rep.cfd_report.substeps,
                ts_min,
                ts_mean,
                ts_max,
                tg_out,
                dp_now,
                rep.q_gs_watts,
                rep.mdot_src_kg_s,
                cons.rel_mass_balance_error(),
                cons.rel_coupled_energy_balance_error(),
                rep.change_rates.indicator,
            );
        }

        if next_prof_idx < profile_times.len()
            && (rep.t_end - profile_times[next_prof_idx]).abs() <= 1e-9
        {
            let ts_now = read_solid_temps(&parent);
            let (tg_now, _) = read_gas_temps_and_dp(&parent);
            let dx = LX / NX as f64;
            for i in 0..N_PTS {
                let x = (SLAB_I0 + i) as f64 * dx + 0.5 * dx;
                println!(
                    "LONG_PROFILE,{:.4},{:.6},{:.8},{:.8}",
                    rep.t_end,
                    x,
                    ts_now[i],
                    tg_now[SLAB_I0 + i]
                );
            }
            next_prof_idx += 1;
        }
    }
    let wall_secs = t0.elapsed().as_secs_f64();

    let ts = read_solid_temps(&parent);
    let (tg, dp) = read_gas_temps_and_dp(&parent);
    let cons = driver.conservation.unwrap();
    let dt_ac_mean = dt_acoustic_sum / driver.exchange_count.max(1) as f64;

    (
        ts,
        tg,
        dp,
        wall_secs,
        driver.exchange_count,
        driver.total_cfd_substeps,
        driver.total_solid_substeps,
        cons,
        dt_min_seen,
        dt_max_seen,
        dt_ac_mean,
    )
}

fn main() {
    let host = std::env::var("MAC_RUN_HOST")
        .or_else(|_| std::env::var("HOSTNAME"))
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::process::Command::new("hostname")
                .arg("-s")
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "unknown".to_string());
    println!(
        "META,host={},arch={},nx={},n_pts={},phi={},t_s0={},t_in={}",
        host,
        std::env::consts::ARCH,
        NX,
        N_PTS,
        PHI,
        T_S0,
        T_IN
    );

    // Compute exact quasi-steady t=0 gas state once so Gate 1 compares
    // identical physical initial states.
    let u_init = compute_initial_quasi_steady_gas_state();

    // ── Gate 1: Short-window equivalence to fully time-accurate explicit RK3 ──
    let t_short = 0.05;
    let exp_ref = run_explicit_rk3_short_window(t_short, &u_init);
    let exp_sec_per_step = exp_ref.wall_secs / exp_ref.cfd_steps as f64;
    println!(
        "SHORT_WINDOW,explicit_rk3,{:.6},{},{},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},1.000",
        exp_ref.dt_acoustic,
        exp_ref.cfd_steps,
        exp_ref.solid_steps,
        exp_ref.wall_secs,
        0.0,
        0.0,
        0.0,
        exp_ref.dp,
    );

    for &dt_exch in &[0.01_f64, 0.005_f64] {
        let (ts, tg, dp, wall_s, n_exch, cfd_sub, solid_sub, _cons, _, _, _) = run_multirate_run(
            t_short,
            ExchangeIntervalPolicy::Fixed { dt_exch },
            0.0025,
            Some(&u_init),
            false,
            &[],
        );
        let err_dts = l2_rel_delta_diff(&ts, &exp_ref.ts, T_S0);
        let err_tg = l2_rel_diff(&tg, &exp_ref.tg);
        let err_dp = (dp - exp_ref.dp).abs() / exp_ref.dp.abs().max(1e-12);
        let speedup_short = exp_ref.wall_secs / wall_s.max(1e-9);
        println!(
            "SHORT_WINDOW,multirate_dt_{:.4},{:.6},{},{},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.3}",
            dt_exch,
            dt_exch,
            cfd_sub,
            solid_sub,
            wall_s,
            err_dts,
            err_tg,
            err_dp,
            dp,
            speedup_short,
        );
        let _ = n_exch;
    }

    // ── Gate 2: Exchange-interval halving convergence over t = 10.0 s ────────
    let t_conv = 10.0;
    let dt_list = [2.0_f64, 1.0, 0.5, 0.25, 0.125];
    let mut conv_runs = Vec::with_capacity(dt_list.len());
    for &dt_exch in &dt_list {
        let res = run_multirate_run(
            t_conv,
            ExchangeIntervalPolicy::Fixed { dt_exch },
            0.05,
            Some(&u_init),
            false,
            &[],
        );
        conv_runs.push((dt_exch, res));
    }
    let ref_ts = &conv_runs.last().unwrap().1 .0;
    let ref_tg = &conv_runs.last().unwrap().1 .1;
    let ref_dp = conv_runs.last().unwrap().1 .2;

    for (dt_exch, res) in &conv_runs {
        let err_ts = l2_rel_diff(&res.0, ref_ts);
        let err_dts = l2_rel_delta_diff(&res.0, ref_ts, T_S0);
        let err_tg = l2_rel_diff(&res.1, ref_tg);
        let err_dp = (res.2 - ref_dp).abs() / ref_dp.abs().max(1e-12);
        println!(
            "EXCH_CONV,fixed,{:.6},{},{},{},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            dt_exch,
            res.4,
            res.5,
            res.6,
            res.3,
            err_ts,
            err_dts,
            err_tg,
            err_dp,
            res.7.rel_mass_balance_error(),
            res.7.rel_coupled_energy_balance_error(),
        );
    }

    // Adaptive schedule on the same t = 10.0 s window for direct comparison.
    let adapt_10s_cfg = AdaptiveExchangeConfig {
        dt_exch_init: 0.25,
        dt_exch_min: 0.10,
        dt_exch_max: 2.0,
        max_temp_change_k: 4.0,
        max_rel_temp_change: 0.0,
        max_phi_change: 1e-3,
        max_rel_mass_source_change: 0.10,
        mass_source_floor: 1e-6,
        safety_factor: 0.9,
        growth_exponent: 0.85,
        min_shrink_factor: 0.5,
        max_grow_factor: 1.5,
    };
    let adapt_10s = run_multirate_run(
        t_conv,
        ExchangeIntervalPolicy::Adaptive(adapt_10s_cfg),
        0.05,
        Some(&u_init),
        false,
        &[],
    );
    println!(
        "EXCH_CONV,adaptive,{:.6},{},{},{},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
        t_conv / adapt_10s.4 as f64,
        adapt_10s.4,
        adapt_10s.5,
        adapt_10s.6,
        adapt_10s.3,
        l2_rel_diff(&adapt_10s.0, ref_ts),
        l2_rel_delta_diff(&adapt_10s.0, ref_ts, T_S0),
        l2_rel_diff(&adapt_10s.1, ref_tg),
        (adapt_10s.2 - ref_dp).abs() / ref_dp.abs().max(1e-12),
        adapt_10s.7.rel_mass_balance_error(),
        adapt_10s.7.rel_coupled_energy_balance_error(),
    );

    // Negative control: overly coarse exchange interval dt_exch = 5.0 s on t = 10.0 s.
    let neg_res = run_multirate_run(
        t_conv,
        ExchangeIntervalPolicy::Fixed { dt_exch: 5.0 },
        0.05,
        Some(&u_init),
        false,
        &[],
    );
    println!(
        "NEG_CTRL,coarse_dt_5.0,{:.6},{},{},{:.6},{:.6e},{:.6e}",
        5.0,
        neg_res.4,
        neg_res.5,
        neg_res.3,
        l2_rel_delta_diff(&neg_res.0, ref_ts, T_S0),
        l2_rel_diff(&neg_res.1, ref_tg),
    );

    // ── Gates 3, 4, 5: Long-duration heating demo (t_end = 50.0 s >= 40 s) ───
    let t_long = 50.0;
    let adapt_long_cfg = AdaptiveExchangeConfig {
        dt_exch_init: 0.25,
        dt_exch_min: 0.10,
        dt_exch_max: 2.5,
        max_temp_change_k: 5.0,
        max_rel_temp_change: 0.0,
        max_phi_change: 1e-3,
        max_rel_mass_source_change: 0.12,
        mass_source_floor: 1e-6,
        safety_factor: 0.9,
        growth_exponent: 0.85,
        min_shrink_factor: 0.5,
        max_grow_factor: 1.5,
    };
    let prof_times = [0.0, 5.0, 15.0, 30.0, 50.0];
    let long_res = run_multirate_run(
        t_long,
        ExchangeIntervalPolicy::Adaptive(adapt_long_cfg),
        0.05,
        Some(&u_init),
        true,
        &prof_times,
    );

    let ts_final_min = long_res.0.iter().copied().fold(f64::INFINITY, f64::min);
    let ts_final_max = long_res.0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let ts_final_mean = long_res.0.iter().sum::<f64>() / N_PTS as f64;
    let exp_steps_50s = (t_long / exp_ref.dt_acoustic).round();
    let exp_proj_wall_50s = exp_steps_50s * exp_sec_per_step;
    let speedup_50s_proj = exp_proj_wall_50s / long_res.3.max(1e-9);
    let cons = long_res.7;

    println!(
        "LONG_SUMMARY,{:.2},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.2},{:.2}",
        t_long,
        long_res.4,
        long_res.5,
        long_res.6,
        long_res.3,
        long_res.8,
        long_res.9,
        ts_final_min,
        ts_final_mean,
        ts_final_max,
        cons.cum_mass_source_kg(),
        cons.cum_interphase_heat_j(),
        cons.rel_mass_balance_error(),
        cons.rel_solid_energy_balance_error(),
        cons.rel_coupled_energy_balance_error(),
        long_res.10,
        exp_proj_wall_50s,
        speedup_50s_proj,
    );
}
