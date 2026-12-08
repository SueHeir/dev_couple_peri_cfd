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

#[cfg(feature = "mpi-routing")]
use cfd_boundary::SlipWall;
use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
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
use peri_state::{StateConfig, SurfaceCorrection, WeightedVolumeMode};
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
    GlobalUniformGrid::uniform([NX, 1, 1], [0.0, 0.0, 0.0], [LX, 1.0, 1.0])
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
    let dt_pd_stable = try_subapp_peri_thermal_stable_dt(&parent, "peri")
        .expect("peri_thermal stable dt unavailable on explicit reference sub-App");
    assert!(
        dt_exp <= PERI_THERMAL_SUBCYCLE_CFL * dt_pd_stable,
        "explicit dt {dt_exp:.3e} exceeds peri_thermal stability bound {:.3e}",
        PERI_THERMAL_SUBCYCLE_CFL * dt_pd_stable
    );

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

type MultirateRunResult = (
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
);

fn run_multirate_run(
    t_end: f64,
    policy: ExchangeIntervalPolicy,
    dt_solid_max: f64,
    u_init: Option<&[cfd_state::ConsVar]>,
    emit_history: bool,
    profile_times: &[f64],
) -> MultirateRunResult {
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

    let mut driver = MultirateDriver::new_serial(MultirateConfig {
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

// ─── Gate 6: 2-D & 3-D deforming thermo-mechanical porous skeletons ──────────

struct DeformRunSummary {
    ux_free: Vec<f64>,
    ts_free: Vec<f64>,
    max_ux: f64,
    max_phi: f64,
    peak_deps_dt: f64,
    peak_w_comp: f64,
    cum_w_comp_j: f64,
    ts_mean_final: f64,
    exchanges: usize,
    cfd_substeps: usize,
    solid_substeps: usize,
    wall_secs: f64,
    rel_mass_err: f64,
    rel_solid_e_err: f64,
    rel_coupled_e_err: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_deforming_thermo_mechanical_sweep(
    case_label: &str,
    nx: usize,
    ny: usize,
    nz: usize,
    t_end: f64,
    policy: ExchangeIntervalPolicy,
    zero_porosity_rate: bool,
    emit_history: bool,
) -> DeformRunSummary {
    let lx = 0.24;
    let dx = lx / nx as f64;
    let dy = if ny > 1 { dx } else { 1.0 };
    let dz = if nz > 1 { dx } else { 1.0 };
    let ly = ny as f64 * dy;
    let lz = nz as f64 * dz;
    let v_bulk = dx * dy * dz;

    let slab_i0 = nx / 4;
    let slab_i1 = (3 * nx) / 4;
    let clamp_layers = 2usize;
    let phi0 = PHI;
    let eps0 = 1.0 - phi0;
    let cp = cp_air();
    let t_in_def = 550.0;
    let dp_drive_def = 1500.0;
    let t0 = t_in_def + 0.5 * U_IN_NOM * U_IN_NOM / cp;
    let p0 = P_OUT * (t0 / t_in_def).powf(GAMMA / (GAMMA - 1.0)) + dp_drive_def;
    let rho_in = P_OUT / (R_GAS * t_in_def);

    let mut points = Vec::new();
    let mut clamped = Vec::new();
    let mut id = 1u64;
    for k in 0..nz {
        for j in 0..ny {
            for i in slab_i0..(slab_i1 + clamp_layers) {
                points.push(PeriPoint {
                    id,
                    pos: [
                        (i as f64 + 0.5) * dx,
                        (j as f64 + 0.5) * dy,
                        (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(i >= slab_i1);
                id += 1;
            }
        }
    }

    let dim = if nz > 1 {
        Dim::Three
    } else if ny > 1 {
        Dim::Two
    } else {
        Dim::One
    };
    let horizon = 2.01 * dx;
    let dt_solid_max = 2.0e-4;
    let spec_solid = StateSolidSpec {
        youngs_mod: 15_000.0,
        poisson_ratio: 0.20,
        bulk_density: phi0 * RHO_S,
        phi0,
        horizon,
        state_cfg: StateConfig {
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::Directional,
            ..Default::default()
        },
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx, ly, lz],
        periodic: [false, ny > 1, nz > 1],
        dt: dt_solid_max,
    };

    let mut collar = ClampCollar::new(clamped);
    collar.damping = 40.0;
    collar.uniaxial_x_only = false;

    let th_cfg = ThermalConfig {
        dim,
        conductivity: phi0 * K_SOLID,
        heat_capacity: Some(phi0 * RHO_S_CS),
        initial_temperature: T_S0,
        surface_correction: true,
        dt: Some(dt_solid_max),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let peri = build_thermo_mechanical_peri_subapp(&points, &spec_solid, collar, th_cfg);

    let x0 = slab_i0 as f64 * dx;
    let x1 = slab_i1 as f64 * dx;
    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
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
            let e = if x[0] >= x0 && x[0] <= x1 { eps0 } else { 1.0 };
            eos.prim_to_cons(&PrimVar::new(rho_in, U_IN_NOM / e, 0.0, 0.0, P_OUT, t_in_def)) * e
        }))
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

    let mut qs_cfg = default_qs_cfg();
    qs_cfg.zero_porosity_rate = zero_porosity_rate;

    let spec = MultirateExchangeSpec {
        porosity: PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap {
                periodic: [false, ny > 1, nz > 1],
            },
            eps_min: 1e-6,
        },
        drag: Some(make_drag_cfg()),
        heat: Some(make_heat_corr()),
        point_implicit_ltne: true,
        mass_source: false,
    };

    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(make_perm()), qs_cfg);
    let init_rep = relax_initial_gas_equilibrium(&mut parent, &qs_cfg);
    assert!(
        init_rep.converged && !init_rep.diverged,
        "deforming case {case_label} initial gas relaxation failed: {:?}",
        init_rep
    );

    let global_grid = GlobalUniformGrid::uniform([nx, ny, nz], [0.0, 0.0, 0.0], [lx, ly, lz]);
    let mut driver = MultirateDriver::new_serial(MultirateConfig {
        policy,
        dt_solid_max,
        quasi_steady: qs_cfg,
    })
    .with_open_channel_cv(global_grid.clone(), OpenChannelCvSpec::x_span(2, nx - 2));

    let mut peak_deps_dt = 0.0_f64;
    let mut peak_w_comp = 0.0_f64;
    let t_wall = Instant::now();
    let tol = 1e-12 * t_end.abs().max(1.0);
    while driver.total_solid_time() + tol < t_end {
        let rep = driver.step(&mut parent, t_end);
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "deforming case {case_label} exchange {} failed: {:?}",
            rep.exchange_index,
            rep.cfd_report
        );
        peak_deps_dt = peak_deps_dt.max(rep.max_abs_deps_dt);
        peak_w_comp = peak_w_comp.max(rep.compaction_work_watts.abs());

        if emit_history {
            let (max_ux_now, ts_mean_now) =
                inspect_subapp_resource::<Atom, (f64, f64)>(&parent, "peri", |atoms| {
                    inspect_subapp_resource::<AtomDataRegistry, (f64, f64)>(
                        &parent,
                        "peri",
                        |reg| {
                            let pd = reg.expect::<PeriAtom>("PeriAtom");
                            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
                            let n = atoms.nlocal() as usize;
                            let mut max_u = 0.0_f64;
                            let mut sum_t = 0.0_f64;
                            let mut n_free = 0usize;
                            for i in 0..n {
                                if pd.ref_pos[i][0] < x1 {
                                    let ux = atoms.pos[i][0] - pd.ref_pos[i][0];
                                    max_u = max_u.max(ux);
                                    sum_t += th.temperature[i];
                                    n_free += 1;
                                }
                            }
                            (max_u, sum_t / n_free.max(1) as f64)
                        },
                    )
                });
            let (max_phi_now, dp_now) =
                inspect_subapp_resource::<UniformMesh, (f64, f64)>(&parent, "cfd", |mesh| {
                    inspect_subapp_resource::<FieldRegistry, (f64, f64)>(&parent, "cfd", |reg| {
                        let st = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        let mut mphi = 0.0_f64;
                        for k in 0..nz {
                            for j in 0..ny {
                                for i in 0..nx {
                                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                                    mphi = mphi.max(1.0 - por.eps[c]);
                                }
                            }
                        }
                        let c_up = mesh.idx_raw(slab_i0 - 2 + ng, ng, ng);
                        let c_dn = mesh.idx_raw(slab_i1 + clamp_layers + 1 + ng, ng, ng);
                        let dp = cell_intrinsic_pressure(&st, &por, &eos, c_up)
                            - cell_intrinsic_pressure(&st, &por, &eos, c_dn);
                        (mphi, dp)
                    })
                });
            let cons = driver.conservation.unwrap();
            println!(
                "DEFORM_HISTORY,{case_label},{},{:.6},{:.6},{},{},{:.6e},{:.6},{:.6e},{:.6e},{:.6},{:.6},{:.6e},{:.6e}",
                rep.exchange_index,
                rep.t_end,
                rep.dt_exch,
                rep.solid_substeps,
                rep.cfd_report.substeps,
                max_ux_now,
                max_phi_now,
                rep.max_abs_deps_dt,
                rep.compaction_work_watts,
                ts_mean_now,
                dp_now,
                cons.rel_mass_balance_error(),
                cons.rel_coupled_energy_balance_error(),
            );
        }
    }
    let wall_secs = t_wall.elapsed().as_secs_f64();

    let (ux_free, ts_free, max_ux, ts_mean_final) =
        inspect_subapp_resource::<Atom, (Vec<f64>, Vec<f64>, f64, f64)>(&parent, "peri", |atoms| {
            inspect_subapp_resource::<AtomDataRegistry, (Vec<f64>, Vec<f64>, f64, f64)>(
                &parent,
                "peri",
                |reg| {
                    let pd = reg.expect::<PeriAtom>("PeriAtom");
                    let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
                    let n = atoms.nlocal() as usize;
                    let mut uxs = Vec::new();
                    let mut tss = Vec::new();
                    let mut max_u = 0.0_f64;
                    let mut sum_t = 0.0_f64;
                    for i in 0..n {
                        if pd.ref_pos[i][0] < x1 {
                            let ux = atoms.pos[i][0] - pd.ref_pos[i][0];
                            uxs.push(ux);
                            tss.push(th.temperature[i]);
                            max_u = max_u.max(ux);
                            sum_t += th.temperature[i];
                        }
                    }
                    let mean_t = sum_t / tss.len().max(1) as f64;
                    (uxs, tss, max_u, mean_t)
                },
            )
        });
    let max_phi = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
            let por = reg.expect::<PorosityField>("PorosityField");
            let ng = mesh.n_ghost();
            let mut mphi = 0.0_f64;
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                        mphi = mphi.max(1.0 - por.eps[c]);
                    }
                }
            }
            mphi
        })
    });

    let cons = driver.conservation.unwrap();
    DeformRunSummary {
        ux_free,
        ts_free,
        max_ux,
        max_phi,
        peak_deps_dt,
        peak_w_comp,
        cum_w_comp_j: cons.cum_compaction_work_j(),
        ts_mean_final,
        exchanges: driver.exchange_count,
        cfd_substeps: driver.total_cfd_substeps,
        solid_substeps: driver.total_solid_substeps,
        wall_secs,
        rel_mass_err: cons.rel_mass_balance_error(),
        rel_solid_e_err: cons.rel_solid_energy_balance_error(),
        rel_coupled_e_err: cons.rel_coupled_energy_balance_error(),
    }
}

fn run_gate6_deforming_skeletons() {
    let adapt_def = AdaptiveExchangeConfig {
        dt_exch_init: 0.04,
        dt_exch_min: 0.02,
        dt_exch_max: 0.25,
        max_temp_change_k: 4.0,
        max_rel_temp_change: 0.0,
        max_phi_change: 2.0e-3,
        max_rel_mass_source_change: 0.0,
        mass_source_floor: 1e-12,
        safety_factor: 0.9,
        growth_exponent: 0.85,
        min_shrink_factor: 0.5,
        max_grow_factor: 1.5,
    };

    // 1. 2-D deforming thermo-mechanical porous slab with live deps_dt != 0.
    let s2d = run_deforming_thermo_mechanical_sweep(
        "2d_live",
        24,
        6,
        1,
        1.2,
        ExchangeIntervalPolicy::Adaptive(adapt_def),
        false,
        true,
    );
    println!(
        "DEFORM_SUMMARY,2d_live,24,6,1,1.2000,{},{},{},{:.6},{:.6e},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.6e},{:.6e},{:.6e}",
        s2d.exchanges,
        s2d.cfd_substeps,
        s2d.solid_substeps,
        s2d.wall_secs,
        s2d.max_ux,
        s2d.max_phi,
        s2d.peak_deps_dt,
        s2d.peak_w_comp,
        s2d.cum_w_comp_j,
        s2d.ts_mean_final,
        s2d.rel_mass_err,
        s2d.rel_solid_e_err,
        s2d.rel_coupled_e_err,
    );

    // 2. 2-D zero-rate negative control (`zero_porosity_rate = true`).
    let s2d_zero = run_deforming_thermo_mechanical_sweep(
        "2d_zero_rate",
        24,
        6,
        1,
        1.2,
        ExchangeIntervalPolicy::Adaptive(adapt_def),
        true,
        false,
    );
    println!(
        "DEFORM_SUMMARY,2d_zero_rate,24,6,1,1.2000,{},{},{},{:.6},{:.6e},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.6e},{:.6e},{:.6e}",
        s2d_zero.exchanges,
        s2d_zero.cfd_substeps,
        s2d_zero.solid_substeps,
        s2d_zero.wall_secs,
        s2d_zero.max_ux,
        s2d_zero.max_phi,
        s2d_zero.peak_deps_dt,
        s2d_zero.peak_w_comp,
        s2d_zero.cum_w_comp_j,
        s2d_zero.ts_mean_final,
        s2d_zero.rel_mass_err,
        s2d_zero.rel_solid_e_err,
        s2d_zero.rel_coupled_e_err,
    );

    // 3. 3-D deforming thermo-mechanical porous block with live deps_dt != 0.
    let s3d = run_deforming_thermo_mechanical_sweep(
        "3d_live",
        16,
        4,
        4,
        0.6,
        ExchangeIntervalPolicy::Adaptive(adapt_def),
        false,
        true,
    );
    println!(
        "DEFORM_SUMMARY,3d_live,16,4,4,0.6000,{},{},{},{:.6},{:.6e},{:.6},{:.6e},{:.6e},{:.6e},{:.6},{:.6e},{:.6e},{:.6e}",
        s3d.exchanges,
        s3d.cfd_substeps,
        s3d.solid_substeps,
        s3d.wall_secs,
        s3d.max_ux,
        s3d.max_phi,
        s3d.peak_deps_dt,
        s3d.peak_w_comp,
        s3d.cum_w_comp_j,
        s3d.ts_mean_final,
        s3d.rel_mass_err,
        s3d.rel_solid_e_err,
        s3d.rel_coupled_e_err,
    );

    // 4. 2-D deforming exchange-interval halving convergence (live deps_dt != 0).
    let conv_dts = [0.16_f64, 0.08, 0.04, 0.02];
    let mut conv_out = Vec::with_capacity(conv_dts.len());
    for &dt_exch in &conv_dts {
        let s = run_deforming_thermo_mechanical_sweep(
            "2d_conv",
            16,
            4,
            1,
            0.32,
            ExchangeIntervalPolicy::Fixed { dt_exch },
            false,
            false,
        );
        conv_out.push((dt_exch, s));
    }
    let ref_s = &conv_out.last().unwrap().1;
    for (dt_exch, s) in &conv_out {
        let err_ux = l2_rel_diff(&s.ux_free, &ref_s.ux_free);
        let err_dts = l2_rel_delta_diff(&s.ts_free, &ref_s.ts_free, T_S0);
        println!(
            "DEFORM_CONV,2d_live,{:.6},{},{},{:.6},{:.6e},{:.6e},{:.6e}",
            dt_exch,
            s.exchanges,
            s.cfd_substeps,
            s.wall_secs,
            err_ux,
            err_dts,
            s.peak_deps_dt,
        );
    }
}

// ─── Gate 7: 1/2/4-rank MPI (`--features mpi-routing`) invariance ────────────

#[cfg(feature = "mpi-routing")]
fn run_gate7_mpi_invariance(host: &str) {
    let comm = CommHandle::new();
    let [px, py, pz] = match comm.size() {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("--mode mpi supports 1, 2, or 4 ranks; got {other}"),
    };

    if comm.is_root() {
        println!(
            "MPI_META,host={},arch={},np={},decomp={}x{}x{}",
            host,
            std::env::consts::ARCH,
            comm.size(),
            px,
            py,
            pz
        );
    }

    let nx = 24usize;
    let ny = 8usize;
    let nz = 1usize;
    let lx = LX;
    let dx = lx / nx as f64;
    let dy = dx;
    let ly = ny as f64 * dy;
    let lz = 1.0;

    let slab_i0 = 6usize;
    let slab_i1 = 18usize;
    let x_slab_lo = slab_i0 as f64 * dx;
    let x_slab_hi = slab_i1 as f64 * dx;
    let (p0, t0) = inflow_stagnation();
    let rho_in = P_OUT / (R_GAS * T_IN);
    let horizon = 2.01 * dx;
    let bin_size = horizon * 1.15;
    let dt_solid_max = 0.05;

    // Asymmetric SOIL domain x-bounds intentionally misalign SOIL and CFD x-cuts.
    let soil_x_lo = x_slab_lo - 1.5 * dx;
    let soil_x_hi = x_slab_hi + 2.5 * dx;
    let toml_cfg = format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {soil_x_lo:.16e}
x_high = {soil_x_hi:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "generic_porous"
youngs_mod = 1.0e9
density = {RHO_S:.16e}

[[dev_soil_peri.lattice]]
material = "generic_porous"
min = [{x_slab_lo:.16e}, 0.0, 0.0]
max = [{x_slab_hi:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = {K_SOLID:.16e}
heat_capacity = {RHO_S_CS:.16e}
initial_temperature = {T_S0:.16e}
surface_correction = true
dt = {dt_solid_max:.16e}

[run]
steps = 1000000
dt = {dt_solid_max:.16e}
thermo = 1000000
"#
    );

    let mut peri = build_peri_thermal_plugin_subapp(&toml_cfg, PHI, None, None);
    peri.add_resource(PeriPointMassSource::default());
    peri.add_update_system(
        update_generic_mass_source_system,
        ParticleSimScheduleSet::PostFinalIntegration,
    );

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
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
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins {
        mesh: mesh_cfg.clone(),
    })
    .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x_slab_lo && x[0] <= x_slab_hi {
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
        fixed_dt: None,
        viscous: false,
    }))
    .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
        Hllc,
        IntrinsicLimiter::VanAlbada,
    ));

    let mut qs_cfg = default_qs_cfg();
    qs_cfg.max_substeps = 12_000;
    qs_cfg.rel_residual_tol = 1e-9;
    qs_cfg.abs_residual_tol = 1e-11;
    qs_cfg.state_change_tol = 1e-10;

    let spec = MultirateExchangeSpec {
        porosity: make_porosity_cfg(),
        drag: Some(make_drag_cfg()),
        heat: Some(make_heat_corr()),
        point_implicit_ltne: true,
        mass_source: true,
    };
    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(make_perm()), qs_cfg);
    let init_rep = relax_initial_gas_equilibrium(&mut parent, &qs_cfg);
    assert!(init_rep.converged && !init_rep.diverged);

    let global_grid = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let adapt_cfg = AdaptiveExchangeConfig {
        dt_exch_init: 0.25,
        dt_exch_min: 0.10,
        dt_exch_max: 2.0,
        max_temp_change_k: 6.0,
        max_rel_temp_change: 0.0,
        max_phi_change: 1e-3,
        max_rel_mass_source_change: 0.12,
        mass_source_floor: 1e-9,
        safety_factor: 0.9,
        growth_exponent: 0.85,
        min_shrink_factor: 0.5,
        max_grow_factor: 1.5,
    };
    let np = comm.size();
    let is_root = comm.is_root();
    let mut driver = MultirateDriver::new_with_comm(
        MultirateConfig {
            policy: ExchangeIntervalPolicy::Adaptive(adapt_cfg),
            dt_solid_max,
            quasi_steady: qs_cfg,
        },
        comm,
    )
    .with_open_channel_cv(global_grid.clone(), OpenChannelCvSpec::x_span(2, nx - 2));

    let t_end = 5.0;
    let mut dt_min_seen = f64::INFINITY;
    let mut dt_max_seen = 0.0_f64;
    let t_wall = Instant::now();
    driver.advance_to(&mut parent, t_end, |rep| {
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "MPI multirate exchange {} failed on np={np}: {:?}",
            rep.exchange_index,
            rep.cfd_report
        );
        dt_min_seen = dt_min_seen.min(rep.dt_exch);
        dt_max_seen = dt_max_seen.max(rep.dt_exch);
        if is_root {
            println!(
                "MPI_HISTORY,{},{},{:.6},{:.6},{},{}",
                np,
                rep.exchange_index,
                rep.t_end,
                rep.dt_exch,
                rep.solid_substeps,
                rep.cfd_report.substeps,
            );
        }
    });
    let wall_secs = t_wall.elapsed().as_secs_f64();

    // Gather y-averaged axial T_g(x), T_s(x), slab dp, and y-spread.
    let comm_ref = driver.comm();
    let eos = IdealGas::air();
    let mut tg_local = vec![0.0_f64; nx];
    let mut p_up_local = 0.0_f64;
    let mut p_dn_local = 0.0_f64;
    let mut tg_cells = vec![Vec::<f64>::new(); nx];
    inspect_subapp_resource::<UniformMesh, ()>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(&parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let ng = mesh.n_ghost();
            let [lni, lnj, _] = mesh.dims();
            let offset = global_grid.local_offset(mesh);
            for lj in 0..lnj {
                for li in 0..lni {
                    let gi = offset[0] + li;
                    let c = mesh.idx_raw(li + ng, lj + ng, ng);
                    let pr = eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
                    tg_local[gi] += pr.t / ny as f64;
                    tg_cells[gi].push(pr.t);
                    if gi == slab_i0 - 2 {
                        p_up_local += pr.p / ny as f64;
                    }
                    if gi == slab_i1 + 2 {
                        p_dn_local += pr.p / ny as f64;
                    }
                }
            }
        });
    });

    let n_slab = slab_i1 - slab_i0;
    let mut ts_local = vec![0.0_f64; n_slab];
    let mut ts_cells = vec![Vec::<f64>::new(); n_slab];
    inspect_subapp_resource::<Atom, ()>(&parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(&parent, "peri", |reg| {
            let nlocal = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            for i in 0..nlocal {
                let gi = ((pd.ref_pos[i][0] - x_slab_lo) / dx).floor() as isize;
                if gi >= 0 && (gi as usize) < n_slab {
                    let k = gi as usize;
                    ts_local[k] += th.temperature[i] / ny as f64;
                    ts_cells[k].push(th.temperature[i]);
                }
            }
        });
    });

    let mut tg_x = vec![0.0_f64; nx];
    for i in 0..nx {
        tg_x[i] = comm_ref.all_reduce_sum(tg_local[i]);
    }
    let mut ts_x = vec![0.0_f64; n_slab];
    for k in 0..n_slab {
        ts_x[k] = comm_ref.all_reduce_sum(ts_local[k]);
    }
    let dp = comm_ref.all_reduce_sum(p_up_local) - comm_ref.all_reduce_sum(p_dn_local);

    let mut y_spread_local = 0.0_f64;
    for i in 0..nx {
        for &v in &tg_cells[i] {
            y_spread_local = y_spread_local.max((v - tg_x[i]).abs());
        }
    }
    for k in 0..n_slab {
        for &v in &ts_cells[k] {
            y_spread_local = y_spread_local.max((v - ts_x[k]).abs());
        }
    }
    let y_spread = comm_ref.all_reduce_max(y_spread_local);
    let ts_mean = ts_x.iter().sum::<f64>() / n_slab as f64;
    let tg_out = tg_x[slab_i1 + 1];
    let cons = driver.conservation.unwrap();

    if is_root {
        for k in 0..n_slab {
            let x = (slab_i0 + k) as f64 * dx + 0.5 * dx;
            println!(
                "MPI_PROFILE,{},{},{:.6},{:.10},{:.10}",
                np,
                k,
                x,
                ts_x[k],
                tg_x[slab_i0 + k]
            );
        }
        println!(
            "MPI_MULTIRATE,{},{}x{}x{},{:.4},{},{},{},{:.6},{:.6},{:.6},{:.10},{:.10},{:.10},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            np,
            px,
            py,
            pz,
            t_end,
            driver.exchange_count,
            driver.total_cfd_substeps,
            driver.total_solid_substeps,
            wall_secs,
            dt_min_seen,
            dt_max_seen,
            ts_mean,
            tg_out,
            dp,
            y_spread,
            cons.cum_mass_source_kg(),
            cons.rel_mass_balance_error(),
            cons.rel_solid_energy_balance_error(),
            cons.rel_coupled_energy_balance_error(),
        );
    }

    CommHandle::new().finalize();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args
        .windows(2)
        .find(|w| w[0] == "--mode")
        .map(|w| w[1].as_str())
        .unwrap_or("all");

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

    if mode == "mpi" {
        #[cfg(feature = "mpi-routing")]
        {
            run_gate7_mpi_invariance(&host);
            return;
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            panic!("--mode mpi requires building with --features mpi-routing");
        }
    }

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

    if mode == "deform" {
        run_gate6_deforming_skeletons();
        return;
    }

    // Compute exact quasi-steady t=0 gas state once via the reusable library
    // helper so Gate 1 compares identical physical initial states.
    let mut qs_init = default_qs_cfg();
    qs_init.mode = PorousFlowAdvanceMode::QuasiSteady;
    qs_init.rel_residual_tol = 1e-8;
    qs_init.abs_residual_tol = 1e-10;
    qs_init.state_change_tol = 1e-9;
    let init_spec = MultirateExchangeSpec {
        porosity: make_porosity_cfg(),
        drag: Some(make_drag_cfg()),
        heat: Some(make_heat_corr()),
        point_implicit_ltne: true,
        mass_source: true,
    };
    let mut init_parent = couple_peri_cfd_multirate(
        build_peri_app(0.05, true),
        build_cfd_app(None),
        init_spec,
        Some(make_perm()),
        qs_init,
    );
    let init_report = relax_initial_gas_equilibrium(&mut init_parent, &qs_init);
    assert!(
        init_report.converged && !init_report.diverged,
        "initial quasi-steady gas relaxation failed: {:?}",
        init_report
    );
    let u_init = snapshot_cfd_state(&init_parent);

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

    if mode == "all" {
        run_gate6_deforming_skeletons();
    }
}
