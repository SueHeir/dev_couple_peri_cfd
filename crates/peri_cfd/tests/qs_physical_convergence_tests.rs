//! Regression tests for the physical convergence criterion of the
//! quasi-steady driver ([`QuasiSteadyPhysicalConvergence`]).
//!
//! The residual/state-change test in `QuasiSteadyConfig` is normalised, so a
//! slow reservoir-filling mode or an unestablished flow on the first macro
//! step can satisfy it far from steady state. These tests build a 1-D
//! Darcy–Forchheimer channel (inlet plenum, porous slab, outlet) started from
//! gas at rest and check that:
//!
//! 1. with loose residual tolerances the residual test alone stops on the
//!    cold first step with an unestablished flow (large up/downstream mass-flux
//!    mismatch and pressure spread far from the Darcy value) — the defect;
//! 2. the same tolerances plus the physical criterion refuse that stop and
//!    continue to a state whose flux mismatch is below tolerance and whose
//!    pressure drop matches the compressible Darcy–Forchheimer integral;
//! 3. the first-step `Δp ≈ 0` guard refuses a cold flow-free state, while the
//!    `Δp`-change check without that guard accepts it (why the guard is
//!    opt-in: a flow-free steady state really has `Δp ≈ 0`);
//! 4. a disabled criterion reproduces the legacy driver bit-for-bit;
//! 5. the soft headroom flag is set when a step uses more than half of
//!    `max_substeps`.

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

/// Serialise every test in this binary (MPI must not be entered from
/// parallel libtest threads under `--features mpi-routing`).
fn mpi_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

const NX: usize = 40;
const PHI: f64 = 0.14;
const U_IN: f64 = 5.0;
const P_OUT: f64 = 101_325.0;
const T0: f64 = 300.0;
const MU: f64 = 1.85e-5;

fn law() -> PermeabilityLaw {
    PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    }
}

/// Control volume whose MUSCL face stencils stay inside the domain,
/// enclosing the inlet plenum, the slab and the outlet section.
fn cv_spec() -> OpenChannelCvSpec {
    OpenChannelCvSpec::x_span(2, NX - 2)
}

/// Loose residual tolerances under which the residual test alone is met on a
/// cold start before the flow is established.
fn loose_cfg(max_substeps: usize) -> QuasiSteadyConfig {
    QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::None,
        max_substeps,
        min_substeps: 20,
        check_interval: 25,
        consecutive_checks: 2,
        rel_residual_tol: 2e-1,
        abs_residual_tol: 1.5,
        state_change_tol: 1e-4,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    }
}

/// Build the DF channel. `u_init` is the initial gas velocity (0 = at rest),
/// `u_in` the inlet velocity; `physical` is registered on the CFD App if set.
fn build_parent(
    u_init: f64,
    u_in: f64,
    qs_cfg: QuasiSteadyConfig,
    physical: Option<QuasiSteadyPhysicalConvergence>,
) -> (App, usize, usize, f64) {
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / NX as f64;
    let slab_i0 = NX / 4;
    let slab_i1 = (3 * NX) / 4;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let eps = 1.0 - PHI;
    let rho_in = P_OUT / (R_GAS * T0);
    let dt_solid = 0.5;

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: PHI * dx * area,
        });
    }
    let mut peri = build_peri_subapp(&pts, 1500.0, dt_solid);
    peri.add_update_system(apply_interphase_forces_system, ParticleSimScheduleSet::Force);

    let cfg_mesh = UniformMeshConfig {
        nx: NX,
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
            t: T0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: P_OUT });
    for side in [
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ] {
        bcs.set(side, SlipWall);
    }

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 { eps } else { 1.0 };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_init / e, 0.0, 0.0, P_OUT, T0)) * e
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
    if let Some(p) = physical {
        cfd.add_resource(p);
    }

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: MU,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let parent = couple_peri_cfd_momentum_quasi_steady(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law()),
        dt_solid,
        qs_cfg,
    );
    (parent, slab_i0, slab_i1, slab_len)
}

fn run_step(parent: &mut App) -> QuasiSteadyReport {
    parent.run();
    parent
        .get_resource_ref::<QuasiSteadyDriverState>()
        .unwrap()
        .last_report
        .unwrap()
}

/// `(dp_sim, dp_analytic)` across the slab, sampled 3 cells outside it.
fn slab_dp(parent: &App, slab_i0: usize, slab_i1: usize, slab_len: f64) -> (f64, f64) {
    let (dp_sim, p_dn, mdot_mid) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64)>(parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, (f64, f64, f64)>(parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c_up = mesh.idx_raw(slab_i0 - 3 + ng, ng, ng);
                let c_dn = mesh.idx_raw(slab_i1 + 3 + ng, ng, ng);
                let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                let p_u = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                let p_d = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                (p_u - p_d, p_d, state.u[c_mid].rho_u)
            })
        });
    let dp_analytic =
        compressible_darcy_forchheimer_dp(law(), 1.0 - PHI, slab_len, mdot_mid, MU, T0, p_dn);
    (dp_sim, dp_analytic)
}

/// Up/downstream solver face-flux mismatch over `cv_spec()`.
fn cv_mass_mismatch(parent: &App) -> f64 {
    let grid = inspect_subapp_resource::<UniformMesh, GlobalUniformGrid>(
        parent,
        "cfd",
        GlobalUniformGrid::from_serial_mesh,
    );
    let f = measure_subapp_open_channel_cv_fluxes_muscl(
        &CommHandle::serial(),
        parent,
        "cfd",
        &grid,
        &cv_spec(),
    );
    f.steady_mass_rel_imbalance()
}

#[test]
fn cold_start_residual_only_stops_on_unestablished_flow_physical_criterion_refuses() {
    let _mpi = mpi_test_guard();

    // (1) Residual test only: the defect.
    let (mut legacy, i0, i1, len) = build_parent(0.0, U_IN, loose_cfg(20_000), None);
    let rep_l = run_step(&mut legacy);
    let (dp_l, dp_ref_l) = slab_dp(&legacy, i0, i1, len);
    let mis_l = cv_mass_mismatch(&legacy);
    eprintln!(
        "legacy: converged={} substeps={} res_ratio={:.3e} dp_sim={dp_l:.3} dp_DF={dp_ref_l:.3} cv_mismatch={mis_l:.3e}",
        rep_l.converged, rep_l.substeps, rep_l.residual_ratio
    );
    assert!(rep_l.converged && !rep_l.diverged, "{rep_l:?}");
    assert_eq!(rep_l.residual_criterion_met_at, Some(rep_l.substeps));
    assert_eq!(rep_l.physical_refusals, 0);
    assert!(rep_l.mass_flux_rel_imbalance.is_nan());
    // The stop is premature: flow not established through the channel.
    assert!(
        mis_l > 0.1,
        "expected the residual-only stop to leave a large up/downstream mass-flux mismatch, got {mis_l:.3e}"
    );

    // (2) Same tolerances plus the physical criterion.
    let phys = QuasiSteadyPhysicalConvergence::through_flow(cv_spec());
    let (mut fixed, i0, i1, len) = build_parent(0.0, U_IN, loose_cfg(20_000), Some(phys));
    let rep_p = run_step(&mut fixed);
    let (dp_p, dp_ref_p) = slab_dp(&fixed, i0, i1, len);
    let mis_p = cv_mass_mismatch(&fixed);
    eprintln!(
        "physical: converged={} substeps={} refusals={} residual_met_at={:?} imbalance={:.3e} dF={:.3e} dp_rel={:.3e} dp_sim={dp_p:.3} dp_DF={dp_ref_p:.3} cv_mismatch={mis_p:.3e} headroom_exceeded={}",
        rep_p.converged,
        rep_p.substeps,
        rep_p.physical_refusals,
        rep_p.residual_criterion_met_at,
        rep_p.mass_flux_rel_imbalance,
        rep_p.mass_flux_rel_change,
        rep_p.pressure_spread_rel,
        rep_p.headroom_exceeded
    );
    assert!(rep_p.converged && !rep_p.diverged, "{rep_p:?}");
    assert_eq!(rep_p.macro_step_index, 0);
    assert!(rep_p.physical_refusals > 0, "{rep_p:?}");
    assert_eq!(rep_p.residual_criterion_met_at, Some(rep_l.substeps));
    assert!(rep_p.substeps > rep_l.substeps);
    assert!(rep_p.mass_flux_rel_imbalance <= 1e-3, "{rep_p:?}");
    assert!(mis_p <= 1e-3, "cv mismatch {mis_p:.3e}");
    let err = (dp_p - dp_ref_p).abs() / dp_ref_p.abs();
    assert!(
        err < 0.02,
        "physical-criterion stop must reach the DF steady state: dp_sim={dp_p:.3} dp_DF={dp_ref_p:.3} err={err:.4}"
    );

    // Second macro step: warm, guard not applied, converges quickly.
    let rep_p2 = run_step(&mut fixed);
    assert_eq!(rep_p2.macro_step_index, 1);
    assert!(rep_p2.converged, "{rep_p2:?}");
    assert!(rep_p2.substeps < rep_p.substeps);
}

#[test]
fn first_step_dp_guard_refuses_cold_flow_free_state_and_is_opt_in() {
    let _mpi = mpi_test_guard();
    // Gas at rest, inlet velocity 0: the true steady state has Δp ≈ 0 and no
    // flux, so the residual test is met immediately.
    let cfg = loose_cfg(400);

    let dp_change_only = QuasiSteadyPhysicalConvergence {
        dp_change_tol: Some(1e-4),
        ..QuasiSteadyPhysicalConvergence::disabled()
    };
    let (mut a, ..) = build_parent(0.0, 0.0, cfg, Some(dp_change_only));
    let rep_a = run_step(&mut a);
    eprintln!("no guard: {rep_a:?}");
    assert!(rep_a.converged, "{rep_a:?}");
    assert!(rep_a.pressure_spread_rel < 1e-6, "{rep_a:?}");

    let guarded = QuasiSteadyPhysicalConvergence {
        first_step_min_rel_dp: Some(1e-6),
        ..dp_change_only
    };
    let (mut b, ..) = build_parent(0.0, 0.0, cfg, Some(guarded));
    let rep_b = run_step(&mut b);
    eprintln!("guard: {rep_b:?}");
    assert!(!rep_b.converged, "Δp≈0 on step 1 must refuse: {rep_b:?}");
    assert!(rep_b.physical_refusals > 0);
    assert!(rep_b.residual_criterion_met_at.is_some());
    assert!(rep_b.headroom_exceeded);
    // From step 2 on the guard no longer applies.
    let rep_b2 = run_step(&mut b);
    assert_eq!(rep_b2.macro_step_index, 1);
    assert!(rep_b2.converged, "{rep_b2:?}");
}

#[test]
fn disabled_criterion_reproduces_legacy_driver_and_headroom_flag() {
    let _mpi = mpi_test_guard();
    let cfg = QuasiSteadyConfig {
        rel_residual_tol: 1e-5,
        abs_residual_tol: 1e-3,
        state_change_tol: 1e-6,
        ..loose_cfg(40_000)
    };
    let (mut a, ..) = build_parent(U_IN, U_IN, cfg, None);
    let (mut b, ..) = build_parent(U_IN, U_IN, cfg, Some(QuasiSteadyPhysicalConvergence::disabled()));
    let ra = run_step(&mut a);
    let rb = run_step(&mut b);
    assert!(ra.converged);
    assert_eq!(ra.substeps, rb.substeps);
    assert_eq!(ra.final_residual_l2.to_bits(), rb.final_residual_l2.to_bits());
    assert_eq!(ra.final_state_change_l2.to_bits(), rb.final_state_change_l2.to_bits());
    assert_eq!(rb.physical_refusals, 0);
    assert!(rb.pressure_spread.is_nan());
    assert!(!ra.headroom_exceeded, "{ra:?}");

    // Same problem with a cap only slightly above the converged count: still
    // converged, but the soft headroom flag fires.
    let tight = QuasiSteadyConfig {
        max_substeps: ra.substeps + ra.substeps / 4,
        ..cfg
    };
    let (mut c, ..) = build_parent(U_IN, U_IN, tight, None);
    let rc = run_step(&mut c);
    assert!(rc.converged, "{rc:?}");
    assert_eq!(rc.substeps, ra.substeps);
    assert!(rc.headroom_exceeded, "{rc:?}");
}
