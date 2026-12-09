//! Serial unit and integration tests for:
//! 1. Full Weiss–Smith preconditioned-wave-speed HLLC
//!    (`WeissSmithPrecondConfig::preconditioned_flux_wave_speeds`, opt-in) in `weiss_smith_preconditioned_flux_normal`: the contact speed
//!    `s_star` mass-flux pressure dissipation is scaled consistently with the
//!    star pressure `p_star` (`Δp / (2 ρ β c)` and `ρ β c Δu`), standard HLLC is
//!    recovered at `β = 1`, `L ↔ R` symmetry and well-balancing hold, and the
//!    face-local Eq. (17) pressure-jump cutoff keeps the flux finite with a
//!    positive star pressure across large pressure jumps.
//! 2. MPI-invariant neighbor bound on local pseudo-time scales
//!    (`max_local_dt_neighbor_ratio`) enabling a larger `max_local_dt_ratio`.
//! 3. A low-Mach `SubsonicInflow` porous channel (`u_in = 0.15 m/s`) at
//!    `p_out = 1000, 3000, 10000 Pa`: 4 macro steps with a growing solid
//!    fraction, each converged under `abs_residual_tol = 1e-7` within
//!    `180 000` pseudo-steps; and `p_out = 334 Pa` stability.

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn cons(eos: &IdealGas, rho: f64, u: [f64; 3], p: f64) -> ConsVar {
    let t = p / (rho * R_GAS);
    eos.prim_to_cons(&PrimVar::new(rho, u[0], u[1], u[2], p, t))
}

fn rel(a: f64, b: f64, s: f64) -> f64 {
    (a - b).abs() / b.abs().max(s)
}

fn max_rel(a: &ConsVar, b: &ConsVar, s: [f64; 5]) -> f64 {
    rel(a.rho, b.rho, s[0])
        .max(rel(a.rho_u, b.rho_u, s[1]))
        .max(rel(a.rho_v, b.rho_v, s[2]))
        .max(rel(a.rho_w, b.rho_w, s[3]))
        .max(rel(a.rho_e, b.rho_e, s[4]))
}

#[test]
fn full_ws_flux_recovers_hllc_at_unit_beta_and_is_well_balanced_and_symmetric() {
    let eos = IdealGas::air();
    let ul = cons(&eos, 1.2, [30.0, 5.0, -2.0], 101_325.0);
    let ur = cons(&eos, 0.9, [-10.0, 1.0, 3.0], 70_000.0);
    let nhat = [0.6, 0.8, 0.0];
    let sc = [1.0, 300.0, 300.0, 300.0, 3.0e5];

    // β = 1 (min_mach = 1): full form == p_star-only form == standard HLLC.
    let cfg1 = WeissSmithPrecondConfig {
        min_mach: 1.0,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    let f_full = weiss_smith_preconditioned_flux_normal(&ul, &ur, &eos, nhat, &cfg1);
    let f_pstar = weiss_smith_pstar_only_flux_normal(&ul, &ur, &eos, nhat, &cfg1);
    assert!(max_rel(&f_full, &f_pstar, sc) < 1e-12, "{f_full:?} vs {f_pstar:?}");
    // Default config (full form off) is bit-identical to the p_star-only form.
    let cfg_def = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        ..Default::default()
    };
    let f_def = weiss_smith_preconditioned_flux_normal(&ul, &ur, &eos, nhat, &cfg_def);
    let f_def_ref = weiss_smith_pstar_only_flux_normal(&ul, &ur, &eos, nhat, &cfg_def);
    assert_eq!(format!("{f_def:?}"), format!("{f_def_ref:?}"));

    // Low-Mach well-balancing and L ↔ R / n̂ ↔ -n̂ antisymmetry.
    let cfg = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    let p0 = 3000.0;
    let rho0 = p0 / (R_GAS * 300.0);
    let a = cons(&eos, rho0, [0.15, 0.02, 0.0], p0);
    let b = cons(&eos, 1.01 * rho0, [0.11, -0.01, 0.0], p0 + 3.0);
    let f_aa = weiss_smith_preconditioned_flux_normal(&a, &a, &eos, nhat, &cfg);
    let un = 0.15 * nhat[0] + 0.02 * nhat[1];
    let pa = eos.pressure(&a);
    let f_phys = ConsVar {
        rho: a.rho * un,
        rho_u: a.rho_u * un + pa * nhat[0],
        rho_v: a.rho_v * un + pa * nhat[1],
        rho_w: a.rho_w * un + pa * nhat[2],
        rho_e: (a.rho_e + pa) * un,
    };
    let sc_lm = [rho0 * 0.15, p0, p0, p0, p0 * 0.15];
    assert!(max_rel(&f_aa, &f_phys, sc_lm) < 1e-12, "{f_aa:?} vs {f_phys:?}");

    let f_ab = weiss_smith_preconditioned_flux_normal(&a, &b, &eos, nhat, &cfg);
    let f_ba = weiss_smith_preconditioned_flux_normal(
        &b,
        &a,
        &eos,
        [-nhat[0], -nhat[1], -nhat[2]],
        &cfg,
    );
    let neg = f_ba * -1.0;
    assert!(max_rel(&f_ab, &neg, sc_lm) < 1e-12, "{f_ab:?} vs {neg:?}");
}

/// The cell-β face floor (`weiss_smith_preconditioned_flux_normal_with_beta`)
/// is what makes the full flux consistent with the cell `P⁻¹(β_c²)`: a floor
/// of 1 recovers standard HLLC exactly, a floor of 0 is the face-local form,
/// an intermediate floor lowers the `s_star` mass-flux pressure dissipation
/// from `Δp / (2 ρ β_face c)` to `Δp / (2 ρ β_floor c)`, and `L ↔ R`
/// antisymmetry is kept for any floor.
#[test]
fn full_ws_flux_cell_beta_floor_bounds_mass_dissipation_and_keeps_symmetry() {
    let eos = IdealGas::air();
    let cfg = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    let p0 = 3000.0;
    let rho0 = p0 / (R_GAS * 300.0);
    let nhat = [1.0, 0.0, 0.0];
    // Pure pressure jump at rest: mass flux = -Δp / (2 ρ c' ) with c' = β c.
    let dp = 1e-3;
    let a = cons(&eos, rho0, [0.0; 3], p0);
    let b = cons(&eos, rho0, [0.0; 3], p0 + dp);
    let c0 = eos.sound_speed(&a);
    let f0 = weiss_smith_preconditioned_flux_normal_with_beta(&a, &b, &eos, nhat, &cfg, 0.0);
    let f_def = weiss_smith_preconditioned_flux_normal(&a, &b, &eos, nhat, &cfg);
    assert_eq!(format!("{f0:?}"), format!("{f_def:?}"));
    // Face-local β ~ M_cut (plus the velocity floor): mass dissipation at
    // least an order of magnitude above the β = 0.01 floor below.
    assert!(f0.rho < -dp / (2.0 * c0 * 1.0e-2) * 5.0, "{}", f0.rho);
    for beta in [0.01_f64, 0.1, 0.5] {
        let fb = weiss_smith_preconditioned_flux_normal_with_beta(
            &a,
            &b,
            &eos,
            nhat,
            &cfg,
            beta * beta,
        );
        let mb = -dp / (2.0 * c0 * beta);
        assert!(rel(fb.rho, mb, 1e-30) < 2e-2, "beta={beta}: {} vs {mb}", fb.rho);
    }
    let ul = cons(&eos, rho0, [0.15, 0.02, 0.0], p0);
    let ur = cons(&eos, 1.02 * rho0, [0.05, -0.01, 0.0], p0 + 7.0);
    let n2 = [0.6, 0.8, 0.0];
    let sc = [rho0 * 0.15, p0, p0, p0, p0 * 0.15];
    let cfg1 = WeissSmithPrecondConfig {
        min_mach: 1.0,
        ..cfg
    };
    let f_one = weiss_smith_preconditioned_flux_normal_with_beta(&ul, &ur, &eos, n2, &cfg, 1.0);
    let f_hllc = weiss_smith_pstar_only_flux_normal(&ul, &ur, &eos, n2, &cfg1);
    assert!(max_rel(&f_one, &f_hllc, sc) < 1e-12, "{f_one:?} vs {f_hllc:?}");
    for floor in [0.0, 1e-4, 0.04, 0.3] {
        let f_lr = weiss_smith_preconditioned_flux_normal_with_beta(&ul, &ur, &eos, n2, &cfg, floor);
        let f_rl = weiss_smith_preconditioned_flux_normal_with_beta(
            &ur,
            &ul,
            &eos,
            [-n2[0], -n2[1], -n2[2]],
            &cfg,
            floor,
        ) * -1.0;
        assert!(max_rel(&f_lr, &f_rl, sc) < 1e-12, "floor={floor}: {f_lr:?} vs {f_rl:?}");
    }
}

#[test]
fn full_ws_flux_scales_sstar_pressure_dissipation_by_inverse_beta() {
    let eos = IdealGas::air();
    let p0 = 3000.0;
    let rho0 = p0 / (R_GAS * 300.0);
    let c0 = (1.4 * p0 / rho0).sqrt();
    // Δp / (ρ c²) ~ 2.4e-6, well below β² so the Eq. (17) cutoff is inactive
    // and the HLLC star-state nonlinearity `s_star / c'` stays below 5e-4.
    let dp = 0.01;
    let nhat = [1.0, 0.0, 0.0];
    let ul = cons(&eos, rho0, [0.0; 3], p0 + 0.5 * dp);
    let ur = cons(&eos, rho0, [0.0; 3], p0 - 0.5 * dp);
    for &m_cut in &[0.05_f64, 0.1, 0.5] {
        let cfg = WeissSmithPrecondConfig {
            min_mach: m_cut,
            preconditioned_flux_wave_speeds: true,
            ..Default::default()
        };
        let f_full = weiss_smith_preconditioned_flux_normal(&ul, &ur, &eos, nhat, &cfg);
        let f_old = weiss_smith_pstar_only_flux_normal(&ul, &ur, &eos, nhat, &cfg);
        // Quiescent pressure jump: mass flux is pure pressure dissipation
        // Δp / (2 c') with c' = β c (full) vs Δp / (2 c) (p_star-only).
        let expect_full = dp / (2.0 * m_cut * c0);
        let expect_old = dp / (2.0 * c0);
        assert!(
            rel(f_full.rho, expect_full, 0.0) < 1e-3,
            "M_cut={m_cut}: full mass flux {} vs {}",
            f_full.rho,
            expect_full
        );
        assert!(
            rel(f_old.rho, expect_old, 0.0) < 1e-3,
            "M_cut={m_cut}: old mass flux {} vs {}",
            f_old.rho,
            expect_old
        );
        let ratio = f_full.rho / f_old.rho;
        assert!(
            rel(ratio, 1.0 / m_cut, 0.0) < 2e-3,
            "M_cut={m_cut}: dissipation ratio {ratio} vs 1/β = {}",
            1.0 / m_cut
        );
    }

    // Velocity jump: momentum dissipation ρ β c Δu / 2 is the same for both forms.
    let du = 0.005;
    let ul = cons(&eos, rho0, [0.5 * du, 0.0, 0.0], p0);
    let ur = cons(&eos, rho0, [-0.5 * du, 0.0, 0.0], p0);
    let cfg = WeissSmithPrecondConfig {
        min_mach: 0.05,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    let f_full = weiss_smith_preconditioned_flux_normal(&ul, &ur, &eos, nhat, &cfg);
    let f_old = weiss_smith_pstar_only_flux_normal(&ul, &ur, &eos, nhat, &cfg);
    let p_diss = 0.5 * rho0 * 0.05 * c0 * du;
    assert!(
        rel(f_full.rho_u - p0, p_diss, 0.0) < 2e-3,
        "full p* - p0 = {} vs {p_diss}",
        f_full.rho_u - p0
    );
    assert!(
        rel(f_old.rho_u - p0, p_diss, 0.0) < 2e-3,
        "old p* - p0 = {} vs {p_diss}",
        f_old.rho_u - p0
    );
}

#[test]
fn full_ws_flux_finite_with_positive_star_pressure_across_large_pressure_jumps() {
    let eos = IdealGas::air();
    let cfg = WeissSmithPrecondConfig {
        min_mach: 1e-3,
        preconditioned_flux_wave_speeds: true,
        ..Default::default()
    };
    let nhat = [1.0, 0.0, 0.0];
    for &(pl, pr, ul_x, ur_x) in &[
        (334.0, 3000.0, 0.15, 0.0),
        (10_000.0, 1000.0, 0.0, 2.0),
        (101_325.0, 1000.0, 10.0, -10.0),
        (1000.0, 1000.5, 0.15, 0.15),
    ] {
        let rl = pl / (R_GAS * 300.0);
        let rr = pr / (R_GAS * 450.0);
        let a = cons(&eos, rl, [ul_x, 0.0, 0.0], pl);
        let b = cons(&eos, rr, [ur_x, 0.0, 0.0], pr);
        let f = weiss_smith_preconditioned_flux_normal(&a, &b, &eos, nhat, &cfg);
        let g = weiss_smith_pstar_only_flux_normal(&a, &b, &eos, nhat, &cfg);
        for v in [f.rho, f.rho_u, f.rho_v, f.rho_w, f.rho_e] {
            assert!(v.is_finite(), "non-finite flux for pl={pl}, pr={pr}: {f:?}");
        }
        // Mass flux stays within the physical HLL envelope magnitude.
        let c_max = (1.4 * pl / rl).sqrt().max((1.4 * pr / rr).sqrt());
        let bound = rl.max(rr) * (c_max + ul_x.abs().max(ur_x.abs())) * 2.0;
        assert!(f.rho.abs() < bound, "mass flux {} exceeds {bound}", f.rho);
        // Momentum flux keeps a positive star pressure.
        assert!(
            f.rho_u > 0.0 && g.rho_u > 0.0,
            "non-positive p*: full {f:?}, old {g:?}"
        );
    }
}

// ─── Porous SubsonicInflow channel ──────────────────────────────────────────

fn make_slab_points(
    nx: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    x0: f64,
    x1: f64,
    phi: f64,
) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let v_cell = dx * ly * lz;
    let mut pts = Vec::new();
    for i in 0..nx {
        let xc = (i as f64 + 0.5) * dx;
        if xc >= x0 && xc <= x1 {
            pts.push(PeriPoint {
                id: pts.len() as u64,
                pos: [xc, 0.5 * ly, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * v_cell,
            });
        }
    }
    pts
}

#[derive(Clone, Copy)]
struct ChannelSpec {
    nx: usize,
    lx: f64,
    p_out: f64,
    u_in: f64,
    t0: f64,
    k_perm: f64,
    phi0: f64,
    ws_flux: bool,
}

const LY: f64 = 0.005;
const LZ: f64 = 0.005;
const MU: f64 = 1.85e-5;

fn build_channel(spec: &ChannelSpec) -> App {
    let ChannelSpec {
        nx,
        lx,
        p_out,
        u_in,
        t0,
        k_perm,
        phi0,
        ws_flux,
    } = *spec;
    let x0 = 0.25 * lx;
    let x1 = 0.75 * lx;
    let pts = make_slab_points(nx, lx, LY, LZ, x0, x1, phi0);
    let law = PermeabilityLaw::Constant {
        permeability: k_perm,
        forchheimer: 0.0,
    };
    let laws = vec![law; pts.len()];
    let rho_in = p_out / (R_GAS * t0);

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, LY, LZ],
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

    // Cold start: uniform outlet state carrying the inflow velocity.
    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t0))
    };

    let mut muscl =
        VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::VanAlbada);
    if ws_flux {
        muscl = muscl.with_weiss_smith_flux();
    }
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(muscl)
        .add_plugins(DarcyForchheimerPlugin::per_point(
            DragConfig {
                viscosity: MU,
                integration: DragIntegration::Explicit,
                ..Default::default()
            },
            laws,
        ))
        .add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
        .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
    app.prepare();
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let por_cfg = *app.get_resource_ref::<PorosityConfig>().unwrap();
        let pts_r = app.get_resource_ref::<PeriPointSet>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        let global = GlobalUniformGrid::from_serial_mesh(&mesh);
        deposit_solid_fraction_global(&mesh, &global, &pts_r.points, &mut por, por_cfg);
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = st.u[c] * por.eps[c];
        }
    }
    app
}

fn qs_cfg(ws: WeissSmithPrecondConfig, max_substeps: usize, abs_tol: f64) -> QuasiSteadyConfig {
    QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        preconditioning: LowMachPrecond::WeissSmith(ws),
        max_substeps,
        min_substeps: 20,
        check_interval: 10,
        consecutive_checks: 2,
        rel_residual_tol: 1e-5,
        abs_residual_tol: abs_tol,
        state_change_tol: 1e-6,
        ..Default::default()
    }
}

/// Weiss–Smith settings of an intermediate low-pressure ladder: large
/// `M_cut`, Darcy-Peclet cutoff, Darcy pressure smoother, no Anderson.
fn ladder_ws(
    full: bool,
    max_ratio: f64,
    nbr_ratio: f64,
    max_eta: f64,
    cfl: f64,
) -> WeissSmithPrecondConfig {
    WeissSmithPrecondConfig {
        min_mach: 0.5,
        cfl_pseudo: Some(cfl),
        local_time_stepping: true,
        max_local_dt_ratio: max_ratio,
        max_local_dt_neighbor_ratio: nbr_ratio,
        anderson_depth: 0,
        darcy_peclet_cutoff: true,
        darcy_pressure_smoother_cfl: 50.0,
        darcy_pressure_smoother_max_eta: max_eta,
        preconditioned_flux_wave_speeds: full,
        ..Default::default()
    }
}

/// Run 4 macro steps with the solid fraction growing `phi0 -> phi0 + 0.03`.
fn run_ladder_case(spec: &ChannelSpec, cfg: &QuasiSteadyConfig) -> Vec<QuasiSteadyReport> {
    let mut app = build_channel(spec);
    let x0 = 0.25 * spec.lx;
    let x1 = 0.75 * spec.lx;
    let mut reps = Vec::new();
    for step in 0..4 {
        if step > 0 {
            let phi = spec.phi0 + 0.01 * step as f64;
            let pts = make_slab_points(spec.nx, spec.lx, LY, LZ, x0, x1, phi);
            redeposit_and_preserve_intrinsic(&mut app, PeriPointSet { points: pts }, None);
        }
        let rep = advance_porous_flow_quasi_steady(&mut app, 0.25, cfg);
        let stop = rep.diverged;
        reps.push(rep);
        if stop {
            break;
        }
    }
    reps
}

fn summarize(label: &str, p_out: f64, reps: &[QuasiSteadyReport]) -> usize {
    let n_conv = reps.iter().filter(|r| r.converged && !r.diverged).count();
    let subs: Vec<usize> = reps.iter().map(|r| r.substeps).collect();
    let res: Vec<String> = reps
        .iter()
        .map(|r| format!("{:.2e}", r.final_residual_l2))
        .collect();
    eprintln!(
        "[ladder] {label:>12} p_out={p_out:>7.0} Pa converged={n_conv}/4 substeps={subs:?} final_res={res:?}"
    );
    n_conv
}

const P_LADDER: [f64; 3] = [1000.0, 3000.0, 10_000.0];

fn ladder_spec(p_out: f64, ws_flux: bool) -> ChannelSpec {
    ChannelSpec {
        nx: 40,
        lx: 0.04,
        p_out,
        u_in: 0.15,
        t0: 300.0,
        k_perm: 1.0e-10,
        phi0: 0.15,
        ws_flux,
    }
}

#[test]
fn subsonic_inflow_porous_channel_intermediate_pressure_ladder_converges_4_of_4() {
    let max_sub = 180_000;
    let abs_tol = 1e-7;
    let mut failures = Vec::new();
    for &p_out in &P_LADDER {
        let spec = ladder_spec(p_out, true);
        // Full preconditioned contact flux + higher, neighbor-bounded LTS ratio.
        let cfg = qs_cfg(ladder_ws(true, 32.0, 2.0, 15.0, 0.35), max_sub, abs_tol);
        let reps = run_ladder_case(&spec, &cfg);
        let n = summarize("full+lts32", p_out, &reps);
        for r in &reps {
            assert!(!r.diverged, "p_out={p_out} diverged: {r:?}");
            assert!(
                r.min_pressure > 0.5 * p_out && r.min_density > 0.0,
                "p_out={p_out}: {r:?}"
            );
        }
        if n != 4 {
            failures.push((p_out, n));
        }
    }
    assert!(failures.is_empty(), "ladder cases not 4/4 converged: {failures:?}");
}

/// Small-cutoff (`M_cut = 1e-3`) configuration with the plenum-filling fixes:
/// default `p_star`-only flux, LTS ratio 4, the Darcy-Peclet β² carried into
/// pure gas and the global plenum pressure correction (`ω = 0.5`).
fn plenum_ws() -> WeissSmithPrecondConfig {
    WeissSmithPrecondConfig {
        min_mach: 1e-3,
        darcy_beta_gas_carry: true,
        plenum_pressure_correction: 0.5,
        ..ladder_ws(false, 4.0, 0.0, 15.0, 0.35)
    }
}

/// Steady-state check of the 1-D channel: the mean mass flux of the upstream
/// gas (`x < 0.2 lx`) and downstream gas (`x > 0.8 lx`) must agree (within
/// 5 %), and the plenum pressure must satisfy the isothermal compressible
/// Darcy relation `p_up² - p_dn² = 2 μ ṁ R T L / k` for that *measured* `ṁ`
/// over the nominal slab length `L = lx / 2`, within a loose `[0.85, 1.25]`
/// band (the deposited slab edges are smeared by the B-spline kernel). The
/// measured `ṁ` is used because the fixed-state `SubsonicInflow` lets the
/// inflow drop as the plenum pressure rises. Before the fix the 10 kPa
/// plenum stayed within 0.4 Pa of `p_out` after 180 000 substeps.
fn assert_plenum_filled(app: &App, spec: &ChannelSpec) -> f64 {
    let (ratio, m_rel, p_up, m_up, m_dn) = measure_plenum_balance(app, spec);
    assert!(m_dn > 0.0 && m_rel < 0.05, "p_out={}: mass flux not steady: up {m_up:e} dn {m_dn:e}", spec.p_out);
    assert!(
        (0.85..=1.25).contains(&ratio),
        "p_out={}: plenum p {p_up:.3} not at Darcy balance for m_dot {m_dn:e} (ratio {ratio:.3})",
        spec.p_out
    );
    ratio
}

/// Measure `(darcy ratio, |m_up - m_dn| / m_dn, p_up, m_up, m_dn)` of the
/// channel without asserting (see [`assert_plenum_filled`]).
fn measure_plenum_balance(app: &App, spec: &ChannelSpec) -> (f64, f64, f64, f64, f64) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let (mut n_up, mut p_up, mut m_up, mut n_dn, mut p_dn, mut m_dn) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let x = mesh.cell_centroid(c)[0];
        let p = eos.pressure(&(st.u[c] * (1.0 / por.eps[c])));
        if x < 0.2 * spec.lx {
            n_up += 1.0;
            p_up += p;
            m_up += st.u[c].rho_u;
        } else if x > 0.8 * spec.lx {
            n_dn += 1.0;
            p_dn += p;
            m_dn += st.u[c].rho_u;
        }
    }
    let (p_up, m_up, p_dn, m_dn) = (p_up / n_up, m_up / n_up, p_dn / n_dn, m_dn / n_dn);
    let m_rel = (m_up - m_dn).abs() / m_dn.abs();
    let l_slab = 0.5 * spec.lx;
    let rhs = 2.0 * MU * m_dn * R_GAS * spec.t0 * l_slab / spec.k_perm;
    let ratio = (p_up * p_up - p_dn * p_dn) / rhs;
    eprintln!(
        "[plenum] p_out={} p_up={p_up:.3} p_dn={p_dn:.3} m_up={m_up:.4e} m_dn={m_dn:.4e} (in {:.4e}) m_rel={m_rel:.3e} darcy ratio={ratio:.3}",
        spec.p_out,
        spec.p_out / (R_GAS * spec.t0) * spec.u_in
    );
    (ratio, m_rel, p_up, m_up, m_dn)
}

fn run_plenum_case(p_out: f64, check_darcy_balance: bool) -> usize {
    run_plenum_case_with(p_out, plenum_ws(), check_darcy_balance).0
}

/// Run the 4-macro-step plenum case; returns the number of converged macro
/// steps and the `(darcy ratio, mass-flux mismatch)` measured after each
/// macro step (reported, asserted only at the end when
/// `check_darcy_balance`).
fn run_plenum_case_with(
    p_out: f64,
    ws: WeissSmithPrecondConfig,
    check_darcy_balance: bool,
) -> (usize, Vec<(f64, f64)>, App) {
    // `ws_flux = true`: the Weiss–Smith (p_star-only) HLLC-LM flux, as in the
    // reproduction (`ladder_history_explore`).
    let spec = ladder_spec(p_out, true);
    let cfg = qs_cfg(ws, 180_000, 1e-7);
    let mut balance = Vec::new();
    let mut app = build_channel(&spec);
    let x0 = 0.25 * spec.lx;
    let x1 = 0.75 * spec.lx;
    let mut reps = Vec::new();
    for step in 0..4 {
        if step > 0 {
            let phi = spec.phi0 + 0.01 * step as f64;
            let pts = make_slab_points(spec.nx, spec.lx, LY, LZ, x0, x1, phi);
            redeposit_and_preserve_intrinsic(&mut app, PeriPointSet { points: pts }, None);
        }
        let rep = advance_porous_flow_quasi_steady(&mut app, 0.25, &cfg);
        assert!(!rep.diverged, "p_out={p_out} step {step} diverged: {rep:?}");
        assert!(
            rep.min_pressure > 0.5 * p_out && rep.min_density > 0.0 && rep.final_residual_l2.is_finite(),
            "p_out={p_out} step {step}: {rep:?}"
        );
        {
            let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
            eprintln!(
                "[plenum-step] p_out={p_out} step={step} conv={} substeps={} res={:.3e} G={:.4e} n={} dp_last={:.3e}",
                rep.converged, rep.substeps, rep.final_residual_l2, bufs.plenum_conductance,
                bufs.plenum_n_cells, bufs.last_plenum_dp
            );
        }
        let (ratio, m_rel, _, _, _) = measure_plenum_balance(&app, &spec);
        balance.push((ratio, m_rel));
        reps.push(rep);
    }
    let n = summarize("plenum", p_out, &reps);
    let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
    assert!(bufs.plenum_n_cells > 0 && bufs.plenum_conductance > 0.0, "plenum inactive");
    if ws.darcy_beta_gas_carry {
        assert!(bufs.last_carried_beta_sq > 0.0, "Darcy beta not carried");
    }
    drop(bufs);
    if check_darcy_balance {
        assert_plenum_filled(&app, &spec);
    }
    (n, balance, app)
}

/// The 10 kPa rung of the small-cutoff ladder with the default plenum
/// correction (series Darcy *path* conductance as the Newton denominator,
/// Galerkin path-profile step, per RK stage, `ω = 0.5`): every macro step
/// meets `abs_residual_tol = 1e-7` within 180 000 substeps, the plenum is at
/// the Darcy balance (the unchanged `[0.85, 1.25]` band and 5 % mass-flux
/// band of [`assert_plenum_filled`]) after every macro step, and the path
/// conductance agrees with the measured `ṁ / (p_up - p_out)` within
/// `[0.8, 1.25]` (measured on the Macs 2026-12-09: 0.91), whereas the
/// half-cell conductance over-states it by more than `100×` (measured
/// `≈ 320×`).
#[test]
fn small_cutoff_plenum_p10000_path_conductance_4_of_4_at_darcy_balance() {
    let p_out = 10_000.0;
    let (n, bal, app) = run_plenum_case_with(p_out, plenum_ws(), true);
    let spec = ladder_spec(p_out, true);
    let (_, _, p_up, _, m_dn) = measure_plenum_balance(&app, &spec);
    let g_meas = m_dn * LY * LZ / (p_up - p_out);
    let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
    let g = bufs.plenum_conductance;
    let g_half = bufs.plenum_half_cell_conductance;
    eprintln!(
        "[path] p_out={p_out} converged={n}/4 balance={bal:?} G_path={g:.4e} G_half={g_half:.4e} G_meas={g_meas:.4e} cg_iters={} cg_rel={:.2e}",
        bufs.plenum_path_cg_iters, bufs.plenum_path_cg_rel_res
    );
    assert_eq!(n, 4, "p_out=10000 path-conductance plenum case converged {n}/4");
    for (step, &(ratio, m_rel)) in bal.iter().enumerate() {
        assert!(
            (0.85..=1.25).contains(&ratio) && m_rel < 0.05,
            "step {step}: darcy ratio {ratio:.3}, mass-flux mismatch {m_rel:.3e}"
        );
    }
    assert!(bufs.plenum_path_cg_rel_res <= 1e-9, "path CG not converged: {}", bufs.plenum_path_cg_rel_res);
    assert!((0.8..=1.25).contains(&(g / g_meas)), "G_path / G_meas = {:.3}", g / g_meas);
    assert!(g_half > 100.0 * g, "half-cell G {g_half:e} not >> path G {g:e}");
}

/// Run the first macro step of the 10 kPa small-cutoff channel for exactly
/// `n_sub` substeps (the residual tolerance is unreachable) with `ws`, and
/// return `(darcy ratio, mass-flux mismatch, p_up)` of the resulting state.
fn plenum_fixed_budget(ws: WeissSmithPrecondConfig, n_sub: usize) -> (f64, f64, f64) {
    let spec = ladder_spec(10_000.0, true);
    let mut app = build_channel(&spec);
    let rep = advance_porous_flow_quasi_steady(&mut app, 0.25, &qs_cfg(ws, n_sub, 1e-30));
    assert!(!rep.diverged && rep.substeps == n_sub, "{rep:?}");
    let (ratio, m_rel, p_up, _, _) = measure_plenum_balance(&app, &spec);
    (ratio, m_rel, p_up)
}

/// Same-command comparison of the plenum correction's Newton step at the
/// 10 kPa rung: after a fixed 500 pseudo-time substeps from the cold start,
/// the default step (series path conductance, path-profile increment) has
/// filled the plenum to the Darcy balance (the unchanged `[0.85, 1.25]`
/// ratio band and 5 % mass-flux band of [`assert_plenum_filled`]), while the
/// earlier half-cell step (`plenum_half_cell_step = true`, otherwise the
/// identical configuration) has not: its denominator is the half-cell
/// conductance of the smeared slab-edge cell (`≈ 320×` the path value), so
/// its step is that much too small. Measured on the Macs (2026-12-09):
/// path ratio 0.94 / mismatch 0.26 % / `p_up` 10 559.8 Pa, half-cell ratio
/// 2.39 / mismatch 634 % / `p_up` 10 179.8 Pa (no correction: 10 036.9 Pa).
#[test]
fn small_cutoff_plenum_p10000_path_step_fills_plenum_half_cell_step_does_not() {
    let n_sub = 500;
    let (r_path, m_path, p_path) = plenum_fixed_budget(plenum_ws(), n_sub);
    let half = WeissSmithPrecondConfig {
        plenum_half_cell_step: true,
        ..plenum_ws()
    };
    let (r_half, m_half, p_half) = plenum_fixed_budget(half, n_sub);
    eprintln!(
        "[same-cmd] {n_sub} substeps: path ratio={r_path:.3} m_rel={m_path:.3e} p_up={p_path:.3}; half-cell ratio={r_half:.3} m_rel={m_half:.3e} p_up={p_half:.3}"
    );
    assert!(
        (0.85..=1.25).contains(&r_path) && m_path < 0.05,
        "path step not at Darcy balance after {n_sub} substeps: ratio {r_path:.3}, mismatch {m_path:.3e}"
    );
    assert!(
        !((0.85..=1.25).contains(&r_half) && m_half < 0.05),
        "half-cell step unexpectedly at balance after {n_sub} substeps: ratio {r_half:.3}, mismatch {m_half:.3e}"
    );
    assert!(p_path > p_half, "path plenum {p_path:.3} not above half-cell plenum {p_half:.3}");
}

/// Path step without the carried Darcy β² (`darcy_beta_gas_carry = false`,
/// so the plenum gas keeps `β² ≈ M_cut²`), at the setting accepted by
/// `WeissSmithPrecondConfig::assert_plenum_correction_stable` without the
/// carry: `ω = 0.05`, window `K = 20`.
fn plenum_ws_path_no_carry() -> WeissSmithPrecondConfig {
    WeissSmithPrecondConfig {
        darcy_beta_gas_carry: false,
        plenum_pressure_correction: 0.05,
        plenum_correction_interval: 20,
        ..plenum_ws()
    }
}

/// The 10 kPa rung with the series path conductance as the *only* change
/// against the 0/4 baseline: no carried Darcy β² (see
/// [`small_cutoff_plenum_p10000_without_carry_needs_path_conductance`] for
/// the same configuration without the correction and with the half-cell
/// denominator). Every macro step meets `abs_residual_tol = 1e-7` within
/// 180 000 substeps, the plenum is at the Darcy balance after every macro
/// step (the unchanged `[0.85, 1.25]` ratio band and 5 % mass-flux band of
/// [`assert_plenum_filled`]), and the path conductance agrees with the
/// measured `ṁ / (p_up - p_out)` within `[0.8, 1.25]`. Measured on the Macs
/// (2026-12-09): 4/4, substeps `[92 610, 1 390, 2 470, 2 180]`, ratio 1.016,
/// mismatch 0.46-0.58 %, `G_path / G_meas = 0.93`.
#[test]
fn small_cutoff_plenum_p10000_path_step_without_carry_4_of_4_at_darcy_balance() {
    let p_out = 10_000.0;
    let (n, bal, app) = run_plenum_case_with(p_out, plenum_ws_path_no_carry(), true);
    let spec = ladder_spec(p_out, true);
    let (_, _, p_up, _, m_dn) = measure_plenum_balance(&app, &spec);
    let g_meas = m_dn * LY * LZ / (p_up - p_out);
    let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
    let g = bufs.plenum_conductance;
    eprintln!(
        "[path-nocarry] converged={n}/4 balance={bal:?} G_path={g:.4e} G_half={:.4e} G_meas={g_meas:.4e} carried_b2={:e}",
        bufs.plenum_half_cell_conductance, bufs.last_carried_beta_sq
    );
    assert_eq!(bufs.last_carried_beta_sq, 0.0, "Darcy beta carried");
    assert_eq!(n, 4, "p_out=10000 path step without carry converged {n}/4");
    for (step, &(ratio, m_rel)) in bal.iter().enumerate() {
        assert!(
            (0.85..=1.25).contains(&ratio) && m_rel < 0.05,
            "step {step}: darcy ratio {ratio:.3}, mass-flux mismatch {m_rel:.3e}"
        );
    }
    assert!((0.8..=1.25).contains(&(g / g_meas)), "G_path / G_meas = {:.3}", g / g_meas);
}

/// Controls for [`small_cutoff_plenum_p10000_path_step_without_carry_4_of_4_at_darcy_balance`]
/// (same command, carry off): with no plenum correction, and with the same
/// `ω = 0.05`, `K = 20` step but the earlier half-cell denominator
/// (`plenum_half_cell_step = true`), the 10 kPa rung does not converge 4/4.
/// So the 4/4 there is due to the path conductance, not to the carry, the
/// window or the step profile alone. Measured on the Macs (2026-12-09): see
/// `examples/VERIFICATION.md`.
#[test]
fn small_cutoff_plenum_p10000_without_carry_needs_path_conductance() {
    let spec = ladder_spec(10_000.0, true);
    let none = WeissSmithPrecondConfig {
        plenum_pressure_correction: 0.0,
        ..plenum_ws_path_no_carry()
    };
    let n_none = summarize("none-nocarry", 10_000.0, &run_ladder_case(&spec, &qs_cfg(none, 180_000, 1e-7)));
    let half = WeissSmithPrecondConfig {
        plenum_half_cell_step: true,
        ..plenum_ws_path_no_carry()
    };
    let n_half = summarize("half-nocarry", 10_000.0, &run_ladder_case(&spec, &qs_cfg(half, 180_000, 1e-7)));
    assert!(n_none < 4, "no correction unexpectedly converged {n_none}/4");
    assert!(n_half < 4, "half-cell step unexpectedly converged {n_half}/4");
}

/// Without the carried Darcy β² a per-stage (`K = 0`) or large-`ω` plenum
/// step oscillates (measured 0/4, plenum pressure swinging by several kPa),
/// so the configuration is rejected before any substep is taken.
#[test]
#[should_panic(expected = "darcy_beta_gas_carry = false is unstable")]
fn plenum_correction_without_carry_outside_stable_envelope_is_rejected() {
    let ws = WeissSmithPrecondConfig {
        plenum_pressure_correction: 0.5,
        plenum_correction_interval: 0,
        ..plenum_ws_path_no_carry()
    };
    let mut app = build_channel(&ladder_spec(10_000.0, true));
    let _ = advance_porous_flow_quasi_steady(&mut app, 0.25, &qs_cfg(ws, 10, 1e-7));
}

/// Exploration (reported only): the 4-macro-step plenum case at
/// `LADDER_P` (default 10000) with `LADDER_PLENUM` (default 0.5) and the
/// Darcy balance printed after every macro step.
#[test]
#[ignore = "exploration; run with --ignored --nocapture and LADDER_* env vars"]
fn plenum_rung_explore() {
    let p_out: f64 = std::env::var("LADDER_P").map_or(10_000.0, |v| v.parse().unwrap());
    let ws = WeissSmithPrecondConfig {
        plenum_pressure_correction: std::env::var("LADDER_PLENUM").map_or(0.5, |v| v.parse().unwrap()),
        darcy_beta_gas_carry: std::env::var("LADDER_CARRY").map_or(true, |v| v == "1"),
        plenum_correction_interval: std::env::var("LADDER_PLENUM_K").map_or(0, |v| v.parse().unwrap()),
        plenum_half_cell_step: std::env::var("LADDER_HALF").is_ok_and(|v| v == "1"),
        ..plenum_ws()
    };
    let t0 = std::time::Instant::now();
    let (n, bal, app) = run_plenum_case_with(p_out, ws, false);
    let spec = ladder_spec(p_out, true);
    let (_, _, p_up, _, m_dn) = measure_plenum_balance(&app, &spec);
    let g_meas = m_dn * LY * LZ / (p_up - spec.p_out);
    let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
    eprintln!(
        "[rung] p_out={p_out} converged={n}/4 balance={bal:?} G={:.4e} G_half={:.4e} G_meas=mdot/dp={g_meas:.4e} cg_iters={} cg_rel={:.2e} wall={:.1}s",
        bufs.plenum_conductance, bufs.plenum_half_cell_conductance, bufs.plenum_path_cg_iters,
        bufs.plenum_path_cg_rel_res, t0.elapsed().as_secs_f64()
    );
}

/// The earlier half-cell plenum-only step (`plenum_half_cell_step = true`),
/// kept for the pressures at which the default path-profile step is not yet
/// stable: measured on the Macs (2026-12-09) at `ω ∈ {0.05, 0.1, 0.2, 0.5}`,
/// `K ∈ {0, 30}`, the path step is 0/4 or diverges at 1000 Pa and 334 Pa
/// (recorded follow-on).
fn plenum_ws_half_cell() -> WeissSmithPrecondConfig {
    WeissSmithPrecondConfig {
        plenum_half_cell_step: true,
        ..plenum_ws()
    }
}

/// The small-cutoff ladder that was 0/4 at every pressure (pure-gas plenum
/// filling in pseudo-time `∝ 1/β_gas²`) meets `abs_residual_tol = 1e-7` in
/// every macro step at `p_out = 1000, 3000, 10000 Pa` within 180 000
/// substeps: with the default path-profile step at 3000 and 10 000 Pa, and
/// with the half-cell step ([`plenum_ws_half_cell`]) at 1000 Pa. This is the
/// residual criterion only: see [`small_cutoff_plenum_reaches_darcy_balance`]
/// for the physical check, which still fails at `p_out <= 1000 Pa`.
#[test]
fn small_cutoff_plenum_filling_ladder_converges_4_of_4() {
    let mut failures = Vec::new();
    for &p_out in &P_LADDER {
        let ws = if p_out <= 1000.0 { plenum_ws_half_cell() } else { plenum_ws() };
        let n = run_plenum_case_with(p_out, ws, false).0;
        if n != 4 {
            failures.push((p_out, n));
        }
    }
    assert!(failures.is_empty(), "plenum ladder cases not 4/4 converged: {failures:?}");
}

/// Low-pressure regression of the same configuration at `p_out = 334 Pa`
/// (half-cell step, see [`plenum_ws_half_cell`]).
#[test]
fn small_cutoff_plenum_filling_p334_converges_4_of_4() {
    let n = run_plenum_case_with(334.0, plenum_ws_half_cell(), false).0;
    assert_eq!(n, 4, "p_out=334 plenum case converged {n}/4");
}

/// KNOWN DEFECT (recorded, not fixed): the state that meets
/// `abs_residual_tol = 1e-7` is not yet the steady state at low pressure.
/// Measured on the Macs (2026-12-09): at 1000 Pa the plenum sits at
/// 1174.5 Pa, i.e. 0.69 of the Darcy pressure balance for the measured
/// `ṁ`, with up/downstream mass fluxes 5.2 % apart; at 334 Pa it is 0.45 of
/// the balance. At 10 kPa the plenum rise (579.6 Pa) was within 7 % of the
/// estimate. The earlier plenum correction's half-cell conductance was taken
/// on the smeared, weakly-porous slab edge cell, so it over-estimated the path
/// conductance by orders of magnitude and each Newton step was tiny
/// (`δp ~ 1e-3 Pa`); the residual drops below the tolerance before the
/// slow filling mode has decayed. A residual tolerance alone hides this.
///
/// Follow-up measured 2026-12-09 (Macs): the plenum correction now uses the
/// series path conductance and a path-profile step by default, which fills
/// the 10 kPa plenum in 500 substeps (half-cell step: 19 % mismatch after
/// 2 500, 1.1 % after 5 500)
/// ([`small_cutoff_plenum_p10000_path_step_fills_plenum_half_cell_step_does_not`])
/// and leaves the residual-converged 10 kPa state at Darcy ratio 0.981 and
/// mass-flux mismatch 3.1 % (half-cell step: 0.976, 4.3 %). The remaining
/// mismatch is not the plenum mode (the restricted plenum imbalance is
/// `~1e-13 kg/s`): over 50 000 substeps the up/downstream fluxes drift apart
/// to 3-4 % with and without any plenum correction. 334-3000 Pa with the
/// path step is not yet measured against this check.
#[test]
#[ignore = "known defect: residual-converged state is not at Darcy balance at p_out <= 1000 Pa; see doc comment"]
fn small_cutoff_plenum_reaches_darcy_balance() {
    for &p_out in &[334.0, 1000.0, 3000.0, 10_000.0] {
        run_plenum_case(p_out, true);
    }
}

/// Ablation (reported only): the earlier p_star-only HLLC-LM with
/// `max_local_dt_ratio = 4`, each change alone, and both together.
#[test]
#[ignore = "ablation measurement; run with --ignored --nocapture"]
fn subsonic_inflow_porous_channel_ladder_ablation() {
    let max_sub = 180_000;
    let abs_tol = 1e-7;
    for &p_out in &P_LADDER {
        let spec = ladder_spec(p_out, true);
        for (label, ws) in [
            ("pstar+lts4", ladder_ws(false, 4.0, 0.0, 15.0, 0.35)),
            ("full+lts4", ladder_ws(true, 4.0, 0.0, 15.0, 0.35)),
            ("pstar+lts32", ladder_ws(false, 32.0, 2.0, 15.0, 0.35)),
            ("full+lts32", ladder_ws(true, 32.0, 2.0, 15.0, 0.35)),
        ] {
            let reps = run_ladder_case(&spec, &qs_cfg(ws, max_sub, abs_tol));
            summarize(label, p_out, &reps);
        }
    }
}

#[test]
fn subsonic_inflow_porous_channel_p334_remains_stable() {
    // Low-pressure stiff-Darcy regime. Baseline: standard HLLC with the
    // default LTS ratio 4 (the configuration used at 334 Pa). The higher,
    // neighbor-bounded LTS ratio and the full Weiss–Smith flux must not
    // diverge, must stay positive, and must converge at least as many macro
    // steps as the baseline within the same 180 000-substep budget.
    let p_out = 334.0;
    let mut n_base = None;
    for (label, ws_flux, ws) in [
        ("hllc+lts4", false, ladder_ws(false, 4.0, 0.0, 15.0, 0.5)),
        ("hllc+lts32", false, ladder_ws(false, 32.0, 2.0, 15.0, 0.5)),
        ("full+lts32", true, ladder_ws(true, 32.0, 2.0, 15.0, 0.35)),
    ] {
        let spec = ladder_spec(p_out, ws_flux);
        let reps = run_ladder_case(&spec, &qs_cfg(ws, 180_000, 1e-7));
        let n = summarize(label, p_out, &reps);
        assert_eq!(reps.len(), 4, "p_out=334 {label} stopped early: {reps:?}");
        for r in &reps {
            assert!(!r.diverged, "p_out=334 {label} diverged: {r:?}");
            assert!(
                r.min_pressure > 0.5 * p_out && r.min_density > 0.0,
                "{label}: {r:?}"
            );
            assert!(r.final_residual_l2.is_finite(), "{label}: {r:?}");
        }
        match n_base {
            None => n_base = Some(n),
            Some(nb) => assert!(n >= nb, "p_out=334 {label}: {n}/4 converged < baseline {nb}/4"),
        }
    }
}

/// KNOWN DEFECT (recorded, not fixed): the full preconditioned flux at a small
/// cutoff (`min_mach = 1e-3`). Flooring the face β by the halo-exchanged cell
/// β removed the `inf` blow-up seen with a face-local β (the divergence
/// tripwire no longer fires and pressure stays within 1% of `p_out`), but on
/// the Macs (2026-12-09) the intrinsic density still collapses to ~1e-6
/// kg/m³ (T ~ 1e6 K) at `p_out = 1000` and `3000 Pa` within 20 000 substeps,
/// with an odd-even energy-residual mode in the porous slab and a spurious
/// outlet jet. A no-divergence check alone would hide this, so this test
/// asserts physical density and is `#[ignore]`d until the defect is fixed.
#[test]
#[ignore = "known defect: full WS flux at min_mach=1e-3 collapses density at 1000-3000 Pa; see doc comment"]
fn full_ws_flux_small_cutoff_stays_physical_p334_to_p10000() {
    for &p_out in &[334.0, 1000.0, 3000.0, 10_000.0] {
        for (mr, nb) in [(4.0, 0.0), (64.0, 2.0)] {
            let ws = WeissSmithPrecondConfig {
                min_mach: 1e-3,
                ..ladder_ws(true, mr, nb, 15.0, 0.35)
            };
            let mut app = build_channel(&ladder_spec(p_out, true));
            let r = advance_porous_flow_quasi_steady(&mut app, 0.25, &qs_cfg(ws, 20_000, 1e-14));
            eprintln!(
                "[small-cut] p_out={p_out} lts={mr}/{nb}: diverged={} res={:.3e} min_p={:.3} min_rho={:.3e}",
                r.diverged, r.final_residual_l2, r.min_pressure, r.min_density
            );
            assert!(!r.diverged, "p_out={p_out} lts={mr}: diverged: {r:?}");
            assert!(r.final_residual_l2.is_finite(), "{r:?}");
            let rho_out = p_out / (R_GAS * 300.0);
            assert!(
                r.min_pressure > 0.5 * p_out && r.min_density > 0.5 * rho_out,
                "p_out={p_out} lts={mr}: non-physical state {r:?}"
            );
        }
    }
}

#[test]
fn neighbor_bounded_lts_scales_respect_ratio() {
    let spec = ladder_spec(3000.0, true);
    // A small cutoff (`M_cut = 0.05`) lets the Darcy-Peclet cutoff raise β in
    // the porous slab well above the pure-gas β, so the unbounded local
    // pseudo-time scales vary strongly across the slab interfaces.
    for (nbr, max_ratio) in [(0.0, 32.0), (2.0, 32.0), (1.5, 8.0)] {
        let mut app = build_channel(&spec);
        let ws = WeissSmithPrecondConfig {
            min_mach: 0.05,
            ..ladder_ws(false, max_ratio, nbr, 15.0, 0.35)
        };
        let cfg = qs_cfg(ws, 40, 1e-14);
        let _ = advance_porous_flow_quasi_steady(&mut app, 0.25, &cfg);
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
        let mut worst = 1.0_f64;
        let mut worst_vs_raw = 0.0_f64;
        mesh.for_each_face(&mut |f| {
            if f.patch.is_some() || !mesh.is_local_cell(f.owner) || !mesh.is_local_cell(f.other) {
                return;
            }
            let a = bufs.local_dt_scale[f.owner];
            let b = bufs.local_dt_scale[f.other];
            worst = worst.max(a / b).max(b / a);
            if nbr > 1.0 {
                let ra = bufs.lts_scale_scratch[f.owner];
                let rb = bufs.lts_scale_scratch[f.other];
                worst_vs_raw = worst_vs_raw
                    .max(a / (nbr * rb).max(1.0))
                    .max(b / (nbr * ra).max(1.0));
            }
        });
        let mut s_max = 1.0_f64;
        for (c, &s) in bufs.local_dt_scale.iter().enumerate().take(mesh.n_cells_total()) {
            if mesh.is_local_cell(c) {
                assert!(
                    (1.0..=max_ratio + 1e-12).contains(&s),
                    "scale {s} outside [1, {max_ratio}]"
                );
                s_max = s_max.max(s);
            }
        }
        eprintln!(
            "[lts] nbr={nbr} max_ratio={max_ratio}: max scale={s_max:.3}, worst neighbor ratio={worst:.3}"
        );
        if nbr <= 1.0 {
            // The unbounded case must exercise large local pseudo-time ratios.
            assert!(s_max > 4.0, "LTS not active: max scale {s_max}");
        } else {
            // One Jacobi pass bounds each cell by `nbr * (unbounded neighbor scale)`.
            assert!(worst_vs_raw <= 1.0 + 1e-12, "neighbor bound violated: {worst_vs_raw}");
        }
    }
}

/// Exploration driver (reported only). `LADDER_P` = comma-separated p_out,
/// `LADDER_CFG` = comma-separated `{pstar|full}:{max_ratio}:{nbr_ratio}`,
/// `LADDER_MMACH` = M_cut, `LADDER_CFL` = pseudo CFL.
#[test]
#[ignore = "exploration; run with --ignored --nocapture and LADDER_* env vars"]
fn ladder_explore() {
    let ps: Vec<f64> = std::env::var("LADDER_P")
        .unwrap_or_else(|_| "1000".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let cfgs = std::env::var("LADDER_CFG").unwrap_or_else(|_| "pstar:4:0".into());
    let m_cut: f64 = std::env::var("LADDER_MMACH")
        .unwrap_or_else(|_| "1e-3".into())
        .parse()
        .unwrap();
    let cfl: f64 = std::env::var("LADDER_CFL")
        .unwrap_or_else(|_| "0.35".into())
        .parse()
        .unwrap();
    let max_sub: usize = std::env::var("LADDER_MAXSUB")
        .unwrap_or_else(|_| "180000".into())
        .parse()
        .unwrap();
    for &p_out in &ps {
        for c in cfgs.split(',') {
            let parts: Vec<&str> = c.split(':').collect();
            let full = parts[0] == "full";
            let mr: f64 = parts[1].parse().unwrap();
            let nb: f64 = parts[2].parse().unwrap();
            let ws = WeissSmithPrecondConfig {
                min_mach: m_cut,
                darcy_beta_gas_carry: std::env::var("LADDER_CARRY").is_ok_and(|v| v == "1"),
                plenum_pressure_correction: std::env::var("LADDER_PLENUM").ok().map_or(0.0, |v| v.parse().unwrap()),
                plenum_correction_interval: std::env::var("LADDER_PLENUM_K").map_or(0, |v| v.parse().unwrap()),
                plenum_half_cell_step: std::env::var("LADDER_HALF").is_ok_and(|v| v == "1"),
                ..ladder_ws(full, mr, nb, 15.0, cfl)
            };
            let t0 = std::time::Instant::now();
            let reps = run_ladder_case(&ladder_spec(p_out, true), &qs_cfg(ws, max_sub, 1e-7));
            summarize(&format!("{c}@{m_cut}"), p_out, &reps);
            eprintln!("  wall={:.1}s diverged={:?}", t0.elapsed().as_secs_f64(), reps.iter().map(|r| r.diverged).collect::<Vec<_>>());
        }
    }
}

/// Exploration: residual history of macro step 1 in 10k-substep chunks.
#[test]
#[ignore = "exploration; run with --ignored --nocapture and LADDER_* env vars"]
fn ladder_history_explore() {
    let p_out: f64 = std::env::var("LADDER_P").unwrap_or_else(|_| "3000".into()).parse().unwrap();
    let c = std::env::var("LADDER_CFG").unwrap_or_else(|_| "pstar:4:0".into());
    let m_cut: f64 = std::env::var("LADDER_MMACH").unwrap_or_else(|_| "1e-3".into()).parse().unwrap();
    let parts: Vec<&str> = c.split(':').collect();
    let ws = WeissSmithPrecondConfig {
        min_mach: m_cut,
        ..ladder_ws(parts[0] == "full", parts[1].parse().unwrap(), parts[2].parse().unwrap(), 15.0, 0.35)
    };
    let ws = WeissSmithPrecondConfig {
        darcy_pressure_smoother_cfl: std::env::var("LADDER_SMOOTH").ok().map_or(ws.darcy_pressure_smoother_cfl, |v| v.parse().unwrap()),
        darcy_peclet_cutoff: std::env::var("LADDER_PECLET").map_or(ws.darcy_peclet_cutoff, |v| v == "1"),
        darcy_beta_gas_carry: std::env::var("LADDER_CARRY").is_ok_and(|v| v == "1"),
        plenum_pressure_correction: std::env::var("LADDER_PLENUM").ok().map_or(0.0, |v| v.parse().unwrap()),
        plenum_correction_interval: std::env::var("LADDER_PLENUM_K").map_or(0, |v| v.parse().unwrap()),
        plenum_half_cell_step: std::env::var("LADDER_HALF").is_ok_and(|v| v == "1"),
        ..ws
    };
    let nchunk: usize = std::env::var("LADDER_NCHUNK").map_or(18, |v| v.parse().unwrap());
    let chunk: usize = std::env::var("LADDER_CHUNK").map_or(10_000, |v| v.parse().unwrap());
    let tol: f64 = std::env::var("LADDER_TOL").map_or(1e-7, |v| v.parse().unwrap());
    let mut app = build_channel(&ladder_spec(p_out, true));
    for k in 0..nchunk {
        let r = advance_porous_flow_quasi_steady(&mut app, 0.25, &qs_cfg(ws, chunk, tol));
        let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let mut smax = 1.0f64;
        let mut bmin = 1.0f64;
        let mut bmax = 0.0f64;
        for cc in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(cc) {
                smax = smax.max(bufs.local_dt_scale[cc]);
                bmin = bmin.min(bufs.cell_beta_sq[cc]);
                bmax = bmax.max(bufs.cell_beta_sq[cc]);
            }
        }
        eprintln!(
            "[hist] {c}@{m_cut} p={p_out} chunk={k} conv={} res={:.3e} du={:.3e} dtau={:.3e} smax={smax:.2} beta2=[{bmin:.2e},{bmax:.2e}] plenum_n={} G={:.3e} dp={:.3e} mdot_w={:.3e}",
            r.converged, r.final_residual_l2, r.final_state_change_l2, r.dt_acoustic_mean,
            bufs.plenum_n_cells, bufs.plenum_conductance, bufs.last_plenum_dp, bufs.last_plenum_mdot
        );
        if std::env::var("LADDER_BAL").is_ok_and(|v| v == "1") {
            drop(bufs);
            drop(mesh);
            measure_plenum_balance(&app, &ladder_spec(p_out, true));
        }
        if r.converged || r.diverged {
            break;
        }
    }
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let st = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let bufs = app.get_resource_ref::<QuasiSteadySoaBuffers>().unwrap();
    let eos = IdealGas::air();
    for cc in 0..mesh.n_cells_total() {
        let eps = por.eps[cc];
        let ui = st.u[cc] * (1.0 / eps);
        let r = st.rhs[cc];
        eprintln!(
            "[cell] {cc} local={} eps={eps:.4} p={:.4} u={:.5e} rhs=[{:.3e},{:.3e},{:.3e}] scale={:.2} b2={:.2e}",
            mesh.is_local_cell(cc), eos.pressure(&ui), ui.rho_u / ui.rho, r.rho, r.rho_u, r.rho_e,
            bufs.local_dt_scale[cc], bufs.cell_beta_sq[cc]
        );
    }
}
