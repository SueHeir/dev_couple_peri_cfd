//! Headline F0 Benchmark: Compressible gas flow through a compressible,
//! highly porous peridynamic solid block (φ_0 = 0.14, ε_0 = 0.86), clamped at
//! its downstream face.
//!
//! Both phases are modeled as genuinely compressible:
//! - Gas: full volume-averaged compressible Euler equations (`dev_field_efvm`
//!   + `peri_cfd::euler_porous`, 2nd-order MUSCL + HLLC + TVD-RK3, IdealGas air).
//! - Solid: compressible state-based linear peridynamic solid (`dev_soil_peri::
//!   peri_state`, ν = 0.20 < 0.5, finite bulk modulus K = E / (3(1 - 2ν)),
//!   directional surface correction).
//! - Permeability: Davies (1952/1953) fibrous-medium correlation + Ward (1964)
//!   Forchheimer inertial resistance evaluated at the local deformed solid
//!   volume fraction `φ = 1 - ε`.
//!
//! ## Modes (`--mode <gate1|gate2|gate3|gate4|video|all>`)
//! - `gate1`: Rigid porous block pressure drop vs analytic compressible
//!   Davies–Darcy–Forchheimer across a Re/Mach sweep (including Δρ/ρ > 10%).
//! - `gate2`: One-way clamped 1-D-like column under imposed uniform drag body
//!   force vs analytic quadratic displacement and linear volumetric strain,
//!   δ-convergent and m-convergent.
//! - `gate3`: Global momentum conservation at coupled steady state
//!   (total fluid force on solid = clamp reaction = gas momentum deficit).
//! - `gate4`: Two-way coupled steady state vs one-way (compaction, Δp, Δρ/ρ,
//!   solid volumetric strain θ, and grid/δ convergence).
//! - `video`: 2-D channel with finite-height porous block (gas flowing through
//!   and around the block), saving transient-to-steady-state snapshots for
//!   `make_video.py`.

#![allow(clippy::unnecessary_cast)]

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::{Hllc, RiemannFlux};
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
use peri_state::{
    InfluenceFn, PartialVolumeScheme, PeriStateAtom, StateConfig, SurfaceCorrection,
    WeightedVolumeMode,
};
use soil_core::{Atom, AtomDataRegistry, ParticleSimScheduleSet};

// ── Shared physical parameters ───────────────────────────────────────────────

const PHI0: f64 = 0.14;
const EPS0: f64 = 1.0 - PHI0;
const FIBER_DIAMETER: f64 = 5.0e-5; // 50 µm fibrous medium (Davies 1952/1953)
const FORCHHEIMER_CF: f64 = 0.01; // Ward (1964) inertial factor for fibrous mat
const MU_AIR: f64 = 1.85e-5; // Pa·s
const P_OUT: f64 = 101_325.0; // Pa
const T0: f64 = 300.0; // K
const GAMMA_AIR: f64 = 1.4;
const YOUNGS_MOD: f64 = 1.2e5; // 120 kPa effective skeleton modulus
const POISSON_RATIO: f64 = 0.20; // well below 0.5 -> compressible skeleton
const SOLID_FIBER_RHO: f64 = 1500.0; // kg/m³
const BULK_DENSITY: f64 = PHI0 * SOLID_FIBER_RHO; // 210 kg/m³

fn davies_law() -> PermeabilityLaw {
    PermeabilityLaw::DaviesFibrous {
        fiber_diameter: FIBER_DIAMETER,
        forchheimer_cf: FORCHHEIMER_CF,
    }
}

fn default_state_cfg() -> StateConfig {
    StateConfig {
        influence: InfluenceFn::InverseLength,
        partial_volume: PartialVolumeScheme::Linear,
        weighted_volume: WeightedVolumeMode::Discrete,
        surface_correction: SurfaceCorrection::Directional,
    }
}

fn sound_speed_0() -> f64 {
    (GAMMA_AIR * R_GAS * T0).sqrt()
}

// ── Gate 1: Rigid porous block Re/Mach sweep (compressible gas) ──────────────

struct RigidSlabResult {
    u_in: f64,
    mach_in: f64,
    re_k: f64,
    p_up: f64,
    p_dn: f64,
    dp_sim: f64,
    dp_analytic: f64,
    dp_inc: f64,
    rel_err: f64,
    rho_up: f64,
    rho_dn: f64,
    drho_frac: f64,
    mdot: f64,
}

fn run_rigid_slab(nx: usize, u_in: f64, min_steps: usize, max_steps: usize) -> RigidSlabResult {
    let lx = 0.030;
    let ly = 0.004;
    let lz = 0.004;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = nx / 3;
    let slab_i1 = (2 * nx) / 3;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let rho_in = P_OUT / (R_GAS * T0);
    let law = davies_law();

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: PHI0 * dx * area,
        });
    }

    let mut peri = build_peri_subapp(&pts, SOLID_FIBER_RHO, 1e-6);
    peri.add_update_system(
        apply_interphase_forces_system,
        ParticleSimScheduleSet::Force,
    );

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
            t: T0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: P_OUT });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let x0 = slab_i0 as f64 * dx;
        let x1 = slab_i1 as f64 * dx;
        let e = if x[0] >= x0 && x[0] <= x1 { EPS0 } else { 1.0 };
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, P_OUT, T0));
        u_intr * e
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

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: MU_AIR,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        ..DragConfig::default()
    };

    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law),
        3,
    );

    let mut prev_dp = f64::NAN;
    let mut converged = 0usize;
    let chunk = 500usize;
    let mut step = 0usize;
    while step < max_steps {
        let todo = chunk.min(max_steps - step);
        for _ in 0..todo {
            parent.run();
        }
        step += todo;
        if step >= min_steps {
            let (dp_now, mdot_err) = inspect_subapp_resource::<UniformMesh, (f64, f64)>(
                &parent,
                "cfd",
                |mesh| {
                    inspect_subapp_resource::<FieldRegistry, (f64, f64)>(&parent, "cfd", |reg| {
                        let state = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                        let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                        let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                        let dp = cell_intrinsic_pressure(&state, &por, &eos, c_up)
                            - cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                        let m_err = (state.u[c_up].rho_u - state.u[c_dn].rho_u).abs()
                            / state.u[c_mid].rho_u.abs().max(1e-12);
                        (dp, m_err)
                    })
                },
            );
            if prev_dp.is_finite()
                && (dp_now - prev_dp).abs() <= 1e-4 * dp_now.abs().max(1e-6)
                && mdot_err <= 2e-4
            {
                converged += 1;
                if converged >= 3 {
                    break;
                }
            } else {
                converged = 0;
            }
            prev_dp = dp_now;
        }
    }

    let (p_up, p_dn, rho_up, rho_dn, mdot, t_slab, u_up_meas) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64, f64, f64, f64, f64)>(
            &parent,
            "cfd",
            |mesh| {
                inspect_subapp_resource::<
                    FieldRegistry,
                    (f64, f64, f64, f64, f64, f64, f64),
                >(&parent, "cfd", |reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                    let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                    let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                    let pr_up = eos.cons_to_prim(&(state.u[c_up] * (1.0 / por.eps[c_up])));
                    let pr_dn = eos.cons_to_prim(&(state.u[c_dn] * (1.0 / por.eps[c_dn])));
                    let mut t_sum = 0.0;
                    for i in slab_i0..slab_i1 {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let pr = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                        t_sum += pr.p / (pr.rho * R_GAS);
                    }
                    let t_slab = t_sum / (slab_i1 - slab_i0) as f64;
                    let mdot = state.u[c_mid].rho_u;
                    (pr_up.p, pr_dn.p, pr_up.rho, pr_dn.rho, mdot, t_slab, pr_up.u)
                })
            },
        );

    let dp_sim = p_up - p_dn;
    let rho_avg = 0.5 * (rho_up + rho_dn);
    let u_sup = mdot / rho_avg;
    let dp_analytic = compressible_darcy_forchheimer_dp(
        law, EPS0, slab_len, mdot, MU_AIR, t_slab, p_dn,
    );
    let dp_inc = slab_len * law.analytic_dp_dx(EPS0, rho_avg, MU_AIR, u_sup);
    let re_k = law.forchheimer_number(EPS0, rho_avg, MU_AIR, u_sup);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-30);
    let drho_frac = (rho_up - rho_dn).abs() / rho_up.max(1e-30);
    let mach_in = u_up_meas / sound_speed_0();

    RigidSlabResult {
        u_in,
        mach_in,
        re_k,
        p_up,
        p_dn,
        dp_sim,
        dp_analytic,
        dp_inc,
        rel_err,
        rho_up,
        rho_dn,
        drho_frac,
        mdot,
    }
}

fn run_gate1() {
    let u_list = [2.0, 5.0, 12.0, 20.0, 30.0, 45.0, 60.0, 75.0];
    for &u_in in &u_list {
        let r = run_rigid_slab(120, u_in, 4000, 20000);
        println!(
            "GATE1_SWEEP,{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            r.u_in,
            r.mach_in,
            r.re_k,
            r.p_up,
            r.p_dn,
            r.dp_sim,
            r.dp_analytic,
            r.dp_inc,
            r.rel_err,
            r.rho_up,
            r.rho_dn,
            r.drho_frac,
            r.mdot
        );
    }
    for &(nx, min_s, max_s) in &[(60usize, 2500usize, 10000usize), (120, 4000, 18000), (240, 8000, 32000)] {
        let r = run_rigid_slab(nx, 45.0, min_s, max_s);
        println!(
            "GATE1_GRID,{nx},{:.6e},{:.6e},{:.6e},{:.6e}",
            r.dp_sim, r.dp_analytic, r.rel_err, r.drho_frac
        );
    }
}

// ── Gate 2: One-way clamped 1-D-like column (δ- and m-convergence) ───────────

struct ColumnGateResult {
    nx: usize,
    m: usize,
    delta_over_l: f64,
    u_max_sim: f64,
    u_max_exact: f64,
    l2_u_err: f64,
    linf_u_err: f64,
    l2_theta_err: f64,
    reaction_rel_err: f64,
    max_free_force_rel: f64,
    profile: Vec<(f64, f64, f64, f64, f64)>, // (x/L, u_sim, u_exact, theta_sim, theta_exact)
}

fn run_oneway_column(nx: usize, m: usize, capture_profile: bool) -> ColumnGateResult {
    let lb = 0.010;
    let dx = lb / nx as f64;
    let delta = m as f64 * dx;
    let n_collar = m;
    let ny = 2 * m + 2;
    let nz = 2 * m + 2;
    let lx_total = (nx + n_collar) as f64 * dx;
    let ly = ny as f64 * dx;
    let lz = nz as f64 * dx;
    let v_bulk = dx * dx * dx;

    let mut pts = Vec::with_capacity((nx + n_collar) * ny * nz);
    let mut clamped = Vec::with_capacity((nx + n_collar) * ny * nz);
    let mut id = 1u64;
    for ix in 0..(nx + n_collar) {
        for iy in 0..ny {
            for iz in 0..nz {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (ix as f64 + 0.5) * dx,
                        (iy as f64 + 0.5) * dx,
                        (iz as f64 + 0.5) * dx,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(ix >= nx);
                id += 1;
            }
        }
    }

    let spec = StateSolidSpec {
        youngs_mod: YOUNGS_MOD,
        poisson_ratio: POISSON_RATIO,
        bulk_density: BULK_DENSITY,
        phi0: PHI0,
        horizon: delta,
        state_cfg: default_state_cfg(),
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx_total, ly, lz],
        periodic: [false, true, true],
        dt: 0.25 * dx / 23.0, // CFL ~ 0.25 of P-wave speed
    };

    let m_oed = spec.oedometric_modulus();
    // Small-strain body force (peak axial strain ~0.11% at the clamp) so the
    // linear-elasticity quadratic profile u_x(x) = b_x (L_b² - x²) / (2 M_oed)
    // is the exact continuum limit without finite-strain bond-rotation bias.
    let b_x = 1.5e4; // 1.5e4 N/m³ -> Δp = 150 Pa across L_b = 0.01 m

    let mut clamp = ClampCollar::new(clamped);
    clamp.body_force_density = [b_x, 0.0, 0.0];
    clamp.fluid_force_scale = 0.0;
    clamp.quickmin = true;
    clamp.uniaxial_x_only = true;

    let mut app = build_state_peri_subapp(&pts, &spec, clamp);
    app.prepare();

    let f_expected = b_x * lb * ly * lz;
    let f_cell_scale = b_x * v_bulk;
    let max_steps = 8000usize;
    for step in 0..max_steps {
        app.run();
        if step > 200 && step % 200 == 0 {
            let cl = app.get_resource_ref::<ClampCollar>().unwrap();
            if cl.max_free_force / f_cell_scale < 1e-10 {
                break;
            }
        }
    }

    let cl = app.get_resource_ref::<ClampCollar>().unwrap();
    let r_x = -cl.clamp_reaction[0];
    let reaction_rel_err = (r_x - f_expected).abs() / f_expected;
    let max_free_force_rel = cl.max_free_force / f_cell_scale;

    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let pd = reg.expect::<PeriAtom>("gate2");
    let st = reg.expect::<PeriStateAtom>("gate2");

    let mut u_l2_num = 0.0;
    let mut u_l2_den = 0.0;
    let mut u_linf_num = 0.0f64;
    let mut u_linf_den = 0.0f64;
    let mut th_l2_num = 0.0;
    let mut th_l2_den = 0.0;
    let mut u_max_sim = 0.0f64;
    let u_max_exact = b_x * lb * lb / (2.0 * m_oed);

    let mut profile = Vec::new();
    let n_free = nx * ny * nz;
    for ix in 0..nx {
        let mut u_sum = 0.0;
        let mut th_sum = 0.0;
        let x_ref = (ix as f64 + 0.5) * dx;
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = (ix * ny + iy) * nz + iz;
                let ux = atoms.pos[idx][0] as f64 - pd.ref_pos[idx][0];
                u_sum += ux;
                th_sum += st.theta[idx];
            }
        }
        let u_avg = u_sum / (ny * nz) as f64;
        let th_avg = th_sum / (ny * nz) as f64;
        let u_ex = (b_x / (2.0 * m_oed)) * (lb * lb - x_ref * x_ref);
        let th_ex = -(b_x / m_oed) * x_ref;

        u_max_sim = u_max_sim.max(u_avg);
        u_l2_num += (u_avg - u_ex).powi(2);
        u_l2_den += u_ex * u_ex;
        u_linf_num = u_linf_num.max((u_avg - u_ex).abs());
        u_linf_den = u_linf_den.max(u_ex.abs());
        // Measure dilatation error away from the immediate 1-layer collar step
        if ix + 1 < nx {
            th_l2_num += (th_avg - th_ex).powi(2);
            th_l2_den += th_ex * th_ex;
        }
        if capture_profile {
            profile.push((x_ref / lb, u_avg, u_ex, th_avg, th_ex));
        }
    }
    let _ = n_free;

    ColumnGateResult {
        nx,
        m,
        delta_over_l: delta / lb,
        u_max_sim,
        u_max_exact,
        l2_u_err: (u_l2_num / u_l2_den).sqrt(),
        linf_u_err: u_linf_num / u_linf_den,
        l2_theta_err: (th_l2_num / th_l2_den).sqrt(),
        reaction_rel_err,
        max_free_force_rel,
        profile,
    }
}

fn run_gate2() {
    // δ-convergence (m = 3 fixed)
    for &nx in &[10usize, 20, 40] {
        let capture = nx == 40;
        let r = run_oneway_column(nx, 3, capture);
        println!(
            "GATE2_DELTA,{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            r.nx,
            r.m,
            r.delta_over_l,
            r.u_max_sim,
            r.u_max_exact,
            r.l2_u_err,
            r.linf_u_err,
            r.l2_theta_err,
            r.reaction_rel_err,
            r.max_free_force_rel
        );
        if capture {
            for &(xl, us, ue, ts, te) in &r.profile {
                println!("GATE2_PROFILE,{xl:.6},{us:.6e},{ue:.6e},{ts:.6e},{te:.6e}");
            }
        }
    }

    // m-convergence (δ / L_b = 0.20 fixed -> nx = 5 * m)
    for &m in &[2usize, 3, 4] {
        let nx = 5 * m;
        let r = run_oneway_column(nx, m, false);
        println!(
            "GATE2_M,{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            r.nx,
            r.m,
            r.delta_over_l,
            r.u_max_sim,
            r.u_max_exact,
            r.l2_u_err,
            r.linf_u_err,
            r.l2_theta_err,
            r.reaction_rel_err,
            r.max_free_force_rel
        );
    }
}

// ── Coupled 1-D-like channel driver (used by Gate 3 & Gate 4) ────────────────

struct Coupled1DResult {
    dp_sim: f64,
    drho_frac: f64,
    compaction_pct: f64,
    u_max_mm: f64,
    phi_max: f64,
    theta_min: f64,
    f_drag_pd: f64,
    f_drag_cfd: f64,
    f_pgrad_pd: f64,
    f_fluid: f64,
    r_clamp: f64,
    dp_gas_mom: f64,
    dp_gas_cell: f64,
    solid_profile: Vec<(f64, f64, f64, f64, f64)>, // (x_ref, x_def, u_x, theta, phi_local)
    gas_profile: Vec<(f64, f64, f64, f64, f64, f64)>, // (x, p, rho, u_gas, mach, eps)
}

#[allow(clippy::too_many_arguments)]
fn run_coupled_1d(
    nx_cfd: usize,
    nx_pd: usize,
    m: usize,
    u_in: f64,
    two_way: bool,
    tight_steady: bool,
    capture_profiles: bool,
) -> Coupled1DResult {
    let lx = 0.030;
    let x_b0 = 0.010;
    let lb = 0.010;
    let dx_pd = lb / nx_pd as f64;
    let delta = m as f64 * dx_pd;
    let n_collar = m;
    let ny_pd = 2 * m + 2;
    let nz_pd = 2 * m + 2;
    let ly = ny_pd as f64 * dx_pd;
    let lz = nz_pd as f64 * dx_pd;
    let area = ly * lz;
    let v_bulk = dx_pd * dx_pd * dx_pd;
    let rho_in = P_OUT / (R_GAS * T0);
    let law = davies_law();

    // Build PD block: free points in [x_b0, x_b0 + lb], clamped collar in [x_b0 + lb, x_b0 + lb + delta]
    let mut pts = Vec::with_capacity((nx_pd + n_collar) * ny_pd * nz_pd);
    let mut clamped = Vec::with_capacity((nx_pd + n_collar) * ny_pd * nz_pd);
    let mut id = 1u64;
    for ix in 0..(nx_pd + n_collar) {
        for iy in 0..ny_pd {
            for iz in 0..nz_pd {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        x_b0 + (ix as f64 + 0.5) * dx_pd,
                        (iy as f64 + 0.5) * dx_pd,
                        (iz as f64 + 0.5) * dx_pd,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(ix >= nx_pd);
                id += 1;
            }
        }
    }

    let dx_cfd = lx / nx_cfd as f64;
    let dt_fixed = 0.32 * dx_cfd / (sound_speed_0() + u_in + 60.0);

    let spec = StateSolidSpec {
        youngs_mod: YOUNGS_MOD,
        poisson_ratio: POISSON_RATIO,
        bulk_density: BULK_DENSITY,
        phi0: PHI0,
        horizon: delta,
        state_cfg: default_state_cfg(),
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx, ly, lz],
        periodic: [false, true, true],
        dt: dt_fixed,
    };

    let mut clamp = ClampCollar::new(clamped.clone());
    clamp.fluid_force_scale = if two_way { 1.0 } else { 0.0 };
    // Near-critical damping for fundamental axial mode ω_1 = π c_p / (2 L_b) ≈ 3950 rad/s
    // (vanishes identically at steady state v = 0).
    clamp.damping = 4500.0;
    clamp.quickmin = false;
    clamp.uniaxial_x_only = true;

    let peri = build_state_peri_subapp(&pts, &spec, clamp);

    let cfg_mesh = UniformMeshConfig {
        nx: nx_cfd,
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
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x_b0 && x[0] <= x_b0 + lb {
            EPS0
        } else {
            1.0
        };
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, P_OUT, T0));
        u_intr * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt_fixed),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: MU_AIR,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        ..DragConfig::default()
    };

    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law),
        3,
    );

    let i_up = nx_cfd / 6;
    let i_dn = (5 * nx_cfd) / 6;

    if !two_way {
        // One-way: converge CFD on rigid undeformed block first.
        let mut prev_dp = f64::NAN;
        let mut conv = 0usize;
        let max_cfd = if nx_cfd >= 192 { 24000 } else { 14000 };
        let mut s = 0usize;
        while s < max_cfd {
            for _ in 0..500 {
                parent.run();
            }
            s += 500;
            if s >= 3000 {
                let dp_now = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
                    inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
                        let st = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        cell_intrinsic_pressure(&st, &por, &eos, mesh.idx_raw(i_up + ng, ng, ng))
                            - cell_intrinsic_pressure(
                                &st,
                                &por,
                                &eos,
                                mesh.idx_raw(i_dn + ng, ng, ng),
                            )
                    })
                });
                if prev_dp.is_finite() && (dp_now - prev_dp).abs() < 1e-5 * dp_now.abs().max(1.0) {
                    conv += 1;
                    if conv >= 3 {
                        break;
                    }
                } else {
                    conv = 0;
                }
                prev_dp = dp_now;
            }
        }
        // Snapshot the frozen fluid forces from CFD, then relax a fresh standalone
        // PD sub-App under those frozen forces without feeding back to CFD.
        let frozen_forces = inspect_subapp_resource::<InterphaseForceField, InterphaseForceField>(
            &parent,
            "peri",
            |f| f.clone(),
        );
        let mut spec_ow = spec.clone();
        spec_ow.dt = 0.25 * dx_pd / 23.0;
        let mut clamp_ow = ClampCollar::new(clamped);
        clamp_ow.fluid_force_scale = 1.0;
        clamp_ow.damping = 0.0;
        clamp_ow.quickmin = true;
        clamp_ow.uniaxial_x_only = true;
        let mut peri_ow = build_state_peri_subapp(&pts, &spec_ow, clamp_ow);
        peri_ow.add_resource(frozen_forces);
        peri_ow.prepare();
        for step in 0..8000 {
            peri_ow.run();
            if step > 200 && step % 200 == 0 {
                let cl = peri_ow.get_resource_ref::<ClampCollar>().unwrap();
                let fext = cl.total_external_force[0].abs().max(1e-12);
                if cl.max_free_force / fext < 1e-11 {
                    break;
                }
            }
        }
        // Copy relaxed solid state back into parent's "peri" sub-App for uniform readout.
        let (ow_pos, ow_theta, ow_reaction) = {
            let a = peri_ow.get_resource_ref::<Atom>().unwrap();
            let reg = peri_ow.get_resource_ref::<AtomDataRegistry>().unwrap();
            let st = reg.expect::<PeriStateAtom>("ow");
            let cl = peri_ow.get_resource_ref::<ClampCollar>().unwrap();
            (a.pos.clone(), st.theta.clone(), cl.clamp_reaction)
        };
        with_subapp_resource::<Atom>(&parent, "peri", |a| {
            a.pos = ow_pos;
        });
        with_subapp_resource::<AtomDataRegistry>(&parent, "peri", |reg| {
            let mut st = reg.expect_mut::<PeriStateAtom>("ow_copy");
            st.theta = ow_theta;
        });
        with_subapp_resource::<ClampCollar>(&parent, "peri", |cl| {
            cl.clamp_reaction = ow_reaction;
        });
    } else {
        // Two-way coupled run: advance both CFD and PD together until coupled steady state.
        let max_steps = if tight_steady {
            55000usize
        } else if nx_cfd >= 192 {
            42000
        } else {
            22000
        };
        let min_steps = if tight_steady { 15000usize } else { 6000 };
        let mut prev_dp = f64::NAN;
        let mut prev_umax = f64::NAN;
        let mut conv = 0usize;
        let mut s = 0usize;
        while s < max_steps {
            let todo = 500.min(max_steps - s);
            for _ in 0..todo {
                parent.run();
            }
            s += todo;
            if s >= min_steps {
                let dp_now = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
                    inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
                        let st = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        cell_intrinsic_pressure(&st, &por, &eos, mesh.idx_raw(i_up + ng, ng, ng))
                            - cell_intrinsic_pressure(
                                &st,
                                &por,
                                &eos,
                                mesh.idx_raw(i_dn + ng, ng, ng),
                            )
                    })
                });
                let (umax_now, mf, fext) =
                    inspect_subapp_resource::<Atom, (f64, f64, f64)>(&parent, "peri", |atoms| {
                        inspect_subapp_resource::<AtomDataRegistry, (f64, f64, f64)>(
                            &parent,
                            "peri",
                            |reg| {
                                inspect_subapp_resource::<ClampCollar, (f64, f64, f64)>(
                                    &parent,
                                    "peri",
                                    |cl| {
                                        let pd = reg.expect::<PeriAtom>("conv");
                                        let u0 = atoms.pos[0][0] as f64 - pd.ref_pos[0][0];
                                        (u0, cl.max_free_force, cl.total_external_force[0].abs().max(1e-12))
                                    },
                                )
                            },
                        )
                    });
                let dp_tol = if tight_steady { 1e-13 } else { 2e-5 };
                let u_tol = if tight_steady { 1e-13 } else { 2e-5 };
                let f_tol = if tight_steady { 1e-13 } else { 1e-5 };
                if prev_dp.is_finite()
                    && (dp_now - prev_dp).abs() <= dp_tol * dp_now.abs().max(1.0)
                    && (umax_now - prev_umax).abs() <= u_tol * umax_now.abs().max(1e-9)
                    && mf / fext <= f_tol
                {
                    conv += 1;
                    if conv >= 3 {
                        break;
                    }
                } else {
                    conv = 0;
                }
                prev_dp = dp_now;
                prev_umax = umax_now;
            }
        }
    }

    // Read out final CFD + PD diagnostics.
    let (
        dp_sim,
        drho_frac,
        phi_max,
        f_drag_pd,
        f_drag_cfd,
        f_pgrad_pd,
        dp_gas_mom,
        dp_gas_cell,
        gas_profile,
    ) = inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
            inspect_subapp_resource::<InterphaseForceField, _>(&parent, "cfd", |iff| {
                let st = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c_up = mesh.idx_raw(i_up + ng, ng, ng);
                let c_dn = mesh.idx_raw(i_dn + ng, ng, ng);
                let pr_up = eos.cons_to_prim(&(st.u[c_up] * (1.0 / por.eps[c_up])));
                let pr_dn = eos.cons_to_prim(&(st.u[c_dn] * (1.0 / por.eps[c_dn])));
                let dp_sim = pr_up.p - pr_dn.p;
                let drho_frac = (pr_up.rho - pr_dn.rho).abs() / pr_up.rho.max(1e-30);
                let mut phi_max = 0.0f64;
                for i in 0..nx_cfd {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    phi_max = phi_max.max(por.phi[c]);
                }

                // Exact discrete HLLC momentum flux at upstream face (i_up - 1/2)
                // minus downstream face (i_dn + 1/2), in pure gas (eps = 1).
                let hllc = Hllc;
                let u_up_l = st.u[mesh.idx_raw(i_up - 1 + ng, ng, ng)];
                let u_up_r = st.u[c_up];
                let f_up = hllc.flux_normal(&u_up_l, &u_up_r, &eos, [1.0, 0.0, 0.0]).rho_u;
                let u_dn_l = st.u[c_dn];
                let u_dn_r = st.u[mesh.idx_raw(i_dn + 1 + ng, ng, ng)];
                let f_dn = hllc.flux_normal(&u_dn_l, &u_dn_r, &eos, [1.0, 0.0, 0.0]).rho_u;
                let dp_gas_mom = (f_up - f_dn) * area;
                let dp_gas_cell =
                    ((pr_up.p + pr_up.rho * pr_up.u * pr_up.u)
                        - (pr_dn.p + pr_dn.rho * pr_dn.u * pr_dn.u))
                        * area;

                let f_drag_pd = iff.total_pd_drag_force[0];
                let f_drag_cfd = -iff.total_cfd_drag_sink[0];
                let f_pgrad_pd = iff.total_pd_pgrad_force[0];

                let mut gprof = Vec::new();
                if capture_profiles {
                    for i in 0..nx_cfd {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let x = (i as f64 + 0.5) * dx_cfd;
                        let ec = por.eps[c];
                        let pr = eos.cons_to_prim(&(st.u[c] * (1.0 / ec)));
                        let a_loc = (GAMMA_AIR * pr.p / pr.rho).sqrt();
                        gprof.push((x, pr.p, pr.rho, pr.u, pr.u / a_loc, ec));
                    }
                }
                (
                    dp_sim,
                    drho_frac,
                    phi_max,
                    f_drag_pd,
                    f_drag_cfd,
                    f_pgrad_pd,
                    dp_gas_mom,
                    dp_gas_cell,
                    gprof,
                )
            })
        })
    });

    let (u_max_mm, compaction_pct, theta_min, r_clamp, solid_profile) =
        inspect_subapp_resource::<Atom, _>(&parent, "peri", |atoms| {
            inspect_subapp_resource::<AtomDataRegistry, _>(&parent, "peri", |reg| {
                inspect_subapp_resource::<ClampCollar, _>(&parent, "peri", |cl| {
                    let pd = reg.expect::<PeriAtom>("readout");
                    let st = reg.expect::<PeriStateAtom>("readout");
                    let mut u_max = 0.0f64;
                    let mut th_min = 0.0f64;
                    let mut sprof = Vec::new();
                    for ix in 0..nx_pd {
                        let mut u_sum = 0.0;
                        let mut th_sum = 0.0;
                        let mut x_def_sum = 0.0;
                        let x_ref = x_b0 + (ix as f64 + 0.5) * dx_pd;
                        for iy in 0..ny_pd {
                            for iz in 0..nz_pd {
                                let idx = (ix * ny_pd + iy) * nz_pd + iz;
                                let xd = atoms.pos[idx][0] as f64;
                                u_sum += xd - pd.ref_pos[idx][0];
                                x_def_sum += xd;
                                th_sum += st.theta[idx];
                            }
                        }
                        let n_yz = (ny_pd * nz_pd) as f64;
                        let u_avg = u_sum / n_yz;
                        let x_def_avg = x_def_sum / n_yz;
                        let th_avg = th_sum / n_yz;
                        u_max = u_max.max(u_avg);
                        th_min = th_min.min(th_avg);
                        let phi_loc = PHI0 / (1.0 + th_avg).max(0.1);
                        if capture_profiles {
                            sprof.push((x_ref, x_def_avg, u_avg, th_avg, phi_loc));
                        }
                    }
                    let comp_pct = 100.0 * u_max / lb;
                    (u_max * 1000.0, comp_pct, th_min, -cl.clamp_reaction[0], sprof)
                })
            })
        });

    Coupled1DResult {
        dp_sim,
        drho_frac,
        compaction_pct,
        u_max_mm,
        phi_max,
        theta_min,
        f_drag_pd,
        f_drag_cfd,
        f_pgrad_pd,
        f_fluid: f_drag_pd + f_pgrad_pd,
        r_clamp,
        dp_gas_mom,
        dp_gas_cell,
        solid_profile,
        gas_profile,
    }
}

fn run_gate3() {
    let r = run_coupled_1d(72, 24, 3, 30.0, true, true, false);
    let err_drag_pair = (r.f_drag_pd - r.f_drag_cfd).abs() / r.f_drag_pd.abs().max(1e-30);
    let err_clamp_vs_fluid = (r.r_clamp - r.f_fluid).abs() / r.f_fluid.abs().max(1e-30);
    let err_gas_vs_fluid = (r.dp_gas_mom - r.f_fluid).abs() / r.f_fluid.abs().max(1e-30);
    let err_gas_cell_vs_fluid = (r.dp_gas_cell - r.f_fluid).abs() / r.f_fluid.abs().max(1e-30);
    println!(
        "GATE3_MOMENTUM,{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
        r.f_drag_pd,
        r.f_drag_cfd,
        r.f_pgrad_pd,
        r.f_fluid,
        r.r_clamp,
        r.dp_gas_mom,
        r.dp_gas_cell,
        err_drag_pair,
        err_clamp_vs_fluid,
        err_gas_vs_fluid,
        err_gas_cell_vs_fluid,
        r.compaction_pct,
        r.drho_frac
    );
}

fn run_gate4(only: Option<&str>) {
    // 1. Baseline low-Mach (M ~ 0.086, drho ~ 12%) and high-compressibility (M ~ 0.13, drho ~ 21%)
    // Use nx_cfd = 3 * nx_pd so dx_pd == dx_cfd at rest and dx_pd < dx_cfd under compaction
    // (avoiding beat-frequency deposition aliasing).
    let cases = [
        ("baseline_m009", 72usize, 24usize, 30.0f64, true),
        ("highcomp_m013", 72usize, 24usize, 45.0f64, true),
        // 2. Grid / delta convergence ladder in the asymptotic regime (delta/L = 0.1875, 0.09375, 0.046875)
        ("conv_coarse", 48usize, 16usize, 40.0f64, false),
        ("conv_medium", 96usize, 32usize, 40.0f64, true),
        ("conv_fine", 192usize, 64usize, 40.0f64, false),
    ];

    for &(label, nx_cfd, nx_pd, u_in, capture) in &cases {
        if let Some(target) = only {
            if label != target {
                continue;
            }
        }
        for &two_way in &[false, true] {
            let mode = if two_way { "two_way" } else { "one_way" };
            let r = run_coupled_1d(nx_cfd, nx_pd, 3, u_in, two_way, false, capture);
            println!(
                "GATE4_CASE,{label},{nx_cfd},{nx_pd},{u_in:.3},{mode},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                r.dp_sim,
                r.drho_frac,
                r.compaction_pct,
                r.u_max_mm,
                r.phi_max,
                r.theta_min,
                r.r_clamp,
                r.f_fluid
            );
            if capture {
                for &(xr, xd, ux, th, ph) in &r.solid_profile {
                    println!("GATE4_SOLID_PROFILE,{label},{mode},{xr:.6e},{xd:.6e},{ux:.6e},{th:.6e},{ph:.6e}");
                }
                for &(x, p, rho, ug, ma, eps) in &r.gas_profile {
                    println!("GATE4_GAS_PROFILE,{label},{mode},{x:.6e},{p:.6e},{rho:.6e},{ug:.6e},{ma:.6e},{eps:.6e}");
                }
            }
        }
    }
}

// ── Video Mode: 2-D channel with finite-height porous block (through & around) ─

fn write_f64_slice(path: &Path, data: &[f64]) {
    let f = File::create(path).expect("create frame bin");
    let mut w = BufWriter::new(f);
    for &v in data {
        w.write_all(&v.to_le_bytes()).expect("write f64");
    }
}

fn run_video_2d(frames_dir: &str) {
    let out_dir = Path::new(frames_dir);
    fs::create_dir_all(out_dir).expect("create frames dir");

    let lx = 0.036;
    let ly = 0.020;
    let nx_cfd = 90usize;
    let ny_cfd = 50usize;
    let dx_cfd = lx / nx_cfd as f64;
    let dy_cfd = ly / ny_cfd as f64;

    // Porous block occupies x in [0.012, 0.022] m, y in [0.005, 0.015] m
    // (50% channel blockage -> gas flows both through and around the block).
    let x_b0 = 0.012;
    let lb = 0.010;
    let y_b0 = 0.005;
    let hb = 0.010;
    let nx_pd = 20usize;
    let ny_pd = 20usize;
    let m = 3usize;
    let n_collar = m;
    let nz_pd = 2 * m + 2; // 8 periodic layers in z
    let dx_pd = lb / nx_pd as f64; // 5e-4 m
    let delta = m as f64 * dx_pd;
    let lz = nz_pd as f64 * dx_pd;
    let v_bulk = dx_pd * dx_pd * dx_pd;

    let mut pts = Vec::with_capacity((nx_pd + n_collar) * ny_pd * nz_pd);
    let mut clamped = Vec::with_capacity((nx_pd + n_collar) * ny_pd * nz_pd);
    let mut id = 1u64;
    for ix in 0..(nx_pd + n_collar) {
        for iy in 0..ny_pd {
            for iz in 0..nz_pd {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        x_b0 + (ix as f64 + 0.5) * dx_pd,
                        y_b0 + (iy as f64 + 0.5) * dx_pd,
                        (iz as f64 + 0.5) * dx_pd,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(ix >= nx_pd);
                id += 1;
            }
        }
    }

    let u_in = 50.0; // M_in ~ 0.144 -> strong compressible flow through & around block
    let rho_in = P_OUT / (R_GAS * T0);
    let dt_fixed = 2.8e-7; // CFL ~ 0.30 for dx = 4e-4 m, c + u ~ 450 m/s
    let law = davies_law();

    let spec = StateSolidSpec {
        youngs_mod: YOUNGS_MOD,
        poisson_ratio: POISSON_RATIO,
        bulk_density: BULK_DENSITY,
        phi0: PHI0,
        horizon: delta,
        state_cfg: default_state_cfg(),
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx, ly, lz],
        periodic: [false, false, true], // 2-D plane strain (periodic in z, free top/bottom in y)
        dt: dt_fixed,
    };

    let mut clamp = ClampCollar::new(clamped.clone());
    clamp.fluid_force_scale = 1.0;
    clamp.damping = 1800.0;
    clamp.quickmin = false;
    clamp.uniaxial_x_only = false; // Full 2-D (x, y) deformation!

    let peri = build_state_peri_subapp(&pts, &spec, clamp);

    let cfg_mesh = UniformMeshConfig {
        nx: nx_cfd,
        ny: ny_cfd,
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
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let in_block = x[0] >= x_b0 && x[0] <= x_b0 + lb && x[1] >= y_b0 && x[1] <= y_b0 + hb;
        let e = if in_block { EPS0 } else { 1.0 };
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, P_OUT, T0));
        u_intr * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt_fixed),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: MU_AIR,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        ..DragConfig::default()
    };

    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law),
        3,
    );

    let total_steps = 9000usize;
    let n_frames = 150usize;
    let stride = total_steps / n_frames; // every 60 steps
    let kz_mid = nz_pd / 2;

    // Write metadata JSON.
    let meta = format!(
        "{{\n  \"lx\": {lx}, \"ly\": {ly}, \"lz\": {lz},\n  \"nx_cfd\": {nx_cfd}, \"ny_cfd\": {ny_cfd},\n  \"x_b0\": {x_b0}, \"lb\": {lb}, \"y_b0\": {y_b0}, \"hb\": {hb},\n  \"nx_pd\": {nx_pd}, \"ny_pd\": {ny_pd}, \"n_collar\": {n_collar},\n  \"phi0\": {PHI0}, \"youngs_mod\": {YOUNGS_MOD}, \"poisson_ratio\": {POISSON_RATIO},\n  \"u_in\": {u_in}, \"p_out\": {P_OUT}, \"t0\": {T0}, \"dt\": {dt_fixed},\n  \"total_steps\": {total_steps}, \"n_frames\": {}\n}}\n",
        n_frames + 1
    );
    fs::write(out_dir.join("meta.json"), meta).expect("write meta.json");

    let mut ts_file = BufWriter::new(File::create(out_dir.join("timeseries.csv")).expect("ts csv"));
    writeln!(
        ts_file,
        "frame,step,time_ms,dp_center_kpa,compaction_pct,max_phi,min_theta,max_mach,drho_pct"
    )
    .unwrap();

    let mut save_frame = |frame_idx: usize, step: usize, parent: &App| {
        let time_ms = step as f64 * dt_fixed * 1000.0;
        let (cfd_buf, dp_center, max_phi, max_mach, drho_pct) =
            inspect_subapp_resource::<UniformMesh, _>(parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, _>(parent, "cfd", |reg| {
                    let st = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let mut buf = Vec::with_capacity(nx_cfd * ny_cfd * 6);
                    let mut max_phi = 0.0f64;
                    let mut max_mach = 0.0f64;
                    for j in 0..ny_cfd {
                        for i in 0..nx_cfd {
                            let c = mesh.idx_raw(i + ng, j + ng, ng);
                            let ec = por.eps[c];
                            let pr = eos.cons_to_prim(&(st.u[c] * (1.0 / ec)));
                            let spd = (pr.u * pr.u + pr.v * pr.v).sqrt();
                            let a_loc = (GAMMA_AIR * pr.p / pr.rho).sqrt();
                            max_phi = max_phi.max(por.phi[c]);
                            max_mach = max_mach.max(spd / a_loc);
                            buf.push(pr.u);
                            buf.push(pr.v);
                            buf.push(spd);
                            buf.push(pr.p);
                            buf.push(pr.rho);
                            buf.push(por.phi[c]);
                        }
                    }
                    let j_mid = ny_cfd / 2;
                    let c_up = mesh.idx_raw(((x_b0 - 0.002) / dx_cfd) as usize + ng, j_mid + ng, ng);
                    let c_dn =
                        mesh.idx_raw(((x_b0 + lb + 0.002) / dx_cfd) as usize + ng, j_mid + ng, ng);
                    let pr_up = eos.cons_to_prim(&(st.u[c_up] * (1.0 / por.eps[c_up])));
                    let pr_dn = eos.cons_to_prim(&(st.u[c_dn] * (1.0 / por.eps[c_dn])));
                    let dp_c = (pr_up.p - pr_dn.p) / 1000.0;
                    let drho = 100.0 * (pr_up.rho - pr_dn.rho).abs() / pr_up.rho.max(1e-30);
                    (buf, dp_c, max_phi, max_mach, drho)
                })
            });

        let (pd_buf, compaction_pct, min_theta) =
            inspect_subapp_resource::<Atom, _>(parent, "peri", |atoms| {
                inspect_subapp_resource::<AtomDataRegistry, _>(parent, "peri", |reg| {
                    let pd = reg.expect::<PeriAtom>("video");
                    let st = reg.expect::<PeriStateAtom>("video");
                    let mut buf = Vec::with_capacity((nx_pd + n_collar) * ny_pd * 8);
                    let mut u_max = 0.0f64;
                    let mut min_th = 0.0f64;
                    for ix in 0..(nx_pd + n_collar) {
                        for iy in 0..ny_pd {
                            let idx = (ix * ny_pd + iy) * nz_pd + kz_mid;
                            let xr = pd.ref_pos[idx][0];
                            let yr = pd.ref_pos[idx][1];
                            let xd = atoms.pos[idx][0] as f64;
                            let yd = atoms.pos[idx][1] as f64;
                            let ux = xd - xr;
                            let uy = yd - yr;
                            let th = st.theta[idx];
                            let is_cl = if ix >= nx_pd { 1.0 } else { 0.0 };
                            if ix < nx_pd {
                                u_max = u_max.max(ux);
                                min_th = min_th.min(th);
                            }
                            buf.push(xr);
                            buf.push(yr);
                            buf.push(xd);
                            buf.push(yd);
                            buf.push(ux);
                            buf.push(uy);
                            buf.push(th);
                            buf.push(is_cl);
                        }
                    }
                    (buf, 100.0 * u_max / lb, min_th)
                })
            });

        write_f64_slice(&out_dir.join(format!("cfd_{frame_idx:04}.bin")), &cfd_buf);
        write_f64_slice(&out_dir.join(format!("pd_{frame_idx:04}.bin")), &pd_buf);
        writeln!(
            ts_file,
            "{frame_idx},{step},{time_ms:.6},{dp_center:.6},{compaction_pct:.6},{max_phi:.6},{min_theta:.6},{max_mach:.6},{drho_pct:.6}"
        )
        .unwrap();
    };

    // Frame 0 (initial state before stepping, after 1 deposition pass? Run 1 step for frame 0.)
    save_frame(0, 0, &parent);
    let mut frame_idx = 1usize;
    for step in 1..=total_steps {
        parent.run();
        if step % stride == 0 && frame_idx <= n_frames {
            save_frame(frame_idx, step, &parent);
            frame_idx += 1;
        }
    }
    ts_file.flush().unwrap();
    let _ = (dy_cfd, SolverState::default());
    println!(
        "VIDEO_DONE,frames={frame_idx},total_steps={total_steps},dir={frames_dir}"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "all".to_string();
    let mut frames_dir = "examples/bench_f0_deformed_porous_block/frames".to_string();
    let mut only: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() {
            mode = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--frames-dir" && i + 1 < args.len() {
            frames_dir = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--only" && i + 1 < args.len() {
            only = Some(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }

    match mode.as_str() {
        "gate1" => run_gate1(),
        "gate2" => run_gate2(),
        "gate3" => run_gate3(),
        "gate4" => run_gate4(only.as_deref()),
        "video" => run_video_2d(&frames_dir),
        "all" => {
            run_gate1();
            run_gate2();
            run_gate3();
            run_gate4(None);
        }
        other => {
            eprintln!("Unknown --mode '{other}'; expected gate1|gate2|gate3|gate4|video|all");
            std::process::exit(2);
        }
    }
}
