//! Rung F2 Gate 1: Steady pressure drop through a fixed porous slab vs analytic
//! Darcy–Forchheimer and Ergun (1952) solutions over a Reynolds-number sweep.
//!
//! Emits structured CSV rows prefixed by `DF_SWEEP,`, `ERGUN_SWEEP,`,
//! `GRADED,`, `GRID_CONV,`, and `PROFILE,`.

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

struct SlabResult {
    p_dn: f64,
    dp_sim: f64,
    dp_analytic: f64,
    dp_inc: f64,
    mdot: f64,
    u_sup: f64,
    re_k: f64,
    rel_err: f64,
    profile: Vec<(f64, f64, f64)>, // (x, p, eps)
}

#[allow(clippy::too_many_arguments)]
fn run_slab_case(
    nx: usize,
    slab_i0: usize,
    slab_i1: usize,
    phi: f64,
    permeability: PointPermeability,
    analytic_law: PermeabilityLaw,
    u_in: f64,
    mu: f64,
    p_out: f64,
    t0: f64,
    min_steps: usize,
    max_steps: usize,
    capture_profile: bool,
) -> SlabResult {
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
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

    let mut peri = build_peri_subapp(&pts, 1500.0, 1e-5);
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
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t0));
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
            IntrinsicLimiter::MonotonizedCentral,
        ));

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
        ..DragConfig::default()
    };

    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        permeability,
        3,
    );

    let mut prev_dp = f64::NAN;
    let mut converged_chunks = 0usize;
    let chunk = 500usize;
    let mut step = 0usize;
    while step < max_steps {
        let todo = chunk.min(max_steps - step);
        for _ in 0..todo {
            parent.run();
        }
        step += todo;
        if step >= min_steps {
            let (dp_now, mdot_mismatch, t_mismatch) =
                inspect_subapp_resource::<UniformMesh, (f64, f64, f64)>(&parent, "cfd", |mesh| {
                    inspect_subapp_resource::<FieldRegistry, (f64, f64, f64)>(
                        &parent,
                        "cfd",
                        |reg| {
                            let state = reg.expect::<CfdState>("CfdState");
                            let por = reg.expect::<PorosityField>("PorosityField");
                            let eos = IdealGas::air();
                            let ng = mesh.n_ghost();
                            let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                            let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                            let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                            let dp = cell_intrinsic_pressure(&state, &por, &eos, c_up)
                                - cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                            let m_up = state.u[c_up].rho_u;
                            let m_dn = state.u[c_dn].rho_u;
                            let m_mid = state.u[c_mid].rho_u.abs().max(1e-12);
                            let pr_lo = eos.cons_to_prim(&(state.u[mesh.idx_raw(slab_i0 + 2 + ng, ng, ng)] * (1.0 / por.eps[mesh.idx_raw(slab_i0 + 2 + ng, ng, ng)])));
                            let pr_hi = eos.cons_to_prim(&(state.u[mesh.idx_raw(slab_i1 - 3 + ng, ng, ng)] * (1.0 / por.eps[mesh.idx_raw(slab_i1 - 3 + ng, ng, ng)])));
                            let t_lo = pr_lo.p / (pr_lo.rho * R_GAS);
                            let t_hi = pr_hi.p / (pr_hi.rho * R_GAS);
                            let t_err = (t_lo - t_hi).abs() / (0.5 * (t_lo + t_hi)).max(1.0);
                            (dp, (m_up - m_dn).abs() / m_mid, t_err)
                        },
                    )
                });
            if prev_dp.is_finite()
                && (dp_now - prev_dp).abs() <= 2e-4 * dp_now.abs().max(1e-6)
                && mdot_mismatch <= 5e-4
                && t_mismatch <= 2e-3
            {
                converged_chunks += 1;
                if converged_chunks >= 3 {
                    break;
                }
            } else {
                converged_chunks = 0;
            }
            prev_dp = dp_now;
        }
    }

    let (p_up, p_dn, mdot, t_slab, profile) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64, f64, Vec<(f64, f64, f64)>)>(
            &parent,
            "cfd",
            |mesh| {
                inspect_subapp_resource::<
                    FieldRegistry,
                    (f64, f64, f64, f64, Vec<(f64, f64, f64)>),
                >(&parent, "cfd", |reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                    let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                    let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                    let p_up = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                    let p_dn = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                    let mut t_sum = 0.0;
                    for i in slab_i0..slab_i1 {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let pr = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                        t_sum += pr.p / (pr.rho * R_GAS);
                    }
                    let t_slab = t_sum / (slab_i1 - slab_i0) as f64;
                    let mdot = state.u[c_mid].rho_u;
                    let mut prof = Vec::new();
                    if capture_profile {
                        for i in 0..nx {
                            let c = mesh.idx_raw(i + ng, ng, ng);
                            let x = (i as f64 + 0.5) * dx;
                            let p = cell_intrinsic_pressure(&state, &por, &eos, c);
                            prof.push((x, p, por.eps[c]));
                        }
                    }
                    (p_up, p_dn, mdot, t_slab, prof)
                })
            },
        );

    let dp_sim = p_up - p_dn;
    let rho_avg = 0.5 * (p_up + p_dn) / (R_GAS * t_slab);
    let u_sup = mdot / rho_avg;
    let dp_analytic = compressible_darcy_forchheimer_dp(
        &analytic_law,
        eps,
        slab_len,
        mdot,
        mu,
        t_slab,
        p_dn,
    );
    let dp_inc = slab_len * analytic_law.analytic_dp_dx(eps, rho_avg, mu, u_sup);
    let re_k = analytic_law.forchheimer_number(eps, rho_avg, mu, u_sup);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-30);

    SlabResult {
        p_dn,
        dp_sim,
        dp_analytic,
        dp_inc,
        mdot,
        u_sup,
        re_k,
        rel_err,
        profile,
    }
}

fn main() {
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let t0 = 300.0;

    // ─── Series A: Darcy–Forchheimer constant per-point law (phi = 0.14) ─────
    let nx = 160;
    let slab_i0 = 48;
    let slab_i1 = 112; // L = 0.4 m
    let phi_df = 0.14;
    let df_law = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 150.0,
    };
    let u_df_list: [f64; 10] = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0];
    for &u_in in &u_df_list {
        let capture = (u_in - 2.0).abs() < 1e-12;
        let res = run_slab_case(
            nx,
            slab_i0,
            slab_i1,
            phi_df,
            PointPermeability::uniform(df_law.clone()),
            df_law.clone(),
            u_in,
            mu,
            p_out,
            t0,
            6000,
            24000,
            capture,
        );
        println!(
            "DF_SWEEP,{u_in:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            res.u_sup, res.re_k, res.dp_sim, res.dp_analytic, res.dp_inc, res.rel_err, res.mdot
        );
        if capture {
            for (x, p, e) in &res.profile {
                println!("PROFILE,df_uniform,{x:.6},{p:.6},{e:.6}");
            }
        }
    }

    // ─── Series B: Ergun (1952) packed-bed cross-check (phi = 0.55, d = 4 mm) ─
    let phi_ergun = 0.55;
    let d_ergun = 4.0e-3;
    let ergun_law = PermeabilityLaw::Ergun { diameter: d_ergun };
    let u_ergun_list = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 4.0];
    for &u_in in &u_ergun_list {
        let res = run_slab_case(
            nx,
            slab_i0,
            slab_i1,
            phi_ergun,
            PointPermeability::uniform(ergun_law.clone()),
            ergun_law.clone(),
            u_in,
            mu,
            p_out,
            t0,
            6000,
            40000,
            false,
        );
        let re_p = res.mdot * d_ergun / (mu * phi_ergun);
        println!(
            "ERGUN_SWEEP,{u_in:.6e},{:.6e},{:.6e},{re_p:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
            res.u_sup, res.re_k, res.dp_sim, res.dp_analytic, res.dp_inc, res.rel_err
        );
    }

    // ─── Series C: Two-layer graded per-point permeability law ───────────────
    let n_pts = slab_i1 - slab_i0;
    let half = n_pts / 2;
    let law_a = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 100.0,
    };
    let law_b = PermeabilityLaw::Constant {
        permeability: 4.0e-8,
        forchheimer: 250.0,
    };
    let mut graded_laws = Vec::with_capacity(n_pts);
    for idx in 0..n_pts {
        graded_laws.push(if idx < half {
            law_a.clone()
        } else {
            law_b.clone()
        });
    }
    let u_graded = 1.5;
    let res_g = run_slab_case(
        nx,
        slab_i0,
        slab_i1,
        phi_df,
        PointPermeability::per_point(graded_laws),
        law_a.clone(), // placeholder; compute exact 2-layer analytic below
        u_graded,
        mu,
        p_out,
        t0,
        6000,
        24000,
        true,
    );
    let len_half = 0.5 * (slab_i1 - slab_i0) as f64 / nx as f64;
    let dp_b = compressible_darcy_forchheimer_dp(
        law_b,
        1.0 - phi_df,
        len_half,
        res_g.mdot,
        mu,
        t0,
        res_g.p_dn,
    );
    let dp_a = compressible_darcy_forchheimer_dp(
        law_a,
        1.0 - phi_df,
        len_half,
        res_g.mdot,
        mu,
        t0,
        res_g.p_dn + dp_b,
    );
    let dp_graded_analytic = dp_a + dp_b;
    let graded_err = (res_g.dp_sim - dp_graded_analytic).abs() / dp_graded_analytic;
    println!(
        "GRADED,{u_graded:.6e},{:.6e},{dp_graded_analytic:.6e},{graded_err:.6e},{dp_a:.6e},{dp_b:.6e}",
        res_g.dp_sim
    );
    for (x, p, e) in &res_g.profile {
        println!("PROFILE,df_graded,{x:.6},{p:.6},{e:.6}");
    }

    // ─── Series D: Grid refinement convergence at Re_K ~ 1.9 ─────────────────
    for &(nx_g, min_s, max_s) in &[
        (40usize, 2500usize, 8000usize),
        (80, 4500, 15000),
        (160, 8000, 24000),
    ] {
        let i0 = (nx_g * 3) / 10;
        let i1 = (nx_g * 7) / 10;
        let res_c = run_slab_case(
            nx_g,
            i0,
            i1,
            phi_df,
            PointPermeability::uniform(df_law.clone()),
            df_law.clone(),
            2.0,
            mu,
            p_out,
            t0,
            min_s,
            max_s,
            false,
        );
        println!(
            "GRID_CONV,{nx_g},{:.6e},{:.6e},{:.6e}",
            res_c.dp_sim, res_c.dp_analytic, res_c.rel_err
        );
    }
}
