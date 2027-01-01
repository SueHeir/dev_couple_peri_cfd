//! Rung F2 Stiff-Drag Verification: Point-implicit Darcy–Forchheimer stability,
//! non-stiff agreement with explicit RK3, temporal convergence, and high-phi /
//! high-speed steady porous-slab pressure-drop accuracy.
//!
//! Emits structured CSV rows prefixed by `NON_STIFF_CONV,`, `STIFF_STABILITY,`,
//! `STIFF_SLAB,`, `STIFF_GRID_CONV,`, and `STIFF_NEG_CTRL,`.

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    record_unusable_states, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig,
    SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};

fn total_gas_momentum_x(parent: &App) -> f64 {
    inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let mut p = 0.0;
            for (c, u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
                if mesh.is_local_cell(c) {
                    p += u_c.rho_u * mesh.cell_volume(c);
                }
            }
            p
        })
    })
}

fn total_solid_momentum_x(parent: &App) -> f64 {
    inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        let mut p = 0.0;
        for i in 0..(atoms.nlocal() as usize) {
            p += atoms.mass[i] * atoms.vel[i][0];
        }
        p
    })
}

struct RelaxResult {
    ok: bool,
    u_end: f64,
    p_min: f64,
    mom_err: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_relaxation(
    phi: f64,
    law: PermeabilityLaw,
    u0: f64,
    dt: f64,
    steps: usize,
    integration: DragIntegration,
    kick_solid: bool,
) -> RelaxResult {
    let nx = 8;
    let lx = 2.0; // dx = 0.25 m keeps acoustic CFL < 1 up to dt / tau_drag = 1000
    let ly = 0.5;
    let lz = 0.5;
    let dx = lx / nx as f64;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    let mut pts = Vec::with_capacity(nx);
    for i in 0..nx {
        pts.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * ly * lz,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, dt);
    if kick_solid {
        peri.add_update_system(
            apply_interphase_velocity_kick_system,
            ParticleSimScheduleSet::Force,
        );
    } else {
        peri.add_update_system(
            apply_interphase_forces_system,
            ParticleSimScheduleSet::Force,
        );
    }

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
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, u0, 0.0, 0.0, p0, t0)) * eps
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
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));

    // The explicit control case is expected to blow up.
    if integration == DragIntegration::Explicit {
        record_unusable_states(&mut cfd);
    }

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [true, false, false],
        },
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration,
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    let p_tot_0 = total_gas_momentum_x(&parent) + total_solid_momentum_x(&parent);
    let mut max_mom_err = 0.0f64;

    for _ in 0..steps {
        parent.run();
        if kick_solid {
            let p_tot = total_gas_momentum_x(&parent) + total_solid_momentum_x(&parent);
            let err = (p_tot - p_tot_0).abs() / p_tot_0.abs().max(1e-30);
            if err.is_finite() {
                max_mom_err = max_mom_err.max(err);
            } else {
                max_mom_err = f64::NAN;
            }
        }
    }

    let (ok, u_end, p_min) =
        inspect_subapp_resource::<UniformMesh, (bool, f64, f64)>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, (bool, f64, f64)>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let mut ok = true;
                let mut u_sum = 0.0;
                let mut p_min = f64::INFINITY;
                for i in 0..nx {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    let u_intr = state.u[c] * (1.0 / por.eps[c]);
                    let pr = eos.cons_to_prim(&u_intr);
                    if !pr.rho.is_finite()
                        || !pr.u.is_finite()
                        || !pr.p.is_finite()
                        || pr.p <= 0.0
                        || pr.rho <= 0.0
                    {
                        ok = false;
                    }
                    u_sum += pr.u;
                    p_min = p_min.min(pr.p);
                }
                (ok, u_sum / nx as f64, p_min)
            })
        });

    RelaxResult {
        ok,
        u_end,
        p_min,
        mom_err: max_mom_err,
    }
}

struct StiffSlabResult {
    ok: bool,
    tau_drag: f64,
    dt_cfl: f64,
    dp_sim: f64,
    dp_analytic: f64,
    rel_err: f64,
    load_ratio: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_stiff_slab(
    nx: usize,
    phi: f64,
    law: PermeabilityLaw,
    u_in: f64,
    p_out: f64,
    integration: DragIntegration,
    max_steps: usize,
) -> StiffSlabResult {
    let lx = 0.16;
    let ly = 0.05;
    let lz = 0.05;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = (nx * 3) / 10;
    let slab_i1 = (nx * 7) / 10;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let eps = 1.0 - phi;
    let mu = 1.85e-5;
    let t0 = 300.0;
    let rho_in = p_out / (R_GAS * t0);
    let tau_drag = law.relaxation_timescale(eps, rho_in, mu, u_in / eps);

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, 1e-6);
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
    let g_target = rho_in * u_in;
    let dp_est = compressible_darcy_forchheimer_dp(&law, eps, slab_len, g_target, mu, t0, p_out);
    let p_in = p_out + dp_est;
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let x0_slab = slab_i0 as f64 * dx;
    let x1_slab = slab_i1 as f64 * dx;
    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let (e, p_loc) = if x[0] < x0_slab {
            (1.0, p_in)
        } else if x[0] > x1_slab {
            (1.0, p_out)
        } else {
            let s = (x[0] - x0_slab) / (x1_slab - x0_slab);
            (eps, p_in + s * (p_out - p_in))
        };
        let rho_loc = p_loc / (R_GAS * t0);
        let u_loc = g_target / (e * rho_loc);
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho_loc, u_loc, 0.0, 0.0, p_loc, t0));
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

    // The explicit control case is expected to blow up.
    if integration == DragIntegration::Explicit {
        record_unusable_states(&mut cfd);
    }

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
        integration,
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    let mut prev_dp = f64::NAN;
    let mut conv_chunks = 0usize;
    let chunk = 500usize;
    let mut step = 0usize;
    while step < max_steps {
        let todo = chunk.min(max_steps - step);
        for _ in 0..todo {
            parent.run();
        }
        step += todo;
        let (ok_now, dp_now, mdot_err) =
            inspect_subapp_resource::<UniformMesh, (bool, f64, f64)>(&parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, (bool, f64, f64)>(&parent, "cfd", |reg| {
                    let state = reg.expect::<CfdState>("CfdState");
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let mut ok = true;
                    for i in 0..nx {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let p = cell_intrinsic_pressure(&state, &por, &eos, c);
                        if !p.is_finite() || p <= 0.0 || !state.u[c].rho.is_finite() {
                            ok = false;
                            break;
                        }
                    }
                    let pad = (nx / 20).max(2);
                    let c_up = mesh.idx_raw(slab_i0 - pad + ng, ng, ng);
                    let c_dn = mesh.idx_raw(slab_i1 + pad + ng, ng, ng);
                    let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                    let dp = cell_intrinsic_pressure(&state, &por, &eos, c_up)
                        - cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                    let m_up = state.u[c_up].rho_u;
                    let m_dn = state.u[c_dn].rho_u;
                    let m_mid = state.u[c_mid].rho_u.abs().max(1e-12);
                    (ok, dp, (m_up - m_dn).abs() / m_mid)
                })
            });
        let usable = inspect_subapp_resource::<SolverState, bool>(&parent, "cfd", |s| {
            s.unusable().is_none()
        });
        if !ok_now || !usable {
            return StiffSlabResult {
                ok: false,
                tau_drag,
                dt_cfl: f64::NAN,
                dp_sim: f64::NAN,
                dp_analytic: f64::NAN,
                rel_err: f64::NAN,
                load_ratio: f64::NAN,
            };
        }
        if step >= 1500
            && prev_dp.is_finite()
            && (dp_now - prev_dp).abs() <= 2e-4 * dp_now.abs().max(1e-6)
            && mdot_err <= 5e-4
        {
            conv_chunks += 1;
            if conv_chunks >= 3 {
                break;
            }
        } else {
            conv_chunks = 0;
        }
        prev_dp = dp_now;
    }

    let (p_up, p_dn, mdot, t_slab, dt_cfl) = inspect_subapp_resource::<UniformMesh, _>(
        &parent,
        "cfd",
        |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                let dt_cfl =
                    inspect_subapp_resource::<SolverState, f64>(&parent, "cfd", |s| s.dt);
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let pad = (nx / 20).max(2);
                let c_up = mesh.idx_raw(slab_i0 - pad + ng, ng, ng);
                let c_dn = mesh.idx_raw(slab_i1 + pad + ng, ng, ng);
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
                (p_up, p_dn, state.u[c_mid].rho_u, t_slab, dt_cfl)
            })
        },
    );

    let f_atoms_x: f64 = inspect_subapp_resource::<Atom, f64>(&parent, "peri", |atoms| {
        (0..(atoms.nlocal() as usize))
            .map(|i| atoms.force[i][0])
            .sum()
    });
    let dp_sim = p_up - p_dn;
    let dp_analytic = compressible_darcy_forchheimer_dp(law, eps, slab_len, mdot, mu, t_slab, p_dn);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.max(1e-30);
    let load_ratio = f_atoms_x / (area * dp_sim);

    StiffSlabResult {
        ok: dp_sim.is_finite() && dp_sim > 0.0,
        tau_drag,
        dt_cfl,
        dp_sim,
        dp_analytic,
        rel_err,
        load_ratio,
    }
}

fn main() {
    println!("# bench_f2_stiff_drag");

    // 1. Non-stiff temporal convergence & agreement with explicit RK3.
    let phi_ns = 0.14;
    let eps_ns = 1.0 - phi_ns;
    let rho0 = 1.2;
    let mu = 1.85e-5;
    let u0 = 10.0;
    let law_ns = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 150.0,
    };
    let tau_ns = law_ns.relaxation_timescale(eps_ns, rho0, mu, u0);
    let t_end = 1.0e-3;
    let u_exact = darcy_forchheimer_relaxation_analytic(&law_ns, eps_ns, rho0, mu, u0, t_end);
    for &steps in &[10usize, 20, 40, 80, 160, 320] {
        let dt = t_end / steps as f64;
        let r_exp = run_relaxation(phi_ns, law_ns.clone(), u0, dt, steps, DragIntegration::Explicit, false);
        let r_imp = run_relaxation(
            phi_ns,
            law_ns.clone(),
            u0,
            dt,
            steps,
            DragIntegration::PointImplicit,
            false,
        );
        let err_exp = (r_exp.u_end - u_exact).abs() / u_exact;
        let err_imp = (r_imp.u_end - u_exact).abs() / u_exact;
        let diff_ie = (r_imp.u_end - r_exp.u_end).abs() / u_exact;
        println!(
            "NON_STIFF_CONV,{steps},{dt:.6e},{:.6e},{u_exact:.8e},{:.8e},{:.8e},{err_exp:.6e},{err_imp:.6e},{diff_ie:.6e}",
            dt / tau_ns,
            r_exp.u_end,
            r_imp.u_end,
        );
    }

    // 2. Stiff stability sweep at high solid fraction (phi = 0.50) and u = 10 m/s
    //    with tau_drag ~ 0.3 us across dt / tau_drag in [0.5, 1000].
    let phi_stiff = 0.50;
    let eps_stiff = 1.0 - phi_stiff;
    let law_stiff = PermeabilityLaw::Constant {
        permeability: 3.0e-12,
        forchheimer: 1.0e5,
    };
    let tau_stiff = law_stiff.relaxation_timescale(eps_stiff, rho0, mu, u0);
    for &ratio in &[0.5f64, 1.0, 2.0, 3.0, 5.0, 10.0, 50.0, 100.0, 1000.0] {
        let dt = ratio * tau_stiff;
        let r_exp =
            run_relaxation(phi_stiff, law_stiff.clone(), u0, dt, 20, DragIntegration::Explicit, true);
        let r_imp = run_relaxation(
            phi_stiff,
            law_stiff.clone(),
            u0,
            dt,
            20,
            DragIntegration::PointImplicit,
            true,
        );
        println!(
            "STIFF_STABILITY,{ratio:.4e},{tau_stiff:.6e},{dt:.6e},{},{:.6e},{},{:.6e},{:.6e},{:.6e}",
            if r_exp.ok { 1 } else { 0 },
            r_exp.u_end,
            if r_imp.ok { 1 } else { 0 },
            r_imp.u_end,
            r_imp.p_min,
            r_imp.mom_err,
        );
    }

    // 3. Stiff 1-D steady porous-slab pressure-drop verification at high phi > 0.4
    //    and u = 10 m/s in ambient air (p_out = 1 atm), running at full acoustic CFL.
    let p_out = 101_325.0;
    let law_slab = PermeabilityLaw::Constant {
        permeability: 3.0e-12,
        forchheimer: 1.0e5,
    };
    for &phi in &[0.45f64, 0.50, 0.55] {
        let r = run_stiff_slab(80, phi, law_slab.clone(), 10.0, p_out, DragIntegration::PointImplicit, 6000);
        println!(
            "STIFF_SLAB,{phi:.2},{:.6e},{:.6e},{:.4},{:.6e},{:.6e},{:.6e},{:.6}",
            r.tau_drag,
            r.dt_cfl,
            r.dt_cfl / r.tau_drag,
            r.dp_sim,
            r.dp_analytic,
            r.rel_err,
            r.load_ratio,
        );
    }

    // 4. Grid convergence on the stiff phi = 0.50, u = 10 m/s slab.
    for &nx in &[40usize, 80, 160] {
        let r = run_stiff_slab(nx, 0.50, law_slab.clone(), 10.0, p_out, DragIntegration::PointImplicit, 8000);
        println!(
            "STIFF_GRID_CONV,{nx},{:.6e},{:.6e},{:.4},{:.6e},{:.6e},{:.6e},{:.6}",
            r.tau_drag,
            r.dt_cfl,
            r.dt_cfl / r.tau_drag,
            r.dp_sim,
            r.dp_analytic,
            r.rel_err,
            r.load_ratio,
        );
    }

    // 5. Negative control: explicit RK3 on the same stiff slab at acoustic CFL.
    let r_neg = run_stiff_slab(80, 0.50, law_slab, 10.0, p_out, DragIntegration::Explicit, 500);
    println!(
        "STIFF_NEG_CTRL,80,0.50,{:.6e},{}",
        r_neg.tau_drag,
        if r_neg.ok { 1 } else { 0 }
    );
}
