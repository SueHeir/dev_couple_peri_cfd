//! Verification gate for:
//! 1. C¹ quadratic B-spline (B2) conservative deposition, MPI rank-decomposition
//!    invariance, discrete adjointness, and 2nd-order interpolation convergence.
//! 2. B2 vs Trilinear beat-frequency aliasing suppression under incommensurate
//!    solid compression.
//! 3. Compaction work term `-p ∂ε/∂t`: exact adiabatic (isentropic) gas
//!    thermodynamics during rapid uniform porous compaction + RK3 temporal
//!    convergence + negative control (`enable_compaction_work = false`).
//! 4. Transient 1-D volume-averaged porous Euler MMS with time-varying `ε(x, t)`
//!    + negative control (`enable_compaction_work = false`).
//!
//! Emits structured CSV rows prefixed by `B2_DEFORM,`, `B2_DECOMP,`,
//! `B2_ADJOINT,`, `B2_INTERP,`, `ALIASING,`, `COMPACTION,`, and `TRANSIENT_MMS,`
//! for `sweep.py` to parse, gate, and plot.

use std::any::TypeId;
use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    advance_to_time_target, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig,
    SolverPlugin, TimeTargetPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, FieldData, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh,
    UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::ResMut;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};
use soil_verlet::VelocityVerletPlugin;

const GAMMA: f64 = 1.4;

fn make_mesh_cfg(nx: usize, ny: usize, nz: usize, hi: Vec3) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: hi,
        ..Default::default()
    }
}

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
}

fn make_block_points(lo: Vec3, hi: Vec3, n: [usize; 3], target_phi: f64) -> Vec<PeriPoint> {
    let total_block_vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    let count = n[0] * n[1] * n[2];
    let vp = target_phi * total_block_vol / count as f64;
    let dx = [
        (hi[0] - lo[0]) / n[0] as f64,
        (hi[1] - lo[1]) / n[1] as f64,
        (hi[2] - lo[2]) / n[2] as f64,
    ];
    let mut pts = Vec::with_capacity(count);
    let mut id = 1u64;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        lo[0] + (i as f64 + 0.5) * dx[0],
                        lo[1] + (j as f64 + 0.5) * dx[1],
                        lo[2] + (k as f64 + 0.5) * dx[2],
                    ],
                    vel: [0.0; 3],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    pts
}

// ─── Gate 1: B2 deforming-solid conservation, rank invariance & adjointness ──

fn run_b2_deform_and_decomp() {
    for &n in &[8usize, 16, 32, 64] {
        let np = (2 * n).max(16);
        let base_pts = make_block_points([0.15, 0.15, 0.05], [0.75, 0.75, 0.25], [np, np, 8], 0.14);
        let total_v_pts: f64 = 0.14 * 0.6 * 0.6 * 0.2;

        for &(kname, kernel) in &[
            ("trilinear", DepositionKernel::Trilinear),
            ("quadratic_bspline", DepositionKernel::QuadraticBSpline),
        ] {
            let cfg_mesh = make_mesh_cfg(n, n, 4, [1.0, 1.0, 0.3]);
            let mut pts_v = base_pts.clone();
            for p in &mut pts_v {
                p.vel = [
                    0.4 * (2.0 * PI * p.pos[1]).sin(),
                    -0.3 * (2.0 * PI * p.pos[0]).cos(),
                    0.05 * (2.0 * PI * p.pos[0]).sin(),
                ];
            }
            let mut peri = build_peri_subapp(&pts_v, 1000.0, 0.02);
            peri.add_plugins(VelocityVerletPlugin::new());
            fn zero_force(mut atoms: ResMut<Atom>) {
                for i in 0..atoms.nlocal() as usize {
                    atoms.force[i] = [0.0; 3];
                }
            }
            peri.add_update_system(zero_force, ParticleSimScheduleSet::Force);

            let rho0 = 1.2;
            let p0 = 101_325.0;
            let t0 = p0 / (rho0 * R_GAS);
            let init = move |_x: Vec3| {
                let eos = IdealGas::air();
                eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0))
            };
            let mut cfd = App::new();
            cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
                .add_plugins(CfdStatePlugin::new(init))
                .add_plugins(IdealGasPlugin)
                .add_plugins(PorosityPlugin::pure_gas());

            let pcfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::NONE,
                eps_min: 1e-6,
            };
            let mut parent = couple_peri_cfd(peri, cfd, pcfg);

            let mut max_vol_err = 0.0f64;
            let mut max_clamped = 0usize;
            for _step in 0..20 {
                parent.run();
                let stats: DepositionStats = read_subapp_resource(&parent, "cfd");
                let err = relative_volume_error(stats.deposited_volume_local, total_v_pts);
                max_vol_err = max_vol_err.max(err);
                max_clamped = max_clamped.max(stats.clamped_cells);
            }
            println!(
                "B2_DEFORM,{kname},{n},{},{max_vol_err:.6e},{max_clamped}",
                base_pts.len()
            );
        }
    }

    // Decomposition invariance for B2 across rank grids
    let serial_cfg = make_mesh_cfg(32, 32, 8, [1.0, 1.0, 0.3]);
    let serial_mesh = UniformMesh::from_config(&serial_cfg);
    let global = GlobalUniformGrid::from_serial_mesh(&serial_mesh);
    let mut pts = make_block_points([0.1, 0.1, 0.04], [0.85, 0.85, 0.26], [48, 48, 8], 0.14);
    for p in &mut pts {
        p.pos[0] = (p.pos[0] + 0.04 * (2.0 * PI * p.pos[1]).sin()).clamp(0.0, 1.0);
        p.pos[1] = (p.pos[1] + 0.03 * (2.0 * PI * p.pos[0]).cos()).clamp(0.0, 1.0);
    }
    let total_v_pts = 0.14 * 0.75 * 0.75 * 0.22;
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let mut serial_por = PorosityField::default();
    deposit_solid_fraction(&serial_mesh, &pts, &mut serial_por, pcfg);

    for &pdims in &[[1, 1, 1], [2, 1, 1], [2, 2, 1], [2, 2, 2], [4, 2, 1]] {
        let n_ranks = (pdims[0] * pdims[1] * pdims[2]) as usize;
        let mut sum_vol = 0.0;
        let mut max_phi_diff = 0.0f64;
        for r in 0..n_ranks {
            let coords = rank_pos(r as i32, pdims);
            let sub_mesh = UniformMesh::from_config_decomposed(&serial_cfg, pdims, coords);
            let mut sub_por = PorosityField::default();
            let stats = deposit_solid_fraction_global(&sub_mesh, &global, &pts, &mut sub_por, pcfg);
            sum_vol += stats.deposited_volume_local;
            let offset = global.local_offset(&sub_mesh);
            let ldims = sub_mesh.dims();
            let ng_s = serial_mesh.n_ghost();
            let ng_sub = sub_mesh.n_ghost();
            for k in 0..ldims[2] {
                for j in 0..ldims[1] {
                    for i in 0..ldims[0] {
                        let c_sub = sub_mesh.idx_raw(i + ng_sub, j + ng_sub, k + ng_sub);
                        let c_ser = serial_mesh.idx_raw(
                            offset[0] + i + ng_s,
                            offset[1] + j + ng_s,
                            offset[2] + k + ng_s,
                        );
                        max_phi_diff =
                            max_phi_diff.max((sub_por.phi[c_sub] - serial_por.phi[c_ser]).abs());
                    }
                }
            }
        }
        let vol_err = relative_volume_error(sum_vol, total_v_pts);
        println!(
            "B2_DECOMP,{}x{}x{},{n_ranks},{vol_err:.6e},{max_phi_diff:.6e}",
            pdims[0], pdims[1], pdims[2]
        );
    }
}

// ─── Gate 2: B2 vs Trilinear interpolation convergence & adjointness ─────────

fn run_b2_interp_convergence() {
    let eos = IdealGas::air();
    for &n in &[8usize, 16, 32, 64, 128] {
        let cfg_mesh = make_mesh_cfg(n, n, 1, [1.0, 1.0, 0.1]);
        let mesh = UniformMesh::from_config(&cfg_mesh);
        let ng = mesh.n_ghost();

        let mut state = CfdState::default();
        state.resize(mesh.n_cells_total());
        let mut por = PorosityField::default();
        por.reset_pure_gas(mesh.n_cells_total());

        let exact_p = |x: f64, y: f64| 100_000.0 + 4_000.0 * (2.0 * PI * x).sin() * (2.0 * PI * y).cos();
        let exact_dpdx = |x: f64, y: f64| 4_000.0 * 2.0 * PI * (2.0 * PI * x).cos() * (2.0 * PI * y).cos();
        let exact_u = |x: f64, y: f64| 30.0 + 5.0 * (2.0 * PI * x).cos() * (2.0 * PI * y).sin();

        // Populate interior + periodic ghosts
        for k in 0..mesh.dims()[2] + 2 * ng {
            for j in 0..mesh.dims()[1] + 2 * ng {
                for i in 0..mesh.dims()[0] + 2 * ng {
                    let c = mesh.idx_raw(i, j, k);
                    let xc = mesh.cell_centroid(c);
                    let p = exact_p(xc[0], xc[1]);
                    let rho = 1.2 + 0.1 * (2.0 * PI * xc[0]).sin();
                    let u = exact_u(xc[0], xc[1]);
                    let t = p / (rho * R_GAS);
                    state.u[c] = eos.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t));
                }
            }
        }

        // Fixed interior probe points
        let mut pts = Vec::new();
        for j in 0..16 {
            for i in 0..16 {
                pts.push(PeriPoint {
                    id: (j * 16 + i + 1) as u64,
                    pos: [
                        0.05 + 0.90 * (i as f64 + 0.37) / 16.0,
                        0.05 + 0.90 * (j as f64 + 0.63) / 16.0,
                        0.05,
                    ],
                    vel: [0.0; 3],
                    volume: 1.0e-4,
                });
            }
        }

        for &(kname, kernel) in &[
            ("trilinear", DepositionKernel::Trilinear),
            ("quadratic_bspline", DepositionKernel::QuadraticBSpline),
        ] {
            let pcfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::ALL,
                eps_min: 1e-6,
            };
            let gas = interpolate_gas_to_points(&mesh, &state, &por, &eos, &pts, pcfg);
            let mut ep_sq = 0.0;
            let mut eu_sq = 0.0;
            let mut egp_sq = 0.0;
            let mut np_sq = 0.0;
            let mut nu_sq = 0.0;
            let mut ngp_sq = 0.0;
            for (g, p) in gas.iter().zip(pts.iter()) {
                let pe = exact_p(p.pos[0], p.pos[1]);
                let ue = exact_u(p.pos[0], p.pos[1]);
                let gpe = exact_dpdx(p.pos[0], p.pos[1]);
                ep_sq += (g.p - pe).powi(2);
                eu_sq += (g.vel[0] - ue).powi(2);
                egp_sq += (g.grad_p[0] - gpe).powi(2);
                np_sq += pe.powi(2);
                nu_sq += ue.powi(2);
                ngp_sq += gpe.powi(2);
            }
            println!(
                "B2_INTERP,{kname},{n},{:.6e},{:.6e},{:.6e}",
                (ep_sq / np_sq).sqrt(),
                (eu_sq / nu_sq).sqrt(),
                (egp_sq / ngp_sq).sqrt()
            );

            if n == 64 && kernel == DepositionKernel::QuadraticBSpline {
                let mut por_dep = PorosityField::default();
                deposit_solid_fraction(&mesh, &pts, &mut por_dep, pcfg);
                let lhs: f64 = gas.iter().zip(pts.iter()).map(|(g, p)| g.p * p.volume).sum();
                let mut rhs = 0.0;
                for j in 0..n {
                    for i in 0..n {
                        let c = mesh.idx_raw(i + ng, j + ng, ng);
                        let p_c = cell_intrinsic_pressure(&state, &por, &eos, c);
                        rhs += p_c * por_dep.phi[c] * mesh.cell_volume(c);
                    }
                }
                let adj_err = (lhs - rhs).abs() / rhs.abs().max(1e-30);
                println!("B2_ADJOINT,{kname},{n},{adj_err:.6e}");
            }
        }
    }
}

// ─── Gate 3: Beat-frequency aliasing suppression under solid compression ─────

fn run_aliasing_sweep() {
    let nx = 32usize;
    let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let ng = mesh.n_ghost();
    let total_vol = 1.0 * 0.1 * 0.1;

    // Sweep incommensurate particle counts per cell (representing compressed
    // uniform porous solids where dx_p / dx is non-integer).
    for &n_pts in &[51usize, 57, 67, 73, 79, 85, 91, 103] {
        let target_phi = 0.14 * (n_pts as f64 / 64.0);
        let vp = target_phi * total_vol / n_pts as f64;
        let pts: Vec<PeriPoint> = (0..n_pts)
            .map(|i| PeriPoint {
                id: (i + 1) as u64,
                pos: [(i as f64 + 0.5) / n_pts as f64, 0.05, 0.05],
                vel: [0.0; 3],
                volume: vp,
            })
            .collect();

        for &(kname, kernel) in &[
            ("nearest", DepositionKernel::NearestCell),
            ("trilinear", DepositionKernel::Trilinear),
            ("quadratic_bspline", DepositionKernel::QuadraticBSpline),
        ] {
            let mut por = PorosityField::default();
            let pcfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::PERIODIC_X,
                eps_min: 1e-6,
            };
            deposit_solid_fraction(&mesh, &pts, &mut por, pcfg);
            let mut min_phi = f64::INFINITY;
            let mut max_phi = f64::NEG_INFINITY;
            let mut sum_sq = 0.0;
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, ng, ng);
                let phi = por.phi[c];
                min_phi = min_phi.min(phi);
                max_phi = max_phi.max(phi);
                sum_sq += (phi - target_phi).powi(2);
            }
            let p2p_rel = (max_phi - min_phi) / target_phi;
            let rms_rel = (sum_sq / nx as f64).sqrt() / target_phi;
            let ppc = n_pts as f64 / nx as f64;
            println!("ALIASING,{kname},{n_pts},{ppc:.5},{p2p_rel:.6e},{rms_rel:.6e}");
        }
    }
}

// ─── Gate 4: Adiabatic uniform compaction thermodynamics & RK3 convergence ───

fn run_compaction_ode_sweep() {
    let eps0: f64 = 0.85;
    let eps1: f64 = 0.45;
    let t_end = 1e-3;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let rate = (eps1 - eps0) / t_end;

    let ratio = eps0 / eps1;
    let rho_exact = rho0 * ratio;
    let p_exact = p0 * ratio.powf(GAMMA);
    let t_exact = t0 * ratio.powf(GAMMA - 1.0);
    let s_exact = p0 / rho0.powf(GAMMA);

    let cases: &[(&str, bool, usize)] = &[
        ("compaction_on", true, 4),
        ("compaction_on", true, 8),
        ("compaction_on", true, 16),
        ("compaction_on", true, 32),
        ("compaction_on", true, 64),
        ("neg_control_off", false, 64),
    ];

    for &(label, enable_work, n_steps) in cases {
        let cfg_mesh = make_mesh_cfg(4, 1, 1, [1.0, 0.1, 0.1]);
        let init = move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0)) * eps0
        };
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed_transient(
                move |_x, t| eps0 + rate * t,
                move |_x, _t| rate,
            ))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::Unlimited,
            ))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(TimeTargetPlugin::new(t_end))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: Some(t_end / n_steps as f64),
                viscous: false,
            }));

        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .enable_compaction_work = enable_work;

        app.prepare();
        let _steps = advance_to_time_target(&mut app);

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let eos = IdealGas::air();
        let ng = mesh.n_ghost();
        let c = mesh.idx_raw(ng, ng, ng);
        let prim = eos.cons_to_prim(&(state.u[c] * (1.0 / eps1)));

        let rho_err = (prim.rho - rho_exact).abs() / rho_exact;
        let p_err = (prim.p - p_exact).abs() / p_exact;
        let t_err = (prim.t - t_exact).abs() / t_exact;
        let s_err = ((prim.p / prim.rho.powf(GAMMA)) - s_exact).abs() / s_exact;
        println!(
            "COMPACTION,{label},{n_steps},{:.6e},{rho_err:.6e},{p_err:.6e},{t_err:.6e},{s_err:.6e}",
            t_end / n_steps as f64
        );
    }
}

// ─── Gate 5: Transient 1-D porous Euler MMS with time-varying eps(x, t) ──────

fn run_transient_mms_sweep() {
    const K: f64 = 2.0 * PI;
    const OMEGA: f64 = 200.0;
    const EPS0: f64 = 0.85;
    const A_EPS: f64 = 0.10;
    const RHO0: f64 = 1.2;
    const A_RHO: f64 = 0.15;
    const U0: f64 = 40.0;
    const A_U: f64 = 10.0;
    const P0: f64 = 100_000.0;
    const A_P: f64 = 5_000.0;

    fn eps_fn(x: f64, t: f64) -> (f64, f64, f64) {
        let ph = K * x - OMEGA * t;
        (
            EPS0 + A_EPS * ph.sin(),
            A_EPS * K * ph.cos(),
            -A_EPS * OMEGA * ph.cos(),
        )
    }

    fn exact_cons(x: f64, t: f64) -> ConsVar {
        let (eps, _, _) = eps_fn(x, t);
        let rho = RHO0 + A_RHO * (K * x - OMEGA * t).sin();
        let u = U0 + A_U * (K * x - OMEGA * t).cos();
        let p = P0 + A_P * (K * x + OMEGA * t).sin();
        let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
        ConsVar::new(eps * rho, eps * rho * u, 0.0, 0.0, eps * rho_e)
    }

    fn source_fn(x: f64, t: f64) -> ConsVar {
        let (eps, deps_dx, deps_dt) = eps_fn(x, t);
        let phi_m = K * x - OMEGA * t;
        let phi_p = K * x + OMEGA * t;

        let rho = RHO0 + A_RHO * phi_m.sin();
        let drho_dt = -A_RHO * OMEGA * phi_m.cos();
        let drho_dx = A_RHO * K * phi_m.cos();

        let u = U0 + A_U * phi_m.cos();
        let du_dt = A_U * OMEGA * phi_m.sin();
        let du_dx = -A_U * K * phi_m.sin();

        let p = P0 + A_P * phi_p.sin();
        let dp_dt = A_P * OMEGA * phi_p.cos();
        let dp_dx = A_P * K * phi_p.cos();

        let rho_e = p / (GAMMA - 1.0) + 0.5 * rho * u * u;
        let drhoe_dt = dp_dt / (GAMMA - 1.0) + 0.5 * drho_dt * u * u + rho * u * du_dt;
        let drhoe_dx = dp_dx / (GAMMA - 1.0) + 0.5 * drho_dx * u * u + rho * u * du_dx;

        let s_rho =
            deps_dt * rho + eps * drho_dt + deps_dx * rho * u + eps * (drho_dx * u + rho * du_dx);
        let d_rhou_dt = drho_dt * u + rho * du_dt;
        let d_rhou2_dx = drho_dx * u * u + 2.0 * rho * u * du_dx;
        let s_rhou = deps_dt * rho * u
            + eps * d_rhou_dt
            + deps_dx * rho * u * u
            + eps * d_rhou2_dx
            + eps * dp_dx;
        let h = rho_e + p;
        let dh_dx = drhoe_dx + dp_dx;
        let s_rhoe =
            deps_dt * (rho_e + p) + eps * drhoe_dt + deps_dx * h * u + eps * (dh_dx * u + h * du_dx);

        ConsVar::new(s_rho, s_rhou, 0.0, 0.0, s_rhoe)
    }

    let t_end = 5e-4;
    let cases: &[(&str, bool, usize)] = &[
        ("muscl2_on", true, 16),
        ("muscl2_on", true, 32),
        ("muscl2_on", true, 64),
        ("muscl2_on", true, 128),
        ("neg_control_off", false, 64),
    ];

    for &(label, enable_work, nx) in cases {
        let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(|x: Vec3| exact_cons(x[0], 0.0)))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed_transient(
                |x: Vec3, t: f64| eps_fn(x[0], t).0,
                |x: Vec3, t: f64| eps_fn(x[0], t).2,
            ))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::Unlimited,
            ))
            .add_plugins(MmsSourcePlugin::<UniformMesh>::new(|x: Vec3, t: f64| {
                source_fn(x[0], t)
            }))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(TimeTargetPlugin::new(t_end))
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.3,
                fixed_dt: None,
                viscous: false,
            }));

        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .enable_compaction_work = enable_work;

        app.prepare();
        let _steps = advance_to_time_target(&mut app);

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let ng = mesh.n_ghost();

        let (mut er_sq, mut em_sq, mut ee_sq) = (0.0, 0.0, 0.0);
        let (mut nr_sq, mut nm_sq, mut ne_sq) = (0.0, 0.0, 0.0);
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            let x = mesh.cell_centroid(c)[0];
            let ex = exact_cons(x, t_end);
            er_sq += (state.u[c].rho - ex.rho).powi(2);
            em_sq += (state.u[c].rho_u - ex.rho_u).powi(2);
            ee_sq += (state.u[c].rho_e - ex.rho_e).powi(2);
            nr_sq += ex.rho.powi(2);
            nm_sq += ex.rho_u.powi(2);
            ne_sq += ex.rho_e.powi(2);
        }
        println!(
            "TRANSIENT_MMS,{label},{nx},{:.6e},{:.6e},{:.6e}",
            (er_sq / nr_sq).sqrt(),
            (em_sq / nm_sq).sqrt(),
            (ee_sq / ne_sq).sqrt()
        );
    }
}

fn main() {
    run_b2_deform_and_decomp();
    run_b2_interp_convergence();
    run_aliasing_sweep();
    run_compaction_ode_sweep();
    run_transient_mms_sweep();
}
