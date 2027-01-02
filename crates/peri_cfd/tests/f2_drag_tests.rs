//! Rung F2 unit and integration tests for Darcy–Forchheimer momentum exchange:
//! 1. PermeabilityLaw algebra & exact Ergun (1952) / MacDonald (1979) equivalence.
//! 2. Exact round-off momentum conservation (drag pair, nozzle/pgrad duality,
//!    and multi-step coupled Euler + TVD-RK3 through `grass_multi`).
//! 3. Steady 1-D porous-slab pressure drop vs analytic Darcy–Forchheimer & Ergun.
//! 4. Static porous solid load under imposed pressure difference (+ negative
//!    control omitting `-V grad(p)`).

mod common;

use std::f64::consts::PI;

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    record_unusable_states, CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig,
    SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};

#[test]
fn permeability_law_ergun_and_quadratic_inversion() {
    let _mpi = mpi_test_guard();
    let eps = 0.45;
    let phi = 1.0 - eps;
    let d = 4.0e-3;
    let rho = 1.2;
    let mu = 1.85e-5;
    let u_rel = 1.5;
    let u_sup = eps * u_rel;

    let ergun = PermeabilityLaw::Ergun { diameter: d };
    let expected_beta = 150.0 * phi * phi * mu / (eps * d * d) + 1.75 * phi * rho * u_rel / d;
    let got_beta = ergun.beta_df(eps, rho, mu, u_rel);
    assert!(
        (got_beta - expected_beta).abs() / expected_beta < 1e-15,
        "Ergun beta mismatch: got {got_beta}, expected {expected_beta}"
    );

    let (inv_k, beta_f) = ergun.inv_k_and_beta_f(eps);
    let const_equiv = PermeabilityLaw::Constant {
        permeability: 1.0 / inv_k,
        forchheimer: beta_f,
    };
    assert!(
        (const_equiv.beta_df(eps, rho, mu, u_rel) - got_beta).abs() / got_beta < 1e-15,
        "Constant(K_ergun, beta_ergun) must match Ergun identically"
    );

    let dp_dx = ergun.analytic_dp_dx(eps, rho, mu, u_sup);
    let u_inv = ergun.analytic_u_sup_for_dp_dx(eps, rho, mu, dp_dx);
    assert!(
        (u_inv - u_sup).abs() / u_sup < 1e-14,
        "analytic_u_sup_for_dp_dx inversion failed: got {u_inv}, expected {u_sup}"
    );

    let mac = PermeabilityLaw::MacDonald { diameter: d };
    let expected_mac = 180.0 * phi * phi * mu / (eps * d * d) + 1.8 * phi * rho * u_rel / d;
    let got_mac = mac.beta_df(eps, rho, mu, u_rel);
    assert!(
        (got_mac - expected_mac).abs() / expected_mac < 1e-15,
        "MacDonald beta mismatch: got {got_mac}, expected {expected_mac}"
    );

    // Kozeny-Carman at reference porosity equals Constant(k_ref, forchheimer_ref).
    let kc = PermeabilityLaw::KozenyCarman {
        k_ref: 1e-7,
        eps_ref: 0.86,
        forchheimer_ref: 150.0,
    };
    let c_ref = PermeabilityLaw::Constant {
        permeability: 1e-7,
        forchheimer: 150.0,
    };
    assert!(
        (kc.beta_df(0.86, rho, mu, u_rel) - c_ref.beta_df(0.86, rho, mu, u_rel)).abs() < 1e-15
    );
}

fn total_gas_momentum(parent: &App) -> Vec3 {
    inspect_subapp_resource::<UniformMesh, Vec3>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, Vec3>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let mut p = [0.0; 3];
            for (c, u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
                if mesh.is_local_cell(c) {
                    let v = mesh.cell_volume(c);
                    p[0] += u_c.rho_u * v;
                    p[1] += u_c.rho_v * v;
                    p[2] += u_c.rho_w * v;
                }
            }
            p
        })
    })
}

#[allow(clippy::unnecessary_cast)]
fn total_solid_momentum(parent: &App) -> Vec3 {
    inspect_subapp_resource::<Atom, Vec3>(parent, "peri", |atoms| {
        let mut p = [0.0; 3];
        for i in 0..(atoms.nlocal() as usize) {
            let m = atoms.mass[i] as f64;
            p[0] += m * atoms.vel[i][0] as f64;
            p[1] += m * atoms.vel[i][1] as f64;
            p[2] += m * atoms.vel[i][2] as f64;
        }
        p
    })
}

#[test]
fn coupled_total_momentum_conserved_to_roundoff_euler_and_rk3() {
    let _mpi = mpi_test_guard();
    let cases = [
        (false, DepositionKernel::NearestCell, DragIntegration::Explicit),
        (false, DepositionKernel::Trilinear, DragIntegration::Explicit),
        (true, DepositionKernel::Trilinear, DragIntegration::Explicit),
        (false, DepositionKernel::NearestCell, DragIntegration::PointImplicit),
        (false, DepositionKernel::Trilinear, DragIntegration::PointImplicit),
        (true, DepositionKernel::Trilinear, DragIntegration::PointImplicit),
        (false, DepositionKernel::NearestCell, DragIntegration::CellExactPointImplicit),
        (false, DepositionKernel::Trilinear, DragIntegration::CellExactPointImplicit),
        (true, DepositionKernel::Trilinear, DragIntegration::CellExactPointImplicit),
    ];
    let plain_and_balanced = cases.iter().flat_map(|&case| [(case, false), (case, true)]);
    for ((use_rk3, kernel, integration), balanced) in plain_and_balanced {
        let nx = 32;
        let ny = 8;
        let nz = 1;
        let lx = 1.0;
        let ly = 0.25;
        let lz = 0.1;
        let dt = 2.0e-6;
        let density_s = 1500.0;

        // Non-uniform PD point cloud with spatially varying per-point K and velocity.
        let mut pts = Vec::new();
        let mut laws = Vec::new();
        let mut id = 1u64;
        let dx_p = lx / nx as f64;
        let dy_p = ly / ny as f64;
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.37) * dx_p;
                let y = (j as f64 + 0.61) * dy_p;
                let z = 0.5 * lz;
                let phi_local = 0.14 + 0.06 * (2.0 * PI * x / lx).sin() * (2.0 * PI * y / ly).cos();
                let vol = phi_local * dx_p * dy_p * lz;
                pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.5 + 0.5 * (2.0 * PI * x / lx).cos(), -0.4, 0.0],
                    volume: vol,
                });
                let k_local = 1.0e-7 * (1.0 + 0.4 * (2.0 * PI * x / lx).sin());
                laws.push(PermeabilityLaw::Constant {
                    permeability: k_local,
                    forchheimer: 120.0,
                });
                id += 1;
            }
        }

        let mut peri = build_peri_subapp(&pts, density_s, dt);
        peri.add_update_system(
            apply_interphase_velocity_kick_system,
            ParticleSimScheduleSet::Force,
        );

        let cfg_mesh = UniformMeshConfig {
            nx,
            ny,
            nz,
            ng: 2,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [lx, ly, lz],
            ..Default::default()
        };
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let init_gas = move |x: Vec3| {
            let eos = IdealGas::air();
            let rho = 1.2 + 0.15 * (2.0 * PI * x[0] / lx).cos();
            let u = 8.0 + 3.0 * (2.0 * PI * x[0] / lx).sin();
            let v = 1.5 * (2.0 * PI * x[1] / ly).sin();
            let p = 101_325.0 + 4000.0 * (2.0 * PI * x[0] / lx).sin()
                + 1500.0 * (2.0 * PI * x[1] / ly).cos();
            let t = p / (rho * R_GAS);
            // Temporary unscaled; we scale by deposited eps right before stepping.
            eos.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t))
        };

        let mut cfd = App::new();
        cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(init_gas))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(if use_rk3 {
                IntegratorPlugin::rk3()
            } else {
                IntegratorPlugin::euler()
            })
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: Some(dt),
                viscous: false,
            }))
            .add_plugins({
                let limiter = IntrinsicLimiter::MonotonizedCentral;
                let plugin = VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, limiter);
                if balanced { plugin.with_drag_balanced_faces() } else { plugin }
            });

        let porosity_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap {
                periodic: [true, true, false],
            },
            eps_min: 1e-6,
        };
        let drag_cfg = DragConfig {
            viscosity: 1.85e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: if use_rk3 {
                StageWeightScheme::TvdRk3
            } else {
                StageWeightScheme::ForwardEuler
            },
            phi_min: 1e-12,
            integration,
        };
        let substeps = if use_rk3 { 3 } else { 1 };
        let mut parent = couple_peri_cfd_momentum(
            peri,
            cfd,
            porosity_cfg,
            drag_cfg,
            PointPermeability::per_point(laws),
            substeps,
        );

        let p_gas_0 = total_gas_momentum(&parent);
        let p_sol_0 = total_solid_momentum(&parent);
        let p_tot_0 = [
            p_gas_0[0] + p_sol_0[0],
            p_gas_0[1] + p_sol_0[1],
            p_gas_0[2] + p_sol_0[2],
        ];
        let p_scale = (p_tot_0[0].powi(2) + p_tot_0[1].powi(2) + p_tot_0[2].powi(2))
            .sqrt()
            .max(1.0);

        for step in 0..10 {
            parent.run();
            let p_gas = total_gas_momentum(&parent);
            let p_sol = total_solid_momentum(&parent);
            let dp = [
                (p_gas[0] + p_sol[0]) - p_tot_0[0],
                (p_gas[1] + p_sol[1]) - p_tot_0[1],
                (p_gas[2] + p_sol[2]) - p_tot_0[2],
            ];
            let err = (dp[0].powi(2) + dp[1].powi(2) + dp[2].powi(2)).sqrt() / p_scale;
            assert!(
                err < 1e-13,
                "momentum conservation failed (rk3={use_rk3}, kernel={kernel:?}, balanced={balanced}, step={step}): rel_err={err:.3e}"
            );
        }
    }
}

#[test]
fn steady_slab_pressure_drop_and_static_load_with_negative_control() {
    let _mpi = mpi_test_guard();
    let nx = 80;
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = 24;
    let slab_i1 = 56;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx; // 0.4 m
    let phi = 0.14;
    let eps = 1.0 - phi;
    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 150.0,
    };
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let rho_in = p_out / (R_GAS * t0);
    let u_sup = 2.0; // Re_K ~ 1.9 (transition regime)

    let mut pts = Vec::new();
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    for &include_pgrad in &[true, false] {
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
                u: u_sup,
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
            let in_slab = x[0] >= slab_i0 as f64 * dx && x[0] <= slab_i1 as f64 * dx;
            let e = if in_slab { eps } else { 1.0 };
            let u_intr = eos.prim_to_cons(&PrimVar::new(rho_in, u_sup / e, 0.0, 0.0, p_out, t0));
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
            include_pressure_grad: include_pgrad,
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
            PointPermeability::uniform(law.clone()),
            3,
        );

        for _ in 0..4000 {
            parent.run();
        }

        let (p_up, p_dn, mdot_slab) = inspect_subapp_resource::<UniformMesh, (f64, f64, f64)>(
            &parent,
            "cfd",
            |mesh| {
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
                        let p_up = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                        let p_dn = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                        let mdot = state.u[c_mid].rho_u; // eps * rho * u_g = G
                        (p_up, p_dn, mdot)
                    },
                )
            },
        );

        let dp_sim = p_up - p_dn;
        let dp_analytic = compressible_darcy_forchheimer_dp(
            &law, eps, slab_len, mdot_slab, mu, t0, p_dn,
        );
        let dp_rel_err = (dp_sim - dp_analytic).abs() / dp_analytic;
        assert!(
            dp_rel_err < 0.02,
            "steady slab dp mismatch: sim={dp_sim:.4}, analytic={dp_analytic:.4}, rel_err={dp_rel_err:.4}"
        );

        #[allow(clippy::unnecessary_cast)]
        let f_atoms_x: f64 = inspect_subapp_resource::<Atom, f64>(&parent, "peri", |atoms| {
            (0..(atoms.nlocal() as usize))
                .map(|i| atoms.force[i][0] as f64)
                .sum()
        });
        let f_expected = area * dp_sim;
        let load_ratio = f_atoms_x / f_expected;
        if include_pgrad {
            assert!(
                (load_ratio - 1.0).abs() < 0.02,
                "static load mismatch with -V grad(p): ratio={load_ratio:.4}, F={f_atoms_x:.4}, A*dp={f_expected:.4}"
            );
        } else {
            // Negative control: omitting -V grad(p) misses fraction phi = 0.14 of total load.
            assert!(
                (load_ratio - eps).abs() < 0.02,
                "negative control expected load_ratio ~ eps={eps:.3}, got {load_ratio:.4}"
            );
        }
    }
}

#[test]
fn point_implicit_quadratic_algebra_limits_and_steady_state() {
    let _mpi = mpi_test_guard();
    let eps = 0.50;
    let rho = 1.2;
    let mu = 1.85e-5;
    let m_g = eps * rho;
    let u_rel: Vec3 = [10.0, -3.0, 2.0];
    let w0 = (u_rel[0] * u_rel[0] + u_rel[1] * u_rel[1] + u_rel[2] * u_rel[2]).sqrt();

    let laws = [
        PermeabilityLaw::Constant {
            permeability: 1.0e-11,
            forchheimer: 0.0,
        },
        PermeabilityLaw::Constant {
            permeability: 1.0e-11,
            forchheimer: 5.0e4,
        },
        PermeabilityLaw::Ergun { diameter: 4.0e-5 },
        PermeabilityLaw::KozenyCarman {
            k_ref: 1.0e-10,
            eps_ref: 0.70,
            forchheimer_ref: 2.0e4,
        },
    ];

    for law in &laws {
        // 1. dt = 0 reduces identically to explicit drag.
        let exp_beta = law.beta_df(eps, rho, mu, w0);
        let r0 = point_implicit_darcy_forchheimer(law, eps, rho, mu, m_g, u_rel, 0.0);
        for (d, &u_d) in u_rel.iter().enumerate() {
            let exp_f = exp_beta * u_d;
            assert!(
                (r0.force_density[d] - exp_f).abs() <= 1e-14 * exp_f.abs().max(1.0),
                "dt=0 mismatch on axis {d}"
            );
        }

        // 2. Exact implicit residual across 12 decades of stiffness dt / tau_drag.
        let tau = law.relaxation_timescale(eps, rho, mu, w0);
        for &ratio in &[1e-6, 1e-2, 1.0, 1e2, 1e6] {
            let dt = ratio * tau;
            let r = point_implicit_darcy_forchheimer(law, eps, rho, mu, m_g, u_rel, dt);
            for (d, &u_d) in u_rel.iter().enumerate() {
                let lhs = m_g * r.rel_vel[d] + dt * r.force_density[d];
                let rhs = m_g * u_d;
                assert!(
                    (lhs - rhs).abs() <= 1e-13 * rhs.abs().max(1.0),
                    "implicit residual failed for ratio={ratio}: lhs={lhs}, rhs={rhs}"
                );
            }
            // Non-negative dissipation: f_d · (w_pred + w*) / 2 >= 0.
            let diss: f64 = (0..3)
                .map(|d| r.force_density[d] * 0.5 * (u_rel[d] + r.rel_vel[d]))
                .sum();
            assert!(diss >= 0.0, "negative dissipation {diss}");

            // 3. Exact steady-state invariance: w_pred = (1 + dt * beta(w0) / m_g) w0.
            let factor = 1.0 + dt * exp_beta / m_g;
            let u_pred_ss = [factor * u_rel[0], factor * u_rel[1], factor * u_rel[2]];
            let r_ss = point_implicit_darcy_forchheimer(law, eps, rho, mu, m_g, u_pred_ss, dt);
            for (d, &u_d) in u_rel.iter().enumerate() {
                assert!(
                    (r_ss.rel_vel[d] - u_d).abs() <= 1e-12 * w0,
                    "steady-state velocity drift for ratio={ratio}: got {}, expected {}",
                    r_ss.rel_vel[d],
                    u_d
                );
                let exp_f = exp_beta * u_d;
                assert!(
                    (r_ss.force_density[d] - exp_f).abs() <= 1e-12 * exp_f.abs().max(1.0),
                    "steady-state force drift for ratio={ratio}"
                );
            }
        }
    }
}

/// Helper for 0-D periodic uniform porous relaxation test.
#[allow(clippy::too_many_arguments)]
fn run_uniform_relaxation(
    phi: f64,
    law: PermeabilityLaw,
    u0: f64,
    dt: f64,
    steps: usize,
    use_rk3: bool,
    kernel: DepositionKernel,
    shift_points: bool,
    integration: DragIntegration,
) -> (bool, f64, f64) {
    let nx = 8;
    let lx = 0.08;
    let ly = 0.01;
    let lz = 0.01;
    let dx = lx / nx as f64;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    let mut pts = Vec::with_capacity(nx);
    let offset = if shift_points { 0.0 } else { 0.5 };
    for i in 0..nx {
        pts.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + offset) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * ly * lz,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, dt);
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
        .add_plugins(if use_rk3 {
            IntegratorPlugin::rk3()
        } else {
            IntegratorPlugin::euler()
        })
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
        kernel,
        wrap: BoundaryWrap {
            periodic: [true, false, false],
        },
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: if use_rk3 {
            StageWeightScheme::TvdRk3
        } else {
            StageWeightScheme::ForwardEuler
        },
        phi_min: 1e-12,
        integration,
    };
    let substeps = if use_rk3 { 3 } else { 1 };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law),
        substeps,
    );

    for _ in 0..steps {
        parent.run();
    }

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
                if !pr.rho.is_finite() || !pr.u.is_finite() || !pr.p.is_finite() || pr.p <= 0.0 {
                    ok = false;
                }
                u_sum += pr.u;
                p_min = p_min.min(pr.p);
            }
            (ok, u_sum / nx as f64, p_min)
        })
    })
}

#[test]
fn point_implicit_matches_explicit_rk3_in_non_stiff_regime() {
    let _mpi = mpi_test_guard();
    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let mu = 1.85e-5;
    let u0 = 10.0;
    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 150.0,
    };
    let tau = law.relaxation_timescale(eps, rho0, mu, u0);
    assert!(tau > 5.0e-4, "expected non-stiff tau_drag, got {tau:.3e}");

    let dt = 2.0e-6; // dt / tau ~ 3e-3
    let steps = 100;
    let t_end = dt * steps as f64;
    let u_exact = darcy_forchheimer_relaxation_analytic(&law, eps, rho0, mu, u0, t_end);

    let (ok_exp, u_exp, _) = run_uniform_relaxation(
        phi,
        law.clone(),
        u0,
        dt,
        steps,
        true,
        DepositionKernel::Trilinear,
        false,
        DragIntegration::Explicit,
    );
    let (ok_imp, u_imp, _) = run_uniform_relaxation(
        phi,
        law,
        u0,
        dt,
        steps,
        true,
        DepositionKernel::Trilinear,
        false,
        DragIntegration::PointImplicit,
    );
    assert!(ok_exp && ok_imp);
    let diff = (u_imp - u_exp).abs() / u_exact;
    let err_imp = (u_imp - u_exact).abs() / u_exact;
    assert!(
        diff < 2.0e-3,
        "PointImplicit vs Explicit mismatch in non-stiff regime: u_imp={u_imp:.6}, u_exp={u_exp:.6}, rel_diff={diff:.3e}"
    );
    assert!(
        err_imp < 2.0e-3,
        "PointImplicit vs analytic mismatch: u_imp={u_imp:.6}, u_exact={u_exact:.6}, rel_err={err_imp:.3e}"
    );
}

#[test]
fn point_implicit_stiff_drag_stability_at_high_phi_and_speed() {
    let _mpi = mpi_test_guard();
    // High solid fraction (phi = 0.50 > 0.4) and speed (u = 10 m/s) with
    // tau_drag ~ 0.3 us, integrated at dt = 10 us (dt / tau_drag ~ 33).
    let phi = 0.50;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let mu = 1.85e-5;
    let u0 = 10.0;
    let law = PermeabilityLaw::Constant {
        permeability: 3.0e-12,
        forchheimer: 1.0e5,
    };
    let tau = law.relaxation_timescale(eps, rho0, mu, u0);
    assert!(
        tau > 1.0e-7 && tau < 5.0e-7,
        "expected tau_drag ~ 0.3 us, got {tau:.3e}"
    );

    let dt = 1.0e-5; // dt / tau_drag ~ 33 (far beyond explicit RK3 limit ~2.5)
    let steps = 20;

    // Negative control: Explicit RK3 must blow up in this stiff regime.
    let (ok_exp, u_exp, _) = run_uniform_relaxation(
        phi,
        law.clone(),
        u0,
        dt,
        steps,
        true,
        DepositionKernel::NearestCell,
        false,
        DragIntegration::Explicit,
    );
    assert!(
        !ok_exp || u_exp.abs() > 1e3 || u_exp < 0.0,
        "expected explicit RK3 to destabilize at dt/tau={:.1}, got ok={ok_exp}, u={u_exp}",
        dt / tau
    );

    // Point-implicit must remain stable, positive-pressure, and monotone across
    // both Euler/RK3 and NearestCell/shifted-Trilinear stencils.
    for &(use_rk3, kernel, shift) in &[
        (false, DepositionKernel::NearestCell, false),
        (true, DepositionKernel::NearestCell, false),
        (true, DepositionKernel::Trilinear, false),
        (true, DepositionKernel::Trilinear, true),
    ] {
        let (ok, u_end, p_min) = run_uniform_relaxation(
            phi,
            law.clone(),
            u0,
            dt,
            steps,
            use_rk3,
            kernel,
            shift,
            DragIntegration::PointImplicit,
        );
        assert!(
            ok && p_min > 0.0 && u_end >= 0.0 && u_end < 1e-2 * u0,
            "PointImplicit failed stiff stability (rk3={use_rk3}, kernel={kernel:?}, shift={shift}): ok={ok}, u_end={u_end:.3e}, p_min={p_min:.3e}"
        );
    }
}

#[test]
fn point_implicit_stiff_slab_steady_pressure_drop() {
    let _mpi = mpi_test_guard();
    // Full 1-D steady porous slab with phi = 0.50, u_sup(p_out) = 10 m/s,
    // tau_drag ~ 0.32 us in ambient air (p_out = 1 atm), running at full
    // acoustic CFL (dt_cfl ~ 6 * tau_drag).
    let nx = 80;
    let lx = 0.16; // dx = 2 mm -> dt_cfl ~ 2.0 us > 6 * tau_drag
    let ly = 0.05;
    let lz = 0.05;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = 24;
    let slab_i1 = 56; // 32-cell slab, L_slab = 64 mm
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let phi = 0.50;
    let eps = 1.0 - phi;
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let rho_in = p_out / (R_GAS * t0);
    let u_in = 10.0; // u_sup = 10 m/s at outlet, u_intr = 20 m/s inside slab
    // K and beta_F giving tau_drag = eps * rho / beta_DF ~ 0.32 us at u_intr = 20 m/s.
    let law = PermeabilityLaw::Constant {
        permeability: 3.0e-12,
        forchheimer: 1.0e5,
    };
    let tau = law.relaxation_timescale(eps, rho_in, mu, u_in / eps);
    assert!(
        tau > 1.0e-7 && tau < 6.0e-7,
        "expected stiff slab tau_drag ~ 0.3 us, got {tau:.3e}"
    );

    let mut pts = Vec::new();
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

    for _ in 0..3000 {
        parent.run();
    }

    let (p_up, p_dn, mdot_slab, t_slab, dt_cfl) = inspect_subapp_resource::<UniformMesh, _>(
        &parent,
        "cfd",
        |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                let dt_cfl = inspect_subapp_resource::<cfd_solver::SolverState, f64>(
                    &parent,
                    "cfd",
                    |s| s.dt,
                );
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                let p_up = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                let p_dn = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                let pr_mid = eos.cons_to_prim(&(state.u[c_mid] * (1.0 / por.eps[c_mid])));
                let t_slab = pr_mid.p / (pr_mid.rho * R_GAS);
                (p_up, p_dn, state.u[c_mid].rho_u, t_slab, dt_cfl)
            })
        },
    );

    assert!(
        dt_cfl > 2.5 * tau,
        "expected stiff regime dt_cfl ({dt_cfl:.3e}) > 2.5 * tau ({tau:.3e})"
    );
    let dp_sim = p_up - p_dn;
    let dp_analytic = compressible_darcy_forchheimer_dp(
        law, eps, slab_len, mdot_slab, mu, t_slab, p_dn,
    );
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic;
    assert!(
        rel_err < 0.03,
        "stiff slab steady dp mismatch: sim={dp_sim:.2}, analytic={dp_analytic:.2}, rel_err={rel_err:.4}, dt/tau={:.2}",
        dt_cfl / tau
    );
}

#[test]
fn cell_exact_point_implicit_conservation_stability_and_no_slip_limit() {
    let _mpi = mpi_test_guard();
    let cfg = UniformMeshConfig {
        nx: 8,
        ny: 5,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.5, 0.1],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let eos = IdealGas::air();
    let dx = 0.1;
    let dy = 0.1;
    let lz = 0.1;
    let vc = dx * dy * lz;

    // Place 4 overlapping points per cell in a 3x3 block so multiple points
    // overlap each cell with trilinear weights (phi_threshold == 0.0) and the
    // center cell has full solid fraction phi = 0.40.
    let mut points = Vec::new();
    let mut id = 1u64;
    let phi_target = 0.40;
    for ix in 2..5 {
        for iy in 1..4 {
            for sx in [0.25, 0.75] {
                for sy in [0.25, 0.75] {
                    points.push(PeriPoint {
                        id,
                        pos: [(ix as f64 + sx) * dx, (iy as f64 + sy) * dy, 0.5 * lz],
                        vel: [2.5, -1.0, 0.5],
                        volume: 0.25 * phi_target * vc,
                    });
                    id += 1;
                }
            }
        }
    }

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let mut por = PorosityField::default();
    por.reset_pure_gas(mesh.n_cells_total());
    deposit_solid_fraction(&mesh, &points, &mut por, por_cfg);

    let make_state = |u_gas: Vec3| {
        let n = mesh.n_cells_total();
        let mut st = CfdState {
            u: vec![cfd_state::ConsVar::default(); n],
            u0: vec![cfd_state::ConsVar::default(); n],
            rhs: vec![cfd_state::ConsVar::default(); n],
        };
        let prim = PrimVar::new(1.2, u_gas[0], u_gas[1], u_gas[2], 101_325.0, 300.0);
        let u_intr = eos.prim_to_cons(&prim);
        for c in 0..n {
            st.u[c] = u_intr * por.eps[c];
        }
        st
    };

    // 1. Stiff K = 1e-14 (dt / tau_drag >> 1e5): exact momentum & drag-work
    //    conservation, unconditional stability (no overshoot), and O(K) no-slip.
    let stiff_law = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-14,
        forchheimer: 0.0,
    });
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: false,
        include_drag_work: true,
        stage_weights: StageWeightScheme::ForwardEuler,
        phi_min: 1e-12,
        integration: DragIntegration::CellExactPointImplicit,
    };

    let dt = 1.0e-5;
    let u_init = [25.0, 10.0, -4.0];
    let mut state = make_state(u_init);
    let mut scratch = DragScratchBuffers::default();
    let mut forces = Vec::new();

    let totals = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
        &mesh,
        &global,
        &mut state,
        &por,
        &eos,
        &points,
        &stiff_law,
        por_cfg,
        drag_cfg,
        dt,
        0.0,
        &mut scratch,
        &mut forces,
    );

    // 1a. Exact momentum conservation: cfd_drag_sink + pd_drag_force == 0.
    let f_norm = (totals.pd_drag_force[0].powi(2)
        + totals.pd_drag_force[1].powi(2)
        + totals.pd_drag_force[2].powi(2))
    .sqrt();
    assert!(f_norm > 0.0, "expected non-zero stiff drag force");
    for d in 0..3 {
        let err = (totals.cfd_drag_sink[d] + totals.pd_drag_force[d]).abs();
        assert!(
            err <= 1.0e-13 * f_norm,
            "momentum conservation violation on axis {d}: err={err:.3e}, f_norm={f_norm:.3e}"
        );
    }

    // 1b. Exact drag-work conservation: sum_c V_c rhs_e + sum_p (F_drag_p . u_s,p) == 0.
    let mut cfd_work = 0.0;
    for (c, rhs) in state.rhs.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            cfd_work += mesh.cell_volume(c) * rhs.rho_e;
        }
    }
    let pd_work: f64 = forces
        .iter()
        .zip(points.iter())
        .map(|(f, p)| f.drag[0] * p.vel[0] + f.drag[1] * p.vel[1] + f.drag[2] * p.vel[2])
        .sum();
    let work_err = (cfd_work + pd_work).abs();
    assert!(
        work_err <= 1.0e-13 * pd_work.abs().max(1.0),
        "drag-work conservation violation: cfd_work={cfd_work:.6e}, pd_work={pd_work:.6e}, err={work_err:.3e}"
    );

    // 1c. Unconditional stability (no overshoot / sign-flip) and O(K) no-slip
    //     inside stiff cells after one Forward Euler update.
    let u_s = points[0].vel;
    let mut checked_stiff_cells = 0usize;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) || scratch.gamma_cell[c] <= 0.0 {
            continue;
        }
        let m_c = state.u[c].rho;
        let u_post = [
            (state.u[c].rho_u + dt * state.rhs[c].rho_u) / m_c,
            (state.u[c].rho_v + dt * state.rhs[c].rho_v) / m_c,
            (state.u[c].rho_w + dt * state.rhs[c].rho_w) / m_c,
        ];
        for d in 0..3 {
            let ratio = (u_post[d] - u_s[d]) / (u_init[d] - u_s[d]);
            assert!(
                (-1.0e-12..=1.0).contains(&ratio),
                "cell {c} axis {d} overshot solid velocity: ratio={ratio:.6e}"
            );
            if 1.0 - por.eps[c] >= 0.35 {
                assert!(
                    ratio.abs() < 1.0e-4,
                    "stiff cell {c} axis {d} did not approach no-slip: ratio={ratio:.6e}"
                );
                checked_stiff_cells += 1;
            }
        }
    }
    assert!(checked_stiff_cells > 0, "expected at least one stiff interior solid cell");

    // 2. Allocation-free scratch reuse across repeated calls.
    let cap_u = scratch.drag_rhs_u.capacity();
    let cap_g = scratch.gamma_cell.capacity();
    let mut state2 = make_state(u_init);
    let totals2 = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
        &mesh,
        &global,
        &mut state2,
        &por,
        &eos,
        &points,
        &stiff_law,
        por_cfg,
        drag_cfg,
        dt,
        0.0,
        &mut scratch,
        &mut forces,
    );
    assert_eq!(scratch.drag_rhs_u.capacity(), cap_u, "drag_rhs_u reallocated");
    assert_eq!(scratch.gamma_cell.capacity(), cap_g, "gamma_cell reallocated");
    assert_eq!(totals2.pd_drag_force, totals.pd_drag_force);

    // 3. Exact zero-drag equilibrium when u_g == u_s.
    let mut state_eq = make_state(u_s);
    let totals_eq = assemble_darcy_forchheimer_exchange_global_sharpened_with_scratch(
        &mesh,
        &global,
        &mut state_eq,
        &por,
        &eos,
        &points,
        &stiff_law,
        por_cfg,
        drag_cfg,
        dt,
        0.0,
        &mut scratch,
        &mut forces,
    );
    for (d, &fd) in totals_eq.pd_drag_force.iter().enumerate() {
        assert!(
            fd.abs() <= 1.0e-13 * f_norm,
            "equilibrium u_g == u_s produced spurious drag on axis {d}: {fd:.3e} (f_norm={f_norm:.3e})"
        );
    }

    // 4. Explicit limit as dt -> 0 on a non-stiff uniform-velocity state.
    let mild_law = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-6,
        forchheimer: 10.0,
    });
    let dt_tiny = 1.0e-12;
    let mut st_ce = make_state(u_init);
    let mut st_ex = make_state(u_init);
    let mut f_ce = Vec::new();
    let mut f_ex = Vec::new();
    let t_ce = assemble_darcy_forchheimer_exchange_with_dt(
        &mesh,
        &mut st_ce,
        &por,
        &eos,
        &points,
        &mild_law,
        por_cfg,
        drag_cfg,
        dt_tiny,
        &mut f_ce,
    );
    let t_ex = assemble_darcy_forchheimer_exchange_with_dt(
        &mesh,
        &mut st_ex,
        &por,
        &eos,
        &points,
        &mild_law,
        por_cfg,
        DragConfig {
            integration: DragIntegration::Explicit,
            ..drag_cfg
        },
        dt_tiny,
        &mut f_ex,
    );
    let f_ex_norm = (t_ex.pd_drag_force[0].powi(2)
        + t_ex.pd_drag_force[1].powi(2)
        + t_ex.pd_drag_force[2].powi(2))
    .sqrt();
    // On spatially varying eps across a trilinear stencil, cell-local beta_df(eps_c)
    // and point-interpolated beta_df(eps_p) differ slightly by Jensen's inequality
    // (~1-2%), so test exact dt -> 0 equivalence against CellExactPointImplicit at dt=1e-15.
    let mut st_ce0 = make_state(u_init);
    let mut f_ce0 = Vec::new();
    let t_ce0 = assemble_darcy_forchheimer_exchange_with_dt(
        &mesh,
        &mut st_ce0,
        &por,
        &eos,
        &points,
        &mild_law,
        por_cfg,
        drag_cfg,
        1.0e-15,
        &mut f_ce0,
    );
    for d in 0..3 {
        let diff = (t_ce.pd_drag_force[d] - t_ce0.pd_drag_force[d]).abs();
        assert!(
            diff <= 1.0e-8 * f_ex_norm,
            "dt -> 0 limit mismatch on axis {d}: diff={diff:.3e}"
        );
    }
}
