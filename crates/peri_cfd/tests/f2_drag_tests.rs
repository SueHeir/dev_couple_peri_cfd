//! Rung F2 unit and integration tests for Darcy–Forchheimer momentum exchange:
//! 1. PermeabilityLaw algebra & exact Ergun (1952) / MacDonald (1979) equivalence.
//! 2. Exact round-off momentum conservation (drag pair, nozzle/pgrad duality,
//!    and multi-step coupled Euler + TVD-RK3 through `grass_multi`).
//! 3. Steady 1-D porous-slab pressure drop vs analytic Darcy–Forchheimer & Ergun.
//! 4. Static porous solid load under imposed pressure difference (+ negative
//!    control omitting `-V grad(p)`).

use std::f64::consts::PI;

use cfd_boundary::{
    BoundaryRegistry, Periodic, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};

#[test]
fn permeability_law_ergun_and_quadratic_inversion() {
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
            for c in 0..mesh.n_cells_total() {
                if mesh.is_local_cell(c) {
                    let v = mesh.cell_volume(c);
                    p[0] += state.u[c].rho_u * v;
                    p[1] += state.u[c].rho_v * v;
                    p[2] += state.u[c].rho_w * v;
                }
            }
            p
        })
    })
}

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
    for &(use_rk3, kernel) in &[
        (false, DepositionKernel::NearestCell),
        (false, DepositionKernel::Trilinear),
        (true, DepositionKernel::Trilinear),
    ] {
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
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::MonotonizedCentral,
            ));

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
                "momentum conservation failed (rk3={use_rk3}, kernel={kernel:?}, step={step}): rel_err={err:.3e}"
            );
        }
    }
}

#[test]
fn steady_slab_pressure_drop_and_static_load_with_negative_control() {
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
        };
        let mut parent = couple_peri_cfd_momentum(
            peri,
            cfd,
            porosity_cfg,
            drag_cfg,
            PointPermeability::uniform(law),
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
            law, eps, slab_len, mdot_slab, mu, t0, p_dn,
        );
        let dp_rel_err = (dp_sim - dp_analytic).abs() / dp_analytic;
        assert!(
            dp_rel_err < 0.02,
            "steady slab dp mismatch: sim={dp_sim:.4}, analytic={dp_analytic:.4}, rel_err={dp_rel_err:.4}"
        );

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
