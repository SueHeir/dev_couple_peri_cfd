//! Rung F2 Gate 2: Total momentum conservation to floating-point round-off.
//!
//! Verifies three exact discrete invariants:
//! 1. `EXCHANGE_PAIR`: `Σ_c V_c S_mom,c + Σ_p F_drag,p = 0` across deposition
//!    kernels (`NearestCell`, `Trilinear`) and permeability laws (spatially
//!    varying per-point `Constant`, `KozenyCarman`, `Ergun`).
//! 2. `NOZZLE_PGRAD`: `Σ_c V_c p_c (∇_h ε)_c + Σ_p (-V_p ∇_h p_p) = 0` in a
//!    periodic 2-D domain with non-uniform porosity and non-uniform pressure.
//! 3. `COUPLED_TRAJ`: Multi-step coupled total momentum
//!    `P_tot(t) = P_gas(t) + P_solid(t)` through `grass_multi` for both
//!    Forward Euler (1 substep) and TVD-RK3 (3 substeps, stage weights
//!    `1/6, 1/6, 2/3`), with moving PD points and spatially varying `K_p`.

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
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

fn norm3(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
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

fn run_coupled_trajectory(
    tag: &str,
    use_rk3: bool,
    kernel: DepositionKernel,
    law_mode: &str,
    n_steps: usize,
) {
    let nx = 32;
    let ny = 8;
    let nz = 1;
    let lx = 1.0;
    let ly = 0.25;
    let lz = 0.1;
    let dt = 2.0e-6;
    let density_s = 1500.0;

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
            let law = match law_mode {
                "constant_varying" => PermeabilityLaw::Constant {
                    permeability: 1.0e-7 * (1.0 + 0.4 * (2.0 * PI * x / lx).sin()),
                    forchheimer: 120.0 + 40.0 * (2.0 * PI * y / ly).cos(),
                },
                "kozeny_carman" => PermeabilityLaw::KozenyCarman {
                    k_ref: 1.0e-7,
                    eps_ref: 0.86,
                    forchheimer_ref: 150.0,
                },
                "ergun" => PermeabilityLaw::Ergun { diameter: 4.0e-3 },
                _ => unreachable!(),
            };
            laws.push(law);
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
        let u = 12.0 + 4.0 * (2.0 * PI * x[0] / lx).sin();
        let v = 2.0 * (2.0 * PI * x[1] / ly).sin();
        let p = 101_325.0
            + 5000.0 * (2.0 * PI * x[0] / lx).sin()
            + 2000.0 * (2.0 * PI * x[1] / ly).cos();
        let t = p / (rho * R_GAS);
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
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));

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
        ..DragConfig::default()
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
    let p_scale = norm3(p_tot_0).max(1.0);

    let mut max_rel_err = 0.0f64;
    let mut max_pair_err = 0.0f64;
    for step in 1..=n_steps {
        parent.run();
        let p_gas = total_gas_momentum(&parent);
        let p_sol = total_solid_momentum(&parent);
        let p_tot = [
            p_gas[0] + p_sol[0],
            p_gas[1] + p_sol[1],
            p_gas[2] + p_sol[2],
        ];
        let dp = [
            p_tot[0] - p_tot_0[0],
            p_tot[1] - p_tot_0[1],
            p_tot[2] - p_tot_0[2],
        ];
        let rel_err = norm3(dp) / p_scale;
        max_rel_err = max_rel_err.max(rel_err);

        let pair_err = inspect_subapp_resource::<InterphaseForceField, f64>(&parent, "cfd", |ff| {
            let sum = [
                ff.total_cfd_drag_sink[0] + ff.total_pd_drag_force[0],
                ff.total_cfd_drag_sink[1] + ff.total_pd_drag_force[1],
                ff.total_cfd_drag_sink[2] + ff.total_pd_drag_force[2],
            ];
            let scale = norm3(ff.total_pd_drag_force).max(1e-30);
            norm3(sum) / scale
        });
        max_pair_err = max_pair_err.max(pair_err);

        if tag == "rk3_trilinear_varying" {
            println!(
                "TRAJ,{tag},{step},{:.8e},{:.8e},{:.8e},{rel_err:.6e}",
                p_gas[0], p_sol[0], p_tot[0]
            );
        }
    }

    let integ = if use_rk3 { "rk3" } else { "euler" };
    let kname = match kernel {
        DepositionKernel::NearestCell => "nearest",
        DepositionKernel::Trilinear => "trilinear",
        DepositionKernel::QuadraticBSpline => "quadratic_bspline",
    };
    println!(
        "SUMMARY,{tag},{integ},{kname},{law_mode},{max_pair_err:.6e},{max_rel_err:.6e}"
    );
}

fn check_nozzle_pgrad_duality(kernel: DepositionKernel) {
    let nx = 32;
    let ny = 16;
    let lx = 1.0;
    let ly = 0.5;
    let lz = 0.1;
    let cfg_mesh = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let eos = IdealGas::air();
    let dx_p = lx / nx as f64;
    let dy_p = ly / ny as f64;

    let mut pts = Vec::new();
    let mut id = 1u64;
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f64 + 0.31) * dx_p;
            let y = (j as f64 + 0.67) * dy_p;
            let phi = 0.14 + 0.05 * (2.0 * PI * x / lx).sin() * (2.0 * PI * y / ly).cos();
            pts.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * dx_p * dy_p * lz,
            });
            id += 1;
        }
    }

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [true, true, false],
        },
        eps_min: 1e-6,
    };
    let mut por = PorosityField::default();
    deposit_solid_fraction(&mesh, &pts, &mut por, por_cfg);

    // Periodic wrap of porosity ghost cells (2 layers)
    let ng = mesh.n_ghost();
    for g in 1..=ng {
        for j in 0..ny {
            let c_lo_gh = mesh.idx_raw(ng - g, j + ng, ng);
            let c_hi_in = mesh.idx_raw(nx - g + ng, j + ng, ng);
            let c_hi_gh = mesh.idx_raw(nx + ng + g - 1, j + ng, ng);
            let c_lo_in = mesh.idx_raw(ng + g - 1, j + ng, ng);
            por.eps[c_lo_gh] = por.eps[c_hi_in];
            por.phi[c_lo_gh] = por.phi[c_hi_in];
            por.eps[c_hi_gh] = por.eps[c_lo_in];
            por.phi[c_hi_gh] = por.phi[c_lo_in];
        }
        for i in 0..nx {
            let c_lo_gh = mesh.idx_raw(i + ng, ng - g, ng);
            let c_hi_in = mesh.idx_raw(i + ng, ny - g + ng, ng);
            let c_hi_gh = mesh.idx_raw(i + ng, ny + ng + g - 1, ng);
            let c_lo_in = mesh.idx_raw(i + ng, ng + g - 1, ng);
            por.eps[c_lo_gh] = por.eps[c_hi_in];
            por.phi[c_lo_gh] = por.phi[c_hi_in];
            por.eps[c_hi_gh] = por.eps[c_lo_in];
            por.phi[c_hi_gh] = por.phi[c_lo_in];
        }
    }

    // Build periodic non-uniform pressure field in CfdState
    let n_total = mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![cfd_state::ConsVar::ZERO; n_total],
        u0: vec![cfd_state::ConsVar::ZERO; n_total],
        rhs: vec![cfd_state::ConsVar::ZERO; n_total],
    };
    for c in 0..n_total {
        let x = mesh.cell_centroid(c);
        let p = 101_325.0
            + 6000.0 * (2.0 * PI * x[0] / lx).sin()
            + 3000.0 * (2.0 * PI * x[1] / ly).cos();
        let rho = 1.2;
        let t = p / (rho * R_GAS);
        state.u[c] = eos.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p, t)) * por.eps[c];
    }

    // Sum of CFD nozzle term Σ_c V_c p_c (∇_h ε)_c
    let mut nozzle_sum = [0.0; 3];
    for j in 0..ny {
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            let vc = mesh.cell_volume(c);
            let p = cell_intrinsic_pressure(&state, &por, &eos, c);
            let de_dx = (por.eps[mesh.idx_raw(i + ng + 1, j + ng, ng)]
                - por.eps[mesh.idx_raw(i + ng - 1, j + ng, ng)])
                / (2.0 * mesh.spacing(0, i));
            let de_dy = (por.eps[mesh.idx_raw(i + ng, j + ng + 1, ng)]
                - por.eps[mesh.idx_raw(i + ng, j + ng - 1, ng)])
                / (2.0 * mesh.spacing(1, j));
            nozzle_sum[0] += vc * p * de_dx;
            nozzle_sum[1] += vc * p * de_dy;
        }
    }

    // Sum of PD pressure-gradient force Σ_p (-V_p ∇_h p_p)
    let gas = interpolate_gas_to_points(&mesh, &state, &por, &eos, &pts, por_cfg);
    let mut pgrad_sum = [0.0; 3];
    let mut pgrad_abs = 0.0;
    for (pt, g) in pts.iter().zip(gas.iter()) {
        let fx = -pt.volume * g.grad_p[0];
        let fy = -pt.volume * g.grad_p[1];
        let fz = -pt.volume * g.grad_p[2];
        pgrad_sum[0] += fx;
        pgrad_sum[1] += fy;
        pgrad_sum[2] += fz;
        pgrad_abs += (fx * fx + fy * fy + fz * fz).sqrt();
    }

    let residual = norm3([
        nozzle_sum[0] + pgrad_sum[0],
        nozzle_sum[1] + pgrad_sum[1],
        nozzle_sum[2] + pgrad_sum[2],
    ]);
    let rel = residual / pgrad_abs.max(1e-30);
    let kname = match kernel {
        DepositionKernel::NearestCell => "nearest",
        DepositionKernel::Trilinear => "trilinear",
        DepositionKernel::QuadraticBSpline => "quadratic_bspline",
    };
    println!(
        "NOZZLE_PGRAD,{kname},{:.6e},{:.6e},{rel:.6e}",
        norm3(nozzle_sum),
        norm3(pgrad_sum)
    );
}

fn main() {
    check_nozzle_pgrad_duality(DepositionKernel::NearestCell);
    check_nozzle_pgrad_duality(DepositionKernel::Trilinear);

    run_coupled_trajectory(
        "euler_nearest_varying",
        false,
        DepositionKernel::NearestCell,
        "constant_varying",
        50,
    );
    run_coupled_trajectory(
        "euler_trilinear_varying",
        false,
        DepositionKernel::Trilinear,
        "constant_varying",
        50,
    );
    run_coupled_trajectory(
        "rk3_trilinear_varying",
        true,
        DepositionKernel::Trilinear,
        "constant_varying",
        50,
    );
    run_coupled_trajectory(
        "rk3_trilinear_kc",
        true,
        DepositionKernel::Trilinear,
        "kozeny_carman",
        50,
    );
    run_coupled_trajectory(
        "rk3_trilinear_ergun",
        true,
        DepositionKernel::Trilinear,
        "ergun",
        50,
    );
}
