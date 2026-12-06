//! Rung F1 Gate 1: Conservative solid-volume deposition, MPI rank invariance,
//! deforming-solid volume conservation through the `grass_multi` PD<->CFD host,
//! and adjoint gas-state interpolation convergence.
//!
//! Emits structured CSV rows prefixed by `DEFORM,`, `DECOMP,`, `INTERP,`, or
//! `ADJOINT,` for `sweep.py` to parse, gate, and plot.

use std::f64::consts::PI;

use cfd_eos::{Eos, IdealGas};
use cfd_solver::{CfdStatePlugin, IdealGasPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    FieldData, FieldDefaultPlugins, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::ResMut;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};
use soil_verlet::VelocityVerletPlugin;

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
}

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

fn run_deforming_host_sweep() {
    for &n in &[8usize, 16, 32, 64] {
        // Keep >= 2 PD points per CFD cell axis (unresolved volume-fraction regime).
        let np = (2 * n).max(16);
        let base_pts = make_block_points([0.15, 0.15, 0.05], [0.75, 0.75, 0.25], [np, np, 8], 0.14);
        // Exact analytical total solid volume (avoids naive O(N*eps) sum drift at 131k points).
        let total_v_pts: f64 = 0.14 * 0.6 * 0.6 * 0.2;

        for &(kname, kernel) in &[
            ("nearest", DepositionKernel::NearestCell),
            ("trilinear", DepositionKernel::Trilinear),
        ] {
            let cfg_mesh = make_mesh_cfg(n, n, 4, [1.0, 1.0, 0.3]);

            // Build PD sub-App
            let mut pts_v = base_pts.clone();
            for p in &mut pts_v {
                // Spatially varying velocity field so the solid compresses and shears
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

            // Build CFD sub-App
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

            let mut max_rel_err = 0.0f64;
            let mut max_phi = 0.0f64;
            let mut min_eps = 1.0f64;
            let mut total_clamped = 0usize;
            for _step in 0..20 {
                parent.run();
                let stats = read_subapp_resource::<DepositionStats>(&parent, "cfd");
                let err = relative_volume_error(stats.deposited_volume_local, total_v_pts);
                max_rel_err = max_rel_err.max(err);
                max_phi = max_phi.max(stats.max_phi);
                min_eps = min_eps.min(stats.min_eps);
                total_clamped += stats.clamped_cells;
            }
            println!(
                "DEFORM,{n},{kname},{max_rel_err:.6e},{max_phi:.6},{min_eps:.6},{total_clamped}"
            );
        }
    }
}

fn run_decomposition_sweep() {
    let cfg_mesh = make_mesh_cfg(24, 16, 8, [1.0, 0.8, 0.4]);
    let global = GlobalUniformGrid {
        dims: [cfg_mesh.nx, cfg_mesh.ny, cfg_mesh.nz],
        bounds_lo: cfg_mesh.bounds_lo,
        bounds_hi: cfg_mesh.bounds_hi,
    };
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);

    let mut pts = make_block_points([0.05, 0.05, 0.04], [0.95, 0.75, 0.36], [16, 12, 6], 0.14);
    for p in &mut pts {
        p.pos[0] += 0.09 * (2.0 * PI * p.pos[1] / 0.8).sin();
        p.pos[1] += 0.06 * (2.0 * PI * p.pos[0]).cos();
    }
    let total_v_pts: f64 = pts.iter().map(|p| p.volume).sum();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut serial_por = PorosityField::default();
    let _ = deposit_solid_fraction(&serial_mesh, &pts, &mut serial_por, pcfg);

    for &decomp in &[[1, 1, 1], [2, 1, 1], [2, 2, 1], [2, 2, 2], [4, 2, 1]] {
        let n_ranks = (decomp[0] * decomp[1] * decomp[2]) as usize;
        let mut sum_vol = 0.0;
        let mut max_phi_diff = 0.0f64;

        for rank in 0..n_ranks {
            let sub_mesh = UniformMesh::from_config_decomposed(
                &cfg_mesh,
                decomp,
                rank_pos(rank as i32, decomp),
            );
            let mut sub_por = PorosityField::default();
            let stats = deposit_solid_fraction_global(&sub_mesh, &global, &pts, &mut sub_por, pcfg);
            sum_vol += stats.deposited_volume_local;

            let off = global.local_offset(&sub_mesh);
            let ld = sub_mesh.dims();
            let ng_s = serial_mesh.n_ghost();
            let ng_r = sub_mesh.n_ghost();
            for k in 0..ld[2] {
                for j in 0..ld[1] {
                    for i in 0..ld[0] {
                        let c_r = sub_mesh.idx_raw(i + ng_r, j + ng_r, k + ng_r);
                        let c_s = serial_mesh.idx_raw(
                            off[0] + i + ng_s,
                            off[1] + j + ng_s,
                            off[2] + k + ng_s,
                        );
                        max_phi_diff =
                            max_phi_diff.max((sub_por.phi[c_r] - serial_por.phi[c_s]).abs());
                    }
                }
            }
        }
        let rel_err = relative_volume_error(sum_vol, total_v_pts);
        println!(
            "DECOMP,{}x{}x{},{n_ranks},{rel_err:.6e},{max_phi_diff:.6e}",
            decomp[0], decomp[1], decomp[2]
        );
    }
}

fn run_interpolation_convergence() {
    let eos = IdealGas::air();
    // Deterministic off-grid sample points in [0.1, 0.9]^2
    let mut pts = Vec::with_capacity(256);
    let mut id = 1u64;
    for j in 0..16 {
        for i in 0..16 {
            let x = 0.1 + (i as f64 + 0.37) * 0.8 / 16.0;
            let y = 0.1 + (j as f64 + 0.61) * 0.8 / 16.0;
            pts.push(PeriPoint {
                id,
                pos: [x, y, 0.05],
                vel: [0.0; 3],
                volume: 1e-4,
            });
            id += 1;
        }
    }

    let p_exact = |x: f64, y: f64| 100_000.0 + 4000.0 * (2.0 * PI * x).sin() * (2.0 * PI * y).cos();
    let dpdx_exact =
        |x: f64, y: f64| 4000.0 * 2.0 * PI * (2.0 * PI * x).cos() * (2.0 * PI * y).cos();
    let u_exact = |x: f64, y: f64| 30.0 + 5.0 * (2.0 * PI * x).cos() * (2.0 * PI * y).sin();
    let eps_exact = |x: f64, y: f64| 0.86 + 0.08 * (2.0 * PI * x).cos() * (2.0 * PI * y).cos();

    for &n in &[8usize, 16, 32, 64, 128] {
        let cfg_mesh = make_mesh_cfg(n, n, 1, [1.0, 1.0, 0.1]);
        let mesh = UniformMesh::from_config(&cfg_mesh);
        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |x| eps_exact(x[0], x[1]));

        let mut state = CfdState::default();
        state.resize(mesh.n_cells_total());
        for c in 0..mesh.n_cells_total() {
            let x = mesh.cell_centroid(c);
            let rho = 1.2;
            let p = p_exact(x[0], x[1]);
            let u = u_exact(x[0], x[1]);
            let t = p / (rho * R_GAS);
            let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t));
            state.u[c] = u_intr * por.eps[c];
        }

        for &(kname, kernel) in &[
            ("nearest", DepositionKernel::NearestCell),
            ("trilinear", DepositionKernel::Trilinear),
        ] {
            let pcfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap {
                    periodic: [true, true, false],
                },
                eps_min: 1e-6,
            };
            let gas = interpolate_gas_to_points(&mesh, &state, &por, &eos, &pts, pcfg);

            let (mut ep2, mut eu2, mut egp2) = (0.0, 0.0, 0.0);
            for (pt, g) in pts.iter().zip(gas.iter()) {
                let pe = p_exact(pt.pos[0], pt.pos[1]);
                let ue = u_exact(pt.pos[0], pt.pos[1]);
                let gpe = dpdx_exact(pt.pos[0], pt.pos[1]);
                ep2 += ((g.p - pe) / 4000.0).powi(2);
                eu2 += ((g.vel[0] - ue) / 5.0).powi(2);
                egp2 += ((g.grad_p[0] - gpe) / (4000.0 * 2.0 * PI)).powi(2);
            }
            let nf = pts.len() as f64;
            println!(
                "INTERP,{n},{kname},{:.6e},{:.6e},{:.6e}",
                (ep2 / nf).sqrt(),
                (eu2 / nf).sqrt(),
                (egp2 / nf).sqrt()
            );

            // Discrete adjointness check on N=32
            if n == 32 {
                let mut por_dep = PorosityField::default();
                deposit_solid_fraction(&mesh, &pts, &mut por_dep, pcfg);
                let lhs: f64 = pts.iter().zip(gas.iter()).map(|(p, g)| p.volume * g.p).sum();
                let mut rhs = 0.0;
                for (c, &sv) in por_dep.solid_vol.iter().enumerate().take(mesh.n_cells_total()) {
                    if mesh.is_local_cell(c) {
                        rhs += sv * cell_intrinsic_pressure(&state, &por, &eos, c);
                    }
                }
                let adj_err = (lhs - rhs).abs() / rhs.abs().max(1e-30);
                println!("ADJOINT,{n},{kname},{adj_err:.6e}");
            }
        }
    }
}

fn main() {
    run_deforming_host_sweep();
    run_decomposition_sweep();
    run_interpolation_convergence();
}
