//! Rung F2 MPI Decomposition Invariance Gate: 1/2/4-rank coupled pressure drop
//! and interphase force-symmetry invariance against serial.
//!
//! Exercises the full `grass_multi` coupling seam (`couple_peri_cfd_momentum`)
//! with MPI-routed cross-rank exchange (`feature = "mpi-routing"`):
//!
//! 1. **Gate 1 (`SLAB`, `PROFILE`)**: Steady compressible Darcy–Forchheimer
//!    flow through a 2-D porous slab (`64 × 4 × 1`; decompositions `1×1×1`,
//!    `2×1×1`, `2×2×1`) with `Hllc` + `VanAlbada` MUSCL + `TVD-RK3` +
//!    `PointImplicit` drag across both `Trilinear` (B1) and `QuadraticBSpline`
//!    (B2) kernels. PD points are partitioned unevenly across ranks (not
//!    aligned with CFD subdomains). Verifies:
//!    - Coupled pressure drop `Δp` against the analytic compressible
//!      Darcy–Forchheimer integral (`≤ 3.0%`) and static pressure load balance
//!      `F_total / (Δp · A)` (`|ratio - 1| ≤ 3.0%`).
//!    - Exact interphase drag force symmetry `|Σ_c V_c S_mom,c + Σ_p F_drag,p|
//!      / |Σ_p F_drag,p| ≤ 1e-13`.
//!    - Rank invariance of `Δp`, `F_drag`, `F_pgrad`, and axial pressure
//!      profile `p(x)` across 1/2/4 ranks vs. serial (`≤ 1e-11`).
//!
//! 2. **Gate 2 (`MOM_SYM`, `TRAJ`)**: 50-step two-way coupled moving-point
//!    momentum exchange in a closed `SlipWall` 2-D box (`32 × 8 × 1`;
//!    decompositions `1×1×1`, `2×1×1`, `2×2×1`) with spatially varying
//!    per-point permeability laws and `TVD-RK3` (`Trilinear` & `QuadraticBSpline`).
//!    Verifies exact drag force symmetry (`≤ 1e-13`) and rank invariance of
//!    `P_gas(t)`, `P_solid(t)`, `F_drag(t)`, and `F_pgrad(t)` vs. serial
//!    (`≤ 1e-11`).

use std::f64::consts::PI;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::{Hllc, Rusanov};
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

#[cfg(feature = "mpi-routing")]
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};

struct CommHandle {
    rank: i32,
    size: i32,
    #[cfg(feature = "mpi-routing")]
    inner: MpiCommBackend,
}

impl CommHandle {
    fn new() -> Self {
        #[cfg(feature = "mpi-routing")]
        {
            let inner = MpiCommBackend::new(get_mpi_world());
            let rank = inner.rank();
            let size = inner.size();
            Self { rank, size, inner }
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            Self { rank: 0, size: 1 }
        }
    }

    fn all_reduce_sum(&self, v: f64) -> f64 {
        #[cfg(feature = "mpi-routing")]
        {
            self.inner.all_reduce_sum_f64(v)
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            v
        }
    }

    fn all_reduce_vec3(&self, v: Vec3) -> Vec3 {
        [
            self.all_reduce_sum(v[0]),
            self.all_reduce_sum(v[1]),
            self.all_reduce_sum(v[2]),
        ]
    }
}

fn norm3(v: Vec3) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Partition `n_total` items unevenly across `size` ranks so PD point
/// ownership intentionally does not align with CFD subdomain boundaries.
fn partition_range(n_total: usize, rank: usize, size: usize) -> std::ops::Range<usize> {
    if size <= 1 {
        return 0..n_total;
    }
    let mut cursor = 0usize;
    for r in 0..size {
        let count = if r + 1 == size {
            n_total - cursor
        } else {
            let base = n_total / size;
            if r == 0 && base > 5 {
                base - 5
            } else {
                base
            }
        };
        if r == rank {
            return cursor..(cursor + count);
        }
        cursor += count;
    }
    n_total..n_total
}

fn total_gas_momentum_global(parent: &App, comm: &CommHandle) -> Vec3 {
    let local = inspect_subapp_resource::<UniformMesh, Vec3>(parent, "cfd", |mesh| {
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
    });
    comm.all_reduce_vec3(local)
}

#[allow(clippy::unnecessary_cast)]
fn total_solid_momentum_global(parent: &App, comm: &CommHandle) -> Vec3 {
    let local = inspect_subapp_resource::<Atom, Vec3>(parent, "peri", |atoms| {
        let mut p = [0.0; 3];
        for i in 0..(atoms.nlocal() as usize) {
            let m = atoms.mass[i] as f64;
            p[0] += m * atoms.vel[i][0] as f64;
            p[1] += m * atoms.vel[i][1] as f64;
            p[2] += m * atoms.vel[i][2] as f64;
        }
        p
    });
    comm.all_reduce_vec3(local)
}

/// Gate 1: Steady compressible Darcy–Forchheimer porous slab on 1/2/4 ranks.
fn run_slab_gate(comm: &CommHandle, kernel: DepositionKernel, kname: &str) {
    let nx = 64usize;
    let ny = 4usize;
    let nz = 1usize;
    let lx = 1.0;
    let ly = 0.2;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let slab_i0 = 16usize;
    let slab_i1 = 48usize;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;

    let phi = 0.20;
    let eps = 1.0 - phi;
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let u_in = 2.5;
    let rho_in = p_out / (R_GAS * t0);

    let law = PermeabilityLaw::KozenyCarman {
        k_ref: 2.0e-8,
        eps_ref: eps,
        forchheimer_ref: 250.0,
    };

    // Build global slab points, then slice to this rank's disjoint subset.
    let mut all_pts = Vec::with_capacity((slab_i1 - slab_i0) * ny);
    let mut id = 1u64;
    for j in 0..ny {
        for i in slab_i0..slab_i1 {
            all_pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi * dx * dy * lz,
            });
            id += 1;
        }
    }
    let my_range = partition_range(all_pts.len(), comm.rank as usize, comm.size as usize);
    let local_pts = &all_pts[my_range];

    let mut peri = build_peri_subapp(local_pts, 1500.0, 1e-5);
    peri.add_update_system(
        apply_interphase_forces_system,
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
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);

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
            IntrinsicLimiter::VanAlbada,
        ));

    let porosity_cfg = PorosityConfig {
        kernel,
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
        PointPermeability::uniform(law),
        3,
    );

    // Deterministic step count so 1/2/4 ranks execute the exact same trajectory
    // and reach converged steady state (~6 acoustic transits).
    let n_steps = 1500usize;
    let mut max_pair_err = 0.0f64;
    for _ in 0..n_steps {
        parent.run();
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
    }

    // Gather y-averaged axial pressure profile p(x), upstream/downstream p,
    // mass flux, and slab mean temperature across all ranks.
    let mut p_prof_local = vec![0.0f64; nx];
    let mut eps_prof_local = vec![0.0f64; nx];
    let mut mdot_mid_local = 0.0f64;
    let mut t_slab_sum_local = 0.0f64;

    inspect_subapp_resource::<UniformMesh, ()>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(&parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            let [lni, lnj, _lnk] = mesh.dims();
            let offset = global.local_offset(mesh);
            let mid_i = (slab_i0 + slab_i1) / 2;

            for lj in 0..lnj {
                for li in 0..lni {
                    let gi = offset[0] + li;
                    let c = mesh.idx_raw(li + ng, lj + ng, ng);
                    let p_c = cell_intrinsic_pressure(&state, &por, &eos, c);
                    p_prof_local[gi] += p_c / ny as f64;
                    eps_prof_local[gi] += por.eps[c] / ny as f64;
                    if gi == mid_i {
                        mdot_mid_local += state.u[c].rho_u / ny as f64;
                    }
                    if gi >= slab_i0 && gi < slab_i1 {
                        let pr = eos.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                        t_slab_sum_local += pr.p / (pr.rho * R_GAS);
                    }
                }
            }
        });
    });

    let mut p_prof = vec![0.0f64; nx];
    let mut eps_prof = vec![0.0f64; nx];
    for i in 0..nx {
        p_prof[i] = comm.all_reduce_sum(p_prof_local[i]);
        eps_prof[i] = comm.all_reduce_sum(eps_prof_local[i]);
    }
    let mdot_mid = comm.all_reduce_sum(mdot_mid_local);
    let t_slab = comm.all_reduce_sum(t_slab_sum_local) / ((slab_i1 - slab_i0) * ny) as f64;

    // Sum local imported forces on `PeriNs` across all ranks to verify both
    // global force balance and Import-path integrity.
    let (f_drag_local, f_pgrad_local) =
        inspect_subapp_resource::<InterphaseForceField, (Vec3, Vec3)>(&parent, "peri", |ff| {
            (ff.total_step_drag(), ff.total_step_pgrad())
        });
    let f_drag_tot = comm.all_reduce_vec3(f_drag_local);
    let f_pgrad_tot = comm.all_reduce_vec3(f_pgrad_local);
    let f_total_x = f_drag_tot[0] + f_pgrad_tot[0];

    let p_up = p_prof[slab_i0 - 4];
    let p_dn = p_prof[slab_i1 + 4];
    let dp_sim = p_up - p_dn;
    let dp_analytic = compressible_darcy_forchheimer_dp(law, eps, slab_len, mdot_mid, mu, t_slab, p_dn);
    let dp_analytic_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-30);
    let load_ratio = f_total_x / (dp_sim * area);

    let decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&parent, "cfd", |m| {
        m.process_grid().0
    });

    if comm.rank == 0 {
        println!(
            "SLAB,{},{},{},{},{},{:.12e},{:.12e},{:.6e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e}",
            comm.size,
            decomp[0],
            decomp[1],
            decomp[2],
            kname,
            dp_sim,
            dp_analytic,
            dp_analytic_err,
            f_drag_tot[0],
            f_pgrad_tot[0],
            f_total_x,
            load_ratio,
            max_pair_err
        );
        for i in 0..nx {
            let x = (i as f64 + 0.5) * dx;
            println!(
                "PROFILE,{},{},{},{:.6},{:.12e},{:.8e}",
                comm.size, kname, i, x, p_prof[i], eps_prof[i]
            );
        }
    }
}

/// Gate 2: 50-step two-way coupled moving-point momentum exchange & force
/// symmetry in a closed `SlipWall` 2-D box on 1/2/4 ranks.
fn run_momentum_symmetry_gate(comm: &CommHandle, kernel: DepositionKernel, kname: &str) {
    let nx = 32usize;
    let ny = 8usize;
    let nz = 1usize;
    let lx = 1.0;
    let ly = 0.25;
    let lz = 0.1;
    let dt = 2.0e-6;
    let density_s = 1500.0;
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;

    // Interior porous patch (`i in 6..26, j in 1..7`) with spatially varying
    // porosity, velocity, and per-point permeability laws.
    let mut all_pts = Vec::new();
    let mut all_laws = Vec::new();
    let mut id = 1u64;
    for j in 1..(ny - 1) {
        for i in 6..(nx - 6) {
            let x = (i as f64 + 0.37) * dx;
            let y = (j as f64 + 0.61) * dy;
            let z = 0.5 * lz;
            let phi_local = 0.16 + 0.05 * (2.0 * PI * x / lx).sin() * (2.0 * PI * y / ly).cos();
            all_pts.push(PeriPoint {
                id,
                pos: [x, y, z],
                vel: [1.2 + 0.4 * (2.0 * PI * x / lx).cos(), -0.35, 0.0],
                volume: phi_local * dx * dy * lz,
            });
            let law = match id % 3 {
                0 => PermeabilityLaw::Constant {
                    permeability: 1.0e-7 * (1.0 + 0.3 * (2.0 * PI * x / lx).sin()),
                    forchheimer: 140.0 + 30.0 * (2.0 * PI * y / ly).cos(),
                },
                1 => PermeabilityLaw::KozenyCarman {
                    k_ref: 1.0e-7,
                    eps_ref: 0.84,
                    forchheimer_ref: 150.0,
                },
                _ => PermeabilityLaw::Ergun { diameter: 4.0e-3 },
            };
            all_laws.push(law);
            id += 1;
        }
    }

    let my_range = partition_range(all_pts.len(), comm.rank as usize, comm.size as usize);
    let local_pts = &all_pts[my_range.clone()];
    let local_laws = all_laws[my_range].to_vec();

    let mut peri = build_peri_subapp(local_pts, density_s, dt);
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
    bcs.set(BoundarySide::XLo, SlipWall);
    bcs.set(BoundarySide::XHi, SlipWall);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let rho = 1.2 + 0.12 * (2.0 * PI * x[0] / lx).sin();
        let u = 10.0 * (PI * x[0] / lx).sin();
        let v = 1.8 * (PI * x[1] / ly).sin();
        let p = 101_325.0 + 4000.0 * (PI * x[0] / lx).cos() + 1500.0 * (PI * x[1] / ly).cos();
        let t = p / (rho * R_GAS);
        eos.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t))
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
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));

    let porosity_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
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
        PointPermeability::per_point(local_laws),
        3,
    );

    let n_steps = 50usize;
    let mut max_pair_err = 0.0f64;
    let mut final_p_gas = [0.0; 3];
    let mut final_p_sol = [0.0; 3];
    let mut final_f_drag = [0.0; 3];
    let mut final_f_pgrad = [0.0; 3];

    for step in 1..=n_steps {
        parent.run();
        let p_gas = total_gas_momentum_global(&parent, comm);
        let p_sol = total_solid_momentum_global(&parent, comm);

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

        let (fd_loc, fp_loc) =
            inspect_subapp_resource::<InterphaseForceField, (Vec3, Vec3)>(&parent, "peri", |ff| {
                (ff.total_step_drag(), ff.total_step_pgrad())
            });
        final_f_drag = comm.all_reduce_vec3(fd_loc);
        final_f_pgrad = comm.all_reduce_vec3(fp_loc);
        final_p_gas = p_gas;
        final_p_sol = p_sol;

        if comm.rank == 0 && kname == "b2" {
            println!(
                "TRAJ,{},{},{},{:.12e},{:.12e},{:.12e},{:.6e}",
                comm.size,
                kname,
                step,
                p_gas[0],
                p_sol[0],
                final_f_drag[0],
                pair_err
            );
        }
    }

    let decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&parent, "cfd", |m| {
        m.process_grid().0
    });
    if comm.rank == 0 {
        println!(
            "MOM_SYM,{},{},{},{},{},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e}",
            comm.size,
            decomp[0],
            decomp[1],
            decomp[2],
            kname,
            final_p_gas[0],
            final_p_sol[0],
            final_f_drag[0],
            final_f_pgrad[0],
            max_pair_err
        );
    }
}

#[cfg(feature = "mpi-routing")]
fn run_scaling_check(comm: &CommHandle) {
    use std::time::Instant;

    let rank = comm.rank;
    let size = comm.size;
    let decomp = match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        8 => [2, 2, 2],
        n => [n, 1, 1],
    };
    let rpos = [
        rank % decomp[0],
        (rank / decomp[0]) % decomp[1],
        rank / (decomp[0] * decomp[1]),
    ];

    let cfg_mesh = UniformMeshConfig {
        nx: 64,
        ny: 32,
        nz: 32,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.5, 0.5],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg_mesh, decomp, rpos);
    let offset = global.local_offset(&sub_mesh);
    let [lni, lnj, lnk] = sub_mesh.dims();
    let dx = global.spacing(0);
    let dy = global.spacing(1);
    let dz = global.spacing(2);

    // 65,536 PD points spatially co-located with CFD subdomains (1 point per
    // cell, shifted by non-aligned fractions so stencils straddle rank faces).
    let n_global = cfg_mesh.nx * cfg_mesh.ny * cfg_mesh.nz;
    let v_cell = dx * dy * dz;
    let v_point = 0.20 * v_cell;
    let mut local_pts = Vec::with_capacity(lni * lnj * lnk);
    for lk in 0..lnk {
        let gk = offset[2] + lk;
        for lj in 0..lnj {
            let gj = offset[1] + lj;
            for li in 0..lni {
                let gi = offset[0] + li;
                let id = ((gk * cfg_mesh.ny + gj) * cfg_mesh.nx + gi + 1) as u64;
                let x = global.bounds_lo[0] + (gi as f64 + 0.37) * dx;
                let y = global.bounds_lo[1] + (gj as f64 + 0.61) * dy;
                let z = global.bounds_lo[2] + (gk as f64 + 0.43) * dz;
                local_pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [0.5, -0.1, 0.05],
                    volume: v_point,
                });
            }
        }
    }

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let dcfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::KozenyCarman {
        k_ref: 1.2e-7,
        eps_ref: 0.80,
        forchheimer_ref: 120.0,
    });
    let eos = IdealGas::air();
    let mut bufs = MpiCouplingBuffers::default();
    let mut por = PorosityField::default();

    let (_stats0, _gvol0) = deposit_solid_fraction_mpi(
        &sub_mesh,
        &global,
        &local_pts,
        &mut por,
        pcfg,
        &comm.inner,
        &mut bufs,
    );

    // Populate smooth analytic gas state on all cells (including ghosts).
    let n_total = sub_mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![cfd_state::ConsVar::ZERO; n_total],
        u0: vec![cfd_state::ConsVar::ZERO; n_total],
        rhs: vec![cfd_state::ConsVar::ZERO; n_total],
    };
    for c in 0..n_total {
        let x = sub_mesh.cell_centroid(c);
        let sx = (2.0 * PI * x[0]).sin();
        let cy = (2.0 * PI * x[1] / 0.5).cos();
        let rho = 1.2 + 0.1 * sx;
        let u = 12.0 + 2.0 * cy;
        let p = 101_325.0 + 3000.0 * sx;
        let t = p / (rho * R_GAS);
        let eps = por.eps[c].clamp(pcfg.eps_min, 1.0);
        state.u[c] = eos.prim_to_cons(&PrimVar::new(rho, u, -1.0, 0.5, p, t)) * eps;
    }

    let mut forces = Vec::new();
    let mut gas_out = Vec::new();
    let dt = 1.0e-5;
    let n_warmup = 5usize;
    let n_steps = 50usize;

    let run_one_step = |por: &mut PorosityField,
                        state: &mut CfdState,
                        bufs: &mut MpiCouplingBuffers,
                        forces: &mut Vec<PointForce>,
                        gas_out: &mut Vec<GasStateAtPoint>|
     -> (f64, DragExchangeTotals) {
        state.rhs.fill(cfd_state::ConsVar::ZERO);
        let (_st, gvol) = deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            &local_pts,
            por,
            pcfg,
            &comm.inner,
            bufs,
        );
        let totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
            &sub_mesh,
            &global,
            state,
            por,
            &eos,
            &perm,
            pcfg,
            dcfg,
            dt,
            &comm.inner,
            bufs,
            forces,
        );
        interpolate_gas_to_points_mpi_into(
            &sub_mesh,
            &global,
            state,
            por,
            &eos,
            pcfg,
            &comm.inner,
            bufs,
            gas_out,
        );
        (gvol, totals)
    };

    for _ in 0..n_warmup {
        let _ = run_one_step(&mut por, &mut state, &mut bufs, &mut forces, &mut gas_out);
    }

    comm.inner.barrier();
    let t0 = Instant::now();
    let mut last_vol = 0.0;
    let mut last_totals = DragExchangeTotals {
        cfd_drag_sink: [0.0; 3],
        pd_drag_force: [0.0; 3],
        pd_pgrad_force: [0.0; 3],
    };
    for _ in 0..n_steps {
        let (gv, tot) = run_one_step(&mut por, &mut state, &mut bufs, &mut forces, &mut gas_out);
        last_vol = gv;
        last_totals = tot;
    }
    let local_ms = t0.elapsed().as_secs_f64() * 1e3;
    comm.inner.barrier();
    let max_ms = -comm.inner.all_reduce_min_f64(-local_ms);
    let min_ms = comm.inner.all_reduce_min_f64(local_ms);
    let ms_per_step = max_ms / n_steps as f64;
    let min_ms_per_step = min_ms / n_steps as f64;

    let my_routed = bufs.global_points().len() as f64;
    let my_halo = bufs.global_points().len().saturating_sub(local_pts.len()) as f64;
    let max_routed = (-comm.inner.all_reduce_min_f64(-my_routed)) as usize;
    let max_halo = (-comm.inner.all_reduce_min_f64(-my_halo)) as usize;
    let sum_routed = comm.inner.all_reduce_sum_f64(my_routed);
    let avg_routed = sum_routed / size as f64;
    let routed_frac = max_routed as f64 / n_global as f64;

    let expected_vol = n_global as f64 * v_point;
    let vol_err = relative_volume_error(last_vol, expected_vol);
    let pair_err = norm3([
        last_totals.cfd_drag_sink[0] + last_totals.pd_drag_force[0],
        last_totals.cfd_drag_sink[1] + last_totals.pd_drag_force[1],
        last_totals.cfd_drag_sink[2] + last_totals.pd_drag_force[2],
    ]) / norm3(last_totals.pd_drag_force).max(1e-30);

    if rank == 0 {
        println!(
            "SCALING,{},{},{},{},{},{},{},{:.1},{:.4},{:.3},{:.3},{:.3e},{:.3e}",
            size,
            decomp[0],
            decomp[1],
            decomp[2],
            n_global,
            max_routed,
            max_halo,
            avg_routed,
            routed_frac,
            ms_per_step,
            min_ms_per_step,
            vol_err,
            pair_err,
        );
    }
}

fn main() {
    let comm = CommHandle::new();
    let scaling_mode = std::env::args().any(|a| a == "--scaling");

    if scaling_mode {
        #[cfg(feature = "mpi-routing")]
        run_scaling_check(&comm);
        #[cfg(not(feature = "mpi-routing"))]
        eprintln!("--scaling requires --features mpi-routing");
    } else {
        for &(kernel, kname) in &[
            (DepositionKernel::Trilinear, "trilinear"),
            (DepositionKernel::QuadraticBSpline, "b2"),
        ] {
            run_slab_gate(&comm, kernel, kname);
            run_momentum_symmetry_gate(&comm, kernel, kname);
        }
    }

    #[cfg(feature = "mpi-routing")]
    {
        drop(comm);
        grass_mpi::finalize_mpi();
    }
}
