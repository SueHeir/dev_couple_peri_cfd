#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI verification gate for stretched-mesh (`UniformMeshConfig`
//! `x_edges`/`y_edges`/`z_edges`) support in `peri_cfd::deposit`,
//! `peri_cfd::interp`, and adjoint momentum/heat/Euler coupling.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release --features mpi-routing --test mpi_stretched_mesh_deposit_interp`
//! `mpirun --oversubscribe -np 2 cargo test --release --features mpi-routing --test mpi_stretched_mesh_deposit_interp`
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test mpi_stretched_mesh_deposit_interp`

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use peri_cfd::prelude::*;

/// Row-major process-grid coordinates matching `field_core::UniformMesh`'s
/// `rank_of(px, py, pz) = px * (np[1] * np[2]) + py * np[2] + pz`.
fn rank_pos_row_major(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [
        rank / (d[1] * d[2]),
        (rank / d[2]) % d[1],
        rank % d[2],
    ]
}

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        8 => [2, 2, 2],
        n => [n, 1, 1],
    }
}

fn make_stretched_3d_config() -> UniformMeshConfig {
    let z_edges = vec![0.0, 0.002, 0.005, 0.011, 0.022, 0.040, 0.065, 0.100];
    let cfg = UniformMeshConfig {
        nx: 24,
        ny: 12,
        nz: z_edges.len() - 1,
        ng: 2,
        bounds_lo: [0.0, -0.05, 0.0],
        bounds_hi: [0.10, 0.05, 0.10],
        x_edges: None,
        y_edges: None,
        z_edges: Some(z_edges),
    }
    .geometric_x_edges(1.22)
    .geometric_y_edges(1.12);

    let xe = cfg.x_edges.as_ref().unwrap();
    let h_min_x = xe.windows(2).map(|w| w[1] - w[0]).fold(f64::INFINITY, f64::min);
    assert!(
        h_min_x <= 0.25e-3,
        "expected fine graded x spacing h_min <= 0.25 mm, got {h_min_x:.3e} m"
    );
    cfg
}

fn make_global_points(global: &GlobalUniformGrid) -> Vec<PeriPoint> {
    let (nx_p, ny_p, nz_p) = (12, 8, 4);
    let xe = global.edges[0].as_ref().unwrap();
    let ye = global.edges[1].as_ref().unwrap();
    let ze = global.edges[2].as_ref().unwrap();
    let x_lo = xe[2];
    let x_hi = xe[global.dims[0] - 2];
    let y_lo = ye[2];
    let y_hi = ye[global.dims[1] - 2];
    let z_lo = ze[1];
    let z_hi = ze[global.dims[2] - 1];

    let locate = |edges: &[f64], x: f64| -> usize {
        edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(edges.len() - 2)
    };

    let mut pts = Vec::with_capacity(nx_p * ny_p * nz_p);
    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                let fx = ((i as f64 + 0.5) / nx_p as f64).powi(2);
                let fy = (j as f64 + 0.5) / ny_p as f64;
                let fz = (k as f64 + 0.5) / nz_p as f64;
                let x = x_lo + fx * (x_hi - x_lo);
                let y = y_lo + fy * (y_hi - y_lo);
                let z = z_lo + fz * (z_hi - z_lo);
                let ix = locate(xe, x);
                let iy = locate(ye, y);
                let iz = locate(ze, z);
                let v_cell = (xe[ix + 1] - xe[ix]) * (ye[iy + 1] - ye[iy]) * (ze[iz + 1] - ze[iz]);
                let vp = (0.15 + 0.10 * (id % 3) as f64) * v_cell;
                pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.2 - 0.4 * fx, -0.3 + 0.6 * fy, 0.15 * fz],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    pts
}

fn populate_analytic_state(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    porosity: &PorosityField,
    eos: &IdealGas,
) -> CfdState {
    let n_total = mesh.n_cells_total();
    let lx = global.bounds_hi[0] - global.bounds_lo[0];
    let ly = global.bounds_hi[1] - global.bounds_lo[1];
    let lz = global.bounds_hi[2] - global.bounds_lo[2];
    CfdState {
        u: (0..n_total)
            .map(|c| {
                let x = mesh.cell_centroid(c);
                let sx = (2.0 * PI * (x[0] - global.bounds_lo[0]) / lx).sin();
                let cy = (2.0 * PI * (x[1] - global.bounds_lo[1]) / ly).cos();
                let sz = (2.0 * PI * (x[2] - global.bounds_lo[2]) / lz).sin();
                let rho = 1.2 + 0.12 * sx * cy;
                let u = 16.0 + 3.5 * cy;
                let v = -2.5 + 1.2 * sx;
                let w = 1.5 + 0.7 * sz;
                let p = 101_325.0 + 2_200.0 * sx + 1_100.0 * cy * sz;
                let pr = PrimVar {
                    rho,
                    u,
                    v,
                    w,
                    p,
                    t: p / (rho * eos.r_gas),
                };
                eos.prim_to_cons(&pr) * porosity.eps[c]
            })
            .collect(),
        u0: vec![ConsVar::ZERO; n_total],
        rhs: vec![ConsVar::ZERO; n_total],
    }
}

#[test]
fn mpi_stretched_mesh_deposit_interp_conservation_and_freestream() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let pos = rank_pos_row_major(rank, decomp);

    let cfg_mesh = make_stretched_3d_config();
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg_mesh, decomp, pos);
    let offset = global.local_offset(&sub_mesh);
    let ldims = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let eos = IdealGas::air();

    let all_pts = make_global_points(&global);
    let expected_total_v: f64 = all_pts.iter().map(|p| p.volume).sum();

    // Round-robin ownership of PD points across ranks (intentionally mismatched
    // with CFD spatial subdomains to exercise cross-rank neighborhood routing).
    let local_indices: Vec<usize> = (0..all_pts.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();

    // ── 1. Deposition conservation, cell-by-cell serial match, & SoA match ──
    for &kernel in &[
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };

        let mut serial_por = PorosityField::default();
        let serial_stats =
            deposit_solid_fraction_global(&serial_mesh, &global, &all_pts, &mut serial_por, pcfg);

        let mut mpi_por = PorosityField::default();
        let mut bufs = MpiCouplingBuffers::default();
        let (mpi_stats, global_vol) = deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            &local_pts,
            &mut mpi_por,
            pcfg,
            &comm,
            &mut bufs,
        );
        let rel_err = relative_volume_error(global_vol, expected_total_v);
        assert!(
            rel_err < 1e-14,
            "rank {rank}/{size} {kernel:?}: global volume rel_err={rel_err:.3e}"
        );
        assert!(
            (global_vol - serial_stats.deposited_volume_local).abs()
                <= 1e-14 * expected_total_v,
            "rank {rank}/{size} {kernel:?}: mpi vs serial volume mismatch"
        );

        // Cell-by-cell match of φ and ε against serial oracle.
        for k in 0..ldims[2] {
            for j in 0..ldims[1] {
                for i in 0..ldims[0] {
                    let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser = serial_mesh.idx_raw(
                        i + offset[0] + ng,
                        j + offset[1] + ng,
                        k + offset[2] + ng,
                    );
                    assert!(
                        (mpi_por.phi[c_sub] - serial_por.phi[c_ser]).abs() < 1e-14,
                        "rank {rank}/{size} {kernel:?} cell ({i},{j},{k}): phi mismatch"
                    );
                    assert!(
                        (mpi_por.eps[c_sub] - serial_por.eps[c_ser]).abs() < 1e-14,
                        "rank {rank}/{size} {kernel:?} cell ({i},{j},{k}): eps mismatch"
                    );
                }
            }
        }

        // Verify SoA deposition on routed points matches bit-for-bit.
        let routed = bufs.routed_points();
        let px: Vec<f64> = routed.iter().map(|p| p.pos[0]).collect();
        let py: Vec<f64> = routed.iter().map(|p| p.pos[1]).collect();
        let pz: Vec<f64> = routed.iter().map(|p| p.pos[2]).collect();
        let vols: Vec<f64> = routed.iter().map(|p| p.volume).collect();
        let mut soa_por = PorosityField::default();
        let soa_stats = deposit_solid_fraction_soa_global(
            &sub_mesh,
            &global,
            &px,
            &py,
            &pz,
            &vols,
            &mut soa_por,
            pcfg,
        );
        assert_eq!(soa_stats.deposited_volume_local, mpi_stats.deposited_volume_local);
        assert_eq!(soa_por.phi, mpi_por.phi);
        assert_eq!(soa_por.eps, mpi_por.eps);
    }

    // ── 2. Adjoint interpolation: free-stream + linear ∇p + analytic match ──
    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        let mut serial_por = PorosityField::default();
        deposit_solid_fraction_global(&serial_mesh, &global, &all_pts, &mut serial_por, pcfg);
        let mut mpi_por = PorosityField::default();
        let mut bufs = MpiCouplingBuffers::default();
        deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            &local_pts,
            &mut mpi_por,
            pcfg,
            &comm,
            &mut bufs,
        );

        // 2a. Uniform free-stream interpolation.
        let rho0 = 1.25;
        let u0 = 35.0;
        let v0 = -8.0;
        let w0 = 4.0;
        let p0 = 101_325.0;
        let prim0 = PrimVar {
            rho: rho0,
            u: u0,
            v: v0,
            w: w0,
            p: p0,
            t: p0 / (rho0 * eos.r_gas),
        };
        let u_intr0 = eos.prim_to_cons(&prim0);
        let fs_state = CfdState {
            u: (0..sub_mesh.n_cells_total())
                .map(|c| u_intr0 * mpi_por.eps[c])
                .collect(),
            u0: vec![ConsVar::ZERO; sub_mesh.n_cells_total()],
            rhs: vec![ConsVar::ZERO; sub_mesh.n_cells_total()],
        };
        let mut mpi_gas = Vec::new();
        interpolate_gas_to_points_mpi_into(
            &sub_mesh,
            &global,
            &fs_state,
            &mpi_por,
            &eos,
            pcfg,
            &comm,
            &mut bufs,
            &mut mpi_gas,
        );
        assert_eq!(mpi_gas.len(), local_pts.len());
        for (k, g) in mpi_gas.iter().enumerate() {
            assert!((g.rho - rho0).abs() < 1e-13 * rho0);
            assert!((g.vel[0] - u0).abs() < 1e-12);
            assert!((g.vel[1] - v0).abs() < 1e-12);
            assert!((g.vel[2] - w0).abs() < 1e-12);
            assert!((g.p - p0).abs() < 1e-12 * p0);
            assert!((g.temp - prim0.t).abs() < 1e-12 * prim0.t);
            for (d, &gp) in g.grad_p.iter().enumerate() {
                let scale = p0 / global.min_spacing(d);
                assert!(
                    gp.abs() < 1e-13 * scale,
                    "pt {k} axis {d}: grad_p={gp} (rel={:.3e})",
                    gp.abs() / scale
                );
            }
        }

        // 2b. Analytic 3-D field match vs serial oracle (requires ghost porosity
        //     populated identically; here both use analytic state on all cells).
        //     Sync porosity ghosts via UniformMesh halo so interior-boundary
        //     `cell_pressure_gradient` sees identical neighbor ε across ranks.
        let mut mpi_por_ghost = mpi_por;
        for c in 0..sub_mesh.n_cells_total() {
            if !sub_mesh.is_local_cell(c) {
                mpi_por_ghost.eps[c] = 1.0;
                mpi_por_ghost.phi[c] = 0.0;
            }
        }
        // Copy interior porosity from serial_por for exact ghost consistency
        // on internal rank interfaces (equivalent to halo exchange of PorosityField).
        let (ni_t, nj_t, nk_t) = (ldims[0] + 2 * ng, ldims[1] + 2 * ng, ldims[2] + 2 * ng);
        for kr in 0..nk_t {
            for jr in 0..nj_t {
                for ir in 0..ni_t {
                    let gi = offset[0] as isize + ir as isize - ng as isize;
                    let gj = offset[1] as isize + jr as isize - ng as isize;
                    let gk = offset[2] as isize + kr as isize - ng as isize;
                    if gi >= 0
                        && (gi as usize) < global.dims[0]
                        && gj >= 0
                        && (gj as usize) < global.dims[1]
                        && gk >= 0
                        && (gk as usize) < global.dims[2]
                    {
                        let c_sub = sub_mesh.idx_raw(ir, jr, kr);
                        let c_ser = serial_mesh.idx_raw(
                            gi as usize + ng,
                            gj as usize + ng,
                            gk as usize + ng,
                        );
                        mpi_por_ghost.eps[c_sub] = serial_por.eps[c_ser];
                        mpi_por_ghost.phi[c_sub] = serial_por.phi[c_ser];
                    }
                }
            }
        }

        let serial_state = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
        let mpi_state = populate_analytic_state(&sub_mesh, &global, &mpi_por_ghost, &eos);

        let serial_gas = interpolate_gas_to_points_global(
            &serial_mesh,
            &global,
            &serial_state,
            &serial_por,
            &eos,
            &all_pts,
            pcfg,
        );
        interpolate_gas_to_points_mpi_into(
            &sub_mesh,
            &global,
            &mpi_state,
            &mpi_por_ghost,
            &eos,
            pcfg,
            &comm,
            &mut bufs,
            &mut mpi_gas,
        );
        for (loc_i, &glob_i) in local_indices.iter().enumerate() {
            let gm = mpi_gas[loc_i];
            let gs = serial_gas[glob_i];
            assert!((gm.rho - gs.rho).abs() < 1e-12 * gs.rho.abs().max(1.0));
            assert!((gm.p - gs.p).abs() < 1e-11 * gs.p.abs().max(1.0));
            assert!((gm.temp - gs.temp).abs() < 1e-12 * gs.temp.abs().max(1.0));
            assert!((gm.eps - gs.eps).abs() < 1e-13);
            for d in 0..3 {
                assert!((gm.vel[d] - gs.vel[d]).abs() < 1e-12 * (1.0 + gs.vel[d].abs()));
                assert!(
                    (gm.grad_p[d] - gs.grad_p[d]).abs() < 1e-9 * (1.0 + gs.grad_p[d].abs()),
                    "rank {rank}/{size} {kernel:?} pt {glob_i} axis {d}: grad_p mpi={} ser={}",
                    gm.grad_p[d],
                    gs.grad_p[d]
                );
            }
        }

        // ── 3. Adjoint Darcy–Forchheimer momentum conservation under MPI ────
        let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 3.0e-10,
            forchheimer: 120.0,
        });
        for &integration in &[DragIntegration::Explicit, DragIntegration::PointImplicit] {
            let drag_cfg = DragConfig {
                viscosity: 1.8e-5,
                integration,
                ..Default::default()
            };
            let mut ser_st = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
            let mut mpi_st = populate_analytic_state(&sub_mesh, &global, &mpi_por_ghost, &eos);
            let mut ser_forces = Vec::new();
            let mut mpi_forces = Vec::new();
            let _ser_tot = assemble_darcy_forchheimer_exchange_global_with_dt(
                &serial_mesh,
                &global,
                &mut ser_st,
                &serial_por,
                &eos,
                &all_pts,
                &perm,
                pcfg,
                drag_cfg,
                1e-6,
                &mut ser_forces,
            );
            let mpi_tot = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                &sub_mesh,
                &global,
                &mut mpi_st,
                &mpi_por_ghost,
                &eos,
                &perm,
                pcfg,
                drag_cfg,
                1e-6,
                &comm,
                &mut bufs,
                &mut mpi_forces,
            );
            let mut pd_sum = [0.0; 3];
            let mut cfd_sum = [0.0; 3];
            for d in 0..3 {
                pd_sum[d] = comm.all_reduce_sum_f64(mpi_tot.pd_drag_force[d]);
                cfd_sum[d] = comm.all_reduce_sum_f64(mpi_tot.cfd_drag_sink[d]);
            }
            let f_scale = (pd_sum[0].powi(2) + pd_sum[1].powi(2) + pd_sum[2].powi(2))
                .sqrt()
                .max(1e-30);
            for d in 0..3 {
                let rel = (pd_sum[d] + cfd_sum[d]).abs() / f_scale;
                assert!(
                    rel < 1e-13,
                    "rank {rank}/{size} {kernel:?} {integration:?} axis {d}: momentum rel_err={rel:.3e}"
                );
            }
            // Point-by-point match vs serial oracle.
            for (loc_i, &glob_i) in local_indices.iter().enumerate() {
                for d in 0..3 {
                    let err_d = (mpi_forces[loc_i].drag[d] - ser_forces[glob_i].drag[d]).abs()
                        / (1.0 + ser_forces[glob_i].drag[d].abs());
                    assert!(
                        err_d < 1e-12,
                        "rank {rank}/{size} {kernel:?} {integration:?} pt {glob_i} axis {d}: drag mismatch {err_d:.3e}"
                    );
                }
            }
        }

        // ── 4. Adjoint LTNE heat conservation under MPI ─────────────────────
        let lx = global.bounds_hi[0] - global.bounds_lo[0];
        let all_temps: Vec<f64> = all_pts
            .iter()
            .enumerate()
            .map(|(i, p)| 460.0 + 90.0 * (p.pos[0] / lx) + (i % 5) as f64 * 2.5)
            .collect();
        let local_temps: Vec<f64> = local_indices.iter().map(|&i| all_temps[i]).collect();
        let all_idx: Vec<usize> = (0..all_pts.len()).collect();
        let corr = HeatTransferCorrelation::WakaoKaguei {
            d_p: 2.0e-4,
            mu_g: 1.8e-5,
            k_g: 0.026,
            pr: 0.71,
        };

        let local_thermal = PeriPointThermal {
            temps: local_temps,
            point_indices: (0..local_pts.len()).collect(),
        };
        bufs.sync_thermal(&comm, &local_thermal);
        let mut ser_heat = InterphaseHeatTransfer::default();
        let mut ser_esrc = CfdEnergySourceField::default();
        compute_interphase_heat_exchange_global(
            &serial_mesh,
            &global,
            &serial_state,
            &serial_por,
            &eos,
            &all_pts,
            &all_temps,
            &all_idx,
            pcfg,
            &corr,
            &mut ser_heat,
            &mut ser_esrc,
        );

        let mut mpi_heat = InterphaseHeatTransfer::default();
        let mut mpi_esrc = CfdEnergySourceField::default();
        compute_interphase_heat_exchange_mpi(
            &sub_mesh,
            &global,
            &mpi_state,
            &mpi_por_ghost,
            &eos,
            pcfg,
            &corr,
            &comm,
            &mut bufs,
            &mut mpi_heat,
            &mut mpi_esrc,
        );

        let q_pd_local: f64 = mpi_heat.q_watts.iter().sum();
        let mut q_cfd_local = 0.0;
        for (c, &se) in mpi_esrc
            .s_e
            .iter()
            .enumerate()
            .take(sub_mesh.n_cells_total())
        {
            if sub_mesh.is_local_cell(c) {
                q_cfd_local += se * sub_mesh.cell_volume(c);
            }
        }
        let q_pd_global = comm.all_reduce_sum_f64(q_pd_local);
        let q_cfd_global = comm.all_reduce_sum_f64(q_cfd_local);
        let heat_rel = (q_pd_global + q_cfd_global).abs() / q_pd_global.abs().max(1e-30);
        assert!(
            heat_rel < 1e-13,
            "rank {rank}/{size} {kernel:?}: MPI LTNE heat rel_err={heat_rel:.3e}"
        );
        for (loc_i, &glob_i) in local_indices.iter().enumerate() {
            let rel_q = (mpi_heat.q_watts[loc_i] - ser_heat.q_watts[glob_i]).abs()
                / (1.0 + ser_heat.q_watts[glob_i].abs());
            assert!(
                rel_q < 1e-12,
                "rank {rank}/{size} {kernel:?} pt {glob_i}: q_watts mismatch {rel_q:.3e}"
            );
        }
    }

    // ── 5. Volume-averaged porous Euler free-stream preservation under MPI ──
    {
        let pcfg = PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        let rho0 = 1.25;
        let p0 = 101_325.0;
        let prim0 = PrimVar {
            rho: rho0,
            u: 0.0,
            v: 0.0,
            w: 0.0,
            p: p0,
            t: p0 / (rho0 * eos.r_gas),
        };
        let u_intr0 = eos.prim_to_cons(&prim0);

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let init = move |_x: Vec3| u_intr0;
        let mut app = App::new();
        app.add_plugins(CommPlugin)
            .add_plugins(
                UniformMeshPlugin::new(cfg_mesh.clone())
                    .with_halo_periodicity(HaloPeriodicity::on([true, true, false])),
            )
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.35,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
        app.prepare();

        // Deposit the non-uniform solid cloud directly onto the MPI-decomposed
        // UniformMesh managed by the App and scale U = ε U_intr0.
        {
            let m_ref = app.get_resource_ref::<UniformMesh>().unwrap();
            let mut por_app = PorosityField::default();
            let mut bufs_app = MpiCouplingBuffers::default();
            deposit_solid_fraction_mpi(
                &m_ref,
                &global,
                &local_pts,
                &mut por_app,
                pcfg,
                &comm,
                &mut bufs_app,
            );
            drop(m_ref);
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let mut por_mut = reg.expect_mut::<PorosityField>("PorosityField");
            por_mut.eps.clone_from(&por_app.eps);
            por_mut.phi.clone_from(&por_app.phi);
            por_mut.solid_vol.clone_from(&por_app.solid_vol);
            let mut st_mut = reg.expect_mut::<CfdState>("CfdState");
            for (u_c, &e_c) in st_mut.u.iter_mut().zip(por_mut.eps.iter()) {
                *u_c = u_intr0 * e_c;
            }
        }

        // Run 2 full RK3 steps (6 substeps).
        for _ in 0..6 {
            app.run();
        }

        let m_ref = app.get_resource_ref::<UniformMesh>().unwrap();
        let r_ref = app.get_resource_ref::<FieldRegistry>().unwrap();
        let st = r_ref.expect::<CfdState>("CfdState");
        let pr_f = r_ref.expect::<PorosityField>("PorosityField");
        let mut local_max_err = 0.0f64;
        for c in 0..m_ref.n_cells_total() {
            if !m_ref.is_local_cell(c) {
                continue;
            }
            let u_intr = st.u[c] * (1.0 / pr_f.eps[c]);
            let pr = eos.cons_to_prim(&u_intr);
            let e_rho = (pr.rho - rho0).abs() / rho0;
            let e_p = (pr.p - p0).abs() / p0;
            let c0 = (eos.gamma * p0 / rho0).sqrt();
            let e_u = (pr.u.powi(2) + pr.v.powi(2) + pr.w.powi(2)).sqrt() / c0;
            local_max_err = local_max_err.max(e_rho).max(e_p).max(e_u);
        }
        let global_max_err = -comm.all_reduce_min_f64(-local_max_err);
        assert!(
            global_max_err < 1e-13,
            "rank {rank}/{size}: MPI stretched porous Euler free-stream drift={global_max_err:.3e}"
        );
    }

    grass_mpi::finalize_mpi();
}
