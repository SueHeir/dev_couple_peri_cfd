#![cfg(feature = "mpi-routing")]

//! Multi-rank MPI invariance integration test for [`PermeabilityLaw::Tabulated`].
//!
//! Verifies 1/2/4-rank invariance of Darcy–Forchheimer momentum exchange
//! (`assemble_darcy_forchheimer_exchange_mpi_with_dt`) against the serial
//! oracle across:
//! - uniform tabulated non-Kozeny `(phi -> K, beta_F)` laws,
//! - heterogeneous per-point tabulated laws (multiple curves and interpolation
//!   modes, including boundary-clamped points and mixed analytic laws),
//! - both `Explicit` and `PointImplicit` drag integration,
//! - both `Trilinear` and `QuadraticBSpline` deposition kernels,
//! - uneven PD-point partitioning decoupled from the CFD domain decomposition.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release --features mpi-routing --test f2_mpi_tabulated_permeability`
//! `mpirun --oversubscribe -np 2 cargo test --release --features mpi-routing --test f2_mpi_tabulated_permeability`
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_tabulated_permeability`

use std::f64::consts::PI;

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use peri_cfd::prelude::*;

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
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

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn populate_analytic_state(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    porosity: &PorosityField,
    eos: &IdealGas,
) -> CfdState {
    let n_total = mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![ConsVar::ZERO; n_total],
        u0: vec![ConsVar::ZERO; n_total],
        rhs: vec![ConsVar::ZERO; n_total],
    };
    let lx = global.bounds_hi[0] - global.bounds_lo[0];
    let ly = global.bounds_hi[1] - global.bounds_lo[1];
    let lz = global.bounds_hi[2] - global.bounds_lo[2];

    for c in 0..n_total {
        let x = mesh.cell_centroid(c);
        let sx = (2.0 * PI * (x[0] - global.bounds_lo[0]) / lx).sin();
        let cy = (2.0 * PI * (x[1] - global.bounds_lo[1]) / ly).cos();
        let sz = (2.0 * PI * (x[2] - global.bounds_lo[2]) / lz).sin();

        let rho = 1.2 + 0.14 * sx + 0.07 * cy;
        let u = 14.0 + 4.5 * cy + 1.8 * sz;
        let v = -2.5 + 2.0 * sx;
        let w = 1.2 + 0.8 * sz;
        let p = 101_325.0 + 4200.0 * sx + 1900.0 * cy + 800.0 * sz;
        let t = p / (rho * R_GAS);

        let eps = porosity.eps[c];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t));
        state.u[c] = u_intr * eps;
        state.rhs[c] = ConsVar {
            rho: 0.35 * sx,
            rho_u: -110.0 * cy + 45.0,
            rho_v: 30.0 * sx,
            rho_w: -12.0 * sz,
            rho_e: 1400.0 * cy,
        };
    }
    state
}

fn wrap_serial_porosity_ghosts(
    serial_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    por: &mut PorosityField,
) {
    let [nx, ny, nz] = global.dims;
    let ng = serial_mesh.n_ghost();
    for kr in 0..(nz + 2 * ng) {
        let gk = ((kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(ny + 2 * ng) {
            let gj = ((jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(nx + 2 * ng) {
                let gi = ((ir as isize - ng as isize).rem_euclid(nx as isize)) as usize;
                let c_dst = serial_mesh.idx_raw(ir, jr, kr);
                if !serial_mesh.is_local_cell(c_dst) {
                    let c_src = serial_mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                    por.eps[c_dst] = por.eps[c_src];
                    por.phi[c_dst] = por.phi[c_src];
                }
            }
        }
    }
}

fn copy_porosity_with_ghosts(
    serial_mesh: &UniformMesh,
    serial_por: &PorosityField,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    sub_por: &mut PorosityField,
) {
    let [nx, ny, nz] = global.dims;
    let [lni, lnj, lnk] = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let offset = global.local_offset(sub_mesh);

    for kr in 0..(lnk + 2 * ng) {
        let gk = ((offset[2] as isize + kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(lnj + 2 * ng) {
            let gj =
                ((offset[1] as isize + jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(lni + 2 * ng) {
                let gi = ((offset[0] as isize + ir as isize - ng as isize).rem_euclid(nx as isize))
                    as usize;
                let c_sub = sub_mesh.idx_raw(ir, jr, kr);
                let c_ser = serial_mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                sub_por.eps[c_sub] = serial_por.eps[c_ser];
                sub_por.phi[c_sub] = serial_por.phi[c_ser];
            }
        }
    }
}

#[test]
fn mpi_tabulated_permeability_matches_serial_oracle() {
    let world = get_mpi_world();
    let comm = MpiCommBackend::new(world);
    let rank = comm.rank();
    let size = comm.size();

    let decomp = decomp_for_size(size);
    let rpos = rank_pos(rank, decomp);

    let cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.75, 0.25],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&cfg);
    let serial_mesh = UniformMesh::from_config(&cfg);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg, decomp, rpos);
    let [lni, lnj, lnk] = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let offset = global.local_offset(&sub_mesh);

    // Three distinct non-Kozeny tabulated laws (different modes and ranges,
    // including a narrow table that exercises boundary clamping).
    let tab_log = PermeabilityLaw::tabulated_with_mode(
        vec![0.05, 0.12, 0.22, 0.35, 0.50],
        vec![9.0e-8, 2.1e-8, 4.5e-9, 8.0e-10, 1.2e-10],
        vec![15.0, 65.0, 240.0, 950.0, 4.5e3],
        TabulatedInterpolation::MonotoneCubicLog,
    );
    let tab_lin_cubic = PermeabilityLaw::tabulated_with_mode(
        vec![0.08, 0.16, 0.28, 0.42],
        vec![5.0e-8, 1.4e-8, 3.0e-9, 6.0e-10],
        vec![0.0, 40.0, 180.0, 1.2e3],
        TabulatedInterpolation::MonotoneCubicLinear,
    );
    let tab_clamped = PermeabilityLaw::tabulated_with_mode(
        vec![0.14, 0.20],
        vec![3.2e-8, 7.5e-9],
        vec![80.0, 320.0],
        TabulatedInterpolation::PiecewiseLinear,
    );

    // Build spatially varying solid-volume points so local phi spans below,
    // inside, and above the tabulated knot ranges.
    let nx_p = 10usize;
    let ny_p = 8usize;
    let nz_p = 3usize;
    let n_total_pts = nx_p * ny_p * nz_p;
    let dom_vol = 1.0 * 0.75 * 0.25;
    let vp_base = 0.18 * dom_vol / n_total_pts as f64;

    let mut all_pts = Vec::with_capacity(n_total_pts);
    let mut all_laws = Vec::with_capacity(n_total_pts);
    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                let x = ((i as f64 + 0.31) / nx_p as f64) * 1.0;
                let y = ((j as f64 + 0.59) / ny_p as f64) * 0.75;
                let z = ((k as f64 + 0.47) / nz_p as f64) * 0.25;
                let vol = vp_base * (1.0 + 0.45 * (2.0 * PI * x).sin());
                all_pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.2 + 0.35 * (2.0 * PI * x).cos(), -0.5, 0.25],
                    volume: vol,
                });
                let law = match id % 4 {
                    0 => tab_log.clone(),
                    1 => tab_lin_cubic.clone(),
                    2 => tab_clamped.clone(),
                    _ => PermeabilityLaw::Ergun { diameter: 3.5e-3 },
                };
                all_laws.push(law);
                id += 1;
            }
        }
    }

    // Uneven PD point partitioning across ranks (not aligned with CFD grid).
    let mut rank_ranges = Vec::with_capacity(size as usize);
    let mut cursor = 0usize;
    for r in 0..(size as usize) {
        let count = if r + 1 == size as usize {
            n_total_pts - cursor
        } else {
            (n_total_pts / size as usize).saturating_sub(if r == 0 && size > 1 { 5 } else { 0 })
        };
        rank_ranges.push(cursor..(cursor + count));
        cursor += count;
    }
    let my_range = rank_ranges[rank as usize].clone();
    let local_pts = &all_pts[my_range.clone()];
    let local_laws = &all_laws[my_range.clone()];

    let eos = IdealGas::air();
    let mut bufs = MpiCouplingBuffers::default();

    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-6,
        };

        let mut serial_por = PorosityField::default();
        deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, pcfg);
        wrap_serial_porosity_ghosts(&serial_mesh, &global, &mut serial_por);

        let mut sub_por = PorosityField::default();
        deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            local_pts,
            &mut sub_por,
            pcfg,
            &comm,
            &mut bufs,
        );
        copy_porosity_with_ghosts(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);

        let cases: [(&str, PointPermeability, PointPermeability); 2] = [
            (
                "uniform_tabulated",
                PointPermeability::uniform(tab_log.clone()),
                PointPermeability::uniform(tab_log.clone()),
            ),
            (
                "heterogeneous_tabulated",
                PointPermeability::per_point(all_laws.clone()),
                PointPermeability::per_point(local_laws.to_vec()),
            ),
        ];

        for (case_name, serial_perm, local_perm) in &cases {
            bufs.sync_permeability(&comm, local_perm);

            for &(integration, dt) in &[
                (DragIntegration::Explicit, 0.0),
                (DragIntegration::PointImplicit, 2.5e-5),
            ] {
                let drag_cfg = DragConfig {
                    viscosity: 1.85e-5,
                    include_pressure_grad: true,
                    include_drag_work: true,
                    stage_weights: StageWeightScheme::TvdRk3,
                    phi_min: 1e-12,
                    integration,
                };

                let mut serial_state = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
                let mut serial_forces = Vec::with_capacity(all_pts.len());
                let serial_totals = assemble_darcy_forchheimer_exchange_with_dt(
                    &serial_mesh,
                    &mut serial_state,
                    &serial_por,
                    &eos,
                    &all_pts,
                    serial_perm,
                    pcfg,
                    drag_cfg,
                    dt,
                    &mut serial_forces,
                );

                let mut sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);
                let mut sub_forces = Vec::with_capacity(local_pts.len());
                let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                    &sub_mesh,
                    &global,
                    &mut sub_state,
                    &sub_por,
                    &eos,
                    local_perm,
                    pcfg,
                    drag_cfg,
                    dt,
                    &comm,
                    &mut bufs,
                    &mut sub_forces,
                );

                // 1. Per-point forces match serial oracle to machine round-off.
                assert_eq!(sub_forces.len(), local_pts.len());
                for (k, &f_mpi) in sub_forces.iter().enumerate() {
                    let f_ser = serial_forces[my_range.start + k];
                    let drag_scale = norm3(f_ser.drag).max(1e-12);
                    let pgrad_scale = norm3(f_ser.pressure_grad).max(1e-12);
                    let drag_err = norm3([
                        f_mpi.drag[0] - f_ser.drag[0],
                        f_mpi.drag[1] - f_ser.drag[1],
                        f_mpi.drag[2] - f_ser.drag[2],
                    ]) / drag_scale;
                    let pgrad_err = norm3([
                        f_mpi.pressure_grad[0] - f_ser.pressure_grad[0],
                        f_mpi.pressure_grad[1] - f_ser.pressure_grad[1],
                        f_mpi.pressure_grad[2] - f_ser.pressure_grad[2],
                    ]) / pgrad_scale;
                    assert!(
                        drag_err < 1e-13,
                        "rank {rank}/{size} {case_name} {kernel:?} {integration:?} pt {k}: drag_err={drag_err:.3e}"
                    );
                    assert!(
                        pgrad_err < 1e-13,
                        "rank {rank}/{size} {case_name} {kernel:?} {integration:?} pt {k}: pgrad_err={pgrad_err:.3e}"
                    );
                }

                // 2. CFD RHS momentum and energy sinks match serial oracle on every cell.
                for lk in 0..lnk {
                    for lj in 0..lnj {
                        for li in 0..lni {
                            let c_sub = sub_mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            let c_ser = serial_mesh.idx_raw(
                                offset[0] + li + ng,
                                offset[1] + lj + ng,
                                offset[2] + lk + ng,
                            );
                            let r_m = sub_state.rhs[c_sub];
                            let r_s = serial_state.rhs[c_ser];
                            for (a, b, comp) in [
                                (r_m.rho_u, r_s.rho_u, "rho_u"),
                                (r_m.rho_v, r_s.rho_v, "rho_v"),
                                (r_m.rho_w, r_s.rho_w, "rho_w"),
                                (r_m.rho_e, r_s.rho_e, "rho_e"),
                            ] {
                                let err = (a - b).abs() / b.abs().max(1.0);
                                assert!(
                                    err < 1e-13,
                                    "rank {rank}/{size} {case_name} {kernel:?} {integration:?} cell ({li},{lj},{lk}) {comp}: err={err:.3e}"
                                );
                            }
                        }
                    }
                }

                // 3. Exact global drag action-reaction conservation and serial match.
                let sum_pair = [
                    mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
                    mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
                    mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
                ];
                let scale = norm3(mpi_totals.pd_drag_force).max(1e-12);
                assert!(
                    norm3(sum_pair) / scale < 1e-13,
                    "rank {rank}/{size} {case_name}: momentum conservation error {:.3e}",
                    norm3(sum_pair) / scale
                );
                let tot_diff = norm3([
                    mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
                    mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
                    mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
                ]) / scale;
                assert!(
                    tot_diff < 1e-13,
                    "rank {rank}/{size} {case_name}: global total drag mismatch vs serial: {tot_diff:.3e}"
                );
            }
        }
    }

    comm.barrier();
    grass_mpi::finalize_mpi();
}
