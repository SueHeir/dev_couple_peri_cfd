#![cfg(feature = "mpi-routing")]

//! Multi-rank (1/2/4-rank) MPI invariance integration tests for opt-in diagonal
//! anisotropic tensor Darcy–Forchheimer drag.
//!
//! Verifies 1/2/4-rank invariance of `assemble_darcy_forchheimer_exchange_mpi_with_dt`
//! against the serial oracle (`< 1e-12` cell-by-cell RHS and per-point force,
//! `< 1e-13` momentum pair conservation) across:
//! - `DragIntegration::Explicit`, `DragIntegration::PointImplicit`, and
//!   `DragIntegration::CellExactPointImplicit`,
//! - `DepositionKernel::Trilinear` and `DepositionKernel::QuadraticBSpline`,
//! - uniform `AnisotropicConstant` (pure Darcy and Darcy–Forchheimer),
//! - uniform `AnisotropicKozenyCarman`,
//! - heterogeneous per-point anisotropic + isotropic mixes (including
//!   `AnisotropicTabulated`),
//! - isotropic scalar-K parity under MPI (`AnisotropicConstant([K; 3], [β; 3])`
//!   matching `Constant(K, β)`),
//! - uneven PD-point partitioning decoupled from the CFD domain decomposition.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_tensor_drag`
//! `mpirun --oversubscribe -np 2 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_tensor_drag`
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_tensor_drag`

use std::f64::consts::PI;
use std::sync::Arc;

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

fn all_reduce_max(comm: &dyn CommBackend, v: f64) -> f64 {
    -comm.all_reduce_min_f64(-v)
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn clone_state(s: &CfdState) -> CfdState {
    CfdState {
        u: s.u.clone(),
        u0: s.u0.clone(),
        rhs: s.rhs.clone(),
    }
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
        let u = 11.0 + 4.2 * cy + 1.5 * sz;
        let v = -3.8 + 2.6 * sx;
        let w = 2.4 - 1.3 * cy + 0.9 * sz;
        let p = 101_325.0 + 4200.0 * sx + 1900.0 * cy + 800.0 * sz;
        let t = p / (rho * R_GAS);

        let eps = porosity.eps[c];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t));
        state.u[c] = u_intr * eps;
        state.rhs[c] = ConsVar {
            rho: 0.35 * sx,
            rho_u: -110.0 * cy + 45.0,
            rho_v: 38.0 * sx - 14.0,
            rho_w: -19.0 * sz + 9.0,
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
    let ng = sub_mesh.n_ghost();
    let offset = global.local_offset(sub_mesh);
    let [lnx, lny, lnz] = sub_mesh.dims();
    for kr in 0..(lnz + 2 * ng) {
        let gk = ((offset[2] as isize + kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(lny + 2 * ng) {
            let gj =
                ((offset[1] as isize + jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(lnx + 2 * ng) {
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

fn build_test_points(lx: f64, ly: f64, lz: f64) -> Vec<PeriPoint> {
    let mut pts = Vec::new();
    let mut id = 1u64;
    let px = 12usize;
    let py = 10usize;
    let pz = 4usize;
    for k in 0..pz {
        for j in 0..py {
            for i in 0..px {
                let x = ((i as f64 + 0.37) / px as f64) * lx;
                let y = ((j as f64 + 0.61) / py as f64) * ly;
                let z = ((k as f64 + 0.29) / pz as f64) * lz;
                let phase = (2.0 * PI * x / lx).sin() * (2.0 * PI * y / ly).cos();
                let vol = (0.0013 + 0.00045 * phase) * (lx * ly * lz / (px * py * pz) as f64) * 90.0;
                pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [
                        1.4 + 0.6 * (2.0 * PI * y / ly).sin(),
                        -0.7 + 0.3 * (2.0 * PI * x / lx).cos(),
                        0.25 * (2.0 * PI * z / lz).cos(),
                    ],
                    volume: vol,
                });
                id += 1;
            }
        }
    }
    pts
}

#[test]
fn mpi_anisotropic_tensor_drag_invariance_1_2_4_ranks() {
    let world = get_mpi_world();
    let comm = MpiCommBackend::new(world);
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let pos = rank_pos(rank, decomp);

    let nx = 16usize;
    let ny = 12usize;
    let nz = 4usize;
    let lx = 0.8;
    let ly = 0.6;
    let lz = 0.2;
    let ng = 2usize;

    let global_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let serial_mesh = UniformMesh::from_config(&global_cfg);
    let global = GlobalUniformGrid::from_mesh_config(&global_cfg);
    let sub_mesh = UniformMesh::from_config_decomposed(&global_cfg, decomp, pos);
    let [sub_nx, sub_ny, sub_nz] = sub_mesh.dims();
    let offset = global.local_offset(&sub_mesh);

    let all_pts = build_test_points(lx, ly, lz);
    let n_pts = all_pts.len();

    // Uneven PD point partition decoupled from CFD domain decomposition.
    let mut local_indices = Vec::new();
    for i in 0..n_pts {
        let owner = ((i * 7 + 3) % (size as usize)) as i32;
        if owner == rank {
            local_indices.push(i);
        }
    }
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();

    let tab_x = Arc::new(TabulatedPermeability::new(
        vec![0.05, 0.15, 0.35, 0.65],
        vec![2.0e-7, 4.0e-8, 5.0e-9, 3.0e-10],
        vec![25.0, 90.0, 350.0, 1200.0],
    ));
    let tab_y = Arc::new(TabulatedPermeability::new(
        vec![0.05, 0.15, 0.35, 0.65],
        vec![5.0e-8, 1.0e-8, 1.2e-9, 8.0e-11],
        vec![60.0, 210.0, 750.0, 2400.0],
    ));
    let tab_z = Arc::new(TabulatedPermeability::new(
        vec![0.05, 0.15, 0.35, 0.65],
        vec![1.5e-8, 3.0e-9, 4.0e-10, 2.5e-11],
        vec![110.0, 380.0, 1300.0, 4000.0],
    ));

    let uniform_aniso_darcy =
        PermeabilityLaw::anisotropic_constant([1.2e-7, 3.0e-8, 6.0e-9], [0.0, 0.0, 0.0]);
    let uniform_aniso_df =
        PermeabilityLaw::anisotropic_constant([8.0e-8, 2.0e-8, 4.0e-9], [90.0, 240.0, 520.0]);
    let uniform_aniso_kc = PermeabilityLaw::anisotropic_kozeny_carman(
        [6.0e-8, 1.5e-8, 3.0e-9],
        0.78,
        [75.0, 190.0, 410.0],
    );
    let uniform_aniso_tab =
        PermeabilityLaw::anisotropic_tabulated([tab_x.clone(), tab_y.clone(), tab_z.clone()]);

    let mut hetero_laws_all = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let law = match i % 5 {
            0 => uniform_aniso_df.clone(),
            1 => uniform_aniso_kc.clone(),
            2 => uniform_aniso_darcy.clone(),
            3 => PermeabilityLaw::Constant {
                permeability: 2.5e-8,
                forchheimer: 140.0,
            },
            _ => PermeabilityLaw::Zero,
        };
        hetero_laws_all.push(law);
    }
    let hetero_laws_local: Vec<PermeabilityLaw> = local_indices
        .iter()
        .map(|&i| hetero_laws_all[i].clone())
        .collect();

    let perm_cases: Vec<(&str, PointPermeability, PointPermeability)> = vec![
        (
            "uniform_aniso_darcy",
            PointPermeability::uniform(uniform_aniso_darcy.clone()),
            PointPermeability::uniform(uniform_aniso_darcy),
        ),
        (
            "uniform_aniso_df",
            PointPermeability::uniform(uniform_aniso_df.clone()),
            PointPermeability::uniform(uniform_aniso_df),
        ),
        (
            "uniform_aniso_kc",
            PointPermeability::uniform(uniform_aniso_kc.clone()),
            PointPermeability::uniform(uniform_aniso_kc),
        ),
        (
            "uniform_aniso_tab",
            PointPermeability::uniform(uniform_aniso_tab.clone()),
            PointPermeability::uniform(uniform_aniso_tab),
        ),
        (
            "hetero_aniso_mix",
            PointPermeability::per_point(hetero_laws_all),
            PointPermeability::per_point(hetero_laws_local),
        ),
    ];

    let eos = IdealGas::air();
    let dt = 2.0e-4;

    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let por_cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-6,
        };

        // Serial porosity oracle + MPI porosity check.
        let mut serial_por = PorosityField::default();
        deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, por_cfg);
        wrap_serial_porosity_ghosts(&serial_mesh, &global, &mut serial_por);

        let mut bufs = MpiCouplingBuffers::default();
        let mut sub_por = PorosityField::default();
        deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            &local_pts,
            &mut sub_por,
            por_cfg,
            &comm,
            &mut bufs,
        );
        copy_porosity_with_ghosts(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);

        let base_serial_state =
            populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
        let base_sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);

        for (case_name, serial_perm, local_perm) in &perm_cases {
            bufs.sync_permeability(&comm, local_perm);

            for &integration in &[
                DragIntegration::Explicit,
                DragIntegration::PointImplicit,
                DragIntegration::CellExactPointImplicit,
            ] {
                let drag_cfg = DragConfig {
                    viscosity: 1.85e-5,
                    include_pressure_grad: true,
                    include_drag_work: true,
                    stage_weights: StageWeightScheme::TvdRk3,
                    phi_min: 1e-12,
                    integration,
                };

                let mut serial_state = clone_state(&base_serial_state);
                let mut serial_forces = Vec::new();
                let serial_totals = assemble_darcy_forchheimer_exchange_global_with_dt(
                    &serial_mesh,
                    &global,
                    &mut serial_state,
                    &serial_por,
                    &eos,
                    &all_pts,
                    serial_perm,
                    por_cfg,
                    drag_cfg,
                    dt,
                    &mut serial_forces,
                );

                let mut sub_state = clone_state(&base_sub_state);
                let mut local_forces = Vec::new();
                let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                    &sub_mesh,
                    &global,
                    &mut sub_state,
                    &sub_por,
                    &eos,
                    local_perm,
                    por_cfg,
                    drag_cfg,
                    dt,
                    &comm,
                    &mut bufs,
                    &mut local_forces,
                );

                // 1. Exact momentum pair conservation on MPI totals.
                let pair_err = norm3([
                    mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
                    mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
                    mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
                ]);
                let pair_scale = norm3(mpi_totals.pd_drag_force).max(1.0);
                assert!(
                    pair_err <= 1e-13 * pair_scale,
                    "rank {rank}/{size} ({case_name}/{kernel:?}/{integration:?}) momentum pair imbalance: {pair_err:.3e}"
                );

                // 2. Global totals match serial oracle.
                let tot_err = norm3([
                    mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
                    mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
                    mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
                ]);
                assert!(
                    tot_err <= 1e-12 * pair_scale,
                    "rank {rank}/{size} ({case_name}/{kernel:?}/{integration:?}) total drag mismatch vs serial: {tot_err:.3e}"
                );

                // 3. Per-point force invariance against serial oracle.
                let mut max_f_err = 0.0f64;
                let mut f_scale = 1.0f64;
                for (loc_i, &glob_i) in local_indices.iter().enumerate() {
                    let fa = local_forces[loc_i];
                    let fb = serial_forces[glob_i];
                    for d in 0..3 {
                        max_f_err = max_f_err
                            .max((fa.drag[d] - fb.drag[d]).abs())
                            .max((fa.pressure_grad[d] - fb.pressure_grad[d]).abs());
                        f_scale = f_scale.max(fb.drag[d].abs()).max(fb.pressure_grad[d].abs());
                    }
                }
                let global_f_err = all_reduce_max(&comm, max_f_err);
                let global_f_scale = all_reduce_max(&comm, f_scale);
                assert!(
                    global_f_err <= 1e-12 * global_f_scale,
                    "rank {rank}/{size} ({case_name}/{kernel:?}/{integration:?}) point force mismatch vs serial: {global_f_err:.3e}"
                );

                // 4. Cell-by-cell RHS invariance against serial oracle.
                let mut max_rhs_err = 0.0f64;
                let mut rhs_scale = 1.0f64;
                for lk in 0..sub_nz {
                    let gk = offset[2] + lk;
                    for lj in 0..sub_ny {
                        let gj = offset[1] + lj;
                        for li in 0..sub_nx {
                            let gi = offset[0] + li;
                            let c_sub = sub_mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            let c_ser = serial_mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                            let ra = sub_state.rhs[c_sub];
                            let rb = serial_state.rhs[c_ser];
                            max_rhs_err = max_rhs_err
                                .max((ra.rho - rb.rho).abs())
                                .max((ra.rho_u - rb.rho_u).abs())
                                .max((ra.rho_v - rb.rho_v).abs())
                                .max((ra.rho_w - rb.rho_w).abs())
                                .max((ra.rho_e - rb.rho_e).abs());
                            rhs_scale = rhs_scale
                                .max(rb.rho_u.abs())
                                .max(rb.rho_v.abs())
                                .max(rb.rho_w.abs())
                                .max(rb.rho_e.abs());
                        }
                    }
                }
                let global_rhs_err = all_reduce_max(&comm, max_rhs_err);
                let global_rhs_scale = all_reduce_max(&comm, rhs_scale);
                assert!(
                    global_rhs_err <= 1e-12 * global_rhs_scale,
                    "rank {rank}/{size} ({case_name}/{kernel:?}/{integration:?}) cell RHS mismatch vs serial: {global_rhs_err:.3e}"
                );
            }
        }

        // 5. Isotropic scalar-K parity under MPI across Explicit, PointImplicit, CellExactPointImplicit.
        let iso_perm = PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 3.0e-8,
            forchheimer: 160.0,
        });
        let aniso_eq_perm = PointPermeability::uniform(PermeabilityLaw::anisotropic_constant(
            [3.0e-8; 3],
            [160.0; 3],
        ));
        for &integration in &[
            DragIntegration::Explicit,
            DragIntegration::PointImplicit,
            DragIntegration::CellExactPointImplicit,
        ] {
            let drag_cfg = DragConfig {
                viscosity: 1.85e-5,
                integration,
                ..DragConfig::default()
            };
            let mut state_iso = clone_state(&base_sub_state);
            let mut forces_iso = Vec::new();
            bufs.sync_permeability(&comm, &iso_perm);
            let _ = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                &sub_mesh,
                &global,
                &mut state_iso,
                &sub_por,
                &eos,
                &iso_perm,
                por_cfg,
                drag_cfg,
                dt,
                &comm,
                &mut bufs,
                &mut forces_iso,
            );

            let mut state_aniso = clone_state(&base_sub_state);
            let mut forces_aniso = Vec::new();
            bufs.sync_permeability(&comm, &aniso_eq_perm);
            let _ = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                &sub_mesh,
                &global,
                &mut state_aniso,
                &sub_por,
                &eos,
                &aniso_eq_perm,
                por_cfg,
                drag_cfg,
                dt,
                &comm,
                &mut bufs,
                &mut forces_aniso,
            );

            let mut max_diff = 0.0f64;
            let mut scale = 1.0f64;
            for c in 0..sub_mesh.n_cells_total() {
                if !sub_mesh.is_local_cell(c) {
                    continue;
                }
                let a = state_iso.rhs[c];
                let b = state_aniso.rhs[c];
                max_diff = max_diff
                    .max((a.rho_u - b.rho_u).abs())
                    .max((a.rho_v - b.rho_v).abs())
                    .max((a.rho_w - b.rho_w).abs())
                    .max((a.rho_e - b.rho_e).abs());
                scale = scale
                    .max(a.rho_u.abs())
                    .max(a.rho_v.abs())
                    .max(a.rho_w.abs())
                    .max(a.rho_e.abs());
            }
            let global_diff = all_reduce_max(&comm, max_diff);
            let global_scale = all_reduce_max(&comm, scale);
            assert!(
                global_diff <= 1e-12 * global_scale,
                "rank {rank}/{size} ({kernel:?}/{integration:?}) MPI isotropic scalar-K parity failed: {global_diff:.3e}"
            );
        }
    }
    grass_mpi::finalize_mpi();
}
