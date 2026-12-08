#![cfg(feature = "mpi-routing")]

//! Multi-rank (1/2/4-rank) MPI invariance integration tests for locally rotated
//! anisotropic permeability and Forchheimer tensors (`PermeabilityLaw::Anisotropic`
//! with `PrincipalRotation`).
//!
//! Verifies 1/2/4-rank invariance of `assemble_darcy_forchheimer_exchange_mpi_with_dt`
//! against the serial oracle (`< 1e-12` cell-by-cell RHS and per-point force,
//! `< 1e-13` momentum pair conservation) across:
//! - `DragIntegration::Explicit`, `DragIntegration::PointImplicit`, and
//!   `DragIntegration::CellExactPointImplicit` (3×3 SPD cell-local solve),
//! - `DepositionKernel::Trilinear` and `DepositionKernel::QuadraticBSpline`,
//! - uniform rotated `AnisotropicConstant` (pure Darcy and Darcy–Forchheimer),
//! - uniform rotated `AnisotropicKozenyCarman`,
//! - uniform rotated `AnisotropicTabulated`,
//! - heterogeneous spatially-varying curved-body local rotations (mixing
//!   rotated `Constant`, `KozenyCarman`, `Tabulated`, and isotropic laws),
//! - 90° rotation vs axis-swapped diagonal parity under MPI,
//! - uneven PD-point partitioning decoupled from the CFD domain decomposition.
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_principal_rotation`
//! `mpirun --oversubscribe -np 2 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_principal_rotation`
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test f2_mpi_anisotropic_principal_rotation`

use std::f64::consts::{FRAC_PI_2, PI};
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
            rho_e: 1200.0 * sx - 400.0 * cy,
        };
    }
    state.u0 = state.u.clone();
    state
}

fn wrap_serial_porosity_ghosts(
    mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    por: &mut PorosityField,
) {
    let [nx, ny, nz] = global.dims;
    let ng = mesh.n_ghost();
    for kr in 0..(nz + 2 * ng) {
        let gk = ((kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(ny + 2 * ng) {
            let gj = ((jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(nx + 2 * ng) {
                let gi = ((ir as isize - ng as isize).rem_euclid(nx as isize)) as usize;
                let dst = mesh.idx_raw(ir, jr, kr);
                let src = mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                por.eps[dst] = por.eps[src];
                por.phi[dst] = por.phi[src];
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
                let vol =
                    (0.0013 + 0.00045 * phase) * (lx * ly * lz / (px * py * pz) as f64) * 90.0;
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

fn make_aniso_tables() -> [Arc<TabulatedPermeability>; 3] {
    let phi = vec![0.05, 0.15, 0.35, 0.65];
    [
        Arc::new(TabulatedPermeability::new(
            phi.clone(),
            vec![2.0e-7, 4.0e-8, 5.0e-9, 3.0e-10],
            vec![25.0, 90.0, 350.0, 1200.0],
        )),
        Arc::new(TabulatedPermeability::new(
            phi.clone(),
            vec![5.0e-8, 1.0e-8, 1.2e-9, 8.0e-11],
            vec![60.0, 210.0, 750.0, 2400.0],
        )),
        Arc::new(TabulatedPermeability::new(
            phi,
            vec![1.5e-8, 3.0e-9, 4.0e-10, 2.5e-11],
            vec![110.0, 380.0, 1300.0, 4000.0],
        )),
    ]
}

#[test]
fn mpi_rotated_anisotropic_tensor_drag_invariance_1_2_4_ranks() {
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

    let rot_3d = PrincipalRotation::from_euler_zyx(0.73, -0.41, 1.12);
    let uniform_rot_darcy = PermeabilityLaw::anisotropic_constant_rotated(
        [1.2e-7, 3.0e-8, 6.0e-9],
        [0.0; 3],
        rot_3d,
    );
    let uniform_rot_df = PermeabilityLaw::anisotropic_constant_rotated(
        [8.0e-8, 2.0e-8, 4.0e-9],
        [90.0, 240.0, 520.0],
        rot_3d,
    );
    let uniform_rot_kc = PermeabilityLaw::anisotropic_kozeny_carman_rotated(
        [6.0e-8, 1.5e-8, 3.0e-9],
        0.78,
        [75.0, 190.0, 410.0],
        rot_3d,
    );
    let tables = make_aniso_tables();
    let uniform_rot_tab = PermeabilityLaw::anisotropic_tabulated_rotated(tables.clone(), rot_3d);

    // Heterogeneous curved-body per-point rotations + mixed law types
    let center = [0.5 * lx, 0.5 * ly, 0.5 * lz];
    let base_c = Arc::new(AnisotropicPermeability::Constant {
        permeability: [9.0e-8, 2.2e-8, 4.5e-9],
        forchheimer: [80.0, 210.0, 460.0],
    });
    let base_kc = Arc::new(AnisotropicPermeability::KozenyCarman {
        k_ref: [6.0e-8, 1.5e-8, 3.0e-9],
        eps_ref: 0.78,
        forchheimer_ref: [65.0, 170.0, 380.0],
    });
    let base_tab_law = PermeabilityLaw::anisotropic_tabulated(tables.clone());
    let base_tab = Arc::new(AnisotropicPermeability::Tabulated(tables));
    let hetero_all: Vec<PermeabilityLaw> = all_pts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let theta = (p.pos[1] - center[1]).atan2(p.pos[0] - center[0]);
            let pitch = 0.3 * ((p.pos[2] - center[2]) / (0.5 * lz));
            let rot = PrincipalRotation::from_euler_zyx(theta, pitch, 0.2 * (i % 7) as f64);
            match i % 4 {
                0 => PermeabilityLaw::Anisotropic(Arc::new(AnisotropicPermeability::Rotated {
                    base: Arc::clone(&base_c),
                    rotation: rot,
                })),
                1 => PermeabilityLaw::Anisotropic(Arc::new(AnisotropicPermeability::Rotated {
                    base: Arc::clone(&base_kc),
                    rotation: rot,
                })),
                2 => PermeabilityLaw::Anisotropic(Arc::new(AnisotropicPermeability::Rotated {
                    base: Arc::clone(&base_tab),
                    rotation: rot,
                })),
                _ => PermeabilityLaw::Constant {
                    permeability: 3.0e-8,
                    forchheimer: 120.0,
                },
            }
        })
        .collect();
    let hetero_local: Vec<PermeabilityLaw> =
        local_indices.iter().map(|&i| hetero_all[i].clone()).collect();

    let perm_cases: Vec<(&str, PointPermeability, PointPermeability)> = vec![
        (
            "uniform_rot_darcy",
            PointPermeability::uniform(uniform_rot_darcy.clone()),
            PointPermeability::uniform(uniform_rot_darcy),
        ),
        (
            "uniform_rot_df",
            PointPermeability::uniform(uniform_rot_df.clone()),
            PointPermeability::uniform(uniform_rot_df),
        ),
        (
            "uniform_rot_kc",
            PointPermeability::uniform(uniform_rot_kc.clone()),
            PointPermeability::uniform(uniform_rot_kc),
        ),
        (
            "uniform_rot_tab",
            PointPermeability::uniform(uniform_rot_tab.clone()),
            PointPermeability::uniform(uniform_rot_tab),
        ),
        (
            "hetero_curved_rot_mix",
            PointPermeability {
                laws: hetero_all,
                default_law: base_tab_law.clone(),
            },
            PointPermeability {
                laws: hetero_local,
                default_law: base_tab_law,
            },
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
                let step_dt = if integration == DragIntegration::Explicit {
                    0.0
                } else {
                    dt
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
                    step_dt,
                    &mut serial_forces,
                );

                let mut sub_state = clone_state(&base_sub_state);
                let mut sub_forces = Vec::new();
                let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                    &sub_mesh,
                    &global,
                    &mut sub_state,
                    &sub_por,
                    &eos,
                    local_perm,
                    por_cfg,
                    drag_cfg,
                    step_dt,
                    &comm,
                    &mut bufs,
                    &mut sub_forces,
                );

                // 1. Cell-by-cell RHS invariance on interior cells
                let mut max_rhs_err = 0.0_f64;
                let mut max_rhs_scale = 1.0_f64;
                for lk in 0..sub_nz {
                    for lj in 0..sub_ny {
                        for li in 0..sub_nx {
                            let lc = sub_mesh.idx_raw(li + ng, lj + ng, lk + ng);
                            let sc = serial_mesh.idx_raw(
                                li + offset[0] + ng,
                                lj + offset[1] + ng,
                                lk + offset[2] + ng,
                            );
                            let a = sub_state.rhs[lc];
                            let b = serial_state.rhs[sc];
                            max_rhs_scale = max_rhs_scale
                                .max(b.rho_u.abs())
                                .max(b.rho_v.abs())
                                .max(b.rho_w.abs())
                                .max(b.rho_e.abs());
                            max_rhs_err = max_rhs_err
                                .max((a.rho - b.rho).abs())
                                .max((a.rho_u - b.rho_u).abs())
                                .max((a.rho_v - b.rho_v).abs())
                                .max((a.rho_w - b.rho_w).abs())
                                .max((a.rho_e - b.rho_e).abs());
                        }
                    }
                }
                let global_rhs_err = all_reduce_max(&comm, max_rhs_err);
                let global_rhs_scale = all_reduce_max(&comm, max_rhs_scale);
                assert!(
                    global_rhs_err <= 1e-12 * global_rhs_scale,
                    "MPI(np={size}) {kernel:?}/{integration:?}/{case_name}: RHS mismatch {global_rhs_err:.3e} (scale {global_rhs_scale:.3e})"
                );

                // 2. Per-point force invariance
                assert_eq!(sub_forces.len(), local_indices.len());
                let mut max_f_err = 0.0_f64;
                let mut max_f_scale = 1.0_f64;
                for (k, mf) in sub_forces.iter().enumerate() {
                    let sf = serial_forces[local_indices[k]];
                    for d in 0..3 {
                        max_f_scale = max_f_scale
                            .max(sf.drag[d].abs())
                            .max(sf.pressure_grad[d].abs());
                        max_f_err = max_f_err
                            .max((mf.drag[d] - sf.drag[d]).abs())
                            .max((mf.pressure_grad[d] - sf.pressure_grad[d]).abs());
                    }
                }
                let global_f_err = all_reduce_max(&comm, max_f_err);
                let global_f_scale = all_reduce_max(&comm, max_f_scale);
                assert!(
                    global_f_err <= 1e-12 * global_f_scale,
                    "MPI(np={size}) {kernel:?}/{integration:?}/{case_name}: point force mismatch {global_f_err:.3e} (scale {global_f_scale:.3e})"
                );

                // 3. Global momentum conservation & totals parity
                let f_tot_scale = norm3(serial_totals.pd_drag_force).max(1.0);
                for d in 0..3 {
                    let pair_err =
                        (mpi_totals.cfd_drag_sink[d] + mpi_totals.pd_drag_force[d]).abs();
                    assert!(
                        pair_err <= 1e-13 * f_tot_scale,
                        "MPI(np={size}) {kernel:?}/{integration:?}/{case_name}: momentum conservation error {pair_err:.3e}"
                    );
                    assert!(
                        (mpi_totals.pd_drag_force[d] - serial_totals.pd_drag_force[d]).abs()
                            <= 1e-12 * f_tot_scale
                    );
                }
            }
        }
    }

    // 4. 90-degree rotation vs axis-swapped diagonal parity under MPI
    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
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
    let base_sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);

    let k = [8.0e-8, 2.0e-8, 4.0e-9];
    let bf = [90.0, 240.0, 520.0];
    let rot90_perm = PointPermeability::uniform(PermeabilityLaw::anisotropic_constant_rotated(
        k,
        bf,
        PrincipalRotation::from_rot_z(FRAC_PI_2),
    ));
    let swapped_perm = PointPermeability::uniform(PermeabilityLaw::anisotropic_constant(
        [k[1], k[0], k[2]],
        [bf[1], bf[0], bf[2]],
    ));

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
        let step_dt = if integration == DragIntegration::Explicit {
            0.0
        } else {
            dt
        };

        bufs.sync_permeability(&comm, &rot90_perm);
        let mut st_r = clone_state(&base_sub_state);
        let mut f_r = Vec::new();
        let _ = assemble_darcy_forchheimer_exchange_mpi_with_dt(
            &sub_mesh,
            &global,
            &mut st_r,
            &sub_por,
            &eos,
            &rot90_perm,
            por_cfg,
            drag_cfg,
            step_dt,
            &comm,
            &mut bufs,
            &mut f_r,
        );

        bufs.sync_permeability(&comm, &swapped_perm);
        let mut st_s = clone_state(&base_sub_state);
        let mut f_s = Vec::new();
        let _ = assemble_darcy_forchheimer_exchange_mpi_with_dt(
            &sub_mesh,
            &global,
            &mut st_s,
            &sub_por,
            &eos,
            &swapped_perm,
            por_cfg,
            drag_cfg,
            step_dt,
            &comm,
            &mut bufs,
            &mut f_s,
        );

        let mut max_err = 0.0_f64;
        let mut scale = 1.0_f64;
        for (fr, fs) in f_r.iter().zip(f_s.iter()) {
            for d in 0..3 {
                scale = scale.max(fs.drag[d].abs());
                max_err = max_err.max((fr.drag[d] - fs.drag[d]).abs());
            }
        }
        let g_err = all_reduce_max(&comm, max_err);
        let g_scale = all_reduce_max(&comm, scale);
        assert!(
            g_err <= 1e-12 * g_scale,
            "MPI(np={size}) {integration:?}: 90-deg rotation vs axis-swapped parity mismatch {g_err:.3e}"
        );
    }

    comm.barrier();
    grass_mpi::finalize_mpi();
}
