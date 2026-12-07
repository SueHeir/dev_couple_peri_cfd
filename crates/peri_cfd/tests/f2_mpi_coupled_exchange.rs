#![cfg(feature = "mpi-routing")]

//! Live multi-rank MPI integration gate for all five MPI-routed coupling
//! operations in `peri_cfd::seam`:
//! 1. Conservative solid-fraction deposition (`deposit_solid_fraction_mpi`)
//! 2. Adjoint gas-state interpolation (`interpolate_gas_to_points_mpi_into`)
//! 3. Darcy–Forchheimer drag + `-V ∇p` interphase forces (Explicit & PointImplicit)
//! 4. LTNE gas ↔ solid heat exchange (`compute_interphase_heat_exchange_mpi`)
//! 5. Conservative point mass/energy sources (`deposit_point_mass_energy_*_mpi`)
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release --features mpi-routing --test f2_mpi_coupled_exchange`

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

/// Populate a smooth 3-D volume-averaged `CfdState` and ghost cells directly
/// from an analytic periodic field (so decomposed and serial meshes have
/// identical interior AND ghost values without needing a full App loop).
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

        let rho = 1.2 + 0.15 * sx + 0.08 * cy;
        let u = 18.0 + 5.0 * cy + 2.0 * sz;
        let v = -3.0 + 2.5 * sx;
        let w = 1.5 + 1.0 * sz;
        let p = 101_325.0 + 4500.0 * sx + 2200.0 * cy + 900.0 * sz;
        let t = p / (rho * R_GAS);

        let eps = porosity.eps[c];
        let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, w, p, t));
        state.u[c] = u_intr * eps;
        // Synthetic non-zero inviscid RHS to exercise PointImplicit predictor.
        state.rhs[c] = ConsVar {
            rho: 0.4 * sx,
            rho_u: -120.0 * cy + 50.0,
            rho_v: 35.0 * sx,
            rho_w: -15.0 * sz,
            rho_e: 1500.0 * cy,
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

/// Fill ghost cells of `PorosityField` from the serial oracle on a decomposed
/// mesh so `cell_pressure_gradient` sees identical periodic halo values.
fn copy_porosity_with_ghosts(
    serial_mesh: &UniformMesh,
    serial_por: &PorosityField,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    sub_por: &mut PorosityField,
) {
    let [nx, ny, nz] = global.dims;
    let ng = sub_mesh.n_ghost();
    let [lni, lnj, lnk] = sub_mesh.dims();
    let offset = global.local_offset(sub_mesh);

    for kr in 0..(lnk + 2 * ng) {
        let gk = ((offset[2] as isize + kr as isize - ng as isize).rem_euclid(nz as isize)) as usize;
        for jr in 0..(lnj + 2 * ng) {
            let gj =
                ((offset[1] as isize + jr as isize - ng as isize).rem_euclid(ny as isize)) as usize;
            for ir in 0..(lni + 2 * ng) {
                let gi = ((offset[0] as isize + ir as isize - ng as isize)
                    .rem_euclid(nx as isize)) as usize;
                let c_sub = sub_mesh.idx_raw(ir, jr, kr);
                let c_ser = serial_mesh.idx_raw(gi + ng, gj + ng, gk + ng);
                if !sub_mesh.is_local_cell(c_sub) {
                    sub_por.eps[c_sub] = serial_por.eps[c_ser];
                    sub_por.phi[c_sub] = serial_por.phi[c_ser];
                }
            }
        }
    }
}

#[test]
fn mpi_all_five_coupling_operations_match_serial_oracle() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();

    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.75, 0.25],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);
    let decomp = decomp_for_size(size);
    let sub_mesh =
        UniformMesh::from_config_decomposed(&cfg_mesh, decomp, rank_pos(rank, decomp));
    let offset = global.local_offset(&sub_mesh);
    let [lni, lnj, lnk] = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();

    // Build deterministic global point cloud with intentionally non-aligned
    // coordinates so stencils straddle rank boundaries.
    let (nx_p, ny_p, nz_p) = (12, 8, 3);
    let n_total_pts = nx_p * ny_p * nz_p;
    let total_solid_vol = 0.16 * 1.0 * 0.75 * 0.25;
    let vp_base = total_solid_vol / n_total_pts as f64;

    let mut all_pts = Vec::with_capacity(n_total_pts);
    let mut all_laws = Vec::with_capacity(n_total_pts);
    let mut all_ts = Vec::with_capacity(n_total_pts);
    let mut all_mdot = Vec::with_capacity(n_total_pts);
    let mut all_einj = Vec::with_capacity(n_total_pts);

    let mut id = 1u64;
    for k in 0..nz_p {
        for j in 0..ny_p {
            for i in 0..nx_p {
                let x = ((i as f64 + 0.37) / nx_p as f64) * 1.0;
                let y = ((j as f64 + 0.61) / ny_p as f64) * 0.75;
                let z = ((k as f64 + 0.43) / nz_p as f64) * 0.25;
                let vol = vp_base * (1.0 + 0.2 * (2.0 * PI * x).sin());
                all_pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.5 + 0.4 * (2.0 * PI * x).cos(), -0.6, 0.2],
                    volume: vol,
                });
                let law = match id % 4 {
                    0 => PermeabilityLaw::Constant {
                        permeability: 1.5e-7,
                        forchheimer: 140.0,
                    },
                    1 => PermeabilityLaw::KozenyCarman {
                        k_ref: 1.2e-7,
                        eps_ref: 0.84,
                        forchheimer_ref: 120.0,
                    },
                    2 => PermeabilityLaw::Ergun { diameter: 3.5e-3 },
                    _ => PermeabilityLaw::DaviesFibrous {
                        fiber_diameter: 2.0e-4,
                        forchheimer_cf: 0.25,
                    },
                };
                all_laws.push(law);
                all_ts.push(320.0 + 90.0 * (2.0 * PI * x).sin() + 40.0 * (2.0 * PI * y / 0.75).cos());
                all_mdot.push(1.0e-4 * (1.0 + 0.3 * (2.0 * PI * x).cos()));
                all_einj.push(3.5e5 + 2.0e4 * (2.0 * PI * y / 0.75).sin());
                id += 1;
            }
        }
    }

    // Partition points unevenly across ranks (not aligned with CFD subdomains!)
    // so every rank holds a disjoint subset and stencils straddle CFD ranks.
    let mut rank_ranges = Vec::with_capacity(size as usize);
    let mut cursor = 0usize;
    for r in 0..(size as usize) {
        let count = if r + 1 == size as usize {
            n_total_pts - cursor
        } else {
            (n_total_pts / size as usize).saturating_sub(if r == 0 && size > 1 { 7 } else { 0 })
        };
        rank_ranges.push(cursor..(cursor + count));
        cursor += count;
    }
    let my_range = rank_ranges[rank as usize].clone();
    let local_pts = &all_pts[my_range.clone()];
    let local_laws = &all_laws[my_range.clone()];
    let local_ts = &all_ts[my_range.clone()];
    let local_mdot = &all_mdot[my_range.clone()];
    let local_einj = &all_einj[my_range.clone()];
    let local_indices: Vec<usize> = (0..local_pts.len()).collect();

    let eos = IdealGas::air();
    let mut bufs = MpiCouplingBuffers::default();

    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::ALL,
            eps_min: 1e-6,
        };

        // ── 1. Solid-fraction deposition ─────────────────────────────────────
        let mut serial_por = PorosityField::default();
        let serial_dep_stats = deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, pcfg);
        // Populate serial periodic ghosts for pressure gradient oracle.
        wrap_serial_porosity_ghosts(&serial_mesh, &global, &mut serial_por);

        let mut sub_por = PorosityField::default();
        let (_sub_dep_stats, global_dep_vol) = deposit_solid_fraction_mpi(
            &sub_mesh,
            &global,
            local_pts,
            &mut sub_por,
            pcfg,
            &comm,
            &mut bufs,
        );
        copy_porosity_with_ghosts(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);

        // Verify bounding-box neighborhood halo filtering: routed point count
        // must match the exact set of points whose stencil overlaps this rank's
        // CFD subdomain (strictly less than `n_total_pts` for `size > 1`).
        let expected_routed = all_pts
            .iter()
            .filter(|p| {
                let sx = axis_stencil(
                    p.pos[0],
                    global.bounds_lo[0],
                    global.bounds_hi[0],
                    global.dims[0],
                    pcfg.wrap.periodic[0],
                    pcfg.kernel,
                );
                let sy = axis_stencil(
                    p.pos[1],
                    global.bounds_lo[1],
                    global.bounds_hi[1],
                    global.dims[1],
                    pcfg.wrap.periodic[1],
                    pcfg.kernel,
                );
                let sz = axis_stencil(
                    p.pos[2],
                    global.bounds_lo[2],
                    global.bounds_hi[2],
                    global.dims[2],
                    pcfg.wrap.periodic[2],
                    pcfg.kernel,
                );
                sx.as_slice()
                    .iter()
                    .any(|&(g, _)| g >= offset[0] && g < offset[0] + lni)
                    && sy
                        .as_slice()
                        .iter()
                        .any(|&(g, _)| g >= offset[1] && g < offset[1] + lnj)
                    && sz
                        .as_slice()
                        .iter()
                        .any(|&(g, _)| g >= offset[2] && g < offset[2] + lnk)
            })
            .count();
        assert_eq!(
            bufs.global_points().len(),
            expected_routed,
            "kernel={kernel:?} rank={rank}/{size}: routed count mismatch"
        );
        if size > 1 {
            assert!(
                bufs.global_points().len() < n_total_pts,
                "kernel={kernel:?} rank={rank}/{size}: expected bounding-box filtering (< {n_total_pts}), got {}",
                bufs.global_points().len()
            );
        }

        let expected_v: f64 = all_pts.iter().map(|p| p.volume).sum();
        let vol_err = relative_volume_error(global_dep_vol, expected_v);
        assert!(
            vol_err < 1e-14,
            "kernel={kernel:?} rank={rank}/{size}: global vol_err={vol_err:.3e}"
        );
        assert!(
            (global_dep_vol - serial_dep_stats.deposited_volume_local).abs() / expected_v < 1e-14
        );

        let mut max_phi_diff = 0.0f64;
        for k in 0..lnk {
            for j in 0..lnj {
                for i in 0..lni {
                    let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser =
                        serial_mesh.idx_raw(offset[0] + i + ng, offset[1] + j + ng, offset[2] + k + ng);
                    max_phi_diff = max_phi_diff.max((sub_por.phi[c_sub] - serial_por.phi[c_ser]).abs());
                }
            }
        }
        assert!(
            max_phi_diff < 1e-14,
            "kernel={kernel:?} rank={rank}/{size}: max_phi_diff={max_phi_diff:.3e}"
        );

        // ── 2. Adjoint gas-state interpolation ───────────────────────────────
        let serial_state_base = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
        let sub_state_base = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);

        let serial_gas =
            interpolate_gas_to_points(&serial_mesh, &serial_state_base, &serial_por, &eos, &all_pts, pcfg);
        let mut mpi_gas = Vec::new();
        interpolate_gas_to_points_mpi_into(
            &sub_mesh,
            &global,
            &sub_state_base,
            &sub_por,
            &eos,
            pcfg,
            &comm,
            &mut bufs,
            &mut mpi_gas,
        );
        assert_eq!(mpi_gas.len(), local_pts.len());
        for (k, g_mpi) in mpi_gas.iter().enumerate() {
            let g_ser = serial_gas[my_range.start + k];
            assert!((g_mpi.rho - g_ser.rho).abs() / g_ser.rho.abs().max(1.0) < 1e-13);
            assert!((g_mpi.p - g_ser.p).abs() / g_ser.p.abs().max(1.0) < 1e-13);
            assert!((g_mpi.temp - g_ser.temp).abs() / g_ser.temp.abs().max(1.0) < 1e-13);
            assert!((g_mpi.eps - g_ser.eps).abs() < 1e-13);
            assert!(norm3([
                g_mpi.vel[0] - g_ser.vel[0],
                g_mpi.vel[1] - g_ser.vel[1],
                g_mpi.vel[2] - g_ser.vel[2],
            ]) < 1e-12);
            assert!(
                norm3([
                    g_mpi.grad_p[0] - g_ser.grad_p[0],
                    g_mpi.grad_p[1] - g_ser.grad_p[1],
                    g_mpi.grad_p[2] - g_ser.grad_p[2],
                ]) / norm3(g_ser.grad_p).max(1.0)
                    < 1e-12
            );
        }

        // ── 3. Darcy–Forchheimer drag + -V grad(p) (Explicit & PointImplicit)
        let serial_perm = PointPermeability::per_point(all_laws.clone());
        let local_perm = PointPermeability::per_point(local_laws.to_vec());
        bufs.sync_permeability(&comm, &local_perm);

        for &integration in &[DragIntegration::Explicit, DragIntegration::PointImplicit] {
            let dt = if integration == DragIntegration::PointImplicit {
                1.0e-5
            } else {
                0.0
            };
            let dcfg = DragConfig {
                viscosity: 1.85e-5,
                include_pressure_grad: true,
                include_drag_work: true,
                stage_weights: StageWeightScheme::TvdRk3,
                phi_min: 1e-12,
                integration,
            };

            let mut serial_state =
                populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
            let mut serial_forces = Vec::new();
            let serial_totals = assemble_darcy_forchheimer_exchange_with_dt(
                &serial_mesh,
                &mut serial_state,
                &serial_por,
                &eos,
                &all_pts,
                &serial_perm,
                pcfg,
                dcfg,
                dt,
                &mut serial_forces,
            );

            let mut sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);
            let mut mpi_forces = Vec::new();
            let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                &sub_mesh,
                &global,
                &mut sub_state,
                &sub_por,
                &eos,
                &local_perm,
                pcfg,
                dcfg,
                dt,
                &comm,
                &mut bufs,
                &mut mpi_forces,
            );

            assert_eq!(mpi_forces.len(), local_pts.len());
            for (k, f_mpi) in mpi_forces.iter().enumerate() {
                let f_ser = serial_forces[my_range.start + k];
                let d_scale = norm3(f_ser.drag).max(1e-12);
                let p_scale = norm3(f_ser.pressure_grad).max(1e-12);
                let d_err = norm3([
                    f_mpi.drag[0] - f_ser.drag[0],
                    f_mpi.drag[1] - f_ser.drag[1],
                    f_mpi.drag[2] - f_ser.drag[2],
                ]) / d_scale;
                let p_err = norm3([
                    f_mpi.pressure_grad[0] - f_ser.pressure_grad[0],
                    f_mpi.pressure_grad[1] - f_ser.pressure_grad[1],
                    f_mpi.pressure_grad[2] - f_ser.pressure_grad[2],
                ]) / p_scale;
                assert!(
                    d_err < 1e-12,
                    "kernel={kernel:?} integ={integration:?} rank={rank}: drag err={d_err:.3e}"
                );
                assert!(
                    p_err < 1e-12,
                    "kernel={kernel:?} integ={integration:?} rank={rank}: pgrad err={p_err:.3e}"
                );
            }

            // Force symmetry: cfd_drag_sink + pd_drag_force == 0 to round-off.
            let pair_res = norm3([
                mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
                mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
                mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
            ]) / norm3(mpi_totals.pd_drag_force).max(1e-30);
            assert!(
                pair_res < 1e-13,
                "kernel={kernel:?} integ={integration:?} rank={rank}: pair_res={pair_res:.3e}"
            );
            let tot_err = norm3([
                mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
                mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
                mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
            ]) / norm3(serial_totals.pd_drag_force).max(1e-30);
            assert!(tot_err < 1e-13);

            // Cell-by-cell RHS invariance.
            for k in 0..lnk {
                for j in 0..lnj {
                    for i in 0..lni {
                        let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                        let c_ser = serial_mesh.idx_raw(
                            offset[0] + i + ng,
                            offset[1] + j + ng,
                            offset[2] + k + ng,
                        );
                        let r_sub = sub_state.rhs[c_sub];
                        let r_ser = serial_state.rhs[c_ser];
                        assert!(
                            (r_sub.rho_u - r_ser.rho_u).abs() / r_ser.rho_u.abs().max(1.0) < 1e-12
                        );
                        assert!(
                            (r_sub.rho_v - r_ser.rho_v).abs() / r_ser.rho_v.abs().max(1.0) < 1e-12
                        );
                        assert!(
                            (r_sub.rho_w - r_ser.rho_w).abs() / r_ser.rho_w.abs().max(1.0) < 1e-12
                        );
                        assert!(
                            (r_sub.rho_e - r_ser.rho_e).abs() / r_ser.rho_e.abs().max(1.0) < 1e-12
                        );
                    }
                }
            }
        }

        // ── 4. LTNE heat exchange ────────────────────────────────────────────
        let corr = HeatTransferCorrelation::WakaoKaguei {
            d_p: 4.0e-3,
            mu_g: 1.85e-5,
            k_g: 0.026,
            pr: 0.71,
        };
        let all_indices: Vec<usize> = (0..n_total_pts).collect();
        let mut serial_heat = InterphaseHeatTransfer::default();
        let mut serial_se = CfdEnergySourceField::default();
        compute_interphase_heat_exchange(
            &serial_mesh,
            &serial_state_base,
            &serial_por,
            &eos,
            &all_pts,
            &all_ts,
            &all_indices,
            pcfg,
            &corr,
            &mut serial_heat,
            &mut serial_se,
        );

        let local_th = PeriPointThermal {
            point_indices: local_indices.clone(),
            temps: local_ts.to_vec(),
        };
        bufs.sync_thermal(&comm, &local_th);
        let mut mpi_heat = InterphaseHeatTransfer::default();
        let mut mpi_se = CfdEnergySourceField::default();
        compute_interphase_heat_exchange_mpi(
            &sub_mesh,
            &global,
            &sub_state_base,
            &sub_por,
            &eos,
            pcfg,
            &corr,
            &comm,
            &mut bufs,
            &mut mpi_heat,
            &mut mpi_se,
        );

        assert_eq!(mpi_heat.q_watts.len(), local_pts.len());
        for k in 0..local_pts.len() {
            let q_ser = serial_heat.q_watts[my_range.start + k];
            let q_mpi = mpi_heat.q_watts[k];
            assert!((q_mpi - q_ser).abs() / q_ser.abs().max(1e-12) < 1e-12);
        }
        let heat_pair_err = (mpi_heat.total_q_watts + mpi_se.total_s_e_watts).abs()
            / mpi_heat.total_q_watts.abs().max(1e-30);
        assert!(
            heat_pair_err < 1e-13,
            "kernel={kernel:?} rank={rank}: heat_pair_err={heat_pair_err:.3e}"
        );
        for k in 0..lnk {
            for j in 0..lnj {
                for i in 0..lni {
                    let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser = serial_mesh.idx_raw(
                        offset[0] + i + ng,
                        offset[1] + j + ng,
                        offset[2] + k + ng,
                    );
                    assert!(
                        (mpi_se.s_e[c_sub] - serial_se.s_e[c_ser]).abs()
                            / serial_se.s_e[c_ser].abs().max(1.0)
                            < 1e-12
                    );
                }
            }
        }

        // ── 5. Point mass & energy sources ───────────────────────────────────
        let mut serial_ps = PointMassEnergySourceField::default();
        deposit_point_mass_energy_sources(
            &serial_mesh,
            &all_pts,
            &all_mdot,
            &all_einj,
            pcfg,
            &mut serial_ps,
        );

        let mut mpi_ps = PointMassEnergySourceField::default();
        let (tot_mdot, tot_edot) = deposit_point_mass_energy_sources_mpi(
            &sub_mesh,
            &global,
            local_pts,
            local_mdot,
            local_einj,
            pcfg,
            &comm,
            &mut bufs,
            &mut mpi_ps,
        );

        let expected_mdot: f64 = all_mdot.iter().sum();
        let expected_edot: f64 = all_mdot
            .iter()
            .zip(all_einj.iter())
            .map(|(&m, &e)| m * e)
            .sum();
        assert!((tot_mdot - expected_mdot).abs() / expected_mdot.abs() < 1e-14);
        assert!((tot_edot - expected_edot).abs() / expected_edot.abs() < 1e-14);

        for k in 0..lnk {
            for j in 0..lnj {
                for i in 0..lni {
                    let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser = serial_mesh.idx_raw(
                        offset[0] + i + ng,
                        offset[1] + j + ng,
                        offset[2] + k + ng,
                    );
                    assert!(
                        (mpi_ps.s_rho[c_sub] - serial_ps.s_rho[c_ser]).abs()
                            / serial_ps.s_rho[c_ser].abs().max(1e-12)
                            < 1e-13
                    );
                    assert!(
                        (mpi_ps.s_e[c_sub] - serial_ps.s_e[c_ser]).abs()
                            / serial_ps.s_e[c_ser].abs().max(1.0)
                            < 1e-13
                    );
                }
            }
        }
    }

    // ── 6. Localized porous slab with empty-sender and empty-receiver ranks ──
    verify_localized_slab_and_empty_ranks(&comm);
    verify_cell_exact_per_point_laws_and_empty_rank(&comm);

    grass_mpi::finalize_mpi();
}

/// Verify sparse neighborhood halo routing on a non-periodic domain where a
/// localized point cluster leaves outer CFD ranks with zero overlapping points
/// and rank 0 owns zero local PD points (when `size > 1`).
fn verify_localized_slab_and_empty_ranks(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();
    let cfg_mesh = UniformMeshConfig {
        nx: 32,
        ny: 8,
        nz: 4,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.5, 0.25],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);
    let decomp = [size, 1, 1];
    let sub_mesh =
        UniformMesh::from_config_decomposed(&cfg_mesh, decomp, rank_pos(rank, decomp));
    let offset = global.local_offset(&sub_mesh);
    let [lni, lnj, lnk] = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();

    // Cluster all PD points strictly in x in [0.40, 0.60], so for size >= 4
    // outer ranks (x < 0.25 and x > 0.75) receive 0 routed points.
    let mut all_pts = Vec::new();
    let mut id = 1u64;
    for k in 0..2 {
        for j in 0..4 {
            for i in 0..8 {
                let x = 0.40 + (i as f64 + 0.5) * (0.20 / 8.0);
                let y = (j as f64 + 0.5) * (0.5 / 4.0);
                let z = (k as f64 + 0.5) * (0.25 / 2.0);
                all_pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [1.0, -0.2, 0.1],
                    volume: 1.5e-4,
                });
                id += 1;
            }
        }
    }
    let n_total = all_pts.len();
    // Give rank 0 zero local points when size > 1; distribute all points on ranks 1..size.
    let my_range = if size <= 1 {
        0..n_total
    } else if rank == 0 {
        0..0
    } else {
        let workers = (size - 1) as usize;
        let w = (rank - 1) as usize;
        let start = (w * n_total) / workers;
        let end = ((w + 1) * n_total) / workers;
        start..end
    };
    let local_pts = &all_pts[my_range.clone()];

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let eos = IdealGas::air();
    let mut bufs = MpiCouplingBuffers::default();

    let mut serial_por = PorosityField::default();
    deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, pcfg);
    wrap_serial_porosity_ghosts(&serial_mesh, &global, &mut serial_por);

    let mut sub_por = PorosityField::default();
    let (_stats, global_vol) = deposit_solid_fraction_mpi(
        &sub_mesh,
        &global,
        local_pts,
        &mut sub_por,
        pcfg,
        comm,
        &mut bufs,
    );
    copy_porosity_with_ghosts(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);

    let expected_v: f64 = all_pts.iter().map(|p| p.volume).sum();
    assert!(relative_volume_error(global_vol, expected_v) < 1e-14);
    if size >= 4 && (rank == 0 || rank == size - 1) {
        assert_eq!(
            bufs.global_points().len(),
            0,
            "outer rank {rank}/{size} should receive 0 routed points for centered slab"
        );
    }

    let serial_state = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
    let sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);

    // Interpolation with empty sender & receiver ranks.
    let serial_gas =
        interpolate_gas_to_points(&serial_mesh, &serial_state, &serial_por, &eos, &all_pts, pcfg);
    let mut mpi_gas = Vec::new();
    interpolate_gas_to_points_mpi_into(
        &sub_mesh,
        &global,
        &sub_state,
        &sub_por,
        &eos,
        pcfg,
        comm,
        &mut bufs,
        &mut mpi_gas,
    );
    assert_eq!(mpi_gas.len(), local_pts.len());
    for (k, g_mpi) in mpi_gas.iter().enumerate() {
        let g_ser = serial_gas[my_range.start + k];
        assert!((g_mpi.p - g_ser.p).abs() / g_ser.p.abs().max(1.0) < 1e-13);
    }

    // Drag with empty sender & receiver ranks.
    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.5e-7,
        forchheimer: 140.0,
    });
    for &integration in &[
        DragIntegration::PointImplicit,
        DragIntegration::CellExactPointImplicit,
    ] {
        let dcfg = DragConfig {
            viscosity: 1.85e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration,
        };
        let mut serial_state_drag = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
        let mut sub_state_drag = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);
        let mut serial_forces = Vec::new();
        let serial_totals = assemble_darcy_forchheimer_exchange_with_dt(
            &serial_mesh,
            &mut serial_state_drag,
            &serial_por,
            &eos,
            &all_pts,
            &perm,
            pcfg,
            dcfg,
            1e-5,
            &mut serial_forces,
        );
        let mut mpi_forces = Vec::new();
        let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
            &sub_mesh,
            &global,
            &mut sub_state_drag,
            &sub_por,
            &eos,
            &perm,
            pcfg,
            dcfg,
            1e-5,
            comm,
            &mut bufs,
            &mut mpi_forces,
        );
        assert_eq!(mpi_forces.len(), local_pts.len());
        let pair_res = norm3([
            mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
            mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
            mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
        ]) / norm3(mpi_totals.pd_drag_force).max(1e-30);
        assert!(pair_res < 1e-13);
        let tot_err = norm3([
            mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
            mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
            mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
        ]) / norm3(serial_totals.pd_drag_force).max(1e-30);
        assert!(tot_err < 1e-13);

        for k in 0..lnk {
            for j in 0..lnj {
                for i in 0..lni {
                    let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                    let c_ser = serial_mesh.idx_raw(
                        offset[0] + i + ng,
                        offset[1] + j + ng,
                        offset[2] + k + ng,
                    );
                    assert!(
                        (sub_state_drag.rhs[c_sub].rho_u - serial_state_drag.rhs[c_ser].rho_u)
                            .abs()
                            / serial_state_drag.rhs[c_ser].rho_u.abs().max(1.0)
                            < 1e-12
                    );
                }
            }
        }
    }
}

/// Regression test for MPI collective agreement and invariance in
/// `DragIntegration::CellExactPointImplicit` when `PointPermeability::laws` is
/// heterogeneous and non-empty on some ranks while empty on zero-point ranks.
fn verify_cell_exact_per_point_laws_and_empty_rank(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();

    let ng = 2usize;
    let global_cfg = UniformMeshConfig {
        nx: 8,
        ny: 4,
        nz: 4,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.4, 0.4],
        x_edges: None,
        y_edges: None,
        z_edges: None,
    };
    let global = GlobalUniformGrid::from_mesh_config(&global_cfg);
    let serial_mesh = UniformMesh::from_config(&global_cfg);
    let decomp = decomp_for_size(size);
    let sub_mesh = UniformMesh::from_config_decomposed(&global_cfg, decomp, rank_pos(rank, decomp));
    let offset = global.local_offset(&sub_mesh);
    let [lni, lnj, lnk] = sub_mesh.dims();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 0.05,
    };
    let eos = IdealGas::air();

    // Build points spanning the whole domain, all owned by rank 0 so ranks > 0
    // have 0 local points AND empty `permeability.laws`.
    let mut all_pts = Vec::new();
    let mut all_laws = Vec::new();
    let law_palette = [
        PermeabilityLaw::Constant {
            permeability: 1.2e-7,
            forchheimer: 120.0,
        },
        PermeabilityLaw::KozenyCarman {
            k_ref: 2.0e-7,
            eps_ref: 0.75,
            forchheimer_ref: 90.0,
        },
        PermeabilityLaw::Ergun { diameter: 2.0e-3 },
        PermeabilityLaw::MacDonald { diameter: 2.5e-3 },
        PermeabilityLaw::DaviesFibrous {
            fiber_diameter: 1.5e-4,
            forchheimer_cf: 0.35,
        },
        PermeabilityLaw::Zero,
    ];
    let mut id = 1u64;
    for ix in 0..8 {
        for iy in 0..2 {
            all_pts.push(PeriPoint {
                id,
                pos: [0.05 + 0.1 * ix as f64, 0.12 + 0.16 * iy as f64, 0.21],
                vel: [0.6 * (id as f64 % 3.0), -0.3, 0.2],
                volume: 2.2e-4,
            });
            all_laws.push(law_palette[(id as usize) % law_palette.len()].clone());
            id += 1;
        }
    }

    let local_pts: Vec<PeriPoint> = if rank == 0 {
        all_pts.clone()
    } else {
        Vec::new()
    };
    let serial_perm = PointPermeability::per_point(all_laws.clone());
    let local_perm = if rank == 0 {
        PointPermeability::per_point(all_laws.clone())
    } else {
        // Deliberately empty `laws` on zero-point ranks: must not deadlock or
        // diverge from rank 0's `CellExactPointImplicit` path.
        PointPermeability::uniform(PermeabilityLaw::Zero)
    };

    let mut serial_por = PorosityField::default();
    deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, pcfg);
    wrap_serial_porosity_ghosts(&serial_mesh, &global, &mut serial_por);

    let mut sub_por = PorosityField::default();
    let mut bufs = MpiCouplingBuffers::default();
    deposit_solid_fraction_mpi(
        &sub_mesh,
        &global,
        &local_pts,
        &mut sub_por,
        pcfg,
        comm,
        &mut bufs,
    );
    copy_porosity_with_ghosts(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);
    bufs.sync_permeability(comm, &local_perm);

    let dcfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::CellExactPointImplicit,
    };

    let mut serial_state = populate_analytic_state(&serial_mesh, &global, &serial_por, &eos);
    let mut sub_state = populate_analytic_state(&sub_mesh, &global, &sub_por, &eos);
    let mut serial_forces = Vec::new();
    let serial_totals = assemble_darcy_forchheimer_exchange_with_dt(
        &serial_mesh,
        &mut serial_state,
        &serial_por,
        &eos,
        &all_pts,
        &serial_perm,
        pcfg,
        dcfg,
        2e-5,
        &mut serial_forces,
    );

    let mut mpi_forces = Vec::new();
    let mpi_totals = assemble_darcy_forchheimer_exchange_mpi_with_dt(
        &sub_mesh,
        &global,
        &mut sub_state,
        &sub_por,
        &eos,
        &local_perm,
        pcfg,
        dcfg,
        2e-5,
        comm,
        &mut bufs,
        &mut mpi_forces,
    );

    assert_eq!(mpi_forces.len(), local_pts.len());
    let pair_res = norm3([
        mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
        mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
        mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
    ]) / norm3(mpi_totals.pd_drag_force).max(1e-30);
    assert!(
        pair_res < 1e-13,
        "rank {rank}/{size}: pair momentum residual {pair_res:.3e}"
    );
    let tot_err = norm3([
        mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
        mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
        mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
    ]) / norm3(serial_totals.pd_drag_force).max(1e-30);
    assert!(
        tot_err < 1e-13,
        "rank {rank}/{size}: CellExactPointImplicit heterogeneous per-point law MPI mismatch {tot_err:.3e}"
    );

    if rank == 0 {
        for (k, (fm, fs)) in mpi_forces.iter().zip(serial_forces.iter()).enumerate() {
            let ferr = norm3([
                fm.drag[0] - fs.drag[0],
                fm.drag[1] - fs.drag[1],
                fm.drag[2] - fs.drag[2],
            ]) / norm3(fs.drag).max(1e-12);
            assert!(
                ferr < 1e-12,
                "point {k}: MPI drag force {:?} != serial {:?} (err={ferr:.3e})",
                fm.drag,
                fs.drag
            );
        }
    }

    for k in 0..lnk {
        for j in 0..lnj {
            for i in 0..lni {
                let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_ser = serial_mesh.idx_raw(
                    offset[0] + i + ng,
                    offset[1] + j + ng,
                    offset[2] + k + ng,
                );
                for (name, a, b) in [
                    ("rho_u", sub_state.rhs[c_sub].rho_u, serial_state.rhs[c_ser].rho_u),
                    ("rho_v", sub_state.rhs[c_sub].rho_v, serial_state.rhs[c_ser].rho_v),
                    ("rho_w", sub_state.rhs[c_sub].rho_w, serial_state.rhs[c_ser].rho_w),
                    ("rho_e", sub_state.rhs[c_sub].rho_e, serial_state.rhs[c_ser].rho_e),
                ] {
                    let err = (a - b).abs() / b.abs().max(1.0);
                    assert!(
                        err < 1e-12,
                        "rank {rank}/{size} cell ({i},{j},{k}) rhs.{name} mismatch: mpi={a:.12e} ser={b:.12e}"
                    );
                }
            }
        }
    }
}
