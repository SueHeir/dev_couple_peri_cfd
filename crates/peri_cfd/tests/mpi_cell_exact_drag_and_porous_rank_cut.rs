#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI rank-invariance regression tests for:
//!
//! 1. **Stretched-mesh `DragIntegration::CellExactPointImplicit`** in
//!    `assemble_darcy_forchheimer_exchange_mpi_with_dt`: verifies exact momentum
//!    pair conservation (`< 1e-13`) and cell-by-cell / per-point invariance
//!    against the serial oracle (`< 1e-12`) across `NearestCell`, `Trilinear`,
//!    and `QuadraticBSpline` kernels with heterogeneous per-point permeability
//!    laws and uniform tabulated permeability on a 3-D stretched mesh.
//! 2. **Stretched-mesh 2-D viscous porous shear across MPI rank cuts**:
//!    verifies `VolumeAveragedViscousPlugin` (`FaceEps`, `InterfaceAware`, and
//!    `InterfaceDiffusiveClosure::SUBCELL_DEFAULT` with and without solid-cell
//!    preconditioning) under `HaloTopology::FaceOnly` (default) on a 2-D
//!    stretched mesh with non-zero tangential velocity gradients and spatially
//!    varying porosity straddling both X and Y rank cuts (`state.u <= 1e-11`,
//!    `dt <= 1e-13`).
//! 3. **End-to-end coupled stretched-mesh porous flow** combining MUSCL Euler,
//!    volume-averaged viscous/conductive fluxes, and `CellExactPointImplicit`
//!    Darcy–Forchheimer drag (`QuadraticBSpline`) with a porous region
//!    straddling X and Y rank cuts (`state.u <= 1e-11`, `dt <= 1e-13`,
//!    `F_drag <= 1e-11`).
//! 4. **Stretched-mesh axisymmetric porous viscous flow** (`AxisymPorousPlugin`
//!    with `ThermallyPerfectGas::air()` and `Viscosity::Sutherland`) across X
//!    and Y rank cuts (`state.u <= 1e-11`, `dt <= 1e-13`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 1 cargo test --release -p peri_cfd --features mpi-routing --test mpi_cell_exact_drag_and_porous_rank_cut`
//! `mpirun --oversubscribe -np 2 cargo test --release -p peri_cfd --features mpi-routing --test mpi_cell_exact_drag_and_porous_rank_cut`
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test mpi_cell_exact_drag_and_porous_rank_cut`

use std::f64::consts::{PI, TAU};

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas, Prandtl, ThermallyPerfectGas, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
    ThermallyPerfectGasPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    HaloTopology, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{get_mpi_world, CommBackend, CommResource, MpiCommBackend, SingleProcessComm};
use peri_cfd::prelude::*;

struct SerialCommPlugin;

impl Plugin for SerialCommPlugin {
    fn provides(&self) -> Vec<&str> {
        vec!["comm"]
    }

    fn build(&self, app: &mut App) {
        app.add_resource(CommResource(Box::new(SingleProcessComm::new())));
    }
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

fn rank_pos_row_major(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [
        rank / (d[1] * d[2]),
        (rank / d[2]) % d[1],
        rank % d[2],
    ]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn max_cons_rel_diff(a: ConsVar, b: ConsVar) -> f64 {
    let comps = [
        (a.rho, b.rho),
        (a.rho_u, b.rho_u),
        (a.rho_v, b.rho_v),
        (a.rho_w, b.rho_w),
        (a.rho_e, b.rho_e),
    ];
    comps
        .into_iter()
        .map(|(va, vb)| (va - vb).abs() / vb.abs().max(1.0))
        .fold(0.0_f64, f64::max)
}

fn compare_mpi_vs_serial(
    comm: &CommHandle,
    label: &str,
    mesh_cfg: &UniformMeshConfig,
    mpi_app: &App,
    ser_app: &App,
    state_tol: f64,
    dt_tol: f64,
) {
    let mpi_dt = mpi_app.get_resource_ref::<SolverState>().unwrap().dt;
    let ser_dt = ser_app.get_resource_ref::<SolverState>().unwrap().dt;
    let dt_rel = (mpi_dt - ser_dt).abs() / ser_dt.abs().max(1e-30);
    let global_dt_rel = comm.all_reduce_max(dt_rel);
    assert!(
        global_dt_rel <= dt_tol,
        "rank {}/{}: {label} MPI vs serial dt_rel={global_dt_rel:.3e} > {dt_tol:.1e} \
         (mpi_dt={mpi_dt:.12e}, ser_dt={ser_dt:.12e})",
        comm.rank(),
        comm.size()
    );

    let mpi_mesh = mpi_app.get_resource_ref::<UniformMesh>().unwrap();
    let mpi_reg = mpi_app.get_resource_ref::<FieldRegistry>().unwrap();
    let mpi_st = mpi_reg.expect::<CfdState>("CfdState");

    let ser_mesh = ser_app.get_resource_ref::<UniformMesh>().unwrap();
    let ser_reg = ser_app.get_resource_ref::<FieldRegistry>().unwrap();
    let ser_st = ser_reg.expect::<CfdState>("CfdState");

    let global = GlobalUniformGrid::from_mesh_config(mesh_cfg);
    let offset = global.local_offset(&mpi_mesh);
    let ldims = mpi_mesh.dims();
    let ng = mpi_mesh.n_ghost();
    let ng_ser = ser_mesh.n_ghost();

    let mut local_max_diff = 0.0_f64;
    for k in 0..ldims[2] {
        for j in 0..ldims[1] {
            for i in 0..ldims[0] {
                let gi = offset[0] + i;
                let gj = offset[1] + j;
                let gk = offset[2] + k;
                let c_mpi = mpi_mesh.idx_raw(i + ng, j + ng, k + ng);
                let c_ser = ser_mesh.idx_raw(gi + ng_ser, gj + ng_ser, gk + ng_ser);
                local_max_diff =
                    local_max_diff.max(max_cons_rel_diff(mpi_st.u[c_mpi], ser_st.u[c_ser]));
            }
        }
    }

    let global_max_diff = comm.all_reduce_max(local_max_diff);
    assert!(
        global_max_diff <= state_tol,
        "rank {}/{}: {label} MPI vs serial max_cons_rel_diff={global_max_diff:.3e} > {state_tol:.1e}",
        comm.rank(),
        comm.size()
    );
}

fn copy_serial_porosity_to_sub(
    serial_mesh: &UniformMesh,
    serial_por: &PorosityField,
    sub_mesh: &UniformMesh,
    global: &GlobalUniformGrid,
    sub_por: &mut PorosityField,
) {
    let ng_s = serial_mesh.n_ghost();
    let ng_l = sub_mesh.n_ghost();
    let offset = global.local_offset(sub_mesh);
    let ldims = sub_mesh.dims();
    let gdims = global.dims;
    sub_por.eps.resize(sub_mesh.n_cells_total(), 1.0);
    sub_por.phi.resize(sub_mesh.n_cells_total(), 0.0);
    for kr in 0..(ldims[2] + 2 * ng_l) {
        let gk = ((offset[2] as isize + kr as isize - ng_l as isize).clamp(0, gdims[2] as isize - 1))
            as usize;
        for jr in 0..(ldims[1] + 2 * ng_l) {
            let gj = ((offset[1] as isize + jr as isize - ng_l as isize)
                .clamp(0, gdims[1] as isize - 1)) as usize;
            for ir in 0..(ldims[0] + 2 * ng_l) {
                let gi = ((offset[0] as isize + ir as isize - ng_l as isize)
                    .clamp(0, gdims[0] as isize - 1)) as usize;
                let cs = serial_mesh.idx_raw(gi + ng_s, gj + ng_s, gk + ng_s);
                let cl = sub_mesh.idx_raw(ir, jr, kr);
                sub_por.eps[cl] = serial_por.eps[cs];
                sub_por.phi[cl] = serial_por.phi[cs];
            }
        }
    }
}

fn populate_stretched_state(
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
                let rho = 1.2 + 0.14 * sx * cy;
                let u = 14.0 + 3.2 * cy;
                let v = -2.0 + 1.4 * sx;
                let w = 1.2 + 0.6 * sz;
                let p = 101_325.0 + 2_400.0 * sx + 1_100.0 * cy * sz;
                let pr = PrimVar::new(rho, u, v, w, p, p / (rho * eos.r_gas));
                eos.prim_to_cons(&pr) * porosity.eps[c]
            })
            .collect(),
        u0: vec![ConsVar::ZERO; n_total],
        rhs: (0..n_total)
            .map(|c| {
                let x = mesh.cell_centroid(c);
                let sx = (2.0 * PI * (x[0] - global.bounds_lo[0]) / lx).cos();
                let sy = (2.0 * PI * (x[1] - global.bounds_lo[1]) / ly).sin();
                ConsVar::new(0.15 * sx, 25.0 * sy, -18.0 * sx, 6.0 * sx * sy, 120.0 * sx)
            })
            .collect(),
    }
}

/// Verify `DragIntegration::CellExactPointImplicit` on a 3-D geometrically
/// stretched mesh across 1/2/4 MPI ranks against the serial oracle.
fn verify_stretched_mesh_cell_exact_drag(comm: &MpiCommBackend) {
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let pos = rank_pos_row_major(rank, decomp);

    let z_edges = vec![0.0, 0.002, 0.006, 0.013, 0.025, 0.045, 0.080];
    let cfg_mesh = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: z_edges.len() - 1,
        ng: 2,
        bounds_lo: [0.0, -0.04, 0.0],
        bounds_hi: [0.08, 0.04, 0.08],
        x_edges: None,
        y_edges: None,
        z_edges: Some(z_edges),
    }
    .geometric_x_edges(1.18)
    .geometric_y_edges(1.14);

    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);
    let sub_mesh = UniformMesh::from_config_decomposed(&cfg_mesh, decomp, pos);
    let offset = global.local_offset(&sub_mesh);
    let ldims = sub_mesh.dims();
    let ng = sub_mesh.n_ghost();
    let eos = IdealGas::air();

    // Build points spanning the stretched domain (including fine and coarse cells
    // straddling both X and Y rank cuts).
    let xe = global.edges[0].as_ref().unwrap();
    let ye = global.edges[1].as_ref().unwrap();
    let ze = global.edges[2].as_ref().unwrap();
    let locate = |edges: &[f64], x: f64| -> usize {
        edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(edges.len() - 2)
    };
    let mut all_pts = Vec::new();
    let mut all_laws = Vec::new();
    let law_palette = [
        PermeabilityLaw::Constant {
            permeability: 1.5e-8,
            forchheimer: 140.0,
        },
        PermeabilityLaw::KozenyCarman {
            k_ref: 2.5e-8,
            eps_ref: 0.78,
            forchheimer_ref: 110.0,
        },
        PermeabilityLaw::Ergun { diameter: 1.8e-3 },
        PermeabilityLaw::MacDonald { diameter: 2.2e-3 },
        PermeabilityLaw::DaviesFibrous {
            fiber_diameter: 1.2e-4,
            forchheimer_cf: 0.35,
        },
        PermeabilityLaw::Zero,
    ];
    let mut id = 1u64;
    for k in 0..3usize {
        for j in 0..6usize {
            for i in 0..10usize {
                let fx = ((i as f64 + 0.45) / 10.0).powi(2);
                let fy = (j as f64 + 0.5) / 6.0;
                let fz = (k as f64 + 0.5) / 3.0;
                let x = xe[2] + fx * (xe[global.dims[0] - 2] - xe[2]);
                let y = ye[2] + fy * (ye[global.dims[1] - 2] - ye[2]);
                let z = ze[1] + fz * (ze[global.dims[2] - 1] - ze[1]);
                let ix = locate(xe, x);
                let iy = locate(ye, y);
                let iz = locate(ze, z);
                let v_cell = (xe[ix + 1] - xe[ix]) * (ye[iy + 1] - ye[iy]) * (ze[iz + 1] - ze[iz]);
                all_pts.push(PeriPoint {
                    id,
                    pos: [x, y, z],
                    vel: [0.8 - 0.5 * fx, -0.4 + 0.7 * fy, 0.2 * fz],
                    volume: (0.18 + 0.08 * (id % 3) as f64) * v_cell,
                });
                all_laws.push(law_palette[(id as usize) % law_palette.len()].clone());
                id += 1;
            }
        }
    }

    // Round-robin ownership intentionally mismatched with CFD subdomains.
    let local_indices: Vec<usize> = (0..all_pts.len())
        .filter(|i| (*i as i32) % size == rank)
        .collect();
    let local_pts: Vec<PeriPoint> = local_indices.iter().map(|&i| all_pts[i]).collect();
    let local_laws: Vec<PermeabilityLaw> = local_indices
        .iter()
        .map(|&i| all_laws[i].clone())
        .collect();

    let tab_uniform = PermeabilityLaw::tabulated_with_mode(
        vec![0.05, 0.15, 0.30, 0.50],
        vec![6.0e-8, 1.5e-8, 3.0e-9, 5.0e-10],
        vec![20.0, 90.0, 350.0, 1.5e3],
        TabulatedInterpolation::MonotoneCubicLog,
    );

    let dcfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::CellExactPointImplicit,
    };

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
        deposit_solid_fraction(&serial_mesh, &all_pts, &mut serial_por, pcfg);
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
        copy_serial_porosity_to_sub(&serial_mesh, &serial_por, &sub_mesh, &global, &mut sub_por);

        for (perm_label, serial_perm, local_perm) in [
            (
                "heterogeneous_per_point",
                PointPermeability::per_point(all_laws.clone()),
                PointPermeability::per_point(local_laws.clone()),
            ),
            (
                "uniform_tabulated",
                PointPermeability::uniform(tab_uniform.clone()),
                PointPermeability::uniform(tab_uniform.clone()),
            ),
        ] {
            bufs.sync_permeability(comm, &local_perm);

            let mut serial_state =
                populate_stretched_state(&serial_mesh, &global, &serial_por, &eos);
            let mut sub_state = populate_stretched_state(&sub_mesh, &global, &sub_por, &eos);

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
                3e-5,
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
                3e-5,
                comm,
                &mut bufs,
                &mut mpi_forces,
            );

            let pair_err = norm3([
                mpi_totals.cfd_drag_sink[0] + mpi_totals.pd_drag_force[0],
                mpi_totals.cfd_drag_sink[1] + mpi_totals.pd_drag_force[1],
                mpi_totals.cfd_drag_sink[2] + mpi_totals.pd_drag_force[2],
            ]) / norm3(mpi_totals.pd_drag_force).max(1e-30);
            assert!(
                pair_err < 1e-13,
                "rank {rank}/{size} ({kernel:?}/{perm_label}): pair_err={pair_err:.3e}"
            );

            let tot_err = norm3([
                mpi_totals.pd_drag_force[0] - serial_totals.pd_drag_force[0],
                mpi_totals.pd_drag_force[1] - serial_totals.pd_drag_force[1],
                mpi_totals.pd_drag_force[2] - serial_totals.pd_drag_force[2],
            ]) / norm3(serial_totals.pd_drag_force).max(1e-30);
            assert!(
                tot_err < 1e-12,
                "rank {rank}/{size} ({kernel:?}/{perm_label}): total drag mismatch {tot_err:.3e}"
            );

            assert_eq!(mpi_forces.len(), local_indices.len());
            for (k, &gi) in local_indices.iter().enumerate() {
                let fm = mpi_forces[k];
                let fs = serial_forces[gi];
                let fd_err = norm3([
                    fm.drag[0] - fs.drag[0],
                    fm.drag[1] - fs.drag[1],
                    fm.drag[2] - fs.drag[2],
                ]) / norm3(fs.drag).max(1e-12);
                let fp_err = norm3([
                    fm.pressure_grad[0] - fs.pressure_grad[0],
                    fm.pressure_grad[1] - fs.pressure_grad[1],
                    fm.pressure_grad[2] - fs.pressure_grad[2],
                ]) / norm3(fs.pressure_grad).max(1e-12);
                assert!(
                    fd_err < 1e-12 && fp_err < 1e-12,
                    "rank {rank}/{size} ({kernel:?}/{perm_label}) pt {gi}: fd_err={fd_err:.3e}, fp_err={fp_err:.3e}"
                );
            }

            let mut max_rhs_err = 0.0_f64;
            for k in 0..ldims[2] {
                for j in 0..ldims[1] {
                    for i in 0..ldims[0] {
                        let c_sub = sub_mesh.idx_raw(i + ng, j + ng, k + ng);
                        let c_ser =
                            serial_mesh.idx_raw(offset[0] + i + ng, offset[1] + j + ng, offset[2] + k + ng);
                        max_rhs_err =
                            max_rhs_err.max(max_cons_rel_diff(sub_state.rhs[c_sub], serial_state.rhs[c_ser]));
                    }
                }
            }
            let global_rhs_err = -comm.all_reduce_min_f64(-max_rhs_err);
            assert!(
                global_rhs_err < 1e-12,
                "rank {rank}/{size} ({kernel:?}/{perm_label}): max_rhs_err={global_rhs_err:.3e}"
            );

            // Second call must reuse `out_forces` capacity with zero reallocation
            // and produce identical results.
            let cap_before = mpi_forces.capacity();
            let mut sub_state2 = populate_stretched_state(&sub_mesh, &global, &sub_por, &eos);
            let mpi_totals2 = assemble_darcy_forchheimer_exchange_mpi_with_dt(
                &sub_mesh,
                &global,
                &mut sub_state2,
                &sub_por,
                &eos,
                &local_perm,
                pcfg,
                dcfg,
                3e-5,
                comm,
                &mut bufs,
                &mut mpi_forces,
            );
            assert_eq!(mpi_forces.capacity(), cap_before);
            assert_eq!(mpi_totals2.pd_drag_force, mpi_totals.pd_drag_force);
        }
    }
}

/// Verify 2-D viscous porous shear flow across MPI rank cuts on a geometrically
/// stretched mesh with `HaloTopology::FaceOnly` (default), exercising both
/// partition-invariant ghost coordinates and halo-exchanged velocity gradients
/// & interface geometry.
fn verify_stretched_viscous_porous_2d_shear(comm: &CommHandle) {
    let gas = IdealGas::air();
    let lx = 0.016;
    let ly = 0.012;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, 0.01],
        ..Default::default()
    }
    .geometric_x_edges(1.15)
    .geometric_y_edges(1.12);

    // Smooth curved porous region + 2-D shear velocity field `(u_x(x,y), u_y(x,y))`
    // straddling both X and Y rank cuts.
    let eps_fn = move |x: Vec3| -> f64 {
        let dx = x[0] - 0.0065;
        let dy = x[1] - 0.0050;
        let r = (dx * dx + dy * dy).sqrt();
        if r <= 0.0018 {
            0.25
        } else if r >= 0.0046 {
            1.0
        } else {
            0.25 + 0.75 * (r - 0.0018) / 0.0028
        }
    };

    let init_fn = move |x: Vec3| -> ConsVar {
        let sx = (TAU * x[0] / lx).sin();
        let cx = (TAU * x[0] / lx).cos();
        let sy = (TAU * x[1] / ly).sin();
        let cy = (TAU * x[1] / ly).cos();
        let p = 101_325.0 + 1_800.0 * cx * cy;
        let t = 340.0 + 60.0 * sx * cy;
        let rho = p / (gas.r_gas * t);
        let ux = 18.0 + 7.5 * cy + 3.0 * sx * sy;
        let uy = -4.0 + 5.0 * sx * cy;
        gas.prim_to_cons(&PrimVar::new(rho, ux, uy, 0.0, p, t)) * eps_fn(x)
    };

    let modes: &[(&str, VolumeAveragedViscousConfig)] = &[
        (
            "stretched_2d_shear_face_eps",
            VolumeAveragedViscousConfig::new(ViscousPorosityScaling::FaceEps),
        ),
        (
            "stretched_2d_shear_interface_aware",
            VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware),
        ),
        (
            "stretched_2d_shear_subcell_no_precond",
            VolumeAveragedViscousConfig::with_subcell_closure(
                InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
                false,
            ),
        ),
        (
            "stretched_2d_shear_subcell_precond",
            VolumeAveragedViscousConfig::with_subcell_closure(
                InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
                true,
            ),
        ),
    ];

    for (label, vcfg) in modes {
        let build_app = |use_mpi: bool| -> App {
            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, Periodic);
            bcs.set(BoundarySide::YHi, Periodic);
            bcs.set(BoundarySide::ZLo, SlipWall);
            bcs.set(BoundarySide::ZHi, SlipWall);

            // Deliberately use default `HaloTopology::FaceOnly` to verify
            // rank-cut invariance without requiring `Full26`.
            let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));
            let mut app = App::new();
            if use_mpi {
                app.add_plugins(CommPlugin)
                    .add_plugins(FieldRegistryPlugin)
                    .add_plugins(mesh_plugin);
            } else {
                app.add_plugins(SerialCommPlugin)
                    .add_plugins(FieldRegistryPlugin)
                    .add_plugins(mesh_plugin);
            }

            app.add_plugins(IdealGasPlugin)
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(PorosityPlugin::prescribed(eps_fn))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(IntegratorPlugin::rk3())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.30,
                    fixed_dt: None,
                    viscous: false,
                }))
                .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                    Hllc,
                    IntrinsicLimiter::VanAlbada,
                ))
                .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(vcfg.clone()));
            app.add_resource(VolumeAveragedConfig::default());
            app.add_resource(Viscosity::Constant(2.5e-3));
            app.prepare();
            app
        };

        let mut mpi_app = build_app(true);
        let mut ser_app = build_app(false);
        for _ in 0..8 {
            mpi_app.run();
            ser_app.run();
        }

        compare_mpi_vs_serial(comm, label, &mesh_cfg, &mpi_app, &ser_app, 1e-11, 1e-13);
    }
}

/// End-to-end coupled stretched-mesh porous flow test combining MUSCL Euler,
/// volume-averaged viscous/conductive fluxes, and `CellExactPointImplicit`
/// Darcy–Forchheimer drag (`QuadraticBSpline`) across X and Y rank cuts.
fn verify_stretched_coupled_porous_flow(comm: &CommHandle) {
    let gas = IdealGas::air();
    let lx = 0.08;
    let ly = 0.06;
    let lz = 0.01;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    }
    .geometric_x_edges(1.14)
    .geometric_y_edges(1.12);

    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let xe = global.edges[0].as_ref().unwrap();
    let ye = global.edges[1].as_ref().unwrap();
    let locate = |edges: &[f64], x: f64| -> usize {
        edges
            .partition_point(|&e| e <= x)
            .saturating_sub(1)
            .min(edges.len() - 2)
    };

    // Place a porous block spanning the central region across both X and Y cuts.
    let mut all_pts = Vec::new();
    let mut id = 1u64;
    for iy in 3..9usize {
        for ix in 4..12usize {
            let x = 0.5 * (xe[ix] + xe[ix + 1]);
            let y = 0.5 * (ye[iy] + ye[iy + 1]);
            let v_cell = (xe[ix + 1] - xe[ix]) * (ye[iy + 1] - ye[iy]) * lz;
            let _ = locate(xe, x);
            all_pts.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0, 0.0, 0.0],
                volume: 0.28 * v_cell,
            });
            id += 1;
        }
    }

    let rank = comm.rank();
    let size = comm.size();
    let local_pts: Vec<PeriPoint> = all_pts
        .iter()
        .enumerate()
        .filter(|(i, _)| (*i as i32) % size == rank)
        .map(|(_, &p)| p)
        .collect();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 0.05,
    };
    let dcfg = DragConfig {
        viscosity: 1.85e-5,
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::CellExactPointImplicit,
    };
    let perm = PermeabilityLaw::KozenyCarman {
        k_ref: 4.0e-8,
        eps_ref: 0.72,
        forchheimer_ref: 80.0,
    };

    let init_fn = move |x: Vec3| -> ConsVar {
        let sx = (TAU * x[0] / lx).sin();
        let cy = (TAU * x[1] / ly).cos();
        let p = 101_325.0 + 1_200.0 * (1.0 - x[0] / lx) + 400.0 * cy;
        let t = 320.0 + 40.0 * sx * cy;
        let rho = p / (gas.r_gas * t);
        let ux = 12.0 + 4.0 * cy;
        let uy = 2.0 * sx;
        gas.prim_to_cons(&PrimVar::new(rho, ux, uy, 0.0, p, t))
    };

    let build_app = |use_mpi: bool, pts: Vec<PeriPoint>| -> App {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, SlipWall);
        bcs.set(BoundarySide::XHi, SlipWall);
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone());
        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(mesh_plugin);
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(mesh_plugin);
        }

        app.add_plugins(IdealGasPlugin)
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::pure_gas())
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.30,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Hllc,
                IntrinsicLimiter::VanAlbada,
            ))
            .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
                VolumeAveragedViscousConfig::new(ViscousPorosityScaling::InterfaceAware),
            ))
            .add_plugins(DarcyForchheimerPlugin::uniform(dcfg, perm.clone()));
        app.add_resource(VolumeAveragedConfig::default());
        app.add_resource(pcfg);
        app.add_resource(PeriPointSet { points: pts });
        app.add_resource(DepositionStats::default());
        app.add_resource(Viscosity::Constant(2.0e-3));
        app.add_update_system(deposit_points_system, field_core::MeshScheduleSet::PreHalo);
        app.prepare();

        // Scale initial state by deposited porosity so initial intrinsic state
        // is identical on serial and MPI runs.
        app.run(); // deposits porosity on first PreHalo + advances 1 step
        app
    };

    let mut mpi_app = build_app(true, local_pts);
    let mut ser_app = build_app(false, all_pts);

    for _ in 0..9 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "stretched_coupled_porous_cell_exact_drag",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-13,
    );

    let mpi_f = mpi_app
        .get_resource_ref::<InterphaseForceField>()
        .unwrap()
        .total_pd_drag_force;
    let ser_f = ser_app
        .get_resource_ref::<InterphaseForceField>()
        .unwrap()
        .total_pd_drag_force;
    let f_err = norm3([mpi_f[0] - ser_f[0], mpi_f[1] - ser_f[1], mpi_f[2] - ser_f[2]])
        / norm3(ser_f).max(1e-30);
    let global_f_err = comm.all_reduce_max(f_err);
    assert!(
        global_f_err <= 1e-11,
        "rank {}/{}: stretched coupled porous total drag force mismatch {global_f_err:.3e}",
        comm.rank(),
        comm.size()
    );
}

/// Verify stretched-mesh axisymmetric porous viscous flow (`AxisymPorousPlugin`
/// with `ThermallyPerfectGas::air()` and `Viscosity::Sutherland`) across X and
/// Y rank cuts.
fn verify_stretched_axisym_porous(comm: &CommHandle) {
    let lx = 0.16;
    let r_lo = 0.04;
    let r_hi = 0.16;
    let lr = r_hi - r_lo;
    let mesh_cfg = UniformMeshConfig {
        nx: 16,
        ny: 12,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, r_lo, 0.0],
        bounds_hi: [lx, r_hi, 0.01],
        ..Default::default()
    }
    .geometric_x_edges(1.15)
    .geometric_y_edges(1.12);

    let eps_fn = move |x: Vec3| -> f64 {
        0.72 + 0.18 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos()
    };

    let build_app = |use_mpi: bool| -> App {
        let gas = ThermallyPerfectGas::air();
        let init_fn = move |x: Vec3| -> ConsVar {
            let eps = eps_fn(x);
            let p = 25_000.0;
            let t = 1800.0 + 450.0 * (TAU * x[0] / lx).cos() * (TAU * (x[1] - r_lo) / lr).cos();
            let rho = p / (gas.r_gas() * t);
            let ux = 120.0 + 35.0 * (TAU * x[0] / lx).sin() * (TAU * (x[1] - r_lo) / lr).cos();
            let ur =
                25.0 * (TAU * (x[1] - r_lo) / lr).sin() * (1.0 + 0.25 * (TAU * x[0] / lx).cos());
            gas.prim_to_cons(&PrimVar::new(rho, ux, ur, 0.0, p, t)) * eps
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mesh_plugin = UniformMeshPlugin::new(mesh_cfg.clone())
            .with_halo_topology(HaloTopology::Full26)
            .with_halo_periodicity(HaloPeriodicity::on([true, true, false]));
        let mut app = App::new();
        if use_mpi {
            app.add_plugins(CommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(mesh_plugin);
        } else {
            app.add_plugins(SerialCommPlugin)
                .add_plugins(FieldRegistryPlugin)
                .add_plugins(mesh_plugin);
        }

        app.add_plugins(ThermallyPerfectGasPlugin::air())
            .add_plugins(CfdStatePlugin::new(init_fn))
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.25,
                fixed_dt: None,
                viscous: false,
            }))
            .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
            .add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(
                AxisymViscousConfig::porous(ViscousPorosityScaling::InterfaceAware, 0.25),
            ));
        app.add_resource(Viscosity::Sutherland);
        app.add_resource(Prandtl(0.71));
        app.prepare();
        app
    };

    let mut mpi_app = build_app(true);
    let mut ser_app = build_app(false);
    for _ in 0..6 {
        mpi_app.run();
        ser_app.run();
    }

    compare_mpi_vs_serial(
        comm,
        "stretched_axisym_porous_tp_viscous",
        &mesh_cfg,
        &mpi_app,
        &ser_app,
        1e-11,
        1e-13,
    );
}

#[test]
fn mpi_cell_exact_drag_and_porous_rank_cut_suite() {
    let world = get_mpi_world();
    let backend = MpiCommBackend::new(world);
    let comm = CommHandle::new();

    verify_stretched_mesh_cell_exact_drag(&backend);
    verify_stretched_viscous_porous_2d_shear(&comm);
    verify_stretched_coupled_porous_flow(&comm);
    verify_stretched_axisym_porous(&comm);
    comm.barrier();
    comm.finalize();
}
