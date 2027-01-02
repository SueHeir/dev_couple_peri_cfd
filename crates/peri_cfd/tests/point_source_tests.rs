//! Unit and integration tests for conservative point-to-cell mass and energy
//! source injection (`peri_cfd::point_source`).

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn make_mesh(nx: usize, ny: usize, nz: usize, lo: Vec3, hi: Vec3) -> UniformMesh {
    UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: lo,
        bounds_hi: hi,
        ..Default::default()
    })
}

fn manual_cell_integrals(mesh: &UniformMesh, src: &PointMassEnergySourceField) -> (f64, f64) {
    let mut m_sum = 0.0;
    let mut e_sum = 0.0;
    for c in 0..mesh.n_cells_total() {
        if mesh.is_local_cell(c) {
            let vc = mesh.cell_volume(c);
            m_sum += src.s_rho[c] * vc;
            e_sum += src.s_e[c] * vc;
        }
    }
    (m_sum, e_sum)
}

fn assert_ghost_cells_zero(mesh: &UniformMesh, src: &PointMassEnergySourceField) {
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            assert_eq!(src.s_rho[c], 0.0, "ghost cell {c} has non-zero s_rho");
            assert_eq!(src.s_e[c], 0.0, "ghost cell {c} has non-zero s_e");
        }
    }
}

#[test]
fn discrete_conservation_interior_and_boundary_adjacent_non_periodic() {
    let _mpi = mpi_test_guard();
    let lo = [0.1, -0.2, 0.0];
    let hi = [0.9, 0.7, 0.4];
    let mesh = make_mesh(8, 6, 4, lo, hi);

    // Points spanning interior cells, cell faces, corners, boundary-adjacent
    // cells on all 6 faces, exact domain boundaries, and slightly outside bounds.
    let coords: &[Vec3] = &[
        [0.50, 0.25, 0.20],  // interior
        [0.32, 0.11, 0.17],  // off-center interior
        [0.105, 0.25, 0.20], // XLo boundary-adjacent
        [0.895, 0.25, 0.20], // XHi boundary-adjacent
        [0.50, -0.195, 0.20],// YLo boundary-adjacent
        [0.50, 0.695, 0.20], // YHi boundary-adjacent
        [0.50, 0.25, 0.002], // ZLo boundary-adjacent
        [0.50, 0.25, 0.398], // ZHi boundary-adjacent
        [0.10, -0.20, 0.00], // exact lower corner
        [0.90, 0.70, 0.40],  // exact upper corner
        [0.08, -0.25, -0.02],// outside lower bounds (clamped conservatively)
        [0.95, 0.75, 0.45],  // outside upper bounds (clamped conservatively)
    ];

    let mdot_pts = [
        1.25e-3, 2.40e-3, 0.85e-3, 1.10e-3, 0.60e-3, 1.75e-3, 0.90e-3, 1.30e-3, 0.45e-3, 0.70e-3,
        0.0, 0.55e-3,
    ];
    let e_inj_pts = [
        4.2e5, 6.1e5, 3.8e5, 5.5e5, 4.9e5, 7.2e5, 3.3e5, 6.8e5, 5.0e5, 4.4e5, 9.9e5, 5.7e5,
    ];

    let points: Vec<PeriPoint> = coords
        .iter()
        .enumerate()
        .map(|(i, &pos)| PeriPoint {
            id: i as u64,
            pos,
            vel: [0.0; 3],
            volume: 1e-6,
        })
        .collect();

    let expected_mdot: f64 = mdot_pts.iter().sum();
    let expected_edot: f64 = mdot_pts
        .iter()
        .zip(e_inj_pts.iter())
        .map(|(m, e)| m * e)
        .sum();

    for kernel in [DepositionKernel::Trilinear, DepositionKernel::NearestCell] {
        let cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        let mut src = PointMassEnergySourceField::default();
        deposit_point_mass_energy_sources(&mesh, &points, &mdot_pts, &e_inj_pts, cfg, &mut src);

        assert_ghost_cells_zero(&mesh, &src);

        let rel_m_total = (src.total_mdot_kg_s - expected_mdot).abs() / expected_mdot.abs();
        let rel_e_total = (src.total_e_watts - expected_edot).abs() / expected_edot.abs();
        assert!(
            rel_m_total < 1e-14,
            "kernel={kernel:?} total_mdot rel error {rel_m_total:.3e} >= 1e-14"
        );
        assert!(
            rel_e_total < 1e-14,
            "kernel={kernel:?} total_e rel error {rel_e_total:.3e} >= 1e-14"
        );

        let (m_manual, e_manual) = manual_cell_integrals(&mesh, &src);
        let rel_m_manual = (m_manual - expected_mdot).abs() / expected_mdot.abs();
        let rel_e_manual = (e_manual - expected_edot).abs() / expected_edot.abs();
        assert!(
            rel_m_manual < 1e-14,
            "kernel={kernel:?} manual mass integral rel error {rel_m_manual:.3e} >= 1e-14"
        );
        assert!(
            rel_e_manual < 1e-14,
            "kernel={kernel:?} manual energy integral rel error {rel_e_manual:.3e} >= 1e-14"
        );
    }
}

#[test]
fn discrete_conservation_periodic_wrapping() {
    let _mpi = mpi_test_guard();
    let mesh = make_mesh(8, 4, 4, [0.0, 0.0, 0.0], [1.0, 0.5, 0.5]);

    // Points on periodic seams, near periodic boundaries, and interior.
    let points = vec![
        PeriPoint {
            id: 0,
            pos: [0.0, 0.25, 0.25],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        PeriPoint {
            id: 1,
            pos: [0.999, 0.001, 0.499],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        PeriPoint {
            id: 2,
            pos: [0.37, 0.19, 0.31],
            vel: [0.0; 3],
            volume: 1e-6,
        },
    ];
    let mdot_pts = [2.0e-3, 1.5e-3, 0.75e-3];
    let e_inj_pts = [5.0e5, 3.5e5, 8.0e5];
    let expected_mdot: f64 = mdot_pts.iter().sum();
    let expected_edot: f64 = mdot_pts
        .iter()
        .zip(e_inj_pts.iter())
        .map(|(m, e)| m * e)
        .sum();

    for wrap in [BoundaryWrap::ALL, BoundaryWrap::PERIODIC_X] {
        for kernel in [DepositionKernel::Trilinear, DepositionKernel::NearestCell] {
            let cfg = PorosityConfig {
                kernel,
                wrap,
                eps_min: 1e-6,
            };
            let mut src = PointMassEnergySourceField::default();
            deposit_point_mass_energy_sources(&mesh, &points, &mdot_pts, &e_inj_pts, cfg, &mut src);

            assert_ghost_cells_zero(&mesh, &src);
            let rel_m = (src.total_mdot_kg_s - expected_mdot).abs() / expected_mdot.abs();
            let rel_e = (src.total_e_watts - expected_edot).abs() / expected_edot.abs();
            assert!(
                rel_m < 1e-14,
                "wrap={wrap:?} kernel={kernel:?} mass rel error {rel_m:.3e}"
            );
            assert!(
                rel_e < 1e-14,
                "wrap={wrap:?} kernel={kernel:?} energy rel error {rel_e:.3e}"
            );
        }
    }

    // Verify a single point sitting exactly on the periodic x-seam splits
    // equally between i = 0 and i = nx - 1 under Trilinear + PERIODIC_X.
    let seam_pt = [PeriPoint {
        id: 0,
        pos: [0.0, 0.0625, 0.0625], // cell centers in y=0, z=0, exact x-seam
        vel: [0.0; 3],
        volume: 1e-6,
    }];
    let mdot = [4.0e-3];
    let e_inj = [2.5e5];
    let mut src = PointMassEnergySourceField::default();
    deposit_point_mass_energy_sources(
        &mesh,
        &seam_pt,
        &mdot,
        &e_inj,
        PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap::PERIODIC_X,
            eps_min: 1e-6,
        },
        &mut src,
    );

    let ng = mesh.n_ghost();
    let nx = mesh.dims()[0];
    let c0 = mesh.idx_raw(ng, ng, ng);
    let c_last = mesh.idx_raw(nx - 1 + ng, ng, ng);
    let m0 = src.s_rho[c0] * mesh.cell_volume(c0);
    let m_last = src.s_rho[c_last] * mesh.cell_volume(c_last);
    assert!((m0 - 0.5 * mdot[0]).abs() < 1e-15);
    assert!((m_last - 0.5 * mdot[0]).abs() < 1e-15);
}

#[test]
fn direct_rate_deposition_supports_independent_mass_and_energy_rates() {
    let _mpi = mpi_test_guard();
    let mesh = make_mesh(6, 4, 2, [0.0, 0.0, 0.0], [0.6, 0.4, 0.2]);
    let points = vec![
        // Pure energy source (mdot == 0, edot != 0) near XLo boundary
        PeriPoint {
            id: 0,
            pos: [0.01, 0.2, 0.1],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        // Pure mass source (mdot != 0, edot == 0) in interior
        PeriPoint {
            id: 1,
            pos: [0.31, 0.21, 0.09],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        // Mixed positive mass + negative energy sink near XHi boundary
        PeriPoint {
            id: 2,
            pos: [0.59, 0.39, 0.19],
            vel: [0.0; 3],
            volume: 1e-6,
        },
    ];
    let mdot_pts = [0.0, 3.0e-3, 1.2e-3];
    let edot_pts = [125.0, 0.0, -45.0];

    let mut src = PointMassEnergySourceField::default();
    deposit_point_mass_energy_rates(
        &mesh,
        &points,
        &mdot_pts,
        &edot_pts,
        PorosityConfig::default(),
        &mut src,
    );

    let expected_m: f64 = mdot_pts.iter().sum();
    let expected_e: f64 = edot_pts.iter().sum();
    assert!((src.total_mdot_kg_s - expected_m).abs() / expected_m.abs() < 1e-14);
    assert!((src.total_e_watts - expected_e).abs() / expected_e.abs() < 1e-14);
    assert_ghost_cells_zero(&mesh, &src);
}

#[test]
fn repeated_deposition_is_allocation_free_and_clears_stale_values() {
    let _mpi = mpi_test_guard();
    let mesh = make_mesh(6, 4, 4, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    let cfg = PorosityConfig::default();

    let mut src = PointMassEnergySourceField::with_capacity(mesh.n_cells_total());
    let ptr_rho = src.s_rho.as_ptr();
    let cap_rho = src.s_rho.capacity();
    let ptr_e = src.s_e.as_ptr();
    let cap_e = src.s_e.capacity();

    assert_eq!(src.len(), mesh.n_cells_total());
    assert!(!src.is_empty());

    let positions: &[Vec3] = &[
        [0.50, 0.50, 0.50],
        [0.01, 0.01, 0.01],
        [0.99, 0.99, 0.99],
        [0.25, 0.75, 0.15],
    ];

    for (step, &pos) in positions.iter().enumerate() {
        let pts = [PeriPoint {
            id: step as u64,
            pos,
            vel: [0.0; 3],
            volume: 1e-6,
        }];
        let mdot = [(step + 1) as f64 * 1e-3];
        let e_inj = [3.0e5 + step as f64 * 1.0e5];

        deposit_point_mass_energy_sources(&mesh, &pts, &mdot, &e_inj, cfg, &mut src);

        // Zero heap reallocations across repeated passes.
        assert_eq!(src.s_rho.as_ptr(), ptr_rho);
        assert_eq!(src.s_rho.capacity(), cap_rho);
        assert_eq!(src.s_e.as_ptr(), ptr_e);
        assert_eq!(src.s_e.capacity(), cap_e);

        let expected_m = mdot[0];
        let expected_e = mdot[0] * e_inj[0];
        assert!((src.total_mdot_kg_s - expected_m).abs() / expected_m < 1e-14);
        assert!((src.total_e_watts - expected_e).abs() / expected_e < 1e-14);
    }

    // Empty point slice must completely clear all previously populated cells.
    deposit_point_mass_energy_sources(&mesh, &[], &[], &[], cfg, &mut src);
    assert_eq!(src.s_rho.as_ptr(), ptr_rho);
    assert_eq!(src.s_e.as_ptr(), ptr_e);
    assert_eq!(src.total_mdot_kg_s, 0.0);
    assert_eq!(src.total_e_watts, 0.0);
    assert!(src.s_rho.iter().all(|&v| v == 0.0));
    assert!(src.s_e.iter().all(|&v| v == 0.0));
}

fn run_rk3_conservation_case(periodic: bool, kernel: DepositionKernel) {
    let p0 = 101_325.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let eps0 = 0.85;
    let dt = 2.0e-5;
    let n_steps = 5usize;

    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 4,
        nz: 2,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.4, 0.2],
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    let all_sides = [
        BoundarySide::XLo,
        BoundarySide::XHi,
        BoundarySide::YLo,
        BoundarySide::YHi,
        BoundarySide::ZLo,
        BoundarySide::ZHi,
    ];
    for side in all_sides {
        if periodic {
            bcs.set(side, Periodic);
        } else {
            bcs.set(side, SlipWall);
        }
    }

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0)) * eps0
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps0))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(PointMassEnergySourcePlugin::<UniformMesh>::new());

    app.prepare();

    // Points in interior and boundary-adjacent cells on multiple faces.
    let points = vec![
        PeriPoint {
            id: 0,
            pos: [0.40, 0.20, 0.10],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        PeriPoint {
            id: 1,
            pos: [0.005, 0.20, 0.10],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        PeriPoint {
            id: 2,
            pos: [0.795, 0.395, 0.195],
            vel: [0.0; 3],
            volume: 1e-6,
        },
        PeriPoint {
            id: 3,
            pos: [0.22, 0.005, 0.005],
            vel: [0.0; 3],
            volume: 1e-6,
        },
    ];
    let mdot_pts = [1.5e-2, 0.9e-2, 1.1e-2, 0.7e-2];
    let e_inj_pts = [5.2e5, 4.1e5, 6.4e5, 3.8e5];

    let por_cfg = PorosityConfig {
        kernel,
        wrap: if periodic {
            BoundaryWrap::ALL
        } else {
            BoundaryWrap::NONE
        },
        eps_min: 1e-6,
    };

    // Populate the plugin-registered PointMassEnergySourceField.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().expect("UniformMesh");
        let cell = app
            .resource_cell(std::any::TypeId::of::<PointMassEnergySourceField>())
            .expect("PointMassEnergySourceField");
        let mut guard = cell.borrow_mut();
        let src = guard
            .downcast_mut::<PointMassEnergySourceField>()
            .expect("PointMassEnergySourceField downcast");
        deposit_point_mass_energy_sources(&mesh, &points, &mdot_pts, &e_inj_pts, por_cfg, src);
    }

    let (m_init, e_init) = {
        let mesh = app.get_resource_ref::<UniformMesh>().expect("UniformMesh");
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry");
        let state = reg.expect::<CfdState>("CfdState");
        (total_gas_mass(&*mesh, &state), total_gas_energy(&*mesh, &state))
    };

    // Advance n_steps full Shu-Osher TVD-RK3 steps (3 sub-ticks per step).
    for _ in 0..(n_steps * 3) {
        app.run();
    }

    let (m_final, e_final) = {
        let mesh = app.get_resource_ref::<UniformMesh>().expect("UniformMesh");
        let reg = app
            .get_resource_ref::<FieldRegistry>()
            .expect("FieldRegistry");
        let state = reg.expect::<CfdState>("CfdState");
        (total_gas_mass(&*mesh, &state), total_gas_energy(&*mesh, &state))
    };

    let expected_dm = (n_steps as f64) * dt * mdot_pts.iter().sum::<f64>();
    let expected_de = (n_steps as f64)
        * dt
        * mdot_pts
            .iter()
            .zip(e_inj_pts.iter())
            .map(|(m, e)| m * e)
            .sum::<f64>();

    let dm = m_final - m_init;
    let de = e_final - e_init;

    // Normalize against total system mass/energy (since m_final - m_init
    // subtracts two O(M_init) quantities, round-off scales with M_init / E_init).
    let rel_m_err = (dm - expected_dm).abs() / m_init.abs().max(expected_dm.abs());
    let rel_e_err = (de - expected_de).abs() / e_init.abs().max(expected_de.abs());
    let rel_dm_err = (dm - expected_dm).abs() / expected_dm.abs();
    let rel_de_err = (de - expected_de).abs() / expected_de.abs();

    assert!(
        rel_m_err < 1e-14 && rel_dm_err < 1e-11,
        "periodic={periodic} kernel={kernel:?}: dm={dm:.12e} expected={expected_dm:.12e} (rel_sys={rel_m_err:.3e}, rel_inc={rel_dm_err:.3e})"
    );
    assert!(
        rel_e_err < 1e-14 && rel_de_err < 1e-11,
        "periodic={periodic} kernel={kernel:?}: de={de:.12e} expected={expected_de:.12e} (rel_sys={rel_e_err:.3e}, rel_inc={rel_de_err:.3e})"
    );
}

#[test]
fn plugin_rk3_mass_and_energy_conservation_periodic_domain() {
    let _mpi = mpi_test_guard();
    run_rk3_conservation_case(true, DepositionKernel::Trilinear);
    run_rk3_conservation_case(true, DepositionKernel::NearestCell);
}

#[test]
fn plugin_rk3_mass_and_energy_conservation_closed_box_boundary_adjacent() {
    let _mpi = mpi_test_guard();
    run_rk3_conservation_case(false, DepositionKernel::Trilinear);
    run_rk3_conservation_case(false, DepositionKernel::NearestCell);
}

#[test]
#[should_panic(expected = "points and mdot_pts must have equal length")]
fn deposit_sources_rejects_mismatched_mdot_len() {
    let _mpi = mpi_test_guard();
    let mesh = make_mesh(4, 2, 2, [0.0; 3], [1.0; 3]);
    let mut src = PointMassEnergySourceField::default();
    deposit_point_mass_energy_sources(
        &mesh,
        &[PeriPoint::default()],
        &[],
        &[1.0],
        PorosityConfig::default(),
        &mut src,
    );
}

#[test]
#[should_panic(expected = "points and edot_pts must have equal length")]
fn deposit_rates_rejects_mismatched_edot_len() {
    let _mpi = mpi_test_guard();
    let mesh = make_mesh(4, 2, 2, [0.0; 3], [1.0; 3]);
    let mut src = PointMassEnergySourceField::default();
    deposit_point_mass_energy_rates(
        &mesh,
        &[PeriPoint::default()],
        &[1.0],
        &[],
        PorosityConfig::default(),
        &mut src,
    );
}

/// Rates and mass fractions that cannot be right are refused where they are given.
#[test]
fn impossible_source_input_is_refused() {
    let _mpi = mpi_test_guard();
    let refused = |fill: fn(&mut PointMassEnergySourceField)| {
        let run = std::panic::catch_unwind(|| fill(&mut PointMassEnergySourceField::with_capacity(4)));
        run.err().and_then(|p| p.downcast_ref::<String>().cloned()).unwrap_or_default()
    };
    let fractions: [fn(&mut PointMassEnergySourceField); 4] = [
        |field| field.set_composition(&[1.5, -0.5]),
        |field| field.set_composition(&[0.5, 0.4]),
        |field| field.set_composition(&[0.5, 0.5 + 1e-9]),
        |field| field.set_composition(&[f64::NAN, 1.0]),
    ];
    for fill in fractions {
        let message = refused(fill);
        assert!(message.contains("between 0 and 1 and sum to 1"), "{message:?}");
    }
    let rates: [fn(&mut PointMassEnergySourceField); 4] = [
        |field| field.add_gas(1, &[1.0, f64::NAN], 0.0),
        |field| field.add_gas(1, &[1.0, 2.0], f64::INFINITY),
        |field| field.add_reaction_gas(1, f64::NAN, 0.0),
        |field| field.add_reaction_gas(1, 1.0, f64::NAN),
    ];
    for fill in rates {
        let message = refused(fill);
        assert!(message.contains("needs finite rates in cell 1"), "{message:?}");
    }
    let message = refused(|field| {
        field.add_gas(1, &[1.0, 2.0], 0.0);
        field.add_gas(1, &[1.0, 2.0, 3.0], 0.0);
    });
    assert!(message.contains("number of species"), "{message:?}");
    let mut field = PointMassEnergySourceField::with_capacity(4);
    field.add_gas(1, &[1.0, -3.0], 5.0);
    field.set_composition(&[1.0 / 3.0, 2.0 / 3.0]);
    assert_eq!((field.s_rho[1], field.s_e[1]), (-2.0, 5.0));
}
