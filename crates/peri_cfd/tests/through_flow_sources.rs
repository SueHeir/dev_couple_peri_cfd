//! Through-flow balance on a prescribed Darcy channel, without evolving the profile.

mod common;

use cfd_eos::{Eos, IdealGas};
use cfd_solver::{CfdStatePlugin, IdealGasPlugin};
use cfd_state::PrimVar;
use common::mpi_test_guard;
use field_core::{
    FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig,
    Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn channel(with_source: bool) -> QuasiSteadyReport {
    let mesh = UniformMeshConfig {
        nx: 32,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ..Default::default()
    };
    let grid = GlobalUniformGrid::from_mesh_config(&mesh);
    let profile = |x: Vec3| {
        // Unit density and area, epsilon = 1/2, dp/dx = -100 q.
        let t = (x[0] - 0.125).clamp(0.0, 0.125);
        let q = 1.0 + 8.0 * t;
        let p = 101325.0 - 100.0 * (x[0] + 4.0 * t * t + (x[0] - 0.25).max(0.0));
        IdealGas::air().prim_to_cons(&PrimVar::new(1.0, 2.0 * q, 0.0, 0.0, p, p / R_GAS)) * 0.5
    };
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh })
        .add_plugins(CfdStatePlugin::new(profile))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(|_| 0.5))
        .add_resource(QuasiSteadyPhysicalConvergence::through_flow(
            OpenChannelCvSpec::x_span(2, 12),
        ));
    app.prepare();
    let src = {
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        reg.expect_mut::<PorosityField>("PorosityField")
            .eps
            .fill(0.5);
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let start = grid.local_offset(&mesh)[0];
        let ng = mesh.n_ghost();
        let mut src = PointMassEnergySourceField::with_capacity(mesh.n_cells_total());
        for i in 0..mesh.dims()[0] {
            let c = mesh.idx_raw(i + ng, ng, ng);
            src.s_rho[c] = match start + i {
                4..8 => 8.0, // Four cells of volume 1/32 release 1 kg/s.
                12 => 32.0,  // Excluded downstream plane.
                _ => 0.0,
            };
            src.total_mdot_kg_s += src.s_rho[c] * mesh.cell_volume(c);
        }
        src
    };
    if with_source && src.total_mdot_kg_s != 0.0 {
        #[cfg(feature = "mpi-routing")]
        println!("source-field present");
        app.add_resource(src);
    }
    let cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::QuasiSteady,
        max_substeps: 4,
        min_substeps: 1,
        check_interval: 1,
        consecutive_checks: 1,
        ..Default::default()
    };
    advance_porous_flow_quasi_steady(&mut app, 0.1, &cfg)
}

#[cfg(not(feature = "mpi-routing"))]
#[test]
fn source_free_flux_mismatch_is_bitwise_exact() {
    let _mpi = mpi_test_guard();
    let report = channel(false);
    assert_eq!(report.mass_flux_rel_imbalance.to_bits(), 0.5_f64.to_bits());
    assert!(!report.converged);
}

fn check_balance() {
    let report = channel(true);
    assert_eq!(report.mass_flux_rel_imbalance, 0.0, "{report:?}");
    assert!(report.converged, "{report:?}");
}

#[cfg(not(feature = "mpi-routing"))]
#[test]
fn uniform_darcy_source_balances_outflow() {
    let _mpi = mpi_test_guard();
    check_balance();
}

#[cfg(feature = "mpi-routing")]
#[test]
fn through_flow_rank_agreement() {
    let _mpi = mpi_test_guard();
    use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
    use std::process::Command;
    const CHILD: &str = "THROUGH_FLOW_MPI_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let comm = MpiCommBackend::new(get_mpi_world());
        // The test harness may leave its own line open.
        println!("\nrank-test size={}", comm.size());
        check_balance();
        grass_mpi::finalize_mpi();
        return;
    }
    for n in [1, 2, 4] {
        let out = Command::new("mpirun")
            .args(["--timeout", "60", "--oversubscribe", "-np", &n.to_string()])
            .arg(std::env::current_exe().unwrap())
            .args(["--nocapture", "--exact", "through_flow_rank_agreement"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let source_ranks = stdout.matches("source-field present").count();
        print!("{stdout}");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(source_ranks > 0 && (n == 1 || source_ranks < n));
        assert_eq!(
            stdout
                .lines()
                .filter(|s| *s == format!("rank-test size={n}"))
                .count(),
            n
        );
    }
}
