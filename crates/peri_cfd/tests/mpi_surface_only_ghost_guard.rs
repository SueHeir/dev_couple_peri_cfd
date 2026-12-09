#![cfg(feature = "mpi-routing")]

//! Ghost-layer guard for surface-only MPI heat exchange.
//!
//! `compute_interphase_heat_exchange_mpi_with_config` with
//! `InterfaceSharpeningConfig { surface_only_heat_exchange: true, .. }` builds
//! an interface mask from each owned solid cell's six face neighbours. On a
//! decomposed mesh the neighbour `i - 1` of the first owned cell is on the next
//! rank and is read from the ghost band, so `ng >= 1` is required. With
//! `ng == 0` the index wraps; in a release build it silently reads a wrong
//! cell. These tests trigger every layer of the guard with 0 ghost layers:
//!
//! 1. `check_surface_only_heat_ghost_layers` (the documented build-time error)
//!    rejects `ng == 0` only when surface-only exchange is active.
//! 2. `couple_peri_cfd_multirate` with the all-stages MPI heat exchange panics
//!    with that error at build time, in every build profile.
//! 3. The function-level `debug_assert!` fires on a decomposed `ng == 0`
//!    subdomain (debug builds only; the assertion is compiled out in release)
//!    and stays silent on an undecomposed `ng == 0` mesh, where no face
//!    neighbour leaves the local array.
//!
//! None of these tests initialises MPI (they use `SingleProcessComm` or panic
//! before any communication), so they run under plain `cargo test` as well as
//! `mpirun -np 1`.

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_app::prelude::*;
use grass_mpi::SingleProcessComm;
use peri_cfd::prelude::*;

fn mesh_cfg(ng: usize) -> UniformMeshConfig {
    UniformMeshConfig {
        nx: 8,
        ny: 4,
        nz: 2,
        ng,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.5, 0.25],
        ..Default::default()
    }
}

fn cfd_app(ng: usize, sharpening: Option<InterfaceSharpeningConfig>) -> App {
    let mut app = App::new();
    app.add_resource(mesh_cfg(ng));
    if let Some(s) = sharpening {
        app.add_resource(s);
    }
    app
}

fn correlation() -> HeatTransferCorrelation {
    HeatTransferCorrelation::WakaoKaguei {
        d_p: 1.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    }
}

#[test]
fn build_check_rejects_zero_ghost_layers_only_for_surface_only_exchange() {
    let err = check_surface_only_heat_ghost_layers(&cfd_app(
        0,
        Some(InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE),
    ))
    .expect_err("ng = 0 with surface-only exchange must be rejected");
    assert_eq!(err, SurfaceOnlyGhostLayerError { n_ghost: 0 });
    let msg = err.to_string();
    assert!(msg.contains("at least 1 ghost layer"), "{msg}");
    assert!(msg.contains("n_ghost = 0"), "{msg}");

    // Not surface-only, or sharpening off, or ghosts present: accepted.
    for (ng, sharp) in [
        (0, None),
        (0, Some(InterfaceSharpeningConfig::DISABLED)),
        (0, Some(InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT)),
        (
            0,
            Some(InterfaceSharpeningConfig {
                phi_threshold: 0.0,
                surface_only_heat_exchange: true,
            }),
        ),
        (1, Some(InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE)),
        (2, Some(InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE)),
    ] {
        assert_eq!(
            check_surface_only_heat_ghost_layers(&cfd_app(ng, sharp)),
            Ok(()),
            "ng={ng} sharpening={sharp:?}"
        );
    }

    // No mesh resource registered yet: nothing to check.
    let mut bare = App::new();
    bare.add_resource(InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE);
    assert_eq!(check_surface_only_heat_ghost_layers(&bare), Ok(()));
}

#[test]
#[should_panic(expected = "couple_peri_cfd_multirate: surface-only MPI heat exchange needs at least 1 ghost layer")]
fn multirate_builder_panics_on_zero_ghost_layers_with_surface_only_exchange() {
    let spec = MultirateExchangeSpec {
        porosity: PorosityConfig {
            kernel: DepositionKernel::QuadraticBSpline,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        },
        drag: None,
        heat: Some(correlation()),
        point_implicit_ltne: true,
        mass_source: false,
    };
    let cfd = cfd_app(0, Some(InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE));
    let _ = couple_peri_cfd_multirate(App::new(), cfd, spec, None, QuasiSteadyConfig::default());
}

/// Run the sharpened heat exchange on `mesh` (a subdomain of `cfg`) with
/// `SingleProcessComm`.
fn run_heat(cfg: &UniformMeshConfig, mesh: &UniformMesh) {
    let global = GlobalUniformGrid::from_mesh_config(cfg);
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let eos = IdealGas::air();
    let n = mesh.n_cells_total();
    let mut por = PorosityField::default();
    por.eps.resize(n, 1.0);
    por.phi.resize(n, 0.0);
    for c in 0..n {
        let e = if mesh.cell_centroid(c)[0] < 0.55 { 0.3 } else { 0.9 };
        por.eps[c] = e;
        por.phi[c] = 1.0 - e;
    }
    let state = CfdState {
        u: (0..n)
            .map(|c| {
                let p = 101_325.0;
                let t = 400.0;
                eos.prim_to_cons(&PrimVar::new(p / (eos.r_gas * t), 1.0, 0.0, 0.0, p, t))
                    * por.eps[c]
            })
            .collect(),
        u0: Vec::new(),
        rhs: Vec::new(),
    };
    let lo = mesh.cell_centroid(mesh.idx_raw(mesh.n_ghost(), mesh.n_ghost(), mesh.n_ghost()));
    let pts = vec![PeriPoint {
        id: 1,
        pos: [lo[0], 0.2, 0.1],
        vel: [0.0; 3],
        volume: 1e-4,
    }];
    let th = PeriPointThermal {
        point_indices: vec![0],
        temps: vec![300.0],
    };
    let comm = SingleProcessComm::new();
    let mut bufs = MpiCouplingBuffers::default();
    bufs.set_global_grid(global.clone());
    bufs.configure_subdomain(mesh, &global, pcfg);
    bufs.sync_points(&comm, &pts);
    bufs.sync_thermal(&comm, &th);
    let mut heat = InterphaseHeatTransfer::default();
    let mut src = CfdEnergySourceField::default();
    compute_interphase_heat_exchange_mpi_with_config(
        mesh,
        &global,
        &state,
        &por,
        &eos,
        pcfg,
        &correlation(),
        InterfaceSharpeningConfig::CONJUGATE_IMPERMEABLE,
        &comm,
        &mut bufs,
        &mut heat,
        &mut src,
    );
}

/// Undecomposed `ng = 0` mesh: every face neighbour the mask reads is inside
/// the local array, so the guard must not fire (and the call completes).
#[test]
fn function_guard_accepts_undecomposed_zero_ghost_mesh() {
    let cfg = mesh_cfg(0);
    run_heat(&cfg, &UniformMesh::from_config(&cfg));
}

/// Decomposed `ng = 0` subdomain (the upper half of a 2x1x1 split, global
/// offset 4 in x): the first owned cell's `i - 1` neighbour is on the other
/// rank and there is no ghost band to hold it.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "surface-only MPI heat exchange needs at least 1 ghost layer")]
fn function_guard_debug_asserts_on_decomposed_zero_ghost_subdomain() {
    let cfg = mesh_cfg(0);
    let sub = UniformMesh::from_config_decomposed(&cfg, [2, 1, 1], [1, 0, 0]);
    run_heat(&cfg, &sub);
}
