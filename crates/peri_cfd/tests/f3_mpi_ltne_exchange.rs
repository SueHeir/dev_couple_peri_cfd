#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for two-temperature (LTNE) peridynamic
//! ↔ compressible CFD thermal coupling (`PeriThermalPlugin` + `peri_cfd::heat`
//! + `mpi-routing`).
//!
//! Exercises two complementary 2-D scenarios across both `Trilinear` (B1) and
//! `QuadraticBSpline` (B2) deposition kernels on `1×1×1`, `2×1×1`, and `2×2×1`
//! decompositions:
//!
//! 1. **Closed periodic 2-D LTNE conduction + compressible porous Euler**:
//!    - Verifies exact discrete interphase heat-exchange pair symmetry
//!      (`|Σ_p Q̇_{gs,p} + Σ_c V_c S_{E,c}| / |Σ_p Q̇_{gs,p}| < 1e-13`) on every
//!      step.
//!    - Verifies closed-domain global total energy conservation
//!      (`|E_tot(n) - E_tot(0)| / |E_tot(0)| < 1e-12`) with active 2-D nonlocal
//!      `PeriThermalPlugin` conduction, `WakaoKaguei` heat transfer, and
//!      volume-averaged MUSCL (`Hllc` + `VanAlbada` + TVD-RK3).
//!    - Verifies exact cell-by-cell CFD conserved state and point-by-point
//!      solid temperature decomposition invariance against a 1-rank serial
//!      oracle (`build_peri_thermal_subapp` + `SingleProcessComm`).
//!
//! 2. **Open 2-D throughflow LTNE porous slab with `FixedLayerMode::Mirror`
//!    and intentionally misaligned SOIL vs. CFD `x` rank cuts**:
//!    - Exercises live SOIL MPI ghost exchange for odd-reflected mirror collar
//!      points, fictitious-layer filtering in `export_peri_points_thermal`,
//!      cross-rank `mpi-routing` heat exchange, and `BackPlaneFlux` sampling.
//!    - Verifies exact interphase pair symmetry (`< 1e-13`), transverse
//!      `y`-uniformity across the `2×2×1` rank cut (`< 1e-12`), and cell/point/
//!      back-flux invariance against a 1-rank serial oracle (`< 1e-11`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test -p peri_cfd --features mpi-routing --test f3_mpi_ltne_exchange`

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{
    BoundarySide, CommPlugin, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin,
    HaloPeriodicity, StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::Res;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::boundary::{FixedLayer, Side};
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, BoundaryType, Domain, ParticleSimScheduleSet};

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
        other => panic!("f3_mpi_ltne_exchange supports 1, 2, or 4 ranks; got {other}"),
    }
}

fn current_heat_pair_error(parent: &App) -> f64 {
    let q_pd = inspect_subapp_resource::<InterphaseHeatTransfer, f64>(parent, "cfd", |h| {
        h.total_q_watts
    });
    let s_e_cfd = inspect_subapp_resource::<CfdEnergySourceField, f64>(parent, "cfd", |s| {
        s.total_s_e_watts
    });
    (q_pd + s_e_cfd).abs() / q_pd.abs().max(1e-30)
}

fn global_energies(parent: &App, comm: &CommHandle) -> (f64, f64) {
    let local_e_gas = inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            total_gas_energy(mesh, &st)
        })
    });
    let local_e_solid = inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            let nlocal = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            total_solid_energy(&pd, &th, nlocal)
        })
    });
    (
        comm.all_reduce_sum(local_e_gas),
        comm.all_reduce_sum(local_e_solid),
    )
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
        .fold(0.0f64, f64::max)
}

fn compare_cfd_against_serial(
    mpi_parent: &App,
    ser_parent: &App,
    comm: &CommHandle,
    global: &GlobalUniformGrid,
) -> f64 {
    let mut local_max = 0.0f64;
    inspect_subapp_resource::<UniformMesh, ()>(mpi_parent, "cfd", |mpi_mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(mpi_parent, "cfd", |mpi_reg| {
            let mpi_st = mpi_reg.expect::<CfdState>("mpi CfdState");
            inspect_subapp_resource::<UniformMesh, ()>(ser_parent, "cfd", |ser_mesh| {
                inspect_subapp_resource::<FieldRegistry, ()>(ser_parent, "cfd", |ser_reg| {
                    let ser_st = ser_reg.expect::<CfdState>("serial CfdState");
                    let ng_m = mpi_mesh.n_ghost();
                    let ng_s = ser_mesh.n_ghost();
                    let [lni, lnj, lnk] = mpi_mesh.dims();
                    let offset = global.local_offset(mpi_mesh);
                    for lk in 0..lnk {
                        for lj in 0..lnj {
                            for li in 0..lni {
                                let cm = mpi_mesh.idx_raw(li + ng_m, lj + ng_m, lk + ng_m);
                                let cs = ser_mesh.idx_raw(
                                    offset[0] + li + ng_s,
                                    offset[1] + lj + ng_s,
                                    offset[2] + lk + ng_s,
                                );
                                local_max =
                                    local_max.max(max_cons_rel_diff(mpi_st.u[cm], ser_st.u[cs]));
                            }
                        }
                    }
                });
            });
        });
    });
    comm.all_reduce_max(local_max)
}

fn compare_solid_temps_against_serial(
    mpi_parent: &App,
    ser_parent: &App,
    comm: &CommHandle,
    nx_lat: usize,
    ny_lat: usize,
    dx: f64,
    x_physical_max: f64,
) -> (f64, usize) {
    // Build a `(gi, gj) -> T_s` lookup table from the serial oracle.
    let mut ser_grid = vec![f64::NAN; nx_lat * ny_lat];
    inspect_subapp_resource::<Atom, ()>(ser_parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(ser_parent, "peri", |reg| {
            let n = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("serial PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("serial PeriThermalAtom");
            for i in 0..n {
                let x = pd.ref_pos[i][0];
                let y = pd.ref_pos[i][1];
                if x < 0.0 || x >= x_physical_max {
                    continue;
                }
                let gi = (x / dx).floor() as usize;
                let gj = (y / dx).floor() as usize;
                ser_grid[gj * nx_lat + gi] = th.temperature[i];
            }
        });
    });

    let mut local_max = 0.0f64;
    let mut local_count = 0usize;
    inspect_subapp_resource::<Atom, ()>(mpi_parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(mpi_parent, "peri", |reg| {
            let n = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("mpi PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("mpi PeriThermalAtom");
            for i in 0..n {
                let x = pd.ref_pos[i][0];
                let y = pd.ref_pos[i][1];
                if x < 0.0 || x >= x_physical_max {
                    continue;
                }
                let gi = (x / dx).floor() as usize;
                let gj = (y / dx).floor() as usize;
                let t_ref = ser_grid[gj * nx_lat + gi];
                assert!(
                    t_ref.is_finite(),
                    "missing serial reference point at ({gi}, {gj})"
                );
                let rel = (th.temperature[i] - t_ref).abs() / t_ref.abs().max(1.0);
                local_max = local_max.max(rel);
                local_count += 1;
            }
        });
    });

    let global_max = comm.all_reduce_max(local_max);
    let global_count = comm.all_reduce_sum(local_count as f64).round() as usize;
    (global_max, global_count)
}

fn build_2d_lattice_points(
    nx_lat: usize,
    ny_lat: usize,
    dx: f64,
    phi: f64,
) -> Vec<PeriPoint> {
    let vol = phi * dx * dx * 1.0;
    let mut pts = Vec::with_capacity(nx_lat * ny_lat);
    let mut id = 1u64;
    for j in 0..ny_lat {
        for i in 0..nx_lat {
            pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0, 0.0, 0.0],
                volume: vol,
            });
            id += 1;
        }
    }
    pts
}

/// Scenario A: Closed periodic 2-D LTNE conduction + compressible porous Euler.
/// Verifies discrete pair symmetry, global total energy conservation, and
/// exact cell-by-cell / point-by-point decomposition invariance vs. serial.
fn verify_closed_periodic_ltne(comm: &CommHandle, kernel: DepositionKernel) {
    let [px, py, pz] = decomp_for_size(comm.size());

    let nx = 12usize;
    let ny = 8usize;
    let nz = 1usize;
    let dx = 0.01;
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let lz = 1.0;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let k_s = 120.0;
    let rho_s_cs = 6.0e4;
    let horizon = 2.01 * dx;
    let bin_size = horizon * 1.15;
    let dt = 2.0e-6;
    let n_steps = 25usize;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };

    let init_ts = move |x: f64, y: f64| -> f64 {
        320.0 + 50.0 * (2.0 * PI * x / lx).cos() - 30.0 * (2.0 * PI * y / ly).sin()
    };

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let t = 420.0 + 40.0 * (2.0 * PI * x[0] / lx).sin() + 25.0 * (2.0 * PI * x[1] / ly).cos();
        let u = 12.0 + 3.0 * (2.0 * PI * x[1] / ly).sin();
        let v = -4.0 + 2.0 * (2.0 * PI * x[0] / lx).cos();
        let p = rho0 * R_GAS * t;
        eos.prim_to_cons(&PrimVar::new(rho0, u, v, 0.0, p, t)) * eps
    };

    let toml_cfg = format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = 0.0
x_high = {lx:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "periodic"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{lx:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = {k_s:.16e}
heat_capacity = {rho_s_cs:.16e}
initial_temperature = 320.0
surface_correction = true
dt = {dt:.16e}

[run]
steps = 10000
dt = {dt:.16e}
thermo = 10000
"#
    );

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);

    let make_bcs = || {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);
        bcs
    };

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };

    // ── Live MPI parent App (PeriThermalPlugin + periodic UniformMesh) ───────
    let mut peri_mpi = build_peri_thermal_plugin_subapp(&toml_cfg, phi, None, None);
    peri_mpi.add_setup_system(
        move |atoms: Res<Atom>, reg: Res<AtomDataRegistry>| {
            let n = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("init_ts mpi");
            let mut th = reg.expect_mut::<PeriThermalAtom>("init_ts mpi");
            for i in 0..n {
                th.temperature[i] = init_ts(pd.ref_pos[i][0], pd.ref_pos[i][1]);
            }
        },
        ScheduleSetupSet::PostSetup,
    );
    let mut cfd_mpi = App::new();
    cfd_mpi
        .add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(
            UniformMeshPlugin::new(mesh_cfg.clone())
                .with_halo_periodicity(HaloPeriodicity::on([true, true, false])),
        )
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    let mut mpi_parent = couple_peri_cfd_thermal(peri_mpi, cfd_mpi, por_cfg, corr.clone(), 3, 1);

    let actual_decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&mpi_parent, "cfd", |m| {
        m.process_grid().0
    });
    assert_eq!(actual_decomp, [px, py, pz]);

    // ── 1-rank serial oracle (build_peri_thermal_subapp + SerialCommPlugin) ──
    let ser_pts = build_2d_lattice_points(nx, ny, dx, phi);
    let ser_th_cfg = ThermalConfig {
        dim: Dim::Two,
        conductivity: k_s,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: 320.0,
        surface_correction: true,
        dt: Some(dt),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let ser_domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [lx, ly, dx],
        size: [lx, ly, dx],
        boundary_type: [
            BoundaryType::Periodic,
            BoundaryType::Periodic,
            BoundaryType::Fixed,
        ],
        ..Default::default()
    };
    let peri_ser = build_peri_thermal_subapp(&ser_pts, 1000.0, dt, ser_th_cfg, horizon, ser_domain);
    let mut cfd_ser = App::new();
    cfd_ser
        .add_plugins(SerialCommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg))
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    let mut ser_parent = couple_peri_cfd_thermal(peri_ser, cfd_ser, por_cfg, corr, 3, 1);

    inspect_subapp_resource::<Atom, ()>(&ser_parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(&ser_parent, "peri", |reg| {
            let n = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("init_ts ser");
            let mut th = reg.expect_mut::<PeriThermalAtom>("init_ts ser");
            for i in 0..n {
                th.temperature[i] = init_ts(pd.ref_pos[i][0], pd.ref_pos[i][1]);
            }
        });
    });

    let ser_comm = CommHandle::serial();
    let (e_gas0, e_sol0) = global_energies(&mpi_parent, comm);
    let e_tot0 = e_gas0 + e_sol0;

    let mut max_pair_err = 0.0f64;
    let mut max_energy_err = 0.0f64;

    for _step in 0..n_steps {
        mpi_parent.run();
        ser_parent.run();

        let pair_err = current_heat_pair_error(&mpi_parent);
        max_pair_err = max_pair_err.max(pair_err);

        let (eg, es) = global_energies(&mpi_parent, comm);
        let e_err = ((eg + es) - e_tot0).abs() / e_tot0.abs();
        max_energy_err = max_energy_err.max(e_err);
    }

    let (e_gas_f, e_sol_f) = global_energies(&mpi_parent, comm);
    let (e_gas_ser, e_sol_ser) = global_energies(&ser_parent, &ser_comm);
    let gas_energy_change = (e_gas_f - e_gas0).abs() / e_gas0.abs();

    let cfd_diff = compare_cfd_against_serial(&mpi_parent, &ser_parent, comm, &global);
    let (solid_diff, n_checked) =
        compare_solid_temps_against_serial(&mpi_parent, &ser_parent, comm, nx, ny, dx, lx);
    let e_gas_mpi_err = (e_gas_f - e_gas_ser).abs() / e_gas_ser.abs();
    let e_sol_mpi_err = (e_sol_f - e_sol_ser).abs() / e_sol_ser.abs();

    assert_eq!(
        n_checked,
        nx * ny,
        "periodic LTNE ({kernel:?}): checked {n_checked} != {}",
        nx * ny
    );
    assert!(
        max_pair_err < 1e-13,
        "periodic LTNE ({kernel:?}, np={}): pair_err={max_pair_err:.3e}",
        comm.size()
    );
    assert!(
        max_energy_err < 1e-12,
        "periodic LTNE ({kernel:?}, np={}): total energy conservation err={max_energy_err:.3e}",
        comm.size()
    );
    assert!(
        gas_energy_change > 1e-4,
        "periodic LTNE ({kernel:?}): gas energy did not evolve meaningfully ({gas_energy_change:.3e})"
    );
    assert!(
        cfd_diff < 1e-11,
        "periodic LTNE ({kernel:?}, np={}): CFD state vs serial max rel diff={cfd_diff:.3e}",
        comm.size()
    );
    assert!(
        solid_diff < 1e-11,
        "periodic LTNE ({kernel:?}, np={}): solid T_s vs serial max rel diff={solid_diff:.3e}",
        comm.size()
    );
    assert!(
        e_gas_mpi_err < 1e-12 && e_sol_mpi_err < 1e-12,
        "periodic LTNE ({kernel:?}, np={}): global energy vs serial err=({e_gas_mpi_err:.3e}, {e_sol_mpi_err:.3e})",
        comm.size()
    );
}

/// Scenario B: Open 2-D throughflow LTNE porous slab with odd-reflected
/// `FixedLayerMode::Mirror` hot back face and intentionally misaligned SOIL vs.
/// CFD `x` rank cuts.
fn verify_open_throughflow_mirror_ltne(comm: &CommHandle, kernel: DepositionKernel) {
    let [px, py, pz] = decomp_for_size(comm.size());

    let nx = 12usize;
    let ny = 8usize;
    let nz = 1usize;
    let length = 0.06;
    let dx = length / nx as f64;
    let ly = ny as f64 * dx;
    let lz = 1.0;

    let m_ratio = 2usize;
    let horizon = (m_ratio as f64 + 0.01) * dx;
    let n_fict = 2 * m_ratio;
    let extra_hi = (n_fict as f64 + 1.0) * dx;
    let x_lat_hi = length + n_fict as f64 * dx;
    let x_dom_hi = length + extra_hi;
    let mirror_depth = 2.0 * horizon;
    let bin_size = horizon * 1.15;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let t_in = 300.0;
    let t_hot = 400.0;
    let p_out = 101_325.0;
    let u_in = 5.0;
    let rho_in = p_out / (R_GAS * t_in);
    let gamma = 1.4;
    let k_eff_s = 80.0;
    let k_s = k_eff_s / phi;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 4.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };

    let c_max = (gamma * R_GAS * t_hot).sqrt();
    let dt = 0.35 * dx / (u_in * (t_hot / t_in) + c_max);
    let h_solid_est = corr.h_per_solid_vol(rho_in, u_in, eps);
    let rho_s_cs = (4.0 * k_s * dt / (dx * dx)).max(15.0 * h_solid_est * dt);
    let n_steps = 20usize;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = 0.0
x_high = {x_dom_hi:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{x_lat_hi:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = {k_s:.16e}
heat_capacity = {rho_s_cs:.16e}
initial_temperature = {t_in:.16e}
surface_correction = true
dt = {dt:.16e}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length:.16e}
depth = {mirror_depth:.16e}
value = {t_hot:.16e}
mode = "mirror"

[run]
steps = 10000
dt = {dt:.16e}
thermo = 10000
"#
    );

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, ly, lz],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);

    let make_bcs = || {
        let mut bcs = BoundaryRegistry::default();
        bcs.set(
            BoundarySide::XLo,
            PorousSubsonicInflow {
                eps,
                vel: [u_in, 0.0, 0.0],
                temp: t_in,
                r_gas: R_GAS,
            },
        );
        bcs.set(
            BoundarySide::XHi,
            PorousPressureOutlet {
                eps,
                p_out,
                r_gas: R_GAS,
            },
        );
        bcs.set(BoundarySide::YLo, SlipWall);
        bcs.set(BoundarySide::YHi, SlipWall);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);
        bcs
    };

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
    };

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };

    // ── Live MPI parent App ──────────────────────────────────────────────────
    let peri_mpi =
        build_peri_thermal_plugin_subapp(&toml_cfg, phi, Some((length, t_in, t_hot)), Some(length));
    let mut cfd_mpi = App::new();
    cfd_mpi
        .add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    let mut mpi_parent = couple_peri_cfd_thermal(peri_mpi, cfd_mpi, por_cfg, corr.clone(), 3, 1);

    let actual_decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&mpi_parent, "cfd", |m| {
        m.process_grid().0
    });
    assert_eq!(actual_decomp, [px, py, pz]);

    // ── 1-rank serial oracle with identical mirror collar + BackPlaneFlux ───
    let nx_lat_total = nx + n_fict;
    let ser_pts = build_2d_lattice_points(nx_lat_total, ny, dx, phi);
    let fixed_back = FixedLayer::mirror(0, Side::High, length, mirror_depth, t_hot);
    let ser_th_cfg = ThermalConfig {
        dim: Dim::Two,
        conductivity: k_s,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_in,
        surface_correction: true,
        dt: Some(dt),
        fixed_layers: vec![fixed_back],
        ..Default::default()
    };
    let ser_domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [x_dom_hi, ly, dx],
        size: [x_dom_hi, ly, dx],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Fixed,
        ],
        ..Default::default()
    };
    let mut peri_ser =
        build_peri_thermal_subapp(&ser_pts, 1000.0, dt, ser_th_cfg, horizon, ser_domain);
    peri_ser.add_resource(BackPlaneFlux {
        cut_x: length,
        local_inward_watts: 0.0,
    });
    peri_ser.add_update_system(record_back_plane_flux, ParticleSimScheduleSet::PostForce);

    let mut cfd_ser = App::new();
    cfd_ser
        .add_plugins(SerialCommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg))
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(make_bcs()))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    let mut ser_parent = couple_peri_cfd_thermal(peri_ser, cfd_ser, por_cfg, corr, 3, 1);

    // Apply the same linear initial temperature ramp + mirror layer on the serial oracle.
    inspect_subapp_resource::<Atom, ()>(&ser_parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(&ser_parent, "peri", |reg| {
            inspect_subapp_resource::<ThermalConfig, ()>(&ser_parent, "peri", |cfg| {
                let n = atoms.nlocal() as usize;
                let pd = reg.expect::<PeriAtom>("init_ramp ser");
                let mut th = reg.expect_mut::<PeriThermalAtom>("init_ramp ser");
                for i in 0..n {
                    let in_fixed = cfg.fixed_layers.iter().any(|l| l.contains(pd.ref_pos[i]));
                    if !in_fixed {
                        let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
                        th.temperature[i] = t_in + (t_hot - t_in) * frac;
                    }
                }
                for layer in &cfg.fixed_layers {
                    layer.apply(&pd.ref_pos[..n], &mut th.temperature[..n]);
                }
            });
        });
    });

    let mut max_pair_err = 0.0f64;
    for _step in 0..n_steps {
        mpi_parent.run();
        ser_parent.run();
        max_pair_err = max_pair_err.max(current_heat_pair_error(&mpi_parent));
    }

    // Check transverse y-uniformity across the 2x2x1 y rank boundary.
    let eos = IdealGas::air();
    let mut tg_local_sum = vec![0.0f64; nx];
    let mut tg_cells = vec![Vec::<f64>::new(); nx];
    inspect_subapp_resource::<UniformMesh, ()>(&mpi_parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(&mpi_parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            let [lni, lnj, _lnk] = mesh.dims();
            let offset = global.local_offset(mesh);
            for lj in 0..lnj {
                for li in 0..lni {
                    let gi = offset[0] + li;
                    let c = mesh.idx_raw(li + ng, lj + ng, ng);
                    let prim = eos.cons_to_prim(&(st.u[c] * (1.0 / eps)));
                    tg_local_sum[gi] += prim.t / ny as f64;
                    tg_cells[gi].push(prim.t);
                }
            }
        });
    });
    let mut tg_mean = vec![0.0f64; nx];
    for i in 0..nx {
        tg_mean[i] = comm.all_reduce_sum(tg_local_sum[i]);
    }
    let mut max_y_spread_local = 0.0f64;
    for i in 0..nx {
        for &val in &tg_cells[i] {
            max_y_spread_local = max_y_spread_local.max((val - tg_mean[i]).abs());
        }
    }
    let max_y_spread = comm.all_reduce_max(max_y_spread_local) / (t_hot - t_in);

    // Compare global BackPlaneFlux against serial oracle.
    let local_q_cond = inspect_subapp_resource::<BackPlaneFlux, f64>(&mpi_parent, "peri", |bf| {
        bf.local_inward_watts
    });
    let q_cond_mpi = comm.all_reduce_sum(local_q_cond);
    let q_cond_ser = inspect_subapp_resource::<BackPlaneFlux, f64>(&ser_parent, "peri", |bf| {
        bf.local_inward_watts
    });
    let back_flux_err = (q_cond_mpi - q_cond_ser).abs() / q_cond_ser.abs().max(1e-30);

    let cfd_diff = compare_cfd_against_serial(&mpi_parent, &ser_parent, comm, &global);
    let (solid_diff, n_checked) =
        compare_solid_temps_against_serial(&mpi_parent, &ser_parent, comm, nx, ny, dx, length);

    assert_eq!(
        n_checked,
        nx * ny,
        "throughflow LTNE ({kernel:?}): checked {n_checked} != {}",
        nx * ny
    );
    assert!(
        max_pair_err < 1e-13,
        "throughflow LTNE ({kernel:?}, np={}): pair_err={max_pair_err:.3e}",
        comm.size()
    );
    assert!(
        max_y_spread < 1e-12,
        "throughflow LTNE ({kernel:?}, np={}): y-uniformity spread={max_y_spread:.3e}",
        comm.size()
    );
    assert!(
        q_cond_mpi > 0.0 && back_flux_err < 1e-11,
        "throughflow LTNE ({kernel:?}, np={}): q_cond_mpi={q_cond_mpi:.6e} vs ser={q_cond_ser:.6e} (err={back_flux_err:.3e})",
        comm.size()
    );
    assert!(
        cfd_diff < 1e-11,
        "throughflow LTNE ({kernel:?}, np={}): CFD state vs serial max rel diff={cfd_diff:.3e}",
        comm.size()
    );
    assert!(
        solid_diff < 1e-11,
        "throughflow LTNE ({kernel:?}, np={}): solid T_s vs serial max rel diff={solid_diff:.3e}",
        comm.size()
    );
}

#[test]
fn mpi_ltne_energy_conservation_and_decomposition_invariance() {
    let comm = CommHandle::new();

    for &kernel in &[DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
        verify_closed_periodic_ltne(&comm, kernel);
        verify_open_throughflow_mirror_ltne(&comm, kernel);
    }

    comm.barrier();
    comm.finalize();
}
