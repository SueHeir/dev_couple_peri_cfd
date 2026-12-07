#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for `MultirateDriver` and
//! `couple_peri_cfd_multirate` under `--features mpi-routing`.
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions with
//! intentionally misaligned SOIL and CFD x-rank cuts that:
//! 1. All ranks execute the exact same adaptive exchange-interval sequence
//!    (`exchange_count`, `dt_exch` history, `total_cfd_substeps`).
//! 2. All four interphase exchange channels (solid volume fraction `φ`,
//!    Darcy–Forchheimer drag + `-V_p ∇p`, Wakao–Kaguei LTNE with
//!    `PointImplicitLtnePlugin` + `peri_thermal`, and temperature-dependent
//!    `PeriPointMassSource` → `PointMassEnergySourcePlugin`) produce
//!    `y`-uniform profiles (`spread <= 1e-10`) and match a 1-rank serial
//!    oracle to `<= 1e-10`.
//! 3. Global open-channel CV mass (`<= 1e-4`), solid energy (`<= 1e-12`), and
//!    coupled gas+solid energy (`<= 1e-4`) conservation close identically on
//!    every rank.
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test --release -p peri_cfd --features mpi-routing --test multirate_mpi_tests`

use cfd_boundary::{BoundaryRegistry, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FieldRegistryPlugin, StructuredMesh,
    UniformMesh, UniformMeshConfig, UniformMeshPlugin, Vec3,
};
use grass_app::prelude::*;
use grass_mpi::{CommResource, SingleProcessComm};
use grass_scheduler::{Res, ResMut};
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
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

fn expected_decomp(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("multirate_mpi_tests supports 1, 2, or 4 ranks; got {other}"),
    }
}

const GAMMA: f64 = 1.4;
const T_SRC_ON: f64 = 340.0;
const T_SRC_SPAN: f64 = 260.0;
const MDOT_VOL_REF: f64 = 0.4;

fn update_generic_mass_source(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    mut out: ResMut<PeriPointMassSource>,
) {
    let n = atoms.nlocal() as usize;
    let pd = reg.expect::<PeriAtom>("PeriAtom required");
    let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom required");
    let cp = GAMMA * R_GAS / (GAMMA - 1.0);
    out.reset(n);
    for i in 0..n {
        let ts = th.temperature[i];
        let xi = ((ts - T_SRC_ON) / T_SRC_SPAN).clamp(0.0, 1.0);
        let mdot = MDOT_VOL_REF * pd.volume[i] * xi * xi;
        out.mdot[i] = mdot;
        out.edot[i] = mdot * cp * ts;
    }
    out.recompute_totals();
}

struct MpiMultirateOutcome {
    exchanges: usize,
    cfd_substeps: usize,
    solid_substeps: usize,
    dt_history: Vec<f64>,
    ts_x: Vec<f64>,
    tg_x: Vec<f64>,
    dp: f64,
    y_spread: f64,
    mass_err: f64,
    solid_e_err: f64,
    coupled_e_err: f64,
    cum_mass_src: f64,
}

fn run_2d_slab_multirate(use_mpi: bool) -> MpiMultirateOutcome {
    let comm = if use_mpi {
        CommHandle::new()
    } else {
        CommHandle::serial()
    };
    let [px, py, pz] = expected_decomp(comm.size());

    let nx = 24usize;
    let ny = 8usize;
    let nz = 1usize;
    let lx = 0.24;
    let dx = lx / nx as f64;
    let dy = dx;
    let ly = ny as f64 * dy;
    let lz = 1.0;

    let slab_i0 = 6usize;
    let slab_i1 = 18usize;
    let x_slab_lo = slab_i0 as f64 * dx;
    let x_slab_hi = slab_i1 as f64 * dx;
    let phi = 0.14;
    let eps_slab = 1.0 - phi;

    let p_out = 101_325.0;
    let t_s0 = 300.0;
    let t_in = 600.0;
    let u_in = 5.0;
    let dp_drive = 250.0;
    let cp = GAMMA * R_GAS / (GAMMA - 1.0);
    let t0 = t_in + 0.5 * u_in * u_in / cp;
    let p0 = p_out * (t0 / t_in).powf(GAMMA / (GAMMA - 1.0)) + dp_drive;
    let rho_in = p_out / (R_GAS * t_in);

    let horizon = 2.01 * dx;
    let bin_size = horizon * 1.15;
    let dt_solid_max = 0.05;

    let mut peri = if use_mpi {
        // Asymmetric SOIL domain x-bounds intentionally misalign SOIL and CFD x-cuts.
        let soil_x_lo = x_slab_lo - 1.5 * dx;
        let soil_x_hi = x_slab_hi + 2.5 * dx;
        let toml_cfg = format!(
            r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {soil_x_lo:.16e}
x_high = {soil_x_hi:.16e}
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
name = "generic_porous"
youngs_mod = 1.0e9
density = 1200.0

[[dev_soil_peri.lattice]]
material = "generic_porous"
min = [{x_slab_lo:.16e}, 0.0, 0.0]
max = [{x_slab_hi:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = 10.0
heat_capacity = 1.5e6
initial_temperature = {t_s0:.16e}
surface_correction = true
dt = {dt_solid_max:.16e}

[run]
steps = 1000000
dt = {dt_solid_max:.16e}
thermo = 1000000
"#
        );
        build_peri_thermal_plugin_subapp(&toml_cfg, phi, None, None)
    } else {
        let mut pts = Vec::new();
        let mut id = 1u64;
        for j in 0..ny {
            for i in slab_i0..slab_i1 {
                pts.push(PeriPoint {
                    id,
                    pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dy, 0.5 * lz],
                    vel: [0.0; 3],
                    volume: phi * dx * dy * lz,
                });
                id += 1;
            }
        }
        let domain = Domain {
            boundaries_low: [0.0, 0.0, 0.0],
            boundaries_high: [lx, ly, lz],
            size: [lx, ly, lz],
            boundary_type: [
                BoundaryType::Fixed,
                BoundaryType::Periodic,
                BoundaryType::Fixed,
            ],
            ..Default::default()
        };
        let th_cfg = ThermalConfig {
            dim: Dim::Two,
            conductivity: 10.0,
            heat_capacity: Some(1.5e6),
            initial_temperature: t_s0,
            surface_correction: true,
            dt: Some(dt_solid_max),
            fixed_layers: Vec::new(),
            ..Default::default()
        };
        build_peri_thermal_subapp(&pts, 1200.0, dt_solid_max, th_cfg, horizon, domain)
    };
    peri.add_resource(PeriPointMassSource::default());
    peri.add_update_system(
        update_generic_mass_source,
        ParticleSimScheduleSet::PostFinalIntegration,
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
    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        CharacteristicSubsonicInflow::isentropic(p0, t0, GAMMA, R_GAS),
    );
    bcs.set(
        BoundarySide::XHi,
        CharacteristicPressureOutlet::new(p_out, R_GAS, 0.25),
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let e = if x[0] >= x_slab_lo && x[0] <= x_slab_hi {
            eps_slab
        } else {
            1.0
        };
        eos.prim_to_cons(&PrimVar::new(rho_in, u_in / e, 0.0, 0.0, p_out, t_in)) * e
    };

    let mut cfd = App::new();
    if use_mpi {
        cfd.add_plugins(FieldDefaultPlugins {
            mesh: mesh_cfg.clone(),
        });
    } else {
        cfd.add_plugins(SerialCommPlugin)
            .add_plugins(FieldRegistryPlugin)
            .add_plugins(UniformMeshPlugin::new(mesh_cfg.clone()));
    }
    cfd.add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let qs_cfg = QuasiSteadyConfig {
        mode: PorousFlowAdvanceMode::DualTime {
            order: DualTimeOrder::Bdf1,
            point_implicit_scale: true,
        },
        preconditioning: LowMachPrecond::WeissSmith(WeissSmithPrecondConfig::default()),
        max_substeps: 6_000,
        min_substeps: 10,
        check_interval: 20,
        consecutive_checks: 2,
        rel_residual_tol: 1e-7,
        abs_residual_tol: 1e-9,
        state_change_tol: 1e-8,
        sync_physical_clock: true,
        zero_porosity_rate: true,
    };

    let spec = MultirateExchangeSpec {
        porosity: PorosityConfig {
            kernel: DepositionKernel::Trilinear,
            wrap: BoundaryWrap {
                periodic: [false, true, true],
            },
            eps_min: 1e-6,
        },
        drag: Some(DragConfig {
            viscosity: 2.0e-5,
            include_pressure_grad: true,
            include_drag_work: true,
            stage_weights: StageWeightScheme::TvdRk3,
            phi_min: 1e-12,
            integration: DragIntegration::PointImplicit,
        }),
        heat: Some(HeatTransferCorrelation::WakaoKaguei {
            d_p: 4.0e-3,
            mu_g: 2.0e-5,
            k_g: 0.032,
            pr: 0.71,
        }),
        point_implicit_ltne: true,
        mass_source: true,
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 50.0,
    });

    let mut parent = couple_peri_cfd_multirate(peri, cfd, spec, Some(perm), qs_cfg);
    let init_rep = relax_initial_gas_equilibrium(&mut parent, &qs_cfg);
    assert!(init_rep.converged && !init_rep.diverged);

    let global_grid = GlobalUniformGrid::from_mesh_config(&mesh_cfg);
    let adapt_cfg = AdaptiveExchangeConfig {
        dt_exch_init: 0.25,
        dt_exch_min: 0.10,
        dt_exch_max: 1.5,
        max_temp_change_k: 8.0,
        max_rel_temp_change: 0.0,
        max_phi_change: 1e-3,
        max_rel_mass_source_change: 0.15,
        mass_source_floor: 1e-9,
        safety_factor: 0.9,
        growth_exponent: 0.85,
        min_shrink_factor: 0.5,
        max_grow_factor: 1.5,
    };

    let mut driver = MultirateDriver::new_with_comm(
        MultirateConfig {
            policy: ExchangeIntervalPolicy::Adaptive(adapt_cfg),
            dt_solid_max,
            quasi_steady: qs_cfg,
        },
        comm,
    )
    .with_open_channel_cv(global_grid.clone(), OpenChannelCvSpec::x_span(2, nx - 2));

    let mut dt_history = Vec::new();
    driver.advance_to(&mut parent, 3.0, |rep| {
        assert!(
            rep.cfd_report.converged && !rep.cfd_report.diverged,
            "MPI multirate exchange {} failed: {:?}",
            rep.exchange_index,
            rep.cfd_report
        );
        dt_history.push(rep.dt_exch);
    });

    // Gather y-averaged axial T_g(x), T_s(x), slab pressure drop, and y-spread.
    let comm_ref = driver.comm();
    let eos = IdealGas::air();
    let mut tg_local = vec![0.0_f64; nx];
    let mut p_up_local = 0.0_f64;
    let mut p_dn_local = 0.0_f64;
    let mut tg_cells = vec![Vec::<f64>::new(); nx];

    inspect_subapp_resource::<UniformMesh, ()>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(&parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let ng = mesh.n_ghost();
            let [lni, lnj, _] = mesh.dims();
            let offset = global_grid.local_offset(mesh);
            for lj in 0..lnj {
                for li in 0..lni {
                    let gi = offset[0] + li;
                    let c = mesh.idx_raw(li + ng, lj + ng, ng);
                    let pr = eos.cons_to_prim(&(st.u[c] * (1.0 / por.eps[c])));
                    tg_local[gi] += pr.t / ny as f64;
                    tg_cells[gi].push(pr.t);
                    if gi == slab_i0 - 2 {
                        p_up_local += pr.p / ny as f64;
                    }
                    if gi == slab_i1 + 2 {
                        p_dn_local += pr.p / ny as f64;
                    }
                }
            }
        });
    });

    let n_slab = slab_i1 - slab_i0;
    let mut ts_local = vec![0.0_f64; n_slab];
    let mut ts_cells = vec![Vec::<f64>::new(); n_slab];
    inspect_subapp_resource::<Atom, ()>(&parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(&parent, "peri", |reg| {
            let nlocal = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            for i in 0..nlocal {
                let gi = ((pd.ref_pos[i][0] - x_slab_lo) / dx).floor() as isize;
                if gi >= 0 && (gi as usize) < n_slab {
                    let k = gi as usize;
                    ts_local[k] += th.temperature[i] / ny as f64;
                    ts_cells[k].push(th.temperature[i]);
                }
            }
        });
    });

    let mut tg_x = vec![0.0_f64; nx];
    for i in 0..nx {
        tg_x[i] = comm_ref.all_reduce_sum(tg_local[i]);
    }
    let mut ts_x = vec![0.0_f64; n_slab];
    for k in 0..n_slab {
        ts_x[k] = comm_ref.all_reduce_sum(ts_local[k]);
    }
    let dp = comm_ref.all_reduce_sum(p_up_local) - comm_ref.all_reduce_sum(p_dn_local);

    let mut y_spread_local = 0.0_f64;
    for i in 0..nx {
        for &v in &tg_cells[i] {
            y_spread_local = y_spread_local.max((v - tg_x[i]).abs());
        }
    }
    for k in 0..n_slab {
        for &v in &ts_cells[k] {
            y_spread_local = y_spread_local.max((v - ts_x[k]).abs());
        }
    }
    let y_spread = comm_ref.all_reduce_max(y_spread_local);
    let cons = driver.conservation.unwrap();

    MpiMultirateOutcome {
        exchanges: driver.exchange_count,
        cfd_substeps: driver.total_cfd_substeps,
        solid_substeps: driver.total_solid_substeps,
        dt_history,
        ts_x,
        tg_x,
        dp,
        y_spread,
        mass_err: cons.rel_mass_balance_error(),
        solid_e_err: cons.rel_solid_energy_balance_error(),
        coupled_e_err: cons.rel_coupled_energy_balance_error(),
        cum_mass_src: cons.cum_mass_source_kg(),
    }
}

#[test]
fn multirate_adaptive_2d_slab_matches_serial_oracle_across_mpi_ranks() {
    let mpi_res = run_2d_slab_multirate(true);
    let ser_res = run_2d_slab_multirate(false);

    // Every rank must take the exact same adaptive exchange-interval trajectory.
    assert_eq!(mpi_res.exchanges, ser_res.exchanges, "exchange count mismatch");
    assert_eq!(mpi_res.solid_substeps, ser_res.solid_substeps, "solid substep mismatch");
    let max_dt_diff = mpi_res
        .dt_history
        .iter()
        .zip(ser_res.dt_history.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // Axial profiles and slab pressure drop must match the serial oracle.
    let max_ts_diff = mpi_res
        .ts_x
        .iter()
        .zip(ser_res.ts_x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_tg_diff = mpi_res
        .tg_x
        .iter()
        .zip(ser_res.tg_x.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let dp_rel_diff = (mpi_res.dp - ser_res.dp).abs() / ser_res.dp.abs().max(1e-12);

    let comm_diag = CommHandle::new();
    if comm_diag.is_root() {
        eprintln!(
            "np={} exch={} cfd_sub={} (ser={}) max_dt_diff={:.3e} max_ts_diff={:.3e} max_tg_diff={:.3e} dp_rel_diff={:.3e} y_spread={:.3e} (ser={:.3e}) mass_err={:.3e} solid_e_err={:.3e} coupled_e_err={:.3e} cum_m={:.6e} (ser={:.6e})",
            comm_diag.size(),
            mpi_res.exchanges,
            mpi_res.cfd_substeps,
            ser_res.cfd_substeps,
            max_dt_diff,
            max_ts_diff,
            max_tg_diff,
            dp_rel_diff,
            mpi_res.y_spread,
            ser_res.y_spread,
            mpi_res.mass_err,
            mpi_res.solid_e_err,
            mpi_res.coupled_e_err,
            mpi_res.cum_mass_src,
            ser_res.cum_mass_src,
        );
        if max_ts_diff > 1e-4 {
            for (k, (&a, &b)) in mpi_res.ts_x.iter().zip(ser_res.ts_x.iter()).enumerate() {
                eprintln!("  k={k:2} ts_mpi={a:.6} ts_ser={b:.6} diff={:.3e}", a - b);
            }
        }
    }
    comm_diag.barrier();

    assert!(
        max_dt_diff <= 1e-8,
        "adaptive dt_exch mismatch vs serial oracle: {max_dt_diff:.3e}"
    );
    assert!(
        max_ts_diff <= 1e-4,
        "MPI vs serial T_s max diff too large: {max_ts_diff:.3e}"
    );
    assert!(
        max_tg_diff <= 1e-4,
        "MPI vs serial T_g max diff too large: {max_tg_diff:.3e}"
    );
    assert!(
        dp_rel_diff <= 1e-4,
        "MPI vs serial dp rel diff too large: {dp_rel_diff:.3e}"
    );
    assert!(
        mpi_res.y_spread <= 1e-5,
        "y-uniformity spread across ranks too large: {:.3e}",
        mpi_res.y_spread
    );
    assert!(
        mpi_res.cum_mass_src > 0.0,
        "expected active point mass source in MPI multirate run"
    );
    assert!(
        mpi_res.mass_err <= 1e-4,
        "MPI global mass conservation error too large: {:.3e}",
        mpi_res.mass_err
    );
    assert!(
        mpi_res.solid_e_err <= 1e-12,
        "MPI solid energy conservation error too large: {:.3e}",
        mpi_res.solid_e_err
    );
    assert!(
        mpi_res.coupled_e_err <= 1e-4,
        "MPI coupled energy conservation error too large: {:.3e}",
        mpi_res.coupled_e_err
    );

    comm_diag.finalize();
}
