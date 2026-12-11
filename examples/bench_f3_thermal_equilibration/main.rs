//! Rung F3 Gate 1 & Gate 3:
//! 1. Spatially uniform two-temperature (LTNE) thermal equilibration vs. exact
//!    analytic ODE (Wakao–Kaguei 1979 & Gunn 1978 correlations, Euler & RK3,
//!    temporal convergence sweep).
//! 2. Total energy conservation to floating-point round-off with simultaneous
//!    compressible gas dynamics (acoustic waves + advection), interphase heat
//!    exchange, and `peri_thermal` nonlocal solid conduction.

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, BoundaryType, Domain};

fn make_periodic_domain(length: f64) -> Domain {
    Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [length, 1.0, 1.0],
        size: [length, 1.0, 1.0],
        boundary_type: [BoundaryType::Periodic; 3],
        ..Default::default()
    }
}

fn make_1d_peri_points(np: usize, length: f64, phi: f64) -> Vec<PeriPoint> {
    let dx = length / np as f64;
    let vol = phi * dx;
    (0..np)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0, 0.0, 0.0],
            volume: vol,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn make_periodic_cfd_app(
    nx: usize,
    length: f64,
    eps: f64,
    rho0: f64,
    t_g_fn: impl Fn(f64) -> f64 + Send + Sync + 'static,
    dt: f64,
    use_rk3: bool,
    use_muscl: bool,
) -> App {
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: cfg })
        .add_plugins(CfdStatePlugin::new(move |x: Vec3| {
            let eos = IdealGas::air();
            let t = t_g_fn(x[0]);
            let p = rho0 * R_GAS * t;
            eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p, t)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(dt),
            viscous: false,
        }));
    if use_rk3 {
        app.add_plugins(IntegratorPlugin::rk3());
    } else {
        app.add_plugins(IntegratorPlugin::euler());
    }
    if use_muscl {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));
    } else {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    }
    app
}

fn read_energies(parent: &App) -> (f64, f64) {
    let e_gas = inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            total_gas_energy(mesh, &state)
        })
    });
    let e_solid = inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            let pd = reg.expect::<PeriAtom>("PeriAtom");
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            total_solid_energy(&pd, &th, atoms.nlocal() as usize)
        })
    });
    (e_gas, e_solid)
}

fn mean_gas_temp(parent: &App, eps: f64) -> f64 {
    let eos = IdealGas::air();
    inspect_subapp_resource::<UniformMesh, f64>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, f64>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for (c, u_c) in state.u.iter().enumerate().take(mesh.n_cells_total()) {
                if mesh.is_local_cell(c) {
                    let u_intr = *u_c * (1.0 / eps);
                    sum += eos.cons_to_prim(&u_intr).t;
                    cnt += 1;
                }
            }
            sum / cnt as f64
        })
    })
}

fn mean_solid_temp(parent: &App) -> f64 {
    inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
            let n = atoms.nlocal() as usize;
            th.temperature[..n].iter().sum::<f64>() / n as f64
        })
    })
}

fn run_equilibration_sweep() {
    let length = 1.0;
    let nx = 8;
    let np = 16;
    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let t_g0 = 600.0;
    let t_s0 = 300.0;
    let rho_s_cs = 1.0e4;
    let gamma = 1.4;
    let c_v = R_GAS / (gamma - 1.0);
    let c_g = eps * rho0 * c_v;
    let c_s = phi * rho_s_cs;

    let correlations = [
        (
            "wakao_kaguei",
            HeatTransferCorrelation::WakaoKaguei {
                d_p: 2.5e-4,
                mu_g: 1.85e-5,
                k_g: 0.026,
                pr: 0.71,
            },
        ),
        (
            "gunn",
            HeatTransferCorrelation::Gunn {
                d_p: 2.5e-4,
                mu_g: 1.85e-5,
                k_g: 0.026,
                pr: 0.71,
            },
        ),
    ];

    let n_per_tau_list = [20usize, 40, 80, 160, 320];

    for (corr_name, corr) in correlations {
        let h_v = corr.bulk_hv(rho0, 0.0, eps);
        let (_, _, t_eq, tau_eq) = equilibration_analytic(0.0, t_g0, t_s0, c_g, c_s, h_v);

        for (int_name, use_rk3, cfd_ticks) in [("euler", false, 1usize), ("rk3", true, 3usize)] {
            for &n_per_tau in &n_per_tau_list {
                let dt = tau_eq / n_per_tau as f64;
                let n_steps = 3 * n_per_tau;
                let points = make_1d_peri_points(np, length, phi);
                let th_cfg = ThermalConfig {
                    dim: Dim::One,
                    conductivity: 10.0,
                    heat_capacity: Some(rho_s_cs),
                    initial_temperature: t_s0,
                    surface_correction: true,
                    dt: Some(dt),
                    ..Default::default()
                };
                let peri = build_peri_thermal_subapp(
                    &points,
                    1000.0,
                    dt,
                    th_cfg,
                    3.0 * (length / np as f64),
                    make_periodic_domain(length),
                );
                let cfd =
                    make_periodic_cfd_app(nx, length, eps, rho0, move |_| t_g0, dt, use_rk3, false);
                let por_cfg = PorosityConfig {
                    kernel: DepositionKernel::Trilinear,
                    wrap: BoundaryWrap::ALL,
                    eps_min: 1e-6,
                };
                let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr.clone(), cfd_ticks, 1);

                let (eg0, es0) = read_energies(&parent);
                let e0 = eg0 + es0;
                let mut max_tg_err = 0.0f64;
                let mut max_ts_err = 0.0f64;
                let mut max_e_err = 0.0f64;

                let emit_trace = use_rk3 && n_per_tau == 160;
                if emit_trace {
                    println!(
                        "EQUIL_TRACE,{corr_name},0.000000,{t_g0:.8},{t_g0:.8},{t_s0:.8},{t_s0:.8},0.000000e+00"
                    );
                }

                for step in 1..=n_steps {
                    parent.run();
                    let t = step as f64 * dt;
                    let (tg_ex, ts_ex, _, _) = equilibration_analytic(t, t_g0, t_s0, c_g, c_s, h_v);
                    let tg_num = mean_gas_temp(&parent, eps);
                    let ts_num = mean_solid_temp(&parent);
                    let (eg, es) = read_energies(&parent);
                    let e_err = ((eg + es) - e0).abs() / e0.abs();

                    max_tg_err = max_tg_err.max((tg_num - tg_ex).abs() / t_eq);
                    max_ts_err = max_ts_err.max((ts_num - ts_ex).abs() / t_eq);
                    max_e_err = max_e_err.max(e_err);

                    if emit_trace && (step % 6 == 0 || step == n_steps) {
                        println!(
                            "EQUIL_TRACE,{corr_name},{:.6},{tg_num:.8},{tg_ex:.8},{ts_num:.8},{ts_ex:.8},{e_err:.6e}",
                            t / tau_eq
                        );
                    }
                }

                println!(
                    "EQUIL,{corr_name},{int_name},{n_per_tau},{dt:.6e},{max_tg_err:.6e},{max_ts_err:.6e},{max_e_err:.6e}"
                );
            }
        }
    }
}

fn run_active_conduction_conservation() {
    let length = 1.0;
    let nx = 32;
    let np = 64;
    let phi = 0.14;
    let eps = 1.0 - phi;
    let rho0 = 1.2;
    let rho_s_cs = 2.0e4;
    let dt = 2.0e-5;
    let n_steps = 400;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: 2.0e-3,
        mu_g: 1.85e-5,
        k_g: 0.026,
        pr: 0.71,
    };

    for (order_name, use_muscl) in [("order1", false), ("muscl2", true)] {
        for (int_name, use_rk3, cfd_ticks) in [("euler", false, 1usize), ("rk3", true, 3usize)] {
            for (kern_name, kernel) in [
                ("nearest", DepositionKernel::NearestCell),
                ("trilinear", DepositionKernel::Trilinear),
            ] {
                let points = make_1d_peri_points(np, length, phi);
                let th_cfg = ThermalConfig {
                    dim: Dim::One,
                    conductivity: 25.0,
                    heat_capacity: Some(rho_s_cs),
                    initial_temperature: 300.0,
                    surface_correction: true,
                    dt: Some(dt),
                    ..Default::default()
                };
                let peri = build_peri_thermal_subapp(
                    &points,
                    1000.0,
                    dt,
                    th_cfg,
                    3.0 * (length / np as f64),
                    make_periodic_domain(length),
                );
                {
                    let reg_cell = peri
                        .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
                        .unwrap();
                    let reg_ref = reg_cell.borrow();
                    let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
                    let pd = reg.expect::<PeriAtom>("init");
                    let mut th = reg.expect_mut::<PeriThermalAtom>("init");
                    for i in 0..np {
                        let x = pd.ref_pos[i][0];
                        th.temperature[i] = 300.0 + 150.0 * (2.0 * PI * x).sin();
                    }
                }

                let cfd = make_periodic_cfd_app(
                    nx,
                    length,
                    eps,
                    rho0,
                    |x| 500.0 + 60.0 * (2.0 * PI * x).cos(),
                    dt,
                    use_rk3,
                    use_muscl,
                );
                let por_cfg = PorosityConfig {
                    kernel,
                    wrap: BoundaryWrap::ALL,
                    eps_min: 1e-6,
                };
                let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr.clone(), cfd_ticks, 1);

                let (eg0, es0) = read_energies(&parent);
                let e0 = eg0 + es0;
                let mut max_e_err = 0.0f64;
                let mut max_delta_eg = 0.0f64;

                let emit_trace = use_muscl && use_rk3 && kernel == DepositionKernel::Trilinear;
                if emit_trace {
                    println!(
                        "CONSERVE_TRACE,0,{eg0:.8},{es0:.8},{e0:.8},0.000000e+00"
                    );
                }

                for step in 1..=n_steps {
                    parent.run();
                    let (eg, es) = read_energies(&parent);
                    let etot = eg + es;
                    let e_err = (etot - e0).abs() / e0.abs();
                    max_e_err = max_e_err.max(e_err);
                    max_delta_eg = max_delta_eg.max((eg - eg0).abs());
                    if emit_trace && (step % 10 == 0 || step == n_steps) {
                        println!(
                            "CONSERVE_TRACE,{step},{eg:.8},{es:.8},{etot:.8},{e_err:.6e}"
                        );
                    }
                }

                println!(
                    "CONSERVE,{order_name},{int_name},{kern_name},{n_steps},{max_delta_eg:.6e},{max_e_err:.6e}"
                );
            }
        }
    }
}

fn main() {
    println!("# bench_f3_thermal_equilibration");
    run_equilibration_sweep();
    run_active_conduction_conservation();
}
