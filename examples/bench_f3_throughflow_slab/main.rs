//! Rung F3 Gate 2: Steady 1-D throughflow porous slab vs. classical
//! two-temperature (LTNE) analytical solution (Amiri & Vafai 1994; Nield &
//! Bejan 2017, §2.2), coupling:
//! - Volume-averaged compressible Euler (`VolumeAveragedMusclPlugin` + HLLC)
//! - Cited volumetric heat-transfer correlation (`WakaoKaguei`, Wakao et al. 1979)
//! - Nonlocal peridynamic solid conduction (`peri_thermal` with surface
//!   correction and odd-reflected `FixedLayerMode::Mirror` hot back face).

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_atom::{PeriAtom, PeriMaterialTable};
use peri_cfd::prelude::*;
use peri_thermal::boundary::{FixedLayer, Side};
use peri_thermal::kernel::Dim;
use peri_thermal::{
    compute_min_stable_dt, plane_crossing_heat_flux, PeriThermalAtom, ThermalConfig,
    ThermalTagIndex,
};
use soil_core::{Atom, AtomDataRegistry, BondStore, BoundaryType, Domain};

struct SlabCase {
    name: &'static str,
    nx: usize,
    d_p: f64,
    k_eff_s: f64,
    emit_profile: bool,
}

fn make_slab_domain(length: f64, extra_hi: f64) -> Domain {
    Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [length + extra_hi, 1.0, 1.0],
        size: [length + extra_hi, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    }
}

fn run_slab_case(case: &SlabCase) {
    let length = 0.1;
    let nx = case.nx;
    let dx = length / nx as f64;
    let m_ratio = 3usize;
    let horizon = (m_ratio as f64 + 0.01) * dx;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let t_in = 300.0;
    let t_hot = 400.0;
    let p_out = 101_325.0;
    let u_in = 5.0;
    let rho_in = p_out / (R_GAS * t_in);
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let mu_g = 1.85e-5;
    let k_g = 0.026;
    let pr = 0.71;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p: case.d_p,
        mu_g,
        k_g,
        pr,
    };

    // Intrinsic solid conductivity k_s = k_eff_s / phi (with surface_correction = true,
    // peri_thermal evaluates q_dot = k_s * d^2T_s/dx^2 on solid-volume basis, so bulk
    // conduction flux is phi * k_s * dT_s/dx = k_eff_s * dT_s/dx).
    let k_s = case.k_eff_s / phi;

    // Acoustic CFL timestep for compressible gas (T up to t_hot).
    let c_max = (gamma * R_GAS * t_hot).sqrt();
    let dt = 0.35 * dx / (u_in * (t_hot / t_in) + c_max);

    // Choose pseudo-transient solid volumetric heat capacity rho_s * c_s so that
    // the explicit PD thermal step is strictly stable at `dt` (dt < 0.5 * dt_stab)
    // and relaxes quickly to steady state (steady-state ODE is independent of rho_s * c_s).
    let h_solid_est = corr.h_per_solid_vol(rho_in, u_in, eps);
    let rc_cond = 2.0 * k_s * dt / (dx * dx);
    let rc_exch = 15.0 * h_solid_est * dt;
    let rho_s_cs = rc_cond.max(rc_exch);

    // Physical PD points in [0, L] plus `2 * m_ratio` fictitious mirror-collar points
    // in [L, L + 2*delta] to enforce T_s(L) = T_hot via odd reflection
    // (`FixedLayerMode::Mirror`) while giving every collar point bonded to a
    // physical point a complete symmetric 2*m_ratio family for surface correction.
    let n_phys = nx;
    let n_fict = 2 * m_ratio;
    let mut points = Vec::with_capacity(n_phys + n_fict);
    for i in 0..(n_phys + n_fict) {
        points.push(PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0, 0.0, 0.0],
            volume: phi * dx,
        });
    }

    let fixed_back = FixedLayer::mirror(0, Side::High, length, 2.0 * horizon, t_hot);
    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: k_s,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_in,
        surface_correction: true,
        dt: Some(dt),
        fixed_layers: vec![fixed_back],
        ..Default::default()
    };
    let domain = make_slab_domain(length, (n_fict as f64 + 1.0) * dx);
    let peri = build_peri_thermal_subapp(&points, 1000.0, dt, th_cfg, horizon, domain);
    // Initialize solid with a generic linear ramp matching the endpoint temperatures
    // (independent of the analytic exponential profile) to shorten transient decay.
    {
        let reg_c = peri
            .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
            .unwrap();
        let reg_ref = reg_c.borrow();
        let reg = reg_ref.downcast_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("init_ramp");
        let mut th = reg.expect_mut::<PeriThermalAtom>("init_ramp");
        for i in 0..n_phys {
            let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
            th.temperature[i] = t_in + (t_hot - t_in) * frac;
        }
        fixed_back.apply(&pd.ref_pos[..n_phys + n_fict], &mut th.temperature[..n_phys + n_fict]);
    }

    // Sanity check PD thermal stability bound.
    {
        let dt_stab = {
            let atoms_c = peri.resource_cell(std::any::TypeId::of::<Atom>()).unwrap();
            let reg_c = peri
                .resource_cell(std::any::TypeId::of::<AtomDataRegistry>())
                .unwrap();
            let table_c = peri
                .resource_cell(std::any::TypeId::of::<PeriMaterialTable>())
                .unwrap();
            let cfg_c = peri
                .resource_cell(std::any::TypeId::of::<ThermalConfig>())
                .unwrap();
            let dom_c = peri.resource_cell(std::any::TypeId::of::<Domain>()).unwrap();
            let atoms = atoms_c.borrow();
            let reg = reg_c.borrow();
            let table = table_c.borrow();
            let cfg = cfg_c.borrow();
            let dom = dom_c.borrow();
            let a = atoms.downcast_ref::<Atom>().unwrap();
            let r = reg.downcast_ref::<AtomDataRegistry>().unwrap();
            let pd = r.expect::<PeriAtom>("stab");
            let th = r.expect::<PeriThermalAtom>("stab");
            let bs = r.expect::<BondStore>("stab");
            let map = ThermalTagIndex::build(a);
            compute_min_stable_dt(
                a,
                &pd,
                &th,
                &bs,
                table.downcast_ref::<PeriMaterialTable>().unwrap(),
                cfg.downcast_ref::<ThermalConfig>().unwrap(),
                dom.downcast_ref::<Domain>().unwrap(),
                &map,
            )
        };
        assert!(
            dt < 0.8 * dt_stab,
            "dt={dt:.3e} exceeds PD thermal stability bound {dt_stab:.3e}"
        );
    }

    // Build 1-D compressible CFD sub-App with PorousSubsonicInflow / PorousPressureOutlet.
    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 1.0, 1.0],
        ..Default::default()
    };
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
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::MonotonizedCentral,
        ));

    let por_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };
    let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr, 3, 1);

    // March to steady state from linear-ramp initial condition.
    // Pseudo-transient diffusion scales as O(nx^2) steps; scale the per-interval
    // residual tolerance inversely with nx^2 so the remaining transient stays
    // well below the O(delta^2) spatial error at fine grids (N = 128).
    let max_steps = (100 * nx * nx).clamp(30_000, 1_800_000);
    let steady_tol = (1e-6 * (32.0 / nx as f64).powi(2)).min(1e-6);
    let check_interval = 500usize;
    let mut prev_tg = vec![t_in; nx];
    let mut prev_ts = vec![t_in; n_phys];
    let mut converged_step = max_steps;
    let mut final_res = 1.0f64;

    for step in 1..=max_steps {
        parent.run();
        if step % check_interval == 0 {
            let (cur_tg, cur_ts) = read_profiles(&parent, nx, n_phys, eps);
            let mut max_chg = 0.0f64;
            for i in 0..nx {
                max_chg = max_chg.max((cur_tg[i] - prev_tg[i]).abs() / (t_hot - t_in));
                max_chg = max_chg.max((cur_ts[i] - prev_ts[i]).abs() / (t_hot - t_in));
            }
            prev_tg = cur_tg;
            prev_ts = cur_ts;
            final_res = max_chg;
            if max_chg < steady_tol && step >= 2000 {
                converged_step = step;
                break;
            }
        }
    }

    // Measure steady-state mass flux mdot'' = eps * rho * u and profiles.
    let (xs, tg_num, ts_num, mdot_mean, mdot_rel_spread) =
        read_steady_diagnostics(&parent, nx, n_phys, eps);
    let mdot_cp = mdot_mean * c_p;
    // Wakao-Kaguei depends only on superficial mass flux mdot'' = eps * rho * u!
    let h_v = corr.bulk_hv(1.0, mdot_mean / eps, eps);
    let re_p = corr.reynolds_p(1.0, mdot_mean / eps, eps).unwrap();
    let nu = corr.nusselt(1.0, mdot_mean / eps, eps).unwrap();

    // Compute L2 and Linf errors vs. exact steady two-temperature analytical solution.
    let mut tg_l2_num = 0.0f64;
    let mut ts_l2_num = 0.0f64;
    let mut tg_linf = 0.0f64;
    let mut ts_linf = 0.0f64;
    let dt_scale = t_hot - t_in;

    for i in 0..nx {
        let (tg_ex, ts_ex) =
            steady_ltne_slab_analytic(xs[i], length, t_in, t_hot, mdot_cp, case.k_eff_s, h_v);
        let eg = (tg_num[i] - tg_ex).abs();
        let es = (ts_num[i] - ts_ex).abs();
        tg_l2_num += eg * eg;
        ts_l2_num += es * es;
        tg_linf = tg_linf.max(eg);
        ts_linf = ts_linf.max(es);

        if case.emit_profile {
            println!(
                "PROFILE,{},{},{:.6},{:.6},{:.6},{:.6},{:.6}",
                case.name, nx, xs[i], tg_num[i], tg_ex, ts_num[i], ts_ex
            );
        }
    }
    let tg_l2_rel = (tg_l2_num / nx as f64).sqrt() / dt_scale;
    let ts_l2_rel = (ts_l2_num / nx as f64).sqrt() / dt_scale;
    let tg_linf_rel = tg_linf / dt_scale;
    let ts_linf_rel = ts_linf / dt_scale;

    // Steady-state global energy balance: conductive flux entering at x = L vs gas enthalpy gain.
    let q_cond_in = read_back_plane_flux(&parent, length);
    let (tg_out_ex, _) =
        steady_ltne_slab_analytic(length, length, t_in, t_hot, mdot_cp, case.k_eff_s, h_v);
    let q_adv_num = mdot_cp * (tg_num[nx - 1] - t_in);
    let q_adv_ex = mdot_cp * (tg_out_ex - t_in);
    let flux_balance_err = (q_cond_in - q_adv_num).abs() / q_adv_ex.abs();

    println!(
        "SLAB,{},{},{:.4e},{:.2},{:.2},{:.3},{:.3},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{},{:.2e}",
        case.name,
        nx,
        case.d_p,
        case.k_eff_s,
        re_p,
        nu,
        h_v * length / mdot_cp,
        tg_l2_rel,
        ts_l2_rel,
        tg_linf_rel,
        ts_linf_rel,
        flux_balance_err,
        mdot_rel_spread,
        converged_step,
        final_res
    );
}

fn read_profiles(parent: &App, nx: usize, n_phys: usize, eps: f64) -> (Vec<f64>, Vec<f64>) {
    let eos = IdealGas::air();
    let tg = inspect_subapp_resource::<UniformMesh, Vec<f64>>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, Vec<f64>>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            (0..nx)
                .map(|i| {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    let u_intr = state.u[c] * (1.0 / eps);
                    eos.cons_to_prim(&u_intr).t
                })
                .collect()
        })
    });
    let ts = inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
        th.temperature[..n_phys].to_vec()
    });
    (tg, ts)
}

fn read_steady_diagnostics(
    parent: &App,
    nx: usize,
    n_phys: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64) {
    let eos = IdealGas::air();
    let (xs, tg, mdots) = inspect_subapp_resource::<UniformMesh, _>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, _>(parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            let mut xs = Vec::with_capacity(nx);
            let mut tg = Vec::with_capacity(nx);
            let mut mdots = Vec::with_capacity(nx);
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, ng, ng);
                xs.push(mesh.cell_centroid(c)[0]);
                let u_intr = state.u[c] * (1.0 / eps);
                let prim = eos.cons_to_prim(&u_intr);
                tg.push(prim.t);
                mdots.push(state.u[c].rho_u);
            }
            (xs, tg, mdots)
        })
    });
    let ts = inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(parent, "peri", |reg| {
        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
        th.temperature[..n_phys].to_vec()
    });
    let mdot_mean = mdots.iter().sum::<f64>() / mdots.len() as f64;
    let mdot_max_dev = mdots
        .iter()
        .map(|&m| (m - mdot_mean).abs() / mdot_mean.abs())
        .fold(0.0f64, f64::max);
    (xs, tg, ts, mdot_mean, mdot_max_dev)
}

fn read_back_plane_flux(parent: &App, length: f64) -> f64 {
    inspect_subapp_resource::<Atom, f64>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, f64>(parent, "peri", |reg| {
            inspect_subapp_resource::<PeriMaterialTable, f64>(parent, "peri", |table| {
                inspect_subapp_resource::<ThermalConfig, f64>(parent, "peri", |cfg| {
                    let pd = reg.expect::<PeriAtom>("PeriAtom");
                    let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
                    let bs = reg.expect::<BondStore>("BondStore");
                    let map = ThermalTagIndex::build(atoms);
                    // Plane x = length lies between the last physical point and the
                    // first fictitious FixedLayer point; heat flows in -x direction
                    // from hot back face into slab, so inward flux is -q_pd.
                    -plane_crossing_heat_flux(0, length, atoms, &pd, &th, &bs, table, cfg, &map)
                })
            })
        })
    })
}

fn main() {
    println!("# bench_f3_throughflow_slab");
    let cases = [
        // Grid + horizon refinement sweep (m = 3 fixed, delta = 3*dx -> 0)
        SlabCase {
            name: "low_ntu",
            nx: 16,
            d_p: 4.0e-3,
            k_eff_s: 80.0,
            emit_profile: false,
        },
        SlabCase {
            name: "low_ntu",
            nx: 32,
            d_p: 4.0e-3,
            k_eff_s: 80.0,
            emit_profile: false,
        },
        SlabCase {
            name: "low_ntu",
            nx: 64,
            d_p: 4.0e-3,
            k_eff_s: 80.0,
            emit_profile: true,
        },
        SlabCase {
            name: "low_ntu",
            nx: 128,
            d_p: 4.0e-3,
            k_eff_s: 80.0,
            emit_profile: false,
        },
        // LTNE regime sweep at N = 64
        SlabCase {
            name: "mid_ntu",
            nx: 64,
            d_p: 2.5e-3,
            k_eff_s: 150.0,
            emit_profile: true,
        },
        SlabCase {
            name: "high_ntu",
            nx: 64,
            d_p: 1.5e-3,
            k_eff_s: 300.0,
            emit_profile: true,
        },
    ];

    for c in &cases {
        run_slab_case(c);
    }
}
