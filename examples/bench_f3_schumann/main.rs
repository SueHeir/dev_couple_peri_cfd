//! Rung F3 Gate 3: Transient zero-conduction Schumann (1929) step-response
//! validation benchmark.
//!
//! Reference: T. E. W. Schumann (1929), "Heat transfer: a liquid flowing
//! through a porous prism," *Journal of the Franklin Institute* 208(3),
//! 405–416, doi:10.1016/S0016-0032(29)91186-8.
//!
//! Couples the volume-averaged compressible Euler solver
//! (`VolumeAveragedMusclPlugin` + HLLC + TVD-RK3) with the peridynamic thermal
//! sub-App (`peri_thermal`, zero solid conductivity `k_s = 0`) through the
//! conservative interphase heat-exchange seam (`couple_peri_cfd_thermal`).
//!
//! Governing dimensionless PDEs in the low-Mach, small-ΔT, zero-conduction
//! limit:
//!
//! ```text
//!   ∂Θ_g / ∂y = -(Θ_g - Θ_s)
//!   ∂Θ_s / ∂z = +(Θ_g - Θ_s)
//! ```
//!
//! where
//! - `y = h_v * x / (m_dot'' * c_p)` is the local number of transfer units,
//! - `z = (h_v / (φ * ρ_s * c_s)) * (t - x / u_g)` is the retarded
//!   dimensionless time (`z < 0` ahead of the advective front `x = u_g * t`),
//! - `Θ_g = (T_g - T_0) / (T_in - T_0)`, `Θ_s = (T_s - T_0) / (T_in - T_0)`.
//!
//! Exact Bessel-series solution (Schumann 1929, eqs. 10–13) for `y >= 0, z >= 0`:
//!
//! ```text
//!   Θ_s(y, z) = exp(-(y+z)) * Σ_{m=1}^∞ (z/y)^(m/2) I_m(2 sqrt(y z))
//!   Θ_g(y, z) = Θ_s(y, z) + exp(-(y+z)) * I_0(2 sqrt(y z))
//! ```
//!
//! and for `z > y`, the complementary form with `(y/z)^(m/2) < 1` avoids
//! cancellation and keeps every series term positive and geometrically decaying.

use std::time::Instant;

use cfd_boundary::{BoundaryRegistry, Periodic, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{AtomDataRegistry, BoundaryType, Domain};

// ─── Exact Schumann (1929) Bessel-series analytical solution ─────────────────

/// Compute exponentially scaled modified Bessel functions
/// `I_m_scaled(w) = exp(-w) * I_m(w)` for `m = 0..=m_max` via Miller's
/// downward recurrence normalized by `I_0(w) + 2 Σ_{m=1}^∞ I_m(w) = exp(w)`.
fn bessel_i_scaled_all(w: f64, m_max: usize) -> Vec<f64> {
    if w == 0.0 {
        let mut out = vec![0.0; m_max + 1];
        out[0] = 1.0;
        return out;
    }
    let m_top = (m_max + 40).max((w + 40.0 + 10.0 * w.sqrt()).ceil() as usize);
    let mut vals = vec![0.0f64; m_top + 2];
    vals[m_top] = 1.0e-300;
    let inv_w = 1.0 / w;
    for m in (1..=m_top).rev() {
        let next = (2.0 * m as f64) * inv_w * vals[m] + vals[m + 1];
        vals[m - 1] = next;
        // Rescale if approaching f64 overflow (1e250).
        if next > 1.0e250 {
            let scale = 1.0e-250;
            for v in vals[(m - 1)..=m_top].iter_mut() {
                *v *= scale;
            }
        }
    }
    let mut norm = vals[0];
    for &v in vals[1..=m_top].iter() {
        norm += 2.0 * v;
    }
    let inv_norm = 1.0 / norm;
    vals[..=m_max].iter().map(|&v| v * inv_norm).collect()
}

/// Exact Schumann (1929) dimensionless gas and solid temperatures
/// `(Θ_g(y, z), Θ_s(y, z))` for `y >= 0` and any real `z`.
fn schumann_analytic(y: f64, z: f64) -> (f64, f64) {
    debug_assert!(y >= 0.0);
    if z < 0.0 {
        return (0.0, 0.0);
    }
    if y == 0.0 {
        return (1.0, 1.0 - (-z).exp());
    }
    if z == 0.0 {
        return ((-y).exp(), 0.0);
    }

    let sy = y.sqrt();
    let sz = z.sqrt();
    let w = 2.0 * sy * sz;
    let diff = sy - sz;
    let env = (-diff * diff).exp();

    let m_max = (w + 60.0 + 12.0 * w.sqrt()).ceil() as usize;
    let ive = bessel_i_scaled_all(w, m_max);

    if z <= y {
        let r = sz / sy; // <= 1
        let mut r_pow = r;
        let mut sum = 0.0f64;
        for &im in ive[1..=m_max].iter() {
            let term = r_pow * im;
            sum += term;
            r_pow *= r;
            if term < 1.0e-17 * (sum + 1.0e-30) {
                break;
            }
        }
        let theta_s = env * sum;
        let theta_g = theta_s + env * ive[0];
        (theta_g.clamp(0.0, 1.0), theta_s.clamp(0.0, 1.0))
    } else {
        let r = sy / sz; // < 1
        let mut r_pow = r;
        let mut sum = 0.0f64;
        for &im in ive[1..=m_max].iter() {
            let term = r_pow * im;
            sum += term;
            r_pow *= r;
            if term < 1.0e-17 * (sum + 1.0e-30) {
                break;
            }
        }
        let theta_g = 1.0 - env * sum;
        let theta_s = theta_g - env * ive[0];
        (theta_g.clamp(0.0, 1.0), theta_s.clamp(0.0, 1.0))
    }
}

/// Verify Schumann analytical evaluator identities (duality, boundary limits,
/// and PDE residuals) to catch any implementation bug before running cases.
fn verify_schumann_analytic() {
    for &y in &[0.0, 0.5, 1.0, 2.0, 4.0, 8.0] {
        let (tg0, ts0) = schumann_analytic(y, 0.0);
        assert!((tg0 - (-y).exp()).abs() < 1e-14);
        assert!(ts0.abs() < 1e-14);

        let (tg_in, ts_in) = schumann_analytic(0.0, y);
        assert!((tg_in - 1.0).abs() < 1e-14);
        assert!((ts_in - (1.0 - (-y).exp())).abs() < 1e-14);
    }

    for &y in &[0.3, 1.0, 2.0, 4.0, 6.0] {
        for &z in &[0.2, 1.0, 2.0, 3.5, 6.0] {
            let (tg_yz, ts_yz) = schumann_analytic(y, z);
            let (tg_zy, _ts_zy) = schumann_analytic(z, y);
            // Exact Schumann duality: Θ_s(y, z) + Θ_g(z, y) = 1.
            assert!(
                (ts_yz + tg_zy - 1.0).abs() < 1e-13,
                "duality failed at ({y}, {z}): {} vs 1",
                ts_yz + tg_zy
            );

            // Central-difference PDE check.
            let h = 1.0e-5;
            let (tg_yp, _) = schumann_analytic(y + h, z);
            let (tg_ym, _) = schumann_analytic(y - h, z);
            let dtg_dy = (tg_yp - tg_ym) / (2.0 * h);
            assert!(
                (dtg_dy + (tg_yz - ts_yz)).abs() < 1e-8,
                "gas PDE residual at ({y}, {z})"
            );

            let (_, ts_zp) = schumann_analytic(y, z + h);
            let (_, ts_zm) = schumann_analytic(y, z - h);
            let dts_dz = (ts_zp - ts_zm) / (2.0 * h);
            assert!(
                (dts_dz - (tg_yz - ts_yz)).abs() < 1e-8,
                "solid PDE residual at ({y}, {z})"
            );
        }
    }
}

// ─── Benchmark configuration & runner ────────────────────────────────────────

#[derive(Clone, Copy)]
enum ClosureMode {
    /// Exact constant volumetric heat-transfer coefficient `h_v = φ h_sf a_s`.
    ConstantHv,
    /// Dynamic Wakao, Kaguei & Funazkri (1979) correlation calibrated to target NTU.
    WakaoKaguei,
}

struct SchumannCase {
    name: &'static str,
    nx: usize,
    ntu_target: f64,
    z_max: f64,
    closure: ClosureMode,
    emit_profiles: bool,
    emit_breakthrough: bool,
}

fn make_slab_domain(length: f64) -> Domain {
    Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [length, 1.0, 1.0],
        size: [length, 1.0, 1.0],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Periodic,
        ],
        ..Default::default()
    }
}

/// Solve for the equivalent sphere diameter `d_p` such that `WakaoKaguei`
/// produces `bulk_hv == h_v_target` at `(rho_ref, u_ref, eps)`.
fn solve_wakao_dp_for_hv(
    h_v_target: f64,
    rho_ref: f64,
    u_ref: f64,
    eps: f64,
    mu_g: f64,
    k_g: f64,
    pr: f64,
) -> f64 {
    let mut lo = 1.0e-5_f64;
    let mut hi = 1.0e-1_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let c = HeatTransferCorrelation::WakaoKaguei {
            d_p: mid,
            mu_g,
            k_g,
            pr,
        };
        if c.bulk_hv(rho_ref, u_ref, eps) > h_v_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn run_schumann_case(case: &SchumannCase) {
    let t_wall_start = Instant::now();

    let length = 0.10; // [m]
    let nx = case.nx;
    let dx = length / nx as f64;
    let phi = 0.14;
    let eps = 1.0 - phi;

    // Low-Mach, small-ΔT regime so gas density and velocity stay constant to
    // ~0.033% across the thermal wave, cleanly isolating Schumann (1929) physics
    // while running the full compressible volume-averaged Euler solver.
    let t_0 = 300.0; // [K]
    let delta_t = 0.1; // [K]
    let t_in = t_0 + delta_t;
    let p_out = 101_325.0; // [Pa]
    let u_in = 10.0; // [m/s] (Ma ≈ 0.029)
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let rho_0 = p_out / (R_GAS * t_0);
    let rho_in = p_out / (R_GAS * t_in);
    let rho_ref = 0.5 * (rho_0 + rho_in);
    let mdot_ref = eps * rho_ref * u_in;
    let mdot_cp = mdot_ref * c_p;

    let h_v_target = case.ntu_target * mdot_cp / length;
    let mu_g = 1.85e-5;
    let k_g = 0.026;
    let pr = 0.71;

    let (corr, h_v_eff, re_p_ref, nu_ref) = match case.closure {
        ClosureMode::ConstantHv => {
            let h_per_solid = h_v_target / phi;
            let corr = HeatTransferCorrelation::ConstantSurface {
                h_sf: h_per_solid,
                a_s: 1.0,
            };
            (corr, h_v_target, 0.0, 0.0)
        }
        ClosureMode::WakaoKaguei => {
            let d_p = solve_wakao_dp_for_hv(h_v_target, rho_ref, u_in, eps, mu_g, k_g, pr);
            let corr = HeatTransferCorrelation::WakaoKaguei {
                d_p,
                mu_g,
                k_g,
                pr,
            };
            let hv = corr.bulk_hv(rho_ref, u_in, eps);
            let re_p = corr.reynolds_p(rho_ref, u_in, eps).unwrap();
            let nu = corr.nusselt(rho_ref, u_in, eps).unwrap();
            (corr, hv, re_p, nu)
        }
    };

    let ntu_eff = h_v_eff * length / mdot_cp;

    // Choose solid thermal timescale τ_s = φ ρ_s c_s / h_v = t_transit = L / u_in
    // so the thermal wave crosses the slab cleanly within a few gas transit times
    // while keeping explicit Forward-Euler solid integration strictly accurate
    // (dt / τ_s ~ 1e-4).
    let t_transit = length / u_in;
    let tau_s = t_transit;
    let rho_s_cs = h_v_eff * tau_s / phi;

    // Acoustic CFL timestep for compressible gas.
    let c_max = (gamma * R_GAS * t_in).sqrt();
    let dt_cfl = 0.35 * dx / (u_in + c_max);

    // Choose integer steps per unit Δz = 1.0 so snapshot times land cleanly.
    let steps_per_tau = (tau_s / dt_cfl).ceil() as usize;
    let dt = tau_s / steps_per_tau as f64;
    assert!(dt <= dt_cfl * 1.0001);
    assert!(dt / tau_s < 0.01, "solid explicit step not resolved");

    let t_max = t_transit + case.z_max * tau_s;
    let total_steps = (t_max / dt).round() as usize;

    // Cell-centered PD points with zero solid conductivity k_s = 0.
    // Horizon > 0 exercises the full `peri_thermal` bond loop with k_s = 0.
    let horizon = 3.01 * dx;
    let points: Vec<PeriPoint> = (0..nx)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5, 0.5],
            vel: [0.0, 0.0, 0.0],
            volume: phi * dx,
        })
        .collect();

    let th_cfg = ThermalConfig {
        dim: Dim::One,
        conductivity: 0.0,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_0,
        surface_correction: false,
        dt: Some(dt),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let domain = make_slab_domain(length);
    let peri = build_peri_thermal_subapp(&points, 1000.0, dt, th_cfg, horizon, domain);

    // Build 1-D compressible CFD sub-App with step inflow T_in = T_0 + ΔT.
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
            eos.prim_to_cons(&PrimVar::new(rho_0, u_in, 0.0, 0.0, p_out, t_0)) * eps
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

    // Spatial snapshot times where z(L, t) = z_ref in {1.0, 2.0, 3.0} (all > 0,
    // so the initial contact front has cleared the slab and profiles are smooth).
    let snap_z_refs = [1.0_f64, 2.0_f64, 3.0_f64];
    let snap_steps: Vec<(f64, usize)> = snap_z_refs
        .iter()
        .filter(|&&zr| zr <= case.z_max + 1e-9)
        .map(|&zr| (zr, ((t_transit + zr * tau_s) / dt).round() as usize))
        .collect();

    // Breakthrough sampling interval (~120 samples over [0, t_max]).
    let bt_stride = (total_steps / 120).max(1);
    let x_out = (nx as f64 - 0.5) * dx;
    let y_out = ntu_eff * (x_out / length);

    let eos = IdealGas::air();

    let mut snap_tg_l2_max = 0.0f64;
    let mut snap_ts_l2_max = 0.0f64;
    let mut snap_tg_linf_max = 0.0f64;
    let mut snap_ts_linf_max = 0.0f64;

    let mut bt_tg_sq = 0.0f64;
    let mut bt_ts_sq = 0.0f64;
    let mut bt_cnt = 0usize;

    for step in 1..=total_steps {
        parent.run();
        let t_now = step as f64 * dt;

        // Outlet breakthrough probe (last interior cell x_out = L - dx/2).
        if step % bt_stride == 0 || step == total_steps {
            let tg_out = inspect_subapp_resource::<UniformMesh, f64>(&parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, f64>(&parent, "cfd", |reg| {
                    let st = reg.expect::<CfdState>("CfdState");
                    let ng = mesh.n_ghost();
                    let c = mesh.idx_raw(nx - 1 + ng, ng, ng);
                    eos.cons_to_prim(&(st.u[c] * (1.0 / eps))).t
                })
            });
            let ts_out = inspect_subapp_resource::<AtomDataRegistry, f64>(&parent, "peri", |reg| {
                let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
                th.temperature[nx - 1]
            });

            let z_out = (t_now - x_out / u_in) / tau_s;
            let th_g_num = (tg_out - t_0) / delta_t;
            let th_s_num = (ts_out - t_0) / delta_t;
            let (th_g_ex, th_s_ex) = schumann_analytic(y_out, z_out);

            // Evaluate breakthrough L2 after the initial contact-front smearing
            // window (z_out >= 0.25) so we test the smooth Bessel-series response.
            if z_out >= 0.25 {
                bt_tg_sq += (th_g_num - th_g_ex).powi(2);
                bt_ts_sq += (th_s_num - th_s_ex).powi(2);
                bt_cnt += 1;
            }

            if case.emit_breakthrough {
                println!(
                    "BREAKTHROUGH,{},{},{:.14},{:.14},{:.14},{:.14},{:.14},{:.14}",
                    case.name, nx, y_out, z_out, th_g_num, th_g_ex, th_s_num, th_s_ex
                );
            }
        }

        // Spatial profile snapshots at z_ref in {1.0, 2.0, 3.0}.
        for &(z_ref, s_target) in &snap_steps {
            if step == s_target {
                let tg_vec =
                    inspect_subapp_resource::<UniformMesh, Vec<f64>>(&parent, "cfd", |mesh| {
                        inspect_subapp_resource::<FieldRegistry, Vec<f64>>(&parent, "cfd", |reg| {
                            let st = reg.expect::<CfdState>("CfdState");
                            let ng = mesh.n_ghost();
                            (0..nx)
                                .map(|i| {
                                    let c = mesh.idx_raw(i + ng, ng, ng);
                                    eos.cons_to_prim(&(st.u[c] * (1.0 / eps))).t
                                })
                                .collect()
                        })
                    });
                let ts_vec = inspect_subapp_resource::<AtomDataRegistry, Vec<f64>>(
                    &parent,
                    "peri",
                    |reg| {
                        let th = reg.expect::<PeriThermalAtom>("PeriThermalAtom");
                        th.temperature[..nx].to_vec()
                    },
                );

                let mut tg_sq = 0.0f64;
                let mut ts_sq = 0.0f64;
                let mut tg_linf = 0.0f64;
                let mut ts_linf = 0.0f64;

                for i in 0..nx {
                    let x = (i as f64 + 0.5) * dx;
                    let y = ntu_eff * (x / length);
                    let z = (t_now - x / u_in) / tau_s;
                    let th_g_num = (tg_vec[i] - t_0) / delta_t;
                    let th_s_num = (ts_vec[i] - t_0) / delta_t;
                    let (th_g_ex, th_s_ex) = schumann_analytic(y, z);

                    let eg = (th_g_num - th_g_ex).abs();
                    let es = (th_s_num - th_s_ex).abs();
                    tg_sq += eg * eg;
                    ts_sq += es * es;
                    tg_linf = tg_linf.max(eg);
                    ts_linf = ts_linf.max(es);

                    if case.emit_profiles {
                        println!(
                            "PROFILE,{},{},{:.2},{:.10},{:.14},{:.14},{:.14},{:.14},{:.14}",
                            case.name, nx, z_ref, x, y, th_g_num, th_g_ex, th_s_num, th_s_ex
                        );
                    }
                }

                let tg_l2 = (tg_sq / nx as f64).sqrt();
                let ts_l2 = (ts_sq / nx as f64).sqrt();
                snap_tg_l2_max = snap_tg_l2_max.max(tg_l2);
                snap_ts_l2_max = snap_ts_l2_max.max(ts_l2);
                snap_tg_linf_max = snap_tg_linf_max.max(tg_linf);
                snap_ts_linf_max = snap_ts_linf_max.max(ts_linf);

                println!(
                    "SNAPSHOT,{},{},{:.2},{:.6},{:.6e},{:.6e},{:.6e},{:.6e}",
                    case.name, nx, z_ref, ntu_eff, tg_l2, ts_l2, tg_linf, ts_linf
                );
            }
        }
    }

    let bt_tg_l2 = if bt_cnt > 0 {
        (bt_tg_sq / bt_cnt as f64).sqrt()
    } else {
        f64::NAN
    };
    let bt_ts_l2 = if bt_cnt > 0 {
        (bt_ts_sq / bt_cnt as f64).sqrt()
    } else {
        f64::NAN
    };
    let wall_s = t_wall_start.elapsed().as_secs_f64();

    println!(
        "SUMMARY,{},{},{:.6},{:.2},{:.2},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{},{:.3}",
        case.name,
        nx,
        ntu_eff,
        re_p_ref,
        nu_ref,
        snap_tg_l2_max,
        snap_ts_l2_max,
        snap_tg_linf_max,
        snap_ts_linf_max,
        bt_tg_l2,
        bt_ts_l2,
        total_steps,
        wall_s
    );
}

fn main() {
    verify_schumann_analytic();

    println!("# Rung F3 Gate 3: Transient zero-conduction Schumann (1929) step-response validation");
    println!("# SUMMARY,name,nx,ntu,re_p,nu,snap_tg_l2_max,snap_ts_l2_max,snap_tg_linf_max,snap_ts_linf_max,bt_tg_l2,bt_ts_l2,steps,wall_s");
    println!("# SNAPSHOT,name,nx,z_ref,ntu,tg_l2,ts_l2,tg_linf,ts_linf");
    println!("# PROFILE,name,nx,z_ref,x,y,tg_num,tg_ex,ts_num,ts_ex");
    println!("# BREAKTHROUGH,name,nx,y_out,z_out,tg_num,tg_ex,ts_num,ts_ex");

    // 1. Grid convergence sweep at NTU = 2.0 (ConstantSurface).
    for &nx in &[32usize, 64, 128, 256] {
        run_schumann_case(&SchumannCase {
            name: "ntu2",
            nx,
            ntu_target: 2.0,
            z_max: 5.0,
            closure: ClosureMode::ConstantHv,
            emit_profiles: nx == 128,
            emit_breakthrough: nx == 128,
        });
    }

    // 2. Multi-NTU regime sweep at N_x = 128 (NTU = 1.0, 4.0) + live Wakao-Kaguei.
    run_schumann_case(&SchumannCase {
        name: "ntu1",
        nx: 128,
        ntu_target: 1.0,
        z_max: 5.0,
        closure: ClosureMode::ConstantHv,
        emit_profiles: true,
        emit_breakthrough: true,
    });
    run_schumann_case(&SchumannCase {
        name: "ntu4",
        nx: 128,
        ntu_target: 4.0,
        z_max: 6.0,
        closure: ClosureMode::ConstantHv,
        emit_profiles: true,
        emit_breakthrough: true,
    });
    run_schumann_case(&SchumannCase {
        name: "wakao_ntu2",
        nx: 128,
        ntu_target: 2.0,
        z_max: 5.0,
        closure: ClosureMode::WakaoKaguei,
        emit_profiles: false,
        emit_breakthrough: true,
    });
}
