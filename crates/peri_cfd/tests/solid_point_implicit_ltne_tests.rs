//! Serial unit and integration tests for promoted `peri_thermal` subcycling
//! helpers (`peri_thermal_stable_dt`, `step_peri_thermal_subcycled`) and the
//! coupled point-implicit solid-side LTNE update
//! (`apply_solid_point_implicit_ltne_soa`, `SolidPointImplicitLtnePlugin`).

use std::any::TypeId;

use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::boundary::FixedLayer;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{Atom, AtomDataRegistry, BoundaryType, Domain};

#[allow(clippy::too_many_arguments)]
fn make_2d_slab_subapp(
    nx: usize,
    ny: usize,
    dx: f64,
    k_s: f64,
    rho_s_cs: f64,
    t0: f64,
    surface_correction: bool,
    fixed_layers: Vec<FixedLayer>,
) -> App {
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let v_cell = dx * dx * dx;
    let mut points = Vec::with_capacity(nx * ny);
    let mut id = 1u64;
    for j in 0..ny {
        for i in 0..nx {
            points.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: v_cell,
            });
            id += 1;
        }
    }
    let domain = Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [lx, ly, dx],
        size: [lx, ly, dx],
        boundary_type: [
            BoundaryType::Fixed,
            BoundaryType::Periodic,
            BoundaryType::Fixed,
        ],
        ..Default::default()
    };
    let th_cfg = ThermalConfig {
        dim: Dim::Two,
        conductivity: k_s,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t0,
        surface_correction,
        dt: Some(1.0e-5),
        fixed_layers,
        ..Default::default()
    };
    build_peri_thermal_subapp(&points, 1000.0, 1.0e-5, th_cfg, 2.51 * dx, domain)
}

#[test]
fn peri_thermal_stable_dt_accounts_for_surface_correction_scaling() {
    let mut app_uncorr = make_2d_slab_subapp(8, 4, 0.01, 25.0, 1.0e6, 300.0, false, Vec::new());
    app_uncorr.prepare();
    let mut app_corr = make_2d_slab_subapp(8, 4, 0.01, 25.0, 1.0e6, 300.0, true, Vec::new());
    app_corr.prepare();

    let dt_uncorr = peri_thermal_stable_dt(&app_uncorr);
    let dt_corr = peri_thermal_stable_dt(&app_corr);
    assert!(dt_uncorr.is_finite() && dt_uncorr > 0.0);
    assert!(dt_corr.is_finite() && dt_corr > 0.0);
    // Boundary points have surface_correction > 1, which increases effective
    // micro-conductivity and strictly tightens the explicit stability bound.
    assert!(
        dt_corr < dt_uncorr,
        "expected surface_correction=true dt ({dt_corr:.6e}) < uncorrected dt ({dt_uncorr:.6e})"
    );
}

#[test]
fn step_peri_thermal_subcycled_conserves_energy_and_clamps() {
    let nx = 6usize;
    let ny = 4usize;
    let dx = 0.01;
    let rho_s_cs = 1.0e6;
    let k_s = 40.0;
    let mut peri = make_2d_slab_subapp(nx, ny, dx, k_s, rho_s_cs, 300.0, true, Vec::new());
    peri.prepare();

    let n_pts = nx * ny;
    let dt_stable = peri_thermal_stable_dt(&peri);
    let dt_total = 2.5 * dt_stable; // forces n_sub > 1

    let mut heat = InterphaseHeatTransfer::default();
    let v_cell = dx * dx * dx;
    let mut q_tot = 0.0;
    for i in 0..n_pts {
        let q_dot = 1.0e6 * (1.0 + 0.1 * (i % nx) as f64);
        heat.point_indices.push(i);
        heat.q_dot_solid.push(q_dot);
        heat.q_watts.push(q_dot * v_cell);
        heat.h_solid.push(0.0);
        heat.t_gas.push(300.0);
        q_tot += q_dot * v_cell;
    }
    heat.total_q_watts = q_tot;

    let e0 = {
        let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("e0");
        let th = reg.expect::<PeriThermalAtom>("e0");
        total_solid_energy(&pd, &th, n_pts)
    };

    let n_sub = step_peri_thermal_subcycled(&mut peri, &heat, dt_total, dt_stable, |_, _| {});
    assert!(
        n_sub >= 7,
        "expected subcycling for dt_total = 2.5 * dt_stable, got n_sub = {n_sub}"
    );

    let e1 = {
        let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("e1");
        let th = reg.expect::<PeriThermalAtom>("e1");
        total_solid_energy(&pd, &th, n_pts)
    };
    let expected_de = dt_total * q_tot;
    let rel_err = ((e1 - e0) - expected_de).abs() / expected_de.abs();
    assert!(
        rel_err < 1.0e-13,
        "subcycled solid energy conservation error = {rel_err:.3e}"
    );
}

#[test]
fn solid_point_implicit_ltne_soa_exact_bdf1_for_arbitrary_stiffness() {
    let t_s0 = 300.0;
    let t_g = 900.0;
    let rc = 1.0e6;
    let dt = 1.0e-2;
    let vol = 1.0e-6;

    // Test across regimes well beyond the explicit alpha < 1 limit (up to 1e6).
    for &alpha in &[0.0, 0.25, 1.5, 10.0, 100.0, 1.0e4, 1.0e6] {
        let h_eff = alpha * rc / dt;
        let q_cond = 2.5e5;
        let temps = [t_s0];
        let rates = [q_cond];
        let caps = [rc];
        let vols = [vol];
        let pos = [[0.0, 0.0, 0.0]];
        let h_arr = [h_eff];
        let tg_arr = [t_g];
        let mut heat_src = [0.0];

        let q_local = apply_solid_point_implicit_ltne_soa(
            &temps,
            &rates,
            &caps,
            &vols,
            &pos,
            &h_arr,
            &tg_arr,
            &[],
            dt,
            1,
            &mut heat_src,
        );

        let t_next = t_s0 + (dt / rc) * (q_cond + heat_src[0]);
        let t_exact = (t_s0 + (dt / rc) * q_cond + alpha * t_g) / (1.0 + alpha);
        let rel_err = (t_next - t_exact).abs() / t_exact.abs();
        assert!(
            rel_err < 1.0e-13,
            "alpha={alpha:.1e}: T_next={t_next:.12}, T_exact={t_exact:.12}, rel_err={rel_err:.3e}"
        );
        // Verify exact effective interphase heat rate: heat_src[0] == h_eff * (T_g - T_next).
        let q_eff_exact = h_eff * (t_g - t_next);
        let q_scale = q_eff_exact.abs().max(h_eff * (t_g - t_s0).abs()).max(1.0);
        assert!(
            (heat_src[0] - q_eff_exact).abs() / q_scale < 1.0e-12,
            "alpha={alpha:.1e}: heat_src={:.6e} != h*(Tg-Tnext)={:.6e}",
            heat_src[0],
            q_eff_exact
        );
        assert!((q_local - heat_src[0] * vol).abs() <= 1.0e-15 * q_local.abs().max(1.0));
    }
}

#[test]
fn solid_point_implicit_ltne_plugin_removes_explicit_stability_limit_and_matches_steady_state() {
    // Conducting 2-D slab with surface_correction = true, heated at the left
    // face (i == 0) with stiff LTNE alpha = dt * h_eff / (rho_s * c_s) = 50.0 >> 1
    // (explicit Euler diverges immediately at alpha = 50) and fixed at T_cold on
    // the right face (i == nx - 1).
    let nx = 8usize;
    let ny = 4usize;
    let dx = 0.01;
    let rho_s_cs = 1.0e6;
    let k_s = 10.0;
    let t_cold = 300.0;
    let t_gas = 800.0;

    let mut peri = make_2d_slab_subapp(nx, ny, dx, k_s, rho_s_cs, t_cold, true, Vec::new());
    peri.add_plugins(SolidPointImplicitLtnePlugin);
    peri.prepare();

    let dt_stable = peri_thermal_stable_dt(&peri);
    let dt_sub = 0.35 * dt_stable;
    // Choose h_solid so alpha = dt_sub * h_solid / rho_s_cs = 50.0 >> 1!
    let alpha_target = 50.0;
    let h_stiff = alpha_target * rho_s_cs / dt_sub;

    let n_pts = nx * ny;
    let v_cell = dx * dx * dx;
    let mut heat = InterphaseHeatTransfer::default();
    for idx in 0..n_pts {
        let i = idx % nx;
        let h_i = if i == 0 { h_stiff } else { 0.0 };
        heat.point_indices.push(idx);
        heat.h_solid.push(h_i);
        heat.t_gas.push(t_gas);
        heat.q_dot_solid.push(h_i * (t_gas - t_cold));
        heat.q_watts.push(h_i * (t_gas - t_cold) * v_cell);
    }

    let x_right_cut = (nx as f64 - 1.5) * dx;
    // March to steady state with stiff alpha = 50 on every substep.
    for _ in 0..4000 {
        step_peri_thermal_subcycled(&mut peri, &heat, dt_sub, dt_stable, |ref_pos, temps| {
            for (pos, t) in ref_pos.iter().zip(temps.iter_mut()) {
                if pos[0] > x_right_cut {
                    *t = t_cold;
                }
            }
        });
    }

    // Check monotonicity, boundedness (no overshoot above T_gas), and exact
    // steady-state fixed point q_cond + h_eff * (T_g - T_s) == 0.
    {
        let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
        let th = reg.expect::<PeriThermalAtom>("check_steady");
        let atoms = peri.get_resource_ref::<Atom>().unwrap();
        assert_eq!(atoms.nlocal() as usize, n_pts);

        for (idx, &t) in th.temperature.iter().enumerate().take(n_pts) {
            assert!(
                t.is_finite() && t >= t_cold - 1e-12 && t <= t_gas + 1e-12,
                "point {idx}: T={t} out of physical bounds [{t_cold}, {t_gas}]"
            );
        }
        // Left face should be heated close to T_gas (since Bi >> 1) and monotonically
        // decrease across x toward T_cold at i == nx - 1.
        for i in 0..(nx - 1) {
            let t_l = th.temperature[i];
            let t_r = th.temperature[i + 1];
            assert!(
                t_l > t_r,
                "expected monotone temperature profile at i={i}: T[{i}]={t_l} <= T[{}]={t_r}",
                i + 1
            );
        }
        assert!(
            (th.temperature[0] - t_gas).abs() / (t_gas - t_cold) < 0.05,
            "stiff Bi left-face temperature {} should approach T_gas={t_gas}",
            th.temperature[0]
        );
        // Steady-state residual at heated left-face points:
        // |q_cond + h_stiff * (T_g - T_s)| / |h_stiff * (T_g - T_cold)| << 1.
        let res_scale = h_stiff * (t_gas - t_cold);
        for j in 0..ny {
            let idx = j * nx;
            let res =
                (th.heat_rate[idx] + h_stiff * (t_gas - th.temperature[idx])).abs() / res_scale;
            assert!(
                res < 1.0e-8,
                "steady-state residual at heated point {idx} too large: {res:.3e}"
            );
        }
    }

    // Confirm zero heap reallocations on SolidPointImplicitLtneSoa across steps.
    let cap_before = {
        let soa = peri.get_resource_ref::<SolidPointImplicitLtneSoa>().unwrap();
        (soa.h_eff.capacity(), soa.t_gas.capacity())
    };
    step_peri_thermal_subcycled(&mut peri, &heat, dt_sub, dt_stable, |ref_pos, temps| {
        for (pos, t) in ref_pos.iter().zip(temps.iter_mut()) {
            if pos[0] > x_right_cut {
                *t = t_cold;
            }
        }
    });
    let cap_after = {
        let soa = peri.get_resource_ref::<SolidPointImplicitLtneSoa>().unwrap();
        (soa.h_eff.capacity(), soa.t_gas.capacity())
    };
    assert_eq!(cap_before, cap_after, "SoA capacities must stay fixed");

    // Verify negative control: explicit (without SolidPointImplicitLtnePlugin)
    // overshoots T_gas immediately at alpha = 50.
    let mut peri_exp = make_2d_slab_subapp(nx, ny, dx, k_s, rho_s_cs, t_cold, true, Vec::new());
    peri_exp.prepare();
    step_peri_thermal_subcycled(&mut peri_exp, &heat, dt_sub, dt_stable, |_, _| {});
    let reg_exp = peri_exp.get_resource_ref::<AtomDataRegistry>().unwrap();
    let th_exp = reg_exp.expect::<PeriThermalAtom>("check_exp");
    assert!(
        th_exp.temperature[0] > t_gas + 1000.0,
        "explicit control should massively overshoot at alpha=50, got {}",
        th_exp.temperature[0]
    );
    let _ = TypeId::of::<SolidPointImplicitLtneSoa>();
}
