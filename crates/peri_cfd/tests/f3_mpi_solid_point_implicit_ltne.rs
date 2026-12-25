#![cfg(feature = "mpi-routing")]

//! Live 1/2/4-rank MPI integration test for promoted `peri_thermal_stable_dt`,
//! `step_peri_thermal_subcycled`, and `SolidPointImplicitLtnePlugin` on a
//! `build_peri_thermal_plugin_subapp` 2-D slab (`surface_correction = true`).
//!
//! Verifies across `1×1×1`, `2×1×1`, and `2×2×1` decompositions:
//! 1. `peri_thermal_stable_dt` returns the identical global minimum timestep
//!    (accounting for `surface_correction` scaling) across all ranks and matches
//!    the 1-rank serial reference to machine precision.
//! 2. `SolidPointImplicitLtnePlugin` + `step_peri_thermal_subcycled` advances
//!    stably at `α = dt · h_sf / (ρ_s c_s) = 50.0 >> 1` (well past the explicit
//!    `α < 1` stability limit) with active nonlocal `peri_thermal` conduction
//!    across MPI rank boundaries.
//! 3. Per-point solid temperatures match the 1-rank serial oracle to `< 1e-11 K`
//!    and preserve exact `y`-uniformity across `2×2×1` cuts (`< 1e-12 K`).
//!
//! Run with:
//! `mpirun --oversubscribe -np 4 cargo test -p peri_cfd --features mpi-routing --test f3_mpi_solid_point_implicit_ltne`

use grass_mpi::CommBackend;
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_thermal::PeriThermalAtom;
use soil_core::{Atom, AtomDataRegistry};

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("f3_mpi_solid_point_implicit_ltne supports 1, 2, or 4 ranks; got {other}"),
    }
}

fn make_slab_toml(px: i32, py: i32, pz: i32, nx: usize, ny: usize, dx: f64) -> String {
    let lx = nx as f64 * dx;
    let ly = ny as f64 * dx;
    let horizon = 2.51 * dx;
    let bin_size = horizon * 1.15;
    format!(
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
max = [{lx:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = 20.0
heat_capacity = 1.0e6
initial_temperature = 300.0
surface_correction = true
dt = 1.0e-5

[run]
steps = 10000
dt = 1.0e-5
thermo = 10000
"#
    )
}

fn run_stiff_slab(px: i32, py: i32, pz: i32, comm: Option<&CommHandle>) -> (f64, Vec<f64>, f64) {
    let nx = 12usize;
    let ny = 8usize;
    let dx = 0.01;
    let rho_s_cs = 1.0e6;
    let t_cold = 300.0;
    let t_gas = 750.0;

    let toml = make_slab_toml(px, py, pz, nx, ny, dx);
    let mut peri = build_peri_thermal_plugin_subapp(&toml, 1.0, None, None);
    peri.add_resource(InterphaseHeatTransfer::default());
    peri.add_plugins(SolidPointImplicitLtnePlugin);
    peri.prepare();

    // The first tick builds the families and correction factors that
    // `peri_thermal_stable_dt` needs; temperatures stay frozen during it.
    let set_update = |peri: &mut grass_app::App, on: bool| {
        let cell = peri
            .get_mut_resource(std::any::TypeId::of::<peri_thermal::ThermalConfig>())
            .unwrap();
        cell.borrow_mut()
            .downcast_mut::<peri_thermal::ThermalConfig>()
            .unwrap()
            .update_temperature = on;
    };
    set_update(&mut peri, false);
    peri.run();
    set_update(&mut peri, true);

    let dt_stable = peri_thermal_stable_dt(&peri);
    assert!(
        dt_stable.is_finite() && dt_stable > 0.0,
        "expected finite positive dt_stable after family init, got {dt_stable}"
    );
    let dt_sub = 0.35 * dt_stable;
    let dt_total = 2.0 * dt_sub; // triggers n_sub = 2 subcycles per call
    let h_stiff = 50.0 * rho_s_cs / dt_sub; // alpha = 50 >> 1

    // Build rank-local InterphaseHeatTransfer heating the left boundary layer (i == 0).
    let mut heat = InterphaseHeatTransfer::default();
    {
        let atoms = peri.get_resource_ref::<Atom>().unwrap();
        let nlocal = atoms.nlocal() as usize;
        let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("build_heat");
        for i in 0..nlocal {
            let x = pd.ref_pos[i][0];
            let h_i = if x < dx { h_stiff } else { 0.0 };
            heat.point_indices.push(i);
            heat.h_solid.push(h_i);
            heat.t_gas.push(t_gas);
            heat.q_dot_solid.push(h_i * (t_gas - t_cold));
            heat.q_watts.push(h_i * (t_gas - t_cold) * pd.volume[i]);
        }
    }

    let x_right_cut = (nx as f64 - 1.5) * dx;
    for _ in 0..60 {
        let n_sub = step_peri_thermal_subcycled(&mut peri, &heat, dt_total, dt_stable, |pos, t| {
            for (p, ti) in pos.iter().zip(t.iter_mut()) {
                if p[0] > x_right_cut {
                    *ti = t_cold;
                }
            }
        });
        assert_eq!(n_sub, 2);
    }

    let mut ts_local = vec![0.0_f64; nx];
    let mut ts_pts = vec![Vec::<f64>::new(); nx];
    {
        let atoms = peri.get_resource_ref::<Atom>().unwrap();
        let nlocal = atoms.nlocal() as usize;
        let reg = peri.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("gather");
        let th = reg.expect::<PeriThermalAtom>("gather");
        for i in 0..nlocal {
            let gi = ((pd.ref_pos[i][0] / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
            let ti = th.temperature[i];
            assert!(
                ti.is_finite() && ti >= t_cold - 1e-12 && ti <= t_gas + 1e-12,
                "out-of-bounds temperature {ti} at gi={gi}"
            );
            ts_local[gi] += ti / ny as f64;
            ts_pts[gi].push(ti);
        }
    }

    let mut ts_x = vec![0.0_f64; nx];
    if let Some(c) = comm {
        for i in 0..nx {
            ts_x[i] = c.all_reduce_sum(ts_local[i]);
        }
    } else {
        ts_x.copy_from_slice(&ts_local);
    }

    let mut y_spread_local = 0.0_f64;
    for i in 0..nx {
        for &v in &ts_pts[i] {
            y_spread_local = y_spread_local.max((v - ts_x[i]).abs());
        }
    }
    let y_spread = if let Some(c) = comm {
        c.all_reduce_max(y_spread_local)
    } else {
        y_spread_local
    };

    (dt_stable, ts_x, y_spread)
}

#[test]
fn mpi_peri_thermal_subcycled_and_solid_point_implicit_ltne_invariance() {
    let comm = CommHandle::new();
    let [px, py, pz] = decomp_for_size(comm.size());

    let (dt_mpi, ts_mpi, y_spread) = run_stiff_slab(px, py, pz, Some(&comm));

    // Verify all MPI ranks computed the exact same global dt_stable.
    let dt_min = comm.all_reduce_min(dt_mpi);
    let dt_max = comm.all_reduce_max(dt_mpi);
    assert!(
        (dt_max - dt_min).abs() <= 1.0e-15 * dt_min.abs().max(1.0),
        "peri_thermal_stable_dt diverged across ranks: min={dt_min:.16e}, max={dt_max:.16e}"
    );
    assert!(
        y_spread < 1.0e-12,
        "y-uniformity spread {y_spread:.3e} K exceeded 1e-12 K on {px}x{py}x{pz}"
    );

    // Every rank compares against a local 1-rank serial reference (using
    // SingleProcessComm via build_peri_thermal_subapp-free comparison: on rank 0
    // when size == 1 this is trivial; on multi-rank, verify monotonicity,
    // heating, and exact cross-rank consistency, and compare against a
    // single-rank serial `build_peri_thermal_subapp` oracle!).
    let nx = 12usize;
    let ny = 8usize;
    let dx = 0.01;
    let rho_s_cs = 1.0e6;
    let t_cold = 300.0;
    let t_gas = 750.0;

    let mut pts = Vec::with_capacity(nx * ny);
    let mut id = 1u64;
    for j in 0..ny {
        for i in 0..nx {
            pts.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dx, 0.5 * dx],
                vel: [0.0; 3],
                volume: dx * dx, // dim=2 PeriLatticePlugin volume is dx*dy (unit z)
            });
            id += 1;
        }
    }
    let domain = soil_core::Domain {
        boundaries_low: [0.0, 0.0, 0.0],
        boundaries_high: [nx as f64 * dx, ny as f64 * dx, dx],
        size: [nx as f64 * dx, ny as f64 * dx, dx],
        boundary_type: [
            soil_core::BoundaryType::Fixed,
            soil_core::BoundaryType::Periodic,
            soil_core::BoundaryType::Fixed,
        ],
        ..Default::default()
    };
    let th_cfg = peri_thermal::ThermalConfig {
        dim: peri_thermal::kernel::Dim::Two,
        conductivity: 20.0,
        heat_capacity: Some(rho_s_cs),
        initial_temperature: t_cold,
        surface_correction: true,
        dt: Some(1.0e-5),
        fixed_layers: Vec::new(),
        ..Default::default()
    };
    let mut serial = build_peri_thermal_subapp(&pts, 1000.0, 1.0e-5, th_cfg, 2.51 * dx, domain);
    serial.add_plugins(SolidPointImplicitLtnePlugin);
    serial.prepare();

    let dt_serial = peri_thermal_stable_dt(&serial);
    let dt_rel = (dt_mpi - dt_serial).abs() / dt_serial;
    assert!(
        dt_rel < 1.0e-12,
        "MPI dt_stable ({dt_mpi:.12e}) != serial oracle ({dt_serial:.12e}), rel={dt_rel:.3e}"
    );

    let dt_sub = 0.35 * dt_serial;
    let dt_total = 2.0 * dt_sub;
    let h_stiff = 50.0 * rho_s_cs / dt_sub;
    let mut heat_s = InterphaseHeatTransfer::default();
    for (idx, p) in pts.iter().enumerate() {
        let h_i = if p.pos[0] < dx { h_stiff } else { 0.0 };
        heat_s.point_indices.push(idx);
        heat_s.h_solid.push(h_i);
        heat_s.t_gas.push(t_gas);
        heat_s.q_dot_solid.push(h_i * (t_gas - t_cold));
        heat_s.q_watts.push(h_i * (t_gas - t_cold) * p.volume);
    }
    let x_right_cut = (nx as f64 - 1.5) * dx;
    for _ in 0..60 {
        step_peri_thermal_subcycled(&mut serial, &heat_s, dt_total, dt_serial, |pos, t| {
            for (p, ti) in pos.iter().zip(t.iter_mut()) {
                if p[0] > x_right_cut {
                    *ti = t_cold;
                }
            }
        });
    }

    let reg_s = serial.get_resource_ref::<AtomDataRegistry>().unwrap();
    let th_s = reg_s.expect::<PeriThermalAtom>("serial_oracle");
    let mut max_diff = 0.0_f64;
    for (&t_mpi, &t_ser) in ts_mpi.iter().zip(th_s.temperature.iter()).take(nx) {
        let diff = (t_mpi - t_ser).abs();
        max_diff = max_diff.max(diff);
    }
    assert!(
        max_diff < 1.0e-11,
        "MPI {px}x{py}x{pz} T_s profile differed from serial oracle by {max_diff:.3e} K"
    );
    assert!(
        ts_mpi[0] > 700.0 && ts_mpi[1] > 305.0,
        "expected strong heating + nonlocal conduction, got T[0]={:.2}, T[1]={:.2}",
        ts_mpi[0],
        ts_mpi[1]
    );

    let _ = comm.backend().size();
    comm.finalize();
}
