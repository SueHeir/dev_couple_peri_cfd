//! Family size and conduction of the thermo-mechanical solid in two and three dimensions.

use grass_app::prelude::*;
use peri_atom::PeriAtom;
use peri_cfd::deposit::PeriPoint;
use peri_cfd::solid::{build_thermo_mechanical_peri_subapp, ClampCollar, StateSolidSpec};
use peri_state::StateConfig;
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::{AtomDataRegistry, BondStore};

const DX: f64 = 0.01;
const K: f64 = 2.0;

/// Periodic lattice of spacing `DX`; a one-layer `z` axis has unit thickness.
fn solid(n: [usize; 3], state_dim: usize, dim: Dim) -> App {
    let dz = if n[2] > 1 { DX } else { 1.0 };
    let mut points = Vec::new();
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                points.push(PeriPoint {
                    id: points.len() as u64 + 1,
                    pos: [
                        (i as f64 + 0.5) * DX,
                        (j as f64 + 0.5) * DX,
                        (k as f64 + 0.5) * dz,
                    ],
                    vel: [0.0; 3],
                    volume: DX * DX * dz,
                });
            }
        }
    }
    let dt = 1.0e-9;
    let spec = StateSolidSpec {
        youngs_mod: 1.0e4,
        poisson_ratio: 0.2,
        bulk_density: 1000.0,
        phi0: 0.5,
        horizon: 2.01 * DX,
        state_cfg: StateConfig {
            dim: state_dim,
            ..Default::default()
        },
        box_lo: [0.0; 3],
        box_hi: [n[0] as f64 * DX, n[1] as f64 * DX, n[2] as f64 * dz],
        periodic: [true, true, n[2] > 1],
        dt,
    };
    let thermal = ThermalConfig {
        dim,
        conductivity: K,
        heat_capacity: Some(1.0e6),
        surface_correction: false,
        dt: Some(dt),
        ..Default::default()
    };
    let collar = ClampCollar::new(vec![false; points.len()]);
    let mut app = build_thermo_mechanical_peri_subapp(&points, &spec, collar, thermal);
    app.prepare();
    app
}

/// Neighbour count and longest bond, in cell spacings, over all points.
fn family(app: &App) -> (usize, usize, f64) {
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let store = reg.expect::<BondStore>("family");
    let counts = store.bonds.iter().map(Vec::len);
    let longest = store.bonds.iter().flatten().map(|b| b.r0).fold(0.0, f64::max);
    (
        counts.clone().min().unwrap(),
        counts.max().unwrap(),
        longest / DX,
    )
}

/// Effective over nominal conductivity from one cosine mode.
fn conduction_ratio(app: &mut App, nx: usize) -> f64 {
    let q = 2.0 * std::f64::consts::PI / (nx as f64 * DX);
    {
        let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("set temperature");
        let mut th = reg.expect_mut::<PeriThermalAtom>("set temperature");
        for (t, x) in th.temperature.iter_mut().zip(&pd.ref_pos) {
            *t = 300.0 + (q * x[0]).cos();
        }
    }
    app.run();
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let pd = reg.expect::<PeriAtom>("read heat rate");
    let th = reg.expect::<PeriThermalAtom>("read heat rate");
    let (mut num, mut den) = (0.0, 0.0);
    for (rate, x) in th.heat_rate.iter().zip(&pd.ref_pos) {
        let mode = (q * x[0]).cos();
        num -= rate * mode;
        den += K * q * q * mode * mode;
    }
    num / den
}

/// Members of a square or cubic lattice family out to `horizon + dx / 2`.
fn lattice_members(dim: usize) -> usize {
    let reach = if dim == 3 { -3..=3i32 } else { 0..=0 };
    let mut n = 0;
    for k in reach {
        for j in -3..=3i32 {
            for i in -3..=3i32 {
                let r2 = f64::from(i * i + j * j + k * k);
                n += usize::from(r2 > 0.0 && r2.sqrt() <= 2.51);
            }
        }
    }
    n
}

#[test]
fn a_two_dimensional_solid_gets_the_two_dimensional_family() {
    let app = solid([24, 24, 1], 2, Dim::Two);
    let (min, max, longest) = family(&app);
    let expected = lattice_members(2);
    assert_eq!(expected, 20);
    assert_eq!((min, max), (expected, expected), "longest bond {longest:.3} dx");
    assert!(longest <= 2.51, "longest bond {longest:.3} dx");
}

#[test]
fn a_three_dimensional_solid_keeps_the_three_dimensional_family() {
    let app = solid([8, 8, 8], 3, Dim::Three);
    let (min, max, longest) = family(&app);
    let expected = lattice_members(3);
    assert_eq!((min, max), (expected, expected), "longest bond {longest:.3} dx");
    assert!(longest <= 2.51, "longest bond {longest:.3} dx");
}

#[test]
fn two_dimensional_conduction_uses_the_partial_volumes_of_the_plate() {
    let ratio = conduction_ratio(&mut solid([24, 16, 1], 2, Dim::Two), 24);
    println!("k_eff / k = {ratio:.4}");
    assert!((ratio - 1.0).abs() < 0.15, "k_eff / k = {ratio:.4}");
}

#[test]
#[should_panic(expected = "state_cfg.dim")]
fn mechanical_and_thermal_dimensions_must_agree() {
    solid([8, 8, 1], 3, Dim::Two);
}
