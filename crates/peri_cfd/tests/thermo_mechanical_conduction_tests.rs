//! Effective conductivity of the hand-wired thermo-mechanical sub-App.

use peri_atom::PeriAtom;
use peri_cfd::deposit::PeriPoint;
use peri_cfd::solid::{build_thermo_mechanical_peri_subapp, ClampCollar, StateSolidSpec};
use peri_state::{PartialVolumeScheme, StateConfig};
use peri_thermal::kernel::Dim;
use peri_thermal::{PeriThermalAtom, ThermalConfig};
use soil_core::AtomDataRegistry;

const N: usize = 13;
const DX: f64 = 0.01;
const K: f64 = 2.0;

/// Ratio of the conduction rate at the centre of a cube with `T = T_0 + x^2` to `2 k`.
fn conduction_ratio(partial_volume: PartialVolumeScheme, surface_correction: bool) -> f64 {
    let coord = |i: usize| (i as f64 + 0.5) * DX;
    let mut points = Vec::with_capacity(N * N * N);
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                points.push(PeriPoint {
                    id: points.len() as u64 + 1,
                    pos: [coord(i), coord(j), coord(k)],
                    vel: [0.0; 3],
                    volume: DX * DX * DX,
                });
            }
        }
    }
    let dt = 1.0e-9;
    let side = N as f64 * DX;
    let spec = StateSolidSpec {
        youngs_mod: 1.0e4,
        poisson_ratio: 0.2,
        bulk_density: 1000.0,
        phi0: 0.5,
        horizon: 3.01 * DX,
        state_cfg: StateConfig {
            partial_volume,
            ..Default::default()
        },
        box_lo: [0.0; 3],
        box_hi: [side; 3],
        periodic: [false; 3],
        dt,
    };
    let thermal = ThermalConfig {
        dim: Dim::Three,
        conductivity: K,
        heat_capacity: Some(1.0e6),
        surface_correction,
        dt: Some(dt),
        ..Default::default()
    };
    let collar = ClampCollar::new(vec![false; points.len()]);
    let mut app = build_thermo_mechanical_peri_subapp(&points, &spec, collar, thermal);
    app.prepare();
    {
        let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
        let pd = reg.expect::<PeriAtom>("set temperature");
        let mut th = reg.expect_mut::<PeriThermalAtom>("set temperature");
        for (t, x) in th.temperature.iter_mut().zip(&pd.ref_pos) {
            *t = 300.0 + (x[0] - 0.5 * side).powi(2);
        }
    }
    app.run();
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let th = reg.expect::<PeriThermalAtom>("read heat rate");
    th.heat_rate[(N * N * N) / 2] / (2.0 * K)
}

#[test]
fn uncorrected_conduction_uses_the_partial_volumes_of_the_mechanical_family() {
    let ratio = conduction_ratio(PartialVolumeScheme::Linear, false);
    assert!((ratio - 1.0).abs() < 0.1, "k_eff / k = {ratio}");
}

#[test]
fn surface_corrected_conduction_is_exact_in_the_interior() {
    for scheme in [PartialVolumeScheme::Linear, PartialVolumeScheme::None] {
        let ratio = conduction_ratio(scheme, true);
        assert!((ratio - 1.0).abs() < 1.0e-6, "{scheme:?}: k_eff / k = {ratio}");
    }
}
