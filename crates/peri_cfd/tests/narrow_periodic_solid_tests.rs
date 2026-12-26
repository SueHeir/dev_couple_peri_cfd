//! A periodic solid must be wide enough for each neighbour to interact through one image only.

use std::any::TypeId;
use std::collections::HashSet;

use grass_app::prelude::*;
use peri_cfd::deposit::{make_box_domain, PeriPoint};
use peri_cfd::heat::build_peri_thermal_subapp;
use peri_cfd::solid::{build_state_peri_subapp, ClampCollar, StateSolidSpec};
use peri_state::{PartialVolumeScheme, StateConfig, SurfaceCorrection, WeightedVolumeMode};
use peri_thermal::kernel::Dim;
use peri_thermal::ThermalConfig;
use soil_core::{Atom, AtomDataRegistry, BondStore};

const DX: f64 = 0.01;
const NX: usize = 16;

/// Lattice of spacing `DX` along `x` and `y` and `dz` along `z`.
fn lattice(n: [usize; 3], dz: f64) -> Vec<PeriPoint> {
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
    points
}

/// Solid that is free along `x` and `width` cells across each periodic direction.
fn solid(dim: usize, width: usize, horizon: f64, partial_volume: PartialVolumeScheme) -> App {
    let n = [NX, width, if dim == 3 { width } else { 1 }];
    let dz = if dim == 3 { DX } else { 1.0 };
    let points = lattice(n, dz);
    let spec = StateSolidSpec {
        youngs_mod: 1.5e4,
        poisson_ratio: 0.2,
        bulk_density: 168.0,
        phi0: 0.14,
        horizon: horizon * DX,
        state_cfg: StateConfig {
            dim,
            partial_volume,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: if dim == 3 {
                SurfaceCorrection::Directional
            } else {
                SurfaceCorrection::None
            },
            ..Default::default()
        },
        box_lo: [0.0; 3],
        box_hi: [n[0] as f64 * DX, n[1] as f64 * DX, n[2] as f64 * dz],
        periodic: [false, true, dim == 3],
        dt: 1.0e-12,
    };
    let collar = ClampCollar::new(vec![false; points.len()]);
    let mut app = build_state_peri_subapp(&points, &spec, collar);
    app.prepare();
    app
}

/// Bond count of the mid-length points, or `None` if they differ or a partner appears twice.
fn mid_bonds(app: &App) -> Option<usize> {
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let store = reg.expect::<BondStore>("mid_bonds");
    let counts: HashSet<Option<usize>> = store
        .bonds
        .iter()
        .skip(NX / 2)
        .step_by(NX)
        .map(|bonds| {
            let partners: HashSet<u32> = bonds.iter().map(|b| b.partner_tag).collect();
            (partners.len() == bonds.len()).then_some(bonds.len())
        })
        .collect();
    match counts.len() {
        1 => counts.into_iter().next().unwrap(),
        _ => None,
    }
}

/// Largest transverse force under a uniform axial stretch, relative to the largest axial force.
fn side_force(app: &mut App) -> f64 {
    {
        let cell = app.get_mut_resource(TypeId::of::<Atom>()).unwrap();
        let mut borrowed = cell.borrow_mut();
        for x in borrowed.downcast_mut::<Atom>().unwrap().pos.iter_mut() {
            x[0] *= 1.001;
        }
    }
    app.run();
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let largest = |axes: &[usize]| {
        let forces = atoms
            .force
            .iter()
            .flat_map(|f| axes.iter().map(|&a| f[a].abs()));
        forces.fold(0.0, f64::max)
    };
    largest(&[1, 2]) / largest(&[0])
}

/// Members of a square or cubic lattice family with an offset of less than `reach` cells.
fn lattice_members(dim: usize, reach: f64) -> usize {
    let depth = if dim == 3 { -4..=4i32 } else { 0..=0 };
    let offsets =
        depth.flat_map(|k| (-4..=4i32).flat_map(move |j| (-4..=4i32).map(move |i| [i, j, k])));
    offsets
        .map(|o| f64::from(o.iter().map(|c| c * c).sum::<i32>()).sqrt())
        .filter(|r| *r > 0.0 && *r < reach)
        .count()
}

#[test]
fn a_solid_of_the_minimum_width_has_the_full_family_and_no_side_force() {
    for (horizon, minimum) in [(1.45, 3), (2.01, 5), (3.0, 7)] {
        for dim in [2, 3] {
            for width in [minimum, minimum + 1] {
                let label = format!("horizon {horizon} dx, {dim}-D, {width} cells");
                let mut app = solid(dim, width, horizon, PartialVolumeScheme::Linear);
                let bonds = mid_bonds(&app);
                assert_eq!(bonds, Some(lattice_members(dim, horizon + 0.5)), "{label}");
                let side = side_force(&mut app);
                assert!(side < 1.0e-12, "{label}: side force {side:.2e}");
            }
        }
    }
}

/// Panic message of a build, or `None` if it succeeds.
fn refusal(build: impl FnOnce() -> App) -> Option<String> {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(build())));
    result
        .err()
        .map(|e| *e.downcast::<String>().expect("formatted panic message"))
}

#[test]
fn a_narrower_solid_is_refused_with_the_minimum_width() {
    for (horizon, minimum) in [(1.45, 3), (2.01, 5), (3.0, 7)] {
        for dim in [2, 3] {
            for width in 1..minimum {
                let label = format!("horizon {horizon} dx, {dim}-D, {width} cells");
                let message = refusal(|| solid(dim, width, horizon, PartialVolumeScheme::Linear))
                    .unwrap_or_else(|| panic!("{label}: accepted"));
                let safe_width = format!("width is {:.6e} m, twice", (2.0 * horizon + 1.0) * DX);
                assert!(
                    message.contains("periodic y axis is too narrow")
                        && message.contains(&safe_width),
                    "{label}: {message}"
                );
            }
        }
    }
}

#[test]
fn a_neighbour_at_exactly_half_the_width_counts_only_if_it_has_weight() {
    let whole = PartialVolumeScheme::None;
    assert!(refusal(|| solid(2, 4, 2.0, whole)).is_some());
    assert!(refusal(|| solid(2, 5, 2.0, whole)).is_none());
    assert!(refusal(|| solid(2, 4, 1.5, PartialVolumeScheme::Linear)).is_none());
}

fn thermal_solid(width: usize) -> App {
    let size = [NX as f64 * DX, width as f64 * DX, 1.0];
    let config = ThermalConfig {
        dim: Dim::Two,
        conductivity: 2.0,
        heat_capacity: Some(1.0e6),
        ..Default::default()
    };
    let domain = make_box_domain([0.0; 3], size, [false, true, true]);
    let points = lattice([NX, width, 1], 1.0);
    build_peri_thermal_subapp(&points, 168.0, 1.0e-9, config, 2.01 * DX, domain)
}

#[test]
fn a_narrow_conducting_solid_is_refused_too() {
    for width in 1..5 {
        let message = refusal(|| thermal_solid(width)).expect("accepted");
        assert!(
            message.contains("minimum safe width is 4.020000e-2 m"),
            "{message}"
        );
    }
    assert_eq!(mid_bonds(&thermal_solid(5)), Some(lattice_members(2, 2.02)));
}
