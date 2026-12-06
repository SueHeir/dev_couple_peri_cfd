//! Unit tests for Davies (1952/1953) fibrous permeability, `PeriSolidFraction`
//! export scaling, and state-based LPS solid coupling (`peri_cfd::solid`).

#![allow(clippy::unnecessary_cast)]

use peri_cfd::prelude::*;
use peri_state::{InfluenceFn, PartialVolumeScheme, StateConfig, SurfaceCorrection, WeightedVolumeMode};
use soil_core::{Atom, AtomDataRegistry};

#[test]
fn davies_fibrous_permeability_formula_and_compaction_monotonicity() {
    let df = 2.0e-4;
    let cf = 0.05;
    let law = PermeabilityLaw::DaviesFibrous {
        fiber_diameter: df,
        forchheimer_cf: cf,
    };

    let phi0 = 0.14;
    let eps0 = 1.0 - phi0;
    let (inv_k0, bf0) = law.inv_k_and_beta_f(eps0);
    let expected_inv_k0 = 64.0 * phi0.powf(1.5) * (1.0 + 56.0 * phi0.powi(3)) / (df * df);
    let expected_bf0 = cf * expected_inv_k0.sqrt();
    assert!((inv_k0 - expected_inv_k0).abs() / expected_inv_k0 < 1e-14);
    assert!((bf0 - expected_bf0).abs() / expected_bf0 < 1e-14);

    // Compacting the solid (higher phi, lower eps) must increase flow resistance.
    let phi1 = 0.16;
    let (inv_k1, bf1) = law.inv_k_and_beta_f(1.0 - phi1);
    assert!(inv_k1 > inv_k0 * 1.2, "Davies 1/K should rise strongly with compaction");
    assert!(bf1 > bf0, "Ward beta_F should rise with compaction");
}

#[test]
fn state_based_lps_column_compacts_and_balances_clamp_reaction() {
    let dx = 0.002;
    let nx = 10;
    let n_collar = 3;
    let ny = 8;
    let nz = 8;
    let lx_total = (nx + n_collar) as f64 * dx;
    let ly = ny as f64 * dx;
    let lz = nz as f64 * dx;
    let v_bulk = dx * dx * dx;
    let phi0 = 0.14;

    let mut pts = Vec::new();
    let mut clamped = Vec::new();
    let mut id = 1u64;
    for ix in 0..(nx + n_collar) {
        for iy in 0..ny {
            for iz in 0..nz {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        (ix as f64 + 0.5) * dx,
                        (iy as f64 + 0.5) * dx,
                        (iz as f64 + 0.5) * dx,
                    ],
                    vel: [0.0; 3],
                    volume: v_bulk,
                });
                clamped.push(ix >= nx);
                id += 1;
            }
        }
    }

    let spec = StateSolidSpec {
        youngs_mod: 1.0e5,
        poisson_ratio: 0.20,
        bulk_density: phi0 * 1500.0,
        phi0,
        horizon: 3.0 * dx,
        state_cfg: StateConfig {
            influence: InfluenceFn::InverseLength,
            partial_volume: PartialVolumeScheme::Linear,
            weighted_volume: WeightedVolumeMode::Discrete,
            surface_correction: SurfaceCorrection::Directional,
            ..Default::default()
        },
        box_lo: [0.0, 0.0, 0.0],
        box_hi: [lx_total, ly, lz],
        periodic: [false, true, true],
        dt: 1.0e-5,
    };

    let b_x = 1.0e6; // 1e6 N/m^3 uniform axial body force
    let mut clamp = ClampCollar::new(clamped);
    clamp.body_force_density = [b_x, 0.0, 0.0];
    clamp.fluid_force_scale = 0.0;
    clamp.quickmin = true;
    clamp.uniaxial_x_only = true;

    let mut app = build_state_peri_subapp(&pts, &spec, clamp);
    app.prepare();
    for _ in 0..1200 {
        app.run();
    }

    let clamp_ref = app.get_resource_ref::<ClampCollar>().unwrap();
    let f_expected = b_x * (nx as f64 * dx) * ly * lz;
    let r_x = -clamp_ref.clamp_reaction[0];
    let rel_err = (r_x - f_expected).abs() / f_expected;
    assert!(
        rel_err < 1e-6,
        "clamp reaction {r_x:.6e} must match total body force {f_expected:.6e} (rel_err={rel_err:.3e})"
    );

    // Verify dilatation theta < 0 (solid compacts under compressive drag load).
    let reg = app.get_resource_ref::<AtomDataRegistry>().unwrap();
    let st = reg.expect::<peri_state::PeriStateAtom>("test");
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let mean_theta: f64 = st.theta.iter().take(nx * ny * nz).sum::<f64>() / (nx * ny * nz) as f64;
    assert!(
        mean_theta < -0.01,
        "expected compressive volumetric strain theta < -0.01, got {mean_theta:.4e}"
    );
    // Upstream face must displace in +x (toward the downstream clamp).
    assert!(atoms.pos[0][0] as f64 > pts[0].pos[0]);
}
