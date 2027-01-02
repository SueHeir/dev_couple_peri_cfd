//! Serial verification tests for:
//! 1. [`KlinkenbergSlip`] and [`PermeabilityLaw::Klinkenberg`] with `C¹`-smooth
//!    transitional solid-fraction ramp across porous–fluid shoulder interfaces.
//! 2. Exact analytical [`positivity_preserving_increment_scale`] and
//!    [`PorousPositivityPlugin`] / [`porous_positivity_pre_update_system`].
//! 3. Elimination of Stage-2 positivity tripwires (`rho <= 0` or `e_int <= 0`)
//!    at low pressure (`p02 = 334 Pa`, `p_inf = 1.01 Pa`, `p_init = 16.5 Pa`)
//!    with ~100× Klinkenberg slip jumps across an axisymmetric porous–fluid
//!    shoulder interface.

mod common;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, UniformMesh, UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

#[allow(clippy::too_many_arguments)]
fn make_axisym_porous_plug_points(
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    x_lo: f64,
    x_hi: f64,
    r_hi: f64,
    phi_bulk: f64,
) -> Vec<PeriPoint> {
    let dx = lx / nx as f64;
    let dy = ly / ny as f64;
    let v_cell = dx * dy * lz;
    let mut pts = Vec::new();
    for j in 0..ny {
        let yc = (j as f64 + 0.5) * dy;
        if yc > r_hi {
            continue;
        }
        for i in 0..nx {
            let xc = (i as f64 + 0.5) * dx;
            if xc >= x_lo && xc <= x_hi {
                pts.push(PeriPoint {
                    id: pts.len() as u64,
                    pos: [xc, yc, 0.5 * lz],
                    vel: [0.0; 3],
                    volume: phi_bulk * v_cell,
                });
            }
        }
    }
    pts
}

fn check_state_positivity(app: &App) -> (f64, f64, f64, usize) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let eos = IdealGas::air();
    let mut rho_min = f64::INFINITY;
    let mut e_int_min = f64::INFINITY;
    let mut p_min = f64::INFINITY;
    let mut n_bad = 0usize;
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let eps = por.eps[c];
        let u_intr = state.u[c] * (1.0 / eps);
        let rho = u_intr.rho;
        let e_int = if rho > 0.0 && rho.is_finite() {
            u_intr.rho_e - u_intr.kinetic_energy()
        } else {
            f64::NEG_INFINITY
        };
        let p = if rho > 0.0 && e_int > 0.0 && u_intr.rho_e.is_finite() {
            eos.pressure(&u_intr)
        } else {
            f64::NEG_INFINITY
        };
        if !(rho > 0.0 && e_int > 0.0 && p > 0.0 && rho.is_finite() && p.is_finite()) {
            n_bad += 1;
        }
        if rho < rho_min {
            rho_min = rho;
        }
        if e_int < e_int_min {
            e_int_min = e_int;
        }
        if p < p_min {
            p_min = p;
        }
    }
    (rho_min, e_int_min, p_min, n_bad)
}

#[allow(clippy::too_many_arguments)]
fn build_shoulder_app(
    nx: usize,
    ny: usize,
    cfl: f64,
    use_muscl: bool,
    integration: DragIntegration,
    permeability: PointPermeability,
    use_positivity: bool,
    use_lts: bool,
    use_drag_precond: bool,
) -> App {
    let lx = 0.08;
    let ly = 0.06;
    let lz = 0.01;
    let p02 = 334.0;
    let p_inf = 1.01;
    let p_init = 16.5;
    let t0 = 300.0;
    let phi_bulk = 0.15;

    let pts = make_axisym_porous_plug_points(nx, ny, lx, ly, lz, 0.02, 0.06, 0.025, phi_bulk);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p02, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_inf });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, PressureOutlet { p: p_inf });
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let init_gas = move |_x: Vec3| {
        let eos = IdealGas::air();
        let rho = p_init / (R_GAS * t0);
        eos.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, p_init, t0))
    };

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(init_gas))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl,
            fixed_dt: None,
            viscous: false,
        }));

    if use_muscl {
        app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));
    } else {
        app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc));
    }

    let mut axisym = AxisymPorousPlugin::<UniformMesh>::thermally_perfect(AxisymViscousConfig {
        cfl,
        scaling: Some(ViscousPorosityScaling::InterfaceAware),
        ..Default::default()
    });
    if use_lts {
        axisym = axisym.with_lts(AxisymLtsConfig {
            max_dt_ratio: 20.0,
            clamp_porous_cells: true,
            ..Default::default()
        });
    }
    app.add_resource(Viscosity::Sutherland)
        .add_resource(Prandtl::AIR)
        .add_plugins(axisym);

    let drag_cfg = DragConfig {
        viscosity: 1.85e-5,
        integration,
        ..Default::default()
    };
    if permeability.laws.is_empty() {
        app.add_plugins(DarcyForchheimerPlugin::uniform(
            drag_cfg,
            permeability.default_law,
        ));
    } else {
        app.add_plugins(DarcyForchheimerPlugin::per_point(drag_cfg, permeability.laws));
    }

    if use_drag_precond {
        app.add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
    }
    if use_positivity {
        app.add_plugins(PorousPositivityPlugin::<UniformMesh>::default());
    }

    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_setup_system(
        deposit_points_system,
        grass_app::ScheduleSetupSet::PostSetup,
    );
    app.prepare();
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = st.u[c] * por.eps[c];
        }
    }
    app
}

#[test]
fn klinkenberg_slip_ramp_smoothness_and_limits() {
    let _mpi = mpi_test_guard();
    let slip = KlinkenbergSlip::with_solid_fraction_ramp(200.0, 0.02, 0.12)
        .with_pressure_floor(0.1)
        .with_max_slip_factor(500.0);

    // Dilute fringe: f_slip == 1.0 identically.
    assert_eq!(slip.ramp_weight(0.0), 0.0);
    assert_eq!(slip.ramp_weight(0.02), 0.0);
    assert_eq!(slip.slip_factor(0.01, 1.01), 1.0);

    // Bulk interior: exact Klinkenberg (1941) relation 1 + b / p.
    assert_eq!(slip.ramp_weight(0.12), 1.0);
    assert_eq!(slip.ramp_weight(0.20), 1.0);
    let f_high = slip.slip_factor(0.15, 334.0);
    let f_low = slip.slip_factor(0.15, 1.01);
    assert!((f_high - (1.0 + 200.0 / 334.0)).abs() < 1e-14);
    assert!((f_low - (1.0 + 200.0 / 1.01)).abs() < 1e-12);
    assert!(f_low / f_high > 100.0, "expected >100x slip jump across 334 -> 1.01 Pa");

    // Midpoint smoothstep symmetry: w(0.07) == 0.5 and monotone across [0.02, 0.12].
    assert!((slip.ramp_weight(0.07) - 0.5).abs() < 1e-14);
    let mut prev = 0.0;
    for k in 0..=100 {
        let phi = 0.02 + 0.10 * (k as f64 / 100.0);
        let w = slip.ramp_weight(phi);
        assert!(w >= prev - 1e-15 && w <= 1.0 + 1e-15);
        prev = w;
    }

    // Continuum limit (p -> +inf, also used as sentinel when EosResource is absent):
    // f_slip(phi, +inf) == 1.0 identically.
    assert_eq!(slip.slip_factor(0.15, f64::INFINITY), 1.0);
    assert_eq!(slip.slip_factor(0.07, f64::INFINITY), 1.0);
    assert_eq!(KlinkenbergSlip::new(200.0).slip_factor(0.15, f64::INFINITY), 1.0);

    // Pressure floor and max_slip_factor caps prevent singular 1/p blow-up.
    assert_eq!(slip.slip_factor(0.15, 1e-9), 500.0);
    assert_eq!(slip.slip_factor(0.15, -5.0), 500.0);

    // SoA batch parity.
    let eps = [0.99, 0.93, 0.85];
    let p = [1.01, 16.5, 334.0];
    let mut out = [0.0; 3];
    slip.eval_slip_factor_soa(&eps, &p, &mut out);
    for i in 0..3 {
        assert!((out[i] - slip.slip_factor(1.0 - eps[i], p[i])).abs() < 1e-15);
    }

    // Wrapping isotropic and rotated anisotropic PermeabilityLaw variants.
    let base_iso = PermeabilityLaw::Constant {
        permeability: 1e-10,
        forchheimer: 5.0,
    };
    let k_iso = base_iso.clone().with_klinkenberg(slip);
    assert!(k_iso.has_pressure_dependence());
    let (ik_p, bf_p) = k_iso.inv_k_and_beta_f_at_pressure(0.85, 1.01);
    assert!((ik_p - (1e10 / f_low)).abs() / (1e10 / f_low) < 1e-14);
    assert_eq!(bf_p, 5.0);

    let rot = PrincipalRotation::from_axis_angle([0.0, 0.0, 1.0], 0.4);
    let k_aniso = PermeabilityLaw::anisotropic_constant_rotated([1e-10, 2e-10, 3e-10], [1.0, 2.0, 3.0], rot)
        .with_klinkenberg(slip);
    assert!(k_aniso.is_anisotropic());
    assert!(k_aniso.has_rotation());
    assert!(k_aniso.has_pressure_dependence());
    let (ik_t, bf_t) = k_aniso.inv_k_and_beta_f_tensor_at_pressure(0.85, 1.01);
    assert!((ik_t[0] - 1e10 / f_low).abs() / (1e10 / f_low) < 1e-14);
    assert!((ik_t[1] - 0.5e10 / f_low).abs() / (0.5e10 / f_low) < 1e-14);
    assert_eq!(bf_t, [1.0, 2.0, 3.0]);
}

#[test]
fn positivity_preserving_increment_scale_exact_bounds() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let rho0 = 1.01 / (R_GAS * 300.0);
    let u0 = eos.prim_to_cons(&PrimVar::new(rho0, 10.0, 5.0, 0.0, 1.01, 300.0));
    let e0 = u0.rho_e - u0.kinetic_energy();

    // Benign increment -> exact 1.0.
    let du_ok = ConsVar::new(-0.1 * u0.rho, 0.0, 0.0, 0.0, -0.1 * e0);
    assert_eq!(positivity_preserving_increment_scale(&u0, &du_ok, 0.25, 0.25), 1.0);
    assert_eq!(positivity_preserving_increment_scale(&u0, &ConsVar::ZERO, 0.25, 0.25), 1.0);

    // Non-finite increment -> 0.0.
    let du_nan = ConsVar::new(f64::NAN, 0.0, 0.0, 0.0, 0.0);
    assert_eq!(positivity_preserving_increment_scale(&u0, &du_nan, 0.25, 0.25), 0.0);

    // Extreme density depletion & kinetic-energy overshoot cases (covering A>0, A<0, A~0, B>0, B<0).
    let cases = [
        ConsVar::new(-2.0 * u0.rho, 0.0, 0.0, 0.0, 0.0),
        ConsVar::new(0.0, 200.0 * u0.rho, -150.0 * u0.rho, 0.0, 0.0),
        ConsVar::new(-0.5 * u0.rho, 100.0 * u0.rho, 0.0, 0.0, -2.0 * e0),
        ConsVar::new(0.5 * u0.rho, 300.0 * u0.rho, 0.0, 0.0, 0.2 * e0),
        ConsVar::new(-5.0 * u0.rho, -500.0 * u0.rho, 400.0 * u0.rho, 0.0, -10.0 * e0),
    ];
    for du in cases {
        let alpha = positivity_preserving_increment_scale(&u0, &du, 0.25, 0.25);
        assert!(alpha > 0.0 && alpha <= 1.0, "expected alpha in (0, 1], got {alpha}");
        let u_new = u0 + du * alpha;
        let e_new = u_new.rho_e - u_new.kinetic_energy();
        assert!(
            u_new.rho >= 0.25 * u0.rho * (1.0 - 1e-12),
            "rho violated: {} < {}",
            u_new.rho,
            0.25 * u0.rho
        );
        assert!(
            e_new >= 0.25 * e0 * (1.0 - 1e-12),
            "e_int violated: {e_new} < {}",
            0.25 * e0
        );
    }
}

#[test]
fn low_pressure_shoulder_positivity_with_100x_klinkenberg_slip_jump() {
    let _mpi = mpi_test_guard();
    let k_inf = 1.0e-10;
    let b_klink = 200.0;
    let ramped_slip = KlinkenbergSlip::with_solid_fraction_ramp(b_klink, 0.02, 0.12);
    let sharp_slip = KlinkenbergSlip::new(b_klink);

    let law_ramped = PermeabilityLaw::Constant {
        permeability: k_inf,
        forchheimer: 0.0,
    }
    .with_klinkenberg(ramped_slip);
    let law_sharp = PermeabilityLaw::Constant {
        permeability: k_inf,
        forchheimer: 0.0,
    }
    .with_klinkenberg(sharp_slip);

    // 1. Ramped Klinkenberg + MUSCL(VanAlbada) + CellExactPointImplicit + PorousPositivityPlugin
    // 2. Sharp Klinkenberg + MUSCL(VanAlbada) + PointImplicit + PorousPositivityPlugin
    // 3. Ramped Klinkenberg + MUSCL(VanAlbada) + Explicit + PointImplicitDragPrecond + PorousPositivityPlugin
    // 4. Ramped Klinkenberg + MUSCL(VanAlbada) + CellExactPointImplicit + AxisymLTS(clamp_porous) + PorousPositivityPlugin
    let configs = [
        (
            "ramped_klink_muscl_cellexact",
            true,
            DragIntegration::CellExactPointImplicit,
            PointPermeability::uniform(law_ramped.clone()),
            false,
            false,
        ),
        (
            "sharp_klink_muscl_point_implicit",
            true,
            DragIntegration::PointImplicit,
            PointPermeability::uniform(law_sharp),
            false,
            false,
        ),
        (
            "ramped_klink_muscl_explicit_precond",
            true,
            DragIntegration::Explicit,
            PointPermeability::uniform(law_ramped.clone()),
            false,
            true,
        ),
        (
            "ramped_klink_muscl_cellexact_lts",
            true,
            DragIntegration::CellExactPointImplicit,
            PointPermeability::uniform(law_ramped),
            true,
            false,
        ),
    ];

    for (label, use_muscl, integration, perm, use_lts, use_precond) in configs {
        let mut app = build_shoulder_app(
            24,
            18,
            0.4,
            use_muscl,
            integration,
            perm,
            true,
            use_lts,
            use_precond,
        );
        for step in 0..40 {
            for stage in 0..3 {
                app.run();
                let (rmin, emin, pmin, nbad) = check_state_positivity(&app);
                assert_eq!(
                    nbad, 0,
                    "[{label}] positivity tripwire at step={step} stage={stage}: n_bad={nbad} rho_min={rmin:.3e} e_int_min={emin:.3e} p_min={pmin:.3e}"
                );
            }
        }
        let dt = app.get_resource_ref::<SolverState>().unwrap().dt;
        assert!(dt > 0.0 && dt.is_finite(), "[{label}] invalid dt={dt}");
    }
}

#[test]
fn porous_positivity_recovers_from_aggressive_stage2_stress() {
    let _mpi = mpi_test_guard();
    // Aggressive stress case: high CFL (0.9) + sharp ~120x Klinkenberg slip jump
    // at low pressure (p02 = 334 Pa, p_inf = 1.01 Pa, p_init = 16.5 Pa).
    let law_sharp = PermeabilityLaw::Constant {
        permeability: 1.0e-10,
        forchheimer: 0.0,
    }
    .with_klinkenberg(KlinkenbergSlip::new(200.0));

    // With PorousPositivityPlugin, every RK stage (Stage 1, 2, 3) stays strictly positive.
    let mut app_guarded = build_shoulder_app(
        24,
        18,
        0.9,
        true,
        DragIntegration::CellExactPointImplicit,
        PointPermeability::uniform(law_sharp),
        true,
        false,
        false,
    );
    for step in 0..25 {
        for stage in 0..3 {
            app_guarded.run();
            let (rmin, emin, pmin, nbad) = check_state_positivity(&app_guarded);
            assert_eq!(
                nbad, 0,
                "guarded aggressive stress failed at step={step} stage={stage}: n_bad={nbad} rho_min={rmin:.3e} e_int_min={emin:.3e} p_min={pmin:.3e}"
            );
        }
    }
    let stats = *app_guarded
        .get_resource_ref::<PorousPositivityStats>()
        .unwrap();
    assert!(
        stats.run_min_alpha > 0.0 && stats.run_min_alpha <= 1.0,
        "expected valid run_min_alpha in (0, 1], got {}",
        stats.run_min_alpha
    );
}

#[test]
fn porous_positivity_preserves_freestream_and_steady_fixed_point() {
    let _mpi = mpi_test_guard();
    let eos = IdealGas::air();
    let p0 = 334.0;
    let t0 = 300.0;
    let rho0 = p0 / (R_GAS * t0);
    let u_unif = eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0));

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, SlipWall);
    bcs.set(BoundarySide::XHi, SlipWall);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.06, 0.04, 0.01],
        ..Default::default()
    };

    let pts = make_axisym_porous_plug_points(12, 8, 0.06, 0.04, 0.01, 0.02, 0.04, 0.02, 0.15);
    let law = PermeabilityLaw::Constant {
        permeability: 1e-10,
        forchheimer: 0.0,
    }
    .with_klinkenberg(KlinkenbergSlip::with_solid_fraction_ramp(200.0, 0.02, 0.12));

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_unif))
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
        ))
        .add_plugins(DarcyForchheimerPlugin::uniform(
            DragConfig {
                viscosity: 1.85e-5,
                integration: DragIntegration::CellExactPointImplicit,
                ..Default::default()
            },
            law,
        ))
        .add_plugins(PorousPositivityPlugin::<UniformMesh>::default());

    app.add_resource(PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    });
    app.add_resource(PeriPointSet { points: pts });
    app.add_resource(InterpolatedGasField::default());
    app.add_resource(DepositionStats::default());
    app.add_resource(PorosityRateTracker::default());
    app.add_setup_system(
        deposit_points_system,
        grass_app::ScheduleSetupSet::PostSetup,
    );
    app.prepare();

    // Rescale initial bulk state by deposited porosity so intrinsic state is uniform quiescent.
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let por = reg.expect::<PorosityField>("PorosityField");
        let mut st = reg.expect_mut::<CfdState>("CfdState");
        for c in 0..mesh.n_cells_total() {
            st.u[c] = u_unif * por.eps[c];
        }
    }

    for _ in 0..15 {
        app.run();
    }

    let stats = *app.get_resource_ref::<PorousPositivityStats>().unwrap();
    assert_eq!(stats.total_limited_cell_stages, 0);
    assert_eq!(stats.run_min_alpha, 1.0);

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("PorosityField");
    let st = reg.expect::<CfdState>("CfdState");
    for c in 0..mesh.n_cells_total() {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let u_intr = st.u[c] * (1.0 / por.eps[c]);
        let p = eos.pressure(&u_intr);
        assert!(
            (p - p0).abs() / p0 < 1e-12,
            "quiescent pressure drifted at cell {c}: p={p} vs {p0}"
        );
    }
}
