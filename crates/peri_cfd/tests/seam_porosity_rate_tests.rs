//! Unit and coupled transient conservation tests for live
//! `PorosityField::update_deps_dt` wiring via `PorosityRateTracker` in
//! `peri_cfd::seam::deposit_points_system`.

mod common;

use std::any::TypeId;
use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::ResMut;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};
use soil_verlet::VelocityVerletPlugin;

const GAMMA: f64 = 1.4;

fn make_mesh_cfg(nx: usize, ny: usize, nz: usize, hi: Vec3) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: hi,
        ..Default::default()
    }
}

// ─── 1. Unit tests for PorosityRateTracker (allocation-free SoA + RK stages) ─

#[test]
fn porosity_rate_tracker_unit_and_allocation_free_soa() {
    let _mpi = mpi_test_guard();
    let n = 8usize;
    let mut por = PorosityField::default();
    por.reset_pure_gas(n);
    por.eps = vec![0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.90, 1.00];

    let mut tracker = PorosityRateTracker::default();

    // First call seeds snapshots and zeroes deps_dt.
    tracker.record_and_update(&mut por, 0.0, true);
    assert!(tracker.initialized);
    assert!(por.deps_dt.iter().all(|&v| v == 0.0));

    // Capture allocated heap pointers & capacities after first call.
    let ptr_a = tracker.eps_prev.as_ptr();
    let ptr_b = tracker.eps_curr.as_ptr();
    let ptr_rate = por.deps_dt.as_ptr();
    let cap_a = tracker.eps_prev.capacity();
    let cap_b = tracker.eps_curr.capacity();
    let cap_rate = por.deps_dt.capacity();

    // Step 1, RK stage 1 (new step at t = 0.01): eps decreases by 0.01 * (c + 1).
    let eps0 = por.eps.clone();
    let dt1 = 0.01;
    for (c, e) in por.eps.iter_mut().enumerate() {
        *e = eps0[c] - 0.005 * (c as f64 + 1.0);
    }
    tracker.record_and_update(&mut por, dt1, true);

    // Pointers only swapped (zero reallocations).
    assert_eq!(tracker.eps_prev.as_ptr(), ptr_b);
    assert_eq!(tracker.eps_curr.as_ptr(), ptr_a);
    assert_eq!(por.deps_dt.as_ptr(), ptr_rate);
    assert_eq!(tracker.eps_prev.capacity(), cap_b);
    assert_eq!(tracker.eps_curr.capacity(), cap_a);
    assert_eq!(por.deps_dt.capacity(), cap_rate);

    for (c, &rate) in por.deps_dt.iter().enumerate() {
        let expected = -0.005 * (c as f64 + 1.0) / dt1;
        assert!(
            (rate - expected).abs() <= 1e-12,
            "stage 1 cell {c}: got {rate:.6e}, expected {expected:.6e}"
        );
    }

    // Step 1, RK stages 2 & 3 (is_new_step = false): even after deps_dt is zeroed
    // (as deposit_solid_fraction does), record_and_update restores the exact same rate.
    for stage in 2..=3 {
        por.deps_dt.fill(0.0);
        tracker.record_and_update(&mut por, dt1, false);
        assert_eq!(tracker.eps_prev.as_ptr(), ptr_b);
        assert_eq!(tracker.eps_curr.as_ptr(), ptr_a);
        assert_eq!(por.deps_dt.as_ptr(), ptr_rate);
        for (c, &rate) in por.deps_dt.iter().enumerate() {
            let expected = -0.005 * (c as f64 + 1.0) / dt1;
            assert!(
                (rate - expected).abs() <= 1e-12,
                "stage {stage} cell {c}: got {rate:.6e}, expected {expected:.6e}"
            );
        }
    }

    // Step 2 (stationary: eps unchanged, t = 0.025) -> deps_dt == 0 identically.
    tracker.record_and_update(&mut por, 0.025, true);
    assert_eq!(tracker.eps_prev.as_ptr(), ptr_a);
    assert_eq!(tracker.eps_curr.as_ptr(), ptr_b);
    assert!(por.deps_dt.iter().all(|&v| v == 0.0));

    // Reset retains capacities and re-seeds cleanly.
    tracker.reset();
    assert!(!tracker.initialized);
    assert_eq!(tracker.eps_prev.capacity(), cap_a);
    assert_eq!(tracker.eps_curr.capacity(), cap_b);
    tracker.record_and_update(&mut por, 0.0, true);
    assert!(por.deps_dt.iter().all(|&v| v == 0.0));

    // Fallback dt mode (no advancing clock).
    let mut fb = PorosityRateTracker::with_fallback_dt(0.002);
    por.eps = vec![0.80; n];
    fb.record_and_update(&mut por, 0.0, true);
    assert!(por.deps_dt.iter().all(|&v| v == 0.0));
    por.eps = vec![0.78; n];
    fb.record_and_update(&mut por, 0.0, true);
    for &r in &por.deps_dt {
        assert!((r - (-10.0)).abs() <= 1e-12, "fallback rate mismatch: {r}");
    }
}

// ─── 2. Live seam deps_dt across RK3 stages & global volume-rate conservation

#[test]
fn seam_deposit_points_populates_live_deps_dt_and_conserves_volume_rate() {
    let _mpi = mpi_test_guard();
    let nx = 16usize;
    let dt = 2e-5;
    let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);

    // 32 points forming a porous block in [0.2, 0.6] moving right at u_s = 10 m/s.
    let n_pts = 32usize;
    let block_vol = 0.4 * 0.1 * 0.1;
    let target_phi = 0.15;
    let vp = target_phi * block_vol / n_pts as f64;
    let pts: Vec<PeriPoint> = (0..n_pts)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [0.2 + 0.4 * (i as f64 + 0.5) / n_pts as f64, 0.05, 0.05],
            vel: [10.0, 0.0, 0.0],
            volume: vp,
        })
        .collect();

    let mut peri = build_peri_subapp(&pts, 1000.0, dt);
    peri.add_plugins(VelocityVerletPlugin::new());
    fn zero_force(mut atoms: ResMut<Atom>) {
        for i in 0..atoms.nlocal() as usize {
            atoms.force[i] = [0.0; 3];
        }
    }
    peri.add_update_system(zero_force, ParticleSimScheduleSet::Force);

    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let init = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0))
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: Some(dt),
            viscous: false,
        }));

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::PERIODIC_X,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        include_drag_work: false,
        include_pressure_grad: false,
        integration: DragIntegration::Explicit,
        stage_weights: StageWeightScheme::TvdRk3,
        ..Default::default()
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Zero);
    let mut parent = couple_peri_cfd_momentum(peri, cfd, pcfg, drag_cfg, perm, 3);

    // Tick 0: initial snapshot -> deps_dt must be identically zero.
    parent.run();
    let (eps_step0, max_abs_rate0) =
        inspect_subapp_resource::<FieldRegistry, (Vec<f64>, f64)>(&parent, "cfd", |reg| {
            let por = reg.expect::<PorosityField>("PorosityField");
            let max_r = por
                .deps_dt
                .iter()
                .fold(0.0f64, |acc, &v| acc.max(v.abs()));
            (por.eps.clone(), max_r)
        });
    assert_eq!(max_abs_rate0, 0.0, "tick 0 must have zero deps_dt");

    // Tick 1..=5: points move -> deps_dt must populate automatically, match
    // (eps^n - eps^{n-1}) / dt on local cells, and sum to zero globally.
    let mut prev_eps = eps_step0;
    for step in 1..=5 {
        parent.run();
        let (curr_eps, max_diff, sum_rate_vol, max_abs_rate) =
            inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let ng = mesh.n_ghost();
                    let mut max_d = 0.0f64;
                    let mut sum_rv = 0.0f64;
                    let mut max_r = 0.0f64;
                    for i in 0..nx {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let expected = (por.eps[c] - prev_eps[c]) / dt;
                        max_d = max_d.max((por.deps_dt[c] - expected).abs());
                        sum_rv += por.deps_dt[c] * mesh.cell_volume(c);
                        max_r = max_r.max(por.deps_dt[c].abs());
                    }
                    (por.eps.clone(), max_d, sum_rv, max_r)
                })
            });
        assert!(
            max_abs_rate > 1e-2,
            "step {step}: expected live non-zero deps_dt, got max={max_abs_rate:.3e}"
        );
        assert!(
            max_diff <= 1e-10 * max_abs_rate.max(1.0),
            "step {step}: deps_dt mismatch vs (eps^n - eps^{{n-1}})/dt: {max_diff:.3e}"
        );
        assert!(
            sum_rate_vol.abs() <= 1e-12 * max_abs_rate.max(1.0),
            "step {step}: global sum(deps_dt * V_c) should vanish: {sum_rate_vol:.3e}"
        );
        prev_eps = curr_eps;
    }
}

// ─── 3. Coupled uniform adiabatic compaction via live seam deps_dt ───────────

#[derive(Clone, Copy)]
struct LinearPhiRamp {
    phi_start: f64,
    phi_rate: f64,
    dt: f64,
    step: usize,
}

fn ramp_solid_fraction_system(
    mut ramp: ResMut<LinearPhiRamp>,
    mut sf: ResMut<PeriSolidFraction>,
) {
    ramp.step += 1;
    sf.phi0 = ramp.phi_start + ramp.phi_rate * (ramp.step as f64 * ramp.dt);
}

fn run_coupled_uniform_compaction(
    enable_compaction_work: bool,
    n_steps: usize,
    t_end: f64,
    eps0: f64,
    eps1: f64,
) -> (f64, f64, f64, f64) {
    let nx = 4usize;
    let dt = t_end / n_steps as f64;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    // One PD point per CFD cell center with bulk volume = cell volume, so
    // solid volume fraction equals PeriSolidFraction.phi0 uniformly everywhere.
    let cell_vol = (1.0 / nx as f64) * 0.1 * 0.1;
    let pts: Vec<PeriPoint> = (0..nx)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [(i as f64 + 0.5) / nx as f64, 0.05, 0.05],
            vel: [0.0; 3],
            volume: cell_vol,
        })
        .collect();

    let phi0 = 1.0 - eps0;
    let phi1 = 1.0 - eps1;
    let mut peri = build_peri_subapp(&pts, 1000.0, dt);
    peri.add_resource(PeriSolidFraction::uniform(phi0));
    peri.add_resource(LinearPhiRamp {
        phi_start: phi0,
        phi_rate: (phi1 - phi0) / t_end,
        dt,
        step: 0,
    });
    peri.add_update_system(ramp_solid_fraction_system, ParticleSimScheduleSet::Force);

    let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);
    let init = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0)) * eps0
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: Some(dt),
            viscous: false,
        }));

    cfd.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
        .unwrap()
        .borrow_mut()
        .downcast_mut::<VolumeAveragedConfig>()
        .unwrap()
        .enable_compaction_work = enable_compaction_work;

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::NearestCell,
        wrap: BoundaryWrap::PERIODIC_X,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        include_drag_work: false,
        include_pressure_grad: false,
        integration: DragIntegration::Explicit,
        stage_weights: StageWeightScheme::TvdRk3,
        ..Default::default()
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Zero);
    let mut parent = couple_peri_cfd_momentum(peri, cfd, pcfg, drag_cfg, perm, 3);

    // Run n_steps + 1 ticks: tick 0 seeds eps0 (deps_dt = 0) and ramps phi to
    // step 1; ticks 1..=n_steps apply the live backward-difference deps_dt
    // across all n_steps intervals covering eps0 -> eps1.
    for _ in 0..=n_steps {
        parent.run();
    }

    inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let eos = IdealGas::air();
            let ng = mesh.n_ghost();
            let mut total_mass = 0.0;
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, ng, ng);
                total_mass += state.u[c].rho * mesh.cell_volume(c);
            }
            let c0 = mesh.idx_raw(ng, ng, ng);
            let u_intr = state.u[c0] * (1.0 / por.eps[c0]);
            let prim = eos.cons_to_prim(&u_intr);
            let expected_mass = eps0 * rho0 * (1.0 * 0.1 * 0.1);
            let mass_err = (total_mass - expected_mass).abs() / expected_mass;
            (prim.rho, prim.p, prim.t, mass_err)
        })
    })
}

#[test]
fn coupled_live_seam_adiabatic_compaction_converges_to_isentropic_law() {
    let _mpi = mpi_test_guard();
    let eps0: f64 = 0.85;
    let eps1: f64 = 0.45;
    let t_end = 1e-3;
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);

    let ratio = eps0 / eps1;
    let rho_exact = rho0 * ratio;
    let p_exact = p0 * ratio.powf(GAMMA);
    let t_exact = t0 * ratio.powf(GAMMA - 1.0);

    let (rho16, p16, _t16, mass_err16) = run_coupled_uniform_compaction(true, 16, t_end, eps0, eps1);
    let (_rho32, p32, _t32, mass_err32) =
        run_coupled_uniform_compaction(true, 32, t_end, eps0, eps1);
    let (rho64, p64, t64, mass_err64) = run_coupled_uniform_compaction(true, 64, t_end, eps0, eps1);

    assert!(mass_err16 <= 1e-12 && mass_err32 <= 1e-12 && mass_err64 <= 1e-12);
    assert!((rho16 - rho_exact).abs() / rho_exact <= 1e-12);
    assert!((rho64 - rho_exact).abs() / rho_exact <= 1e-12);

    let e16 = (p16 - p_exact).abs() / p_exact;
    let e32 = (p32 - p_exact).abs() / p_exact;
    let e64 = (p64 - p_exact).abs() / p_exact;
    let order_1 = (e16 / e32).log2();
    let order_2 = (e32 / e64).log2();
    assert!(
        order_1 >= 0.90 && order_2 >= 0.90,
        "expected >= 1st-order convergence for backward-difference live deps_dt: e16={e16:.3e}, e32={e32:.3e}, e64={e64:.3e}, orders=({order_1:.2}, {order_2:.2})"
    );
    assert!(e64 < 0.01, "adiabatic pressure error at 64 steps too large: {e64:.3e}");
    assert!(
        (t64 - t_exact).abs() / t_exact < 0.01,
        "adiabatic temperature error at 64 steps too large"
    );

    // Negative control: disabling compaction work stays isothermal (T = T0).
    let (_rho_neg, p_neg, t_neg, _) = run_coupled_uniform_compaction(false, 64, t_end, eps0, eps1);
    let p_iso = p0 * ratio;
    assert!((p_neg - p_iso).abs() / p_iso <= 1e-12);
    assert!((t_neg - t0).abs() / t0 <= 1e-12);
    assert!((p_neg - p_exact).abs() / p_exact > 0.20);
}

// ─── 4. Transient deforming porous solid: mass, solid volume & work-energy ──

#[test]
fn coupled_deforming_solid_exact_discrete_work_energy_and_mass_conservation() {
    let _mpi = mpi_test_guard();
    let nx = 16usize;
    let dt = 2e-5;
    let cfg_mesh = make_mesh_cfg(nx, 1, 1, [1.0, 0.1, 0.1]);

    // 48 points in [0, 1] moving with compressive wave v(x) = -15 * sin(2*pi*x):
    // compacts around x = 0.5 (deps_dt < 0) and expands near x = 0, 1 (deps_dt > 0).
    let n_pts = 48usize;
    let total_vol = 1.0 * 0.1 * 0.1;
    let vp = 0.16 * total_vol / n_pts as f64;
    let total_v_pts = vp * n_pts as f64;
    let pts: Vec<PeriPoint> = (0..n_pts)
        .map(|i| {
            let x = (i as f64 + 0.5) / n_pts as f64;
            PeriPoint {
                id: (i + 1) as u64,
                pos: [x, 0.05, 0.05],
                vel: [-15.0 * (2.0 * PI * x).sin(), 0.0, 0.0],
                volume: vp,
            }
        })
        .collect();

    let mut peri = build_peri_subapp(&pts, 1000.0, dt);
    peri.add_plugins(VelocityVerletPlugin::new());
    fn zero_force(mut atoms: ResMut<Atom>) {
        for i in 0..atoms.nlocal() as usize {
            atoms.force[i] = [0.0; 3];
        }
    }
    peri.add_update_system(zero_force, ParticleSimScheduleSet::Force);

    // Non-uniform initial intrinsic pressure p(x) = p0 + dp * cos(2*pi*x) so
    // the global work integral -sum(p_c * deps_dt_c * V_c) is non-zero!
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let dp = 12_000.0;
    let init = move |x: Vec3| {
        let eos = IdealGas::air();
        let p = p0 + dp * (2.0 * PI * x[0]).cos();
        let t = p / (rho0 * R_GAS);
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p, t)) * 0.84
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Rusanov,
            IntrinsicLimiter::VanAlbada,
        ))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: Some(dt),
            viscous: false,
        }));

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::PERIODIC_X,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        include_drag_work: false,
        include_pressure_grad: false,
        integration: DragIntegration::Explicit,
        stage_weights: StageWeightScheme::ForwardEuler,
        ..Default::default()
    };
    let perm = PointPermeability::uniform(PermeabilityLaw::Zero);
    let mut parent = couple_peri_cfd_momentum(peri, cfd, pcfg, drag_cfg, perm, 1);

    let read_totals = |parent: &App| -> (f64, f64, Vec<f64>) {
        inspect_subapp_resource::<UniformMesh, _>(parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let mut mass = 0.0;
                let mut energy = 0.0;
                let mut p_local = Vec::with_capacity(nx);
                for i in 0..nx {
                    let c = mesh.idx_raw(i + ng, ng, ng);
                    let vc = mesh.cell_volume(c);
                    mass += state.u[c].rho * vc;
                    energy += state.u[c].rho_e * vc;
                    let u_intr = state.u[c] * (1.0 / por.eps[c]);
                    p_local.push(eos.pressure(&u_intr));
                }
                (mass, energy, p_local)
            })
        })
    };

    // Tick 0: seeds eps^0 and advances 1 Euler step with deps_dt = 0.
    parent.run();
    let (mass0, mut energy_prev, _) = read_totals(&parent);

    // Ticks 1..=6: verify exact discrete Forward Euler work-energy balance,
    // gas mass conservation, and solid volume conservation at every step.
    for step in 1..=6 {
        // Snapshot pre-step intrinsic pressures using the upcoming step's eps
        // Wait: in Forward Euler, p_c in volume_averaged_muscl_flux_system is
        // evaluated from state.u^n / eps^n (after deposit_points_system updates eps^n).
        let u_before: Vec<_> = inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let ng = mesh.n_ghost();
                (0..nx)
                    .map(|i| state.u[mesh.idx_raw(i + ng, ng, ng)])
                    .collect()
            })
        });

        parent.run();

        let stats = read_subapp_resource::<DepositionStats>(&parent, "cfd");
        let vol_err = relative_volume_error(stats.deposited_volume_local, total_v_pts);
        assert!(vol_err <= 1e-14, "step {step}: solid volume err={vol_err:.3e}");

        let (mass_now, energy_now, _) = read_totals(&parent);
        let mass_err = (mass_now - mass0).abs() / mass0;
        assert!(mass_err <= 1e-12, "step {step}: gas mass err={mass_err:.3e}");

        // Exact discrete work integral computed from state.u^n, eps^n, deps_dt^n:
        let (work_step, work_abs) =
            inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
                inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                    let por = reg.expect::<PorosityField>("PorosityField");
                    let eos = IdealGas::air();
                    let ng = mesh.n_ghost();
                    let mut w = 0.0;
                    let mut w_abs = 0.0;
                    for (i, &u_n) in u_before.iter().enumerate() {
                        let c = mesh.idx_raw(i + ng, ng, ng);
                        let p_n = eos.pressure(&(u_n * (1.0 / por.eps[c])));
                        let dw = -dt * p_n * por.deps_dt[c] * mesh.cell_volume(c);
                        w += dw;
                        w_abs += dw.abs();
                    }
                    (w, w_abs)
                })
            });

        assert!(work_abs > 1e-6, "step {step}: expected non-trivial compaction work");
        let d_energy = energy_now - energy_prev;
        let work_err = (d_energy - work_step).abs() / work_abs;
        assert!(
            work_err <= 1e-11,
            "step {step}: discrete work-energy balance violated: dE={d_energy:.12e}, W={work_step:.12e}, rel={work_err:.3e}"
        );
        energy_prev = energy_now;
    }
}
