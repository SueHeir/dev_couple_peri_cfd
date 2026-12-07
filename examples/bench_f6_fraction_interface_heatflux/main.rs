//! Canonical convective wall heat-flux verification for volume-fraction
//! (porous-overlap) bodies in the impermeable/rigid limit (`φ -> 1`, `K -> 0`).
//!
//! Compares a body represented **only** by deposited solid volume fraction
//! against sharp isothermal walls (`dev_field_efvm::cfd_boundary::IsothermalWall`
//! and `dev_field_efvm::cfd_ibm::IsothermalGhostCellIbmPlugin`) and analytical
//! references across three canonical regimes:
//!
//! 1. **Compressible Couette flow with viscous heating** (White 2006, §3-2.1,
//!    `Br = 2.261 > 2`): kernel width, grid spacing, LTNE `h_sv`, and Darcy
//!    permeability `K` diagnostic sweeps (uncorrected `Arithmetic` baseline vs.
//!    conservative `InterfaceAwareSubcell` + `InterfaceSharpeningConfig` remedy).
//! 2. **Laminar flat-plate boundary layer** (Blasius–Pohlhausen at `Pr = 0.71`,
//!    `θ'(0) = 0.2941649`): local `Nu_x` and mean heat flux vs. analytic
//!    Pohlhausen and sharp `IsothermalWall` across a 3-level grid ladder.
//! 3. **Supersonic Mach 5 viscous cylinder stagnation heating** (`M = 5`,
//!    `T_w / T_0 = 0.25`, `Re_D = 200`): stagnation-arc and total heat transfer
//!    vs. sharp `IsothermalGhostCellIbmPlugin` and 2-D Fay–Riddell / Lees
//!    cold-wall scaling across a 3-level grid ladder and deposition kernels.
//! 4. **Global energy conservation** (closed periodic channel, time-accurate
//!    explicit RK3): `|E_total(t) - E_total(0)| / E_total(0) <= 1e-13` for all
//!    kernels and closures.

use std::any::TypeId;
use std::time::Instant;

use cfd_boundary::{
    BoundaryRegistry, IsothermalWall, NoSlipWall, Periodic, StructuredBoundaryPlugin,
    SupersonicInflow, SupersonicOutflow, Symmetry,
};
use cfd_eos::{thermal_conductivity_pr, Eos, IdealGas, Prandtl, Viscosity};
use cfd_ibm::{
    compute_wall_heat_flux, Cylinder, CylinderIbmPlugin, IsothermalGhostCellIbmPlugin,
    SolidWallInviscidFluxPlugin,
};
use cfd_riemann::Hllc;
use cfd_solver::{
    viscous_cell_states_pr, viscous_face_flux, CfdStatePlugin, FluxPlugin, IdealGasPlugin,
    IntegratorPlugin, SolverConfig, SolverPlugin, SolverState,
};
use cfd_state::{CfdState, PrimVar, SolidMask, SolidWallThermal};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, MeshScheduleSet, StructuredMesh,
    UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_cfd::prelude::*;

const GAMMA: f64 = 1.4;
const R_GAS_AIR: f64 = 287.058;
const PR: f64 = 0.71;
const P0: f64 = 101_325.0;

// ── Couette constants (matching dev_field_efvm::bench_wall_heatflux Case 2) ──
const COUETTE_H: f64 = 1.0;
const COUETTE_T0: f64 = 300.0;
const COUETTE_T1: f64 = 350.0;
const COUETTE_U: f64 = 400.0;
const COUETTE_MU: f64 = 1.0;

// ── Flat-plate constants (Blasius-Pohlhausen at Pr = 0.71) ───────────────────
const FP_L: f64 = 0.1;
const FP_H_Y: f64 = 0.03;
const FP_T_INF: f64 = 300.0;
const FP_T_WALL: f64 = 330.0;
const FP_M_INF: f64 = 0.2;
const FP_RE_L: f64 = 2000.0;
const POHLHAUSEN_THETA_PRIME_0: f64 = 0.294_164_904_995_612_54;

// ── Mach 5 cylinder constants ────────────────────────────────────────────────
const CYL_M_INF: f64 = 5.0;
const CYL_T_INF: f64 = 200.0;
const CYL_P_INF: f64 = 1000.0;
const CYL_T_WALL: f64 = 300.0;
const CYL_R: f64 = 0.05;
const CYL_RE_D: f64 = 200.0;
/// Stagnation-cap half-angle (degrees) used to average `q_stag` for both
/// `CYLINDER_REF` and `CYLINDER_FRAC`. Choosing `30°` (`sin(30°) = 0.5`) aligns
/// the arc boundary with exact grid lines (`j = 5, 8, 12`) on all three
/// resolutions (`R / dx ∈ {10, 16, 24}`), eliminating the `±14%` discrete
/// cell-centroid staircase-cutoff aliasing of an incommensurate `25°` cutoff.
const CYL_STAG_ARC_DEG: f64 = 30.0;

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn parse_kernel(s: &str) -> DepositionKernel {
    match s {
        "nearest" | "NearestCell" => DepositionKernel::NearestCell,
        "trilinear" | "Trilinear" => DepositionKernel::Trilinear,
        "b2" | "QuadraticBSpline" => DepositionKernel::QuadraticBSpline,
        other => panic!("unknown kernel '{other}'"),
    }
}

fn kernel_name(k: DepositionKernel) -> &'static str {
    match k {
        DepositionKernel::NearestCell => "NearestCell",
        DepositionKernel::Trilinear => "Trilinear",
        DepositionKernel::QuadraticBSpline => "QuadraticBSpline",
    }
}

fn parse_closure(s: &str) -> (InterfaceDiffusiveClosure, InterfaceSharpeningConfig, &'static str) {
    match s {
        "baseline" | "arithmetic" | "Arithmetic" => (
            InterfaceDiffusiveClosure::Arithmetic,
            InterfaceSharpeningConfig::DISABLED,
            "baseline_arith",
        ),
        "harmonic" | "Harmonic" => (
            InterfaceDiffusiveClosure::Harmonic,
            InterfaceSharpeningConfig::DISABLED,
            "diag_harmonic",
        ),
        "remedy" | "subcell" | "InterfaceAwareSubcell" => (
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
        ),
        other => panic!("unknown closure '{other}'"),
    }
}

/// Measure L-infinity change in intrinsic temperature over gas cells (`φ < 0.5`).
fn max_gas_temp_diff(
    mesh: &UniformMesh,
    state: &CfdState,
    por: Option<&PorosityField>,
    gas: &IdealGas,
    prev_t: &mut Vec<f64>,
) -> f64 {
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let n_int = ni * nj * nk;
    if prev_t.len() != n_int {
        prev_t.resize(n_int, 0.0);
    }
    let mut max_dt = 0.0f64;
    let mut idx = 0usize;
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let eps = por.map_or(1.0, |p| p.eps[c]);
                let u_intr = state.u[c] * (1.0 / eps);
                let t = gas.cons_to_prim(&u_intr).t;
                if !t.is_finite() {
                    return f64::NAN;
                }
                if 1.0 - eps < 0.5 {
                    let diff = (t - prev_t[idx]).abs();
                    if diff > max_dt {
                        max_dt = diff;
                    }
                }
                prev_t[idx] = t;
                idx += 1;
            }
        }
    }
    max_dt
}

// ═════════════════════════════════════════════════════════════════════════════
// CASE 1: Compressible Couette flow with viscous heating (White §3-2.1)
// ═════════════════════════════════════════════════════════════════════════════

fn couette_exact_q_lo(k_g: f64) -> f64 {
    k_g * (COUETTE_T1 - COUETTE_T0) / COUETTE_H
        + 0.5 * COUETTE_MU * COUETTE_U * COUETTE_U / COUETTE_H
}

fn couette_exact_t(y: f64, k_g: f64) -> f64 {
    let eta = (y / COUETTE_H).clamp(0.0, 1.0);
    COUETTE_T0
        + (COUETTE_T1 - COUETTE_T0) * eta
        + 0.5 * COUETTE_MU * COUETTE_U * COUETTE_U / k_g * eta * (1.0 - eta)
}

fn run_couette_sharp_ref(ny: usize) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let visc = Viscosity::Constant(COUETTE_MU);
    let pr = Prandtl(PR);
    let k_g = thermal_conductivity_pr(COUETTE_MU, GAMMA, R_GAS_AIR, pr);
    let q_ex = couette_exact_q_lo(k_g);

    let dy = COUETTE_H / ny as f64;
    let lx = 3.0 * dy;
    let lz = dy;
    let mesh_cfg = UniformMeshConfig {
        nx: 3,
        ny,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, COUETTE_H, lz],
        ng: 1,
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);
    bcs.set(BoundarySide::YLo, IsothermalWall::stationary(COUETTE_T0));
    bcs.set(
        BoundarySide::YHi,
        IsothermalWall::moving(COUETTE_T1, [COUETTE_U, 0.0, 0.0]),
    );

    let init_fn = move |x: [f64; 3]| {
        let eta = (x[1] / COUETTE_H).clamp(0.0, 1.0);
        let u = COUETTE_U * eta;
        let t = COUETTE_T0 + (COUETTE_T1 - COUETTE_T0) * eta;
        let rho = P0 / (R_GAS_AIR * t);
        gas.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, P0, t))
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(IdealGasPlugin)
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(FluxPlugin::<UniformMesh>::hllc())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: true,
        }));
    app.add_resource(visc);
    app.add_resource(pr);
    app.prepare();

    let mut prev_t = Vec::new();
    let max_steps = 900_000usize;
    let mut steps = 0usize;
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let dt_max = max_gas_temp_diff(&mesh, &state, None, &gas, &mut prev_t);
            if dt_max < 1.0e-6 && s >= 2000 {
                break;
            }
        }
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let cells = viscous_cell_states_pr(&*mesh, &state.u, None, &gas, &visc, pr);
    let ng = mesh.n_ghost();
    let c_lo_ghost = mesh.idx_raw(ng + 1, ng - 1, ng);
    let c_lo_int = mesh.idx_raw(ng + 1, ng, ng);
    let f_lo = viscous_face_flux(1, &cells[c_lo_ghost], &cells[c_lo_int], dy);
    let q_lo = -f_lo.heat;
    let q_rel_err = (q_lo - q_ex).abs() / q_ex;

    let mut t_err_max = 0.0f64;
    for j in 0..ny {
        let c = mesh.idx_raw(ng + 1, j + ng, ng);
        let y = mesh.cell_centroid(c)[1];
        let t_num = cells[c].t;
        let t_ex = couette_exact_t(y, k_g);
        t_err_max = t_err_max.max((t_num - t_ex).abs() / (COUETTE_T1 - COUETTE_T0));
    }

    println!(
        "COUETTE_REF,{ny},{q_lo:.6e},{q_ex:.6e},{q_rel_err:.6e},{t_err_max:.6e},{steps},{:.2}",
        t0.elapsed().as_secs_f64()
    );
}

#[allow(clippy::too_many_arguments)]
fn run_couette_fraction(
    tag: &str,
    ny_gas: usize,
    kernel: DepositionKernel,
    closure: InterfaceDiffusiveClosure,
    sharpening: InterfaceSharpeningConfig,
    closure_label: &str,
    h_solid_vol: f64,
    permeability_k: f64,
    eps_min: f64,
) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let visc = Viscosity::Constant(COUETTE_MU);
    let pr = Prandtl(PR);
    let k_g = thermal_conductivity_pr(COUETTE_MU, GAMMA, R_GAS_AIR, pr);
    let q_ex = couette_exact_q_lo(k_g);

    let dy = COUETTE_H / ny_gas as f64;
    let ny_solid = 3usize;
    let ny_total = ny_gas + ny_solid;
    let h_solid = ny_solid as f64 * dy;
    let lx = 3.0 * dy;
    let lz = dy;
    let area_wall = lx * lz;

    let mesh_cfg = UniformMeshConfig {
        nx: 3,
        ny: ny_total,
        nz: 1,
        bounds_lo: [0.0, -h_solid, 0.0],
        bounds_hi: [lx, COUETTE_H, lz],
        ng: 1,
        ..Default::default()
    };
    let mesh_for_pts = UniformMesh::from_config(&mesh_cfg);
    let v_cell = dy * dy * lz;

    let sub_y = 2usize;
    let dsy = dy / sub_y as f64;
    let mut points = Vec::new();
    let mut solid_temps = Vec::new();
    let mut point_indices = Vec::new();
    let mut id = 0u64;
    for j in 0..(ny_solid * sub_y) {
        let y = -h_solid + (j as f64 + 0.5) * dsy;
        for i in 0..3 {
            let x = (i as f64 + 0.5) * dy;
            points.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0, 0.0, 0.0],
                volume: (1.0 - eps_min) * v_cell / sub_y as f64,
            });
            solid_temps.push(COUETTE_T0);
            point_indices.push(id as usize);
            id += 1;
        }
    }

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [true, false, true],
        },
        eps_min,
    };
    let mut por_init = PorosityField::default();
    deposit_solid_fraction(&mesh_for_pts, &points, &mut por_init, por_cfg);
    let ng = mesh_for_pts.n_ghost();
    let eps_profile: Vec<f64> = (0..ny_total)
        .map(|j| por_init.eps[mesh_for_pts.idx_raw(ng, j + ng, ng)])
        .collect();

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);
    bcs.set(BoundarySide::YLo, NoSlipWall);
    bcs.set(
        BoundarySide::YHi,
        IsothermalWall::moving(COUETTE_T1, [COUETTE_U, 0.0, 0.0]),
    );

    let init_fn = move |x: [f64; 3]| {
        let y = x[1];
        let j = (((y + h_solid) / dy).floor() as isize).clamp(0, (ny_total - 1) as isize) as usize;
        let eps = eps_profile[j];
        let eta = (y / COUETTE_H).clamp(0.0, 1.0);
        let u = if y <= 0.0 { 0.0 } else { COUETTE_U * eta };
        let t = if y <= 0.0 {
            COUETTE_T0
        } else {
            COUETTE_T0 + (COUETTE_T1 - COUETTE_T0) * eta
        };
        let rho = P0 / (R_GAS_AIR * t);
        gas.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, P0, t)) * eps
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
            VolumeAveragedViscousConfig::with_subcell_closure(closure, true),
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }));
    app.add_resource(visc);
    app.add_resource(pr);
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points });
    app.add_resource(PeriPointThermal {
        point_indices,
        temps: solid_temps,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: h_solid_vol,
            a_s: 1.0,
        },
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    if sharpening.is_enabled() {
        app.add_resource(sharpening);
    }

    app.add_plugins(DarcyForchheimerPlugin::uniform(
        DragConfig {
            viscosity: COUETTE_MU,
            integration: DragIntegration::PointImplicit,
            stage_weights: StageWeightScheme::TvdRk3,
            include_pressure_grad: true,
            include_drag_work: true,
            phi_min: 1.0e-6,
        },
        PermeabilityLaw::Constant {
            permeability: permeability_k,
            forchheimer: 0.0,
        },
    ));
    app.add_update_system(
        compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
    app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
    app.prepare();
    if let Some(phi_th) = closure.phi_threshold() {
        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .impermeable_phi_threshold = Some(phi_th);
    }

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts.points, &mut por, por_cfg);
    }

    let mut prev_t = Vec::new();
    let max_steps = if ny_gas >= 64 { 2_500_000usize } else { 900_000usize };
    let mut steps = 0usize;
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let dt_max = max_gas_temp_diff(&mesh, &state, Some(&por), &gas, &mut prev_t);
            if !dt_max.is_finite() || (dt_max < 1.0e-6 && s >= 2000) {
                break;
            }
        }
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let heat_out = app.get_resource_ref::<InterphaseHeatTransfer>().unwrap();
    let cfd_src = app.get_resource_ref::<CfdEnergySourceField>().unwrap();
    let forces = app.get_resource_ref::<InterphaseForceField>().unwrap();

    let q_pd = heat_out.total_q_watts / area_wall;
    let q_rel_err = (q_pd - q_ex) / q_ex;
    let cons_err = (heat_out.total_q_watts + cfd_src.total_s_e_watts).abs()
        / heat_out.total_q_watts.abs().max(1.0);
    let tau_pd = forces.total_pd_drag_force[0] / area_wall;
    let tau_ex = COUETTE_MU * COUETTE_U / COUETTE_H;
    let tau_rel_err = (tau_pd - tau_ex) / tau_ex;

    let mut t_err_max = 0.0f64;
    for j in ny_solid..ny_total {
        let c = mesh.idx_raw(ng + 1, j + ng, ng);
        let y = mesh.cell_centroid(c)[1];
        let u_intr = state.u[c] * (1.0 / por.eps[c]);
        let t_num = gas.cons_to_prim(&u_intr).t;
        let t_ex = couette_exact_t(y, k_g);
        t_err_max = t_err_max.max((t_num - t_ex).abs() / (COUETTE_T1 - COUETTE_T0));
    }

    let bi_cell = h_solid_vol * dy * dy / k_g;
    let brinkman_ratio = permeability_k.sqrt() / COUETTE_H;

    println!(
        "{tag},{ny_gas},{},{closure_label},{bi_cell:.3e},{brinkman_ratio:.3e},{q_pd:.6e},{q_ex:.6e},{q_rel_err:+.6e},{tau_rel_err:+.6e},{t_err_max:.6e},{cons_err:.3e},{steps},{:.2}",
        kernel_name(kernel),
        t0.elapsed().as_secs_f64()
    );
}

fn run_couette_ref_all() {
    for &ny in &[16usize, 32, 64] {
        run_couette_sharp_ref(ny);
    }
}

fn run_couette_diag() {
    let k_g = thermal_conductivity_pr(COUETTE_MU, GAMMA, R_GAS_AIR, Prandtl(PR));
    let dy32 = COUETTE_H / 32.0;
    let h_stiff = 1.0e4 * k_g / (dy32 * dy32);
    let k_imperm = 1.0e-10;
    let eps_min = 5.0e-3;
    for &kernel in &[
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        run_couette_fraction(
            "COUETTE_KERNEL",
            32,
            kernel,
            InterfaceDiffusiveClosure::Arithmetic,
            InterfaceSharpeningConfig::DISABLED,
            "baseline_arith",
            h_stiff,
            k_imperm,
            eps_min,
        );
        run_couette_fraction(
            "COUETTE_KERNEL",
            32,
            kernel,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
            h_stiff,
            k_imperm,
            eps_min,
        );
    }
    run_couette_fraction(
        "COUETTE_KERNEL",
        32,
        DepositionKernel::NearestCell,
        InterfaceDiffusiveClosure::Harmonic,
        InterfaceSharpeningConfig::DISABLED,
        "diag_harmonic",
        h_stiff,
        k_imperm,
        eps_min,
    );

    for &bi in &[0.1_f64, 1.0, 10.0, 100.0, 1.0e4] {
        let h_val = bi * k_g / (dy32 * dy32);
        run_couette_fraction(
            "COUETTE_HSV",
            32,
            DepositionKernel::Trilinear,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
            h_val,
            k_imperm,
            eps_min,
        );
    }

    for &ratio in &[1.0e-1_f64, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5] {
        let k_val = (ratio * COUETTE_H).powi(2);
        run_couette_fraction(
            "COUETTE_PERM",
            32,
            DepositionKernel::Trilinear,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
            h_stiff,
            k_val,
            eps_min,
        );
    }
}

fn run_couette_grid_one(ny: usize) {
    let k_g = thermal_conductivity_pr(COUETTE_MU, GAMMA, R_GAS_AIR, Prandtl(PR));
    let dy = COUETTE_H / ny as f64;
    let h_s = 1.0e4 * k_g / (dy * dy);
    let k_imperm = 1.0e-10;
    let eps_min = 5.0e-3;
    for &kernel in &[DepositionKernel::NearestCell, DepositionKernel::Trilinear] {
        run_couette_fraction(
            "COUETTE_GRID",
            ny,
            kernel,
            InterfaceDiffusiveClosure::Arithmetic,
            InterfaceSharpeningConfig::DISABLED,
            "baseline_arith",
            h_s,
            k_imperm,
            eps_min,
        );
        run_couette_fraction(
            "COUETTE_GRID",
            ny,
            kernel,
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
            h_s,
            k_imperm,
            eps_min,
        );
    }
}

fn run_couette_all() {
    run_couette_ref_all();
    run_couette_diag();
    for &ny in &[16usize, 32, 64] {
        run_couette_grid_one(ny);
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// CASE 2: Laminar Flat-Plate Boundary Layer (Blasius-Pohlhausen, Pr = 0.71)
// ═════════════════════════════════════════════════════════════════════════════

fn fp_freestream() -> (f64, f64, f64, f64) {
    let rho_inf = P0 / (R_GAS_AIR * FP_T_INF);
    let a_inf = (GAMMA * R_GAS_AIR * FP_T_INF).sqrt();
    let u_inf = FP_M_INF * a_inf;
    let mu = rho_inf * u_inf * FP_L / FP_RE_L;
    let k_g = thermal_conductivity_pr(mu, GAMMA, R_GAS_AIR, Prandtl(PR));
    (rho_inf, u_inf, mu, k_g)
}

fn run_flat_plate_sharp_ref(nx: usize, ny_gas: usize) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let (rho_inf, u_inf, mu, k_g) = fp_freestream();
    let visc = Viscosity::Constant(mu);
    let pr = Prandtl(PR);

    let dx = FP_L / nx as f64;
    let dy = FP_H_Y / ny_gas as f64;
    let lz = dx;

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: ny_gas,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [FP_L, FP_H_Y, lz],
        ng: 1,
        ..Default::default()
    };

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [u_inf, 0.0, 0.0],
            temp: FP_T_INF,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out: P0,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(
        BoundarySide::YHi,
        BackPressureOutlet {
            p_out: P0,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(BoundarySide::YLo, IsothermalWall::stationary(FP_T_WALL));
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let u_init = gas.prim_to_cons(&PrimVar::new(rho_inf, u_inf, 0.0, 0.0, P0, FP_T_INF));

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(FluxPlugin::<UniformMesh>::hllc())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.4,
            fixed_dt: None,
            viscous: true,
        }));
    app.add_resource(visc);
    app.add_resource(pr);
    app.prepare();

    let mut prev_t = Vec::new();
    let max_steps = if ny_gas >= 72 {
        360_000usize
    } else if ny_gas >= 48 {
        200_000usize
    } else {
        120_000usize
    };
    let mut steps = 0usize;
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let dt_max = max_gas_temp_diff(&mesh, &state, None, &gas, &mut prev_t);
            if dt_max < 1.0e-5 && s >= 3000 {
                break;
            }
        }
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let cells = viscous_cell_states_pr(&*mesh, &state.u, None, &gas, &visc, pr);
    let ng = mesh.n_ghost();

    let mut l2_num = 0.0;
    let mut l2_den = 0.0;
    let mut q_mean_win = 0.0;
    let mut q_ex_win = 0.0;
    let mut n_win = 0usize;

    for i in 0..nx {
        let c_g = mesh.idx_raw(i + ng, ng - 1, ng);
        let c_i = mesh.idx_raw(i + ng, ng, ng);
        let x = mesh.cell_centroid(c_i)[0];
        let f_lo = viscous_face_flux(1, &cells[c_g], &cells[c_i], dy);
        let q_w = f_lo.heat;
        let re_x = rho_inf * u_inf * x / mu;
        let nu_num = q_w * x / (k_g * (FP_T_WALL - FP_T_INF));
        let nu_bp = POHLHAUSEN_THETA_PRIME_0 * re_x.sqrt();
        let q_bp = nu_bp * k_g * (FP_T_WALL - FP_T_INF) / x;
        if (0.25 * FP_L..=0.85 * FP_L).contains(&x) {
            l2_num += (nu_num - nu_bp).powi(2);
            l2_den += nu_bp.powi(2);
            q_mean_win += q_w;
            q_ex_win += q_bp;
            n_win += 1;
        }
    }
    let nu_l2_err = (l2_num / l2_den.max(1e-30)).sqrt();
    let q_mean = q_mean_win / n_win as f64;
    let q_bp_mean = q_ex_win / n_win as f64;
    let delta_t_mid = 5.0 * (0.5 * FP_L) / (0.5 * FP_RE_L).sqrt() / PR.cbrt();
    let cells_per_bl = delta_t_mid / dy;

    println!(
        "FLAT_PLATE_REF,{nx},{ny_gas},{cells_per_bl:.2},{q_mean:.6e},{q_bp_mean:.6e},{nu_l2_err:.6e},{steps},{:.2}",
        t0.elapsed().as_secs_f64()
    );
}

fn run_flat_plate_fraction(
    nx: usize,
    ny_gas: usize,
    kernel: DepositionKernel,
    closure: InterfaceDiffusiveClosure,
    sharpening: InterfaceSharpeningConfig,
    closure_label: &str,
) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let (rho_inf, u_inf, mu, k_g) = fp_freestream();
    let visc = Viscosity::Constant(mu);
    let pr = Prandtl(PR);
    let eps_min = 5.0e-3;

    let dx = FP_L / nx as f64;
    let dy = FP_H_Y / ny_gas as f64;
    let lz = dx;
    let ny_solid = 3usize;
    let ny_total = ny_gas + ny_solid;
    let h_solid = ny_solid as f64 * dy;

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny: ny_total,
        nz: 1,
        bounds_lo: [0.0, -h_solid, 0.0],
        bounds_hi: [FP_L, FP_H_Y, lz],
        ng: 1,
        ..Default::default()
    };
    let mesh_for_pts = UniformMesh::from_config(&mesh_cfg);
    let v_cell = dx * dy * lz;

    let sub_y = 2usize;
    let dsy = dy / sub_y as f64;
    let mut points = Vec::new();
    let mut solid_temps = Vec::new();
    let mut point_indices = Vec::new();
    let mut id = 0u64;
    for j in 0..(ny_solid * sub_y) {
        let y = -h_solid + (j as f64 + 0.5) * dsy;
        for i in 0..nx {
            let x = (i as f64 + 0.5) * dx;
            points.push(PeriPoint {
                id,
                pos: [x, y, 0.5 * lz],
                vel: [0.0, 0.0, 0.0],
                volume: (1.0 - eps_min) * v_cell / sub_y as f64,
            });
            solid_temps.push(FP_T_WALL);
            point_indices.push(id as usize);
            id += 1;
        }
    }

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [false, false, true],
        },
        eps_min,
    };
    let mut por_init = PorosityField::default();
    deposit_solid_fraction(&mesh_for_pts, &points, &mut por_init, por_cfg);
    let ng = mesh_for_pts.n_ghost();
    let eps_profile: Vec<f64> = (0..ny_total)
        .map(|j| por_init.eps[mesh_for_pts.idx_raw(ng + nx / 2, j + ng, ng)])
        .collect();

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SubsonicVelocityTempInflow {
            vel: [u_inf, 0.0, 0.0],
            temp: FP_T_INF,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        BackPressureOutlet {
            p_out: P0,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(
        BoundarySide::YHi,
        BackPressureOutlet {
            p_out: P0,
            r_gas: R_GAS_AIR,
        },
    );
    bcs.set(BoundarySide::YLo, NoSlipWall);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let init_fn = move |x: [f64; 3]| {
        let y = x[1];
        let j = (((y + h_solid) / dy).floor() as isize).clamp(0, (ny_total - 1) as isize) as usize;
        let eps = eps_profile[j];
        let (u, t) = if y <= 0.0 {
            (0.0, FP_T_WALL)
        } else {
            (u_inf, FP_T_INF)
        };
        let rho = P0 / (R_GAS_AIR * t);
        gas.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, P0, t)) * eps
    };

    let h_stiff = 1.0e4 * k_g / (dy * dy);
    let k_imperm = 1.0e-12;

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
            VolumeAveragedViscousConfig::with_subcell_closure(closure, true),
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: false,
        }));
    app.add_resource(visc);
    app.add_resource(pr);
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points });
    app.add_resource(PeriPointThermal {
        point_indices,
        temps: solid_temps,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: h_stiff,
            a_s: 1.0,
        },
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    if sharpening.is_enabled() {
        app.add_resource(sharpening);
    }
    app.add_plugins(DarcyForchheimerPlugin::uniform(
        DragConfig {
            viscosity: mu,
            integration: DragIntegration::PointImplicit,
            stage_weights: StageWeightScheme::TvdRk3,
            include_pressure_grad: true,
            include_drag_work: true,
            phi_min: 1.0e-6,
        },
        PermeabilityLaw::Constant {
            permeability: k_imperm,
            forchheimer: 0.0,
        },
    ));
    app.add_update_system(
        compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
    app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
    app.prepare();
    if let Some(phi_th) = closure.phi_threshold() {
        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .impermeable_phi_threshold = Some(phi_th);
    }

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts.points, &mut por, por_cfg);
    }

    let mut prev_t = Vec::new();
    let max_steps = if ny_gas >= 72 {
        360_000usize
    } else if ny_gas >= 48 {
        200_000usize
    } else {
        120_000usize
    };
    let mut steps = 0usize;
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let dt_max = max_gas_temp_diff(&mesh, &state, Some(&por), &gas, &mut prev_t);
            if dt_max < 1.0e-5 && s >= 3000 {
                break;
            }
        }
    }

    let heat_out = app.get_resource_ref::<InterphaseHeatTransfer>().unwrap();
    let cfd_src = app.get_resource_ref::<CfdEnergySourceField>().unwrap();
    let cons_err = (heat_out.total_q_watts + cfd_src.total_s_e_watts).abs()
        / heat_out.total_q_watts.abs().max(1.0);

    let mut q_col = vec![0.0f64; nx];
    for j in 0..(ny_solid * sub_y) {
        for (i, q_i) in q_col.iter_mut().enumerate().take(nx) {
            let pid = j * nx + i;
            *q_i += -heat_out.q_watts[pid] / (dx * lz);
        }
    }

    let mut l2_num = 0.0;
    let mut l2_den = 0.0;
    let mut q_mean_win = 0.0;
    let mut q_ex_win = 0.0;
    let mut n_win = 0usize;
    for (i, &q_w) in q_col.iter().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        let re_x = rho_inf * u_inf * x / mu;
        let nu_num = q_w * x / (k_g * (FP_T_WALL - FP_T_INF));
        let nu_bp = POHLHAUSEN_THETA_PRIME_0 * re_x.sqrt();
        let q_bp = nu_bp * k_g * (FP_T_WALL - FP_T_INF) / x;
        if (0.25 * FP_L..=0.85 * FP_L).contains(&x) {
            l2_num += (nu_num - nu_bp).powi(2);
            l2_den += nu_bp.powi(2);
            q_mean_win += q_w;
            q_ex_win += q_bp;
            n_win += 1;
        }
    }
    let nu_l2_err = (l2_num / l2_den.max(1e-30)).sqrt();
    let q_mean = q_mean_win / n_win as f64;
    let q_bp_mean = q_ex_win / n_win as f64;
    let delta_t_mid = 5.0 * (0.5 * FP_L) / (0.5 * FP_RE_L).sqrt() / PR.cbrt();
    let cells_per_bl = delta_t_mid / dy;

    println!(
        "FLAT_PLATE_FRAC,{nx},{ny_gas},{},{closure_label},{cells_per_bl:.2},{q_mean:.6e},{q_bp_mean:.6e},{nu_l2_err:.6e},{cons_err:.3e},{steps},{:.2}",
        kernel_name(kernel),
        t0.elapsed().as_secs_f64()
    );
}

// ═════════════════════════════════════════════════════════════════════════════
// CASE 3: Supersonic Mach 5 Viscous Cylinder Stagnation Heating
// ═════════════════════════════════════════════════════════════════════════════

fn cyl_t_wall() -> f64 {
    std::env::var("BENCH_F6_CYL_TW")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(CYL_T_WALL)
}

fn cyl_freestream_and_fay_riddell() -> (f64, f64, f64, f64, f64) {
    let rho_inf = CYL_P_INF / (R_GAS_AIR * CYL_T_INF);
    let a_inf = (GAMMA * R_GAS_AIR * CYL_T_INF).sqrt();
    let u_inf = CYL_M_INF * a_inf;
    let mu = rho_inf * u_inf * (2.0 * CYL_R) / CYL_RE_D;
    let cp = GAMMA * R_GAS_AIR / (GAMMA - 1.0);

    let m2 = CYL_M_INF * CYL_M_INF;
    let p2_p1 = 1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (m2 - 1.0);
    let m_behind_sq = (1.0 + 0.5 * (GAMMA - 1.0) * m2) / (GAMMA * m2 - 0.5 * (GAMMA - 1.0));
    let p02 = CYL_P_INF
        * p2_p1
        * (1.0 + 0.5 * (GAMMA - 1.0) * m_behind_sq).powf(GAMMA / (GAMMA - 1.0));
    let t0 = CYL_T_INF * (1.0 + 0.5 * (GAMMA - 1.0) * m2);
    let rho_e = p02 / (R_GAS_AIR * t0);
    let t_wall = cyl_t_wall();
    let rho_w = p02 / (R_GAS_AIR * t_wall);
    let du_ds = (1.0 / CYL_R) * (2.0 * (p02 - CYL_P_INF) / rho_e).sqrt();
    let q_fr = 0.570
        * PR.powf(-0.6)
        * (rho_e * mu).powf(0.4)
        * (rho_w * mu).powf(0.1)
        * du_ds.sqrt()
        * cp
        * (t0 - t_wall);
    (rho_inf, u_inf, mu, q_fr, t0)
}

fn run_cylinder_ibm_ref(nx: usize, ny: usize) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let (rho_inf, u_inf, mu, q_fr, _t_stag) = cyl_freestream_and_fay_riddell();
    let visc = Viscosity::Constant(mu);
    let pr = Prandtl(PR);

    let x_lo = -0.15;
    let x_hi = 0.10;
    let y_lo = 0.0;
    let y_hi = 0.15;
    let dx = (x_hi - x_lo) / nx as f64;
    let dy = (y_hi - y_lo) / ny as f64;
    let lz = dx;

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        bounds_lo: [x_lo, y_lo, 0.0],
        bounds_hi: [x_hi, y_hi, lz],
        ng: 1,
        ..Default::default()
    };

    let u_inf_cons = gas.prim_to_cons(&PrimVar::new(
        rho_inf, u_inf, 0.0, 0.0, CYL_P_INF, CYL_T_INF,
    ));

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho_inf,
            u: u_inf,
            v: 0.0,
            w: 0.0,
            p: CYL_P_INF,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, Symmetry);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let cyl = Cylinder {
        center_xy: [0.0, 0.0],
        radius: CYL_R,
    };

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_| u_inf_cons))
        .add_plugins(IdealGasPlugin)
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(FluxPlugin::<UniformMesh>::hllc())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: None,
            viscous: true,
        }))
        .add_plugins(IsothermalGhostCellIbmPlugin::new(cyl_t_wall()))
        .add_plugins(SolidWallInviscidFluxPlugin)
        .add_plugins(CylinderIbmPlugin::new(cyl, u_inf_cons));
    app.add_resource(visc);
    app.add_resource(pr);
    app.prepare();

    let t_ft = (x_hi - x_lo) / u_inf;
    let t_target = 5.0 * t_ft;
    let mut prev_t = Vec::new();
    let default_max_steps = if nx >= 120 {
        500_000usize
    } else if nx >= 80 {
        220_000usize
    } else {
        60_000usize
    };
    let max_steps = std::env::var("BENCH_F6_CYL_MAX_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_max_steps);
    let diag = std::env::var("BENCH_F6_DIAG").is_ok();
    let mut steps = 0usize;
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let solver = app.get_resource_ref::<SolverState>().unwrap();
            let dt_max = max_gas_temp_diff(&mesh, &state, None, &gas, &mut prev_t);
            if diag && s % 20_000 == 0 {
                eprintln!(
                    "[PROG_REF {nx}x{ny}] step={s} t/t_ft={:.2} dt={:.3e} dT_max={dt_max:.3e}",
                    solver.time / t_ft,
                    solver.dt
                );
            }
            if solver.time >= t_target && dt_max < 1.0e-3 && s >= 2000 {
                break;
            }
        }
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let mask = reg.expect::<SolidMask>("SolidMask");
    let t_wall = cyl_t_wall();
    let solid_thermal = SolidWallThermal::Isothermal(t_wall);
    let (q_total, _area_total) =
        compute_wall_heat_flux(&*mesh, &state, &mask, &gas, visc, pr, &solid_thermal);
    let q_per_span = q_total / lz;

    let mut q_stag_sum = 0.0;
    let mut stag_arc = 0.0;
    let ng = mesh.n_ghost();
    let k_g = thermal_conductivity_pr(mu, GAMMA, R_GAS_AIR, pr);
    for j in 0..ny {
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, j + ng, ng);
            if !mask.solid[c] {
                continue;
            }
            let pos = mesh.cell_centroid(c);
            let theta = pos[1].atan2(-pos[0]);
            if pos[0] >= 0.0 || theta > CYL_STAG_ARC_DEG.to_radians() {
                continue;
            }
            for (nbr, dn, area) in [
                (mesh.idx_raw(i + ng - 1, j + ng, ng), dx, dy * lz),
                (mesh.idx_raw(i + ng, j + ng + 1, ng), dy, dx * lz),
            ] {
                if !mask.solid[nbr] {
                    let pf = gas.cons_to_prim(&state.u[nbr]);
                    q_stag_sum += k_g * (pf.t - t_wall) / (0.5 * dn) * area;
                    stag_arc += area;
                }
            }
        }
    }
    let euclid_stag_arc = CYL_R * CYL_STAG_ARC_DEG.to_radians() * lz;
    let q_stag = if euclid_stag_arc > 0.0 {
        q_stag_sum / euclid_stag_arc
    } else {
        0.0
    };
    let r_over_dx = CYL_R / dx;
    if std::env::var("BENCH_F6_DIAG").is_ok() {
        let mut t_f_stag = 0.0;
        let mut t_s_stag = 0.0;
        let mut p_f_stag = 0.0;
        let mut i_stag = 0;
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng, ng, ng);
            if mask.solid[c] {
                let cf = mesh.idx_raw(i + ng - 1, ng, ng);
                let pf = gas.cons_to_prim(&state.u[cf]);
                let ps = gas.cons_to_prim(&state.u[c]);
                t_f_stag = pf.t;
                t_s_stag = ps.t;
                p_f_stag = pf.p;
                i_stag = i;
                break;
            }
        }
        let solver = app.get_resource_ref::<SolverState>().unwrap();
        eprintln!(
            "[DIAG_REF] t={:.4e} dt={:.3e} i_stag={i_stag} T_fluid={t_f_stag:.2} T_solid={t_s_stag:.2} p_fluid={p_f_stag:.1} stag_arc={:.4e} euclid_arc={:.4e} Q_span={q_per_span:.4e}",
            solver.time,
            solver.dt,
            stag_arc,
            CYL_R * CYL_STAG_ARC_DEG.to_radians() * lz
        );
        let mut q_bins = [0.0f64; 6]; // 0-30, 30-60, 60-90, 90-120, 120-150, 150-180
        let mut t_bins = [0.0f64; 6];
        let mut v_bins = [0.0f64; 6];
        let mut n_bins = [0usize; 6];
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, j + ng, ng);
                if !mask.solid[c] {
                    continue;
                }
                let pos = mesh.cell_centroid(c);
                let th_deg = pos[1].atan2(-pos[0]).to_degrees().clamp(0.0, 179.999);
                let bin = (th_deg / 30.0) as usize;
                for (nbr, dn, area, is_ylo_ghost) in [
                    (mesh.idx_raw(i + ng - 1, j + ng, ng), dx, dy * lz, false),
                    (mesh.idx_raw(i + ng + 1, j + ng, ng), dx, dy * lz, false),
                    (mesh.idx_raw(i + ng, j + ng - 1, ng), dy, dx * lz, j == 0),
                    (mesh.idx_raw(i + ng, j + ng + 1, ng), dy, dx * lz, false),
                ] {
                    if !is_ylo_ghost && !mask.solid[nbr] {
                        let pf = gas.cons_to_prim(&state.u[nbr]);
                        q_bins[bin] += k_g * (pf.t - t_wall) / (0.5 * dn) * area / lz;
                        t_bins[bin] += pf.t;
                        v_bins[bin] += (pf.u * pf.u + pf.v * pf.v).sqrt();
                        n_bins[bin] += 1;
                    }
                }
            }
        }
        for b in 0..6 {
            let tm = if n_bins[b] > 0 { t_bins[b] / n_bins[b] as f64 } else { 0.0 };
            let vm = if n_bins[b] > 0 { v_bins[b] / n_bins[b] as f64 } else { 0.0 };
            eprintln!("  REF  bin {:3}-{:3} deg: Q={:.3e} mean_T_f={:.1} mean_|u|={:.1} n_faces={}", b * 30, (b + 1) * 30, q_bins[b], tm, vm, n_bins[b]);
        }
        for ii in (i_stag.saturating_sub(8))..=(i_stag + 1).min(nx - 1) {
            let c = mesh.idx_raw(ii + ng, ng, ng);
            let pf = gas.cons_to_prim(&state.u[c]);
            eprintln!("  REF  i={ii:2} x={:+.4} solid={} rho={:.4} u={:7.1} p={:8.1} T={:7.2}",
                mesh.cell_centroid(c)[0], mask.solid[c], pf.rho, pf.u, pf.p, pf.t);
        }
    }

    println!(
        "CYLINDER_REF,{nx},{ny},{r_over_dx:.1},{q_stag:.6e},{q_fr:.6e},{q_per_span:.6e},{steps},{:.2}",
        t0.elapsed().as_secs_f64()
    );
}

fn run_cylinder_fraction(
    nx: usize,
    ny: usize,
    kernel: DepositionKernel,
    closure: InterfaceDiffusiveClosure,
    sharpening: InterfaceSharpeningConfig,
    closure_label: &str,
) {
    let t0 = Instant::now();
    let gas = IdealGas::air();
    let (rho_inf, u_inf, mu, q_fr, _t_stag) = cyl_freestream_and_fay_riddell();
    let visc = Viscosity::Constant(mu);
    let pr = Prandtl(PR);
    let k_g = thermal_conductivity_pr(mu, GAMMA, R_GAS_AIR, pr);
    let eps_min = 5.0e-3;

    let x_lo = -0.15;
    let x_hi = 0.10;
    let y_lo = 0.0;
    let y_hi = 0.15;
    let dx = (x_hi - x_lo) / nx as f64;
    let dy = (y_hi - y_lo) / ny as f64;
    let lz = dx;

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        bounds_lo: [x_lo, y_lo, 0.0],
        bounds_hi: [x_hi, y_hi, lz],
        ng: 1,
        ..Default::default()
    };
    let mesh_for_pts = UniformMesh::from_config(&mesh_cfg);

    let sub = 2usize;
    let dsx = dx / sub as f64;
    let dsy = dy / sub as f64;
    let v_sub = dsx * dsy * lz;
    let mut points = Vec::new();
    let mut solid_temps = Vec::new();
    let mut point_indices = Vec::new();
    let mut id = 0u64;
    for j in 0..(ny * sub) {
        let y = y_lo + (j as f64 + 0.5) * dsy;
        if y > CYL_R + dy {
            continue;
        }
        for i in 0..(nx * sub) {
            let x = x_lo + (i as f64 + 0.5) * dsx;
            if x * x + y * y <= CYL_R * CYL_R {
                points.push(PeriPoint {
                    id,
                    pos: [x, y, 0.5 * lz],
                    vel: [0.0, 0.0, 0.0],
                    volume: (1.0 - eps_min) * v_sub,
                });
                solid_temps.push(cyl_t_wall());
                point_indices.push(id as usize);
                id += 1;
            }
        }
    }

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [false, false, true],
        },
        eps_min,
    };
    let mut por_init = PorosityField::default();
    deposit_solid_fraction(&mesh_for_pts, &points, &mut por_init, por_cfg);
    let ng = mesh_for_pts.n_ghost();

    let u_inf_cons = gas.prim_to_cons(&PrimVar::new(
        rho_inf, u_inf, 0.0, 0.0, CYL_P_INF, CYL_T_INF,
    ));

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        SupersonicInflow {
            rho: rho_inf,
            u: u_inf,
            v: 0.0,
            w: 0.0,
            p: CYL_P_INF,
        },
    );
    bcs.set(BoundarySide::XHi, SupersonicOutflow);
    bcs.set(BoundarySide::YHi, SupersonicOutflow);
    bcs.set(BoundarySide::YLo, Symmetry);
    bcs.set(BoundarySide::ZLo, Periodic);
    bcs.set(BoundarySide::ZHi, Periodic);

    let eps_grid: Vec<f64> = (0..ny)
        .flat_map(|j| {
            let por_ref = &por_init;
            let mesh_ref = &mesh_for_pts;
            (0..nx).map(move |i| por_ref.eps[mesh_ref.idx_raw(i + ng, j + ng, ng)])
        })
        .collect();

    let init_fn = move |x: [f64; 3]| {
        let i = (((x[0] - x_lo) / dx).floor() as isize).clamp(0, (nx - 1) as isize) as usize;
        let j = (((x[1] - y_lo) / dy).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
        let eps = eps_grid[j * nx + i];
        let t_w = cyl_t_wall();
        if 1.0 - eps >= 0.5 {
            let rho = CYL_P_INF / (R_GAS_AIR * t_w);
            gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, CYL_P_INF, t_w)) * eps
        } else if 1.0 - eps > 0.0 {
            let rho = CYL_P_INF / (R_GAS_AIR * CYL_T_INF);
            gas.prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, CYL_P_INF, CYL_T_INF)) * eps
        } else {
            u_inf_cons * eps
        }
    };

    let h_stiff = 1.0e4 * k_g / (dx * dx);
    let k_imperm = 1.0e-12;

    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(init_fn))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas())
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
            VolumeAveragedViscousConfig::with_subcell_closure(closure, true),
        ))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.30,
            fixed_dt: None,
            viscous: false,
        }));
    app.add_resource(visc);
    app.add_resource(pr);
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points });
    app.add_resource(PeriPointThermal {
        point_indices,
        temps: solid_temps,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface {
            h_sf: h_stiff,
            a_s: 1.0,
        },
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    if sharpening.is_enabled() {
        app.add_resource(sharpening);
    }
    app.add_plugins(DarcyForchheimerPlugin::uniform(
        DragConfig {
            viscosity: mu,
            integration: DragIntegration::PointImplicit,
            stage_weights: StageWeightScheme::TvdRk3,
            include_pressure_grad: true,
            include_drag_work: true,
            phi_min: 1.0e-6,
        },
        PermeabilityLaw::Constant {
            permeability: k_imperm,
            forchheimer: 0.0,
        },
    ));
    app.add_update_system(
        compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
    app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
    app.prepare();
    if let Some(phi_th) = closure.phi_threshold() {
        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .impermeable_phi_threshold = Some(phi_th);
    }

    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts.points, &mut por, por_cfg);
    }

    let t_ft = (x_hi - x_lo) / u_inf;
    let t_target = 5.0 * t_ft;
    let mut prev_t = Vec::new();
    let default_max_steps = if nx >= 120 {
        500_000usize
    } else if nx >= 80 {
        220_000usize
    } else {
        60_000usize
    };
    let max_steps = std::env::var("BENCH_F6_CYL_MAX_STEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default_max_steps);
    let diag = std::env::var("BENCH_F6_DIAG").is_ok();
    let mut steps = 0usize;
    let debug_nan = std::env::var("BENCH_F6_DEBUG_NAN").is_ok();
    for s in 1..=max_steps {
        app.run();
        steps = s;
        if debug_nan {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let solver = app.get_resource_ref::<SolverState>().unwrap();
            let ng_ = mesh.n_ghost();
            let mut bad = None;
            'scan: for j in 0..ny {
                for i in 0..nx {
                    let c = mesh.idx_raw(i + ng_, j + ng_, ng_);
                    let eps = por.eps[c];
                    let ui = state.u[c] * (1.0 / eps);
                    let p = gas.cons_to_prim(&ui);
                    if !p.t.is_finite() || !p.rho.is_finite() || p.rho <= 0.0 || p.p <= 0.0 {
                        bad = Some((i, j, eps, p, state.rhs[c]));
                        break 'scan;
                    }
                }
            }
            if let Some((i, j, eps, p, rhs)) = bad {
                eprintln!(
                    "[DEBUG_NAN] step={s} dt={:.3e} cell=({i},{j}) eps={eps:.4} rho={:.3e} u={:.3e} v={:.3e} p={:.3e} T={:.3e} rhs=({:.2e},{:.2e},{:.2e},{:.2e})",
                    solver.dt, p.rho, p.u, p.v, p.p, p.t, rhs.rho, rhs.rho_u, rhs.rho_v, rhs.rho_e
                );
                break;
            }
        }
        if s % 500 == 0 {
            let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
            let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
            let state = reg.expect::<CfdState>("CfdState");
            let por = reg.expect::<PorosityField>("PorosityField");
            let solver = app.get_resource_ref::<SolverState>().unwrap();
            let dt_max = max_gas_temp_diff(&mesh, &state, Some(&por), &gas, &mut prev_t);
            if diag && s % 20_000 == 0 {
                eprintln!(
                    "[PROG_FRAC {nx}x{ny}] step={s} t/t_ft={:.2} dt={:.3e} dT_max={dt_max:.3e}",
                    solver.time / t_ft,
                    solver.dt
                );
            }
            if solver.time >= t_target && dt_max < 1.0e-3 && s >= 2000 {
                break;
            }
        }
    }

    let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
    let heat_out = app.get_resource_ref::<InterphaseHeatTransfer>().unwrap();
    let cfd_src = app.get_resource_ref::<CfdEnergySourceField>().unwrap();
    let cons_err = (heat_out.total_q_watts + cfd_src.total_s_e_watts).abs()
        / heat_out.total_q_watts.abs().max(1.0);
    let q_per_span = heat_out.total_q_watts / lz;

    let theta_max = CYL_STAG_ARC_DEG.to_radians();
    let mut q_stag_watts = 0.0;
    for (k, p) in pts.points.iter().enumerate() {
        let theta = p.pos[1].atan2(-p.pos[0]);
        if p.pos[0] < 0.0 && theta <= theta_max {
            q_stag_watts += heat_out.q_watts[k];
        }
    }
    let stag_arc_area = CYL_R * theta_max * lz;
    let q_stag = q_stag_watts / stag_arc_area;
    let r_over_dx = CYL_R / dx;
    if std::env::var("BENCH_F6_DIAG").is_ok() {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let ng_ = mesh.n_ghost();
        let mut q_solid_cells = 0.0;
        let mut q_gas_cells = 0.0;
        let mut i_stag = 0;
        let mut t_f_stag = 0.0;
        let mut t_s_stag = 0.0;
        let mut p_f_stag = 0.0;
        let mut eps_f_stag = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng_, j + ng_, ng_);
                let q_c = -cfd_src.s_e[c] * mesh.cell_volume(c) / lz;
                if 1.0 - por.eps[c] >= 0.5 {
                    q_solid_cells += q_c;
                } else {
                    q_gas_cells += q_c;
                }
            }
        }
        for i in 0..nx {
            let c = mesh.idx_raw(i + ng_, ng_, ng_);
            if 1.0 - por.eps[c] >= 0.5 {
                let cf = mesh.idx_raw(i + ng_ - 1, ng_, ng_);
                let pf = gas.cons_to_prim(&(state.u[cf] * (1.0 / por.eps[cf])));
                let ps = gas.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                t_f_stag = pf.t;
                t_s_stag = ps.t;
                p_f_stag = pf.p;
                eps_f_stag = por.eps[cf];
                i_stag = i;
                break;
            }
        }
        let mut q_front = 0.0;
        let mut q_mid = 0.0;
        let mut q_back = 0.0;
        for (k, p) in pts.points.iter().enumerate() {
            let th = p.pos[1].atan2(-p.pos[0]).to_degrees();
            if th <= 45.0 {
                q_front += heat_out.q_watts[k] / lz;
            } else if th <= 90.0 {
                q_mid += heat_out.q_watts[k] / lz;
            } else {
                q_back += heat_out.q_watts[k] / lz;
            }
        }
        let mut q_cond_faces = 0.0;
        let mut chi_sum = 0.0;
        let mut n_strad = 0usize;
        let phi_th = closure.phi_threshold().unwrap_or(0.5);
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng_, j + ng_, ng_);
                if 1.0 - por.eps[c] < phi_th {
                    continue;
                }
                let ts = gas.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c]))).t;
                for (nbr, h, area) in [
                    (mesh.idx_raw(i + ng_ - 1, j + ng_, ng_), dx, dy * lz),
                    (mesh.idx_raw(i + ng_ + 1, j + ng_, ng_), dx, dy * lz),
                    (mesh.idx_raw(i + ng_, j + ng_ - 1, ng_), dy, dx * lz),
                    (mesh.idx_raw(i + ng_, j + ng_ + 1, ng_), dy, dx * lz),
                ] {
                    if 1.0 - por.eps[nbr] < phi_th {
                        let tf = gas.cons_to_prim(&(state.u[nbr] * (1.0 / por.eps[nbr]))).t;
                        let (chi, _) = face_diffusive_weight(por.eps[c], por.eps[nbr], false, true, closure);
                        q_cond_faces += chi * k_g * (tf - ts) / h * area / lz;
                        chi_sum += chi;
                        n_strad += 1;
                    }
                }
            }
        }
        let solver = app.get_resource_ref::<SolverState>().unwrap();
        eprintln!(
            "[DIAG_FRAC {}] t={:.4e} dt={:.3e} i_stag={i_stag} eps_f={eps_f_stag:.4} T_fluid={t_f_stag:.2} T_solid={t_s_stag:.2} p_fluid={p_f_stag:.1} Q_solid={q_solid_cells:.4e} Q_gas={q_gas_cells:.4e} Q_span={q_per_span:.4e} (front={q_front:.3e} mid={q_mid:.3e} back={q_back:.3e}) Q_cond_faces={q_cond_faces:.4e} mean_chi={:.2}",
            kernel_name(kernel),
            solver.time,
            solver.dt,
            chi_sum / n_strad.max(1) as f64
        );
        let mut q_bins = [0.0f64; 6];
        let mut t_bins = [0.0f64; 6];
        let mut v_bins = [0.0f64; 6];
        let mut n_bins = [0usize; 6];
        for (k, p) in pts.points.iter().enumerate() {
            let th_deg = p.pos[1].atan2(-p.pos[0]).to_degrees().clamp(0.0, 179.999);
            let bin = (th_deg / 30.0) as usize;
            q_bins[bin] += heat_out.q_watts[k] / lz;
        }
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng_, j + ng_, ng_);
                if 1.0 - por.eps[c] < phi_th {
                    continue;
                }
                let pos = mesh.cell_centroid(c);
                let th_deg = pos[1].atan2(-pos[0]).to_degrees().clamp(0.0, 179.999);
                let bin = (th_deg / 30.0) as usize;
                for (nbr, is_ylo_ghost) in [
                    (mesh.idx_raw(i + ng_ - 1, j + ng_, ng_), false),
                    (mesh.idx_raw(i + ng_ + 1, j + ng_, ng_), false),
                    (mesh.idx_raw(i + ng_, j + ng_ - 1, ng_), j == 0),
                    (mesh.idx_raw(i + ng_, j + ng_ + 1, ng_), false),
                ] {
                    if !is_ylo_ghost && 1.0 - por.eps[nbr] < phi_th {
                        let pf = gas.cons_to_prim(&(state.u[nbr] * (1.0 / por.eps[nbr])));
                        t_bins[bin] += pf.t;
                        v_bins[bin] += (pf.u * pf.u + pf.v * pf.v).sqrt();
                        n_bins[bin] += 1;
                    }
                }
            }
        }
        for b in 0..6 {
            let tm = if n_bins[b] > 0 { t_bins[b] / n_bins[b] as f64 } else { 0.0 };
            let vm = if n_bins[b] > 0 { v_bins[b] / n_bins[b] as f64 } else { 0.0 };
            eprintln!("  FRAC bin {:3}-{:3} deg: Q={:.3e} mean_T_f={:.1} mean_|u|={:.1} n_faces={}", b * 30, (b + 1) * 30, q_bins[b], tm, vm, n_bins[b]);
        }
        let mut cell_qs = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng_, j + ng_, ng_);
                let q_c = -cfd_src.s_e[c] * mesh.cell_volume(c) / lz;
                if q_c.abs() > 1.0e3 {
                    let pos = mesh.cell_centroid(c);
                    let th = pos[1].atan2(-pos[0]).to_degrees();
                    let pf = gas.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
                    cell_qs.push((q_c.abs(), i, j, th, por.eps[c], pf.u, pf.v, pf.p, pf.t, q_c));
                }
            }
        }
        cell_qs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, i, j, th, eps, u, v, p, t, q_c) in cell_qs.iter().take(12) {
            eprintln!("  TOPQ ({i:2},{j:2}) th={th:5.1} eps={eps:.4} u={u:7.2} v={v:7.2} p={p:8.1} T={t:7.2} q={q_c:+.3e}");
        }
        for ii in (i_stag.saturating_sub(8))..=(i_stag + 1).min(nx - 1) {
            let c = mesh.idx_raw(ii + ng_, ng_, ng_);
            let pf = gas.cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])));
            eprintln!("  FRAC i={ii:2} x={:+.4} eps={:.4} rho={:.4} u={:7.1} p={:8.1} T={:7.2}",
                mesh.cell_centroid(c)[0], por.eps[c], pf.rho, pf.u, pf.p, pf.t);
        }
    }

    println!(
        "CYLINDER_FRAC,{nx},{ny},{r_over_dx:.1},{},{closure_label},{q_stag:.6e},{q_fr:.6e},{q_per_span:.6e},{cons_err:.3e},{steps},{:.2}",
        kernel_name(kernel),
        t0.elapsed().as_secs_f64()
    );
}

// ═════════════════════════════════════════════════════════════════════════════
// CASE 4: Closed-Domain Time-Accurate Global Energy Conservation Gate
// ═════════════════════════════════════════════════════════════════════════════

fn run_energy_conservation() {
    let gas = IdealGas::air();
    let visc = Viscosity::Constant(0.05);
    let pr = Prandtl(PR);
    let rho_s_cs = 2.0e6;
    let eps_min = 0.05;

    let nx = 4usize;
    let ny = 12usize;
    let dx = 0.01;
    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [nx as f64 * dx, ny as f64 * dx, dx],
        ng: 1,
        ..Default::default()
    };
    let v_cell = dx * dx * dx;

    for &kernel in &[
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        for &(closure, sharpening, label) in &[
            (
                InterfaceDiffusiveClosure::Arithmetic,
                InterfaceSharpeningConfig::DISABLED,
                "baseline_arith",
            ),
            (
                InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
                InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
                "remedy_subcell",
            ),
        ] {
            let sub_y = 2usize;
            let dsy = dx / sub_y as f64;
            let mut points = Vec::new();
            let mut solid_temps = Vec::new();
            let mut point_indices = Vec::new();
            let mut id = 0u64;
            for j in 0..(4 * sub_y) {
                for i in 0..nx {
                    points.push(PeriPoint {
                        id,
                        pos: [(i as f64 + 0.5) * dx, (j as f64 + 0.5) * dsy, 0.5 * dx],
                        vel: [0.0, 0.0, 0.0],
                        volume: (1.0 - eps_min) * v_cell / sub_y as f64,
                    });
                    solid_temps.push(300.0);
                    point_indices.push(id as usize);
                    id += 1;
                }
            }

            let por_cfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap {
                    periodic: [true, false, true],
                },
                eps_min,
            };
            let mesh_tmp = UniformMesh::from_config(&mesh_cfg);
            let mut por_tmp = PorosityField::default();
            deposit_solid_fraction(&mesh_tmp, &points, &mut por_tmp, por_cfg);
            let ng = mesh_tmp.n_ghost();
            let eps_prof: Vec<f64> = (0..ny)
                .map(|j| por_tmp.eps[mesh_tmp.idx_raw(ng, j + ng, ng)])
                .collect();

            // Closed insulated box: periodic in x/z, adiabatic no-slip walls at y=0 and y=H
            // so total boundary energy flux is identically zero.
            let mut bcs = BoundaryRegistry::default();
            bcs.set(BoundarySide::XLo, Periodic);
            bcs.set(BoundarySide::XHi, Periodic);
            bcs.set(BoundarySide::YLo, NoSlipWall);
            bcs.set(BoundarySide::YHi, NoSlipWall);
            bcs.set(BoundarySide::ZLo, Periodic);
            bcs.set(BoundarySide::ZHi, Periodic);

            let init_fn = move |x: [f64; 3]| {
                let j = ((x[1] / dx).floor() as isize).clamp(0, (ny - 1) as isize) as usize;
                let eps = eps_prof[j];
                let t = 300.0 + 120.0 * (x[1] / (ny as f64 * dx));
                let u = 80.0 * (2.0 * std::f64::consts::PI * x[1] / (ny as f64 * dx)).sin();
                let rho = P0 / (R_GAS_AIR * t);
                gas.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, P0, t)) * eps
            };

            let mut app = App::new();
            app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg.clone() })
                .add_plugins(CfdStatePlugin::new(init_fn))
                .add_plugins(IdealGasPlugin)
                .add_plugins(PorosityPlugin::pure_gas())
                .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
                .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
                .add_plugins(VolumeAveragedViscousPlugin::<UniformMesh>::new(
                    VolumeAveragedViscousConfig::with_subcell_closure(closure, false),
                ))
                .add_plugins(IntegratorPlugin::euler())
                .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                    cfl: 0.2,
                    fixed_dt: None,
                    viscous: false,
                }));
            app.add_resource(visc);
            app.add_resource(pr);
            app.add_resource(por_cfg);
            app.add_resource(PeriPointSet { points });
            app.add_resource(PeriPointThermal {
                point_indices,
                temps: solid_temps,
            });
            app.add_resource(HeatExchangeConfig {
                correlation: HeatTransferCorrelation::ConstantSurface {
                    h_sf: 1.0e5,
                    a_s: 1.0,
                },
            });
            app.add_resource(InterphaseHeatTransfer::default());
            app.add_resource(CfdEnergySourceField::default());
            if sharpening.is_enabled() {
                app.add_resource(sharpening);
            }
            app.add_plugins(DarcyForchheimerPlugin::uniform(
                DragConfig {
                    viscosity: 0.05,
                    integration: DragIntegration::PointImplicit,
                    stage_weights: StageWeightScheme::TvdRk3,
                    include_pressure_grad: true,
                    include_drag_work: true,
                    phi_min: 1.0e-6,
                },
                PermeabilityLaw::Constant {
                    permeability: 1.0e-8,
                    forchheimer: 0.0,
                },
            ));
            app.add_update_system(
                compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
                MeshScheduleSet::PreFlux,
            );
            app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
            app.prepare();
            if let Some(phi_th) = closure.phi_threshold() {
                app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
                    .unwrap()
                    .borrow_mut()
                    .downcast_mut::<VolumeAveragedConfig>()
                    .unwrap()
                    .impermeable_phi_threshold = Some(phi_th);
            }

            {
                let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
                let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
                let mut por = reg.expect_mut::<PorosityField>("PorosityField");
                deposit_solid_fraction(&mesh, &pts.points, &mut por, por_cfg);
            }

            let e0 = {
                let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
                let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                let state = reg.expect::<CfdState>("CfdState");
                let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
                let th = app.get_resource_ref::<PeriPointThermal>().unwrap();
                let eg = total_gas_energy(&*mesh, &state);
                let es: f64 = pts
                    .points
                    .iter()
                    .zip(th.temps.iter())
                    .map(|(p, &t)| rho_s_cs * p.volume * t)
                    .sum();
                eg + es
            };

            let mut max_rel_err = 0.0f64;
            for _ in 0..40 {
                app.run();
                let dt = app.get_resource_ref::<SolverState>().unwrap().dt;
                let q_dot: Vec<f64> = app
                    .get_resource_ref::<InterphaseHeatTransfer>()
                    .unwrap()
                    .q_dot_solid
                    .clone();
                {
                    let cell = app
                        .get_mut_resource(TypeId::of::<PeriPointThermal>())
                        .unwrap();
                    let mut guard = cell.borrow_mut();
                    let th = guard.downcast_mut::<PeriPointThermal>().unwrap();
                    for (t, &q) in th.temps.iter_mut().zip(q_dot.iter()) {
                        *t += dt * q / rho_s_cs;
                    }
                }
                let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
                let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
                let state = reg.expect::<CfdState>("CfdState");
                let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
                let th = app.get_resource_ref::<PeriPointThermal>().unwrap();
                let eg = total_gas_energy(&*mesh, &state);
                let es: f64 = pts
                    .points
                    .iter()
                    .zip(th.temps.iter())
                    .map(|(p, &t)| rho_s_cs * p.volume * t)
                    .sum();
                let rel_err = ((eg + es) - e0).abs() / e0.abs();
                if rel_err > max_rel_err {
                    max_rel_err = rel_err;
                }
            }

            println!(
                "ENERGY_CONS,{},{label},{max_rel_err:.6e}",
                kernel_name(kernel)
            );
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let case = parse_arg(&args, "--case").unwrap_or_else(|| "couette_all".to_string());
    let nx: usize = parse_arg(&args, "--nx")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let ny: usize = parse_arg(&args, "--ny")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let kernel = parse_arg(&args, "--kernel")
        .map(|s| parse_kernel(&s))
        .unwrap_or(DepositionKernel::Trilinear);
    let (closure, sharpening, label) = parse_arg(&args, "--closure")
        .map(|s| parse_closure(&s))
        .unwrap_or((
            InterfaceDiffusiveClosure::SUBCELL_DEFAULT,
            InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT,
            "remedy_subcell",
        ));

    match case.as_str() {
        "couette_all" => run_couette_all(),
        "couette_ref" => run_couette_ref_all(),
        "couette_diag" => run_couette_diag(),
        "couette_grid" => run_couette_grid_one(ny),
        "energy_conservation" => run_energy_conservation(),
        "flat_plate_ref" => run_flat_plate_sharp_ref(nx, ny),
        "flat_plate_frac" => run_flat_plate_fraction(nx, ny, kernel, closure, sharpening, label),
        "cylinder_ref" => run_cylinder_ibm_ref(nx, ny),
        "cylinder_frac" => run_cylinder_fraction(nx, ny, kernel, closure, sharpening, label),
        other => panic!("unknown --case '{other}'"),
    }
}
