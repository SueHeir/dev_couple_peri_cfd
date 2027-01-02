//! Gate 1 for [`peri_cfd::interface_flux`]: on the impermeable fraction-defined
//! Couette heat-flux case of `examples/bench_f6_fraction_interface_heatflux`
//! (solid slab represented only by deposited PD points, `φ -> 1`,
//! `InterfaceAwareSubcell` closure, impermeable inviscid sealing), the per-point
//! heat flux summed over all PD points equals the CFD interface face flux to
//! round-off, for all three deposition kernels.
//!
//! Independent check: the face flux itself is compared with the diffusive
//! energy the viscous operator (`assemble_volume_averaged_viscous_pr`) deposits
//! into the solid region, `Σ_{φ_c >= 0.5} V_c RHS_E,c`, which telescopes to the
//! interface faces.
//!
//! Also checks allocation-free reuse of every exported column after warm-up,
//! one evaluation per step (not per RK stage), and a permeable (unsealed)
//! porous interface where the convective column is non-zero.

mod common;

use std::any::TypeId;

use cfd_boundary::{BoundaryRegistry, IsothermalWall, NoSlipWall, Periodic};
use cfd_eos::{thermal_conductivity_pr, Eos, EosResource, IdealGas, Prandtl, Viscosity};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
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
const COUETTE_H: f64 = 1.0;
const COUETTE_T0: f64 = 300.0;
const COUETTE_T1: f64 = 350.0;
const COUETTE_U: f64 = 400.0;
const COUETTE_MU: f64 = 1.0;

/// Round-off band for `|Σ_p Q_p - Σ_f Q_f| / Σ_f |Q_f|`.
const ROUNDOFF_TOL: f64 = 1e-13;

struct Case {
    app: App,
    area_wall: f64,
    k_g: f64,
}

/// Same construction as `bench_f6_fraction_interface_heatflux::run_couette_fraction`
/// (`remedy_subcell`: `SUBCELL_DEFAULT` + `IMPERMEABLE_DEFAULT`, stiff `h_v`,
/// `K = 1e-10`, `ε_min = 5e-3`), plus [`InterfaceFaceFluxPlugin`].
fn build_couette(ny_gas: usize, kernel: DepositionKernel, impermeable: bool) -> Case {
    let gas = IdealGas::air();
    let pr = Prandtl(PR);
    let k_g = thermal_conductivity_pr(COUETTE_MU, GAMMA, R_GAS_AIR, pr);
    let dy = COUETTE_H / ny_gas as f64;
    let h_sv = 1.0e4 * k_g / (dy * dy);
    let eps_min = if impermeable { 5.0e-3 } else { 0.3 };
    let ny_solid = 3usize;
    let ny_total = ny_gas + ny_solid;
    let h_solid = ny_solid as f64 * dy;
    let lx = 3.0 * dy;
    let lz = dy;

    let mesh_cfg = UniformMeshConfig {
        nx: 3,
        ny: ny_total,
        nz: 1,
        bounds_lo: [0.0, -h_solid, 0.0],
        bounds_hi: [lx, COUETTE_H, lz],
        ng: 1,
        ..Default::default()
    };

    // Two PD points per cell row across the 3-cell-deep slab.
    let sub_y = 2usize;
    let dsy = dy / sub_y as f64;
    let v_cell = dy * dy * lz;
    // Permeable variant: a solid fraction of 0.6 (> φ_th = 0.5) so the
    // interface still exists but gas can cross it.
    let phi_solid = if impermeable { 1.0 - eps_min } else { 0.6 };
    let mut points = Vec::new();
    let mut temps = Vec::new();
    let mut idx = Vec::new();
    let mut id = 0u64;
    for j in 0..(ny_solid * sub_y) {
        let y = -h_solid + (j as f64 + 0.5) * dsy;
        for i in 0..3 {
            points.push(PeriPoint {
                id,
                pos: [(i as f64 + 0.5) * dy, y, 0.5 * lz],
                vel: [0.0; 3],
                volume: phi_solid * v_cell / sub_y as f64,
            });
            temps.push(COUETTE_T0);
            idx.push(id as usize);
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
    let mut por_init = PorosityField::default();
    deposit_solid_fraction(&mesh_tmp, &points, &mut por_init, por_cfg);
    let ng = mesh_tmp.n_ghost();
    let eps_profile: Vec<f64> = (0..ny_total)
        .map(|j| por_init.eps[mesh_tmp.idx_raw(ng, j + ng, ng)])
        .collect();

    // Permeable variant gets a wall-normal blowing component so the interface
    // carries a non-zero convective flux.
    let v_blow = if impermeable { 0.0 } else { 5.0 };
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
        gas.prim_to_cons(&PrimVar::new(rho, u, -v_blow, 0.0, P0, t)) * eps
    };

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

    let closure = InterfaceDiffusiveClosure::SUBCELL_DEFAULT;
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
    app.add_resource(Viscosity::Constant(COUETTE_MU));
    app.add_resource(pr);
    app.add_resource(por_cfg);
    app.add_resource(PeriPointSet { points });
    app.add_resource(PeriPointThermal {
        point_indices: idx,
        temps,
    });
    app.add_resource(HeatExchangeConfig {
        correlation: HeatTransferCorrelation::ConstantSurface { h_sf: h_sv, a_s: 1.0 },
    });
    app.add_resource(InterphaseHeatTransfer::default());
    app.add_resource(CfdEnergySourceField::default());
    app.add_resource(InterfaceSharpeningConfig::IMPERMEABLE_DEFAULT);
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
            permeability: if impermeable { 1.0e-10 } else { 1.0e-4 },
            forchheimer: 0.0,
        },
    ));
    app.add_update_system(
        compute_heat_exchange_all_stages_system.label("peri_cfd_heat_exchange"),
        MeshScheduleSet::PreFlux,
    );
    app.add_update_system(
        cfd_energy_source_system::<UniformMesh>,
        MeshScheduleSet::PostFlux,
    );
    app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
    app.add_plugins(InterfaceFaceFluxPlugin::new(InterfaceFaceFluxConfig::default()));
    app.prepare();
    if impermeable {
        app.get_mut_resource(TypeId::of::<VolumeAveragedConfig>())
            .unwrap()
            .borrow_mut()
            .downcast_mut::<VolumeAveragedConfig>()
            .unwrap()
            .impermeable_phi_threshold = Some(0.5);
    }
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
        let mut por = reg.expect_mut::<PorosityField>("PorosityField");
        deposit_solid_fraction(&mesh, &pts.points, &mut por, por_cfg);
    }
    Case {
        app,
        area_wall: lx * lz,
        k_g,
    }
}

fn rel(a: f64, b: f64, scale: f64) -> f64 {
    (a - b).abs() / scale.max(1e-300)
}

/// Evaluate the export directly on the app's current state and return it
/// together with the viscous-operator diffusive energy into the solid region.
fn evaluate_now(app: &App, impermeable: bool) -> (InterfaceFaceFlux, f64, f64) {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let eos = app.get_resource_ref::<EosResource>().unwrap();
    let visc = app.get_resource_ref::<Viscosity>().unwrap();
    let pts = app.get_resource_ref::<PeriPointSet>().unwrap();
    let por_cfg = *app.get_resource_ref::<PorosityConfig>().unwrap();
    let live = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    // After `App::run` the owned cells have been updated but ghost cells hold
    // the pre-update halo; refresh the periodic copies so periodic faces
    // telescope (physical-boundary ghosts are handled below).
    let mut u = live.u.clone();
    {
        // x and z are periodic in this case (filled by the `Periodic` BC).
        let [ni, nj, nk] = mesh.dims();
        let ng = mesh.n_ghost();
        let wrap = |r: usize, n: usize| -> usize {
            if r < ng {
                r + n
            } else if r >= ng + n {
                r - n
            } else {
                r
            }
        };
        for kr in 0..(nk + 2 * ng) {
            for jr in 0..(nj + 2 * ng) {
                for ir in 0..(ni + 2 * ng) {
                    let (is, ks) = (wrap(ir, ni), wrap(kr, nk));
                    if (is, ks) != (ir, kr) {
                        u[mesh.idx_raw(ir, jr, kr)] = u[mesh.idx_raw(is, jr, ks)];
                    }
                }
            }
        }
    }
    let state = CfdState {
        rhs: vec![ConsVar::ZERO; u.len()],
        u0: live.u0.clone(),
        u,
    };
    drop(live);
    let closure = InterfaceDiffusiveClosure::SUBCELL_DEFAULT;
    let global = GlobalUniformGrid::from_serial_mesh(&mesh);
    let hllc = Hllc;
    let inp = InterfaceFluxInputs {
        mesh: &mesh,
        global: &global,
        state: &state,
        por: &por,
        eos: eos.0.as_ref(),
        visc: &visc,
        pr: Prandtl(PR),
        scaling: ViscousPorosityScaling::default(),
        closure: Some(closure),
        impermeable_phi_threshold: impermeable.then_some(0.5),
        flux: Some(&hllc),
        por_cfg,
        cfg: InterfaceFaceFluxConfig::default(),
    };
    let mut out = InterfaceFaceFlux::default();
    compute_interface_face_flux(&inp, &pts.points, &mut out);

    // Independent: viscous operator RHS summed over solid-side owned cells.
    let mut st = CfdState {
        u: state.u.clone(),
        rhs: vec![ConsVar::ZERO; state.u.len()],
        u0: state.u0.clone(),
    };
    assemble_volume_averaged_viscous_pr(
        &*mesh,
        &mut st,
        &por,
        eos.0.as_ref(),
        &visc,
        Prandtl(PR),
        closure,
    );
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let (mut e_op, mut scale) = (0.0f64, 0.0f64);
    for k in 0..nk {
        for j in 0..nj {
            for i in 0..ni {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                if 1.0 - por.eps[c] >= 0.5 {
                    let t = mesh.cell_volume(c) * st.rhs[c].rho_e;
                    e_op += t;
                    scale += t.abs();
                }
            }
        }
    }
    // The slab also touches the YLo wall: subtract the diffusive energy the
    // operator passes through those physical-boundary faces (not interface
    // faces) so the remainder telescopes to the interface faces only.
    let cells = volume_averaged_viscous_cell_states_pr(
        &*mesh,
        &state.u,
        &por,
        eos.0.as_ref(),
        &visc,
        Prandtl(PR),
        closure,
    );
    let mut e_bnd = 0.0f64;
    for k in 0..nk {
        for i in 0..ni {
            let c_g = mesh.idx_raw(i + ng, ng - 1, k + ng);
            let c = mesh.idx_raw(i + ng, ng, k + ng);
            let h = mesh.cell_centroid(c)[1] - mesh.cell_centroid(c_g)[1];
            let (chi, side) = face_diffusive_weight(por.eps[c_g], por.eps[c], false, false, closure);
            let f = volume_averaged_viscous_face_flux(1, &cells[c_g], &cells[c], h, chi, side);
            e_bnd += -f.energy * mesh.cell_volume(c) / mesh.spacing(1, 0);
        }
    }
    (out, e_op - e_bnd, scale)
}

fn gate1_one(kernel: DepositionKernel) {
    let mut case = build_couette(16, kernel, true);
    let n_steps = 3000;
    for _ in 0..n_steps {
        case.app.run();
    }
    // (a) Resource produced by the plugin during the run.
    {
        let res = case.app.get_resource_ref::<InterfaceFaceFlux>().unwrap();
        // `App::run` advances one RK3 stage; the export runs once per full
        // step (on `RkStage::First`), i.e. once every three `run` calls.
        assert_eq!(res.evaluations(), n_steps as u64 / 3, "one evaluation per RK3 step");
        let f = res.total_face();
        let p = res.total_point();
        let scale = res
            .cell_q_cond()
            .iter()
            .map(|q| q.abs())
            .sum::<f64>()
            .max(1e-300);
        let e_cond = rel(p[0], f[0], scale);
        let e_work = rel(p[2], f[2], scale);
        println!(
            "GATE1 kernel={kernel:?} faces={} face_cond={:.15e} point_cond={:.15e} rel={e_cond:.3e} face_work={:.6e} point_work={:.6e} rel={e_work:.3e} conv=({:.1e},{:.1e}) unattributed={:?}",
            res.n_interface_faces(),
            f[0],
            p[0],
            f[2],
            p[2],
            f[1],
            p[1],
            res.total_unattributed()
        );
        assert_eq!(res.n_interface_faces(), 3, "3x1 interface faces on the slab top");
        assert!(e_cond <= ROUNDOFF_TOL, "cond Σ_p vs Σ_f rel {e_cond:.3e}");
        assert!(e_work <= ROUNDOFF_TOL, "work Σ_p vs Σ_f rel {e_work:.3e}");
        assert_eq!(f[1], 0.0, "impermeable sealing: convective face flux is exactly 0");
        assert_eq!(p[1], 0.0);
        assert_eq!(res.total_unattributed(), [0.0; 3]);
        assert!(f[0] > 0.0, "heat flows gas -> solid in this transient");
        // Per-point column sums reproduce the totals.
        let col: f64 = res.point_q_cond().iter().sum();
        assert!(rel(col, p[0], scale) <= ROUNDOFF_TOL);
        assert_eq!(res.point_ids().len(), res.point_q_cond().len());
        // Only exposed points (stencil touching an interface cell) receive flux.
        let n_nonzero = res.point_q_cond().iter().filter(|q| **q != 0.0).count();
        assert!(n_nonzero > 0 && n_nonzero < res.point_q_cond().len());
    }
    // (b) Independent check of the face flux against the viscous operator.
    let (out, e_op, scale) = evaluate_now(&case.app, true);
    let f = out.total_face();
    let face_diff = f[0] + f[2];
    let e_ind = rel(face_diff, e_op, scale.max(face_diff.abs()));
    let q_ex = {
        // Exact steady Couette wall heat flux into the lower wall
        // (informational: this run is a transient).
        let k = case.k_g;
        -(k * (COUETTE_T1 - COUETTE_T0) / COUETTE_H + COUETTE_MU * COUETTE_U * COUETTE_U / (2.0 * COUETTE_H))
    };
    let _ = &case;
    println!(
        "GATE1-IND kernel={kernel:?} face(cond+work)={face_diff:.15e} operator Σ_solid V RHS_E={e_op:.15e} rel={e_ind:.3e}; q_face/A={:.6e} (steady exact |q|={:.6e}, transient)",
        f[0] / case.area_wall,
        q_ex.abs()
    );
    assert!(e_ind <= 1e-12, "face flux vs operator rel {e_ind:.3e}");
    let p = out.total_point();
    assert!(rel(p[0], f[0], f[0].abs()) <= ROUNDOFF_TOL);
}

#[test]
fn gate1_impermeable_couette_nearest() {
    let _mpi = mpi_test_guard();
    gate1_one(DepositionKernel::NearestCell);
}

#[test]
fn gate1_impermeable_couette_trilinear() {
    let _mpi = mpi_test_guard();
    gate1_one(DepositionKernel::Trilinear);
}

#[test]
fn gate1_impermeable_couette_bspline() {
    let _mpi = mpi_test_guard();
    gate1_one(DepositionKernel::QuadraticBSpline);
}

#[test]
fn export_is_allocation_free_after_warmup() {
    let _mpi = mpi_test_guard();
    let mut case = build_couette(16, DepositionKernel::Trilinear, true);
    case.app.run();
    let snap = |app: &App| {
        let r = app.get_resource_ref::<InterfaceFaceFlux>().unwrap();
        [
            (r.cell_q_cond().as_ptr() as usize, r.cell_q_cond().len()),
            (r.cell_q_conv().as_ptr() as usize, r.cell_q_conv().len()),
            (r.cell_q_work().as_ptr() as usize, r.cell_q_work().len()),
            (r.point_ids().as_ptr() as usize, r.point_ids().len()),
            (r.point_q_cond().as_ptr() as usize, r.point_q_cond().len()),
            (r.point_q_conv().as_ptr() as usize, r.point_q_conv().len()),
            (r.point_q_work().as_ptr() as usize, r.point_q_work().len()),
        ]
    };
    let before = snap(&case.app);
    for _ in 0..50 {
        case.app.run();
    }
    assert_eq!(before, snap(&case.app), "column buffers reallocated after warm-up");
}

#[test]
fn permeable_interface_convective_flux_attributed() {
    let _mpi = mpi_test_guard();
    let mut case = build_couette(16, DepositionKernel::Trilinear, false);
    for _ in 0..200 {
        case.app.run();
    }
    let res = case.app.get_resource_ref::<InterfaceFaceFlux>().unwrap();
    let f = res.total_face();
    let p = res.total_point();
    let scale = res
        .cell_q_conv()
        .iter()
        .map(|q| q.abs())
        .sum::<f64>()
        .max(1e-300);
    println!("PERMEABLE face={f:?} point={p:?}");
    assert!(f[1] != 0.0, "unsealed interface must carry convective energy flux");
    for m in 0..3 {
        let s = if m == 1 {
            scale
        } else {
            f[m].abs().max(1e-300)
        };
        assert!(rel(p[m], f[m], s) <= ROUNDOFF_TOL, "component {m}");
    }
}
