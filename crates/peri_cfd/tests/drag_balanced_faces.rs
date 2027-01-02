//! Steady flow through a rigid porous slab with few cells and strong drag: pressure drop and gas velocity.

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh, UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const R: f64 = 287.05;
const T: f64 = 600.0;
const MU: f64 = 3e-5;
const EPS: f64 = 0.8;
const LENGTH: f64 = 0.02;

#[derive(Clone, Copy)]
struct Slab {
    cells: usize,
    permeability: f64,
    /// Mass flux \[kg/(m² s)\].
    flux: f64,
    p_out: f64,
    /// Part of a cell by which the edges are off a face.
    shift: f64,
    second_order: bool,
    balanced: bool,
    steps: usize,
}

struct Steady {
    /// Pressure drop over the exact one.
    drop: f64,
    /// Smallest and largest mass flux of the cell velocities in the slab over the true one.
    flux: [f64; 2],
    /// Relative difference of the mass flux behind and before the slab.
    imbalance: f64,
}

fn run(s: Slab) -> Steady {
    let h = LENGTH / s.cells as f64;
    let (n, first) = (3 * s.cells + 8, s.cells + 4);
    let size = n as f64 * h;
    let law = PermeabilityLaw::Constant { permeability: s.permeability, forchheimer: 0.0 };
    let exact = compressible_darcy_forchheimer_dp(&law, EPS, LENGTH, s.flux, MU, T, s.p_out);
    let p_in = s.p_out + exact;
    let start = (first as f64 + s.shift) * h;
    let p_at = move |x: f64| {
        let left = 1.0 - ((x - start) / LENGTH).clamp(0.0, 1.0);
        (s.p_out.powi(2) + (p_in.powi(2) - s.p_out.powi(2)) * left).sqrt()
    };
    let eps_at = move |x: f64| {
        let inside = (x + 0.5 * h).min(start + LENGTH) - (x - 0.5 * h).max(start);
        1.0 - (1.0 - EPS) * (inside / h).clamp(0.0, 1.0)
    };
    // Eight points per cell, so the edges are also right off a face.
    let points: Vec<PeriPoint> = (0..8 * s.cells)
        .map(|i| PeriPoint {
            id: i as u64 + 1,
            pos: [start + (i as f64 + 0.5) * h / 8.0, 0.5 * h, 0.5 * h],
            vel: [0.0; 3],
            volume: (1.0 - EPS) * h * h * h / 8.0,
        })
        .collect();
    let mut bcs = BoundaryRegistry::default();
    let rho = p_in / (R * T);
    bcs.set(BoundarySide::XLo, SubsonicInflow { rho, u: s.flux / rho, v: 0.0, w: 0.0, t: T });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: s.p_out });
    for side in [BoundarySide::YLo, BoundarySide::YHi, BoundarySide::ZLo, BoundarySide::ZHi] {
        bcs.set(side, SlipWall);
    }
    let mesh = UniformMeshConfig {
        nx: n,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0; 3],
        bounds_hi: [size, h, h],
        ..Default::default()
    };
    let porosity = PorosityConfig { kernel: DepositionKernel::NearestCell, wrap: BoundaryWrap::NONE, eps_min: 1e-6 };
    let mut app = App::new();
    app.add_plugins(FieldDefaultPlugins { mesh })
        .add_plugins(CfdStatePlugin::new(move |x| {
            let (p, eps) = (p_at(x[0]), eps_at(x[0]));
            let rho = p / (R * T);
            IdealGas::air().prim_to_cons(&PrimVar::new(rho, s.flux / (rho * eps), 0.0, 0.0, p, T)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |x| eps_at(x[0])))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig { cfl: 0.4, fixed_dt: None, viscous: false }));
    if s.second_order {
        let plugin = VolumeAveragedMusclPlugin::<UniformMesh>::new(Hllc, IntrinsicLimiter::MonotonizedCentral);
        app.add_plugins(if s.balanced { plugin.with_drag_balanced_faces() } else { plugin });
    } else {
        let plugin = VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc);
        app.add_plugins(if s.balanced { plugin.with_drag_balanced_faces() } else { plugin });
    }
    let drag = DragConfig { viscosity: MU, ..DragConfig::default() };
    app.add_resource(porosity);
    app.add_resource(PeriPointSet { points });
    app.add_plugins(DarcyForchheimerPlugin::uniform(drag, law.clone()));
    app.prepare();
    let mut last = measure(&app, &s, &law);
    for step in 1..=s.steps {
        app.run();
        if step % 2000 == 0 {
            let now = measure(&app, &s, &law);
            if now.imbalance < 1e-5 && (now.drop - last.drop).abs() < 1e-5 {
                return now;
            }
            last = now;
        }
    }
    last
}

fn measure(app: &App, s: &Slab, law: &PermeabilityLaw) -> Steady {
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let state = reg.expect::<CfdState>("CfdState");
    let por = reg.expect::<PorosityField>("PorosityField");
    let first = s.cells + 4;
    let filled = s.cells + usize::from(s.shift > 0.0);
    let prim = |i: usize| {
        let c = mesh.idx(i, 0, 0);
        IdealGas::air().cons_to_prim(&(state.u[c] * (1.0 / por.eps[c])))
    };
    let flux = |i: usize| state.u[mesh.idx(i, 0, 0)].rho_u;
    let (up, down) = (prim(first - 3), prim(first + s.cells + 3));
    // A cell with a part of the slab has the drag of a full one: the solid fraction of a point is that of
    // the cell, and the permeability here does not depend on it.
    let length = LENGTH * filled as f64 / s.cells as f64;
    // A velocity that alternates from cell to cell has no mass flux.
    let through = |i: usize| 0.25 * (flux(i - 1) + 2.0 * flux(i) + flux(i + 1));
    let (g, t) = (through(first - 3), prim(first + s.cells / 2).t);
    let exact = compressible_darcy_forchheimer_dp(law, EPS, length, g, MU, t, down.p);
    let inside: Vec<f64> = (first..first + filled).map(|i| flux(i) / g).collect();
    Steady {
        drop: (up.p - down.p) / exact,
        flux: [inside.iter().copied().fold(f64::MAX, f64::min), inside.iter().copied().fold(f64::MIN, f64::max)],
        imbalance: (through(first + s.cells + 2) / g - 1.0).abs(),
    }
}

/// Drag strong against sound in one cell: `S = h μ / (2 K ρ c)` is 6 with four cells and 3 with eight.
const STRONG: Slab = Slab {
    cells: 4,
    permeability: 5e-10,
    flux: 0.02,
    p_out: 1e4,
    shift: 0.0,
    second_order: true,
    balanced: true,
    steps: 120_000,
};

/// The rest of the error is that of the void fraction at the two edges: an edge cell has `ε` on one side and
/// the mean with the free gas on the other.
fn edge_error(s: &Slab) -> f64 {
    (1.0 - EPS) / (1.0 + 3.0 * EPS) * 2.0 / s.cells as f64
}

#[test]
fn few_cells_give_the_pressure_drop_and_the_velocity() {
    for second_order in [false, true] {
        for cells in [4, 8] {
            let s = Slab { cells, second_order, ..STRONG };
            let r = run(s);
            let case = format!("{cells} cells, second order {second_order}: {:.4} {:.4?}", r.drop, r.flux);
            assert!(r.imbalance < 5e-3, "not steady: {case}");
            assert!((r.drop + edge_error(&s) - 1.0).abs() < 0.015, "pressure drop: {case}");
            assert!(r.flux[0] > 0.98 && r.flux[1] < 1.02, "velocity: {case}");
        }
    }
}

/// Without the balanced faces the same slab holds only a part of the pressure.
#[test]
fn plain_faces_lose_pressure_drop() {
    for (second_order, most) in [(false, 0.3), (true, 0.8)] {
        let r = run(Slab { second_order, balanced: false, ..STRONG });
        assert!(r.drop < most, "second order {second_order}: {:.4}", r.drop);
    }
}

/// Weak drag and edges off the faces of the cells.
#[test]
fn weak_drag_and_edges_inside_cells() {
    for (permeability, shift) in [(1e-8, 0.0), (1e-8, 0.5), (5e-10, 0.5)] {
        let s = Slab { cells: 8, permeability, shift, ..STRONG };
        let r = run(s);
        assert!((r.drop - 1.0).abs() < 0.03, "K {permeability:e}, shift {shift}: {:.4}", r.drop);
    }
}
