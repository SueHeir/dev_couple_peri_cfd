//! Steady flow through a rigid porous slab with few cells and strong drag: pressure drop and gas velocity.

mod common;

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, EquilibriumAir, IdealGas, Prandtl, Viscosity};
use cfd_riemann::{AusmPlusUp, Hllc};
use cfd_solver::{CfdStatePlugin, EquilibriumAirPlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, MeshScheduleSet, StructuredMesh, UniformMesh,
    UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

const R: f64 = 287.05;
const T: f64 = 600.0;
const MU: f64 = 3e-5;
const EPS: f64 = 0.8;
const LENGTH: f64 = 0.02;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Flux {
    Hllc,
    Ausm,
    /// HLLC for slow gas, second order only.
    WeissSmith,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    Line,
    /// Axisymmetric, along the axis through a disc that fills a tube and touches the axis.
    Disc,
    /// Axisymmetric, outwards through a ring with this radius of the first domain face \[m\].
    Ring(f64),
}

#[derive(Clone, Copy, Debug)]
struct Slab {
    layout: Layout,
    /// Temperature of the gas at the inlet \[K\].
    t_in: f64,
    /// Temperature of the solid \[K\] and its characteristic length \[m\], if it exchanges heat.
    solid: Option<(f64, f64)>,
    /// Equilibrium air instead of an ideal gas.
    dissociating: bool,
    cells: usize,
    permeability: f64,
    /// Slip pressure of the permeability \[Pa\].
    slip: f64,
    p_in: f64,
    p_out: f64,
    /// Part of a cell by which the edges are off a face.
    shift: f64,
    kernel: DepositionKernel,
    drag: DragIntegration,
    flux: Flux,
    second_order: bool,
    balanced: bool,
    /// March with the preconditioned steady solver instead of in time.
    fast: bool,
    steps: usize,
}

const SLAB: Slab = Slab {
    layout: Layout::Line,
    t_in: T,
    solid: None,
    dissociating: false,
    cells: 8,
    permeability: 1.1e-10,
    slip: 0.0,
    p_in: 1.1e4,
    p_out: 1e4,
    shift: 0.0,
    kernel: DepositionKernel::NearestCell,
    drag: DragIntegration::PointImplicit,
    flux: Flux::Hllc,
    second_order: true,
    balanced: true,
    fast: false,
    steps: 200_000,
};

#[derive(Clone, Copy, Debug)]
struct Steady {
    /// Pressure drop over the exact one at the mass flux found.
    drop: f64,
    /// Smallest and largest velocity of the cells in the slab over the true one.
    velocity: [f64; 2],
    /// Relative difference of the mass flux behind and before the slab.
    open: f64,
    /// Mass flux \[kg/(m² s)\].
    flux: f64,
    /// Temperature of the gas behind the slab \[K\].
    t_out: f64,
}

impl Slab {
    fn law(&self) -> PermeabilityLaw {
        PermeabilityLaw::Constant { permeability: self.permeability, forchheimer: 0.0 }
            .with_klinkenberg(KlinkenbergSlip::new(self.slip))
    }

    fn eos(&self) -> Box<dyn Eos> {
        if self.dissociating {
            Box::new(EquilibriumAir::air())
        } else {
            Box::new(IdealGas::air())
        }
    }

    fn correlation(&self) -> HeatTransferCorrelation {
        let d_p = self.solid.map_or(1.0, |(_, d_p)| d_p);
        HeatTransferCorrelation::WakaoKaguei { d_p, mu_g: MU, k_g: 0.0425, pr: 0.71 }
    }

    fn density(&self, p: f64, t: f64) -> f64 {
        if self.dissociating {
            EquilibriumAir::air().density_from_p_t_eq(p, t)
        } else {
            p / (R * t)
        }
    }

    /// Radius of the front of the body over that at `x` behind it.
    fn spread(&self, x: f64) -> f64 {
        match self.layout {
            Layout::Ring(r) => (r + self.start()) / (r + self.start() + x),
            _ => 1.0,
        }
    }

    /// Exact pressure and temperature behind a slab of length `l` for the mass flux `flux` into its front at the
    /// pressure `up`: Darcy's law with slip, mass flux times heat capacity against the heat exchange, no inertia.
    fn exact_behind(&self, flux: f64, up: f64, l: f64) -> Option<(f64, f64)> {
        let hv = self.correlation().bulk_hv(1.0, flux / EPS, EPS);
        let temperature = |x: f64| match self.solid {
            Some((t_s, _)) => t_s + (self.t_in - t_s) * (-x * hv / (flux.abs() * 3.5 * R)).exp(),
            None => self.t_in,
        };
        let n = 4000;
        let step = l / n as f64;
        let fall = |p: f64, x: f64| {
            let k = self.permeability * (1.0 + self.slip / p);
            MU * flux * self.spread(x) / (k * self.density(p, temperature(x)))
        };
        let mut p = up;
        for i in 0..n {
            let x = i as f64 * step;
            let half = p - 0.5 * step * fall(p, x);
            if half <= 0.0 {
                return None;
            }
            p -= step * fall(half, x + 0.5 * step);
            if p <= 0.0 {
                return None;
            }
        }
        Some((p, temperature(l)))
    }

    /// Exact mass flux into the front of a slab of length `l` between two pressures.
    fn exact_flux(&self, l: f64, up: f64, down: f64) -> f64 {
        let (mut lo, mut hi) = (1e-8, 1e2_f64);
        for _ in 0..60 {
            let mid = (lo * hi).sqrt();
            match self.exact_behind(mid, up, l) {
                Some((p, _)) if p > down => lo = mid,
                _ => hi = mid,
            }
        }
        (lo * hi).sqrt()
    }

    /// Distance of the front from the first domain face.
    fn start(&self) -> f64 {
        (self.first() as f64 + self.shift) * LENGTH / self.cells as f64
    }

    fn first(&self) -> usize {
        self.cells / 2 + 4
    }

    fn app(&self) -> App {
        let s = *self;
        let h = LENGTH / s.cells as f64;
        let n = 2 * s.first() + s.cells;
        let start = s.start();
        let axis = usize::from(matches!(s.layout, Layout::Ring(_)));
        let r0 = if let Layout::Ring(r) = s.layout { r } else { 0.0 };
        let rows = if s.layout == Layout::Disc { 4 } else { 1 };
        let eps_at = move |x: f64| {
            let inside = (x + 0.5 * h).min(start + LENGTH) - (x - 0.5 * h).max(start);
            1.0 - (1.0 - EPS) * (inside / h).clamp(0.0, 1.0)
        };
        let p_at = move |x: f64| {
            let left = 1.0 - ((x - start) / LENGTH).clamp(0.0, 1.0);
            (s.p_out.powi(2) + (s.p_in.powi(2) - s.p_out.powi(2)) * left).sqrt()
        };
        let flux = s.exact_flux(LENGTH, s.p_in, s.p_out);
        let points: Vec<PeriPoint> = (0..8 * s.cells * rows)
            .map(|i| {
                let along = start + ((i % (8 * s.cells)) as f64 + 0.5) * h / 8.0;
                let across = ((i / (8 * s.cells)) as f64 + 0.5) * h;
                PeriPoint {
                    id: i as u64 + 1,
                    pos: if axis == 0 { [along, across, 0.5 * h] } else { [across, r0 + along, 0.5 * h] },
                    vel: [0.0; 3],
                    volume: (1.0 - EPS) * h * h * h / 8.0,
                }
            })
            .collect();
        let mut bcs = BoundaryRegistry::default();
        let sides = [[BoundarySide::XLo, BoundarySide::XHi], [BoundarySide::YLo, BoundarySide::YHi]];
        bcs.set(sides[axis][0], PressureInlet { p: s.p_in, t: s.t_in });
        bcs.set(sides[axis][1], PressureOutlet { p: s.p_out });
        for side in sides[1 - axis].into_iter().chain([BoundarySide::ZLo, BoundarySide::ZHi]) {
            bcs.set(side, SlipWall);
        }
        let (long, wide) = (n as f64 * h, rows as f64 * h);
        let mesh = UniformMeshConfig {
            nx: if axis == 0 { n } else { 1 },
            ny: if axis == 0 { rows } else { n },
            nz: 1,
            ng: 2,
            bounds_lo: [0.0, r0, 0.0],
            bounds_hi: if axis == 0 { [long, wide, h] } else { [h, r0 + long, h] },
            ..Default::default()
        };
        let porosity = PorosityConfig { kernel: s.kernel, wrap: BoundaryWrap::NONE, eps_min: 1e-6 };
        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh })
            .add_plugins(CfdStatePlugin::new(move |x| {
                let along = x[axis] - if axis == 1 { r0 } else { 0.0 };
                let (p, eps) = (p_at(along), eps_at(along));
                let t = if along > start { s.solid.map_or(s.t_in, |(t_s, _)| t_s) } else { s.t_in };
                let rho = s.density(p, t);
                let mut velocity = [0.0; 2];
                velocity[axis] = flux * s.spread(along - start) / (rho * eps);
                s.eos().prim_to_cons(&PrimVar::new(rho, velocity[0], velocity[1], 0.0, p, t)) * eps
            }))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig { cfl: 0.4, fixed_dt: None, viscous: false }));
        if s.dissociating {
            app.add_plugins(EquilibriumAirPlugin);
        } else {
            app.add_plugins(IdealGasPlugin);
        }
        app.add_resource(porosity);
        let n_points = points.len();
        app.add_resource(PeriPointSet { points });
        if s.kernel == DepositionKernel::NearestCell {
            app.add_plugins(PorosityPlugin::prescribed(move |x| eps_at(x[axis] - if axis == 1 { r0 } else { 0.0 })));
        } else {
            app.add_plugins(PorosityPlugin::pure_gas());
            app.add_resource(DepositionStats::default());
            app.add_resource(PorosityRateTracker::default());
            app.add_update_system(deposit_points_system, MeshScheduleSet::PreHalo);
        }
        macro_rules! second_order {
            ($flux:expr) => {{
                let limiter = IntrinsicLimiter::MonotonizedCentral;
                let plugin = VolumeAveragedMusclPlugin::<UniformMesh>::new($flux, limiter);
                let plugin = if s.flux == Flux::WeissSmith { plugin.with_weiss_smith_flux() } else { plugin };
                app.add_plugins(if s.balanced { plugin.with_drag_balanced_faces() } else { plugin });
            }};
        }
        macro_rules! first_order {
            ($flux:expr) => {{
                let plugin = VolumeAveragedFluxPlugin::<UniformMesh>::new($flux);
                app.add_plugins(if s.balanced { plugin.with_drag_balanced_faces() } else { plugin });
            }};
        }
        match (s.second_order, s.flux) {
            (true, Flux::Ausm) => second_order!(AusmPlusUp::default()),
            (true, _) => second_order!(Hllc),
            (false, Flux::Ausm) => first_order!(AusmPlusUp::default()),
            (false, _) => first_order!(Hllc),
        }
        let integration = if s.fast { DragIntegration::Explicit } else { s.drag };
        let drag = DragConfig { viscosity: MU, integration, ..DragConfig::default() };
        app.add_plugins(DarcyForchheimerPlugin::uniform(drag, s.law()));
        if s.layout != Layout::Line {
            let viscous = AxisymViscousConfig::porous(ViscousPorosityScaling::FaceEps, 0.4);
            app.add_resource(Viscosity::Constant(MU));
            app.add_resource(Prandtl::AIR);
            app.add_plugins(AxisymPorousPlugin::<UniformMesh>::thermally_perfect(viscous));
        }
        if let Some((t_s, _)) = s.solid {
            app.add_resource(PeriPointThermal { point_indices: (0..n_points).collect(), temps: vec![t_s; n_points] });
            app.add_resource(HeatExchangeConfig { correlation: s.correlation() });
            app.add_resource(InterphaseHeatTransfer::default());
            app.add_resource(CfdEnergySourceField::default());
            app.add_update_system(compute_heat_exchange_all_stages_system, MeshScheduleSet::PreFlux);
            app.add_update_system(cfd_energy_source_system::<UniformMesh>, MeshScheduleSet::PostFlux);
            app.add_plugins(PointImplicitLtnePlugin::<UniformMesh>::new());
        }
        if s.fast {
            app.add_plugins(QuasiSteadyAdvancePlugin::<UniformMesh>::new())
                .add_plugins(PointImplicitDragPrecondPlugin::<UniformMesh>::from_deposited());
        }
        app.prepare();
        app
    }

    fn run(&self) -> Steady {
        let mut app = self.app();
        if self.fast {
            let preconditioning = LowMachPrecond::WeissSmith(WeissSmithPrecondConfig {
                min_mach: 1e-3,
                cfl_pseudo: Some(0.8),
                local_time_stepping: true,
                max_local_dt_ratio: 4.0,
                anderson_depth: 8,
                anderson_interval: 10,
                darcy_peclet_cutoff: true,
                darcy_pressure_smoother_cfl: 50.0,
                ..Default::default()
            });
            let config = QuasiSteadyConfig {
                mode: PorousFlowAdvanceMode::QuasiSteady,
                preconditioning,
                max_substeps: self.steps,
                min_substeps: 20,
                check_interval: 20,
                consecutive_checks: 2,
                rel_residual_tol: 1e-6,
                abs_residual_tol: 1e-8,
                state_change_tol: 1e-7,
                ..Default::default()
            };
            advance_porous_flow_quasi_steady(&mut app, 1.0, &config);
            return self.measure(&app);
        }
        let mut last = self.measure(&app);
        for step in 1..=self.steps {
            app.run();
            if step % 1500 == 0 {
                let now = self.measure(&app);
                if !now.drop.is_finite() {
                    return now;
                }
                if now.open < 1e-4 && (now.flux / last.flux - 1.0).abs() < 1e-5 {
                    return now;
                }
                last = now;
            }
        }
        last
    }

    fn measure(&self, app: &App) -> Steady {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let (first, end) = (self.first(), self.first() + self.cells);
        let at = |i: usize| if matches!(self.layout, Layout::Ring(_)) { mesh.idx(0, i, 0) } else { mesh.idx(i, 0, 0) };
        let prim = |i: usize| self.eos().cons_to_prim(&(state.u[at(i)] * (1.0 / por.eps[at(i)])));
        // Mass flux of a cell as it would be at the front of the body.
        let h = LENGTH / self.cells as f64;
        let cell = |i: usize| {
            let u = state.u[at(i)];
            (u.rho_u + u.rho_v) / self.spread((i as f64 + 0.5) * h - self.start())
        };
        // A velocity that alternates from cell to cell has no mass flux.
        let through = |i: usize| 0.25 * (cell(i - 1) + 2.0 * cell(i) + cell(i + 1));
        let flux = through(first - 3);
        let (up, down) = (prim(first - 3).p, prim(end + 3).p);
        // A cell with a part of the slab has the drag of a full one: the solid fraction of a point is that of
        // the cell, and the permeability here does not depend on it.
        let filled = self.cells + usize::from(self.shift > 0.0);
        let length = LENGTH * filled as f64 / self.cells as f64;
        let inside: Vec<f64> = (first..first + filled).map(|i| cell(i) / flux).collect();
        // Exact drop at this flux to the same outlet pressure.
        let (mut lo, mut hi) = (down, 1e3 * down + 1e6);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            match self.exact_behind(flux, mid, length) {
                Some((p, _)) if p > down => hi = mid,
                _ => lo = mid,
            }
        }
        Steady {
            drop: (up - down) / (0.5 * (lo + hi) - down),
            velocity: [inside.iter().copied().fold(f64::MAX, f64::min), inside.iter().copied().fold(f64::MIN, f64::max)],
            open: (through(end + 2) / flux - 1.0).abs(),
            flux,
            t_out: prim(end + 1).t,
        }
    }
}

impl Slab {
    /// Error of the void fraction at the two edges: an edge cell has `ε` on one side and the mean with the free
    /// gas on the other.
    fn edge_error(&self) -> f64 {
        (1.0 - EPS) / (1.0 + 3.0 * EPS) * 2.0 / self.cells as f64
    }

    /// Run and compare pressure drop and velocity with the exact ones.
    fn check(&self, name: &str, pressure: f64, velocity: f64) {
        let r = self.run();
        let case = format!("{name}, {} cells: {r:.4?}", self.cells);
        assert!(r.open < 0.02, "not steady: {case}");
        assert!((r.drop + self.edge_error() - 1.0).abs() < pressure, "pressure drop: {case}");
        assert!(r.velocity[0] > 1.0 - velocity && r.velocity[1] < 1.0 + velocity, "velocity: {case}");
    }

    fn watch(&self) -> DragLossWatch {
        let mut app = self.app();
        for _ in 0..20 {
            app.run();
        }
        let watch = app.get_resource_ref::<DragLossWatch>().unwrap();
        watch.clone()
    }
}

/// The pressure falls twelvefold, much of it in the last cell. In time and with the steady solver, with slip.
#[test]
fn thin_gas_through_few_cells() {
    let _mpi = mpi_test_guard();
    for slip in [0.0, 400.0] {
        for cells in [4, 8] {
            let s = Slab { cells, slip, p_in: 4068.0, p_out: 334.0, steps: 60_000, ..SLAB };
            s.check("in time", 0.035, 0.01);
            Slab { fast: true, flux: Flux::WeissSmith, ..s }.check("steady solver", 0.035, 0.01);
        }
    }
}

#[test]
fn every_flux_and_drag_integration() {
    let _mpi = mpi_test_guard();
    for (flux, second_order) in [(Flux::Hllc, false), (Flux::Hllc, true), (Flux::Ausm, false), (Flux::Ausm, true)] {
        let s = Slab { cells: 4, flux, second_order, steps: 60_000, ..SLAB };
        s.check(&format!("{flux:?}, second order {second_order}"), 0.05, 0.05);
    }
    for drag in [DragIntegration::CellExactPointImplicit, DragIntegration::PointImplicit] {
        Slab { drag, permeability: 1e-8, steps: 20_000, ..SLAB }.check(&format!("{drag:?}"), 0.02, 0.05);
    }
    Slab { shift: 0.5, steps: 60_000, ..SLAB }.check("edges inside cells", 0.03, 0.03);
}

/// Along the axis through a body that touches it, and outwards through a ring.
#[test]
fn axisymmetric_bodies() {
    let _mpi = mpi_test_guard();
    for (layout, velocity) in [(Layout::Disc, 0.05), (Layout::Ring(0.01), 0.1)] {
        let s = Slab { layout, flux: Flux::Ausm, second_order: false, steps: 60_000, ..SLAB };
        s.check(&format!("{layout:?}"), 0.03, velocity);
    }
}

#[test]
fn dissociating_gas() {
    let _mpi = mpi_test_guard();
    let s = Slab { dissociating: true, t_in: 3500.0, flux: Flux::Ausm, second_order: false, cells: 4, ..SLAB };
    Slab { steps: 12_000, ..s }.check("equilibrium air", 0.05, 0.05);
}

/// The gas takes the temperature of the solid at once, so the heat is what the mass flux carries.
#[test]
fn heat_into_cold_solid() {
    let _mpi = mpi_test_guard();
    let s = Slab { solid: Some((600.0, 3e-5)), t_in: 1200.0, flux: Flux::Ausm, second_order: false, ..SLAB };
    let exact = s.exact_flux(LENGTH, s.p_in, s.p_out);
    let heat = |balanced: bool| {
        let r = Slab { balanced, steps: 60_000, ..s }.run();
        assert!((r.t_out - 600.0).abs() < 0.1, "{r:?}");
        r.flux / exact
    };
    let (balanced, plain) = (heat(true), heat(false));
    assert!((balanced - 1.0).abs() < 0.04, "{balanced}");
    // Plain faces let several times too much hot gas through.
    assert!(plain > 4.0, "{plain}");
}

/// Without the balanced faces the same slab holds only a part of the pressure. The program measures how much and
/// says so, for each flux, for points in one cell and spread over several.
#[test]
fn plain_faces_lose_drag_and_say_so() {
    let _mpi = mpi_test_guard();
    for flux in [Flux::Hllc, Flux::Ausm] {
        for kernel in [DepositionKernel::NearestCell, DepositionKernel::QuadraticBSpline] {
            for (permeability, cells) in [(1.1e-10, 8), (1.1e-10, 16), (1e-8, 8)] {
                let plain = Slab { balanced: false, second_order: false, flux, kernel, permeability, cells, ..SLAB };
                let kept = Slab { steps: 30_000, ..plain }.run().drop;
                let watch = plain.watch();
                let case = format!("{flux:?} {kernel:?} K {permeability:e}, {cells} cells: keeps {kept:.3}, {watch:?}");
                assert!(watch.loss > 0.04 && watch.warned == (watch.loss > watch.limit), "{case}");
                // In odds, as a loss of 90 and of 95 % are far apart. Spread points also make the body a little
                // longer, which hides a small loss.
                let odds = (1.0 / kept - 1.0) / (watch.loss / (1.0 - watch.loss));
                let hidden = kernel != DepositionKernel::NearestCell && permeability == 1e-8;
                assert!(hidden || (0.4..1.6).contains(&odds), "{case}: {odds}");
            }
        }
    }
    // Spread points in every drag integration, where several times too much gas passes.
    for drag in [DragIntegration::PointImplicit, DragIntegration::CellExactPointImplicit, DragIntegration::Explicit] {
        for kernel in [DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
            for second_order in [false, true] {
                let permeability = if drag == DragIntegration::Explicit { 2e-9 } else { 1.1e-10 };
                let s = Slab { balanced: false, second_order, drag, kernel, permeability, ..SLAB };
                let watch = s.watch();
                assert!(watch.warned, "{drag:?} {kernel:?}, second order {second_order}: {watch:?}");
            }
        }
    }
    let slopes = Slab { balanced: false, steps: 20_000, ..SLAB };
    assert!(slopes.run().drop < 0.8 && slopes.watch().warned);
    for flux in [Flux::Hllc, Flux::Ausm] {
        let weak = Slab { second_order: false, permeability: 1e-7, balanced: false, flux, ..SLAB }.watch();
        assert!(!weak.warned && weak.loss > 0.0, "{weak:?}");
    }
    // The estimate before a run, for HLLC.
    let slab = Slab { second_order: false, permeability: 1e-8, balanced: false, ..SLAB };
    let s = drag_loss_number(0.0025, EPS * EPS * MU / 1e-8, EPS, 1.05e4 / (R * T), (1.4 * R * T).sqrt());
    let loss = slab.watch().loss;
    assert!((loss * (1.0 + s) / s - 1.0).abs() < 0.2, "{loss} {s}");
}
