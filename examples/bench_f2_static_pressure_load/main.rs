//! Rung F2 Gate 3: Static porous solid under an imposed pressure difference
//! carries the expected load `F_total = F_drag + F_pgrad = A * Δp` (exact
//! control-volume momentum balance), with negative controls omitting
//! `-V grad(p)` across solid fractions `φ ∈ {0.14, 0.30, 0.50}`.
//!
//! Emits structured CSV rows prefixed by `LOAD,`.

use cfd_boundary::{BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::{Atom, ParticleSimScheduleSet};

#[allow(clippy::too_many_arguments)]
fn run_imposed_dp_case(
    tag: &str,
    phi: f64,
    dp_imposed: f64,
    include_pressure_grad: bool,
    n_steps: usize,
) {
    let nx = 80;
    let lx = 1.0;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = 24;
    let slab_i1 = 56;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx; // 0.4 m
    let eps = 1.0 - phi;

    let law = PermeabilityLaw::Constant {
        permeability: 1.0e-7,
        forchheimer: 150.0,
    };
    let mu = 1.85e-5;
    let p_out = 101_325.0;
    let p_in = p_out + dp_imposed;
    let t0 = 300.0;
    let rho_avg_est = (p_out + 0.5 * dp_imposed) / (R_GAS * t0);
    let u_sup_est = law.analytic_u_sup_for_dp_dx(eps, rho_avg_est, mu, dp_imposed / slab_len);

    let mut pts = Vec::with_capacity(slab_i1 - slab_i0);
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }

    let mut peri = build_peri_subapp(&pts, 1500.0, 1e-5);
    peri.add_update_system(
        apply_interphase_forces_system,
        ParticleSimScheduleSet::Force,
    );

    let cfg_mesh = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    };
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, PressureInlet { p: p_in, t: t0 });
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let x0 = slab_i0 as f64 * dx;
    let x1 = slab_i1 as f64 * dx;
    let init_gas = move |x: Vec3| {
        let eos = IdealGas::air();
        let (e, p) = if x[0] < x0 {
            (1.0, p_in)
        } else if x[0] > x1 {
            (1.0, p_out)
        } else {
            let frac = (x[0] - x0) / (x1 - x0);
            (eps, p_in - frac * dp_imposed)
        };
        let rho = p / (R_GAS * t0);
        let u = u_sup_est / e;
        eos.prim_to_cons(&PrimVar::new(rho, u, 0.0, 0.0, p, t0)) * e
    };

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init_gas))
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
            IntrinsicLimiter::MonotonizedCentral,
        ));

    let porosity_cfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };
    let drag_cfg = DragConfig {
        viscosity: mu,
        include_pressure_grad,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        ..DragConfig::default()
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    for _ in 0..n_steps {
        parent.run();
    }

    let (p_up, p_dn, mom_flux_up, mom_flux_dn, u_sup_sim, rho_avg) =
        inspect_subapp_resource::<UniformMesh, (f64, f64, f64, f64, f64, f64)>(
            &parent,
            "cfd",
            |mesh| {
                inspect_subapp_resource::<FieldRegistry, (f64, f64, f64, f64, f64, f64)>(
                    &parent,
                    "cfd",
                    |reg| {
                        let state = reg.expect::<CfdState>("CfdState");
                        let por = reg.expect::<PorosityField>("PorosityField");
                        let eos = IdealGas::air();
                        let ng = mesh.n_ghost();
                        let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                        let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                        let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                        let u_up = state.u[c_up] * (1.0 / por.eps[c_up]);
                        let u_dn = state.u[c_dn] * (1.0 / por.eps[c_dn]);
                        let pr_up = eos.cons_to_prim(&u_up);
                        let pr_dn = eos.cons_to_prim(&u_dn);
                        let mf_up = pr_up.p + pr_up.rho * pr_up.u * pr_up.u;
                        let mf_dn = pr_dn.p + pr_dn.rho * pr_dn.u * pr_dn.u;
                        let mdot = state.u[c_mid].rho_u;
                        let rho_avg = 0.5 * (pr_up.rho + pr_dn.rho);
                        let u_sup = mdot / rho_avg;
                        (pr_up.p, pr_dn.p, mf_up, mf_dn, u_sup, rho_avg)
                    },
                )
            },
        );

    let (f_drag_x, f_pgrad_x, f_atoms_x) =
        inspect_subapp_resource::<InterphaseForceField, (f64, f64, f64)>(
            &parent,
            "peri",
            |ff| {
                let d = ff.total_step_drag()[0];
                let p = ff.total_step_pgrad()[0];
                #[allow(clippy::unnecessary_cast)]
                let atoms_x: f64 =
                    inspect_subapp_resource::<Atom, f64>(&parent, "peri", |atoms| {
                        (0..(atoms.nlocal() as usize))
                            .map(|i| atoms.force[i][0] as f64)
                            .sum()
                    });
                (d, p, atoms_x)
            },
        );

    let dp_actual = p_up - p_dn;
    let f_expected = area * (mom_flux_up - mom_flux_dn);
    let f_adp = area * dp_actual;
    let u_sup_analytic = law.analytic_u_sup_for_dp_dx(eps, rho_avg, mu, dp_actual / slab_len);
    let u_rel_err = (u_sup_sim - u_sup_analytic).abs() / u_sup_analytic.max(1e-30);
    let load_ratio = f_atoms_x / f_expected;
    let drag_frac = f_drag_x / f_expected;
    let pgrad_frac = f_pgrad_x / f_expected;

    println!(
        "LOAD,{tag},{phi:.4},{dp_imposed:.2},{include_pressure_grad},{dp_actual:.4},{f_atoms_x:.6e},{f_drag_x:.6e},{f_pgrad_x:.6e},{f_expected:.6e},{f_adp:.6e},{load_ratio:.6},{drag_frac:.6},{pgrad_frac:.6},{u_sup_sim:.6e},{u_sup_analytic:.6e},{u_rel_err:.6e}"
    );
}

fn main() {
    // ─── Positive cases: sweep solid fraction φ at Δp = 1000 Pa ─────────────
    for &phi in &[0.14, 0.30, 0.50] {
        run_imposed_dp_case(&format!("phi_{:.2}", phi), phi, 1000.0, true, 5000);
    }

    // ─── Positive cases: sweep imposed Δp at φ = 0.14 ───────────────────────
    for &dp in &[200.0, 5000.0] {
        run_imposed_dp_case(&format!("dp_{:.0}", dp), 0.14, dp, true, 5000);
    }

    // ─── Negative controls: omit -V grad(p) across φ ∈ {0.14, 0.30, 0.50} ───
    for &phi in &[0.14, 0.30, 0.50] {
        run_imposed_dp_case(&format!("neg_phi_{:.2}", phi), phi, 1000.0, false, 5000);
    }
}
