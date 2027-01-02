//! Unit and integration tests for [`PermeabilityLaw::Tabulated`] and
//! [`TabulatedPermeability`]:
//! 1. Input validation and error diagnostics.
//! 2. Exact table recovery at all tabulated knots (0-ULP at `phi_i`).
//! 3. Piecewise monotonicity, plateau preservation, and boundary clamping.
//! 4. Non-Kozeny Darcy–Forchheimer drag algebra, point-implicit stiffness
//!    limits, and coupled 1-D porous-slab verification.
//! 5. Strictly allocation-free SoA hot-loop verification via a counting global
//!    allocator.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cfd_boundary::{
    BoundaryRegistry, PressureOutlet, SlipWall, StructuredBoundaryPlugin, SubsonicInflow,
};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, ConsVar, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;
use soil_core::ParticleSimScheduleSet;

// ── Counting global allocator for zero-allocation hot-loop assertions ────────

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<F: FnOnce()>(f: F) -> usize {
    let before = THREAD_ALLOCS.with(|c| c.get());
    f();
    let after = THREAD_ALLOCS.with(|c| c.get());
    after.saturating_sub(before)
}

/// Synthetic non-Kozeny LBM-style `(phi -> K, beta_F)` curve spanning 4 decades
/// of permeability and 3 decades of Forchheimer resistance.
fn sample_non_kozeny_curve() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let phi = vec![0.05, 0.12, 0.20, 0.30, 0.45, 0.60];
    let k = vec![8.5e-8, 1.9e-8, 4.2e-9, 9.5e-10, 1.1e-10, 1.4e-11];
    let beta = vec![12.0, 58.0, 210.0, 890.0, 4.8e3, 2.6e4];
    (phi, k, beta)
}

#[test]
fn tabulated_validation_rejects_malformed_inputs() {
    let _mpi = mpi_test_guard();
    assert_eq!(
        TabulatedPermeability::try_new(vec![], vec![], vec![]),
        Err(TabulatedPermeabilityError::EmptyTable)
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.1, 0.2], vec![1e-8], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::LengthMismatch {
            phi_len: 2,
            permeability_len: 1,
            forchheimer_len: 2,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![-0.01, 0.2], vec![1e-8, 1e-9], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::InvalidSolidFraction {
            index: 0,
            value: -0.01,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.1, 1.05], vec![1e-8, 1e-9], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::InvalidSolidFraction {
            index: 1,
            value: 1.05,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.2, 0.2], vec![1e-8, 1e-9], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::NonIncreasingSolidFraction {
            index: 1,
            prev: 0.2,
            curr: 0.2,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.3, 0.2], vec![1e-8, 1e-9], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::NonIncreasingSolidFraction {
            index: 1,
            prev: 0.3,
            curr: 0.2,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.1, 0.2], vec![1e-8, 0.0], vec![10.0, 20.0]),
        Err(TabulatedPermeabilityError::InvalidPermeability {
            index: 1,
            value: 0.0,
        })
    );
    assert_eq!(
        TabulatedPermeability::try_new(vec![0.1, 0.2], vec![1e-8, 1e-9], vec![10.0, -1.0]),
        Err(TabulatedPermeabilityError::InvalidForchheimer {
            index: 1,
            value: -1.0,
        })
    );
}

#[test]
fn exact_table_recovery_across_all_modes() {
    let _mpi = mpi_test_guard();
    let (phi, k, beta) = sample_non_kozeny_curve();

    for &mode in &[
        TabulatedInterpolation::MonotoneCubicLog,
        TabulatedInterpolation::MonotoneCubicLinear,
        TabulatedInterpolation::PiecewiseLinear,
    ] {
        let table = TabulatedPermeability::new_with_mode(phi.clone(), k.clone(), beta.clone(), mode);
        let law = PermeabilityLaw::tabulated_with_mode(phi.clone(), k.clone(), beta.clone(), mode);
        assert_eq!(table.len(), phi.len());
        assert!(!table.is_empty());
        assert_eq!(table.interpolation(), mode);

        for i in 0..phi.len() {
            // Exact 0-ULP recovery directly in phi-space.
            let (inv_k_phi, beta_phi) = table.inv_k_and_beta_f_at_phi(phi[i]);
            assert_eq!(
                inv_k_phi,
                1.0 / k[i],
                "exact inv_k knot recovery failed at i={i} (mode={mode:?})"
            );
            assert_eq!(
                beta_phi, beta[i],
                "exact beta_f knot recovery failed at i={i} (mode={mode:?})"
            );

            // Recovery through PermeabilityLaw::inv_k_and_beta_f(1 - phi).
            let eps = 1.0 - phi[i];
            let (inv_k_eps, beta_eps) = law.inv_k_and_beta_f(eps);
            let inv_k_ref = 1.0 / k[i];
            assert!(
                (inv_k_eps - inv_k_ref).abs() <= 1e-13 * inv_k_ref,
                "eps-path inv_k recovery mismatch at i={i} (mode={mode:?}): got {inv_k_eps}, expected {inv_k_ref}"
            );
            assert!(
                (beta_eps - beta[i]).abs() <= 1e-13 * beta[i].max(1.0),
                "eps-path beta_f recovery mismatch at i={i} (mode={mode:?}): got {beta_eps}, expected {}",
                beta[i]
            );
        }
    }

    // Single-entry table must match PermeabilityLaw::Constant identically.
    let single = PermeabilityLaw::tabulated(vec![0.25], vec![3.7e-9], vec![420.0]);
    let constant = PermeabilityLaw::Constant {
        permeability: 3.7e-9,
        forchheimer: 420.0,
    };
    for &eps in &[0.05, 0.25, 0.75, 0.99, 1.0] {
        assert_eq!(single.inv_k_and_beta_f(eps), constant.inv_k_and_beta_f(eps));
    }
}

#[test]
fn boundary_clamping_below_min_and_above_max() {
    let _mpi = mpi_test_guard();
    let (phi, k, beta) = sample_non_kozeny_curve();
    let n = phi.len();

    for &mode in &[
        TabulatedInterpolation::MonotoneCubicLog,
        TabulatedInterpolation::MonotoneCubicLinear,
        TabulatedInterpolation::PiecewiseLinear,
    ] {
        let table = TabulatedPermeability::new_with_mode(phi.clone(), k.clone(), beta.clone(), mode);
        let law = PermeabilityLaw::tabulated_with_mode(phi.clone(), k.clone(), beta.clone(), mode);

        // Below phi_min (high void fraction, pure gas, negative phi, NaN).
        for &p_lo in &[0.0, 0.001, 0.049999, phi[0], -0.1, f64::NAN] {
            let (ik, bf) = table.inv_k_and_beta_f_at_phi(p_lo);
            assert_eq!(ik, 1.0 / k[0], "lower clamp inv_k mismatch at phi={p_lo}");
            assert_eq!(bf, beta[0], "lower clamp beta_f mismatch at phi={p_lo}");
        }
        for &eps_hi in &[0.96, 0.99, 1.0, 1.2] {
            let (ik, bf) = law.inv_k_and_beta_f(eps_hi);
            assert_eq!(ik, 1.0 / k[0], "lower clamp via eps={eps_hi}");
            assert_eq!(bf, beta[0], "lower clamp beta via eps={eps_hi}");
        }

        // Above phi_max (compacted beyond table range).
        for &p_hi in &[phi[n - 1], 0.600001, 0.85, 0.999999, 1.0, 1.5] {
            let (ik, bf) = table.inv_k_and_beta_f_at_phi(p_hi);
            assert_eq!(ik, 1.0 / k[n - 1], "upper clamp inv_k mismatch at phi={p_hi}");
            assert_eq!(bf, beta[n - 1], "upper clamp beta_f mismatch at phi={p_hi}");
        }
        for &eps_lo in &[0.40, 0.20, 1e-6, 0.0] {
            let (ik, bf) = law.inv_k_and_beta_f(eps_lo);
            assert_eq!(ik, 1.0 / k[n - 1], "upper clamp via eps={eps_lo}");
            assert_eq!(bf, beta[n - 1], "upper clamp beta via eps={eps_lo}");
        }
    }
}

#[test]
fn piecewise_monotonicity_and_plateau_preservation() {
    let _mpi = mpi_test_guard();
    // Include a flat plateau [0.20, 0.30] and a sharp jump [0.30, 0.35] to
    // stress-test overshoot suppression in PCHIP and linear modes.
    let phi = vec![0.05, 0.12, 0.20, 0.30, 0.35, 0.55];
    let k = vec![1.0e-7, 2.0e-8, 5.0e-9, 5.0e-9, 1.0e-10, 2.0e-11];
    let beta = vec![0.0, 25.0, 150.0, 150.0, 3.0e3, 1.2e4];

    for &mode in &[
        TabulatedInterpolation::MonotoneCubicLog,
        TabulatedInterpolation::MonotoneCubicLinear,
        TabulatedInterpolation::PiecewiseLinear,
    ] {
        let table = TabulatedPermeability::new_with_mode(phi.clone(), k.clone(), beta.clone(), mode);
        if mode == TabulatedInterpolation::MonotoneCubicLog {
            // beta[0] == 0.0 must safely fall back to linear-space PCHIP for beta.
            assert!(!table.uses_log_beta());
        }

        let samples_per_seg = 200usize;
        for seg in 0..(phi.len() - 1) {
            let k_lo = k[seg].min(k[seg + 1]);
            let k_hi = k[seg].max(k[seg + 1]);
            let b_lo = beta[seg].min(beta[seg + 1]);
            let b_hi = beta[seg].max(beta[seg + 1]);
            let k_dir = k[seg + 1] - k[seg];
            let b_dir = beta[seg + 1] - beta[seg];

            let mut prev_k = k[seg];
            let mut prev_b = beta[seg];

            for s in 1..=samples_per_seg {
                let frac = s as f64 / samples_per_seg as f64;
                let p = phi[seg] + frac * (phi[seg + 1] - phi[seg]);
                let (k_val, b_val) = table.k_and_beta_f_at_phi(p);

                assert!(k_val.is_finite() && k_val > 0.0);
                assert!(b_val.is_finite() && b_val >= 0.0);

                // Strictly within knot bounds (no overshoot/undershoot).
                assert!(
                    k_val >= k_lo * (1.0 - 1e-13) && k_val <= k_hi * (1.0 + 1e-13),
                    "K overshoot on seg {seg} (mode={mode:?}): k={k_val}, range=[{k_lo}, {k_hi}]"
                );
                assert!(
                    b_val >= b_lo - 1e-12 * b_hi.max(1.0)
                        && b_val <= b_hi + 1e-12 * b_hi.max(1.0),
                    "beta overshoot on seg {seg} (mode={mode:?}): b={b_val}, range=[{b_lo}, {b_hi}]"
                );

                // Monotonicity on the segment.
                if k_dir == 0.0 {
                    assert!(
                        (k_val - prev_k).abs() <= 1e-13 * prev_k,
                        "K plateau drifted on seg {seg} (mode={mode:?})"
                    );
                } else if k_dir < 0.0 {
                    assert!(
                        k_val <= prev_k * (1.0 + 1e-13),
                        "K non-monotone on seg {seg} (mode={mode:?}): {k_val} > {prev_k}"
                    );
                } else {
                    assert!(
                        k_val >= prev_k * (1.0 - 1e-13),
                        "K non-monotone on seg {seg} (mode={mode:?}): {k_val} < {prev_k}"
                    );
                }

                if b_dir == 0.0 {
                    assert!(
                        (b_val - prev_b).abs() <= 1e-12 * prev_b.max(1.0),
                        "beta plateau drifted on seg {seg} (mode={mode:?})"
                    );
                } else if b_dir > 0.0 {
                    assert!(
                        b_val >= prev_b - 1e-12 * prev_b.max(1.0),
                        "beta non-monotone on seg {seg} (mode={mode:?}): {b_val} < {prev_b}"
                    );
                } else {
                    assert!(
                        b_val <= prev_b + 1e-12 * prev_b.max(1.0),
                        "beta non-monotone on seg {seg} (mode={mode:?}): {b_val} > {prev_b}"
                    );
                }

                prev_k = k_val;
                prev_b = b_val;
            }
        }
    }
}

#[test]
fn tabulated_point_implicit_and_coupled_slab_steady_dp() {
    let _mpi = mpi_test_guard();
    let (phi_tab, k_tab, beta_tab) = sample_non_kozeny_curve();
    let law = PermeabilityLaw::tabulated(phi_tab, k_tab, beta_tab);

    // 1. Point-implicit quadratic algebra across 12 decades of dt / tau_drag.
    let eps = 0.75; // phi = 0.25 (strictly between knots 0.20 and 0.30)
    let rho = 1.2;
    let mu = 1.85e-5;
    let m_g = eps * rho;
    let u_rel: Vec3 = [8.0, -2.5, 1.5];
    let w0 = (u_rel[0] * u_rel[0] + u_rel[1] * u_rel[1] + u_rel[2] * u_rel[2]).sqrt();
    let exp_beta = law.beta_df(eps, rho, mu, w0);
    let tau = law.relaxation_timescale(eps, rho, mu, w0);
    for &ratio in &[0.0, 1e-6, 1e-2, 1.0, 1e2, 1e6] {
        let dt = ratio * tau;
        let r = point_implicit_darcy_forchheimer(&law, eps, rho, mu, m_g, u_rel, dt);
        for (d, &u_d) in u_rel.iter().enumerate() {
            let lhs = m_g * r.rel_vel[d] + dt * r.force_density[d];
            let rhs = m_g * u_d;
            assert!(
                (lhs - rhs).abs() <= 1e-13 * rhs.abs().max(1.0),
                "tabulated point-implicit residual failed at ratio={ratio}"
            );
        }
        let diss: f64 = (0..3)
            .map(|d| r.force_density[d] * 0.5 * (u_rel[d] + r.rel_vel[d]))
            .sum();
        assert!(diss >= 0.0, "negative dissipation {diss}");
    }

    // Verify exact inversion of analytic_dp_dx.
    let u_sup = eps * w0;
    let dp_dx = law.analytic_dp_dx(eps, rho, mu, u_sup);
    let u_inv = law.analytic_u_sup_for_dp_dx(eps, rho, mu, dp_dx);
    assert!((u_inv - u_sup).abs() / u_sup < 1e-14);

    // 2. Coupled 1-D porous slab with non-Kozeny tabulated law at phi = 0.25
    //    (interior between knots 0.20 and 0.30).
    let nx = 64;
    let lx = 0.64;
    let ly = 0.1;
    let lz = 0.1;
    let area = ly * lz;
    let dx = lx / nx as f64;
    let slab_i0 = 20;
    let slab_i1 = 44;
    let slab_len = (slab_i1 - slab_i0) as f64 * dx;
    let phi = 0.25;
    let eps_slab = 1.0 - phi;
    let p_out = 101_325.0;
    let t0 = 300.0;
    let rho0 = p_out / (R_GAS * t0);
    let u_in = 1.5;

    let mut pts = Vec::new();
    for i in slab_i0..slab_i1 {
        pts.push(PeriPoint {
            id: (i - slab_i0 + 1) as u64,
            pos: [(i as f64 + 0.5) * dx, 0.5 * ly, 0.5 * lz],
            vel: [0.0; 3],
            volume: phi * dx * area,
        });
    }
    let mut peri = build_peri_subapp(&pts, 1500.0, 1e-6);
    peri.add_update_system(apply_interphase_forces_system, ParticleSimScheduleSet::Force);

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
    bcs.set(
        BoundarySide::XLo,
        SubsonicInflow {
            rho: rho0,
            u: u_in,
            v: 0.0,
            w: 0.0,
            t: t0,
        },
    );
    bcs.set(BoundarySide::XHi, PressureOutlet { p: p_out });
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho0, u_in, 0.0, 0.0, p_out, t0))
        }))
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
        include_pressure_grad: true,
        include_drag_work: true,
        stage_weights: StageWeightScheme::TvdRk3,
        phi_min: 1e-12,
        integration: DragIntegration::PointImplicit,
    };
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        porosity_cfg,
        drag_cfg,
        PointPermeability::uniform(law.clone()),
        3,
    );

    for _ in 0..4000 {
        parent.run();
    }

    let (p_up, p_dn, mdot_mid, t_slab) =
        inspect_subapp_resource::<UniformMesh, _>(&parent, "cfd", |mesh| {
            inspect_subapp_resource::<FieldRegistry, _>(&parent, "cfd", |reg| {
                let state = reg.expect::<CfdState>("CfdState");
                let por = reg.expect::<PorosityField>("PorosityField");
                let eos = IdealGas::air();
                let ng = mesh.n_ghost();
                let c_up = mesh.idx_raw(slab_i0 - 4 + ng, ng, ng);
                let c_dn = mesh.idx_raw(slab_i1 + 4 + ng, ng, ng);
                let c_mid = mesh.idx_raw((slab_i0 + slab_i1) / 2 + ng, ng, ng);
                let p_up = cell_intrinsic_pressure(&state, &por, &eos, c_up);
                let p_dn = cell_intrinsic_pressure(&state, &por, &eos, c_dn);
                let pr_mid = eos.cons_to_prim(&(state.u[c_mid] * (1.0 / por.eps[c_mid])));
                let t_slab = pr_mid.p / (pr_mid.rho * R_GAS);
                (p_up, p_dn, state.u[c_mid].rho_u, t_slab)
            })
        });

    let dp_sim = p_up - p_dn;
    let dp_analytic =
        compressible_darcy_forchheimer_dp(&law, eps_slab, slab_len, mdot_mid, mu, t_slab, p_dn);
    let rel_err = (dp_sim - dp_analytic).abs() / dp_analytic.abs().max(1e-12);
    assert!(
        rel_err < 0.02,
        "tabulated 1-D slab dp mismatch: sim={dp_sim:.4}, analytic={dp_analytic:.4}, rel_err={rel_err:.4}"
    );
    let _ = exp_beta;
}

#[test]
fn allocation_free_soa_hot_loops_and_compact_layout() {
    let _mpi = mpi_test_guard();
    // Keep PermeabilityLaw compact (<= 32 bytes) for dense per-point storage.
    assert!(
        std::mem::size_of::<PermeabilityLaw>() <= 32,
        "PermeabilityLaw grew beyond 32 bytes: {} bytes",
        std::mem::size_of::<PermeabilityLaw>()
    );

    let (phi, k, beta) = sample_non_kozeny_curve();
    let table = TabulatedPermeability::new(phi.clone(), k.clone(), beta.clone());
    assert_eq!(table.phi(), phi.as_slice());
    assert_eq!(table.permeability(), k.as_slice());
    assert_eq!(table.forchheimer(), beta.as_slice());
    assert_eq!(table.inv_k().len(), phi.len());
    assert_eq!(table.ln_k().len(), phi.len());
    assert_eq!(table.d_k().len(), phi.len());
    assert_eq!(table.ln_beta_f().len(), phi.len());
    assert_eq!(table.d_beta_f().len(), phi.len());
    assert!(table.uses_log_beta());

    let law = PermeabilityLaw::tabulated(phi, k, beta);
    let perm = PointPermeability::uniform(law.clone());

    let n_batch = 1024usize;
    let eps_soa: Vec<f64> = (0..n_batch)
        .map(|i| 0.30 + 0.69 * (i as f64 / (n_batch - 1) as f64))
        .collect();
    let rho_soa = vec![1.2; n_batch];
    let speed_soa: Vec<f64> = (0..n_batch).map(|i| 0.1 + 0.01 * i as f64).collect();
    let mut out_inv_k = vec![0.0; n_batch];
    let mut out_beta_f = vec![0.0; n_batch];
    let mut out_beta_df = vec![0.0; n_batch];

    // 1. Batch SoA evaluation must perform strictly zero heap allocations.
    let allocs_soa = count_allocs(|| {
        for _ in 0..10 {
            table.eval_inv_k_and_beta_f_soa(&eps_soa, &mut out_inv_k, &mut out_beta_f);
            table.eval_beta_df_soa(&eps_soa, &rho_soa, 1.85e-5, &speed_soa, &mut out_beta_df);
            law.eval_inv_k_and_beta_f_soa(&eps_soa, &mut out_inv_k, &mut out_beta_f);
        }
    });
    assert_eq!(
        allocs_soa, 0,
        "SoA batch evaluation allocated {allocs_soa} times"
    );

    // Cross-check SoA batch outputs match scalar evaluation bit-for-bit.
    for i in 0..n_batch {
        let (ik, bf) = law.inv_k_and_beta_f(eps_soa[i]);
        assert_eq!(out_inv_k[i], ik);
        assert_eq!(out_beta_f[i], bf);
        assert_eq!(
            out_beta_df[i],
            law.beta_df(eps_soa[i], rho_soa[i], 1.85e-5, speed_soa[i])
        );
    }

    // 2. Scalar hot loop with PointPermeability::law_ref + point_implicit must
    //    perform strictly zero heap allocations.
    let mut sink = 0.0f64;
    let allocs_scalar = count_allocs(|| {
        for i in 0..10_000usize {
            let l = perm.law_ref(i % n_batch);
            let pi = point_implicit_darcy_forchheimer(
                l,
                eps_soa[i % n_batch],
                1.2,
                1.85e-5,
                0.9,
                [5.0, -1.0, 0.5],
                1.0e-5,
            );
            sink += pi.beta + pi.force_density[0];
        }
    });
    assert!(sink.is_finite());
    assert_eq!(
        allocs_scalar, 0,
        "scalar law_ref + point_implicit hot loop allocated {allocs_scalar} times"
    );

    // 3. Explicit assemble_darcy_forchheimer_exchange with pre-reserved output
    //    buffer must perform strictly zero heap allocations.
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 8,
        ny: 4,
        nz: 2,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.8, 0.4, 0.2],
        ..Default::default()
    });
    let eos = IdealGas::air();
    let pts: Vec<PeriPoint> = (0..16)
        .map(|i| PeriPoint {
            id: (i + 1) as u64,
            pos: [0.05 + 0.045 * i as f64, 0.2, 0.1],
            vel: [0.2, 0.0, 0.0],
            volume: 1.5e-4,
        })
        .collect();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut por = PorosityField::default();
    deposit_solid_fraction(&mesh, &pts, &mut por, pcfg);
    let n_total = mesh.n_cells_total();
    let mut state = CfdState {
        u: vec![ConsVar::ZERO; n_total],
        u0: vec![ConsVar::ZERO; n_total],
        rhs: vec![ConsVar::ZERO; n_total],
    };
    for c in 0..n_total {
        let u_intr = eos.prim_to_cons(&PrimVar::new(1.2, 4.0, 0.0, 0.0, 101_325.0, 300.0));
        state.u[c] = u_intr * por.eps[c];
    }
    let dcfg = DragConfig {
        integration: DragIntegration::Explicit,
        ..DragConfig::default()
    };
    let mut out_forces = Vec::with_capacity(pts.len());
    let allocs_assemble = count_allocs(|| {
        for _ in 0..20 {
            let totals = assemble_darcy_forchheimer_exchange(
                &mesh,
                &mut state,
                &por,
                &eos,
                &pts,
                &perm,
                pcfg,
                dcfg,
                &mut out_forces,
            );
            assert!(totals.pd_drag_force[0].is_finite());
        }
    });
    assert_eq!(
        allocs_assemble, 0,
        "explicit assemble_darcy_forchheimer_exchange allocated {allocs_assemble} times"
    );
}
