//! Analytical and physics verification tests for [`peri_cfd::porous_species`].

mod common;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::PrimVar;
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

/// Advance a 1-D steady ADR problem with explicit SSP-RK3 until the L_inf RHS residual drops below `tol`.
fn march_to_steady_state(
    mesh: &UniformMesh,
    state: &mut PorousSpeciesState,
    por: &mut PorosityField,
    cfg: &PorousSpeciesConfig,
    tol: f64,
    max_steps: usize,
) -> usize {
    let dt_cfl = species_cfl_dt(
        mesh,
        state,
        por,
        cfg,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    let dt = dt_cfl * 0.9;
    let [ni, nj, nk] = mesh.dims();
    let ng = mesh.n_ghost();
    let nc = state.n_cells();

    for step in 1..=max_steps {
        step_porous_species_rk3(
            mesh,
            state,
            por,
            cfg,
            dt,
            false,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        if step % 50 == 0 || step == max_steps {
            let mut max_rhs = 0.0f64;
            for k in 0..nk {
                for j in 0..nj {
                    for i in 0..ni {
                        let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                        for s in 0..state.n_species() {
                            max_rhs = max_rhs.max(state.rhs[s * nc + c].abs());
                        }
                    }
                }
            }
            if max_rhs < tol {
                return step;
            }
        }
    }
    max_steps
}

fn solve_1d_adr_case(
    nx: usize,
    length: f64,
    peclet: f64,
    phi_thiele: f64,
    advection: SpeciesAdvectionScheme,
) -> (f64, f64, f64, f64) {
    let d_eff = 1.0;
    let rho = 1.0;
    let eps = 0.8;
    let u_d = peclet * d_eff / length;
    let k_rate = (phi_thiele / length).powi(2) * d_eff;
    let y0 = 0.25;

    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 0.1, 0.1],
        ng: 2,
        ..Default::default()
    });
    let nc = mesh.n_cells_total();
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| eps);

    let species = vec![
        SpeciesProperties::constant_diffusivity("O2", 0.032, d_eff),
        SpeciesProperties::constant_diffusivity("CO2", 0.044, d_eff),
        SpeciesProperties::constant_diffusivity("N2", 0.028, d_eff),
    ];
    let cfg = PorousSpeciesConfig::new(species, vec![0.0, 0.25, 0.75])
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_advection(advection)
        .with_boundary(
            BoundarySide::XLo,
            SpeciesBoundaryCondition::Dirichlet(vec![y0, 0.0, 1.0 - y0]),
        )
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(FirstOrderHeterogeneousReaction::constant_rate(0, 1, k_rate))
        .with_solid_evolution(1500.0, false);

    let mut state = PorousSpeciesState::new(3, nc);
    state.init_uniform(&por, rho, [u_d, 0.0, 0.0], 300.0, 101_325.0, &[0.0, 0.25, 0.75]);

    // Seed near-analytical initial condition so steady-state convergence is fast even on N=256.
    let ng = mesh.n_ghost();
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let x = mesh.cell_centroid(c)[0];
        let y_ox = analytical_adr_profile(x, length, peclet, phi_thiele, y0) * 0.9;
        let y_n2 = 1.0 - y0;
        let y_co2 = (y0 - y_ox).max(0.0);
        state.y[c] = y_ox;
        state.y[nc + c] = y_co2;
        state.y[2 * nc + c] = y_n2;
        state.rho_eps_y[c] = eps * rho * y_ox;
        state.rho_eps_y[nc + c] = eps * rho * y_co2;
        state.rho_eps_y[2 * nc + c] = eps * rho * y_n2;
    }

    march_to_steady_state(&mesh, &mut state, &mut por, &cfg, 1e-11, 200_000);

    let mut sum_sq = 0.0;
    let mut l_inf = 0.0f64;
    let mut xs = Vec::with_capacity(nx);
    let mut ys = Vec::with_capacity(nx);
    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let x = mesh.cell_centroid(c)[0];
        let y_num = state.y_at(0, c);
        let y_ex = if peclet == 0.0 {
            analytical_thiele_profile(x, length, phi_thiele, y0)
        } else {
            analytical_adr_profile(x, length, peclet, phi_thiele, y0)
        };
        let err = (y_num - y_ex).abs();
        sum_sq += err * err;
        l_inf = l_inf.max(err);
        xs.push(x);
        ys.push(y_num);
    }
    let l2 = (sum_sq / nx as f64).sqrt();
    let max_sum_err = state.max_mass_fraction_sum_error(&mesh);

    // Extract dimensionless inverse penetration depth L / l_ox from log-decay at dyadic stations
    // x1 = 1/32 L and x2 = 3/32 L (exact face midpoints on power-of-two grids, minimizing finite-domain reflection).
    let interp_y = |x_target: f64| -> f64 {
        let idx = xs
            .partition_point(|&x| x < x_target)
            .clamp(1, xs.len() - 1);
        let t = (x_target - xs[idx - 1]) / (xs[idx] - xs[idx - 1]);
        ys[idx - 1] * (1.0 - t) + ys[idx] * t
    };
    let x1 = 0.03125 * length;
    let x2 = 0.09375 * length;
    let l_over_lox = -(interp_y(x2) / interp_y(x1)).ln() / ((x2 - x1) / length);

    (l2, l_inf, l_over_lox, max_sum_err)
}

#[test]
fn thiele_pure_diffusion_regimes_i_ii_iii_second_order() {
    let _mpi = mpi_test_guard();
    // Regime I (Phi=0.25), Regime II (Phi=1.5), Regime III (Phi=8.0) at Pe = 0.
    let regimes = [
        ("Regime I", 0.25, [16usize, 32, 64]),
        ("Regime II", 1.5, [16usize, 32, 64]),
        ("Regime III", 8.0, [32usize, 64, 128]),
    ];

    for (label, phi_thiele, grids) in regimes {
        let mut l2_errs = Vec::new();
        let mut linf_errs = Vec::new();
        for &nx in &grids {
            let (l2, linf, _, sum_err) = solve_1d_adr_case(
                nx,
                1.0,
                0.0,
                phi_thiele,
                SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada),
            );
            assert!(
                sum_err < 1e-14,
                "{label} N={nx}: sum(Y_s) error {sum_err:.3e}"
            );
            l2_errs.push(l2);
            linf_errs.push(linf);
        }

        let order_l2 = (l2_errs[1] / l2_errs[2]).log2();
        let order_linf = (linf_errs[1] / linf_errs[2]).log2();
        assert!(
            order_l2 > 1.90,
            "{label} (Phi={phi_thiele}): expected 2nd-order L2 convergence, got {order_l2:.3} (errs={l2_errs:?})"
        );
        assert!(
            order_linf > 1.90,
            "{label} (Phi={phi_thiele}): expected 2nd-order Linf convergence, got {order_linf:.3} (errs={linf_errs:?})"
        );
    }
}

/// Species fluxes out of a single cell of size 1 through a side with the fractions `side`, for a gas
/// flux `m` out of it and the diffusivities `d`. The conductance across the half cell is `2 d`.
fn flux_out(m: f64, d: [f64; 3], cell: [f64; 3], side: [f64; 3], high: bool, correct: bool) -> [f64; 3] {
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 1,
        ny: 1,
        nz: 1,
        bounds_lo: [0.0; 3],
        bounds_hi: [1.0; 3],
        ng: 2,
        ..Default::default()
    });
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| 0.8);
    let species = d.map(|d| SpeciesProperties::constant_diffusivity("X", 0.03, d)).to_vec();
    let mut cfg = PorousSpeciesConfig::new(species, cell.to_vec())
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_solid_evolution(1500.0, false);
    cfg.boundaries.fill(SpeciesBoundaryCondition::Impermeable);
    let open = if high { BoundarySide::XHi } else { BoundarySide::XLo };
    cfg = cfg.with_boundary(open, SpeciesBoundaryCondition::Dirichlet(side.to_vec()));
    cfg.diffusive_mass_correction = correct;
    let n = mesh.n_cells_total();
    let mut state = PorousSpeciesState::new(3, n);
    let u = if high { m } else { -m };
    state.init_uniform(&por, 1.0, [u, 0.0, 0.0], 300.0, 101_325.0, &cell);
    assemble_porous_species_rhs(
        &mesh,
        &mut state,
        &mut por,
        &cfg,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    let c = mesh.idx_raw(2, 2, 2);
    [0, 1, 2].map(|s| -state.rhs[s * n + c])
}

/// The flux through a side with fixed fractions follows the gas flux without a jump, adds up to it, and
/// takes out no species that the cell does not have.
#[test]
fn flux_at_a_side_with_fixed_fractions() {
    let _mpi = mpi_test_guard();
    for d in [[1.0, 0.25, 0.5], [0.05, 2.0, 0.4], [0.5; 3]] {
        for (cell, side) in [
            ([0.1, 0.6, 0.3], [0.5, 0.2, 0.3]),
            ([0.0, 0.7, 0.3], [0.5, 0.2, 0.3]),
            ([0.3, 0.7, 0.0], [0.2, 0.0, 0.8]),
            // The slow species is not in the cell, and a fast one enters.
            ([0.3, 0.0, 0.7], [0.6, 0.2, 0.2]),
        ] {
            for high in [false, true] {
                let flux = |m: f64| flux_out(m, d, cell, side, high, true);
                let step = 1e-3;
                for n in 0..6000 {
                    let m = n as f64 * step;
                    let (a, b) = (flux(m), flux(m + step));
                    let name = format!("m {m}, d {d:?}, cell {cell:?}, high {high}: {a:?}");
                    assert!((a.iter().sum::<f64>() - m).abs() < 1e-13 * (1.0 + m), "{name}");
                    for s in 0..3 {
                        // No species changes faster than a few times the gas flux itself.
                        assert!((b[s] - a[s]).abs() < 20.0 * step, "{name}, then {b:?}");
                        assert!(cell[s] > 0.0 || a[s] < 1e-14, "{name}");
                    }
                }
                // A fast outflow has the fractions of the cell.
                let fast = flux(100.0);
                assert!((0..3).all(|s| (fast[s] - 100.0 * cell[s]).abs() < 1e-11), "{fast:?}");
            }
        }
    }
    // At rest, into the cell, and slowly out of it, diffusion holds the fixed fractions.
    for (m, correct) in [(0.0, true), (-3.0, true), (0.4, true), (0.4, false)] {
        let (d, cell, side) = ([1.0, 0.6, 0.8], [0.1, 0.6, 0.3], [0.5, 0.2, 0.3]);
        let raw = [0, 1, 2].map(|s| m * side[s] + 2.0 * d[s] * (cell[s] - side[s]));
        let rest = if correct { m - raw.iter().sum::<f64>() } else { 0.0 };
        let flux = flux_out(m, d, cell, side, true, correct);
        for s in 0..3 {
            let expected = raw[s] + rest * side[s];
            assert!((flux[s] - expected).abs() < 1e-14, "m {m}: {flux:?}, {s}: {expected}");
        }
    }
}

/// A slow outflow keeps the accuracy of a layer that diffusion holds at the side.
#[test]
fn slow_outflow_resolves_the_layer_at_the_side() {
    let _mpi = mpi_test_guard();
    let muscl = SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada);
    let (l2, ..) = solve_1d_adr_case(64, 1.0, -10.0, 4.0, muscl);
    assert!(l2 < 2.2e-4, "{l2:.2e}");
}

#[test]
fn nonzero_peclet_adr_inward_and_outward_second_order_and_penetration_depth() {
    let _mpi = mpi_test_guard();
    // Inward percolation (Pe = +8, +25) and outward blowing (Pe = -3, -10) with Phi = 6.0.
    let phi_thiele = 6.0;
    let peclets = [8.0, 25.0, -3.0, -10.0];
    let grids = [32usize, 64, 128];

    for &pe in &peclets {
        let exact_inv_lox = analytical_adr_inverse_penetration_depth(pe, phi_thiele);
        let mut l2_errs = Vec::new();
        let mut linf_errs = Vec::new();
        let mut lox_errs = Vec::new();

        for &nx in &grids {
            let (l2, linf, l_over_lox, sum_err) = solve_1d_adr_case(
                nx,
                1.0,
                pe,
                phi_thiele,
                SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada),
            );
            assert!(sum_err < 1e-14, "Pe={pe} N={nx}: sum(Y_s) error {sum_err:.3e}");
            l2_errs.push(l2);
            linf_errs.push(linf);
            lox_errs.push((l_over_lox - exact_inv_lox).abs() / exact_inv_lox);
        }

        let order_l2 = (l2_errs[1] / l2_errs[2]).log2();
        let order_linf = (linf_errs[1] / linf_errs[2]).log2();
        let order_lox = (lox_errs[1] / lox_errs[2]).log2();

        assert!(
            order_l2 > 1.85,
            "Pe={pe}: expected 2nd-order L2 convergence, got {order_l2:.3} (errs={l2_errs:?})"
        );
        assert!(
            order_linf > 1.85,
            "Pe={pe}: expected 2nd-order Linf convergence, got {order_linf:.3} (errs={linf_errs:?})"
        );
        assert!(
            order_lox > 1.85,
            "Pe={pe}: expected 2nd-order penetration-depth convergence, got {order_lox:.3} (rel_errs={lox_errs:?})"
        );
        assert!(
            lox_errs[2] < 5e-3,
            "Pe={pe}: finest-grid penetration depth relative error {:.3e} too large",
            lox_errs[2]
        );
    }
}

#[test]
fn bosanquet_diffusivity_limits_and_multi_species_eight_species_conservation() {
    let _mpi = mpi_test_guard();
    // 8-species gas mixture with distinct molar masses and Bosanquet diffusivity.
    let species = vec![
        SpeciesProperties::new("N2", 0.028013, 2.0e-5, 300.0, 101_325.0),
        SpeciesProperties::new("O2", 0.031999, 1.9e-5, 300.0, 101_325.0),
        SpeciesProperties::new("O", 0.015999, 3.2e-5, 300.0, 101_325.0),
        SpeciesProperties::new("N", 0.014007, 3.4e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO", 0.028010, 2.1e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO2", 0.044010, 1.6e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CN", 0.026018, 2.2e-5, 300.0, 101_325.0),
        SpeciesProperties::new("C3", 0.036033, 1.7e-5, 300.0, 101_325.0),
    ];

    // Verify Bosanquet limiting behavior.
    let eps = 0.75;
    let temp = 1200.0;
    let pres = 10_000.0;
    let d_ab = species[2].binary_diffusivity(temp, pres);
    let d_inf = bosanquet_effective_diffusivity(
        &species[2],
        eps,
        temp,
        pres,
        PorousDiffusivityModel::Bosanquet {
            pore_diameter: f64::INFINITY,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        },
    );
    assert!((d_inf - eps.powf(1.5) * d_ab).abs() / d_inf < 1e-14);

    let d_p = 1e-5;
    let d_k_o = species[2].knudsen_diffusivity(d_p, temp);
    let d_k_co2 = species[5].knudsen_diffusivity(d_p, temp);
    // Lighter O diffuses faster than CO2 in Knudsen regime as sqrt(M_CO2 / M_O).
    let expected_ratio = (species[5].molar_mass / species[2].molar_mass).sqrt();
    assert!(((d_k_o / d_k_co2) - expected_ratio).abs() / expected_ratio < 1e-14);

    let d_bos = bosanquet_effective_diffusivity(
        &species[2],
        eps,
        temp,
        pres,
        PorousDiffusivityModel::Bosanquet {
            pore_diameter: d_p,
            tortuosity: TortuosityModel::Constant(1.5),
        },
    );
    let expected_bos = (eps / 1.5) * (d_ab * d_k_o) / (d_ab + d_k_o);
    assert!((d_bos - expected_bos).abs() / expected_bos < 1e-14);

    // Closed-box 8-species heterogeneous reaction verifying machine-precision solid + gas mass conservation.
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 16,
        ny: 1,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.01, 0.01],
        ng: 2,
        ..Default::default()
    });
    let nc = mesh.n_cells_total();
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |p| 0.70 + 0.15 * (p[0] / 0.04));

    let rxn = MultiStepHeterogeneousReaction {
        steps: vec![
            // C(s) + O2 -> CO2 (alpha = 12/32 = 0.375)
            HeterogeneousReactionStep {
                reactant_idx: 1,
                products: vec![(5, 1.0)],
                pre_exponential: 4.0,
                temp_exponent: 0.0,
                activation_energy: 25_000.0,
                solid_mass_ratio: 0.375,
                phi_ref: 0.25,
                phi_power: 1.0,
                heat_of_reaction: 3.28e7,
            },
            // C(s) + O -> CO (alpha = 12/16 = 0.75)
            HeterogeneousReactionStep {
                reactant_idx: 2,
                products: vec![(4, 1.0)],
                pre_exponential: 8.0,
                temp_exponent: 0.0,
                activation_energy: 15_000.0,
                solid_mass_ratio: 0.75,
                phi_ref: 0.25,
                phi_power: 1.0,
                heat_of_reaction: 9.2e6,
            },
            // C(s) + N -> CN (alpha = 12/14)
            HeterogeneousReactionStep {
                reactant_idx: 3,
                products: vec![(6, 1.0)],
                pre_exponential: 2.0,
                temp_exponent: 0.0,
                activation_energy: 20_000.0,
                solid_mass_ratio: 12.0 / 14.0,
                phi_ref: 0.25,
                phi_power: 1.0,
                heat_of_reaction: 5.0e6,
            },
        ],
    };

    let y_init = vec![0.50, 0.20, 0.10, 0.05, 0.05, 0.05, 0.03, 0.02];
    let rho_solid = 1600.0;
    let cfg = PorousSpeciesConfig::new(species, y_init.clone())
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 2e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(rxn)
        .with_solid_evolution(rho_solid, true);

    let mut state = PorousSpeciesState::new(8, nc);
    state.init_uniform(&por, 0.25, [0.0, 0.0, 0.0], 1400.0, 15_000.0, &y_init);

    // Impose a non-uniform initial O2 / N2 spatial gradient to exercise multi-species Bosanquet diffusion + Hirschfelder-Curtiss correction.
    let ng = mesh.n_ghost();
    for i in 0..16 {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let shift = 0.08 * (i as f64 / 15.0 - 0.5);
        let eps_c = por.eps[c];
        let mut y_cell = y_init.clone();
        y_cell[0] -= shift;
        y_cell[1] += shift;
        for s in 0..8 {
            state.y[s * nc + c] = y_cell[s];
            state.rho_eps_y[s * nc + c] = eps_c * state.rho[c] * y_cell[s];
        }
    }

    let m_gas_0 = state.owned_total_gas_mass(&mesh);
    let m_solid_0 = PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let m_tot_0 = m_gas_0 + m_solid_0;
    let m_n2_0 = state.owned_species_masses(&mesh)[0];
    let m_c3_0 = state.owned_species_masses(&mesh)[7];

    let dt = 0.5 * species_cfl_dt(
        &mesh,
        &state,
        &por,
        &cfg,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    for _ in 0..40 {
        step_porous_species_rk3(
            &mesh,
            &mut state,
            &mut por,
            &cfg,
            dt,
            true,
            #[cfg(feature = "mpi-routing")]
            None,
        );
    }

    let m_gas_1 = state.owned_total_gas_mass(&mesh);
    let m_solid_1 = PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let m_tot_1 = m_gas_1 + m_solid_1;
    let m_n2_1 = state.owned_species_masses(&mesh)[0];
    let m_c3_1 = state.owned_species_masses(&mesh)[7];

    assert!(m_solid_1 < m_solid_0, "solid mass must decrease under heterogeneous consumption");
    assert!(m_gas_1 > m_gas_0, "gas mass must increase by solid consumed");
    let rel_tot_err = (m_tot_1 - m_tot_0).abs() / m_tot_0;
    assert!(
        rel_tot_err < 1e-13,
        "total (solid + gas) mass conservation failed: rel_err={rel_tot_err:.3e}"
    );
    assert!(
        (m_n2_1 - m_n2_0).abs() / m_n2_0 < 1e-13,
        "inert N2 mass not conserved to machine precision"
    );
    assert!(
        (m_c3_1 - m_c3_0).abs() / m_c3_0 < 1e-13,
        "inert C3 mass not conserved to machine precision"
    );
    assert!(state.max_mass_fraction_sum_error(&mesh) < 1e-14);
    assert!(
        state.q_chem[mesh.idx_raw(ng, ng, ng)] > 0.0,
        "exothermic reaction must produce positive q_chem"
    );
}

#[test]
fn coupled_two_way_porosity_permeability_darcy_feedback() {
    let _mpi = mpi_test_guard();
    // 1-D porous slab with fixed pressure drop, Kozeny-Carman K(phi), and smooth solid consumption.
    let nx = 24;
    let length = 0.02;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 0.005, 0.005],
        ng: 2,
        ..Default::default()
    });
    let nc = mesh.n_cells_total();
    let ng = mesh.n_ghost();
    let phi_0 = 0.35;
    let eps_0 = 1.0 - phi_0;
    let rho_solid = 50.0;
    let delta_p = 500.0;
    let viscosity = 3.0e-5;
    let perm_law = PermeabilityLaw::KozenyCarman {
        k_ref: 1.0e-10,
        eps_ref: eps_0,
        forchheimer_ref: 1.0e3,
    };

    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| eps_0);

    let species = vec![
        SpeciesProperties::new("O2", 0.032, 2.0e-5, 300.0, 101_325.0),
        SpeciesProperties::new("CO", 0.028, 2.1e-5, 300.0, 101_325.0),
        SpeciesProperties::new("N2", 0.028, 2.0e-5, 300.0, 101_325.0),
    ];
    let rxn = FirstOrderHeterogeneousReaction::solid_consuming(
        0,
        1,
        2500.0,
        0.0,
        0.75,
        phi_0,
        1.0,
        9.2e6,
    );

    let cfg = PorousSpeciesConfig::new(species, vec![0.20, 0.0, 0.80])
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 5e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_boundary(
            BoundarySide::XLo,
            SpeciesBoundaryCondition::Dirichlet(vec![0.25, 0.0, 0.75]),
        )
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(rxn)
        .with_solid_evolution(rho_solid, true);

    let mut state = PorousSpeciesState::new(3, nc);
    state.init_uniform(&por, 0.5, [0.0; 3], 1000.0, 50_000.0, &[0.20, 0.0, 0.80]);

    let mut u_prev = update_1d_darcy_forchheimer_velocity(
        &mesh,
        &mut state,
        &por,
        delta_p,
        viscosity,
        &perm_law,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    let u_init = u_prev;
    let k_init = 1.0 / perm_law.inv_k_and_beta_f(eps_0).0;

    // Verify local Darcy-Forchheimer closed-form solver residual.
    let grad_p = [-delta_p / length, 0.0, 0.0];
    let u_loc = darcy_forchheimer_superficial_velocity(grad_p, eps_0, 0.5, viscosity, &perm_law);
    let (inv_k, bf) = perm_law.inv_k_and_beta_f(eps_0);
    let lhs = viscosity * inv_k * u_loc[0] + 0.5 * bf * u_loc[0].abs() * u_loc[0];
    assert!((lhs - delta_p / length).abs() / (delta_p / length) < 1e-13);

    // Step with coupled two-way feedback: phi decreases -> K(phi) increases -> u_D increases smoothly.
    let mut k_prev = k_init;
    for _ in 0..200 {
        let dt = 0.4 * species_cfl_dt(
            &mesh,
            &state,
            &por,
            &cfg,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        step_porous_species_rk3(
            &mesh,
            &mut state,
            &mut por,
            &cfg,
            dt,
            true,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        let u_now = update_1d_darcy_forchheimer_velocity(
            &mesh,
            &mut state,
            &por,
            delta_p,
            viscosity,
            &perm_law,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        let k_mean: f64 = (0..nx)
            .map(|i| 1.0 / perm_law.inv_k_and_beta_f(por.eps[mesh.idx_raw(i + ng, ng, ng)]).0)
            .sum::<f64>()
            / nx as f64;
        assert!(
            k_mean > k_prev,
            "mean permeability must strictly increase as solid is consumed: {k_mean} <= {k_prev}"
        );
        assert!(
            u_now > u_prev,
            "Darcy-Forchheimer u_D must strictly increase as K(phi) increases: {u_now} <= {u_prev}"
        );
        k_prev = k_mean;
        u_prev = u_now;
    }

    assert!(u_prev > u_init * 1.001, "u_D must show measurable two-way increase");
    assert!(state.max_mass_fraction_sum_error(&mesh) < 1e-14);

    // Check smooth volumetric ablation profile: phi(x) is monotonically increasing from inlet to outlet.
    let phi_first = por.phi[mesh.idx_raw(ng, ng, ng)];
    let phi_last = por.phi[mesh.idx_raw(ng + nx - 1, ng, ng)];
    assert!(phi_first < phi_0 && phi_last < phi_0, "volumetric reaction must consume solid throughout");
    assert!(phi_first < phi_last, "consumption should be highest near oxidizer inlet");

    // Closed-loop periodic two-way Darcy-Forchheimer feedback verifying exact (< 1e-12) solid+gas mass conservation.
    let mesh_p = UniformMesh::from_config_periodic(
        &UniformMeshConfig {
            nx: 16,
            ny: 1,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [length, 0.005, 0.005],
            ng: 2,
            ..Default::default()
        },
        field_core::HaloTopology::FaceOnly,
        field_core::HaloPeriodicity::only(0),
    );
    let mut por_p = PorosityField::default();
    por_p.set_prescribed(&mesh_p, |p| 0.65 + 0.05 * (std::f64::consts::TAU * p[0] / length).sin());
    let cfg_p = PorousSpeciesConfig::new(
        vec![
            SpeciesProperties::new("O2", 0.032, 2.0e-5, 300.0, 101_325.0),
            SpeciesProperties::new("CO", 0.028, 2.1e-5, 300.0, 101_325.0),
            SpeciesProperties::new("N2", 0.028, 2.0e-5, 300.0, 101_325.0),
        ],
        vec![0.30, 0.0, 0.70],
    )
    .with_diffusivity(PorousDiffusivityModel::Bosanquet {
        pore_diameter: 5e-5,
        tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
    })
    .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Periodic)
    .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::Periodic)
    .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
    .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
    .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
    .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
    .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
        0, 1, 2000.0, 0.0, 0.75, 0.35, 1.0, 9.2e6,
    ))
    .with_solid_evolution(rho_solid, true);

    let mut state_p = PorousSpeciesState::new(3, mesh_p.n_cells_total());
    state_p.init_uniform(&por_p, 0.5, [0.0; 3], 1000.0, 50_000.0, &[0.30, 0.0, 0.70]);
    let m_tot_0 = state_p.owned_total_gas_mass(&mesh_p)
        + PorousSpeciesState::owned_total_solid_mass(&mesh_p, &por_p, rho_solid);
    let mut u_p_prev = update_1d_darcy_forchheimer_velocity(
        &mesh_p,
        &mut state_p,
        &por_p,
        delta_p,
        viscosity,
        &perm_law,
        #[cfg(feature = "mpi-routing")]
        None,
    );
    for _ in 0..50 {
        let dt = 0.4 * species_cfl_dt(
            &mesh_p,
            &state_p,
            &por_p,
            &cfg_p,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        step_porous_species_rk3(
            &mesh_p,
            &mut state_p,
            &mut por_p,
            &cfg_p,
            dt,
            true,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        let u_p_now = update_1d_darcy_forchheimer_velocity(
            &mesh_p,
            &mut state_p,
            &por_p,
            delta_p,
            viscosity,
            &perm_law,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        assert!(u_p_now > u_p_prev, "periodic coupled u_D must increase monotonically");
        u_p_prev = u_p_now;
    }
    let m_tot_1 = state_p.owned_total_gas_mass(&mesh_p)
        + PorousSpeciesState::owned_total_solid_mass(&mesh_p, &por_p, rho_solid);
    let rel_mass_err = (m_tot_1 - m_tot_0).abs() / m_tot_0;
    assert!(
        rel_mass_err < 1e-12,
        "coupled two-way Darcy-Forchheimer solid+gas mass conservation failed: rel_err={rel_mass_err:.3e}"
    );
    assert!(state_p.max_mass_fraction_sum_error(&mesh_p) < 1e-14);
}

/// Gas at 1 kg/m³ and 5 m/s in a porosity of 0.75; the species limit is on if the gas state is added first.
fn species_app(gas_first: bool) -> App {
    let mesh_cfg = UniformMeshConfig {
        nx: 8,
        ny: 2,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.08, 0.02, 0.01],
        ng: 2,
        ..Default::default()
    };
    let gas = IdealGas::air();
    let species = vec![
        SpeciesProperties::constant_diffusivity("O2", 0.032, 1e-4),
        SpeciesProperties::constant_diffusivity("CO2", 0.044, 1e-4),
        SpeciesProperties::constant_diffusivity("N2", 0.028, 1e-4),
    ];
    let sp_cfg = PorousSpeciesConfig::new(species, vec![0.20, 0.0, 0.80])
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_boundary(BoundarySide::XLo, SpeciesBoundaryCondition::Periodic)
        .with_boundary(BoundarySide::XHi, SpeciesBoundaryCondition::Periodic)
        .with_boundary(BoundarySide::YLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::YHi, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZLo, SpeciesBoundaryCondition::Impermeable)
        .with_boundary(BoundarySide::ZHi, SpeciesBoundaryCondition::Impermeable)
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            0, 1, 5.0, 0.0, 0.375, 0.25, 1.0, 1.0e7,
        ))
        .with_solid_evolution(1500.0, true);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut app = App::new();
    let u_intr = gas.prim_to_cons(&PrimVar::new(1.0, 5.0, 0.0, 0.0, 101_325.0, 300.0));
    app.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(IdealGasPlugin);
    let species = PorousSpeciesPlugin::<UniformMesh>::new(sp_cfg).with_cfl(gas_first);
    let gas = CfdStatePlugin::new(move |_| u_intr * 0.75);
    if gas_first {
        app.add_plugins(gas).add_plugins(species);
    } else {
        app.add_plugins(species).add_plugins(gas);
    }
    app
        .add_plugins(PorosityPlugin::prescribed(|_| 0.75))
        .add_plugins(VolumeAveragedBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Hllc))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: None,
            viscous: false,
        }));
    app
}

#[test]
fn porous_species_plugin_couples_to_cfd_app() {
    let _mpi = mpi_test_guard();
    let mut app = species_app(true);
    app.prepare();
    for _ in 0..5 {
        app.run();
    }

    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let sp_state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let por = reg.expect::<PorosityField>("por");
    let c0 = mesh.idx_raw(mesh.n_ghost(), mesh.n_ghost(), mesh.n_ghost());
    assert!(sp_state.max_mass_fraction_sum_error(&*mesh) < 1e-14);
    assert!(por.phi[c0] < 0.25, "solid fraction should decrease under plugin stepping");
    assert!(
        (sp_state.u_darcy[c0][0] - 0.75 * 5.0).abs() < 0.1,
        "u_darcy should track eps * u_g from CfdState"
    );
}

/// The species set-up reads the gas state after it is filled.
#[test]
fn species_start_from_the_gas_state() {
    let _mpi = mpi_test_guard();
    let mut app = species_app(true);
    app.prepare();
    let mass = |app: &App| {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
        state.owned_total_gas_mass(&*mesh)
    };
    {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let state = app.get_resource_ref::<PorousSpeciesState>().unwrap();
        let nc = mesh.n_cells_total();
        let c = mesh.idx_raw(mesh.n_ghost(), mesh.n_ghost(), mesh.n_ghost());
        // The pressure and density fix the temperature.
        let t = 101_325.0 / IdealGas::air().r_gas;
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
        assert!(near(state.rho[c], 1.0), "rho = {}", state.rho[c]);
        assert!(near(state.u_darcy[c][0], 0.75 * 5.0), "u = {:?}", state.u_darcy[c]);
        assert!(near(state.temp[c] / t, 1.0), "T = {}", state.temp[c]);
        assert!(near(state.pressure[c] / 101_325.0, 1.0), "p = {}", state.pressure[c]);
        for (s, y) in [0.20, 0.0, 0.80].into_iter().enumerate() {
            let mass = state.rho_eps_y[s * nc + c];
            assert!(near(mass, 0.75 * y), "species {s}: {mass}");
        }
    }
    let start = mass(&app);
    app.run();
    assert!((mass(&app) / start - 1.0).abs() < 1e-3, "{start} -> {}", mass(&app));
}

/// Without the limit an empty gas state would go unnoticed.
#[test]
#[should_panic(expected = "no gas at the start")]
fn species_set_up_before_the_gas_state_is_refused() {
    let _mpi = mpi_test_guard();
    species_app(false).prepare();
}

#[test]
#[should_panic(expected = "stoichiometry violation")]
fn non_stoichiometric_reaction_law_is_rejected() {
    let _mpi = mpi_test_guard();
    struct BrokenReaction;
    impl HeterogeneousReactionLaw for BrokenReaction {
        fn evaluate(&self, _input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
            omega_species[0] = -1.0;
            omega_species[1] = 2.0; // sum = +1.0 != omega_solid = 0.0
            ReactionRates {
                omega_solid: 0.0,
                q_chem: 0.0,
            }
        }
    }

    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx: 4,
        ny: 1,
        nz: 1,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.01, 0.01],
        ng: 1,
        ..Default::default()
    });
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |_| 0.8);
    let species = vec![
        SpeciesProperties::constant_diffusivity("A", 0.032, 1e-4),
        SpeciesProperties::constant_diffusivity("B", 0.032, 1e-4),
    ];
    let cfg = PorousSpeciesConfig::new(species, vec![0.5, 0.5]).with_reaction(BrokenReaction);
    let mut state = PorousSpeciesState::new(2, mesh.n_cells_total());
    state.init_uniform(&por, 1.0, [0.0; 3], 300.0, 101_325.0, &[0.5, 0.5]);
    assemble_porous_species_rhs(
        &mesh,
        &mut state,
        &mut por,
        &cfg,
        #[cfg(feature = "mpi-routing")]
        None,
    );
}
