//! Serial verification tests for [`peri_cfd::reacting_multispecies`]:
//! mixture EOS/transport coupling, free-gas and porous homogeneous dissociation/afterburning,
//! 1-D reacting shock dissociation + porous heterogeneous oxidation, exact elemental mass
//! conservation (`< 1e-12`), energy closure, and `App` plugin integration.

mod common;

use std::sync::Arc;

use cfd_eos::{HomogeneousReactionNetwork, MultiSpeciesMixtureEos, M_ATOM_C, M_ATOM_O};
use cfd_solver::{CfdStatePlugin, SolverState};
use cfd_state::{CfdState, ConsVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, CommPlugin, FieldRegistry, FieldRegistryPlugin, FvMesh, HaloPeriodicity,
    StructuredMesh, UniformMesh, UniformMeshConfig, UniformMeshPlugin,
};
use grass_app::prelude::*;
use peri_cfd::prelude::*;

fn make_cfd(nc: usize) -> CfdState {
    CfdState {
        u: vec![ConsVar::ZERO; nc],
        u0: vec![ConsVar::ZERO; nc],
        rhs: vec![ConsVar::ZERO; nc],
    }
}

fn make_1d_mesh(nx: usize, length: f64) -> UniformMesh {
    let cfg = UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, 0.01, 0.01],
        ..Default::default()
    };
    UniformMesh::from_config_periodic(
        &cfg,
        field_core::HaloTopology::FaceOnly,
        HaloPeriodicity::on([false, false, false]),
    )
}

#[test]
fn mixture_eos_and_transport_depend_on_local_species() {
    let _mpi = mpi_test_guard();
    let eos = Arc::new(MultiSpeciesMixtureEos::air_carbon_9_species());
    let coupling = ReactingMultiSpeciesCoupling::new(Arc::clone(&eos));
    let mesh = make_1d_mesh(4, 0.04);
    let nc = mesh.n_cells_total();
    let ns = eos.num_species();

    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |p| if p[0] < 0.02 { 1.0 } else { 0.7 });

    let mut cfd = make_cfd(nc);
    let mut sp_state = PorousSpeciesState::new(ns, nc);
    let mut thermo = MixtureThermodynamicState::new(ns, nc);

    // Cell compositions: pure N2/O2 air, dissociated O-rich air, CO2-rich gas, CO-rich gas.
    let compositions: Vec<([f64; 9], f64)> = vec![
        ([0.77, 0.23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 600.0),
        ([0.77, 0.03, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0], 3500.0),
        ([0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 0.0, 0.0], 1500.0),
        ([0.50, 0.10, 0.0, 0.0, 0.0, 0.40, 0.0, 0.0, 0.0], 2200.0),
    ];

    let ng = mesh.n_ghost();
    for (i, (y, t)) in compositions.iter().enumerate() {
        let c = mesh.idx_raw(i + ng, ng, ng);
        init_reacting_cell(&mut cfd, &mut sp_state, &por, &eos, c, 0.25, [100.0, 0.0, 0.0], *t, y);
    }
    thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

    for (i, (y, t)) in compositions.iter().enumerate() {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let r_ref = eos.r_mix(y);
        let g_ref = eos.gamma(y, *t);
        let (mu_ref, k_ref) = eos.wilke_transport(y, *t);
        assert!((thermo.r_mix[c] - r_ref).abs() / r_ref < 1e-13);
        assert!((thermo.gamma[c] - g_ref).abs() / g_ref < 1e-12);
        assert!((thermo.mu[c] - mu_ref).abs() / mu_ref < 1e-12);
        assert!((thermo.k_thermal[c] - k_ref).abs() / k_ref < 1e-12);
        assert!((thermo.temperature[c] - *t).abs() / *t < 1e-12);
    }

    // Dissociated O-rich cell has strictly higher R(Y) than undissociated air; CO2-rich has lower R(Y).
    let c0 = mesh.idx_raw(ng, ng, ng);
    let c1 = mesh.idx_raw(1 + ng, ng, ng);
    let c2 = mesh.idx_raw(2 + ng, ng, ng);
    assert!(thermo.r_mix[c1] > thermo.r_mix[c0] * 1.05);
    assert!(thermo.r_mix[c2] < thermo.r_mix[c0] * 0.90);
    assert!(thermo.mu[c1] > thermo.mu[c0] * 2.0);
}

#[test]
fn well_balanced_freestream_preservation_across_porous_jump() {
    let _mpi = mpi_test_guard();
    let eos = Arc::new(MultiSpeciesMixtureEos::air_carbon_9_species());
    let y_inf = vec![0.70, 0.20, 0.0, 0.0, 0.0, 0.05, 0.05, 0.0, 0.0];
    let rho_inf = 0.4;
    let t_inf = 1100.0;
    let v_inf = [0.0, 0.0, 0.0];

    let mesh = make_1d_mesh(24, 0.24);
    let nc = mesh.n_cells_total();
    let ns = eos.num_species();

    for scheme in [MultiSpeciesRiemannFlux::Hllc, MultiSpeciesRiemannFlux::Rusanov] {
        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |p| {
            if p[0] >= 0.08 && p[0] <= 0.16 {
                0.65
            } else {
                1.0
            }
        });

        let sp_cfg = porous_species_config_from_eos(&eos, y_inf.clone(), 0.0, 300.0, 101_325.0)
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
            .with_solid_evolution(1500.0, false);

        let coupling = ReactingMultiSpeciesCoupling::new(Arc::clone(&eos))
            .with_riemann_flux(scheme)
            .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

        let mut cfd = make_cfd(nc);
        let mut sp_state = PorousSpeciesState::new(ns, nc);
        let mut thermo = MixtureThermodynamicState::new(ns, nc);
        for c in 0..nc {
            init_reacting_cell(&mut cfd, &mut sp_state, &por, &eos, c, rho_inf, v_inf, t_inf, &y_inf);
        }
        thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

        for _ in 0..15 {
            let dt = reacting_multispecies_cfl_dt(
                &mesh,
                &cfd,
                &sp_state,
                &por,
                &thermo,
                &sp_cfg,
                &coupling,
                #[cfg(feature = "mpi-routing")]
                None,
            );
            step_reacting_multispecies(
                &mesh,
                &mut cfd,
                &mut sp_state,
                &mut por,
                &mut thermo,
                &sp_cfg,
                &coupling,
                dt,
                #[cfg(feature = "mpi-routing")]
                None,
            );
        }

        let ng = mesh.n_ghost();
        let p_inf = eos.pressure(rho_inf, &y_inf, t_inf);
        for i in 0..24 {
            let c = mesh.idx_raw(i + ng, ng, ng);
            assert!(
                (thermo.pressure[c] - p_inf).abs() / p_inf < 1e-12,
                "scheme={scheme:?} cell {i} pressure drift"
            );
            assert!(
                (thermo.temperature[c] - t_inf).abs() / t_inf < 1e-12,
                "scheme={scheme:?} cell {i} temperature drift"
            );
            assert!(
                (sp_state.u_darcy[c][0]).abs() < 1e-11,
                "scheme={scheme:?} cell {i} spurious velocity"
            );
        }
    }
}

#[test]
fn homogeneous_dissociation_and_afterburning_in_free_and_porous_cells() {
    let _mpi = mpi_test_guard();
    // Part A: High-T O2 <-> 2O dissociation in both free-gas (phi=0) and porous (phi=0.35) cells.
    {
        let net = Arc::new(HomogeneousReactionNetwork::air_5_species_park());
        let eos = Arc::new(net.eos().clone());
        let y0 = vec![0.77, 0.23, 0.0, 0.0, 0.0]; // N2, O2, NO, N, O
        let mesh = make_1d_mesh(8, 0.08);
        let nc = mesh.n_cells_total();

        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |p| if p[0] < 0.04 { 1.0 } else { 0.65 });

        let sp_cfg = porous_species_config_from_eos(&eos, y0.clone(), 0.0, 300.0, 101_325.0)
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_solid_evolution(1500.0, false);

        let coupling = ReactingMultiSpeciesCoupling::with_network(net)
            .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

        let mut cfd = make_cfd(nc);
        let mut sp_state = PorousSpeciesState::new(5, nc);
        let mut thermo = MixtureThermodynamicState::new(5, nc);
        for c in 0..nc {
            init_reacting_cell(&mut cfd, &mut sp_state, &por, &eos, c, 0.15, [0.0; 3], 4200.0, &y0);
        }
        thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

        let elem0 = owned_elemental_gas_masses(&mesh, &sp_state, &eos);
        let e0 = owned_total_gas_energy(&mesh, &cfd);

        for _ in 0..10 {
            step_reacting_multispecies(
                &mesh,
                &mut cfd,
                &mut sp_state,
                &mut por,
                &mut thermo,
                &sp_cfg,
                &coupling,
                2.0e-6,
                #[cfg(feature = "mpi-routing")]
                None,
            );
        }

        let ng = mesh.n_ghost();
        let c_free = mesh.idx_raw(1 + ng, ng, ng);
        let c_porous = mesh.idx_raw(6 + ng, ng, ng);
        assert!(por.phi[c_free] == 0.0 && por.phi[c_porous] > 0.3);

        // Both free-gas and porous cells dissociate O2 -> 2O and cool endothermically.
        assert!(sp_state.y_at(4, c_free) > 0.01, "expected O dissociation in free gas");
        assert!(sp_state.y_at(4, c_porous) > 0.01, "expected O dissociation in porous cell");
        assert!(thermo.temperature[c_free] < 4100.0);
        assert!(thermo.temperature[c_porous] < 4100.0);
        assert!(thermo.r_mix[c_free] > eos.r_mix(&y0));
        assert!(thermo.r_mix[c_porous] > eos.r_mix(&y0));

        let elem1 = owned_elemental_gas_masses(&mesh, &sp_state, &eos);
        for (a, b) in elem0.iter().zip(elem1.iter()) {
            assert!((b - a).abs() / a.max(1e-30) < 1e-12, "elemental conservation failed");
        }
        let e1 = owned_total_gas_energy(&mesh, &cfd);
        assert!((e1 - e0).abs() / e0.abs().max(1.0) < 1e-13, "energy closure failed");
    }

    // Part B: Exothermic CO + 0.5 O2 -> CO2 afterburning in both free-gas and porous cells.
    {
        let net = Arc::new(HomogeneousReactionNetwork::air_carbon_9_species());
        let eos = Arc::new(net.eos().clone());
        // N2, O2, NO, N, O, CO, CO2, C, C3 (seeded with small O radical to initiate chain at 2200 K)
        let y0 = vec![0.60, 0.19, 0.0, 0.0, 0.01, 0.20, 0.0, 0.0, 0.0];
        let mesh = make_1d_mesh(8, 0.08);
        let nc = mesh.n_cells_total();

        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |p| if p[0] < 0.04 { 1.0 } else { 0.65 });

        let sp_cfg = porous_species_config_from_eos(&eos, y0.clone(), 0.0, 300.0, 101_325.0)
            .with_diffusivity(PorousDiffusivityModel::DirectReference)
            .with_solid_evolution(1500.0, false);

        let coupling = ReactingMultiSpeciesCoupling::with_network(net)
            .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
            .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

        let mut cfd = make_cfd(nc);
        let mut sp_state = PorousSpeciesState::new(9, nc);
        let mut thermo = MixtureThermodynamicState::new(9, nc);
        for c in 0..nc {
            init_reacting_cell(&mut cfd, &mut sp_state, &por, &eos, c, 0.4, [0.0; 3], 2200.0, &y0);
        }
        thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

        let elem0 = owned_elemental_gas_masses(&mesh, &sp_state, &eos);
        let e0 = owned_total_gas_energy(&mesh, &cfd);

        for _ in 0..10 {
            step_reacting_multispecies(
                &mesh,
                &mut cfd,
                &mut sp_state,
                &mut por,
                &mut thermo,
                &sp_cfg,
                &coupling,
                1.0e-5,
                #[cfg(feature = "mpi-routing")]
                None,
            );
        }

        let ng = mesh.n_ghost();
        let c_free = mesh.idx_raw(1 + ng, ng, ng);
        let c_porous = mesh.idx_raw(6 + ng, ng, ng);

        // CO2 produced in both free-gas and porous cells, with exothermic heating.
        assert!(sp_state.y_at(6, c_free) > 1e-3, "expected CO2 afterburning in free gas");
        assert!(sp_state.y_at(6, c_porous) > 1e-3, "expected CO2 afterburning in porous cell");
        assert!(sp_state.y_at(5, c_free) < y0[5]);
        assert!(thermo.temperature[c_free] > 2200.0);
        assert!(thermo.temperature[c_porous] > 2200.0);

        let elem1 = owned_elemental_gas_masses(&mesh, &sp_state, &eos);
        for (a, b) in elem0.iter().zip(elem1.iter()) {
            assert!((b - a).abs() / a.max(1e-30) < 1e-12);
        }
        let e1 = owned_total_gas_energy(&mesh, &cfd);
        assert!((e1 - e0).abs() / e0.abs().max(1.0) < 1e-13);
    }
}

#[test]
fn oned_reacting_shock_dissociation_and_porous_heterogeneous_oxidation() {
    let _mpi = mpi_test_guard();
    let net = Arc::new(HomogeneousReactionNetwork::air_carbon_9_species());
    let eos = Arc::new(net.eos().clone());
    // Indices: 0:N2, 1:O2, 2:NO, 3:N, 4:O, 5:CO, 6:CO2, 7:C, 8:C3
    let y_air = vec![0.77, 0.23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

    let nx = 40;
    let length = 0.04;
    let mesh = make_1d_mesh(nx, length);
    let nc = mesh.n_cells_total();

    // Free gas on [0, 0.02], porous carbon slab (phi = 0.25) on [0.02, 0.04].
    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |p| if p[0] < 0.02 { 1.0 } else { 0.75 });

    // Exact stoichiometric 2 C(s) + O2(g) -> 2 CO(g): solid_mass_ratio = M_C / M_O.
    let solid_mass_ratio = M_ATOM_C / M_ATOM_O;
    let rho_solid = 1200.0;
    let het_rxn = FirstOrderHeterogeneousReaction::solid_consuming(
        1,                // O2
        5,                // CO
        2500.0,           // fast volumetric oxidation for shock timescale
        0.0,              // isothermal rate constant for crisp verification
        solid_mass_ratio, // exact 2 C(s) + O2 -> 2 CO stoichiometry
        0.25,
        1.0,
        2.5e6, // exothermic heat release [J/kg_solid]
    );

    let sp_cfg = porous_species_config_from_eos(&eos, y_air.clone(), 2.0e-5, 300.0, 101_325.0)
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 5.0e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
        .with_reaction(het_rxn)
        .with_solid_evolution(rho_solid, true);

    let coupling = ReactingMultiSpeciesCoupling::with_network(net)
        .with_riemann_flux(MultiSpeciesRiemannFlux::Hllc)
        .with_cfl(0.35)
        .with_boundary(
            BoundarySide::XLo,
            ReactingBoundaryCondition::FixedState {
                rho: 0.30,
                velocity: [1600.0, 0.0, 0.0],
                temperature: 4200.0,
                y_species: y_air.clone(),
            },
        )
        .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::ZeroGradient)
        .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

    let mut cfd = make_cfd(nc);
    let mut sp_state = PorousSpeciesState::new(9, nc);
    let mut thermo = MixtureThermodynamicState::new(9, nc);

    // Shock discontinuity at x = 0.012 m: high-enthalpy supersonic post-shock flow on left,
    // quiescent warm air on right (including inside the porous slab).
    for c in 0..nc {
        let x = mesh.cell_centroid(c)[0];
        if x < 0.012 {
            init_reacting_cell(
                &mut cfd,
                &mut sp_state,
                &por,
                &eos,
                c,
                0.30,
                [1600.0, 0.0, 0.0],
                4200.0,
                &y_air,
            );
        } else {
            init_reacting_cell(
                &mut cfd,
                &mut sp_state,
                &por,
                &eos,
                c,
                0.08,
                [0.0, 0.0, 0.0],
                1200.0,
                &y_air,
            );
        }
    }
    thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

    let m_gas0 = sp_state.owned_total_gas_mass(&mesh);
    let m_solid0 = PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let e_gas0 = owned_total_gas_energy(&mesh, &cfd);

    for _ in 0..60 {
        let dt = reacting_multispecies_cfl_dt(
            &mesh,
            &cfd,
            &sp_state,
            &por,
            &thermo,
            &sp_cfg,
            &coupling,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        step_reacting_multispecies(
            &mesh,
            &mut cfd,
            &mut sp_state,
            &mut por,
            &mut thermo,
            &sp_cfg,
            &coupling,
            dt,
            #[cfg(feature = "mpi-routing")]
            None,
        );
    }

    let ng = mesh.n_ghost();
    let mut max_y_o_free = 0.0f64;
    let mut max_y_co_porous = 0.0f64;
    let mut max_y_co2_porous = 0.0f64;
    let mut max_rho_consistency_err = 0.0f64;

    for i in 0..nx {
        let c = mesh.idx_raw(i + ng, ng, ng);
        let sum_c: f64 = (0..9).map(|s| sp_state.rho_eps_y_at(s, c)).sum();
        max_rho_consistency_err =
            max_rho_consistency_err.max((sum_c - cfd.u[c].rho).abs() / cfd.u[c].rho.max(1e-30));
        if por.phi[c] == 0.0 {
            max_y_o_free = max_y_o_free.max(sp_state.y_at(4, c));
        } else {
            max_y_co_porous = max_y_co_porous.max(sp_state.y_at(5, c));
            max_y_co2_porous = max_y_co2_porous.max(sp_state.y_at(6, c));
        }
    }

    // Physical outcomes: shock O2 -> 2O dissociation in free gas, heterogeneous C(s)+O2->CO and
    // homogeneous CO+O2->CO2 afterburning in the porous region, and solid consumption.
    assert!(max_y_o_free > 0.01, "expected shock O2 dissociation (max_y_o_free={max_y_o_free:.3e})");
    assert!(max_y_co_porous > 1e-4, "expected porous CO oxidation (max_y_co_porous={max_y_co_porous:.3e})");
    assert!(max_y_co2_porous > 1e-8, "expected homogeneous CO2 afterburning (max_y_co2_porous={max_y_co2_porous:.3e})");

    let m_gas1 = sp_state.owned_total_gas_mass(&mesh);
    let m_solid1 = PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let e_gas1 = owned_total_gas_energy(&mesh, &cfd);

    assert!(m_solid1 < m_solid0, "expected solid mass consumption");
    assert!(
        max_rho_consistency_err < 1e-12,
        "species sum vs CfdState.rho mismatch: {max_rho_consistency_err:.3e}"
    );
    assert!(sp_state.max_mass_fraction_sum_error(&mesh) < 1e-14);

    // Exact open-boundary gas mass closure: dM_gas == het_mass_added - boundary_mass_out.
    let dm_gas = m_gas1 - m_gas0;
    let dm_budget = thermo.budget.het_mass_added - thermo.budget.boundary_mass_out;
    let mass_closure_err = (dm_gas - dm_budget).abs() / m_gas0.max(1e-30);
    assert!(
        mass_closure_err < 1e-12,
        "gas mass closure failed: err={mass_closure_err:.3e}"
    );

    // Exact solid consumption closure: -(m_solid1 - m_solid0) == het_mass_added.
    let solid_err = ((m_solid0 - m_solid1) - thermo.budget.het_mass_added).abs() / m_solid0;
    assert!(
        solid_err < 1e-12,
        "solid mass closure failed: err={solid_err:.3e}"
    );

    // Exact open-boundary energy closure: dE_gas == het_energy_added - boundary_energy_out + compaction_work.
    let de_gas = e_gas1 - e_gas0;
    let de_budget = thermo.budget.het_energy_added - thermo.budget.boundary_energy_out
        + thermo.budget.compaction_work;
    let e_scale = e_gas0.abs().max(e_gas1.abs()).max(de_budget.abs()).max(1.0);
    let energy_closure_err = (de_gas - de_budget).abs() / e_scale;
    assert!(
        energy_closure_err < 1e-12,
        "open-boundary energy closure failed: err={energy_closure_err:.3e}"
    );
}

#[test]
fn closed_box_exact_elemental_conservation_and_energy_closure() {
    let _mpi = mpi_test_guard();
    let net = Arc::new(HomogeneousReactionNetwork::air_carbon_9_species());
    let eos = Arc::new(net.eos().clone());
    let y0 = vec![0.75, 0.22, 0.0, 0.0, 0.01, 0.02, 0.0, 0.0, 0.0];

    let nx = 16;
    let mesh = make_1d_mesh(nx, 0.032);
    let nc = mesh.n_cells_total();

    let mut por = PorosityField::default();
    por.set_prescribed(&mesh, |p| if p[0] < 0.016 { 1.0 } else { 0.70 });

    let solid_mass_ratio = M_ATOM_C / M_ATOM_O;
    let rho_solid = 1000.0;
    let solid_elem_y = [0.0, 0.0, 1.0]; // pure C solid matching elements [N, O, C]

    let sp_cfg = porous_species_config_from_eos(&eos, y0.clone(), 2.0e-5, 300.0, 101_325.0)
        .with_diffusivity(PorousDiffusivityModel::Bosanquet {
            pore_diameter: 3.0e-5,
            tortuosity: TortuosityModel::Bruggeman { exponent: 0.5 },
        })
        .with_advection(SpeciesAdvectionScheme::Muscl(SpeciesLimiter::VanAlbada))
        .with_reaction(FirstOrderHeterogeneousReaction::solid_consuming(
            1,
            5,
            400.0,
            0.0,
            solid_mass_ratio,
            0.30,
            1.0,
            3.0e6,
        ))
        .with_solid_evolution(rho_solid, true);

    let coupling = ReactingMultiSpeciesCoupling::with_network(net)
        .with_riemann_flux(MultiSpeciesRiemannFlux::Hllc)
        .with_cfl(0.35)
        .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

    let mut cfd = make_cfd(nc);
    let mut sp_state = PorousSpeciesState::new(9, nc);
    let mut thermo = MixtureThermodynamicState::new(9, nc);
    for c in 0..nc {
        let x = mesh.cell_centroid(c)[0];
        let t = if x < 0.016 { 3800.0 } else { 1800.0 };
        let vx = if x < 0.016 { 250.0 } else { -80.0 };
        init_reacting_cell(&mut cfd, &mut sp_state, &por, &eos, c, 0.35, [vx, 0.0, 0.0], t, &y0);
    }
    thermo.sync_from_state(&cfd, &mut sp_state, &por, &coupling);

    let elem0 = owned_elemental_total_masses(&mesh, &sp_state, &por, &eos, rho_solid, &solid_elem_y);
    let m_tot0 = sp_state.owned_total_gas_mass(&mesh)
        + PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let e0 = owned_total_gas_energy(&mesh, &cfd);

    for _ in 0..30 {
        let dt = reacting_multispecies_cfl_dt(
            &mesh,
            &cfd,
            &sp_state,
            &por,
            &thermo,
            &sp_cfg,
            &coupling,
            #[cfg(feature = "mpi-routing")]
            None,
        );
        step_reacting_multispecies(
            &mesh,
            &mut cfd,
            &mut sp_state,
            &mut por,
            &mut thermo,
            &sp_cfg,
            &coupling,
            dt,
            #[cfg(feature = "mpi-routing")]
            None,
        );
    }

    let elem1 = owned_elemental_total_masses(&mesh, &sp_state, &por, &eos, rho_solid, &solid_elem_y);
    let m_tot1 = sp_state.owned_total_gas_mass(&mesh)
        + PorousSpeciesState::owned_total_solid_mass(&mesh, &por, rho_solid);
    let e1 = owned_total_gas_energy(&mesh, &cfd);

    for (idx, (a, b)) in elem0.iter().zip(elem1.iter()).enumerate() {
        let rel = (b - a).abs() / a.max(1e-30);
        assert!(
            rel < 1e-12,
            "element {idx} ({}) conservation failed: rel={rel:.3e}",
            eos.elements()[idx].name
        );
    }
    let mass_rel = (m_tot1 - m_tot0).abs() / m_tot0;
    assert!(mass_rel < 1e-12, "total gas+solid mass drift: {mass_rel:.3e}");

    // Closed box has zero boundary energy flux, so dE_gas == het_energy_added.
    assert!(thermo.budget.boundary_energy_out.abs() < 1e-12);
    let de = e1 - e0;
    let e_scale = e0.abs().max(e1.abs()).max(1.0);
    let e_rel = (de - thermo.budget.het_energy_added).abs() / e_scale;
    assert!(
        e_rel < 1e-12,
        "closed-box energy closure failed: rel={e_rel:.3e}"
    );
    assert!(thermo.budget.het_energy_added > 0.0);
}

#[test]
fn app_plugin_reacting_multispecies_integration() {
    let _mpi = mpi_test_guard();
    let net = Arc::new(HomogeneousReactionNetwork::air_5_species_park());
    let eos = Arc::new(net.eos().clone());
    let y0 = vec![0.77, 0.23, 0.0, 0.0, 0.0];

    let mesh_cfg = UniformMeshConfig {
        nx: 12,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.024, 0.01, 0.01],
        ..Default::default()
    };
    let eps_fn = |p: field_core::Vec3| -> f64 { if p[0] < 0.012 { 1.0 } else { 0.72 } };
    let u_intr = cons_from_primitive_mixture(&eos, 0.25, [150.0, 0.0, 0.0], 4200.0, &y0);

    let sp_cfg = porous_species_config_from_eos(&eos, y0, 1.5e-5, 300.0, 101_325.0)
        .with_solid_evolution(1200.0, false);

    let coupling = ReactingMultiSpeciesCoupling::with_network(net)
        .with_cfl(0.35)
        .with_boundary(BoundarySide::XLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::XHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::YHi, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZLo, ReactingBoundaryCondition::SlipWall)
        .with_boundary(BoundarySide::ZHi, ReactingBoundaryCondition::SlipWall);

    let mut app = App::new();
    app.add_plugins(CommPlugin)
        .add_plugins(FieldRegistryPlugin)
        .add_plugins(UniformMeshPlugin::new(mesh_cfg))
        .add_plugins(CfdStatePlugin::new(move |x| -> ConsVar { u_intr * eps_fn(x) }))
        .add_plugins(PorosityPlugin::prescribed(eps_fn))
        .add_plugins(ReactingMultiSpeciesPlugin::<UniformMesh>::new(sp_cfg, coupling));
    app.prepare();

    let elem0 = {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let sp = app.get_resource_ref::<PorousSpeciesState>().unwrap();
        owned_elemental_gas_masses(&*mesh, &sp, &eos)
    };
    let e0 = {
        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let cfd = reg.expect::<CfdState>("cfd");
        owned_total_gas_energy(&*mesh, &cfd)
    };

    for _ in 0..10 {
        app.run();
    }

    assert_eq!(app.get_resource_ref::<SolverState>().unwrap().step, 10);
    let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
    let sp = app.get_resource_ref::<PorousSpeciesState>().unwrap();
    let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
    let cfd = reg.expect::<CfdState>("cfd");
    let thermo = app.get_resource_ref::<MixtureThermodynamicState>().unwrap();

    let elem1 = owned_elemental_gas_masses(&*mesh, &sp, &eos);
    for (a, b) in elem0.iter().zip(elem1.iter()) {
        assert!((b - a).abs() / a.max(1e-30) < 1e-12);
    }
    let e1 = owned_total_gas_energy(&*mesh, &cfd);
    assert!((e1 - e0).abs() / e0.abs().max(1.0) < 1e-12);
    let ng = mesh.n_ghost();
    assert!(sp.y_at(4, mesh.idx_raw(ng + 2, ng, ng)) > 1e-4);
    assert!(thermo.mu[mesh.idx_raw(ng + 2, ng, ng)] > 0.0);
}

mod nonfinite_cfl {
    use super::*;

    struct BadRate;

    impl HeterogeneousReactionLaw for BadRate {
        fn evaluate(&self, _: &ReactionInput<'_>, omega: &mut [f64]) -> ReactionRates {
            omega.fill(0.0);
            omega[1] = f64::NAN;
            ReactionRates::default()
        }
    }

    enum Fault {
        Velocity,
        AllVelocities,
        Diffusivity,
        Reaction,
        Porosity,
        SpeciesMass,
        Temperature,
        Pressure,
    }

    fn check(fault: Fault, reacting: bool) {
        let eos = Arc::new(MultiSpeciesMixtureEos::air_carbon_9_species());
        let coupling = ReactingMultiSpeciesCoupling::new(Arc::clone(&eos));
        let y = vec![0.77, 0.23, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut cfg = porous_species_config_from_eos(&eos, y.clone(), 1e-5, 300.0, 101_325.0)
            .with_diffusivity(PorousDiffusivityModel::DirectReference);
        let nx = if reacting && matches!(fault, Fault::Diffusivity) {
            1
        } else {
            3
        };
        let mesh = make_1d_mesh(nx, 0.03);
        let nc = mesh.n_cells_total();
        let ng = mesh.n_ghost();
        let mut por = PorosityField::default();
        por.set_prescribed(&mesh, |_| 0.8);
        let mut cfd = make_cfd(nc);
        let mut sp = PorousSpeciesState::new(y.len(), nc);
        let mut thermo = MixtureThermodynamicState::new(y.len(), nc);
        for c in 0..nc {
            init_reacting_cell(&mut cfd, &mut sp, &por, &eos, c, 1.0, [1.0; 3], 600.0, &y);
        }
        thermo.sync_from_state(&cfd, &mut sp, &por, &coupling);
        let (i, quantity) = match fault {
            Fault::Velocity => {
                sp.u_darcy[mesh.idx_raw(ng + 1, ng, ng)][2] = f64::NAN;
                (1, "velocity")
            }
            Fault::AllVelocities => {
                sp.u_darcy.fill([f64::NAN; 3]);
                (0, "velocity")
            }
            Fault::Diffusivity if !reacting => {
                // Overflow the Bosanquet numerator and denominator only in the middle cell.
                cfg.diffusivity = PorousDiffusivityModel::default();
                let c = mesh.idx_raw(ng + 1, ng, ng);
                sp.temp[c] = f64::MAX;
                let d = cfg.effective_diffusivity_axis(
                    0,
                    0,
                    por.eps[c],
                    0.0,
                    sp.temp[c],
                    sp.pressure[c],
                );
                assert!(d.is_nan());
                (1, "diffusivity")
            }
            Fault::Diffusivity => {
                cfg.species[1].d_ref = f64::NAN;
                (0, "diffusivity")
            }
            Fault::Reaction => {
                cfg = cfg.with_reaction(BadRate);
                (0, "reaction rate")
            }
            Fault::Porosity => {
                por.eps[mesh.idx_raw(ng + 2, ng, ng)] = f64::NAN;
                (2, "porosity")
            }
            Fault::SpeciesMass => {
                sp.rho_eps_y[3 * nc + mesh.idx_raw(ng + 1, ng, ng)] = f64::NAN;
                (1, "species mass")
            }
            Fault::Temperature => {
                sp.temp[mesh.idx_raw(ng + 2, ng, ng)] = f64::NAN;
                (2, "temperature")
            }
            Fault::Pressure => {
                sp.pressure[mesh.idx_raw(ng, ng, ng)] = f64::NAN;
                (0, "pressure")
            }
        };
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if reacting {
                reacting_multispecies_cfl_dt(
                    &mesh,
                    &cfd,
                    &sp,
                    &por,
                    &thermo,
                    &cfg,
                    &coupling,
                    #[cfg(feature = "mpi-routing")]
                    None,
                )
            } else {
                species_cfl_dt(
                    &mesh,
                    &sp,
                    &por,
                    &cfg,
                    #[cfg(feature = "mpi-routing")]
                    None,
                )
            }
        }))
        .expect_err("non-finite CFL input returned dt");
        let msg = err.downcast_ref::<String>().unwrap();
        assert!(msg.contains(&format!("cell [{i}, 0, 0]")), "{msg}");
        assert!(msg.contains(quantity), "{msg}");
    }

    #[test]
    fn species_velocity() {
        let _mpi = mpi_test_guard();
        check(Fault::Velocity, false);
    }

    #[test]
    fn species_diffusivity() {
        let _mpi = mpi_test_guard();
        check(Fault::Diffusivity, false);
    }

    #[test]
    fn species_all_cells_nan() {
        let _mpi = mpi_test_guard();
        check(Fault::AllVelocities, false);
    }

    #[test]
    fn species_porosity() {
        let _mpi = mpi_test_guard();
        check(Fault::Porosity, false);
    }

    #[test]
    fn species_mass() {
        let _mpi = mpi_test_guard();
        check(Fault::SpeciesMass, false);
    }

    #[test]
    fn species_temperature() {
        let _mpi = mpi_test_guard();
        check(Fault::Temperature, false);
    }

    #[test]
    fn species_pressure() {
        let _mpi = mpi_test_guard();
        check(Fault::Pressure, false);
    }

    #[test]
    fn reacting_diffusivity() {
        let _mpi = mpi_test_guard();
        check(Fault::Diffusivity, true);
    }

    #[test]
    fn reacting_reaction_rate() {
        let _mpi = mpi_test_guard();
        check(Fault::Reaction, true);
    }
}
