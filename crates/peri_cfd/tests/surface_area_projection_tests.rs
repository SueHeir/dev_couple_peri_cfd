use std::f64::consts::{PI, SQRT_2};

use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use peri_cfd::prelude::*;

fn stretched_edges(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            lo + (hi - lo) * (0.65 * t + 0.35 * t * t)
        })
        .collect()
}

fn neumaier_sum(vals: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for &v in vals {
        let t = sum + v;
        if sum.abs() >= v.abs() {
            comp += (sum - t) + v;
        } else {
            comp += (v - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

fn owned_integral(mesh: &UniformMesh, density: &[f64]) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for (c, &sv) in density.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            let term = sv * mesh.cell_volume(c);
            let t = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - t) + term;
            } else {
                comp += (term - t) + sum;
            }
            sum = t;
        }
    }
    sum + comp
}

#[test]
fn extensive_scalar_exact_conservation_all_kernels_and_soa_parity() {
    let uniform_cfg = make_mesh_cfg(12, 8, 6, [1.2, 0.8, 0.6]);
    let stretched_cfg = UniformMeshConfig {
        nx: 12,
        ny: 8,
        nz: 6,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.2, 0.8, 0.6],
        x_edges: Some(stretched_edges(12, 0.0, 1.2)),
        y_edges: Some(stretched_edges(8, 0.0, 0.8)),
        z_edges: Some(stretched_edges(6, 0.0, 0.6)),
    };

    let base_pts = make_block_points([0.04, 0.04, 0.04], [1.16, 0.76, 0.56], [10, 7, 5], 0.12);
    let points: Vec<PeriPoint> = base_pts
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let mut q = *p;
            let s = idx as f64;
            q.pos[0] += 0.07 * (2.0 * PI * p.pos[0] + 0.1 * s).sin();
            q.pos[1] += 0.05 * (2.0 * PI * p.pos[1] - 0.07 * s).cos();
            q.pos[2] += 0.04 * (2.0 * PI * p.pos[2] + 0.03 * s).sin();
            q
        })
        .collect();
    let d_f0 = 15e-6;
    let areas: Vec<f64> = points
        .iter()
        .enumerate()
        .map(|(i, p)| (4.0 * p.volume / d_f0) * (1.0 + 0.25 * (i as f64 * 0.37).sin()))
        .collect();
    let expected_area = neumaier_sum(&areas);

    let px: Vec<f64> = points.iter().map(|p| p.pos[0]).collect();
    let py: Vec<f64> = points.iter().map(|p| p.pos[1]).collect();
    let pz: Vec<f64> = points.iter().map(|p| p.pos[2]).collect();

    for mesh_cfg in [&uniform_cfg, &stretched_cfg] {
        let mesh = UniformMesh::from_config(mesh_cfg);
        let mut sv_aos = Vec::new();
        let mut sv_soa = Vec::new();
        for kernel in [
            DepositionKernel::NearestCell,
            DepositionKernel::Trilinear,
            DepositionKernel::QuadraticBSpline,
        ] {
            for wrap in [BoundaryWrap::NONE, BoundaryWrap::ALL] {
                let pcfg = PorosityConfig {
                    kernel,
                    wrap,
                    eps_min: 1e-6,
                };
                let total_aos =
                    deposit_extensive_scalar(&mesh, &points, &areas, &mut sv_aos, pcfg);
                let total_soa =
                    deposit_extensive_scalar_soa(&mesh, &px, &py, &pz, &areas, &mut sv_soa, pcfg);

                let rel_err = relative_volume_error(total_aos, expected_area);
                assert!(
                    rel_err < 1e-14,
                    "conservation failed for {kernel:?}/{wrap:?}: rel_err={rel_err:.3e}"
                );
                let manual = owned_integral(&mesh, &sv_aos);
                assert!(
                    relative_volume_error(manual, expected_area) < 1e-14,
                    "manual sum(S_v * V_c) mismatch"
                );
                assert_eq!(total_aos.to_bits(), total_soa.to_bits());
                assert_eq!(sv_aos, sv_soa);
            }
        }
    }
}

#[test]
fn effective_cylinder_diameter_handles_edge_cases_and_exact_ratio() {
    assert_eq!(effective_cylinder_diameter(0.0, 1e4), None);
    assert_eq!(effective_cylinder_diameter(-0.1, 1e4), None);
    assert_eq!(effective_cylinder_diameter(0.1, 0.0), None);
    assert_eq!(effective_cylinder_diameter(0.1, -1e4), None);
    assert_eq!(effective_cylinder_diameter(f64::NAN, 1e4), None);
    assert_eq!(effective_cylinder_diameter(0.1, f64::INFINITY), None);

    let phi = 0.08;
    let d_f = 12e-6;
    let s_v = 4.0 * phi / d_f;
    let computed = effective_cylinder_diameter(phi, s_v).unwrap();
    assert!((computed - d_f).abs() / d_f < 1e-15);
}

#[test]
fn two_x_pure_compaction_preserves_effective_fiber_diameter() {
    let mesh_cfg = make_mesh_cfg(16, 4, 4, [0.16, 0.04, 0.04]);
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let phi_0 = 0.08;
    let d_f0 = 10e-6;
    let s_v0 = 4.0 * phi_0 / d_f0;

    let pts_0 = make_block_points([0.0, 0.0, 0.0], [0.16, 0.04, 0.04], [32, 8, 8], phi_0);
    let areas_0: Vec<f64> = pts_0.iter().map(|p| 4.0 * p.volume / d_f0).collect();
    let total_area_0 = neumaier_sum(&areas_0);

    let pts_compacted: Vec<PeriPoint> = pts_0
        .iter()
        .map(|p| {
            let mut q = *p;
            q.pos[0] *= 0.5;
            q
        })
        .collect();

    let mut por_0 = PorosityField::default();
    let mut por_c = PorosityField::default();
    let mut sv_0 = Vec::new();
    let mut sv_c = Vec::new();
    let ng = mesh.n_ghost();

    for kernel in [
        DepositionKernel::NearestCell,
        DepositionKernel::Trilinear,
        DepositionKernel::QuadraticBSpline,
    ] {
        let pcfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap::NONE,
            eps_min: 1e-6,
        };
        deposit_solid_fraction(&mesh, &pts_0, &mut por_0, pcfg);
        let a0 = deposit_extensive_scalar(&mesh, &pts_0, &areas_0, &mut sv_0, pcfg);
        let err0 = relative_volume_error(a0, total_area_0);
        assert!(err0 < 1e-14, "{kernel:?} initial conservation err={err0:.3e}");

        deposit_solid_fraction(&mesh, &pts_compacted, &mut por_c, pcfg);
        let ac = deposit_extensive_scalar(&mesh, &pts_compacted, &areas_0, &mut sv_c, pcfg);
        let errc = relative_volume_error(ac, total_area_0);
        assert!(errc < 1e-14, "{kernel:?} compacted conservation err={errc:.3e}");

        // Interior of compacted half-slab [0, 0.08]: cells i in 2..6 are away from the step edge.
        for k in 0..4 {
            for j in 0..4 {
                for i in 2..6 {
                    let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                    assert!((por_0.phi[c] - phi_0).abs() / phi_0 < 1e-14);
                    assert!((sv_0[c] - s_v0).abs() / s_v0 < 1e-14);
                    assert!((por_c.phi[c] - 2.0 * phi_0).abs() / (2.0 * phi_0) < 1e-14);
                    assert!((sv_c[c] - 2.0 * s_v0).abs() / (2.0 * s_v0) < 1e-14);
                    let df_c = effective_cylinder_diameter(por_c.phi[c], sv_c[c]).unwrap();
                    assert!(
                        (df_c - d_f0).abs() / d_f0 < 1e-14,
                        "{kernel:?} cell ({i},{j},{k}): d_f={df_c:.6e} != {d_f0:.6e}"
                    );
                }
            }
        }

        // Even across the step transition, identical weights keep d_f = d_f0 everywhere phi > 0.
        for c in 0..mesh.n_cells_total() {
            if mesh.is_local_cell(c) && por_c.phi[c] > 1e-12 {
                let df_c = effective_cylinder_diameter(por_c.phi[c], sv_c[c]).unwrap();
                assert!((df_c - d_f0).abs() / d_f0 < 1e-13);
            }
        }
    }
}

#[test]
fn exact_order_invariance_compact_then_oxidize_equals_oxidize_then_compact() {
    let mesh_cfg = make_mesh_cfg(16, 4, 4, [0.16, 0.04, 0.04]);
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let phi_0 = 0.08;
    let d_f0 = 12e-6;
    let s_v0 = 4.0 * phi_0 / d_f0;

    let pts_0 = make_block_points([0.0, 0.0, 0.0], [0.16, 0.04, 0.04], [32, 8, 8], phi_0);
    let areas_0: Vec<f64> = pts_0.iter().map(|p| 4.0 * p.volume / d_f0).collect();

    let compact_2x = |pts: &[PeriPoint]| -> Vec<PeriPoint> {
        pts.iter()
            .map(|p| {
                let mut q = *p;
                q.pos[0] *= 0.5;
                q
            })
            .collect()
    };
    let oxidize_50pct = |pts: &[PeriPoint], areas: &[f64]| -> (Vec<PeriPoint>, Vec<f64>) {
        let p_out = pts
            .iter()
            .map(|p| {
                let mut q = *p;
                q.volume *= 0.5;
                q
            })
            .collect();
        let a_out = areas.iter().map(|&a| a / SQRT_2).collect();
        (p_out, a_out)
    };

    // Path A: 2x compact, then 50% oxidize.
    let pts_a1 = compact_2x(&pts_0);
    let (pts_a, areas_a) = oxidize_50pct(&pts_a1, &areas_0);

    // Path B: 50% oxidize, then 2x compact.
    let (pts_b1, areas_b) = oxidize_50pct(&pts_0, &areas_0);
    let pts_b = compact_2x(&pts_b1);

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };

    let mut por_0 = PorosityField::default();
    let mut sv_0 = Vec::new();
    deposit_solid_fraction(&mesh, &pts_0, &mut por_0, pcfg);
    deposit_extensive_scalar(&mesh, &pts_0, &areas_0, &mut sv_0, pcfg);

    let mut por_a = PorosityField::default();
    let mut sv_a = Vec::new();
    deposit_solid_fraction(&mesh, &pts_a, &mut por_a, pcfg);
    let tot_a = deposit_extensive_scalar(&mesh, &pts_a, &areas_a, &mut sv_a, pcfg);

    let mut por_b = PorosityField::default();
    let mut sv_b = Vec::new();
    deposit_solid_fraction(&mesh, &pts_b, &mut por_b, pcfg);
    let tot_b = deposit_extensive_scalar(&mesh, &pts_b, &areas_b, &mut sv_b, pcfg);

    let expected_final_area = neumaier_sum(&areas_a);
    let err_a = relative_volume_error(tot_a, expected_final_area);
    let err_b = relative_volume_error(tot_b, expected_final_area);
    assert!(err_a < 1e-14, "Path A conservation err={err_a:.3e}");
    assert!(err_b < 1e-14, "Path B conservation err={err_b:.3e}");

    let laws = [
        TwoStateFiberPermeability::jackson_james(0.1),
        TwoStateFiberPermeability::kozeny_carman(5.0, 0.1),
        TwoStateFiberPermeability::davies(0.1),
        TwoStateFiberPermeability::jackson_james(0.1).with_shielding(ContactShielding::Linear {
            alpha: 1.5,
            min_factor: 0.2,
        }),
        TwoStateFiberPermeability::kozeny_carman(5.0, 0.1).with_shielding(
            ContactShielding::Exponential {
                alpha: 2.0,
                min_factor: 0.1,
            },
        ),
    ];

    let ng = mesh.n_ghost();
    for k in 0..4 {
        for j in 0..4 {
            for i in 2..6 {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                assert!((por_a.phi[c] - por_b.phi[c]).abs() < 1e-15);
                assert!((sv_a[c] - sv_b[c]).abs() < 1e-15 * sv_a[c]);

                assert!((por_a.phi[c] - phi_0).abs() / phi_0 < 1e-14);
                assert!((sv_a[c] - SQRT_2 * s_v0).abs() / (SQRT_2 * s_v0) < 1e-14);

                let df_a = effective_cylinder_diameter(por_a.phi[c], sv_a[c]).unwrap();
                let df_b = effective_cylinder_diameter(por_b.phi[c], sv_b[c]).unwrap();
                assert!((df_a - df_b).abs() < 1e-15 * df_a);
                assert!((df_a - d_f0 / SQRT_2).abs() / (d_f0 / SQRT_2) < 1e-14);

                for law in &laws {
                    let k0 = law.permeability(por_0.phi[c], sv_0[c]).unwrap();
                    let ka = law.permeability(por_a.phi[c], sv_a[c]).unwrap();
                    let kb = law.permeability(por_b.phi[c], sv_b[c]).unwrap();
                    assert!((ka - kb).abs() <= 1e-15 * ka);
                    assert!(
                        (ka - 0.5 * k0).abs() / (0.5 * k0) < 1e-14,
                        "{law:?}: K_final={ka:.6e} != 0.5*K_0={:.6e}",
                        0.5 * k0
                    );
                }
            }
        }
    }
}

#[test]
fn contact_shielding_bounds_and_soa_evaluation() {
    let linear = ContactShielding::Linear {
        alpha: 2.0,
        min_factor: 0.25,
    };
    let exp = ContactShielding::Exponential {
        alpha: 3.0,
        min_factor: 0.1,
    };
    assert_eq!(ContactShielding::None.factor(0.2), 1.0);
    assert_eq!(linear.factor(0.0), 1.0);
    assert_eq!(exp.factor(0.0), 1.0);
    for s in [linear, exp] {
        let mut prev = 1.0;
        for step in 1..=20 {
            let phi = step as f64 * 0.04;
            let g = s.factor(phi);
            assert!(g > 0.0 && g <= 1.0);
            assert!(g <= prev + 1e-15);
            prev = g;
        }
    }

    let base = TwoStateFiberPermeability::jackson_james(0.2);
    let shielded = base.with_shielding(linear);
    let phi = [0.0, 0.05, 0.15, 0.25];
    let d_f = 10e-6;
    let s_v: Vec<f64> = phi.iter().map(|&p| 4.0 * p / d_f).collect();
    let mut out_ik = vec![0.0; phi.len()];
    let mut out_bf = vec![0.0; phi.len()];
    shielded.eval_inv_k_and_beta_f_soa(&phi, &s_v, &mut out_ik, &mut out_bf);

    assert_eq!((out_ik[0], out_bf[0]), (0.0, 0.0));
    assert_eq!(shielded.to_constant_law(0.0, 0.0), PermeabilityLaw::Zero);

    for i in 1..phi.len() {
        let (ik, bf) = shielded.inv_k_and_beta_f(phi[i], s_v[i]);
        assert_eq!(out_ik[i], ik);
        assert_eq!(out_bf[i], bf);

        let k_base = base.permeability(phi[i], s_v[i]).unwrap();
        let k_sh = shielded.permeability(phi[i], s_v[i]).unwrap();
        let g = shielded.shielding_factor(phi[i]);
        assert!((k_sh - g * k_base).abs() / k_base < 1e-14);
        assert!((shielded.effective_surface_area(phi[i], s_v[i]) - g * s_v[i]).abs() < 1e-12);

        let law = shielded.to_constant_law(phi[i], s_v[i]);
        let (ik_law, bf_law) = law.inv_k_and_beta_f(1.0 - phi[i]);
        assert!((ik_law - ik).abs() / ik < 1e-14);
        assert!((bf_law - bf).abs() / bf < 1e-14);
    }

    // Jackson-James is out of positive domain above exp(-0.931) ~ 0.394.
    assert_eq!(base.permeability(0.5, 4.0 * 0.5 / d_f), None);
    // Kozeny-Carman remains positive for all phi in (0, 1).
    let kc = TwoStateFiberPermeability::kozeny_carman(5.0, 0.1);
    assert!(kc.permeability(0.5, 4.0 * 0.5 / d_f).unwrap() > 0.0);
}

struct SurfaceAreaProportionalReaction {
    k_surf: f64,
    solid_ratio: f64,
    heat_release: f64,
}

impl HeterogeneousReactionLaw for SurfaceAreaProportionalReaction {
    fn evaluate(&self, input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
        omega_species.fill(0.0);
        let rate = self.k_surf * input.specific_surface_area * input.rho * input.y_species[0];
        let omega_solid = self.solid_ratio * rate;
        omega_species[0] = -rate;
        omega_species[1] = (1.0 + self.solid_ratio) * rate;
        ReactionRates {
            omega_solid,
            q_chem: self.heat_release * omega_solid,
        }
    }
}

#[test]
fn porous_species_state_passes_specific_surface_area_to_reaction_law() {
    let mesh_cfg = make_mesh_cfg(8, 2, 2, [0.08, 0.02, 0.02]);
    let mesh = UniformMesh::from_config(&mesh_cfg);
    let nc = mesh.n_cells_total();

    let mut por = PorosityField::default();
    let pts = make_block_points([0.0, 0.0, 0.0], [0.08, 0.02, 0.02], [16, 4, 4], 0.10);
    let d_f0 = 20e-6;
    let areas: Vec<f64> = pts.iter().map(|p| 4.0 * p.volume / d_f0).collect();
    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    deposit_solid_fraction(&mesh, &pts, &mut por, pcfg);

    let species = vec![
        SpeciesProperties::constant_diffusivity("Ox", 0.032, 0.0),
        SpeciesProperties::constant_diffusivity("Prod", 0.028, 0.0),
        SpeciesProperties::constant_diffusivity("Inert", 0.028, 0.0),
    ];
    let y_init = vec![0.25, 0.05, 0.70];
    let mut state = PorousSpeciesState::new(3, nc);
    assert_eq!(state.specific_surface_area.len(), nc);
    assert!(state.specific_surface_area.iter().all(|&v| v == 0.0));

    state.init_uniform(&por, 1.2, [0.0; 3], 900.0, 101_325.0, &y_init);
    assert!(state.specific_surface_area.iter().all(|&v| v == 0.0));

    deposit_extensive_scalar(&mesh, &pts, &areas, &mut state.specific_surface_area, pcfg);

    let k_surf = 2.5e-5;
    let solid_ratio = 0.75;
    let heat_release = 9.0e6;
    let cfg = PorousSpeciesConfig::new(species, y_init.clone())
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_reaction(SurfaceAreaProportionalReaction {
            k_surf,
            solid_ratio,
            heat_release,
        });

    #[cfg(feature = "mpi-routing")]
    assemble_porous_species_rhs(&mesh, &mut state, &mut por, &cfg, None);
    #[cfg(not(feature = "mpi-routing"))]
    assemble_porous_species_rhs(&mesh, &mut state, &mut por, &cfg);

    let expected_sv = 4.0 * 0.10 / d_f0;
    let expected_rate = k_surf * expected_sv * 1.2 * 0.25;
    let expected_omega_solid = solid_ratio * expected_rate;
    let ng = mesh.n_ghost();
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..8 {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                assert!(
                    (state.specific_surface_area[c] - expected_sv).abs() / expected_sv < 1e-14
                );
                assert!(
                    (state.omega_solid[c] - expected_omega_solid).abs() / expected_omega_solid
                        < 1e-14
                );
                assert!(
                    (state.q_chem[c] - heat_release * expected_omega_solid).abs()
                        / (heat_release * expected_omega_solid)
                        < 1e-14
                );
                assert!((state.rhs[c] + expected_rate).abs() / expected_rate < 1e-14);
                assert!(
                    (state.rhs[nc + c] - (1.0 + solid_ratio) * expected_rate).abs()
                        / ((1.0 + solid_ratio) * expected_rate)
                        < 1e-14
                );
                assert_eq!(state.rhs[2 * nc + c], 0.0);
            }
        }
    }

    #[cfg(feature = "mpi-routing")]
    let dt = species_cfl_dt(&mesh, &state, &por, &cfg, None);
    #[cfg(not(feature = "mpi-routing"))]
    let dt = species_cfl_dt(&mesh, &state, &por, &cfg);
    assert!(dt.is_finite() && dt > 0.0);
}
