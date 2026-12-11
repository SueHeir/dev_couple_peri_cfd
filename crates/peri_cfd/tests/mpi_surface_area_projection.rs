#![cfg(feature = "mpi-routing")]

use std::f64::consts::{PI, SQRT_2};

use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};
use peri_cfd::prelude::*;

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank / (d[1] * d[2]), (rank / d[2]) % d[1], rank % d[2]]
}

fn decomp_for_size(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        8 => [2, 2, 2],
        n => [n, 1, 1],
    }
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

fn stretched_edges(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            lo + (hi - lo) * (0.7 * t + 0.3 * t * t)
        })
        .collect()
}

struct MpiSurfaceReaction {
    k_surf: f64,
    solid_ratio: f64,
}

impl HeterogeneousReactionLaw for MpiSurfaceReaction {
    fn evaluate(&self, input: &ReactionInput<'_>, omega_species: &mut [f64]) -> ReactionRates {
        omega_species.fill(0.0);
        let rate = self.k_surf * input.specific_surface_area * input.rho * input.y_species[0];
        let omega_solid = self.solid_ratio * rate;
        omega_species[0] = -rate;
        omega_species[1] = (1.0 + self.solid_ratio) * rate;
        ReactionRates {
            omega_solid,
            q_chem: 0.0,
        }
    }
}

#[test]
fn mpi_surface_area_conservation_compaction_and_order_invariance() {
    let comm = MpiCommBackend::new(get_mpi_world());
    let rank = comm.rank();
    let size = comm.size();
    let decomp = decomp_for_size(size);
    let coords = rank_pos(rank, decomp);

    // 1. Exact surface-area conservation under 3-D deformation on uniform and stretched meshes.
    let uniform_cfg = UniformMeshConfig {
        nx: 24,
        ny: 16,
        nz: 8,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [1.0, 0.8, 0.4],
        ..Default::default()
    };
    let stretched_cfg = UniformMeshConfig {
        x_edges: Some(stretched_edges(24, 0.0, 1.0)),
        y_edges: Some(stretched_edges(16, 0.0, 0.8)),
        ..uniform_cfg.clone()
    };

    let base_pts = make_block_points([0.05, 0.05, 0.05], [0.95, 0.75, 0.35], [16, 10, 4], 0.14);
    let d_f0 = 14e-6;
    let base_areas: Vec<f64> = base_pts
        .iter()
        .enumerate()
        .map(|(i, p)| (4.0 * p.volume / d_f0) * (1.0 + 0.15 * (i as f64 * 0.23).cos()))
        .collect();
    let expected_area = neumaier_sum(&base_areas);

    for mesh_cfg in [&uniform_cfg, &stretched_cfg] {
        let global = GlobalUniformGrid::from_mesh_config(mesh_cfg);
        let sub_mesh = UniformMesh::from_config_decomposed(mesh_cfg, decomp, coords);
        let mut sv_aos = Vec::new();
        let mut sv_soa = Vec::new();

        for kernel in [DepositionKernel::Trilinear, DepositionKernel::QuadraticBSpline] {
            let pcfg = PorosityConfig {
                kernel,
                wrap: BoundaryWrap::ALL,
                eps_min: 1e-6,
            };
            for step in 0..4 {
                let phase = 0.5 * step as f64;
                let deformed: Vec<PeriPoint> = base_pts
                    .iter()
                    .map(|p| {
                        let mut q = *p;
                        q.pos[0] += 0.08 * (2.0 * PI * p.pos[0] + phase).sin();
                        q.pos[1] += 0.06 * (2.0 * PI * p.pos[1] - phase).cos();
                        q.pos[2] += 0.04 * (2.0 * PI * p.pos[2] + 0.5 * phase).sin();
                        q
                    })
                    .collect();
                let px: Vec<f64> = deformed.iter().map(|p| p.pos[0]).collect();
                let py: Vec<f64> = deformed.iter().map(|p| p.pos[1]).collect();
                let pz: Vec<f64> = deformed.iter().map(|p| p.pos[2]).collect();

                let loc_aos = deposit_extensive_scalar_global(
                    &sub_mesh,
                    &global,
                    &deformed,
                    &base_areas,
                    &mut sv_aos,
                    pcfg,
                );
                let loc_soa = deposit_extensive_scalar_soa_global(
                    &sub_mesh,
                    &global,
                    &px,
                    &py,
                    &pz,
                    &base_areas,
                    &mut sv_soa,
                    pcfg,
                );
                assert_eq!(loc_aos.to_bits(), loc_soa.to_bits());
                assert_eq!(sv_aos, sv_soa);

                let global_area = comm.all_reduce_sum_f64(loc_aos);
                let rel_err = relative_volume_error(global_area, expected_area);
                assert!(
                    rel_err < 1e-14,
                    "rank {rank}/{size} {kernel:?} step {step}: rel_err={rel_err:.3e}"
                );
            }
        }
    }

    // 2. MPI 2x compaction invariance, order-invariance, and PorousSpeciesState parity.
    let box_cfg = make_mesh_cfg(16, 4, 4, [0.16, 0.04, 0.04]);
    let box_global = GlobalUniformGrid::from_mesh_config(&box_cfg);
    let sub_box = UniformMesh::from_config_decomposed(&box_cfg, decomp, coords);
    let ser_box = UniformMesh::from_config(&box_cfg);
    let offset = box_global.local_offset(&sub_box);
    let local_dims = sub_box.dims();
    let ng = sub_box.n_ghost();

    let phi_0 = 0.08;
    let s_v0 = 4.0 * phi_0 / d_f0;
    let pts_0 = make_block_points([0.0, 0.0, 0.0], [0.16, 0.04, 0.04], [32, 8, 8], phi_0);
    let areas_0: Vec<f64> = pts_0.iter().map(|p| 4.0 * p.volume / d_f0).collect();

    let pts_compact: Vec<PeriPoint> = pts_0
        .iter()
        .map(|p| {
            let mut q = *p;
            q.pos[0] *= 0.5;
            q
        })
        .collect();
    let pts_path_a: Vec<PeriPoint> = pts_compact
        .iter()
        .map(|p| {
            let mut q = *p;
            q.volume *= 0.5;
            q
        })
        .collect();
    let areas_path_a: Vec<f64> = areas_0.iter().map(|&a| a / SQRT_2).collect();

    let pts_path_b: Vec<PeriPoint> = pts_0
        .iter()
        .map(|p| {
            let mut q = *p;
            q.volume *= 0.5;
            q.pos[0] *= 0.5;
            q
        })
        .collect();
    let areas_path_b: Vec<f64> = areas_0.iter().map(|&a| a / SQRT_2).collect();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::QuadraticBSpline,
        wrap: BoundaryWrap::NONE,
        eps_min: 1e-6,
    };

    let mut por_0 = PorosityField::default();
    let mut sv_0 = Vec::new();
    deposit_solid_fraction_global(&sub_box, &box_global, &pts_0, &mut por_0, pcfg);
    deposit_extensive_scalar_global(&sub_box, &box_global, &pts_0, &areas_0, &mut sv_0, pcfg);

    let mut por_c = PorosityField::default();
    let mut sv_c = Vec::new();
    deposit_solid_fraction_global(&sub_box, &box_global, &pts_compact, &mut por_c, pcfg);
    deposit_extensive_scalar_global(&sub_box, &box_global, &pts_compact, &areas_0, &mut sv_c, pcfg);

    let mut por_a = PorosityField::default();
    let mut sv_a = Vec::new();
    deposit_solid_fraction_global(&sub_box, &box_global, &pts_path_a, &mut por_a, pcfg);
    let loc_a = deposit_extensive_scalar_global(
        &sub_box,
        &box_global,
        &pts_path_a,
        &areas_path_a,
        &mut sv_a,
        pcfg,
    );

    let mut por_b = PorosityField::default();
    let mut sv_b = Vec::new();
    deposit_solid_fraction_global(&sub_box, &box_global, &pts_path_b, &mut por_b, pcfg);
    let loc_b = deposit_extensive_scalar_global(
        &sub_box,
        &box_global,
        &pts_path_b,
        &areas_path_b,
        &mut sv_b,
        pcfg,
    );

    let expected_ox_area = neumaier_sum(&areas_path_a);
    assert!(relative_volume_error(comm.all_reduce_sum_f64(loc_a), expected_ox_area) < 1e-14);
    assert!(relative_volume_error(comm.all_reduce_sum_f64(loc_b), expected_ox_area) < 1e-14);

    let mut ser_por_a = PorosityField::default();
    let mut ser_sv_a = Vec::new();
    deposit_solid_fraction_global(&ser_box, &box_global, &pts_path_a, &mut ser_por_a, pcfg);
    deposit_extensive_scalar_global(
        &ser_box,
        &box_global,
        &pts_path_a,
        &areas_path_a,
        &mut ser_sv_a,
        pcfg,
    );

    let jj = TwoStateFiberPermeability::jackson_james(0.1).with_shielding(
        ContactShielding::Exponential {
            alpha: 1.5,
            min_factor: 0.1,
        },
    );
    let kc = TwoStateFiberPermeability::kozeny_carman(5.0, 0.1);

    for lk in 0..local_dims[2] {
        for lj in 0..local_dims[1] {
            for li in 0..local_dims[0] {
                let gi = offset[0] + li;
                let gj = offset[1] + lj;
                let gk = offset[2] + lk;
                let c_sub = sub_box.idx_raw(li + ng, lj + ng, lk + ng);
                let c_ser = ser_box.idx_raw(gi + ng, gj + ng, gk + ng);

                assert_eq!(por_a.phi[c_sub].to_bits(), ser_por_a.phi[c_ser].to_bits());
                assert_eq!(sv_a[c_sub].to_bits(), ser_sv_a[c_ser].to_bits());

                if (2..6).contains(&gi) {
                    // 2x pure compaction invariance
                    let df_c = effective_cylinder_diameter(por_c.phi[c_sub], sv_c[c_sub]).unwrap();
                    assert!((df_c - d_f0).abs() / d_f0 < 1e-14);

                    // Order-invariance
                    assert!((por_a.phi[c_sub] - por_b.phi[c_sub]).abs() < 1e-15);
                    assert!((sv_a[c_sub] - sv_b[c_sub]).abs() < 1e-15 * sv_a[c_sub]);
                    assert!((por_a.phi[c_sub] - phi_0).abs() / phi_0 < 1e-14);
                    assert!((sv_a[c_sub] - SQRT_2 * s_v0).abs() / (SQRT_2 * s_v0) < 1e-14);
                    let df_a = effective_cylinder_diameter(por_a.phi[c_sub], sv_a[c_sub]).unwrap();
                    assert!((df_a - d_f0 / SQRT_2).abs() / (d_f0 / SQRT_2) < 1e-14);

                    for law in [&jj, &kc] {
                        let k0 = law.permeability(por_0.phi[c_sub], sv_0[c_sub]).unwrap();
                        let ka = law.permeability(por_a.phi[c_sub], sv_a[c_sub]).unwrap();
                        let kb = law.permeability(por_b.phi[c_sub], sv_b[c_sub]).unwrap();
                        assert!((ka - kb).abs() <= 1e-15 * ka);
                        assert!((ka - 0.5 * k0).abs() / (0.5 * k0) < 1e-14);
                    }
                }
            }
        }
    }

    // 3. MPI PorousSpeciesState::specific_surface_area parity in assemble_porous_species_rhs.
    let species = vec![
        SpeciesProperties::constant_diffusivity("Ox", 0.032, 0.0),
        SpeciesProperties::constant_diffusivity("Prod", 0.028, 0.0),
    ];
    let y_init = vec![0.3, 0.7];
    let sp_cfg = PorousSpeciesConfig::new(species, y_init.clone())
        .with_diffusivity(PorousDiffusivityModel::DirectReference)
        .with_reaction(MpiSurfaceReaction {
            k_surf: 1.5e-5,
            solid_ratio: 0.5,
        });

    let mut sub_sp = PorousSpeciesState::new(2, sub_box.n_cells_total());
    sub_sp.init_uniform(&por_a, 1.1, [0.0; 3], 800.0, 101_325.0, &y_init);
    sub_sp.specific_surface_area.copy_from_slice(&sv_a);
    assemble_porous_species_rhs(&sub_box, &mut sub_sp, &mut por_a, &sp_cfg, Some(&comm));

    let mut ser_sp = PorousSpeciesState::new(2, ser_box.n_cells_total());
    ser_sp.init_uniform(&ser_por_a, 1.1, [0.0; 3], 800.0, 101_325.0, &y_init);
    ser_sp.specific_surface_area.copy_from_slice(&ser_sv_a);
    assemble_porous_species_rhs(&ser_box, &mut ser_sp, &mut ser_por_a, &sp_cfg, None);

    for lk in 0..local_dims[2] {
        for lj in 0..local_dims[1] {
            for li in 0..local_dims[0] {
                let gi = offset[0] + li;
                let gj = offset[1] + lj;
                let gk = offset[2] + lk;
                let c_sub = sub_box.idx_raw(li + ng, lj + ng, lk + ng);
                let c_ser = ser_box.idx_raw(gi + ng, gj + ng, gk + ng);
                assert!(
                    (sub_sp.omega_solid[c_sub] - ser_sp.omega_solid[c_ser]).abs() <= 1e-15,
                    "MPI omega_solid parity mismatch at ({gi},{gj},{gk})"
                );
                assert!(
                    (sub_sp.rhs[c_sub] - ser_sp.rhs[c_ser]).abs() <= 1e-15,
                    "MPI rhs parity mismatch at ({gi},{gj},{gk})"
                );
            }
        }
    }

    grass_mpi::finalize_mpi();
}
