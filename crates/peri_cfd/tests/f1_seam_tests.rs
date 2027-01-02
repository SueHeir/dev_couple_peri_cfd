mod common;

use std::f64::consts::PI;

use cfd_boundary::{BoundaryRegistry, Periodic, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Rusanov;
use cfd_solver::{
    CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin,
};
use cfd_state::{CfdState, PrimVar};
use common::mpi_test_guard;
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, FvMesh, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::ResMut;
use peri_atom::{PeriAtomPlugin, PeriLatticePlugin};
use peri_cfd::prelude::*;
use soil_core::{
    Atom, CommunicationPlugin, Config, DomainPlugin, GroupPlugin, NeighborPlugin,
    ParticleSimScheduleSet, RunPlugin, ScheduleSetupSet,
};
use soil_verlet::VelocityVerletPlugin;

fn rank_pos(rank: i32, d: [i32; 3]) -> [i32; 3] {
    [rank % d[0], (rank / d[0]) % d[1], rank / (d[0] * d[1])]
}

fn make_mesh_cfg(nx: usize, ny: usize, nz: usize, hi: Vec3) -> UniformMeshConfig {
    UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: hi,
        ..Default::default()
    }
}

fn make_block_points(
    lo: Vec3,
    hi: Vec3,
    n: [usize; 3],
    target_phi: f64,
) -> Vec<PeriPoint> {
    let total_block_vol = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    let count = n[0] * n[1] * n[2];
    let vp = target_phi * total_block_vol / count as f64;
    let dx = [
        (hi[0] - lo[0]) / n[0] as f64,
        (hi[1] - lo[1]) / n[1] as f64,
        (hi[2] - lo[2]) / n[2] as f64,
    ];
    let mut pts = Vec::with_capacity(count);
    let mut id = 1u64;
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                pts.push(PeriPoint {
                    id,
                    pos: [
                        lo[0] + (i as f64 + 0.5) * dx[0],
                        lo[1] + (j as f64 + 0.5) * dx[1],
                        lo[2] + (k as f64 + 0.5) * dx[2],
                    ],
                    vel: [0.0; 3],
                    volume: vp,
                });
                id += 1;
            }
        }
    }
    pts
}

#[test]
fn volume_conservation_static_and_deforming() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = make_mesh_cfg(16, 12, 8, [1.0, 0.75, 0.5]);
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let base_pts = make_block_points([0.1, 0.1, 0.05], [0.85, 0.65, 0.45], [10, 8, 6], 0.14);
    let total_v_pts: f64 = base_pts.iter().map(|p| p.volume).sum();

    for &kernel in &[DepositionKernel::NearestCell, DepositionKernel::Trilinear] {
        for &wrap in &[BoundaryWrap::NONE, BoundaryWrap::ALL] {
            let pcfg = PorosityConfig {
                kernel,
                wrap,
                eps_min: 1e-6,
            };
            let mut por = PorosityField::default();

            for step in 0..10 {
                let phase = 0.25 * step as f64;
                let deformed: Vec<PeriPoint> = base_pts
                    .iter()
                    .map(|p| {
                        let mut q = *p;
                        q.pos[0] += 0.05 * (2.0 * PI * p.pos[0] + phase).sin();
                        q.pos[1] += 0.04 * (2.0 * PI * p.pos[1] - phase).cos();
                        q.pos[2] += 0.03 * (2.0 * PI * p.pos[2] + 0.5 * phase).sin();
                        q
                    })
                    .collect();

                let stats = deposit_solid_fraction(&mesh, &deformed, &mut por, pcfg);
                assert_eq!(stats.clamped_cells, 0, "no cell should clamp at phi=0.14");
                let err = relative_volume_error(stats.deposited_volume_local, total_v_pts);
                assert!(
                    err < 1e-14,
                    "volume conservation violated for {kernel:?} {wrap:?} step {step}: err={err:.3e}"
                );
                let v_mesh = total_solid_volume(&mesh, &por);
                assert!(relative_volume_error(v_mesh, total_v_pts) < 1e-14);
            }
        }
    }
}

#[test]
fn volume_conservation_decomposed_ranks_matches_serial() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = make_mesh_cfg(16, 12, 8, [1.0, 0.75, 0.5]);
    let global = GlobalUniformGrid::from_mesh_config(&cfg_mesh);
    let serial_mesh = UniformMesh::from_config(&cfg_mesh);

    let mut pts = make_block_points([0.02, 0.02, 0.02], [0.98, 0.73, 0.48], [12, 9, 6], 0.15);
    // Apply a large shear/compression deformation so points straddle rank seams.
    for p in &mut pts {
        p.pos[0] += 0.07 * (2.0 * PI * p.pos[1] / 0.75).sin();
        p.pos[1] += 0.05 * (2.0 * PI * p.pos[0]).cos();
    }
    let total_v_pts: f64 = pts.iter().map(|p| p.volume).sum();

    let pcfg = PorosityConfig {
        kernel: DepositionKernel::Trilinear,
        wrap: BoundaryWrap::ALL,
        eps_min: 1e-6,
    };
    let mut serial_por = PorosityField::default();
    let serial_stats = deposit_solid_fraction(&serial_mesh, &pts, &mut serial_por, pcfg);
    assert!(relative_volume_error(serial_stats.deposited_volume_local, total_v_pts) < 1e-14);

    for &decomp in &[[2, 1, 1], [2, 2, 1], [2, 2, 2]] {
        let n_ranks = (decomp[0] * decomp[1] * decomp[2]) as usize;
        let mut sum_vol = 0.0;
        let mut max_phi_diff = 0.0f64;

        for rank in 0..n_ranks {
            let sub_mesh = UniformMesh::from_config_decomposed(
                &cfg_mesh,
                decomp,
                rank_pos(rank as i32, decomp),
            );
            let mut sub_por = PorosityField::default();
            let stats = deposit_solid_fraction_global(&sub_mesh, &global, &pts, &mut sub_por, pcfg);
            sum_vol += stats.deposited_volume_local;

            let off = global.local_offset(&sub_mesh);
            let ld = sub_mesh.dims();
            let ng_s = serial_mesh.n_ghost();
            let ng_r = sub_mesh.n_ghost();
            for k in 0..ld[2] {
                for j in 0..ld[1] {
                    for i in 0..ld[0] {
                        let c_r = sub_mesh.idx_raw(i + ng_r, j + ng_r, k + ng_r);
                        let c_s = serial_mesh.idx_raw(
                            off[0] + i + ng_s,
                            off[1] + j + ng_s,
                            off[2] + k + ng_s,
                        );
                        max_phi_diff = max_phi_diff.max((sub_por.phi[c_r] - serial_por.phi[c_s]).abs());
                    }
                }
            }
        }

        let rel_err = relative_volume_error(sum_vol, total_v_pts);
        assert!(
            rel_err < 1e-14,
            "decomposed {decomp:?} volume error too large: {rel_err:.3e}"
        );
        assert!(
            max_phi_diff < 1e-15,
            "decomposed {decomp:?} cell phi differs from serial by {max_phi_diff:.3e}"
        );
    }
}

#[test]
fn adjoint_interpolation_exact_constants_linear_and_duality() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = make_mesh_cfg(16, 12, 8, [1.0, 0.75, 0.5]);
    let mesh = UniformMesh::from_config(&cfg_mesh);
    let eos = IdealGas::air();

    let mut por = PorosityField::default();
    // Sharp step in porosity across x = 0.5
    por.set_prescribed(&mesh, |x| if x[0] < 0.5 { 0.80 } else { 1.0 });

    let mut state = CfdState::default();
    use field_core::FieldData;
    state.resize(mesh.n_cells_total());

    // 1. Uniform intrinsic state across sharp porosity jump
    let prim0 = PrimVar::new(1.225, 15.0, -4.0, 2.5, 101_325.0, 101_325.0 / (1.225 * R_GAS));
    let u0 = eos.prim_to_cons(&prim0);
    for c in 0..mesh.n_cells_total() {
        state.u[c] = u0 * por.eps[c];
    }

    let pts = make_block_points([0.15, 0.15, 0.1], [0.85, 0.6, 0.4], [7, 5, 4], 0.1);
    let pcfg = PorosityConfig::default();
    let gas = interpolate_gas_to_points(&mesh, &state, &por, &eos, &pts, pcfg);
    for g in &gas {
        assert!((g.rho - prim0.rho).abs() < 1e-12);
        assert!((g.vel[0] - prim0.u).abs() < 1e-12);
        assert!((g.vel[1] - prim0.v).abs() < 1e-12);
        assert!((g.vel[2] - prim0.w).abs() < 1e-12);
        assert!((g.p - prim0.p).abs() < 1e-9);
        assert!(g.grad_p[0].abs() < 1e-9 && g.grad_p[1].abs() < 1e-9 && g.grad_p[2].abs() < 1e-9);
    }

    // 2. Linear intrinsic pressure p(x) = p0 + a*x + b*y + c*z
    let a = [1200.0, -800.0, 500.0];
    for c in 0..mesh.n_cells_total() {
        let x = mesh.cell_centroid(c);
        let p = 101_325.0 + a[0] * x[0] + a[1] * x[1] + a[2] * x[2];
        let t = p / (prim0.rho * R_GAS);
        let u_intr = eos.prim_to_cons(&PrimVar::new(prim0.rho, 0.0, 0.0, 0.0, p, t));
        state.u[c] = u_intr * por.eps[c];
    }
    let gas_lin = interpolate_gas_to_points(&mesh, &state, &por, &eos, &pts, pcfg);
    for (p, g) in pts.iter().zip(gas_lin.iter()) {
        let p_exact = 101_325.0 + a[0] * p.pos[0] + a[1] * p.pos[1] + a[2] * p.pos[2];
        assert!((g.p - p_exact).abs() < 1e-8, "linear p mismatch: {} vs {}", g.p, p_exact);
        for (d, &a_d) in a.iter().enumerate() {
            assert!(
                (g.grad_p[d] - a_d).abs() < 1e-7,
                "grad_p[{d}] mismatch: {} vs {}",
                g.grad_p[d],
                a_d
            );
        }
    }

    // 3. Exact discrete adjointness: Σ_p V_p * (I q)_p == Σ_c (D V)_c * q_c
    let mut por_dep = PorosityField::default();
    deposit_solid_fraction(&mesh, &pts, &mut por_dep, pcfg);
    // Use intrinsic pressure as cell scalar q_c
    let mut lhs = 0.0;
    for (p, g) in pts.iter().zip(gas_lin.iter()) {
        lhs += p.volume * g.p;
    }
    let mut rhs = 0.0;
    for (c, &sv) in por_dep.solid_vol.iter().enumerate().take(mesh.n_cells_total()) {
        if mesh.is_local_cell(c) {
            let p_c = cell_intrinsic_pressure(&state, &por, &eos, c);
            rhs += sv * p_c;
        }
    }
    let rel = (lhs - rhs).abs() / rhs.abs().max(1e-30);
    assert!(rel < 1e-14, "discrete adjointness violated: rel={rel:.3e}");
}

#[test]
fn grass_multi_host_roundtrip_and_moving_solid() {
    let _mpi = mpi_test_guard();
    let cfg_mesh = make_mesh_cfg(10, 6, 4, [1.0, 0.6, 0.4]);
    let pts = make_block_points([0.15, 0.15, 0.1], [0.55, 0.45, 0.3], [5, 3, 2], 0.14);
    let total_v_pts: f64 = pts.iter().map(|p| p.volume).sum();

    // Build PD sub-App (SOIL Atom + PeriAtom + prescribed velocity advance)
    let mut pts_moving = pts.clone();
    for p in &mut pts_moving {
        p.vel = [2.0, 0.5, -0.25];
    }
    let mut peri = build_peri_subapp(&pts_moving, 1000.0, 0.01);
    peri.add_plugins(VelocityVerletPlugin::new());

    // Simple prescribed-motion system on PD sub-App so points translate across cells
    fn zero_force(mut atoms: ResMut<Atom>) {
        for i in 0..atoms.nlocal() as usize {
            atoms.force[i] = [0.0; 3];
        }
    }
    peri.add_update_system(zero_force, ParticleSimScheduleSet::Force);

    // Build CFD sub-App (quiescent uniform gas)
    let rho0 = 1.2;
    let p0 = 101_325.0;
    let t0 = p0 / (rho0 * R_GAS);
    let init = move |_x: Vec3| {
        let eos = IdealGas::air();
        eos.prim_to_cons(&PrimVar::new(rho0, 0.0, 0.0, 0.0, p0, t0))
    };
    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(init))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::pure_gas());

    // Add a lightweight system that scales CfdState.u to U_eps = eps * U_intr0
    // so interpolation sees uniform intrinsic state as points move.
    fn sync_uniform_state(
        mesh: grass_scheduler::Res<UniformMesh>,
        reg: grass_scheduler::Res<FieldRegistry>,
        eos: grass_scheduler::Res<cfd_eos::EosResource>,
    ) {
        let mut state = reg.expect_mut::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let u0 = eos
            .0
            .prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, 101_325.0, 101_325.0 / (1.2 * R_GAS)));
        for c in 0..mesh.n_cells_total() {
            state.u[c] = u0 * por.eps[c];
        }
    }
    cfd.add_update_system(sync_uniform_state, field_core::MeshScheduleSet::Flux);

    let mut parent = couple_peri_cfd(peri, cfd, PorosityConfig::default());

    let x0_before = inspect_subapp_resource::<Atom, f64>(&parent, "peri", |a| a.pos[0][0]);
    for _step in 0..10 {
        parent.run();
        let stats = read_subapp_resource::<DepositionStats>(&parent, "cfd");
        let err = relative_volume_error(stats.deposited_volume_local, total_v_pts);
        assert!(err < 1e-14, "grass_multi volume conservation err={err:.3e}");
        let n_gas = inspect_subapp_resource::<InterpolatedGasField, usize>(&parent, "peri", |g| {
            g.states.len()
        });
        assert_eq!(n_gas, pts.len());
        let p_interp = inspect_subapp_resource::<InterpolatedGasField, f64>(&parent, "peri", |g| {
            g.states[0].p
        });
        assert!((p_interp - p0).abs() < 1e-9);
    }
    let x0_after = inspect_subapp_resource::<Atom, f64>(&parent, "peri", |a| a.pos[0][0]);
    assert!(
        (x0_after - x0_before - 0.2).abs() < 1e-12,
        "PD point should have moved across cells: before={x0_before}, after={x0_after}"
    );
}

#[test]
fn freestream_preservation_and_negative_control() {
    let _mpi = mpi_test_guard();
    fn run_case(u_inf: f64, enable_nozzle: bool, muscl: bool) -> (f64, f64, f64) {
        let cfg_mesh = make_mesh_cfg(24, 24, 1, [1.0, 1.0, 0.1]);
        let rho0 = 1.2;
        let p0 = 101_325.0;
        let t0 = p0 / (rho0 * R_GAS);

        // Porous slab parallel to x: ε = 0.75 for 0.25 <= y <= 0.75, else 1.0.
        // If u_inf == 0, make it a 2D central block [0.25, 0.75]^2!
        let eps_fn = move |x: Vec3| {
            if u_inf == 0.0 {
                if x[0] >= 0.25 && x[0] <= 0.75 && x[1] >= 0.25 && x[1] <= 0.75 {
                    0.70
                } else {
                    1.0
                }
            } else if x[1] >= 0.25 && x[1] <= 0.75 {
                0.75
            } else {
                1.0
            }
        };

        let init = move |x: Vec3| {
            let eos = IdealGas::air();
            let u_intr = eos.prim_to_cons(&PrimVar::new(rho0, u_inf, 0.0, 0.0, p0, t0));
            u_intr * eps_fn(x)
        };

        let mut bcs = BoundaryRegistry::default();
        bcs.set(BoundarySide::XLo, Periodic);
        bcs.set(BoundarySide::XHi, Periodic);
        bcs.set(BoundarySide::YLo, Periodic);
        bcs.set(BoundarySide::YHi, Periodic);
        bcs.set(BoundarySide::ZLo, SlipWall);
        bcs.set(BoundarySide::ZHi, SlipWall);

        let mut app = App::new();
        app.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
            .add_plugins(CfdStatePlugin::new(init))
            .add_plugins(IdealGasPlugin)
            .add_plugins(PorosityPlugin::prescribed(eps_fn))
            .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
            .add_plugins(IntegratorPlugin::rk3())
            .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
                cfl: 0.4,
                fixed_dt: None,
                viscous: false,
            }));
        if muscl {
            app.add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
                Rusanov,
                IntrinsicLimiter::MonotonizedCentral,
            ));
        } else {
            app.add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
        }
        {
            let cfg_cell = app
                .get_mut_resource(std::any::TypeId::of::<VolumeAveragedConfig>())
                .unwrap();
            cfg_cell
                .borrow_mut()
                .downcast_mut::<VolumeAveragedConfig>()
                .unwrap()
                .enable_nozzle_term = enable_nozzle;
        }

        app.prepare();
        // 30 full RK3 steps (90 substeps)
        for _ in 0..90 {
            app.run();
        }

        let mesh = app.get_resource_ref::<UniformMesh>().unwrap();
        let reg = app.get_resource_ref::<FieldRegistry>().unwrap();
        let state = reg.expect::<CfdState>("CfdState");
        let por = reg.expect::<PorosityField>("PorosityField");
        let eos = IdealGas::air();

        let mut max_drho = 0.0f64;
        let mut max_du = 0.0f64;
        let mut max_dp = 0.0f64;
        for c in 0..mesh.n_cells_total() {
            if !mesh.is_local_cell(c) {
                continue;
            }
            let u_intr = state.u[c] * (1.0 / por.eps[c]);
            let prim = eos.cons_to_prim(&u_intr);
            max_drho = max_drho.max((prim.rho - rho0).abs() / rho0);
            let du = ((prim.u - u_inf).powi(2) + prim.v.powi(2) + prim.w.powi(2)).sqrt();
            max_du = max_du.max(du);
            max_dp = max_dp.max((prim.p - p0).abs() / p0);
        }
        (max_drho, max_du, max_dp)
    }

    // Quiescent sharp 2D block, 1st-order & 2nd-order MUSCL
    for &muscl in &[false, true] {
        let (drho, du, dp) = run_case(0.0, true, muscl);
        assert!(drho < 1e-13, "quiescent drho={drho:.3e} muscl={muscl}");
        assert!(du < 1e-11, "quiescent du={du:.3e} muscl={muscl}");
        assert!(dp < 1e-13, "quiescent dp={dp:.3e} muscl={muscl}");
    }

    // Uniform flow u=50 m/s parallel to sharp porous slab, 2nd-order MUSCL
    let (drho, du, dp) = run_case(50.0, true, true);
    assert!(drho < 1e-13, "parallel drho={drho:.3e}");
    assert!(du < 1e-11, "parallel du={du:.3e}");
    assert!(dp < 1e-13, "parallel dp={dp:.3e}");

    // Negative control: omitting p*grad(eps) MUST break free-stream preservation
    let (drho_bad, du_bad, dp_bad) = run_case(50.0, false, true);
    assert!(
        dp_bad > 1e-2 && du_bad > 1.0 && drho_bad > 1e-2,
        "negative control should fail loudly: drho={drho_bad:.3e}, du={du_bad:.3e}, dp={dp_bad:.3e}"
    );
}

#[derive(Default, Clone, Copy)]
struct SetupRunCounter {
    setup_runs: usize,
    post_setup_runs: usize,
}

fn count_setup_run(mut c: ResMut<SetupRunCounter>) {
    c.setup_runs += 1;
}

fn count_post_setup_run(mut c: ResMut<SetupRunCounter>) {
    c.post_setup_runs += 1;
}

fn build_plugin_soil_subapp_4x4() -> App {
    let toml_cfg = r#"
[comm]
processors_x = 1
processors_y = 1
processors_z = 1

[domain]
x_low = 0.0
x_high = 1.0
y_low = 0.0
y_high = 1.0
z_low = 0.0
z_high = 0.25
boundary_x = "fixed"
boundary_y = "fixed"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = 0.4
every = 1
sort_every = 0

[dev_soil_peri]
horizon = 0.3

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [1.0, 1.0, 0.25]
spacing = 0.25
dim = 2

[run]
steps = 10
dt = 1.0e-5
thermo = 10
"#;
    let mut peri = App::new();
    peri.add_resource(Config::from_str(toml_cfg));
    peri.add_resource(SetupRunCounter::default());
    peri.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin);
    peri.add_setup_system(count_setup_run, ScheduleSetupSet::Setup);
    peri.add_setup_system(count_post_setup_run, ScheduleSetupSet::PostSetup);
    peri
}

fn build_minimal_cfd_subapp_with_setup_counter() -> App {
    let cfg_mesh = make_mesh_cfg(4, 4, 1, [1.0, 1.0, 0.25]);
    let mut bcs = BoundaryRegistry::default();
    bcs.set(BoundarySide::XLo, Periodic);
    bcs.set(BoundarySide::XHi, Periodic);
    bcs.set(BoundarySide::YLo, Periodic);
    bcs.set(BoundarySide::YHi, Periodic);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_resource(SetupRunCounter::default());
    cfd.add_plugins(FieldDefaultPlugins { mesh: cfg_mesh })
        .add_plugins(CfdStatePlugin::new(|_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(1.2, 0.0, 0.0, 0.0, 101_325.0, 300.0))
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(|_| 0.9))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::euler())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.3,
            fixed_dt: Some(1.0e-5),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedFluxPlugin::<UniformMesh>::new(Rusanov));
    cfd.add_setup_system(count_setup_run, ScheduleSetupSet::Setup);
    cfd.add_setup_system(count_post_setup_run, ScheduleSetupSet::PostSetup);
    cfd
}

#[test]
fn couple_peri_cfd_prepares_plugin_backed_subapps_exactly_once() {
    let _mpi = mpi_test_guard();
    let peri = build_plugin_soil_subapp_4x4();
    let cfd = build_minimal_cfd_subapp_with_setup_counter();
    let mut parent = couple_peri_cfd(peri, cfd, PorosityConfig::default());

    let peri_counts = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts.setup_runs, 1, "peri Setup ran more than once");
    assert_eq!(
        peri_counts.post_setup_runs, 1,
        "peri PostSetup ran more than once"
    );
    assert_eq!(cfd_counts.setup_runs, 1, "cfd Setup ran more than once");
    assert_eq!(
        cfd_counts.post_setup_runs, 1,
        "cfd PostSetup ran more than once"
    );

    let nlocal_before = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(
        nlocal_before, 16,
        "PeriLatticePlugin should insert 4x4=16 points once, not 32"
    );

    // Ticking the parent must not re-run sub-App Setup schedules.
    parent.run();
    parent.run();

    let peri_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts_after.setup_runs, 1);
    assert_eq!(peri_counts_after.post_setup_runs, 1);
    assert_eq!(cfd_counts_after.setup_runs, 1);
    assert_eq!(cfd_counts_after.post_setup_runs, 1);

    let nlocal_after = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(nlocal_after, 16);
    let exported = inspect_subapp_resource::<PeriPointSet, usize>(&parent, "cfd", |s| {
        s.points.len()
    });
    assert_eq!(exported, 16);
}

#[test]
fn couple_peri_cfd_momentum_prepares_plugin_backed_subapps_exactly_once() {
    let _mpi = mpi_test_guard();
    let peri = build_plugin_soil_subapp_4x4();
    let cfd = build_minimal_cfd_subapp_with_setup_counter();
    let mut parent = couple_peri_cfd_momentum(
        peri,
        cfd,
        PorosityConfig::default(),
        DragConfig::default(),
        PointPermeability::uniform(PermeabilityLaw::Constant {
            permeability: 1.0e-8,
            forchheimer: 0.0,
        }),
        1,
    );

    let peri_counts = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts.setup_runs, 1, "peri Setup ran more than once");
    assert_eq!(
        peri_counts.post_setup_runs, 1,
        "peri PostSetup ran more than once"
    );
    assert_eq!(cfd_counts.setup_runs, 1, "cfd Setup ran more than once");
    assert_eq!(
        cfd_counts.post_setup_runs, 1,
        "cfd PostSetup ran more than once"
    );

    let nlocal_before = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(
        nlocal_before, 16,
        "PeriLatticePlugin should insert 4x4=16 points once, not 32"
    );

    // Ticking the parent must not re-run sub-App Setup schedules.
    parent.run();
    parent.run();

    let peri_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "peri");
    let cfd_counts_after = read_subapp_resource::<SetupRunCounter>(&parent, "cfd");
    assert_eq!(peri_counts_after.setup_runs, 1);
    assert_eq!(peri_counts_after.post_setup_runs, 1);
    assert_eq!(cfd_counts_after.setup_runs, 1);
    assert_eq!(cfd_counts_after.post_setup_runs, 1);

    let nlocal_after = inspect_subapp_resource::<Atom, u32>(&parent, "peri", |a| a.nlocal());
    assert_eq!(nlocal_after, 16);
    let exported = inspect_subapp_resource::<PeriPointSet, usize>(&parent, "cfd", |s| {
        s.points.len()
    });
    assert_eq!(exported, 16);
}
