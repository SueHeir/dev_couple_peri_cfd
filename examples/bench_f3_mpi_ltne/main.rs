//! Rung F3 MPI Decomposition Invariance Gate: 1/2/4-rank (`1×1×1`, `2×1×1`,
//! `2×2×1`) two-way coupled LTNE heat exchange (`PeriThermalPlugin` + `peri_cfd`
//! heat) across both `Trilinear` (B1) and `QuadraticBSpline` (B2) kernels.
//!
//! Exercises the full `grass_multi` thermal coupling seam
//! (`couple_peri_cfd_thermal`) with live SOIL MPI ghost exchange in
//! `PeriThermalPlugin` (including odd-reflected `FixedLayerMode::Mirror`) and
//! MPI-routed cross-rank coupling (`feature = "mpi-routing"` in
//! `crates/peri_cfd/src/seam.rs`) across serial (no MPI feature) and live
//! OpenMPI runs at `1`, `2`, and `4` ranks:
//!
//! 1. **Gate 1 (`SLAB`, `SLAB_PROFILE`)**: Steady 2-D throughflow LTNE porous
//!    slab (`24 × 16 × 1`; `1×1×1`, `2×1×1`, `2×2×1`) coupling volume-averaged
//!    compressible Euler (`Hllc` + `VanAlbada` MUSCL + `TVD-RK3`),
//!    `WakaoKaguei` volumetric heat transfer, and nonlocal `PeriThermalPlugin`
//!    conduction (`dim = 2`, `surface_correction = true`, odd-reflected
//!    `FixedLayerMode::Mirror` hot back face at `x = L`). The SOIL domain
//!    includes the `2 * m_ratio` fictitious mirror collar, so SOIL and CFD
//!    rank cuts in `x` are intentionally misaligned. Verifies:
//!    - `T_g(x)` and `T_s(x)` L2 errors vs. `steady_ltne_slab_analytic`,
//!    - global steady energy balance `|q_cond_in - q_adv_num| / |q_adv_ex|`,
//!    - exact interphase heat-exchange symmetry `|Σ_p Q̇_{gs,p} + Σ_c V_c S_{E,c}| / |Σ_p Q̇_{gs,p}|`,
//!    - `y`-uniformity across the `2×2×1` `y` rank boundary, and
//!    - 1/2/4-rank invariance vs. serial across both `Trilinear` and `B2`.
//!
//! 2. **Gate 2 (`SCHUMANN`, `SCHUMANN_SNAP`, `SCHUMANN_PROFILE`, `SCHUMANN_BT`)**:
//!    Transient 2-D zero-conduction Schumann (1929) step-response benchmark
//!    (`24 × 16 × 1`; `1×1×1`, `2×1×1`, `2×2×1`; `NTU = 2.0`, `WakaoKaguei`,
//!    `z_max = 2.0`) with asymmetric SOIL domain bounds so PD and CFD `x` rank
//!    cuts are misaligned. Verifies:
//!    - spatial snapshot (`z_ref ∈ {1.0, 2.0}`) and outlet breakthrough L2
//!      errors vs. `schumann_analytic`,
//!    - exact interphase heat-exchange symmetry at every step,
//!    - `y`-uniformity across the `2×2×1` `y` rank boundary, and
//!    - 1/2/4-rank invariance vs. serial across both `Trilinear` and `B2`.

use std::time::Instant;

use cfd_boundary::{BoundaryRegistry, SlipWall, StructuredBoundaryPlugin};
use cfd_eos::{Eos, IdealGas};
use cfd_riemann::Hllc;
use cfd_solver::{CfdStatePlugin, IdealGasPlugin, IntegratorPlugin, SolverConfig, SolverPlugin};
use cfd_state::{CfdState, PrimVar};
use field_core::{
    BoundarySide, FieldDefaultPlugins, FieldRegistry, StructuredMesh, UniformMesh,
    UniformMeshConfig, Vec3,
};
use grass_app::prelude::*;
use grass_scheduler::prelude::*;
use peri_atom::{PeriAtom, PeriAtomPlugin, PeriLatticePlugin, PeriMaterialTable};
use peri_cfd::prelude::*;
use peri_thermal::{
    compute_min_stable_dt, plane_crossing_heat_flux, PeriThermalAtom, PeriThermalPlugin,
    ThermalConfig, ThermalTagIndex,
};
use soil_core::{
    Atom, AtomDataRegistry, BondStore, CommunicationPlugin, Config, Domain, DomainPlugin,
    GroupPlugin, NeighborPlugin, ParticleSimScheduleSet, RunPlugin, ScheduleSetupSet,
};

#[cfg(feature = "mpi-routing")]
use grass_mpi::{get_mpi_world, CommBackend, MpiCommBackend};

struct CommHandle {
    rank: i32,
    size: i32,
    #[cfg(feature = "mpi-routing")]
    inner: MpiCommBackend,
}

impl CommHandle {
    fn new() -> Self {
        #[cfg(feature = "mpi-routing")]
        {
            let inner = MpiCommBackend::new(get_mpi_world());
            let rank = inner.rank();
            let size = inner.size();
            Self { rank, size, inner }
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            Self { rank: 0, size: 1 }
        }
    }

    fn all_reduce_sum(&self, v: f64) -> f64 {
        #[cfg(feature = "mpi-routing")]
        {
            self.inner.all_reduce_sum_f64(v)
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            v
        }
    }

    fn all_reduce_min(&self, v: f64) -> f64 {
        #[cfg(feature = "mpi-routing")]
        {
            self.inner.all_reduce_min_f64(v)
        }
        #[cfg(not(feature = "mpi-routing"))]
        {
            v
        }
    }

    fn all_reduce_max(&self, v: f64) -> f64 {
        -self.all_reduce_min(-v)
    }
}

fn expected_decomp(size: i32) -> [i32; 3] {
    match size {
        1 => [1, 1, 1],
        2 => [2, 1, 1],
        4 => [2, 2, 1],
        other => panic!("bench_f3_mpi_ltne supports 1, 2, or 4 ranks; got {other}"),
    }
}

/// Resource storing the rank-local back-plane conductive heat flow rate
/// evaluated in `PostForce` while ghost temperatures are guaranteed fresh.
#[derive(Default)]
struct BackPlaneFlux {
    cut_x: f64,
    local_inward_watts: f64,
}

fn record_back_plane_flux(
    atoms: Res<Atom>,
    reg: Res<AtomDataRegistry>,
    table: Res<PeriMaterialTable>,
    cfg: Res<ThermalConfig>,
    mut out: ResMut<BackPlaneFlux>,
) {
    let pd = reg.expect::<PeriAtom>("record_back_plane_flux");
    let th = reg.expect::<PeriThermalAtom>("record_back_plane_flux");
    let bs = reg.expect::<BondStore>("record_back_plane_flux");
    let map = ThermalTagIndex::build(&atoms);
    // Heat flows in -x from the hot mirror collar into the slab; inward flow is -q_pd.
    out.local_inward_watts =
        -plane_crossing_heat_flux(0, out.cut_x, &atoms, &pd, &th, &bs, &table, &cfg, &map);
}

/// Build a SOIL + `PeriThermalPlugin` sub-App from a TOML configuration string,
/// scaling per-point volumes by `phi` and applying an optional linear initial
/// temperature ramp in `PostSetup`.
fn build_peri_thermal_plugin_subapp(
    toml_cfg: &str,
    phi: f64,
    init_ramp: Option<(f64, f64, f64)>,
    back_flux_cut_x: Option<f64>,
) -> App {
    let mut app = App::new();
    app.add_resource(Config::from_str(toml_cfg));
    app.add_plugins(CommunicationPlugin)
        .add_plugins(DomainPlugin)
        .add_plugins(NeighborPlugin)
        .add_plugins(GroupPlugin)
        .add_plugins(RunPlugin)
        .add_plugins(PeriAtomPlugin)
        .add_plugins(PeriLatticePlugin)
        .add_plugins(PeriThermalPlugin);

    // Scale lattice volumes by solid volume fraction `phi` so `V_p = phi * V_cell`
    // before step-0 borders/families build, and optionally initialize a generic
    // linear temperature ramp on physical points.
    app.add_setup_system(
        move |atoms: Res<Atom>, reg: Res<AtomDataRegistry>, cfg: Res<ThermalConfig>| {
            let nlocal = atoms.nlocal() as usize;
            let mut pd = reg.expect_mut::<PeriAtom>("init_peri_ltne");
            let mut th = reg.expect_mut::<PeriThermalAtom>("init_peri_ltne");
            for i in 0..nlocal {
                pd.volume[i] *= phi;
                if let Some((length, t_in, t_hot)) = init_ramp {
                    let in_fixed = cfg.fixed_layers.iter().any(|l| l.contains(pd.ref_pos[i]));
                    if !in_fixed {
                        let frac = (pd.ref_pos[i][0] / length).clamp(0.0, 1.0);
                        th.temperature[i] = t_in + (t_hot - t_in) * frac;
                    }
                }
            }
        },
        ScheduleSetupSet::PostSetup,
    );

    // Inject imported interphase heat source before `PeriThermalPlugin`'s
    // ghost sync and heat-rate evaluation.
    app.add_update_system(
        apply_interphase_heat_source_system.before("peri_thermal_ghost_sync"),
        ParticleSimScheduleSet::PreForce,
    );

    if let Some(cut_x) = back_flux_cut_x {
        app.add_resource(BackPlaneFlux {
            cut_x,
            local_inward_watts: 0.0,
        });
        app.add_update_system(record_back_plane_flux, ParticleSimScheduleSet::PostForce);
    }

    app
}

/// Gather global `y`-averaged axial gas temperature, solid temperature,
/// `y`-uniformity spread, and axial mass flux across all MPI ranks.
#[allow(clippy::too_many_arguments)]
fn gather_axial_profiles(
    parent: &App,
    comm: &CommHandle,
    global: &GlobalUniformGrid,
    nx: usize,
    ny: usize,
    dx: f64,
    length: f64,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64) {
    let eos = IdealGas::air();
    let mut tg_local = vec![0.0f64; nx];
    let mut mdot_local = vec![0.0f64; nx];
    let mut tg_cells_local = vec![Vec::<f64>::new(); nx];

    inspect_subapp_resource::<UniformMesh, ()>(parent, "cfd", |mesh| {
        inspect_subapp_resource::<FieldRegistry, ()>(parent, "cfd", |reg| {
            let st = reg.expect::<CfdState>("CfdState");
            let ng = mesh.n_ghost();
            let [lni, lnj, _lnk] = mesh.dims();
            let offset = global.local_offset(mesh);
            for lj in 0..lnj {
                for li in 0..lni {
                    let gi = offset[0] + li;
                    let c = mesh.idx_raw(li + ng, lj + ng, ng);
                    let u_intr = st.u[c] * (1.0 / eps);
                    let prim = eos.cons_to_prim(&u_intr);
                    tg_local[gi] += prim.t / ny as f64;
                    mdot_local[gi] += st.u[c].rho_u / ny as f64;
                    tg_cells_local[gi].push(prim.t);
                }
            }
        });
    });

    let mut ts_local = vec![0.0f64; nx];
    let mut ts_cells_local = vec![Vec::<f64>::new(); nx];
    inspect_subapp_resource::<Atom, ()>(parent, "peri", |atoms| {
        inspect_subapp_resource::<AtomDataRegistry, ()>(parent, "peri", |reg| {
            let nlocal = atoms.nlocal() as usize;
            let pd = reg.expect::<PeriAtom>("gather_axial_profiles");
            let th = reg.expect::<PeriThermalAtom>("gather_axial_profiles");
            for i in 0..nlocal {
                let x = pd.ref_pos[i][0];
                if x < 0.0 || x >= length {
                    continue;
                }
                let gi = (x / dx).floor() as usize;
                if gi < nx {
                    ts_local[gi] += th.temperature[i] / ny as f64;
                    ts_cells_local[gi].push(th.temperature[i]);
                }
            }
        });
    });

    let mut tg = vec![0.0f64; nx];
    let mut ts = vec![0.0f64; nx];
    let mut mdot = vec![0.0f64; nx];
    for i in 0..nx {
        tg[i] = comm.all_reduce_sum(tg_local[i]);
        ts[i] = comm.all_reduce_sum(ts_local[i]);
        mdot[i] = comm.all_reduce_sum(mdot_local[i]);
    }

    let mut max_y_spread_local = 0.0f64;
    for i in 0..nx {
        for &val in &tg_cells_local[i] {
            max_y_spread_local = max_y_spread_local.max((val - tg[i]).abs());
        }
        for &val in &ts_cells_local[i] {
            max_y_spread_local = max_y_spread_local.max((val - ts[i]).abs());
        }
    }
    let max_y_spread = comm.all_reduce_max(max_y_spread_local);

    let mdot_mean = mdot.iter().sum::<f64>() / nx as f64;
    let mdot_rel_spread = mdot
        .iter()
        .map(|&m| (m - mdot_mean).abs() / mdot_mean.abs().max(1e-30))
        .fold(0.0f64, f64::max);

    let xs: Vec<f64> = (0..nx).map(|i| (i as f64 + 0.5) * dx).collect();
    (xs, tg, ts, mdot_mean, mdot_rel_spread, max_y_spread)
}

/// Measure discrete interphase heat-exchange pair symmetry on the current step:
/// `|Σ_p Q̇_{gs,p} + Σ_c V_c S_{E,c}| / max(|Σ_p Q̇_{gs,p}|, 1e-30)`.
fn current_heat_pair_error(parent: &App) -> f64 {
    let q_pd = inspect_subapp_resource::<InterphaseHeatTransfer, f64>(parent, "cfd", |h| {
        h.total_q_watts
    });
    let s_e_cfd = inspect_subapp_resource::<CfdEnergySourceField, f64>(parent, "cfd", |s| {
        s.total_s_e_watts
    });
    (q_pd + s_e_cfd).abs() / q_pd.abs().max(1e-30)
}

/// Gate 1: Steady 2-D throughflow LTNE porous slab with `PeriThermalPlugin` +
/// odd-reflected `FixedLayerMode::Mirror` hot back face on `1×1×1`, `2×1×1`,
/// `2×2×1`.
fn run_steady_slab_gate(comm: &CommHandle, kernel: DepositionKernel, kname: &str) {
    let t_wall = Instant::now();
    let [px, py, pz] = expected_decomp(comm.size);

    let nx = 24usize;
    let ny = 16usize;
    let nz = 1usize;
    let length = 0.10;
    let dx = length / nx as f64;
    let dy = dx;
    let ly = ny as f64 * dy;
    let lz = 1.0;

    let m_ratio = 3usize;
    let horizon = (m_ratio as f64 + 0.01) * dx;
    let n_fict = 2 * m_ratio;
    let extra_hi = (n_fict as f64 + 1.0) * dx;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let t_in = 300.0;
    let t_hot = 400.0;
    let p_out = 101_325.0;
    let u_in = 5.0;
    let rho_in = p_out / (R_GAS * t_in);
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let mu_g = 1.85e-5;
    let k_g = 0.026;
    let pr = 0.71;
    let d_p = 4.0e-3;
    let k_eff_s = 80.0;

    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p,
        mu_g,
        k_g,
        pr,
    };

    // Intrinsic solid conductivity k_s = k_eff_s / phi; with surface_correction = true,
    // peri_thermal evaluates q_dot = k_s * Laplacian(T_s) on solid-volume basis, so
    // bulk conduction flux is phi * k_s * dT_s/dx = k_eff_s * dT_s/dx.
    let k_s = k_eff_s / phi;

    // Acoustic CFL timestep for compressible gas.
    let c_max = (gamma * R_GAS * t_hot).sqrt();
    let dt = 0.35 * dx / (u_in * (t_hot / t_in) + c_max);

    // Pseudo-transient volumetric heat capacity for fast, strictly stable explicit
    // 2-D PD thermal relaxation (steady-state ODE is independent of rho_s * c_s).
    let h_solid_est = corr.h_per_solid_vol(rho_in, u_in, eps);
    let rc_cond = 4.0 * k_s * dt / (dx * dx);
    let rc_exch = 15.0 * h_solid_est * dt;
    let rho_s_cs = rc_cond.max(rc_exch);

    let bin_size = horizon * 1.15;
    let x_lat_hi = length + n_fict as f64 * dx;
    let x_dom_hi = length + extra_hi;
    let mirror_depth = 2.0 * horizon;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = 0.0
x_high = {x_dom_hi:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{x_lat_hi:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = {k_s:.16e}
heat_capacity = {rho_s_cs:.16e}
initial_temperature = {t_in:.16e}
surface_correction = true
dt = {dt:.16e}

[[peri_thermal.fixed_layers]]
axis = 0
side = "high"
face = {length:.16e}
depth = {mirror_depth:.16e}
value = {t_hot:.16e}
mode = "mirror"

[run]
steps = 1000000
dt = {dt:.16e}
thermo = 1000000
"#
    );

    let peri = build_peri_thermal_plugin_subapp(
        &toml_cfg,
        phi,
        Some((length, t_in, t_hot)),
        Some(length),
    );

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, ly, lz],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        PorousSubsonicInflow {
            eps,
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        PorousPressureOutlet {
            eps,
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_in, u_in, 0.0, 0.0, p_out, t_in)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };
    let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr, 3, 1);

    let decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&parent, "cfd", |m| {
        m.process_grid().0
    });
    assert_eq!(
        decomp,
        [px, py, pz],
        "CFD UniformMesh decomposition {:?} != expected {:?}",
        decomp,
        [px, py, pz]
    );

    // Deterministic step count so 1/2/4 ranks execute the exact same trajectory
    // and reach converged steady state.
    let n_steps = 40_000usize;
    let check_interval = 500usize;
    let mut prev_tg = vec![t_in; nx];
    let mut prev_ts = vec![t_in; nx];
    let mut final_res = 1.0f64;
    let mut max_pair_err = 0.0f64;

    for step in 1..=n_steps {
        parent.run();
        if step == 1 {
            // Verify global PD thermal stability bound once families are built.
            let local_dt_stab = inspect_subapp_resource::<Atom, f64>(&parent, "peri", |atoms| {
                inspect_subapp_resource::<AtomDataRegistry, f64>(&parent, "peri", |reg| {
                    inspect_subapp_resource::<PeriMaterialTable, f64>(&parent, "peri", |table| {
                        inspect_subapp_resource::<ThermalConfig, f64>(&parent, "peri", |cfg| {
                            inspect_subapp_resource::<Domain, f64>(&parent, "peri", |dom| {
                                let pd = reg.expect::<PeriAtom>("stab");
                                let th = reg.expect::<PeriThermalAtom>("stab");
                                let bs = reg.expect::<BondStore>("stab");
                                let map = ThermalTagIndex::build(atoms);
                                compute_min_stable_dt(atoms, &pd, &th, &bs, table, cfg, dom, &map)
                            })
                        })
                    })
                })
            });
            let dt_stab = comm.all_reduce_min(local_dt_stab);
            assert!(
                dt < 0.8 * dt_stab,
                "dt={dt:.3e} exceeds PD thermal stability bound {dt_stab:.3e}"
            );
        }

        let pair_err = current_heat_pair_error(&parent);
        max_pair_err = max_pair_err.max(pair_err);

        if step % check_interval == 0 {
            let (_, cur_tg, cur_ts, _, _, _) =
                gather_axial_profiles(&parent, comm, &global, nx, ny, dx, length, eps);
            let mut max_chg = 0.0f64;
            for i in 0..nx {
                max_chg = max_chg.max((cur_tg[i] - prev_tg[i]).abs() / (t_hot - t_in));
                max_chg = max_chg.max((cur_ts[i] - prev_ts[i]).abs() / (t_hot - t_in));
            }
            prev_tg = cur_tg;
            prev_ts = cur_ts;
            final_res = max_chg;
        }
    }

    let (xs, tg_num, ts_num, mdot_mean, mdot_rel_spread, max_y_spread) =
        gather_axial_profiles(&parent, comm, &global, nx, ny, dx, length, eps);
    let mdot_cp = mdot_mean * c_p;
    let h_v = corr.bulk_hv(1.0, mdot_mean / eps, eps);
    let dt_scale = t_hot - t_in;

    let mut tg_sq = 0.0f64;
    let mut ts_sq = 0.0f64;
    let mut tg_linf = 0.0f64;
    let mut ts_linf = 0.0f64;
    let mut tg_ex_vec = Vec::with_capacity(nx);
    let mut ts_ex_vec = Vec::with_capacity(nx);

    for i in 0..nx {
        let (tg_ex, ts_ex) =
            steady_ltne_slab_analytic(xs[i], length, t_in, t_hot, mdot_cp, k_eff_s, h_v);
        tg_ex_vec.push(tg_ex);
        ts_ex_vec.push(ts_ex);
        let eg = (tg_num[i] - tg_ex).abs();
        let es = (ts_num[i] - ts_ex).abs();
        tg_sq += eg * eg;
        ts_sq += es * es;
        tg_linf = tg_linf.max(eg);
        ts_linf = ts_linf.max(es);
    }
    let tg_l2_rel = (tg_sq / nx as f64).sqrt() / dt_scale;
    let ts_l2_rel = (ts_sq / nx as f64).sqrt() / dt_scale;
    let tg_linf_rel = tg_linf / dt_scale;
    let ts_linf_rel = ts_linf / dt_scale;

    // Global steady conductive heat flux entering at x = L vs gas enthalpy gain.
    let local_q_cond = inspect_subapp_resource::<BackPlaneFlux, f64>(&parent, "peri", |bf| {
        bf.local_inward_watts
    });
    let q_cond_in = comm.all_reduce_sum(local_q_cond) / ly;
    let (tg_out_ex, _) =
        steady_ltne_slab_analytic(length, length, t_in, t_hot, mdot_cp, k_eff_s, h_v);
    let q_adv_num = mdot_cp * (tg_num[nx - 1] - t_in);
    let q_adv_ex = mdot_cp * (tg_out_ex - t_in);
    let flux_balance_err = (q_cond_in - q_adv_num).abs() / q_adv_ex.abs();

    let q_interphase = inspect_subapp_resource::<InterphaseHeatTransfer, f64>(&parent, "cfd", |h| {
        h.total_q_watts
    });
    let wall_s = t_wall.elapsed().as_secs_f64();

    if comm.rank == 0 {
        println!(
            "SLAB,{},{},{},{},{},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{:.6e},{:.2e},{:.3}",
            comm.size,
            decomp[0],
            decomp[1],
            decomp[2],
            kname,
            tg_l2_rel,
            ts_l2_rel,
            tg_linf_rel,
            ts_linf_rel,
            q_cond_in,
            q_adv_num,
            flux_balance_err,
            q_interphase,
            max_pair_err,
            max_y_spread / dt_scale,
            mdot_rel_spread,
            final_res,
            wall_s
        );
        for i in 0..nx {
            println!(
                "SLAB_PROFILE,{},{},{},{:.10},{:.14},{:.14},{:.14},{:.14}",
                comm.size, kname, i, xs[i], tg_num[i], tg_ex_vec[i], ts_num[i], ts_ex_vec[i]
            );
        }
    }
}

/// Solve for equivalent sphere diameter `d_p` such that `WakaoKaguei` yields
/// `bulk_hv == h_v_target` at `(rho_ref, u_ref, eps)`.
fn solve_wakao_dp_for_hv(
    h_v_target: f64,
    rho_ref: f64,
    u_ref: f64,
    eps: f64,
    mu_g: f64,
    k_g: f64,
    pr: f64,
) -> f64 {
    let mut lo = 1.0e-5_f64;
    let mut hi = 1.0e-1_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let c = HeatTransferCorrelation::WakaoKaguei {
            d_p: mid,
            mu_g,
            k_g,
            pr,
        };
        if c.bulk_hv(rho_ref, u_ref, eps) > h_v_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Gate 2: Transient 2-D zero-conduction Schumann (1929) step-response
/// benchmark (`NTU = 2.0`, `WakaoKaguei`, `z_max = 2.0`) on `1×1×1`, `2×1×1`,
/// `2×2×1`.
fn run_schumann_gate(comm: &CommHandle, kernel: DepositionKernel, kname: &str) {
    let t_wall = Instant::now();
    let [px, py, pz] = expected_decomp(comm.size);

    let nx = 24usize;
    let ny = 16usize;
    let nz = 1usize;
    let length = 0.10;
    let dx = length / nx as f64;
    let dy = dx;
    let ly = ny as f64 * dy;
    let lz = 1.0;

    let phi = 0.14;
    let eps = 1.0 - phi;
    let t_0 = 300.0;
    // Small-ΔT regime (ΔT / T_0 = 0.67%) so gas density and velocity stay
    // nearly constant across the thermal wave while keeping (T - T_0) / ΔT
    // well-conditioned for 1e-11 MPI rank invariance over 7,374 RK3 steps.
    let delta_t = 2.0;
    let t_in = t_0 + delta_t;
    let p_out = 101_325.0;
    let u_in = 10.0;
    let gamma = 1.4;
    let c_p = gamma * R_GAS / (gamma - 1.0);
    let rho_0 = p_out / (R_GAS * t_0);
    let rho_in = p_out / (R_GAS * t_in);
    let rho_ref = 0.5 * (rho_0 + rho_in);
    let mdot_ref = eps * rho_ref * u_in;
    let mdot_cp = mdot_ref * c_p;

    let ntu_target = 2.0;
    let h_v_target = ntu_target * mdot_cp / length;
    let mu_g = 1.85e-5;
    let k_g = 0.026;
    let pr = 0.71;
    let d_p = solve_wakao_dp_for_hv(h_v_target, rho_ref, u_in, eps, mu_g, k_g, pr);
    let corr = HeatTransferCorrelation::WakaoKaguei {
        d_p,
        mu_g,
        k_g,
        pr,
    };
    let h_v_eff = corr.bulk_hv(rho_ref, u_in, eps);
    let ntu_eff = h_v_eff * length / mdot_cp;

    let t_transit = length / u_in;
    let tau_s = t_transit;
    let rho_s_cs = h_v_eff * tau_s / phi;

    let c_max = (gamma * R_GAS * t_in).sqrt();
    let dt_cfl = 0.35 * dx / (u_in + c_max);
    let steps_per_tau = (tau_s / dt_cfl).ceil() as usize;
    let dt = tau_s / steps_per_tau as f64;
    let z_max = 2.0;
    let t_max = t_transit + z_max * tau_s;
    let total_steps = (t_max / dt).round() as usize;

    let horizon = 3.01 * dx;
    let bin_size = horizon * 1.15;
    // Asymmetric SOIL x-bounds shift SOIL's x rank cut to 0.055 m (vs CFD's 0.050 m)
    // so PD ownership straddles the CFD rank boundary.
    let x_dom_lo = -0.01;
    let x_dom_hi = length + 0.02;

    let toml_cfg = format!(
        r#"
[comm]
processors_x = {px}
processors_y = {py}
processors_z = {pz}

[domain]
x_low = {x_dom_lo:.16e}
x_high = {x_dom_hi:.16e}
y_low = 0.0
y_high = {ly:.16e}
z_low = 0.0
z_high = {dx:.16e}
boundary_x = "fixed"
boundary_y = "periodic"
boundary_z = "fixed"

[neighbor]
skin_fraction = 1.1
bin_size = {bin_size:.16e}
every = 1
sort_every = 0

[dev_soil_peri]
horizon = {horizon:.16e}

[[dev_soil_peri.materials]]
name = "solid"
youngs_mod = 1.0e9
density = 1000.0

[[dev_soil_peri.lattice]]
material = "solid"
min = [0.0, 0.0, 0.0]
max = [{length:.16e}, {ly:.16e}, {dx:.16e}]
spacing = {dx:.16e}
dim = 2

[peri_thermal]
dim = 2
conductivity = 0.0
heat_capacity = {rho_s_cs:.16e}
initial_temperature = {t_0:.16e}
surface_correction = false
dt = {dt:.16e}

[run]
steps = 1000000
dt = {dt:.16e}
thermo = 1000000
"#
    );

    let peri = build_peri_thermal_plugin_subapp(&toml_cfg, phi, None, None);

    let mesh_cfg = UniformMeshConfig {
        nx,
        ny,
        nz,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [length, ly, lz],
        ..Default::default()
    };
    let global = GlobalUniformGrid::from_mesh_config(&mesh_cfg);

    let mut bcs = BoundaryRegistry::default();
    bcs.set(
        BoundarySide::XLo,
        PorousSubsonicInflow {
            eps,
            vel: [u_in, 0.0, 0.0],
            temp: t_in,
            r_gas: R_GAS,
        },
    );
    bcs.set(
        BoundarySide::XHi,
        PorousPressureOutlet {
            eps,
            p_out,
            r_gas: R_GAS,
        },
    );
    bcs.set(BoundarySide::YLo, SlipWall);
    bcs.set(BoundarySide::YHi, SlipWall);
    bcs.set(BoundarySide::ZLo, SlipWall);
    bcs.set(BoundarySide::ZHi, SlipWall);

    let mut cfd = App::new();
    cfd.add_plugins(FieldDefaultPlugins { mesh: mesh_cfg })
        .add_plugins(CfdStatePlugin::new(move |_x: Vec3| {
            let eos = IdealGas::air();
            eos.prim_to_cons(&PrimVar::new(rho_0, u_in, 0.0, 0.0, p_out, t_0)) * eps
        }))
        .add_plugins(IdealGasPlugin)
        .add_plugins(PorosityPlugin::prescribed(move |_| eps))
        .add_plugins(StructuredBoundaryPlugin::<UniformMesh>::new(bcs))
        .add_plugins(IntegratorPlugin::rk3())
        .add_plugins(SolverPlugin::<UniformMesh>::new(SolverConfig {
            cfl: 0.35,
            fixed_dt: Some(dt),
            viscous: false,
        }))
        .add_plugins(VolumeAveragedMusclPlugin::<UniformMesh>::new(
            Hllc,
            IntrinsicLimiter::VanAlbada,
        ));

    let por_cfg = PorosityConfig {
        kernel,
        wrap: BoundaryWrap {
            periodic: [false, true, true],
        },
        eps_min: 1e-6,
    };
    let mut parent = couple_peri_cfd_thermal(peri, cfd, por_cfg, corr, 3, 1);

    let decomp = inspect_subapp_resource::<UniformMesh, [i32; 3]>(&parent, "cfd", |m| {
        m.process_grid().0
    });
    assert_eq!(
        decomp,
        [px, py, pz],
        "CFD UniformMesh decomposition {:?} != expected {:?}",
        decomp,
        [px, py, pz]
    );

    let snap_steps: Vec<(f64, usize)> = [1.0_f64, 2.0_f64]
        .iter()
        .map(|&zr| (zr, ((t_transit + zr * tau_s) / dt).round() as usize))
        .collect();
    let bt_stride = (total_steps / 60).max(1);
    let x_out = (nx as f64 - 0.5) * dx;
    let y_out = ntu_eff * (x_out / length);

    let mut snap_tg_l2_max = 0.0f64;
    let mut snap_ts_l2_max = 0.0f64;
    let mut bt_tg_sq = 0.0f64;
    let mut bt_ts_sq = 0.0f64;
    let mut bt_cnt = 0usize;
    let mut max_pair_err = 0.0f64;
    let mut max_y_spread_all = 0.0f64;

    for step in 1..=total_steps {
        parent.run();
        let t_now = step as f64 * dt;

        let pair_err = current_heat_pair_error(&parent);
        max_pair_err = max_pair_err.max(pair_err);

        let need_bt = step % bt_stride == 0 || step == total_steps;
        let snap_hit = snap_steps.iter().find(|&&(_, s)| s == step).copied();

        if need_bt || snap_hit.is_some() {
            let (xs, tg_vec, ts_vec, _, _, y_spread) =
                gather_axial_profiles(&parent, comm, &global, nx, ny, dx, length, eps);
            // Normalize transverse y-uniformity spread by T_0 (the solver's
            // absolute temperature scale) so it measures relative temperature
            // symmetry across y-rows rather than amplifying ULP noise by T_0/ΔT.
            max_y_spread_all = max_y_spread_all.max(y_spread / t_0);

            if need_bt {
                let z_out = (t_now - x_out / u_in) / tau_s;
                let th_g_num = (tg_vec[nx - 1] - t_0) / delta_t;
                let th_s_num = (ts_vec[nx - 1] - t_0) / delta_t;
                let (th_g_ex, th_s_ex) = schumann_analytic(y_out, z_out);
                if z_out >= 0.25 {
                    bt_tg_sq += (th_g_num - th_g_ex).powi(2);
                    bt_ts_sq += (th_s_num - th_s_ex).powi(2);
                    bt_cnt += 1;
                }
                if comm.rank == 0 {
                    println!(
                        "SCHUMANN_BT,{},{},{},{:.10},{:.14},{:.14},{:.14},{:.14}",
                        comm.size, kname, step, z_out, th_g_num, th_g_ex, th_s_num, th_s_ex
                    );
                }
            }

            if let Some((z_ref, _)) = snap_hit {
                let mut tg_sq = 0.0f64;
                let mut ts_sq = 0.0f64;
                for i in 0..nx {
                    let y = ntu_eff * (xs[i] / length);
                    let z = (t_now - xs[i] / u_in) / tau_s;
                    let th_g_num = (tg_vec[i] - t_0) / delta_t;
                    let th_s_num = (ts_vec[i] - t_0) / delta_t;
                    let (th_g_ex, th_s_ex) = schumann_analytic(y, z);
                    tg_sq += (th_g_num - th_g_ex).powi(2);
                    ts_sq += (th_s_num - th_s_ex).powi(2);
                    if comm.rank == 0 {
                        println!(
                            "SCHUMANN_PROFILE,{},{},{:.2},{},{:.10},{:.14},{:.14},{:.14},{:.14}",
                            comm.size, kname, z_ref, i, xs[i], th_g_num, th_g_ex, th_s_num, th_s_ex
                        );
                    }
                }
                let tg_l2 = (tg_sq / nx as f64).sqrt();
                let ts_l2 = (ts_sq / nx as f64).sqrt();
                snap_tg_l2_max = snap_tg_l2_max.max(tg_l2);
                snap_ts_l2_max = snap_ts_l2_max.max(ts_l2);
                if comm.rank == 0 {
                    println!(
                        "SCHUMANN_SNAP,{},{},{:.2},{:.12e},{:.12e}",
                        comm.size, kname, z_ref, tg_l2, ts_l2
                    );
                }
            }
        }
    }

    let bt_tg_l2 = (bt_tg_sq / bt_cnt.max(1) as f64).sqrt();
    let bt_ts_l2 = (bt_ts_sq / bt_cnt.max(1) as f64).sqrt();
    let wall_s = t_wall.elapsed().as_secs_f64();

    if comm.rank == 0 {
        println!(
            "SCHUMANN,{},{},{},{},{},{:.12e},{:.12e},{:.12e},{:.12e},{:.6e},{:.6e},{},{:.3}",
            comm.size,
            decomp[0],
            decomp[1],
            decomp[2],
            kname,
            snap_tg_l2_max,
            snap_ts_l2_max,
            bt_tg_l2,
            bt_ts_l2,
            max_pair_err,
            max_y_spread_all,
            total_steps,
            wall_s
        );
    }
}

fn main() {
    let comm = CommHandle::new();
    let args: Vec<String> = std::env::args().collect();

    let gate_filter = args
        .windows(2)
        .find(|w| w[0] == "--gate")
        .map(|w| w[1].as_str());
    let kernel_filter = args
        .windows(2)
        .find(|w| w[0] == "--kernel")
        .map(|w| w[1].as_str());

    let kernels = [
        (DepositionKernel::Trilinear, "trilinear"),
        (DepositionKernel::QuadraticBSpline, "b2"),
    ];

    for &(kernel, kname) in &kernels {
        if let Some(kf) = kernel_filter {
            if kf != kname {
                continue;
            }
        }
        if gate_filter.is_none() || gate_filter == Some("slab") {
            run_steady_slab_gate(&comm, kernel, kname);
        }
        if gate_filter.is_none() || gate_filter == Some("schumann") {
            run_schumann_gate(&comm, kernel, kname);
        }
    }

    #[cfg(feature = "mpi-routing")]
    {
        drop(comm);
        grass_mpi::finalize_mpi();
    }
}
