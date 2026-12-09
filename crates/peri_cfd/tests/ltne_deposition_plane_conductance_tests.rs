//! Effective plane-to-plane conductance of the LTNE energy deposition alone.
//!
//! A 1-D periodic column of gas cells carries one plane of PD points per cell.
//! The gas has no flow, no conduction and a vanishing heat capacity relative to
//! the exchange (the stiff limit), so each gas cell sits at the temperature that
//! zeroes its deposited source `S_{E,c}`. Raising one solid plane `k` by `δ`
//! and re-solving the gas then gives the heat drawn into the neighbouring
//! planes, `G_{k→k±1} = Q̇_{k±1} / δ` [W/K]: the conductance that the gas ↔ solid
//! deposition alone creates between planes, with nothing physical to carry it.
//!
//! The adjoint deposition `S_{E,c} = -(1/V_c) Σ_p w_{p,c} Q̇_p` lets the gas
//! reach `T_{g,p} = T_{s,p}` at every point, so `G = 0`. The purely cell-local
//! form `-(1/V_c) Σ_p w_{p,c} H_p (T_{g,c} - T_{s,p})` (commit 4b5df1f) couples
//! every point to every stencil cell with conductance `w_{p,c} H_p`, so a
//! multi-cell stencil conducts `G ~ w w H` between neighbouring planes; with a
//! QuadraticBSpline stencil at cell centres that is `3H/16`, i.e. the
//! ~37 W/K reported for `H ≈ 200 W/K` per plane.

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use peri_cfd::deposit::{
    BoundaryWrap, DepositionKernel, GlobalUniformGrid, PeriPoint, PorosityConfig, PorosityField,
};
use peri_cfd::heat::{
    compute_interphase_heat_exchange_global, CfdEnergySourceField, HeatTransferCorrelation,
    InterphaseHeatTransfer,
};

const NX: usize = 10;
const DX: f64 = 1.0e-3;
/// Per-plane exchange conductance `H = h_sf a_s V_p` [W/K], the order of the
/// value at `r_f = 25 µm` that produced ~37 W/K plane-to-plane.
const H_PLANE: f64 = 200.0;
const T0: f64 = 300.0;

struct Column {
    mesh: UniformMesh,
    global: GlobalUniformGrid,
    por: PorosityField,
    gas: IdealGas,
}

impl Column {
    fn new() -> Self {
        let mesh = UniformMesh::from_config(&UniformMeshConfig {
            nx: NX,
            ny: 1,
            nz: 1,
            bounds_lo: [0.0, 0.0, 0.0],
            bounds_hi: [NX as f64 * DX, DX, DX],
            ng: 2,
            ..Default::default()
        });
        let global = GlobalUniformGrid::from_serial_mesh(&mesh);
        let mut por = PorosityField::default();
        por.reset_pure_gas(mesh.n_cells_total());
        Self {
            mesh,
            global,
            por,
            gas: IdealGas::air(),
        }
    }

    fn cell(&self, i: usize) -> usize {
        let ng = self.mesh.n_ghost();
        self.mesh.idx_raw(i + ng, ng, ng)
    }

    fn state(&self, t_gas: &[f64]) -> CfdState {
        let n = self.mesh.n_cells_total();
        let mut u = vec![ConsVar::ZERO; n];
        for (i, &t) in t_gas.iter().enumerate() {
            let rho = 101_325.0 / (self.gas.r_gas * t);
            u[self.cell(i)] = self
                .gas
                .prim_to_cons(&PrimVar::new(rho, 0.0, 0.0, 0.0, 101_325.0, t));
        }
        CfdState {
            u: u.clone(),
            rhs: vec![ConsVar::ZERO; n],
            u0: u,
        }
    }

    /// Deposition for gas temperatures `t_gas` and solid temperatures `t_s`.
    fn exchange(
        &self,
        kernel: DepositionKernel,
        pts: &[PeriPoint],
        t_gas: &[f64],
        t_s: &[f64],
    ) -> (InterphaseHeatTransfer, CfdEnergySourceField) {
        let cfg = PorosityConfig {
            kernel,
            wrap: BoundaryWrap {
                periodic: [true, false, false],
            },
            eps_min: 1e-6,
        };
        let corr = HeatTransferCorrelation::ConstantSurface {
            h_sf: 1.0,
            a_s: H_PLANE / pts[0].volume,
        };
        let idxs: Vec<usize> = (0..pts.len()).collect();
        let mut heat = InterphaseHeatTransfer::default();
        let mut src = CfdEnergySourceField::default();
        compute_interphase_heat_exchange_global(
            &self.mesh,
            &self.global,
            &self.state(t_gas),
            &self.por,
            &self.gas,
            pts,
            t_s,
            &idxs,
            cfg,
            &corr,
            &mut heat,
            &mut src,
        );
        (heat, src)
    }

    /// Stiff-limit gas: point-implicit Jacobi on `S_{E,c} = 0` (each sweep
    /// moves `T_c` by `S_{E,c} / h_{v,c}`, the infinitely stiff point-implicit
    /// LTNE update), from `t_gas`, until the per-cell residual is below `tol` K.
    fn relax_gas(
        &self,
        kernel: DepositionKernel,
        pts: &[PeriPoint],
        t_s: &[f64],
        t_gas: &mut [f64],
        tol: f64,
    ) -> InterphaseHeatTransfer {
        for _ in 0..2000 {
            let (_, src) = self.exchange(kernel, pts, t_gas, t_s);
            let mut res = 0.0f64;
            for (i, t) in t_gas.iter_mut().enumerate() {
                let c = self.cell(i);
                let dt = src.s_e[c] / src.h_v[c];
                res = res.max(dt.abs());
                *t += dt;
            }
            if res < tol {
                return self.exchange(kernel, pts, t_gas, t_s).0;
            }
        }
        panic!("{kernel:?}: stiff-limit gas did not converge");
    }
}

fn points(offset: f64) -> Vec<PeriPoint> {
    (0..NX)
        .map(|i| PeriPoint {
            id: i as u64,
            pos: [(i as f64 + offset) * DX, 0.5 * DX, 0.5 * DX],
            vel: [0.0; 3],
            volume: 0.3 * DX * DX * DX,
        })
        .collect()
}

/// `(G_{k→k+1}, G_{k→k-1})` [W/K] for a `delta` K step on plane `k`.
fn plane_conductance(kernel: DepositionKernel, offset: f64, delta: f64) -> (f64, f64) {
    let col = Column::new();
    let pts = points(offset);
    let k = NX / 2;
    let tol = (1.0e-9 * delta).max(1.0e-11);

    let ts0 = vec![T0; NX];
    let mut tg = vec![T0; NX];
    let q0 = col.relax_gas(kernel, &pts, &ts0, &mut tg, tol);

    let mut ts1 = ts0.clone();
    ts1[k] += delta;
    let q1 = col.relax_gas(kernel, &pts, &ts1, &mut tg, tol);

    // Energy leaving plane k must arrive somewhere: Σ_p Q̇_p = 0 in the stiff limit.
    let net: f64 = q1.q_watts.iter().sum();
    assert!(
        net.abs() < 1.0e-6 * H_PLANE * delta,
        "{kernel:?}: stiff-limit gas not at equilibrium, Σ Q = {net:.3e} W"
    );
    (
        (q1.q_watts[k + 1] - q0.q_watts[k + 1]) / delta,
        (q1.q_watts[k - 1] - q0.q_watts[k - 1]) / delta,
    )
}

/// The deposition alone must not conduct heat between solid planes. On the
/// cell-local deposition of 4b5df1f (main at 673f55f) this measures
/// `G = 37.5 W/K = 3H/16` (QuadraticBSpline at cell centres), `44.9 W/K`
/// (QuadraticBSpline, offset 0.2), `42.0 W/K` (Trilinear, offset 0.8) and
/// `32.0 W/K` (Trilinear, offset 0.3) at every `δ`, against a band of
/// `1e-6 H = 2e-4 W/K`. The sliver-guarded adjoint deposition gives
/// `G ≤ 6e-6 W/K`, which is the residual of the stiff-limit gas solve.
#[test]
fn deposition_has_no_plane_to_plane_conductance_in_the_stiff_limit() {
    let band = 1.0e-6 * H_PLANE;
    let mut failures = Vec::new();
    for (kernel, offset) in [
        (DepositionKernel::QuadraticBSpline, 0.5),
        (DepositionKernel::QuadraticBSpline, 0.2),
        (DepositionKernel::Trilinear, 0.8),
        (DepositionKernel::Trilinear, 0.3),
    ] {
        for delta in [1.0e-3, 1.0, 50.0] {
            let (g_down, g_up) = plane_conductance(kernel, offset, delta);
            eprintln!(
                "{kernel:?} offset {offset} dT {delta}: G(k->k+1) = {g_down:.6e} W/K, \
                 G(k->k-1) = {g_up:.6e} W/K (H = {H_PLANE} W/K)"
            );
            if g_down.abs() >= band || g_up.abs() >= band {
                failures.push(format!(
                    "{kernel:?} offset {offset} dT {delta}: G = {g_down:.4e} / {g_up:.4e} W/K"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "deposition conducts heat between neighbouring planes (band 1e-6 H = {band:.1e} W/K):\n{}",
        failures.join("\n")
    );
}
