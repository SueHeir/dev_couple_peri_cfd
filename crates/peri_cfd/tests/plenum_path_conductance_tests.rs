//! Isolated checks of the plenum correction's series Darcy path conductance
//! solve (`peri_cfd::quasi_steady::solve_plenum_path_conductance`):
//!
//! 1. On a 1-D channel (plenum gas | uniform porous slab | downstream gas)
//!    it reproduces the exact series conductance `A λ / (n h)`.
//! 2. A repeat solve on the same buffers makes zero heap allocations
//!    (counted by a thread-local global allocator), i.e. the Jacobi-PCG loop,
//!    including its once-per-iteration halo exchange, is allocation-free.
//!
//! Run with:
//! `cargo test --release -p peri_cfd --test plenum_path_conductance_tests`
//! `cargo test --release -p peri_cfd --features mpi-routing --test plenum_path_conductance_tests`

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use field_core::{FvMesh, UniformMesh, UniformMeshConfig};
use peri_cfd::quasi_steady::{solve_plenum_path_conductance, QuasiSteadySoaBuffers};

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

fn allocs() -> usize {
    THREAD_ALLOCS.with(|c| c.get())
}

fn channel(n_pl: usize, n_por: usize, n_dn: usize, lambda: f64) -> (UniformMesh, QuasiSteadySoaBuffers, f64) {
    let nx = n_pl + n_por + n_dn;
    let (lx, ly, lz) = (1.0_f64, 0.2_f64, 0.3_f64);
    let h = lx / nx as f64;
    let mesh = UniformMesh::from_config(&UniformMeshConfig {
        nx,
        ny: 1,
        nz: 1,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [lx, ly, lz],
        ..Default::default()
    });
    let n_total = mesh.n_cells_total();
    let mut b = QuasiSteadySoaBuffers {
        cell_darcy_cond: vec![0.0; n_total],
        cell_darcy_beta_sq: vec![0.0; n_total],
        plenum_mask: vec![0.0; n_total],
        ..Default::default()
    };
    for c in 0..n_total {
        if !mesh.is_local_cell(c) {
            continue;
        }
        let i = (mesh.cell_centroid(c)[0] / h).floor() as usize;
        if i < n_pl {
            b.cell_darcy_beta_sq[c] = -1.0;
            b.plenum_mask[c] = 1.0;
        } else if i < n_pl + n_por {
            b.cell_darcy_beta_sq[c] = 1.0;
            b.cell_darcy_cond[c] = lambda;
        } else {
            b.cell_darcy_beta_sq[c] = -1.0;
        }
    }
    let g_exact = ly * lz * lambda / (n_por as f64 * h);
    (mesh, b, g_exact)
}

fn solve(mesh: &UniformMesh, b: &mut QuasiSteadySoaBuffers) -> f64 {
    solve_plenum_path_conductance(
        mesh,
        [false; 6],
        b,
        #[cfg(feature = "mpi-routing")]
        None,
    )
}

#[test]
fn path_conductance_matches_exact_series_slab() {
    for &(n_pl, n_por, n_dn) in &[(3, 1, 3), (3, 4, 3), (2, 17, 5)] {
        let (mesh, mut b, g_exact) = channel(n_pl, n_por, n_dn, 2.5e-7);
        let g = solve(&mesh, &mut b);
        eprintln!(
            "[path-G] n_por={n_por} G={g:.10e} exact={g_exact:.10e} rel={:.2e} cg_iters={} cg_rel={:.2e}",
            (g - g_exact) / g_exact,
            b.plenum_path_cg_iters,
            b.plenum_path_cg_rel_res
        );
        assert!(((g - g_exact) / g_exact).abs() < 1e-8, "n_por={n_por}: G={g:e}, exact={g_exact:e}");
        assert!(b.plenum_path_cg_rel_res <= 1e-10);
    }
}

#[test]
fn repeat_path_conductance_solve_is_allocation_free() {
    let (mesh, mut b, _) = channel(3, 17, 3, 2.5e-7);
    let g_first = solve(&mesh, &mut b);
    assert!(b.plenum_path_cg_iters > 1, "CG loop not exercised");
    let before = allocs();
    let g_again = solve(&mesh, &mut b);
    let n_alloc = allocs() - before;
    eprintln!("[path-alloc] cg_iters={} allocations on repeat solve = {n_alloc}", b.plenum_path_cg_iters);
    assert_eq!(n_alloc, 0, "repeat path solve allocated {n_alloc} times");
    assert_eq!(g_again.to_bits(), g_first.to_bits());
}
