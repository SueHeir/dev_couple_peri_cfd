//! Unit tests for `peri_cfd::snapshot` binary snapshot writer/reader helpers.

use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

use cfd_eos::{Eos, IdealGas};
use cfd_state::{CfdState, ConsVar, PrimVar};
use field_core::{FvMesh, StructuredMesh, UniformMesh, UniformMeshConfig};
use peri_atom::PeriAtom;
use peri_cfd::prelude::*;
use peri_state::PeriStateAtom;
use soil_core::Atom;

fn test_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("peri_cfd_snapshot_tests")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test temp dir");
    dir
}

#[test]
fn f64_slice_roundtrip_and_truncation_error() {
    let dir = test_dir("f64_slice_roundtrip");
    let path = dir.join("raw.bin");
    let expected = vec![0.0, -0.0, 1.5, -42.125e-9, 101_325.0, f64::MAX, f64::MIN_POSITIVE];

    write_f64_slice(&path, &expected).expect("write f64 slice");
    let got = read_f64_slice(&path).expect("read f64 slice");
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(expected.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "bit-exact f64 round-trip failed");
    }

    // Corrupted / truncated file (not a multiple of 8 bytes) must error.
    let bad_path = dir.join("truncated.bin");
    fs::write(&bad_path, [1u8, 2, 3, 4, 5]).expect("write truncated file");
    let err = read_f64_slice(&bad_path).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cfd_slice_2d_extract_roundtrip_and_shape_check() {
    let dir = test_dir("cfd_slice_2d");
    let cfg = UniformMeshConfig {
        nx: 4,
        ny: 3,
        nz: 2,
        ng: 2,
        bounds_lo: [0.0, 0.0, 0.0],
        bounds_hi: [0.04, 0.03, 0.02],
        ..Default::default()
    };
    let mesh = UniformMesh::from_config(&cfg);
    let n_total = mesh.n_cells_total();
    let eos = IdealGas::air();

    let mut state = CfdState::default();
    state.u.resize(n_total, ConsVar::default());
    let mut por = PorosityField::default();
    por.reset_pure_gas(n_total);
    let ng = mesh.n_ghost();

    for k in 0..2 {
        for j in 0..3 {
            for i in 0..4 {
                let c = mesh.idx_raw(i + ng, j + ng, k + ng);
                let phi = 0.05 * (i + 1) as f64 + 0.02 * j as f64;
                let eps = 1.0 - phi;
                por.phi[c] = phi;
                por.eps[c] = eps;

                let u = 10.0 + 3.0 * i as f64 + 2.0 * k as f64;
                let v = -2.0 + 1.5 * j as f64;
                let p = 101_325.0 + 500.0 * i as f64 - 250.0 * j as f64;
                let t = 300.0 + 5.0 * k as f64;
                let rho = p / (R_GAS * t);
                let u_intr = eos.prim_to_cons(&PrimVar::new(rho, u, v, 0.0, p, t));
                state.u[c] = u_intr * eps;
            }
        }
    }

    let slice = CfdSlice2D::extract(&mesh, &state, &por, &eos, 1);
    assert_eq!(slice.nx, 4);
    assert_eq!(slice.ny, 3);
    assert_eq!(slice.data.len(), 4 * 3 * CFD_2D_STRIDE);

    // Check cell (2, 1) on k_slice = 1
    let s = slice.sample(2, 1);
    let expected_u = 10.0 + 3.0 * 2.0 + 2.0;
    let expected_v = -2.0 + 1.5;
    let expected_p = 101_325.0 + 500.0 * 2.0 - 250.0;
    let expected_phi = 0.05 * 3.0 + 0.02;
    assert!((s.u - expected_u).abs() < 1e-11);
    assert!((s.v - expected_v).abs() < 1e-11);
    assert!((s.speed - expected_u.hypot(expected_v)).abs() < 1e-11);
    assert!((s.p - expected_p).abs() < 1e-8);
    assert!((s.phi - expected_phi).abs() < 1e-14);
    assert!((slice.max_phi() - (0.05 * 4.0 + 0.02 * 2.0)).abs() < 1e-14);
    assert!(slice.max_mach(1.4) > 0.04 && slice.max_mach(1.4) < 0.10);

    // Binary frame round-trip
    let written = slice.write_frame(&dir, 7).expect("write cfd frame");
    assert_eq!(written, dir.join("cfd_0007.bin"));
    let loaded = CfdSlice2D::read_frame(&dir, 7, 4, 3).expect("read cfd frame");
    assert_eq!(loaded, slice);

    // Wrong dimensions must return InvalidData
    let err = CfdSlice2D::read_frame(&dir, 7, 5, 3).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pd_slice_2d_extract_roundtrip_and_stride_check() {
    let dir = test_dir("pd_slice_2d");
    let ref_positions = [
        [0.010, 0.0050, 0.001],
        [0.012, 0.0060, 0.001],
        [0.015, 0.0070, 0.002],
        [0.020, 0.0080, 0.001],
    ];
    let def_positions = [
        [0.011, 0.0055, 0.001],
        [0.0125, 0.0062, 0.001],
        [0.015, 0.0070, 0.002],
        [0.020, 0.0080, 0.001],
    ];
    let pts: Vec<PeriPoint> = ref_positions
        .iter()
        .enumerate()
        .map(|(i, &pos)| PeriPoint {
            id: (i + 1) as u64,
            pos,
            vel: [0.0; 3],
            volume: 1e-9,
        })
        .collect();
    let app = build_peri_subapp(&pts, 210.0, 1e-6);
    {
        let cell = app
            .resource_cell(std::any::TypeId::of::<Atom>())
            .unwrap();
        let mut guard = cell.borrow_mut();
        let atoms = guard.downcast_mut::<Atom>().unwrap();
        for (i, &p) in def_positions.iter().enumerate() {
            atoms.pos[i] = p;
        }
    }
    let atoms = app.get_resource_ref::<Atom>().unwrap();
    let reg = app.get_resource_ref::<soil_core::AtomDataRegistry>().unwrap();
    let pd = reg.expect::<PeriAtom>("snapshot_test");
    let mut state = PeriStateAtom::new();
    state.theta = vec![-0.02, -0.08, -0.01, -0.15];
    let clamped = vec![false, false, false, true];
    let indices = vec![0, 1, 3]; // skip index 2 (e.g., different z-plane)
    assert_eq!(atoms.nlocal() as usize, 4);

    let slice = PdSlice2D::extract_indices(&atoms, &pd, &state, &indices, &clamped);
    assert_eq!(slice.n_points, 3);
    assert_eq!(slice.data.len(), 3 * PD_2D_STRIDE);

    let p0 = slice.sample(0);
    assert!((p0.xr - 0.010).abs() < 1e-15);
    assert!((p0.xd - 0.011).abs() < 1e-15);
    assert!((p0.ux - 0.001).abs() < 1e-15);
    assert!((p0.uy - 0.0005).abs() < 1e-15);
    assert!((p0.theta - (-0.02)).abs() < 1e-15);
    assert_eq!(p0.is_clamped, 0.0);

    let p2 = slice.sample(2);
    assert_eq!(p2.is_clamped, 1.0);
    assert!((p2.theta - (-0.15)).abs() < 1e-15);

    // Clamped point (theta = -0.15) must be excluded from free stats.
    let (u_max, min_th) = slice.free_displacement_and_min_theta();
    assert!((u_max - 0.001).abs() < 1e-15);
    assert!((min_th - (-0.08)).abs() < 1e-15);

    let written = slice.write_frame(&dir, 12).expect("write pd frame");
    assert_eq!(written, dir.join("pd_0012.bin"));
    let loaded = PdSlice2D::read_frame(&dir, 12).expect("read pd frame");
    assert_eq!(loaded, slice);

    // Misaligned PD frame (length not divisible by 8) must error.
    write_f64_frame(&dir, DEFAULT_PD_PREFIX, 99, &[1.0, 2.0, 3.0]).expect("write bad pd");
    let err = PdSlice2D::read_frame(&dir, 99).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidData);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn snapshot_series_writer_and_reader_end_to_end() {
    let dir = test_dir("series_roundtrip");
    let meta = "{\"nx_cfd\": 2, \"ny_cfd\": 1, \"n_frames\": 2}\n";
    let header = "frame,step,time_ms";

    let mut writer = SnapshotSeriesWriter::create(&dir, Some(meta), header).expect("create writer");
    assert_eq!(writer.dir(), dir.as_path());
    assert_eq!(writer.frames_written(), 0);

    let cfd0 = CfdSlice2D::from_raw(
        2,
        1,
        vec![
            10.0, 0.0, 10.0, 101_325.0, 1.18, 0.0, // cell (0,0)
            12.0, 1.0, 12.041594578792296, 100_000.0, 1.16, 0.14, // cell (1,0)
        ],
    )
    .unwrap();
    let pd0 = PdSlice2D::from_raw(vec![
        0.01, 0.005, 0.0101, 0.005, 0.0001, 0.0, -0.01, 0.0, // free
        0.02, 0.005, 0.02, 0.005, 0.0, 0.0, 0.0, 1.0, // clamped
    ])
    .unwrap();

    writer
        .write_coupled_frame(0, &cfd0, &pd0, "0,0,0.000000")
        .expect("write frame 0");
    writer
        .write_coupled_frame(1, &cfd0, &pd0, "1,60,0.016800")
        .expect("write frame 1");
    writer.flush().expect("flush writer");
    assert_eq!(writer.frames_written(), 2);

    let reader = SnapshotSeriesReader::open(&dir).expect("open reader");
    assert_eq!(reader.read_meta_json().expect("read meta"), meta);
    let (got_header, rows) = reader.read_timeseries_lines().expect("read csv");
    assert_eq!(got_header, header);
    assert_eq!(rows, vec!["0,0,0.000000", "1,60,0.016800"]);

    for frame_idx in 0..2 {
        assert_eq!(reader.read_cfd_frame(frame_idx, 2, 1).unwrap(), cfd0);
        assert_eq!(reader.read_pd_frame(frame_idx).unwrap(), pd0);
    }

    let _ = fs::remove_dir_all(&dir);
}
