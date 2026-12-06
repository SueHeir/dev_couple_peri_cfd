//! Reusable binary snapshot writer and reader for coupled PD ↔ CFD animation
//! and diagnostic benchmarks.
//!
//! ## On-disk layout
//!
//! A snapshot directory managed by [`SnapshotSeriesWriter`] /
//! [`SnapshotSeriesReader`] contains:
//! - `meta.json`: simulation metadata (domain extents, grid dimensions,
//!   parameters, frame count).
//! - `timeseries.csv`: per-frame scalar diagnostic time series with a caller-
//!   defined header row.
//! - `cfd_{frame:04}.bin`: dense little-endian `f64` array of shape
//!   `(ny, nx, 6)` storing `[u, v, speed, p, rho, phi]` for each interior cell
//!   in row-major `(j, i)` order.
//! - `pd_{frame:04}.bin`: dense little-endian `f64` array of shape
//!   `(n_points, 8)` storing `[xr, yr, xd, yd, ux, uy, theta, is_clamped]` for
//!   each exported material point.
//!
//! Because the binary frames are raw little-endian IEEE-754 `f64` buffers,
//! Python post-processing scripts can load them directly with
//! `numpy.fromfile(path, dtype=np.float64).reshape(...)` with zero custom
//! parser dependencies, while Rust drivers and tests can round-trip them via
//! [`SnapshotSeriesReader`].

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use cfd_eos::Eos;
use cfd_state::CfdState;
use field_core::{StructuredMesh, UniformMesh};
use peri_atom::PeriAtom;
use peri_state::PeriStateAtom;
use soil_core::Atom;

use crate::deposit::PorosityField;

/// Number of `f64` channels per cell in a 2-D CFD snapshot frame:
/// `[u, v, speed, p, rho, phi]`.
pub const CFD_2D_STRIDE: usize = 6;

/// Number of `f64` channels per point in a 2-D PD snapshot frame:
/// `[xr, yr, xd, yd, ux, uy, theta, is_clamped]`.
pub const PD_2D_STRIDE: usize = 8;

/// Default filename prefix for CFD binary frames (`cfd_0000.bin`, ...).
pub const DEFAULT_CFD_PREFIX: &str = "cfd";

/// Default filename prefix for PD binary frames (`pd_0000.bin`, ...).
pub const DEFAULT_PD_PREFIX: &str = "pd";

/// Default metadata filename inside a snapshot directory.
pub const DEFAULT_META_FILENAME: &str = "meta.json";

/// Default time-series CSV filename inside a snapshot directory.
pub const DEFAULT_TIMESERIES_FILENAME: &str = "timeseries.csv";

// ── Low-level little-endian f64 binary I/O ───────────────────────────────────

/// Write a slice of `f64` values as raw little-endian IEEE-754 bytes.
pub fn write_f64_slice(path: &Path, data: &[f64]) -> io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    w.flush()
}

/// Read a raw little-endian IEEE-754 `f64` binary file into a `Vec<f64>`.
///
/// Returns `io::ErrorKind::InvalidData` if the file size in bytes is not an
/// exact multiple of 8.
pub fn read_f64_slice(path: &Path) -> io::Result<Vec<f64>> {
    let f = File::open(path)?;
    let meta = f.metadata()?;
    let byte_len = meta.len() as usize;
    if byte_len % 8 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "binary f64 snapshot '{}' has {} bytes, which is not a multiple of 8",
                path.display(),
                byte_len
            ),
        ));
    }
    let mut r = BufReader::new(f);
    let mut raw = vec![0u8; byte_len];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(byte_len / 8);
    for chunk in raw.chunks_exact(8) {
        let arr: [u8; 8] = [
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ];
        out.push(f64::from_le_bytes(arr));
    }
    Ok(out)
}

/// Format the canonical frame path `<dir>/<prefix>_<frame_idx:04>.bin`.
pub fn frame_path(dir: &Path, prefix: &str, frame_idx: usize) -> PathBuf {
    dir.join(format!("{prefix}_{frame_idx:04}.bin"))
}

/// Write a numbered binary frame `<dir>/<prefix>_<frame_idx:04>.bin`.
pub fn write_f64_frame(
    dir: &Path,
    prefix: &str,
    frame_idx: usize,
    data: &[f64],
) -> io::Result<PathBuf> {
    let path = frame_path(dir, prefix, frame_idx);
    write_f64_slice(&path, data)?;
    Ok(path)
}

/// Read a numbered binary frame `<dir>/<prefix>_<frame_idx:04>.bin`.
pub fn read_f64_frame(dir: &Path, prefix: &str, frame_idx: usize) -> io::Result<Vec<f64>> {
    let path = frame_path(dir, prefix, frame_idx);
    read_f64_slice(&path)
}

// ── Typed 2-D CFD & PD snapshot records ──────────────────────────────────────

/// Single-cell 2-D CFD snapshot sample (`[u, v, speed, p, rho, phi]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CfdCell2DSample {
    /// Intrinsic x-velocity [m/s].
    pub u: f64,
    /// Intrinsic y-velocity [m/s].
    pub v: f64,
    /// Planar gas speed `sqrt(u^2 + v^2)` [m/s].
    pub speed: f64,
    /// Intrinsic gas pressure [Pa].
    pub p: f64,
    /// Intrinsic gas density [kg/m^3].
    pub rho: f64,
    /// Deposited solid volume fraction `phi = 1 - eps`.
    pub phi: f64,
}

impl CfdCell2DSample {
    /// Pack into the canonical 6-element row `[u, v, speed, p, rho, phi]`.
    pub fn to_array(self) -> [f64; CFD_2D_STRIDE] {
        [self.u, self.v, self.speed, self.p, self.rho, self.phi]
    }

    /// Unpack from a 6-element slice `[u, v, speed, p, rho, phi]`.
    pub fn from_slice(s: &[f64]) -> Self {
        assert!(
            s.len() >= CFD_2D_STRIDE,
            "CfdCell2DSample requires at least {} f64 values",
            CFD_2D_STRIDE
        );
        Self {
            u: s[0],
            v: s[1],
            speed: s[2],
            p: s[3],
            rho: s[4],
            phi: s[5],
        }
    }
}

/// Dense 2-D CFD slice stored in row-major `(j, i, 6)` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct CfdSlice2D {
    /// Number of interior cells along x.
    pub nx: usize,
    /// Number of interior cells along y.
    pub ny: usize,
    /// Flat row-major buffer of length `nx * ny * CFD_2D_STRIDE`.
    pub data: Vec<f64>,
}

impl CfdSlice2D {
    /// Build a `CfdSlice2D` from a flat buffer, validating its length.
    pub fn from_raw(nx: usize, ny: usize, data: Vec<f64>) -> io::Result<Self> {
        let expected = nx * ny * CFD_2D_STRIDE;
        if data.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "CfdSlice2D expected {} f64 values ({}x{}x{}), got {}",
                    expected,
                    ny,
                    nx,
                    CFD_2D_STRIDE,
                    data.len()
                ),
            ));
        }
        Ok(Self { nx, ny, data })
    }

    /// Extract a 2-D `(x, y)` interior slice at z-index `k_slice` from a
    /// volume-averaged `UniformMesh` CFD state.
    pub fn extract(
        mesh: &UniformMesh,
        state: &CfdState,
        por: &PorosityField,
        eos: &dyn Eos,
        k_slice: usize,
    ) -> Self {
        let [nx, ny, nz] = mesh.dims();
        assert!(
            k_slice < nz,
            "k_slice ({k_slice}) out of range for nz ({nz})"
        );
        let ng = mesh.n_ghost();
        let mut data = Vec::with_capacity(nx * ny * CFD_2D_STRIDE);
        for j in 0..ny {
            for i in 0..nx {
                let c = mesh.idx_raw(i + ng, j + ng, k_slice + ng);
                let ec = por.eps[c];
                let pr = eos.cons_to_prim(&(state.u[c] * (1.0 / ec)));
                let speed = (pr.u * pr.u + pr.v * pr.v).sqrt();
                data.extend_from_slice(
                    &CfdCell2DSample {
                        u: pr.u,
                        v: pr.v,
                        speed,
                        p: pr.p,
                        rho: pr.rho,
                        phi: por.phi[c],
                    }
                    .to_array(),
                );
            }
        }
        Self { nx, ny, data }
    }

    /// Return the unpacked sample at interior cell `(i, j)`.
    pub fn sample(&self, i: usize, j: usize) -> CfdCell2DSample {
        assert!(
            i < self.nx && j < self.ny,
            "cell ({i}, {j}) out of bounds for {}x{}",
            self.nx,
            self.ny
        );
        let base = (j * self.nx + i) * CFD_2D_STRIDE;
        CfdCell2DSample::from_slice(&self.data[base..base + CFD_2D_STRIDE])
    }

    /// Peak deposited solid volume fraction across the slice.
    pub fn max_phi(&self) -> f64 {
        let mut out = 0.0f64;
        for row in self.data.chunks_exact(CFD_2D_STRIDE) {
            out = out.max(row[5]);
        }
        out
    }

    /// Peak planar Mach number across the slice for an ideal gas with ratio of
    /// specific heats `gamma`.
    pub fn max_mach(&self, gamma: f64) -> f64 {
        let mut out = 0.0f64;
        for row in self.data.chunks_exact(CFD_2D_STRIDE) {
            let spd = row[2];
            let p = row[3];
            let rho = row[4];
            if p > 0.0 && rho > 0.0 {
                let a = (gamma * p / rho).sqrt();
                out = out.max(spd / a);
            }
        }
        out
    }

    /// Write this slice to `<dir>/cfd_<frame_idx:04>.bin`.
    pub fn write_frame(&self, dir: &Path, frame_idx: usize) -> io::Result<PathBuf> {
        write_f64_frame(dir, DEFAULT_CFD_PREFIX, frame_idx, &self.data)
    }

    /// Read `<dir>/cfd_<frame_idx:04>.bin` and validate shape `(ny, nx, 6)`.
    pub fn read_frame(dir: &Path, frame_idx: usize, nx: usize, ny: usize) -> io::Result<Self> {
        let data = read_f64_frame(dir, DEFAULT_CFD_PREFIX, frame_idx)?;
        Self::from_raw(nx, ny, data)
    }
}

/// Single-point 2-D PD snapshot sample
/// (`[xr, yr, xd, yd, ux, uy, theta, is_clamped]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PdPoint2DSample {
    /// Reference x-coordinate [m].
    pub xr: f64,
    /// Reference y-coordinate [m].
    pub yr: f64,
    /// Deformed x-coordinate [m].
    pub xd: f64,
    /// Deformed y-coordinate [m].
    pub yd: f64,
    /// Axial displacement `xd - xr` [m].
    pub ux: f64,
    /// Transverse displacement `yd - yr` [m].
    pub uy: f64,
    /// Volumetric dilatation `theta`.
    pub theta: f64,
    /// Clamp flag (`1.0` if clamped, `0.0` if free).
    pub is_clamped: f64,
}

impl PdPoint2DSample {
    /// Pack into the canonical 8-element row.
    pub fn to_array(self) -> [f64; PD_2D_STRIDE] {
        [
            self.xr,
            self.yr,
            self.xd,
            self.yd,
            self.ux,
            self.uy,
            self.theta,
            self.is_clamped,
        ]
    }

    /// Unpack from an 8-element slice.
    pub fn from_slice(s: &[f64]) -> Self {
        assert!(
            s.len() >= PD_2D_STRIDE,
            "PdPoint2DSample requires at least {} f64 values",
            PD_2D_STRIDE
        );
        Self {
            xr: s[0],
            yr: s[1],
            xd: s[2],
            yd: s[3],
            ux: s[4],
            uy: s[5],
            theta: s[6],
            is_clamped: s[7],
        }
    }
}

/// Dense 2-D PD point-cloud slice stored in `(n_points, 8)` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct PdSlice2D {
    /// Number of exported material points.
    pub n_points: usize,
    /// Flat row-major buffer of length `n_points * PD_2D_STRIDE`.
    pub data: Vec<f64>,
}

impl PdSlice2D {
    /// Build a `PdSlice2D` from a flat buffer, validating that its length is a
    /// multiple of [`PD_2D_STRIDE`].
    pub fn from_raw(data: Vec<f64>) -> io::Result<Self> {
        if data.len() % PD_2D_STRIDE != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "PdSlice2D buffer length {} is not a multiple of stride {}",
                    data.len(),
                    PD_2D_STRIDE
                ),
            ));
        }
        let n_points = data.len() / PD_2D_STRIDE;
        Ok(Self { n_points, data })
    }

    /// Extract a 2-D PD snapshot for an explicit list of atom indices and
    /// corresponding per-atom clamp flags (`is_clamped.len()` must cover every
    /// index in `indices`).
    pub fn extract_indices(
        atoms: &Atom,
        pd: &PeriAtom,
        state: &PeriStateAtom,
        indices: &[usize],
        is_clamped: &[bool],
    ) -> Self {
        let mut data = Vec::with_capacity(indices.len() * PD_2D_STRIDE);
        for &idx in indices {
            let xr = pd.ref_pos[idx][0];
            let yr = pd.ref_pos[idx][1];
            let xd = atoms.pos[idx][0] as f64;
            let yd = atoms.pos[idx][1] as f64;
            let ux = xd - xr;
            let uy = yd - yr;
            let theta = state.theta[idx];
            let cl = if is_clamped.get(idx).copied().unwrap_or(false) {
                1.0
            } else {
                0.0
            };
            data.extend_from_slice(
                &PdPoint2DSample {
                    xr,
                    yr,
                    xd,
                    yd,
                    ux,
                    uy,
                    theta,
                    is_clamped: cl,
                }
                .to_array(),
            );
        }
        Self {
            n_points: indices.len(),
            data,
        }
    }

    /// Return the unpacked sample for exported point `k`.
    pub fn sample(&self, k: usize) -> PdPoint2DSample {
        assert!(
            k < self.n_points,
            "point index {k} out of bounds for n_points {}",
            self.n_points
        );
        let base = k * PD_2D_STRIDE;
        PdPoint2DSample::from_slice(&self.data[base..base + PD_2D_STRIDE])
    }

    /// Maximum axial displacement `ux` and minimum volumetric strain `theta`
    /// over all unclamped (`is_clamped < 0.5`) points in the slice.
    pub fn free_displacement_and_min_theta(&self) -> (f64, f64) {
        let mut u_max = 0.0f64;
        let mut min_th = 0.0f64;
        for row in self.data.chunks_exact(PD_2D_STRIDE) {
            if row[7] < 0.5 {
                u_max = u_max.max(row[4]);
                min_th = min_th.min(row[6]);
            }
        }
        (u_max, min_th)
    }

    /// Write this slice to `<dir>/pd_<frame_idx:04>.bin`.
    pub fn write_frame(&self, dir: &Path, frame_idx: usize) -> io::Result<PathBuf> {
        write_f64_frame(dir, DEFAULT_PD_PREFIX, frame_idx, &self.data)
    }

    /// Read `<dir>/pd_<frame_idx:04>.bin` and validate stride alignment.
    pub fn read_frame(dir: &Path, frame_idx: usize) -> io::Result<Self> {
        let data = read_f64_frame(dir, DEFAULT_PD_PREFIX, frame_idx)?;
        Self::from_raw(data)
    }
}

// ── Snapshot series writer / reader ──────────────────────────────────────────

/// Stateful writer for a coupled animation/diagnostic snapshot directory
/// (`meta.json`, `timeseries.csv`, `cfd_NNNN.bin`, `pd_NNNN.bin`).
pub struct SnapshotSeriesWriter {
    dir: PathBuf,
    ts_writer: BufWriter<File>,
    frames_written: usize,
}

impl SnapshotSeriesWriter {
    /// Create (or reuse) `dir`, write `meta.json` if `meta_json` is provided,
    /// and open `timeseries.csv` with `csv_header`.
    pub fn create(
        dir: impl AsRef<Path>,
        meta_json: Option<&str>,
        csv_header: &str,
    ) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        if let Some(meta) = meta_json {
            fs::write(dir.join(DEFAULT_META_FILENAME), meta)?;
        }
        let f = File::create(dir.join(DEFAULT_TIMESERIES_FILENAME))?;
        let mut ts_writer = BufWriter::new(f);
        writeln!(ts_writer, "{csv_header}")?;
        Ok(Self {
            dir,
            ts_writer,
            frames_written: 0,
        })
    }

    /// Output directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Number of coupled frames written so far.
    pub fn frames_written(&self) -> usize {
        self.frames_written
    }

    /// Write one coupled frame (`cfd_{frame_idx:04}.bin`, `pd_{frame_idx:04}.bin`)
    /// and append `csv_row` to `timeseries.csv`.
    pub fn write_coupled_frame(
        &mut self,
        frame_idx: usize,
        cfd: &CfdSlice2D,
        pd: &PdSlice2D,
        csv_row: &str,
    ) -> io::Result<()> {
        cfd.write_frame(&self.dir, frame_idx)?;
        pd.write_frame(&self.dir, frame_idx)?;
        writeln!(self.ts_writer, "{csv_row}")?;
        self.frames_written += 1;
        Ok(())
    }

    /// Flush the buffered time-series CSV writer.
    pub fn flush(&mut self) -> io::Result<()> {
        self.ts_writer.flush()
    }
}

/// Reader for a snapshot directory written by [`SnapshotSeriesWriter`].
#[derive(Clone, Debug)]
pub struct SnapshotSeriesReader {
    dir: PathBuf,
}

impl SnapshotSeriesReader {
    /// Open an existing snapshot directory for reading.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        if !dir.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("snapshot directory '{}' does not exist", dir.display()),
            ));
        }
        Ok(Self { dir })
    }

    /// Snapshot directory path.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Read `meta.json` as UTF-8 text.
    pub fn read_meta_json(&self) -> io::Result<String> {
        fs::read_to_string(self.dir.join(DEFAULT_META_FILENAME))
    }

    /// Read `timeseries.csv` as `(header, data_rows)`.
    pub fn read_timeseries_lines(&self) -> io::Result<(String, Vec<String>)> {
        let raw = fs::read_to_string(self.dir.join(DEFAULT_TIMESERIES_FILENAME))?;
        let mut lines = raw.lines().map(str::to_string);
        let header = lines.next().unwrap_or_default();
        let rows = lines.collect();
        Ok((header, rows))
    }

    /// Read `cfd_{frame_idx:04}.bin` into a validated [`CfdSlice2D`].
    pub fn read_cfd_frame(&self, frame_idx: usize, nx: usize, ny: usize) -> io::Result<CfdSlice2D> {
        CfdSlice2D::read_frame(&self.dir, frame_idx, nx, ny)
    }

    /// Read `pd_{frame_idx:04}.bin` into a validated [`PdSlice2D`].
    pub fn read_pd_frame(&self, frame_idx: usize) -> io::Result<PdSlice2D> {
        PdSlice2D::read_frame(&self.dir, frame_idx)
    }
}
