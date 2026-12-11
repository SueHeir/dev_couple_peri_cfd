//! Unified 2-D `(φ, d_f)` tabulated porous-medium closure support with
//! bilinear and monotone bicubic interpolation, bounds clamping, and CSV+TOML loading.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::radiation_p1::OpticalProperties;

/// Interpolation scheme for [`Tabulated2DClosure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tabulated2DInterpolation {
    /// Piecewise bilinear interpolation in linear value space (`C⁰`, exact for bilinear surfaces).
    Bilinear,
    /// Piecewise bilinear interpolation in `ln(v)` space (strictly positive).
    BilinearLog,
    /// Separable Fritsch–Butland monotone bicubic Hermite (PCHIP) interpolation (`C¹`, zero overshoot).
    #[default]
    MonotoneBicubic,
    /// Separable Fritsch–Butland monotone bicubic Hermite (PCHIP) in `ln(v)` space (strictly positive).
    MonotoneBicubicLog,
}

impl Tabulated2DInterpolation {
    /// Return `true` when this mode interpolates in `ln(v)` space.
    #[inline]
    pub const fn is_log(self) -> bool {
        matches!(self, Self::BilinearLog | Self::MonotoneBicubicLog)
    }

    /// Return the linear-space counterpart of this mode.
    #[inline]
    pub const fn linear_counterpart(self) -> Self {
        match self {
            Self::Bilinear | Self::BilinearLog => Self::Bilinear,
            Self::MonotoneBicubic | Self::MonotoneBicubicLog => Self::MonotoneBicubic,
        }
    }
}

/// Errors returned when constructing or loading a [`Tabulated2DClosure`] or [`PorousClosureBundle2D`].
#[derive(Clone, Debug, PartialEq)]
pub enum Closure2DError {
    /// One of the coordinate axes (`phi` or `d_f`) is empty.
    EmptyAxis {
        /// Axis name (`"phi"` or `"d_f"`).
        axis: &'static str,
    },
    /// Value grid length does not equal `phi.len() * d_f.len()`.
    LengthMismatch {
        /// Number of `phi` knots.
        n_phi: usize,
        /// Number of `d_f` knots.
        n_df: usize,
        /// Provided value slice length.
        values_len: usize,
    },
    /// Solid-fraction knot is non-finite or outside `[0, 1]`.
    InvalidPhi {
        /// Knot index.
        index: usize,
        /// Invalid value.
        value: f64,
    },
    /// Solid-fraction knots are not strictly increasing.
    NonIncreasingPhi {
        /// Knot index (`>= 1`).
        index: usize,
        /// Previous knot value.
        prev: f64,
        /// Current knot value.
        curr: f64,
    },
    /// Characteristic diameter knot `d_f` is non-finite or `<= 0`.
    InvalidDiameter {
        /// Knot index.
        index: usize,
        /// Invalid value.
        value: f64,
    },
    /// Diameter knots `d_f` are not strictly increasing.
    NonIncreasingDiameter {
        /// Knot index (`>= 1`).
        index: usize,
        /// Previous knot value.
        prev: f64,
        /// Current knot value.
        curr: f64,
    },
    /// Output clamping bounds are non-finite (NaN) or inverted (`min > max`).
    InvalidBounds {
        /// Lower bound.
        min: f64,
        /// Upper bound.
        max: f64,
    },
    /// Tabulated value is non-finite, outside `[min, max]`, or `<= 0` in log mode.
    InvalidValue {
        /// Row index along `phi`.
        phi_index: usize,
        /// Column index along `d_f`.
        df_index: usize,
        /// Invalid value.
        value: f64,
        /// Reason string.
        reason: &'static str,
    },
    /// Critical solid fraction `phi_crit` is non-finite or outside `[0, 1]`.
    InvalidPhiCrit(f64),
    /// CSV input is malformed or does not form a complete rectilinear `(phi, d_f)` grid.
    CsvParse(String),
    /// TOML manifest could not be parsed or serialized.
    TomlError(String),
    /// Filesystem read/write failure.
    Io(String),
}

impl fmt::Display for Closure2DError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyAxis { axis } => write!(f, "2-D closure axis '{axis}' must not be empty"),
            Self::LengthMismatch {
                n_phi,
                n_df,
                values_len,
            } => write!(
                f,
                "2-D closure grid length mismatch: expected {n_phi} * {n_df} = {}, got {values_len}",
                n_phi * n_df
            ),
            Self::InvalidPhi { index, value } => {
                write!(f, "invalid phi[{index}] = {value} (must be finite and in [0, 1])")
            }
            Self::NonIncreasingPhi { index, prev, curr } => write!(
                f,
                "phi knots must be strictly increasing: phi[{}]={prev} >= phi[{index}]={curr}",
                index - 1
            ),
            Self::InvalidDiameter { index, value } => {
                write!(f, "invalid d_f[{index}] = {value} (must be finite and > 0)")
            }
            Self::NonIncreasingDiameter { index, prev, curr } => write!(
                f,
                "d_f knots must be strictly increasing: d_f[{}]={prev} >= d_f[{index}]={curr}",
                index - 1
            ),
            Self::InvalidBounds { min, max } => {
                write!(f, "invalid closure bounds: min={min}, max={max}")
            }
            Self::InvalidValue {
                phi_index,
                df_index,
                value,
                reason,
            } => write!(
                f,
                "invalid value[{phi_index}, {df_index}] = {value} ({reason})"
            ),
            Self::InvalidPhiCrit(v) => {
                write!(f, "invalid phi_crit = {v} (must be finite and in [0, 1])")
            }
            Self::CsvParse(msg) => write!(f, "CSV parse error: {msg}"),
            Self::TomlError(msg) => write!(f, "TOML error: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for Closure2DError {}

#[inline]
fn clamp_endpoint_slope(d_raw: f64, secant: f64) -> f64 {
    if secant == 0.0 || (d_raw > 0.0) != (secant > 0.0) {
        0.0
    } else if d_raw.abs() > 3.0 * secant.abs() {
        3.0 * secant
    } else {
        d_raw
    }
}

fn compute_pchip_slopes_1d(x: &[f64], y: &[f64], out: &mut [f64]) {
    let n = x.len();
    debug_assert_eq!(y.len(), n);
    debug_assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 0.0;
        return;
    }
    if n == 2 {
        let s = (y[1] - y[0]) / (x[1] - x[0]);
        out[0] = s;
        out[1] = s;
        return;
    }

    for i in 1..(n - 1) {
        let hm = x[i] - x[i - 1];
        let hp = x[i + 1] - x[i];
        let dm = (y[i] - y[i - 1]) / hm;
        let dp = (y[i + 1] - y[i]) / hp;
        if dm == 0.0 || dp == 0.0 || (dm > 0.0) != (dp > 0.0) {
            out[i] = 0.0;
        } else {
            let w1 = 2.0 * hp + hm;
            let w2 = hp + 2.0 * hm;
            out[i] = (w1 + w2) / (w1 / dm + w2 / dp);
        }
    }

    let h0 = x[1] - x[0];
    let h1 = x[2] - x[1];
    let delta0 = (y[1] - y[0]) / h0;
    let delta1 = (y[2] - y[1]) / h1;
    out[0] = clamp_endpoint_slope(((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1), delta0);

    let hn = x[n - 1] - x[n - 2];
    let hnm1 = x[n - 2] - x[n - 3];
    let deltan = (y[n - 1] - y[n - 2]) / hn;
    let deltanm1 = (y[n - 2] - y[n - 3]) / hnm1;
    out[n - 1] = clamp_endpoint_slope(
        ((2.0 * hn + hnm1) * deltan - hn * deltanm1) / (hn + hnm1),
        deltan,
    );
}

#[inline]
fn eval_hermite(t: f64, h: f64, y0: f64, y1: f64, d0: f64, d1: f64) -> f64 {
    let om_t = 1.0 - t;
    let t2 = t * t;
    let h01 = t2 * (3.0 - 2.0 * t);
    let h10 = t * om_t * om_t;
    let h11 = -t2 * om_t;
    y0 + h01 * (y1 - y0) + h * (h10 * d0 + h11 * d1)
}

#[inline]
fn locate_bracket(knots: &[f64], x: f64) -> usize {
    let n = knots.len();
    debug_assert!(n >= 2);
    if x <= knots[0] {
        return 0;
    }
    if x >= knots[n - 1] {
        return n - 2;
    }
    let idx = knots.partition_point(|&k| k <= x);
    idx.saturating_sub(1).min(n - 2)
}

/// 2-D tabulated scalar closure over `(φ, d_f)` with flat SoA storage,
/// bilinear or monotone bicubic interpolation, and bounds clamping.
#[derive(Clone, Debug, PartialEq)]
pub struct Tabulated2DClosure {
    phi: Vec<f64>,
    d_f: Vec<f64>,
    values: Vec<f64>,
    ln_values: Vec<f64>,
    d_df: Vec<f64>,
    mode: Tabulated2DInterpolation,
    min_value: f64,
    max_value: f64,
}

impl Tabulated2DClosure {
    /// Validate and construct a 2-D closure table stored in row-major order `values[i * d_f.len() + j]`.
    pub fn try_new(
        phi: Vec<f64>,
        d_f: Vec<f64>,
        values: Vec<f64>,
        mode: Tabulated2DInterpolation,
        min_value: f64,
        max_value: f64,
    ) -> Result<Self, Closure2DError> {
        if phi.is_empty() {
            return Err(Closure2DError::EmptyAxis { axis: "phi" });
        }
        if d_f.is_empty() {
            return Err(Closure2DError::EmptyAxis { axis: "d_f" });
        }
        if min_value.is_nan() || max_value.is_nan() || min_value > max_value {
            return Err(Closure2DError::InvalidBounds {
                min: min_value,
                max: max_value,
            });
        }
        let n_phi = phi.len();
        let n_df = d_f.len();
        if values.len() != n_phi * n_df {
            return Err(Closure2DError::LengthMismatch {
                n_phi,
                n_df,
                values_len: values.len(),
            });
        }

        for i in 0..n_phi {
            let p = phi[i];
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(Closure2DError::InvalidPhi { index: i, value: p });
            }
            if i > 0 && p <= phi[i - 1] {
                return Err(Closure2DError::NonIncreasingPhi {
                    index: i,
                    prev: phi[i - 1],
                    curr: p,
                });
            }
        }

        for j in 0..n_df {
            let d = d_f[j];
            if !d.is_finite() || d <= 0.0 {
                return Err(Closure2DError::InvalidDiameter { index: j, value: d });
            }
            if j > 0 && d <= d_f[j - 1] {
                return Err(Closure2DError::NonIncreasingDiameter {
                    index: j,
                    prev: d_f[j - 1],
                    curr: d,
                });
            }
        }

        for i in 0..n_phi {
            for j in 0..n_df {
                let v = values[i * n_df + j];
                if !v.is_finite() {
                    return Err(Closure2DError::InvalidValue {
                        phi_index: i,
                        df_index: j,
                        value: v,
                        reason: "must be finite",
                    });
                }
                if v < min_value || v > max_value {
                    return Err(Closure2DError::InvalidValue {
                        phi_index: i,
                        df_index: j,
                        value: v,
                        reason: "outside [min_value, max_value]",
                    });
                }
                if mode.is_log() && v <= 0.0 {
                    return Err(Closure2DError::InvalidValue {
                        phi_index: i,
                        df_index: j,
                        value: v,
                        reason: "must be > 0 in log interpolation mode",
                    });
                }
            }
        }

        let ln_values = if mode.is_log() {
            values.iter().map(|&v| v.ln()).collect()
        } else {
            Vec::new()
        };

        let d_df = match mode {
            Tabulated2DInterpolation::Bilinear | Tabulated2DInterpolation::BilinearLog => Vec::new(),
            Tabulated2DInterpolation::MonotoneBicubic
            | Tabulated2DInterpolation::MonotoneBicubicLog => {
                let src = if mode.is_log() { &ln_values } else { &values };
                let mut slopes = vec![0.0; n_phi * n_df];
                for i in 0..n_phi {
                    let row_start = i * n_df;
                    compute_pchip_slopes_1d(
                        &d_f,
                        &src[row_start..row_start + n_df],
                        &mut slopes[row_start..row_start + n_df],
                    );
                }
                slopes
            }
        };

        Ok(Self {
            phi,
            d_f,
            values,
            ln_values,
            d_df,
            mode,
            min_value,
            max_value,
        })
    }

    /// Construct a constant 1×1 closure returning `value` everywhere.
    ///
    /// # Panics
    /// Panics if `value` is not finite or outside `[min_value, max_value]`.
    pub fn constant(value: f64, min_value: f64, max_value: f64) -> Self {
        Self::try_new(
            vec![0.0],
            vec![1.0],
            vec![value],
            Tabulated2DInterpolation::Bilinear,
            min_value,
            max_value,
        )
        .expect("invalid constant Tabulated2DClosure")
    }

    /// Construct a bilinear non-negative closure table (`min_value = 0.0`).
    pub fn try_bilinear(
        phi: Vec<f64>,
        d_f: Vec<f64>,
        values: Vec<f64>,
    ) -> Result<Self, Closure2DError> {
        Self::try_new(
            phi,
            d_f,
            values,
            Tabulated2DInterpolation::Bilinear,
            0.0,
            f64::INFINITY,
        )
    }

    /// Construct a monotone bicubic non-negative closure table (`min_value = 0.0`).
    pub fn try_monotone(
        phi: Vec<f64>,
        d_f: Vec<f64>,
        values: Vec<f64>,
    ) -> Result<Self, Closure2DError> {
        Self::try_new(
            phi,
            d_f,
            values,
            Tabulated2DInterpolation::MonotoneBicubic,
            0.0,
            f64::INFINITY,
        )
    }

    /// Construct a strictly positive monotone bicubic log-space closure table.
    pub fn try_monotone_log(
        phi: Vec<f64>,
        d_f: Vec<f64>,
        values: Vec<f64>,
    ) -> Result<Self, Closure2DError> {
        Self::try_new(
            phi,
            d_f,
            values,
            Tabulated2DInterpolation::MonotoneBicubicLog,
            f64::MIN_POSITIVE,
            f64::INFINITY,
        )
    }

    /// Solid-fraction knot axis `φ`.
    #[inline]
    pub fn phi(&self) -> &[f64] {
        &self.phi
    }

    /// Characteristic diameter knot axis `d_f` \[m\].
    #[inline]
    pub fn d_f(&self) -> &[f64] {
        &self.d_f
    }

    /// Row-major tabulated values `values[i * d_f.len() + j]`.
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Active interpolation mode.
    #[inline]
    pub fn mode(&self) -> Tabulated2DInterpolation {
        self.mode
    }

    /// Output clamping bounds `(min_value, max_value)`.
    #[inline]
    pub fn bounds(&self) -> (f64, f64) {
        (self.min_value, self.max_value)
    }

    /// Tabulated solid-fraction range `(φ_min, φ_max)`.
    #[inline]
    pub fn phi_range(&self) -> (f64, f64) {
        (self.phi[0], self.phi[self.phi.len() - 1])
    }

    /// Tabulated characteristic diameter range `(d_f_min, d_f_max)` \[m\].
    #[inline]
    pub fn d_f_range(&self) -> (f64, f64) {
        (self.d_f[0], self.d_f[self.d_f.len() - 1])
    }

    #[inline]
    fn eval_row_monotone(&self, src: &[f64], row: usize, j: usize, t_df: f64, h_df: f64) -> f64 {
        let n_df = self.d_f.len();
        let base = row * n_df;
        if n_df == 1 {
            return src[base];
        }
        eval_hermite(
            t_df,
            h_df,
            src[base + j],
            src[base + j + 1],
            self.d_df[base + j],
            self.d_df[base + j + 1],
        )
    }

    /// Evaluate the closure at `(φ, d_f)` with boundary coordinate clamping and output bounds clamping.
    #[inline]
    pub fn eval(&self, phi: f64, d_f: f64) -> f64 {
        let n_phi = self.phi.len();
        let n_df = self.d_f.len();
        let p = phi.clamp(self.phi[0], self.phi[n_phi - 1]);
        let d = d_f.clamp(self.d_f[0], self.d_f[n_df - 1]);

        let src = if self.mode.is_log() {
            &self.ln_values
        } else {
            &self.values
        };

        let raw = match self.mode {
            Tabulated2DInterpolation::Bilinear | Tabulated2DInterpolation::BilinearLog => {
                let (i, t_phi) = if n_phi == 1 {
                    (0, 0.0)
                } else {
                    let i = locate_bracket(&self.phi, p);
                    (i, (p - self.phi[i]) / (self.phi[i + 1] - self.phi[i]))
                };
                let (j, t_df) = if n_df == 1 {
                    (0, 0.0)
                } else {
                    let j = locate_bracket(&self.d_f, d);
                    (j, (d - self.d_f[j]) / (self.d_f[j + 1] - self.d_f[j]))
                };
                let i1 = if n_phi == 1 { 0 } else { i + 1 };
                let j1 = if n_df == 1 { 0 } else { j + 1 };
                let v00 = src[i * n_df + j];
                let v01 = src[i * n_df + j1];
                let v10 = src[i1 * n_df + j];
                let v11 = src[i1 * n_df + j1];
                let v0 = v00 + t_df * (v01 - v00);
                let v1 = v10 + t_df * (v11 - v10);
                v0 + t_phi * (v1 - v0)
            }
            Tabulated2DInterpolation::MonotoneBicubic
            | Tabulated2DInterpolation::MonotoneBicubicLog => {
                let (j, t_df, h_df) = if n_df == 1 {
                    (0, 0.0, 1.0)
                } else {
                    let j = locate_bracket(&self.d_f, d);
                    let h = self.d_f[j + 1] - self.d_f[j];
                    (j, (d - self.d_f[j]) / h, h)
                };

                if n_phi == 1 {
                    self.eval_row_monotone(src, 0, j, t_df, h_df)
                } else if n_phi == 2 {
                    let y0 = self.eval_row_monotone(src, 0, j, t_df, h_df);
                    let y1 = self.eval_row_monotone(src, 1, j, t_df, h_df);
                    let t_phi = (p - self.phi[0]) / (self.phi[1] - self.phi[0]);
                    y0 + t_phi * (y1 - y0)
                } else {
                    let i = locate_bracket(&self.phi, p);
                    let h_phi = self.phi[i + 1] - self.phi[i];
                    let t_phi = (p - self.phi[i]) / h_phi;

                    let y_i = self.eval_row_monotone(src, i, j, t_df, h_df);
                    let y_ip1 = self.eval_row_monotone(src, i + 1, j, t_df, h_df);
                    let sec = (y_ip1 - y_i) / h_phi;

                    // Compute exact Fritsch–Butland slope at row `i` using at most one extra row.
                    let d0 = if i == 0 {
                        let y2 = self.eval_row_monotone(src, 2, j, t_df, h_df);
                        let h1 = self.phi[2] - self.phi[1];
                        let sec1 = (y2 - y_ip1) / h1;
                        clamp_endpoint_slope(
                            ((2.0 * h_phi + h1) * sec - h_phi * sec1) / (h_phi + h1),
                            sec,
                        )
                    } else {
                        let ym = self.eval_row_monotone(src, i - 1, j, t_df, h_df);
                        let hm = self.phi[i] - self.phi[i - 1];
                        let dm = (y_i - ym) / hm;
                        if dm == 0.0 || sec == 0.0 || (dm > 0.0) != (sec > 0.0) {
                            0.0
                        } else {
                            let w1 = 2.0 * h_phi + hm;
                            let w2 = h_phi + 2.0 * hm;
                            (w1 + w2) / (w1 / dm + w2 / sec)
                        }
                    };

                    // Compute exact Fritsch–Butland slope at row `i + 1` using at most one extra row.
                    let d1 = if i + 1 == n_phi - 1 {
                        let ym = self.eval_row_monotone(src, i - 1, j, t_df, h_df);
                        let hm = self.phi[i] - self.phi[i - 1];
                        let secm = (y_i - ym) / hm;
                        clamp_endpoint_slope(
                            ((2.0 * h_phi + hm) * sec - h_phi * secm) / (h_phi + hm),
                            sec,
                        )
                    } else {
                        let yp = self.eval_row_monotone(src, i + 2, j, t_df, h_df);
                        let hp = self.phi[i + 2] - self.phi[i + 1];
                        let dp = (yp - y_ip1) / hp;
                        if sec == 0.0 || dp == 0.0 || (sec > 0.0) != (dp > 0.0) {
                            0.0
                        } else {
                            let w1 = 2.0 * hp + h_phi;
                            let w2 = hp + 2.0 * h_phi;
                            (w1 + w2) / (w1 / sec + w2 / dp)
                        }
                    };

                    eval_hermite(t_phi, h_phi, y_i, y_ip1, d0, d1)
                }
            }
        };

        let val = if self.mode.is_log() { raw.exp() } else { raw };
        val.clamp(self.min_value, self.max_value)
    }

    /// Allocation-free SoA batch evaluation over `(phi[k], d_f[k])`.
    ///
    /// # Panics
    /// Panics if `phi.len() != d_f.len()` or `out.len() != phi.len()`.
    pub fn eval_soa(&self, phi: &[f64], d_f: &[f64], out: &mut [f64]) {
        assert_eq!(phi.len(), d_f.len(), "phi and d_f length mismatch");
        assert_eq!(out.len(), phi.len(), "out length mismatch");
        for k in 0..phi.len() {
            out[k] = self.eval(phi[k], d_f[k]);
        }
    }

    /// Parse a single 2-D closure column `value_col` from CSV text containing `phi` and `d_f` columns.
    pub fn from_csv_str(
        csv: &str,
        value_col: &str,
        mode: Tabulated2DInterpolation,
        min_value: f64,
        max_value: f64,
    ) -> Result<Self, Closure2DError> {
        let grid = ParsedCsvGrid::parse(csv)?;
        let values = grid.column(value_col)?;
        Self::try_new(grid.phi, grid.d_f, values, mode, min_value, max_value)
    }

    /// Serialize this 2-D closure table to CSV text with columns `phi,d_f,<value_col>`.
    pub fn to_csv_string(&self, value_col: &str) -> String {
        let mut out = format!("phi,d_f,{value_col}\n");
        let n_df = self.d_f.len();
        for (i, &p) in self.phi.iter().enumerate() {
            for (j, &d) in self.d_f.iter().enumerate() {
                let v = self.values[i * n_df + j];
                out.push_str(&format!("{p:.17e},{d:.17e},{v:.17e}\n"));
            }
        }
        out
    }
}

struct ParsedCsvGrid {
    headers: Vec<String>,
    phi: Vec<f64>,
    d_f: Vec<f64>,
    // cols[col_idx][i * n_df + j]
    cols: Vec<Vec<f64>>,
}

impl ParsedCsvGrid {
    fn parse(csv: &str) -> Result<Self, Closure2DError> {
        let mut lines = csv
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));

        let header_line = lines
            .next()
            .ok_or_else(|| Closure2DError::CsvParse("empty CSV input".to_string()))?;
        let headers: Vec<String> = header_line
            .split(',')
            .map(|h| h.trim().to_string())
            .collect();
        let n_cols = headers.len();
        if n_cols < 3 {
            return Err(Closure2DError::CsvParse(
                "CSV header must contain at least phi, d_f, and one value column".to_string(),
            ));
        }

        let phi_col = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case("phi"))
            .ok_or_else(|| Closure2DError::CsvParse("missing required 'phi' column".to_string()))?;
        let df_col = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case("d_f"))
            .ok_or_else(|| Closure2DError::CsvParse("missing required 'd_f' column".to_string()))?;

        let mut rows: Vec<Vec<f64>> = Vec::new();
        for (line_idx, line) in lines.enumerate() {
            let parts: Vec<&str> = line.split(',').map(str::trim).collect();
            if parts.len() != n_cols {
                return Err(Closure2DError::CsvParse(format!(
                    "row {} has {} columns, expected {n_cols}",
                    line_idx + 1,
                    parts.len()
                )));
            }
            let mut row = Vec::with_capacity(n_cols);
            for (c, tok) in parts.iter().enumerate() {
                let v: f64 = tok.parse().map_err(|_| {
                    Closure2DError::CsvParse(format!(
                        "row {} column '{}' invalid float '{}'",
                        line_idx + 1,
                        headers[c],
                        tok
                    ))
                })?;
                if !v.is_finite() {
                    return Err(Closure2DError::CsvParse(format!(
                        "row {} column '{}' must be finite",
                        line_idx + 1,
                        headers[c]
                    )));
                }
                row.push(v);
            }
            rows.push(row);
        }

        if rows.is_empty() {
            return Err(Closure2DError::CsvParse("CSV has no data rows".to_string()));
        }

        rows.sort_by(|a, b| {
            a[phi_col]
                .total_cmp(&b[phi_col])
                .then_with(|| a[df_col].total_cmp(&b[df_col]))
        });

        let mut phi = Vec::new();
        let mut d_f = Vec::new();
        for r in &rows {
            let p = r[phi_col];
            let d = r[df_col];
            if phi.last().copied() != Some(p) {
                phi.push(p);
            }
            if !d_f.contains(&d) {
                d_f.push(d);
            }
        }
        d_f.sort_by(f64::total_cmp);

        let n_phi = phi.len();
        let n_df = d_f.len();
        if rows.len() != n_phi * n_df {
            return Err(Closure2DError::CsvParse(format!(
                "CSV rows ({}) do not form a complete rectilinear {n_phi}x{n_df} (phi, d_f) grid",
                rows.len()
            )));
        }

        for i in 0..n_phi {
            for j in 0..n_df {
                let row = &rows[i * n_df + j];
                if row[phi_col] != phi[i] || row[df_col] != d_f[j] {
                    return Err(Closure2DError::CsvParse(format!(
                        "missing or duplicate grid point at (phi={}, d_f={})",
                        phi[i], d_f[j]
                    )));
                }
            }
        }

        let mut cols = vec![vec![0.0; n_phi * n_df]; n_cols];
        for (idx, row) in rows.iter().enumerate() {
            for c in 0..n_cols {
                cols[c][idx] = row[c];
            }
        }

        Ok(Self {
            headers,
            phi,
            d_f,
            cols,
        })
    }

    fn find_column(&self, name: &str) -> Option<usize> {
        self.headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
    }

    fn column(&self, name: &str) -> Result<Vec<f64>, Closure2DError> {
        let idx = self
            .find_column(name)
            .ok_or_else(|| Closure2DError::CsvParse(format!("missing column '{name}'")))?;
        Ok(self.cols[idx].clone())
    }
}

/// Optional per-closure interpolation overrides in [`PorousClosureManifest2D`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClosureInterpolationOverrides {
    /// Override for `K_para`.
    pub k_para: Option<Tabulated2DInterpolation>,
    /// Override for `K_perp`.
    pub k_perp: Option<Tabulated2DInterpolation>,
    /// Override for `beta_para`.
    pub beta_para: Option<Tabulated2DInterpolation>,
    /// Override for `beta_perp`.
    pub beta_perp: Option<Tabulated2DInterpolation>,
    /// Override for `tau_para`.
    pub tau_para: Option<Tabulated2DInterpolation>,
    /// Override for `tau_perp`.
    pub tau_perp: Option<Tabulated2DInterpolation>,
    /// Override for `contact_shielding`.
    pub contact_shielding: Option<Tabulated2DInterpolation>,
    /// Override for `k_s_para`.
    pub k_s_para: Option<Tabulated2DInterpolation>,
    /// Override for `k_s_perp`.
    pub k_s_perp: Option<Tabulated2DInterpolation>,
    /// Override for `h_gs_scale`.
    pub h_gs_scale: Option<Tabulated2DInterpolation>,
    /// Override for `beta_rad`.
    pub beta_rad: Option<Tabulated2DInterpolation>,
    /// Override for `kappa_a`.
    pub kappa_a: Option<Tabulated2DInterpolation>,
    /// Override for `modulus_scale`.
    pub modulus_scale: Option<Tabulated2DInterpolation>,
}

/// Optional constant scalar fallbacks when a CSV omits a closure column.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ClosureScalarDefaults {
    /// Default `contact_shielding` `g` in `[0, 1]`.
    pub contact_shielding: Option<f64>,
    /// Default `h_gs_scale` (`>= 0`).
    pub h_gs_scale: Option<f64>,
    /// Default `modulus_scale` (`>= 0`).
    pub modulus_scale: Option<f64>,
}

/// TOML manifest describing a [`PorousClosureBundle2D`] and its companion CSV table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PorousClosureManifest2D {
    /// Relative or absolute path to the companion `(phi, d_f)` CSV table.
    pub table_csv: String,
    /// Critical solid volume fraction `φ_crit ∈ [0, 1]`.
    pub phi_crit: f64,
    /// Default interpolation mode for all tabulated closures.
    #[serde(default)]
    pub interpolation: Tabulated2DInterpolation,
    /// Optional per-closure interpolation mode overrides.
    #[serde(default)]
    pub overrides: ClosureInterpolationOverrides,
    /// Optional constant defaults for omitted CSV columns.
    #[serde(default)]
    pub defaults: ClosureScalarDefaults,
}

/// Unified bundle of homogenized anisotropic 2-D `(φ, d_f)` porous-medium closures.
#[derive(Clone, Debug, PartialEq)]
pub struct PorousClosureBundle2D {
    /// Parallel intrinsic permeability `K_para(φ, d_f)` \[m²\] (`> 0`).
    pub k_para: Tabulated2DClosure,
    /// Transverse intrinsic permeability `K_perp(φ, d_f)` \[m²\] (`> 0`).
    pub k_perp: Tabulated2DClosure,
    /// Parallel Forchheimer inertial coefficient `β_para(φ, d_f)` [m⁻¹] (`>= 0`).
    pub beta_para: Tabulated2DClosure,
    /// Transverse Forchheimer inertial coefficient `β_perp(φ, d_f)` [m⁻¹] (`>= 0`).
    pub beta_perp: Tabulated2DClosure,
    /// Parallel diffusion tortuosity `τ_para(φ, d_f)` (`> 0`).
    pub tau_para: Tabulated2DClosure,
    /// Transverse diffusion tortuosity `τ_perp(φ, d_f)` (`> 0`).
    pub tau_perp: Tabulated2DClosure,
    /// Contact shielding factor `g(φ, d_f) ∈ [0, 1]`.
    pub contact_shielding: Tabulated2DClosure,
    /// Parallel effective solid thermal conductivity `k_{s,para}(φ, d_f)` [W/(m·K)] (`>= 0`).
    pub k_s_para: Tabulated2DClosure,
    /// Transverse effective solid thermal conductivity `k_{s,perp}(φ, d_f)` [W/(m·K)] (`>= 0`).
    pub k_s_perp: Tabulated2DClosure,
    /// Dimensionless interphase heat-transfer multiplier `h_{gs,scale}(φ, d_f)` (`>= 0`).
    pub h_gs_scale: Tabulated2DClosure,
    /// Transport-corrected radiative extinction coefficient `β_rad(φ, d_f)` [1/m] (`>= 0`).
    pub beta_rad: Tabulated2DClosure,
    /// Radiative absorption coefficient `κ_a(φ, d_f)` [1/m] (`>= 0`).
    pub kappa_a: Tabulated2DClosure,
    /// Dimensionless elastic modulus scale `E(φ, d_f)` (`>= 0`).
    pub modulus_scale: Tabulated2DClosure,
    /// Critical solid volume fraction `φ_crit ∈ [0, 1]`.
    pub phi_crit: f64,
}

fn build_bundle_table(
    grid: &ParsedCsvGrid,
    col_name: &str,
    default_mode: Tabulated2DInterpolation,
    override_mode: Option<Tabulated2DInterpolation>,
    min_value: f64,
    max_value: f64,
    scalar_fallback: Option<f64>,
) -> Result<Tabulated2DClosure, Closure2DError> {
    let values = match grid.column(col_name) {
        Ok(v) => v,
        Err(err) => {
            if let Some(c) = scalar_fallback {
                vec![c; grid.phi.len() * grid.d_f.len()]
            } else {
                return Err(err);
            }
        }
    };
    let mode = match override_mode {
        Some(m) => m,
        None if default_mode.is_log() && values.iter().any(|&v| v <= 0.0) => {
            default_mode.linear_counterpart()
        }
        None => default_mode,
    };
    Tabulated2DClosure::try_new(
        grid.phi.clone(),
        grid.d_f.clone(),
        values,
        mode,
        min_value,
        max_value,
    )
}

impl PorousClosureBundle2D {
    /// Parse a [`PorousClosureBundle2D`] from TOML manifest text and CSV table text.
    pub fn from_csv_and_toml_str(toml_str: &str, csv_str: &str) -> Result<Self, Closure2DError> {
        let manifest: PorousClosureManifest2D =
            toml::from_str(toml_str).map_err(|e| Closure2DError::TomlError(e.to_string()))?;
        if !manifest.phi_crit.is_finite() || !(0.0..=1.0).contains(&manifest.phi_crit) {
            return Err(Closure2DError::InvalidPhiCrit(manifest.phi_crit));
        }
        let grid = ParsedCsvGrid::parse(csv_str)?;
        let dm = manifest.interpolation;
        let ov = &manifest.overrides;
        let df = &manifest.defaults;

        Ok(Self {
            k_para: build_bundle_table(
                &grid,
                "K_para",
                dm,
                ov.k_para,
                f64::MIN_POSITIVE,
                f64::INFINITY,
                None,
            )?,
            k_perp: build_bundle_table(
                &grid,
                "K_perp",
                dm,
                ov.k_perp,
                f64::MIN_POSITIVE,
                f64::INFINITY,
                None,
            )?,
            beta_para: build_bundle_table(
                &grid,
                "beta_para",
                dm,
                ov.beta_para,
                0.0,
                f64::INFINITY,
                None,
            )?,
            beta_perp: build_bundle_table(
                &grid,
                "beta_perp",
                dm,
                ov.beta_perp,
                0.0,
                f64::INFINITY,
                None,
            )?,
            tau_para: build_bundle_table(
                &grid,
                "tau_para",
                dm,
                ov.tau_para,
                f64::MIN_POSITIVE,
                f64::INFINITY,
                None,
            )?,
            tau_perp: build_bundle_table(
                &grid,
                "tau_perp",
                dm,
                ov.tau_perp,
                f64::MIN_POSITIVE,
                f64::INFINITY,
                None,
            )?,
            contact_shielding: build_bundle_table(
                &grid,
                "contact_shielding",
                dm,
                ov.contact_shielding,
                0.0,
                1.0,
                df.contact_shielding,
            )?,
            k_s_para: build_bundle_table(
                &grid,
                "k_s_para",
                dm,
                ov.k_s_para,
                0.0,
                f64::INFINITY,
                None,
            )?,
            k_s_perp: build_bundle_table(
                &grid,
                "k_s_perp",
                dm,
                ov.k_s_perp,
                0.0,
                f64::INFINITY,
                None,
            )?,
            h_gs_scale: build_bundle_table(
                &grid,
                "h_gs_scale",
                dm,
                ov.h_gs_scale,
                0.0,
                f64::INFINITY,
                df.h_gs_scale,
            )?,
            beta_rad: build_bundle_table(
                &grid,
                "beta_rad",
                dm,
                ov.beta_rad,
                0.0,
                f64::INFINITY,
                None,
            )?,
            kappa_a: build_bundle_table(
                &grid,
                "kappa_a",
                dm,
                ov.kappa_a,
                0.0,
                f64::INFINITY,
                None,
            )?,
            modulus_scale: build_bundle_table(
                &grid,
                "modulus_scale",
                dm,
                ov.modulus_scale,
                0.0,
                f64::INFINITY,
                df.modulus_scale,
            )?,
            phi_crit: manifest.phi_crit,
        })
    }

    /// Load a [`PorousClosureBundle2D`] from a TOML manifest file on disk (resolving `table_csv` relative to its parent directory).
    pub fn from_toml_file(path: impl AsRef<Path>) -> Result<Self, Closure2DError> {
        let toml_path = path.as_ref();
        let toml_str = std::fs::read_to_string(toml_path)
            .map_err(|e| Closure2DError::Io(format!("{}: {e}", toml_path.display())))?;
        let manifest: PorousClosureManifest2D =
            toml::from_str(&toml_str).map_err(|e| Closure2DError::TomlError(e.to_string()))?;
        let csv_path = {
            let p = Path::new(&manifest.table_csv);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                toml_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(p)
            }
        };
        let csv_str = std::fs::read_to_string(&csv_path)
            .map_err(|e| Closure2DError::Io(format!("{}: {e}", csv_path.display())))?;
        Self::from_csv_and_toml_str(&toml_str, &csv_str)
    }

    /// Parse a [`PorousClosureBundle2D`] directly from CSV text with uniform `phi_crit` and interpolation mode.
    pub fn from_csv_str(
        csv_str: &str,
        phi_crit: f64,
        mode: Tabulated2DInterpolation,
    ) -> Result<Self, Closure2DError> {
        let manifest = PorousClosureManifest2D {
            table_csv: "inline.csv".to_string(),
            phi_crit,
            interpolation: mode,
            overrides: ClosureInterpolationOverrides::default(),
            defaults: ClosureScalarDefaults::default(),
        };
        let toml_str =
            toml::to_string(&manifest).map_err(|e| Closure2DError::TomlError(e.to_string()))?;
        Self::from_csv_and_toml_str(&toml_str, csv_str)
    }

    /// Serialize the bundle into a companion `(toml_manifest, csv_table)` pair for round-trip persistence.
    pub fn to_toml_and_csv(&self, csv_filename: &str) -> Result<(String, String), Closure2DError> {
        let default_mode = self.k_para.mode();
        let ov = |m: Tabulated2DInterpolation| if m == default_mode { None } else { Some(m) };
        let manifest = PorousClosureManifest2D {
            table_csv: csv_filename.to_string(),
            phi_crit: self.phi_crit,
            interpolation: default_mode,
            overrides: ClosureInterpolationOverrides {
                k_para: None,
                k_perp: ov(self.k_perp.mode()),
                beta_para: ov(self.beta_para.mode()),
                beta_perp: ov(self.beta_perp.mode()),
                tau_para: ov(self.tau_para.mode()),
                tau_perp: ov(self.tau_perp.mode()),
                contact_shielding: ov(self.contact_shielding.mode()),
                k_s_para: ov(self.k_s_para.mode()),
                k_s_perp: ov(self.k_s_perp.mode()),
                h_gs_scale: ov(self.h_gs_scale.mode()),
                beta_rad: ov(self.beta_rad.mode()),
                kappa_a: ov(self.kappa_a.mode()),
                modulus_scale: ov(self.modulus_scale.mode()),
            },
            defaults: ClosureScalarDefaults::default(),
        };
        let toml_str =
            toml::to_string_pretty(&manifest).map_err(|e| Closure2DError::TomlError(e.to_string()))?;
        let csv_str = self.to_csv_string();
        Ok((toml_str, csv_str))
    }

    /// Serialize all 13 closure fields onto the `k_para` `(phi, d_f)` grid as CSV text.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::from(
            "phi,d_f,K_para,K_perp,beta_para,beta_perp,tau_para,tau_perp,contact_shielding,k_s_para,k_s_perp,h_gs_scale,beta_rad,kappa_a,modulus_scale\n",
        );
        for &p in self.k_para.phi() {
            for &d in self.k_para.d_f() {
                out.push_str(&format!(
                    "{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}\n",
                    p,
                    d,
                    self.k_para.eval(p, d),
                    self.k_perp.eval(p, d),
                    self.beta_para.eval(p, d),
                    self.beta_perp.eval(p, d),
                    self.tau_para.eval(p, d),
                    self.tau_perp.eval(p, d),
                    self.contact_shielding.eval(p, d),
                    self.k_s_para.eval(p, d),
                    self.k_s_perp.eval(p, d),
                    self.h_gs_scale.eval(p, d),
                    self.beta_rad.eval(p, d),
                    self.kappa_a.eval(p, d),
                    self.modulus_scale.eval(p, d),
                ));
            }
        }
        out
    }

    /// Evaluate `(K_para, K_perp)` \[m²\] at `(φ, d_f)`.
    #[inline]
    pub fn eval_permeability(&self, phi: f64, d_f: f64) -> (f64, f64) {
        (self.k_para.eval(phi, d_f), self.k_perp.eval(phi, d_f))
    }

    /// Evaluate `(β_para, β_perp)` [m⁻¹] at `(φ, d_f)`.
    #[inline]
    pub fn eval_forchheimer(&self, phi: f64, d_f: f64) -> (f64, f64) {
        (self.beta_para.eval(phi, d_f), self.beta_perp.eval(phi, d_f))
    }

    /// Evaluate `(τ_para, τ_perp)` at `(φ, d_f)`.
    #[inline]
    pub fn eval_tortuosity(&self, phi: f64, d_f: f64) -> (f64, f64) {
        (self.tau_para.eval(phi, d_f), self.tau_perp.eval(phi, d_f))
    }

    /// Evaluate contact shielding factor `g(φ, d_f) ∈ [0, 1]`.
    #[inline]
    pub fn eval_contact_shielding(&self, phi: f64, d_f: f64) -> f64 {
        self.contact_shielding.eval(phi, d_f)
    }

    /// Evaluate `(k_{s,para}, k_{s,perp})` [W/(m·K)] at `(φ, d_f)`.
    #[inline]
    pub fn eval_solid_conductivity(&self, phi: f64, d_f: f64) -> (f64, f64) {
        (self.k_s_para.eval(phi, d_f), self.k_s_perp.eval(phi, d_f))
    }

    /// Evaluate interphase heat-transfer multiplier `h_{gs,scale}(φ, d_f)`.
    #[inline]
    pub fn eval_h_gs_scale(&self, phi: f64, d_f: f64) -> f64 {
        self.h_gs_scale.eval(phi, d_f)
    }

    /// Evaluate radiative optical property pair `(β_rad, κ_a)` [1/m] at `(φ, d_f)`.
    #[inline]
    pub fn eval_optical(&self, phi: f64, d_f: f64) -> OpticalProperties {
        OpticalProperties {
            beta_rad: self.beta_rad.eval(phi, d_f),
            kappa_a: self.kappa_a.eval(phi, d_f),
        }
    }

    /// Evaluate elastic modulus scale `E(φ, d_f)`.
    #[inline]
    pub fn eval_modulus_scale(&self, phi: f64, d_f: f64) -> f64 {
        self.modulus_scale.eval(phi, d_f)
    }

    /// Return `true` when `φ < φ_crit`.
    #[inline]
    pub fn is_below_critical(&self, phi: f64) -> bool {
        phi < self.phi_crit
    }
}
