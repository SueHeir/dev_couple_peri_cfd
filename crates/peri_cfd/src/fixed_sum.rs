//! Sums that do not depend on the order of their terms, nor on how ranks share them.

#[cfg(feature = "mpi-routing")]
use grass_mpi::CommBackend;

/// Places of a sum below the leading bit of its bound; a `f64` has 53.
const PLACES: i32 = 75;
/// Bits of a sum that travel in one `f64`, which adds them exactly over up to 2^14 ranks.
#[cfg(feature = "mpi-routing")]
const LIMB: u32 = 39;

/// A sum in fixed point: each term is cut at the same place, and integers add exactly.
///
/// The value is rounded to `f64` only once, from a total that holds up to 2^40 terms.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FixedSum {
    total: i128,
    /// A power of two, or NaN if the terms are not finite.
    scale: f64,
}

impl FixedSum {
    /// An empty sum for terms of at most `bound` in size, which must be the same on every rank.
    pub(crate) fn new(bound: f64) -> Self {
        let scale = if bound.is_finite() {
            let exponent = (bound.to_bits() >> 52) as i32 - 1022;
            2f64.powi((PLACES - exponent).min(1000))
        } else {
            f64::NAN
        };
        FixedSum { total: 0, scale }
    }

    #[inline]
    pub(crate) fn add(&mut self, term: f64) {
        self.total += (term * self.scale) as i128;
    }

    /// Adds the totals of all ranks; every rank must call it.
    #[cfg(feature = "mpi-routing")]
    pub(crate) fn reduce(&mut self, comm: &dyn CommBackend) {
        if comm.size() == 1 {
            return;
        }
        let low = (1i128 << LIMB) - 1;
        let limbs = [self.total & low, (self.total >> LIMB) & low, self.total >> (2 * LIMB)];
        let [a, b, c] = limbs.map(|limb| comm.all_reduce_sum_f64(limb as f64) as i128);
        self.total = a + (b << LIMB) + (c << (2 * LIMB));
    }

    /// The sum, or NaN if the bound was not finite.
    pub(crate) fn value(&self) -> f64 {
        self.total as f64 / self.scale
    }
}

/// The larger of the two, or infinity if `value` is not finite, which [`f64::max`] would hide.
#[inline]
pub(crate) fn larger_or_infinite(largest: f64, value: f64) -> f64 {
    if value.is_finite() {
        largest.max(value)
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sum(terms: &[f64]) -> f64 {
        let bound = terms.iter().fold(0.0, |max, x| larger_or_infinite(max, x.abs()));
        let mut sum = FixedSum::new(bound);
        terms.iter().for_each(|&term| sum.add(term));
        sum.value()
    }

    #[test]
    fn any_order_gives_the_same_bits_and_the_exact_sum() {
        for size in [1.0, 1.0e-250, 3.0e-7, 1.0e200] {
            let terms: Vec<f64> =
                (0..5000).map(|k| size * (f64::from(k) * 1.7).sin() / f64::from(1 + k % 97)).collect();
            let forward = sum(&terms);
            let mut other = terms.clone();
            other.reverse();
            assert_eq!(sum(&other).to_bits(), forward.to_bits());
            other.sort_by(f64::total_cmp);
            assert_eq!(sum(&other).to_bits(), forward.to_bits());
            let plain: f64 = terms.iter().sum();
            assert!((plain - forward).abs() <= 1.0e-12 * size, "{plain:e} {forward:e}");
        }
        // Lost completely by a plain sum.
        assert!((sum(&[1.0, 1.0e-17, -1.0]) - 1.0e-17).abs() < 1.0e-22);
        assert_eq!(sum(&[]), 0.0);
        assert_eq!(sum(&[0.0, -0.0]), 0.0);
    }

    #[test]
    fn a_term_that_is_not_finite_is_not_hidden() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(sum(&[1.0, bad, 2.0]).is_nan());
        }
    }
}
