mod huber;
mod l1;
mod mse;

pub use huber::huber;
pub use l1::l1_loss;
pub use mse::{mse, psnr};

/// Number of terms summed in `f32` before the partial sum is added to the `f64` total.
///
/// Shorter blocks are more exact. The length was chosen by timing `huber` on
/// one x86-64 machine, where the work done once per block became measurable
/// below about 512 terms.
const BLOCK_LEN: usize = 1024;

/// Sums `term(a, b)` over the paired elements of `lhs` and `rhs`.
///
/// A single `f32` running sum stops growing once it is `2^24` times larger than
/// the terms: with equal terms that is after 16,777,216 of them, and it loses
/// precision long before. The terms are therefore summed in `f32` only over
/// blocks of [`BLOCK_LEN`] elements, and the block sums are added in `f64`.
/// Adding every term in `f64` is more exact, but it made `mse` and `l1_loss`
/// slower on the x86-64 machine it was timed on. On an Apple M5 it made no
/// measurable difference.
///
/// The metrics pass terms of one sign. For those, the `f32` sum of a block has
/// a relative error of at most about `(BLOCK_LEN - 1) * 2^-24`, which is `6e-5`.
fn sum_terms(lhs: &[f32], rhs: &[f32], term: impl Fn(f32, f32) -> f32) -> f64 {
    lhs.chunks(BLOCK_LEN)
        .zip(rhs.chunks(BLOCK_LEN))
        .map(|(lhs_block, rhs_block)| {
            let block_sum = lhs_block
                .iter()
                .zip(rhs_block)
                .map(|(&a, &b)| term(a, b))
                .sum::<f32>();
            f64::from(block_sum)
        })
        .sum::<f64>()
}

#[cfg(test)]
mod tests {
    use super::sum_terms;

    /// Terms that are not all equal: 4097 of them, which is four blocks of
    /// 1024 and a tail of one, compared with an `f64` sum of the same terms.
    ///
    /// The terms `lhs[i] - rhs[i]` are the odd integers `4 * k + 1` for `k`
    /// from 4096 down to 0, largest first. Every block of 1024 of them sums to
    /// less than 2^24, so its `f32` sum is exact and the two sums are equal.
    /// The test fails when `BLOCK_LEN` is 1201 or more: the first block then
    /// keeps adding odd terms above 2^24, where `f32` holds only even
    /// integers, and the result is too low. It passes for any shorter block
    /// length.
    #[test]
    fn test_sum_terms_matches_f64_sum() {
        let len = 4 * 1024 + 1;
        let lhs: Vec<f32> = (0..len).rev().map(|k| (5 * k + 1) as f32).collect();
        let rhs: Vec<f32> = (0..len).rev().map(|k| k as f32).collect();
        let term = |a: f32, b: f32| a - b;

        let expected = lhs
            .iter()
            .zip(&rhs)
            .map(|(&a, &b)| f64::from(term(a, b)))
            .sum::<f64>();

        assert_eq!(sum_terms(&lhs, &rhs, term), expected);
    }
}
