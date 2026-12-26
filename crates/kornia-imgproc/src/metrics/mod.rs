mod huber;
mod l1;
mod mse;

pub use huber::huber;
pub use l1::l1_loss;
pub use mse::{mse, psnr};

/// Number of terms summed in `f32` before the partial sum is added to the `f64` total.
///
/// Shorter blocks are more exact, but below about 512 terms the work done once
/// per block becomes measurable in `huber`.
const BLOCK_LEN: usize = 1024;

/// Sums `term(a, b)` over the paired elements of `lhs` and `rhs`.
///
/// A single `f32` running sum stops growing once it is `2^24` times larger than
/// the terms: with equal terms that is after 16,777,216 of them, and it loses
/// precision long before. The terms are therefore summed in `f32` only over
/// blocks of [`BLOCK_LEN`] elements, and the block sums are added in `f64`.
/// Adding every term in `f64` is more exact but slower.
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
