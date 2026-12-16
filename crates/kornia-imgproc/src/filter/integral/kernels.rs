use crate::parallel::prelude::*;
use kornia_image::Image;

/// Element type of an integral table and the addition that builds it.
///
/// `f32` adds; `u32` wraps modulo 2^32, so a `u8` table stays exact while the
/// running sum fits in `u32` and box sums read with wrapping arithmetic stay
/// exact while the box itself sums to less than 2^32.
trait IntegralAcc: Copy + Default + Send + Sync {
    /// The table's addition.
    fn acc(self, rhs: Self) -> Self;
}

impl IntegralAcc for f32 {
    #[inline(always)]
    fn acc(self, rhs: Self) -> Self {
        self + rhs
    }
}

impl IntegralAcc for u32 {
    #[inline(always)]
    fn acc(self, rhs: Self) -> Self {
        self.wrapping_add(rhs)
    }
}

/// Inclusive summed-area table of `src` into `dst`, which has the same size.
///
/// Pass 1 is a per-row prefix sum, parallel over rows. Pass 2 sweeps the
/// rows top to bottom, adding each row of the table to the next one. For each
/// channel the additions happen in the same order as in the CUDA kernels
/// (`cuda.rs`), so both build the same table.
fn integral_image_two_pass<S, A, const C: usize>(src: &Image<S, C>, dst: &mut Image<A, C>)
where
    S: Copy + Sync,
    A: IntegralAcc + From<S>,
{
    let row_len = src.cols() * C;
    // Zero width (or zero channels): no element to write, and `par_chunks`
    // rejects a zero chunk length.
    if row_len == 0 {
        return;
    }

    let dst_slice = dst.as_slice_mut();

    // Pass 1: R(x, y) = src(x, y) + R(x - 1, y), per row and channel.
    src.as_slice()
        .par_chunks(row_len)
        .zip(dst_slice.par_chunks_mut(row_len))
        .for_each(|(src_row, dst_row)| {
            let mut sums = [A::default(); C];
            for (s, d) in src_row.chunks_exact(C).zip(dst_row.chunks_exact_mut(C)) {
                for ((sum, &v), out) in sums.iter_mut().zip(s).zip(d) {
                    *sum = sum.acc(A::from(v));
                    *out = *sum;
                }
            }
        });

    // Pass 2: I(x, y) = I(x, y - 1) + R(x, y), sequential over rows.
    for y in 1..src.rows() {
        let (above, rest) = dst_slice.split_at_mut(y * row_len);
        let prev = &above[(y - 1) * row_len..];
        for (cur, &p) in rest[..row_len].iter_mut().zip(prev) {
            *cur = p.acc(*cur);
        }
    }
}

/// `u8` image to its `u32` integral table (wrapping past 2^32).
pub(crate) fn integral_image_u8_to_u32<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
) {
    integral_image_two_pass(src, dst);
}

/// `f32` image to its `f32` integral table.
pub(crate) fn integral_image_f32_to_f32<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
) {
    integral_image_two_pass(src, dst);
}
