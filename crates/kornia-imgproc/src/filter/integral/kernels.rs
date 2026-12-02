use kornia_image::Image;
use rayon::prelude::*;

/// Accumulator of a summed-area table: `f32` adds, `u32` wraps.
trait IntegralAcc: Copy + Default + Send + Sync {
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

/// Two-pass summed-area table: a per-row horizontal prefix sum (rayon), then
/// a sequential row-by-row vertical sweep.
#[inline(always)]
fn integral_image_two_pass<S, A, const C: usize>(
    src: &Image<S, C>,
    dst: &mut Image<A, C>,
    widen: impl Fn(S) -> A + Sync,
) where
    S: Copy + Sync,
    A: IntegralAcc,
{
    let rows = src.rows();
    let row_stride = src.cols() * C;
    if rows == 0 || row_stride == 0 {
        return;
    }
    let dst_slice = dst.as_slice_mut();

    // Pass 1: horizontal prefix sum, independent per row.
    src.as_slice()
        .par_chunks(row_stride)
        .zip(dst_slice.par_chunks_mut(row_stride))
        .for_each(|(src_row, dst_row)| {
            let mut sums = [A::default(); C];
            for (s, d) in src_row.chunks_exact(C).zip(dst_row.chunks_exact_mut(C)) {
                for c in 0..C {
                    sums[c] = sums[c].acc(widen(s[c]));
                    d[c] = sums[c];
                }
            }
        });

    // Pass 2: vertical prefix sum, row by row (sequential; the row-by-row
    // sweep prefetches well).
    for y in 1..rows {
        let (prev_rows, curr_rows) = dst_slice.split_at_mut(y * row_stride);
        let prev_row = &prev_rows[(y - 1) * row_stride..];
        for (c, p) in curr_rows[..row_stride].iter_mut().zip(prev_row) {
            *c = c.acc(*p);
        }
    }
}

/// `u8` → `u32` summed-area table with wrapping adds (see
/// [`integral_image_u8`](crate::filter::integral_image_u8) for why wrapping is
/// what box sums need).
pub(crate) fn integral_image_u8_to_u32<const C: usize>(
    src: &Image<u8, C>,
    dst: &mut Image<u32, C>,
) {
    integral_image_two_pass(src, dst, |v: u8| v as u32);
}

pub(crate) fn integral_image_f32_to_f32<const C: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
) {
    integral_image_two_pass(src, dst, |v: f32| v);
}
