//! Gradient magnitude of a separable derivative kernel pair on `f32` images.

use kornia_image::{Image, ImageError};

use crate::parallel::{par_row_chunks_mut, prelude::*};

/// Output rows per parallel task. Each task also filters the `K / 2` source
/// rows above its first and below its last output row, which its neighbours
/// filter too, so shorter tasks repeat more of that work.
const ROWS_PER_TASK: usize = 16;

/// Compute `sqrt(gx^2 + gy^2)` of the two separable derivatives of `src`.
///
/// `gx` filters rows with `kernel_d` and columns with `kernel_s`; `gy` swaps
/// the two kernels. Tap `i` of a `K`-tap kernel reads the sample `i - K / 2`
/// away, and taps outside the image are skipped.
///
/// Every output value is produced by the operations of two
/// [`super::separable_filter`] calls followed by the magnitude, in the same
/// order (separate `*` and `+`, no FMA), so the result has the same value (a
/// NaN stays NaN, though its payload bits may differ by target). The
/// work is arranged differently: each parallel task keeps the `K` most recent
/// horizontally filtered rows of both derivatives in a small ring and turns
/// them into output rows, so no full-size intermediate image is allocated.
///
/// # Arguments
///
/// * `src` - The source image.
/// * `dst` - The magnitude, same size as `src`.
/// * `kernel_d` - The derivative kernel, `K` taps.
/// * `kernel_s` - The smoothing kernel, `K` taps.
///
/// # Errors
///
/// * [`ImageError::InvalidImageSize`] if the sizes of `src` and `dst` differ.
/// * [`ImageError::InvalidKernelLength`] if a kernel does not have `K` taps.
pub(crate) fn gradient_magnitude_f32<const C: usize, const K: usize>(
    src: &Image<f32, C>,
    dst: &mut Image<f32, C>,
    kernel_d: &[f32],
    kernel_s: &[f32],
) -> Result<(), ImageError> {
    crate::color::kernel_common::check_size(src, dst)?;
    let (Ok(kernel_d), Ok(kernel_s)) = (
        <&[f32; K]>::try_from(kernel_d),
        <&[f32; K]>::try_from(kernel_s),
    ) else {
        return Err(ImageError::InvalidKernelLength(
            kernel_d.len(),
            kernel_s.len(),
        ));
    };
    let (rows, stride) = (src.rows(), src.cols() * C);
    if rows == 0 || stride == 0 {
        return Ok(());
    }
    crate::color::kernel_common::check_host_pair(src, dst)?;
    let src = src.as_slice();
    par_row_chunks_mut(dst.as_slice_mut(), stride, ROWS_PER_TASK)
        .enumerate()
        .for_each_init(
            // Two rings of `K` rows, then one row of each derivative.
            || vec![0.0f32; (2 * K + 2) * stride],
            |scratch, (task, out)| {
                let first_row = task * ROWS_PER_TASK;
                #[cfg(target_arch = "x86_64")]
                if crate::simd::cpu_features().has_avx2 {
                    // SAFETY: AVX2 is present.
                    unsafe {
                        magnitude_rows_avx2::<C, K>(
                            src, rows, stride, first_row, kernel_d, kernel_s, scratch, out,
                        )
                    };
                    return;
                }
                magnitude_rows::<C, K>(
                    src, rows, stride, first_row, kernel_d, kernel_s, scratch, out,
                );
            },
        );
    Ok(())
}

/// The portable row loops compiled for AVX2 (no FMA, so the same rounding).
///
/// # Safety
///
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn magnitude_rows_avx2<const C: usize, const K: usize>(
    src: &[f32],
    rows: usize,
    stride: usize,
    first_row: usize,
    kernel_d: &[f32; K],
    kernel_s: &[f32; K],
    scratch: &mut [f32],
    out: &mut [f32],
) {
    magnitude_rows::<C, K>(
        src, rows, stride, first_row, kernel_d, kernel_s, scratch, out,
    );
}

/// Fill `out`, the output rows from `first_row` on, `stride` values each.
///
/// `scratch` holds `(2 * K + 2) * stride` values. Source row `r`, filtered
/// horizontally, lives in ring slot `r % K` until row `r + K` replaces it.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn magnitude_rows<const C: usize, const K: usize>(
    src: &[f32],
    rows: usize,
    stride: usize,
    first_row: usize,
    kernel_d: &[f32; K],
    kernel_s: &[f32; K],
    scratch: &mut [f32],
    out: &mut [f32],
) {
    let (ring_d, rest) = scratch.split_at_mut(K * stride);
    let (ring_s, rest) = rest.split_at_mut(K * stride);
    let (gx, gy) = rest.split_at_mut(stride);
    let half = K / 2;
    // The next source row to filter horizontally.
    let mut next = first_row.saturating_sub(half);
    for (i, out_row) in out.chunks_exact_mut(stride).enumerate() {
        let r = first_row + i;
        while next < rows && next + half < r + K {
            let slot = next % K * stride;
            horizontal_pass::<C, K>(
                &src[next * stride..][..stride],
                kernel_d,
                kernel_s,
                &mut ring_d[slot..][..stride],
                &mut ring_s[slot..][..stride],
            );
            next += 1;
        }
        gx.fill(0.0);
        gy.fill(0.0);
        for tap in 0..K {
            let Some(row) = (r + tap).checked_sub(half).filter(|&row| row < rows) else {
                continue;
            };
            let slot = row % K * stride;
            add_scaled(gx, &ring_d[slot..][..stride], kernel_s[tap]);
            add_scaled(gy, &ring_s[slot..][..stride], kernel_d[tap]);
        }
        for ((o, &x), &y) in out_row.iter_mut().zip(&*gx).zip(&*gy) {
            *o = (x * x + y * y).sqrt();
        }
    }
}

/// Filter one source row with both kernels.
#[inline(always)]
fn horizontal_pass<const C: usize, const K: usize>(
    src: &[f32],
    kernel_d: &[f32; K],
    kernel_s: &[f32; K],
    out_d: &mut [f32],
    out_s: &mut [f32],
) {
    // Value `e` reads `src[e + i * C - lead]` for tap `i`: its own channel of
    // the pixel `i - K / 2` columns away.
    let lead = K / 2 * C;
    let span = (K - 1) * C + 1;
    // Values whose taps are all inside the row, one per window of `span`.
    let full = (src.len() + 1).saturating_sub(span);
    let (start, end) = if full > 0 {
        (lead, lead + full)
    } else {
        (0, 0)
    };
    let windows = out_d[start..end]
        .iter_mut()
        .zip(&mut out_s[start..end])
        .zip(src.windows(span));
    for ((d, s), window) in windows {
        let (mut sum_d, mut sum_s) = (0.0f32, 0.0f32);
        for i in 0..K {
            let v = window[i * C];
            sum_d += v * kernel_d[i];
            sum_s += v * kernel_s[i];
        }
        (*d, *s) = (sum_d, sum_s);
    }
    for e in (0..start).chain(end..src.len()) {
        let (mut sum_d, mut sum_s) = (0.0f32, 0.0f32);
        for i in 0..K {
            if let Some(&v) = (e + i * C).checked_sub(lead).and_then(|x| src.get(x)) {
                sum_d += v * kernel_d[i];
                sum_s += v * kernel_s[i];
            }
        }
        (out_d[e], out_s[e]) = (sum_d, sum_s);
    }
}

/// `acc[i] += row[i] * weight`.
#[inline(always)]
fn add_scaled(acc: &mut [f32], row: &[f32], weight: f32) {
    for (a, &v) in acc.iter_mut().zip(row) {
        *a += v * weight;
    }
}

#[cfg(test)]
mod tests;
