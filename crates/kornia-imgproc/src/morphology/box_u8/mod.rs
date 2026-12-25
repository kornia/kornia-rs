//! Dilation and erosion of `u8` images with box kernels, as a row pass then a
//! column pass.

use std::any::Any;

use kornia_image::Image;

use super::kernels::Kernel;
use crate::parallel::{par_row_chunks_mut, prelude::*};

/// Output rows per parallel task.
const ROWS_PER_TASK: usize = 16;

/// Which extremum the filter takes over the kernel window.
#[derive(Clone, Copy)]
pub(super) enum Extremum {
    /// Dilation.
    Max,
    /// Erosion.
    Min,
}

impl Extremum {
    /// `acc[i] = extremum(acc[i], row[i])`.
    #[inline(always)]
    fn fold(self, acc: &mut [u8], row: &[u8]) {
        match self {
            Self::Max => acc.iter_mut().zip(row).for_each(|(a, &v)| *a = (*a).max(v)),
            Self::Min => acc.iter_mut().zip(row).for_each(|(a, &v)| *a = (*a).min(v)),
        }
    }
}

/// Filter `padded` into `dst` when the images are `u8` images and `kernel` is a
/// box (every entry 1).
///
/// `padded` is `dst`'s source with `kernel.pad()` rows and columns of border
/// on each side, as `dilate` and `erode` build it. Output pixel `(x, y)` is
/// the extremum of `padded` over columns `x..x + kernel.width()` and rows
/// `y..y + kernel.height()`: the same values the per-pixel loop reads, so the
/// result is the same bytes.
///
/// # Returns
///
/// `true` if `dst` was filled; `false`, with `dst` untouched, if the fast path
/// does not apply.
pub(super) fn try_filter<T: 'static, const C: usize>(
    padded: &Image<T, C>,
    dst: &mut Image<T, C>,
    kernel: &Kernel,
    extremum: Extremum,
) -> bool {
    let is_box = !kernel.data().is_empty() && kernel.data().iter().all(|&v| v == 1);
    let padded = (padded as &dyn Any).downcast_ref::<Image<u8, C>>();
    let dst = (dst as &mut dyn Any).downcast_mut::<Image<u8, C>>();
    let (Some(padded), Some(dst), true) = (padded, dst, is_box) else {
        return false;
    };
    let stride = dst.width() * C;
    let padded_stride = padded.width() * C;
    let (k_width, k_height) = (kernel.width(), kernel.height());

    // Each task filters the padded rows its output rows need (`k_height - 1` more than it
    // writes) along the row into `rows`, then takes the extremum down the columns.
    par_row_chunks_mut(dst.as_slice_mut(), stride, ROWS_PER_TASK)
        .enumerate()
        .for_each_init(
            || vec![0u8; (ROWS_PER_TASK + k_height - 1) * stride],
            |rows, (task, out)| {
                let first = task * ROWS_PER_TASK * padded_stride;
                let needed = out.len() / stride + k_height - 1;
                let sources = padded.as_slice()[first..].chunks_exact(padded_stride);
                for (row, src) in rows.chunks_exact_mut(stride).zip(sources).take(needed) {
                    row.copy_from_slice(&src[..stride]);
                    for tap in 1..k_width {
                        extremum.fold(row, &src[tap * C..][..stride]);
                    }
                }
                for (i, out) in out.chunks_exact_mut(stride).enumerate() {
                    out.copy_from_slice(&rows[i * stride..][..stride]);
                    for tap in 1..k_height {
                        extremum.fold(out, &rows[(i + tap) * stride..][..stride]);
                    }
                }
            },
        );
    true
}

#[cfg(test)]
mod tests;
