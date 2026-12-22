use pyo3::prelude::*;

use crate::image::{alloc_output_pyarray_t, numpy_as_image, PyImage, PyImageF32, UNINIT};
use kornia_imgproc::parallel::par_iter_rows;

#[pyfunction]
pub fn normalize_mean_std(
    py: Python<'_>,
    image: PyImage,
    mean: [f32; 3],
    std: [f32; 3],
) -> PyResult<PyImageF32> {
    // SAFETY: `image` stays alive until this function returns.
    let src = unsafe { numpy_as_image::<3>(py, &image)? };
    // SAFETY: `dst` aliases the fresh array `out`, which stays alive and is only handed to Python
    // after the kernel has written every element through `dst`.
    let (mut dst, out) = unsafe { alloc_output_pyarray_t::<f32, 3, UNINIT>(py, src.size())? };

    py.detach(|| {
        par_iter_rows(&src, &mut dst, |src_pixel, dst_pixel| {
            let stats = mean.iter().zip(&std);
            for ((d, &x), (m, s)) in dst_pixel.iter_mut().zip(src_pixel).zip(stats) {
                *d = (x as f32 - m) / s;
            }
        })
    });

    Ok(out)
}
