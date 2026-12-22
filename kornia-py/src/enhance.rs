use pyo3::prelude::*;

use crate::image::{alloc_output_pyarray, numpy_as_image, PyImage};
use crate::pyutils::value_err;
use kornia_imgproc::parallel::par_iter_rows_val_two;

#[pyfunction]
pub fn add_weighted(
    py: Python<'_>,
    src1: PyImage,
    alpha: f32,
    src2: PyImage,
    beta: f32,
    gamma: f32,
) -> PyResult<PyImage> {
    // SAFETY: `src1` stays alive until this function returns.
    let image1 = unsafe { numpy_as_image::<3>(py, &src1)? };
    // SAFETY: as above, for `src2`.
    let image2 = unsafe { numpy_as_image::<3>(py, &src2)? };
    if image1.size() != image2.size() {
        return Err(value_err(format!(
            "src1 and src2 must have the same size, got {} and {}",
            image1.size(),
            image2.size()
        )));
    }
    // SAFETY: `out` stays alive and is only handed to Python once `dst` is fully written.
    let (mut dst, out) = unsafe { alloc_output_pyarray::<3>(py, image1.size())? };

    py.detach(|| {
        par_iter_rows_val_two(&image1, &image2, &mut dst, |&a, &b, d| {
            *d = (a as f32 * alpha + b as f32 * beta + gamma) as u8;
        })
    });

    Ok(out)
}
