use pyo3::prelude::*;

use crate::image::{alloc_output_pyarray, numpy_to_owned_image, PyImage};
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
    let image1 = numpy_to_owned_image::<3>(py, &src1)?;
    let image2 = numpy_to_owned_image::<3>(py, &src2)?;
    if image1.size() != image2.size() {
        return Err(value_err("src1 and src2 must have the same size"));
    }
    let size = image1.size();
    // SAFETY: `out` stays alive and is only handed to Python once `dst_u8` is fully written.
    let (mut dst_u8, out) = unsafe { alloc_output_pyarray::<3>(py, size)? };

    py.detach(|| {
        par_iter_rows_val_two(&image1, &image2, &mut dst_u8, |&a, &b, d| {
            *d = (a as f32 * alpha + b as f32 * beta + gamma) as u8;
        })
    });

    Ok(out)
}
