//! CPU Euclidean distance maps for two-dimensional NumPy images.

use crate::image::{image_err, numpy_as_image_t};
use kornia_imgproc::distance_transform::DistanceTransformExecutor;
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Compute the Euclidean distance in pixels to the nearest foreground pixel on the CPU.
///
/// Args:
///     image: A two-dimensional float32 NumPy array. Every value above zero is
///         foreground. Zero, negative values and NaN are background. Strided
///         views are accepted. Do not modify or resize the input during the call.
///
/// Returns:
///     A new float32 array of the same shape. Foreground pixels have distance
///     zero. With no foreground, every distance is 1e10. A zero-sized axis is
///     preserved.
///
/// Raises:
///     TypeError: If the input is not a two-dimensional float32 NumPy array.
///
/// Example:
///     >>> import numpy as np
///     >>> from kornia_rs.imgproc import distance_transform
///     >>> distance_transform(np.array([[0, 2, 0]], dtype=np.float32)).tolist()
///     [[1.0, 0.0, 1.0]]
#[pyfunction]
pub fn distance_transform<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyArray2<f32>>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (height, width) = (image.shape()[0], image.shape()[1]);
    // Pack strided or unaligned views in logical row order before borrowing.
    let packed = if image.is_c_contiguous() && image.is_aligned() {
        image.clone()
    } else {
        image.cast_array::<f32>(false)?
    };
    let view = packed.reshape([height, width, 1])?.unbind();
    // SAFETY: view keeps the validated buffer alive until src is dropped. The
    // caller must not write to or resize the array during the detached call.
    let src = unsafe { numpy_as_image_t::<f32, 1>(py, &view)? };
    let dst = py
        .detach(|| DistanceTransformExecutor::new().execute(&src))
        .map_err(image_err)?;
    PyArray1::from_vec(py, dst.into_vec()).reshape([height, width])
}
