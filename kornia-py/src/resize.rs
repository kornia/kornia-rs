use pyo3::prelude::*;

use crate::dispatch::cpu_op;
use crate::image::{alloc_output_pyarray, image_err, numpy_as_image, parse_interpolation};
use kornia_image::ImageSize;
use kornia_imgproc::resize::resize_fast_rgb_aa;

/// Resize an image.
///
/// Residency-dispatched like the color ops: a device `Image` (f32 3-channel,
/// or u8 1/3/4-channel) runs the CUDA kernels — bit-identical to the CPU
/// twins — and accepts a preallocated device `out=` (torch-style) so frame
/// loops allocate nothing; a host `Image` or numpy u8 array runs the CPU
/// fast path. `antialias` shapes the u8 bicubic/lanczos kernels (CPU and
/// GPU alike); the f32 paths have never antialiased.
///
/// The `Image` API itself is not CUDA-specific: a host `Image` is accepted on
/// a CPU-only build too, where `cpu_op` runs it on its numpy view and returns
/// an `Image`. Only the device branch below is feature-gated.
#[pyfunction]
#[pyo3(signature = (image, new_size, interpolation, antialias=true, out=None))]
pub fn resize(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    new_size: (usize, usize),
    interpolation: &str,
    antialias: bool,
    out: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    #[cfg(feature = "cuda")]
    if let Ok(api) = image.cast::<crate::image::PyImageApi>() {
        let img = api.borrow();
        if img.is_device() {
            return crate::cuda_ext::geometry::resize(
                py,
                &img,
                new_size,
                interpolation,
                antialias,
                out,
            )?
            .into_py(py);
        }
    }
    if out.is_some() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "resize: out= is supported for device images only",
        ));
    }
    let interpolation = parse_interpolation(interpolation)?;
    let new_size = ImageSize {
        height: new_size.0,
        width: new_size.1,
    };
    cpu_op(py, image, |py, image: Py<numpy::PyArray3<u8>>| {
        let src = unsafe { numpy_as_image::<3>(py, &image)? };
        let (mut dst, out) = unsafe { alloc_output_pyarray::<3>(py, new_size)? };
        py.detach(|| resize_fast_rgb_aa(&src, &mut dst, interpolation, antialias))
            .map_err(image_err)?;
        Ok(out)
    })
}
