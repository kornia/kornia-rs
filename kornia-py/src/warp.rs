use numpy::PyUntypedArrayMethods;
use pyo3::prelude::*;

use crate::dispatch::cpu_op;
use crate::image::{
    alloc_output_pyarray, numpy_as_image, numpy_as_out_image, parse_interpolation, to_pyerr,
    PyImage,
};
use crate::pyutils::value_err;
use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::interpolation::InterpolationMode;
use kornia_imgproc::warp;

/// Run a CPU u8 warp. `interpolation` is parsed here, after the caller's dtype
/// and channel checks, so those errors come first.
fn warp_dispatch<const C: usize, F>(
    py: Python<'_>,
    name: &str,
    interpolation: &str,
    image: PyImage,
    new_size: (usize, usize),
    out: Option<PyImage>,
    op: F,
) -> PyResult<PyImage>
where
    F: Send + FnOnce(&Image<u8, C>, &mut Image<u8, C>, InterpolationMode) -> Result<(), ImageError>,
{
    let mode = parse_interpolation(interpolation)?;
    let new_size = ImageSize {
        height: new_size.0,
        width: new_size.1,
    };
    let src_u8 = unsafe { numpy_as_image::<C>(py, &image)? };
    let (mut dst_u8, out_arr) = match out {
        Some(out_pyarr) => {
            // Validates shape, writeability, contiguity and no aliasing with `src`.
            // SAFETY: `out_pyarr` is kept alive (returned) for the Image's lifetime.
            let img = unsafe {
                numpy_as_out_image::<C>(
                    py,
                    "warp",
                    &out_pyarr,
                    [new_size.height, new_size.width, C],
                    src_u8.as_slice(),
                )?
            };
            (img, out_pyarr)
        }
        None => unsafe { alloc_output_pyarray::<C>(py, new_size)? },
    };

    // The u8 warps have nearest and bilinear kernels only; any other mode is a
    // ValueError rather than a silent bilinear warp.
    py.detach(|| op(&src_u8, &mut dst_u8, mode))
        .map_err(|e| match e {
            ImageError::UnsupportedInterpolation(_) => value_err(format!(
                "{name}: interpolation '{interpolation}' is not supported for u8 input on the \
                 CPU; use 'nearest' or 'bilinear'"
            )),
            e => to_pyerr(e),
        })?;

    Ok(out_arr)
}

fn src_channels(py: Python<'_>, image: &PyImage) -> PyResult<usize> {
    Ok(image.bind(py).shape()[2])
}

fn unsupported_channels(c: usize) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
        "warp supports 1, 3, or 4 channels; got {}",
        c
    ))
}

/// Warp an image with a 2×3 affine transform.
///
/// Residency-dispatched: a device `Image` (f32 3-channel, or u8 1/3/4-channel)
/// runs the CUDA kernels, bit-identical to the matching CPU path (`out=` must
/// then be a device `Image`); a host `Image` or numpy u8 array runs the CPU
/// fast path. u8 input samples with `"nearest"` or `"bilinear"` and raises
/// `ValueError` for other modes, on both.
#[pyfunction]
#[pyo3(signature = (image, m, new_size, interpolation, out=None))]
pub fn warp_affine(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    m: [f32; 6],
    new_size: (usize, usize),
    interpolation: &str,
    out: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    #[cfg(feature = "cuda")]
    if let Ok(api) = image.cast::<crate::image::PyImageApi>() {
        let img = api.borrow();
        if img.is_device() {
            let dev_out = match out {
                Some(o) => Some(o.extract::<Py<PyAny>>(py)?),
                None => None,
            };
            return crate::cuda_ext::geometry::warp_affine(
                py,
                &img,
                m,
                new_size,
                interpolation,
                dev_out,
            )?
            .into_py(py);
        }
    }
    let np_out: Option<PyImage> = match out {
        Some(o) => Some(o.extract::<PyImage>(py).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(
                "warp_affine: out= must be a numpy u8 array on the CPU path",
            )
        })?),
        None => None,
    };
    let interp = interpolation.to_string();
    cpu_op(py, image, move |py, arr: Py<numpy::PyArray3<u8>>| {
        macro_rules! run {
            ($c:literal) => {
                warp_dispatch::<$c, _>(
                    py,
                    "warp_affine",
                    &interp,
                    arr,
                    new_size,
                    np_out,
                    |s, d, mode| warp::warp_affine_u8(s, d, &m, mode),
                )
            };
        }
        match src_channels(py, &arr)? {
            1 => run!(1),
            3 => run!(3),
            4 => run!(4),
            c => Err(unsupported_channels(c)),
        }
    })
}

/// Warp an image with a 3×3 homography.
///
/// Residency-dispatched — see [`warp_affine`].
#[pyfunction]
#[pyo3(signature = (image, m, new_size, interpolation, out=None))]
pub fn warp_perspective(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    m: [f32; 9],
    new_size: (usize, usize),
    interpolation: &str,
    out: Option<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    #[cfg(feature = "cuda")]
    if let Ok(api) = image.cast::<crate::image::PyImageApi>() {
        let img = api.borrow();
        if img.is_device() {
            let dev_out = match out {
                Some(o) => Some(o.extract::<Py<PyAny>>(py)?),
                None => None,
            };
            return crate::cuda_ext::geometry::warp_perspective(
                py,
                &img,
                m,
                new_size,
                interpolation,
                dev_out,
            )?
            .into_py(py);
        }
    }
    let np_out: Option<PyImage> = match out {
        Some(o) => Some(o.extract::<PyImage>(py).map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(
                "warp_perspective: out= must be a numpy u8 array on the CPU path",
            )
        })?),
        None => None,
    };
    let interp = interpolation.to_string();
    cpu_op(py, image, move |py, arr: Py<numpy::PyArray3<u8>>| {
        macro_rules! run {
            ($c:literal) => {
                warp_dispatch::<$c, _>(
                    py,
                    "warp_perspective",
                    &interp,
                    arr,
                    new_size,
                    np_out,
                    |s, d, mode| warp::warp_perspective_u8(s, d, &m, mode),
                )
            };
        }
        match src_channels(py, &arr)? {
            1 => run!(1),
            3 => run!(3),
            4 => run!(4),
            c => Err(unsupported_channels(c)),
        }
    })
}
