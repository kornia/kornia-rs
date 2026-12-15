use numpy::PyUntypedArrayMethods;
use pyo3::prelude::*;

use crate::dispatch::cpu_op;
use crate::image::{
    alloc_output_pyarray, numpy_as_image, numpy_as_out_image, parse_interpolation, to_pyerr,
    PyImage,
};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::interpolation::InterpolationMode;
use kornia_imgproc::warp;

/// Sampling of the CPU u8 warps, which have nearest and bilinear kernels only.
#[derive(Clone, Copy)]
enum U8Sampling {
    Nearest,
    Bilinear,
}

/// Parse `interpolation` for the CPU u8 path. A mode it has no kernel for is
/// an error rather than a silent bilinear warp.
fn parse_u8_sampling(name: &str, interpolation: &str) -> PyResult<U8Sampling> {
    match parse_interpolation(interpolation)? {
        InterpolationMode::Nearest => Ok(U8Sampling::Nearest),
        InterpolationMode::Bilinear => Ok(U8Sampling::Bilinear),
        InterpolationMode::Bicubic | InterpolationMode::Lanczos => {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name}: interpolation '{interpolation}' is not supported for u8 input on the \
                 CPU; use 'nearest' or 'bilinear'"
            )))
        }
    }
}

fn warp_dispatch<const C: usize, F>(
    py: Python<'_>,
    image: PyImage,
    new_size: (usize, usize),
    out: Option<PyImage>,
    op: F,
) -> PyResult<PyImage>
where
    F: Send + FnOnce(&Image<u8, C>, &mut Image<u8, C>) -> Result<(), ImageError>,
{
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

    py.detach(|| op(&src_u8, &mut dst_u8)).map_err(to_pyerr)?;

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
/// Residency-dispatched: a device `Image` (f32, 3-channel) runs the CUDA
/// kernels, bit-identical to the CPU f32 path (`out=` is not supported on the
/// device path); a host `Image` or numpy u8 array runs the CPU fast path,
/// which samples with `"nearest"` or `"bilinear"` and raises `ValueError` for
/// other modes.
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
        // Parsed after the dtype and channel checks, so those errors come first.
        macro_rules! run {
            ($c:literal) => {{
                let sampling = parse_u8_sampling("warp_affine", &interp)?;
                warp_dispatch::<$c, _>(py, arr, new_size, np_out, |s, d| match sampling {
                    U8Sampling::Nearest => warp::warp_affine_u8_nearest(s, d, &m),
                    U8Sampling::Bilinear => warp::warp_affine_u8(s, d, &m),
                })
            }};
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
        // Parsed after the dtype and channel checks, so those errors come first.
        macro_rules! run {
            ($c:literal) => {{
                let sampling = parse_u8_sampling("warp_perspective", &interp)?;
                warp_dispatch::<$c, _>(py, arr, new_size, np_out, |s, d| match sampling {
                    U8Sampling::Nearest => warp::warp_perspective_u8_nearest(s, d, &m),
                    U8Sampling::Bilinear => warp::warp_perspective_u8(s, d, &m),
                })
            }};
        }
        match src_channels(py, &arr)? {
            1 => run!(1),
            3 => run!(3),
            4 => run!(4),
            c => Err(unsupported_channels(c)),
        }
    })
}
