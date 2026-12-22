use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::image::{numpy_as_image, to_pyerr};
use kornia_imgproc as imgproc;
use kornia_imgproc::hough::HoughError;

/// `(lines, votes)`: `(N, 2)` `(rho, theta)` pairs and their `(N,)` vote counts.
type HoughArrays = (Py<PyArray2<f32>>, Py<PyArray1<u32>>);

/// Finds straight lines in an edge map with the standard Hough transform.
///
/// Every non-zero pixel votes for the lines ``rho = x*cos(theta) + y*sin(theta)``
/// through it on a grid of ``rho`` and ``theta`` steps. The lines are the local
/// maxima of the vote count with more than ``threshold`` votes, strongest first.
///
/// Args:
///     image: u8 edge map of shape (H, W, 1), as a numpy array or a host ``Image``;
///         any non-zero pixel is an edge pixel.
///     rho: Distance step of the grid, in pixels.
///     theta: Angle step of the grid, in radians.
///     threshold: A line needs more than this many votes.
///     min_theta: Smallest angle of the grid, in radians.
///     max_theta: Largest angle of the grid, in radians.
///
/// Returns:
///     ``(lines, votes)``: an ``(N, 2)`` float32 array of ``(rho, theta)`` pairs and
///     an ``(N,)`` uint32 array of their vote counts, strongest line first.
#[pyfunction]
#[pyo3(signature = (image, rho, theta, threshold, min_theta=0.0, max_theta=std::f64::consts::PI))]
pub fn hough_lines(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    rho: f32,
    theta: f32,
    threshold: u32,
    min_theta: f64,
    max_theta: f64,
) -> PyResult<HoughArrays> {
    let arr: Py<numpy::PyArray3<u8>> = if let Ok(api) = image.cast::<crate::image::PyImageApi>() {
        crate::dispatch::no_gpu_kernel_if_device(&api.borrow())?;
        api.call_method0("numpy")?.extract()?
    } else {
        image.extract()?
    };
    // SAFETY: `arr` lives until the end of this function, longer than `src`.
    let src = unsafe { numpy_as_image::<1>(py, &arr)? };
    let mut lines = Vec::new();
    py.detach(|| {
        imgproc::hough::hough_lines(
            &src, rho, theta, threshold, min_theta, max_theta, &mut lines,
        )
    })
    .map_err(|e| match e {
        HoughError::InvalidStep { .. } | HoughError::InvalidAngleRange { .. } => {
            PyValueError::new_err(e.to_string())
        }
        other => to_pyerr(other),
    })?;
    let n = lines.len();
    let pairs: Vec<f32> = lines.iter().flat_map(|l| [l.rho, l.theta]).collect();
    let votes: Vec<u32> = lines.iter().map(|l| l.votes).collect();
    let pairs = PyArray1::from_vec(py, pairs).reshape([n, 2])?;
    let votes = PyArray1::from_vec(py, votes);
    Ok((pairs.unbind(), votes.unbind()))
}
