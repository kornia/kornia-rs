use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::dispatch::host_view_and_dtype;
use crate::image::{numpy_as_image, to_pyerr};
use crate::pyutils::rows_to_numpy;
use kornia_imgproc as imgproc;
use kornia_imgproc::hough::HoughError;

/// `(lines, votes)`: `(N, 2)` `(rho, theta)` pairs and their `(N,)` vote counts.
type HoughArrays = (Py<PyArray2<f32>>, Py<PyArray1<u32>>);

/// Finds straight lines in an edge map with the standard Hough transform.
///
/// Every non-zero pixel votes for the lines ``rho = x*cos(theta) + y*sin(theta)``
/// through it on a grid of ``rho_step`` and ``theta_step``. The lines are the
/// local maxima of the vote count with more than ``threshold`` votes, strongest
/// first.
///
/// Args:
///     image: u8 edge map of shape (H, W, 1), as a numpy array or a host ``Image``;
///         any non-zero pixel is an edge pixel. A numpy array must be C-contiguous;
///         pass a strided view through ``np.ascontiguousarray``. It is read without
///         a copy, so do not write to it from another thread during the call.
///     rho_step: Distance step of the grid, in pixels.
///     theta_step: Angle step of the grid, in radians.
///     threshold: A line needs more than this many votes (a non-negative int).
///     min_theta: Smallest angle of the grid, in radians.
///     max_theta: Largest angle of the grid, in radians.
///
/// Returns:
///     ``(lines, votes)``: an ``(N, 2)`` float32 array of ``(rho, theta)`` pairs and
///     an ``(N,)`` uint32 array of their vote counts, strongest line first.
///
/// Raises:
///     TypeError: If the edge map is not uint8.
///     ValueError: If the edge map is not (H, W, 1) or not C-contiguous, or a step
///         or the angle range is invalid.
///     MemoryError: If the vote grid is too large to allocate.
#[pyfunction]
#[pyo3(signature = (image, rho_step, theta_step, threshold, min_theta=0.0, max_theta=std::f64::consts::PI))]
pub fn hough_lines(
    py: Python<'_>,
    image: &Bound<'_, PyAny>,
    rho_step: f32,
    theta_step: f32,
    threshold: u32,
    min_theta: f64,
    max_theta: f64,
) -> PyResult<HoughArrays> {
    let (view, dtype) = host_view_and_dtype(image)?;
    if dtype != "uint8" {
        return Err(PyTypeError::new_err(format!(
            "hough_lines expects a uint8 edge map, got {dtype}"
        )));
    }
    let ndim: usize = view.getattr("ndim")?.extract()?;
    if ndim != 3 {
        return Err(PyValueError::new_err(format!(
            "hough_lines expects an (H, W, 1) edge map, got {ndim} dimensions"
        )));
    }
    let arr: Py<numpy::PyArray3<u8>> = view.extract()?;
    // SAFETY: `arr` outlives `src`, and the caller does not write to the array for the
    // duration of this call.
    let src = unsafe { numpy_as_image::<1>(py, &arr)? };
    let mut lines = Vec::new();
    py.detach(|| {
        imgproc::hough::hough_lines(
            &src, rho_step, theta_step, threshold, min_theta, max_theta, &mut lines,
        )
    })
    .map_err(|e| match e {
        HoughError::Image(e) => to_pyerr(e),
        e @ HoughError::AccumulatorTooLarge { .. } => PyMemoryError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    })?;
    let pairs: Vec<f32> = lines.iter().flat_map(|l| [l.rho, l.theta]).collect();
    let votes: Vec<u32> = lines.iter().map(|l| l.votes).collect();
    let pairs = rows_to_numpy(py, pairs, 2)?;
    Ok((pairs.unbind(), PyArray1::from_vec(py, votes).unbind()))
}
