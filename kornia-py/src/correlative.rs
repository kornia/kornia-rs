//! Correlative scan matching of a planar lidar in `kornia_rs.k3d`.

use kornia_3d::registration::{
    self, CorrelativeError as RsCorrelativeError, CorrelativeParams, CorrelativeResult,
    LikelihoodGrid2d,
};
use numpy::{PyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::algebra::PySE3F64;
use crate::pyutils::{read_rows, rows_to_numpy};

pyo3::create_exception!(
    kornia_rs.k3d,
    CorrelativeError,
    PyValueError,
    "A likelihood grid cannot be built, or a scan cannot be matched against it."
);

fn correlative_err(e: RsCorrelativeError) -> PyErr {
    CorrelativeError::new_err(e.to_string())
}

/// Most points whose cell values, up to 100 each, add up in a u32 as the matcher does.
const MAX_SCAN_POINTS: usize = u32::MAX as usize / 100;

/// Map points of a planar lidar, blurred onto a grid, for correlative_match.
///
/// A cell with a point has the value 100. Around it the values fall off as a Gaussian, up to 2
/// sigma in x and y, and where two points meet the larger value stays. The grid covers the points
/// and the anchor, with one byte per cell. The points are copied while the GIL is held; the grid
/// is built without it. Changing the grid while another thread uses it raises RuntimeError in one
/// of the two.
///
/// Args:
///     points: (N, 2) float64 map points in metres, may be strided. With no points every scan has
///         the response 0.
///     resolution: Edge of a cell in metres, such as 0.01.
///     sigma: Standard deviation of the blur in metres, such as 0.03.
///     anchor: The 2 coordinates of a point that becomes a cell centre: the position of the guess
///         for the scan to match, guess.to_array()[4:6].
///
/// Raises:
///     CorrelativeError: resolution or sigma is not positive or out of range, a point or the
///         anchor is not finite or too many cells away from the origin, or the grid would have
///         more than 2**28 cells.
///     ValueError: points does not have 2 columns, or the array is misaligned.
#[pyclass(name = "LikelihoodGrid2d", module = "kornia_rs.k3d")]
pub struct PyLikelihoodGrid2d(LikelihoodGrid2d);

#[pymethods]
impl PyLikelihoodGrid2d {
    #[new]
    fn new(
        py: Python<'_>,
        points: &Bound<'_, PyArray2<f64>>,
        resolution: f64,
        sigma: f64,
        anchor: [f64; 2],
    ) -> PyResult<Self> {
        // The blur divides by this: at 0 or infinity the cells would silently be wrong.
        if sigma > 0.0 && !(2.0 * sigma * sigma).is_normal() {
            let message = format!("smear sigma is out of range, got {sigma}");
            return Err(CorrelativeError::new_err(message));
        }
        let points = read_rows(points, "points")?;
        py.detach(|| LikelihoodGrid2d::new(&points, resolution, sigma, anchor))
            .map(Self)
            .map_err(correlative_err)
    }

    /// Replace the points and the anchor. Same grid as a new one with the same resolution and
    /// sigma, but in the memory of this one. Copies the points while the GIL is held, then
    /// releases it.
    ///
    /// Args:
    ///     points: (N, 2) float64 map points in metres, may be strided.
    ///     anchor: The 2 coordinates of a point that becomes a cell centre.
    ///
    /// Raises:
    ///     CorrelativeError: As in the constructor. The grid is then unchanged.
    ///     ValueError: points does not have 2 columns, or the array is misaligned.
    fn rebuild(
        &mut self,
        py: Python<'_>,
        points: &Bound<'_, PyArray2<f64>>,
        anchor: [f64; 2],
    ) -> PyResult<()> {
        let points = read_rows(points, "points")?;
        py.detach(|| self.0.rebuild(&points, anchor))
            .map_err(correlative_err)
    }

    /// Find the cell centre nearest to a point: the position to match from when the grid has
    /// another anchor than the guess.
    ///
    /// Args:
    ///     point: The 2 coordinates in metres.
    ///
    /// Returns:
    ///     The (x, y) of the cell centre. It may lie outside the grid.
    ///
    /// Raises:
    ///     CorrelativeError: point is not finite, or so far away that the result is not.
    fn snap(&self, point: [f64; 2]) -> PyResult<(f64, f64)> {
        let [x, y] = self.0.snap(point);
        if !(x.is_finite() && y.is_finite()) {
            let message = format!("point must be finite and in range, got {point:?}");
            return Err(CorrelativeError::new_err(message));
        }
        Ok((x, y))
    }
}

/// Search windows and odometry penalty of correlative_match. Immutable.
///
/// The penalty of a pose at distance d and angle a from the centre of a search is
/// max(1 - 0.2 * d**2 / distance_variance, min_distance_penalty)
/// * max(1 - 0.2 * a**2 / angle_variance, min_angle_penalty).
///
/// Args:
///     linear_window: Half-width of the coarse search in x and y, in metres (default 0.15).
///     angular_window: Half-width of the coarse search in yaw, in radians (default 20 degrees).
///     coarse_angle_step: Yaw step of the coarse search in radians (default 2 degrees). The fine
///         search covers half of it to each side.
///     fine_angle_step: Yaw step of the fine search in radians (default 0.2 degrees).
///     penalize: Multiply the responses by the penalty (default True).
///     distance_variance: Variance of the guess's position in square metres (default 0.09).
///     angle_variance: Variance of the guess's yaw in square radians (default the square of 20
///         degrees).
///     min_distance_penalty: Smallest factor for the distance, from 0 to 1 (default 0.5).
///     min_angle_penalty: Smallest factor for the angle, from 0 to 1 (default 0.9).
///     beam_count: Number that responses are divided by, at least the points in the scan, or None
///         (default) for the points in the scan. With all beams of the sensor here, a scan that
///         lost many beams has a lower response.
///
/// Raises:
///     CorrelativeError: A value is out of range; the message has its name.
#[pyclass(name = "CorrelativeParams", module = "kornia_rs.k3d", frozen)]
pub struct PyCorrelativeParams(CorrelativeParams);

/// The constructor, with the defaults of `CorrelativeParams`, and a getter for each field.
macro_rules! impl_correlative_params {
    ($($(#[$doc:meta])* $field:ident: $type:ty,)*) => {
        #[pymethods]
        impl PyCorrelativeParams {
            #[new]
            #[pyo3(signature = (*, $($field=CorrelativeParams::default().$field),*))]
            #[allow(clippy::too_many_arguments)]
            fn new($($field: $type),*) -> PyResult<Self> {
                let params = CorrelativeParams { $($field),* };
                params.validate().map_err(correlative_err)?;
                Ok(Self(params))
            }

            $(
                $(#[$doc])*
                #[getter]
                fn $field(&self) -> $type {
                    self.0.$field
                }
            )*
        }
    };
}

impl_correlative_params! {
    /// Half-width of the coarse search in x and y, in metres.
    linear_window: f64,
    /// Half-width of the coarse search in yaw, in radians.
    angular_window: f64,
    /// Yaw step of the coarse search, in radians.
    coarse_angle_step: f64,
    /// Yaw step of the fine search, in radians.
    fine_angle_step: f64,
    /// Whether responses are multiplied by the penalty.
    penalize: bool,
    /// Variance of the guess's position, in square metres.
    distance_variance: f64,
    /// Variance of the guess's yaw, in square radians.
    angle_variance: f64,
    /// Smallest penalty factor for the distance.
    min_distance_penalty: f64,
    /// Smallest penalty factor for the angle.
    min_angle_penalty: f64,
    /// Number that responses are divided by, or None for the points in the scan.
    beam_count: Option<usize>,
}

/// Result of correlative_match. Immutable.
#[pyclass(name = "CorrelativeResult", module = "kornia_rs.k3d", frozen)]
pub struct PyCorrelativeResult(CorrelativeResult);

#[pymethods]
impl PyCorrelativeResult {
    /// SE3F64 pose of the scan in the map frame: a turn about z, with z = 0.
    #[getter]
    fn pose(&self) -> PySE3F64 {
        PySE3F64(self.0.pose)
    }

    /// Mean cell value under the scan points at the pose, times the penalty, from 0 to 1.
    #[getter]
    fn response(&self) -> f64 {
        self.0.response
    }

    /// New (3, 3) float64 covariance of x, y and yaw, in metres and radians.
    ///
    /// It is the spread of the poses with a response within 0.1 of the best. The yaw has no
    /// covariance with x and y. The variances of x and y are 500 when no scan point meets the map.
    #[getter]
    fn covariance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows_to_numpy(py, self.0.covariance.as_flattened().to_vec(), 3)
    }
}

/// Match a planar scan against a grid by trying every pose around a guess.
///
/// A coarse search takes steps of 2 cells in the windows of params. A fine search around its best
/// pose takes steps of 1 cell. The scan is copied while the GIL is held; the search runs without
/// it. The result does not depend on the number of threads.
///
/// Args:
///     grid: The LikelihoodGrid2d of the map.
///     scan: (N, 2) float64 points in metres, in the scan frame, may be strided, such as
///         scan.points[:, :2] of a Scan.
///     guess: SE3F64 pose of the scan in the map frame to search around. Only x, y and yaw count.
///         Its position must be a cell centre: the anchor of the grid or a result of grid.snap.
///     params: CorrelativeParams, or None for the defaults.
///
/// Returns:
///     A CorrelativeResult. Check its response: it is low, or 0, without an error when the scan
///     misses the map or when several poses fit equally well, because their mean is returned.
///
/// Raises:
///     CorrelativeError: The scan is empty or not finite, or has more points than beam_count or
///         2**32 / 100. The guess is not on a cell centre, or it or the scan is too many cells
///         away. A window is too large for the resolution, or the search has too many poses.
///     ValueError: scan does not have 2 columns, or the array is misaligned.
#[pyfunction]
#[pyo3(signature = (grid, scan, guess, params=None))]
pub fn correlative_match(
    py: Python<'_>,
    grid: &PyLikelihoodGrid2d,
    scan: &Bound<'_, PyArray2<f64>>,
    guess: &PySE3F64,
    params: Option<&PyCorrelativeParams>,
) -> PyResult<PyCorrelativeResult> {
    if scan.shape()[0] > MAX_SCAN_POINTS {
        return Err(CorrelativeError::new_err(format!(
            "the scan has more than {MAX_SCAN_POINTS} points"
        )));
    }
    let scan = read_rows(scan, "scan")?;
    let params = params.map_or_else(CorrelativeParams::default, |p| p.0);
    // From a pool worker both searches start sooner than from a Python thread.
    let result = py
        .detach(|| {
            rayon::scope(|_| registration::correlative_match(&grid.0, &scan, &guess.0, &params))
        })
        .map_err(correlative_err)?;
    let pose = result.pose.to_array();
    let finite = |v: &f64| v.is_finite();
    if !(pose.iter().all(finite) && result.covariance.as_flattened().iter().all(finite)) {
        return Err(CorrelativeError::new_err(
            "the result is not finite: a window, a step or the resolution is too large",
        ));
    }
    Ok(PyCorrelativeResult(result))
}

/// Keep the points of a scan on surfaces that face a viewpoint.
///
/// A map seen from the other side of a wall would otherwise pull a scan to the wrong side. The
/// points are copied while the GIL is held; the test runs without it.
///
/// Args:
///     points: (N, 2) float64 points in metres, in counter-clockwise beam order, may be strided.
///         Points that are not finite are dropped.
///     viewpoint: The 2 coordinates of the position to see them from, in the same frame.
///
/// Returns:
///     A new (M, 2) float64 array of the kept points, in order. The last 0.1 m of the scan
///     is always dropped. Points in clockwise order are taken to face away.
///
/// Raises:
///     ValueError: viewpoint is not finite, points does not have 2 columns, or the array is
///         misaligned.
#[pyfunction]
pub fn facing_points<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyArray2<f64>>,
    viewpoint: [f64; 2],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if !viewpoint.iter().all(|v| v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "viewpoint must be finite, got {viewpoint:?}"
        )));
    }
    let points = read_rows(points, "points")?;
    let kept = py.detach(|| registration::facing_points(&points, viewpoint));
    rows_to_numpy(py, kept.into_flattened(), 2)
}
