//! Scan-to-map lidar odometry in `kornia_rs.k3d`: voxel thinning, the local map and its ICP.

use kornia_3d::registration::{self, AdaptiveThreshold, MapIcpParams, MapIcpResult};
use kornia_3d::voxel::{self, VoxelPointMap};
use numpy::PyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::algebra::PySE3F64;
use crate::pyutils::{read_rows, rows_to_numpy, value_err};

fn check(ok: bool, name: &str, rule: &str, value: f64) -> PyResult<()> {
    if ok {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name} must be {rule}, got {value}"
    )))
}

/// Keep the first point of each voxel. Copies the points, then releases the GIL.
///
/// Args:
///     points: (N, 3) float64 points in metres, may be strided. Points that are not finite or lie
///         2**20 voxels or more from the origin are dropped.
///     voxel_size: Edge of the cubic voxels in metres. The grid starts at the origin.
///
/// Returns:
///     A new (M, 3) float64 array, one point per occupied voxel. The order is fixed but not
///     sorted, so a second pass with larger voxels has no bias towards one side.
///
/// Raises:
///     ValueError: voxel_size is not finite and positive, points does not have 3 columns, or the
///         array is misaligned.
#[pyfunction]
pub fn first_per_voxel<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyArray2<f64>>,
    voxel_size: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let points = read_rows(points, "points")?;
    let kept = py
        .detach(|| voxel::first_per_voxel(&points, voxel_size))
        .map_err(value_err)?;
    rows_to_numpy(py, kept.into_flattened(), 3)
}

/// Local map of a lidar odometry: points in voxels, for align_to_map.
///
/// A voxel holds at most max_points points, no two closer than voxel_size / sqrt(max_points).
/// Changing the map while another thread uses it raises RuntimeError in one of the two.
///
/// Args:
///     voxel_size: Edge of the cubic voxels in metres.
///     max_points: Most points per voxel, from 1 to 65536. A voxel reserves room for all of them.
///
/// Raises:
///     ValueError: voxel_size is not finite and positive, or max_points is out of range.
#[pyclass(name = "VoxelPointMap", module = "kornia_rs.k3d")]
pub struct PyVoxelPointMap(VoxelPointMap);

#[pymethods]
impl PyVoxelPointMap {
    #[new]
    fn new(voxel_size: f64, max_points: usize) -> PyResult<Self> {
        VoxelPointMap::new(voxel_size, max_points)
            .map(Self)
            .map_err(value_err)
    }

    /// Voxel edge, in metres.
    #[getter]
    fn voxel_size(&self) -> f64 {
        self.0.voxel_size()
    }

    /// Number of stored points.
    #[getter]
    fn num_points(&self) -> usize {
        self.0.num_points()
    }

    /// Number of occupied voxels.
    #[getter]
    fn num_voxels(&self) -> usize {
        self.0.num_voxels()
    }

    /// Copy the stored points out of the map.
    ///
    /// Returns:
    ///     A new (N, 3) float64 array, voxel by voxel.
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let points = py.detach(|| self.0.points());
        rows_to_numpy(py, points.into_flattened(), 3)
    }

    /// Add points in order. Copies them, then releases the GIL.
    ///
    /// A point is skipped when its voxel is full or has a point too close to it, when it is not
    /// finite, or when it lies 2**20 voxels or more from the origin.
    ///
    /// Args:
    ///     points: (N, 3) float64 points in metres, in the map frame, may be strided.
    ///
    /// Raises:
    ///     ValueError: points does not have 3 columns or is misaligned.
    fn add_points(&mut self, py: Python<'_>, points: &Bound<'_, PyArray2<f64>>) -> PyResult<()> {
        let points = read_rows(points, "points")?;
        py.detach(|| self.0.add_points(&points));
        Ok(())
    }

    /// Drop every voxel whose first point is max_distance or more from origin. Releases the GIL.
    ///
    /// Args:
    ///     origin: The 3 coordinates of a point in the map frame, such as the sensor position
    ///         pose.to_array()[4:].
    ///     max_distance: Distance in metres.
    fn remove_far(&mut self, py: Python<'_>, origin: [f64; 3], max_distance: f64) {
        py.detach(|| self.0.remove_far(&origin, max_distance));
    }

    /// Remove every point but keep the memory for the next ones.
    fn clear(&mut self) {
        self.0.clear();
    }
}

/// Stopping rule and mode of align_to_map. Immutable.
///
/// Args:
///     max_iterations: Most Gauss-Newton steps.
///     convergence: Stop after a step whose norm, metres and radians together, is below this.
///     planar: Solve only x, y and yaw, for a 2D lidar in the z = 0 plane.
#[pyclass(name = "MapIcpParams", module = "kornia_rs.k3d", frozen)]
pub struct PyMapIcpParams(MapIcpParams);

#[pymethods]
impl PyMapIcpParams {
    #[new]
    #[pyo3(signature = (*, max_iterations=500, convergence=1e-4, planar=false))]
    fn new(max_iterations: usize, convergence: f64, planar: bool) -> Self {
        Self(MapIcpParams {
            max_iterations,
            convergence,
            planar,
        })
    }

    /// Most Gauss-Newton steps.
    #[getter]
    fn max_iterations(&self) -> usize {
        self.0.max_iterations
    }

    /// Step norm that ends the alignment.
    #[getter]
    fn convergence(&self) -> f64 {
        self.0.convergence
    }

    /// Whether only x, y and yaw are solved.
    #[getter]
    fn planar(&self) -> bool {
        self.0.planar
    }
}

/// Result of align_to_map. Immutable.
#[pyclass(name = "MapIcpResult", module = "kornia_rs.k3d", frozen)]
pub struct PyMapIcpResult(MapIcpResult);

#[pymethods]
impl PyMapIcpResult {
    /// SE3F64 pose of the scan in the map frame.
    #[getter]
    fn pose(&self) -> PySE3F64 {
        PySE3F64(self.0.pose)
    }

    /// Gauss-Newton steps applied.
    #[getter]
    fn iterations(&self) -> usize {
        self.0.iterations
    }

    /// Scan points with a map point in reach, in the last step.
    #[getter]
    fn num_correspondences(&self) -> usize {
        self.0.num_correspondences
    }

    /// New (6, 6) float64 information matrix of the pose, from the last step.
    ///
    /// The order is x, y, z, then the rotation about x, y, z, for a small motion applied in the
    /// map frame. Motions that the scan does not observe are in its null space.
    #[getter]
    fn information<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows_to_numpy(py, self.0.information.as_flattened().to_vec(), 6)
    }
}

/// Align a scan to a map with robust point-to-point ICP. Copies the scan, then releases the GIL.
///
/// Args:
///     scan: (N, 3) float64 points in metres, in the scan frame, may be strided. For a Scan, pass
///         its points.
///     map: The VoxelPointMap to align to.
///     initial: SE3F64 pose of the scan in the map frame to start from.
///     max_distance: Largest distance between a scan point and its map point, in metres. The search
///         covers only the voxel of the point and its 26 neighbours, whatever this is.
///     kernel: Scale k of the weight k**2 / (k + d**2)**2 of a pair at distance d. Odometry uses
///         the threshold of AdaptiveThreshold here and 3 times that as max_distance.
///     params: MapIcpParams, or None for the defaults.
///
/// Returns:
///     A MapIcpResult. With an empty scan or map, or no pair in reach at the start, its pose is
///     initial and its iterations are 0.
///
/// Raises:
///     ValueError: kernel is not positive or its square is out of range, scan does not have 3
///         columns, or the array is misaligned.
#[pyfunction]
#[pyo3(signature = (scan, map, initial, max_distance, kernel, params=None))]
pub fn align_to_map(
    py: Python<'_>,
    scan: &Bound<'_, PyArray2<f64>>,
    map: &PyVoxelPointMap,
    initial: &PySE3F64,
    max_distance: f64,
    kernel: f64,
    params: Option<&PyMapIcpParams>,
) -> PyResult<PyMapIcpResult> {
    let in_range = kernel > 0.0 && (kernel * kernel).is_normal();
    check(in_range, "kernel", "positive and in range", kernel)?;
    let scan = read_rows(scan, "scan")?;
    let params = params.map_or_else(MapIcpParams::default, |p| p.0);
    // A Python thread is not in the pool: from a worker the whole alignment is one parallel region.
    let result = py.detach(|| {
        rayon::scope(|_| {
            registration::align_to_map(&scan, &map.0, &initial.0, max_distance, kernel, &params)
        })
    });
    Ok(PyMapIcpResult(result))
}

/// Correspondence threshold of an odometry, from how wrong its predictions have been.
///
/// Args:
///     initial: First threshold in metres.
///     min_motion: Prediction errors up to this are ignored, in metres.
///     max_range: Range of the sensor in metres. It turns a rotation error into metres.
///
/// Raises:
///     ValueError: A value is not finite, initial or max_range is not positive, or min_motion is
///         negative.
#[pyclass(name = "AdaptiveThreshold", module = "kornia_rs.k3d")]
pub struct PyAdaptiveThreshold(AdaptiveThreshold);

#[pymethods]
impl PyAdaptiveThreshold {
    #[new]
    fn new(initial: f64, min_motion: f64, max_range: f64) -> PyResult<Self> {
        for (name, value) in [("initial", initial), ("max_range", max_range)] {
            let ok = value.is_finite() && value > 0.0;
            check(ok, name, "finite and positive", value)?;
        }
        let ok = min_motion.is_finite() && min_motion >= 0.0;
        check(ok, "min_motion", "finite and not negative", min_motion)?;
        Ok(Self(AdaptiveThreshold::new(initial, min_motion, max_range)))
    }

    /// Current threshold in metres: the root mean square of initial and the counted errors.
    #[getter]
    fn threshold(&self) -> f64 {
        self.0.threshold()
    }

    /// Record the error of a prediction.
    ///
    /// Args:
    ///     deviation: SE3F64 predicted.inverse() @ registered.
    fn update(&mut self, deviation: &PySE3F64) {
        self.0.update(&deviation.0);
    }
}
