//! `kornia_rs.k3d.Scan` and `LaserScan`: lidar sweeps, their motion compensation and merging.

use kornia_3d::lidar::{self, LaserScan, LidarError as RsLidarError, Scan};
use kornia_algebra::SE3F64;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass::boolean_struct::True;
use pyo3::PyClass;
use rayon::prelude::*;

use crate::algebra::PySE3F64;
use crate::pyutils::{read_rows, require_aligned, rows_to_numpy, value_err};

pyo3::create_exception!(
    kornia_rs.k3d,
    LidarError,
    PyValueError,
    "Scan data does not fit together: a per-point array of the wrong length, or a time or angle \
     that is not finite."
);

fn lidar_err(e: RsLidarError) -> PyErr {
    LidarError::new_err(e.to_string())
}

/// Copies an aligned `(N,)` array, strided or not (`xyzt[:, 3]`).
fn read_values<T: Element + Copy>(arr: &Bound<'_, PyArray1<T>>, what: &str) -> PyResult<Vec<T>> {
    require_aligned(arr, what)?;
    Ok(arr
        .try_readonly()
        .map_err(value_err)?
        .as_array()
        .iter()
        .copied()
        .collect())
}

/// Read-only NumPy view of the buffer that `data` borrows from `slf`, in rows of `cols` if given.
fn scan_view<'py, T: Element, S: PyClass<Frozen = True> + Sync>(
    slf: &Bound<'py, S>,
    data: fn(&S) -> &[T],
    cols: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let data = data(slf.get());
    let dims = match cols {
        Some(cols) => vec![data.len() / cols, cols],
        None => vec![data.len()],
    };
    // SAFETY: `data` is a contiguous buffer borrowed from `slf`, and `dims` covers at most its
    // length. `S` is frozen, so the borrow stays valid while the view's base keeps `slf` alive.
    unsafe {
        crate::numpy_view::view::<T>(
            slf.py(),
            data.as_ptr().cast_mut().cast(),
            &dims,
            slf.clone().into_any().unbind(),
            true,
        )
    }
}

/// One lidar sweep: points with a capture time each. Immutable.
///
/// Args:
///     points: (N, 3) float64 points in metres, in the sensor frame.
///     times: (N,) float64 capture time of each point in seconds, finite, relative to any fixed
///         reference (usually the sweep start).
///     intensities: Optional (N,) float32 intensities.
///
/// The arrays are copied and may be strided, such as xyzt[:, :3] and xyzt[:, 3].
///
/// Raises:
///     LidarError: times or intensities does not have one value per point, or a time is not
///         finite.
///     ValueError: points does not have 3 columns, or an array is misaligned.
#[pyclass(name = "Scan", module = "kornia_rs.k3d", frozen)]
pub struct PyScan(Scan);

#[pymethods]
impl PyScan {
    #[new]
    #[pyo3(signature = (points, times, intensities=None))]
    fn new(
        points: &Bound<'_, PyArray2<f64>>,
        times: &Bound<'_, PyArray1<f64>>,
        intensities: Option<&Bound<'_, PyArray1<f32>>>,
    ) -> PyResult<Self> {
        let intensities = intensities
            .map(|i| read_values(i, "intensities"))
            .transpose()?;
        Scan::new(
            read_rows(points, "points")?,
            read_values(times, "times")?,
            intensities,
        )
        .map(Self)
        .map_err(lidar_err)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    /// Read-only (N, 3) float64 view of the points, in metres.
    #[getter]
    fn points<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        scan_view(slf, |s| s.0.points().as_flattened(), Some(3))
    }

    /// Read-only (N,) float64 view of the capture times, in seconds.
    #[getter]
    fn times<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        scan_view(slf, |s| s.0.times(), None)
    }

    /// Read-only (N,) float32 view of the intensities, or None.
    #[getter]
    fn intensities<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let present = slf.get().0.intensities().is_some();
        present
            .then(|| scan_view(slf, |s| s.0.intensities().unwrap_or_default(), None))
            .transpose()
    }

    /// Earliest and latest point time, or None for an empty scan.
    #[getter]
    fn time_span(&self) -> Option<(f64, f64)> {
        self.0.time_span()
    }

    /// Move the scan to the sensor pose at t_ref.
    ///
    /// Args:
    ///     t_ref: Reference time in seconds, finite.
    ///     pose_at: Callable from a time to the sensor's SE3F64 pose in any fixed frame, such as
    ///         the result of constant_velocity. It is called once per distinct time (t_ref
    ///         included), in increasing order; the points move after that, without the GIL.
    ///
    /// Returns:
    ///     The deskewed Scan, one point per input point, with its times and intensities.
    ///
    /// Raises:
    ///     TypeError: pose_at does not return an SE3F64.
    ///     Exception: Whatever pose_at raises.
    fn deskew(&self, py: Python<'_>, t_ref: f64, pose_at: &Bound<'_, PyAny>) -> PyResult<Self> {
        // `total_cmp` is equal only for equal bits, so every time finds its own pose below.
        let times = py.detach(|| {
            let mut times = self.0.times().to_vec();
            times.push(t_ref);
            times.par_sort_unstable_by(f64::total_cmp);
            times.dedup_by_key(|t| t.to_bits());
            times
        });
        let poses = times
            .iter()
            .map(|&t| Ok(pose_at.call1((t,))?.cast::<PySE3F64>()?.get().0))
            .collect::<PyResult<Vec<SE3F64>>>()?;
        Ok(Self(py.detach(|| {
            self.0.deskew(t_ref, |t| {
                let (Ok(i) | Err(i)) = times.binary_search_by(|x| x.total_cmp(&t));
                poses[i]
            })
        })))
    }

    /// Deskew for a constant twist and crop by range, in closed form. Releases the GIL.
    ///
    /// Args:
    ///     delta: Sensor motion over duration: the SE3F64 pose at the end in the frame of the
    ///         start.
    ///     duration: Seconds that delta spans. Not finite and positive means no motion.
    ///     t_ref: Reference time in seconds, finite.
    ///     min_range: Smallest deskewed range to keep, in metres (default 0).
    ///     max_range: Largest deskewed range to keep, in metres (default no limit). A NaN bound,
    ///         or a maximum below the minimum or below 0, keeps nothing.
    ///
    /// Returns:
    ///     A Scan of the kept points in input order, with their times and intensities.
    #[pyo3(signature = (delta, duration, t_ref, *, min_range=0.0, max_range=f64::INFINITY))]
    fn deskew_constant_velocity(
        &self,
        py: Python<'_>,
        delta: &PySE3F64,
        duration: f64,
        t_ref: f64,
        min_range: f64,
        max_range: f64,
    ) -> Self {
        let range = min_range..=max_range;
        Self(py.detach(|| {
            self.0
                .deskew_constant_velocity(delta.0, duration, t_ref, range)
        }))
    }

    /// Points of deskew_constant_velocity, thinned to the first per voxel, in one pass. Releases
    /// the GIL.
    ///
    /// Args:
    ///     delta, duration, t_ref, min_range, max_range: As in deskew_constant_velocity.
    ///     voxel_size: Edge of the cubic voxels in metres.
    ///
    /// Returns:
    ///     An (M, 3) float64 array, one point per occupied voxel.
    ///
    /// Raises:
    ///     ValueError: voxel_size is not finite and positive.
    #[pyo3(signature = (delta, duration, t_ref, voxel_size, *, min_range=0.0, max_range=f64::INFINITY))]
    #[allow(clippy::too_many_arguments)]
    fn deskew_first_per_voxel<'py>(
        &self,
        py: Python<'py>,
        delta: &PySE3F64,
        duration: f64,
        t_ref: f64,
        voxel_size: f64,
        min_range: f64,
        max_range: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let range = min_range..=max_range;
        let points = py
            .detach(|| {
                self.0
                    .deskew_first_per_voxel(delta.0, duration, t_ref, range, voxel_size)
            })
            .map_err(value_err)?;
        rows_to_numpy(py, points.into_flattened(), 3)
    }

    /// Express the scan in another frame. Releases the GIL.
    ///
    /// Args:
    ///     base_t_sensor: SE3F64 pose of the scan's frame in the target frame.
    ///
    /// Returns:
    ///     A Scan of the mapped points, with the same times and intensities.
    fn transformed(&self, py: Python<'_>, base_t_sensor: &PySE3F64) -> Self {
        Self(py.detach(|| self.0.transformed(base_t_sensor.0)))
    }

    /// Join the scans of several sensors in one frame. Releases the GIL.
    ///
    /// Args:
    ///     scans: Sequence of (scan, base_t_sensor) pairs: a Scan and the SE3F64 pose of its
    ///         sensor in the common frame. All times must share one clock.
    ///
    /// Returns:
    ///     One Scan in the common frame, inputs in order. It has intensities when it has points and
    ///     every non-empty input has them.
    #[staticmethod]
    fn merge(py: Python<'_>, scans: Vec<(Py<PyScan>, Py<PySE3F64>)>) -> Self {
        let scans: Vec<(&Scan, SE3F64)> = scans
            .iter()
            .map(|(scan, base_t_sensor)| (&scan.get().0, base_t_sensor.get().0))
            .collect();
        Self(py.detach(|| Scan::merge(&scans)))
    }

    /// Copy the points into an array that you may change. Functions that only read a point cloud,
    /// such as icp_vanilla, take the points property without a copy.
    ///
    /// Returns:
    ///     A new, writable (N, 3) float64 array.
    fn to_pointcloud<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let points = py.detach(|| self.0.points().as_flattened().to_vec());
        rows_to_numpy(py, points, 3)
    }
}

/// One sweep of a planar lidar: a range per beam. Immutable.
///
/// Beam i points at angle_min + i * angle_increment, counter-clockwise from +x in the sensor's xy
/// plane, and is taken i * time_increment after the start of the scan. The numbers are kept as
/// float32.
///
/// Args:
///     ranges: (N,) float32 range of each beam in metres. Copied, may be strided.
///     intensities: Optional (N,) float32 intensities. Empty means none. to_scan checks the length.
///     angle_min: Angle of the first beam in radians.
///     angle_increment: Angle between beams in radians.
///     time_increment: Time between beams in seconds.
///     range_min: Shortest valid range in metres.
///     range_max: Longest valid range in metres.
///
/// Raises:
///     ValueError: An array is misaligned.
#[pyclass(name = "LaserScan", module = "kornia_rs.k3d", frozen)]
pub struct PyLaserScan(LaserScan);

#[pymethods]
impl PyLaserScan {
    #[new]
    #[pyo3(signature = (ranges, intensities=None, *, angle_min, angle_increment, time_increment, range_min, range_max))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ranges: &Bound<'_, PyArray1<f32>>,
        intensities: Option<&Bound<'_, PyArray1<f32>>>,
        angle_min: f32,
        angle_increment: f32,
        time_increment: f32,
        range_min: f32,
        range_max: f32,
    ) -> PyResult<Self> {
        let intensities = intensities
            .map(|i| read_values(i, "intensities"))
            .transpose()?;
        Ok(Self(LaserScan {
            angle_min,
            angle_increment,
            time_increment,
            range_min,
            range_max,
            ranges: read_values(ranges, "ranges")?,
            intensities: intensities.unwrap_or_default(),
        }))
    }

    /// Read-only (N,) float32 view of the ranges, in metres.
    #[getter]
    fn ranges<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        scan_view(slf, |s| &s.0.ranges, None)
    }

    /// Read-only (N,) float32 view of the intensities, or None.
    #[getter]
    fn intensities<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let present = !slf.get().0.intensities.is_empty();
        present
            .then(|| scan_view(slf, |s| &s.0.intensities, None))
            .transpose()
    }

    /// Angle of the first beam, in radians.
    #[getter]
    fn angle_min(&self) -> f32 {
        self.0.angle_min
    }

    /// Angle between beams, in radians.
    #[getter]
    fn angle_increment(&self) -> f32 {
        self.0.angle_increment
    }

    /// Time between beams, in seconds.
    #[getter]
    fn time_increment(&self) -> f32 {
        self.0.time_increment
    }

    /// Shortest valid range, in metres.
    #[getter]
    fn range_min(&self) -> f32 {
        self.0.range_min
    }

    /// Longest valid range, in metres.
    #[getter]
    fn range_max(&self) -> f32 {
        self.0.range_max
    }

    /// Convert the valid beams to points at z = 0. Releases the GIL.
    ///
    /// Returns:
    ///     A Scan with one point per beam whose range is finite and in [range_min, range_max], in
    ///     beam order, with times from the start of the scan and the intensities, if any.
    ///
    /// Raises:
    ///     LidarError: intensities does not have one value per beam, or angle_min,
    ///         angle_increment or (with any beams) time_increment is not finite.
    fn to_scan(&self, py: Python<'_>) -> PyResult<PyScan> {
        py.detach(|| self.0.to_scan())
            .map(PyScan)
            .map_err(lidar_err)
    }
}

/// The callable that constant_velocity returns.
#[pyclass(name = "ConstantVelocity", module = "kornia_rs.k3d", frozen)]
pub struct PyConstantVelocity(Box<dyn Fn(f64) -> SE3F64 + Send + Sync>);

#[pymethods]
impl PyConstantVelocity {
    fn __call__(&self, t: f64) -> PySE3F64 {
        PySE3F64((self.0)(t))
    }
}

/// Motion of a sensor with a constant twist, from the identity at t0 to delta at t1.
///
/// Args:
///     delta: SE3F64 pose at t1 in the frame of the pose at t0.
///     t0: Start time in seconds.
///     t1: End time in seconds. Unless t1 > t0, both finite, there is no motion.
///
/// Returns:
///     A callable from a time in seconds to the SE3F64 pose relative to t0, for Scan.deskew.
///     To deskew with this motion alone, Scan.deskew_constant_velocity is much faster.
#[pyfunction]
pub fn constant_velocity(delta: &PySE3F64, t0: f64, t1: f64) -> PyConstantVelocity {
    PyConstantVelocity(Box::new(lidar::constant_velocity(delta.0, t0, t1)))
}
