//! `kornia_rs.k3d.Scan`: lidar sweeps and their motion compensation.

use kornia_3d::lidar::{LidarError as RsLidarError, Scan};
use kornia_algebra::SE3F64;
use numpy::{Element, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::algebra::PySE3F64;
use crate::pyutils::{read_rows, require_aligned, rows_to_numpy, value_err};

pyo3::create_exception!(
    kornia_rs.k3d,
    LidarError,
    PyValueError,
    "Scan data does not fit together: a per-point array of the wrong length, or a time that is \
     not finite."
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

/// Read-only NumPy view of `data`, a buffer of the scan in `slf`.
fn scan_view<'py, T: Element>(
    slf: &Bound<'py, PyScan>,
    data: &[T],
    dims: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    debug_assert_eq!(dims.iter().product::<usize>(), data.len());
    // SAFETY: callers pass a contiguous buffer of `slf`'s scan and its shape. `PyScan` is frozen,
    // so the buffer never moves or changes, and the view's base keeps `slf` alive.
    unsafe {
        crate::numpy_view::view::<T>(
            slf.py(),
            data.as_ptr().cast_mut().cast(),
            dims,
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
        let points = slf.get().0.points();
        scan_view(slf, points.as_flattened(), &[points.len(), 3])
    }

    /// Read-only (N,) float64 view of the capture times, in seconds.
    #[getter]
    fn times<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let times = slf.get().0.times();
        scan_view(slf, times, &[times.len()])
    }

    /// Read-only (N,) float32 view of the intensities, or None.
    #[getter]
    fn intensities<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let intensities = slf.get().0.intensities();
        intensities
            .map(|i| scan_view(slf, i, &[i.len()]))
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
    ///     pose_at: Callable from a time to the sensor's SE3F64 pose in any fixed frame. It is
    ///         called once per distinct time (t_ref included), in increasing order; the points
    ///         move after that, without the GIL.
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
}
