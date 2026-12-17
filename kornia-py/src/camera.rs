//! Python bindings for camera projection APIs in `kornia_3d::camera`.

use crate::pyutils::{read_rows, rows_to_numpy, value_err};
use kornia_3d::camera::{Camera as RuntimeCamera, CameraModel, FisheyeCamera, PinholeCamera};
use kornia_algebra::{Vec2F64, Vec3F64};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

type PyPixels<'py> = Bound<'py, PyArray2<f64>>;
type PyBearings<'py> = Bound<'py, PyArray2<f64>>;
type PyJacobians<'py> = Bound<'py, PyArray3<f64>>;
type PyProjectWithJacobianResult<'py> = PyResult<(PyPixels<'py>, PyJacobians<'py>)>;

fn validate_camera_parameters(
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    distortion: &[(&str, f64)],
) -> PyResult<()> {
    for (name, focal_length) in [("fx", fx), ("fy", fy)] {
        if !focal_length.is_finite() || focal_length == 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} must be finite and non-zero"
            )));
        }
    }

    for (name, parameter) in [("cx", cx), ("cy", cy)]
        .into_iter()
        .chain(distortion.iter().copied())
    {
        if !parameter.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} must be finite"
            )));
        }
    }

    Ok(())
}

/// The camera models can return finite values for non-finite input, so such
/// rows are rejected here and returned as NaN.
fn all_finite(row: &[f64]) -> bool {
    row.iter().all(|value| value.is_finite())
}

fn project_point<C: CameraModel>(camera: &C, point_cam: &[f64; 3]) -> [f64; 2] {
    if !all_finite(point_cam) {
        return [f64::NAN; 2];
    }
    let point_cam = Vec3F64::new(point_cam[0], point_cam[1], point_cam[2]);
    match camera.project(&point_cam) {
        Some(pixel) => [pixel.x, pixel.y],
        None => [f64::NAN; 2],
    }
}

fn project_batch_sequential<C: CameraModel>(camera: &C, points_cam: &[[f64; 3]]) -> Vec<f64> {
    points_cam
        .iter()
        .flat_map(|point_cam| project_point(camera, point_cam))
        .collect()
}

fn project_batch_parallel<C: CameraModel + Sync>(camera: &C, points_cam: &[[f64; 3]]) -> Vec<f64> {
    let num_points = points_cam.len();
    let mut pixels = vec![f64::NAN; num_points * 2];
    points_cam
        .par_iter()
        .zip_eq(pixels.par_chunks_exact_mut(2))
        .for_each(|(point_cam, pixel)| pixel.copy_from_slice(&project_point(camera, point_cam)));
    pixels
}

fn project_rows<'py, C: CameraModel + Sync>(
    camera: &C,
    py: Python<'py>,
    points_cam: Bound<'py, PyArray2<f64>>,
) -> PyResult<PyPixels<'py>> {
    let points_cam = read_rows::<3>(&points_cam, "points_cam")?;
    let out = py.detach(move || project_batch_sequential(camera, &points_cam));
    rows_to_numpy(py, out, 2)
}

fn project_rows_parallel<'py, C: CameraModel + Sync>(
    camera: &C,
    py: Python<'py>,
    points_cam: Bound<'py, PyArray2<f64>>,
) -> PyResult<PyPixels<'py>> {
    let points_cam = read_rows::<3>(&points_cam, "points_cam")?;
    let out = py.detach(move || project_batch_parallel(camera, &points_cam));
    rows_to_numpy(py, out, 2)
}

fn unproject_rows<'py, C: CameraModel + Sync>(
    camera: &C,
    py: Python<'py>,
    pixels: Bound<'py, PyArray2<f64>>,
) -> PyResult<PyBearings<'py>> {
    let pixels = read_rows::<2>(&pixels, "pixels")?;
    let num_pixels = pixels.len();
    let out = py.detach(move || {
        let mut out = Vec::with_capacity(num_pixels * 3);
        for [col, row] in pixels {
            let pixel = Vec2F64::new(col, row);
            let bearing = camera.unproject(&pixel).filter(|_| all_finite(&[col, row]));
            if let Some(bearing) = bearing {
                out.push(bearing.x);
                out.push(bearing.y);
                out.push(bearing.z);
            } else {
                out.push(f64::NAN);
                out.push(f64::NAN);
                out.push(f64::NAN);
            }
        }
        out
    });
    rows_to_numpy(py, out, 3)
}

fn project_with_jacobian_rows<'py, C: CameraModel + Sync>(
    camera: &C,
    py: Python<'py>,
    points_cam: Bound<'py, PyArray2<f64>>,
) -> PyProjectWithJacobianResult<'py> {
    let points = read_rows::<3>(&points_cam, "points_cam")?;
    let num_points = points.len();
    let (pixels, jacobians) = py.detach(move || {
        let mut pixels = Vec::with_capacity(num_points * 2);
        let mut jacobians = Vec::with_capacity(num_points * 6);
        for point in points {
            let p_cam = Vec3F64::new(point[0], point[1], point[2]);
            let projected = camera
                .project_with_jacobian(&p_cam)
                .filter(|_| all_finite(&point));
            if let Some((pixel, rows)) = projected {
                pixels.push(pixel.x);
                pixels.push(pixel.y);
                for row in rows {
                    jacobians.push(row.x);
                    jacobians.push(row.y);
                    jacobians.push(row.z);
                }
            } else {
                pixels.push(f64::NAN);
                pixels.push(f64::NAN);
                jacobians.extend_from_slice(&[f64::NAN; 6]);
            }
        }
        (pixels, jacobians)
    });
    let pixels = rows_to_numpy(py, pixels, 2)?;
    let jacobians = PyArray1::from_vec(py, jacobians)
        .reshape([num_points, 2, 3])
        .map_err(value_err)?;
    Ok((pixels, jacobians))
}

/// Python wrapper around [`PinholeCamera`].
#[pyclass(name = "PinholeCamera", module = "kornia_rs.k3d", frozen)]
#[derive(Clone)]
pub struct PyPinholeCamera {
    inner: PinholeCamera,
}

#[pymethods]
impl PyPinholeCamera {
    /// Create a Brown-Conrady pinhole camera.
    ///
    /// Raises:
    ///     ValueError: if a focal length is zero or any camera parameter is non-finite.
    #[new]
    #[pyo3(signature = (fx, fy, cx, cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
    ) -> PyResult<Self> {
        validate_camera_parameters(
            fx,
            fy,
            cx,
            cy,
            &[("k1", k1), ("k2", k2), ("p1", p1), ("p2", p2)],
        )?;
        Ok(Self {
            inner: PinholeCamera {
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                p1,
                p2,
            },
        })
    }

    /// Project camera-frame 3D points to distorted image pixels.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted pixels using Rayon.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels in input row order.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Note:
    ///     Rayon scheduling overhead can make this slower than `project` for small batches.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_parallel<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows_parallel(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted image pixels and Jacobians.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     Tuple `(pixels, jacobians)` where:
    ///     - `pixels` is `(N, 2)` float64 distorted image pixels.
    ///     - `jacobians` is `(N, 2, 3)` float64 Jacobians `[du/dx, du/dy, du/dz; dv/dx, dv/dy, dv/dz]`.
    ///     Rows whose points cannot be projected are returned as NaNs in both outputs.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_with_jacobian<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyProjectWithJacobianResult<'py> {
        project_with_jacobian_rows(&self.inner, py, points_cam)
    }

    /// Unproject distorted image pixels to unit camera-frame bearing rays.
    ///
    /// Args:
    ///     pixels: `(N, 2)` float64 array of distorted image pixels.
    ///
    /// Returns:
    ///     `(N, 3)` float64 array of unit bearing vectors.
    ///     Rows whose pixels cannot be unprojected are returned as `[nan, nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `pixels` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 2 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn unproject<'py>(
        &self,
        py: Python<'py>,
        pixels: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyBearings<'py>> {
        unproject_rows(&self.inner, py, pixels)
    }

    /// Undistort raw image pixels to ideal pinhole pixels.
    ///
    /// Args:
    ///     pixels: `(N, 2)` float64 array of distorted image pixels.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of ideal pinhole pixels.
    ///     Rows whose pixels cannot be undistorted are returned as `[nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `pixels` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 2 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn undistort<'py>(
        &self,
        py: Python<'py>,
        pixels: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        let pixels = read_rows::<2>(&pixels, "pixels")?;
        let num_pixels = pixels.len();
        let out = py.detach(move || {
            let mut out = Vec::with_capacity(num_pixels * 2);
            for [col, row] in pixels {
                let undistorted = self
                    .inner
                    .undistort(col, row)
                    .filter(|_| all_finite(&[col, row]));
                if let Some(undistorted) = undistorted {
                    out.push(undistorted.x);
                    out.push(undistorted.y);
                } else {
                    out.push(f64::NAN);
                    out.push(f64::NAN);
                }
            }
            out
        });
        rows_to_numpy(py, out, 2)
    }

    fn __repr__(&self) -> String {
        format!(
            "PinholeCamera(fx={}, fy={}, cx={}, cy={}, k1={}, k2={}, p1={}, p2={})",
            self.inner.fx,
            self.inner.fy,
            self.inner.cx,
            self.inner.cy,
            self.inner.k1,
            self.inner.k2,
            self.inner.p1,
            self.inner.p2,
        )
    }
}

/// Python wrapper around [`FisheyeCamera`].
#[pyclass(name = "FisheyeCamera", module = "kornia_rs.k3d", frozen)]
#[derive(Clone)]
pub struct PyFisheyeCamera {
    inner: FisheyeCamera,
}

#[pymethods]
impl PyFisheyeCamera {
    /// Create a Kannala-Brandt fisheye camera.
    ///
    /// Raises:
    ///     ValueError: if a focal length is zero or any camera parameter is non-finite.
    #[new]
    #[pyo3(signature = (fx, fy, cx, cy, k1=0.0, k2=0.0, k3=0.0, k4=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
    ) -> PyResult<Self> {
        validate_camera_parameters(
            fx,
            fy,
            cx,
            cy,
            &[("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)],
        )?;
        Ok(Self {
            inner: FisheyeCamera {
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                k3,
                k4,
            },
        })
    }

    /// Project camera-frame 3D points to distorted image pixels.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted pixels using Rayon.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels in input row order.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Note:
    ///     Rayon scheduling overhead can make this slower than `project` for small batches.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_parallel<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows_parallel(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted image pixels and Jacobians.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     Tuple `(pixels, jacobians)` where:
    ///     - `pixels` is `(N, 2)` float64 distorted image pixels.
    ///     - `jacobians` is `(N, 2, 3)` float64 Jacobians `[du/dx, du/dy, du/dz; dv/dx, dv/dy, dv/dz]`.
    ///     Rows whose points cannot be projected are returned as NaNs in both outputs.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_with_jacobian<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyProjectWithJacobianResult<'py> {
        project_with_jacobian_rows(&self.inner, py, points_cam)
    }

    /// Unproject distorted image pixels to unit camera-frame bearing rays.
    ///
    /// Args:
    ///     pixels: `(N, 2)` float64 array of distorted image pixels.
    ///
    /// Returns:
    ///     `(N, 3)` float64 array of unit bearing vectors.
    ///     Rows whose pixels cannot be unprojected are returned as `[nan, nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `pixels` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 2 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn unproject<'py>(
        &self,
        py: Python<'py>,
        pixels: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyBearings<'py>> {
        unproject_rows(&self.inner, py, pixels)
    }

    fn __repr__(&self) -> String {
        format!(
            "FisheyeCamera(fx={}, fy={}, cx={}, cy={}, k1={}, k2={}, k3={}, k4={})",
            self.inner.fx,
            self.inner.fy,
            self.inner.cx,
            self.inner.cy,
            self.inner.k1,
            self.inner.k2,
            self.inner.k3,
            self.inner.k4,
        )
    }
}

/// Python wrapper around the runtime-dispatched [`RuntimeCamera`] enum.
#[pyclass(name = "Camera", module = "kornia_rs.k3d", frozen)]
#[derive(Clone)]
pub struct PyCamera {
    inner: RuntimeCamera,
}

#[pymethods]
impl PyCamera {
    /// Create a runtime-dispatched camera holding a Brown-Conrady pinhole model.
    ///
    /// Raises:
    ///     ValueError: if a focal length is zero or any camera parameter is non-finite.
    #[staticmethod]
    #[pyo3(signature = (fx, fy, cx, cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn pinhole(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
    ) -> PyResult<Self> {
        validate_camera_parameters(
            fx,
            fy,
            cx,
            cy,
            &[("k1", k1), ("k2", k2), ("p1", p1), ("p2", p2)],
        )?;
        Ok(Self {
            inner: RuntimeCamera::from(PinholeCamera {
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                p1,
                p2,
            }),
        })
    }

    /// Create a runtime-dispatched camera holding a Kannala-Brandt fisheye model.
    ///
    /// Raises:
    ///     ValueError: if a focal length is zero or any camera parameter is non-finite.
    #[staticmethod]
    #[pyo3(signature = (fx, fy, cx, cy, k1=0.0, k2=0.0, k3=0.0, k4=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn fisheye(
        fx: f64,
        fy: f64,
        cx: f64,
        cy: f64,
        k1: f64,
        k2: f64,
        k3: f64,
        k4: f64,
    ) -> PyResult<Self> {
        validate_camera_parameters(
            fx,
            fy,
            cx,
            cy,
            &[("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)],
        )?;
        Ok(Self {
            inner: RuntimeCamera::from(FisheyeCamera {
                fx,
                fy,
                cx,
                cy,
                k1,
                k2,
                k3,
                k4,
            }),
        })
    }

    /// Project camera-frame 3D points to distorted image pixels.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted pixels using Rayon.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     `(N, 2)` float64 array of distorted pixels in input row order.
    ///     Rows whose points cannot be projected are returned as `[nan, nan]`.
    ///
    /// Note:
    ///     Rayon scheduling overhead can make this slower than `project` for small batches.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_parallel<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyPixels<'py>> {
        project_rows_parallel(&self.inner, py, points_cam)
    }

    /// Project camera-frame 3D points to distorted image pixels and Jacobians.
    ///
    /// Args:
    ///     points_cam: `(N, 3)` float64 array of camera-frame points.
    ///
    /// Returns:
    ///     Tuple `(pixels, jacobians)` where:
    ///     - `pixels` is `(N, 2)` float64 distorted image pixels.
    ///     - `jacobians` is `(N, 2, 3)` float64 Jacobians `[du/dx, du/dy, du/dz; dv/dx, dv/dy, dv/dz]`.
    ///     Rows whose points cannot be projected are returned as NaNs in both outputs.
    ///
    /// Raises:
    ///     TypeError: if `points_cam` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 3 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn project_with_jacobian<'py>(
        &self,
        py: Python<'py>,
        points_cam: Bound<'py, PyArray2<f64>>,
    ) -> PyProjectWithJacobianResult<'py> {
        project_with_jacobian_rows(&self.inner, py, points_cam)
    }

    /// Unproject distorted image pixels to unit camera-frame bearing rays.
    ///
    /// Args:
    ///     pixels: `(N, 2)` float64 array of distorted image pixels.
    ///
    /// Returns:
    ///     `(N, 3)` float64 array of unit bearing vectors.
    ///     Rows whose pixels cannot be unprojected are returned as `[nan, nan, nan]`.
    ///
    /// Raises:
    ///     TypeError: if `pixels` is not a two-dimensional float64 NumPy array.
    ///     ValueError: if its second dimension is not 2 or its data is misaligned.
    ///     Aligned strided arrays are accepted.
    fn unproject<'py>(
        &self,
        py: Python<'py>,
        pixels: Bound<'py, PyArray2<f64>>,
    ) -> PyResult<PyBearings<'py>> {
        unproject_rows(&self.inner, py, pixels)
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            RuntimeCamera::Pinhole(camera) => format!(
                "Camera.pinhole(fx={}, fy={}, cx={}, cy={}, k1={}, k2={}, p1={}, p2={})",
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.k1,
                camera.k2,
                camera.p1,
                camera.p2,
            ),
            RuntimeCamera::Fisheye(camera) => format!(
                "Camera.fisheye(fx={}, fy={}, cx={}, cy={}, k1={}, k2={}, k3={}, k4={})",
                camera.fx,
                camera.fy,
                camera.cx,
                camera.cy,
                camera.k1,
                camera.k2,
                camera.k3,
                camera.k4,
            ),
            RuntimeCamera::Fisheye624(camera) => format!(
                "<Camera Fisheye624: f={}, cx={}, cy={}, k={:?}, p={:?}, s={:?}>",
                camera.f, camera.cx, camera.cy, camera.k, camera.p, camera.s,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PyCamera, RuntimeCamera};
    use kornia_3d::camera::Fisheye624Camera;

    #[test]
    fn fisheye624_repr_is_descriptive_not_a_constructor_call() {
        let camera = PyCamera {
            inner: RuntimeCamera::Fisheye624(Fisheye624Camera {
                f: 1.0,
                cx: 2.0,
                cy: 3.0,
                k: [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                p: [7.0, 8.0],
                s: [9.0, 10.0, 11.0, 12.0],
            }),
        };

        assert_eq!(
            camera.__repr__(),
            "<Camera Fisheye624: f=1, cx=2, cy=3, k=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], p=[7.0, 8.0], s=[9.0, 10.0, 11.0, 12.0]>"
        );
    }
}
