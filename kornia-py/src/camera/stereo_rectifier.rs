//! CPU rectification of calibrated grayscale stereo pairs.

use crate::camera::PyPinholeCamera;
use crate::image::{image_err, numpy_as_image};
use crate::pyutils::{
    c_slice, checked_numel, require_c_contig_aligned, rows_to_numpy, unpack_mat3, value_err,
};
use kornia_3d::stereo::{CameraCalib, StereoError, StereoRectifier};
use kornia_algebra::Vec3F64;
use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::calibration::distortion::PolynomialDistortion;
use kornia_tensor::{allocator::TensorAllocatorError, TensorError};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// Convert the four distortion terms supported by the Python pinhole model.
fn calibration(camera: &PyPinholeCamera, size: ImageSize) -> PyResult<CameraCalib> {
    // PinholeCamera already validates all eight parameters for finiteness.
    let c = &camera.inner;
    if c.fx <= 0.0 || c.fy <= 0.0 {
        return Err(value_err("stereo focal lengths must be positive"));
    }
    Ok(CameraCalib {
        width: size.width,
        height: size.height,
        fx: c.fx,
        fy: c.fy,
        cx: c.cx,
        cy: c.cy,
        distortion: PolynomialDistortion {
            k1: c.k1,
            k2: c.k2,
            p1: c.p1,
            p2: c.p2,
            ..Default::default()
        },
    })
}

/// Build reusable CPU rectification maps for two grayscale cameras.
///
/// The pose maps left camera coordinates to right camera coordinates:
/// X_right = rotation @ X_left + translation. A horizontal baseline aligns
/// rows for stereo matching. A vertical baseline aligns columns instead.
///
/// Args:
///     left_camera: Left PinholeCamera with k1, k2, p1, p2 distortion.
///     right_camera: Right PinholeCamera with the same coefficient convention.
///     image_size: Common (width, height) in pixels.
///     rotation: Proper (3, 3) float64 rotation matrix.
///     translation: Contiguous (3,) float64 translation in metres.
///
/// Raises:
///     ValueError: Invalid calibration, size, rotation or degenerate baseline.
///     MemoryError: A rectification map could not be allocated.
#[pyclass(name = "StereoRectifier", module = "kornia_rs.k3d", frozen)]
pub struct PyStereoRectifier {
    inner: StereoRectifier,
    size: ImageSize,
}

#[pymethods]
impl PyStereoRectifier {
    #[new]
    fn new(
        py: Python<'_>,
        left_camera: &PyPinholeCamera,
        right_camera: &PyPinholeCamera,
        image_size: (isize, isize),
        rotation: &Bound<'_, PyArray2<f64>>,
        translation: &Bound<'_, PyArray1<f64>>,
    ) -> PyResult<Self> {
        const ROTATION_TOLERANCE: f64 = 1e-6;
        let (width, height) = image_size;
        if width <= 0 || height <= 0 {
            return Err(value_err("image_size must have positive width and height"));
        }
        let size = ImageSize {
            width: width as usize,
            height: height as usize,
        };
        checked_numel(&[size.height, size.width], size_of::<f32>()).map_err(value_err)?;
        let left = calibration(left_camera, size)?;
        let right = calibration(right_camera, size)?;
        let rotation = unpack_mat3(rotation)?;
        if !rotation.is_rotation(ROTATION_TOLERANCE) {
            return Err(value_err("rotation must be a finite proper rotation"));
        }
        let &[x, y, z] = c_slice(translation, "translation")? else {
            return Err(value_err("translation must have shape (3,)"));
        };
        let translation = Vec3F64::new(x, y, z);
        if !translation.length().is_finite() {
            return Err(value_err("translation must have finite length"));
        }
        let inner = py
            .detach(move || StereoRectifier::from_calib(&left, &right, rotation, translation))
            .map_err(|err| match err {
                StereoError::Image(
                    e @ ImageError::InvalidImageShape(TensorError::StorageError(
                        TensorAllocatorError::AllocationFailed(_),
                    )),
                ) => image_err(e),
                other => value_err(other),
            })?;
        Ok(Self { inner, size })
    }

    /// Distance between camera centres in metres.
    #[getter]
    fn baseline(&self) -> f64 {
        self.inner.baseline()
    }

    /// Shared PinholeCamera for the rectified images, with zero distortion.
    #[getter]
    fn rectified_camera(&self) -> PyPinholeCamera {
        PyPinholeCamera {
            inner: self.inner.rectified_camera(),
        }
    }

    /// Rectify the left C-contiguous (height, width) uint8 image into a new array.
    fn rectify_left<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyArray2<u8>>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.rectify(py, image, true)
    }

    /// Rectify the right C-contiguous (height, width) uint8 image into a new array.
    fn rectify_right<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyArray2<u8>>,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        self.rectify(py, image, false)
    }
}

impl PyStereoRectifier {
    /// Borrow the source for one remap and transfer the output buffer to Python.
    fn rectify<'py>(
        &self,
        py: Python<'py>,
        image: &Bound<'py, PyArray2<u8>>,
        left: bool,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let ImageSize { width, height } = self.size;
        if image.shape() != [height, width] {
            return Err(value_err(format!(
                "expected image shape ({height}, {width})"
            )));
        }
        require_c_contig_aligned(image, "image")?;
        let view = image.reshape([height, width, 1])?.unbind();
        // SAFETY: view keeps the contiguous source alive until src is dropped.
        // As for other borrowed arrays, callers must not resize or write during the call.
        let src = unsafe { numpy_as_image::<1>(py, &view)? };
        let mut dst = Image::from_size_val(self.size, 0).map_err(image_err)?;
        py.detach(|| {
            if left {
                self.inner.rectify_left(&src, &mut dst)
            } else {
                self.inner.rectify_right(&src, &mut dst)
            }
        })
        .map_err(value_err)?;
        rows_to_numpy(py, dst.into_vec(), width)
    }
}
