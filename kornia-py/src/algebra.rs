use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F32, Mat3F64, Vec3F32, Vec3F64, SE3F64, SO3F64};
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, ToPyArray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::pyutils::{mat3_cols_to_py, unpack_mat3_cols, value_err};
use crate::tsdf::{pose_from_matrix, pose_to_numpy};

/// Python binding for `kornia_algebra::Vec3F32`.
#[pyclass(name = "Vec3F32", module = "kornia_rs.algebra", frozen)]
pub struct PyVec3F32(Vec3F32);

#[pymethods]
impl PyVec3F32 {
    #[new]
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self(Vec3F32::new(x, y, z))
    }

    #[staticmethod]
    fn from_numpy(values: PyReadonlyArray1<'_, f32>) -> PyResult<Self> {
        let values = values.as_array();

        if values.len() != 3 {
            return Err(PyValueError::new_err("expected an array with shape (3,)"));
        }

        Ok(Self(Vec3F32::new(values[0], values[1], values[2])))
    }

    #[getter]
    fn x(&self) -> f32 {
        self.0.x
    }

    #[getter]
    fn y(&self) -> f32 {
        self.0.y
    }

    #[getter]
    fn z(&self) -> f32 {
        self.0.z
    }

    fn as_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        [self.0.x, self.0.y, self.0.z].to_pyarray(py)
    }
}

/// Python binding for `kornia_algebra::Vec3F64`.
#[pyclass(name = "Vec3F64", module = "kornia_rs.algebra", frozen)]
pub struct PyVec3F64(Vec3F64);

#[pymethods]
impl PyVec3F64 {
    #[new]
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self(Vec3F64::new(x, y, z))
    }

    #[staticmethod]
    fn from_numpy(values: PyReadonlyArray1<'_, f64>) -> PyResult<Self> {
        let values = values.as_array();

        if values.len() != 3 {
            return Err(PyValueError::new_err("expected an array with shape (3,)"));
        }

        Ok(Self(Vec3F64::new(values[0], values[1], values[2])))
    }

    #[getter]
    fn x(&self) -> f64 {
        self.0.x
    }

    #[getter]
    fn y(&self) -> f64 {
        self.0.y
    }

    #[getter]
    fn z(&self) -> f64 {
        self.0.z
    }

    fn as_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        [self.0.x, self.0.y, self.0.z].to_pyarray(py)
    }
}

/// Immutable 3×3 float32 matrix.
///
/// Use `@` with a Mat3F32 for a matrix product or a Vec3F32 for a vector product.
#[pyclass(name = "Mat3F32", module = "kornia_rs.algebra", frozen)]
pub struct PyMat3F32(Mat3F32);

/// Immutable 3×3 float64 matrix.
///
/// Use `@` with a Mat3F64 for a matrix product or a Vec3F64 for a vector product.
#[pyclass(name = "Mat3F64", module = "kornia_rs.algebra", frozen)]
pub struct PyMat3F64(Mat3F64);

macro_rules! impl_mat3 {
    ($class:ident, $matrix:ident, $vector:ident, $scalar:ty) => {
        #[pymethods]
        impl $class {
            /// Returns:
            ///     The 3×3 identity matrix.
            #[staticmethod]
            fn identity() -> Self {
                Self($matrix::IDENTITY)
            }

            /// Copy a NumPy array into a matrix.
            ///
            /// Args:
            ///     values: A (3, 3) array with the matrix's dtype. Aligned strided
            ///         and read-only views are supported.
            ///
            /// Returns:
            ///     A new matrix independent of the input array.
            ///
            /// Raises:
            ///     TypeError: The array has the wrong dtype or is not two-dimensional.
            ///     ValueError: The shape differs from (3, 3), the data pointer or
            ///         byte strides are misaligned, or a mutable borrow is active.
            #[staticmethod]
            fn from_numpy(values: Bound<'_, PyArray2<$scalar>>) -> PyResult<Self> {
                Ok(Self($matrix::from_cols_array(&unpack_mat3_cols(&values)?)))
            }

            /// Returns:
            ///     A new C-contiguous (3, 3) NumPy array with the matrix's dtype.
            fn as_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<$scalar>> {
                mat3_cols_to_py(py, self.0.to_cols_array())
            }

            /// Returns:
            ///     A new matrix with rows and columns exchanged.
            fn transpose(&self) -> Self {
                Self(self.0.transpose())
            }

            /// Returns:
            ///     The inverse matrix.
            ///
            /// Raises:
            ///     ValueError: The matrix is singular, or its determinant or inverse
            ///         is not finite.
            ///
            /// Note:
            ///     Entries can underflow to zero for extremely scaled input.
            fn inverse(&self) -> PyResult<Self> {
                // `try_inverse` scales by 1/det, so an infinite determinant gives zeros.
                let inverse = self
                    .0
                    .try_inverse()
                    .filter(|_| self.0.determinant().is_finite())
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "matrix is singular, the inverse is non-finite, or an intermediate \
                             calculation overflowed or underflowed",
                        )
                    })?;
                Ok(Self(inverse.into()))
            }

            fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                if let Ok(matrix) = other.cast::<Self>() {
                    return Ok(Py::new(py, Self(self.0 * matrix.get().0))?.into_any());
                }
                if let Ok(vector) = other.cast::<$vector>() {
                    return Ok(Py::new(py, $vector(self.0 * vector.get().0))?.into_any());
                }
                Ok(py.NotImplemented())
            }
        }
    };
}

impl_mat3!(PyMat3F32, Mat3F32, PyVec3F32, f32);
impl_mat3!(PyMat3F64, Mat3F64, PyVec3F64, f64);

/// Largest deviation from a rotation (or unit quaternion) that `SE3F64` accepts.
const ROTATION_TOLERANCE: f64 = 1e-6;

/// Immutable float64 rigid transform: a unit quaternion and a translation.
///
/// to_array and from_array keep every bit. A matrix does not: a pose that goes through matrix and
/// from_matrix can differ in the last bits.
#[pyclass(name = "SE3F64", module = "kornia_rs.algebra", frozen)]
pub struct PySE3F64(pub(crate) SE3F64);

#[pymethods]
impl PySE3F64 {
    /// Returns:
    ///     The identity transform.
    #[staticmethod]
    fn identity() -> Self {
        Self(SE3F64::IDENTITY)
    }

    /// Args:
    ///     values: The 7 numbers [qx, qy, qz, qw, tx, ty, tz], kept as given.
    ///
    /// Raises:
    ///     ValueError: There are not 7 values, one is not finite, or the quaternion does not have
    ///         unit length within 1e-6.
    #[staticmethod]
    fn from_array(values: [f64; 7]) -> PyResult<Self> {
        let pose = SE3F64::from_array(values);
        let unit = (pose.r.q.length() - 1.0).abs() <= ROTATION_TOLERANCE;
        if !unit || !values.iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err(
                "expected a finite [qx, qy, qz, qw, tx, ty, tz] with a unit quaternion",
            ));
        }
        Ok(Self(pose))
    }

    /// Returns:
    ///     A new (7,) float64 array [qx, qy, qz, qw, tx, ty, tz].
    fn to_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0.to_array().to_pyarray(py)
    }

    /// Args:
    ///     matrix: C-contiguous (4, 4) float64 rigid transform with last row [0, 0, 0, 1].
    ///
    /// Raises:
    ///     ValueError: The shape or last row is wrong, a value is not finite, or the upper-left
    ///         block is not a rotation within 1e-6.
    #[staticmethod]
    fn from_matrix(matrix: Bound<'_, PyArray2<f64>>) -> PyResult<Self> {
        let pose = pose_from_matrix(&matrix, "matrix")?;
        if !pose.translation.to_array().iter().all(|v| v.is_finite()) {
            return Err(PyValueError::new_err("the translation is not finite"));
        }
        let rotation = SO3F64::try_from_matrix(&pose.rotation, ROTATION_TOLERANCE);
        Ok(Self(SE3F64::new(
            rotation.map_err(value_err)?,
            pose.translation,
        )))
    }

    /// Returns:
    ///     A new (4, 4) float64 homogeneous matrix.
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        pose_to_numpy(py, &Pose3d::new(self.0.r.matrix(), self.0.t))
    }

    /// Returns:
    ///     The inverse transform.
    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// a @ b applies b first, then a.
    fn __matmul__(&self, other: &Self) -> Self {
        Self(self.0 * other.0)
    }
}
