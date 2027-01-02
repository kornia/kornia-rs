//! Python algebra types. Sim3F32 maps a point p to s R p + t and uses
//! the same column-vector convention for its homogeneous matrix.

use kornia_3d::pose::Pose3d;
use kornia_algebra::{
    Mat3AF32, Mat3F32, Mat3F64, QuatF32, QuatF64, Sim3F32, Vec3AF32, Vec3F32, Vec3F64, SE3F64,
    SO3F64,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyUntypedArrayMethods, ToPyArray,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::pyutils::{
    mat3_cols_to_py, require_aligned, rows_to_numpy, unpack_mat3_cols, value_err,
};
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

/// Largest deviation from a rotation (or unit quaternion) that `SE3F64`, `QuatF32`, and `QuatF64` accept.
const ROTATION_TOLERANCE: f64 = 1e-6;

/// Immutable unit float32 quaternion stored in `[x, y, z, w]` order.
///
/// `from_numpy` and `as_numpy` use `[x, y, z, w]` order to match the Rust type.
/// Constructors reject non-finite inputs and inputs whose length differs from 1
/// by more than `1e-6`. Use `@` with a `QuatF32` to compose rotations or with a
/// `Vec3F32` to rotate a vector. Repeated `@` products can drift off unit length,
/// scaling `to_matrix()` and `q @ v` by `|q|²` and shifting `inverse()` (conjugate)
/// away from the true inverse.
#[pyclass(name = "QuatF32", module = "kornia_rs.algebra", frozen)]
pub struct PyQuatF32(QuatF32);

/// Immutable unit float64 quaternion stored in `[x, y, z, w]` order.
///
/// `from_numpy` and `as_numpy` use `[x, y, z, w]` order to match the Rust type.
/// Constructors reject non-finite inputs and inputs whose length differs from 1
/// by more than `1e-6`. Use `@` with a `QuatF64` to compose rotations or with a
/// `Vec3F64` to rotate a vector. Repeated `@` products can drift off unit length,
/// scaling `to_matrix()` and `q @ v` by `|q|²` and shifting `inverse()` (conjugate)
/// away from the true inverse.
#[pyclass(name = "QuatF64", module = "kornia_rs.algebra", frozen)]
pub struct PyQuatF64(QuatF64);

macro_rules! impl_quat {
    ($class:ident, $quat:ident, $vec_py:ident, $vec:ident, $mat_py:ident, $scalar:ty, $to_mat:expr) => {
        #[pymethods]
        impl $class {
            /// Returns:
            ///     The identity unit quaternion `[0, 0, 0, 1]` in `[x, y, z, w]` order.
            #[staticmethod]
            fn identity() -> Self {
                Self($quat::IDENTITY)
            }

            /// Build a unit quaternion from `(x, y, z, w)` components, keeping input bits verbatim.
            ///
            /// Raises:
            ///     ValueError: Any component is not finite, or `|q|` differs from 1 by more than `1e-6`.
            #[staticmethod]
            fn from_xyzw(x: $scalar, y: $scalar, z: $scalar, w: $scalar) -> PyResult<Self> {
                let xyzw = [x, y, z, w];
                let q = $quat::from_xyzw(x, y, z, w);
                if !xyzw.iter().all(|v| v.is_finite())
                    || (q.length() - 1.0).abs() > (ROTATION_TOLERANCE as $scalar)
                {
                    return Err(PyValueError::new_err(
                        "expected a finite unit quaternion within 1e-6 of unit length",
                    ));
                }
                Ok(Self(q))
            }

            /// Build a unit quaternion from `(w, x, y, z)` components, keeping input bits verbatim.
            ///
            /// Stored internally in `[x, y, z, w]` order, so `as_numpy()` returns `[x, y, z, w]`.
            ///
            /// Raises:
            ///     ValueError: Any component is not finite, or `|q|` differs from 1 by more than `1e-6`.
            #[staticmethod]
            fn from_wxyz(w: $scalar, x: $scalar, y: $scalar, z: $scalar) -> PyResult<Self> {
                Self::from_xyzw(x, y, z, w)
            }

            /// Copy a `(4,)` NumPy array in `[x, y, z, w]` order into a unit quaternion.
            ///
            /// Args:
            ///     values: A `(4,)` array in `[x, y, z, w]` order with matching dtype.
            ///         Aligned strided and read-only views are supported.
            ///
            /// Returns:
            ///     A new unit quaternion independent of the input array, keeping input bits verbatim.
            ///
            /// Raises:
            ///     TypeError: The array has the wrong dtype or is not one-dimensional.
            ///     ValueError: The shape differs from `(4,)`, the data pointer or byte
            ///         strides are misaligned, a mutable borrow is active, any entry is
            ///         not finite, or `|q|` differs from 1 by more than `1e-6`.
            #[staticmethod]
            fn from_numpy(values: Bound<'_, PyArray1<$scalar>>) -> PyResult<Self> {
                let s = values.shape();
                if s != [4] {
                    return Err(PyValueError::new_err(format!(
                        "expected (4,) {} array in [x, y, z, w] order, got ({},)",
                        values.dtype(),
                        s[0]
                    )));
                }
                require_aligned(&values, "quaternion")?;
                let readonly = values.try_readonly().map_err(value_err)?;
                let view = readonly.as_array();
                Self::from_xyzw(view[0], view[1], view[2], view[3])
            }

            /// Returns:
            ///     A new C-contiguous `(4,)` NumPy array in `[x, y, z, w]` order.
            fn as_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<$scalar>> {
                self.0.to_array().to_pyarray(py)
            }

            /// Returns:
            ///     The inverse unit quaternion (conjugate; see class note on `@` drift).
            fn inverse(&self) -> Self {
                Self(self.0.inverse())
            }

            /// Returns:
            ///     The equivalent 3×3 rotation matrix.
            fn to_matrix(&self) -> $mat_py {
                let to_mat: fn($quat) -> _ = $to_mat;
                $mat_py(to_mat(self.0))
            }

            /// Compose with another quaternion (`a @ b` applies `b` then `a`) or rotate a vector.
            fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
                if let Ok(quat) = other.cast::<Self>() {
                    return Ok(Py::new(py, Self(self.0 * quat.get().0))?.into_any());
                }
                if let Ok(vector) = other.cast::<$vec_py>() {
                    let v = &vector.get().0;
                    let rotated = self.0.mul_vec3([v.x, v.y, v.z]);
                    return Ok(Py::new(
                        py,
                        $vec_py($vec::new(rotated[0], rotated[1], rotated[2])),
                    )?
                    .into_any());
                }
                Ok(py.NotImplemented())
            }
        }
    };
}

impl_quat!(
    PyQuatF32,
    QuatF32,
    PyVec3F32,
    Vec3F32,
    PyMat3F32,
    f32,
    |q| Mat3F32::from_cols_array(&Mat3AF32::from_quat(q).to_cols_array())
);
impl_quat!(
    PyQuatF64,
    QuatF64,
    PyVec3F64,
    Vec3F64,
    PyMat3F64,
    f64,
    Mat3F64::from_quat
);

/// Immutable float64 three-dimensional rotation.
///
/// Use `@` with another `SO3F64` to compose rotations or with a `Vec3F64`
/// to rotate a vector.
#[pyclass(name = "SO3F64", module = "kornia_rs.algebra", frozen)]
pub struct PySO3F64(SO3F64);

#[pymethods]
impl PySO3F64 {
    /// Returns:
    ///     The identity rotation.
    #[staticmethod]
    fn identity() -> Self {
        Self(SO3F64::IDENTITY)
    }

    /// Build a rotation from a 3×3 float64 matrix.
    ///
    /// Args:
    ///     matrix: A (3, 3) float64 rotation matrix. Aligned strided and
    ///         read-only views are supported.
    ///
    /// Raises:
    ///     TypeError: The array has the wrong dtype or is not two-dimensional.
    ///     ValueError: The shape or alignment is wrong, or the matrix is not a
    ///         finite, proper rotation within 1e-6.
    #[staticmethod]
    fn from_matrix(matrix: Bound<'_, PyArray2<f64>>) -> PyResult<Self> {
        let rotation = Mat3F64::from_cols_array(&unpack_mat3_cols(&matrix)?);
        Ok(Self(
            SO3F64::try_from_matrix(&rotation, ROTATION_TOLERANCE).map_err(value_err)?,
        ))
    }

    /// Args:
    ///     quaternion: A `QuatF64` that may have norm drift from composition.
    ///
    /// Returns:
    ///     The rotation represented by the quaternion, normalized to unit length.
    ///
    /// Raises:
    ///     ValueError: The quaternion is zero or not finite.
    #[staticmethod]
    fn from_quaternion(quaternion: &PyQuatF64) -> PyResult<Self> {
        let q = quaternion.0;
        let length = q.length();
        if !q.is_finite() || !length.is_finite() || length == 0.0 {
            return Err(PyValueError::new_err(
                "expected a finite nonzero quaternion",
            ));
        }
        Ok(Self(SO3F64::from_quaternion(q.normalize())))
    }

    /// Build a rotation from an axis-angle vector in radians.
    ///
    /// Raises:
    ///     ValueError: A component is not finite, or the vector is too large
    ///         for its length and rotation to remain finite.
    #[staticmethod]
    fn exp(vector: &PyVec3F64) -> PyResult<Self> {
        let values = vector.0.to_array();
        if !values.iter().all(|value| value.is_finite()) {
            return Err(PyValueError::new_err("expected a finite axis-angle vector"));
        }
        let rotation = SO3F64::exp(vector.0);
        if !rotation.q.is_finite() || (rotation.q.length() - 1.0).abs() > ROTATION_TOLERANCE {
            return Err(PyValueError::new_err(
                "axis-angle vector is too large for a finite rotation",
            ));
        }
        Ok(Self(rotation))
    }

    /// Returns:
    ///     The shortest axis-angle vector in radians.
    fn log(&self) -> PyVec3F64 {
        PyVec3F64(self.0.log())
    }

    /// Returns:
    ///     A new C-contiguous (3, 3) float64 NumPy rotation matrix.
    fn matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_cols_to_py(py, self.0.matrix().to_cols_array())
    }

    /// Returns:
    ///     The inverse rotation.
    fn inverse(&self) -> Self {
        Self(self.0.inverse())
    }

    /// Compose with another rotation (`a @ b` applies `b` then `a`) or rotate a vector.
    fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(rotation) = other.cast::<Self>() {
            return Ok(Py::new(py, Self(self.0 * rotation.get().0))?.into_any());
        }
        if let Ok(vector) = other.cast::<PyVec3F64>() {
            return Ok(Py::new(py, PyVec3F64(self.0 * vector.get().0))?.into_any());
        }
        Ok(py.NotImplemented())
    }
}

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

/// A 3D similarity with positive uniform scale, stored in single precision.
///
/// For a point p, T @ p computes s R p + t. For two transforms, T @ U
/// applies U first. The result is a new object in either case.
///
/// Example:
///     >>> from kornia_rs import algebra as a
///     >>> t = a.Sim3F32.from_scale_rotation_translation(
///     ...     4.0, a.QuatF32.identity(), a.Vec3F32(1, 0, 0))
///     >>> (t @ a.Vec3F32(3, 0, 0)).x
///     13.0
#[pyclass(frozen, module = "kornia_rs.algebra", name = "Sim3F32")]
pub(crate) struct PySim3F32(Sim3F32);

impl TryFrom<Sim3F32> for PySim3F32 {
    type Error = PyErr;

    /// Check the stored scale and matrix, including any overflow in s R or t.
    fn try_from(pose: Sim3F32) -> PyResult<Self> {
        let scale = pose.scale();
        // RxSO3 recovers rotation by dividing its quaternion by sqrt(scale).
        // A subnormal squared norm can lose enough precision to distort that rotation.
        if scale >= f32::MIN_POSITIVE && scale.is_finite() && pose.matrix().is_finite() {
            Ok(Self(pose))
        } else {
            Err(value_err(
                "non-finite Sim3F32 result or stored scale below 2**-126",
            ))
        }
    }
}

impl PySim3F32 {
    /// Normalize before embedding the square root of the scale in the quaternion.
    fn from_parts(scale: f32, q: QuatF32, t: Vec3AF32) -> PyResult<Self> {
        if scale <= 0.0 || !scale.is_finite() {
            return Err(value_err("expected a positive, finite float32 scale"));
        }
        let norm = q.length();
        if norm == 0.0 || !norm.is_finite() {
            return Err(value_err("rotation must have finite, nonzero norm"));
        }
        if !t.to_array().into_iter().all(f32::is_finite) {
            return Err(value_err("expected a finite translation"));
        }
        Sim3F32::from_scale_rotation_translation(scale, q.normalize(), t).try_into()
    }

    /// Check the seven tangent coordinates in both directions.
    fn check_tangent(u: Vec3AF32, w: Vec3AF32, sigma: f32) -> PyResult<()> {
        if [u.x, u.y, u.z, w.x, w.y, w.z, sigma]
            .into_iter()
            .all(f32::is_finite)
        {
            Ok(())
        } else {
            Err(value_err("all seven Sim3F32 tangent values must be finite"))
        }
    }
}

#[pymethods]
impl PySim3F32 {
    /// Returns:
    ///     A unit-scale transform that leaves every point unchanged.
    #[staticmethod]
    fn identity() -> Self {
        Self(Sim3F32::IDENTITY)
    }

    /// Args:
    ///     scale: Uniform magnification stored as a positive, normal float32.
    ///     rotation: A QuatF32, normalized to remove length drift.
    ///     translation: A finite Vec3F32 added after scaling and rotation.
    ///
    /// Returns:
    ///     The similarity mapping p to scale * rotation(p) + translation.
    ///
    /// Raises:
    ///     ValueError: Invalid components, overflow or a stored scale below 2**-126.
    #[staticmethod]
    fn from_scale_rotation_translation(
        scale: f32,
        rotation: &PyQuatF32,
        translation: &PyVec3F32,
    ) -> PyResult<Self> {
        Self::from_parts(scale, rotation.0, translation.0.to_array().into())
    }

    /// Args:
    ///     matrix: An aligned (4, 4) float32 array with last row [0, 0, 0, 1].
    ///         Strided and read-only views are accepted.
    ///
    /// Returns:
    ///     A similarity whose upper-left block is a positive multiple of
    ///     a proper rotation, with tolerance 2e-6 after removing scale.
    ///
    /// Raises:
    ///     TypeError: Wrong dtype or number of dimensions.
    ///     ValueError: Invalid shape, alignment, borrow or similarity matrix,
    ///         or a stored scale below 2**-126.
    #[staticmethod]
    fn from_matrix(matrix: Bound<'_, PyArray2<f32>>) -> PyResult<Self> {
        // The normalized Gram matrix of 100,000 sampled transforms over
        // 24 orders of magnitude had maximum entry error below 1e-6.
        const ROTATION_ERROR: f64 = 2e-6;
        if matrix.shape() != [4, 4] {
            return Err(value_err(format!(
                "expected shape (4, 4), got {:?}",
                matrix.shape()
            )));
        }
        require_aligned(&matrix, "matrix")?;
        let borrow = matrix.try_readonly().map_err(value_err)?;
        let m = borrow.as_array();
        if !m.iter().all(|x| x.is_finite()) || !m.row(3).iter().copied().eq([0., 0., 0., 1.]) {
            return Err(value_err(
                "expected finite entries and last row [0, 0, 0, 1]",
            ));
        }

        let column = |j: usize| Vec3AF32::new(m[[0, j]], m[[1, j]], m[[2, j]]);
        let linear = Mat3F64::from(Mat3AF32::from_cols(column(0), column(1), column(2)));
        let scale = linear.determinant().cbrt();
        if scale <= 0.0 {
            return Err(value_err(
                "expected a positive determinant for the scaled rotation",
            ));
        }
        let rotation = SO3F64::try_from_matrix(&(linear * scale.recip()), ROTATION_ERROR)
            .map_err(value_err)?;
        let q = QuatF32::from_array(rotation.q.to_array().map(|v| v as f32));
        Self::from_parts(scale as f32, q, column(3))
    }

    /// Args:
    ///     upsilon: Three translation velocity components, before integration.
    ///     omega: Three rotation velocity components in radians.
    ///     sigma: Natural logarithm of the scale.
    ///
    /// Returns:
    ///     The exponential of these seven tangent coordinates in that order.
    ///
    /// Raises:
    ///     ValueError: Non-finite input or output, or stored scale below 2**-126.
    #[staticmethod]
    fn exp(upsilon: &PyVec3F32, omega: &PyVec3F32, sigma: f32) -> PyResult<Self> {
        let u = upsilon.0.to_array().into();
        let w = omega.0.to_array().into();
        Self::check_tangent(u, w, sigma)?;
        Sim3F32::exp(u, w, sigma).try_into()
    }

    /// Returns:
    ///     (upsilon, omega, sigma) for exp, with the translation velocity,
    ///     rotation velocity in radians and natural log of scale, in that order.
    ///
    /// Raises:
    ///     ValueError: A tangent component exceeds the finite float32 range.
    fn log(&self) -> PyResult<(PyVec3F32, PyVec3F32, f32)> {
        let (u, w, sigma) = self.0.log();
        Self::check_tangent(u, w, sigma)?;
        Ok((
            PyVec3F32(u.to_array().into()),
            PyVec3F32(w.to_array().into()),
            sigma,
        ))
    }

    /// Returns:
    ///     The uniform scale encoded by the transform.
    fn scale(&self) -> f32 {
        self.0.scale()
    }

    /// Returns:
    ///     An independent C-contiguous (4, 4) float32 matrix for column vectors.
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let rows = self.0.matrix().transpose().to_cols_array();
        rows_to_numpy(py, rows.into(), 4)
    }

    /// Returns:
    ///     The similarity that maps transformed points back to their input frame.
    ///
    /// Raises:
    ///     ValueError: Non-finite inverse or stored scale below 2**-126.
    fn inverse(&self) -> PyResult<Self> {
        self.0.inverse().try_into()
    }

    /// Args:
    ///     other: A Vec3F32 point or the Sim3F32 to apply first.
    ///
    /// Returns:
    ///     The transformed point or the composition, respectively.
    ///
    /// Raises:
    ///     ValueError: The result is non-finite or composition would saturate
    ///         the scale at the lower bound of 1e-6.
    fn __matmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(point) = other.cast::<PyVec3F32>() {
            let p = Vec3AF32::from(point.get().0.to_array());
            let result = (self.0 * p).to_array();
            if !result.into_iter().all(f32::is_finite) {
                return Err(value_err(
                    "point transformation produced non-finite coordinates",
                ));
            }
            return Ok(Py::new(py, PyVec3F32(result.into()))?.into_any());
        }
        let Ok(rhs) = other.cast::<Self>() else {
            return Ok(py.NotImplemented());
        };
        // RxSO3F32 clamps quaternion products below MIN_SCALE.
        const MIN_SCALE: f32 = 1e-6;
        let right = rhs.get().0;
        if self.scale() * right.scale() < MIN_SCALE {
            return Err(value_err("composition would saturate a scale below 1e-6"));
        }
        let composed = Self::try_from(self.0 * right)?;
        Ok(Py::new(py, composed)?.into_any())
    }
}
