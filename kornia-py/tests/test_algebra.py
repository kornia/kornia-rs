import numpy as np
import pytest

import kornia_rs


@pytest.mark.parametrize(
    ("vector_type", "dtype"),
    [
        (kornia_rs.algebra.Vec3F32, np.float32),
        (kornia_rs.algebra.Vec3F64, np.float64),
    ],
)
def test_vec3_constructor(vector_type, dtype):
    vector = vector_type(1.0, 2.0, 3.0)

    assert vector.x == 1.0
    assert vector.y == 2.0
    assert vector.z == 3.0

    array = vector.as_numpy()

    assert array.shape == (3,)
    assert array.dtype == dtype
    np.testing.assert_array_equal(array, np.array([1.0, 2.0, 3.0], dtype=dtype))


@pytest.mark.parametrize(
    ("vector_type", "dtype"),
    [
        (kornia_rs.algebra.Vec3F32, np.float32),
        (kornia_rs.algebra.Vec3F64, np.float64),
    ],
)
def test_vec3_numpy_roundtrip(vector_type, dtype):
    array = np.array([1.5, -2.0, 4.25], dtype=dtype)

    vector = vector_type.from_numpy(array)
    result = vector.as_numpy()

    assert result.dtype == dtype
    np.testing.assert_array_equal(result, array)


@pytest.mark.parametrize(
    ("vector_type", "dtype"),
    [
        (kornia_rs.algebra.Vec3F32, np.float32),
        (kornia_rs.algebra.Vec3F64, np.float64),
    ],
)
def test_vec3_rejects_wrong_length(vector_type, dtype):
    array = np.array([1.0, 2.0], dtype=dtype)

    with pytest.raises(ValueError, match="expected an array with shape"):
        vector_type.from_numpy(array)


def test_vec3_f32_rejects_float64():
    array = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(TypeError):
        kornia_rs.algebra.Vec3F32.from_numpy(array)


def test_vec3_f64_rejects_float32():
    array = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    with pytest.raises(TypeError):
        kornia_rs.algebra.Vec3F64.from_numpy(array)


MAT3_CASES = [
    (kornia_rs.algebra.Mat3F32, np.float32),
    (kornia_rs.algebra.Mat3F64, np.float64),
]

MAT3_OPS_CASES = [
    (kornia_rs.algebra.Mat3F32, kornia_rs.algebra.Vec3F32, np.float32, 1e-5),
    (kornia_rs.algebra.Mat3F64, kornia_rs.algebra.Vec3F64, np.float64, 1e-12),
]


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
def test_mat3_identity(mat_type, dtype):
    result = mat_type.identity().as_numpy()
    assert result.shape == (3, 3)
    assert result.dtype == dtype
    assert result.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(result, np.eye(3, dtype=dtype))


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
@pytest.mark.parametrize("layout", ["C", "F", "T", "neg", "broadcast", "readonly"])
def test_mat3_numpy_roundtrip_non_symmetric(mat_type, dtype, layout):
    base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], dtype=dtype)
    if layout == "C":
        array = np.ascontiguousarray(base)
    elif layout == "F":
        array = np.asfortranarray(base)
    elif layout == "T":
        array = base.T
    elif layout == "neg":
        array = base[::-1, ::-1]
    elif layout == "broadcast":
        array = np.broadcast_to(base[0], (3, 3))
    else:
        array = base.copy()
        array.flags.writeable = False

    expected = array.copy()
    mat = mat_type.from_numpy(array)
    if array.flags.writeable:
        array[0, 0] = 99.0
    result = mat.as_numpy()
    result[0, 0] = -99.0
    result = mat.as_numpy()
    assert result.shape == (3, 3)
    assert result.dtype == dtype
    assert result.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
def test_mat3_rejects_unaligned_stride(mat_type, dtype):
    itemsize = np.dtype(dtype).itemsize
    row_stride = 3 * itemsize + 1
    buf = np.zeros(2 * row_stride + 3 * itemsize, dtype=np.uint8)
    strided = np.ndarray(
        shape=(3, 3), dtype=dtype, buffer=buf, strides=(row_stride, itemsize)
    )
    with pytest.raises(ValueError, match="byte strides not aligned"):
        mat_type.from_numpy(strided)


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (4, 4)])
def test_mat3_rejects_wrong_shape(mat_type, dtype, shape):
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        mat_type.from_numpy(np.zeros(shape, dtype=dtype))


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
def test_mat3_rejects_wrong_ndim(mat_type, dtype):
    with pytest.raises(TypeError):
        mat_type.from_numpy(np.zeros((9,), dtype=dtype))
    with pytest.raises(TypeError):
        mat_type.from_numpy(np.zeros((3, 3, 1), dtype=dtype))


def test_mat3_rejects_wrong_dtype():
    with pytest.raises(TypeError):
        kornia_rs.algebra.Mat3F32.from_numpy(np.eye(3, dtype=np.float64))
    with pytest.raises(TypeError):
        kornia_rs.algebra.Mat3F64.from_numpy(np.eye(3, dtype=np.float32))


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
def test_mat3_rejects_misaligned_buffer(mat_type, dtype):
    itemsize = np.dtype(dtype).itemsize
    buf = np.zeros(9 * itemsize + 1, dtype=np.uint8)
    misaligned = np.frombuffer(buf, dtype=dtype, count=9, offset=1).reshape(3, 3)
    with pytest.raises(ValueError, match="not aligned"):
        mat_type.from_numpy(misaligned)


@pytest.mark.parametrize(("mat_type", "_vec_type", "dtype", "tol"), MAT3_OPS_CASES)
def test_mat3_transpose_and_inverse(mat_type, _vec_type, dtype, tol):
    array = np.array([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [1.0, 0.0, 6.0]], dtype=dtype)
    mat = mat_type.from_numpy(array)
    np.testing.assert_array_equal(mat.transpose().as_numpy(), array.T)
    np.testing.assert_allclose(
        mat.inverse().as_numpy(), np.linalg.inv(array), rtol=tol, atol=tol
    )


@pytest.mark.parametrize(("mat_type", "dtype"), MAT3_CASES)
@pytest.mark.parametrize(
    "kind", ["singular", "zero", "nan", "inf", "neg_inf", "subnormal", "overflow"]
)
def test_mat3_inverse_rejects_non_invertible(mat_type, dtype, kind):
    if kind == "singular":
        arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=dtype)
    elif kind == "zero":
        arr = np.zeros((3, 3), dtype=dtype)
    elif kind == "subnormal":
        arr = np.eye(3, dtype=dtype) * np.finfo(dtype).smallest_subnormal
    elif kind == "overflow":
        # The cofactors are finite, but the determinant overflows to infinity.
        arr = np.eye(3, dtype=dtype) * dtype(1e13 if dtype == np.float32 else 1e110)
    else:
        val = {"nan": np.nan, "inf": np.inf, "neg_inf": -np.inf}[kind]
        arr = np.eye(3, dtype=dtype)
        arr[0, 0] = val
    with pytest.raises(ValueError, match="singular"):
        mat_type.from_numpy(arr).inverse()


@pytest.mark.parametrize(("mat_type", "vec_type", "dtype", "tol"), MAT3_OPS_CASES)
def test_mat3_matmul(mat_type, vec_type, dtype, tol):
    a_np = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]], dtype=dtype)
    b_np = np.array(
        [[0.5, -1.0, 2.0], [3.0, 1.5, -0.5], [-2.0, 0.25, 4.0]], dtype=dtype
    )
    v_np = np.array([1.5, -2.0, 0.75], dtype=dtype)
    a, b, v = (
        mat_type.from_numpy(a_np),
        mat_type.from_numpy(b_np),
        vec_type.from_numpy(v_np),
    )
    prod = a @ b
    vec = a @ v
    assert isinstance(prod, mat_type)
    assert isinstance(vec, vec_type)
    np.testing.assert_allclose(prod.as_numpy(), a_np @ b_np, rtol=tol, atol=tol)
    np.testing.assert_allclose(vec.as_numpy(), a_np @ v_np, rtol=tol, atol=tol)


def test_mat3_matmul_rejects_mismatched_types():
    m32, m64 = (
        kornia_rs.algebra.Mat3F32.identity(),
        kornia_rs.algebra.Mat3F64.identity(),
    )
    v32, v64 = (
        kornia_rs.algebra.Vec3F32(1.0, 2.0, 3.0),
        kornia_rs.algebra.Vec3F64(1.0, 2.0, 3.0),
    )
    for lhs, rhs in [(m32, m64), (m64, m32), (m32, v64), (m64, v32), (m64, 2.0)]:
        with pytest.raises(TypeError):
            _ = lhs @ rhs
    # Returning NotImplemented falls through to ndarray.__rmatmul__, which rejects a 0-D operand.
    with pytest.raises(ValueError):
        _ = m32 @ np.eye(3, dtype=np.float32)


# A rotation about z with sine 0.96 and cosine 0.28, and a translation.
SE3_VALUES = [0.0, 0.0, 0.6, 0.8, 1.0, -2.0, 1 / 3]
SE3_MATRIX = [[0.28, -0.96, 0, 1], [0.96, 0.28, 0, -2], [0, 0, 1, 1 / 3], [0, 0, 0, 1]]


def test_se3_array_roundtrip_keeps_every_bit():
    values = np.array(SE3_VALUES)
    values[3] += 1e-9  # renormalising would change it
    for source in (values, values.tolist()):
        array = kornia_rs.algebra.SE3F64.from_array(source).to_array()
        assert array.dtype == np.float64
        np.testing.assert_array_equal(array, values)


def test_se3_matrix():
    SE3F64 = kornia_rs.algebra.SE3F64
    np.testing.assert_array_equal(SE3F64.identity().matrix(), np.eye(4))
    matrix = SE3F64.from_array(SE3_VALUES).matrix()
    np.testing.assert_allclose(matrix, SE3_MATRIX, rtol=0, atol=1e-15)
    pose = SE3F64.from_matrix(np.array(SE3_MATRIX))
    np.testing.assert_allclose(pose.to_array(), SE3_VALUES, rtol=0, atol=1e-15)


@pytest.mark.parametrize("index, value", [(3, 0.9), (0, np.nan), (4, np.inf)])
def test_se3_from_array_rejects(index, value):
    values = list(SE3_VALUES)
    values[index] = value
    with pytest.raises(ValueError, match="unit quaternion"):
        kornia_rs.algebra.SE3F64.from_array(values)
    with pytest.raises(ValueError):
        kornia_rs.algebra.SE3F64.from_array(SE3_VALUES[:6])


@pytest.mark.parametrize("cell, value", [((0, 0), 0.3), ((2, 2), -1), ((3, 0), 1), ((0, 3), np.nan)])
def test_se3_from_matrix_rejects(cell, value):
    matrix = np.array(SE3_MATRIX)
    matrix[cell] = value
    with pytest.raises(ValueError):
        kornia_rs.algebra.SE3F64.from_matrix(matrix)


def test_se3_product_and_inverse():
    SE3F64 = kornia_rs.algebra.SE3F64
    a = SE3F64.from_array(SE3_VALUES)
    b = SE3F64.from_array([0.6, 0.0, 0.0, 0.8, 0.5, 0.25, -4.0])
    np.testing.assert_allclose((a @ b).matrix(), a.matrix() @ b.matrix(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(a.inverse().matrix(), np.linalg.inv(a.matrix()), rtol=0, atol=1e-14)
    for wrong in (2.0, kornia_rs.algebra.Vec3F64(1.0, 2.0, 3.0)):
        with pytest.raises(TypeError):
            a @ wrong


QUAT_CASES = [
    (kornia_rs.algebra.QuatF32, kornia_rs.algebra.Mat3F32, kornia_rs.algebra.Vec3F32, np.float32, 1e-5),
    (kornia_rs.algebra.QuatF64, kornia_rs.algebra.Mat3F64, kornia_rs.algebra.Vec3F64, np.float64, 1e-12),
]


def _distinct_unit_quat_xyzw(dtype):
    # All four entries differ (and y is negative) to catch any xyzw/wxyz swap.
    raw = np.array([0.2, -0.3, 0.4, 0.8426149773176359], dtype=dtype)
    return raw / np.linalg.norm(raw)


def _quat_xyzw_to_matrix(xyzw):
    x, y, z, w = xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=xyzw.dtype,
    )


@pytest.mark.parametrize(("quat_type", "_mat_type", "_vec_type", "dtype", "_tol"), QUAT_CASES)
def test_quat_identity(quat_type, _mat_type, _vec_type, dtype, _tol):
    arr = quat_type.identity().as_numpy()
    assert arr.shape == (4,) and arr.dtype == dtype and arr.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(arr, np.array([0.0, 0.0, 0.0, 1.0], dtype=dtype))
    np.testing.assert_array_equal(quat_type.identity().to_matrix().as_numpy(), np.eye(3, dtype=dtype))


@pytest.mark.parametrize(("quat_type", "_mat_type", "_vec_type", "dtype", "_tol"), QUAT_CASES)
@pytest.mark.parametrize("layout", ["C", "strided", "neg", "broadcast", "readonly"])
def test_quat_xyzw_wxyz_and_numpy_roundtrip(quat_type, _mat_type, _vec_type, dtype, _tol, layout):
    xyzw = _distinct_unit_quat_xyzw(dtype)
    xyzw[3] = dtype(xyzw[3] + dtype(5e-7))  # inside 1e-6: must keep every input bit verbatim
    x, y, z, w = (float(v) for v in xyzw)
    assert len({x, y, z, w}) == 4
    np.testing.assert_array_equal(quat_type.from_xyzw(x, y, z, w).as_numpy(), xyzw)
    np.testing.assert_array_equal(quat_type.from_wxyz(w, x, y, z).as_numpy(), xyzw)

    if layout == "C":
        view = np.ascontiguousarray(xyzw)
    elif layout == "strided":
        buf = np.zeros(8, dtype=dtype)
        buf[::2] = xyzw
        view = buf[::2]
    elif layout == "neg":
        # Double reverse preserves logical [x, y, z, w] order with a negative stride.
        view = xyzw[::-1].copy()[::-1]
    elif layout == "broadcast":
        view = np.broadcast_to(np.array([0.5], dtype=dtype), (4,))
    else:
        view = xyzw.copy()
        view.flags.writeable = False

    expected = view.copy()
    q = quat_type.from_numpy(view)
    if view.flags.writeable:
        view[0] = 99.0
    out = q.as_numpy()
    out[0] = -99.0
    out = q.as_numpy()
    assert out.shape == (4,) and out.dtype == dtype and out.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize(("quat_type", "mat_type", "vec_type", "dtype", "tol"), QUAT_CASES)
def test_quat_to_matrix_inverse_and_matmul(quat_type, mat_type, vec_type, dtype, tol):
    xyzw_a = _distinct_unit_quat_xyzw(dtype)
    raw_b = np.array([-0.5, 0.25, -0.1, 0.82], dtype=dtype)
    xyzw_b = raw_b / np.linalg.norm(raw_b)
    v_np = np.array([1.5, -2.0, 0.75], dtype=dtype)
    qa, qb, v = quat_type.from_numpy(xyzw_a), quat_type.from_numpy(xyzw_b), vec_type.from_numpy(v_np)

    mat_a = qa.to_matrix()
    expected_mat_a = _quat_xyzw_to_matrix(xyzw_a)
    assert isinstance(mat_a, mat_type)
    np.testing.assert_allclose(mat_a.as_numpy(), expected_mat_a, rtol=tol, atol=tol)

    inv_a = qa.inverse()
    assert isinstance(inv_a, quat_type)
    np.testing.assert_allclose(
        (qa @ inv_a).as_numpy(), np.array([0.0, 0.0, 0.0, 1.0], dtype=dtype), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(inv_a.to_matrix().as_numpy(), expected_mat_a.T, rtol=tol, atol=tol)

    prod, rotated = qa @ qb, qa @ v
    assert isinstance(prod, quat_type) and isinstance(rotated, vec_type)
    np.testing.assert_allclose(
        prod.to_matrix().as_numpy(), expected_mat_a @ _quat_xyzw_to_matrix(xyzw_b), rtol=tol, atol=tol
    )
    np.testing.assert_allclose(rotated.as_numpy(), expected_mat_a @ v_np, rtol=tol, atol=tol)


@pytest.mark.parametrize(("quat_type", "_mat_type", "_vec_type", "dtype", "_tol"), QUAT_CASES)
@pytest.mark.parametrize(
    "bad",
    [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [2.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0 + 2e-6],
        [0.0, 0.0, 0.0, 1.0 - 2e-6],
        [np.nan, 0.0, 0.0, 1.0],
        [np.inf, 0.0, 0.0, 0.0],
        [-np.inf, 0.0, 0.0, 0.0],
        [1e25, 0.0, 0.0, 0.0],
    ],
)
def test_quat_rejects_non_unit_and_non_finite(quat_type, _mat_type, _vec_type, dtype, _tol, bad):
    arr = np.array(bad, dtype=dtype)
    x, y, z, w = (float(v) for v in arr)
    for call in (
        lambda: quat_type.from_xyzw(x, y, z, w),
        lambda: quat_type.from_wxyz(w, x, y, z),
        lambda: quat_type.from_numpy(arr),
    ):
        with pytest.raises(ValueError, match="unit quaternion"):
            call()


@pytest.mark.parametrize(("quat_type", "_mat_type", "_vec_type", "dtype", "_tol"), QUAT_CASES)
def test_quat_from_numpy_rejects_bad_array(quat_type, _mat_type, _vec_type, dtype, _tol):
    for shape in [(3,), (5,), (0,)]:
        with pytest.raises(ValueError, match=r"\(4,\)"):
            quat_type.from_numpy(np.zeros(shape, dtype=dtype))
    for shape in [(2, 2), (4, 1)]:
        with pytest.raises(TypeError):
            quat_type.from_numpy(np.zeros(shape, dtype=dtype))

    itemsize = np.dtype(dtype).itemsize
    buf = np.zeros(4 * itemsize + 1, dtype=np.uint8)
    with pytest.raises(ValueError, match="not aligned"):
        quat_type.from_numpy(np.frombuffer(buf, dtype=dtype, count=4, offset=1))

    stride = itemsize + 1
    sbuf = np.zeros(3 * stride + itemsize, dtype=np.uint8)
    with pytest.raises(ValueError, match="byte strides not aligned"):
        quat_type.from_numpy(np.ndarray(shape=(4,), dtype=dtype, buffer=sbuf, strides=(stride,)))


def test_quat_rejects_mismatched_dtype_and_matmul():
    q32, q64 = kornia_rs.algebra.QuatF32.identity(), kornia_rs.algebra.QuatF64.identity()
    v32, v64 = kornia_rs.algebra.Vec3F32(1.0, 2.0, 3.0), kornia_rs.algebra.Vec3F64(1.0, 2.0, 3.0)
    with pytest.raises(TypeError):
        kornia_rs.algebra.QuatF32.from_numpy(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    with pytest.raises(TypeError):
        kornia_rs.algebra.QuatF64.from_numpy(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    for lhs, rhs in [(q32, q64), (q64, q32), (q32, v64), (q64, v32), (q64, 2.0)]:
        with pytest.raises(TypeError):
            _ = lhs @ rhs
    with pytest.raises(ValueError):
        _ = q32 @ np.array([1.0, 2.0, 3.0], dtype=np.float32)


def test_so3_identity_and_difficult_log_roundtrips():
    SO3F64 = kornia_rs.algebra.SO3F64
    Vec3F64 = kornia_rs.algebra.Vec3F64

    np.testing.assert_array_equal(SO3F64.identity().matrix(), np.eye(3))
    np.testing.assert_array_equal(SO3F64.identity().log().as_numpy(), np.zeros(3))

    for axis_angle in (
        [0.0, 0.0, 0.0],
        [0.3, -0.5, 0.8],
        [np.pi - 1e-8, 0.0, 0.0],
        [np.pi, 0.0, 0.0],
    ):
        rotation = SO3F64.exp(Vec3F64(*axis_angle))
        roundtrip = SO3F64.exp(rotation.log())
        np.testing.assert_allclose(
            roundtrip.matrix(),
            rotation.matrix(),
            rtol=0,
            atol=1e-12,
        )


def test_so3_matrix_quaternion_composition_and_vector():
    SO3F64 = kornia_rs.algebra.SO3F64
    Vec3F64 = kornia_rs.algebra.Vec3F64
    q_xyzw = _distinct_unit_quat_xyzw(np.float64)
    quaternion = kornia_rs.algebra.QuatF64.from_numpy(q_xyzw)
    a = SO3F64.from_quaternion(quaternion)
    a_mat = a.matrix()
    assert isinstance(a_mat, np.ndarray)
    assert a_mat.shape == (3, 3)
    assert a_mat.dtype == np.float64
    np.testing.assert_allclose(
        a_mat, quaternion.to_matrix().as_numpy(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        SO3F64.from_matrix(a.matrix()).matrix(),
        a_mat,
        rtol=0,
        atol=1e-12,
    )

    b = SO3F64.exp(Vec3F64(0.1, -0.2, 0.4))
    v = Vec3F64(1.5, -2.0, 0.75)
    assert isinstance(a @ b, SO3F64)
    assert isinstance(a @ v, Vec3F64)
    np.testing.assert_allclose(
        (a @ b).matrix(), a_mat @ b.matrix(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        (a @ v).as_numpy(), a_mat @ v.as_numpy(), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        (a @ a.inverse()).matrix(), np.eye(3), rtol=0, atol=1e-12
    )


def test_so3_from_quaternion_normalizes_accepted_drift():
    QuatF64 = kornia_rs.algebra.QuatF64
    SO3F64 = kornia_rs.algebra.SO3F64
    Vec3F64 = kornia_rs.algebra.Vec3F64

    q = QuatF64.from_xyzw(0.0, 0.0, 0.0, 1.0 + 5e-7)
    vector = Vec3F64(1.0, -2.0, 3.0)
    for candidate in (q, q @ q):
        rotated = SO3F64.from_quaternion(candidate) @ vector
        np.testing.assert_allclose(
            rotated.as_numpy(), vector.as_numpy(), rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([1.0, 1.0, -1.0]),
        np.diag([1.0, 1.0, 1.01]),
        np.diag([np.nan, 1.0, 1.0]),
        np.diag([np.inf, 1.0, 1.0]),
    ],
)
def test_so3_from_matrix_rejects_non_rotations(matrix):
    with pytest.raises(ValueError):
        kornia_rs.algebra.SO3F64.from_matrix(matrix)


def test_so3_rejects_bad_arrays_vectors_and_operands():
    SO3F64 = kornia_rs.algebra.SO3F64
    Vec3F64 = kornia_rs.algebra.Vec3F64
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        SO3F64.from_matrix(np.eye(4))
    with pytest.raises(TypeError):
        SO3F64.from_matrix(np.eye(3, dtype=np.float32))
    with pytest.raises(TypeError):
        SO3F64.from_quaternion(kornia_rs.algebra.QuatF32.identity())

    for vector in (
        Vec3F64(np.nan, 0.0, 0.0),
        Vec3F64(np.inf, 0.0, 0.0),
        Vec3F64(1e308, 0.0, 0.0),
    ):
        with pytest.raises(ValueError):
            SO3F64.exp(vector)
    for wrong in (
        2.0,
        kornia_rs.algebra.Vec3F32(1.0, 2.0, 3.0),
        kornia_rs.algebra.QuatF64.identity(),
    ):
        with pytest.raises(TypeError):
            _ = SO3F64.identity() @ wrong


def _similarity(scale, translation=(0, 0, 0), rotation=None):
    a = kornia_rs.algebra
    if rotation is None:
        rotation = a.QuatF32.identity()
    return a.Sim3F32.from_scale_rotation_translation(
        scale, rotation, a.Vec3F32(*translation)
    )


def test_sim3_identity_and_operator_dispatch():
    a = kornia_rs.algebra
    identity = a.Sim3F32.identity()
    assert identity.scale() == 1
    np.testing.assert_array_equal(identity.matrix(), np.eye(4))
    with pytest.raises(AttributeError):
        identity.scale = 2
    for wrong in (a.Vec3F64(1, 2, 3), a.QuatF32.identity(), 0.5):
        assert identity.__matmul__(wrong) is NotImplemented
        with pytest.raises(TypeError):
            _ = identity @ wrong


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e-3, 1, 1e3, 1e6, 1e12])
def test_sim3_matrix_layout_and_scale(scale):
    a = kornia_rs.algebra
    xyzw = _distinct_unit_quat_xyzw(np.float32)
    rotation = _quat_xyzw_to_matrix(xyzw)
    pose = _similarity(scale, (5, 2, -3), a.QuatF32.from_numpy(xyzw))
    matrix = pose.matrix()
    assert matrix.shape == (4, 4) and matrix.dtype == np.float32
    assert matrix.flags.c_contiguous
    view = np.empty((8, 8), dtype=np.float32)[::-2, 1::2]
    view[:] = matrix
    view.flags.writeable = False
    copies = [a.Sim3F32.from_matrix(m) for m in (matrix, view)]
    matrix.fill(0)
    for result in (pose, *copies):
        out = result.matrix()
        assert result.scale() == pytest.approx(scale, rel=2e-6, abs=0)
        np.testing.assert_allclose(out[:3, :3] / scale, rotation, atol=2e-6)
        np.testing.assert_array_equal(out[:, 3], [5, 2, -3, 1])
        np.testing.assert_array_equal(out[3], [0, 0, 0, 1])


def test_sim3_action_and_composition_apply_the_right_operand_first():
    a = kornia_rs.algebra
    first = _similarity(0.75, (1, 2, 3), a.QuatF32.from_xyzw(0.6, 0, 0, 0.8))
    last = _similarity(2, (-2, 4, 1), a.QuatF32.from_xyzw(0, -0.8, 0, 0.6))
    expected = last.matrix().astype(np.float64) @ first.matrix()
    combined = last @ first
    np.testing.assert_allclose(combined.matrix(), expected, atol=3e-6)
    np.testing.assert_allclose(
        combined.inverse().matrix(), np.linalg.inv(expected), atol=3e-6
    )
    point = combined @ a.Vec3F32(1, -3, 2)
    assert isinstance(point, a.Vec3F32)
    np.testing.assert_allclose(
        point.as_numpy(), (expected @ [1, -3, 2, 1])[:3], atol=4e-6
    )


@pytest.mark.parametrize("sigma", [-0.0009, 0.0, 0.0009, 0.0011])
def test_sim3_exp_integrates_rotation_and_scale_together(sigma):
    a = kornia_rs.algebra
    pose = a.Sim3F32.exp(a.Vec3F32(2, -1, 0.5), a.Vec3F32(0, 0, 1), sigma)
    # In the xy plane, integrate (2 - i) * exp((sigma + i) * t) from 0 to 1.
    rate = sigma + 1j
    xy = (2 - 1j) * np.expm1(rate) / rate
    z = 0.5 if sigma == 0 else 0.5 * np.expm1(sigma) / sigma
    np.testing.assert_allclose(pose.matrix()[:3, 3], [xy.real, xy.imag, z], atol=2e-7)


@pytest.mark.parametrize(
    ("omega", "sigma"),
    [((0, 0, 0), 0), ((-0.1, 0.6, 0.8), -0.35), ((0, np.pi - 1e-4, 0), 0.2)],
)
def test_sim3_log_order_and_principal_rotation(omega, sigma):
    a = kornia_rs.algebra
    velocity = a.Vec3F32(0.5, 1.25, -2)
    pose = a.Sim3F32.exp(velocity, a.Vec3F32(*omega), sigma)
    u, w, s = pose.log()
    assert (
        isinstance(u, a.Vec3F32) and isinstance(w, a.Vec3F32) and isinstance(s, float)
    )
    np.testing.assert_allclose(u.as_numpy(), velocity.as_numpy(), atol=2e-6)
    np.testing.assert_allclose(w.as_numpy(), omega, atol=2e-6)
    assert s == pytest.approx(sigma, abs=2e-6)
    np.testing.assert_allclose(
        a.Sim3F32.exp(*pose.log()).matrix(), pose.matrix(), atol=2e-6
    )


@pytest.mark.parametrize("scale", [1e15, 1e30, 1e37])
def test_sim3_large_scale_log_recovers_all_translation_components(scale):
    a = kornia_rs.algebra
    t = np.array([1, -2, 0.5])
    pose = _similarity(scale, t)
    expected = t * np.log(scale) / (scale - 1)
    np.testing.assert_allclose(pose.log()[0].as_numpy(), expected, rtol=1e-5, atol=0)
    q = a.QuatF32.from_numpy(_distinct_unit_quat_xyzw(np.float32))
    for transform in (pose, _similarity(scale, t, q)):
        rebuilt = a.Sim3F32.exp(*transform.log())
        np.testing.assert_allclose(rebuilt.matrix()[:3, 3], t, rtol=1e-5, atol=0)


def test_sim3_inverse_range_is_decided_after_rotation():
    q = kornia_rs.algebra.QuatF32.from_wxyz(np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8))
    pose = _similarity(1e-12, (4e26, 0, 0), q)
    inverse = pose.inverse().matrix()
    expected = np.linalg.inv(pose.matrix().astype(np.float64))
    np.testing.assert_allclose(inverse, expected, rtol=2e-6, atol=0)
    with pytest.raises(ValueError, match="non-finite"):
        _similarity(1e-12, (1e27, 0, 0)).inverse()


def test_sim3_normalizes_rotation_drift_before_applying_scale():
    a = kornia_rs.algebra
    q = a.QuatF32.from_xyzw(0, 0, 0, 1.0000008)
    for rotation in (q, q @ q):
        pose = _similarity(4, rotation=rotation)
        np.testing.assert_array_equal(
            (pose @ a.Vec3F32(1, 2, 3)).as_numpy(), [4, 8, 12]
        )
    with pytest.raises(TypeError):
        _similarity(1, rotation=a.QuatF64.identity())


@pytest.mark.parametrize(
    ("row", "col", "value"),
    [
        (0, 0, -1),
        (1, 1, 0),
        (0, 1, 1e-4),
        (2, 2, 1.01),
        (3, 0, 1e-12),
        (3, 3, 0),
        (2, 3, np.inf),
        (1, 2, np.nan),
    ],
)
def test_sim3_rejects_non_similarity(row, col, value):
    matrix = np.eye(4, dtype=np.float32)
    matrix[row, col] = value
    with pytest.raises(ValueError):
        kornia_rs.algebra.Sim3F32.from_matrix(matrix)


def test_sim3_matrix_requires_shape_dtype_and_alignment():
    read = kornia_rs.algebra.Sim3F32.from_matrix
    for wrong in (np.eye(4), np.zeros(16, dtype=np.float32)):
        with pytest.raises(TypeError):
            read(wrong)
    with pytest.raises(ValueError, match="shape"):
        read(np.ones((2, 8), dtype=np.float32))
    for offset, strides in [(1, (16, 4)), (0, (17, 4))]:
        with pytest.raises(ValueError, match="aligned"):
            read(np.ndarray((4, 4), np.float32, bytearray(80), offset, strides))


def test_sim3_rejects_subnormal_component_scale():
    # The squared quaternion components round independently at this scale.
    q = kornia_rs.algebra.QuatF32.from_xyzw(0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="scale"):
        _similarity(1e-44, rotation=q)


def test_sim3_rejects_subnormal_matrix_scale():
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] *= np.finfo(np.float32).tiny / 2
    with pytest.raises(ValueError, match="scale"):
        kornia_rs.algebra.Sim3F32.from_matrix(matrix)


def test_sim3_rejects_subnormal_exp_scale():
    a = kornia_rs.algebra
    with pytest.raises(ValueError, match="scale"):
        a.Sim3F32.exp(a.Vec3F32(0, 0, 0), a.Vec3F32(1, 1, 1), -100)


def test_sim3_rejects_subnormal_inverse_scale():
    large = _similarity(2.0**127)
    with pytest.raises(ValueError, match="scale"):
        large.inverse()


def test_sim3_smallest_normal_scale_preserves_rotation():
    q = kornia_rs.algebra.QuatF32.from_xyzw(0.5, 0.5, 0.5, 0.5)
    scale = np.finfo(np.float32).tiny
    pose = _similarity(scale, rotation=q)
    assert pose.scale() == scale
    np.testing.assert_array_equal(pose.matrix()[:3, :3] / scale, _quat_xyzw_to_matrix(q.as_numpy()))


def test_sim3_invalid_components_and_out_of_range_results():
    a = kornia_rs.algebra
    zero = a.Vec3F32(0, 0, 0)
    bad = a.Vec3F32(1, np.nan, np.inf)
    for scale in (0, -0.5, np.inf, np.nan):
        with pytest.raises(ValueError):
            _similarity(scale)
    with pytest.raises(ValueError):
        _similarity(1, bad.as_numpy())
    for args in (
        (bad, zero, 0),
        (zero, bad, 0),
        (zero, zero, np.nan),
        (zero, zero, 100),
        (zero, zero, -150),
        (zero, a.Vec3F32(1e30, 0, 0), 0),
    ):
        with pytest.raises(ValueError):
            a.Sim3F32.exp(*args)
    with pytest.raises(ValueError):
        _ = _similarity(1e30) @ a.Vec3F32(1e20, 0, 0)
    with pytest.raises(ValueError):
        _ = _similarity(1e30) @ _similarity(1e20)


@pytest.mark.parametrize("left,right", [(1e-4, 1e-4), (1e-3, 1e-4), (1e-2, 1e-5)])
def test_sim3_composition_reports_scale_saturation(left, right):
    with pytest.raises(ValueError, match="saturate"):
        _ = _similarity(left) @ _similarity(right)
    assert (_similarity(left) @ _similarity(1)).scale() == pytest.approx(left)
