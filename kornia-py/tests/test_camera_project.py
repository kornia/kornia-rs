import numpy as np
import pytest

import kornia_rs as K

PINHOLE = dict(
    fx=458.654,
    fy=457.296,
    cx=367.215,
    cy=248.375,
    k1=-0.28340811,
    k2=0.07395907,
    p1=0.00019359,
    p2=1.76187114e-05,
)
FISHEYE = dict(fx=461.64, fy=459.72, cx=732.95, cy=720.54, k1=0.0344, k2=-0.0216, k3=0.0031, k4=-0.0005)

# Points in front of the camera, valid for every model.
POINTS = np.array([[0.4, -0.3, 1.5], [0.0, 0.0, 1.0], [-0.6, 0.35, 1.0], [1.0, 0.7, 3.0]])
# Wide-angle points that only the fisheye model can project.
FISHEYE_WIDE_POINTS = np.array([[3.0, 1.0, 0.5], [1.0, 0.5, -0.2]])

# id -> (factory, extra points valid for that model)
CAMERAS = {
    "pinhole": (lambda: K.k3d.PinholeCamera(**PINHOLE), None),
    "fisheye": (lambda: K.k3d.FisheyeCamera(**FISHEYE), FISHEYE_WIDE_POINTS),
    "runtime-pinhole": (lambda: K.k3d.Camera.pinhole(**PINHOLE), None),
    "runtime-fisheye": (lambda: K.k3d.Camera.fisheye(**FISHEYE), FISHEYE_WIDE_POINTS),
}


@pytest.fixture(params=CAMERAS, ids=list(CAMERAS))
def camera_case(request):
    factory, extra = CAMERAS[request.param]
    return factory(), extra


@pytest.fixture
def cam(camera_case):
    return camera_case[0]


@pytest.fixture
def valid_points(camera_case):
    _, extra = camera_case
    return POINTS if extra is None else np.vstack([POINTS, extra])


def _assert_jacobian_matches_finite_differences(cam, point: np.ndarray, atol_scale: float = 1e-5):
    _, jacobians = cam.project_with_jacobian(point[None])
    analytic = jacobians[0]
    h = 1e-6
    for col in range(3):
        delta = np.zeros(3)
        delta[col] = h
        plus = cam.project((point + delta)[None])[0]
        minus = cam.project((point - delta)[None])[0]
        numeric = (plus - minus) / (2.0 * h)
        tolerance = atol_scale * max(np.linalg.norm(analytic[:, col]), 1.0)
        np.testing.assert_allclose(analytic[:, col], numeric, atol=tolerance, rtol=0.0)


# --- project -----------------------------------------------------------------


def test_project_shape_dtype_and_center(cam):
    pixels = cam.project(np.array([[0.0, 0.0, 1.0], [0.2, -0.1, 2.0]]))

    assert pixels.shape == (2, 2)
    assert pixels.dtype == np.float64


def test_project_zero_distortion_center_projection():
    cam = K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)

    pixels = cam.project(np.array([[0.0, 0.0, 1.0]]))

    np.testing.assert_allclose(pixels[0], [320.0, 240.0], atol=1e-12, rtol=0.0)


def test_project_point_behind_camera_maps_to_nan(cam):
    pixels = cam.project(np.array([[0.1, -0.2, 1.0], [0.0, 0.0, -1.0]]))

    assert np.isfinite(pixels[0]).all()
    assert np.isnan(pixels[1]).all()


@pytest.mark.parametrize("parallel", [False, True])
def test_project_rejects_bad_arrays(cam, parallel):
    with pytest.raises(TypeError):
        cam.project(np.ones(3), parallel=parallel)
    with pytest.raises(TypeError):
        cam.project(np.ones((1, 3), dtype=np.float32), parallel=parallel)
    with pytest.raises(ValueError):
        cam.project(np.ones((1, 4)), parallel=parallel)


def test_parallel_is_keyword_only(cam):
    with pytest.raises(TypeError):
        cam.project(POINTS, True)


def test_project_parallel_matches_sequential(cam):
    indices = np.arange(4096, dtype=np.float64)
    points = np.empty((indices.size, 3))
    points[:, 0] = (indices % 29.0 - 14.0) * 0.01
    points[:, 1] = (indices % 23.0 - 11.0) * 0.01
    points[:, 2] = 1.0 + (indices % 7.0) * 0.1
    points[::127, 2] = -1.0

    np.testing.assert_allclose(
        cam.project(points, parallel=True), cam.project(points), rtol=0.0, atol=0.0, equal_nan=True
    )
    assert cam.project(np.empty((0, 3)), parallel=True).shape == (0, 2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_maps_to_nan(cam, bad):
    # One row per coordinate, with only that coordinate non-finite.
    points = np.array([[bad, 0.0, 1.0], [0.0, bad, 1.0], [0.0, 0.0, bad]])
    pixels = np.array([[bad, 240.0], [320.0, bad]])

    uv, jacobians = cam.project_with_jacobian(points)
    for out in (cam.project(points), cam.project(points, parallel=True), uv, jacobians):
        assert np.isnan(out).all()
    assert np.isnan(cam.unproject(pixels)).all()
    if hasattr(cam, "undistort"):
        assert np.isnan(cam.undistort(pixels)).all()


def test_methods_accept_aligned_strided_arrays(cam):
    points_strided = np.array([[0.2, -0.1, 2.0, 99.0], [-0.3, 0.25, 1.5, 99.0]])[:, :3]
    pixels_strided = np.array([[320.0, 240.0, 99.0], [410.0, 200.0, 99.0]])[:, :2]
    points = np.ascontiguousarray(points_strided)
    pixels = np.ascontiguousarray(pixels_strided)

    assert not points_strided.flags.c_contiguous
    assert not pixels_strided.flags.c_contiguous
    np.testing.assert_allclose(cam.project(points_strided), cam.project(points))
    np.testing.assert_allclose(cam.project(points_strided, parallel=True), cam.project(points))
    for strided, contiguous in zip(cam.project_with_jacobian(points_strided), cam.project_with_jacobian(points)):
        np.testing.assert_allclose(strided, contiguous)
    np.testing.assert_allclose(cam.unproject(pixels_strided), cam.unproject(pixels))
    if hasattr(cam, "undistort"):
        np.testing.assert_allclose(cam.undistort(pixels_strided), cam.undistort(pixels))


# --- project_with_jacobian ---------------------------------------------------


def test_project_with_jacobian_shape_dtype_and_invalid_rows(cam):
    pixels, jacobians = cam.project_with_jacobian(np.array([[0.1, -0.2, 1.0], [0.0, 0.0, -1.0]]))

    assert pixels.shape == (2, 2)
    assert jacobians.shape == (2, 2, 3)
    assert pixels.dtype == jacobians.dtype == np.float64
    assert np.isfinite(pixels[0]).all()
    assert np.isfinite(jacobians[0]).all()
    assert np.isnan(pixels[1]).all()
    assert np.isnan(jacobians[1]).all()


def test_project_with_jacobian_matches_finite_differences(camera_case):
    cam, extra = camera_case
    points = POINTS[:3] if extra is None else np.vstack([POINTS[:3], extra])
    for point in points:
        _assert_jacobian_matches_finite_differences(cam, point)


# --- unproject ---------------------------------------------------------------


def test_unproject_shape_dtype_and_unit_norm(cam):
    rays = cam.unproject(np.array([[320.0, 240.0], [410.0, 200.0], [500.0, 120.0]]))

    assert rays.shape == (3, 3)
    assert rays.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-12, rtol=0.0)


def test_unproject_center_is_optical_axis():
    cam = K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)

    rays = cam.unproject(np.array([[320.0, 240.0]]))

    np.testing.assert_allclose(rays[0], [0.0, 0.0, 1.0], atol=1e-12, rtol=0.0)


def test_unproject_rejects_wrong_column_count(cam):
    with pytest.raises(ValueError):
        cam.unproject(np.array([[0.0, 1.0, 2.0]]))
    with pytest.raises(TypeError):
        cam.unproject(np.ones((1, 2, 1)))


def test_project_unproject_roundtrip_bearing(valid_points, cam):
    rays = cam.unproject(cam.project(valid_points))
    target = valid_points / np.linalg.norm(valid_points, axis=1, keepdims=True)

    np.testing.assert_allclose(rays, target, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(
    "cam, good, bad",
    [
        (
            K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=376.0, cy=240.0, k1=-0.28),
            [400.0, 250.0],
            [0.0, 0.0],
        ),
        (K.k3d.FisheyeCamera(**FISHEYE), [FISHEYE["cx"], FISHEYE["cy"]], [FISHEYE["cx"] + 10.0 * FISHEYE["fx"], FISHEYE["cy"]]),
    ],
    ids=["pinhole", "fisheye"],
)
def test_unproject_invalid_pixel_maps_to_nan(cam, good, bad):
    rays = cam.unproject(np.array([good, bad]))

    assert np.isfinite(rays[0]).all()
    assert np.isnan(rays[1]).all()


# --- pinhole-only: undistort and corner roundtrips ---------------------------

CORNERS = np.array([[0.0, 0.0], [751.0, 0.0], [0.0, 479.0], [751.0, 479.0]])


def test_pinhole_unproject_project_corner_roundtrip():
    cam = K.k3d.PinholeCamera(**PINHOLE)

    np.testing.assert_allclose(cam.project(cam.unproject(CORNERS)), CORNERS, atol=1e-6, rtol=0.0)


def test_pinhole_undistort_shape_dtype_and_identity_without_distortion():
    cam = K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    pixels = np.array([[320.0, 240.0], [200.0, 300.0], [500.0, 120.0]])

    undistorted = cam.undistort(pixels)

    assert undistorted.shape == (3, 2)
    assert undistorted.dtype == np.float64
    np.testing.assert_allclose(undistorted, pixels, atol=1e-12, rtol=0.0)


def test_pinhole_undistort_rejects_wrong_column_count():
    cam = K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0)

    with pytest.raises(ValueError):
        cam.undistort(np.array([[0.0, 1.0, 2.0]]))


def test_pinhole_undistort_invalid_pixel_maps_to_nan():
    cam = K.k3d.PinholeCamera(fx=500.0, fy=500.0, cx=376.0, cy=240.0, k1=-0.28)

    undistorted = cam.undistort(np.array([[400.0, 250.0], [0.0, 0.0]]))

    assert np.isfinite(undistorted[0]).all()
    assert np.isnan(undistorted[1]).all()


def test_pinhole_undistort_project_roundtrip_corner_pixels():
    cam = K.k3d.PinholeCamera(**PINHOLE)

    ideal = cam.undistort(CORNERS)
    rays = np.column_stack(
        [
            (ideal[:, 0] - PINHOLE["cx"]) / PINHOLE["fx"],
            (ideal[:, 1] - PINHOLE["cy"]) / PINHOLE["fy"],
            np.ones(len(ideal)),
        ]
    )

    np.testing.assert_allclose(cam.project(rays), CORNERS, atol=1e-6, rtol=0.0)


# --- constructors and runtime dispatch ---------------------------------------


def test_camera_constructors_reject_invalid_calibration_parameters():
    invalid_constructors = (
        lambda: K.k3d.PinholeCamera(fx=0.0, fy=500.0, cx=320.0, cy=240.0),
        lambda: K.k3d.FisheyeCamera(fx=500.0, fy=500.0, cx=320.0, cy=240.0, k4=np.inf),
        lambda: K.k3d.Camera.pinhole(fx=500.0, fy=500.0, cx=np.nan, cy=240.0),
        lambda: K.k3d.Camera.fisheye(fx=500.0, fy=0.0, cx=320.0, cy=240.0),
    )

    for construct in invalid_constructors:
        with pytest.raises(ValueError):
            construct()


@pytest.mark.parametrize(
    "concrete, runtime, pixels",
    [
        (
            lambda: K.k3d.PinholeCamera(**PINHOLE),
            lambda: K.k3d.Camera.pinhole(**PINHOLE),
            np.array([[0.0, 0.0], [751.0, 479.0]]),
        ),
        (
            lambda: K.k3d.FisheyeCamera(**FISHEYE),
            lambda: K.k3d.Camera.fisheye(**FISHEYE),
            np.array([[732.95, 720.54], [732.95 + 10.0 * 461.64, 720.54]]),
        ),
    ],
    ids=["pinhole", "fisheye"],
)
def test_runtime_camera_dispatch_matches_concrete_camera(concrete, runtime, pixels):
    concrete, runtime = concrete(), runtime()
    points = np.array([[0.4, -0.3, 1.5], [1.0, 0.5, -0.2]])

    np.testing.assert_allclose(runtime.project(points), concrete.project(points), equal_nan=True)
    for got, expected in zip(runtime.project_with_jacobian(points), concrete.project_with_jacobian(points)):
        np.testing.assert_allclose(got, expected, equal_nan=True)
    np.testing.assert_allclose(runtime.unproject(pixels), concrete.unproject(pixels), equal_nan=True)
