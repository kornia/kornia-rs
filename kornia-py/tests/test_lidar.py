import hashlib
import math

import numpy as np
import pytest

from kornia_rs import algebra, k3d

# Every value is exact in float64. 10k points span three parallel chunks.
I = np.arange(10_000)
POINTS = np.stack(
    [((I * 37) % 401 - 200) / 8, ((I * 91) % 307 - 153) / 8, ((I * 13) % 41 - 20) / 16], axis=1
)
TIMES = ((I * 7) % 1000) / 1024
INTENSITIES = (I % 256).astype(np.float32)
SCAN = k3d.Scan(POINTS, TIMES, INTENSITIES)
SHIFT = algebra.SE3F64.from_array([0, 0, 0, 1, 1.25, -0.5, 0.125])


def pose_at(t):
    """A turn about z by a rational quaternion: no trigonometry, so the same bits everywhere."""
    m = t / 4
    d = 1 + m * m
    return algebra.SE3F64.from_array([0, 0, 2 * m / d, (1 - m * m) / d, 2 * t, -t, t / 2])


def digest(array):
    return hashlib.sha256(array.astype(array.dtype.newbyteorder("<")).tobytes()).hexdigest()[:16]


# The digests are of the results of `kornia_3d::lidar::Scan` in Rust on the same scan and poses.
def test_deskew_matches_rust_bits():
    out = SCAN.deskew(0.5, pose_at)
    assert digest(out.points) == "94eba2016acbae50"
    np.testing.assert_array_equal(out.times, TIMES)
    np.testing.assert_array_equal(out.intensities, INTENSITIES)


def test_deskew_constant_velocity_matches_rust_bits():
    out = SCAN.deskew_constant_velocity(SHIFT, 1.0, 0.5, min_range=2.0, max_range=20.0)
    assert len(out) == 6391
    digests = [digest(a) for a in (out.points, out.times, out.intensities)]
    assert digests == ["79744c9cd8c36903", "767f4536875f6cf0", "efedf7f822eed002"]


def test_deskew_first_per_voxel_matches_rust_bits():
    out = SCAN.deskew_first_per_voxel(SHIFT, 1.0, 0.5, 1.0, min_range=2.0, max_range=20.0)
    assert out.shape == (2860, 3)
    assert digest(out) == "22e360f1fff0eec2"


def test_rotating_sensor_agrees_with_pose_callback():
    def screw(s):
        half = 0.15 * s
        return algebra.SE3F64.from_array([0, 0, math.sin(half), math.cos(half), 0, 0, 0.8 * s])

    out = SCAN.deskew_constant_velocity(screw(1.0), 2.0, 0.25)
    expected = SCAN.deskew(0.25, lambda t: screw(t / 2.0))
    assert len(out) == len(SCAN)  # the default range keeps every point
    np.testing.assert_allclose(out.points, expected.points, rtol=0, atol=1e-12)


def test_deskew_asks_for_each_time_once_in_order():
    seen = []

    def record(t):
        seen.append(t)
        return pose_at(t)

    SCAN.deskew(2.0, record)
    assert seen == [*np.unique(TIMES), 2.0]


def test_deskew_raises_callback_errors():
    with pytest.raises(ZeroDivisionError):
        SCAN.deskew(0.5, lambda t: 1 / 0)
    with pytest.raises(TypeError):
        SCAN.deskew(0.5, lambda t: np.eye(4))


def test_accessors_return_the_input():
    assert len(SCAN) == len(POINTS)
    np.testing.assert_array_equal(SCAN.points, POINTS)
    np.testing.assert_array_equal(SCAN.times, TIMES)
    np.testing.assert_array_equal(SCAN.intensities, INTENSITIES)
    assert (SCAN.points.dtype, SCAN.intensities.dtype) == (np.float64, np.float32)
    assert SCAN.time_span == (TIMES.min(), TIMES.max())


def test_empty_scan_without_intensities():
    scan = k3d.Scan(np.empty((0, 3)), np.empty(0))
    assert (len(scan), scan.time_span, scan.intensities) == (0, None, None)
    assert scan.points.shape == scan.deskew(0.0, pose_at).points.shape == (0, 3)
    assert scan.deskew_first_per_voxel(SHIFT, 1.0, 0.0, 1.0).shape == (0, 3)


def test_strided_input_is_copied():
    xyzt = np.column_stack([POINTS, TIMES])
    scan = k3d.Scan(xyzt[::-1, :3], xyzt[::-1, 3], INTENSITIES[::-1])
    xyzt[:] = 0
    np.testing.assert_array_equal(scan.points, POINTS[::-1])
    np.testing.assert_array_equal(scan.times, TIMES[::-1])
    np.testing.assert_array_equal(scan.intensities, INTENSITIES[::-1])


def test_views_share_the_scan_and_keep_it_alive():
    scan = k3d.Scan(POINTS, TIMES, INTENSITIES)
    views = (scan.points, scan.times, scan.intensities)
    for view, again in zip(views, (scan.points, scan.times, scan.intensities)):
        assert np.shares_memory(view, again)
        assert view.base is scan
        with pytest.raises(ValueError):
            view[0] = 1
        with pytest.raises(ValueError):
            view.flags.writeable = True
    del scan, view, again
    for view, expected in zip(views, (POINTS, TIMES, INTENSITIES)):
        np.testing.assert_array_equal(view, expected)


def test_lidar_errors():
    assert issubclass(k3d.LidarError, ValueError)
    with pytest.raises(k3d.LidarError, match="times has 2 values for 3 points"):
        k3d.Scan(np.zeros((3, 3)), np.zeros(2))
    with pytest.raises(k3d.LidarError, match="intensities has 4 values for 3 points"):
        k3d.Scan(np.zeros((3, 3)), np.zeros(3), np.zeros(4, np.float32))
    with pytest.raises(k3d.LidarError, match="time of point 1 is not finite"):
        k3d.Scan(np.zeros((3, 3)), np.array([0, np.nan, np.inf]))


def test_rejects_bad_arrays():
    misaligned = np.frombuffer(bytes(25), np.uint8)[1:].view(np.float64)
    with pytest.raises(ValueError, match=r"points must be \(N, 3\)"):
        k3d.Scan(np.zeros((3, 4)), np.zeros(3))
    with pytest.raises(ValueError, match="times data pointer is not aligned"):
        k3d.Scan(np.zeros((3, 3)), misaligned)
    with pytest.raises(TypeError):
        k3d.Scan(np.zeros((3, 3), np.float32), np.zeros(3))


@pytest.mark.parametrize("voxel_size", [0.0, -1.0, np.nan])
def test_rejects_bad_voxel_size(voxel_size):
    with pytest.raises(ValueError, match="voxel"):
        SCAN.deskew_first_per_voxel(SHIFT, 1.0, 0.5, voxel_size)
