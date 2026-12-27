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
# 10k beams, some invalid. The angles are so small that every platform has sin(a) = a, cos(a) = 1.
RANGES = ((I * 37) % 401 / 8).astype(np.float32)
RANGES[::77] = np.inf
RANGES[::50] = np.nan
BEAMS = dict(angle_min=-(2.0**-30), angle_increment=2.0**-42, time_increment=2.0**-14)
LIMITS = dict(range_min=2.0, range_max=40.0)


def pose_at(t):
    """A turn about z by a rational quaternion: no trigonometry, so the same bits everywhere."""
    m = t / 4
    d = 1 + m * m
    return algebra.SE3F64.from_array([0, 0, 2 * m / d, (1 - m * m) / d, 2 * t, -t, t / 2])


def digest(array):
    return hashlib.sha256(array.astype(array.dtype.newbyteorder("<")).tobytes()).hexdigest()[:16]


def digests(scan):
    return [digest(a) for a in (scan.points, scan.times, scan.intensities)]


# The digests are of the results of `kornia_3d::lidar` in Rust on the same scans and poses.
def test_deskew_matches_rust_bits():
    out = SCAN.deskew(0.5, pose_at)
    assert digest(out.points) == "94eba2016acbae50"
    np.testing.assert_array_equal(out.times, TIMES)
    np.testing.assert_array_equal(out.intensities, INTENSITIES)


def test_deskew_constant_velocity_matches_rust_bits():
    out = SCAN.deskew_constant_velocity(SHIFT, 1.0, 0.5, min_range=2.0, max_range=20.0)
    assert len(out) == 6391
    assert digests(out) == ["79744c9cd8c36903", "767f4536875f6cf0", "efedf7f822eed002"]


def test_deskew_first_per_voxel_matches_rust_bits():
    out = SCAN.deskew_first_per_voxel(SHIFT, 1.0, 0.5, 1.0, min_range=2.0, max_range=20.0)
    assert out.shape == (2860, 3)
    assert digest(out) == "22e360f1fff0eec2"


def test_transformed_matches_rust_bits():
    out = SCAN.transformed(pose_at(1.0))
    assert digest(out.points) == "37007e363be5d342"
    np.testing.assert_array_equal(out.times, TIMES)
    np.testing.assert_array_equal(out.intensities, INTENSITIES)


def test_merge_matches_rust_bits():
    empty = k3d.Scan(np.empty((0, 3)), np.empty(0))  # does not drop the others' intensities
    out = k3d.Scan.merge([(SCAN, pose_at(1.0)), (empty, SHIFT), (SCAN, pose_at(3.0))])
    assert len(out) == 20_000
    assert digests(out) == ["9952e7fbd67cfe16", "52fb2989a71c8031", "25b2a1a66fda9fd9"]


def test_laser_scan_matches_rust_bits():
    out = k3d.LaserScan(RANGES, INTENSITIES, **BEAMS, **LIMITS).to_scan()
    assert len(out) == 7358
    assert digests(out) == ["10e5c6f7b90718ae", "ed2d0264eae4a576", "eea43acf2a75aa90"]


def test_constant_velocity_matches_rust_bits():
    pose = k3d.constant_velocity(SHIFT, 0.25, 0.75)
    assert digest(np.array([pose(i / 1024).to_array() for i in range(1024)])) == "db82f50fd4ef9473"


def test_constant_velocity_turns_the_sensor():
    delta = pose_at(1.0)
    out = SCAN.deskew(0.25, k3d.constant_velocity(delta, 0.25, 0.75))
    expected = SCAN.deskew_constant_velocity(delta, 0.5, 0.25)
    np.testing.assert_allclose(out.points, expected.points, rtol=0, atol=1e-12)
    still = k3d.constant_velocity(delta, 0.75, 0.25)(1.0)
    np.testing.assert_array_equal(still.to_array(), algebra.SE3F64.identity().to_array())
    with pytest.raises(TypeError):
        k3d.constant_velocity(delta, 0.0, 1.0)()


def test_merge_without_all_intensities():
    bare = k3d.Scan(POINTS, TIMES)
    out = k3d.Scan.merge(((SCAN, SHIFT), (bare, SHIFT)))
    assert (len(out), out.intensities) == (20_000, None)
    assert len(k3d.Scan.merge([])) == 0
    for wrong in ([SCAN], [(SCAN, np.eye(4))]):
        with pytest.raises(TypeError):
            k3d.Scan.merge(wrong)


def test_to_pointcloud_is_a_writable_copy():
    cloud = SCAN.to_pointcloud()
    np.testing.assert_array_equal(cloud, POINTS)
    cloud[:] = 0
    np.testing.assert_array_equal(SCAN.points, POINTS)


def test_laser_scan_beam_directions():
    # Sine 0.6 and cosine 0.8 at the first beam, then quarter turns counter-clockwise.
    start, quarter = np.float32(math.atan2(0.6, 0.8)), np.float32(math.pi / 2)
    laser = k3d.LaserScan(
        np.array([5, 5, 5, 10], np.float32),
        angle_min=start,
        angle_increment=quarter,
        time_increment=0.25,
        **LIMITS,
    )
    out = laser.to_scan()
    expected = [[4, 3, 0], [-3, 4, 0], [-4, -3, 0], [6, -8, 0]]
    np.testing.assert_allclose(out.points, expected, rtol=0, atol=3e-6)
    np.testing.assert_array_equal(out.times, [0, 0.25, 0.5, 0.75])
    assert out.intensities is None


def test_laser_scan_accessors():
    laser = k3d.LaserScan(RANGES[::-1], INTENSITIES[::-1], **BEAMS, **LIMITS)
    np.testing.assert_array_equal(laser.ranges, RANGES[::-1])
    np.testing.assert_array_equal(laser.intensities, INTENSITIES[::-1])
    assert {name: getattr(laser, name) for name in {**BEAMS, **LIMITS}} == {**BEAMS, **LIMITS}
    view = laser.ranges
    assert view.base is laser and not view.flags.writeable
    for none in (None, np.empty(0, np.float32)):
        assert k3d.LaserScan(RANGES, none, **BEAMS, **LIMITS).intensities is None


@pytest.mark.parametrize("field", list(BEAMS))
def test_laser_scan_rejects_non_finite_steps(field):
    laser = k3d.LaserScan(RANGES, **{**BEAMS, field: np.nan}, **LIMITS)
    with pytest.raises(k3d.LidarError, match="time of point 0" if field[0] == "t" else field):
        laser.to_scan()


def test_laser_scan_rejects_bad_arrays():
    with pytest.raises(k3d.LidarError, match="intensities has 3 values for 10000 points"):
        k3d.LaserScan(RANGES, INTENSITIES[:3], **BEAMS, **LIMITS).to_scan()
    with pytest.raises(TypeError):
        k3d.LaserScan(RANGES.astype(np.float64), **BEAMS, **LIMITS)
    misaligned = np.frombuffer(bytes(9), np.uint8)[1:].view(np.float32)
    with pytest.raises(ValueError, match="ranges data pointer is not aligned"):
        k3d.LaserScan(misaligned, **BEAMS, **LIMITS)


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
