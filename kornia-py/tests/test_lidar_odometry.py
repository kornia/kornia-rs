import math

import numpy as np
import pytest
from kornia_rs import algebra, k3d
from test_lidar import POINTS, SHIFT, digest, pose_at

IDENTITY = algebra.SE3F64.identity()


def room(s, z):
    """Points on the 4 walls of a 12 x 9 x 3 m room, at the fractions s along them and heights z."""
    x, y = -6 + 12 * s, -4.5 + 9 * s
    walls = [(x, -4.5), (x, 4.5), (-6.0, y), (6.0, y)]
    points = [np.stack(np.broadcast_arrays(*wall, z), axis=1) for wall in walls]
    return np.stack(points, axis=1).reshape(-1, 3)


ROOM = k3d.VoxelPointMap(0.5, 20)
ROOM.add_points(room(np.repeat(np.arange(120) / 120, 30), np.tile(np.arange(30) * 0.1, 120)))
# Seen from here, each point of the scan is a point of the map, so the exact pose has zero error.
TRUTH = pose_at(1 / 64)
_seen = ROOM.points()[::3]
SEEN = k3d.Scan(_seen, np.zeros(len(_seen))).transformed(TRUTH.inverse()).points


def align(params=None):
    return k3d.align_to_map(SEEN, ROOM, IDENTITY, 1.0, 0.3, params)


# The digests are of the results of `kornia_3d` in Rust on the same input. An alignment takes sines,
# whose last bits differ between platforms, so only its first step, at a given pose, has one.
def test_first_per_voxel_matches_rust_bits():
    out = k3d.first_per_voxel(POINTS, 1.5)
    assert out.shape == (1766, 3)
    assert digest(out) == "a3c17c1b840cf51c"
    strided = np.repeat(POINTS, 2, axis=0)[::2]
    np.testing.assert_array_equal(k3d.first_per_voxel(strided, 1.5), out)


def test_map_matches_rust_bits():
    grid = k3d.VoxelPointMap(2.0, 5)
    grid.add_points(POINTS)
    assert (grid.voxel_size, grid.num_points, grid.num_voxels) == (2.0, 4232, 1038)
    assert digest(grid.points()) == "b6f012bf8b174017"
    grid.remove_far([3.0, -2.0, 0.5], 15.0)
    assert (grid.num_points, grid.num_voxels) == (1535, 355)
    assert digest(grid.points()) == "486fac624893ba87"
    grid.clear()
    assert (grid.num_points, grid.num_voxels, grid.points().shape) == (0, 0, (0, 3))
    grid.add_points(POINTS)
    assert digest(grid.points()) == "b6f012bf8b174017"


@pytest.mark.parametrize("planar, info", [(False, "ff40a5e86f7ead05"), (True, "6d51cdf31ef83c4c")])
def test_first_step_matches_rust_bits(planar, info):
    out = align(k3d.MapIcpParams(max_iterations=1, planar=planar))
    assert (len(SEEN), out.iterations, out.num_correspondences) == (2450, 1, 2450)
    assert out.information.shape == (6, 6)
    assert digest(out.information) == info


@pytest.mark.parametrize("max_distance, pairs", [(1.0, 2450), (0.1, 1928), (0.03, 72)])
def test_max_distance_limits_the_pairs(max_distance, pairs):
    once = k3d.MapIcpParams(max_iterations=1)
    out = k3d.align_to_map(SEEN, ROOM, IDENTITY, max_distance, 0.3, once)
    assert out.num_correspondences == pairs


def test_align_finds_the_pose():
    out = align()
    assert out.iterations == 9  # as in Rust with its default parameters
    np.testing.assert_allclose(out.pose.to_array(), TRUTH.to_array(), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(out.information, out.information.T)
    assert np.linalg.eigvalsh(out.information).min() > 0


def test_planar_align_stays_in_the_plane():
    out = align(k3d.MapIcpParams(planar=True))
    expected = TRUTH.to_array()
    expected[6] = 0
    np.testing.assert_allclose(out.pose.to_array(), expected, rtol=0, atol=1e-9)
    unseen = [2, 3, 4]
    assert not out.pose.to_array()[[0, 1, 6]].any()
    assert not out.information[unseen].any() and not out.information[:, unseen].any()


def test_params():
    params = k3d.MapIcpParams()
    assert (params.max_iterations, params.convergence, params.planar) == (500, 1e-4, False)
    params = k3d.MapIcpParams(max_iterations=7, convergence=1.0, planar=True)
    assert (params.max_iterations, params.convergence, params.planar) == (7, 1.0, True)
    assert align(params).iterations == 1
    with pytest.raises(TypeError):
        k3d.MapIcpParams(7)


def test_align_without_pairs_keeps_the_pose():
    empty = np.empty((0, 3))
    for scan, grid in [(empty, ROOM), (SEEN, k3d.VoxelPointMap(1.0, 5)), (SEEN + 100, ROOM)]:
        out = k3d.align_to_map(scan, grid, SHIFT, 1.0, 0.3)
        assert (out.iterations, out.num_correspondences) == (0, 0)
        np.testing.assert_array_equal(out.pose.to_array(), SHIFT.to_array())


def test_adaptive_threshold():
    threshold = k3d.AdaptiveThreshold(2.0, 0.1, 100.0)
    assert threshold.threshold == 2.0
    threshold.update(algebra.SE3F64.from_array([0, 0, 0, 1, 0.1, 0, 0]))  # not above min_motion
    assert threshold.threshold == 2.0
    # A turn by an angle a moves a point at 100 m by 200 sin(a / 2), and sin(a / 2) is 0.28 here.
    threshold.update(algebra.SE3F64.from_array([0, 0, 0.28, 0.96, 0, 0.75, 0]))
    expected = math.sqrt((2.0**2 + (0.75 + 200 * 0.28) ** 2) / 2)
    assert threshold.threshold == pytest.approx(expected, rel=1e-12)


@pytest.mark.iterations(1)
def test_odometry_follows_the_sensor():
    step = algebra.SE3F64.from_array([0, 0, math.sin(0.01), math.cos(0.01), 0.1, 0.02, 0])
    moved = k3d.constant_velocity(step, 0.0, 1.0)
    rng = np.random.default_rng(0)
    points = room(rng.random(2000), 3 * rng.random(2000))
    world = k3d.Scan(points, np.arange(len(points)) % 11 / 10)

    def sweep(frame):
        """The room from a sensor that rests during frame 0 and moves by one step per frame after."""
        before_motion = -float(frame)  # the world frame is the sensor frame at rest
        return world.deskew(before_motion, lambda t: moved(max(frame - 1 + t, 0.0)).inverse())

    grid, threshold = k3d.VoxelPointMap(0.5, 20), k3d.AdaptiveThreshold(2.0, 0.1, 100.0)
    pose = delta = IDENTITY
    for frame in range(6):
        scan = sweep(frame)
        start, end = scan.time_span
        down = scan.deskew_first_per_voxel(delta, end - start, end, 0.25, max_range=100.0)
        source = k3d.first_per_voxel(down, 0.75)
        guess, sigma = pose @ delta, threshold.threshold
        last, pose = pose, k3d.align_to_map(source, grid, guess, 3 * sigma, sigma).pose
        threshold.update(guess.inverse() @ pose)
        rotation, translation = pose.matrix()[:3, :3], pose.matrix()[:3, 3]
        grid.add_points(down @ rotation.T + translation)
        grid.remove_far(translation, 100.0)
        delta = last.inverse() @ pose
    error = moved(5.0).inverse() @ pose
    assert np.linalg.norm(error.to_array()[4:]) < 0.02
    assert np.linalg.norm(error.to_array()[:3]) < 0.003


def test_results_are_copies():
    points, info = ROOM.points(), align().information
    points[:] = info[:] = 0
    assert ROOM.points().any() and align().information.any()


@pytest.mark.parametrize("kernel", [0.0, -1.0, np.nan, np.inf, 1e155, 1e-200])
def test_rejects_bad_kernel(kernel):
    with pytest.raises(ValueError, match="kernel must be positive and in range"):
        k3d.align_to_map(SEEN, ROOM, IDENTITY, 1.0, kernel)


@pytest.mark.parametrize("name", ["initial", "min_motion", "max_range"])
def test_rejects_bad_threshold(name):
    good = dict(initial=2.0, min_motion=0.0, max_range=100.0)
    k3d.AdaptiveThreshold(**good)
    for value in (-1.0, np.nan, np.inf) + (() if name == "min_motion" else (0.0,)):
        with pytest.raises(ValueError, match=f"{name} must be finite and"):
            k3d.AdaptiveThreshold(**{**good, name: value})


def test_rejects_bad_arguments():
    for voxel_size in (0.0, np.nan):
        with pytest.raises(ValueError, match="voxel size"):
            k3d.first_per_voxel(POINTS, voxel_size)
        with pytest.raises(ValueError, match="voxel size"):
            k3d.VoxelPointMap(voxel_size, 20)
    with pytest.raises(ValueError, match="max points per voxel"):
        k3d.VoxelPointMap(1.0, 0)
    flat = np.zeros((4, 2))
    with pytest.raises(ValueError, match=r"points must be \(N, 3\)"):
        k3d.first_per_voxel(flat, 1.0)
    with pytest.raises(ValueError, match=r"points must be \(N, 3\)"):
        k3d.VoxelPointMap(1.0, 20).add_points(flat)
    with pytest.raises(ValueError, match=r"scan must be \(N, 3\)"):
        k3d.align_to_map(flat, ROOM, IDENTITY, 1.0, 0.3)
    with pytest.raises(TypeError):
        k3d.align_to_map(SEEN, ROOM, np.eye(4), 1.0, 0.3)
