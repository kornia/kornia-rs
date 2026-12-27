import math

import numpy as np
import pytest
from kornia_rs import algebra, k3d
from test_lidar import digest

IDENTITY = algebra.SE3F64.identity()
CELL = 1 / 64
# The walls of an 8 x 6 m room, a point every 1/16 m, counter-clockwise. Exact in float64.
_x, _y = np.arange(128) / 16, np.arange(96) / 16
_walls = [(4.0, _y - 3), (4 - _x, 3.0), (-4.0, 3 - _y), (_x - 4, -3.0)]
ROOM = np.concatenate([np.stack(np.broadcast_arrays(*wall), axis=1) for wall in _walls])
GRID = k3d.LikelihoodGrid2d(ROOM, CELL, 3 * CELL, [0, 0])

DEFAULTS = dict(
    linear_window=0.15,
    angular_window=math.radians(20),
    coarse_angle_step=math.radians(2),
    fine_angle_step=math.radians(0.2),
    penalize=True,
    distance_variance=0.09,
    angle_variance=math.radians(20) ** 2,
    min_distance_penalty=0.5,
    min_angle_penalty=0.9,
    beam_count=None,
)


def planar(x, y, degrees=0.0):
    half = math.radians(degrees) / 2
    return algebra.SE3F64.from_array([0, 0, math.sin(half), math.cos(half), x, y, 0])


def seen_from(pose):
    matrix = pose.matrix()
    return (ROOM - matrix[:2, 3]) @ matrix[:2, :2]


# 7 and -5 cells and 4.4 degrees from the guess: more than one coarse step in each direction.
TRUTH = planar(7 * CELL, -5 * CELL, 4.4)
SCAN = seen_from(TRUTH)


def match(grid=GRID, scan=SCAN, guess=IDENTITY, **params):
    return k3d.correlative_match(grid, scan, guess, k3d.CorrelativeParams(**params))


def cells_and_yaw(result):
    """x and y in cells, and the yaw in degrees, rounded: sines differ between platforms."""
    qx, qy, qz, qw, x, y, z = result.pose.to_array()
    assert (qx, qy, z) == (0, 0, 0)
    return [round(v, 9) for v in (x / CELL, y / CELL, math.degrees(2 * math.atan2(qz, qw)))]


def values(result):
    return np.concatenate([result.pose.to_array(), [result.response], result.covariance.ravel()])


# The digests are of the results of `kornia_3d` in Rust on the same input. This match has the yaw 0,
# so that its bits do not depend on the sines of the platform.
def test_match_matches_rust_bits():
    scan = ROOM - np.array([3.375, -5.25]) * CELL
    out = match(scan=scan)
    assert cells_and_yaw(out) == [3, -5, 0]
    assert out.covariance.shape == (3, 3)
    assert digest(values(out)) == "7096aac8b955c434"
    strided = np.repeat(np.column_stack([scan, scan]), 2, axis=0)[::2, :2]
    again = k3d.correlative_match(GRID, strided, IDENTITY)  # with the default parameters
    np.testing.assert_array_equal(values(again), values(out))


@pytest.mark.parametrize(
    "viewpoint, count, bits",
    [([6.0, 0.5], 350, "4f58018a2323bf4e"), ([-5.0, 7.0], 222, "c0727fea15e8ffc0")],
)
def test_facing_points_matches_rust_bits(viewpoint, count, bits):
    out = k3d.facing_points(ROOM, viewpoint)
    assert out.shape == (count, 2)
    assert digest(out) == bits


def test_match_finds_the_pose():
    out = match()
    assert cells_and_yaw(out) == [7, -5, 4.4]
    # As in Rust, where a sum of sines and cosines gives the last bits.
    expected = [[6.0359e-4, -3.0103e-4, 0], [-3.0103e-4, 6.0751e-4, 0], [0, 0, 7.9193e-6]]
    np.testing.assert_allclose(out.covariance, expected, rtol=1e-4)
    # The guess moves the centre of the search.
    assert cells_and_yaw(match(guess=TRUTH)) == [7, -5, 4.4]


@pytest.mark.parametrize(
    "params, found",
    [
        # The coarse search reaches 3 cells, and the fine search goes one cell further.
        (dict(linear_window=0.04), [4, -4, 4.4]),
        # One coarse step of 2 or 4 degrees, then the fine search covers half a step more.
        (dict(angular_window=math.radians(2.5)), [7, -3, 3.0]),
        (dict(angular_window=math.radians(2.5), coarse_angle_step=math.radians(4)), [7, -5, 4.4]),
        (dict(fine_angle_step=math.radians(1)), [7, -4, 4.0]),
    ],
)
def test_windows_limit_the_search(params, found):
    assert cells_and_yaw(match(**params)) == found


@pytest.mark.parametrize(
    "params",
    [
        dict(),
        dict(distance_variance=0.01),
        dict(angle_variance=1e-3),
        dict(distance_variance=0.01, min_distance_penalty=0.995),
        dict(angle_variance=1e-3, min_angle_penalty=0.995),
        dict(penalize=False),
        dict(beam_count=2 * len(SCAN)),
    ],
)
def test_response(params):
    out = match(**params)
    assert cells_and_yaw(out) == [7, -5, 4.4]
    p = {**DEFAULTS, **params}
    # Each point meets a full cell. The fine search went one cell in x and y, and 0.4 degrees.
    distance = max(1 - 0.2 * 2 * CELL**2 / p["distance_variance"], p["min_distance_penalty"])
    angle = max(1 - 0.2 * math.radians(0.4) ** 2 / p["angle_variance"], p["min_angle_penalty"])
    expected = distance * angle if p["penalize"] else 1.0
    expected *= len(SCAN) / (p["beam_count"] or len(SCAN))
    assert out.response == pytest.approx(expected, rel=1e-12)


def test_params():
    params = k3d.CorrelativeParams()
    assert params.beam_count is None
    numbers = {name: value for name, value in DEFAULTS.items() if value is not None}
    assert {name: getattr(params, name) for name in numbers} == pytest.approx(numbers, rel=1e-15)
    others = {name: 0.25 + i / 64 for i, name in enumerate(DEFAULTS)}
    others.update(penalize=False, beam_count=7)
    params = k3d.CorrelativeParams(**others)
    assert {name: getattr(params, name) for name in others} == others
    with pytest.raises(TypeError):
        k3d.CorrelativeParams(0.15)


@pytest.mark.parametrize("resolution, sigma, cells", [(0.5, 1.5, 3), (0.5, 1.0, 2), (0.25, 1.0, 4)])
def test_grid_blurs_the_points(resolution, sigma, cells):
    """One point, 3 cells from the map point, and a fine search that comes 1 cell closer."""
    grid = k3d.LikelihoodGrid2d(np.zeros((1, 2)), resolution, sigma, [0, 0])
    scan = np.array([[3 * resolution, 0]])
    out = match(grid, scan, linear_window=0, angular_window=0, fine_angle_step=1, penalize=False)
    assert out.response == round(100 * math.exp(-(2**2) / (2 * cells**2))) / 100


def test_anchor_is_a_cell_centre():
    grid = k3d.LikelihoodGrid2d(ROOM, 0.5, 1.0, [0.125, 0.25])
    assert grid.snap([0.5, 1.1]) == (0.625, 1.25)
    assert grid.snap([-100.0, 0.0]) == (-99.875, 0.25)  # outside the grid
    match(grid, guess=planar(0.625, 1.25))
    with pytest.raises(k3d.CorrelativeError, match="the guess must lie on a cell centre"):
        match(grid)


def test_rebuild_is_a_new_grid():
    half, anchor = ROOM[:200], [CELL / 2, 0]
    expected = match(k3d.LikelihoodGrid2d(half, CELL, 3 * CELL, anchor), guess=planar(*anchor))
    assert not np.array_equal(values(match()), values(expected))
    grid = k3d.LikelihoodGrid2d(ROOM, CELL, 3 * CELL, [0, 0])
    grid.rebuild(half, anchor)
    np.testing.assert_array_equal(values(match(grid, guess=planar(*anchor))), values(expected))
    with pytest.raises(k3d.CorrelativeError, match="must be finite"):
        grid.rebuild(ROOM * np.nan, [0, 0])  # leaves the grid as it is
    np.testing.assert_array_equal(values(match(grid, guess=planar(*anchor))), values(expected))


def test_match_without_the_map():
    for grid, scan in [
        (k3d.LikelihoodGrid2d(np.empty((0, 2)), CELL, 3 * CELL, [0, 0]), SCAN),
        (GRID, SCAN + 100),
    ]:
        out = match(grid, scan)
        assert out.response == 0
        assert out.covariance[0, 0] == out.covariance[1, 1] == 500


def test_facing_points_drops_bad_points():
    bad = np.insert(ROOM, 50, [[np.nan, 0], [0, np.inf]], axis=0)
    seen = k3d.facing_points(ROOM, [0, 0])
    np.testing.assert_array_equal(k3d.facing_points(bad, [0, 0]), seen)
    np.testing.assert_array_equal(seen, ROOM[:-2])  # not the end of the scan
    assert k3d.facing_points(np.empty((0, 2)), [0, 0]).shape == (0, 2)


@pytest.mark.iterations(1)
def test_odometry_follows_the_sensor():
    """The loop of a 2D odometry: match, refine, and place a scan that is not added to the map."""
    grid, icp_map = None, k3d.VoxelPointMap(0.05, 20)
    planar_icp = k3d.MapIcpParams(planar=True)
    step = planar(0.13, 0.04, 3.0)
    truth = pose = IDENTITY
    worlds = []
    for frame in range(6):
        scan = seen_from(truth)
        if frame:
            guess = pose @ planar(0.1, 0.0, 1.0)
            view = guess.to_array()[4:6]
            points = np.concatenate([k3d.facing_points(world, view) for world in worlds])
            if grid is None:
                grid = k3d.LikelihoodGrid2d(points, 0.01, 0.03, view)
            else:
                grid.rebuild(points, view)
            out = match(grid, scan, guess, beam_count=len(ROOM))
            assert out.response > 0.8
            flat = np.column_stack([scan, np.zeros(len(scan))])
            pose = k3d.align_to_map(flat, icp_map, out.pose, 0.1, 0.05, planar_icp).pose
        matrix = pose.matrix()
        worlds.append(scan @ matrix[:2, :2].T + matrix[:2, 3])
        icp_map.add_points(np.column_stack([worlds[-1], np.zeros(len(scan))]))
        error = (truth.inverse() @ pose).to_array()
        assert np.abs(error).max() == pytest.approx(1, abs=1e-6)  # the real part
        assert np.hypot(*error[4:6]) < 0.005
        truth = truth @ step
    # The next scan is matched on the last grid, from the cell centre nearest to its guess.
    guess = pose.to_array() + [0, 0, 0, 0, 0.123, 0.021, 0]
    guess[4:6] = grid.snap(guess[4:6])
    out = match(grid, seen_from(truth), algebra.SE3F64.from_array(guess))
    assert np.abs((truth.inverse() @ out.pose).to_array()[4:6]).max() < 0.015


def test_covariance_is_a_copy():
    out = match()
    out.covariance[:] = 0
    assert out.covariance.any()


def test_rejects_bad_grids():
    good = dict(points=ROOM, resolution=CELL, sigma=3 * CELL, anchor=[0, 0])
    k3d.LikelihoodGrid2d(**good)
    for change, message in [
        (dict(resolution=0.0), "resolution must be finite and positive"),
        (dict(resolution=1e-5), "the grid would hold"),
        (dict(sigma=np.nan), "sigma must be finite and positive"),
        (dict(sigma=1e-200), "sigma is out of range"),
        (dict(resolution=5e153, sigma=1e154), "sigma is out of range"),
        (dict(points=ROOM + np.inf), "must be finite"),
        (dict(points=ROOM * 1e20), "cells from the origin"),
        (dict(anchor=[0, np.nan]), "must be finite"),
    ]:
        with pytest.raises(k3d.CorrelativeError, match=message):
            k3d.LikelihoodGrid2d(**{**good, **change})
    for point in ([np.nan, 0], [0, np.inf], [1.7e308, 0]):
        with pytest.raises(k3d.CorrelativeError, match="point must be finite and in range"):
            GRID.snap(point)


@pytest.mark.parametrize("name", [n for n in DEFAULTS if n not in ("penalize", "beam_count")])
def test_rejects_bad_params(name):
    for value in (-1.0, np.nan, np.inf):
        with pytest.raises(k3d.CorrelativeError, match=f"invalid correlative parameter: {name}"):
            k3d.CorrelativeParams(**{name: value})


def test_rejects_bad_matches():
    many = np.broadcast_to(np.zeros((1, 2)), (43_000_000, 2))
    for args, params, message in [
        ((GRID, np.empty((0, 2))), {}, "the scan has no points"),
        ((GRID, many), {}, "the scan has more than 42949672 points"),
        ((GRID, SCAN * np.nan), {}, "must be finite"),
        ((GRID, SCAN * 1e20), {}, "cells from the origin"),
        ((GRID, SCAN), dict(beam_count=len(SCAN) - 1), "beam_count"),
        ((GRID, SCAN), dict(linear_window=20.0), "linear_window"),
        ((GRID, SCAN), dict(linear_window=15.0), "too many candidates"),
        ((GRID, SCAN + 100), dict(fine_angle_step=1e200), "the result is not finite"),
    ]:
        with pytest.raises(k3d.CorrelativeError, match=message):
            match(*args, **params)
    assert issubclass(k3d.CorrelativeError, ValueError)


def test_rejects_bad_arguments():
    cloud = np.zeros((4, 3))
    with pytest.raises(ValueError, match=r"points must be \(N, 2\)"):
        k3d.LikelihoodGrid2d(cloud, CELL, 3 * CELL, [0, 0])
    with pytest.raises(ValueError, match=r"points must be \(N, 2\)"):
        k3d.LikelihoodGrid2d(ROOM, CELL, 3 * CELL, [0, 0]).rebuild(cloud, [0, 0])
    with pytest.raises(ValueError, match=r"scan must be \(N, 2\)"):
        match(scan=cloud)
    with pytest.raises(ValueError, match=r"points must be \(N, 2\)"):
        k3d.facing_points(cloud, [0, 0])
    with pytest.raises(ValueError, match="viewpoint must be finite"):
        k3d.facing_points(ROOM, [0, np.nan])
    with pytest.raises(TypeError):
        match(guess=np.eye(4))
