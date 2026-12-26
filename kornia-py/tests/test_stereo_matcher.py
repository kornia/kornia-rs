import numpy as np
import pytest

from kornia_rs import k3d


@pytest.mark.parametrize("width", [1, 13, 32, 65])
def test_geometry_and_ownership(width):
    matcher = k3d.StereoMatcher(400, 0.125)
    left = np.array([[120, 5], [50, 80], [40, 20]], np.float32)
    right = np.array([[35, 20], [100, 5]], np.float32)
    desc = np.zeros((3, width), np.uint8)
    matches = matcher.match(left, desc, right, desc[:2])
    assert isinstance(matches, k3d.StereoMatches)
    assert matches.right_idx.dtype == np.int32
    assert matches.depth.dtype == matches.u_right.dtype == np.float32
    np.testing.assert_array_equal(matches.right_idx, [1, -1, 0])
    np.testing.assert_array_equal(matches.u_right, [100, -1, 35])
    np.testing.assert_allclose(matches.depth, [400 * 0.125 / 20, -1, 400 * 0.125 / 5])
    again = matcher.match(left, desc, right, desc[:2])
    for name in ("right_idx", "u_right", "depth"):
        previous = getattr(matches, name)
        current = getattr(again, name)
        np.testing.assert_array_equal(previous, current)
        assert not np.shares_memory(previous, current)


def test_empty_views():
    matcher = k3d.StereoMatcher(100, 0.2)
    xy = np.ones((2, 2), np.float32)
    desc = np.zeros((2, 7), np.uint8)
    for n, m in ((0, 0), (0, 2), (2, 0)):
        result = matcher.match(xy[:n], desc[:n], xy[:m], desc[:m])
        for array in (result.u_right, result.depth, result.right_idx):
            np.testing.assert_array_equal(array, np.full(n, -1))


@pytest.mark.parametrize(
    ("kwargs", "index"),
    [
        ({}, 0),
        ({"max_hamming": 1}, -1),
        ({"row_band": 0}, -1),
        ({"min_disparity": 5}, 0),
        ({"min_disparity": 6}, -1),
        ({"max_disparity": 5}, -1),
    ],
)
def test_match_limits(kwargs, index):
    matcher = k3d.StereoMatcher(100, 0.2, **kwargs)
    left = np.array([[20, 10]], np.float32)
    right = np.array([[15, 11]], np.float32)
    result = matcher.match(left, np.array([[0]], np.uint8), right, np.array([[1]], np.uint8))
    np.testing.assert_array_equal(result.right_idx, [index])


def test_invalid_inputs():
    matcher = k3d.StereoMatcher(100, 0.2)
    xy = np.ones((3, 2), np.float32)
    desc = np.zeros((3, 8), np.uint8)
    for bad in (xy[:, :1], xy[::-1], xy.T.copy()):
        with pytest.raises(ValueError):
            matcher.match(bad, desc, xy, desc)
    for bad in (desc[:2], desc[:, ::2], desc[:, :0], desc[:, :4].copy(), desc[::-1]):
        with pytest.raises(ValueError):
            matcher.match(xy, desc, xy, bad)
    with pytest.raises(TypeError):
        matcher.match(xy.astype(np.float64), desc, xy, desc)
    with pytest.raises(TypeError):
        matcher.match(xy, desc, xy, desc.astype(np.int8))


@pytest.mark.parametrize("args", [(-1, -1), (0, 0.1), (100, np.inf)])
def test_invalid_geometry(args):
    with pytest.raises(ValueError):
        k3d.StereoMatcher(*args)


@pytest.mark.parametrize("kwargs", [{"row_band": -1}, {"max_disparity": 0}, {"min_disparity": np.nan}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        k3d.StereoMatcher(100, 0.2, **kwargs)


def test_best_descriptor_and_zero_disparity():
    xy = np.array([[10, 3]], np.float32)
    right = np.array([[8, 3], [10, 3]], np.float32)
    desc = np.array([[255], [0]], np.uint8)
    result = k3d.StereoMatcher(100, 0.2).match(xy, desc[1:], right, desc)
    np.testing.assert_array_equal(result.right_idx, [1])
    np.testing.assert_allclose(result.u_right, [9.99])
    np.testing.assert_allclose(result.depth, [100 * 0.2 / 0.01])
