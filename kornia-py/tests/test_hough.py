"""Tests for kornia_rs.imgproc.hough_lines."""

from __future__ import annotations

import math

import numpy as np
import pytest

import kornia_rs as K

DEG = math.pi / 180


def _edges(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w, 1), np.uint8)


def test_hough_lines_empty_map():
    lines, votes = K.imgproc.hough_lines(_edges(30, 40), 1.0, DEG, 0)
    assert lines.shape == (0, 2) and lines.dtype == np.float32
    assert votes.shape == (0,) and votes.dtype == np.uint32


def test_hough_lines_horizontal_and_vertical():
    img = _edges(48, 64)
    img[10, :] = 255
    img[:, 20] = 255
    lines, votes = K.imgproc.hough_lines(img, 1.0, DEG, 40)
    assert lines.shape == (2, 2) and votes.tolist() == [64, 48]
    assert lines[0, 0] == 10.0 and abs(lines[0, 1] - math.pi / 2) < 1e-6
    assert lines[1, 0] == 20.0 and lines[1, 1] == 0.0


def test_hough_lines_angle_range():
    img = _edges(48, 64)
    img[10, :] = 255
    img[:, 20] = 255
    lines, _ = K.imgproc.hough_lines(img, 1.0, DEG, 40, min_theta=math.pi / 4, max_theta=3 * math.pi / 4)
    assert lines.shape == (1, 2)
    assert abs(lines[0, 1] - math.pi / 2) < 1e-5


def test_hough_lines_host_image():
    arr = _edges(30, 40)
    arr[5, :] = 255
    expected = K.imgproc.hough_lines(arr, 1.0, DEG, 20)
    got = K.imgproc.hough_lines(K.image.Image(arr), 1.0, DEG, 20)
    np.testing.assert_array_equal(got[0], expected[0])
    np.testing.assert_array_equal(got[1], expected[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rho_step": 0.0},
        {"rho_step": -1.0},
        {"rho_step": math.nan},
        {"theta_step": 0.0},
        {"theta_step": math.inf},
        {"min_theta": 1.0, "max_theta": 0.5},
        {"min_theta": math.nan},
        {"min_theta": 1e300, "max_theta": 1e300},
    ],
)
def test_hough_lines_invalid_arguments(kwargs):
    args = {"rho_step": 1.0, "theta_step": DEG, "threshold": 0, **kwargs}
    with pytest.raises(ValueError):
        K.imgproc.hough_lines(_edges(8, 8), **args)


def test_hough_lines_grid_too_large():
    with pytest.raises(MemoryError, match="cannot be allocated"):
        K.imgproc.hough_lines(_edges(8, 8), 1e-30, DEG, 0)


def test_hough_lines_rejects_strided_view():
    with pytest.raises(ValueError, match="C-contiguous"):
        K.imgproc.hough_lines(_edges(8, 8)[:, ::2], 1.0, DEG, 0)


def test_hough_lines_rejects_non_uint8():
    with pytest.raises(TypeError, match="uint8"):
        K.imgproc.hough_lines(np.zeros((8, 8, 1), np.float32), 1.0, DEG, 0)


def test_hough_lines_rejects_2d_map():
    with pytest.raises(ValueError, match=r"\(H, W, 1\)"):
        K.imgproc.hough_lines(np.zeros((8, 8), np.uint8), 1.0, DEG, 0)


def test_hough_lines_matches_reference():
    cv2 = pytest.importorskip("cv2")
    if int(cv2.__version__.split(".")[0]) < 5:
        pytest.skip("needs a 5.x reference build")
    rng = np.random.default_rng(7)
    for case in range(24):
        h, w = (int(v) for v in rng.integers(16, 120, size=2))
        img = np.where(rng.random((h, w)) < 0.04, 255, 0).astype(np.uint8)
        img[int(rng.integers(0, h)), :] = 255
        rho_step = float(rng.choice([0.5, 1.0, 2.0]))
        theta_step = float(np.float32(rng.choice([DEG, 2 * DEG, 0.03])))
        thr = int(rng.integers(5, 30))
        ref = cv2.HoughLinesWithAccumulator(img, rho_step, theta_step, thr)
        ref = np.zeros((0, 3), np.float32) if ref is None else ref.reshape(-1, 3)
        lines, votes = K.imgproc.hough_lines(img[..., None], rho_step, theta_step, thr)
        np.testing.assert_array_equal(lines, ref[:, :2], err_msg=f"case {case}")
        np.testing.assert_array_equal(votes, ref[:, 2].astype(np.uint32), err_msg=f"case {case}")
