"""CPU tests of dilate / erode (the device path is in test_cuda_morphology.py)."""

import numpy as np
import pytest

from kornia_rs import imgproc


def _dot(h=7, w=9, y=3, x=4):
    a = np.zeros((h, w, 1), dtype=np.uint8)
    a[y, x, 0] = 200
    return a


def test_dilate_box_grows_a_dot_to_its_footprint():
    out = imgproc.dilate(_dot(), kernel="box", size=(5, 5))
    assert isinstance(out, np.ndarray)
    want = np.zeros((7, 9, 1), dtype=np.uint8)
    want[1:6, 2:7, 0] = 200
    np.testing.assert_array_equal(out, want)


def test_dilate_cross_keeps_the_corners_empty():
    out = imgproc.dilate(_dot(), kernel="cross", size=(3, 3))
    want = np.zeros((7, 9, 1), dtype=np.uint8)
    want[2:5, 4, 0] = 200
    want[3, 3:6, 0] = 200
    np.testing.assert_array_equal(out, want)


def test_erode_box_shrinks_a_block_to_its_core():
    a = np.zeros((7, 9, 1), dtype=np.uint8)
    a[1:6, 1:8, 0] = 90
    out = imgproc.erode(a, kernel="box", size=(3, 3))
    want = np.zeros((7, 9, 1), dtype=np.uint8)
    want[2:5, 2:7, 0] = 90
    np.testing.assert_array_equal(out, want)


def test_erode_keeps_shape_and_dtype():
    a = np.random.default_rng(3).integers(0, 256, size=(16, 16, 1), dtype=np.uint8)
    out = imgproc.erode(a, kernel="box", size=(3, 3))
    assert isinstance(out, np.ndarray)
    assert out.shape == a.shape
    assert out.dtype == np.uint8


def test_bad_kernel_and_border_raise():
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="kernel shape"):
        imgproc.dilate(a, kernel="hexagon")
    with pytest.raises(ValueError, match="border mode"):
        imgproc.dilate(a, border="void")
