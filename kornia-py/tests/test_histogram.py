from __future__ import annotations
import kornia_rs as K

import numpy as np


def test_histogram():
    img = np.array([0, 2, 4, 128, 130, 132, 254, 255, 255], dtype=np.uint8).reshape(
        3, 3, 1
    )

    img_histogram: list[int] = K.imgproc.compute_histogram(img, num_bins=3)

    assert len(img_histogram) == 3
    assert img_histogram[0] == 3
    assert img_histogram[1] == 3
    assert img_histogram[2] == 3

def test_histogram_image():
    img_arr = np.array([0, 2, 4, 128, 130, 132, 254, 255, 255], dtype=np.uint8).reshape(
        3, 3, 1
    )
    img = K.image.Image(img_arr)
    img_histogram: list[int] = K.imgproc.compute_histogram(img, num_bins=3)

    assert len(img_histogram) == 3
    assert img_histogram[0] == 3
    assert img_histogram[1] == 3
    assert img_histogram[2] == 3


def test_equalize_hist_known_values():
    # Values from cv2.equalizeHist on the same input (the Rust tests hold the
    # byte parity on larger images).
    img = np.array([[10, 10, 20, 30], [30, 30, 200, 250]], dtype=np.uint8)[..., None]
    out = K.imgproc.equalize_hist(img)
    want = np.array([[0, 0, 42, 170], [170, 170, 212, 255]], dtype=np.uint8)[..., None]
    np.testing.assert_array_equal(out, want)
