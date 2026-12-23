import kornia_rs as K

import numpy as np
import pytest


def test_add_weighted():
    img1: np.ndarray = np.array([[[1, 2, 3]]], dtype=np.uint8)
    img2: np.ndarray = np.array([[[4, 5, 6]]], dtype=np.uint8)
    img_weighted: np.ndarray = K.imgproc.add_weighted(img1, 0.5, img2, 0.5, 0.0)
    assert img_weighted.shape == (1, 1, 3)
    assert np.allclose(img_weighted, np.array([[[2, 3, 4]]]))


@pytest.mark.parametrize("size", [(1, 1), (3, 5), (7, 33), (67, 101)])
@pytest.mark.parametrize("weights", [(0.3, 0.6, 1.7), (1.5, 1.5, 0.0), (1.0, -2.0, 0.25)])
def test_add_weighted_matches_numpy(size, weights):
    a, b = np.random.default_rng(0).integers(0, 256, (2, *size, 3), dtype=np.uint8)
    alpha, beta, gamma = map(np.float32, weights)
    total = a.astype(np.float32) * alpha + b.astype(np.float32) * beta + gamma
    want = np.clip(total, 0, 255).astype(np.uint8)  # saturates, then drops the fraction
    out = K.imgproc.add_weighted(a, weights[0], b, weights[1], weights[2])
    np.testing.assert_array_equal(out, want)


def test_add_weighted_rejects_different_sizes():
    a, b = np.zeros((3, 5, 3), np.uint8), np.zeros((5, 3, 3), np.uint8)
    with pytest.raises(ValueError, match="same size"):
        K.imgproc.add_weighted(a, 0.5, b, 0.5, 0.0)
