"""CPU Euclidean distances from kornia_rs.imgproc."""

import kornia_rs as K
import numpy as np
import pytest


def _brute_force(image):
    """Compare every pixel with every positive pixel in a small image."""
    foreground = np.argwhere(image > 0)
    if not len(foreground):
        return np.full(image.shape, 1e10, dtype=np.float32)
    pixels = np.indices(image.shape).transpose(1, 2, 0)
    delta = pixels[:, :, None, :] - foreground
    return np.sqrt((delta**2).sum(axis=-1).min(axis=-1)).astype(np.float32)


def test_distance_transform_values_and_ownership():
    image = np.array([[0, -1, np.nan], [0.25, 0, 0]], dtype=np.float32)
    before = image.copy()
    result = K.imgproc.distance_transform(image=image)
    assert result.shape == image.shape
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[1, np.sqrt(2), np.sqrt(5)], [0, 1, 2]])
    assert not np.shares_memory(result, image)
    other = K.imgproc.distance_transform(image)
    result.fill(7)
    np.testing.assert_array_equal(image, before)
    np.testing.assert_allclose(other, _brute_force(before))


@pytest.mark.parametrize("shape", [(1, 7), (5, 1), (3, 8), (7, 5)])
def test_distance_transform_random(shape):
    rng = np.random.default_rng(2088)
    for _ in range(4):
        image = rng.integers(-3, 3, size=shape).astype(np.float32)
        np.testing.assert_allclose(K.imgproc.distance_transform(image), _brute_force(image))


def test_distance_transform_strided():
    image = np.zeros((5, 8), dtype=np.float32)
    image[1, 2] = 1
    image[3, 6] = np.inf
    image[:, 1::2] = 2
    image.flags.writeable = False
    for view in (image[:, ::2], image[::-1, -2::-2], image.T):
        assert not view.flags.c_contiguous
        np.testing.assert_allclose(K.imgproc.distance_transform(view), _brute_force(view))


def test_distance_transform_no_foreground():
    image = np.array([[0, -1], [np.nan, -np.inf]], dtype=np.float32)
    np.testing.assert_array_equal(K.imgproc.distance_transform(image), np.full_like(image, 1e10))


@pytest.mark.parametrize("shape", [(0, 0), (3, 0), (0, 4)])
def test_distance_transform_empty(shape):
    result = K.imgproc.distance_transform(np.empty(shape, dtype=np.float32))
    assert result.shape == shape
    assert result.dtype == np.float32


@pytest.mark.parametrize("shape", [(), (4,), (2, 3, 1), (2, 3, 3)])
def test_distance_transform_wrong_rank(shape):
    with pytest.raises(TypeError):
        K.imgproc.distance_transform(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_, np.float64])
def test_distance_transform_wrong_dtype(dtype):
    with pytest.raises(TypeError):
        K.imgproc.distance_transform(np.zeros((2, 3), dtype=dtype))
