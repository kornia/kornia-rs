"""CPU contour extraction through the public Python binding."""

import numpy as np
import pytest

import kornia_rs as K


def nested_mask():
    """An outer ring, a hole and a single-pixel island."""
    mask = np.zeros((11, 11), np.uint8)
    mask[2:9, 2:9] = 7
    mask[4:7, 4:7] = 0
    mask[5, 5] = 128
    return mask


@pytest.mark.parametrize(
    "mode, links",
    [
        ("external", [[-1] * 4]),
        ("list", [[-1] * 4] * 3),
        ("ccomp", [[2, -1, 1, -1], [-1, -1, -1, 0], [-1, 0, -1, -1]]),
        ("tree", [[-1, -1, 1, -1], [-1, -1, 2, 0], [-1, -1, -1, 1]]),
    ],
)
@pytest.mark.parametrize("method, lengths", [("none", [24, 12, 1]), ("simple", [4, 8, 1])])
def test_nested_mask(mode, links, method, lengths):
    mask = nested_mask()
    contours, hierarchy = K.imgproc.find_contours(mask, mode=mode, method=method)
    assert isinstance(contours, list)
    assert hierarchy.dtype == np.int32
    np.testing.assert_array_equal(hierarchy, links)
    assert [c.shape for c in contours] == [(n, 2) for n in lengths[: len(links)]]
    assert all(c.dtype == np.int32 for c in contours)
    if mode != "external":
        np.testing.assert_array_equal(contours[2], [[5, 5]])
    np.testing.assert_array_equal(mask, nested_mask())


def test_layouts_and_xy_order():
    mask = np.zeros((4, 9), np.uint8)
    mask[1, 6] = 1
    for source in (mask, mask[..., None], K.image.Image(mask)):
        contours, hierarchy = K.imgproc.find_contours(source)
        np.testing.assert_array_equal(contours[0], [[6, 1]])
        np.testing.assert_array_equal(hierarchy, [[-1] * 4])


def test_empty_foreground():
    contours, hierarchy = K.imgproc.find_contours(np.zeros((5, 9), np.uint8))
    assert contours == []
    assert hierarchy.shape == (0, 4)
    assert hierarchy.dtype == np.int32


def test_results_survive_input_and_later_calls():
    contours, hierarchy = K.imgproc.find_contours(nested_mask())
    other, links = K.imgproc.find_contours(nested_mask())
    other[2].fill(-1)
    links.fill(-1)
    np.testing.assert_array_equal(contours[2], [[5, 5]])
    np.testing.assert_array_equal(hierarchy[:, 3], [-1, 0, 1])


@pytest.mark.parametrize("shape", [(5,), (3, 4, 2), (2, 3, 4, 1)])
def test_invalid_shape(shape):
    with pytest.raises(ValueError):
        K.imgproc.find_contours(np.zeros(shape, np.uint8))


def test_invalid_dtype():
    with pytest.raises(TypeError, match="uint8"):
        K.imgproc.find_contours(nested_mask().astype(np.float32))


def test_strided_masks():
    mask = nested_mask()
    for view in (mask[:, ::2], mask[::-1, :, None]):
        with pytest.raises(ValueError, match="C-contiguous"):
            K.imgproc.find_contours(view)


@pytest.mark.parametrize("key", ["mode", "method"])
def test_invalid_option(key):
    with pytest.raises(ValueError, match=key):
        K.imgproc.find_contours(nested_mask(), **{key: "invalid"})


def test_border_overflow():
    # 182² isolated single-pixel components exceed the signed 16-bit border limit.
    mask = np.zeros((364, 364), np.uint8)
    mask[::2, ::2] = 1
    with pytest.raises(OverflowError, match="too many borders"):
        K.imgproc.find_contours(mask, mode="tree")
