import sys

import numpy as np
import pytest

from kornia_rs import k3d


def rectifier(**kwargs):
    camera = k3d.PinholeCamera(8, 8, 4, 3)
    args = dict(
        left_camera=camera,
        right_camera=camera,
        image_size=(9, 7),
        rotation=np.eye(3),
        translation=np.array([-0.125, 0.0, 0.0]),
    )
    return k3d.StereoRectifier(**(args | kwargs))


@pytest.mark.parametrize("axis", [0, 1])
def test_aligned_rig(axis):
    rig = rectifier(translation=-0.125 * np.eye(3)[axis])
    assert rig.baseline == pytest.approx(0.125)
    assert isinstance(rig.rectified_camera, k3d.PinholeCamera)
    points = np.array([[0.0, 0.0, 1.0], [1.0, 0.5, 4.0]])
    np.testing.assert_allclose(rig.rectified_camera.project(points), [[4, 3], [6, 4]])
    image = np.arange(63, dtype=np.uint8).reshape(7, 9)
    for rectify in (rig.rectify_left, rig.rectify_right):
        result = rectify(image)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, image)
        result.fill(0)
        np.testing.assert_array_equal(rectify(image), image)
        assert not np.shares_memory(result, image)


def test_independent_maps_and_distortion():
    # A horizontal intensity ramp encodes the source column at each pixel.
    image = np.tile(np.arange(9, dtype=np.uint8) * 24, (7, 1))
    left = k3d.PinholeCamera(8, 8, 3, 3, 0.5, 0.25, 0.1, 0.05)
    right = k3d.PinholeCamera(8, 8, 5, 3)
    rig = rectifier(left_camera=left, right_camera=right)
    rays = np.array([[0.375, 0.25, 1.0], [-0.375, -0.25, 1.0]])
    for camera, rectify in ((left, rig.rectify_left), (right, rig.rectify_right)):
        expected = camera.project(rays)[:, 0] * 24
        np.testing.assert_allclose(rectify(image)[[5, 1], [7, 1]], expected, atol=1)


@pytest.mark.parametrize("rotation", [np.eye(2), -np.eye(3), np.eye(3) * 2, np.full((3, 3), np.nan)])
def test_invalid_rotation(rotation):
    with pytest.raises(ValueError):
        rectifier(rotation=rotation)


@pytest.mark.parametrize("translation", [np.zeros(3), np.ones(2), np.array([1.0, np.inf, 0.0])])
def test_invalid_translation(translation):
    with pytest.raises(ValueError):
        rectifier(translation=translation)


@pytest.mark.parametrize("size", [(0, 7), (9, -1), (sys.maxsize, 1)])
def test_invalid_size(size):
    with pytest.raises(ValueError):
        rectifier(image_size=size)


@pytest.mark.skipif(sys.maxsize < 2**63 - 1, reason="requires a 64-bit address space")
def test_unallocatable_maps():
    # A single float32 plane fits the byte-count check but needs almost 8 EiB.
    with pytest.raises(MemoryError):
        rectifier(image_size=(sys.maxsize // 4, 1))


def test_invalid_images():
    rig = rectifier()
    for rectify in (rig.rectify_left, rig.rectify_right):
        with pytest.raises(ValueError):
            rectify(np.zeros((9, 7), dtype=np.uint8))
        with pytest.raises(TypeError):
            rectify(np.zeros((7, 9), dtype=np.float32))
        with pytest.raises(TypeError):
            rectify(np.zeros((7, 9, 3), dtype=np.uint8))


def test_left_to_right_pose():
    # A quarter turn splits into opposite 45-degree rectifying rotations.
    rig = rectifier(
        rotation=np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
        translation=np.array([-0.125, -0.125, 0.0]),
    )
    image = np.tile(np.arange(9, dtype=np.uint8) * 24, (7, 1))
    assert rig.rectify_left(image)[5, 4] == pytest.approx((4 + np.sqrt(2)) * 24, abs=1)
    assert rig.rectify_right(image)[5, 4] == pytest.approx((4 - np.sqrt(2)) * 24, abs=1)


def test_rejects_negative_focal_and_strided_image():
    with pytest.raises(ValueError):
        rectifier(right_camera=k3d.PinholeCamera(-8, 8, 4, 3))
    with pytest.raises(ValueError):
        rectifier().rectify_right(np.zeros((7, 18), dtype=np.uint8)[:, ::2])
