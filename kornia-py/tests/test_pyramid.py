import pytest
import numpy as np
import kornia_rs
from kornia_rs.image import Image

def _get_cv2():
    return pytest.importorskip("cv2")

@pytest.fixture
def dummy_image():
    # 8x8 random u8 image with 3 channels
    np.random.seed(42)
    arr = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image(arr)

@pytest.fixture
def dummy_image_f32():
    # 8x8 random f32 image with 3 channels
    np.random.seed(42)
    arr = np.random.rand(8, 8, 3).astype(np.float32)
    return Image(arr)

def test_pyrdown_u8(dummy_image):
    cv2 = _get_cv2()
    out = kornia_rs.imgproc.pyrdown(dummy_image)
    assert out.dtype == np.uint8
    assert out.shape == (4, 4, 3)

    expected = cv2.pyrDown(dummy_image.numpy())
    assert np.allclose(out, expected)

@pytest.mark.xfail(
    strict=True,
    reason="pyrup_u8 differs from cv2.pyrUp at the right/bottom borders and in rounding (#1387)",
)
def test_pyrup_u8(dummy_image):
    cv2 = _get_cv2()
    out = kornia_rs.imgproc.pyrup(dummy_image)
    assert out.dtype == np.uint8
    assert out.shape == (16, 16, 3)

    expected = cv2.pyrUp(dummy_image.numpy())
    assert np.allclose(out, expected)

def test_pyrdown_f32(dummy_image_f32):
    cv2 = _get_cv2()
    out = kornia_rs.imgproc.pyrdown(dummy_image_f32)
    assert out.dtype == np.float32
    assert out.shape == (4, 4, 3)

    expected = cv2.pyrDown(dummy_image_f32.numpy())
    assert np.allclose(out, expected, atol=1e-5)

def test_pyrup_f32(dummy_image_f32):
    cv2 = _get_cv2()
    out = kornia_rs.imgproc.pyrup(dummy_image_f32)
    assert out.dtype == np.float32
    assert out.shape == (16, 16, 3)

    expected = cv2.pyrUp(dummy_image_f32.numpy())
    assert np.allclose(out, expected, atol=1e-5)

def test_build_pyramid(dummy_image):
    pyramid = kornia_rs.imgproc.build_pyramid(dummy_image, max_level=4)
    # 8x8 -> 4x4 -> 2x2 -> 1x1, stops at 1x1. Output length = 4.
    assert len(pyramid) == 4
    assert pyramid[0].shape == (8, 8, 3)
    assert pyramid[1].shape == (4, 4, 3)
    assert pyramid[2].shape == (2, 2, 3)
    assert pyramid[3].shape == (1, 1, 3)

    # check no aliasing
    assert pyramid[0] is not dummy_image

def test_pyramid_device(dummy_image):
    if not hasattr(dummy_image, "device"):
        pytest.skip("CUDA not enabled in this build")
    try:
        dev_img = dummy_image.to("cuda")
    except Exception:
        pytest.skip("CUDA device not available")

    out_down = kornia_rs.imgproc.pyrdown(dev_img)
    assert out_down.is_device()
    assert out_down.shape == (4, 4, 3)

    out_up = kornia_rs.imgproc.pyrup(dev_img)
    assert out_up.is_device()
    assert out_up.shape == (16, 16, 3)


# ----- known values (no external deps): cv2.pyrDown / cv2.pyrUp of OpenCV 5.1.0
# on the same inputs -----

_PYR_IN = ((np.arange(36).reshape(6, 6) * 29 + 5) % 256).astype(np.uint8)
# Its horizontal tap sums are not all multiples of 8, so the u8 table pins where
# the rounding happens (inside the image), not only the right/bottom border rule.
_PYRUP_IN = np.array([[0, 97, 202], [51, 150, 255], [23, 131, 226]], dtype=np.uint8)
_PYRDOWN_U8 = [[125, 122, 96], [119, 130, 134], [141, 142, 127]]
_PYRUP_U8 = [
    [37, 62, 111, 163, 202, 215],
    [50, 75, 124, 176, 215, 229],
    [66, 91, 141, 193, 232, 245],
    [63, 89, 140, 191, 228, 241],
    [53, 80, 132, 182, 218, 230],
    [50, 77, 129, 179, 214, 226],
]

_PYRUP_F32 = [
    [9.28125, 15.375, 27.796875, 40.6875, 50.53125, 53.8125],
    [12.5, 18.625, 31.09375, 44.0, 53.84375, 57.125],
    [16.5234375, 22.765625, 35.37109375, 48.21875, 57.9453125, 61.1875],
    [15.71875, 22.1875, 35.015625, 47.625, 57.0, 60.125],
    [13.3046875, 19.984375, 33.01171875, 45.375, 54.3984375, 57.40625],
    [12.5, 19.25, 32.34375, 44.625, 53.53125, 56.5],
]


def test_pyrdown_u8_known_values():
    out = kornia_rs.imgproc.pyrdown(Image(_PYR_IN[..., None])).numpy()
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 0], np.array(_PYRDOWN_U8, dtype=np.uint8))


@pytest.mark.xfail(
    strict=True,
    reason="pyrup_u8 differs from cv2.pyrUp at the right/bottom borders and in rounding (#1387)",
)
def test_pyrup_u8_known_values():
    out = kornia_rs.imgproc.pyrup(Image(_PYRUP_IN[..., None])).numpy()
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[..., 0], np.array(_PYRUP_U8, dtype=np.uint8))


def test_pyrdown_f32_known_values():
    # Quarter-valued inputs keep every tap sum exact in f32.
    out = kornia_rs.imgproc.pyrdown(Image((_PYR_IN / 4.0).astype(np.float32)[..., None])).numpy()
    assert out.dtype == np.float32
    want = [[31.3125, 30.375, 23.96875], [29.6875, 32.5, 33.59375], [35.25, 35.5625, 31.65625]]
    np.testing.assert_array_equal(out[..., 0], np.array(want, dtype=np.float32))


def test_pyrup_f32_known_values():
    out = kornia_rs.imgproc.pyrup(Image((_PYRUP_IN / 4.0).astype(np.float32)[..., None])).numpy()
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out[..., 0], np.array(_PYRUP_F32, dtype=np.float32))
