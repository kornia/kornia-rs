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
_PYRUP_IN = np.array([[0, 100, 200], [50, 150, 250], [25, 125, 225]], dtype=np.uint8)
_PYRDOWN_U8 = [[125, 122, 96], [119, 130, 134], [141, 142, 127]]
_PYRUP_U8 = [
    [38, 63, 113, 163, 200, 213],
    [50, 75, 125, 175, 213, 225],
    [66, 91, 141, 191, 228, 241],
    [63, 88, 138, 188, 225, 238],
    [53, 78, 128, 178, 216, 228],
    [50, 75, 125, 175, 213, 225],
]

_PYRUP_F32 = [
    [9.375, 15.625, 28.125, 40.625, 50.0, 53.125],
    [12.5, 18.75, 31.25, 43.75, 53.125, 56.25],
    [16.40625, 22.65625, 35.15625, 47.65625, 57.03125, 60.15625],
    [15.625, 21.875, 34.375, 46.875, 56.25, 59.375],
    [13.28125, 19.53125, 32.03125, 44.53125, 53.90625, 57.03125],
    [12.5, 18.75, 31.25, 43.75, 53.125, 56.25],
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
