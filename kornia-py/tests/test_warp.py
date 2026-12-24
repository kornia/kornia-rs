from pathlib import Path
import kornia_rs as K

import numpy as np
import pytest

# TODO: inject this from elsewhere
DATA_DIR = Path(__file__).parents[2] / "tests" / "data"


def test_warp_affine():
    # load an image with libjpeg-turbo
    img_path: Path = DATA_DIR / "dog.jpeg"
    img: np.ndarray = K.io.read_image_jpeg(str(img_path.absolute()), "rgb")

    # check the image properties
    assert img.shape == (195, 258, 3)

    affine_matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    img_transformed: np.ndarray = K.imgproc.warp_affine(
        img, affine_matrix, img.shape[:2], "bilinear"
    )
    assert (img_transformed == img).all()


def test_warp_perspective():
    img_path: Path = DATA_DIR / "dog.jpeg"
    img: np.ndarray = K.io.read_image_jpeg(str(img_path.absolute()), "rgb")

    assert img.shape == (195, 258, 3)

    perspective_matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    img_transformed: np.ndarray = K.imgproc.warp_perspective(
        img, perspective_matrix, img.shape[:2], "bilinear"
    )
    assert (img_transformed == img).all()


def test_warp_affine_numpy_u8_identity():
    a = (np.arange(16 * 16 * 3) % 256).astype(np.uint8).reshape(16, 16, 3)
    m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    out = K.imgproc.warp_affine(a, m, (16, 16), "nearest")
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, a)


# Non-identity transforms; each maps source pixels to destination pixels.
_AFFINE = [[0.83, -0.37, 7.2], [0.41, 0.79, -3.9]]
_HOMOGRAPHY = [[0.9, 0.12, 3.5], [-0.08, 1.05, -2.25], [0.0012, -0.0009, 1.0]]


def _warp(kind, img, size, interpolation):
    if kind == "affine":
        m = [v for row in _AFFINE for v in row]
        return K.imgproc.warp_affine(img, m, size, interpolation)
    m = [v for row in _HOMOGRAPHY for v in row]
    return K.imgproc.warp_perspective(img, m, size, interpolation)


def _source_coords(kind, h, w):
    """Source coordinate of every destination pixel, in float64."""
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)])
    if kind == "affine":
        inv = np.linalg.inv(np.vstack([_AFFINE, [0.0, 0.0, 1.0]]))
        src = inv @ pts
    else:
        src = np.linalg.inv(np.array(_HOMOGRAPHY)) @ pts
        src = src / src[2]
    return src[0].reshape(h, w), src[1].reshape(h, w)


def _label_image(h, w, channels):
    """A label map: few distinct values, so any blend creates a new one."""
    labels = np.array([10, 40, 90, 130, 170, 210, 250], dtype=np.uint8)
    rng = np.random.default_rng(1723)
    return labels[rng.integers(0, len(labels), (h, w, channels))]


@pytest.mark.parametrize("kind", ["affine", "perspective"])
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_warp_u8_nearest_samples_nearest_pixel(kind, channels):
    # Regression for #1723: "nearest" on u8 input used to warp bilinearly.
    h, w = 29, 37
    img = _label_image(h, w, channels)
    out = _warp(kind, img, (h, w), "nearest")
    assert out.shape == img.shape and out.dtype == np.uint8

    sx, sy = _source_coords(kind, h, w)
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    # The kernels compute coordinates in f32; skip pixels where that can
    # flip the rounding or the inside test.
    eps = 1e-3

    def near_tie(v):
        return np.abs(v - np.floor(v) - 0.5) < eps

    def near_edge(v, n):
        return (np.abs(v) < eps) | (np.abs(v - n) < eps)

    stable = ~(near_tie(sx) | near_tie(sy) | near_edge(sx, w) | near_edge(sy, h))
    xi = np.clip(np.floor(sx + 0.5), 0, w - 1).astype(int)
    yi = np.clip(np.floor(sy + 0.5), 0, h - 1).astype(int)
    expected = np.where(inside[..., None], img[yi, xi], 0).astype(np.uint8)

    assert stable.mean() > 0.9
    np.testing.assert_array_equal(out[stable], expected[stable])
    # Only source labels or the zero fill, never a blend.
    assert set(np.unique(out)) <= set(np.unique(img)) | {0}


@pytest.mark.parametrize("kind", ["affine", "perspective"])
def test_warp_u8_nearest_differs_from_bilinear(kind):
    img = _label_image(29, 37, 3)
    nearest = _warp(kind, img, (29, 37), "nearest")
    bilinear = _warp(kind, img, (29, 37), "bilinear")
    assert not np.array_equal(nearest, bilinear)
    # Bilinear blends labels into values that are not labels.
    assert not set(np.unique(bilinear)) <= set(np.unique(img)) | {0}


@pytest.mark.parametrize("kind", ["affine", "perspective"])
@pytest.mark.parametrize("interpolation", ["bicubic", "lanczos", "BICUBIC"])
def test_warp_u8_rejects_unsupported_interpolation(kind, interpolation):
    img = _label_image(8, 8, 3)
    with pytest.raises(ValueError, match="not supported for u8"):
        _warp(kind, img, (8, 8), interpolation)


@pytest.mark.parametrize("kind", ["affine", "perspective"])
def test_warp_u8_rejects_unknown_interpolation(kind):
    img = _label_image(8, 8, 3)
    with pytest.raises(ValueError, match="Invalid interpolation mode"):
        _warp(kind, img, (8, 8), "cubic")


@pytest.mark.parametrize("kind", ["affine", "perspective"])
def test_warp_u8_nearest_matches_reference(kind):
    cv2 = pytest.importorskip("cv2")
    h, w = 29, 37
    img = _label_image(h, w, 3)
    out = _warp(kind, img, (h, w), "nearest")
    if kind == "affine":
        ref = cv2.warpAffine(img, np.array(_AFFINE), (w, h), flags=cv2.INTER_NEAREST)
    else:
        ref = cv2.warpPerspective(img, np.array(_HOMOGRAPHY), (w, h), flags=cv2.INTER_NEAREST)

    # Compare away from the half-pixel band along the source border, where
    # the inside test is decided on the unrounded coordinate here, and away
    # from rounding ties.
    sx, sy = _source_coords(kind, h, w)
    interior = (sx >= 0.5) & (sx < w - 0.5) & (sy >= 0.5) & (sy < h - 0.5)
    outside = (sx < -0.5) | (sx >= w + 0.5) | (sy < -0.5) | (sy >= h + 0.5)
    ties = (np.abs(sx - np.floor(sx) - 0.5) < 1e-2) | (np.abs(sy - np.floor(sy) - 0.5) < 1e-2)
    mask = (interior | outside) & ~ties
    assert mask.mean() > 0.8
    np.testing.assert_array_equal(out[mask], ref[mask])


@pytest.mark.parametrize("interpolation", ["nearest", "bilinear"])
@pytest.mark.parametrize("matrix", [
    pytest.param((1.0, 0.0, 0.0, 1.0, 0.0, 0.0), id="singular"),
    pytest.param((float("nan"),) * 6, id="nan"),
])
def test_warp_affine_u8_without_inverse_raises(matrix, interpolation):
    with pytest.raises(Exception, match="determinant"):
        K.imgproc.warp_affine(_label_image(8, 10, 3), matrix, (8, 10), interpolation)
