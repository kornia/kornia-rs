from pathlib import Path
import kornia_rs as K

import numpy as np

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
