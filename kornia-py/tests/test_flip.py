import kornia_rs as K
import numpy as np
import pytest


@pytest.mark.parametrize(
    ("flip", "expected"),
    [
        (
            K.imgproc.horizontal_flip,
            [
                [[7, 8, 9], [4, 5, 6], [1, 2, 3]],
                [[16, 17, 18], [13, 14, 15], [10, 11, 12]],
            ],
        ),
        (
            K.imgproc.vertical_flip,
            [
                [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
                [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            ],
        ),
    ],
    ids=["horizontal", "vertical"],
)
def test_flip_rgb(flip, expected):
    image = np.array(
        [
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
            [[10, 11, 12], [13, 14, 15], [16, 17, 18]],
        ],
        dtype=np.uint8,
    )

    result = flip(image)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_horizontal_flip_rgb_width_17():
    image = np.arange(2 * 17 * 3, dtype=np.uint8).reshape(2, 17, 3)

    result = K.imgproc.horizontal_flip(image)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, image[:, ::-1])
