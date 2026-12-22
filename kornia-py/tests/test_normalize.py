import kornia_rs as K
import numpy as np


def test_normalize_mean_std_known_values():
    # u8 values are used as is (no 1/255 scaling): out = (v - mean) / std per channel.
    img = np.array([[[0, 10, 200], [255, 20, 100]]], dtype=np.uint8)
    out = K.imgproc.normalize_mean_std(img, [10.0, 20.0, 100.0], [2.0, 5.0, 50.0])
    assert out.dtype == np.float32
    want = np.array([[[-5.0, -2.0, 2.0], [122.5, 0.0, 0.0]]], dtype=np.float32)
    np.testing.assert_array_equal(out, want)
