import numpy as np
import pytest
from kornia_rs.image import Image


def test_from_numpy_zero_copy_shares_memory():
    arr = np.zeros((8, 8, 3), dtype=np.uint8)
    img = Image(arr)                      # borrow by default
    arr[1, 2, 0] = 200
    assert img.numpy()[1, 2, 0] == 200    # shares memory
    img.numpy()[3, 3, 1] = 50
    assert arr[3, 3, 1] == 50


def test_from_numpy_copy_is_independent():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    img = Image.from_numpy(arr, copy=True)
    arr[0, 0, 0] = 99
    assert img.numpy()[0, 0, 0] == 0


def test_owned_output_survives_source_free():
    arr = np.random.randint(0, 255, (16, 16, 3), np.uint8)
    img = Image(arr)
    out = img.resize(8, 8)                # owned output
    del arr, img
    assert out.numpy().shape == (8, 8, 3)  # still valid


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.int32])
def test_from_numpy_strided_slice_all_dtypes(dtype):
    """Test that strided slices gather correctly and match numpy across all supported dtypes."""
    if issubclass(dtype, np.floating):
        raw = np.linspace(0.0, 100.0, 32 * 48 * 3, dtype=dtype).reshape(32, 48, 3)
    else:
        raw = np.arange(32 * 48 * 3, dtype=dtype).reshape(32, 48, 3)

    # Subsampled view: step 2 vertically and step 3 horizontally
    strided = raw[::2, ::3, :]
    assert not strided.flags.c_contiguous

    img = Image(strided)
    out = img.numpy()

    assert out.shape == strided.shape
    assert out.dtype == dtype
    np.testing.assert_array_equal(out, strided)

    # Verify that the ingested buffer is owned and independent from the source
    orig_val = raw[0, 0, 0]
    raw[0, 0, 0] = (orig_val + 50) if not issubclass(dtype, np.floating) else (orig_val + 50.0)
    assert out[0, 0, 0] == orig_val


def test_from_numpy_transposed():
    """Test non-contiguous transposed views (e.g., column-major / Fortran order)."""
    raw = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    transposed = raw.transpose(1, 0, 2)  # shape (30, 20, 3)
    assert not transposed.flags.c_contiguous

    img = Image(transposed)
    out = img.numpy()

    assert out.shape == (30, 20, 3)
    np.testing.assert_array_equal(out, transposed)


def test_from_numpy_negative_strides():
    """Test flipped views with negative strides."""
    raw = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)

    # Vertical flip
    v_flipped = raw[::-1, :, :]
    img_v = Image(v_flipped)
    np.testing.assert_array_equal(img_v.numpy(), v_flipped)

    # Horizontal flip
    h_flipped = raw[:, ::-1, :]
    img_h = Image(h_flipped)
    np.testing.assert_array_equal(img_h.numpy(), h_flipped)

    # Both flipped
    both_flipped = raw[::-1, ::-1, :]
    img_both = Image(both_flipped)
    np.testing.assert_array_equal(img_both.numpy(), both_flipped)


def test_from_numpy_broadcast_array():
    """Test broadcast array with stride 0."""
    raw = np.arange(10 * 3, dtype=np.float32).reshape(10, 1, 3)
    broadcast = np.broadcast_to(raw, (10, 20, 3))
    assert not broadcast.flags.c_contiguous

    img = Image(broadcast)
    out = img.numpy()

    assert out.shape == (10, 20, 3)
    np.testing.assert_array_equal(out, broadcast)


def test_from_numpy_negative_and_broadcast_channel_strides():
    """Test negative, zero-stride broadcast, and channel-outer strides across gather paths.

    All three `C == 3` cases (`[:, :, ::-1]`, `strides[2] == 0` broadcast, and
    ``CHW -> HWC`` transpose) route through `gather_fixed_channels::<T, 3>`.
    """
    raw = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
    bgr = raw[:, :, ::-1]
    assert bgr.strides[2] == -1
    np.testing.assert_array_equal(Image(bgr).numpy(), bgr)

    gray_broadcast = np.broadcast_to(raw[:, :, :1], (12, 16, 3))
    assert gray_broadcast.strides[2] == 0
    np.testing.assert_array_equal(Image(gray_broadcast).numpy(), gray_broadcast)

    chw_to_hwc = np.arange(3 * 12 * 16, dtype=np.uint8).reshape(3, 12, 16).transpose(1, 2, 0)
    assert chw_to_hwc.strides[2] == 12 * 16
    np.testing.assert_array_equal(Image(chw_to_hwc).numpy(), chw_to_hwc)


def test_from_numpy_empty_strided_slice():
    """Zero-width strided slice with non-zero height must not trigger pointer offset UB."""
    raw = np.empty((6, 4, 3), dtype=np.uint8)
    empty_w = raw[::2, :0, :]
    img = Image(empty_w)
    out = img.numpy()
    assert out.shape == (3, 0, 3)
    assert out.dtype == np.uint8


def test_from_numpy_strided_misaligned_borrow():
    """Strided view with misaligned element strides still copies safely when copy=False."""
    rec = np.zeros((3, 4, 3), dtype=np.dtype([("val", "<f4"), ("pad", "u1")], align=False))
    expected = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
    rec["val"] = expected
    view = rec["val"]
    assert not view.flags.aligned
    img = Image.from_numpy(view, copy=False)
    out = img.numpy()
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32
    rec["val"][0, 0, 0] = -1.0
    assert out[0, 0, 0] == 0.0


def test_from_numpy_strided_single_gather_bypasses_ascontiguousarray(monkeypatch):
    """Verify aligned strided views use the Rust single-pass gather while misaligned views fall back."""
    gray = np.arange(8 * 12, dtype=np.uint8).reshape(8, 12)
    c2 = np.arange(8 * 12 * 2, dtype=np.uint8).reshape(8, 12, 2)
    rgb = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    rgba = np.arange(8 * 12 * 4, dtype=np.uint8).reshape(8, 12, 4)
    c5 = np.arange(8 * 12 * 5, dtype=np.uint8).reshape(8, 12, 5)
    chw3 = np.arange(3 * 8 * 12, dtype=np.uint8).reshape(3, 8, 12)

    aligned_cases = [
        (gray.T, np.ascontiguousarray(gray.T).reshape(12, 8, 1)),
        (gray[:, ::2], np.ascontiguousarray(gray[:, ::2]).reshape(8, 6, 1)),
        (gray[:, ::-1], np.ascontiguousarray(gray[:, ::-1]).reshape(8, 12, 1)),
        (c2[:, ::2, :], np.ascontiguousarray(c2[:, ::2, :])),
        (rgb[:, :, ::-1], np.ascontiguousarray(rgb[:, :, ::-1])),
        (rgba[:, ::2, :], np.ascontiguousarray(rgba[:, ::2, :])),
        (c5[:, ::2, ::-1], np.ascontiguousarray(c5[:, ::2, ::-1])),
        (chw3.transpose(1, 2, 0), np.ascontiguousarray(chw3.transpose(1, 2, 0))),
    ]

    rec = np.zeros((3, 4, 3), dtype=np.dtype([("val", "<f4"), ("pad", "u1")], align=False))
    rec["val"] = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
    misaligned = rec["val"]
    assert not misaligned.flags.aligned

    def _forbid_ascontiguousarray(*_args, **_kwargs):
        raise RuntimeError("np.ascontiguousarray fallback invoked")

    with monkeypatch.context() as mp:
        mp.setattr(np, "ascontiguousarray", _forbid_ascontiguousarray)

        for view, expected in aligned_cases:
            out = Image.from_numpy(view, copy=False).numpy()
            np.testing.assert_array_equal(out, expected)
            out_ctor = Image(view).numpy()
            np.testing.assert_array_equal(out_ctor, expected)

        with pytest.raises(RuntimeError, match="np.ascontiguousarray fallback invoked"):
            Image.from_numpy(misaligned, copy=False)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.int32])
@pytest.mark.parametrize(
    "branch_case",
    [
        "c1_row_slice",
        "c1_row_flip",
        "c1_row_broadcast",
        "c1_col_slice",
        "c1_col_slice_odd",
        "c1_col_slice_w1",
        "c1_col_slice_row_flip",
        "c1_col_slice_row_broadcast",
        "c1_col_flip",
        "c1_transpose",
        "c1_rgb_ch0",
        "c1_col_broadcast",
        "c3_col_slice",
        "c3_transpose",
        "c3_bgr_rev",
        "c3_chw",
        "c4_col_slice",
        "c4_rev",
        "c4_chw",
        "c2_col_slice",
        "c2_rev",
        "c5_general",
    ],
)
def test_from_numpy_gather_branches_wider_dtypes(dtype, branch_case):
    """Exercise every strided gather branch across 1ch/2ch/3ch/4ch/5ch and wider dtypes."""
    def make_arr(shape):
        n = int(np.prod(shape))
        if np.issubdtype(dtype, np.floating):
            return (np.arange(n, dtype=dtype) * 0.25 + 1.5).reshape(shape)
        mod = 251 if dtype == np.uint8 else 65000
        return (np.arange(n, dtype=np.int64) % mod).astype(dtype).reshape(shape)

    gray = make_arr((8, 12))
    gray_odd = make_arr((5, 7))
    gray_w2 = make_arr((4, 2))
    c2 = make_arr((8, 12, 2))
    rgb = make_arr((8, 12, 3))
    rgba = make_arr((8, 12, 4))
    c5 = make_arr((8, 12, 5))
    chw2 = make_arr((2, 8, 12))
    chw3 = make_arr((3, 8, 12))
    chw4 = make_arr((4, 8, 12))

    cases = {
        "c1_row_slice": (gray[::2, :], (4, 12, 1)),
        "c1_row_flip": (gray[::-1, :], (8, 12, 1)),
        "c1_row_broadcast": (np.broadcast_to(gray[:1, :], (8, 12)), (8, 12, 1)),
        "c1_col_slice": (gray[:, ::2], (8, 6, 1)),
        "c1_col_slice_odd": (gray_odd[:, ::2], (5, 4, 1)),
        "c1_col_slice_w1": (gray_w2[:, ::2], (4, 1, 1)),
        "c1_col_slice_row_flip": (gray_odd[::-1, ::2], (5, 4, 1)),
        "c1_col_slice_row_broadcast": (np.broadcast_to(gray_odd[:1, ::2], (5, 4)), (5, 4, 1)),
        "c1_col_flip": (gray[:, ::-1], (8, 12, 1)),
        "c1_transpose": (gray.T, (12, 8, 1)),
        "c1_rgb_ch0": (rgb[:, :, :1], (8, 12, 1)),
        "c1_col_broadcast": (np.broadcast_to(gray[:, :1], (8, 12)), (8, 12, 1)),
        "c3_col_slice": (rgb[:, ::2, :], (8, 6, 3)),
        "c3_transpose": (rgb.transpose(1, 0, 2), (12, 8, 3)),
        "c3_bgr_rev": (rgb[:, :, ::-1], (8, 12, 3)),
        "c3_chw": (chw3.transpose(1, 2, 0), (8, 12, 3)),
        "c4_col_slice": (rgba[:, ::2, :], (8, 6, 4)),
        "c4_rev": (rgba[:, :, ::-1], (8, 12, 4)),
        "c4_chw": (chw4.transpose(1, 2, 0), (8, 12, 4)),
        "c2_col_slice": (c2[:, ::2, :], (8, 6, 2)),
        "c2_rev": (chw2.transpose(1, 2, 0)[:, :, ::-1], (8, 12, 2)),
        "c5_general": (c5[:, ::2, ::-1], (8, 6, 5)),
    }
    view, expected_shape = cases[branch_case]
    expected = np.ascontiguousarray(view).reshape(expected_shape)

    img = Image.from_numpy(view, copy=False)
    out = img.numpy()
    assert out.shape == expected_shape
    assert out.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(out, expected)

    if view.flags.writeable:
        orig_val = view.flat[0]
        view.flat[0] = dtype(99 if not np.issubdtype(dtype, np.floating) else 99.5)
        assert out.flat[0] == orig_val
