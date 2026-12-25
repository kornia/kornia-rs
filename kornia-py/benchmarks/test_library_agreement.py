"""Check that the libraries timed against kornia-rs compute nearly the same pixels.

Not collected by the default ``pytest`` run (``testpaths = ["tests"]``); run it
from ``kornia-py/`` with ``pytest benchmarks/test_library_agreement.py``.
"""

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")

import bench_io
import bench_resize


def _pixels(out):
    """Convert a library's output to a signed HxWx3 array."""
    if hasattr(out, "permute"):  # a torch CHW tensor
        out = out.permute(1, 2, 0)
    return np.asarray(out).astype(np.int16)


def _assert_agree(fns, max_diff):
    outputs = {name: _pixels(fn()) for name, fn in fns.items()}
    reference = outputs.pop("kornia-rs")
    assert outputs
    for name, pixels in outputs.items():
        assert pixels.shape == reference.shape, name
        diff = np.abs(pixels - reference).max()
        assert diff <= max_diff, f"{name} differs by up to {diff} levels"


def test_read_jpeg():
    # Decoder builds can round the inverse DCT differently, so allow one level.
    _assert_agree(bench_io.runners(), max_diff=1)


@pytest.mark.parametrize(
    ("name", "max_diff"), [(bench_resize.BILINEAR, 1), (bench_resize.BICUBIC_AA, 2)]
)
def test_resize(name, max_diff):
    # The libraries round their fixed-point weights differently.
    _assert_agree(bench_resize.runners()[name], max_diff)
