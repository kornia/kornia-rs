"""Time the public contour call, including conversion of points and hierarchy."""

from functools import partial

import numpy as np

import kornia_rs as K
from _bench import bench


def main():
    """Measure the same 480x640 ring with full and compressed boundaries."""
    mask = np.zeros((480, 640), np.uint8)
    mask[40:440, 40:600] = 7
    mask[120:360, 160:480] = 0
    for method in ("none", "simple"):
        trace = partial(K.imgproc.find_contours, mask, mode="tree", method=method)

        contours, hierarchy = trace()
        assert len(contours) == 2
        assert hierarchy[:, 3].tolist() == [-1, 0]
        result = bench(trace)
        print(f"tree/{method}: {result.p50_ms:.3f} ms median (n={result.n})")


if __name__ == "__main__":
    main()
