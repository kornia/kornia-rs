"""Time repeated single-scale matching on 1,000 row-aligned keypoints."""

import numpy as np
from _bench import bench, print_table

from kornia_rs import k3d


def main():
    rng = np.random.default_rng(42)
    left = rng.uniform([21, 0], [752, 480], (1000, 2)).astype(np.float32)
    right = left - np.array([20, 0], np.float32)
    matcher = k3d.StereoMatcher(458, 0.11)
    rows = []
    for width in (16, 32):
        desc = rng.integers(256, size=(len(left), width), dtype=np.uint8)
        other = desc.copy()

        def match(desc=desc, other=other):
            return matcher.match(left, desc, right, other)

        np.testing.assert_array_equal(match().right_idx, np.arange(len(left)))
        rows.append(bench(match, name=f"{width} bytes"))
    print_table("Stereo matching", rows, fastest_marker=False)


if __name__ == "__main__":
    main()
