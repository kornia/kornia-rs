"""1080p timings of ``add_weighted`` and ``normalize_mean_std``.

Run: python kornia-py/benchmarks/bench_weighted_normalize.py
"""

import kornia_rs as K
import numpy as np
from _bench import compare, print_table

a, b = np.random.default_rng(0).integers(0, 256, (2, 1080, 1920, 3), dtype=np.uint8)
mean, std = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]

add = {"kornia": lambda: K.imgproc.add_weighted(a, 0.5, b, 0.5, 0.0)}
normalize = {"kornia": lambda: K.imgproc.normalize_mean_std(a, mean, std)}
try:
    import cv2

    m, s = (*mean, 0.0), (*std, 1.0)
    add["cv2"] = lambda: cv2.addWeighted(a, 0.5, b, 0.5, 0.0)
    normalize["cv2"] = lambda: cv2.divide(cv2.subtract(a, m, dtype=cv2.CV_32F), s)
except ImportError:
    pass

print_table("add_weighted 1080p", compare(add))
print_table("normalize_mean_std 1080p", compare(normalize))
