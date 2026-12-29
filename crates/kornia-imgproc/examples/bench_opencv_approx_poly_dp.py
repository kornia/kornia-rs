"""OpenCV CPU counterpart to cargo bench -p kornia-imgproc --bench bench_approx_poly_dp."""

from statistics import median
from timeit import Timer

import cv2
import numpy as np


def measure(name, points, epsilon, closed, expected):
    def run():
        return cv2.approxPolyDP(points, epsilon, closed)

    np.testing.assert_array_equal(run().reshape(-1, 2), expected)
    timer = Timer(run)
    count, _ = timer.autorange()
    seconds = median(timer.repeat(repeat=7, number=count)) / count
    print(f"{name}/{len(points)}: {seconds * 1e6:.3f} us")


if __name__ == "__main__":
    # On this GCD build, 1 reports 10 threads and 0 reports one.
    cv2.setNumThreads(0)
    print(f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} thread")
    for side in (125, 12_500):
        q = side // 4
        square = (
            [[i, i // 4] for i in range(side)]
            + [[side - i // 4, q + i] for i in range(side)]
            + [[side - q - i, side + q - i // 4] for i in range(side)]
            + [[-q + i // 4, side - i] for i in range(side)]
        )
        corners = [[0, 0], [side, q], [side - q, side + q], [-q, side]]
        measure("square", np.array(square, np.int32), 1.0, True, corners)

    zigzag = np.array([[i, 4 * (i % 2)] for i in range(2048)], np.int32)
    measure("zigzag", zigzag, 0.5, False, zigzag)
