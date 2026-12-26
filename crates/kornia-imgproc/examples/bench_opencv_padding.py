"""CPU reference for bench_padding.rs. Requires opencv-python and numpy."""

from timeit import repeat

import cv2
import numpy as np


def main():
    cv2.setNumThreads(4)
    print(f"OpenCV {cv2.__version__}, {cv2.getNumThreads()} threads")
    for width, height, x, y in [(2, 1024, 511, 0), (1920, 1080, 16, 16)]:
        src = np.arange(width * height, dtype=np.uint8).reshape(height, width)
        dst = np.empty((height + 2 * y, width + 2 * x), dtype=np.uint8)
        for mode in ("BORDER_REFLECT", "BORDER_REFLECT_101"):
            border = getattr(cv2, mode)

            def pad():
                return cv2.copyMakeBorder(src, y, y, x, x, border, dst=dst)

            for _ in range(10):
                pad()
            times = repeat(pad, number=50, repeat=3)
            print(f"{mode} {width}x{height}: {min(times) * 1e6 / 50:.1f} us")


if __name__ == "__main__":
    main()
