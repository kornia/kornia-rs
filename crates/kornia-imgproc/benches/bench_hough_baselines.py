"""Baselines for `hough_lines` (see `bench_hough.rs`).

Builds the same synthetic scene as the Rust bench, takes its edges with
`cv2.Canny(50, 150)` and times `cv2.HoughLines` (rho 1, theta pi/180, the full
angle range) on them, at 160x120, 640x480 and 1920x1080, on one thread and on
all of OpenCV's threads. Prints the edge pixel and line counts too.

Run with any python3 that has numpy and opencv-python:

    python3 bench_hough_baselines.py
    python3 bench_hough_baselines.py --segments  # endpoint check and HoughLinesP timings
"""

import math
import sys
import time

import cv2
import numpy as np

SIZES = [(160, 120), (640, 480), (1920, 1080)]
WARMUP = 10
ROUNDS = 5
ITERS = 20


def scene(w: int, h: int) -> np.ndarray:
    """Same image as `scene` in `bench_hough.rs`."""
    i = np.arange(w * h, dtype=np.uint64)
    noise = (((i * np.uint64(2654435761)) >> np.uint64(24)) & np.uint64(15)).astype(np.int64)
    x = (i % np.uint64(w)).astype(np.int64)
    y = (i // np.uint64(w)).astype(np.int64)
    in_rect = ((x % (w // 4)) > w // 16) & ((y % (h // 3)) > h // 12)
    in_band = np.abs(x * h - y * w) < 4 * w
    base = np.where(in_band, 40, np.where(in_rect, 170, 100))
    return (base + noise).astype(np.uint8).reshape(h, w)


def best_ms(fn) -> float:
    for _ in range(WARMUP):
        fn()
    best = float("inf")
    for _ in range(ROUNDS):
        t0 = time.perf_counter()
        for _ in range(ITERS):
            fn()
        best = min(best, (time.perf_counter() - t0) * 1e3 / ITERS)
    return best


def segments() -> None:
    """Check the three isolated segments used in the Rust test, then time the same Canny maps."""
    cv2.setNumThreads(1)
    print(f"opencv {cv2.__version__}, numpy {np.__version__}, threads {cv2.getNumThreads()}")
    theta = math.pi / 180
    fixture = np.zeros((96, 128), dtype=np.uint8)
    fixture[8, 8:101] = fixture[16:89, 116] = 255
    np.fill_diagonal(fixture[24:81, 24:81], 255)
    found = cv2.HoughLinesP(fixture, 1, theta, 20, minLineLength=32, maxLineGap=1)
    assert found is not None
    pairs = [sorted((tuple(a), tuple(b))) for a, b in found.reshape(-1, 2, 2)]
    print("reference endpoints", found.reshape(-1, 4).tolist())
    for start, end in [((8, 8), (100, 8)), ((116, 16), (116, 88)), ((24, 24), (80, 80))]:
        assert any(math.dist(a, start) <= 2 and math.dist(b, end) <= 2 for a, b in pairs)
    for w, h in SIZES:
        edges = cv2.Canny(scene(w, h), 50, 150)
        threshold = min(w, h) // 4

        def detect():
            return cv2.HoughLinesP(edges, 1, theta, threshold, minLineLength=threshold, maxLineGap=2)

        print(f"{w}x{h} {np.count_nonzero(edges)} edges, best {best_ms(detect):.4f} ms")


def main() -> None:
    threads = cv2.getNumThreads()
    print(f"opencv {cv2.__version__}, numpy {np.__version__}, threads 1 / {threads}")
    print(f"best of {ROUNDS} rounds x {ITERS} calls, ms per call")
    theta = math.pi / 180
    for w, h in SIZES:
        edges = cv2.Canny(scene(w, h), 50, 150)
        threshold = min(w, h) // 4
        found = cv2.HoughLines(edges, 1.0, theta, threshold)
        count = 0 if found is None else len(found)
        line = f"{w}x{h} ({np.count_nonzero(edges)} edge pixels, {count} lines): "
        for n in (1, threads):
            cv2.setNumThreads(n)
            ms = best_ms(lambda: cv2.HoughLines(edges, 1.0, theta, threshold))
            line += f"opencv[{n}t] {ms:.3f} ms  "
        print(line.rstrip())
    cv2.setNumThreads(threads)


if __name__ == "__main__":
    if sys.argv[1:] == ["--segments"]:
        segments()
    else:
        main()
