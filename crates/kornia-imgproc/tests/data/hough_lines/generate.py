"""Prints the pinned reference lines of `tests/hough_reference.rs`.

The edge maps come from the same seeded LCG as `tests/common::lcg`, plus a few straight
lines drawn with integer arithmetic; `edge_map` below and its Rust twin build identical
images. Paste the output over the `CASES` table of the test.

Run from the repository root: `python crates/kornia-imgproc/tests/data/hough_lines/generate.py`.
"""
import math
import sys

import cv2
import numpy as np

M = (1 << 64) - 1


def lcg(seed, n):
    s, out = seed, []
    for _ in range(n):
        s = (s * 6364136223846793005 + 1442695040888963407) & M
        out.append(s >> 33)
    return out


def edge_map(seed, w, h, density, lines):
    """`density` edge pixels per thousand from the LCG, plus four lines when `lines`."""
    img = np.array([255 if r % 1000 < density else 0 for r in lcg(seed, w * h)], np.uint8)
    img = img.reshape(h, w)
    if lines:
        img[h // 3, :] = 255
        img[:, w // 4] = 255
        for x in range(w):
            y = 2 * x // 3
            if y < h:
                img[y, x] = 255
            img[h - 1 - x // 4, x] = 255
    return img


def f32(x):
    """Shortest decimal that parses back to the same f32."""
    return np.format_float_positional(np.float32(x), unique=True, trim="0")


PI = math.pi
# name, seed, width, height, density, lines, rho, theta, threshold, min_theta, max_theta.
# The angle bounds are Rust expressions over `PI`; Python evaluates them with the
# same IEEE operations in the same order.
CASES = [
    ("lines_rho1", 21, 48, 40, 30, True, 1.0, np.float32(PI / 180), 18, "0.0", "PI"),
    ("lines_rho2", 21, 48, 40, 30, True, 2.0, np.float32(PI / 90), 22, "0.0", "PI"),
    ("lines_rho_half", 21, 48, 40, 30, True, 0.5, np.float32(PI / 180), 14, "0.0", "PI"),
    ("lines_band", 21, 48, 40, 30, True, 1.0, np.float32(PI / 180), 13, "PI / 4.0", "3.0 * PI / 4.0"),
    ("lines_negative_angles", 21, 48, 40, 30, True, 1.0, np.float32(PI / 180), 10, "-PI / 6.0", "PI / 3.0"),
    ("noise_odd_step", 22, 33, 26, 250, False, 1.0, np.float32(0.03), 14, "0.0", "PI"),
    ("small_threshold_zero", 23, 9, 7, 120, True, 1.0, np.float32(PI / 45), 0, "0.0", "PI"),
    ("fine_angles", 24, 50, 30, 40, True, 1.5, np.float32(PI / 360), 20, "0.0", "PI"),
]

print(f"generated with cv2 {cv2.__version__}, numpy {np.__version__}", file=sys.stderr)
for name, seed, w, h, density, lines, rho, theta, thr, lo_expr, hi_expr in CASES:
    lo, hi = (eval(e, {"PI": PI}) for e in (lo_expr, hi_expr))
    img = edge_map(seed, w, h, density, lines)
    # Steps are passed as the f32 values the Rust test uses.
    got = cv2.HoughLinesWithAccumulator(img, float(np.float32(rho)), float(theta), thr,
                                        min_theta=lo, max_theta=hi)
    got = np.zeros((0, 3), np.float32) if got is None else got.reshape(-1, 3)
    plain = cv2.HoughLines(img, float(np.float32(rho)), float(theta), thr, min_theta=lo, max_theta=hi)
    plain = np.zeros((0, 2), np.float32) if plain is None else plain.reshape(-1, 2)
    assert np.array_equal(plain, got[:, :2]), name
    rows = ", ".join(f"({f32(r)}, {f32(t)}, {int(v)})" for r, t, v in got)
    print(f"    Case {{ name: \"{name}\", seed: {seed}, width: {w}, height: {h}, density: {density}, "
          f"lines: {str(lines).lower()}, rho: {f32(rho)}, theta: {f32(theta)}, threshold: {thr}, "
          f"min_theta: {lo_expr}, max_theta: {hi_expr}, expected: &[{rows}] }},")
    print(f"{name}: {len(got)} lines", file=sys.stderr)
