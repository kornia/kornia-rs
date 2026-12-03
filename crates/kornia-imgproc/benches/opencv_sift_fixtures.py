"""Write `tests/data/sift_opencv.bin`: OpenCV `cv2.SIFT` reference keypoints and
descriptors for the SIFT quality tests in kornia-imgproc
(`features/sift/pipeline.rs`, `cuda/sift/plan.rs`).

Usage: python3 opencv_sift_fixtures.py <kornia-rs root>

Input: a 97x73 crop of `tests/data/mh01_frame1.png` at (CROP_X, CROP_Y), stored
in the fixture so the tests need no image decoder. Both sides are odd so that
the octave halving truncates (97x73 to 48x36) in a pyramid that still has
keypoints above it.

`cv2.SIFT_create()` with its defaults (3 layers per octave, contrast 0.04,
edge 10, sigma 1.6, first octave -1) runs `detectAndCompute` on the crop. The
tests compare with tolerances, not bit for bit: OpenCV's own results move by
a few ULP between builds and platforms (compiler contraction, math backends).

Layout, little endian:
  u32 w, u32 h, u8[h * w] crop
  u32 n, then n x {f32 x, y, size, angle, response; i32 octave}
  f32[n * 128] descriptors
"""

import struct
import sys
from pathlib import Path

import cv2
import numpy as np

CROP_X, CROP_Y, CROP_W, CROP_H = 80, 176, 97, 73


def main() -> None:
    """Write `tests/data/sift_opencv.bin` under the kornia-rs root given as `sys.argv[1]`."""
    root = Path(sys.argv[1])
    frame = cv2.imread(str(root / "tests" / "data" / "mh01_frame1.png"), cv2.IMREAD_GRAYSCALE)
    img = np.ascontiguousarray(frame[CROP_Y : CROP_Y + CROP_H, CROP_X : CROP_X + CROP_W])

    kps, desc = cv2.SIFT_create().detectAndCompute(img, None)
    desc = np.ascontiguousarray(desc, dtype=np.float32)
    assert desc.shape == (len(kps), 128)

    out = struct.pack("<II", CROP_W, CROP_H) + img.tobytes()
    out += struct.pack("<I", len(kps))
    out += b"".join(
        struct.pack("<fffffi", k.pt[0], k.pt[1], k.size, k.angle, k.response, k.octave) for k in kps
    )
    out += desc.tobytes()
    path = root / "tests" / "data" / "sift_opencv.bin"
    path.write_bytes(out)
    print(f"{path}: {len(kps)} keypoints, {len(out)} bytes, OpenCV {cv2.__version__}")


if __name__ == "__main__":
    main()
