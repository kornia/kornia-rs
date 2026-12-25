"""Time reading a JPEG file into RGB pixels with kornia-rs and other libraries.

Every library runs on one thread and returns the same RGB pixels, which
``test_library_agreement.py`` checks. torchvision is optional.

Run: python kornia-py/benchmarks/bench_io.py
"""

import os

# rayon reads this once, when its thread pool starts.
os.environ["RAYON_NUM_THREADS"] = "1"

from pathlib import Path

import cv2
import numpy as np
from _bench import compare, print_table
from kornia_rs.image import Image
from PIL import Image as PILImage

try:
    import torch
    from torchvision.io import ImageReadMode, read_image
except ImportError:
    torch = None

IMAGE_PATH = str(Path(__file__).resolve().parents[2] / "tests" / "data" / "dog.jpeg")


def runners():
    """Return one JPEG reader per installed library."""
    cv2.setNumThreads(1)
    fns = {
        "kornia-rs": lambda: Image.load(IMAGE_PATH),
        "OpenCV": lambda: cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR_RGB),
        "Pillow": lambda: np.array(PILImage.open(IMAGE_PATH)),
    }
    if torch is not None:
        torch.set_num_threads(1)
        fns["torchvision"] = lambda: read_image(IMAGE_PATH, ImageReadMode.RGB)
    return fns


if __name__ == "__main__":
    print_table("Read JPEG 258x195 to RGB, 1 thread", compare(runners()))
