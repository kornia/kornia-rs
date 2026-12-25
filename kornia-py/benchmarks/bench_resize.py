"""Time an RGB u8 downscale with kornia-rs and other libraries.

Each table holds one filter, because an antialiased downscale reads more source
pixels than a fixed kernel. Pillow's bilinear filter antialiases, so Pillow has no
row in the bilinear table. ``test_library_agreement.py`` checks that the outputs
within a table match. Every library runs on one thread; torchvision is optional.

Run: python kornia-py/benchmarks/bench_resize.py
"""

import os

# rayon reads this once, when its thread pool starts.
os.environ["RAYON_NUM_THREADS"] = "1"

from pathlib import Path

import cv2
from _bench import compare, print_table
from kornia_rs.image import Image
from PIL import Image as PILImage

try:
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as tvf
except ImportError:
    torch = None

IMAGE_PATH = str(Path(__file__).resolve().parents[2] / "tests" / "data" / "dog.jpeg")
WIDTH, HEIGHT = 128, 128

BILINEAR = "bilinear, no antialiasing"
BICUBIC_AA = "bicubic, antialiased"


def runners():
    """Return ``{filter: {library: resize call}}``."""
    cv2.setNumThreads(1)
    img = Image.load(IMAGE_PATH)
    arr = img.to_numpy()
    pil = PILImage.fromarray(arr)
    size = (WIDTH, HEIGHT)
    tables = {
        BILINEAR: {
            "kornia-rs": lambda: img.resize(WIDTH, HEIGHT, "bilinear"),
            "OpenCV": lambda: cv2.resize(arr, size, interpolation=cv2.INTER_LINEAR),
        },
        BICUBIC_AA: {
            "kornia-rs": lambda: img.resize(WIDTH, HEIGHT, "bicubic", antialias=True),
            "Pillow": lambda: pil.resize(size, PILImage.BICUBIC),
        },
    }
    if torch is not None:
        torch.set_num_threads(1)
        chw = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
        for name, mode, antialias in (
            (BILINEAR, InterpolationMode.BILINEAR, False),
            (BICUBIC_AA, InterpolationMode.BICUBIC, True),
        ):
            tables[name]["torchvision"] = lambda mode=mode, antialias=antialias: tvf.resize(
                chw, [HEIGHT, WIDTH], interpolation=mode, antialias=antialias
            )
    return tables


if __name__ == "__main__":
    for name, fns in runners().items():
        print_table(f"Resize 258x195 to {WIDTH}x{HEIGHT}, {name}, 1 thread", compare(fns))
