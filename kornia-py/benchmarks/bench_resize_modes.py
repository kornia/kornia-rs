"""Bench resize across interpolation modes vs OpenCV."""
import itertools

import numpy as np
import cv2

from kornia_rs.image import Image

from _bench import bench as _bench_fn


def bench(fn, n=None, warmup=None):
    return _bench_fn(fn).min_ms


modes = [
    ("bilinear", "bilinear", cv2.INTER_LINEAR),
    ("bicubic",  "bicubic",  cv2.INTER_CUBIC),
    ("lanczos",  "lanczos",  cv2.INTER_LANCZOS4),
    ("nearest",  "nearest",  cv2.INTER_NEAREST),
]

for (h, w), channels in itertools.product([(480, 640), (1080, 1920)], [1, 3, 4]):
    data = np.random.randint(0, 256, (h, w, channels), dtype=np.uint8)
    img = Image.frombuffer(data)  # zero-copy wrap
    for tw, th, desc in [
        (w // 2, h // 2, "0.5x"),
        (224, 224, "224²"),
        (w * 2, h * 2, "2x up"),
    ]:
        print(f"\n{w}x{h}x{channels} → {tw}x{th} ({desc})")
        for name, kmode, cvmode in modes:
            k = bench(lambda: img.resize(width=tw, height=th, interpolation=kmode))
            c = bench(lambda: cv2.resize(data, (tw, th), interpolation=cvmode))
            ratio = c / k if k > 0 else 0
            flag = "✓" if k < c else "✗"
            print(f"  {name:10s} k={k:7.3f}ms  cv={c:7.3f}ms  ratio={ratio:.2f}x {flag}")
