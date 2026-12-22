"""1080p images per second for JPEG work in a thread pool.

Run: python kornia-py/benchmarks/bench_threads.py
"""

import time
from concurrent.futures import ThreadPoolExecutor

import kornia_rs as K
import numpy as np

N = 64
ROUNDS = 5

y, x = np.mgrid[:1080, :1920]
noise = np.random.default_rng(0).integers(0, 32, (1080, 1920, 3), dtype=np.uint8)
img = np.stack([x % 256, y % 256, (x + y) % 256], -1).astype(np.uint8) // 2 + noise
jpeg = bytes(K.io.encode_image_jpegturbo(img, 90))

calls = {
    "decode": lambda _: K.io.decode_image_jpegturbo(jpeg, "rgb"),
    "encode": lambda _: K.io.encode_image_jpegturbo(img, 90),
}
for name, call in calls.items():
    for threads in (1, 2, 4):
        rates = []
        with ThreadPoolExecutor(threads) as pool:
            for _ in range(ROUNDS):
                start = time.perf_counter()
                list(pool.map(call, range(N)))
                rates.append(N / (time.perf_counter() - start))
        print(f"{name:6s} {threads} threads: median {np.median(rates):6.1f} img/s")
