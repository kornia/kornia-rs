#!/usr/bin/env python3
"""OpenCV Integral & Laplacian bench.

OPENCV_THREADS=N sets cv2.setNumThreads(N) (unset: OpenCV's default), e.g.
OPENCV_THREADS=1 to compare with kornia under RAYON_NUM_THREADS=1.
"""
import os
import time
import numpy as np
import cv2

SIZES = [(1920, 1080), (3840, 2160)]
REPS = 100
WARMUP = 30

def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]

def run_laplacian(label, w, h, data):
    for _ in range(WARMUP):
        cv2.Laplacian(data, cv2.CV_16S, ksize=3)
    samples = []
    for _ in range(REPS):
        t = time.perf_counter()
        cv2.Laplacian(data, cv2.CV_16S, ksize=3)
        samples.append(time.perf_counter() - t)

    mn, md = min(samples), median(samples)
    mu = sum(samples) / len(samples)
    pix_per_s = (w * h) / md / 1e6
    print(f"opencv,{label},{w}x{h},{mn*1e6:.1f},{md*1e6:.1f},{mu*1e6:.1f},{pix_per_s:.1f}")

def run_integral(label, w, h, data):
    for _ in range(WARMUP):
        cv2.integral(data, sdepth=cv2.CV_32S)
    samples = []
    for _ in range(REPS):
        t = time.perf_counter()
        cv2.integral(data, sdepth=cv2.CV_32S)
        samples.append(time.perf_counter() - t)

    mn, md = min(samples), median(samples)
    mu = sum(samples) / len(samples)
    pix_per_s = (w * h) / md / 1e6
    print(f"opencv,{label},{w}x{h},{mn*1e6:.1f},{md*1e6:.1f},{mu*1e6:.1f},{pix_per_s:.1f}")

def main():
    threads = os.environ.get("OPENCV_THREADS")
    if threads is not None:
        cv2.setNumThreads(int(threads))
    print(f"# opencv {cv2.__version__}, threads {cv2.getNumThreads()}")
    print("# CSV: impl,op,size,min_us,med_us,mean_us,Mpix_s")
    for w, h in SIZES:
        data = np.random.randint(0, 256, (h, w), dtype=np.uint8)
        run_laplacian("laplacian_u8_3x3", w, h, data)
        run_integral("integral_image_u8", w, h, data)
        data3 = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        run_integral("integral_image_u8_3ch", w, h, data3)

if __name__ == "__main__":
    main()
