#!/usr/bin/env python3
"""Pixel-level correctness check: kornia-rs GPU kernels vs OpenCV reference.

Runs the CUDA dump examples, then compares their output against cv2
pixel-by-pixel.

Build first:
    cargo build --features cuda --release \
        --example dump_cuda_resize \
        --example dump_cuda_warp_affine \
        --example dump_cuda_morphology

Run from repo root:
    python3 crates/kornia-imgproc/examples/check_correctness_cuda.py

Algorithm notes
---------------
resize bilinear  — half-pixel alignment (dx+0.5)*scale-0.5, clamped taps.
                   Matches cv2.INTER_LINEAR exactly (both use BORDER_REPLICATE
                   internally for the 2-tap edge case).

resize nearest   — round((dx+0.5)*scale-0.5), clamped. The reference
                   uses floor(dx*scale), without the half-pixel offset, so the
                   kernels differ and the rows are report-only.

resize bicubic   — Our kernel uses Keys' cubic interpolation with a=-0.5 and
                   half-pixel alignment. The reference uses a=-0.75, so the
                   kernels differ. We report max error for information only
                   and no pass/fail threshold is applied.

resize lanczos   — Our kernel is Lanczos-3 (3-lobe, 6-tap separable).
                   cv2.INTER_LANCZOS4 is Lanczos-4 (4-lobe, 8-tap 2D).
                   DIFFERENT KERNEL — results will diverge. We report max error
                   for information only; no pass/fail threshold applied.

warp bilinear    — Centre-pixel OOB → zero (BORDER_CONSTANT). The +1 tap at
                   source edges is clamped to the last row/column (BORDER_REPLICATE),
                   mirroring the CPU warp_affine inner loop.
                   cv2 warpAffine uses BORDER_CONSTANT for both, so pixels whose
                   bilinear stencil touches the source border differ. Identity and
                   interior pixels match cv2 closely; edge-touching pixels do not.

warp nearest     — Centre-pixel OOB → zero, rounded tap clamped into [0, src-1].
                   Matches cv2.INTER_NEAREST.

warp bicubic     — Our kernel uses Keys' cubic interpolation with a=-0.5 and
                   BORDER_REPLICATE for OOB 4×4 taps. The reference uses
                   a=-0.75 and BORDER_CONSTANT=0, so the kernels differ.
                   The identity case keeps its 3e-4 check; non-identity cases
                   report the maximum error only.

warp lanczos     — Our kernel is Lanczos-3 (6-tap 2D).
                   cv2.INTER_LANCZOS4 is Lanczos-4 (8-tap 2D). REPORT ONLY.
"""

import json
import math
import subprocess
import sys

import cv2
import numpy as np

from correctness_helpers import ramp, report

RESIZE_BIN = "./target/release/examples/dump_cuda_resize"
WARP_BIN   = "./target/release/examples/dump_cuda_warp_affine"
MORPH_BIN  = "./target/release/examples/dump_cuda_morphology"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_rust_resize(mode: str, sw: int, sh: int, dw: int, dh: int) -> np.ndarray:
    out = subprocess.run(
        [RESIZE_BIN, mode, str(sw), str(sh), str(dw), str(dh)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    return np.array(d["pixels"], dtype=np.float32).reshape(dh, dw, 3)


def run_rust_warp(mode: str, w: int, h: int, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns (gpu_pixels, forward_matrix_2x3)."""
    out = subprocess.run(
        [WARP_BIN, mode, str(w), str(h), str(angle)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    pixels = np.array(d["pixels"], dtype=np.float32).reshape(h, w, 3)
    m = np.array(d["m"], dtype=np.float64).reshape(2, 3)
    return pixels, m


def run_rust_morphology(operation: str, w: int, h: int) -> dict:
    out = subprocess.run(
        [MORPH_BIN, operation, str(w), str(h)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def rotation_matrix_cv(w: int, h: int, angle_deg: float) -> np.ndarray:
    cx, cy = w / 2.0, h / 2.0
    return cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)


# ---------------------------------------------------------------------------
# Resize checks
# ---------------------------------------------------------------------------

def check_resize() -> bool:
    """Compare kornia-rs CUDA resize output with the OpenCV reference.

    Nearest and bicubic use different coordinate conventions or interpolation
    kernels, so those rows are report-only. Bilinear rows retain their
    configured pass/fail thresholds.
    """
    print("\n=== resize vs cv2 ===")
    all_ok = True

    # tol=None → report max error only, no pass/fail threshold.
    #
    # nearest: kornia-rs uses round((dst + 0.5) * scale - 0.5), clamped.
    #          cv2.INTER_NEAREST uses floor(dst*scale) — no half-pixel offset.
    #          Convention mismatch, not a bug. Yields ~1-pixel shift for integer scales.
    #
    # bicubic: kornia-rs uses a=-0.5, while cv2.INTER_CUBIC uses a=-0.75.
    #          The different cubic kernels can differ at interior pixels as well
    #          as at the borders. Border handling can introduce additional
    #          differences, especially when upscaling produces more OOB taps.
    cases = [
        # (mode,  sw,  sh,  dw,  dh,  cv2_interp,              tol,   interior)
        ("bilinear", 64, 48, 32, 24, cv2.INTER_LINEAR,  2e-5,  False),
        ("bilinear", 32, 24, 64, 48, cv2.INTER_LINEAR,  2e-5,  False),  # upscale
        ("nearest",  64, 48, 32, 24, cv2.INTER_NEAREST, None,  False),  # convention diff
        ("nearest",  64, 48, 21, 16, cv2.INTER_NEAREST, None,  False),  # convention diff
        ("bicubic",  64, 48, 32, 24, cv2.INTER_CUBIC,   None,  False),  # report-only: kernel diff
        ("bicubic",  32, 24, 64, 48, cv2.INTER_CUBIC,   None,  False),  # report-only: kernel diff
        ("lanczos",  64, 48, 32, 24, cv2.INTER_LANCZOS4, None, False),  # diff kernel
    ]

    for mode, sw, sh, dw, dh, interp, tol, interior in cases:
        n_src = sw * sh * 3
        src_np = ramp(n_src).reshape(sh, sw, 3)

        gpu = run_rust_resize(mode, sw, sh, dw, dh)
        ref = cv2.resize(src_np, (dw, dh), interpolation=interp)

        label = f"{mode:8}  {sw}×{sh}→{dw}×{dh}"
        ok = report(label, gpu, ref, tol, interior_only=interior)
        all_ok = all_ok and ok

    return all_ok


# ---------------------------------------------------------------------------
# Warp-affine checks
# ---------------------------------------------------------------------------

CV2_INTERP = {
    "bilinear": cv2.INTER_LINEAR,
    "nearest":  cv2.INTER_NEAREST,
    "bicubic":  cv2.INTER_CUBIC,
    "lanczos":  cv2.INTER_LANCZOS4,
}

def check_warp() -> bool:
    """Compare kornia-rs CUDA warp-affine output with the OpenCV reference.

    Bicubic and Lanczos use different kernels from the OpenCV reference and
    are report-only, except the bicubic identity case, which keeps its 3e-4
    tolerance. Rotated bilinear cases are report-only too, because the border
    handling differs. Identity bilinear and all nearest cases have a threshold.
    """
    print("\n=== warp-affine vs cv2 ===")
    all_ok = True

    # bilinear non-identity: the +1 bilinear tap at source edges uses BORDER_REPLICATE
    # (matches our CPU warp_affine), while cv2 warpAffine uses BORDER_CONSTANT=0.
    # Pixels whose stencil touches the source border will differ; those far from any
    # source edge match within floating-point tolerance. Identity is exact because
    # integer source coordinates carry zero fractional weight on the replicated tap.
    #
    # bicubic non-identity: kornia-rs uses a=-0.5 and BORDER_REPLICATE for
    # OOB 4×4 taps, while cv2 warpAffine uses a=-0.75 and BORDER_CONSTANT=0.
    # The different cubic kernels can differ at interior pixels as well as at
    # the borders. Border handling can introduce additional edge differences.
    # Identity transform has no OOB taps and uses the 3e-4 tolerance above.
    cases = [
        # (mode,      w,   h,  angle,  tol,    interior)
        ("bilinear",  64,  64,   0.0,  2e-5,   False),   # identity — exact
        ("bilinear",  64,  64,  45.0,  None,   False),   # BORDER_REPLICATE vs cv2's BORDER_CONSTANT
        ("bilinear", 128,  96,  30.0,  None,   False),   # BORDER_REPLICATE vs cv2's BORDER_CONSTANT
        ("nearest",   64,  64,   0.0,  1e-6,   False),
        ("nearest",   64,  64,  90.0,  1e-6,   False),
        ("bicubic",   64,  64,   0.0,  3e-4,   False),   # identity — no border effect
        ("bicubic",   64,  64,  30.0,  None,   False),   # kernel and border diff, report only
        ("lanczos",   64,  64,  30.0,  None,   False),   # diff kernel, report only
    ]

    for mode, w, h, angle, tol, interior in cases:
        n = w * h * 3
        src_np = ramp(n).reshape(h, w, 3)

        gpu, m_rs = run_rust_warp(mode, w, h, angle)

        # Verify that our rotation matrix matches cv2.getRotationMatrix2D.
        m_cv = rotation_matrix_cv(w, h, angle)
        if not np.allclose(m_rs, m_cv, atol=1e-5):
            print(f"  ❌ MATRIX MISMATCH for {mode} angle={angle}")
            all_ok = False
            continue

        ref = cv2.warpAffine(
            src_np, m_cv, (w, h),
            flags=CV2_INTERP[mode],
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        label = f"{mode:8}  {w}×{h}  angle={angle:5.1f}°"
        ok = report(label, gpu, ref, tol, interior_only=interior)
        all_ok = all_ok and ok

    return all_ok


# ---------------------------------------------------------------------------
# Morphology checks
# ---------------------------------------------------------------------------

def check_morphology() -> bool:
    print("\n=== morphology vs cv2 ===")
    all_ok = True
    kernel = np.ones((3, 3), dtype=np.uint8)

    for operation in ("dilate", "erode"):
        width, height = 65, 43
        result = run_rust_morphology(operation, width, height)
        source = np.array(result["source"], dtype=np.uint8).reshape(height, width)
        cpu = np.array(result["cpu"], dtype=np.uint8).reshape(height, width)
        gpu = np.array(result["gpu"], dtype=np.uint8).reshape(height, width)

        op = cv2.dilate if operation == "dilate" else cv2.erode
        reference = op(source, kernel, borderType=cv2.BORDER_REPLICATE)
        cpu_equal = np.array_equal(cpu, reference)
        gpu_equal = np.array_equal(gpu, reference)
        cpu_gpu_equal = np.array_equal(cpu, gpu)
        print(
            f"  {operation:7} {width}x{height}: "
            f"CPU==CUDA {cpu_gpu_equal}  CPU==OpenCV {cpu_equal}  "
            f"CUDA==OpenCV {gpu_equal}"
        )
        if not (cpu_equal and gpu_equal and cpu_gpu_equal):
            all_ok = False
            print(
                f"    mismatches: CPU/OpenCV={np.count_nonzero(cpu != reference)} "
                f"CUDA/OpenCV={np.count_nonzero(gpu != reference)}"
            )

    return all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def check_bins() -> bool:
    ok = True
    for path in (RESIZE_BIN, WARP_BIN, MORPH_BIN):
        try:
            subprocess.run([path, "--help"], capture_output=True)
        except FileNotFoundError:
            print(f"Binary not found: {path}")
            print("Build with: cargo build --features cuda --release "
                "--example dump_cuda_resize --example dump_cuda_warp_affine "
                "--example dump_cuda_morphology")
            ok = False
    return ok


if __name__ == "__main__":
    if not check_bins():
        sys.exit(1)

    r_ok = check_resize()
    w_ok = check_warp()
    m_ok = check_morphology()

    print()
    if r_ok and w_ok and m_ok:
        print("✅  ALL CHECKS PASSED")
    else:
        print("❌  SOME CHECKS FAILED — see above")
    sys.exit(0 if (r_ok and w_ok and m_ok) else 1)
