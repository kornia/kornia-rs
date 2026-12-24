"""Shared input and reporting for the image correctness checkers."""

import numpy as np

PASS = "\033[32m✅ PASS\033[0m"
FAIL = "\033[31m❌ FAIL\033[0m"
INFO = "\033[33m⚠  INFO\033[0m"


def ramp(n_elements: int) -> np.ndarray:
    """Same ramp as the Rust examples: arange(N) / (N-1), f32."""
    return (np.arange(n_elements, dtype=np.float64) / max(n_elements - 1, 1)).astype(np.float32)


def report(
    label: str,
    gpu: np.ndarray,
    ref: np.ndarray,
    tol: float | None,
    interior_only: bool = False,
    *,
    label_width: int = 48,
) -> bool:
    """Print absolute errors and check the maximum against tol.

    With tol=None the comparison is informational and always returns True.
    """
    if interior_only:
        h, w = gpu.shape[:2]
        m = max(1, int(min(h, w) * 0.1))
        gpu_c = gpu[m : h - m, m : w - m]
        ref_c = ref[m : h - m, m : w - m]
        tag = " (interior)"
    else:
        gpu_c, ref_c, tag = gpu, ref, ""

    diff = np.abs(gpu_c.astype(np.float64) - ref_c.astype(np.float64))
    max_err = float(diff.max())
    mean_err = float(diff.mean())

    if tol is None:
        status = INFO
        verdict = f"max={max_err:.2e}  mean={mean_err:.2e}{tag}  (report only)"
        ok = True
    else:
        ok = max_err <= tol
        status = PASS if ok else FAIL
        verdict = f"max={max_err:.2e}  mean={mean_err:.2e}{tag}  tol={tol:.0e}"

    print(f"  {status}  {label:<{label_width}}  {verdict}")
    return ok
