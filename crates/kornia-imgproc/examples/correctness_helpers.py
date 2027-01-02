"""Shared input and reporting for the image correctness checkers."""

import subprocess
from pathlib import Path

import numpy as np

PASS = "\033[32m✅ PASS\033[0m"
FAIL = "\033[31m❌ FAIL\033[0m"
INFO = "\033[33m⚠  INFO\033[0m"


def check_bins(binary_paths: list[str], build_command: str) -> bool:
    """Check whether each dump binary exists and can start.

    A healthy dump binary prints a ``Usage:`` line to stderr and exits with
    status 1 when invoked with ``--help``. Missing binaries are reported with
    the build command, and binaries that cannot start include their stderr
    tail or OS error.
    """
    ok = True
    for path in binary_paths:
        try:
            result = subprocess.run(
                [path, "--help"],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError as exc:
            if Path(path).exists():
                print(f"Binary found, but cannot start: {path}\n{exc}")
            else:
                print(f"Binary not found: {path}\nBuild with: {build_command}")
            ok = False
            continue
        except OSError as exc:
            print(f"Binary found, but cannot start: {path}\n{exc}")
            ok = False
            continue

        if result.returncode != 1 or "Usage:" not in result.stderr:
            stderr_lines = result.stderr.rstrip().splitlines()
            if stderr_lines:
                detail = "\n".join(stderr_lines[-5:])
            else:
                detail = (
                    f"Process exited with status {result.returncode} "
                    "and produced no stderr"
                )
            print(f"Binary found, but cannot start: {path}\n{detail}")
            ok = False

    return ok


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

    With tol=None, report errors without applying a numerical limit.
    Raise ValueError if shapes differ or the comparison region is empty.
    """
    if gpu.shape != ref.shape:
        raise ValueError(
            f"Shape mismatch for {label}: GPU {gpu.shape}, reference {ref.shape}"
        )
    if gpu.size == 0:
        raise ValueError(f"Empty output for {label}")

    if interior_only:
        h, w = gpu.shape[:2]
        m = max(1, int(min(h, w) * 0.1))
        gpu_c = gpu[m : h - m, m : w - m]
        ref_c = ref[m : h - m, m : w - m]
        if gpu_c.size == 0:
            raise ValueError(f"Interior is empty for {label}: GPU shape {gpu.shape}")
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
