#!/usr/bin/env python3
"""Fixture tests for kornia-py/scripts/verify_simd_kernels.sh.

Each test writes a synthetic `objdump -dC` listing and runs the verifier on it
through `--dump`, so the pass/fail rules are checked without building a wheel.
Not named `test_*.py`: kornia-py's pytest would collect it into every binding
test job, and the wheel job already runs it once.
"""
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "verify_simd_kernels.sh"

# One function per x86_64 manifest entry, with an instruction its pattern
# accepts. The SIFT kernels are the entries marked required (`!`).
X86_KERNELS = {
    "kornia_imgproc::flip::hflip_rgb_u8": "vpshufb",
    "kornia_imgproc::color::gray::rgb_to_gray_u8": "vpmaddubsw",
    "kornia_imgproc::normalize::normalize_rgb_u8": "vcvtdq2ps",
    "kornia_imgproc::features::fast::fast_block_avx2": "vpcmpeqb",
    "kornia_imgproc::features::match::hamming": "popcnt",
    "kornia_imgproc::features::sift::scalespace::column_row_avx2::<true, true>": "vfmadd231ps",
    "kornia_imgproc::features::sift::detect::prefilter_avx2::<{closure}>": "vmaxps",
}
SIFT_PATHS = {
    "features::sift::scalespace::column_row_avx2": (
        "kornia_imgproc::features::sift::scalespace::column_row_avx2::<true, true>"
    ),
    "features::sift::detect::prefilter_avx2": (
        "kornia_imgproc::features::sift::detect::prefilter_avx2::<{closure}>"
    ),
}

# Above the script's GLOBAL_FLOOR, so the global check passes on its own: the
# case where unrelated kernels hide a missing one.
FILLER_LINES = 60


def listing(functions):
    """`objdump -dC` text: a header, body lines, then a blank line, per function."""
    out = []
    addr = 0x1000

    def function(name, mnemonics):
        nonlocal addr
        out.append(f"{addr:016x} <{name}>:")
        for m in mnemonics:
            out.append(f"    {addr:x}:\t{m}  %ymm0,%ymm1,%ymm2")
            addr += 4
        out.append("")

    function("kornia_imgproc::other::filler", ["vpxor"] * FILLER_LINES)
    for name, mnemonic in functions.items():
        function(name, ["mov", mnemonic, "ret"])
    return "\n".join(out) + "\n"


class TestVerifySimdKernels(unittest.TestCase):
    def run_verifier(self, functions):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "dis.txt"
            dump.write_text(listing(functions))
            return subprocess.run(
                ["bash", str(SCRIPT), "--dump", "x86_64", str(dump)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_every_kernel_present_passes(self):
        r = self.run_verifier(X86_KERNELS)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for path in SIFT_PATHS:
            self.assertIn(f"ok   x86_64: {path}", r.stdout)

    def test_missing_sift_kernel_fails(self):
        for path, symbol in SIFT_PATHS.items():
            with self.subTest(missing=path):
                kernels = {k: v for k, v in X86_KERNELS.items() if k != symbol}
                r = self.run_verifier(kernels)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn(f"required kernel '{path}' not present", r.stdout)

    def test_both_sift_kernels_missing_fails(self):
        kernels = {k: v for k, v in X86_KERNELS.items() if k not in SIFT_PATHS.values()}
        r = self.run_verifier(kernels)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_sift_kernel_without_simd_fails(self):
        symbol = SIFT_PATHS["features::sift::detect::prefilter_avx2"]
        r = self.run_verifier({**X86_KERNELS, symbol: "maxss"})
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertIn("present but no body matches", r.stdout)

    def test_prefilter_with_out_of_line_helper_passes(self):
        # `vmaxps` then lives in `block_max_min_avx2`; the prefilter keeps
        # its own `vmovmskps`.
        symbol = SIFT_PATHS["features::sift::detect::prefilter_avx2"]
        r = self.run_verifier({**X86_KERNELS, symbol: "vmovmskps"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_missing_unmarked_kernel_only_warns(self):
        kernels = {
            k: v for k, v in X86_KERNELS.items() if k != "kornia_imgproc::flip::hflip_rgb_u8"
        }
        r = self.run_verifier(kernels)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("::warning::x86_64: no function path 'flip::hflip_rgb_u8'", r.stdout)


if __name__ == "__main__":
    unittest.main()
