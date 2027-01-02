"""CPU-only unit tests for the shared correctness helpers."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from correctness_helpers import check_bins, ramp, report


class CorrectnessHelpersTest(unittest.TestCase):
    def make_script(self, directory: str, name: str, body: str) -> str:
        path = Path(directory) / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
        return str(path)

    def test_check_bins_reports_missing_binary(self):
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            missing = str(Path(directory) / "missing-dump")
            result = check_bins([missing], "cargo build --example dump")

        self.assertFalse(result)
        self.assertIn("Binary not found", output.getvalue())
        self.assertIn("cargo build --example dump", output.getvalue())

    def test_check_bins_reports_startup_failure_with_stderr_tail(self):
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            binary = self.make_script(
                directory,
                "broken-dump",
                "printf 'startup detail %s\\n' 1 2 3 4 5 6 >&2\n"
                "echo 'error while loading shared libraries: libnvrtc.so' >&2\n"
                "exit 127",
            )
            result = check_bins([binary], "cargo build --example dump")

        self.assertFalse(result)
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                f"Binary found, but cannot start: {binary}",
                "startup detail 3",
                "startup detail 4",
                "startup detail 5",
                "startup detail 6",
                "error while loading shared libraries: libnvrtc.so",
            ],
        )

    def test_check_bins_reports_non_executable_binary(self):
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            binary = Path(directory) / "non-executable-dump"
            binary.write_text("#!/bin/sh\necho 'Usage: should not run' >&2\n")
            result = check_bins([str(binary)], "cargo build --example dump")

        self.assertFalse(result)
        self.assertIn("Binary found, but cannot start", output.getvalue())

    def test_check_bins_reports_missing_interpreter(self):
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            interpreter = Path(directory) / "missing-interpreter"
            binary = Path(directory) / "dump-with-missing-interpreter"
            binary.write_text(f"#!{interpreter}\n")
            binary.chmod(0o755)
            result = check_bins([str(binary)], "cargo build --example dump")

        self.assertFalse(result)
        self.assertIn("Binary found, but cannot start", output.getvalue())
        self.assertNotIn("Binary not found", output.getvalue())

    def test_check_bins_accepts_healthy_binary(self):
        output = StringIO()
        with TemporaryDirectory() as directory, redirect_stdout(output):
            binary = self.make_script(
                directory,
                "healthy-dump",
                'test "$1" = --help && echo "Usage: healthy-dump [options]" >&2\nexit 1',
            )
            result = check_bins([binary], "cargo build --example dump")

        self.assertTrue(result)
        self.assertEqual(output.getvalue(), "")

    def test_ramp_is_repeatable_float32(self):
        expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
        first = ramp(5)
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(ramp(5), first)
        np.testing.assert_array_equal(ramp(1), [0.0])
        self.assertEqual(ramp(0).size, 0)

    def check_report(self, tol):
        output = StringIO()
        with redirect_stdout(output):
            result = report("resize", np.array([0.0, 1.0]), np.zeros(2), tol)
        return result, output.getvalue()

    def test_pass_at_limit(self):
        result, output = self.check_report(1.0)
        self.assertTrue(result)
        self.assertIn("PASS", output)
        self.assertIn("max=1.00e+00  mean=5.00e-01", output)

    def test_fail_above_limit(self):
        result, output = self.check_report(0.5)
        self.assertFalse(result)
        self.assertIn("FAIL", output)

    def test_report_only_does_not_fail(self):
        result, output = self.check_report(None)
        self.assertTrue(result)
        self.assertIn("INFO", output)
        self.assertIn("(report only)", output)

    def test_report_rejects_broadcastable_shapes(self):
        gpu = np.zeros((2, 3, 1), dtype=np.float32)
        ref = np.zeros((2, 3, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Shape mismatch"):
            report("resize", gpu, ref, 0.0)

    def test_report_rejects_empty_comparisons(self):
        empty = np.empty((0, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Empty output"):
            report("resize", empty, empty, None)

        tiny = np.zeros((2, 2), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "Interior is empty"):
            report("warp", tiny, tiny, 0.0, interior_only=True)

    def test_interior_only_ignores_border(self):
        reference = np.zeros((5, 5), dtype=np.float32)
        actual = np.ones_like(reference)
        actual[1:-1, 1:-1] = 0.0
        output = StringIO()
        with redirect_stdout(output):
            full = report("warp", actual, reference, 0.0)
            interior = report("warp", actual, reference, 0.0, interior_only=True)
        self.assertFalse(full)
        self.assertTrue(interior)
        self.assertIn(" (interior)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
