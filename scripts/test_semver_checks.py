#!/usr/bin/env python3
"""Unit tests for scripts/semver_checks.py."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import semver_checks  # noqa: E402


class TestSemverChecks(unittest.TestCase):
    def test_parse_publish_order(self):
        order = semver_checks.parse_publish_order()
        self.assertIn("kornia-algebra", order)
        self.assertEqual(order[-1], "kornia")
        self.assertEqual(order.count("kornia"), 1)
        self.assertNotIn("kornia-vlm", order)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "release.sh"
            p.write_text(
                'PUBLISH_ORDER=(\n  # tier 0 (leaf)\n  "crate-a"\n'
                "  'crate-b' # inline (comment)\n)\nOTHER=(ignored)\n",
                encoding="utf-8",
            )
            self.assertEqual(semver_checks.parse_publish_order(p), ["crate-a", "crate-b"])
            for body in ("echo hi\n", "PUBLISH_ORDER=(\n  a\n", "PUBLISH_ORDER=(\n  # c\n)\n"):
                p.write_text(body, encoding="utf-8")
                with self.assertRaises(ValueError):
                    semver_checks.parse_publish_order(p)

    def test_discover_non_system_features(self):
        self.assertEqual(
            semver_checks.discover_crate_features("kornia")[0],
            ["arrow", "bincode", "cuda", "serde", "turbojpeg"],
        )
        self.assertEqual(semver_checks.discover_crate_features("kornia-oxide-kernels")[0], ["cuda"])
        self.assertEqual(
            semver_checks.discover_crate_features("kornia-tensor")[0],
            ["bincode", "cuda", "dlpack", "metal", "rayon", "serde", "std"],
        )
        self.assertEqual(semver_checks.discover_crate_features("kornia-io")[0], ["turbojpeg"])
        self.assertEqual(
            semver_checks.discover_crate_features("kornia-imgproc")[0], ["cuda", "metal", "rayon"]
        )

    def test_touched_publishable_crates_and_fragments(self):
        order = ["kornia-algebra", "kornia-image", "kornia-imgproc", "kornia-calib"]
        changed = {
            "crates/kornia-calib/src/lib.rs", "crates/kornia-algebra/Cargo.toml",
            "crates/kornia-algebra/src/lib.rs", "crates/kornia/src/lib.rs",
            "crates/kornia-vlm/src/lib.rs", "docs/guide.md", "crates/README.md",
        }
        self.assertEqual(
            semver_checks.touched_publishable_crates(changed, order),
            ["kornia-algebra", "kornia-calib"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cd = root / "changelog.d"
            cd.mkdir()
            (cd / "123.breaking.md").write_text("Removed API.\n", encoding="utf-8")
            (cd / "123.added.md").write_text("Added API.\n", encoding="utf-8")
            (cd / "124.breaking.md").write_text("   \n\t ", encoding="utf-8")
            for paths, pr, expected in (
                ({"changelog.d/123.breaking.md"}, 123, True),
                ({"changelog.d/123.added.md"}, 123, False),
                ({"crates/kornia-algebra/src/lib.rs"}, 123, False),
                ({"changelog.d/999.breaking.md"}, 999, False),
                ({"changelog.d/123.breaking.md"}, None, False),
                ({"changelog.d/124.breaking.md"}, 124, False),
            ):
                with self.subTest(paths=paths, pr=pr):
                    self.assertEqual(semver_checks.has_breaking_fragment(paths, pr, root), expected)

    def test_evaluate_results_matrix(self):
        cases = [
            ({"kornia-algebra": 0}, False, 0), ({"kornia-algebra": 100}, False, 1),
            ({"kornia-algebra": 100}, True, 0), ({"kornia-algebra": 1}, False, 1),
            ({"kornia-algebra": 1}, True, 1), ({"kornia-algebra": 101}, True, 1),
            ({"kornia-algebra": 127}, True, 1),
            ({"kornia-algebra": 100, "kornia-image": 101}, True, 1),
        ]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            for results, has_frag, expected in cases:
                self.assertEqual(semver_checks.evaluate_results(results, has_frag, 42), expected)

    def test_run_semver_checks_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir(parents=True)
            (root / "scripts" / "release_rust.sh").write_text(
                "PUBLISH_ORDER=(\n  kornia-algebra\n  kornia-new\n)\n", encoding="utf-8",
            )
            for crate in ("kornia-algebra", "kornia-new"):
                cdir = root / "crates" / crate
                cdir.mkdir(parents=True)
                (cdir / "Cargo.toml").write_text(
                    f'[package]\nname = "{crate}"\n[features]\ncuda = []\n', encoding="utf-8",
                )
            (root / "changelog.d").mkdir()
            (root / "changelog.d" / "55.breaking.md").write_text("Break.\n", encoding="utf-8")
            cmds: list[list[str]] = []

            def fake_subproc(cmd: list[str], **_kw) -> subprocess.CompletedProcess[str]:
                sub = cmd[1] if cmd[0] == "git" else None
                if sub == "merge-base":
                    return subprocess.CompletedProcess(cmd, 0, "deadbeef12345678\n", "")
                if sub == "diff":
                    self.assertIn("--no-renames", cmd)
                    return subprocess.CompletedProcess(cmd, 0, self._diff_text, "")
                if sub == "cat-file":
                    return subprocess.CompletedProcess(cmd, int("kornia-new" in cmd[3]), "", "")
                if sub == "show":
                    return subprocess.CompletedProcess(cmd, 0, self._base_toml, "")
                cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, self._cargo_rc, "", "")

            self._base_toml, self._cargo_rc = "[features]\ncuda = []\n", 100
            buf = io.StringIO()
            kw = dict(base_ref="origin/main", root=root,
                      release_script=root / "scripts" / "release_rust.sh")
            with (
                mock.patch("semver_checks.subprocess.run", side_effect=fake_subproc),
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf),
            ):
                self._diff_text = "crates/kornia-algebra/src/lib.rs\ncrates/kornia-new/src/lib.rs\n"
                rc1 = semver_checks.run_semver_checks(pr_number=99, **kw)
                self.assertEqual((rc1, len(cmds)), (1, 1))
                for flag in ("--release-type", "minor", "--features", "cuda"):
                    self.assertIn(flag, cmds[0])
                cmds.clear()
                self._diff_text = "crates/kornia-algebra/src/lib.rs\nchangelog.d/55.breaking.md\n"
                rc2 = semver_checks.run_semver_checks(pr_number=55, **kw)
                ran_rc2 = len(cmds)
                cmds.clear()
                self._diff_text = "crates/kornia-new/src/lib.rs\n"
                rc3 = semver_checks.run_semver_checks(**kw)
                rc4 = semver_checks.run_semver_checks(
                    crates_override=["kornia-algebra"], dry_run=True, **kw,
                )
                self.assertEqual((rc2, ran_rc2, rc3, rc4, cmds), (0, 1, 0, 0, []))
                with self.assertRaises(ValueError):
                    semver_checks.run_semver_checks(crates_override=["kornia-vlm"], **kw)
                self._base_toml, self._cargo_rc = "[features]\ndefault = []\ncuda = []\nserde = []\n", 0
                self._diff_text = "crates/kornia-algebra/Cargo.toml\n"
                rc5 = semver_checks.run_semver_checks(pr_number=99, **kw)
                self.assertIn("removed Cargo feature(s): serde\n", buf.getvalue())
                self._diff_text = "crates/kornia-algebra/Cargo.toml\nchangelog.d/55.breaking.md\n"
                rc6 = semver_checks.run_semver_checks(pr_number=55, **kw)
                self.assertEqual((rc5, rc6), (1, 0))
                (root / "crates" / "kornia-algebra" / "Cargo.toml").write_text('[package]\nname = "a"\n', "utf-8")
                self.assertEqual(
                    semver_checks.discover_crate_features("kornia-algebra", "deadbeef", root),
                    ([], [], ["cuda", "serde"]),
                )

    def test_removed_excluded_feature_is_semver_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir(parents=True)
            (root / "scripts" / "release_rust.sh").write_text(
                "PUBLISH_ORDER=(\n  kornia-io\n)\n", encoding="utf-8",
            )
            cdir = root / "crates" / "kornia-io"
            cdir.mkdir(parents=True)
            (cdir / "Cargo.toml").write_text(
                '[package]\nname = "kornia-io"\n[features]\nturbojpeg = []\n',
                encoding="utf-8",
            )
            (root / "changelog.d").mkdir()
            (root / "changelog.d" / "77.breaking.md").write_text(
                "Removed gstreamer feature.\n", encoding="utf-8",
            )
            base_toml = (
                '[features]\ndefault = []\ngstreamer = []\nturbojpeg = []\n'
            )

            def fake_subproc(cmd: list[str], **_kw) -> subprocess.CompletedProcess[str]:
                sub = cmd[1] if cmd[0] == "git" else None
                if sub == "merge-base":
                    return subprocess.CompletedProcess(cmd, 0, "deadbeef12345678\n", "")
                if sub == "diff":
                    return subprocess.CompletedProcess(cmd, 0, self._diff_text, "")
                if sub == "cat-file":
                    return subprocess.CompletedProcess(cmd, 0, "", "")
                if sub == "show":
                    return subprocess.CompletedProcess(cmd, 0, base_toml, "")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch("semver_checks.subprocess.run", side_effect=fake_subproc):
                self.assertEqual(
                    semver_checks.discover_crate_features("kornia-io", "deadbeef", root),
                    (["turbojpeg"], [], ["gstreamer"]),
                )
            buf = io.StringIO()
            kw = dict(
                base_ref="origin/main",
                root=root,
                release_script=root / "scripts" / "release_rust.sh",
            )
            with (
                mock.patch("semver_checks.subprocess.run", side_effect=fake_subproc),
                contextlib.redirect_stdout(buf),
                contextlib.redirect_stderr(buf),
            ):
                self._diff_text = "crates/kornia-io/Cargo.toml\n"
                rc_fail = semver_checks.run_semver_checks(pr_number=99, **kw)
                self.assertEqual(rc_fail, 1)
                self.assertIn("removed Cargo feature(s): gstreamer", buf.getvalue())
                self._diff_text = "crates/kornia-io/Cargo.toml\nchangelog.d/77.breaking.md\n"
                rc_pass = semver_checks.run_semver_checks(pr_number=77, **kw)
                self.assertEqual(rc_pass, 0)

    def test_removed_crate_and_publish_order_drop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir(parents=True)
            rel_script = root / "scripts" / "release_rust.sh"
            rel_script.write_text(
                "PUBLISH_ORDER=(\n  kornia-algebra\n  kornia-gone\n)\n", encoding="utf-8",
            )
            c_alg = root / "crates" / "kornia-algebra"
            c_alg.mkdir(parents=True)
            (c_alg / "Cargo.toml").write_text('[package]\nname = "kornia-algebra"\n', "utf-8")
            (root / "changelog.d").mkdir()
            (root / "changelog.d" / "88.breaking.md").write_text("Removed crate.\n", "utf-8")

            base_release = "PUBLISH_ORDER=(\n  kornia-algebra\n  kornia-gone\n)\n"
            base_release_rc = 0
            diff_text = "crates/kornia-gone/Cargo.toml\n"
            missing_at_base: set[str] = set()
            cargo_cmds: list[list[str]] = []

            def fake_subproc(cmd: list[str], **_kw) -> subprocess.CompletedProcess[str]:
                sub = cmd[1] if cmd[0] == "git" else None
                if sub == "merge-base":
                    return subprocess.CompletedProcess(cmd, 0, "deadbeef12345678\n", "")
                if sub == "diff":
                    return subprocess.CompletedProcess(cmd, 0, diff_text, "")
                if sub == "cat-file":
                    missing = any(c in cmd[3] for c in missing_at_base)
                    return subprocess.CompletedProcess(cmd, int(missing), "", "")
                if sub == "show":
                    if cmd[2].endswith(":scripts/release_rust.sh"):
                        return subprocess.CompletedProcess(cmd, base_release_rc, base_release, "")
                    return subprocess.CompletedProcess(cmd, 0, '[package]\nname = "a"\n', "")
                cargo_cmds.append(cmd)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            kw = dict(base_ref="origin/main", root=root, release_script=rel_script)
            buf = io.StringIO()
            with (
                mock.patch("semver_checks.subprocess.run", side_effect=fake_subproc),
                contextlib.redirect_stdout(buf),
                contextlib.redirect_stderr(buf),
            ):
                # 1. Cargo.toml removed in HEAD -> fails without breaking.md, passes with it.
                self.assertEqual(semver_checks.run_semver_checks(pr_number=99, **kw), 1)
                self.assertIn(
                    "SemVer break in kornia-gone: publishable crate removed or dropped",
                    buf.getvalue(),
                )
                diff_text = "crates/kornia-gone/Cargo.toml\nchangelog.d/88.breaking.md\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=88, **kw), 0)
                self.assertEqual(cargo_cmds, [])

                # 2. Dropped from PUBLISH_ORDER (Cargo.toml still exists, crate untouched).
                c_gone = root / "crates" / "kornia-gone"
                c_gone.mkdir(parents=True)
                (c_gone / "Cargo.toml").write_text('[package]\nname = "kornia-gone"\n', "utf-8")
                rel_script.write_text("PUBLISH_ORDER=(\n  kornia-algebra\n)\n", encoding="utf-8")
                diff_text = "scripts/release_rust.sh\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=99, **kw), 1)
                diff_text = "scripts/release_rust.sh\nchangelog.d/88.breaking.md\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=88, **kw), 0)

                # 3. --crates override: unrelated crate does not flag drop; dropped crate works.
                diff_text = "scripts/release_rust.sh\n"
                self.assertEqual(
                    semver_checks.run_semver_checks(
                        pr_number=99, crates_override=["kornia-algebra"], **kw,
                    ),
                    0,
                )
                self.assertEqual(len(cargo_cmds), 1)
                cargo_cmds.clear()
                self.assertEqual(
                    semver_checks.run_semver_checks(
                        pr_number=99, crates_override=["kornia-gone"], **kw,
                    ),
                    1,
                )
                self.assertEqual(cargo_cmds, [])

                # 4. Both dropped from PUBLISH_ORDER and Cargo.toml missing in HEAD.
                (c_gone / "Cargo.toml").unlink()
                diff_text = "scripts/release_rust.sh\ncrates/kornia-gone/Cargo.toml\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=99, **kw), 1)
                diff_text = (
                    "scripts/release_rust.sh\ncrates/kornia-gone/Cargo.toml\n"
                    "changelog.d/88.breaking.md\n"
                )
                self.assertEqual(semver_checks.run_semver_checks(pr_number=88, **kw), 0)

                # 5. Fallback when scripts/release_rust.sh did not exist at baseline_rev.
                base_release_rc = 128
                base_release = ""
                rel_script.write_text(
                    "PUBLISH_ORDER=(\n  kornia-algebra\n  kornia-gone\n)\n", encoding="utf-8",
                )
                diff_text = "crates/kornia-algebra/src/lib.rs\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=99, **kw), 0)
                self.assertEqual(len(cargo_cmds), 1)
                cargo_cmds.clear()

                # 6. Brand-new crate still skipped cleanly.
                missing_at_base.add("kornia-new")
                rel_script.write_text(
                    "PUBLISH_ORDER=(\n  kornia-algebra\n  kornia-new\n)\n", encoding="utf-8",
                )
                c_new = root / "crates" / "kornia-new"
                c_new.mkdir(parents=True)
                (c_new / "Cargo.toml").write_text('[package]\nname = "kornia-new"\n', "utf-8")
                diff_text = "scripts/release_rust.sh\ncrates/kornia-new/Cargo.toml\n"
                self.assertEqual(semver_checks.run_semver_checks(pr_number=99, **kw), 0)
                self.assertIn("Skipping kornia-new: did not exist at", buf.getvalue())
                self.assertEqual(cargo_cmds, [])


if __name__ == "__main__":
    unittest.main()
