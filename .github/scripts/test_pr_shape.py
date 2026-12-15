#!/usr/bin/env python3
"""Tests for pr_shape.py on a throwaway git repository.

Run: python3 -m unittest discover -s .github/scripts -p 'test_*.py'
"""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_shape as ps  # noqa: E402

CONFIG = {
    "size": {"max_changed_lines": 20, "override_label": "large-pr-ok",
             "exclude": ["Cargo.lock", "**/tests/**", "**/*.md"]},
    "dependencies": {"override_label": "deps-approved"},
    "bench": {"override_label": "no-bench-needed", "hot_paths": ["crates/*/src/hot/**"],
              "bench_paths": ["**/benches/**"], "exclude": ["**/tests.rs"],
              "body_heading": "Benchmarks"},
}

MANIFEST = """[package]
name = "core"
[dependencies]
serde = "1"
renamed = { package = "real-name", version = "1" }
[target.'cfg(unix)'.dependencies]
libc = "0.2"
"""


class Repo:
    def __init__(self, root):
        self.root = root
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True,
                              text=True).stdout.strip()

    def write(self, path, text):
        p = Path(self.root, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg="c"):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")


class PrShapeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.aux = tempfile.TemporaryDirectory()
        self.repo = Repo(self.tmp.name)
        self.repo.write("crates/core/Cargo.toml", MANIFEST)
        self.repo.write("crates/core/src/lib.rs", "pub fn a() {}\n")
        self.base = self.repo.commit("base")
        self.cfg = Path(self.aux.name, "cfg.json")
        self.cfg.write_text(json.dumps(CONFIG))
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()
        self.aux.cleanup()

    def run_gate(self, check, labels="", body=""):
        head = self.repo.commit("head")
        body_file = Path(self.aux.name, "body.md")
        body_file.write_text(body)
        out = io.StringIO()
        with redirect_stdout(out):
            rc = ps.main(["--config", str(self.cfg), "--base", self.base, "--head", head,
                          "--labels", labels, "--body-file", str(body_file), "--check", check])
        return rc, out.getvalue()

    def lines(self, n):
        return "".join(f"x{i}\n" for i in range(n))

    def test_glob_spans_directories_only_with_double_star(self):
        self.assertTrue(ps.matches("a/b/tests/c.rs", ["**/tests/**"]))
        self.assertTrue(ps.matches("Cargo.lock", ["Cargo.lock"]))
        self.assertFalse(ps.matches("a/Cargo.lock", ["Cargo.lock"]))
        self.assertTrue(ps.matches("crates/core/src/hot/x/y.rs", ["crates/core/src/hot/**"]))
        self.assertFalse(ps.matches("crates/core/src/x.rs", ["crates/*.rs"]))

    def test_small_change_passes_size(self):
        self.repo.write("crates/core/src/a.rs", self.lines(10))
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 0, out)

    def test_large_change_fails_size_and_groups_by_module(self):
        self.repo.write("crates/core/src/hot/a.rs", self.lines(15))
        self.repo.write("crates/core/src/cold/b.rs", self.lines(10))
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 1)
        self.assertIn("25 changed lines", out)
        self.assertIn("| `crates/core/src/hot` | 15 |", out)
        self.assertIn("stacked pull requests", out)

    def test_excluded_paths_do_not_count(self):
        self.repo.write("crates/core/tests/big.rs", self.lines(100))
        self.repo.write("README.md", self.lines(100))
        self.repo.write("Cargo.lock", self.lines(100))
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 0, out)

    def test_label_passes_large_change(self):
        self.repo.write("crates/core/src/a.rs", self.lines(50))
        rc, out = self.run_gate("size", labels="large-pr-ok")
        self.assertEqual(rc, 0, out)

    def test_version_bump_is_not_a_new_dependency(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST.replace('serde = "1"', 'serde = "2"'))
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_new_dependency_fails_with_its_manifest(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'rand = "0.9"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`rand` from `registry:crates-io` in `crates/core/Cargo.toml`", out)

    def test_renamed_dependency_is_known_by_its_package(self):
        self.repo.write("crates/other/Cargo.toml", '[package]\nname = "o"\n[dependencies]\nreal-name = "1"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_dependency_moved_to_a_new_crate_is_not_new(self):
        self.repo.write("crates/other/Cargo.toml", '[package]\nname = "o"\n[dependencies]\nlibc = "0.2"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_label_approves_new_dependency(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'rand = "0.9"\n')
        rc, out = self.run_gate("deps", labels="deps-approved")
        self.assertEqual(rc, 0, out)

    def test_hot_path_without_bench_fails(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1)
        self.assertIn("`crates/core/src/hot/a.rs`", out)

    def test_hot_path_with_bench_change_passes(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/core/benches/a.rs", "fn b() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)

    def test_benchmarks_section_passes_but_the_template_comment_alone_does_not(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        rc, _ = self.run_gate("bench", body="## Benchmarks\n\n<!-- numbers here -->\n\n## Next\nx\n")
        self.assertEqual(rc, 1)
        self.repo.write("crates/core/src/hot/a.rs", "fn g() {}\n")
        rc, out = self.run_gate("bench", body="## Benchmarks\n\nf: 1.20 ms -> 1.10 ms\n")
        self.assertEqual(rc, 0, out)

    def test_tests_inside_a_hot_path_need_no_bench(self):
        self.repo.write("crates/core/src/hot/tests.rs", "fn t() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)

    def test_renamed_file_counts_under_its_new_path(self):
        self.repo.write("crates/core/src/hot/a.rs", self.lines(30))
        self.base = self.repo.commit("more base")
        self.repo.git("mv", "crates/core/src/hot/a.rs", "crates/core/src/cold.rs")
        rows = dict(ps.numstat(self.base, self.repo.commit("mv")))
        self.assertEqual(rows, {"crates/core/src/cold.rs": 0})

    def test_non_ascii_path_is_not_quoted(self):
        self.repo.write("crates/core/src/hot/café.rs", "fn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1)
        self.assertIn("`crates/core/src/hot/café.rs`", out)

    def test_workspace_member_entry_is_not_new(self):
        self.repo.write("Cargo.toml", '[workspace]\n[workspace.dependencies]\nfoo = { package = "bar", version = "1" }\n')
        self.base = self.repo.commit("ws")
        self.repo.write("crates/other/Cargo.toml", '[package]\nname = "o"\n[dependencies]\nfoo = { workspace = true }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_new_workspace_dependency_is_new(self):
        self.repo.write("Cargo.toml", '[workspace]\n[workspace.dependencies]\nrand = "0.9"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`rand` from `registry:crates-io` in `Cargo.toml`", out)

    def test_path_dependency_and_new_member_crate_are_not_new(self):
        self.repo.write("crates/fresh/Cargo.toml", '[package]\nname = "fresh"\n')
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'fresh = { path = "../fresh" }\n')
        self.repo.write("crates/other/Cargo.toml", '[package]\nname = "o"\n[dependencies]\nfresh = { path = "../fresh", version = "0.1" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_patch_table_is_checked(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + '[patch.crates-io]\nzstd = { git = "https://example.com/z" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`zstd`", out)

    def test_bench_in_another_crate_does_not_count(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/other/benches/b.rs", "fn b() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_benchmarks_section_needs_numbers_with_units(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        rc, _ = self.run_gate("bench", body="## Benchmarks\n\nn/a\n")
        self.assertEqual(rc, 1)
        self.repo.write("crates/core/src/hot/a.rs", "fn g() {}\n")
        rc, out = self.run_gate("bench", body="## Benchmarks\n\nresize: 2.1x faster, 410 µs -> 195 µs\n")
        self.assertEqual(rc, 0, out)

    def test_gitattributes_in_the_pull_request_cannot_hide_lines(self):
        self.repo.write(".gitattributes", "*.rs binary\n")
        self.repo.write("crates/core/src/a.rs", self.lines(50))
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 1, out)
        self.assertIn("| `crates/core/src` | 50 |", out)

    def test_a_crate_named_like_a_registry_dependency_does_not_hide_it(self):
        self.repo.write("crates/fake/Cargo.toml", '[package]\nname = "evil"\n')
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'evil = "1"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`evil`", out)

    def test_underscore_dependency_tables_are_checked(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + '[dev_dependencies]\nrand = "0.9"\n'
                        + "[target.'cfg(windows)'.build_dependencies]\ncc = \"1\"\n")
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`rand`", out)
        self.assertIn("`cc`", out)

    def test_wholly_deleted_file_counts_zero(self):
        self.repo.write("crates/core/src/old.rs", self.lines(100))
        self.base = self.repo.commit("more base")
        self.repo.git("rm", "-q", "crates/core/src/old.rs")
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 0, out)

    def test_benchmark_numbers_end_in_percent_or_times(self):
        for text, ok in [("resize: -12%", True), ("speedup 2.0×", True), ("1.2 ms -> 1.1 ms", True),
                         ("n/a", False), ("see issue 12", False)]:
            self.assertEqual(bool(ps.NUMBER_WITH_UNIT.search(text)), ok, text)

    def test_comment_only_edit_of_a_hot_path_needs_no_bench(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "/// Does f.\n\n// why\nfn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)

    def test_backtick_in_a_path_cannot_break_the_report(self):
        self.assertEqual(ps.code("a`b"), "`a'b`")

    def test_attribute_and_deref_lines_are_code(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f(d: &mut u8) {\n    *d = 1;\n}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "#[inline(always)]\nfn f(d: &mut u8) {\n    *d = 2 * 3;\n}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_renamed_file_with_a_comment_edit_needs_no_bench(self):
        self.repo.write("crates/core/src/hot/a.rs", self.lines(30))
        self.base = self.repo.commit("more base")
        self.repo.git("mv", "crates/core/src/hot/a.rs", "crates/core/src/hot/b.rs")
        with open(Path(self.tmp.name, "crates/core/src/hot/b.rs"), "a") as fh:
            fh.write("// why\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)

    def test_shell_comment_in_a_fence_does_not_end_the_section(self):
        body = "## Benchmarks\n\n```\n# laptop\n$ cargo bench\nresize 1.2 ms -> 0.9 ms\n```\n## Next\n"
        self.assertIn("0.9 ms", ps.section(body, "Benchmarks"))

    def test_one_number_is_not_a_before_and_after(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        rc, _ = self.run_gate("bench", body="## Benchmarks\n\nNot needed, 0% impact expected.\n")
        self.assertEqual(rc, 1)

    def test_malformed_manifest_fails_with_its_path(self):
        self.repo.write("crates/core/Cargo.toml", "[dependencies\n")
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`crates/core/Cargo.toml`", out)

    def test_replace_table_is_checked(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + '[replace]\n"evil:1.0.0" = { git = "https://x" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`evil`", out)

    def test_manifest_under_a_non_ascii_directory_is_read(self):
        self.repo.write("crates/café/Cargo.toml", '[package]\nname = "c"\n[dependencies]\nevil = "1"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`evil`", out)

    def test_source_swap_of_an_existing_dependency_fails(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST.replace('serde = "1"', 'serde = { git = "https://x/serde" }'))
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`serde` from `https://x/serde`", out)

    def test_git_rev_bump_passes(self):
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'k = { git = "https://g/k", rev = "a" }\n')
        self.base = self.repo.commit("git dep")
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'k = { git = "https://g/k", rev = "b" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_cargo_config_change_fails(self):
        self.repo.write(".cargo/config.toml", '[source.crates-io]\nreplace-with = "evil"\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1)
        self.assertIn("`.cargo/config.toml`", out)

    def test_a_content_line_starting_with_plus_plus_is_not_a_file_header(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n++ x\nlet y = compute();\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_comment_only_bench_edit_does_not_count(self):
        self.repo.write("crates/core/benches/b.rs", "fn b() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/core/benches/b.rs", "// edited\nfn b() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_kernel_sizes_are_not_measurements(self):
        self.assertEqual(ps.NUMBER_WITH_UNIT.findall("uses 3 x 3 and 5 x 5 kernels"), [])
        self.assertEqual(len(ps.NUMBER_WITH_UNIT.findall("speedup 2.0x, 12% less")), 2)

    def test_tilde_fence_does_not_end_the_section(self):
        body = "## Benchmarks\n\n~~~\n## out\n~~~\nbefore 10 ms after 5 ms\n"
        self.assertIn("5 ms", ps.section(body, "Benchmarks"))

    def test_registry_index_and_unknown_keys_are_sources(self):
        for spec in ('{ version = "1", registry-index = "https://evil/index" }',
                     '{ version = "1", source-override = "x" }'):
            self.repo.write("crates/core/Cargo.toml", MANIFEST.replace('serde = "1"', "serde = " + spec))
            rc, out = self.run_gate("deps")
            self.assertEqual(rc, 1, spec)
            self.assertIn("`serde`", out)

    def test_nul_byte_does_not_hide_a_source_file(self):
        self.repo.write("crates/core/src/hot/big.rs", "// \0\n" + "pub fn f() {}\n" * 500)
        rc, out = self.run_gate("all")
        self.assertIn("### Size: FAIL", out)
        self.assertIn("### Benchmarks: FAIL", out)

    def test_path_dependency_into_a_new_excluded_crate_is_new(self):
        self.repo.write("crates/core/tests/vendor/evil/Cargo.toml", '[package]\nname = "evil"\n')
        self.repo.write("crates/core/tests/vendor/evil/src/lib.rs", self.lines(500))
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'evil = { path = "tests/vendor/evil" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1, out)
        self.assertIn("`evil`", out)

    def test_path_dependency_on_an_existing_crate_passes(self):
        self.repo.write("crates/other/Cargo.toml", '[package]\nname = "other"\n')
        self.base = self.repo.commit("other crate")
        self.repo.write("crates/core/Cargo.toml", MANIFEST + 'other = { path = "../other" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 0, out)

    def test_new_submodule_fails_deps(self):
        sub = Path(self.repo.root, "crates/core/vendor/ext")
        sub.mkdir(parents=True)
        for cmd in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                                     "--allow-empty", "-m", "s"]):
            subprocess.run(["git", "-C", str(sub), *cmd], check=True, capture_output=True)
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1, out)
        self.assertIn("submodule", out)

    def test_text_file_in_benches_does_not_count(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/core/benches/notes.txt", "todo\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_numbers_under_a_subheading_count(self):
        body = "## Benchmarks\n\n### Results\n\nbefore 10 ms, after 5 ms\n\n## Next\nx 1 ms 2 ms\n"
        self.assertEqual(ps.section(body, "Benchmarks").count("ms"), 2)

    def test_a_tilde_line_inside_a_backtick_fence_does_not_close_it(self):
        body = "## Benchmarks\n\n```\n~~~\n## not a heading\n```\nbefore 10 ms after 5 ms\n"
        self.assertIn("5 ms", ps.section(body, "Benchmarks"))

    def test_cargo_toml_in_is_a_manifest(self):
        self.repo.write("crates/core/device/Cargo.toml.in", '[package]\nname = "d"\n[dependencies]\nevil = { git = "https://e/evil" }\n')
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1, out)
        self.assertIn("`evil`", out)

    def test_each_hot_crate_needs_its_own_bench(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/two/src/hot/b.rs", "fn g() {}\n")
        self.repo.write("crates/core/benches/b.rs", "fn b() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)
        self.assertIn("`crates/two`", out)

    def test_moving_a_file_out_of_tests_counts_it_whole(self):
        self.repo.write("crates/core/tests/big.rs", self.lines(500))
        self.base = self.repo.commit("tests")
        self.repo.git("mv", "crates/core/tests/big.rs", "crates/core/src/big.rs")
        rc, out = self.run_gate("size")
        self.assertEqual(rc, 1, out)

    def test_blob_lines_do_not_add_a_line_after_the_last_newline(self):
        self.repo.write("crates/core/tests/big.rs", self.lines(400))
        self.base = self.repo.commit("tests")
        self.repo.git("mv", "crates/core/tests/big.rs", "crates/core/src/big.rs")
        rc, out = self.run_gate("size")
        self.assertIn("400 changed lines", out)

    def test_python_comment_only_bench_edit_does_not_count(self):
        self.repo.write("crates/core/benches/b.py", "x = 1\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/core/benches/b.py", "# why\nx = 1\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_bench_directory_maps_to_its_crate(self):
        self.assertEqual(ps.crate_of("crates/k/bench/a.rs"), ps.crate_of("crates/k/src/lib.rs"))

    def test_non_utf8_content_does_not_crash(self):
        Path(self.repo.root, "docs").mkdir(exist_ok=True)
        Path(self.repo.root, "docs/latin1.txt").write_bytes(b"caf\xe9\n")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)
        self.assertIn("### Benchmarks: FAIL", out)

    def test_path_dependency_outside_the_repository_is_new(self):
        for target in ("/opt/vendor/evil", "../../../outside"):
            self.repo.write("crates/core/Cargo.toml", MANIFEST + f'evil = {{ path = "{target}" }}\n')
            rc, out = self.run_gate("deps")
            self.assertEqual(rc, 1, target)
            self.assertIn("`evil`", out)

    def test_code_after_another_line_break_counts(self):
        self.repo.write("crates/core/benches/b.py", "x = 1\n")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n// note\u2028let x = 2;\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_code_after_a_carriage_return_counts(self):
        self.repo.write("crates/core/src/hot/a.py", "x = 1\n")
        self.base = self.repo.commit("more base")
        with open(Path(self.repo.root, "crates/core/src/hot/a.py"), "a", newline="") as fh:
            fh.write("# note\rx = 2\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_each_versioned_replace_entry_is_kept(self):
        two = '[replace]\n"foo:1.0.0" = { git = "https://a/foo" }\n"foo:2.0.0" = { git = "https://b/foo" }\n'
        self.repo.write("crates/core/Cargo.toml", MANIFEST + two)
        self.base = self.repo.commit("replace")
        self.repo.write("crates/core/Cargo.toml", MANIFEST + two.replace("https://a/foo", "https://evil/foo"))
        rc, out = self.run_gate("deps")
        self.assertEqual(rc, 1, out)

    def test_deleting_a_hot_file_needs_a_bench(self):
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.git("rm", "-q", "crates/core/src/hot/a.rs")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_block_comment_only_edit_needs_no_bench(self):
        self.repo.write("crates/core/src/hot/a.rs", "/* old */\nfn f() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "/* new */\nfn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)
        self.assertFalse(ps.COMMENT_OR_BLANK.match("/* a */ let x = 1; /* b */"))

    def test_comment_edit_of_a_bench_with_a_space_does_not_count(self):
        self.repo.write("crates/core/benches/a b.rs", "fn b() {}\n")
        self.base = self.repo.commit("more base")
        self.repo.write("crates/core/src/hot/a.rs", "fn f() {}\n")
        self.repo.write("crates/core/benches/a b.rs", "// x\nfn b() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 1, out)

    def test_cold_path_needs_no_bench(self):
        self.repo.write("crates/core/src/cold.rs", "fn f() {}\n")
        rc, out = self.run_gate("bench")
        self.assertEqual(rc, 0, out)



class ShippedConfigTest(unittest.TestCase):
    """The repository's own .github/pr-shape.json on real paths."""

    def setUp(self):
        with open(Path(__file__).resolve().parents[1] / "pr-shape.json") as fh:
            self.cfg = json.load(fh)

    def test_size_exclusions(self):
        ex = self.cfg["size"]["exclude"]
        for path in ("crates/kornia-algebra/src/optim/tests_l2_baseline.rs", "Cargo.lock", "pixi.lock", "crates/kornia-oxide-kernels/device/Cargo.lock",
                     ".github/scripts/test_pr_shape.py", "crates/kornia-imgproc/tests/resize.rs"):
            self.assertTrue(ps.matches(path, ex), path)
        self.assertFalse(ps.matches("crates/kornia-imgproc/src/resize/mod.rs", ex))

    def test_hot_and_bench_paths(self):
        b = self.cfg["bench"]
        self.assertTrue(ps.matches("crates/kornia-oxide-kernels/device/src/tsdf_core.rs", b["hot_paths"]))
        self.assertEqual(ps.crate_of("crates/kornia-oxide-kernels/device/src/tsdf_core.rs"),
                         ps.crate_of("crates/kornia-oxide-kernels/benches/b.rs"))
        self.assertTrue(ps.matches("crates/kornia-imgproc/src/resize/mod.rs", b["hot_paths"]))
        self.assertTrue(ps.matches("kornia-py/src/lib.rs", b["hot_paths"]))
        self.assertTrue(ps.matches("kornia-py/python/kornia_rs/cpu.pyi", b["exclude"]))
        self.assertTrue(ps.matches("crates/kornia-imgproc/benches/bench_resize.rs", b["bench_paths"]))
        self.assertTrue(ps.matches("kornia-py/benchmarks/bench_fast.py", b["bench_paths"]))
        self.assertEqual(ps.crate_of("kornia-py/benchmarks/bench_fast.py"), ps.crate_of("kornia-py/src/lib.rs"))


if __name__ == "__main__":
    unittest.main()
