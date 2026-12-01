#!/usr/bin/env node
// Tests the inline GitHub Actions validator without checking out untrusted PR code.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");

const workflow = ".github/workflows/pr-validation.yml";
const yamlScript = execFileSync(
  "ruby",
  ["-ryaml", "-e", "puts YAML.load_file(ARGV[0]).fetch('jobs').fetch('validate').fetch('steps').first.fetch('with').fetch('script')", workflow],
  { encoding: "utf8" },
);
const runValidator = new (Object.getPrototypeOf(async () => {}).constructor)(
  "github",
  "context",
  "core",
  yamlScript,
);
const review = extra => `## Self-review\nVerdict: approve\nchecked scope — [inferred]\n${extra}\n`;

async function accepted(body, files) {
  let failed = false;
  const github = {
    rest: {
      pulls: { listFiles() {} },
      issues: {
        get: async () => ({ data: { state: "open" } }),
        listComments: async () => ({ data: [] }),
        createComment: async () => {},
        deleteComment: async () => {},
        updateComment: async () => {},
      },
    },
    paginate: async () => files,
  };
  const context = {
    payload: { pull_request: { number: 1, body, user: { login: "author" } } },
    repo: { owner: "kornia", repo: "kornia-rs" },
  };
  await runValidator(github, context, { setFailed: () => { failed = true; } });
  return !failed;
}

const source = (patch, additions = 1, status = "modified") => [{
  filename: "crates/kornia-imgproc/src/example.rs", additions, status, patch,
}];

(async () => {
  assert.equal(await accepted(review(""), [{ filename: "crates/kornia-imgproc/SIMD.md", additions: 5, status: "modified", patch: "+Docs." }]), true, "Markdown-only change");
  assert.equal(await accepted(review(""), source("-fn obsolete_helper() {}", 0)), true, "pure deletion");
  assert.equal(await accepted(review(""), source("-const TILE_SIZE: usize = 4;\n+const TILE_SIZE: usize = 8;")), true, "numeric constant edit");
  assert.equal(await accepted(review(""), source("+/// Module docs only.", 1, "added")), true, "source file with only docs");
  assert.equal(await accepted(review(""), [{ filename: "crates/kornia-imgproc/src/renamed.rs", additions: 0, status: "renamed" }]), true, "source-directory rename");
  assert.equal(await accepted(review(""), source("+pub fn new_helper(\n+    value: usize,\n+) -> usize {\n+    value\n+}")), false, "multiline Rust declaration");
  assert.equal(await accepted(review(""), source("+pub unsafe extern \"C\" fn ffi_helper() {}")), false, "Rust unsafe extern function");
  assert.equal(await accepted(review(""), source("+pub const DEFAULT_RADIUS: usize = 3;")), true, "Rust public constant");
  assert.equal(await accepted(review(""), [{ filename: "kornia-cpp/src/example.cpp", additions: 1, status: "modified", patch: "+int new_helper(int value) { return value; }" }]), false, "C++ free function");
  assert.equal(await accepted(review(""), [{ filename: "kornia-cpp/include/kornia/example.hpp", additions: 1, status: "modified", patch: "+int new_helper(int value);" }]), false, "C++ header declaration");
  for (const ext of ["py", "pyi"]) {
    const file = { filename: `kornia-py/python/kornia_rs/example.${ext}`, additions: 1, patch: "+def new_helper(value): ..." };
    assert.equal(await accepted(review(""), [file]), false, `Python package declaration in .${ext}`);
  }
  assert.equal(await accepted(review(""), source("+pub async fn new_helper() {}")), false, "async Rust function");
  assert.equal(await accepted(review(""), source("+const fn new_helper() {}")), false, "const Rust function");
  assert.equal(await accepted(review(""), [{ filename: "kornia-cpp/src/example.cpp", additions: 1, patch: "+    return existing_helper(value);" }]), true, "C++ call in an existing function");
  assert.equal(await accepted(review(""), source("+fn new_helper() {}")), false, "new helper without evidence");
  assert.equal(await accepted(review("Reuse searches:\n  $ rg -n \"helper\" crates/\n  crates/kornia-imgproc/src/other.rs:12: fn existing_helper() {}"), source("+fn new_helper() {}")), true, "new helper with evidence");
  assert.equal(await accepted(review("$ cargo test\ncrates/kornia-imgproc/src/other.rs:12: fn existing_helper() {}"), source("+fn new_helper() {}")), false, "unrelated command and hit");
  assert.equal(await accepted(review("$ rg -n \"helper\" crates/\ncrates/kornia-imgproc/src/other.rs:12"), source("+fn new_helper() {}")), true, "bare path line number at end of line");
  assert.equal(await accepted(review("- crates/kornia-imgproc/src/other.rs:12 — existing helper\n  $ rg -n \"helper\" crates/"), source("+fn new_helper() {}")), true, "inline hit with a bare path line number");
  assert.equal(await accepted(review(""), source(undefined)), false, "missing patch is conservative");
  assert.equal(await accepted(review(""), source(undefined, 1, "added")), false, "added source file without a patch is conservative");
  assert.equal(await accepted(review(""), source("+/// Partial patch.", 2)), false, "truncated patch is conservative");
  process.stdout.write("PR validation tests passed\n");
})().catch(error => { console.error(error); process.exitCode = 1; });
