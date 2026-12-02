#!/usr/bin/env node
// Tests the inline GitHub Actions PR validator against mocked GitHub API data.
"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const WORKFLOW_PATH = path.resolve(__dirname, "..", ".github", "workflows", "pr-validation.yml");

/**
 * Extract the `with.script` literal block scalar from a workflow YAML file
 * without requiring an external YAML parser.
 */
function extractWorkflowScript(workflowPath) {
  const lines = fs.readFileSync(workflowPath, "utf8").split(/\r?\n/);
  const startIndex = lines.findIndex(line => /^\s*script:\s*\|\s*$/.test(line));
  assert.notEqual(startIndex, -1, `Could not find 'script: |' in ${workflowPath}`);
  const keyIndent = lines[startIndex].match(/^(\s*)/)[1].length;
  const block = [];
  let contentIndent = null;
  for (let i = startIndex + 1; i < lines.length; i++) {
    const line = lines[i];
    if (line.trim() === "") {
      block.push("");
      continue;
    }
    const indent = line.match(/^(\s*)/)[1].length;
    if (indent <= keyIndent) break;
    if (contentIndent === null) contentIndent = indent;
    block.push(line.slice(Math.min(indent, contentIndent)));
  }
  const script = block.join("\n").trim();
  assert.ok(script.length > 0, `Extracted empty script from ${workflowPath}`);
  return script;
}

const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
const runValidator = new AsyncFunction("github", "context", "core", extractWorkflowScript(WORKFLOW_PATH));

/**
 * Build a minimal PR body with a linked issue, AI disclosure, and Self-review.
 */
function buildBody(selfReviewBody) {
  return [
    "## Related issue",
    "Refs #1471",
    "",
    "## Self-review (required)",
    selfReviewBody,
    "",
    "## AI usage disclosure",
    "- **Agent + version:** none",
    "- **Human vs AI part:** human",
  ].join("\n");
}

/**
 * Run the extracted PR validation workflow script against mocked API responses.
 * Returns `{ accepted, failedMessage, comment }`.
 */
async function validate(body, files) {
  let failedMessage = null;
  let comment = null;
  const github = {
    rest: {
      pulls: { listFiles() {} },
      issues: {
        get: async () => ({ data: { state: "open" } }),
        listComments: async () => ({ data: [] }),
        createComment: async ({ body: commentBody }) => { comment = commentBody; },
        deleteComment: async () => {},
        updateComment: async ({ body: commentBody }) => { comment = commentBody; },
      },
    },
    paginate: async () => files,
  };
  const context = {
    payload: { pull_request: { number: 1, body, user: { login: "author" } } },
    repo: { owner: "kornia", repo: "kornia-rs" },
  };
  await runValidator(github, context, {
    setFailed: msg => { failedMessage = msg; },
  });
  return { accepted: failedMessage === null, failedMessage, comment };
}

const NO_REUSE_REVIEW = buildBody([
  "Verdict: approve",
  "§0 — no finding — checked scope — [inferred]",
  "Skill gaps: none",
].join("\n"));

const WITH_REUSE_REVIEW = buildBody([
  "Verdict: approve",
  "§0 — no finding — checked scope — [inferred]",
  "Reuse searches:",
  "  $ rg -n \"helper\" crates/",
  "  no hits",
  "Skill gaps: none",
].join("\n"));

(async () => {
  // Non-source files under crates/ (fixes #1404 SIMD.md false positive) and pure deletions/renames pass without Reuse searches.
  for (const [label, files] of [
    ["Markdown under crates/ (#1404 SIMD.md)", [{ filename: "crates/kornia-imgproc/SIMD.md", additions: 5, status: "modified" }]],
    ["README under crates/", [{ filename: "crates/kornia-image/README.md", additions: 3, status: "modified" }]],
    ["Cargo.toml under crates/", [{ filename: "crates/kornia-imgproc/Cargo.toml", additions: 1, status: "modified" }]],
    ["Pure deletion in Rust source", [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 0, deletions: 12, status: "modified" }]],
    ["Removed Rust source file", [{ filename: "crates/kornia-imgproc/src/obsolete.rs", additions: 0, deletions: 40, status: "removed" }]],
    ["Pure rename in Rust source", [{ filename: "crates/kornia-imgproc/src/renamed.rs", additions: 0, status: "renamed" }]],
    ["Python test file outside package", [{ filename: "kornia-py/tests/test_example.py", additions: 10, status: "modified" }]],
    ["C++ test file outside src/include", [{ filename: "kornia-cpp/tests/test_example.cpp", additions: 10, status: "modified" }]],
  ]) {
    const res = await validate(NO_REUSE_REVIEW, files);
    assert.equal(res.accepted, true, `Expected pass for ${label}, got: ${res.comment}`);
  }

  // Library source files with additions (or missing additions count) fail without Reuse searches, and pass with them.
  for (const [label, files] of [
    ["Rust source under crates/", [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" }]],
    ["Mixed SIMD.md + Rust source", [
      { filename: "crates/kornia-imgproc/SIMD.md", additions: 5, status: "modified" },
      { filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" },
    ]],
    ["Rust source with missing additions fails closed", [{ filename: "crates/kornia-imgproc/src/example.rs", status: "modified" }]],
    ["CUDA source under crates/", [{ filename: "crates/kornia-imgproc/src/kernel.cu", additions: 1, status: "added" }]],
    ["CUDA header under crates/", [{ filename: "crates/kornia-imgproc/src/kernel.cuh", additions: 1, status: "added" }]],
    ["Rust binding under kornia-py/src/", [{ filename: "kornia-py/src/lib.rs", additions: 2, status: "modified" }]],
    ["Python package module", [{ filename: "kornia-py/python/kornia_rs/example.py", additions: 2, status: "modified" }]],
    ["Python typing stub", [{ filename: "kornia-py/python/kornia_rs/example.pyi", additions: 2, status: "modified" }]],
    ["C++ source under kornia-cpp/src/", [{ filename: "kornia-cpp/src/example.cpp", additions: 2, status: "modified" }]],
    ["C++ header under kornia-cpp/include/", [{ filename: "kornia-cpp/include/kornia/example.hpp", additions: 2, status: "modified" }]],
  ]) {
    const withoutReuse = await validate(NO_REUSE_REVIEW, files);
    assert.equal(withoutReuse.accepted, false, `Expected failure without Reuse searches for ${label}`);
    assert.match(withoutReuse.comment || "", /Reuse searches missing/, `Expected reuse error for ${label}`);

    const withReuse = await validate(WITH_REUSE_REVIEW, files);
    assert.equal(withReuse.accepted, true, `Expected pass with Reuse searches for ${label}, got: ${withReuse.comment}`);
  }

  // Existing self-review checks remain enforced.
  const rustFile = [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" }];
  for (const [label, body] of [
    ["missing verdict", buildBody("§0 — no finding — checked — [inferred]\nSkill gaps: none")],
    ["missing Skill gaps", buildBody("Verdict: approve\n§0 — no finding — checked — [inferred]")],
    ["placeholder without tag", buildBody("Verdict: approve\nSkill gaps: none")],
    ["unresolved blocking finding", buildBody("Verdict: approve\nfoo.rs:1 — blocking — bug — fix — [inferred]\nSkill gaps: none")],
    ["request changes verdict", buildBody("Verdict: request changes\n§0 — no finding — checked — [inferred]\nSkill gaps: none")],
    ["Reuse searches without command", buildBody("Verdict: approve\n§0 — no finding — checked — [inferred]\nReuse searches:\n  none needed\nSkill gaps: none")],
  ]) {
    const res = await validate(body, rustFile);
    assert.equal(res.accepted, false, `Expected failure for ${label}`);
  }

  process.stdout.write("PR validation tests passed\n");
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
