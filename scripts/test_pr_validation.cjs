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

const REVIEWED_AT = "a".repeat(40);
const PR_HEAD = "b".repeat(40);

/**
 * Build a minimal PR body with a linked issue, AI disclosure, and Self-review.
 */
function buildBody(selfReviewBody, { receipt = true } = {}) {
  return [
    "## Related issue",
    "Refs #1471",
    "",
    "## Self-review (required)",
    ...(receipt ? [`Reviewed-at: ${REVIEWED_AT}`] : []),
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
async function validate(body, files, { status = "ahead", compareError = null, comparisons = {}, compareErrors = {} } = {}) {
  let failedMessage = null;
  let comment = null;
  const calls = [];
  const github = {
    rest: {
      pulls: { listFiles() {} },
      repos: {
        compareCommits: async ({ base, head }) => {
          calls.push({ base, head });
          if (compareError) throw new Error(compareError);
          const key = `${base}..${head}`;
          if (compareErrors[key]) {
            const error = new Error(compareErrors[key].message || "rate limit");
            error.status = compareErrors[key].status;
            throw error;
          }
          if (comparisons[key]) return { data: { status: comparisons[key] } };
          if (base === REVIEWED_AT && head === PR_HEAD) return { data: { status } };
          return { data: { status: "ahead" } };
        },
      },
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
    payload: {
      pull_request: {
        number: 1,
        body,
        user: { login: "author" },
        head: { sha: PR_HEAD },
      },
    },
    repo: { owner: "kornia", repo: "kornia-rs" },
  };
  await runValidator(github, context, {
    setFailed: msg => { failedMessage = msg; },
  });
  return { accepted: failedMessage === null, failedMessage, comment, calls };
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
  // Non-source files under crates/ (fixes #1404 SIMD.md false positive) and pure deletions/intra-library renames pass without Reuse searches.
  for (const [label, files] of [
    ["Markdown under crates/ (#1404 SIMD.md)", [{ filename: "crates/kornia-imgproc/SIMD.md", additions: 5, status: "modified" }]],
    ["README under crates/", [{ filename: "crates/kornia-image/README.md", additions: 3, status: "modified" }]],
    ["Cargo.toml under crates/", [{ filename: "crates/kornia-imgproc/Cargo.toml", additions: 1, status: "modified" }]],
    ["Benchmark helper script .py under crates/", [{ filename: "crates/kornia-3d/benches/bench_depth_baselines.py", additions: 5, status: "modified" }]],
    ["Python typing stub .pyi", [{ filename: "kornia-py/python/kornia_rs/example.pyi", additions: 2, status: "modified" }]],
    ["Pure deletion in Rust source", [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 0, deletions: 12, status: "modified" }]],
    ["Removed Rust source file", [{ filename: "crates/kornia-imgproc/src/obsolete.rs", additions: 0, deletions: 40, status: "removed" }]],
    ["Intra-library pure rename in Rust source", [{
      filename: "crates/kornia-imgproc/src/renamed.rs",
      previous_filename: "crates/kornia-imgproc/src/old.rs",
      additions: 0,
      status: "renamed",
    }]],
    ["Python test file outside package", [{ filename: "kornia-py/tests/test_example.py", additions: 10, status: "modified" }]],
    ["C++ test file outside src/include", [{ filename: "kornia-cpp/tests/test_example.cpp", additions: 10, status: "modified" }]],
  ]) {
    const res = await validate(NO_REUSE_REVIEW, files);
    assert.equal(res.accepted, true, `Expected pass for ${label}, got: ${res.comment}`);
  }

  // Library source files with additions, cross-boundary renames into library source, or missing additions fail without Reuse searches and pass with them.
  for (const [label, files] of [
    ["Rust source under crates/", [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" }]],
    ["Mixed SIMD.md + Rust source", [
      { filename: "crates/kornia-imgproc/SIMD.md", additions: 5, status: "modified" },
      { filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" },
    ]],
    ["Rust source with missing additions fails closed", [{ filename: "crates/kornia-imgproc/src/example.rs", status: "modified" }]],
    ["Cross-boundary rename into library source", [{
      filename: "crates/kornia-imgproc/src/moved.rs",
      previous_filename: "examples/moved.rs",
      additions: 0,
      status: "renamed",
    }]],
    ["Verbatim copy into library source", [{
      filename: "crates/kornia-imgproc/src/copied.rs",
      previous_filename: "crates/kornia-imgproc/src/orig.rs",
      additions: 0,
      status: "copied",
    }]],
    ["Rename into library source without previous_filename fails closed", [{
      filename: "crates/kornia-imgproc/src/moved.rs",
      additions: 0,
      status: "renamed",
    }]],
    ["CUDA source under crates/", [{ filename: "crates/kornia-imgproc/src/kernel.cu", additions: 1, status: "added" }]],
    ["CUDA header under crates/", [{ filename: "crates/kornia-imgproc/src/kernel.cuh", additions: 1, status: "added" }]],
    ["Rust binding under kornia-py/src/", [{ filename: "kornia-py/src/lib.rs", additions: 2, status: "modified" }]],
    ["Python package module", [{ filename: "kornia-py/python/kornia_rs/example.py", additions: 2, status: "modified" }]],
    ["C++ source under kornia-cpp/src/", [{ filename: "kornia-cpp/src/example.cpp", additions: 2, status: "modified" }]],
    ["C++ header under kornia-cpp/include/", [{ filename: "kornia-cpp/include/kornia/example.hpp", additions: 2, status: "modified" }]],
  ]) {
    const withoutReuse = await validate(NO_REUSE_REVIEW, files);
    assert.equal(withoutReuse.accepted, false, `Expected failure without Reuse searches for ${label}`);
    assert.match(withoutReuse.comment || "", /Reuse searches missing/, `Expected reuse error for ${label}`);

    const withReuse = await validate(WITH_REUSE_REVIEW, files);
    assert.equal(withReuse.accepted, true, `Expected pass with Reuse searches for ${label}, got: ${withReuse.comment}`);
  }

  // Non-reuse self-review checks are tested in isolation on a docs-only diff with exact failure-message assertions.
  const docsFile = [{ filename: "docs/guide.md", additions: 2, status: "modified" }];
  for (const [label, body, expectedPattern] of [
    ["missing verdict", buildBody("§0 — no finding — checked — [inferred]\nSkill gaps: none"), /Self-review missing/],
    ["missing Skill gaps", buildBody("Verdict: approve\n§0 — no finding — checked — [inferred]"), /Self-review missing/],
    ["placeholder without tag", buildBody("Verdict: approve\nSkill gaps: none"), /Self-review is a placeholder/],
    ["unresolved blocking finding", buildBody("Verdict: approve\nfoo.rs:1 — blocking — bug — fix — fix-now — [inferred]\nSkill gaps: none"), /unresolved blocking/],
    ["request changes verdict", buildBody("Verdict: request changes\n§0 — no finding — checked — [inferred]\nSkill gaps: none"), /Self-review requests changes/],
  ]) {
    const res = await validate(body, docsFile);
    assert.equal(res.accepted, false, `Expected failure for ${label}`);
    assert.match(res.comment || "", expectedPattern, `Expected ${expectedPattern} for ${label}, got: ${res.comment}`);
  }

  // A review receipt is required and must be an ancestor of the PR head.
  const commentReview = buildBody([
    "Verdict: comment",
    "foo.rs:1 — minor — wording — fix — [inferred]",
    "Skill gaps: none",
  ].join("\n"));
  assert.equal(
    (await validate(commentReview, docsFile)).accepted,
    true,
    "a comment verdict with only minors should pass",
  );

  const missingReceipt = buildBody([
    "Verdict: approve",
    "§0 — no finding — checked — [inferred]",
    "Skill gaps: none",
  ].join("\n"), { receipt: false });
  const missingReceiptRes = await validate(missingReceipt, docsFile);
  assert.equal(missingReceiptRes.accepted, false, "missing Reviewed-at should fail");
  assert.match(missingReceiptRes.comment || "", /missing `Reviewed-at`/);

  for (const status of ["ahead", "identical"]) {
    const res = await validate(NO_REUSE_REVIEW, docsFile, { status });
    assert.equal(res.accepted, true, `Reviewed-at status=${status} should pass`);
  }
  for (const status of ["behind", "diverged"]) {
    const res = await validate(NO_REUSE_REVIEW, docsFile, { status });
    assert.equal(res.accepted, false, `Reviewed-at status=${status} should fail`);
    assert.match(res.comment || "", /not an ancestor/);
  }
  const compareThrows = await validate(NO_REUSE_REVIEW, docsFile, { compareError: "boom" });
  assert.equal(compareThrows.accepted, false, "a throwing compareCommits should fail");
  assert.match(compareThrows.comment || "", /Could not verify/);

  // A blocking or fix-now finding fixed after the review is resolved by a
  // `fixed-in: <sha>` marker; the fix must be after Reviewed-at and on the branch.
  const FIXED_IN = "c".repeat(40);
  const fixedComparisons = {
    [`${REVIEWED_AT}..${PR_HEAD}`]: "ahead",
    [`${REVIEWED_AT}..${FIXED_IN}`]: "ahead",
    [`${FIXED_IN}..${PR_HEAD}`]: "ahead",
  };
  const blockingFixed = buildBody([
    "Verdict: request changes",
    `foo.rs:1 — blocking — bug — fix — fix-now — fixed-in: ${FIXED_IN} — [inferred]`,
    "Skill gaps: none",
  ].join("\n"));
  const fixedRes = await validate(blockingFixed, docsFile, { comparisons: fixedComparisons });
  assert.equal(fixedRes.accepted, true, "a blocking finding fixed after the review should pass");
  assert.ok(
    fixedRes.calls.some(call => call.base === REVIEWED_AT && call.head === PR_HEAD),
    "the receipt must be compared with the PR head",
  );
  assert.ok(
    fixedRes.calls.some(call => call.base === FIXED_IN && call.head === PR_HEAD),
    "the fix commit must be compared with the PR head",
  );

  const fixedBeforeReview = await validate(blockingFixed, docsFile, {
    comparisons: {
      ...fixedComparisons,
      [`${REVIEWED_AT}..${FIXED_IN}`]: "behind",
    },
  });
  assert.equal(fixedBeforeReview.accepted, false, "a fix before Reviewed-at should fail");
  assert.match(fixedBeforeReview.comment || "", /unresolved/);

  for (const status of ["identical", "diverged"]) {
    const res = await validate(blockingFixed, docsFile, {
      comparisons: {
        ...fixedComparisons,
        [`${REVIEWED_AT}..${FIXED_IN}`]: status,
      },
    });
    assert.equal(res.accepted, false, `a fix with after-review status=${status} should fail`);
  }

  const fixedNotOnBranch = await validate(blockingFixed, docsFile, {
    comparisons: {
      ...fixedComparisons,
      [`${FIXED_IN}..${PR_HEAD}`]: "diverged",
    },
  });
  assert.equal(fixedNotOnBranch.accepted, false, "a fix not on the branch should fail");

  const fixedAheadOfHead = await validate(blockingFixed, docsFile, {
    comparisons: {
      ...fixedComparisons,
      [`${FIXED_IN}..${PR_HEAD}`]: "behind",
    },
  });
  assert.equal(fixedAheadOfHead.accepted, false, "a fix ahead of the PR head should fail");

  const fixedAtHead = buildBody([
    "Verdict: request changes",
    `foo.rs:1 — blocking — bug — fix — fix-now — fixed-in: ${PR_HEAD} — [inferred]`,
    "Skill gaps: none",
  ].join("\n"));
  const fixedAtHeadRes = await validate(fixedAtHead, docsFile, {
    comparisons: {
      [`${REVIEWED_AT}..${PR_HEAD}`]: "ahead",
      [`${PR_HEAD}..${PR_HEAD}`]: "identical",
    },
  });
  assert.equal(fixedAtHeadRes.accepted, true, "a fix at the PR head should pass");

  const fixNowFixed = buildBody([
    "Verdict: request changes",
    `foo.rs:1 — major — wording — fix — fix-now — fixed-in: ${FIXED_IN} — [inferred]`,
    "Skill gaps: none",
  ].join("\n"));
  const fixNowFixedRes = await validate(fixNowFixed, docsFile, { comparisons: fixedComparisons });
  assert.equal(fixNowFixedRes.accepted, true, "a fix-now finding fixed after the review should pass");

  const fixNowUnfixed = buildBody([
    "Verdict: comment",
    "foo.rs:1 — major — wording — fix — fix-now — [inferred]",
    "Skill gaps: none",
  ].join("\n"));
  const fixNowUnfixedRes = await validate(fixNowUnfixed, docsFile);
  assert.equal(fixNowUnfixedRes.accepted, false, "an unfixed fix-now finding should fail");
  assert.match(fixNowUnfixedRes.comment || "", /unresolved/);

  const twoFixed = buildBody([
    "Verdict: request changes",
    `foo.rs:1 — blocking — bug — fix — fix-now — fixed-in: ${FIXED_IN} — [inferred]`,
    `bar.rs:2 — major — bug — fix — fix-now — fixed-in: ${FIXED_IN} — [inferred]`,
    "Skill gaps: none",
  ].join("\n"));
  const twoFixedRes = await validate(twoFixed, docsFile, { comparisons: fixedComparisons });
  assert.equal(twoFixedRes.accepted, true);
  assert.equal(twoFixedRes.calls.length, 3, "identical fixed-in pairs are cached");

  const manyActionable = buildBody([
    "Verdict: comment",
    ...Array.from(
      { length: 51 },
      (_, index) => `foo.rs:${index} — minor — bug — fix — fix-now — [inferred]`,
    ),
    "Skill gaps: none",
  ].join("\n"));
  const manyActionableRes = await validate(manyActionable, docsFile);
  assert.equal(manyActionableRes.accepted, false, "more than 50 actionable findings should fail");
  assert.match(manyActionableRes.comment || "", /max 50/);

  const rateLimited = await validate(blockingFixed, docsFile, {
    comparisons: { [`${REVIEWED_AT}..${PR_HEAD}`]: "ahead" },
    compareErrors: {
      [`${REVIEWED_AT}..${FIXED_IN}`]: { status: 403, message: "API rate limit exceeded" },
    },
  });
  assert.equal(rateLimited.accepted, false, "a rate-limited comparison should fail");
  assert.match(rateLimited.comment || "", /rate limit/i);

  // Follow-ups without an issue are a warning, not a failure.
  const followUpNoIssue = `${commentReview}\n\n## Follow-ups\n- make read_ply_binary stop at the declared count\n`;
  const followUpNoIssueRes = await validate(followUpNoIssue, docsFile);
  assert.equal(followUpNoIssueRes.accepted, true, "a follow-up without an issue should not fail");
  assert.match(followUpNoIssueRes.comment || "", /Follow-ups need an issue link/);

  const followUpWithIssue = `${commentReview}\n\n## Follow-ups\n- #123 — make read_ply_binary stop at the declared count\n`;
  const followUpWithIssueRes = await validate(followUpWithIssue, docsFile);
  assert.equal(followUpWithIssueRes.accepted, true, "a follow-up with an issue should pass");
  assert.doesNotMatch(followUpWithIssueRes.comment || "", /Follow-ups need an issue link/);

  for (const [label, section] of [
    ["none", "none"],
    ["dash-none", "- none"],
    ["empty", ""],
  ]) {
    const body = `${commentReview}\n\n## Follow-ups\n${section}\n`;
    const res = await validate(body, docsFile);
    assert.equal(res.accepted, true, `Follow-ups ${label} should pass`);
    assert.doesNotMatch(
      res.comment || "",
      /Follow-ups need an issue link/,
      `Follow-ups ${label} should not warn`,
    );
  }

  // A real follow-up that happens to start with "none" still warns.
  const followUpNonePrefix = `${commentReview}\n\n## Follow-ups\n- none of the benches cover the cuda path\n`;
  const followUpNonePrefixRes = await validate(followUpNonePrefix, docsFile);
  assert.equal(followUpNonePrefixRes.accepted, true);
  assert.match(
    followUpNonePrefixRes.comment || "",
    /Follow-ups need an issue link/,
    "a follow-up starting with none should warn",
  );

  // Reuse searches block without a `$ ` command fails on a library source change.
  const rustFile = [{ filename: "crates/kornia-imgproc/src/example.rs", additions: 1, status: "modified" }];
  const noCmd = await validate(
    buildBody("Verdict: approve\n§0 — no finding — checked — [inferred]\nReuse searches:\n  none needed\nSkill gaps: none"),
    rustFile,
  );
  assert.equal(noCmd.accepted, false, "Expected failure when Reuse searches lacks a $ command");
  assert.match(noCmd.comment || "", /Reuse searches missing/, `Expected reuse error, got: ${noCmd.comment}`);

  process.stdout.write("PR validation tests passed\n");
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
