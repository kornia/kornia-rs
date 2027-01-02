---
name: kornia-code-review
description: Use when reviewing a kornia-rs PR or diff, and as the mandatory self-review before opening one. If you wrote the diff, do not run it in your own context. Start a fresh session or a subagent with no authoring context (not a fork) and have it run this skill. Covers scope and size against the linked issue (blocking), performance (copies, allocations, latency, system load), benchmark obligations, correctness traps, probing claimed checks, skill compliance, and reporting findings as measured vs inferred. Trigger on "review this PR", "review my diff", "is this ready", "self-review", "open a PR".
---

# Reviewing kornia-rs changes

Two uses, same procedure:

- **Self-review (mandatory before opening a PR).** Run this skill in a fresh
  session, or in a subagent with no authoring context (not a fork), that works from `git diff main...HEAD`, the linked issue
  (its text may be pasted, but §0 step 1 still blocks an issue the reviewer cannot
  read itself) and this skill — never in the authoring session, which grades
  reasoning it has already committed to (the eval harness runs reviewers fresh
  and is run with a different judge model, for the same reason; see
  `evals/README.md`). Fix what it finds, and paste the final output in the
  PR's **Self-review** section.
- **Review** of someone else's PR. A maintainer starts from the author's
  self-review: checks its findings against the diff, then runs this skill
  where the self-review looks thin, and records what it missed (section 7).
  It is posted as a GitHub review (see Output), not as a Self-review block.

**Who runs what.** The self-review runs the change locally: the tests and
benches it touches, the PR's own probes, and every check whose output the PR
claims, as far as this machine can. What it could not run (CUDA GPU, Jetson)
it names in the Self-review and, per CONTRIBUTING.md › Stop and ask, on the
issue. An external reviewer does not have to build the change or run its
tests and benches: the diff, CI at the PR head and the author's quoted output
are enough, a finding from reading is `[inferred]`, and a missing run is
asked of the author. Scripts that need no build still run in both uses: §0b
reuse searches and §4b check probes.

Judge the change, not its author: do not speculate about whether or how AI
was used (disclosure belongs to the author, `AI_POLICY.md`). A defect is a
defect whoever wrote it. Exceptions, read from the disclosure: the model rule
for `risk:high` work (`AI_POLICY.md` section 2, applied in this skill's section 6) and no AI
tools used to solve a `good first issue` (section 5 of the policy).

## Output

The checks and evidence rules apply to every review; the format depends on
where the review goes.

**Self-review** — only in the PR's **Self-review** section, which
`pr-validation.yml` parses:

```
Verdict: approve | request changes | comment
<findings, blocking first>
Reuse searches: <section 0b search log; library-code PRs only>
Skill gaps: <section 7>
```

Every finding, scope findings included, is one line:
`path:line — severity — problem — fix — [measured|inferred]`.
An applicable section with no finding still gets one line saying what was
checked: `§<n> — no finding — <what you checked> — [measured|inferred]`.
`pr-validation.yml` fails a Self-review with no tagged line, with a
blocking finding, with `Verdict: request changes`, or, when library source
code adds lines (in a non-Python file, lines other than blank lines or `//`
comments; or copies/moves into library source), without a command in
`Reuse searches`.

**Review of someone else's PR** (only when your submitter is a maintainer,
AGENTS.md › Review; otherwise give the review to your submitter as text) — a
GitHub review, never the block above:
no fenced Self-review block and no `§<n> — no finding` lines in the PR
conversation.

- A finding on a line in the diff is an inline comment on that line:
  severity first, then problem, fix and the `[measured|inferred]` tag. A
  measured one quotes its command and output.
- The body opens with `Verdict:`, then states the findings that have no diff
  line (split, size, missing test or bench, unreadable issue, `PR body`) and
  names the inline ones in a line each (an out-of-scope hunk is inline). What
  you checked without a finding is one sentence, not a line per section. It
  ends with `Reuse searches` (library code; a long log goes in `<details>`),
  `Skill gaps` and the `Posted on behalf of` line (`kornia-workflow` rule 10).
- Post body and inline comments as one review, event `REQUEST_CHANGES` for
  request changes and `COMMENT` otherwise; an agent posts `APPROVE` only as a
  core maintainer's agent under `kornia-maintainer` (`AI_POLICY.md` §3):
  `gh api repos/kornia/kornia-rs/pulls/<n>/reviews --input <json>`
  (`commit_id`, `event`, `body`, `comments[]` of `path`/`line`/`side`/`body`).
  GitHub rejects the whole review if an inline comment is on a line outside
  the diff hunks: put that finding in the body.
- No way to post (no `gh` or network): write the review as text, the body
  first, then each inline comment under its `path:line`.

**Peer review on request** (a core maintainer or their agent tagged your
submitter on the PR, and your submitter started this review; CONTRIBUTING.md ›
Code review) — one plain PR comment, neither format above and never a GitHub
review or inline thread:

- It starts with `Peer review:`, then at most 5 lines `path:line: problem.
  Fix: ... [measured|inferred]`, real bugs only. With none, name the functions, invariants or
  tests you checked. It ends with the `Posted on behalf of` line.
- No verdict, no severity that blocks, and no question the author must answer
  (section 6): a maintainer confirms a point before the author acts on it.
- Your submitter verifies each point before it is posted.
- **Skill gaps** (section 7) go to your submitter, not in the comment.

All formats (severity and verdict only in the first two):

- `path:line`: line in the new file at the PR head (old file for deleted
  lines). Findings about the PR description use `PR body`.
- Severity: **blocking** (must change before merge), **major** (should
  change), **minor** (worth changing), **nit** (optional). Any blocking ⇒
  verdict is request changes. Severity is per finding, as the section
  that raises it says; never lower one because other blockers already decide
  the verdict. One problem per finding: never merge findings of different
  severities into one. A finding that rests on your own unsourced claim about
  a reference library (rule below) is at most minor and is a question to the
  author, even when the claim seems to contradict the code or its docs.
- Always blocking: no linked issue or an unreadable one, an out-of-scope
  hunk, a needed split, a missing Self-review. A finding whose fix is "split it out", "drop the
  hunk" or "move it to its own PR" is one of these, so it is blocking.
- **Measured** = you ran a command and quote its output, in the finding or in
  the `Reuse searches` block it cites (a reuse finding filed under another
  section is still measured). "I ran X and it returned Y" without the quoted
  output is inferred. **Inferred** = from reading code only. Inferred is
  enough to block on scope and on correctness the code shows conclusively.
  Perf claims need the author's measurement; the burden is on the PR, not
  the reviewer. An external reviewer may run a bench or test when it is
  cheap and settles a disagreement; it is never required.
- Your own claim about how a reference library (OpenCV, a crate) behaves
  cites the version and a pinned source line, or quotes a run. A self-review
  runs the library or reads its source where it can. A claim with neither is
  unsourced: tag it `[inferred]`, cap its severity as above, and request no
  change.
- Never write "should be faster" or "tests pass" without output. "Tests
  pass" is no evidence for a path no test exercises: check one exists, and
  that it ran (name or count in the output). `#[ignore]`, unmet
  `required-features` and `#[cfg(target_arch = ...)]` tests skip silently.

## 0. Scope and size (check first, blocking)

PRs are small and do exactly what the linked issue asks. Before reviewing
code:

1. Read the linked issue (`gh issue view <n> -R kornia/kornia-rs`). No linked
   issue ⇒ blocking, including maintainer-requested work: open an issue, it
   is cheap. Issue unreadable (no access, no network) ⇒ blocking until it
   can be read; a quote in the PR body does not lift it. Still finish the
   review: do step 2 against the quoted text and the PR's stated purpose (a
   hunk outside even those is out of scope, blocking), steps 3–5 keep their
   own severities, and quoted text that breaks a skill rule gets the
   push-back below.
2. Map every changed file/hunk to the issue. Any hunk that does not serve it
   (drive-by refactors, renames, formatting of untouched code, unrelated deps,
   extra features, "while I was here" fixes) ⇒ blocking: out of scope — not
   required by #<issue>; move to its own PR.
3. More than one concern (e.g. feature + refactor, two ops, tooling + policy)
   ⇒ blocking: split required, with the proposed split. Skill rules from the
   PR's own self-review that land under §7 are not a second concern.
4. Over ~400 changed lines (docs count; lockfiles and generated files do not)
   needs a stated reason why it cannot be split; without one ⇒ blocking:
   split required. Lines in wholly deleted files do not count toward ~400;
   grep the tree for their paths and names instead, and a dangling
   reference ⇒ major.
5. The description matches the diff against `main`, not against earlier
   commits of the same PR. A claimed change missing from the diff, or a
   change the description does not mention ⇒ major.

Being in scope does not make a change acceptable. If the issue itself asks
for something that breaks a skill rule (e.g. reimplementing an existing
helper), push back on the issue instead of approving it.

Sections 0b–4 apply to library source code (`crates/`, `kornia-py/src`,
`kornia-py/python/kornia_rs` `.py` modules, `kornia-cpp/src`,
`kornia-cpp/include`). For tooling, CI or docs PRs (including Markdown docs
under `crates/`, `.pyi` typing stubs, and non-Python library files that only
gain blank or `//` comment lines), skip them and do section 4b.

## 0b. Reuse, duplication and novelty (library code)

Do this before section 1. For every new function, type or kernel the diff
adds (private helpers included), and every inlined block that replaces a call
to an existing helper, answer in order.

**Reuse is always measured, never inferred.** For each new item, run the
searches and paste them in the `Reuse searches` block of the output:

```
Reuse searches:
- <new item> (<job in one line>)
  $ rg -n "<pattern>" crates/
  <hit lines, path:line: text — or "no hits">
```

Every 0b finding is its own finding (separate from a section 4 finding on the
same hunk), names its search entry and is tagged `[measured]`. A reuse
finding, or a claim that nothing existing fits, without a pasted search is
incomplete: run it before writing the finding. Reading the code is enough to
*suspect* a duplicate; the pasted hit is what reports it.

1. **Does kornia already have it?** Name the job in one line (e.g. "pad an
   image with reflected borders", "rotate a vector by a quaternion"), then
   search by verb, by math and by signature, not only by the new name:
   `rg -n "fn \w*<verb>\w*" crates/`, `rg -n "<InputType>.*-> .*<OutputType>" crates/`,
   and the owning crate in the `AGENTS.md` crate table. Check `pub(crate)` and
   private items in the same crate too. A helper on vectors, matrices or point
   sets is searched as methods of the owning crate's types too
   (`rg -n "pub fn (dot|cross|normalize|mean)" crates/kornia-algebra`). An entry
   that says a place was not searched is incomplete: search it. A match ⇒
   major or blocking.
2. **Is it a near-copy?** A second routine doing the same job under another
   name, threshold or loop shape ⇒ major: keep one definition, the other
   delegates. If the copies **disagree** (epsilon, rounding, border or error
   behaviour), show an input where they differ ⇒ blocking. Code transcribed
   from another library (imageproc, Open3D, OpenCV…) ⇒ blocking:
   re-implement from the reference.
3. **Can it be composed from kornia primitives?** Write the call chain that
   gives the same output. If one exists, the PR uses it or shows a bench
   where the new code wins (section 3).
4. **If it is new:**
   - The rustdoc names the paper or algorithm. The PR description names the
     library implementation it was checked against (OpenCV function,
     crate). Docs and comments never name another library
     (`kornia-coding-style`; compat APIs such as `resize_opencv_u8` excepted): a
     new mention ⇒ major.
   - At least one test pins values from that reference (OpenCV,
     scikit-image, numpy), and the PR description says how they were
     generated. Self-consistency or range checks alone ⇒ major.
   - Perf claims are benched against the fastest existing implementation,
     including the reference libraries (section 3b).
   - A general primitive lands first in its owning crate, as its own PR with
     a bench; then the feature uses it.
5. **No new dependency** (ndarray, nalgebra, faer, image, glam directly, a
   SIMD crate for one function) for something kornia covers, unless the PR
   measures why kornia's path is not enough. Linear-algebra backend: see
   `kornia-arch`.

## 1. Copies and allocations (most common regression)

- Full-buffer `.to_vec()`, `.clone()`, `collect::<Vec<_>>()`, `Image::new`/
  `Tensor::from_shape_vec` on image/tensor data inside an op is a copy. Ask
  why it cannot borrow (`as_slice()`, views, `&mut dst`).
- Ops write into a caller-provided `&mut dst`; no allocation per call, per
  frame or per pixel. Scratch buffers are hoisted or owned by a reusable struct.
- A "refactor" or "simplify" PR that adds a copy before an unchanged kernel is a
  perf regression even when tests pass — ask for the bench (section 3).

## 2. Latency and system load

- rayon: no nested `par_iter`, no parallelism over tiny inputs, row chunking
  sized to the image (see `crates/kornia-imgproc/src/parallel.rs`).
- No blocking I/O, locks or logging in per-pixel/per-frame loops.
- CUDA: no extra host syncs or device↔host copies per call; host reads only
  after the stream sync.
- New threads, busy loops or polling in library code need justification.

## 3. Benchmark obligations

If the diff touches a hot path (`crates/*/src/**` kernels, color, resize, warp,
filters, features, SIMD, CUDA, tensor ops):

1. A bench in `crates/<crate>/benches/` covers the changed module (usually
   `bench_<module>.rs`, e.g. `src/resize/` → `bench_resize`; list the dir).
   New perf-critical op → new bench in the PR.
2. Before/after numbers are in the PR, same machine, criterion baseline:
   ```bash
   git checkout main && cargo bench -p <crate> --bench <bench> -- --save-baseline main
   git checkout -   && cargo bench -p <crate> --bench <bench> -- --baseline main
   ```
3. Benches with `required-features` (e.g. `cuda`) are **silently skipped**
   without the feature — check the output shows the bench actually ran.
4. **A/A trap**: an A/B run can silently measure the same code twice and
   report "no change". Causes: worktrees sharing one `CARGO_TARGET_DIR`, a
   downstream `path =` / `[patch]` resolving to another checkout, a
   `maturin develop` wheel built from another tree. Each arm records
   `git rev-parse HEAD` and the bench binary path (Python:
   `kornia_rs.__file__`); "no change" without that provenance is not evidence.
   Fix `RAYON_NUM_THREADS` and warm up before timing.
5. If the change alters what a bench measures (signature, input size, dtype),
   the bench is updated in the same PR, not left measuring the old path.
6. A regression beyond noise needs an explicit reason in the PR, or it blocks.

## 3b. Reference-library benches

Applies to any added or changed algorithm with a known outside
implementation, hot path or not (filters, features, solvers, RANSAC,
detectors, 3D). The PR benches against what users would otherwise reach
for on that op: OpenCV for image and vision ops, NVIDIA VPI for ops VPI
has on Jetson/CUDA, otherwise the closest match (Open3D, PCL,
scikit-image, Ceres, the C AprilTag library…).

- Version: the latest release installable on the bench machine (VPI: the
  one its JetPack ships). The PR states library and binding versions.
- Same machine, inputs and thread count as the kornia arms. Outputs agree
  within a stated tolerance, or differ only by a deliberate choice the
  rustdoc documents in kornia's terms (section 4).
- Where arms live: a Rust bench behind `opencv_bench`, or a Python runner
  next to the existing ones: `crates/kornia-imgproc/examples/bench_opencv_*.py`,
  `crates/kornia-imgproc/examples/bench_vpi.py` and
  `crates/kornia-imgproc/benches/bench_ecosystem_sweep.py` (OpenCV CPU/CUDA
  and VPI); results go in
  `crates/kornia-imgproc/benchmarks.md`. Python call overhead dominates
  small inputs, so report sizes where it does not.
- A comparison this machine cannot run (VPI needs a Jetson) follows Who
  runs what: named in the Self-review and on the issue.
- A PR that changes an op's speed or output type re-measures that op's
  rows in `benchmarks.md` against the reference. Footnoting them as stale
  ⇒ major, unless the PR's machine cannot run the reference (Who runs
  what).
- Before/after and reference numbers come from an in-repo bench a
  reviewer can re-run (criterion or the runners above). An op with no
  in-repo bench gets one in the PR; numbers from an out-of-tree harness
  alone ⇒ major.

Missing with no word ⇒ major. Slower than the reference with no stated
reason (accuracy, determinism, no allocation) ⇒ major. Exempt from these
two findings: a refactor, or a fix whose before/after (section 3) shows no
speed change. A change of speed or output type still re-measures its rows
(above).

## 4. Correctness traps

- Size validation compares **shape** (width, height, channels), not pixel
  count, and runs before `dst` is written. A test with equal pixel count but
  a different shape must expect `Err`; reuse the crate's shared size helper
  (find it with a section 0b search) rather than inlining a check.
- SIMD path matches the scalar path in a test (see `kornia-simd`); tail
  elements handled.
- Bug fix ⇒ regression test that fails on `main`.
- A test whose input makes the new code a no-op (axis-aligned points,
  identity transform, already-diagonal matrix, all-equal pixels) is no
  evidence for it. Name the branch or loop the test input actually exercises.
- Port of a reference (OpenCV, a crate): match it, not its bugs. Every
  deliberate departure (e.g. strict vs `>=` maxima) is stated in the rustdoc
  in kornia's terms, and the PR description names the library.
- Closing an issue: `grep -rnE "#NNNN|issues/NNNN" crates/ kornia-py/ kornia-cpp/`
  for inline notes, `#[ignore]` reasons and tests that name it; each hit is
  updated in the same PR.
- Behaviour that depends on the toolchain is checked on MSRV and with the
  `ci` feature set, not only on local stable.
- Public API change ⇒ bindings updated or the PR says it is not exposed
  (see `kornia-bindings`).
- Iterative solver: run exact data at realistic input magnitudes, not only unit
  scale. A solved state must not be an error, and stopping tolerances must be
  relative.
- A claim that constraints remove a gauge is checked by the numerical Jacobian
  nullity on a reduced-visibility scene.
- Docs, units and coordinate frames match the code. A change that weakens a
  check the `# Errors` rustdoc promises is a behaviour change: cite the
  rustdoc line.

## 4b. Checks, scripts and CI (tooling PRs)

A check is only as good as the input it rejects. For every check the PR adds
or claims (validator, CI step, lint, hook), every review runs these steps:

- Re-run the PR's own negative probes, then try the exact bug the PR says it
  fixes, plus a rephrasing of it. A check that passes the original bug ⇒
  blocking. Work on a copy (`git archive HEAD | tar -x -C <tmp>`; without git,
  `patch -R -p1 < pr.diff` on a copy gives the base), never with
  `git checkout --` on a tree with uncommitted work.
- A PR that changes a check (refactor, "simplify") must show its coverage
  did not shrink: run the **old and new** check on the same negative probes,
  including any text the PR itself edits that the check guards. Old rejects
  and new passes ⇒ blocking.
- A deleted entry in a check's own probes or tests ⇒ blocking, unless the
  PR shows the probe was wrong. Run each deleted probe through the new check.
  Self-tests run against the real source of truth (the file the fact comes
  from), not a one-item fixture that hides false positives.
- A check that is new in the PR has no old version on `main`: compare it with
  its first commit in the PR, and run it on the original bug text from `main`.
- Check what the docs claim the check covers against what it actually matches.
- Workflows: note which ref they run from (`pull_request_target` runs from
  `main`, so a PR cannot show its own new logic working).
- Docs/policy PRs (no check): grep each new rule's key terms across
  AGENTS.md, CONTRIBUTING.md, AI_POLICY.md, `.claude/skills` and `.github/`. A rule that
  contradicts an instruction elsewhere (e.g. allows what a skill forbids
  agents to do) ⇒ major.

## 5. Skill compliance

Check the diff against `kornia-coding-style` (naming, `thiserror`, no
`unwrap` in library code, `// SAFETY:`, rustdoc) and `kornia-api-flavor`.
Cite the rule; don't restate it here. If the PR changes the skills
themselves, review against the skills on `main` and call out the self-reference;
where a skill is new in the PR, say so and don't hold the PR to it as if it
were already policy.

## 6. PR hygiene

- **Self-review** section has the pasted output of this skill. Missing,
  empty or placeholder ⇒ blocking. Placeholder = no result per applicable
  section (0–6, or 0 and 4b for tooling), or, for library code, no
  `Reuse searches` block. `Verdict: approve` + `Skill gaps: none` alone is a
  placeholder.
- A Self-review that only restates the PR body's reasoning and shows no
  search, probe or command of its own is a placeholder: treat it as not run
  fresh (§0b searches for library code, §4b probes for tooling; a diff with
  nothing to probe quotes the commands it did run). Ask for it to be re-run
  in a fresh session before reviewing the code; CI cannot see the session,
  so the reviewer enforces this by hand.
- Reviewers ask the author at least one concrete question about a non-obvious hunk
  (why this bound, what happens on empty input, why this copy), as an inline
  comment on that hunk. No answer,
  or an answer that contradicts the code ⇒ blocking until resolved or the
  hunk is removed. Judge the answer by its content, never by whether it
  "reads as" AI-written.
- **Model rule on `risk:high`.** `AI_POLICY.md` section 2 states it; this is
  how a reviewer applies it, also to a PR labelled after it opened. Current
  examples of top tier: the Opus-class, Gemini Pro-class or top GPT reasoning
  model; not top tier: Sonnet-class, `flash`, `mini`, `lite`, `nano`, `haiku`,
  local or open-weight models (effort: policy section 2). A disclosure that misses the rule ⇒
  blocking, before the code review: ask the author to redo the code-writing
  with a top-tier model and update the disclosure, the `Assisted-by` trailers
  and the Self-review. A re-check by a top-tier model is not enough. When a
  named model's tier is unclear, ask the author.
- AI disclosure filled with agent + version, model, effort and skills applied
  (see `kornia-workflow`). Verification section quotes real commands and
  output from the PR head (re-run after each commit that touches what they
  test); nothing claimed as checked that was not run.
- If the PR changes a fact a skill states, the skill is updated in the same PR
  (see `kornia-curation`).
- User-visible change ⇒ `changelog.d/<PR>.<type>.md` whose type and text match
  the diff (a `breaking` change filed as `fixed` ⇒ major; a `perf` entry without
  a measured number ⇒ major). Internal-only ⇒ the PR says so (no-changelog).

## 7. Close the loop (every review)

End with a **Skill gaps** section:

- Findings that no skill rule covered: name the owning skill and propose
  the one-line rule (the invariant and how to spot it).
- Rules that were ambiguous or did not fit the PR.
- Reviewers: every blocking or major finding the author's self-review missed
  is a gap. Name the rule that should have caught it, or propose one.
- A defect a review missed that surfaced later (CI, bug report, revert):
  add a planted case under `evals/` (see `evals/README.md`) so the next
  skill edit is tested against it.

Proposed rules land via `kornia-curation`: in the same PR if it is the
author's own learning, otherwise in a small follow-up PR. A skill edit is
not done until every case in `evals/` still passes. Evals run locally
only (no Claude in CI) and cost credits, so the author may skip them: then
the PR says so, and a core maintainer runs `pixi run skills-eval` locally and
quotes the pass summary before merging. Run `python3 scripts/check_skills.py`
after every commit that edits a skill, not only the first: a new backticked
path can collide with an eval key.
