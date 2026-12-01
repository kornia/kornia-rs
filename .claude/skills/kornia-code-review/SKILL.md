---
name: kornia-code-review
description: Use when reviewing a kornia-rs PR or diff, and as the mandatory self-review before opening one. If you wrote the diff, do not run it in your own context. Start a fresh session or a subagent with no authoring context (not a fork) and have it run this skill. Covers scope and size against the linked issue (blocking), performance (copies, allocations, latency, system load), benchmark obligations, correctness traps, probing claimed checks, skill compliance, and reporting findings as measured vs inferred. Trigger on "review this PR", "review my diff", "is this ready", "self-review", "open a PR".
---

# Reviewing kornia-rs changes

Two uses, same procedure:

- **Self-review (mandatory before opening a PR).** Run this skill in a fresh
  session, or in a subagent with no authoring context (not a fork), that reviews the diff against the target branch (`git diff <base>...HEAD`), the linked issue
  (its text may be pasted, but §0 step 1 still blocks an issue the reviewer cannot
  read itself) and this skill — never in the authoring session, which grades
  reasoning it has already committed to (the eval harness runs reviewers fresh
  and is run with a different judge model, for the same reason; see
  `evals/README.md`). Fix what it finds, and paste the final output in the
  PR's **Self-review** section.
- **Review.** A maintainer starts from the author's self-review: checks its
  findings against the diff, then runs this skill where the self-review looks
  thin, and records what it missed (section 7).

Judge the change, not its author: do not speculate about whether or how AI
was used (disclosure belongs to the author, `AI_POLICY.md`). A defect is a
defect whoever wrote it.

## Output

```
Verdict: approve | request changes | comment
<findings, blocking first>
```

Every finding, scope findings included, is one line:
`path:line — severity — problem — fix — [measured|inferred]`.
Include a tagged line for a finding or a checked concern with evidence. Omit
categories with no useful result. `pr-validation.yml` fails a Self-review with
no tagged line, with a blocking finding, or with `Verdict: request changes`.

- `path:line`: line in the new file at the PR head (old file for deleted
  lines). Findings about the PR description use `PR body`.
- Severity: **blocking** (must change before merge), **major** (should
  change), **minor** (worth changing), **nit** (optional). Any blocking ⇒
  verdict is request changes. Severity is per finding, as the section
  that raises it says; never lower one because other blockers already decide
  the verdict. One problem per line: never merge findings of different
  severities into one.
- Always blocking: no linked issue or an unreadable one, an out-of-scope
  hunk, a needed split, a missing Self-review. A finding whose fix is "split it out", "drop the
  hunk" or "move it to its own PR" is one of these, so it is blocking.
- **Measured** = you ran a command and quote its output, in the finding or in
  the `Reuse searches` block it cites (a reuse finding filed under another
  section is still measured). "I ran X and it returned Y" without the quoted
  output is inferred. **Inferred** = from reading code only. Inferred is
  enough to block on scope and on correctness the code shows conclusively.
  Perf claims need the author's measurement; the burden is on the PR, not
  the reviewer. Run a bench or test yourself when it is cheap and settles a
  disagreement.
- Never write "should be faster" or "tests pass" without output. "Tests
  pass" is no evidence for a path no test exercises: check one exists, and
  that it ran (name or count in the output). `#[ignore]`, unmet
  `required-features` and `#[cfg(target_arch = ...)]` tests skip silently.

## 0. Scope and size (check first, blocking)

PRs are small and do exactly what the linked issue asks. Before reviewing
code:

1. Read the linked issue (`gh issue view <n> -R kornia/kornia-rs`). No linked
   issue ⇒ blocking, including maintainer-requested work. Issue unreadable
   (no access or network) ⇒ blocking until it can be read. Still finish the
   review against the quoted text and PR purpose, and flag any hunk outside
   that purpose as out of scope.
2. Map every changed file/hunk to the issue. Any hunk that does not serve it
   (drive-by refactors, renames, formatting of untouched code, unrelated deps,
   extra features, "while I was here" fixes) ⇒ blocking: out of scope — not
   required by #<issue>; move to its own PR.
3. More than one concern (e.g. feature + refactor, two ops, tooling + policy)
   ⇒ blocking: split required, with the proposed split.
4. Over ~400 changed lines (docs count; lockfiles and generated files do not)
   needs a stated reason why it cannot be split; without one ⇒ blocking:
   split required.
5. The description covers the complete diff against the PR’s target branch. A claimed change missing from the diff, or a
   change the description does not mention ⇒ major.

Being in scope does not make a change acceptable. If the issue itself asks
for something that breaks a skill rule (e.g. reimplementing an existing
helper), push back on the issue instead of approving it.

Sections 0b–4 apply to library code under `crates/`, the Rust and Python sources in
`kornia-py/`, and the sources and public headers in `kornia-cpp/`. For tooling, CI or docs PRs, skip them and do section 4b.

## 0b. Reuse, duplication and novelty (library code)

Search for existing implementations when the diff introduces a library helper,
type or kernel, or replaces an existing helper call. Report the search command
(`$ rg …`) and a relevant `path:line` hit or `no hits` under Self-review.
Inline evidence and a `Reuse searches` block are both accepted. Cite the hit on
a separate `[measured]` reuse finding when the same hunk also has an inferred
correctness defect. Reviewers assess whether the search addresses the actual
operation. A documentation edit or a pure deletion alone needs no search log.

1. **Does kornia already have it?** Name the job in one line (e.g. "pad an
   image with reflected borders", "rotate a vector by a quaternion"), then
   search by verb, by math and by signature, not only by the new name:
   `rg -n "fn \w*<verb>\w*" crates/`, `rg -n "<InputType>.*-> .*<OutputType>" crates/`,
   and the owning crate in the `AGENTS.md` crate table. Check `pub(crate)` and
   private items in the same crate too. A helper on vectors, matrices or point
   sets is searched as methods of the owning crate's types too
   (`rg -n "pub fn (dot|cross|normalize|mean)" crates/kornia-algebra`). A reuse claim
   should cover the crates and types that own the operation. A match ⇒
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
   - The rustdoc names the reference (paper, OpenCV function, crate).
   - At least one test pins values from that reference (OpenCV,
     scikit-image, numpy), saying how they were generated. Self-consistency
     or range checks alone ⇒ major.
   - Perf claims are benched against the fastest existing implementation.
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

If the diff changes an algorithm, allocation, dispatch, synchronization, or
data movement in a hot path (`crates/*/src/**` kernels, color, resize, warp,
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
  deliberate departure (e.g. strict vs `>=` maxima) is stated in the rustdoc.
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
or claims (validator, CI step, lint, hook):

- Re-run the PR's own negative probes, then try the exact bug the PR says it
  fixes, plus a rephrasing of it. A check that passes the original bug ⇒
  blocking. Work on a copy (`git archive HEAD | tar -x -C <tmp>`; without git,
  `patch -R -p1 < pr.diff` on a copy gives the base), never with
  `git checkout --` on a tree with uncommitted work.
- Run the old and new checks on the same probes. If an input used to fail
  and now passes, identify the requirement that changed. An unexplained loss
  of coverage blocks. For an intentional policy change, test the newly
  accepted case and a nearby case that must still fail.
- Review each removed probe against the requirement it protected. Keep it
  if that requirement still applies, or explain its retirement in the PR.
  Self-tests run against the real source of truth (the file the fact comes
  from), not a one-item fixture that hides false positives.
- A check that is new in the PR has no old version on `main`: compare it with
  its first commit in the PR, and run it on the original bug text from `main`.
- Check what the docs claim the check covers against what it actually matches.
- Workflows: note which ref they run from (`pull_request_target` runs from
  `main`, so a PR cannot show its own new logic working).

## 5. Skill compliance

Check the diff against `kornia-coding-style` (naming, `thiserror`, no
`unwrap` in library code, `// SAFETY:`, rustdoc) and `kornia-api-flavor`.
Cite the rule; don't restate it here. If the PR changes the skills
themselves, review against the skills on `main` and call out the self-reference;
where a skill is new in the PR, say so and don't hold the PR to it as if it
were already policy.

## 6. PR hygiene

- **Self-review** section has the pasted output of this skill. Missing, empty,
  or unsubstantiated output ⇒ blocking. A self-review needs a verdict and at
  least one tagged finding or evidence-backed checked concern. Run a search,
  probe, or command when the diff creates a question that it can settle.
- Ask the author a concrete question when an unresolved ambiguity could change
  the review. Judge the answer by its content, never by whether it "reads as"
  AI-written.
- AI disclosure filled with agent + version, model, effort and skills applied
  (see `kornia-workflow`). Verification section quotes real commands and
  output from the PR head (re-run after each commit that touches what they
  test); nothing claimed as checked that was not run.
- If the PR changes a fact a skill states, the skill is updated in the same PR
  (see `kornia-curation`).
- User-visible change ⇒ `changelog.d/<PR>.<type>.md` whose type and text match
  the diff (a `breaking` change filed as `fixed` ⇒ major; a `perf` entry without
  a measured number ⇒ major). Internal-only ⇒ the PR says so (no-changelog).

## 7. Improve the review process when needed

Record a process gap when it is recurring or materially affects review quality.
Name the owning skill and propose the smallest rule that would prevent it. A
defect that later escaped review may warrant a planted case under `evals/`.
Route both through `kornia-curation`, which decides whether guidance or an
evaluation update is warranted.
