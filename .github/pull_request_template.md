## What does this pull request do?

<!-- Explain the problem and the change. A few clear sentences are enough. -->

<!-- For user-visible changes, add changelog.d/<PR>.<type>.md (breaking, added, perf, fixed); see changelog.d/README.md.
For internal changes without a fragment, say so and ask for the no-changelog label. -->

## Related issue

<!-- Required: the issue this PR addresses, as `Fixes #<number>`. -->

## What did you check?

<!-- List the tests, benches, or manual checks you ran, and include useful results.
Say what failed or was not run. Perf-sensitive change: before/after `cargo bench` numbers. -->

```text
$ pixi run pr-check  # or pixi run skills-check for docs/skills-only changes; see kornia-workflow
```

## Self-review (required)

<!-- Run the kornia-code-review skill from .claude/skills on `git diff main...HEAD`
in a fresh session, or in a subagent with no authoring context (not a fork), e.g.
tell your agent: "in a fresh session, self-review my diff with
.claude/skills/kornia-code-review for issue #<n>",
fix in-scope findings, file an issue for an out-of-scope one, and paste the
output here. The PR check fails while this section has no verdict or
`Reviewed-at` is missing or not an ancestor of the PR head. -->
```text
Reviewed-at: <full commit sha>
Verdict:

Reuse searches: (library code only)

Skill gaps:
```

## Follow-ups

<!-- Out-of-scope findings only: `- #123 — one-line reason`. Write "none" if empty. -->

## AI usage disclosure

<!-- Exact names, e.g. `Claude Code 2.x`, `claude-opus-5-5`, `high`. No AI used: write
`none` for Agent + version and leave Model, Effort level and Skills applied empty. -->
- **Agent + version:**
- **Model:**
- **Effort level:**
- **Skills applied:** (names from `.claude/skills/`)
- **Human vs AI part:** (e.g. "human diagnosed the bug and reviewed the diff, agent wrote the fix and tests")
