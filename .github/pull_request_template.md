## What does this pull request do?

<!-- Explain the problem and the change. A few clear sentences are enough. -->

<!-- For user-visible changes, add changelog.d/<PR>.<type>.md (breaking, added, perf, fixed); see changelog.d/README.md.
For internal changes without a fragment, say so and ask for the no-changelog label. -->

## Related issue

<!-- Required: the issue this PR addresses, as `Fixes #<number>`. -->

## What did you check?

<!-- List the tests, benches, or manual checks you ran, and include useful results.
Say what failed or was not run. Perf-sensitive change: before/after numbers go under Benchmarks. -->

```text
$ pixi run pr-check  # or pixi run skills-check for docs/skills-only changes; see kornia-workflow
```

## Benchmarks

<!-- Required when the change touches library or binding sources (CONTRIBUTING.md, PR shape gates):
before/after `cargo bench` numbers with units, the command and the machine, or a changed bench.
Otherwise delete this section. -->

## Self-review (required)

<!-- Run the kornia-code-review skill from .claude/skills on `git diff main...HEAD`
in a fresh session, or in a subagent with no authoring context (not a fork), e.g.
tell your agent: "in a fresh session, self-review my diff with
.claude/skills/kornia-code-review for issue #<n>",
fix what it finds, and paste its final output here. The PR check fails while this
section has no verdict. -->
```text
Verdict:

Reuse searches: (library code only)

Skill gaps:
```

## AI usage disclosure

<!-- Exact names, e.g. `Claude Code 2.x`, `claude-opus-5-5`, `high`. No AI used: write
`none` for Agent + version and leave Model, Effort level and Skills applied empty. Effort level is
`default` when the tool has no setting. When several models wrote code, list each with its effort.
On `risk:high` work, follow the model rule in AI_POLICY.md section 2. -->
- **Agent + version:**
- **Model:**
- **Effort level:**
- **Skills applied:** (names from `.claude/skills/`)
- **Human vs AI part:** (e.g. "human diagnosed the bug and reviewed the diff, agent wrote the fix and tests")
