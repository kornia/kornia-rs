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
$ <command run>
<result>
```

## Self-review (required)

<!-- Run the kornia-code-review skill from .claude/skills on the diff against the PR target branch
in a fresh session, or in a subagent with no authoring context. Fix what it
finds, then paste its final output and evidence here. The PR check requires a
verdict and at least one `[measured]` or `[inferred]` line. For new library
helpers or types, include the search command (`$ rg …`) and a relevant path:line
hit or `no hits`. -->
```text
Verdict:

path:line — severity — problem — fix — [measured|inferred]
```

## AI usage disclosure

<!-- Exact names, e.g. `Claude Code 2.x`, `claude-opus-5-5`, `high`. No AI used: write
`none` for Agent + version and leave Model, Effort level and Skills applied empty. -->
- **Agent + version:**
- **Model:**
- **Effort level:**
- **Skills applied:** (names from `.claude/skills/`)
- **Human vs AI part:** (e.g. "human diagnosed the bug and reviewed the diff, agent wrote the fix and tests")
