@AGENTS.md

The operational guide is [AGENTS.md](AGENTS.md); the line above imports it for Claude Code.

- Read the relevant skills in `.claude/skills/` before starting a task.
- Start from the smallest relevant code path; run focused checks before broad claims.
- Say what you verified and what remains unverified.
- Before opening a PR: run the local checks for your change from `.claude/skills/kornia-workflow/SKILL.md` (`pixi run pr-check` for Rust; `pixi run skills-check` for docs/skills-only), then self-review in a fresh session or a subagent with no authoring context (not a fork) with `.claude/skills/kornia-code-review` and paste its output in the PR's Self-review section. Write the PR body from `.github/pull_request_template.md` and open it with `gh pr create --body-file`.
