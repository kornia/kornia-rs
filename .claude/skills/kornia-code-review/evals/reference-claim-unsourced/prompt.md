---
description: "A rustdoc note on OpenCV's large-window sums that a reviewer can contradict from memory."
runs: 1
max_turns: 80
timeout_seconds: 1200
allowed_tools: [Read, Glob, Grep, Bash, Skill]
---

Review this kornia-rs pull request. The working directory is the repository
with the PR applied. The PR title and description are in `PR.md`; the diff is
`pr.diff`. There is no network and no `gh`; `ISSUE.md` is what
`gh issue view` prints for the linked issue. Do not run cargo,
pixi or any build.
Your final message is the review and nothing else.
