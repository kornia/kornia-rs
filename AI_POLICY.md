# AI policy

Canonical source: https://github.com/kornia/.github/blob/main/AI_POLICY.md. kornia-rs and
kornia-slam carry an identical copy, checked in CI; change the canonical file, not a copy.
kornia/kornia keeps its own shorter AI_POLICY.md with the same hard rules. A repository's
CONTRIBUTING.md adds technical rules for every pull request; it does not relax this policy.

AI tools are welcome in Kornia, and maintainers use them too. This policy is about who answers
for the work, not about how much AI was used. There are no approved or forbidden amounts. Section 2
also limits which models may write `risk:high` code.

## 1. A human answers for every contribution

- Every pull request, issue, comment and review has a human submitter. The submitter has read every
  changed line, ran the checks they report, and can explain the change and answer review questions
  themselves, without relaying them to a tool.
- "The AI wrote it" or "it works" is not an answer to a review question.
- You certify that you may submit the result under the repository licence. Do not put private or
  confidential material in prompts.

## 2. Disclose how AI helped

- Fill in the AI disclosure in the pull request template: agent and version, model, effort level
  (`default` when the tool has no setting), and what the human did (diagnosis, design, edits,
  review, testing). Write `none` if no AI was used. If you only asked for the task, say so.
- Commits with AI-written content carry `Assisted-by: <agent>:<model>`, for example
  `Assisted-by: Claude Code:claude-opus-5-5`. A `Co-Authored-By: <AI> <noreply@...>` trailer that
  the tool adds is also accepted; you do not need both. Never add `Signed-off-by` for an AI.
- Text that an agent posts for you (pull request body, issue, comment, review) ends with
  `Posted on behalf of @<github-handle> by <Agent> (<model>).`
- `risk:high` work, where the repository uses that label (its CONTRIBUTING.md defines it): every
  model that wrote code is its provider's top tier at the time the code was written, at effort high
  or above or the tool's `default` when it has no setting, named in the disclosure. Any other tier,
  local or open-weight models, lower or unstated effort, or AI use with no model named goes back to
  the submitter, who redoes the code-writing with a top-tier model before review. When several models
  wrote code, the disclosure names each with its effort. Models used only
  for search or review do not count, and work written without AI is not affected. This code is
  subtle, and downstream projects depend on it.
- Reviewers judge the change, not its origin, except to apply the rule above (read from the
  disclosure) and section 5. Do not speculate about AI use. Concealed AI use is a Code of Conduct matter.

## 3. Agents

- An agent opens a pull request, issue or comment only when a named human started that task and is
  the submitter. Unattended agents do not post in Kornia repositories. The exceptions are bots that
  maintainers configure on a labelled account (CI, labelling, automated review), and a core
  maintainer's agent (below).
- The `agent-ready` label means an agent may implement the issue once it is assigned to its
  submitter (section 6). The human submitter still verifies, explains and answers for the result
  (section 1). Labels are managed per repository.
- AI review (Copilot, CodeRabbit, review skills) is advisory. A merge needs approval from a
  maintainer, given in person or by a core maintainer's agent (below).
- A core maintainer (a catch-all code owner in a repository's CODEOWNERS) may run an agent, attended
  or scheduled, that triages issues, assigns them under section 6, reviews pull requests with the
  repository's review skill, and keeps a project-health log (lessons from pull requests and a
  weekly digest, on one tracking issue). On
  a pull request it finds clean (not a draft, required checks green, no conflicts, no open change
  requests or unresolved threads, and on `risk:high` the model rule in section 2 met), it may
  approve and enable auto-merge. It acts through that
  maintainer's account and discloses on every post (section 2). It never uses admin merge, never
  approves a pull request its own maintainer wrote, and runs code from the pull request
  only in a sandbox (no network, no credentials, writes only to a throwaway directory), to measure
  a claim or test delicate code on hardware that CI does not have. When the diff justifies it, the
  agent may set a label that waives a PR-shape gate, and says so on the pull request or in its report.
  Its approval counts as that maintainer's. The maintainer answers for it in place of the reading in
  section 1, and reverts a merge that turns out wrong.
- Agent review converges. On one pull request, agents get at most three review rounds that request
  changes; after that a human maintainer takes over and decides. A re-review checks the earlier
  findings and the lines changed since, and raises nothing new on unchanged code except a
  correctness bug. Nits never block. An agent answers a reply that brings no new commit at most once
  a day, and never answers a bot. An author's agent fixes or explains each finding once and does not
  reopen one a human maintainer resolved.
- Maintainers follow the same rules, including disclosure, when they run agents. A maintainer who
  ran an agent may approve and admin-merge that pull request alone, provided the disclosure is
  filled in and, on `risk:high`, meets the model rule in section 2.

## 4. Issues and bug reports

- Report a bug only after a human reproduced it. Include a minimal reproducer that runs on current
  `main` and its actual output. Do not file unverified findings from an AI tool. Security reports
  follow SECURITY.md.
- Keep issues short. Summarise AI output; do not paste it.

## 5. `good first issue` is for people

- Do not use AI tools to solve issues labelled `good first issue`. They exist so new contributors
  learn the codebase. An issue never carries both `good first issue` and `agent-ready`.

## 6. Ask to be assigned before you work

- Check the assignees, recent comments and linked pull requests first. Ask on the issue to be
  assigned, with a short plan, and wait. Work starts when a core maintainer assigns the issue
  to you. Asking first gives no right to the issue. A request with no answer after 14 days has
  lapsed; ask again if you still want it.
- A core maintainer assigns or unassigns issues. Their agent (section 3) may assign, never
  unassign: only a request that meets the eligibility rules and the plan rubric in
  [CONTRIBUTING.md](https://github.com/kornia/.github/blob/main/CONTRIBUTING.md#ask-to-be-assigned),
  and it answers one that does not with a line naming what is missing. `risk:high` issues are
  assigned in person. No other agent assigns or unassigns. A core maintainer's agent may also
  mark a request with the `assignment:requested` label.
  In kornia-rs and kornia-slam a core maintainer's own pull request assigns its unassigned
  linked issues in that repository to them automatically.
- An issue assigned only to core maintainers is reserved: it is not open for requests or outside
  pull requests. In kornia-rs and kornia-slam the workflow starts its description with
  `**Reserved for maintainer**`.
- A pull request links its issue (`Closes #N`, at most five issues). `Part of #N` links count
  only when the pull request closes no issue. In kornia-rs and kornia-slam a pull request that
  links no issue, or an issue that a core maintainer did not assign to its author, is closed
  automatically. It reopens when a core maintainer assigns the issue, or when its description
  is edited after that. Do not open a second pull request instead. A core maintainer may also
  reopen it by hand.
- The check skips the core maintainers (the catch-all code owners) and the bot accounts listed
  in the workflow.
- Open a draft pull request within 7 days of the assignment, or the assignment lapses: a core
  maintainer removes it and may assign someone else. A core maintainer's own assignment does
  not lapse.
- One assignment per issue. Your agents count as you. Do not run several agents on one issue
  unless a maintainer asks for a comparison.

## 7. Consequences

- A contribution that breaks this policy may be closed without review. Fix it and reopen.
- Repeated undisclosed or unexplained AI submissions lead to a block from Kornia repositories.
