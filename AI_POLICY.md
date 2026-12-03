# AI policy

Canonical source: https://github.com/kornia/.github/blob/main/AI_POLICY.md. kornia-rs and
kornia-slam carry an identical copy, checked in CI; change the canonical file, not a copy.
kornia/kornia keeps its own shorter AI_POLICY.md with the same hard rules. A repository's
CONTRIBUTING.md adds technical rules for every pull request; it does not relax this policy.

AI tools are welcome in Kornia, and maintainers use them too. This policy is about who answers
for the work, not about how much AI was used. There are no approved or forbidden amounts.

## 1. A human answers for every contribution

- Every pull request, issue, comment and review has a human submitter. The submitter has read every
  changed line, ran the checks they report, and can explain the change and answer review questions
  themselves, without relaying them to a tool.
- "The AI wrote it" or "it works" is not an answer to a review question.
- You certify that you may submit the result under the repository licence. Do not put private or
  confidential material in prompts.

## 2. Disclose how AI helped

- Fill in the AI disclosure in the pull request template: agent and version, model, and what the
  human did (diagnosis, design, edits, review, testing). Write `none` if no AI was used. If you only
  asked for the task, say so.
- Commits with AI-written content carry `Assisted-by: <agent>:<model>`, for example
  `Assisted-by: Claude Code:claude-opus-5-5`. A `Co-Authored-By: <AI> <noreply@...>` trailer that
  the tool adds is also accepted; you do not need both. Never add `Signed-off-by` for an AI.
- Text that an agent posts for you (pull request body, issue, comment, review) ends with
  `Posted on behalf of @<github-handle> by <Agent> (<model>).`
- Reviewers judge the change, not its origin. Do not speculate about AI use. Concealed AI use is a
  Code of Conduct matter.

## 3. Agents

- An agent opens a pull request, issue or comment only when a named human started that task and is
  the submitter. Unattended agents do not post in Kornia repositories. The exception is bots that
  maintainers configure on a labelled account (CI, labelling, automated review).
- The `agent-ready` label means an agent may implement the issue. The human submitter still
  verifies, explains and answers for the result (section 1). Labels are managed per repository.
- AI review (Copilot, CodeRabbit, review skills) is advisory. A merge needs approval from a human
  maintainer.
- Maintainers follow the same rules, including disclosure, when they run agents. A maintainer who
  ran an agent may approve and admin-merge that pull request alone, provided the disclosure is
  filled in.

## 4. Issues and bug reports

- Report a bug only after a human reproduced it. Include a minimal reproducer that runs on current
  `main` and its actual output. Do not file unverified findings from an AI tool. Security reports
  follow SECURITY.md.
- Keep issues short. Summarise AI output; do not paste it.

## 5. `good first issue` is for people

- Do not use AI tools to solve issues labelled `good first issue`. They exist so new contributors
  learn the codebase. An issue never carries both `good first issue` and `agent-ready`.

## 6. Claim before you work

- Check the assignees, recent comments and linked pull requests first. Claim with a comment
  ("taking this" and a one-line plan); assign yourself if you can.
- Open a draft pull request that links the issue (`Closes #N`) within 7 days, or the claim lapses
  and anyone may take the issue after saying so.
- One claim per issue. Your agents count as you. Do not run several agents on one issue unless a
  maintainer asks for a comparison.

## 7. Consequences

- A contribution that breaks this policy may be closed without review. Fix it and reopen.
- Repeated undisclosed or unexplained AI submissions lead to a block from Kornia repositories.
