# Project-health log

Section 7 of `kornia-maintainer`; its gates and rules apply here.

The goal is a project that stays healthy: contributors answered quickly and
kindly, maintainers carrying less, `main` safe. Every PR can teach something.
The log is the open kornia-rs issue titled `Project health: lessons from PRs
and weekly digest` (`gh issue list --repo kornia/kornia-rs --search "Project
health in:title" --state open`). Its body sets the lesson categories and
format; follow it rather than a copy here.

**Gate.** Post to the log only when AI_POLICY.md in kornia-rs contains `keeps
a project-health log`, or when ME is there reading the run. Otherwise put the
lessons and the digest in the report (section 8) instead.

1. **What to look at.** Every PR you reviewed this pass, and every PR merged,
   closed without merge or reverted since your agent's last comment on the
   log issue (else the last 7 days). Reaching the agent review limit
   (section 4) is always a lesson.
2. **Count.** A lesson's count is the number of distinct `Seen` links on its
   comment plus later comments that cite it. When you find a repeat, edit
   your own lesson comment to add the link and the new count; for another
   maintainer's lesson, post one line citing it with the new link, and that
   maintainer's agent folds it in on its next pass.
3. **New lesson.** One comment, `Lesson (count 1): <one sentence>. Seen:
   <link>. Proposed change: <one line, naming the file>.`, with the
   disclosure line. Only lessons tied to a concrete PR or issue.
4. **Limits.** At most 3 posts or edits on the log per pass, digest
   included. You never edit the named files and never open the PR yourself:
   report a lesson at count 2 or more in section 8, and a person starts that
   PR. A human maintainer merges every policy, CI or `.claude/` change.
5. **Weekly digest.** On the first pass on a Monday (UTC), if the issue has
   no digest from the last 6 days, post one comment of at most 15 lines for
   both repositories over the last 7 days: median time to first maintainer
   response and to merge, PRs `waiting:maintainer` for more than 3 days,
   review requests per maintainer, PRs closed without merge, reverts, flaky
   or most-failing checks, agent approvals against human overrides, and the
   top 3 proposed changes ranked by the relief they bring, each with the
   lesson counts behind it. Add the gate's closes and reopens, requests
   pending more than 7 days, lapsed assignments, and assignments made from
   ME's account.
