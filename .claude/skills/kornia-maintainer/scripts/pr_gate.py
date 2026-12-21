#!/usr/bin/env python3
"""Head-pinned PR check and review for a core maintainer's agent.

  pr_gate.py check  N SHA                                      state and what is missing
  pr_gate.py review N SHA EVENT BODY_FILE [--comments FILE]    post one review at SHA

SHA is the full head that was read. FILE is a JSON list of {path, line, side, body}.
Exit codes: 0 clean and approved at this head, or posted; 1 blocked or error; 3 the
live head is not SHA; 4 only a maintainer's approval is missing (ME's own change request may stand); 5 the agent review
limit is reached. Needs python3 and gh. It never merges.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

MAX_ROUNDS = 3  # AI_POLICY.md section 3; agentReviewLimit in .github/triage.config.json
MOVED, NEEDS_APPROVAL, CAPPED = 3, 4, 5
PASSED = {"success", "skipped", "neutral"}
# Same rule as AGENT_LINE and agentLimitReached in .github/scripts/pr_triage.mjs.
AGENT_LINE = re.compile(r"^[\s*_]*(?:<sub>)?Posted on behalf of\b", re.I | re.M)
DISCLOSURE = re.compile(r"^Posted on behalf of @[\w-]+ by [^()\n]+ \([^()\n]+\)\.$")  # AI_POLICY.md section 2
HANDOFF = re.compile(r"<!-- kornia-handoff (head=[0-9a-f]{40} event=[A-Z_]+ round=\d+) -->")
THREADS = """query($o:String!,$r:String!,$n:Int!){repository(owner:$o,name:$r){pullRequest(number:$n){
reviewThreads(first:100){pageInfo{hasNextPage} nodes{isResolved path}}}}}"""


def gh(*args):
    done = subprocess.run(["gh", "api", *args], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"gh api {' '.join(args[:3])}: {done.stderr.strip() or done.stdout.strip()}")
    return done.stdout


def rows(path, jq):
    """Every page of a list. Split on \\n only: gh leaves U+2028 raw inside strings."""
    return [json.loads(line) for line in gh("--paginate", path, "--jq", f"{jq}|@json").split("\n") if line]


def send(path, payload):
    """POST from a file: an empty stdin pipe would silently send GitHub's defaults."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(payload, f)
    try:
        return json.loads(gh("-X", "POST", path, "--input", f.name))
    finally:
        os.unlink(f.name)


def signed(body):
    # JavaScript's ^ also matches after \r, U+2028 and U+2029, and its \s covers a BOM.
    return bool(AGENT_LINE.search(re.sub("[\r\u2028\u2029]", "\n", (body or "").replace("\ufeff", " "))))


def core_maintainers(repo):
    text = gh(f"repos/{repo}/contents/.github/workflows/issue-assignment.yml", "-H", "Accept: application/vnd.github.raw")
    found = re.search(r"^\s*const CORE\s*=[^\[]*\[([^\]]*)\]", text, re.M)
    if not found:
        sys.exit(f"no CORE list in {repo} issue-assignment.yml")
    return {login.lower() for login in re.findall(r"['\"]([^'\"]+)['\"]", found[1])}


def rounds_used(reviews, core):
    """(agent change-request rounds, limit reached). A core maintainer's later hand review lifts it."""
    def by_agent(r):
        return signed(r["body"])
    agent = [i for i, r in enumerate(reviews) if r["state"] == "CHANGES_REQUESTED" and by_agent(r)]
    if len(agent) < MAX_ROUNDS:
        return len(agent), False
    lifted = any(r["login"].lower() in core and not by_agent(r) and (r["state"] != "COMMENTED" or r["body"])
                 for r in reviews[agent[MAX_ROUNDS - 1] + 1:])
    return len(agent), not lifted


def check_problems(repo, sha, branch):
    """(problems in required checks, notes about the others)."""
    required = {(c["context"], c["app"]) for c in rows(
        f"repos/{repo}/rules/branches/{branch}", '.[]|select(.type=="required_status_checks")'
        '|.parameters.required_status_checks[]|{context,app:.integration_id}')}
    required |= {(c["context"], c["app"]) for c in rows(
        f"repos/{repo}/branches/{branch}", ".protection.required_status_checks.checks[]?|{context,app:.app_id}")}
    if not required:
        return [f"no required checks found for {branch}"], []
    runs = rows(f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
                ".check_runs[]|{name,id,status,app:.app.id,result:(.conclusion//.status)}")
    found = []
    for name, app in sorted(required, key=str):  # a same-named check of another app does not count
        mine = [r for r in runs if r["name"] == name and app in (None, -1, r["app"])]
        result = max(mine, key=lambda r: r["id"])["result"] if mine else "has not reported"
        if result not in PASSED:
            found.append(f"required check {name}: {result}")
    newest = {r["name"]: r for r in sorted(runs, key=lambda r: r["id"])}
    names = {name for name, _ in required}
    return found, [f"check {name} (not required): {r['result']}" for name, r in sorted(newest.items())
                   if r["status"] == "completed" and r["result"] not in PASSED and name not in names]


def problems(repo, n, pr, sha, reviews, me):
    """(what blocks an approval by ME, notes). ME's own change request is a note: ME's approval clears it."""
    found = []
    if pr["state"] != "open" or pr["draft"]:
        found.append("not an open, non-draft PR")
    if pr["base"] != "main":
        found.append(f"base is {pr['base']}")
    if pr["mergeable"] is not True:
        found.append("has conflicts" if pr["mergeable"] is False else "mergeability not computed yet, run again")
    standing = {r["login"]: r["state"] for r in reviews if r["state"] != "COMMENTED"}
    found += [f"open change request by {login}" for login, state in standing.items()
              if state == "CHANGES_REQUESTED" and login != me]
    owner, name = repo.split("/")
    threads = json.loads(gh("graphql", "-f", f"query={THREADS}", "-F", f"o={owner}", "-F", f"r={name}", "-F", f"n={n}")
                         )["data"]["repository"]["pullRequest"]["reviewThreads"]
    if threads["pageInfo"]["hasNextPage"]:
        found.append("more than 100 threads, check them by hand")
    found += [f"unresolved thread on {t['path']}" for t in threads["nodes"] if not t["isResolved"]]
    failed, notes = check_problems(repo, sha, pr["base"])
    if standing.get(me) == "CHANGES_REQUESTED":
        notes.insert(0, f"open change request by {me}, cleared only by a new approval from {me}")
    return found + failed, notes


def approved_at(reviews, sha, core):
    standing = {r["login"].lower(): r for r in reviews if r["state"] != "COMMENTED"}
    if any(r["state"] == "CHANGES_REQUESTED" for r in standing.values()):
        return False
    return any(r["state"] == "APPROVED" and r["commit"] == sha for login, r in standing.items() if login in core)


def moved(path, sha):
    """Read the head again: the reads before a verdict or a post take seconds."""
    head = gh(path, "--jq", ".head.sha").strip()
    if head != sha:
        print(f"live head is {head}, not {sha}: read the new commits first", file=sys.stderr)
    return head != sha


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="kornia/kornia-rs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("check", "review"):
        p = sub.add_parser(cmd)
        p.add_argument("number", type=int)
        p.add_argument("sha")
    p.add_argument("event", choices=("APPROVE", "REQUEST_CHANGES", "COMMENT"))
    p.add_argument("body_file")
    p.add_argument("--comments", metavar="FILE")
    a = ap.parse_args()

    path = f"repos/{a.repo}/pulls/{a.number}"
    pr = json.loads(gh(path, "--jq", "{state,draft,mergeable,base:.base.ref,head:.head.sha}"))
    if pr["head"] != a.sha:
        print(f"live head is {pr['head']}, not {a.sha}: read the new commits first", file=sys.stderr)
        return MOVED
    core = core_maintainers(a.repo)
    reviews = rows(f"{path}/reviews?per_page=100", ".[]|{login:(.user.login//\"ghost\"),state,body,commit:.commit_id}")
    reviews = [r for r in reviews if r["state"] != "PENDING"]  # ME's own unsent draft
    me = gh("user", "--jq", ".login").strip()
    rounds, capped = rounds_used(reviews, core)

    if a.cmd == "check":
        handoffs = [f"{r['login']}: {m[1]}" for r in reviews if (m := HANDOFF.search(r["body"] or ""))]
        found, notes = problems(a.repo, a.number, pr, a.sha, reviews, me)
        if moved(path, a.sha):
            return MOVED
        print(f"agent change-request rounds: {rounds} of {MAX_ROUNDS}\nlast handoff: {(handoffs or ['none'])[-1]}")
        for line in found + [f"note: {n}" for n in notes]:
            print(f"- {line}")
        if capped:
            print("LIMIT REACHED: a human maintainer decides")
            return CAPPED
        if found:
            print("BLOCKED")
            return 1
        done = approved_at(reviews, a.sha, core)
        print("CLEAN" if done else "NEEDS APPROVAL at this head, nothing else")
        return 0 if done else NEEDS_APPROVAL

    with open(a.body_file, encoding="utf-8") as f:
        text = f.read().strip()
    if not DISCLOSURE.match(text.split("\n")[-1]):
        sys.exit(f"{a.body_file} does not end in the disclosure line (AI_POLICY.md section 2)")
    if capped:
        print("agent review limit reached: a human maintainer decides", file=sys.stderr)
        return CAPPED
    if a.event == "APPROVE":
        found, _ = problems(a.repo, a.number, pr, a.sha, reviews, me)
        if found:
            print("not approved:", *found, sep="\n- ", file=sys.stderr)
            return 1
    comments = []
    if a.comments:
        with open(a.comments, encoding="utf-8") as f:
            comments = json.load(f)
    rounds += a.event == "REQUEST_CHANGES"
    body = f"<!-- kornia-handoff head={a.sha} event={a.event} round={rounds} -->\n{text}"
    if moved(path, a.sha):
        return MOVED
    print(send(f"{path}/reviews", {"commit_id": a.sha, "event": a.event, "body": body, "comments": comments})["html_url"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
