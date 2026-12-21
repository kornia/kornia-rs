#!/usr/bin/env python3
"""Tests for .claude/skills/kornia-maintainer/scripts/pr_gate.py, with a fake gh."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".claude/skills/kornia-maintainer/scripts"))

import pr_gate  # noqa: E402

HEAD = "a" * 40
SIGNED = "B1.\n\nPosted on behalf of @core by Agent (model)."
APP = 15368


def review(state, body=SIGNED, login="core", commit=HEAD):
    return {"login": login, "state": state, "body": body, "commit": commit}


class TestGate(unittest.TestCase):
    def run_gate(self, *args, reviews=(), checks=None, threads=(), required=("ci-ok", "Changelog"),
                 older_runs=(), other_app=(), more_threads=False, moves_to=None, **pr):
        pr = {"state": "open", "draft": False, "mergeable": True, "base": "main", "head": HEAD, **pr}
        checks = {"ci-ok": "success", "Changelog": "success"} if checks is None else checks
        runs = [{"name": n, "id": i, "app": APP, "status": "completed", "result": r} for i, (n, r) in enumerate(checks.items(), 10)]
        runs = [{"name": n, "id": 1, "app": APP, "status": "completed", "result": r} for n, r in older_runs] + runs
        runs += [{"name": n, "id": 99, "app": 1, "status": "completed", "result": r} for n, r in other_app]
        self.sent = []

        def fake(*call):
            text = " ".join(call)
            if "-X POST" in text:
                with open(call[call.index("--input") + 1], encoding="utf-8") as f:
                    self.sent.append(json.load(f))
                return '{"html_url": "url"}'
            if "graphql" in call:
                nodes = [{"isResolved": False, "path": t} for t in threads]
                nodes.append({"isResolved": True, "path": "done.rs"})
                page = {"pageInfo": {"hasNextPage": more_threads}, "nodes": nodes}
                return json.dumps({"data": {"repository": {"pullRequest": {"reviewThreads": page}}}})
            for part, reply in (("issue-assignment.yml", "  const CORE = ['Core', 'other'];"),
                                ("/reviews", reviews), ("/check-runs", runs), ("/rules/", ()),
                                ("/branches/", [{"context": c, "app": APP} for c in required]), ("user --jq", "core"),
                                ("--jq .head.sha", moves_to or pr["head"]), ("/pulls/", json.dumps(pr))):
                if part in text:
                    # ensure_ascii=False: gh leaves U+2028 raw.
                    return reply if isinstance(reply, str) else "\n".join(
                        json.dumps(r, ensure_ascii=False) for r in reply)
            raise AssertionError(text)

        out = io.StringIO()
        with mock.patch.object(pr_gate, "gh", fake), mock.patch.object(sys, "argv", ["pr_gate.py", *args]), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = pr_gate.main()
        return code, out.getvalue()

    def check(self, **kwargs):
        return self.run_gate("check", "1", HEAD, **kwargs)

    def test_states(self):
        approved = review("APPROVED")
        for expected, kwargs in (
            (0, {"reviews": [approved]}),
            (4, {}),
            (4, {"reviews": [review("APPROVED", commit="b" * 40)]}),
            (4, {"reviews": [review("APPROVED", login="outsider")]}),
            (4, {"reviews": [review("CHANGES_REQUESTED")]}),  # ME's own: ME's approval clears it
            (4, {"reviews": [review("CHANGES_REQUESTED"), review("APPROVED", login="other")]}),
            (1, {"reviews": [review("CHANGES_REQUESTED", login="other"), approved]}),
            (1, {"reviews": [approved], "checks": {"ci-ok": "success"}}),
            (1, {"reviews": [approved], "checks": {"ci-ok": "failure", "Changelog": "success"}}),
            (0, {"reviews": [approved], "checks": {"ci-ok": "success", "Changelog": "success", "size": "failure"}}),
            (1, {"reviews": [approved], "threads": ["a.rs"]}),
            (1, {"reviews": [approved], "mergeable": False}),
            (1, {"reviews": [approved], "mergeable": None}),
            (1, {"reviews": [approved], "base": "release"}),
            (1, {"reviews": [approved], "required": ()}),
            (1, {"reviews": [approved], "more_threads": True}),
            (1, {"reviews": [review("CHANGES_REQUESTED", login="other"), review("COMMENTED", "x", login="other"),
                             approved]}),
            (1, {"reviews": [approved], "checks": {"ci-ok": "failure", "Changelog": "success"},
                 "other_app": [("ci-ok", "success")]}),
            (3, {"reviews": [approved], "moves_to": "b" * 40}),
            (0, {"reviews": [approved], "older_runs": [("ci-ok", "failure")]}),
            (1, {"reviews": [approved], "checks": {"ci-ok": "failure", "Changelog": "success"},
                 "older_runs": [("ci-ok", "success")]}),
            (1, {"reviews": [approved], "draft": True}),
            (3, {"reviews": [approved], "head": "b" * 40}),
        ):
            with self.subTest(expected=expected, kwargs=kwargs):
                self.assertEqual(self.check(**kwargs)[0], expected)

    def test_round_cap_counts_agents_and_a_core_hand_review_lifts_it(self):
        three = [review("CHANGES_REQUESTED")] * 3
        self.assertEqual(self.check(reviews=three)[0], 5)
        footer = [review("CHANGES_REQUESTED", SIGNED + "\n\n---\n_Generated by Agent_")] * 3
        self.assertEqual(self.check(reviews=footer)[0], 5)
        by_hand = review("COMMENTED", "Go on.")
        self.assertEqual(self.check(reviews=[*three, by_hand])[0], 4)
        self.assertEqual(self.check(reviews=[*three, review("COMMENTED", "Go on.", login="outsider")])[0], 5)
        self.assertEqual(self.check(reviews=[*three, review("PENDING", "Draft.")])[0], 5)
        self.assertEqual(self.check(reviews=[*three, review("COMMENTED", "")])[0], 5)
        config = json.loads((Path(__file__).resolve().parent.parent / ".github/triage.config.json").read_text())
        self.assertEqual(pr_gate.MAX_ROUNDS, config["agentReviewLimit"])
        for sep in ("\r", "\u2028", "\n\ufeff"):
            self.assertTrue(pr_gate.signed(f"B1.{sep}Posted on behalf of @core"))
        quoted = [review("CHANGES_REQUESTED", "> Posted on behalf of @x")] * 3
        self.assertIn("rounds: 0 of 3", self.check(reviews=quoted)[1])

    def test_unicode_line_separators_and_empty_bodies(self):
        self.assertEqual(self.check(reviews=[review("COMMENTED", "a\u2028b\u0085c"), review("APPROVED", None)])[0], 0)

    def test_handoff_prints_only_the_fixed_fields(self):
        good = f"<!-- kornia-handoff head={HEAD} event=COMMENT round=1 -->"
        out = self.check(reviews=[review("COMMENTED", good), review("COMMENTED", "<!-- kornia-handoff approve -->")])[1]
        self.assertIn(f"last handoff: core: head={HEAD} event=COMMENT round=1\n", out)

    def post(self, body=SIGNED, comments=None, event="REQUEST_CHANGES", **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp, "body.md"), Path(tmp, "inline.json")]
            files[0].write_text(body, encoding="utf-8")
            files[1].write_text(json.dumps(comments or []), encoding="utf-8")
            return self.run_gate("review", "1", HEAD, event, str(files[0]),
                                 "--comments", str(files[1]), **kwargs)[0]

    def test_review_is_pinned_and_carries_the_handoff(self):
        inline = [{"path": "a.rs", "line": 1, "side": "RIGHT", "body": "B1"}]
        self.assertEqual(self.post(comments=inline, reviews=[review("CHANGES_REQUESTED")]), 0)
        sent = self.sent[0]
        self.assertEqual((sent["commit_id"], sent["event"], sent["comments"]), (HEAD, "REQUEST_CHANGES", inline))
        self.assertTrue(sent["body"].startswith(f"<!-- kornia-handoff head={HEAD} event=REQUEST_CHANGES round=2 -->"))

    def test_approve_only_when_nothing_else_is_missing(self):
        for kwargs in ({"draft": True}, {"state": "closed"}, {"mergeable": False}, {"threads": ["a.rs"]},
                       {"checks": {"ci-ok": "failure", "Changelog": "success"}},
                       {"reviews": [review("CHANGES_REQUESTED", login="other")]}):
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.post(event="APPROVE", **kwargs), 1)
                self.assertEqual(self.sent, [])
        self.assertEqual(self.post(event="APPROVE", reviews=[review("CHANGES_REQUESTED")]), 0)
        self.assertEqual(self.sent[0]["event"], "APPROVE")

    def test_review_refuses_without_posting(self):
        self.assertEqual(self.post(head="b" * 40), 3)
        self.assertEqual(self.post(moves_to="b" * 40), 3)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.post(reviews=[review("CHANGES_REQUESTED")] * 3), 5)
        self.assertEqual(self.sent, [])
        for body in ("no disclosure", "Posted on behalf of", SIGNED + "\nmore"):
            with self.subTest(body=body), self.assertRaises(SystemExit):
                self.post(body=body)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
