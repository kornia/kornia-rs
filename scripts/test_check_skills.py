#!/usr/bin/env python3
"""Tests for skill validation helpers."""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_skills  # noqa: E402


class TestEvalSelfReview(unittest.TestCase):
    legacy_review = (
        "## Self-review\nVerdict: approve\n"
        "§4 — no finding — checked the diff — [inferred]\n"
        "Reuse searches:\n  $ rg helper crates/\nSkill gaps: none\n"
    )

    def test_accepts_legacy_and_concise_reviews(self):
        self.assertIsNone(check_skills.self_review_error(self.legacy_review))
        concise = "## Self-review\nVerdict: approve\nchecked scope against #1 — [inferred]\n"
        self.assertIsNone(check_skills.self_review_error(concise))

    def test_rejects_missing_or_unresolved_reviews(self):
        for old, new in (
            ("## Self-review", "Self-review:"),
            ("Verdict: approve", "Verdict: pending"),
            ("approve", "request changes"),
            ("[inferred]", "<!-- [measured] -->"),
            ("no finding", "blocking"),
        ):
            with self.subTest(new=new):
                self.assertIsNotNone(check_skills.self_review_error(self.legacy_review.replace(old, new)))

    def test_tag_after_self_review_does_not_count(self):
        body = self.legacy_review.replace("[inferred]", "") + "\n## Tests\n[measured]"
        self.assertEqual(check_skills.self_review_error(body), "missing [measured] or [inferred] line")


class TestSelfReviewFreshness(unittest.TestCase):
    rule = (
        "---\ndescription: Use for a self-review in a fresh session\n---\n\n"
        "- **Self-review (mandatory before opening a PR).** Run in a fresh session"
    )

    def test_rule_needs_the_phrase_in_description_and_bullet(self):
        self.assertFalse(check_skills.self_review_rule_stale(self.rule))
        self.assertTrue(check_skills.self_review_rule_stale(self.rule.replace("a self-review in a fresh session", "a self-review")))
        self.assertTrue(check_skills.self_review_rule_stale(self.rule.replace("Run in a fresh session", "The author runs this")))

    def test_the_real_rule_without_the_phrase_is_stale(self):
        rule = (check_skills.ROOT / check_skills.SELF_REVIEW_SKILL).read_text(encoding="utf-8")
        reverted = re.sub(r"fresh\s+session", "session", rule)
        self.assertNotEqual(reverted, rule)
        self.assertTrue(check_skills.self_review_rule_stale(reverted))

    def test_errors_are_wired_to_the_owning_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rule = root / check_skills.SELF_REVIEW_SKILL
            rule.parent.mkdir(parents=True, exist_ok=True)
            rule.write_text(self.rule, encoding="utf-8")
            with mock.patch.object(check_skills, "ROOT", root):
                self.assertEqual(check_skills.self_review_rule_errors(), [])
                rule.write_text("- **Self-review (mandatory before opening a PR).** The author runs this", encoding="utf-8")
                self.assertTrue(any("rule does not require" in e for e in check_skills.self_review_rule_errors()))


class TestEvalsStrict(unittest.TestCase):
    def strict(self, paths, env=None):
        with mock.patch.object(os, "environ", env or {}), \
             mock.patch.object(check_skills.changelog, "changed", return_value=set(paths)):
            return check_skills.evals_strict("origin/main")[0]

    def test_owned_changes_are_strict(self):
        for path in (
            ".claude/skills/kornia-code-review/evals/clean-empty-image/merged.diff",
            ".claude/skills/kornia-code-review/SKILL.md",
            ".agents/skills/kornia-code-review/SKILL.md",
            "scripts/check_skills.py",
            "scripts/skill_evals.py",
        ):
            self.assertTrue(self.strict({"crates/kornia-imgproc/src/lib.rs", path}), path)

    def test_other_changes_only_warn(self):
        self.assertFalse(self.strict({"crates/kornia-imgproc/src/distance_transform.rs", "changelog.d/1.fixed.md"}))
        self.assertFalse(self.strict({".github/workflows/ci.yml", "docs/index.md"}))
        self.assertFalse(self.strict(set()), "nothing changed against the base: main itself")
        self.assertFalse(self.strict({"docs/.claude/skills/x.md", "scripts/check_skills_old.py"}))

    def test_environment_overrides_the_diff(self):
        self.assertFalse(self.strict({"crates/kornia-imgproc/src/lib.rs"}))
        self.assertTrue(self.strict({"crates/x.rs"}, {"SKILLS_STRICT_EVALS": "1"}))
        self.assertFalse(self.strict({".claude/skills/x/SKILL.md"}, {"SKILLS_STRICT_EVALS": "0"}))
        self.assertFalse(self.strict({"crates/x.rs"}, {"SKILLS_STRICT_EVALS": ""}), "empty means: decide from the diff")

    def test_unknown_change_set_fails_closed(self):
        err = subprocess.CalledProcessError(128, ["git", "merge-base"])
        with mock.patch.object(check_skills.changelog, "changed", side_effect=err):
            os.environ.pop("SKILLS_STRICT_EVALS", None)
            strict, why = check_skills.evals_strict("origin/main")
        self.assertTrue(strict)
        self.assertIn("origin/main", why)


if __name__ == "__main__":
    unittest.main()
