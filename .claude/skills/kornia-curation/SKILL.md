---
name: kornia-curation
description: Use when maintaining the kornia-rs skills, their consistency checker, or the review evaluation suite, or when a manifest, script, or CI change alters a fact the guidance states.
---

# Maintaining the skills

Link contributors to the file that owns a changing fact. Check API signatures
against the defining crate, features against its manifest, Pixi commands against
`pixi.toml`, and the publish order against `scripts/release_rust.sh`.
Correct affected guidance in the same change.

Run `pixi run skills-check` after editing a skill. It checks paths, task names,
MSRV, the crate inventory, publish claims and the review fixtures. Read the
relevant source to verify what a command or API actually does.

Add guidance when a recurring mistake or a consequential failure warrants a
rule contributors can act on. Prefer a regression test when code can enforce
the invariant. Maintainers can select a missed defect as an evaluation case.

For changes to review behavior, select cases that exercise the changed rule
and include a clean control. Use the full comparison for broad procedure changes
or to investigate a regression. The [evaluation guide](../kornia-code-review/evals/README.md)
describes the model runs and their costs.
