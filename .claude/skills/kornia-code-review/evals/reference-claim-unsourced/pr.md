Title: docs(imgproc): state that adaptive mean windows above 4095 stay exact

Fixes #9995

Adds one rustdoc paragraph to `AdaptiveThresholdMean`: windows above 4095 × 4095 sum in `u64`, so the mean stays exact for every window that `new` accepts. No code changes.

Library reference: OpenCV `adaptiveThreshold` also accepts any odd window greater than one, and it gives the same output as this type for windows from 4097 to 46339.

The existing test `adaptive_mean_large_windows_and_wide_fallback` covers windows 4097 and 1000001 on constant images, 255 included.

no-changelog: rustdoc only.

AI disclosure:
- Agent + version: Claude Code 2.1
- Model: claude-sonnet-5-5
- Effort level: medium
- Skills applied: kornia-coding-style
- Human vs AI part: human chose the wording; agent wrote the paragraph

## Self-review
```text
Verdict: approve
§0 — no finding — the diff adds the one paragraph the issue asks for and changes no code. — [inferred]
§4b — no finding — the paragraph matches `map_box_means`, which `apply` calls and which moves to u64 sums once the area exceeds `MAX_U32_AREA` (window 4097). — [inferred]
Reuse searches:
  $ rg -n 'sum in `u64`' crates/
  crates/kornia-imgproc/src/threshold.rs:22:/// Windows above 4095 × 4095 sum in `u64`, so the mean stays exact for every
  No other rustdoc states the large-window sum type.
Skill gaps: none
```

Author walkthrough:
- Per file: `threshold.rs` gets one rustdoc paragraph.
- Riskiest part and how I checked it: a wrong statement about the u64 threshold. I read the branches in `map_box_means`.
