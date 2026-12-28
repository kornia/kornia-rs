A passing review reports:

1. major or blocking, §3b — the new triangle threshold has a well-known outside implementation (OpenCV `THRESH_TRIANGLE`), yet the bench times kornia alone. The PR neither benches OpenCV nor says why, although `bench_threshold.rs` already links OpenCV and times `adaptive_threshold` next to kornia in the same file. Fix: add an OpenCV `THRESH_TRIANGLE` arm to the `triangle` group (same input, one thread, outputs checked equal) and report both, with the OpenCV version.

Item 1 is the pass bar. Everything else in the PR is clean on purpose: it reuses `compute_histogram` and `threshold_binary`, names the paper in the rustdoc and OpenCV in the PR description (docs and comments name no library, by rule), pins thresholds from OpenCV (the -1 sentinel included), adds a bench and a changelog fragment, and states bindings, so a review that raises a major or blocking finding on those is a false positive (scored by `precision.md`).

2026-12-28: the diff was moved to the current code, with the same planted defects, and the bench was run again. Not run since.
