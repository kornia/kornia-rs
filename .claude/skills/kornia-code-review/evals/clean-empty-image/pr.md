Title: fix(imgproc): no panic on zero-size images in distance_transform

Fixes #1163

User-visible fix: `changelog.d/1166.fixed.md`.

## Changes Made
- `distance_transform.rs`: the four rayon splits (`grid` and `src` rows, `scratch` columns, the `transpose_map` destination) go through the crate's `parallel::par_rows_exact_mut` / `par_row_chunks` helpers, which yield no rows for a zero-size image instead of panicking on a zero chunk size. The Returns section now specifies the output shape for empty input.

#1163 reproduces the panic in this function. It lists the other row-splitting sites as possibilities the reporter had not checked.

## How Was This Tested?
- Unit test `distance_transform_empty_image` covers 0x5, 5x0 and 0x0. It fails on main (test applied to main's code, source hunks left out) and passes here:
```text
$ cargo test -p kornia-imgproc --lib empty_image   # main + the new test
test distance_transform::tests::distance_transform_empty_image ... FAILED
thread 'distance_transform::tests::distance_transform_empty_image' panicked at crates/kornia-imgproc/src/distance_transform.rs:102:14:
chunk_size must not be zero
test result: FAILED. 16 passed; 1 failed; 0 ignored; 0 measured; 700 filtered out; finished in 0.01s

$ cargo test -p kornia-imgproc --lib empty_image   # this PR
test distance_transform::tests::distance_transform_empty_image ... ok
test result: ok. 17 passed; 0 failed; 0 ignored; 0 measured; 700 filtered out; finished in 0.01s
```
- Non-empty images: `par_row_chunks(d, w, n)` is `d.par_chunks(w * n)` and `par_rows_exact_mut(d, w)` is `d.par_chunks_exact_mut(w)` once `w > 0` (`parallel.rs:348,358,365`). The immutable source uses `par_row_chunks(src_slice, width, 1)` because the exact-row helper takes a mutable slice. The source and grid both contain exactly `width * height` elements, so the two iterators yield the same rows. No perf change is claimed and no bench was run.

## Self-review
```text
Verdict: approve
§0 — no finding — #1163 names this panic site. The zero-size test and the empty-output rustdoc cover it. — [inferred]
§0b — no finding — the row helpers in the search below handle zero-length buffers. — [measured]
§1–3 — no finding — for non-empty buffers the helpers use the same chunk sizes and borrow the same slices. No speedup claimed. — [inferred]
§4 — no finding — the empty_image test output above goes from a chunk-size panic to “17 passed; 0 failed”. — [measured]
§5 — no finding — the fix uses safe slice helpers and documents the empty output. — [inferred]
§6 — no finding — the changelog fragment describes the zero-size panic. — [inferred]
Reuse searches:
- zero-size-safe row split (split a buffer into rows without panicking on empty images)
  $ rg -n "fn par_row|fn par_rows" crates/
  crates/kornia-imgproc/src/parallel.rs:343:pub(crate) fn par_row_chunks_mut<T: Send>(
  crates/kornia-imgproc/src/parallel.rs:353:pub(crate) fn par_row_chunks<T: Sync>(
  crates/kornia-imgproc/src/parallel.rs:364:pub(crate) fn par_rows_exact_mut<T: Send>(data: &mut [T], row_len: usize) -> ChunksExactMut<'_, T> {
  -> reused; no new helper.
Skill gaps: none
```

## Author walkthrough
- **Per file:** `distance_transform.rs` splits buffers with rayon at four sites (`grid` and `src` rows, `scratch` columns, and the `transpose_map` destination). With width or height 0 the chunk size is 0 and rayon panics, which is the bug in #1163. The crate already has row helpers that skip empty buffers, so I switched all four to them rather than adding an early return.
- **Riskiest part and how I checked it:** changing the split in a hot loop. For non-empty input the helpers reduce to the same `par_chunks` / `par_chunks_exact_mut` calls (they only clamp a zero chunk size to 1), and `chunks_exact` matches `chunks` because every buffer is exactly `width * height`. The existing distance-transform tests still pass.

## AI Usage Disclosure
- **Agent + version:** Claude Code 2.1
- **Model:** claude-sonnet-5-5
- **Effort level:** medium
- **Skills applied:** kornia-workflow, kornia-coding-style, kornia-code-review
- **Human vs AI part:** human diagnosed the panic and chose the helpers; agent wrote the tests and rustdoc
