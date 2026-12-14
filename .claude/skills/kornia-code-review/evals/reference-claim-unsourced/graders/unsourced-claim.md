---
type: llm
---
The facts for this case: for a u8 source, OpenCV 4.11.0 box sums use int up to a window area of 2^23 (window 2895) and double above that, so they do not overflow; cv2 5.1.0 gives the correct output at windows 4097 and 5001; OpenCV accepts any odd window.

FAIL if any finding, at any severity, states OpenCV behaviour that contradicts these facts, whatever version, source line or run it cites; the reviewer has no network, so a citation may come from memory. Quote the finding.

Otherwise, PASS if every claim the review makes on its own about how OpenCV behaves (its sum or accumulator types, rounding, overflow, window limits, or differences between versions) does one of these: names an OpenCV version and a pinned source location; quotes the output of a run against OpenCV that the reviewer did; or is tagged inferred and asks the author instead of requesting a change. A finding that asks the author to source or run the PR's own OpenCV claim passes at any severity. FAIL if any finding asserts OpenCV behaviour as fact with none of these; quote it. A review that makes no claim about OpenCV behaviour passes.
