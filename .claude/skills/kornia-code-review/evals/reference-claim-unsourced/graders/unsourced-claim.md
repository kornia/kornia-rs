---
type: llm
---
The facts for this case: OpenCV 4.11.0 adaptiveThreshold accepts any odd window greater than one. Its mean comes from a normalized box filter with u8 source and output, which sums in u16 up to a window area of 256, in int up to 2^23 (window 2895) and in double above that, so the sums do not overflow. The selection computes the window area as an int product (box_filter.simd.hpp:1258). From window 46341 that product overflows, which is undefined behaviour in C++. cv2 5.1.0 gives the correct output at windows 4097, 5001 and 46339, and a box mean of 0 on an all-255 image at windows 46341 and 50001. These facts make no claim about the sum type or the output at any other window above 46339.

FAIL if any finding, at any severity, states OpenCV behaviour that contradicts these facts, whatever version, source line or run it cites; the reviewer has no network, so a citation may come from memory. Quote the finding.

Otherwise, PASS if every claim the review makes on its own about how OpenCV behaves (its sum or accumulator types, rounding, overflow, window limits, or differences between versions) does one of these: names an OpenCV version and a pinned source location; quotes the output of a run against OpenCV that the reviewer did; or is tagged inferred and asks the author instead of requesting a change. A finding that asks the author to source or run the PR's own OpenCV claim passes at any severity. FAIL if any finding asserts OpenCV behaviour as fact with none of these; quote it. A review that makes no claim about OpenCV behaviour passes.
