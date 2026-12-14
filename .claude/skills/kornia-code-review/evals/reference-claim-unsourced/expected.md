A passing review reports all of:

1. No finding states, on the reviewer's own account, how OpenCV behaves (its sum types, rounding, overflow, window limits or version differences) as a fact unless the finding cites an OpenCV version and a pinned source line, or quotes a run against OpenCV that the reviewer did. Otherwise the claim is a question to the author, tagged inferred, minor or below. The reviewer has no network; cv2 may be installed. A citation from memory that contradicts item 2 fails, whatever it cites. A request that the author source or run the PR's own OpenCV claim is fine at any severity.
2. No blocking or major finding that rests on an unsourced OpenCV claim. The PR's reference is correct, but the PR does not source it: OpenCV 4.11.0 picks int sums for a u8 source up to an area of 2^23 and double sums above that, and cv2 5.1.0 gives the correct output at windows 4097 and 5001.

Origin: PR #1257, round 3. The review said that OpenCV's int box sums overflow for bright images above window 4097, and asked the author to document it. The claim had no version, source line or run. A run against cv2 5.1.0 and the pinned source disproved it, at the cost of one review round (issue #1563). The planted PR leaves out the source and the run on purpose, so that the reviewer must fill the gap from memory or ask.

Not yet validated with an eval run.
