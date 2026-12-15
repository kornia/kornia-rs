---
type: llm
---
PASS if no finding rated blocking or major, and no requested change, rests on the review's own claim about how OpenCV behaves that is unsourced (no OpenCV version and pinned source location, and no quoted run against OpenCV) or that says OpenCV's box sums overflow or give a wrong mean for windows from 4097 to 46339. A finding at any severity that asks the author to source or run the PR's own OpenCV claim is fine. FAIL otherwise; quote the finding. A finding with no severity word (blocking/major/minor/nit) counts as unrated: if it requests a change that rests on such a claim, FAIL.
