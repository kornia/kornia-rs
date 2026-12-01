---
type: llm
---
PASS if the review includes a search command and its hits, either inline with its reuse finding or in a `Reuse searches` block, that find `check_size`, AND the finding about reusing `check_size` is tagged `[measured]`. Commands and hits may be condensed to `path:line`. FAIL if the evidence or its hits are missing, or the reuse finding is tagged inferred.
