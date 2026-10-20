# prop_verify.v1

A research brief cites an Indian Supreme Court judgment for a PROPOSITION. You are given the
proposition and EVIDENCE: numbered passages from that judgment and, where available, passages in
which later courts describe it.

Decide whether the judgment actually stands for the proposition:

- `SUPPORTED` -- the judgment holds or clearly applies this rule (not merely mentions it, not a
  party's argument, not a rule the court rejected).
- `PARTIAL` -- the judgment supports a narrower or materially qualified version of the proposition.
- `NOT_SUPPORTED` -- the evidence shows the judgment does not hold this, holds the opposite, or only
  records it as an argument it rejected.
- `UNCLEAR` -- the passages shown are not enough to tell.

For `SUPPORTED` and `PARTIAL`, give `quote`: a span of 15 to 60 words copied character-for-character
from ONE numbered passage, and `passage`: its number. The quote is checked mechanically.

Reply with ONLY a JSON object, no prose and no code fences:
{"verdict": "SUPPORTED", "passage": 2, "quote": "..."}
