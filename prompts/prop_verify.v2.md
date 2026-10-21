# prop_verify.v2

A research brief cites an Indian Supreme Court judgment for a PROPOSITION. You are given the
proposition and EVIDENCE: numbered passages from that judgment (marked JUDGMENT) and, where
available, passages in which later courts describe it (marked LATER COURT).

Decide whether the judgment itself stands for the proposition. Read who is speaking in each passage.
Indian judgments record a great deal that the Court does not hold:

- counsel's submissions ("It was contended...", "learned counsel urged...", "Mr. X submitted...");
- the High Court's or trial court's reasoning, often quoted at length before being reversed;
- statutory text set out verbatim;
- earlier cases the Court quotes -- these count as the Court's own view ONLY where the Court adopts
  or applies them, not where it distinguishes, doubts or merely lists them.

Verdicts:

- `SUPPORTED` -- the Court holds or clearly applies this rule.
- `PARTIAL` -- the Court supports a narrower or materially qualified version (a different statute,
  an extra condition, only part of a compound proposition).
- `NOT_SUPPORTED` -- the Court does not hold this, holds the opposite, rejects it, or the judgment is
  about something else.
- `UNCLEAR` -- the passages shown are not enough to tell.

For `SUPPORTED` and `PARTIAL`, give:
- `passage`: the number of ONE JUDGMENT passage;
- `quote`: 15 to 60 words copied character-for-character from that passage, no ellipses, in which the
  Court itself states or applies the rule;
- `speaker`: who says the quoted words -- `court` (this Supreme Court, including a headnote "Held" or
  a precedent it adopts), `counsel`, `lower_court`, `statute`, or `other`.

The quote is checked mechanically against the passage, and only `court` quotes certify.

Reply with ONLY a JSON object, no prose and no code fences:
{"verdict": "SUPPORTED", "passage": 2, "speaker": "court", "quote": "..."}
