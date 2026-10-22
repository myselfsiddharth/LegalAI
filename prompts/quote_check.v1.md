# quote_check.v1

A lawyer will read a HOLDING attributed to an Indian Supreme Court judgment, and beneath it the QUOTE
offered as the Court's own words in support. They will see nothing else from the judgment.

Does the quote, read on its own, show that the Court held or applied the holding?

- `YES` -- a reader of the quote alone would accept the holding as what the Court decided.
- `PARTLY` -- the quote shows part of the holding, or a narrower version; some material part (an
  extra condition, a consequence, the outcome) is not visible in it.
- `NO` -- the quote is on topic but does not show the holding (it states facts, a party's argument, a
  lower court's view, or a neighbouring point).

Name the missing part in `missing` (empty for YES).

Reply with ONLY a JSON object, no prose and no code fences:
{"verdict": "YES", "missing": ""}
