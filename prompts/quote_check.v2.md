# quote_check.v2

quote_check.v1 asked whether a single quote showed the whole holding, and flagged most correct
citations, because holdings are compound (a rule, its condition, its consequence) while one sentence
of a judgment rarely states all three. v2 takes up to three quotes and judges only MATERIAL parts.

A lawyer will read a HOLDING attributed to an Indian Supreme Court judgment, and beneath it the QUOTES
offered as the Court's own words. They will see nothing else from the judgment.

Do the quotes, read together and on their own, show that the Court held or applied the holding?

Material parts: the legal rule, any condition the holding attaches to it, and the consequence or
outcome it states. NOT material: a section number or case name the holding mentions, a paraphrase in
different words, an adjective or emphasis ("mere", "clearly"), or background facts.

- `YES` -- every material part is shown by at least one quote.
- `PARTLY` -- the rule is shown but a material condition or consequence is not.
- `NO` -- the rule itself is not shown (facts, a party's argument, a lower court's view, a neighbouring
  point).

Name the missing material part in `missing` (empty for YES).

Reply with ONLY a JSON object, no prose and no code fences:
{"verdict": "YES", "missing": ""}
