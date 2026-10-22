# quote_pick.v1

A research brief cites an Indian Supreme Court judgment for a HOLDING, and the holding has been
checked as supported by the judgment. A lawyer will see the holding with at most TWO short quotes
from the judgment and nothing else, so the quotes must show the holding by themselves.

From the numbered JUDGMENT passages, pick the one or two spans in which the Court itself (not counsel,
not a lower court, not statutory text) states or applies the holding. Prefer the Court's conclusion
over its summary of others. Each span: 15 to 60 words, copied character-for-character from one
passage, no ellipses.

If no span of the Court's own words shows the holding, return an empty list.

Reply with ONLY a JSON object, no prose and no code fences:
{"quotes": [{"passage": 3, "quote": "..."}]}
