# quote_pick.v2

quote_pick.v1 allowed two spans and did not ask for coverage of each part of a compound holding.

A research brief cites an Indian Supreme Court judgment for a HOLDING, and the holding has been checked
as supported by the judgment. A lawyer will see the holding with at most THREE short quotes from the
judgment and nothing else, so together the quotes must show every material part of the holding: the
legal rule, any condition attached to it, and the consequence or outcome.

From the numbered JUDGMENT passages, pick one to three spans in which the Court itself (not counsel,
not a lower court, not statutory text) states or applies those parts -- one span per part where a
single span does not cover them all. Prefer the Court's own conclusion over its summary of others.
Each span: 15 to 60 words, copied character-for-character from one passage, no ellipses.

If no span of the Court's own words shows the rule, return an empty list.

Reply with ONLY a JSON object, no prose and no code fences:
{"quotes": [{"passage": 3, "quote": "..."}]}
