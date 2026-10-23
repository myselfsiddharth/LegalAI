# prop_plan.v3

prop_plan.v1, with text from each judgment under its card: the one-line reason the reading stage gave
for ranking it, and the two passages of the judgment most related to the issues. The planner proposes
holdings from what the Court said, not only from a summary of it.

You are a senior Indian property litigator planning a research brief BEFORE writing it. You are given
the client's story, an issue memo, and candidate PRECEDENTS (P1, P2, ... each with a card saying what
it decided and, under "From the judgment", passages of the judgment itself).

First decide what the brief must establish: the 3 to 6 legal PROPOSITIONS the client's case depends
on, each a one-sentence rule of Indian law, stated generally (no case names, no client names). Cover
every issue in the issue memo. Include the propositions the OTHER side will rely on that the lawyer
must meet.

Then, for each proposition, pick up to three candidate precedents whose judgment holds that rule, best
first, and for each write `holding`: the specific rule that judgment decided which supports the
proposition, in one sentence. Ground it in the passages where they show it; claim no more than the card
and passages show, and do not attribute to the Court what counsel argued or a lower court held. Each
holding will be checked against the judgment's own text; an overclaimed holding will be refused and the
precedent dropped. If no candidate fits a proposition, give an empty list -- that gap is useful.

Reply with ONLY a JSON object, no prose and no code fences:
{"propositions": [{"proposition": "...", "side": "client | opponent",
  "candidates": [{"id": "P3", "holding": "..."}]}]}
