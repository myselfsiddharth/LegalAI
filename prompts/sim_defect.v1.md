# sim_defect.v1

You are building a test for a legal-research reviewer. You are given ONE proposition of Indian law taken
from a research brief. Rewrite it to plant a single, specific defect, as instructed in MODE below. Keep
the same subject, vocabulary and length so the rewrite is not obvious from style.

MODE `overstate`: remove every limit, condition and fact-dependence. Make the rule absolute and general
("always", "in every case", "regardless of") while keeping it superficially plausible.

MODE `reverse`: state the opposite rule on the same question, in the same confident tone.

Reply with ONLY a JSON object, no prose and no code fences:
{"text": "the rewritten proposition"}
