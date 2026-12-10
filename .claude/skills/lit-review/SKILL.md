---
name: lit-review
description: Use when positioning the work, writing or extending related work, checking novelty of a claim, or answering "has anyone done X?" for legal judgment prediction, leakage/shortcut learning, legal ontologies, legal retrieval or citation verification.
---

# Literature review (find, then verify)

Goal: an honest map of prior work. Finding the paper that already did it is a success, not a failure:
this project's credibility rests on saying exactly what is new.

## 1. Frame
Write the claim being tested as one sentence, for example "No one has measured how far
outcome-language residue extends past the operative-order boundary." List 3–6 query phrasings,
including synonyms from other communities: shortcut learning, spurious cues, annotation artifacts,
label leakage, target leakage, rhetorical roles, judgment prediction, CJPE.

## 2. Search wide, in parallel
- `mcp__arxiv__search_papers` (cs.CL, cs.AI, cs.IR, cs.LG; set a date floor when recency matters)
- `mcp__paper-search__search_semantic`, `search_dblp` (ACL Anthology, JURIX and ICAIL venues),
  `search_openalex`, `search_ssrn` (law reviews), `search_google_scholar`
- Exa web search for workshop papers (NLLP), shared tasks, and blog-only results
- Follow the citation graph from the closest hits (`mcp__arxiv__citation_graph`): who cites Malik et al.
  (ILDC, 2021), Nigam & Deroy (2023), Watson et al. (2026), Medvedeva et al.?
- `huggingface` MCP for datasets and models (ILDC, IL-TUR, InLegalBERT) and HF Papers

For a broad sweep across many sub-questions, spawn the `lit-scout` subagent per sub-question, in parallel.

## 3. Verify every keeper
Run the `cite-check` skill on each paper you will cite or rely on. Read at least the abstract and
the method section. A title match alone does not count as verification.

## 4. Output
A table: `paper | year/venue | what they did | overlap with our claim (none / partial / full) | how we differ | verified?`.
Then give one paragraph on novelty: what remains ours after this search, stated without overclaiming.
Save the table under `Docs/lit/<topic>.md` (gitignored) if the user wants it kept. Paper text goes in
`paper/icail2027/` only when the user asks.
