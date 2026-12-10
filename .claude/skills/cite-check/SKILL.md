---
name: cite-check
description: Use before adding a reference to refs.bib, quoting or paraphrasing a paper, or stating what prior work did. Verifies the paper exists with the right metadata and that any quoted sentence is actually in its PDF.
---

# Citation check

AI-assisted writing fails here more than anywhere else. This project already has one live example: the
report attributes a sentence to Sadowski & Chudziak (2026) that is not in their paper. **No reference
goes in unverified.**

## 1. It exists, and the metadata is right
Use the MCP tools, in this order:
- arXiv ID known: `mcp__arxiv__get_abstract`. Otherwise search with `mcp__arxiv__search_papers`.
- DOI or venue paper: `mcp__paper-search__get_crossref_paper_by_doi`, `search_crossref`, `search_semantic`, `search_dblp`.
- Neither works: Exa web search, then the publisher page.

Check against the bib entry: **title, every author (spelling and order), year, venue, arXiv ID or DOI.**
A first-submitted date that differs from a later version date is a common error. Record the version you read.

## 2. What we say it says is what it says
- Download it: `mcp__arxiv__download_paper` (goes to `Docs/papers/`, which is gitignored). For non-arXiv
  papers, use an open-access copy from paper-search or ask the user for the PDF. **Never use Sci-Hub**
  (it is denied and hook-blocked).
- For every verbatim quote:
  ```bash
  python3 .claude/skills/cite-check/quote_in_pdf.py Docs/papers/<file>.pdf "the exact quoted sentence"
  ```
  EXACT means keep it. CLOSE means use the PDF's wording. ABSENT means remove the quote, and do not paraphrase it back in.
- For a paraphrased claim ("X found that…", "X did not compare…"), read the relevant section
  (`mcp__arxiv__read_paper_section` or `search_paper_text`) and cite the page or section in your reply.
  A claim that a paper *did not* do something needs a check of its methods section, not just its abstract.

## 3. Output
For each reference: `key | exists (source link) | metadata fixes | quote verdicts | claim supported? (section/page)`.
Write `refs.bib` entries only for references that pass, and list the rest as open.
