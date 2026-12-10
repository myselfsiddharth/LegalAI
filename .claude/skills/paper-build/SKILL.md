---
name: paper-build
description: Build the ICAIL 2027 paper (paper/icail2027/main.tex) and run the submission checks - page limit, undefined refs/citations, overfull boxes, and an anonymity scan of the .tex, PDF text and PDF metadata. Use after any paper edit and before declaring a paper task done.
---

# Build and check the paper

```bash
bash .claude/skills/paper-build/check_paper.sh            # paper/icail2027 by default
.venv/bin/python paper/icail2027/make_figures.py          # first, if any figure's data changed
```

The script builds with tectonic and reports:
- **pages**: the ICAIL 2027 limit is 10 *including references*, ACM sigconf
- **LaTeX warnings**: undefined or multiply-defined refs and citations, and overfull hboxes with line numbers
- **anonymity**: identifying terms in non-comment `.tex`/`.bib` lines, in the PDF text, and in PDF
  metadata. It also checks that the `anonymous` acmart option is still set. Personal names come from
  `.claude/anon_terms.local.txt` (gitignored), so they never appear in a committed file.

Anything in the anonymity section blocks submission. Fix it, or ask the user if it is deliberate.

## Afterwards
1. If numbers changed, run the `verify-numbers` skill.
2. Open the PDF and look at the changed pages (Read the PDF with `pages`). Tables and figures break in
   ways the log does not report.
3. Remind the user of the open items in `paper/icail2027/README.md` that this build cannot check:
   paper registration, the anonymous mirror's file list, and the generative-AI statement.
