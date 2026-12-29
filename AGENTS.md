# LexGraph: legal AI research

Instructions for any coding agent working in this repo (Claude Code, Cursor, Codex). Claude-specific
tooling is in `CLAUDE.md`. Updated 2026-12-29 (v4; papers split).

## What this is, and what phase it is in

A research project on legal judgment prediction (LJP) over **all 26,688 Indian Supreme Court judgments**
(1950–2025), focused on land/property cases.

**Current priority: two ICAIL 2027 submissions**: the leakage long paper `paper/icail2027/main.tex`
(ACM sigconf, anonymous, 9 of 10 pages) and the discretisation short paper `discretisation.tex`. It is **due 2027-01-28**, and no arXiv preprint may go up before 2027-04-19. The
submission checklist is `paper/icail2027/README.md`. Read it before touching the paper.

The second track is a **research-brief tool for litigators** (`product/`). It is a working local
prototype, not a live product. Its full results log is `product/RESULTS.md`.

### What the research establishes (two measurements, not a working predictor)
Leakage numbers are from **v4** (files `*_v4.json`, `*_v4concl.json`): a sentence cut at the first
operative sentence in any order form (passive, active/first-person, "fails", set aside/quashed), on a
**cleaned facts-only baseline** (header, CITATOR block, reporter disposition lines and every opinion's
order removed: 1,100 sentences in 825 cases). v3 used a passive-only cut that left the LLM labeller's
quoted order inside w0 in 8.4% of forum cases (v4: 1.9%); v1 cut by paragraph (47%). v1–v3 files are
kept but superseded; do not quote them as findings. See `PREREG_revision.md`.
1. **Leakage.** The final 512 words before the deletion beat facts-only by **+0.038 to +0.092** AUROC
   on four splits (forum +0.038, corpus random +0.049, land temporal +0.090, corpus temporal +0.092).
   TF-IDF loses significance **32 to 256 words** back. Tolerance margin (one-sided 90% bound < 0.03):
   64 words on forum (fragile: bound rises again past 64) and corpus random, 512 on corpus temporal;
   land temporal and ILDC not reached. On forum the pre-stated cliff rule is NOT met (w0−w1 +0.022
   n.s.); the sentence-level tests carry forum. Sentence roles (**AI-tagged**, two LLMs): removing
   disclosure removes all of it on forum (−0.015 vs facts; share 1.39 [0.77, 4.78]) and about
   two-thirds on temporal (0.64 [0.40, 1.24]); what survives on temporal is not boundary-specific
   (w0 vs w1, both scrubbed, +0.001). Concluding passage deleted: forum and corpus random negligible,
   temporal splits +0.052 / +0.030 survive. Reasoning adds +0.011 to +0.019 after a 512-word cut
   (ILDC +0.039). ILDC +0.097. Land temporal and corpus temporal share 22% of the latter's test set.
2. **Discretisation** (short paper; v3 case set, forum n=813, tuned C). Decade-only 0.623; fact text
   adds +0.020 [0.006, 0.034]; every hard projection adds nothing; soft projection keeps about what
   the text keeps, whatever the basis (PCA, random facts do as well). LLM element verdicts 0.522.
   **On the stricter v4-excluded set (n=765) the fact text adds only +0.006 n.s.**, so the measurable
   cost of discretising is near zero there.
3. **Honest ceiling and a strong model** (v4, Sol 2026-12-29, `ft/experiments/*_v4*`). InLegalBERT
   on facts only: three seeds 0.685/0.688/0.684; +0.027 [−0.001, +0.054] over TF-IDF (n=893), n.s.
   Ceiling about 0.69. Setback on forum (n=784): w0 0.838, +0.150 [0.113, 0.189] over facts (TF-IDF
   reads +0.038); 128 words back +0.033 n.s.; w1 −0.009, one-sided bound 0.021 (tolerance met, not
   two-sided equivalent); w0−w1 +0.158. The cliff the TF-IDF forum curve lacked is plain here.

**Neither critique is novel.** Nigam & Deroy (2023), Watson et al. (2026), Sadowski & Chudziak (2026)
and Ovcharov (2026) came first. What is ours is methodological: a cue-free setback test, a measured
margin, a sentence-level test that the residue is disclosure, and the induced-vs-authored control. Never write "we broke the benchmark".

## Source of truth: read this before quoting any number

`experiments/**/*.json` > `paper/icail2027/main.tex` > `writeup/LexGraph_Report.tex`.

- Result files are the record. Every number in the paper must trace to one of them, and the report is
  **stale or wrong in places**. The known discrepancies are tabled in `paper/icail2027/README.md`. For
  example, the representation ladder is 0.093 not 0.097, the lexical cue audit flags 0 of 5 runs under v2
  (2 of 5 under v1), not "fails 3 of 4", and P=0.846 is a bootstrap share, not a p-value.
- The report also **misquotes Sadowski & Chudziak**. Before quoting any paper, check the quote against
  its PDF.
- `PROJECT_STATUS.md` (2026-11-19) is the plain-language state of play, with the milestone list.
- Result directories: `experiments/paper1..3/`, `v2/experiments/`, `ft/experiments/`,
  `product/experiments/`.

## Research rules, learned the hard way. Do not rediscover them.

1. **A control is worth more than a method.** A copy control cut a statute result from 0.447 to 0.173. A
   base-rate control dissolved an error taxonomy. Benjamini–Hochberg took a 498-pattern library to zero.
   Add the control before believing the number.
2. **An indirect argument that an objection is unlikely is not a measurement.** Test it directly.
3. **`ok=False` is not an empty answer.** Every per-item LLM loop needs retries, and it must count dropped
   calls separately from empty replies.
4. **Assert your joins.** `MIN_PDF_JOIN_RATE = 0.99` exists because a title join once silently matched 0.6%.
5. **Never `unzip` the corpus archives** (invalid UTF-8 names, silent abort with exit 0). Use Python
   `zipfile` with sanitised names and verify 26,688 files.
6. **Elapsed time is not progress, and 0% CPU is not a hang.** Check `pmset -g log`. Run long jobs
   detached under `caffeinate`.
7. **Report recall against *reachable* authorities**, with the raw figure beside it. Only 25.6% of
   citation edges point into the corpus.
8. **Read the match list after changing a matcher.** A false VERIFIED is worse than a false UNVERIFIED.
9. **Use post-2000 query and eval cases where headnotes matter.** Pre-2000 headnotes state the outcome.
10. **Model capability was almost never the binding constraint.** Instruction discipline, evaluation
    design and data coverage were.
11. **A gold set must show the reviewer exactly the evidence the model saw.**
12. **An AI annotation is not gold.** Store it under an annotator name that says so, in a separate file.
    Never report it as a human result.
13. **Every reported comparison needs an interval.** Use bootstrap CIs or paired tests, with n stated.
    If it is not significant, say so.
14. **Court-cited recall is a proxy** for the product. Report judged usefulness beside it.

## Writing rules (paper, report, anything that will be read)

- Take numbers from the JSON files. Never take them from memory, the report, or an earlier draft.
- Claims stay within what the files show. "Holds on four splits" needs four result files.
- Label AI judgments as AI judgments, every time. No human reviewer exists (blockers B6, B7).
- **The paper must stay anonymous.** No author, institution, course, cluster or grant names in
  `paper/`. The code link is an anonymous mirror (see its README checklist).
- Verify every reference before it goes in `refs.bib`, by fetching it (arXiv, Crossref, DOI).
  Invented or mis-dated references are the commonest AI-writing failure.

## Commands

```bash
.venv/bin/python -m pytest -q                      # 66 tests, incl. the split time-travel check
cd paper/icail2027 && tectonic main.tex            # build the paper
.venv/bin/python paper/icail2027/make_figures.py   # redraw figures from experiments/paper1/*.json
tectonic writeup/LexGraph_Report.tex               # build the report
.venv/bin/streamlit run product/app.py             # product UI (~100 s first load, ~10 min per story)
make help                                          # pipeline stages (all idempotent, resumable)
./run_downstream.sh                                # full chain under caffeinate, aborts on any stage failure
```

The Python is 3.14 in `.venv/`. Always use `.venv/bin/python`, never the system python.

## Infrastructure

- **LLMs: ASU Voyager only**, through `src/llm/client.py` (cache, 90 s timeout, retries). Set
  `VOYAGER_API_KEY` in `.env`. The key format is now `obl_…`, with the same base URL. It is free to
  the user and call volume is not a constraint. **Never propose a paid API.**
  - The gateway renamed `qwen3-235b-a22b-instruct-2507` to `qwen3-235b-a22b`. Several `product/*.py` still use the old name.
  - Voyager **caches responses server-side**. Any timing run must set `VOYAGER_NO_CACHE=1`.
  - deepseek **fails long generations under load**. Keep concurrency low. The live writer and planner
    try twice, then fall back to gemma4 or qwen3-235b.
  - Embeddings use `qwen3-embedding-8b`. Only 3 of ~49 models serve `/v1/embeddings`, so probe before assuming.
- **Sol HPC** for GPU jobs (fine-tuning, cross-encoder). See `sol/README.md`. It needs VPN and Duo, and
  the user does the login. The allocation may expire, so check it before planning work there.
- **ILDC** is in `Data/ildc/` under the authors' licence. It is gitignored. Never commit or redistribute it.

## Layout

```
paper/icail2027/  the submission: main.tex, refs.bib, make_figures.py, README.md (checklist)
writeup/          LexGraph_Report.tex (long technical record, partly stale), LexGraph_Explained.tex
experiments/      paper result files (paper1 = leakage/discretisation)  <- the record
src/              data/ extract/ eval/ authorities/ predict/ trace/ llm/client.py
v2/  ft/  sol/    element rebuild; InLegalBERT fine-tuning; Sol GPU jobs
product/          lawyer tool; pipeline.py is the entry point (LexGraph().analyse(story)); RESULTS.md
demo/             Streamlit research demo (reads only demo/pack/)
prompts/          versioned prompt templates, keyed by the IDs the cache records
tests/            pytest suite
Data/             interim/ (derived, partly gitignored), gold/, ildc/ (licensed), raw_pdfs/ (6.8 GB, gitignored)
Docs/papers/      downloaded literature (gitignored; never commit PDFs)
```

## Open blockers (all need human time, not compute)

- **B7.** No practising lawyer has used or rated the product. Every quality number so far is AI-judged.
- **B6 / B4.** No human reviewer for S4 verdicts or the 150 extraction gold cases.
- **B2.** 66 element burdens unannotated. **B3.** Vocabulary is 20.3% out-of-vocabulary, against a 5% threshold.
- **B8.** High Court coverage. 46% of cited law is outside the corpus.
- **Paper checklist** (`paper/icail2027/README.md`): as of 2026-11-21 the anonymous mirror was pointing
  at the wrong repo, and that blocks submission. Also open: register the paper, check the generative-AI statement.
