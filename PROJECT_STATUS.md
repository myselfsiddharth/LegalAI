# LexGraph: where the project stands (2026-11-19; summary updated 2026-12-10 for v3)

> **2026-12-10 update (v3).** The first deletion cut by paragraph and left the court's operative order in
> 47% of final windows. Every leakage number was rerun with a sentence-level cut (`*_v2.json`), and
> then again against a **cleaned facts-only baseline** (`*_v3.json`): the judge/bench header, the
> CITATOR block, reporter disposition lines and every opinion's order were removed from the
> facts-only text. The leak is smaller but real (+0.059 to +0.121 AUROC on four splits), and
> pre-registered sentence-role tests (AI-tagged) plus a tagger-free lexicon show it is outcome
> disclosure, not reasoning. The discretisation runs now exclude 505 cases with contaminated facts and
> add an era (decade-only) control: on forum the fact-derived representations carry little beyond the
> decade, and the symbolic ones fall below it. Rows below that predate this still give v1/v2 numbers;
> the paper and `AGENTS.md` have the current ones. An expert-validation pack for two lawyers is ready
> (`Data/gold/expert_pack/send/`).

A plain summary of what exists, what it shows, and what to do next. Every number comes from a file in
`experiments/` or `product/experiments/`. The full detail is in `writeup/LexGraph_Report.tex` (3,171 lines).

---

## 1. The project in one paragraph

You took 26,688 Indian Supreme Court judgments and asked whether AI can predict case outcomes. The
answer was mostly no. The published accuracy figures look good because the model's input still contains
the judge's own wording about the outcome, so the model is reading the answer rather than predicting it.
That finding, plus a second one about what is lost when facts are turned into fixed legal categories, is
the research. After that you built a tool for lawyers. A client describes their problem in plain words,
and the tool returns a research brief that cites real Supreme Court judgments. Before a citation is
shown, the tool checks that the case exists and that the judgment actually says what the brief claims.

---

## 2. Current state

| Part | State | Where |
|---|---|---|
| Research (leakage + discretisation) | **Done.** Repeated on four data splits and on the ILDC benchmark itself | `src/`, `experiments/paper1..3/` |
| v2 rebuild of the original design | **Done.** It shows the element layer fails, and why | `v2/` |
| Fine-tuning (InLegalBERT) | **Done.** 3 seeds | `ft/` |
| Research demo | **Built.** Streamlit, runs from precomputed results | `demo/` |
| Lawyer product | **Working prototype, local only** | `product/`, run `.venv/bin/streamlit run product/app.py` |
| Technical report | **Written**, last updated 2026-10-23. A long technical record, not a paper | `writeup/LexGraph_Report.pdf` |
| Plain-language companion | Written 2026-10-04, **out of date** (no product sections) | `writeup/LexGraph_Explained.pdf` |
| Simulated-lawyer review | **Run 2026-11-03, not committed, not in the report** | `product/sim_lawyer.py`, `product/experiments/sim_lawyer.json` |
| Code on GitHub | 98 commits, last one 2026-10-23 | `github.com/myselfsiddharth/LegalAI` |

---

## 3. Results

### Research results (the paper material)

| # | Finding | Number | Plain meaning |
|---|---|---|---|
| 1 | **Leakage** | The standard input beats facts-only by **+0.065 to +0.124 AUROC**, even with the order cut at the sentence. The court's genuine reasoning adds only **+0.008 to +0.024** | The published state of the art is partly reading the court's announcement of its result. Its apparent reasoning advantage is 3–13× its real size |
| 2 | **Where the leak is** | Simple models lose it **64–256 words** before the cut; a fine-tuned model still finds it 256 words back and loses it at 512. Removing the sentences that state or signal the outcome removes all of it on one split and ~2/3 on another (AI-tagged) | A benchmark should cut about 512 words further back. Nobody else has published a distance |
| 3 | **It holds widely** | Significant in **6 of 8 decades** (not the 1950s or 1980s), over 26,688 judgments | This is not one dataset's quirk |
| 4 | **Holds on the real benchmark (ILDC)** | With all training documents, only the leaky window beats facts-only, by **+0.099** | ILDC's own deletion leaves as much residue as ours |
| 5 | **Discretisation** | Turning facts into fixed legal categories costs **0.097 AUROC** | Labelling facts with categories throws away most of the signal |
| 6 | **The ontology is not the cause** | A machine-made category set is statistically the same as the hand-made one (**P = 0.846**) | The loss comes from using fixed categories at all, not from which categories you chose. **This is the strongest novel result** |
| 7 | **Honest ceiling** | Fine-tuned InLegalBERT on facts only: **0.694 AUROC**. The same model on the final window: **0.883** | Honest outcome prediction tops out around 0.70, not the ~0.78 reported in the literature |
| 8 | **Why the element design fails** | Element layer 0.521 vs soft fact families 0.633 | The outcome signal is spread across all the facts. No small set of legal elements captures it |

### Product results (the lawyer tool)

Tested on 93 held-out cases, each rewritten as a client's own story with no case names, statute numbers
or court history.

| What | Number | Plain meaning |
|---|---|---|
| Finds the right statutes | Recall@10 **0.380** (baseline 0.197) | About double the baseline |
| Finds the precedents the court cited | Recall@10 **0.215** (popularity baseline ~0.03) | About 7× the baseline. Still a low number, and treated as a proxy only |
| Usefulness of the top 10 precedents (AI judge) | **0.776** useful vs **0.52** for what the court itself cited | By this judge, the tool's picks are more useful than the court's own list |
| Every citation exists and is verified | **613/613** certified; verifier recall 0.957 with 0 false certifications on a 60-pair AI-labelled set | No invented cases reach the lawyer |
| **vs free chatbots answering from memory** (24 cases) | Product: **100%** of citations exist, **100%** hold. Chatbots: 54–87% exist, 1–45% hold | Chatbots invent cases or misstate them. The product does not |
| vs the best chatbot (deepseek), citations checked and limited to cases available at the time | Product wins **19 of 20** | When the judge cannot check citations, the two are about level (3 wins, 5 losses, 12 ties) |
| Time per brief | **~12–15 minutes** (704 s and 911 s, end to end) | Slow. You chose quality over speed |
| **Simulated senior-lawyer review** (new, 2026-11-03) | **0 of 21** clean briefs judged "file as is". 16 need edits, 5 unusable, median **4 hours** to fix | A sceptical AI reviewer wants real work on every brief before it is filed |
| …is that reviewer trustworthy? | It catches planted errors **95–100%** of the time but falsely flags **17%** of correct statements | Good at spotting errors, but somewhat harsh |

Common complaints from the simulated reviewer:
- The governing statute section is missing.
- Every authority cited goes against the client.
- No pinpoint paragraph citations.
- Cases are applied outside their facts.
- Leading authorities from outside property law are missing (the search covers only the 6,911 land judgments).

**Caveat on every quality number above:** they come from AI judges, never from a lawyer. That is
blocker B7.

---

## 4. Does this give a publishable paper?

**Yes, one solid workshop paper. Possibly a second, weaker one. Not a top-venue main-track paper as it stands.**

**Paper A: "Leakage and discretisation in Indian legal judgment prediction". Ready to write.**
- Target venue: the **NLLP workshop** (Natural Legal Language Processing, held with EMNLP or similar), **JURIX**, or ICAIL. Check each current call for papers for dates and page limits.
- What is new:
  1. A leakage test that needs no word list and no human annotator: windows of equal length placed at increasing distance from the cut point.
  2. Evidence that the usual word-list method fails: after a sentence-level cut it flags none of 5 runs, while the distance method detects all 5.
  3. The measured margin (64–256 words for simple models, 512 for a fine-tuned one), and a sentence-level test that the leak is disclosure.
  4. The machine-made vs hand-made category comparison (P = 0.846). The closest prior paper explicitly did not run it.
- What is not new: the general claims "facts-only is worse" and "the leak is shortcut learning" are already published (see section 5). Do not write "we broke the benchmark". The report already polices this.
- Weaknesses a reviewer will raise:
  - Confidence intervals of about ±0.055 on the outcome models.
  - On ILDC only TF-IDF was run; it has not been sized with a fine-tuned model.
  - No human-checked extraction gold set (B4).

**Paper B: "Verified research briefs from client narratives". Needs human evaluation first.**
- The evaluation design is good: client narratives instead of judgment text, a time-leakage check on the chatbots, and planted-defect calibration of the AI reviewer.
- Every quality score is AI-judged, though, and reviewers of a legal-AI system paper will ask for a lawyer study. With 1–3 practising Indian lawyers rating even 20 briefs, this becomes a real paper (NLLP, or the ICAIL/JURIX demo track). Without them, it is a demo paper at best.

**The report is not a paper.** It is a 3,171-line lab notebook with no bibliography file; references are written inline.
- A paper needs about 8 pages, a related-work section with 20–30 references, and figures.
- It also needs an author list (since settled: sole author).

---

## 5. Concrete references

### Verified on arXiv today (2026-11-19)
| Ref | What it is | Relation to your work |
|---|---|---|
| Nigam & Deroy, *Fact-based Court Judgment Prediction*, arXiv:2311.13350 (Nov 2023) | Facts-only prediction on ILDC is worse than full documents | Same direction as finding 1, three years earlier |
| Watson et al. (9 authors), *Shortcut Learning in Legal Judgment Prediction: Empirical Evidence from the UK Employment Tribunal*, arXiv:2607.04261 (Jul 2026) | Shortcut learning, found by human stratification and lexical flags | Closest competitor to finding 1. Your method needs neither |
| Sadowski & Chudziak, *On Measuring Semantic Preservation in Legal Ontology Learning*, arXiv:2608.12326 (submitted 30 May 2026) | Ontology learning loses meaning | Closest to finding 5. They did not compare induced vs authored categories, which is your gap |
| Ovcharov, *Multi-Legal-Bench: When the Answer Is in the Input. Label Leakage in Legal Benchmarks Built from Court Registries*, arXiv:2605.29738 (May 2026, v3 Sep 2026) | Label leakage in legal benchmarks via input metadata | **The report lists this as "unverified". It is real and on point; cite it** |

### Standard references to add (well known, not re-fetched today)
- Malik et al., *ILDC for CJPE: Indian Legal Documents Corpus for Court Judgment Prediction and Explanation*, ACL 2021. This is the benchmark you critique.
- Paul et al., *Pre-trained Language Models for the Legal Domain: A Case Study on Indian Law* (InLegalBERT), ICAIL 2023.

### Still to verify before citing
- Medvedeva et al., *Rethinking the field of automatic prediction of court decisions* (AI & Law).
- The ECtHR work on verdict-word masking being "not completely successful".

**Update 2026-11-20:** the arXiv API confirms 2608.12326 was published on 30 May 2026, so the report's
date is correct. The report does, however, misquote that paper. The PDF does not contain the line
"not simply from vocabulary discretization alone". The other report corrections are listed in
`paper/icail2027/README.md`.

---

## 6. Is this a real product going live?

**No. It is a well-tested research prototype that runs on your laptop.**

| Needed to go live | Status |
|---|---|
| Hosted somewhere others can reach | ❌ Local Streamlit only. No hosting, login, or accounts |
| Users | ❌ No lawyer has ever used it (B7) |
| Model access that lasts | ⚠️ Every model call goes through **ASU Voyager**, which is free to you. Its server also fails long deepseek calls under load. The Sol GPU allocation is temporary and will likely expire |
| Speed | ⚠️ 12–15 min per brief. One run during an outage took 58 min |
| Coverage | ⚠️ Supreme Court only. Precedent search covers 6,911 land judgments. Most of the missing 46% of cited law is High Court (B8). No licensed data source |
| Output quality a lawyer would file | ⚠️ The simulated reviewer passes 0/21 as-is. Needs work: governing provisions, authorities for the client's side, pinpoint citations |
| Trust (no fake cases) | ✅ This is the real strength: 100% of citations exist and hold, against 1–45% for chatbots |
| Legal/compliance | ❌ Not looked at: disclaimers, professional-conduct rules, client confidentiality when stories go to a third-party model |

Calling it "a product going live" would not be accurate. Calling it "a verified-citation research
assistant that beats free chatbots on citation trust, measured on 93 held-out cases" would be.

---

## 7. Milestones, with prompts you can paste

Ordered by value for the effort. Each prompt is written to paste into Claude Code in this repo.

### M0. Save what is already done (≈1 hour)
> Commit the simulated-lawyer experiment (`product/sim_lawyer.py`, the two prompts, the two result files) with a message that states its headline numbers. Then add a short section on it to `writeup/LexGraph_Report.tex` beside §sec:freebaseline: it is AI review and not human, show its planted-defect detection and false-alarm rate, and give the 0/21 file-as-is verdict. Also fix the Limits paragraph, which still says a brief takes 80 seconds, and the date on arXiv:2608.12326. Rebuild the PDF with tectonic.

### M1. Draft Paper A (1–2 weeks)
> Using `writeup/LexGraph_Report.tex` as the only source, draft an 8-page NLLP-style workshop paper in `paper/leakage/` on the leakage and discretisation findings. Lead with the induced-vs-authored control and the cue-free setback curve. Position it against Nigam & Deroy 2023, Watson et al. 2026, Sadowski & Chudziak 2026 and Ovcharov 2026 (Multi-Legal-Bench), plus ILDC (Malik et al. 2021) and InLegalBERT (Paul et al. 2023). Build a real .bib and verify every entry by fetching it. Do not overclaim novelty. Make three figures: the setback curve, the per-decade gap, and the representation ladder.

### M2. Close the gaps a Paper A reviewer will raise (1–2 weeks, partly on Sol while access lasts)
> Size the ILDC leakage with a fine-tuned InLegalBERT, not only TF-IDF (open item under B5). Report the setback curve on ILDC with the model and the baseline named. Run it on Sol if the allocation is still active; first check whether it is.

### M3. Get real lawyers (the single biggest unlock, for Paper B and for the product)
> Prepare a lawyer evaluation pack I can send to 2–3 practising Indian advocates. Include 20 briefs from the held-out set, a 15-minute rating form per brief (citation correctness, usefulness, would you file it, minutes to fix), and the existing 311-precedent relevance sheet. Use the same scales as `product/sim_lawyer.py` so human and simulated verdicts can be compared directly. Write the human results to a separate file under a human annotator name.

*(Recruiting the lawyers is your job. Law-school contacts, an ASU law clinic, or one paid consult would do.)*

### M4. Fix what the simulated lawyer found (1–2 weeks)
> Read the `clean_problems` and `clean_missing` lists in `product/experiments/sim_lawyer.json`, group them into failure types, and count each. Then fix the top three in the pipeline. Likely fixes: always state and verify the governing provision; require at least one verified authority for the client's side or say plainly that there is none; add pinpoint paragraph references from the verifier's quotes. Re-run `product/sim_lawyer.py` with the same seed and report the file-as-is rate before and after, with its false-alarm rate beside it.

> Re-test precedent search over all 26,638 judgments instead of the 6,911 land ones, measured by usefulness (deep read + `exp_usefulness`), not by court-cited recall.

### M5. Decide whether it should go live, then do it (only if M3 says lawyers want it)
> Write a one-page go-live plan for the lawyer tool. Cover:
> - which model provider replaces ASU Voyager after I graduate, with a cost estimate per brief at the current token usage;
> - hosting and login;
> - client-confidentiality handling;
> - a High Court data source with acceptable terms (B8);
> - getting brief time under 5 minutes without losing quality.
>
> List what must be true before a lawyer pays for it.

### M6. Optional: Paper B (after M3 and M4)
> Draft a system/evaluation paper on verified research briefs from client narratives. Cover the narrative-based evaluation, the time-leakage finding in chatbot baselines, the planted-defect-calibrated reviewer, and the human lawyer results from M3. Target the NLLP or ICAIL demo track.

---

## 8. If you only remember five things

1. **The research is finished and publishable as a workshop paper.** The induced-vs-authored control, the cue-free leakage margin and the disclosure test are the novel parts.
2. **The general leakage idea is not new.** Four real papers cover the area, and all four are verified above.
3. **The product's real edge is trust:** 100% of its citations exist and hold, against 1–45% for free chatbots.
4. **It is not a live product.** It is local, slow, Supreme Court only, has no users, and depends on ASU-only model access.
5. **The next step is a lawyer looking at the output.** Every quality number so far is from an AI judge.
