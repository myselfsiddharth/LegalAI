# Pre-registration: pre-submission revision experiments (written 2026-12-09, before any run)

Two additions to the paper, both prompted by a pre-submission review. Everything below is fixed
before the scripts are run. If the plan changes after results are seen, the change and its reason are
appended under **Deviations** at the end, and this text is not edited.

---

## A. Practical equivalence, beside significance

**Why.** The paper says several differences are "not significant" and reads them as "no better than
the facts" or "makes no detectable difference". Non-significance is not equivalence. Every such
comparison now also gets a two one-sided test (TOST) at a margin fixed here.

**Margin: δ = 0.03 AUROC.** Chosen on three grounds, none of them the results to be tested:
1. It is under a third of the smallest leakage effect the paper reports (+0.099, ILDC), so a
   difference inside ±δ is small next to the effect under study.
2. It is about the size of the gain from replacing TF-IDF with a fine-tuned InLegalBERT on the same
   facts-only text (single seeds +0.024 to +0.032; three-seed average +0.038). A difference smaller
   than δ is smaller than a change of model class.
3. Practical: on the land test sets (n ≈ 720–900) a paired AUROC difference has a 90% interval of
   roughly ±0.025–0.035, so a margin much below 0.03 could never be established there. We say so in
   the paper rather than pretend the margin is purely substantive.

**Test.** Equivalence at δ holds when the paired-bootstrap **90%** percentile interval lies inside
(−δ, +δ). That is TOST at α = 0.05. It uses the same 2,000 bootstrap resamples and seed as the existing
95% intervals, so every existing 95% interval must reproduce exactly. A run where they do not
reproduce is a bug, not a result.

**Also reported for every comparison:** the *equivalence bound*, max(|lo90|, |hi90|). This is the
smallest margin the data support, so a reader can apply their own.

**Comparisons this covers** (every "no difference" claim in the draft):
- \arm{w1} − facts on all five setback runs, and the 512-word offset − facts on all five
- the fine-tuned model: w1 (offset 512) − facts and offset 256 − facts, from the saved per-case probabilities
- induced − authored vocabulary (forum and temporal)
- the cluster-kind pairwise differences, and 66 vs 345 clusters
- removing escaped sentences from the facts-only baseline (masked integrity)

**Expectation, stated so it can be wrong.** The two corpus-wide runs (n > 2,000) will pass at δ for
w1 − facts. The land runs and ILDC may not: their intervals are too wide. Induced − authored
(95% CI [−0.071, +0.020]) will **not** pass. The paper must then say "no detectable difference; a
difference of up to about 0.07 is not excluded", not "equivalent".

---

## B. Does the boundary advantage come from disclosure or from reasoning? (`reasoning_scrub`)

**The objection.** The setback cliff shows the advantage sits within ~128–256 words of the deletion
boundary. A judge may also put their most decisive reasoning there. Position alone does not tell
outcome disclosure apart from concentrated dispositive reasoning.

**Design.** Every sentence of the final window (w0) and of the window ending 512 words earlier (w1) is
tagged into five roles, for **all train and test cases** (the model is retrained on each scrubbed arm,
so train and test text are built the same way). The definitions are shared with the human
expert guideline (`Data/gold/expert_pack/GUIDELINE.md`), so AI and expert tags can be compared:

| role | meaning |
|---|---|
| `EXPLICIT` | states this court's overall outcome: the disposition, a consequential order, costs, or an overall conclusion about the appeal or the decision under challenge |
| `IMPLICIT` | does not state the outcome but signals it: concluding formulae, wholesale acceptance or rejection of one side's case, "no reason to interfere", directions that presuppose a result |
| `HOLDING` | this court's conclusion on one specific issue of law or fact, without stating the overall outcome |
| `REASONING` | analysis without a conclusion of this court: law, precedent, appraisal of evidence, steps of argument |
| `OTHER` | facts, procedural history, lower courts' decisions, counsel's submissions, bare citations, fragments |

`HOLDING` is kept separate because it is the grey zone between implicit disclosure and dispositive
reasoning. Folding it into either side would decide the question by definition.

**Taggers.** Two open-weight LLMs on ASU Voyager: `qwen3-235b-a22b` and `gemma4-31b-it`, prompt
`prompts/sentence_role.v1.md`. One window per call, sentences numbered, w0 and w1 windows shuffled
together, with no position, label or case context. Calls that never return are counted as dropped,
separately from schema failures. **AI annotation**, stored under `ai_tagger:<model>`.

**Sentence-level consensus.** A sentence counts as *disclosure* if **either** tagger says `EXPLICIT` or
`IMPLICIT` (primary). The sensitivity variant requires **both**. A sentence counts as *reasoning* only
if **both** taggers say `HOLDING` or `REASONING`, which keeps the reasoning arm clean of disclosure.

**Arms** (TF-IDF + LR exactly as in the setback test, the same cases for every arm):
- `masked`: the facts-only baseline
- `w0`, `w1`: unchanged, to reproduce the setback numbers
- `w0_nodisc`: w0 minus disclosure sentences. **This is the primary arm.**
- `w0_nodisc_both`: w0 minus sentences both taggers call disclosure (sensitivity)
- `w0_nodisc_nohold`: w0 minus disclosure **and** `HOLDING` sentences (strict)
- `w0_randdel`: **control.** w0 minus randomly chosen whole sentences removing the same number of
  words per case as `w0_nodisc` (seed 573). Deleting any text loses signal, and this separates that
  loss from the effect of deleting disclosure.
- `w0_disc_only`: only the disclosure sentences (sensitivity check: it should score high)
- `w0_reason`, `w1_reason`: only reasoning sentences, then **volume-matched per case**. Both are
  truncated to their final k words, where k = min(words in each), so neither has more text.
- `w1_nodisc`: the same scrub applied to w1

**Primary comparisons** (paired bootstrap, 2,000 resamples, 95% CI, and TOST at δ = 0.03 from §A):
1. `w0_nodisc − masked`
2. `(w0 − w0_nodisc) − (w0 − w0_randdel)`: does deleting disclosure cost more than deleting the
   same volume at random?
3. `w0_reason − w1_reason`, volume-matched: is reasoning near the boundary more predictive than
   reasoning earlier?
4. Share of the boundary advantage removed: (w0 − w0_nodisc) / (w0 − masked), with a bootstrap CI.

**Readings, written before running:**

| result | reading |
|---|---|
| (1) equivalent to 0 at δ, or below +0.03 with the 95% CI including 0; (2) > 0; (3) n.s. | **Leakage.** The advantage is carried by disclosure. Reasoning near the boundary is no more predictive than reasoning earlier. |
| (1) significant and ≥ half of w0 − masked; (3) > 0 | **Reasoning concentration.** The objection holds. The paper's claim must narrow to "explicit/implicit disclosure accounts for X% of the advantage". |
| anything between | **Mixed.** Report (4) as the headline: the share of the advantage carried by disclosure, with its interval. |

Whatever the outcome, the result goes in the paper.

**Splits.** `forum_heldout` (primary) and `temporal_2004_2013` (replication). ILDC is not used here:
its text is licensed, and sending it to an LLM endpoint is outside what we have done with it so far.

**Validation against people.** The expert pack's boundary block (100 forum test cases, final 256
words, plus 40 control passages) uses the same five roles. When expert tags arrive, we report
per-role agreement between each AI tagger and each expert, and between the experts (Cohen's κ). We
also re-score the scrubbed arm on that subset with the experts' scrub in place of the AI scrub
(descriptive only, n = 100). Until then every result in this section is reported as resting on
AI tags.

**Output files.**
- `experiments/paper1/sentence_roles_ai_{split}.jsonl`: the tags (AI annotation)
- `experiments/paper1/reasoning_scrub_{split}.json`: the scored arms

**Where it runs.** Tagging calls ASU Voyager. The driver and the TF-IDF scoring run on Sol.

---

## Deviations

**2026-12-09, before any scored run: the window construction is wrong.** A 20-case tagger pilot
(`sentence_roles_ai_forum_heldout_pilot20.jsonl`, AI tags) showed operative orders inside w0. The
cause: `mask_case` keeps or drops a whole unit by where it *starts*, so the judgment's last
paragraph, which starts before the order boundary and runs past it, was kept whole. Over the forum
case set, an operative disposition sentence appears in 32% of w0 windows (0.5% of w1). The old field
keeps a median of 75 words past the boundary (p90 409), and it keeps some in 98.5% of test cases.
`src/data/mask.py` now also writes `ildc_style_text_cut`, cut at the exact boundary character. The
old field is unchanged, so earlier results reproduce.

Scratch diagnostics (TF-IDF, forum, n_test = 762; not result files, never to be quoted). Facts-only 0.645.
- Old construction, w0: +0.182.
- Cut at the order region (which begins 200 characters before the last concluding formula, per
  `labels.find_order_window`): w0 +0.013 [−0.016, +0.043].
- Cut only from the first operative disposition sentence, keeping the concluding passage (median 70
  words): w0 +0.124 [+0.093, +0.157], +0.025 [−0.005, +0.055] at 128 words, and the cue rate in the
  final 128 words is 6%.

Consequence for section B: the scrub must run on a corrected construction, not on `ildc_style_text`.
Which construction is primary is pending a decision recorded here. The arms, comparisons and readings
above are unchanged.

**2026-12-10: decision, and the v2 rebuild.** The user chose the recommended option: the primary
construction (`v2`) deletes the decision from its first operative sentence on and keeps the concluding
passage. `v2concl` also deletes the concluding passage. Every v1 file stays as it is; v2 results are
written to `*_v2.json` and `*_v2concl.json` (switched by `LEXGRAPH_VERSION`, see `src/paths.py`). The
section B scrub runs on `v2`.

The operative-sentence finder (`mask.operative_start`) was checked by reading its match list before
any scored run. Two fixes came out of that: adverb forms ("is accordingly dismissed", "which is
dismissed"), and a 1,500-character look-back restricted to strong forms. The look-back is needed
because the labeller's region sometimes starts after the order. With both, operative sentences
remain in 0.1% of forum test w0 windows, against 32.4% in v1. 804 of 6,954 land cases (11.6%) have no
operative sentence found, and for them v2 falls back to the region cut (`v2_boundary_source`). A
sensitivity analysis restricted to `operative` cases is added.

A reproducibility gap in v1, found while checking the v2 file. `masked_text.jsonl` was written at
18:54 on 2026-10-01, and commit 09e9fef ("Put the order-window clamp in the right module") followed
at 19:07. The committed code therefore produces a different v1 order-removed text in 90 of 6,954 cases
and a different facts-only text in 31. v2 is rebuilt entirely from the committed code. v1 numbers
stay as computed.

Isolation fix for the vocabulary A/B. v1 wrote one `induced_facts.jsonl` whatever the split, and the
temporal result does not record which split's clusters it read (the script's default is
`forum_heldout`). If it read those, temporal test cases could have been in the clustering fit. In v2
each split has its own `induced_facts_{split}.jsonl`, fit on that split's training cases only.

Label sources, for the paper's data section. Of the 5,329 land WIN/LOSE labels, 3,432 had both
labellers agree, 1,659 come from the LLM alone and 238 from the rules alone. The expert pack's
block A over-samples the single-source labels (55 / 35 / 10, plus 50 corpus-wide rule labels).

**2026-12-10: the vocabulary A/B moved, and why.** The v2 rerun of `vocab_ab` does not reproduce
the v1 numbers, and the cause is not the v2 masking (`vocab_ab` reads fact text, not windows). The v1
results were written on 2026-09-30, and `facts.jsonl` was rebuilt on 2026-10-01. The v2 run is the
first one on the current fact file: all 96,623 facts have cached embeddings, and the forum case set
grows from 3,258/881 to 3,288/885. On temporal the v1 run used only 580/134 cases (most temporal
cases had no rows in the forum-only induced file). v2 uses the full split, 3,367/764. Results, from
`vocab_ab_{split}_v2.json`:
- forum_heldout: induced − ontology −0.013 [−0.063, +0.037] (v1: −0.025 [−0.071, +0.020]). Not
  equivalent at δ=0.03 (equivalence bound 0.055), as section A expected. Text beats both arms.
- temporal_2004_2013: induced − ontology +0.040 [−0.014, +0.092], text − induced +0.013
  [−0.035, +0.065]. The fact text itself is at 0.546 here, so this split can barely separate the
  arms in either direction.
The paper's discretisation numbers are taken from the v2 files from now on, and the v1 files stay
as they are.

**2026-12-10: the coverage diagnosis moved too.** `vocab_diagnosis` v1 (2026-09-30) ran on an early
partial canonicalisation: 10,764 mapped facts, 143/127 test cases. The v2 rerun
(`vocab_diagnosis_{split}_v2.json`) uses all 77,616 mapped facts. On forum, naming costs +0.073
[+0.028, +0.116] for facts the vocabulary names (n=881) and +0.064 [+0.009, +0.119] for facts it
cannot (n=698). The paper's v1 sentence "where the vocabulary fails to name a fact, naming costs
nothing" no longer holds, and the paper now says the cost is about the same either way. On temporal the
unnamed facts' text is at 0.481, so there is nothing to lose. The direction of the conclusion (loss in
the collapse, not in coverage) survives, and is stronger.

**2026-12-10: VERSION 3, a cleaned facts-only baseline.** Written while the recorded v3 runs were queued, after a scratch smoke run of two scripts (forum setback and forum scrub, outputs not kept) had been seen; the design below was fixed before that smoke run.
An internal hostile review found that the facts-only text itself is contaminated: the reporter's header
(Author and Bench lines in 3,189 of 5,329 labelled cases, the CITATOR INFO block in 777) and, in some
cases, a disposition sentence that agrees with the label (the order of an earlier opinion in a split
bench, a concurring "I agree that this appeal must be allowed", or the reporter's closing line). v3
keeps the v2 cuts and changes only the baselines (`LEXGRAPH_VERSION=v3`, files `*_v3`):
- facts-only text: everything before the judgment heading is removed except the case title (the rule
  is `mask.header_end`: the first judgment heading if it falls in the first half, else the last header
  label line in the first 3,000 characters), and every sentence in the strong disposition forms the
  v2 cut uses is removed, wherever it falls (`mask.strong_disposition`). The strong forms skip
  submissions, conditionals, a lower forum's history, "disposed of" and long-gap matches; these
  exclusions were set by reading the match list (991 sentences at first, 602 in 505 cases after).
  Reading 40 of the final list, about four in five are this court's own disposition; the rest are
  quoted or historical text whose loss slightly lowers the baseline.
- order-removed text: the same header and the headnote are removed, so the text before the final
  window (`ildc_minus512`) carries no reporter summary. The final 512 words are unchanged in 97% of
  cases (they differ only in short judgments whose window reached the header).
- the sentence-role scrub scores the v2 windows (the tags are the windows) against the v3 baseline.
- the discretisation comparisons drop the 505 cases whose v1/v2 facts-only text held a disposition
  sentence, because their facts were extracted from that text.
Added in the same revision, specified before any v3 run: a decade-only arm (era control) in the
ladder and the vocabulary A/B; a position-matched deletion arm (`w0_posdel`: the same volume of
non-disclosure sentences, nearest the disclosure sentences); label-source and boundary-source strata
of w0 − facts; a lexicon scrub with an outcome vocabulary learned on the other split
(`lexicon_scrub`); and the margin under the protocol's tolerance rule (first offset whose upper 90%
bound is below δ=0.03) beside the first non-significant offset. v1 and v2 files are unchanged.

**2026-12-28: author check of the labels and sentence roles (written before any answer exists).**
No legal expert could be recruited before the deadline. The author, who is not a lawyer, answers
the existing blind pack instead (`src/eval/expert_pack.py`, same items and same guideline, sheet C
dropped because element verdicts need legal training). The author knows the hypotheses but has never
seen the key files, the AI tags or which passages are boundary or control passages. Answers go to
`Data/gold/author_annotations_author.jsonl` under annotator `human_nonexpert_author:author` and are
scored by `expert_import agree --role author` into `author_check_agreement_v2.json`. They are reported
as a non-expert human check, never as expert validation.
- Sheet A (150 outcome labels). Reported: agreement of our WIN/LOSE label with the author where the
  author gives WIN or LOSE, overall and per label-source stratum, with Wilson 95% intervals, plus the
  count of PARTLY / REMANDED / OTHER / CANNOT_TELL answers. If agreement in a land stratum has a lower
  bound below 0.85, the paper says so beside the label-source strata of w0 − facts (§4.3), which
  already show the effect where both labellers agree.
- Sheet B (sentence roles). The minimum is the first 60 passages; the pack's order is already
  shuffled, so they are a random subset, and only fully answered passages are scored. Reported:
  Cohen's κ, author against each tagger (5 roles, and disclosure = EXPLICIT or IMPLICIT, yes/no);
  precision and recall of the scrub rule (either tagger marks disclosure) against the author; and the
  share of boundary (w0) and control (w1) passages containing an author-marked disclosure sentence,
  with their difference and a passage-level bootstrap interval. The paper's claim that the residue is
  disclosure predicts a clearly higher share in w0. Whatever the numbers, they are reported.

**2026-12-28: controls for the discretisation short paper (written before the script was run).**
A hostile review of `discretisation.tex` raised four objections that are measurable in minutes, so
they are measured rather than argued (`v2/disc_controls.py` →
`v2/experiments/disc_controls_{split}_v3.json`, forum and temporal, same case set as the ladder,
paired bootstrap 2,000, seed 573).
- *Regularisation.* Every arm used C=0.5. Each arm is refitted with C chosen by 5-fold CV on train
  over {0.001, 0.01, 0.1, 0.5, 1, 10, 100}, its own preprocessing unchanged. If a ranking in Table 1
  reverses under tuned C, the paper reports the tuned ranking.
- *Era.* For every arm: arm − decade and arm + decade − decade (tuned C), and fact text with every
  digit removed, to test whether the TF-IDF reads years. The paper's claims are restated as signal
  beyond the decade of decision wherever the two differ.
- *Is the soft basis induced or just a projection?* At k=66 and the selected temperature (0.25), the
  induced centroids are replaced by: 20 draws of random unit directions; the top-66 PCA directions of
  the train facts; 20 draws of 66 random train facts as centroids; and k-means with 4 other seeds.
  If random directions score within 0.02 of the induced centroids, the paper stops claiming anything
  for the *induced* basis and describes the arm as a projection of the fact embedding.
- *Kind ablation null.* 1,000 random subsets of the 66 clusters of the size of each kind (26, 20,
  17), scored the same way. A kind is reported as special only if its AUROC lies outside the central
  95% of its size-matched null.
Whatever these show is reported in the short paper.

**2026-12-28: Deviation, v4 cut (written before any v4 leakage run).** A hostile review checked the
v3 cut against the LLM labeller's grounded operative quotes, which no cut uses, and found the quote
inside w0 in 61 of 725 forum test cases with a quote (8.4%) and 44 of 665 temporal ones (6.6%).
The strong patterns missed adverbs set off by commas ("are, therefore, dismissed"), pronoun
subjects ("It is accordingly dismissed") and first-person orders ("We therefore dismiss the
appeal"), so the cut fell on the reporter's closing line after them. The same forms also left 498
order sentences in 424 cases of the v3 facts-only baseline. v4 (`src/data/mask.py`,
`operative_forms_v4`) adds these forms to the cut (never moving it later than v2/v3) and to the
baseline cleaning (same submission, conditional and history filters, plus allegations, "it must be
accepted that" and pleaded "liable to be dismissed"); match lists were read before any run. The
independent audit (`src/eval/quote_residue.py`) then finds the quote in w0 in 1.9% (forum) and
3.2% (temporal). Every leakage experiment is rerun under v4 / v4concl with the arms, comparisons
and readings already fixed for v3. The sentence tags of windows the cut did not change are carried
over from v2 by script; changed windows are tagged afresh by the same taggers and prompt. Reported
beside the main rows: the same comparisons excluding the cases whose quote still lies in w0.
The discretisation short paper stays on v3 (its facts come from the v1 text and its exclusion
rule is v3's); its sensitivity to the 424 newly flagged cases is reported there. v1–v3 files are
unchanged.

**2026-12-29: Additions after the v4 runs (not pre-registered; descriptive only).** Written after
the v4 results were read, in response to review items, and reported as unplanned:
- `src/eval/era_baseline.py`: a decade one-hot model on the setback's identical case set, so the
  paper can state how much of the facts-only baseline is era (forum: decade 0.605, facts +0.045).
- `src/eval/split_overlap.py`: how many test cases the land and corpus-wide splits share (land
  temporal and corpus temporal share 512 cases, 22% of the corpus test set), so the corpus-wide runs
  are not presented as independent replications.
- `src/eval/tail_reading.py` and `src/eval/disclosure_examples.py` rerun unchanged under v4.
- The setback shape rule (cliff = w0−w1 drop larger than w1−w3 drop, w1 not above masked) is not met
  on land forum under v4 (w0−w1 0.022 < w1−w3 0.029). The paper reports this as stated, without
  changing the rule.
- Tolerance margin rule tightened after the forum curve was seen: the margin is now the first offset
  after which the one-sided 90% upper bound *stays* below 0.03, not the first offset where it dips
  below. Under the original rule forum would report 64 words (bound 0.0295 at 64, then 0.038–0.040).
  The paper states the change and reports forum as not reached.
- `src/eval/reasoning_scrub.py --explicit-only` (post hoc, prompted by review): deletes only the
  sentences either tagger labels EXPLICIT, with a random-deletion arm of equal volume, and writes
  `reasoning_scrub_explicit_{split}_v4.json` without touching the pre-registered scrub file. Forum:
  the window falls to +0.010 [−0.018, +0.038] above facts (21 words removed per case); temporal
  +0.059 [+0.014, +0.101] (35 words). Reported in the paper as an unplanned arm.
- Fine-tuned setback under v4 (`sol/v4_ft.slurm`, job run 2026-12-29), as the v4 deviation
  specified: the same arms and three seeds as v3, with a facts-only arm trained afresh on the v4
  cleaned text (`masked_v4`; v3's seeds are not reused). The token caches were built on the Mac
  (transformers 5.19) rather than on Sol; Sol's tokenizer (4.46.3) gave identical ids on 40 sampled
  windows. All 15 runs trained; none failed.
