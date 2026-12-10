---
name: experiment-protocol
description: Use BEFORE designing, running, or reporting any experiment, ablation, evaluation, or number in the LexGraph repo (leakage, discretisation, fine-tuning, retrieval, product evals). Enforces the project's controls-first, interval-always, result-file-is-the-record discipline.
---

# Experiment protocol (LexGraph)

Every rule here was paid for by a false finding. Work through the checklist in order and say which step
you are on.

## 1. Design (before writing code)
Write these down in the reply:
- **Question and hypothesis**: what result would change what we believe or write?
- **The control.** Name the cheapest result that would explain the effect away, then run it too:
  - copy or base-rate control (does the effect survive "predict the prior"?)
  - popularity control (retrieval: is it just citing famous cases?)
  - volume or length matching (leakage: equal-word windows set back past the boundary)
  - induced vs authored (discretisation: does any vocabulary of equal granularity do as well?)
  - multiple-comparison correction (Benjamini–Hochberg) whenever more than ~5 tests are run
- **Split.** Use an existing split (`src/data/splits`), and check the time-travel constraint test passes.
  Query and eval cases must be post-2000 wherever headnotes could leak.
- **Metric and its interval.** Use AUROC, R@k or usefulness with a bootstrap CI or paired test. State n.
- **Output file**: `experiments/paperN/<name>_<split>.json`, or `product/experiments/…`,
  `v2/experiments/…`, `ft/experiments/…`. Its content is written only by the script.

## 2. Run
- LLM calls go only through `src/llm/client.py` (Voyager). Each per-item loop needs retries, and it must
  **count `ok=False` drops separately** from empty answers. Report the drop count.
- Assert joins: fail loudly below a 0.99 match rate.
- Timing runs: set `VOYAGER_NO_CACHE=1`, or the server-side cache answers the second arm.
- deepseek on Voyager: keep concurrency low (≤4 for long generations).
- Long jobs: run them detached (`caffeinate -dimsu`, background). Do not kill them for being slow; check
  `pmset -g log` and the log file first.
- GPU jobs go to Sol (`sol/README.md`). Check the allocation still exists first.

## 3. Check before believing
- Read 10–20 raw outputs or matches by eye, especially after changing a matcher or verifier. A false
  VERIFIED is worse than a false UNVERIFIED.
- If the effect is surprisingly large, look for leakage first: headnotes, operative orders, the case
  itself in the candidate pool, later-dated citations.
- An indirect argument that an objection "is unlikely" does not settle it. Test the objection directly.

## 4. Report
- Quote numbers **from the result file** with their interval and n, for example
  `+0.031 [+0.003, +0.059], n=885, 3 seeds`. Not significant? Say so.
- AI-judged quantities are labelled as AI-judged, with the judge model named. Never call them human or gold.
- Record it: paper result → the paper (then run the `verify-numbers` skill); product result → a row
  in `product/RESULTS.md`. If the result overturns something written in `writeup/` or
  `AGENTS.md`, say so explicitly and propose the correction.
- Commit the result file together with the script that made it. Uncommitted results are not the record.
