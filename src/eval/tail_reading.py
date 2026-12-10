"""What is in the window next to the deletion boundary? Two direct looks, neither using a lexicon.

The setback test locates the predictive signal within ~128 words of the deletion boundary. It does
not, by itself, show that the signal IS the decision rather than the court's concluding reasoning.
This module looks at the text directly.

1. TOP FEATURES. The n-grams the w0 TF-IDF model weights most, beside those of the facts-only model
   and the w1 model on identical cases. If w0's top features are disposition phrases, the model is
   reading the decision.

2. A BLIND READ. For a random sample of test cases, two 128-word passages: the final 128 words
   before the boundary (`tail`) and the 128 words ending 512 words before it (`control`, the end of
   w1 nearest the boundary). Each passage is shown alone, with no position, label or case context,
   to open-weight LLM readers (prompts/tail_reading.v1.md). They say whether the passage reveals
   the Supreme Court's own decision and, if so, which way, with a quote checked against the passage.

THIS IS AN AI ANNOTATION, NOT A HUMAN ONE. Readers are stored under names that say so
(`ai_reader:<model>`), in a file whose name says so. Calls that never returned are counted as
dropped, separately from schema failures and from substantive answers.

  python -m src.eval.tail_reading [--n 150]
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from pydantic import BaseModel

from src import paths
from src.data.label_merge import load_final
from src.eval.leakage_setback import (N_WINDOWS, WINDOW, cues_in, lr, scrub_cues, vec, window,
                                      window_at)
from src.llm import client

SEED = 573
PROMPT_ID = "tail_reading.v1"
READERS = ("qwen3-235b-a22b", "gemma4-31b-it")   # qwen3 renamed on the new gateway, 2026-11-21
PASSAGE = 128
B = 2000


class Reading(BaseModel):
    reveals: Literal["STATES", "SIGNALS", "NO"]
    predicted: Literal["APPELLANT_WINS", "APPELLANT_LOSES", "CANNOT_TELL"]
    quote: str = ""


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def read_one(model: str, passage: str) -> dict:
    r = client.complete(
        [{"role": "system", "content": client.load_prompt(PROMPT_ID)},
         {"role": "user", "content": f"## EXCERPT\n\n{passage}"}],
        model=model, json_schema=Reading, prompt_id=PROMPT_ID, max_tokens=400)
    if not r.ok:
        return {"status": "dropped", "error": r.error}
    if r.parsed is None:
        return {"status": "schema_fail", "raw": r.text[:300]}
    p = r.parsed
    grounded = None
    if p.reveals != "NO":
        grounded = bool(p.quote.strip()) and _norm(p.quote) in _norm(passage)
    return {"status": "ok", "reveals": p.reveals, "predicted": p.predicted, "quote": p.quote,
            "quote_grounded": grounded}


def case_set(split_name: str):
    split = json.loads((paths.SPLITS / f"{split_name}.json").read_text())
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    masked, ildc = {}, {}
    for line in open(paths.masked_text_path()):
        r = json.loads(line)
        masked[r["doc_id"]] = r["masked_text"] or ""
        ildc[r["doc_id"]] = r[paths.ildc_field()] or ""

    def ok(c):                               # the setback test's case rule
        t = ildc.get(c, "")
        return (c in ylab and masked.get(c, "").strip() and t.strip()
                and all(window(t, i).strip() for i in range(N_WINDOWS))
                and scrub_cues(window(t, 0)).strip() and len(t.split()) > 512)

    tr = [c for c in split["train"] if ok(c)]
    te = [c for c in split["test"] if ok(c)]
    return tr, te, ylab, masked, ildc


def top_features(tr, te, ylab, arms: dict[str, dict[str, str]], k: int = 20) -> dict:
    out = {}
    ytr = np.array([ylab[c] for c in tr])
    for name, t in arms.items():
        v = vec()
        m = lr().fit(v.fit_transform(t[c] for c in tr), ytr)
        names = np.array(v.get_feature_names_out())
        co = m.coef_[0]
        o = np.argsort(co)
        out[name] = {"towards_WIN": names[o[::-1][:k]].tolist(),
                     "towards_LOSE": names[o[:k]].tolist()}
    return out


def summarise(rows: list[dict], reader: str, ylab: dict[str, int]) -> dict:
    res = {}
    for pos in ("tail", "control"):
        rr = [r for r in rows if r["position"] == pos]
        got = [r for r in rr if r[reader]["status"] == "ok"]
        rev = [r for r in got if r[reader]["reveals"] != "NO"]
        calls = [r for r in got if r[reader]["predicted"] != "CANNOT_TELL"]
        right = [r for r in calls if (r[reader]["predicted"] == "APPELLANT_WINS")
                 == bool(ylab[r["case_id"]])]
        rev_calls = [r for r in rev if r[reader]["predicted"] != "CANNOT_TELL"]
        rev_right = [r for r in rev_calls if (r[reader]["predicted"] == "APPELLANT_WINS")
                     == bool(ylab[r["case_id"]])]
        res[pos] = {
            "n": len(rr),
            "dropped": sum(1 for r in rr if r[reader]["status"] == "dropped"),
            "schema_fail": sum(1 for r in rr if r[reader]["status"] == "schema_fail"),
            "answered": len(got),
            "states": sum(1 for r in got if r[reader]["reveals"] == "STATES"),
            "signals": sum(1 for r in got if r[reader]["reveals"] == "SIGNALS"),
            "reveal_rate": round(len(rev) / max(1, len(got)), 4),
            "reveal_quote_grounded": sum(1 for r in rev if r[reader]["quote_grounded"]),
            "reveal_without_lexical_cue": sum(1 for r in rev if not r["lexical_cues"]),
            "calls_made": len(calls),
            "call_accuracy": round(len(right) / max(1, len(calls)), 4),
            "accuracy_when_revealed": round(len(rev_right) / max(1, len(rev_calls)), 4),
            "correct_over_all_answered": round(len(right) / max(1, len(got)), 4),
        }
    # paired difference in reveal rate, tail minus control, over cases both answered
    by = {}
    for r in rows:
        if r[reader]["status"] == "ok":
            by.setdefault(r["case_id"], {})[r["position"]] = int(r[reader]["reveals"] != "NO")
    both = [v for v in by.values() if len(v) == 2]
    d = np.array([v["tail"] - v["control"] for v in both])
    rng = np.random.default_rng(SEED)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]
    res["tail_minus_control_reveal_rate"] = {
        "diff": round(float(d.mean()), 4), "n_cases": len(both),
        "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--features-only", action="store_true",
                    help="top features only; no LLM calls")
    args = ap.parse_args()

    tr, te, ylab, masked, ildc = case_set(args.split)
    print(f"case set: train {len(tr)}, test {len(te)}")

    print("top features (identical cases, same classifier as the setback test)...", flush=True)
    feats = top_features(tr, te, ylab, {
        "masked": masked,
        "w0": {c: window(ildc[c], 0) for c in tr + te},
        "w1": {c: window(ildc[c], 1) for c in tr + te}})
    for name, f in feats.items():
        print(f"  {name:6s} WIN : {', '.join(f['towards_WIN'][:12])}")
        print(f"  {'':6s} LOSE: {', '.join(f['towards_LOSE'][:12])}")
    if args.features_only:
        out = paths.versioned(paths.EXPERIMENTS / "paper1" / f"top_features_setback_{args.split}.json")
        out.write_text(json.dumps({"split": args.split, "n_train": len(tr), "n_test": len(te),
                                   "classifier": "leakage_setback vec() + lr()",
                                   "top_features": feats}, indent=1))
        print(f"-> {out}")
        return

    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(te, size=min(args.n, len(te)), replace=False).tolist())
    rows = []
    for c in sample:
        for pos, off in (("tail", 0), ("control", WINDOW)):
            p = window_at(ildc[c], off, PASSAGE)
            rows.append({"case_id": c, "position": pos, "offset_words": off, "passage": p,
                         "label": "WIN" if ylab[c] else "LOSE", "lexical_cues": cues_in(p)})
    order = rng.permutation(len(rows))      # readers never see a case's two passages in sequence

    for model in READERS:
        key = f"ai_reader:{model}"
        print(f"\nreading {len(rows)} passages with {model} ({args.workers} workers)", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            got = list(pool.map(lambda i: read_one(model, rows[i]["passage"]), order))
        for i, g in zip(order, got):
            rows[i][key] = g
        n_ok = sum(1 for r in rows if r[key]["status"] == "ok")
        print(f"  answered {n_ok}/{len(rows)}; dropped "
              f"{sum(1 for r in rows if r[key]['status'] == 'dropped')}; schema failures "
              f"{sum(1 for r in rows if r[key]['status'] == 'schema_fail')}")

    summary = {f"ai_reader:{m}": summarise(rows, f"ai_reader:{m}", ylab) for m in READERS}
    # agreement between the two AI readers on reveals / not
    k1, k2 = (f"ai_reader:{m}" for m in READERS)
    pair = [(r[k1]["reveals"] != "NO", r[k2]["reveals"] != "NO") for r in rows
            if r[k1]["status"] == "ok" and r[k2]["status"] == "ok"]
    agree = round(sum(a == b for a, b in pair) / max(1, len(pair)), 4)

    for k, s in summary.items():
        print(f"\n  {k}")
        for pos in ("tail", "control"):
            x = s[pos]
            print(f"    {pos:8s} reveals {x['reveal_rate']:.2f} ({x['states']} states, "
                  f"{x['signals']} signals of {x['answered']}); reveal with no lexical cue "
                  f"{x['reveal_without_lexical_cue']}; calls {x['calls_made']} at accuracy "
                  f"{x['call_accuracy']:.2f}; dropped {x['dropped']}")
        print(f"    tail - control reveal rate {s['tail_minus_control_reveal_rate']}")
    print(f"\n  reader agreement on reveals/not: {agree} over {len(pair)} passages")

    stem = f"tail_reading_ai_readers_{args.split}" + (f"_{paths.VERSION}" if paths.VERSION else "")
    with (paths.EXPERIMENTS / "paper1" / f"{stem}.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (paths.EXPERIMENTS / "paper1" / f"{stem}.json").write_text(json.dumps({
        "WARNING": "AI ANNOTATION. The readers are LLMs, not people. Never report as human.",
        "split": args.split, "n_cases": len(sample), "passage_words": PASSAGE,
        "positions": {"tail": "final 128 words before the deletion boundary",
                      "control": "128 words ending 512 words before the boundary"},
        "prompt_id": PROMPT_ID, "readers": [f"ai_reader:{m}" for m in READERS],
        "blinding": "one passage per call; no position, label or case context; shuffled order",
        "reader_agreement_reveals": {"agreement": agree, "n": len(pair)},
        "summary": summary, "top_features": feats}, indent=1))
    print(f"-> experiments/paper1/{stem}.json")


if __name__ == "__main__":
    main()
