"""Which ranking gives the lawyer the most useful top 10?

Court-cited recall plateaus near 0.25 whatever the reranker (model swaps, a 500-deep pool, a stage that
reads the judgments, fusions): a court cites a small, idiosyncratic part of the useful law, and the
earlier blind study found the product's top 10 72% useful against 58% for what the court cited
(relevance_judgments.json) -- but its rater read the same cards the reranker scores.

Here usefulness is judged from the judgments themselves: card plus the four passages most related to
the memo's issues, by glm-5-3 (usefulness_judge.v1) -- a model that is not the reranker -- blind to
which system proposed the judgment. The top 10s of every system are pooled per case, deduplicated and
each (case, judgment) judged once. Metrics per system: P@10 useful (>=2), P@10 on point (3), mean
score, court-cited R@10; paired bootstrap against the shipped ranking (card rerank of the top 50).

    python -m product.exp_usefulness --deep-read deep_read_qwen3-235b-a22b-instruct-2507_p200_c3_30
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pydantic import BaseModel

from src import paths
from src.llm import client
from product.case_cards import OUT as CARDS
from product.issue_memo import OUT as MEMOS
from product.pipeline import LexGraph
from product.rerank import render_card
from product.verifier_v2 import best_passages

P = paths.ROOT / "product"
JUDGE = "glm-5-3"
SEED = 573


class U(BaseModel):
    score: int = 0
    why: str = ""


def rate(story: str, m: dict, title: str, card: dict | None, text: str, card_only: bool = False):
    """One blind usefulness rating, 0-3 (None if unparsed), and the judge's reason. Shared with
    exp_planner_quality.py so the same (case, judgment) is rated once and read from cache after."""
    query = (f"## CLIENT'S SITUATION\n\n{story}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
             f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
    body = query + "\n\n## JUDGMENT\n\n" + render_card(1, title, card)
    if card_only:
        body += "\n\nPassages from the judgment: (not available -- judge from the card)"
    else:
        ps = best_passages(text, " ".join(m["issues"]) + " " + " ".join(m["doctrines"]), k=4) if text else []
        body += "\n\nPassages from the judgment:\n" + "\n\n".join(f"[{i}] {q[:1200]}" for i, q in enumerate(ps, 1))
    r = client.complete([{"role": "system", "content": client.load_prompt("usefulness_judge.v1")},
                         {"role": "user", "content": body}], model=JUDGE, json_schema=U,
                        prompt_id="usefulness_judge.v1", max_tokens=4000)
    return (max(0, min(3, r.parsed.score)) if r.parsed is not None else None), (r.parsed.why if r.parsed else "")


def rrf(lists, k=60):
    s = {}
    for L in lists:
        for i, x in enumerate(L):
            s[x] = s.get(x, 0) + 1 / (k + i + 1)
    return sorted(s, key=lambda x: -s[x])


def boot(a, b):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep-read", required=True, help="stem of a product/data/deep_read_*.jsonl run")
    ap.add_argument("--card-only", action="store_true",
                    help="judge from the card alone: the card reranker's own representation, so a deep-read "
                         "advantage that survives it is not an artifact of judge and reranker both reading passages")
    args = ap.parse_args()
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    T = {c: set(v) for c, v in d["targets"].items() if v}
    C = json.loads((P / "data" / "candidates_deep500.json").read_text())
    S = json.loads((P / "data" / "rerank_scores_deep500.json").read_text())
    D = {}
    for r in map(json.loads, open(P / "data" / f"{args.deep_read}.jsonl")):
        D.setdefault(r["case_id"], {})[r["doc"]] = r["score"]
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(CARDS)) if r["status"] == "ok"}
    cases = sorted(D)

    systems = {}
    for c in cases:
        lst, sc, ds = C[c], S[c], D[c]
        first = lst[:200]
        card200 = sorted(first, key=lambda x: (-sc.get(x, 1), lst.index(x)))
        deep = sorted([x for x in first if x in ds], key=lambda x: (-(ds[x] or -1), -sc.get(x, 1), lst.index(x))) + \
            [x for x in card200 if x not in ds]
        systems.setdefault("first_stage", {})[c] = lst[:10]
        systems.setdefault("card_top50 (shipped)", {})[c] = sorted(lst[:50], key=lambda x: (-sc.get(x, 1), lst.index(x)))[:10]
        systems.setdefault("deep_read_top200", {})[c] = deep[:10]
        systems.setdefault("rrf(first,card,deep)", {})[c] = rrf([first, card200, deep])[:10]

    lg = LexGraph(verbose=False)
    # every court-cited precedent too: its usefulness rate is the calibration point for the judge
    pairs = sorted({(c, x) for s in systems.values() for c, xs in s.items() for x in xs} | {(c, x) for c in cases for x in T[c]})
    print(f"{len(cases)} queries, {len(pairs)} judgments to rate", flush=True)

    def one(p):
        c, x = p
        s_, why = rate(nar[c], memo[c], lg.titles.get(x, x), cards.get(x), lg.text(x) or "", args.card_only)
        return p, s_, why
    with ThreadPoolExecutor(max_workers=16) as pool:
        got = list(pool.map(one, pairs))
    rate = {p: s for p, s, _ in got}

    per = {}
    for name, s in systems.items():
        u, o, m_, r = [], [], [], []
        for c in cases:
            xs = s[c]
            sc_ = [rate.get((c, x)) for x in xs]
            sc_ = [v for v in sc_ if v is not None]
            u.append(sum(v >= 2 for v in sc_) / 10); o.append(sum(v == 3 for v in sc_) / 10)
            m_.append(float(np.mean(sc_)) if sc_ else 0.0); r.append(len(set(xs) & T[c]) / len(T[c]))
        per[name] = {"p10_useful": u, "p10_onpoint": o, "mean": m_, "r10_court": r}
    base = per["card_top50 (shipped)"]
    res = {"n": len(cases), "judge": JUDGE, "prompt": "usefulness_judge.v1", "rated": len(pairs),
           "unrated": sum(1 for _, s, _ in got if s is None),
           "court_cited_useful_share": round(float(np.mean([rate[(c, x)] >= 2 for c in cases for x in T[c] if rate.get((c, x)) is not None])), 3),
           "court_cited_onpoint_share": round(float(np.mean([rate[(c, x)] == 3 for c in cases for x in T[c] if rate.get((c, x)) is not None])), 3),
           "systems": {k: {m: round(float(np.mean(v[m])), 3) for m in v} | {
               "useful_vs_shipped": round(float(np.mean(v["p10_useful"]) - np.mean(base["p10_useful"])), 3),
               "useful_ci95": boot(v["p10_useful"], base["p10_useful"]),
               "onpoint_vs_shipped": round(float(np.mean(v["p10_onpoint"]) - np.mean(base["p10_onpoint"])), 3),
               "onpoint_ci95": boot(v["p10_onpoint"], base["p10_onpoint"])} for k, v in per.items()}}
    stem = f"usefulness_{args.deep_read}" + ("_cardonly" if args.card_only else "")
    res["judge_input"] = "card only" if args.card_only else "card + four judgment passages"
    (P / "experiments" / f"{stem}.json").write_text(json.dumps(res, indent=1))
    with open(P / "data" / f"{stem}.jsonl", "w") as f:
        f.write("".join(json.dumps({"case_id": c, "doc": x, "score": s, "why": w, "court_cited": x in T[c]}) + "\n" for (c, x), s, w in got))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
