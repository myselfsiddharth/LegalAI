"""Rerank deeper: does scoring 200 or 500 candidates instead of 50 put more court-cited precedents in
the top 10?

exp_recall_ceiling.py: first-stage recall is 0.36 at 50 candidates, 0.56 at 200, 0.70 at 500. The
reranker has only ever seen the top 50, so two-thirds of what the court cites never reaches it. Same
recipe (narrative + memo, RRF of full-text BM25 and dense), same reranker (rerank.v1, qwen3-235b, ten
case cards per call, 0-3), applied to the top 500; R@10 / MRR after reranking the top N for N in 50,
100, 200, 500 (sort by score, first-stage rank as tie-break), paired bootstrap against N = 50.

    python -m product.exp_rerank_depth            # builds candidates_deep500.json on first run
"""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.llm import client
from product.case_cards import OUT as CARDS
from product.issue_memo import OUT as MEMOS, memo_text
from product.rerank import BATCH, score_batch

P = paths.ROOT / "product"
DEEP = P / "data" / "candidates_deep500.json"
SCORES = P / "data" / "rerank_scores_deep500.json"
EXP = P / "experiments" / "rerank_depth.json"
MODEL = "qwen3-235b-a22b-instruct-2507"
DEPTHS = (50, 100, 200, 500)
SEED = 573


def build_deep(cases, nar, memo):
    from product.exp_recall_ceiling import deep
    from product.pipeline import LexGraph
    lg = LexGraph(verbose=False)
    texts = {c: nar[c] + "\n\n" + memo_text(memo[c]) for c in cases}
    Q = client.embed([texts[c] for c in cases], batch_size=32, workers=24)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
    out = {c: deep(lg, texts[c], Q[i], lg.years[c], {c}, 500)[:500] for i, c in enumerate(cases)}
    DEEP.write_text(json.dumps(out))
    return out


def metrics(ranked, tgt):
    return len(set(ranked[:10]) & tgt) / len(tgt), next((1 / i for i, d in enumerate(ranked, 1) if d in tgt), 0.0)


def boot(a, b):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def main():
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    targets = {c: set(v) for c, v in d["targets"].items() if v}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    cases = sorted(c for c in targets if c in nar and c in memo)
    cands = json.loads(DEEP.read_text()) if DEEP.exists() else build_deep(cases, nar, memo)
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(CARDS)) if r["status"] == "ok"}
    titles = {r["doc_id"]: r["title"] for r in map(json.loads, open(paths.CASE_REGISTRY))}

    jobs = []
    for c in cases:
        m = memo[c]
        query = (f"## CLIENT'S SITUATION\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
                 f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        items = [(x, titles.get(x, x), cards.get(x)) for x in cands[c]]
        jobs += [(c, query, items[i:i + BATCH]) for i in range(0, len(items), BATCH)]
    print(f"{len(cases)} queries, {len(jobs)} rerank calls, cards missing for "
          f"{sum(1 for c in cases for x in cands[c] if x not in cards)} slots", flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        res = list(pool.map(lambda j: (j[0], score_batch(j[1], j[2], MODEL)), jobs))
    scores = {}
    for c, sc in res:
        scores.setdefault(c, {}).update(sc)
    SCORES.write_text(json.dumps(scores))

    per = {n: {"r10": [], "mrr": []} for n in DEPTHS}
    first = {"r10": [], "mrr": []}
    threes = {n: [] for n in DEPTHS}
    unscored = 0
    for c in cases:
        sc, lst = scores.get(c, {}), cands[c]
        unscored += sum(1 for x in lst if x not in sc)
        a, b = metrics(lst, targets[c]); first["r10"].append(a); first["mrr"].append(b)
        for n in DEPTHS:
            top = lst[:n]
            rr = sorted(top, key=lambda x: (-sc.get(x, 1), top.index(x)))
            a, b = metrics(rr, targets[c]); per[n]["r10"].append(a); per[n]["mrr"].append(b)
            threes[n].append(sum(1 for x in top if sc.get(x) == 3))
    res = {"n": len(cases), "model": MODEL, "prompt": "rerank.v1", "unscored_slots": unscored,
           "first_stage": {k: round(float(np.mean(v)), 4) for k, v in first.items()},
           "reranked_top_n": {str(n): {"r10": round(float(np.mean(per[n]["r10"])), 4),
                                       "mrr": round(float(np.mean(per[n]["mrr"])), 4),
                                       "r10_vs_50": round(float(np.mean(per[n]["r10"]) - np.mean(per[50]["r10"])), 4),
                                       "ci95": boot(per[n]["r10"], per[50]["r10"]),
                                       "median_score3_candidates": float(np.median(threes[n]))} for n in DEPTHS},
           "score_distribution_500": dict(Counter(str(v) for c in cases for v in scores.get(c, {}).values()))}
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
