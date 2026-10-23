"""A second-stage rerank that reads the judgments, over a deeper pool.

exp_rerank_depth.py: reranking 200 or 500 candidates with the card reranker LOWERS R@10 (0.208 ->
0.187). The card scores are too coarse: in the top 500, court-cited precedents score 3 in 43% of cases
and other judgments in 8.5% -- real signal, but a median of 45 candidates tie at 3. A perfect second
stage over the score-3 candidates of the top 200 (median 26) could reach R@10 0.259.

Here each such candidate is read: its card plus the four passages of the judgment most related to the
memo's issues (verifier_v2.best_passages, BM25 within the judgment), scored 0-100 by deep_read.v1 for
how likely a lawyer arguing this client's case would cite it. Final order: the deep-read set by that
score (card score, then first-stage rank, as tie-breaks), then everything else in card-rerank order.

    python -m product.exp_deep_read --n 30            # pilot on the first 30 queries
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from src import paths
from product.case_cards import OUT as CARDS
from product.issue_memo import OUT as MEMOS
from product.pipeline import LexGraph
from product.deep_read import read_one

P = paths.ROOT / "product"
DEEP = P / "data" / "candidates_deep500.json"
SCORES = P / "data" / "rerank_scores_deep500.json"
SEED = 573


def boot(a, b):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def r10(ranked, tgt):
    return len(set(ranked[:10]) & tgt) / len(tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--model", default="qwen3-235b-a22b-instruct-2507")
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--min-card", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=600)
    args = ap.parse_args()
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    T = {c: set(v) for c, v in d["targets"].items() if v}
    C, S = json.loads(DEEP.read_text()), json.loads(SCORES.read_text())
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(CARDS)) if r["status"] == "ok"}
    cases = sorted(c for c in T if c in C)
    if args.n:
        cases = cases[:args.n]
    lg = LexGraph(verbose=False)

    jobs = []
    for c in cases:
        m = memo[c]
        query = (f"## CLIENT'S SITUATION\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
                 f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        issues = " ".join(m["issues"]) + " " + " ".join(m["doctrines"])
        for x in C[c][:args.pool]:
            if S[c].get(x, 0) >= args.min_card:
                jobs.append((c, x, query, issues))
    print(f"{len(cases)} queries, {len(jobs)} deep reads", flush=True)

    def one(j):
        c, x, query, issues = j
        r = read_one(query, issues, lg.titles.get(x, x), cards.get(x), lg.text(x) or "", args.model, args.max_tokens)
        return c, x, r["score"], r["why"]
    with ThreadPoolExecutor(max_workers=24) as pool:
        got = list(pool.map(one, jobs))
    deep = {}
    for c, x, s, why in got:
        deep.setdefault(c, {})[x] = s

    base50, base_pool, dr, ceiling = [], [], [], []
    for c in cases:
        sc, lst, t = S[c], C[c], T[c]
        top50 = sorted(lst[:50], key=lambda x: (-sc.get(x, 1), lst.index(x)))
        topP = sorted(lst[:args.pool], key=lambda x: (-sc.get(x, 1), lst.index(x)))
        ds = deep.get(c, {})
        readset = [x for x in topP if x in ds]
        ranked = sorted(readset, key=lambda x: (-(ds[x] if ds[x] is not None else -1), -sc.get(x, 1), lst.index(x))) + \
            [x for x in topP if x not in ds]
        base50.append(r10(top50, t)); base_pool.append(r10(topP, t)); dr.append(r10(ranked, t))
        ceiling.append(min(1.0, len(t & set(readset)) / len(t)))
    tag = f"{args.model}_p{args.pool}_c{args.min_card}_{args.n or 'all'}"
    res = {"n": len(cases), "model": args.model, "pool": args.pool, "min_card_score": args.min_card,
           "deep_reads": len(jobs), "unparsed": sum(1 for _, _, s, _ in got if s is None),
           "r10_card_rerank_top50": round(float(np.mean(base50)), 4),
           f"r10_card_rerank_top{args.pool}": round(float(np.mean(base_pool)), 4),
           "r10_deep_read": round(float(np.mean(dr)), 4),
           "deep_read_vs_card50": round(float(np.mean(dr) - np.mean(base50)), 4), "ci95": boot(dr, base50),
           "ceiling_read_set": round(float(np.mean(ceiling)), 4)}
    (P / "experiments" / f"deep_read_{tag}.json").write_text(json.dumps(res, indent=1))
    with open(P / "data" / f"deep_read_{tag}.jsonl", "w") as f:
        f.write("".join(json.dumps({"case_id": c, "doc": x, "score": s, "why": w, "target": x in T[c]}) + "\n" for c, x, s, w in got))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
