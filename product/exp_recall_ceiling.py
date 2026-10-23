"""Where are the court-cited precedents lost, and what could bring them back?

The rerank reaches R@10 0.215 on the 93 held-out narratives; first-stage R@50 is 0.363. So targets are
lost in two places: outside the candidate pool, and inside it but ranked below 10. Two cheap questions
before building anything (no model calls beyond cached query embeddings):

  depth   first-stage recall at 50 / 100 / 200 / 500 / 1000 (BM25 full text + dense, RRF -- the
          pipeline's own recipe, just deeper): does a larger pool reach what 50 misses?
  graph   the Supreme Court's citation network: of the targets the top 50 misses, how many are CITED
          BY a top-k candidate, or cite one (and predate the query)? Ranked by how many top-k
          candidates point at them (co-citation), how much does the graph add per slot?

Every graph edge is between two corpus judgments and respects time: a candidate predates the query,
what it cites predates it; a case citing a candidate is kept only if it also predates the query.

    python -m product.exp_recall_ceiling
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

from src import paths
from src.authorities.precedent_retrieve import rrf
from src.llm import client
from product.issue_memo import OUT as MEMOS, memo_text
from product.pipeline import LexGraph

P = paths.ROOT / "product"
EXP = P / "experiments" / "recall_ceiling.json"
DEPTHS = (10, 50, 100, 200, 500, 1000)


def deep(lg: LexGraph, text: str, qvec: np.ndarray, as_of: int, exclude: set, n: int) -> list[str]:
    bf = [d for d, _ in lg.bm_full.search(text, n, before_year=as_of - 1, exclude=exclude)]
    s = lg.D @ qvec
    s[lg.pyear >= as_of] = -9
    for d in exclude:
        if d in lg.pos:
            s[lg.pos[d]] = -9
    dn = [lg.pool[i] for i in np.argsort(-s)[:n]]
    return rrf([bf, dn])


def main():
    lg = LexGraph(verbose=False)
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    cases = sorted(c for c in d["targets"] if c in nar and c in memo and d["targets"][c])
    out_e, in_e = {}, {}
    for line in open("Data/processed/citations_classified.jsonl"):
        r = json.loads(line)
        a, b = r["citing_doc_id"], r.get("cited_doc_id")
        if r.get("edge_type") == "case" and a in lg.years and b in lg.years and lg.years[b] < lg.years[a]:
            out_e.setdefault(a, set()).add(b)
            in_e.setdefault(b, set()).add(a)
    texts = {c: nar[c] + "\n\n" + memo_text(memo[c]) for c in cases}
    Q = client.embed([texts[c] for c in cases], batch_size=32, workers=24)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)

    rec = {k: [] for k in DEPTHS}
    sanity = []
    g = {f"{src}_top{k}": {"captured": [], "size": []} for src in ("cites", "cited_by", "either") for k in (10, 20, 50)}
    cocite = {k: [] for k in (10, 20, 50)}       # R@N of pool50 + graph-ranked additions
    per = []
    for qi, c in enumerate(cases):
        yq, tgt = lg.years[c], set(d["targets"][c])
        ranked = deep(lg, texts[c], Q[qi], yq, {c}, max(DEPTHS))
        for k in DEPTHS:
            rec[k].append(len(set(ranked[:k]) & tgt) / len(tgt))
        sanity.append(len(set(d["candidates"][c]["memo"][:50]) & tgt) / len(tgt))
        pool50 = set(ranked[:50])
        missed = tgt - pool50
        row = {"case_id": c, "targets": len(tgt), "in_pool50": len(tgt & pool50)}
        for k in (10, 20, 50):
            top = ranked[:k]
            cites = set().union(*(out_e.get(x, set()) for x in top)) - pool50 - {c}
            cited_by = {y for x in top for y in in_e.get(x, set()) if lg.years[y] < yq} - pool50 - {c}
            for src, s in (("cites", cites), ("cited_by", cited_by), ("either", cites | cited_by)):
                g[f"{src}_top{k}"]["captured"].append(len(missed & s) / len(tgt))
                g[f"{src}_top{k}"]["size"].append(len(s))
            # rank expansion nodes by how many top-k candidates cite them; ties by in-degree before the query
            votes = Counter(y for x in top for y in out_e.get(x, set()) if y not in pool50 and y != c)
            order = sorted(votes, key=lambda y: (-votes[y], -sum(1 for z in in_e.get(y, ()) if lg.years[z] < yq)))
            cocite[k].append({n: len(tgt & (pool50 | set(order[:n]))) / len(tgt) for n in (10, 25, 50, 100)})
            row[f"missed_captured_by_cites_top{k}"] = len(missed & cites)
        per.append(row)

    res = {"n": len(cases),
           "sanity_r50_stored_candidates": round(float(np.mean(sanity)), 4),
           "first_stage_recall": {f"r{k}": round(float(np.mean(v)), 4) for k, v in rec.items()},
           "graph_capture_of_targets_missed_by_top50": {
               k: {"share_of_all_targets": round(float(np.mean(v["captured"])), 4),
                   "median_added_candidates": float(np.median(v["size"]))} for k, v in g.items()},
           "pool50_plus_cocitation_ranked": {f"top{k}": {f"+{n}": round(float(np.mean([x[n] for x in v])), 4) for n in (10, 25, 50, 100)}
                                             for k, v in cocite.items()},
           "pool50_plus_next_depth": {f"+{n}": round(float(np.mean(rec[50 + n] if 50 + n in rec else [np.nan])), 4) for n in (50, 150)}}
    EXP.write_text(json.dumps(res, indent=1))
    with open(P / "data" / "recall_ceiling_rows.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in per))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
