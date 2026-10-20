"""Court-reasoning signals as RERANKING evidence instead of retrievers.

exp_court_search.py found both signals hurt as retrievers: a hypothetical reasoning section is
generic and loses the facts that connect a dispute to its precedents, and cited-for profiles are thin
(median one earlier passage per target) and noisy. The project's standing lesson is that new signals
help the reranker, not the retriever (cards: 0.173 -> 0.191 as a retriever, but the right use was
reranking). So, on the SAME top-50 candidate lists as the product:

  A  baseline       the product's reranker (rerank.v1, case card only) -- scores reused from
                    rerank_scores.json, the cached run
  B  +citedfor      each card also shows up to two short snippets of how EARLIER courts cited the case
                    (citing judgment decided before the query, never the query itself), trimmed to
                    ~350 characters around the citation
  C  +citedfor+hyde B, with the hypothetical reasoning section added to the client's situation

Paired on 93 held-out client narratives; R@10 and MRR against court-cited reachable targets.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.llm import client
from product.issue_memo import OUT as MEMOS
from product.rerank import Reply

P = paths.ROOT / "product"
MODEL = "qwen3-235b-a22b-instruct-2507"
SEED = 573


def snippet(passage: str, cited_title: str) -> str:
    """~350 chars centred on the first mention of the cited case's first party word."""
    words = [w for w in re.findall(r"[A-Za-z]{4,}", cited_title.split(" vs ")[0])][:2]
    i = -1
    for w in words:
        i = passage.lower().find(w.lower())
        if i >= 0:
            break
    i = max(0, i if i >= 0 else len(passage) // 2)
    return " ".join(passage[max(0, i - 150): i + 200].split())


def main() -> None:
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    targets = {c: set(v) for c, v in d["targets"].items()}
    cands = {c: v["memo"] for c, v in d["candidates"].items()}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl"))
           if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    hy = {r["case_id"]: r["text"] for r in map(json.loads, open(P / "data" / "hyde.jsonl"))}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(P / "data" / "case_cards.jsonl")) if r["status"] == "ok"}
    psg = defaultdict(list)
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        psg[p["cited"]].append(p)
    base = json.loads((P / "data" / "rerank_scores.json").read_text())
    qs = sorted(c for c in cands if c in nar and c in memo and c in hy)

    def render(n, x, yq, me):
        c = cards.get(x)
        t = reg[x]["title"]
        s = (f"{n}. {t}\n   Dispute: {c['dispute']}\n   Issues decided: {'; '.join(c['issues_decided'])}"
             f"\n   Holdings: {'; '.join(c['holdings'])}\n   Provisions: {'; '.join(c['provisions'])}") if c else f"{n}. {t}"
        later = [p for p in psg.get(x, []) if p["year"] and p["year"] < yq and p["citing"] != me][:2]
        for p in later:
            s += f"\n   A later court ({p['year']}) cited it: \"{snippet(p['text'], t)}\""
        return s

    def score(c, items, with_hyde):
        yq = reg[c]["year"]
        m = memo[c]
        q = (f"## CLIENT'S SITUATION\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
             f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        if with_hyde:
            q += f"\n\n## HOW A COURT WOULD LIKELY REASON\n\n{hy[c]}"
        body = q + "\n\n## CANDIDATE PRECEDENTS\n\n" + "\n\n".join(render(n, x, yq, c) for n, x in enumerate(items, 1))
        r = client.complete([{"role": "system", "content": client.load_prompt("rerank.v1")},
                             {"role": "user", "content": body}], model=MODEL, json_schema=Reply,
                            prompt_id="rerank.v1", max_tokens=400)
        out = {}
        if r.ok and r.parsed:
            for s in r.parsed.scores:
                if 1 <= s.i <= len(items):
                    out[items[s.i - 1]] = max(0, min(3, s.score))
        return c, out

    arms = {"A_baseline": base}
    for name, wh in (("B_citedfor", False), ("C_citedfor_hyde", True)):
        jobs = [(c, cands[c][i:i + 10], wh) for c in qs for i in range(0, 50, 10)]
        with ThreadPoolExecutor(max_workers=32) as pool:
            res = list(pool.map(lambda j: score(*j), jobs))
        sc = defaultdict(dict)
        for c, s in res:
            sc[c].update(s)
        arms[name] = sc
        (P / "data" / f"rerank_scores_{name}.json").write_text(json.dumps(sc))

    def metrics(sc):
        r10, mrr = [], []
        for c in qs:
            lst = cands[c]
            rk = sorted(lst, key=lambda x: (-sc.get(c, {}).get(x, 1), lst.index(x)))
            r10.append(len(set(rk[:10]) & targets[c]) / len(targets[c]))
            mrr.append(next((1 / i for i, x in enumerate(rk, 1) if x in targets[c]), 0))
        return np.array(r10), np.array(mrr)
    a10, amrr = metrics(base)
    rng = np.random.default_rng(SEED)
    out = {"n": len(qs), "with_any_earlier_snippet": sum(
        1 for c in qs for x in cands[c] if any(p["year"] and p["year"] < reg[c]["year"] and p["citing"] != c for p in psg.get(x, [])))}
    for name, sc in arms.items():
        r10, mrr = metrics(sc)
        d10 = r10 - a10
        bs = [d10[rng.integers(0, len(d10), len(d10))].mean() for _ in range(2000)]
        out[name] = {"r10": round(float(r10.mean()), 4), "mrr": round(float(mrr.mean()), 4),
                     "r10_vs_A": round(float(d10.mean()), 4),
                     "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    (P / "experiments" / "rerank_signals.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
