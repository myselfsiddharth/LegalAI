"""Search the way a court reasons: a hypothetical reasoning section, and a "cited-for" index.

Two ideas, tested on the 93 held-out client narratives against the precedents the court actually
cited (land pool, reachable targets -- the same targets as rerank.py):

1. HYPOTHETICAL REASONING. A judgment's own facts retrieve at R@10 ~0.29-0.34; a client's story at
   ~0.15-0.18. The gap is vocabulary: courts reason in doctrine. The model drafts the reasoning
   section a judge might write (hypo_reasoning.v1; case names forbidden and stripped), and that
   draft is the query.

2. CITED-FOR INDEX. A case's own text says what it decided; the passages where LATER courts cite it
   say what it is used for. treatment.py's anchors locate each citation in the citing judgment; the
   passage around it becomes a document keyed to the cited case. Searching passages and summing the
   best three per cited case scores precedents by how courts invoke them. Time-respecting: for a query
   decided in year Y only passages from judgments decided before Y count, and passages from the query
   judgment itself are excluded -- they would hand the retriever its own answer.

Arms (all on the same LexGraph indexes, RRF fusion, top-50 for metrics):
  memo                narrative + issue memo -> full-text BM25 + dense (the current product)
  hyde                hypothetical reasoning alone
  memo+hyde           both, concatenated
  citedfor            cited-for index with the memo query
  citedfor_hyde       cited-for index with the hypothetical reasoning
  fused               RRF of full-text BM25, dense and cited-for (BM25 + dense), hyde query
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.authorities.precedent_retrieve import rrf
from src.authorities.retrieval import BM25Index
from src.llm import client
from product.issue_memo import CASE_NAME, OUT as MEMOS, memo_text
from product.pipeline import LexGraph
from product.treatment import locate

P = paths.ROOT / "product"
HYDE = P / "data" / "hyde.jsonl"
PASSAGES = P / "data" / "citedfor_passages.jsonl"
EXP = P / "experiments" / "court_search.json"
MODEL = "qwen3-235b-a22b-instruct-2507"
SEED = 573


def gen_hyde(qs, nar, memo):
    have = {}
    if HYDE.exists():
        have = {r["case_id"]: r for r in map(json.loads, open(HYDE))}
    todo = [c for c in qs if c not in have]

    def one(c):
        m = memo[c]
        user = (f"## CLIENT'S ACCOUNT\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}\n"
                f"Claims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        r = client.complete([{"role": "system", "content": client.load_prompt("hypo_reasoning.v1")},
                             {"role": "user", "content": user}], model=MODEL,
                            prompt_id="hypo_reasoning.v1", max_tokens=900)
        text = r.text.strip() if r.ok else ""
        names = CASE_NAME.findall(text)
        return {"case_id": c, "ok": r.ok and bool(text), "text": CASE_NAME.sub("", text),
                "case_names_stripped": names}
    with ThreadPoolExecutor(max_workers=24) as pool:
        for row in pool.map(one, todo):
            have[row["case_id"]] = row
    HYDE.write_text("".join(json.dumps(r) + "\n" for r in have.values()))
    return have


def build_passages(pool_ids):
    if PASSAGES.exists():
        return [json.loads(l) for l in open(PASSAGES)]
    texts = {}
    for fn, key in ((paths.INTERIM / "case_text.jsonl", "text"), (P / "data" / "extra_text.jsonl", "text")):
        for line in open(fn):
            r = json.loads(line)
            texts.setdefault(r["doc_id"], r[key])
    reg_year = {}
    rows = []
    for line in open("Data/processed/citations_classified.jsonl"):
        r = json.loads(line)
        if r.get("edge_type") != "case" or r.get("cited_doc_id") not in pool_ids:
            continue
        t = texts.get(r["citing_doc_id"])
        if not t or not r.get("cited_text"):
            continue
        p = locate(t, r["cited_text"])
        if p:
            rows.append({"cited": r["cited_doc_id"], "citing": r["citing_doc_id"],
                         "year": int(r.get("citing_year") or 0), "text": p})
    PASSAGES.write_text("".join(json.dumps(x) + "\n" for x in rows))
    return rows


def main() -> None:
    lg = LexGraph()
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    targets = {c: set(v) for c, v in d["targets"].items()}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl"))
           if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    qs = sorted(c for c in targets if c in nar and c in memo)

    hy = gen_hyde(qs, nar, memo)
    print(f"hypothetical reasoning: {sum(1 for c in qs if hy[c]['ok'])}/{len(qs)} written; "
          f"{sum(1 for c in qs if hy[c]['case_names_stripped'])} named a case (stripped)")

    pool_ids = set(lg.pool)
    psg = build_passages(pool_ids)
    print(f"cited-for passages: {len(psg):,} covering {len({p['cited'] for p in psg}):,} cases")
    pidx = BM25Index()
    pidx.build(lambda: ((str(i), p["year"], p["text"]) for i, p in enumerate(psg)), verbose=False)
    PV = client.embed([p["text"] for p in psg], batch_size=32, workers=24)
    PV = PV / (np.linalg.norm(PV, axis=1, keepdims=True) + 1e-9)
    pyear = np.array([p["year"] for p in psg])
    by_citing = defaultdict(set)
    for i, p in enumerate(psg):
        by_citing[p["citing"]].add(str(i))

    def citedfor(text, qvec, yq, me, k=200):
        """Score cited cases by their best three citing passages, BM25 and dense separately."""
        hits = pidx.search(text, 3000, before_year=yq - 1, exclude=by_citing.get(me, set()))
        agg = defaultdict(list)
        for pid, s in hits:
            c = psg[int(pid)]["cited"]
            if c != me and lg.years.get(c, 9999) < yq:
                agg[c].append(s)
        bm = sorted(agg, key=lambda c: -sum(sorted(agg[c], reverse=True)[:3]))[:k]
        s = PV @ qvec
        s[(pyear >= yq)] = -9
        for pid in by_citing.get(me, set()):
            s[int(pid)] = -9
        agg2 = defaultdict(list)
        for i in np.argsort(-s)[:3000]:
            c = psg[i]["cited"]
            if c != me and lg.years.get(c, 9999) < yq:
                agg2[c].append(float(s[i]))
        dn = sorted(agg2, key=lambda c: -sum(sorted(agg2[c], reverse=True)[:3]))[:k]
        return bm, dn

    def base(text, qvec, yq, me):
        bf = [x for x, _ in lg.bm_full.search(text, 200, before_year=yq - 1, exclude={me})]
        s = lg.D @ qvec
        s[lg.pyear >= yq] = -9
        if me in lg.pos:
            s[lg.pos[me]] = -9
        return bf, [lg.pool[i] for i in np.argsort(-s)[:200]]

    q_memo = {c: nar[c] + "\n\n" + memo_text(memo[c]) for c in qs}
    q_hyde = {c: hy[c]["text"] or q_memo[c] for c in qs}
    q_both = {c: q_memo[c] + "\n\n" + hy[c]["text"] for c in qs}
    E = {}
    for name, Qd in (("memo", q_memo), ("hyde", q_hyde), ("both", q_both)):
        V = client.embed([Qd[c] for c in qs], batch_size=32, workers=24)
        E[name] = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)

    per = defaultdict(list)
    cands = {}
    for i, c in enumerate(qs):
        yq, tg = reg[c]["year"], targets[c]
        bf_m, dn_m = base(q_memo[c], E["memo"][i], yq, c)
        bf_h, dn_h = base(q_hyde[c], E["hyde"][i], yq, c)
        bf_b, dn_b = base(q_both[c], E["both"][i], yq, c)
        cf_m = citedfor(q_memo[c], E["memo"][i], yq, c)
        cf_h = citedfor(q_hyde[c], E["hyde"][i], yq, c)
        arms = {"memo": rrf([bf_m, dn_m]), "hyde": rrf([bf_h, dn_h]), "memo+hyde": rrf([bf_b, dn_b]),
                "citedfor": rrf(list(cf_m)), "citedfor_hyde": rrf(list(cf_h)),
                "fused": rrf([bf_b, dn_b, cf_h[0], cf_h[1]])}
        cands[c] = {k: v[:50] for k, v in arms.items()}
        for k, ranked in arms.items():
            per[k + "_r10"].append(len(set(ranked[:10]) & tg) / len(tg))
            per[k + "_r50"].append(len(set(ranked[:50]) & tg) / len(tg))
    rng = np.random.default_rng(SEED)
    res = {"n": len(qs), "passages": len(psg)}
    base10 = np.array(per["memo_r10"])
    for k in ("memo", "hyde", "memo+hyde", "citedfor", "citedfor_hyde", "fused"):
        a = np.array(per[k + "_r10"])
        bs = [(a - base10)[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
        res[k] = {"r10": round(float(a.mean()), 4), "r50": round(float(np.mean(per[k + "_r50"])), 4),
                  "r10_vs_memo": round(float((a - base10).mean()), 4),
                  "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    (P / "data" / "candidates_court_search.json").write_text(json.dumps({"targets": {c: sorted(targets[c]) for c in qs},
                                                                          "candidates": cands}))
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
