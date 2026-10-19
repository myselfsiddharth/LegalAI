"""Does indexing all 26,688 SC judgments, instead of the 6,954 land cases, find more of what courts cite?

Same 93 held-out client narratives, same issue memos, same retrieval recipe (RRF of full-text BM25
and dense over the first 8,000 scrubbed characters), two pools:
  land   the 6,954-judgment land subset the product used until now
  all    every judgment in corpus_all.jsonl

Targets. A query's cited precedent counts as reachable if it is in the pool AND predates the query.
Cited cases are keyed by Indian Kanoon id; a corpus judgment has that id when build_corpus.py could
match its title. For the rest, the edge's `cited_text` (the citation as written) is matched to corpus
titles with brief.resolves -- both sides of the name must match, the judgment must predate the
query, and the match must be unique. Both target sets are reported: `land_targets` (what the old
evaluation could score) and `all_targets` (what the bigger pool makes reachable).

  stage 1 (default)  first-stage retrieval on both pools; writes candidates_all_top50.json
  --rerank           rerank the all-pool candidates with the case cards (card missing ones first:
                     product.case_cards --corpus-all --ids-file product/data/cards_needed.txt)
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.authorities.precedent_retrieve import rrf
from src.authorities.retrieval import BM25Index, scrub_citations
from src.llm import client
from product.brief import party_tokens, resolves
from product.issue_memo import OUT as MEMOS, memo_text

P = paths.ROOT / "product"
CORPUS = P / "data" / "corpus_all.jsonl"
CANDS = P / "data" / "candidates_all_top50.json"
EXP = P / "experiments" / "eval_all.json"
SEED = 573


def r_at(ranked, tgt, k):
    return len(set(ranked[:k]) & tgt) / len(tgt) if tgt else None


def boot(a, b):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(SEED)
    d = [(a - b)[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--dense", choices=("masked", "raw"), default="masked")
    args = ap.parse_args()

    docs = [json.loads(l) for l in open(CORPUS)]
    by_id = {d["doc_id"]: d for d in docs}
    by_ik = {d["ik_id"]: d["doc_id"] for d in docs if d.get("ik_id")}
    land = {json.loads(l)["doc_id"] for l in open(paths.INTERIM / "case_text.jsonl")}
    years = {d["doc_id"]: d["year"] for d in docs}
    titles = {d["doc_id"]: d["title"] for d in docs}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl"))
           if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(MEMOS)) if r["status"] == "ok"}
    qs = sorted(c for c in nar if c in memo and c in by_ik)

    # targets
    tok = {d: party_tokens(t) for d, t in titles.items()}
    land_t, all_t, via_name = {}, {}, 0
    for line in open("Data/processed/citations_classified.jsonl"):
        r = json.loads(line)
        q = r["citing_doc_id"]
        if r.get("edge_type") != "case" or q not in qs:
            continue
        yq = years[by_ik[q]]
        cid = r.get("cited_doc_id")
        d = by_ik.get(cid)
        if d is None and r.get("cited_text"):
            pt = party_tokens(r["cited_text"])
            hits = {x for x, tk in tok.items() if years[x] < yq and pt & tk and resolves(r["cited_text"], titles[x])}
            if len(hits) == 1:
                d = hits.pop()
                via_name += 1
        if d is None or years[d] >= yq:
            continue
        all_t.setdefault(q, set()).add(d)
        if d in land or (by_id[d].get("ik_id") in land):
            land_t.setdefault(q, set()).add(d)
    print(f"{len(qs)} queries; targets reachable: land pool {sum(len(v) for v in land_t.values())}, "
          f"all pool {sum(len(v) for v in all_t.values())} ({via_name} matched by citation name)")

    if args.rerank:
        return rerank(qs, all_t, land_t, titles, nar, memo)

    # indexes over the whole corpus; the land pool is a filter on the same indexes, so both pools
    # share one representation and differ only in what may be retrieved
    print("BM25 over all judgments...", flush=True)
    idx = BM25Index()
    idx.build(lambda: ((d["doc_id"], d["year"], scrub_citations(d["text"])) for d in docs), verbose=False)
    ids = [d["doc_id"] for d in docs]
    pos = {d: i for i, d in enumerate(ids)}
    # Dense representation: the facts-only masked text wherever it exists (land: masked_text.jsonl;
    # 14,168 others: corpus_wide.jsonl), the first 8,000 raw characters only as a fallback. A first run
    # used raw openings for everything and both the first stage and the rerank gain dropped -- raw
    # openings are mostly captions and headnotes. --dense raw reproduces that run.
    masked = {}
    if args.dense == "masked":
        for r in map(json.loads, open(paths.INTERIM / "masked_text.jsonl")):
            if r.get("masked_text"):
                masked[r["doc_id"]] = r["masked_text"]
        stem = {d["doc_id"][2:]: d["doc_id"] for d in docs if d["doc_id"].startswith("f:")}
        for r in map(json.loads, open(paths.INTERIM / "corpus_wide.jsonl")):
            did = stem.get(re.sub(r"_\d+$", "", r["doc_id"]))
            if did and r.get("masked_text"):
                masked[did] = r["masked_text"]
        def rep(d):
            m = masked.get(d["doc_id"]) or masked.get(d.get("ik_id") or "")
            return scrub_citations(m)[:8000] if m else scrub_citations(d["text"])[:8000]
    else:
        def rep(d):
            return scrub_citations(d["text"])[:8000]
    n_masked = sum(1 for d in docs if masked.get(d["doc_id"]) or masked.get(d.get("ik_id") or ""))
    print(f"dense over all judgments: masked text for {n_masked:,}/{len(docs):,}, raw opening otherwise",
          flush=True)
    D = client.embed([rep(d) for d in docs], batch_size=32, workers=24)
    ok = D.any(axis=1)
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    yr = np.array([years[d] for d in ids])
    island = np.array([(d in land) or (by_id[d].get("ik_id") in land) for d in ids])
    queries = [nar[c] + "\n\n" + memo_text(memo[c]) for c in qs]
    Q = client.embed(queries, batch_size=32, workers=24)
    Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)

    per = {f"{pool}_{t}": [] for pool in ("land", "all") for t in ("r10_land", "r50_land", "r10_all", "r50_all")}
    cands = {}
    for qi, c in enumerate(qs):
        me, yq = by_ik[c], years[by_ik[c]]
        bm = idx.search(queries[qi], 600, before_year=yq - 1, exclude={me})
        s = D @ Q[qi]
        s[(yr >= yq) | ~ok] = -9
        s[pos[me]] = -9
        dn_all = [ids[i] for i in np.argsort(-s)[:600]]
        for pool in ("land", "all"):
            keep = (lambda d: island[pos[d]]) if pool == "land" else (lambda d: True)
            ranked = rrf([[d for d, _ in bm if keep(d)][:200], [d for d in dn_all if keep(d)][:200]])
            if pool == "all":
                cands[c] = ranked[:50]
            for tname, tset in (("land", land_t.get(c, set())), ("all", all_t.get(c, set()))):
                per[f"{pool}_r10_{tname}"].append(r_at(ranked, tset, 10))
                per[f"{pool}_r50_{tname}"].append(r_at(ranked, tset, 50))

    res = {k: round(float(np.mean([x for x in v if x is not None])), 4) for k, v in per.items()}
    both = [i for i, c in enumerate(qs) if all_t.get(c)]
    res["all_minus_land_r10_on_all_targets"] = round(res["all_r10_all"] - res["land_r10_all"], 4)
    res["ci95"] = boot([per["all_r10_all"][i] for i in both], [per["land_r10_all"][i] for i in both])
    res["targets"] = {"land": sum(len(v) for v in land_t.values()), "all": sum(len(v) for v in all_t.values()),
                      "matched_by_name": via_name}
    CANDS.write_text(json.dumps({"candidates": cands, "targets_all": {c: sorted(v) for c, v in all_t.items()},
                                 "targets_land": {c: sorted(v) for c, v in land_t.items()}}))
    have = {json.loads(l)["doc_id"] for l in open(P / "data" / "case_cards.jsonl")}
    need = sorted({x for v in cands.values() for x in v} - have)
    (P / "data" / "cards_needed.txt").write_text("\n".join(need))
    res["dense"] = args.dense
    EXP.with_name(f"eval_all_{args.dense}.json").write_text(json.dumps(res, indent=1))
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(f"{len(need)} candidates need a case card -> product/data/cards_needed.txt")


def rerank(qs, all_t, land_t, titles, nar, memo) -> None:
    from product.rerank import score_batch
    d = json.loads(CANDS.read_text())
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(P / "data" / "case_cards.jsonl")) if r["status"] == "ok"}
    jobs = []
    for c in qs:
        m = memo[c]
        query = (f"## CLIENT'S SITUATION\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
                 f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        items = [(x, titles.get(x, x), cards.get(x)) for x in d["candidates"][c]]
        for i in range(0, len(items), 10):
            jobs.append((c, query, items[i:i + 10]))
    missing = sum(1 for c in qs for x in d["candidates"][c] if x not in cards)
    print(f"{len(jobs)} rerank calls; candidates without a card: {missing}")
    with ThreadPoolExecutor(max_workers=32) as pool:
        res = list(pool.map(lambda j: (j[0], score_batch(j[1], j[2], "qwen3-235b-a22b-instruct-2507")), jobs))
    sc = {}
    for c, s in res:
        sc.setdefault(c, {}).update(s)
    out = {}
    for tname, T in (("all", all_t), ("land", land_t)):
        first, rr = [], []
        for c in qs:
            if not T.get(c):
                continue
            lst = d["candidates"][c]
            ranked = sorted(lst, key=lambda x: (-sc.get(c, {}).get(x, 1), lst.index(x)))
            first.append(r_at(lst, T[c], 10))
            rr.append(r_at(ranked, T[c], 10))
        out[f"r10_first_{tname}_targets"] = round(float(np.mean(first)), 4)
        out[f"r10_reranked_{tname}_targets"] = round(float(np.mean(rr)), 4)
        out[f"rerank_gain_ci95_{tname}"] = boot(rr, first)
    (P / "data" / "rerank_scores_all.json").write_text(json.dumps(sc))
    prev = json.loads(EXP.read_text()) if EXP.exists() else {}
    prev["rerank"] = out
    EXP.write_text(json.dumps(prev, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
