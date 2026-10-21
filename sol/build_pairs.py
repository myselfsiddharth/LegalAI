"""Training pairs for a citation-trained cross-encoder reranker (runs locally; no GPU needed).

A court's own citations are the supervision: (facts of the citing case, card of a case it cited) is a
positive; cards of cases it did NOT cite, chosen to be hard (BM25 on the card text, decided before
the citing case), are negatives.

  query      the citing case's extracted facts (Data/interim/facts.jsonl), joined -- closer in register
             to a client's narrative than raw judgment text. Facts exist only for the 6,954 land
             cases; other citing judgments fall back to their opening 4,000 characters with case
             names and reporter citations masked (`query_kind` records which)
  document   the cited case's card (dispute / issues decided / holdings / provisions), the same
             representation the product reranks
  negatives  7 BM25-hard + 2 random per positive, all decided before the citing case

Leakage rules: the 93 test cases (client narratives) never appear as citing cases. Two training sets:
  pre2010    citing cases decided before 2010 -- evaluated on test cases from 2010 on (honest)
  all        every non-test citing case -- an upper bound, reported only as such

Writes sol/data/pairs_{pre2010,all}.jsonl, sol/data/cards.jsonl, sol/data/test.json.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

from src import paths
import re

from src.authorities.retrieval import BM25Index
from product.issue_memo import CASE_NAME

REPORTER = re.compile(r"\(?\b(19|20)\d\d\)?\s*\(?\d*\)?\s*(SCC|SCR|AIR|SCALE|JT|S\.C\.R\.|Supp)[^.;,]{0,40}", re.I)


def head_query(text: str) -> str:
    t = " ".join(text[:9000].split())
    t = REPORTER.sub(" ", CASE_NAME.sub(" ", t))
    return t[:4000]

ROOT = paths.ROOT
OUT = ROOT / "sol" / "data"
SEED = 573
CUT = 2010


def card_text(title: str, c: dict) -> str:
    # No title: a client narrative never names a case, so a title would only teach name matching.
    return (f"Dispute: {c['dispute']}\nIssues decided: {'; '.join(c['issues_decided'])}\n"
            f"Holdings: {'; '.join(c['holdings'])}\nProvisions: {'; '.join(c.get('provisions', []))}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(ROOT / "product" / "data" / "case_cards.jsonl"))
             if r["status"] == "ok"}
    years = {d: reg[d]["year"] for d in cards if d in reg}
    ctext = {d: card_text(reg[d]["title"] if d in reg else d, c) for d, c in cards.items()}
    facts = defaultdict(list)
    for f in map(json.loads, open(paths.INTERIM / "facts.jsonl")):
        facts[f["case_id"]].append(f["text"])
    test = json.loads((ROOT / "product" / "data" / "candidates_top50.json").read_text())
    test_ids = set(test["targets"])

    edges = defaultdict(set)
    cyear = {}
    for r in map(json.loads, open(ROOT / "Data" / "processed" / "citations_classified.jsonl")):
        if r.get("edge_type") != "case" or r.get("cited_doc_id") not in years:
            continue
        c = r["citing_doc_id"]
        if c in test_ids:
            continue
        y = int(r.get("citing_year") or 0)
        if not y or years[r["cited_doc_id"]] >= y:
            continue
        edges[c].add(r["cited_doc_id"])
        cyear[c] = y
    need = {c for c in edges if c not in facts}
    heads = {}
    for line in open(ROOT / "product" / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        k = r.get("ik_id") or r["doc_id"]
        for key in {k, r["doc_id"]}:
            if key in need and key not in heads:
                heads[key] = head_query(r["text"])
    edges = {c: v for c, v in edges.items() if c in facts or c in heads}
    print(f"citing cases {len(edges):,} ({sum(1 for c in edges if c in facts):,} with facts), "
          f"edges {sum(map(len, edges.values())):,}")

    idx = BM25Index()
    idx.build(lambda: ((d, years[d], ctext[d]) for d in years), verbose=False)
    pool = sorted(years)
    # Capability control: 10% of citing cases (by hash) never train. Each gets a BM25 top-50 card list,
    # so the trained model can be read on IN-DISTRIBUTION queries. If it beats BM25 there but not on
    # client narratives, the failure is transfer, not training.
    import hashlib
    held = {c for c in edges if int(hashlib.md5(c.encode()).hexdigest(), 16) % 10 == 0}
    heldout = {}
    rows = []
    for c in sorted(edges):
        if c in held:
            q = " ".join(facts[c])[:4000] if c in facts else heads[c]
            lst = [d for d, _ in idx.search(q, 50, before_year=cyear[c] - 1, exclude={c})]
            if edges[c] & set(lst):
                heldout[c] = {"year": cyear[c], "query": q, "query_kind": "facts" if c in facts else "head",
                              "candidates": lst, "targets": sorted(edges[c])}
            continue
        q = " ".join(facts[c])[:4000] if c in facts else heads[c]
        pos = edges[c]
        hard = [d for d, _ in idx.search(q, 200, before_year=cyear[c] - 1, exclude={c}) if d not in pos]
        older = [d for d in pool if years[d] < cyear[c] and d not in pos and d != c]
        for p in sorted(pos):
            neg = hard[:7] if len(hard) >= 7 else hard
            hard = hard[7:] + hard[:7]          # rotate so each positive gets different hard negatives
            neg = neg + rng.sample(older, min(2, len(older)))
            rows.append({"citing": c, "year": cyear[c], "query_kind": "facts" if c in facts else "head", "query": q, "pos": p, "neg": neg})
    for name, keep in (("pre2010", lambda r: r["year"] < CUT), ("all", lambda r: True)):
        sel = [r for r in rows if keep(r)]
        with open(OUT / f"pairs_{name}.jsonl", "w") as f:
            for r in sel:
                f.write(json.dumps(r) + "\n")
        print(f"{name}: {len(sel):,} positives, {len({r['citing'] for r in sel}):,} citing cases")
    (OUT / "heldout.json").write_text(json.dumps(heldout))
    print(f"heldout control: {len(held)} citing cases withheld, {len(heldout)} with a target in BM25 top-50")
    with open(OUT / "cards.jsonl", "w") as f:
        for d, t in ctext.items():
            f.write(json.dumps({"doc_id": d, "text": t}) + "\n")

    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(ROOT / "product" / "data" / "client_narratives.jsonl"))
           if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(ROOT / "product" / "data" / "issue_memos.jsonl"))
            if r["status"] == "ok"}
    base = json.loads((ROOT / "product" / "data" / "rerank_scores.json").read_text())
    qs = {}
    for c in sorted(test_ids):
        if c not in nar or c not in memo:
            continue
        m = memo[c]
        qs[c] = {"year": reg[c]["year"], "candidates": test["candidates"][c]["memo"], "targets": sorted(test["targets"][c]),
                 "query": nar[c] + "\nIssues: " + "; ".join(m["issues"]) + "\nDoctrines: " + "; ".join(m["doctrines"]),
                 "llm_scores": base.get(c, {})}
    (OUT / "test.json").write_text(json.dumps(qs))
    print(f"test queries {len(qs)} ({sum(1 for v in qs.values() if v['year'] >= CUT)} from {CUT} on)")


if __name__ == "__main__":
    main()
