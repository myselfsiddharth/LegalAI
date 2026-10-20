"""Proposition-level certification: does each cited case stand for what the brief says it does?

Certifying that a case EXISTS (brief.py) stops fabricated citations. The subtler failure -- and the one
that gets lawyers sanctioned -- is a real case cited for something it does not hold. Here every
(precedent, proposition) pair in a brief is checked against the judgment itself.

Evidence per pair: the judgment is cut into ~900-character passages and the four that best match the
proposition (BM25 within that one judgment) are shown, plus up to two passages in which later courts
cite it (citedfor_passages.jsonl). A verifier from a DIFFERENT model family than the brief writer
(glm-5-3 vs qwen3) returns SUPPORTED / PARTIAL / NOT_SUPPORTED / UNCLEAR, and a SUPPORTED or PARTIAL
verdict counts only if its quote occurs verbatim in the evidence shown (normalised). Otherwise it is
recorded as `quote_failed` -- never as support.

Two arms on the same 92 held-out client narratives:
  grounded     brief.v2 cites only the reranked precedents P1..P8, each with its proposition
  closed       brief_closed.v2 cites from memory; only names that resolve to exactly one real SC
               judgment (closed_book_check's matcher, all 26,638) can be checked -- the rest are
               counted as unresolvable, which is the fabrication result already reported

  --briefs-only   regenerate the v2 briefs and stop (no verification)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, field_validator

from src import paths
from src.authorities.retrieval import tokenize
from src.llm import client
from product.brief import norm, party_tokens, resolves

P = paths.ROOT / "product"
OUT_BRIEFS = P / "data" / "briefs_v2.jsonl"
OUT_CHECKS = P / "data" / "proposition_checks.jsonl"
EXP = P / "experiments" / "proposition_check.json"
WRITER = "qwen3-235b-a22b-instruct-2507"
VERIFIER = "glm-5-3"


class Cite(BaseModel):
    id: str = ""
    name: str = ""
    proposition: str


class Issue(BaseModel):
    issue: str
    client_argument: str
    opponent_argument: str
    precedents: list[Cite]
    provisions: list[str] = []
    facts: list[str] = []
    assessment: str = ""

    @field_validator("provisions", "facts", mode="before")
    @classmethod
    def _l(cls, v):
        return [v] if isinstance(v, str) else (v or [])


class Brief(BaseModel):
    issues: list[Issue]
    gaps: list[str] = []

    @field_validator("gaps", mode="before")
    @classmethod
    def _l(cls, v):
        return [v] if isinstance(v, str) else (v or [])


class Verdict(BaseModel):
    verdict: str
    passage: int = 0
    quote: str = ""


def passages(text: str, size: int = 900) -> list[str]:
    flat = " ".join(text.split())
    return [flat[i:i + size] for i in range(0, len(flat), size - 150)]


def best_passages(text: str, query: str, k: int = 4) -> list[str]:
    ps = passages(text)
    toks = [tokenize(p) for p in ps]
    N = len(ps)
    df = Counter(t for ts in toks for t in set(ts))
    q = set(tokenize(query))
    avg = sum(len(t) for t in toks) / max(1, N)

    def bm25(ts):
        tf = Counter(ts)
        return sum(math.log(1 + (N - df[t] + .5) / (df[t] + .5)) * tf[t] * 2.5 /
                   (tf[t] + 1.5 * (.25 + .75 * len(ts) / avg)) for t in q if t in tf)
    order = sorted(range(N), key=lambda i: -bm25(toks[i]))[:k]
    return [ps[i] for i in sorted(order)]


def verify_pair(proposition: str, title: str, text: str, extra: list[str] | None = None,
                model: str = VERIFIER) -> dict:
    """Check one (judgment, proposition). Returns verdict, quote and `certified`: SUPPORTED / PARTIAL
    only with a verbatim quote from the evidence shown, else quote_failed / NOT_SUPPORTED / UNCLEAR /
    no_answer. Shared by the evaluation and the live product."""
    ev = best_passages(text, proposition) + [e[:900] for e in (extra or [])][:2]
    body = (f"PROPOSITION: {proposition}\n\nJUDGMENT: {title}\n\n"
            + "\n\n".join(f"[{i}] {e}" for i, e in enumerate(ev, 1)))
    res = client.complete([{"role": "system", "content": client.load_prompt("prop_verify.v1")},
                           {"role": "user", "content": body}], model=model, json_schema=Verdict,
                          prompt_id="prop_verify.v1", max_tokens=600)
    if not res.ok or res.parsed is None:
        return {"certified": "no_answer" if not res.ok else "unparsed", "quote": ""}
    v = res.parsed
    verdict = v.verdict.strip().upper()
    if verdict in ("SUPPORTED", "PARTIAL") and not (len(norm(v.quote)) > 40 and any(norm(v.quote) in norm(e) for e in ev)):
        return {"verdict": verdict, "certified": "quote_failed", "quote": v.quote}
    return {"verdict": verdict, "certified": verdict, "quote": v.quote}


def write_briefs(arms):
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(P / "data" / "issue_memos.jsonl")) if r["status"] == "ok"}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(P / "data" / "case_cards.jsonl")) if r["status"] == "ok"}
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    sc = json.loads((P / "data" / "rerank_scores.json").read_text())
    stat = json.loads((P / "data" / "statute_predictions.json").read_text())
    cases = sorted(c for c in d["candidates"] if c in nar and c in memo and c in stat)

    def one(c, arm):
        m = memo[c]
        head = (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}\n"
                f"Claims: {'; '.join(m['claims'])}")
        lst = d["candidates"][c]["memo"]
        top = sorted(lst, key=lambda x: (-sc.get(c, {}).get(x, 1), lst.index(x)))[:8]
        if arm == "grounded":
            prec = "\n\n".join(f"P{i}. {reg[x]['title']}\n   Decided: {'; '.join(cards[x]['issues_decided'])}\n"
                               f"   Holdings: {'; '.join(cards[x]['holdings'])}" for i, x in enumerate(top, 1) if x in cards)
            body, pid = head + f"\n\n## PRECEDENTS\n\n{prec}\n\n## PROVISIONS\n\n" + ", ".join(stat[c][:10]), "brief.v2"
        else:
            body, pid = head, "brief_closed.v2"
        r = client.complete([{"role": "system", "content": client.load_prompt(pid)}, {"role": "user", "content": body}],
                            model=WRITER, json_schema=Brief, prompt_id=pid, max_tokens=3000)
        if not r.ok or r.parsed is None:
            return {"case_id": c, "arm": arm, "status": "failed"}
        return {"case_id": c, "arm": arm, "status": "ok", "top": top, "brief": r.parsed.model_dump()}
    jobs = [(c, a) for c in cases for a in arms]
    with ThreadPoolExecutor(max_workers=24) as pool:
        rows = list(pool.map(lambda j: one(*j), jobs))
    OUT_BRIEFS.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"briefs: {Counter((r['arm'], r['status']) for r in rows)}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--briefs-only", action="store_true")
    ap.add_argument("--reuse-briefs", action="store_true")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(OUT_BRIEFS)] if args.reuse_briefs and OUT_BRIEFS.exists() \
        else write_briefs(["grounded", "closed"])
    if args.briefs_only:
        return

    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    # closed-book names -> one real judgment, over the whole SC corpus (titles + texts)
    need_names = [(r["case_id"], cite["name"]) for r in rows if r["arm"] == "closed" and r["status"] == "ok"
                  for iss in r["brief"]["issues"] for cite in iss["precedents"] if cite.get("name")]
    print(f"loading corpus titles for {len(need_names)} closed-book citations...", flush=True)
    corpus_meta = []
    for line in open(P / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        corpus_meta.append((r["doc_id"], r.get("ik_id"), r["title"], party_tokens(r["title"])))
    resolved = {}
    for c, name in set(need_names):
        pt = party_tokens(name)
        hits = {(did, ik) for did, ik, t, tk in corpus_meta if pt & tk and resolves(name, t)}
        stems = {re.sub(r"\s+on \d.*$", "", t) for did, ik, t, tk in corpus_meta if (did, ik) in hits}
        if hits and len(stems) == 1:
            resolved[(c, name)] = sorted(hits)[0]
    want = {ik or did for (did, ik) in resolved.values()} | {x for r in rows if r["arm"] == "grounded" and r["status"] == "ok" for x in r["top"]}
    texts = {}
    for line in open(paths.INTERIM / "case_text.jsonl"):
        r = json.loads(line)
        if r["doc_id"] in want:
            texts[r["doc_id"]] = r["text"]
    for line in open(P / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        k = r.get("ik_id") or r["doc_id"]
        if k in want and k not in texts:
            texts[k] = r["text"]
    later = defaultdict(list)
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        later[p["cited"]].append(p)

    jobs = []
    for r in rows:
        if r["status"] != "ok":
            continue
        for ii, iss in enumerate(r["brief"]["issues"]):
            for cite in iss["precedents"]:
                prop = cite["proposition"]
                if r["arm"] == "grounded":
                    mt = re.fullmatch(r"\s*P(\d+)\s*", cite.get("id", ""))
                    doc = r["top"][int(mt.group(1)) - 1] if mt and 1 <= int(mt.group(1)) <= len(r["top"]) else None
                    label = cite.get("id")
                else:
                    hit = resolved.get((r["case_id"], cite.get("name", "")))
                    doc = (hit[1] or hit[0]) if hit else None
                    label = cite.get("name")
                jobs.append({"case_id": r["case_id"], "arm": r["arm"], "issue": ii, "label": label,
                             "doc": doc, "proposition": prop})

    def verify(j):
        if not j["doc"]:
            return {**j, "status": "unresolved" if j["arm"] == "closed" else "bad_id"}
        text = texts.get(j["doc"])
        if not text:
            return {**j, "status": "no_text"}
        yq = reg[j["case_id"]]["year"]
        ev = best_passages(text, j["proposition"])
        ev += [p["text"][:900] for p in later.get(j["doc"], []) if p["year"] and p["year"] < yq and p["citing"] != j["case_id"]][:2]
        body = (f"PROPOSITION: {j['proposition']}\n\nJUDGMENT: {reg.get(j['doc'], {}).get('title', j['doc'])}\n\n"
                + "\n\n".join(f"[{i}] {e}" for i, e in enumerate(ev, 1)))
        res = client.complete([{"role": "system", "content": client.load_prompt("prop_verify.v1")},
                               {"role": "user", "content": body}], model=VERIFIER, json_schema=Verdict,
                              prompt_id="prop_verify.v1", max_tokens=600)
        if not res.ok or res.parsed is None:
            return {**j, "status": "no_answer" if not res.ok else "unparsed"}
        v = res.parsed
        verdict = v.verdict.strip().upper()
        if verdict in ("SUPPORTED", "PARTIAL"):
            ok = len(norm(v.quote)) > 40 and any(norm(v.quote) in norm(e) for e in ev)
            if not ok:
                return {**j, "status": "ok", "verdict": verdict, "certified": "quote_failed", "quote": v.quote}
        return {**j, "status": "ok", "verdict": verdict, "quote": v.quote,
                "certified": verdict if verdict in ("SUPPORTED", "PARTIAL") else verdict}
    print(f"verifying {len(jobs)} (precedent, proposition) pairs with {VERIFIER}...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as pool:
        out = list(pool.map(verify, jobs))
    OUT_CHECKS.write_text("".join(json.dumps(o) + "\n" for o in out))

    res = {}
    for arm in ("grounded", "closed"):
        a = [o for o in out if o["arm"] == arm]
        c = Counter(o.get("certified") or o["status"] for o in a)
        checked = [o for o in a if o["status"] == "ok"]
        res[arm] = {"pairs": len(a), "outcomes": dict(c), "checked": len(checked),
                    "supported_share_of_checked": round(sum(1 for o in checked if o.get("certified") == "SUPPORTED") / max(1, len(checked)), 4),
                    "supported_or_partial_of_checked": round(sum(1 for o in checked if o.get("certified") in ("SUPPORTED", "PARTIAL")) / max(1, len(checked)), 4),
                    "not_supported_of_checked": round(sum(1 for o in checked if o.get("certified") == "NOT_SUPPORTED") / max(1, len(checked)), 4),
                    "supported_share_of_all_cited": round(sum(1 for o in a if o.get("certified") == "SUPPORTED") / max(1, len(a)), 4)}
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
