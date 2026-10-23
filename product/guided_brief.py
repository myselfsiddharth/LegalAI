"""Verification-guided briefs: verify first, then write.

brief.v2 writes the brief and then checks each citation; whatever fails is flagged after the fact, so
the lawyer receives a brief with refused citations in it (17% of grounded citations were not certified
as SUPPORTED). Here the order is inverted:

  1. PLAN     prop_plan.v1 decides the propositions the brief must establish -- including the ones the
              opponent will rely on -- and, for each, up to three candidate precedents from the
              reranked list with the specific holding each would be cited for
  2. VERIFY   every (precedent, holding) goes through the proposition verifier (verifier_v2) against
              the judgment's own text; only certified holdings survive, with the court's words
  3. WRITE    brief.v3 sees only the surviving authorities (A1, A2, ...), each locked to its verified
              holding; propositions left without authority are shown as UNSUPPORTED and must surface
              as gaps, not as settled law

The holding attached to a citation in the final brief is the verified text, set in code -- the writer
cannot reword it. So every citation is certified by construction, and the questions worth measuring
are what that costs and buys:

  - certified authorities per brief, against brief.v2 citations re-checked by the SAME verifier
  - propositions left without any verified authority (gaps surfaced to the lawyer)
  - share of cited authorities the court itself cited (court-cited precision)

Held-out client narratives, same candidate lists and rerank scores as brief.v2. Candidates: the top
12 reranked (brief.v2 saw 8), because verification discards some and the planner needs alternatives.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, field_validator

from src import paths
from src.llm import client
from product.brief import norm
from product.verifier_v2 import ACCEPT, display_evidence, evidence, load_texts, verify_pair_v2

P = paths.ROOT / "product"
OUT = P / "data" / "guided_briefs.jsonl"
RECHECK = P / "data" / "briefs_v2_recheck_v2.jsonl"
EXP = P / "experiments" / "guided_brief.json"
WRITER = "qwen3-235b-a22b-instruct-2507"   # planner, and the writer every evaluation here was run with
# The live product's writer since 2026-10-22: 20 s against 68 s, level with qwen3-235b on blind pairwise
# preference and fewer faithfulness errors (2.5 against 12.5 over 12 pairs; glm-5-3 judge, both orders --
# product/experiments/writer_judge.json). qwen3-30b, faster still, lost 12 of 12.
LIVE_WRITER_FAST = "gemma4-31b-it"
# The live planner since 2026-10-23: deepseek-v4-1-flash + prop_plan.v1. Same fixed writer, its plans give
# briefs that beat qwen3-235b's 15-2-7 with fewer faithfulness errors (5 against 8.5); per brief, useful
# and on-point authorities are within noise of qwen3-235b's (product/experiments/planner_quality.json).
# Showing the planner judgment passages (prop_plan.v3) did not help either model. qwen3-235b is the fallback.
LIVE_PLANNER = {"model": "deepseek-v4-1-flash", "max_tokens": 16000, "deadline_s": 1500, "attempts": 2,
                "fallback": {"model": WRITER}}
# Since 2026-10-22 (later): quality only. deepseek-v4-1-flash + brief.v6 (brief.v5 plus provisions) beat
# the reference 19-0 with 0 faithfulness errors against 40.5, and gemma4 + brief.v5 19-0 head to head
# (product/experiments/writer_quality.json, writer_h2h.json). It reasons for ~7 minutes and needed a
# 32,000-token budget (14 of 33 calls hit 16,000 and were truncated); gemma4 is the fallback.
# Two attempts, then the fallback: on 2026-10-23 its 10-minute generations failed for hours with connection
# errors and 500 pages while short calls still answered.
LIVE_WRITER = {"model": "deepseek-v4-1-flash", "prompt": "brief.v6", "max_tokens": 32000, "deadline_s": 1500,
               "attempts": 2, "fallback": {"model": LIVE_WRITER_FAST, "prompt": "brief.v6"}}
TOP = 12


class Cand(BaseModel):
    id: str
    holding: str


class Prop(BaseModel):
    proposition: str
    side: str = "client"
    candidates: list[Cand] = []


class Core(BaseModel):
    holding: str


def too_compound(h: str, max_words: int = 25) -> bool:
    return len(h.split()) > max_words or ";" in h


def holding_core(holding: str, proposition: str) -> str:
    """One narrow call per over-long holding: the planner ignored a 30-word limit stated in its own
    prompt (prop_plan.v2: 28.7 words per holding vs 29.2 for v1), so the limit is enforced here, by a
    task that does nothing else, and checked mechanically. A rewrite that is still compound, or adds
    words, is discarded and the original kept."""
    r = client.complete([{"role": "system", "content": client.load_prompt("holding_core.v1")},
                         {"role": "user", "content": f"PROPOSITION: {proposition}\n\nHOLDING: {holding}"}],
                        model=WRITER, json_schema=Core, prompt_id="holding_core.v1", max_tokens=300)
    if not r.ok or r.parsed is None:
        return holding
    h = r.parsed.holding.strip()
    return h if h and not too_compound(h) and len(h.split()) < len(holding.split()) else holding


class Plan(BaseModel):
    propositions: list[Prop]


class Ref(BaseModel):
    id: str


class IssueV3(BaseModel):
    issue: str
    client_argument: str
    opponent_argument: str
    precedents: list[Ref] = []
    provisions: list[str] = []
    facts: list[str] = []
    assessment: str = ""

    @field_validator("facts", "provisions", mode="before")
    @classmethod
    def _l(cls, v):
        return [v] if isinstance(v, str) else (v or [])

    @field_validator("precedents", mode="before")
    @classmethod
    def _p(cls, v):
        return [{"id": x} if isinstance(x, str) else x for x in (v or [])]


class BriefV3(BaseModel):
    issues: list[IssueV3]
    gaps: list[str] = []

    @field_validator("gaps", mode="before")
    @classmethod
    def _l(cls, v):
        return [v] if isinstance(v, str) else (v or [])


def setup():
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    nar = {r["case_id"]: r["narrative"] for r in map(json.loads, open(P / "data" / "client_narratives.jsonl")) if r["status"] == "ok"}
    memo = {r["case_id"]: r["memo"] for r in map(json.loads, open(P / "data" / "issue_memos.jsonl")) if r["status"] == "ok"}
    cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(P / "data" / "case_cards.jsonl")) if r["status"] == "ok"}
    d = json.loads((P / "data" / "candidates_top50.json").read_text())
    sc = json.loads((P / "data" / "rerank_scores.json").read_text())
    later = defaultdict(list)
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        later[p["cited"]].append(p)
    return reg, nar, memo, cards, d, sc, later


def later_for(later, doc, case_id, yq):
    return [p["text"] for p in later.get(doc, []) if p["year"] and p["year"] < yq and p["citing"] != case_id]


def display_cited(pairs: list[tuple[str, str, dict]], show, workers: int = 16) -> dict:
    """B9 display for (doc, holding, certification) triples, deduplicated, all at once.
    show(doc, holding, cert) -> verifier_v2.display_evidence's output. Returns {(doc, holding): display}."""
    todo = list({(d, h): (d, h, c) for d, h, c in pairs}.values())
    if not todo:
        return {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as pool:
        got = list(pool.map(lambda t: show(*t), todo))
    return {(d, h): g for (d, h, _), g in zip(todo, got)}


def writer_body(head: str, props_out: list[dict], auth: list[dict], provisions: list[str] | None = None) -> str:
    """What the writer sees: each proposition with its surviving authorities (A-ids, verified holding,
    the Court's words), or marked UNSUPPORTED."""
    blocks = []
    for pi, pr in enumerate(props_out):
        a = [x for x in auth if x["prop"] == pi]
        if a:
            blocks.append(f"PROPOSITION ({pr['side']}): {pr['proposition']}\n" + "\n".join(
                f"  {x['id']}. {x['title']}\n     Verified holding: {x['holding']}\n     Court's words: " + " / ".join(f'\"{q}\"' for q in x.get("quotes") or [x['quote']])
                for x in a))
        else:
            blocks.append(f"UNSUPPORTED PROPOSITION ({pr['side']}): {pr['proposition']}")
    body = head + "\n\n## VERIFIED AUTHORITIES\n\n" + "\n\n".join(blocks)
    if provisions is not None:
        body += "\n\n## PROVISIONS\n\n" + ", ".join(provisions)
    return body


def plan_verify_write(head: str, items: list[tuple[str, str, dict]], verify, provisions: list[str] | None = None,
                      log=lambda m: None, plan_prompt: str = "prop_plan.v1", workers: int = 16,
                      atomize: bool = False, show=None, defer_display: bool = False, concurrent: bool = True,
                      writer: str | dict = WRITER, planner: str | dict = WRITER) -> dict:
    """The shared core, used by the evaluation (guided) and the live product (pipeline._brief).

    items: (doc_id, title, card) in rank order, shown to the planner as P1..Pn.
    verify(doc_id, holding) -> dict with `certified` and `quote` (verifier_v2.verify_pair_v2).
    provisions: predicted provision labels the brief may cite (live product); None in the evaluation,
    whose prompts are therefore unchanged by the product's use of this function.
    show: None -> verify already includes the B9 display (the inline order, as evaluated through
    2026-10-21). Otherwise verify certifies only, the brief is written from the certifying quotes, and
    show(doc, holding, cert) runs afterwards for the authorities the brief actually CITES -- every
    holding's display chain (quote check, re-pick, check) used to sit between verification and writing.
    concurrent (with show): start the display for EVERY certified holding when the writer starts, instead
    of for the cited ones after it returns -- the writer gets only the certifying quote either way, so
    the two are independent; costs the display of uncited survivors, saves waiting for the writer.
    defer_display: with show, return before the display finishes; the caller collects it
    (`display_futures` when concurrent, else runs it itself -- pipeline.show_evidence)."""
    clock = {}
    t0 = time.time()
    # an item may carry a 4th element: text from the judgment itself (prop_plan.v3), shown under the card
    plist = "\n\n".join(f"P{i}. {it[1]}\n   Decided: {'; '.join(it[2]['issues_decided'])}\n"
                        f"   Holdings: {'; '.join(it[2]['holdings'])}" + (f"\n   From the judgment: {it[3]}" if len(it) > 3 and it[3] else "")
                        for i, it in enumerate(items, 1))
    # planner: a model name or a spec {"model", "max_tokens", "deadline_s", "attempts", "fallback": spec}
    pspec, planned_by = (planner if isinstance(planner, dict) else {"model": planner}), None
    while pspec and planned_by is None:
        r = client.complete([{"role": "system", "content": client.load_prompt(plan_prompt)},
                             {"role": "user", "content": head + f"\n\n## PRECEDENTS\n\n{plist}"}],
                            model=pspec["model"], json_schema=Plan, prompt_id=plan_prompt,
                            max_tokens=pspec.get("max_tokens", 3000), deadline_s=pspec.get("deadline_s"),
                            attempts=pspec.get("attempts"))
        if r.ok and r.parsed is not None:
            planned_by = f"{pspec['model']} + {plan_prompt}"
        else:
            log(f"planner {pspec['model']} gave no plan; {'falling back' if pspec.get('fallback') else 'giving up'}")
            pspec = pspec.get("fallback")
    if planned_by is None:
        return {"status": "plan_failed"}
    clock["plan"] = time.time() - t0
    log(f"plan ok, {sum(len(p.candidates[:3]) for p in r.parsed.propositions)} holdings to verify")
    checks = []
    for pi, pr in enumerate(r.parsed.propositions):
        for ca in pr.candidates[:3]:
            mt = re.fullmatch(r"\s*P(\d+)\s*", ca.id)
            if not mt or not 1 <= int(mt.group(1)) <= len(items):
                checks.append({"prop": pi, "id": ca.id, "holding": ca.holding, "certified": "bad_id"})
                continue
            checks.append({"prop": pi, "id": ca.id.strip(), "doc": items[int(mt.group(1)) - 1][0], "holding": ca.holding})

    def ver(ch):
        if "doc" not in ch:
            return ch
        if atomize and too_compound(ch["holding"]):
            core = holding_core(ch["holding"], r.parsed.propositions[ch["prop"]].proposition)
            if core != ch["holding"]:
                ch = {**ch, "holding_planned": ch["holding"], "holding": core}
        v = verify(ch["doc"], ch["holding"])
        return {**ch, "certified": v["certified"], "quote": v.get("quote", ""),
                "quotes": v.get("quotes", [v.get("quote", "")]), "missing": v.get("missing", ""),
                "quote_coverage": v.get("quote_coverage"), "first_coverage": v.get("first_coverage", v.get("quote_coverage"))}
    # every holding's chain (certify, rescue, quote check, re-pick) runs at once: with 6 workers a brief of
    # ~11 holdings took two to three rounds of a four-call chain
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(checks)))) as pool:
        checks = list(pool.map(ver, checks))
    clock["verify"] = time.time() - t0

    # verified authorities, one per (proposition, doc); a doc may serve two propositions
    title = {it[0]: it[1] for it in items}
    auth, props_out = [], []
    for pi, pr in enumerate(r.parsed.propositions):
        ok = [ch for ch in checks if ch["prop"] == pi and ch["certified"] in ACCEPT]
        ids = []
        for ch in ok:
            aid = f"A{len(auth) + 1}"
            auth.append({"id": aid, "pid": ch["id"], "doc": ch["doc"], "title": title[ch["doc"]], "holding": ch["holding"],
                         "quote": ch["quote"], "quotes": ch.get("quotes", [ch["quote"]]),
                         "missing": ch.get("missing", ""), "certified": ch["certified"], "prop": pi})
            ids.append(aid)
        props_out.append({"proposition": pr.proposition, "side": pr.side, "authorities": ids})
    body = writer_body(head, props_out, auth, provisions)
    # writer: a model name (the prompt follows `provisions`: brief.v3 without, brief.v4 with), or a spec
    # {"model", "prompt", "max_tokens", "deadline_s", "fallback": spec} -- the live writer (LIVE_WRITER)
    spec = writer if isinstance(writer, dict) else {"model": writer, "prompt": "brief.v3" if provisions is None else "brief.v4"}
    t0 = time.time()
    futs = {}
    if show is not None and concurrent:
        todo = {(a["doc"], a["holding"]): (a["doc"], a["holding"], {"certified": a["certified"], "quote": a["quote"]})
                for a in auth}
        dpool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(todo) or 1)))
        futs = {k: dpool.submit(show, *v) for k, v in todo.items()}
        dpool.shutdown(wait=False)
    used = None
    while spec and used is None:
        w = client.complete([{"role": "system", "content": client.load_prompt(spec["prompt"])},
                             {"role": "user", "content": body}],
                            model=spec["model"], json_schema=BriefV3, prompt_id=spec["prompt"],
                            max_tokens=spec.get("max_tokens", 3000), deadline_s=spec.get("deadline_s"),
                            attempts=spec.get("attempts"))
        if w.ok and w.parsed is not None:
            used = f"{spec['model']} + {spec['prompt']}"
        else:
            log(f"writer {spec['model']} gave no brief; {'falling back' if spec.get('fallback') else 'giving up'}")
            spec = spec.get("fallback")
    clock["write"] = time.time() - t0
    if used is None:
        return {"status": "write_failed", "propositions": props_out, "checks": checks, "authorities": auth}
    b = w.parsed.model_dump()
    b["written_by"] = used
    b["planned_by"] = planned_by
    log(f"brief written, {len(auth)} verified authorities")
    byid = {x["id"]: x for x in auth}
    pending = show is not None
    if show is not None and not defer_display:
        t1 = time.time()
        if concurrent:
            got = {k: f.result() for k, f in futs.items()}
        else:
            cited = [byid[p["id"]] for iss in b["issues"] for p in iss["precedents"] if p["id"] in byid]
            got = display_cited([(a["doc"], a["holding"], {"certified": a["certified"], "quote": a["quote"]})
                                 for a in cited], show, workers)
        for a in auth:
            g = got.get((a["doc"], a["holding"]))
            if g:
                a.update(quotes=g["quotes"], missing=g.get("missing", ""), quote_coverage=g.get("quote_coverage"),
                         first_coverage=g.get("first_coverage", g.get("quote_coverage")))
        for ch in checks:
            g = got.get((ch.get("doc"), ch["holding"]))
            if g:
                ch.update(quotes=g["quotes"], missing=g.get("missing", ""), quote_coverage=g.get("quote_coverage"),
                          first_coverage=g.get("first_coverage", g.get("quote_coverage")))
        clock["display"] = time.time() - (t0 if concurrent else t1)     # concurrent: from the writer's start
        clock["display_wait"] = time.time() - t1                          # time added after the brief was ready
        pending = False
        log(f"display done for {len(got)} holdings of {len(auth)} authorities")
    for iss in b["issues"]:
        iss["precedents"] = [{"id": p["id"], "certified": p["id"] in byid,
                              **({k: byid[p["id"]].get(k, "") for k in ("pid", "doc", "title", "holding", "quote", "quotes", "missing")}
                                 if p["id"] in byid else {}),
                              **({"verdict": byid[p["id"]]["certified"]} if p["id"] in byid else {})}
                             for p in iss["precedents"]]
    return {"status": "ok", "propositions": props_out, "checks": checks, "authorities": auth, "brief": b,
            "display_pending": pending and defer_display, "clock_s": {k: round(v, 1) for k, v in clock.items()},
            **({"display_futures": futs} if pending and defer_display and futs else {})}


def guided(c, reg, nar, memo, cards, d, sc, later, texts, plan_prompt="prop_plan.v1", workers=6, atomize=False,
           display="inline"):
    m = memo[c]
    lst = d["candidates"][c]["memo"]
    top = [x for x in sorted(lst, key=lambda x: (-sc.get(c, {}).get(x, 1), lst.index(x))) if x in cards][:TOP]
    head = (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}\n"
            f"Claims: {'; '.join(m['claims'])}")
    yq = reg[c]["year"]

    def verify(doc, holding):
        t = texts.get(doc)
        if not t:
            return {"certified": "no_text", "quote": ""}
        return verify_pair_v2(holding, reg[doc]["title"], t, later_for(later, doc, c, yq), display=display == "inline")

    def show(doc, holding, cert):
        return display_evidence(cert, holding, reg[doc]["title"], *evidence(texts[doc], holding, later_for(later, doc, c, yq)))
    out = plan_verify_write(head, [(x, reg[x]["title"], cards[x]) for x in top], verify,
                            log=lambda msg: print(f"  {c}: {msg}", flush=True), plan_prompt=plan_prompt, workers=workers,
                            atomize=atomize, show=None if display == "inline" else show, concurrent=display == "concurrent")
    out = {"case_id": c, "top": top, **out}
    if out["status"] == "ok":
        nn = norm(nar[c])
        for iss in out["brief"]["issues"]:
            iss["facts_checked"] = [{"quote": f, "verbatim": len(norm(f)) > 15 and norm(f) in nn} for f in iss["facts"]]
    return out


def recheck_v2(rows, reg, later, texts):
    """brief.v2's grounded citations through the same verifier, so the comparison is like for like."""
    jobs = []
    for r in rows:
        if r["arm"] != "grounded" or r["status"] != "ok":
            continue
        for iss in r["brief"]["issues"]:
            for ci in iss["precedents"]:
                mt = re.fullmatch(r"\s*P(\d+)\s*", ci.get("id", ""))
                doc = r["top"][int(mt.group(1)) - 1] if mt and 1 <= int(mt.group(1)) <= len(r["top"]) else None
                jobs.append({"case_id": r["case_id"], "doc": doc, "proposition": ci["proposition"]})

    def one(j):
        if not j["doc"] or j["doc"] not in texts:
            return {**j, "certified": "bad_id" if not j["doc"] else "no_text"}
        v = verify_pair_v2(j["proposition"], reg[j["doc"]]["title"], texts[j["doc"]],
                           later_for(later, j["doc"], j["case_id"], reg[j["case_id"]]["year"]))
        return {**j, "certified": v["certified"], "quote": v.get("quote", "")}
    with ThreadPoolExecutor(max_workers=12) as pool:
        out = list(pool.map(one, jobs))
    RECHECK.write_text("".join(json.dumps(o) + "\n" for o in out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()
    reg, nar, memo, cards, d, sc, later = setup()
    targets = {c: set(v) for c, v in d["targets"].items()}
    cases = sorted(c for c in d["candidates"] if c in nar and c in memo)
    if args.n:
        cases = cases[:args.n]
    old = [json.loads(l) for l in open(P / "data" / "briefs_v2.jsonl")]
    old = [r for r in old if r["case_id"] in set(cases)]
    want = {x for c in cases for x in d["candidates"][c]["memo"]}
    texts = load_texts(want)
    print(f"{len(cases)} cases; texts for {len(texts)}/{len(want)} candidates", flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda c: guided(c, reg, nar, memo, cards, d, sc, later, texts), cases))
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("guided:", Counter(r["status"] for r in rows), flush=True)
    rec = recheck_v2(old, reg, later, texts)

    ok = [r for r in rows if r["status"] == "ok"]
    cites = [p for r in ok for iss in r["brief"]["issues"] for p in iss["precedents"]]
    uniq_v3 = {(r["case_id"], p["doc"]) for r in ok for iss in r["brief"]["issues"] for p in iss["precedents"] if p["certified"]}
    checks = [ch for r in rows for ch in r.get("checks", [])]
    props = [p for r in rows for p in r.get("propositions", [])]
    old_ok = [r for r in old if r["arm"] == "grounded" and r["status"] == "ok"]
    uniq_v2 = {(j["case_id"], j["doc"]) for j in rec if j["certified"] in ACCEPT}
    cc = lambda u: round(sum(1 for c, x in u if x in targets.get(c, set())) / max(1, len(u)), 4)
    res = {
        "cases": len(cases), "status": dict(Counter(r["status"] for r in rows)),
        "plan": {"propositions": len(props), "unsupported_propositions": sum(1 for p in props if not p["authorities"]),
                 "opponent_propositions": sum(1 for p in props if p["side"].startswith("opp")),
                 "candidate_holdings_checked": len(checks), "check_outcomes": dict(Counter(ch["certified"] for ch in checks))},
        "brief_v3": {"briefs": len(ok), "citations": len(cites),
                     "certified_citations": sum(1 for p in cites if p["certified"]),
                     "certified_share": round(sum(1 for p in cites if p["certified"]) / max(1, len(cites)), 4),
                     "distinct_certified_authorities_per_brief": round(len(uniq_v3) / max(1, len(ok)), 2),
                     "court_cited_share_of_authorities": cc(uniq_v3)},
        "brief_v2_rechecked_with_v2_verifier": {"briefs": len(old_ok), "citations": len(rec),
                     "outcomes": dict(Counter(j["certified"] for j in rec)),
                     "certified_share": round(sum(1 for j in rec if j["certified"] in ACCEPT) / max(1, len(rec)), 4),
                     "distinct_certified_authorities_per_brief": round(len(uniq_v2) / max(1, len(old_ok)), 2),
                     "court_cited_share_of_authorities": cc(uniq_v2)},
    }
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
