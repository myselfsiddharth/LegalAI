"""LexGraph for lawyers: one call from a client's story to a certified research brief.

    lg = LexGraph()                      # loads indexes once (cached under product/index/)
    out = lg.analyse(narrative)          # memo, statutes, precedents, good law, elements, brief

Every step is the one measured in product/experiments/ on 93 held-out client narratives:

  1. issue memo          issue_memo.v1 (no case names)
  2. precedents          RRF of full-text BM25 and dense over facts. Card retrievers were tested and
                         dropped: they lift first-stage R@10 (0.173 -> 0.191) but defeat the reranker,
                         which judges by the same cards (final 0.192 vs 0.215) -- correlated errors.
  3. rerank              rerank.v1 over the top 200 (was 50), ten cards per call; then every card scoring 3
                         is READ (deep_read.v1: card + four passages of the judgment, 0-100) and those lead
                         the order -- +3.7 on-point precision in the top 10 on 93 held-out narratives
  4. good law            treatments by later courts (direction-checked), as of the query date
  5. statutes            kNN vote over the 25 most similar decided cases
  6. elements            S4 (element_satisfy.v2) on the narrative's sentences
  7. brief               verify first, then write (guided_brief.plan_verify_write): prop_plan.v1 decides
                         the propositions (both sides) and candidate holdings from P1..P12; each holding
                         is checked against the judgment by verifier_v2 (glm-5-3, court's own words, 8
                         passages, gpt-oss-120b rescue); brief.v4 is written only from the survivors,
                         by deepseek-v4-1-flash + brief.v6 (gemma4 fallback); planned by deepseek-v4-1-flash
                         + prop_plan.v1 (qwen3-235b fallback) since 2026-10-23.
                         (Until 2026-10-21: brief.v2 over P1..P8, then verify_pair v1 after writing.)
  7b. quote display      B9: for each authority the brief CITES, does the quote shown carry the whole
                         holding? Re-pick up to three spans, name what stays unshown. Runs after the brief
                         is written (it used to sit between verifying and writing); the app shows the
                         brief first and fills this in (`analyse(defer_display=True)`, then show_evidence).
                         Since 2026-10-22 it starts with the writer, for every certified holding, and
                         show_evidence collects what is still running.
  8. certification       every precedent id, quoted fact and provision checked mechanically

`as_of_year` restricts every authority to cases decided before that year (evaluation); `exclude`
removes specific judgments (the held-out case itself). Live use leaves both unset.
"""
from __future__ import annotations

import json
import pickle
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.authorities.precedent_retrieve import rrf
from src.authorities.retrieval import BM25Index, scrub_citations
from src.llm import client
from product.brief import norm
from product.guided_brief import LIVE_PLANNER, LIVE_WRITER, display_cited, plan_verify_write
from product.verifier_v2 import ACCEPT, display_evidence, evidence, verify_pair_v2
from product.elements_narrative import sentences
from product.issue_memo import memo_text, one as issue_memo
from product.deep_read import issues_text, order as deep_order, read_one
from product.rerank import score_batch

P = paths.ROOT / "product"
IDX = P / "index"
MODEL = "qwen3-235b-a22b-instruct-2507"
TOP_RERANK, TOP_BRIEF, TOP_STAT, K_NN = 200, 12, 10, 25
# 200 candidates, card-scored; every one scoring 3 is then read (deep_read). Until 2026-10-22 the top 50
# were card-scored and that was the order: first-stage recall is 0.36 at 50 and 0.56 at 200, but the card
# reranker alone does worse on a deeper pool (R@10 0.208 -> 0.187) -- it needs the reading stage.
RETRIEVE_DEPTH = 500


class LexGraph:
    def __init__(self, verbose: bool = True):
        t0 = time.time()
        self._jobs = {}                 # display futures still running, by out["display_job"]
        IDX.mkdir(parents=True, exist_ok=True)
        reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
        masked = {r["doc_id"]: r["masked_text"] for r in map(json.loads, open(paths.INTERIM / "masked_text.jsonl"))}
        self.years = {d: reg[d]["year"] for d in masked if masked[d] and reg.get(d, {}).get("year")}
        self.titles = {d: reg[d]["title"] for d in self.years}
        self.urls = {d: reg[d].get("url") for d in self.years}
        self.pool = sorted(self.years)
        self.pos = {d: i for i, d in enumerate(self.pool)}
        self.pyear = np.array([self.years[d] for d in self.pool])
        self.cards = {r["doc_id"]: r["card"] for r in map(json.loads, open(P / "data" / "case_cards.jsonl"))
                      if r["status"] == "ok"}

        bm = IDX / "bm25_full.pkl"
        if bm.exists():
            self.bm_full = pickle.loads(bm.read_bytes())
        else:
            def full():
                for line in open(paths.INTERIM / "case_text.jsonl"):
                    r = json.loads(line)
                    if r["doc_id"] in self.years:
                        yield r["doc_id"], self.years[r["doc_id"]], scrub_citations(r["text"])
            self.bm_full = BM25Index()
            self.bm_full.build(full, verbose=False)
            bm.write_bytes(pickle.dumps(self.bm_full))

        emb = IDX / "dense_facts.npy"
        if emb.exists():
            self.D = np.load(emb)
        else:
            self.D = client.embed([scrub_citations(masked[d])[:8000] for d in self.pool], batch_size=32, workers=24)
            np.save(emb, self.D)
        self.D = self.D / (np.linalg.norm(self.D, axis=1, keepdims=True) + 1e-9)

        self.treat: dict[str, list] = {}
        for r in map(json.loads, open(P / "data" / "treatments.jsonl")):
            if r.get("treatment"):
                self.treat.setdefault(r["cited"], []).append((r["citing_year"], r["treatment"], r.get("quote", "")))
        # byte offsets into case_text.jsonl, so a judgment's text can be read on demand for
        # proposition checks without holding 226 MB in memory
        self.text_off = {}
        with open(paths.INTERIM / "case_text.jsonl", "rb") as fh:
            off = 0
            for line in fh:
                m_ = re.match(rb'\{"doc_id": "([^"]+)"', line)
                if m_:
                    self.text_off[m_.group(1).decode()] = off
                off += len(line)
        self.later = {}
        cf = P / "data" / "citedfor_passages.jsonl"
        if cf.exists():
            for r in map(json.loads, open(cf)):
                self.later.setdefault(r["cited"], []).append((r["year"], r["text"]))
        self.stat_labels = {r["doc_id"]: r["labels_all"] for r in map(json.loads, open(paths.INTERIM / "statute_targets.jsonl"))}
        from v2.element_catalogue import load_claims
        self.claims = load_claims()
        if verbose:
            print(f"LexGraph ready in {time.time()-t0:.0f}s: {len(self.pool):,} judgments, "
                  f"{len(self.cards):,} case cards, {sum(len(v) for v in self.treat.values()):,} treatments")

    # ---------------------------------------------------------------- pieces
    def good_law(self, doc: str, before: int | None) -> dict:
        rows = [(y, t, q) for y, t, q in self.treat.get(doc, []) if before is None or (y and y < before)]
        c = Counter(t for _, t, _ in rows)
        status = ("OVERRULED" if c["OVERRULED"] else "DOUBTED" if c["DOUBTED"]
                  else "GOOD" if rows else "UNKNOWN")
        neg = [q for _, t, q in rows if t in ("OVERRULED", "DOUBTED", "DISTINGUISHED") and q][:3]
        return {"status": status, "followed": c["FOLLOWED"], "distinguished": c["DISTINGUISHED"],
                "doubted": c["DOUBTED"], "overruled": c["OVERRULED"], "negative_quotes": neg}

    def retrieve(self, text: str, qvec: np.ndarray, as_of: int | None, exclude: set, n: int = 200) -> list[str]:
        before = None if as_of is None else as_of - 1
        bf = [d for d, _ in self.bm_full.search(text, n, before_year=before, exclude=exclude)]
        s = self.D @ qvec
        if as_of is not None:
            s[self.pyear >= as_of] = -9
        for d in exclude:
            if d in self.pos:
                s[self.pos[d]] = -9
        dn = [self.pool[i] for i in np.argsort(-s)[:n]]
        return rrf([bf, dn])

    def statutes(self, qvec: np.ndarray, as_of: int | None, exclude: set) -> list[str]:
        s = self.D @ qvec
        if as_of is not None:
            s[self.pyear >= as_of] = -9
        for d in exclude:
            if d in self.pos:
                s[self.pos[d]] = -9
        votes = Counter()
        for i in np.argsort(-s)[:K_NN]:
            for l in self.stat_labels.get(self.pool[i], []):
                votes[l] += float(s[i])
        return [l for l, _ in votes.most_common(TOP_STAT)]

    def elements(self, narrative: str) -> list[dict]:
        from v2 import element_layer as S4
        from v2.element_catalogue import select_claims
        S4.PROMPT_ID = "element_satisfy.v2"
        sents = sentences(narrative)
        if not sents:
            return []
        facts = [{"text": s, "asserted_by": "client", "disputed_status": "contested"} for s in sents]
        V = np.asarray(client.embed(sents, verbose=False), dtype=np.float32)
        out = []
        for ci in select_claims(self.claims, V, 2):
            r = S4.judge("live", facts, self.claims[ci], MODEL)
            el = {e.element_id: e for e in self.claims[ci].elements}
            out.append({"claim": self.claims[ci].name,
                        "elements": [{"element": el[v["element_id"]].name, "verdict": v["verdict"],
                                      "quote": v["quote"]} for v in r["verdicts"] if v["element_id"] in el],
                        "refused": r.get("refused_quote_absent", 0) + r.get("refused_quote_short", 0)})
        return out

    # ---------------------------------------------------------------- the whole thing
    def analyse(self, narrative: str, as_of_year: int | None = None, exclude: tuple = (),
                defer_display: bool = False) -> dict:
        """defer_display: return as soon as the brief is written, with `display_pending` set; the
        caller then runs show_evidence(out) (the app does, after drawing the brief)."""
        self._as_of = as_of_year
        t = {}
        exclude = set(exclude)
        t0 = time.time()
        # Element analysis needs only the story, so it starts now and runs alongside memo,
        # retrieval, rerank and brief instead of after them.
        bg = ThreadPoolExecutor(max_workers=1)
        fe = bg.submit(self.elements, narrative)
        memo = issue_memo("live", narrative, MODEL)
        if memo.get("status") != "ok":
            bg.shutdown(wait=False)
            return {"error": f"issue memo failed: {memo.get('status')}"}
        m = memo["memo"]
        query = narrative + "\n\n" + memo_text(m)
        qvec = np.asarray(client.embed([query], verbose=False)[0], dtype=np.float32)
        qvec = qvec / (np.linalg.norm(qvec) + 1e-9)
        t["memo"] = time.time() - t0

        t0 = time.time()
        cands = self.retrieve(query, qvec, as_of_year, exclude, n=RETRIEVE_DEPTH)[:TOP_RERANK]
        rq = (f"## CLIENT'S SITUATION\n\n{narrative}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}"
              f"\nClaims: {'; '.join(m['claims'])}\nDoctrines: {'; '.join(m['doctrines'])}")
        items = [(d, self.titles[d], self.cards.get(d)) for d in cands]
        with ThreadPoolExecutor(max_workers=20) as pool:
            parts = list(pool.map(lambda i: score_batch(rq, items[i:i + 10], MODEL), range(0, len(items), 10)))
        sc = {k: v for p in parts for k, v in p.items()}
        t["retrieve+rerank"] = time.time() - t0

        t0 = time.time()
        it = issues_text(m)
        to_read = [d for d in cands if sc.get(d) == 3]
        with ThreadPoolExecutor(max_workers=24) as pool:
            reads = dict(zip(to_read, pool.map(lambda d: read_one(rq, it, self.titles[d], self.cards.get(d),
                                                                   self.text(d) or ""), to_read)))
        ranked = deep_order(cands, sc, {d: r["score"] for d, r in reads.items()})
        t["deep read"] = time.time() - t0

        prec = [{"id": f"P{i}", "doc_id": d, "title": self.titles[d], "year": self.years[d],
                 "url": self.urls.get(d), "relevance": sc.get(d), "card": self.cards.get(d),
                 "read_score": reads.get(d, {}).get("score"), "read_why": reads.get(d, {}).get("why", ""),
                 "good_law": self.good_law(d, as_of_year)}
                for i, d in enumerate(ranked[:TOP_BRIEF], 1)]
        # Articles 136 and 142 are the Supreme Court's own appeal and remedial jurisdiction: present in
        # most judgments, uninformative about the merits. Hidden from the lawyer, kept in evaluation.
        provisions = [l for l in self.statutes(qvec, as_of_year, exclude)
                      if l not in ("CONST:Art136", "CONST:Art142")]

        t0 = time.time()
        brief, cert, job = self._brief(narrative, m, prec, provisions)
        elements = fe.result()
        bg.shutdown(wait=False)
        t["brief(+elements tail)"] = time.time() - t0
        out = {"memo": m, "precedents": prec, "provisions": provisions, "elements": elements,
               "brief": brief, "certification": cert, "timings_s": {k: round(v, 1) for k, v in t.items()},
               "as_of_year": as_of_year, "display_pending": bool(brief), "display_job": job,
               "more_precedents": [{"doc_id": d, "title": self.titles[d], "year": self.years[d],
                                    "relevance": sc.get(d)} for d in ranked[TOP_BRIEF:20]]}
        if not defer_display:
            self.show_evidence(out)
        return out

    def show_evidence(self, out: dict) -> dict:
        """B9 display for every certified authority the brief cites, in place: up to three quotes of the
        Court's words and `missing` -- what they do not show. Never changes a certification."""
        if not out.get("display_pending"):
            return out
        t0 = time.time()
        doc_of = {p["id"]: p["doc_id"] for p in out["precedents"]}
        title = {p["doc_id"]: p["title"] for p in out["precedents"]}
        rows = [x for iss in out["brief"]["issues"] for x in iss.get("precedents_checked", [])
                if x["certified"] in ACCEPT and x.get("proposition") and x["ref"] in doc_of]
        futs = self._jobs.pop(out.get("display_job"), {})       # started with the writer, still running
        got = {k: f.result() for k, f in futs.items()}
        show = self._shower(title, out.get("as_of_year"))       # anything not started (e.g. a saved matter)
        got |= display_cited([(doc_of[x["ref"]], x["proposition"], {"certified": x["certified"], "quote": x["quote"]})
                              for x in rows if (doc_of[x["ref"]], x["proposition"]) not in got], show)
        for x in rows:
            g = got[(doc_of[x["ref"]], x["proposition"])]
            x.update(quotes=g["quotes"], missing=g.get("missing", ""), quote_coverage=g.get("quote_coverage"))
        out["timings_s"]["quote display"] = round(time.time() - t0, 1)
        out["display_pending"] = False
        return out

    def _shower(self, title: dict, as_of: int | None):
        def show(doc, holding, cert):
            text = self.text(doc)
            if not text:
                return {**cert, "quotes": [cert["quote"]], "missing": ""}
            extra = [t for y, t in self.later.get(doc, []) if as_of is None or (y and y < as_of)]
            return display_evidence(cert, holding, title[doc], *evidence(text, holding, extra))
        return show

    def _brief(self, narrative: str, m: dict, prec: list, provisions: list) -> tuple[dict | None, dict, str | None]:
        """Verify first, then write (guided_brief.plan_verify_write): plan the propositions, check each
        candidate holding against the judgment with verifier_v2, write brief.v4 from the survivors only.
        Rows keep the shape the app and the Word export read: `ref` is the precedent's P-id, `certified`
        the verdict, `proposition` the verified holding (locked -- the writer cannot reword it)."""
        as_of = self._as_of
        byid = {p["id"]: p for p in prec}
        bydoc = {p["doc_id"]: p for p in prec}
        head = (f"## CLIENT'S STORY\n\n{narrative}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(m['issues'])}\n"
                f"Claims: {'; '.join(m['claims'])}")

        def verify(doc, holding):
            text = self.text(doc)
            if not text:
                return {"certified": "no_text", "quote": ""}
            extra = [t for y, t in self.later.get(doc, []) if as_of is None or (y and y < as_of)]
            return verify_pair_v2(holding, bydoc[doc]["title"], text, extra, display=False)   # display: show_evidence
        items = [(p["doc_id"], p["title"], p["card"]) for p in prec if p["card"]]
        ref_of = {p["doc_id"]: p["id"] for p in prec}   # planner numbers carded items only; map back by doc
        r = plan_verify_write(head, items, verify, provisions, show=self._shower(
            {p["doc_id"]: p["title"] for p in prec}, as_of), defer_display=True, writer=LIVE_WRITER,
                              planner=LIVE_PLANNER)
        if r["status"] != "ok":
            return None, {"error": f"brief {r['status']}"}, None
        job = None
        if r.get("display_futures"):
            job = f"{time.time():.6f}"
            self._jobs = {k: v for k, v in list(self._jobs.items())[-20:]}   # drop jobs nobody collected
            self._jobs[job] = r["display_futures"]
        b = r["brief"]
        nn = norm(narrative)
        cert = Counter()
        for iss in b["issues"]:
            iss["precedents_checked"] = []
            for x in iss["precedents"]:
                if x["certified"]:
                    row = {"ref": ref_of[x["doc"]], "certified": x["verdict"], "proposition": x["holding"], "quote": x["quote"],
                           "quotes": x.get("quotes") or [x["quote"]], "missing": x.get("missing", "")}
                else:
                    row = {"ref": x["id"], "certified": False, "proposition": ""}
                iss["precedents_checked"].append(row)
            iss["precedents"] = [r_["ref"] for r_ in iss["precedents_checked"]]
            iss["facts_checked"] = [{"quote": f, "verbatim": len(norm(f)) > 15 and norm(f) in nn} for f in iss["facts"]]
            iss["provisions_checked"] = [{"label": s, "predicted": s.strip() in provisions} for s in iss["provisions"]]
            for x in iss["precedents_checked"]:
                cert["precedent_ok" if x["certified"] and x["ref"] in byid else "precedent_refused"] += 1
                if x["certified"]:
                    cert["proposition_" + str(x["certified"]).lower()] += 1
            for x in iss["facts_checked"]:
                cert["fact_ok" if x["verbatim"] else "fact_refused"] += 1
            for x in iss["provisions_checked"]:
                cert["provision_ok" if x["predicted"] else "provision_unverified"] += 1
        # what verification removed before writing, and what it left without authority
        cert["holdings_proposed"] = len(r["checks"])
        cert["holdings_refused"] = sum(1 for ch in r["checks"] if ch.get("certified") not in ACCEPT)
        adoc = {a["id"]: a["doc"] for a in r["authorities"]}
        b["propositions"] = [{**pr, "authorities": [ref_of[adoc[aid]] for aid in pr["authorities"]]}
                             for pr in r["propositions"]]
        b["refused_holdings"] = [{"ref": ref_of.get(ch.get("doc"), ch.get("id")), "holding": ch["holding"],
                                  "why": ch.get("certified")}
                                 for ch in r["checks"] if ch.get("certified") not in ACCEPT]
        return b, dict(cert), job

    def text(self, doc: str) -> str | None:
        off = self.text_off.get(doc)
        if off is None:
            return None
        with open(paths.INTERIM / "case_text.jsonl", "rb") as fh:
            fh.seek(off)
            return json.loads(fh.readline())["text"]


if __name__ == "__main__":
    import sys
    lg = LexGraph()
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else sys.stdin.read()
    print(json.dumps(lg.analyse(text), indent=1)[:6000])
