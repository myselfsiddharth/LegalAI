"""Proposition verifier v2, and the gold set both versions are scored on.

v1 (proposition_check.verify_pair) looks at four BM25 passages plus two later-court passages, takes
any quote found verbatim in that evidence, and asks one model. Scored against the 60-pair gold set it
never certified an unsupported proposition but refused 11 of the 46 that the judgment does support --
three on quote matching, the rest mostly because the passage that states the holding never reached
the model.

v2 changes three things and keeps the rule that nothing certifies without a checkable quote:

  evidence   eight passages from the judgment (BM25 on the proposition) instead of four; later-court
             passages are still shown but are marked, and cannot supply the certifying quote
  voice      the quote must be the Supreme Court's own words (`speaker` = court) -- not counsel's
             submission, the High Court's reasoning, or statutory text; and it must come from a
             JUDGMENT passage
  quote      matched against the cited passage after normalisation, tolerating OCR noise (>= 92% of
             the quote's characters in one aligned block), never an ellipsis

A second model from another family (gpt-oss-120b; the primary is glm-5-3, the brief writer qwen3)
answers the same prompt. `--gold` reports every combination so the choice is made on data:
primary alone, second alone, both must certify, either may.

Gold: product/data/verifier_gold.jsonl -- 60 (judgment, proposition) pairs sampled from
proposition_checks.jsonl, labelled S / P / N by an AI annotator (Claude) reading eight passages per
pair BLIND to v1's verdict. It is an AI annotation, not a lawyer's, and is labelled as such.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher

from pydantic import BaseModel

from src import paths
from src.llm import client
from product.brief import norm
from product.proposition_check import best_passages

P = paths.ROOT / "product"
GOLD = P / "data" / "verifier_gold.jsonl"
EXP = P / "experiments" / "verifier_v2.json"
PRIMARY = "glm-5-3"
SECOND = "gpt-oss-120b"
ACCEPT = ("SUPPORTED", "PARTIAL")
# v1 judged one quote against the whole compound holding and flagged 11 of 15 correct citations
QUOTE_CHECK, QUOTE_PICK = "quote_check.v2", "quote_pick.v2"


class QuoteCheck(BaseModel):
    verdict: str
    missing: str = ""


class Span(BaseModel):
    passage: int = 0
    quote: str = ""


class QuotePick(BaseModel):
    quotes: list[Span] = []


class VerdictV2(BaseModel):
    verdict: str
    passage: int = 0
    speaker: str = ""
    quote: str = ""


def quote_in(quote: str, passage: str) -> bool:
    """Verbatim after normalisation, or one aligned block covering >= 92% of the quote (OCR noise:
    broken hyphenation, stray symbols). Ellipses are refused outright -- an elided quote is a
    reconstruction, not a quotation. The corpus carries mis-encoded quotation marks that render as
    "…", so that character counts as an ellipsis only when the passage itself has none."""
    if "..." in quote or ("…" in quote and "…" not in passage):
        return False
    q, p = norm(quote), norm(passage)
    if len(q) <= 40:
        return False
    if q in p:
        return True
    m = SequenceMatcher(None, q, p, autojunk=False).find_longest_match(0, len(q), 0, len(p))
    if m.size >= 0.92 * len(q):
        return True
    # one aligned window the length of the quote, scored as a whole
    best = 0.0
    for i in range(0, max(1, len(p) - len(q) + 1), 20):
        best = max(best, SequenceMatcher(None, q, p[i:i + len(q) + 20], autojunk=False).ratio())
    return best >= 0.92


def evidence(text: str, proposition: str, later: list[str] | None = None, k: int = 8) -> tuple[list[str], int]:
    ev = best_passages(text, proposition, k=k)
    return ev + [e[:900] for e in (later or [])][:2], len(ev)


def ask(proposition: str, title: str, ev: list[str], n_judgment: int, model: str) -> dict:
    body = (f"PROPOSITION: {proposition}\n\nJUDGMENT: {title}\n\n"
            + "\n\n".join(f"[{i}] {'JUDGMENT' if i <= n_judgment else 'LATER COURT'}: {e}"
                          for i, e in enumerate(ev, 1)))
    res = client.complete([{"role": "system", "content": client.load_prompt("prop_verify.v2")},
                           {"role": "user", "content": body}], model=model, json_schema=VerdictV2,
                          prompt_id="prop_verify.v2", max_tokens=900)
    if not res.ok or res.parsed is None:
        return {"certified": "no_answer" if not res.ok else "unparsed", "quote": "", "model": model}
    v = res.parsed
    verdict = v.verdict.strip().upper()
    out = {"verdict": verdict, "quote": v.quote, "speaker": v.speaker.strip().lower(), "passage": v.passage,
           "model": model}
    if verdict not in ACCEPT:
        return {**out, "certified": verdict}
    if not 1 <= v.passage <= n_judgment:
        return {**out, "certified": "not_judgment_passage"}
    if out["speaker"] != "court":
        return {**out, "certified": "not_court_voice"}
    if not quote_in(v.quote, ev[v.passage - 1]):
        return {**out, "certified": "quote_failed"}
    return {**out, "certified": verdict}


def quote_ok(holding: str, quotes: list[str], model: str = SECOND) -> dict:
    """Does what the lawyer will SEE -- the holding and its quote(s), nothing else -- show the holding?
    Judged by a model that has not read the judgment, so it cannot fill gaps from context."""
    body = f"HOLDING: {holding}\n\nQUOTE:\n" + "\n".join(f"\u201c{q}\u201d" for q in quotes)
    r = client.complete([{"role": "system", "content": client.load_prompt(QUOTE_CHECK)},
                         {"role": "user", "content": body}], model=model, json_schema=QuoteCheck,
                        prompt_id=QUOTE_CHECK, max_tokens=600)
    if not r.ok or r.parsed is None:
        return {"verdict": "no_answer", "missing": ""}
    return {"verdict": r.parsed.verdict.strip().upper(), "missing": r.parsed.missing}


def pick_quotes(holding: str, title: str, ev: list[str], n_judgment: int, model: str = PRIMARY) -> list[str]:
    """Up to three spans of the Court's own words that show the holding, each checked mechanically
    against the passage it is said to come from."""
    body = (f"HOLDING: {holding}\n\nJUDGMENT: {title}\n\n"
            + "\n\n".join(f"[{i}] JUDGMENT: {e}" for i, e in enumerate(ev[:n_judgment], 1)))
    r = client.complete([{"role": "system", "content": client.load_prompt(QUOTE_PICK)},
                         {"role": "user", "content": body}], model=model, json_schema=QuotePick,
                        prompt_id=QUOTE_PICK, max_tokens=900)
    if not r.ok or r.parsed is None:
        return []
    return [s.quote for s in r.parsed.quotes[:3] if 1 <= s.passage <= n_judgment and quote_in(s.quote, ev[s.passage - 1])]


def display_evidence(cert: dict, holding: str, title: str, ev: list[str], n_judgment: int) -> dict:
    """B9. What the lawyer SEES is the holding and the Court's quoted words; those words should show the
    holding. Keep the certifying quote if a model that has not read the judgment says it shows every
    material part; otherwise pick up to three spans that do. If parts remain unshown, say which --
    `missing` -- rather than downgrade: on the blind gold set the judgment supported all 48 certified
    holdings (product/data/verifier_gold_planner.jsonl), so a downgrade would mislabel correct
    authority, while five judge models disagreed with each other and with the AI audit about what a
    single quote must show (experiments/quote_check_judges.json)."""
    first = quote_ok(holding, [cert["quote"]])
    if first["verdict"] == "YES":
        return {**cert, "quotes": [cert["quote"]], "quote_coverage": "YES", "missing": ""}
    picked = pick_quotes(holding, title, ev, n_judgment)
    if picked:
        again = quote_ok(holding, picked)
        return {**cert, "quotes": picked, "quote_coverage": again["verdict"], "missing": again["missing"],
                "first_coverage": first["verdict"]}
    return {**cert, "quotes": [cert["quote"]], "quote_coverage": first["verdict"], "missing": first["missing"]}


# A primary failure the second model may repair: the primary's answer could not be CHECKED, which is
# different from the primary judging the proposition unsupported.
MECHANICAL = ("quote_failed", "unparsed", "no_answer", "not_judgment_passage", "not_court_voice")


def verify_pair_v2(proposition: str, title: str, text: str, later: list[str] | None = None,
                   second: bool = True, display: bool = True) -> dict:
    """Certify, then (display=True) make sure the quote shown to the lawyer shows the holding."""
    ev, nj = evidence(text, proposition, later)
    out = _certify(proposition, title, ev, nj, second)
    if display and out["certified"] in ACCEPT:
        out = display_evidence(out, proposition, title, ev, nj)
    return out


def _certify(proposition: str, title: str, ev: list[str], nj: int, second: bool) -> dict:
    """The primary decides. The second model is consulted only when the primary's answer failed a
    mechanical check (no checkable quote, wrong passage, wrong voice, no answer) -- it can rescue a
    verdict, never overrule a NOT_SUPPORTED. Chosen on the gold set (experiments/verifier_v2.json):
    requiring both models to agree cut recall 0.87 -> 0.67 and removed no false certification."""
    a = ask(proposition, title, ev, nj, PRIMARY)
    if not second or a["certified"] not in MECHANICAL:
        return {**a, "primary": a}
    b = ask(proposition, title, ev, nj, SECOND)
    if b["certified"] in ACCEPT:
        return {**b, "rescued_from": a["certified"], "primary": a, "second": b}
    return {**a, "primary": a, "second": b}


def load_texts(want: set[str]) -> dict[str, str]:
    texts = {}
    for line in open(paths.INTERIM / "case_text.jsonl"):
        r = json.loads(line)
        if r["doc_id"] in want:
            texts[r["doc_id"]] = r["text"]
    if want - set(texts):
        for line in open(P / "data" / "corpus_all.jsonl"):
            r = json.loads(line)
            k = r.get("ik_id") or r["doc_id"]
            if k in want and k not in texts:
                texts[k] = r["text"]
    return texts


def score(rows, key):
    acc = lambda r: key(r) in ACCEPT
    tp = sum(1 for r in rows if acc(r) and r["gold"] in "SP")
    fp = sum(1 for r in rows if acc(r) and r["gold"] == "N")
    fn = sum(1 for r in rows if not acc(r) and r["gold"] in "SP")
    tn = sum(1 for r in rows if not acc(r) and r["gold"] == "N")
    fs = sum(1 for r in rows if not acc(r) and r["gold"] == "S")
    return {"certified": tp + fp, "true_cert": tp, "false_cert": fp, "missed_support": fn,
            "missed_full_support": fs, "correct_refusal": tn,
            "precision": round(tp / max(1, tp + fp), 3), "recall": round(tp / max(1, tp + fn), 3)}


def recheck(ans: dict, ev: list[str], n_judgment: int) -> str:
    """Re-apply the mechanical checks to a saved model answer (no LLM call)."""
    v = ans.get("verdict")
    if v is None:
        return ans["certified"]
    if v not in ACCEPT:
        return v
    if not 1 <= ans["passage"] <= n_judgment:
        return "not_judgment_passage"
    if ans["speaker"] != "court":
        return "not_court_voice"
    return v if quote_in(ans["quote"], ev[ans["passage"] - 1]) else "quote_failed"


def metrics(rows) -> dict:
    for r in rows:
        a, b = r["a"]["certified"], r["b"]["certified"]
        r["both"] = "SUPPORTED" if a in ACCEPT and b in ACCEPT else "no"
        r["either"] = "SUPPORTED" if a in ACCEPT or b in ACCEPT else "no"
        r["rescue"] = a if a in ACCEPT else (b if a in MECHANICAL and b in ACCEPT else "no")
    return {"n": len(rows), "gold": dict(Counter(r["gold"] for r in rows)),
            "annotator": "AI (Claude), blind to verifier verdicts",
            "v1": score(rows, lambda r: r["v1"]),
            f"v2_{PRIMARY}": score(rows, lambda r: r["a"]["certified"]),
            f"v2_{SECOND}": score(rows, lambda r: r["b"]["certified"]),
            "v2_both_must_certify": score(rows, lambda r: r["both"]),
            "v2_either_may_certify": score(rows, lambda r: r["either"]),
            "v2_primary_with_rescue (product rule)": score(rows, lambda r: r["rescue"]),
            "refusal_reasons": {m: dict(Counter(r[x]["certified"] for r in rows)) for x, m in (("a", PRIMARY), ("b", SECOND))}}


def rescore() -> None:
    rows = [json.loads(l) for l in open(P / "data" / "verifier_v2_gold_runs.jsonl")]
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    texts = load_texts({r["doc"] for r in rows})
    later = {}
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        later.setdefault(p["cited"], []).append(p)
    for r in rows:
        yq = reg.get(r["case_id"], {}).get("year", 9999)
        lt = [p["text"] for p in later.get(r["doc"], []) if p["year"] and p["year"] < yq and p["citing"] != r["case_id"]]
        ev, nj = evidence(texts[r["doc"]], r["proposition"], lt)
        for x in "ab":
            r[x]["certified"] = recheck(r[x], ev, nj)
    res = metrics(rows)
    EXP.write_text(json.dumps(res, indent=1))
    (P / "data" / "verifier_v2_gold_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(res, indent=1))


def gold_eval() -> None:
    gold = [json.loads(l) for l in open(GOLD)]
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    texts = load_texts({g["doc"] for g in gold})
    later = {}
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        later.setdefault(p["cited"], []).append(p)

    def one(g):
        yq = reg.get(g["case_id"], {}).get("year", 9999)
        lt = [p["text"] for p in later.get(g["doc"], []) if p["year"] and p["year"] < yq and p["citing"] != g["case_id"]]
        ev, nj = evidence(texts[g["doc"]], g["proposition"], lt)
        title = reg.get(g["doc"], {}).get("title", g["doc"])
        return {**g, "a": ask(g["proposition"], title, ev, nj, PRIMARY), "b": ask(g["proposition"], title, ev, nj, SECOND)}
    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(one, gold))
    res = metrics(rows)
    (P / "data" / "verifier_v2_gold_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", action="store_true", help="score v1 and v2 variants on the gold set")
    ap.add_argument("--rescore", action="store_true", help="re-apply mechanical checks to saved gold runs")
    args = ap.parse_args()
    if args.gold:
        gold_eval()
    elif args.rescore:
        rescore()
