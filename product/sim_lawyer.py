"""Simulated lawyer review of finished briefs, with a planted-defect calibration.

There is no practising lawyer to ask (and none is expected), so the product's reviewer is a model
playing a sceptical senior litigator with the cited judgments open in front of it. That is a simulation
and it is reported as one: every record carries `annotator = "sim-lawyer:<model>"` and nothing here is
ever a human result (CLAUDE.md rule 12).

Why a simulated reviewer needs a control before its verdicts mean anything (rule 1): a reviewer that
approves everything would score every brief as fine. So each sampled brief is reviewed in four variants,
in shuffled order, with the reviewer never told which is which:

  clean      the brief as the pipeline produced it
  miscite    one proposition re-attributed to a different judgment from the same candidate pool
  overstate  one proposition rewritten to drop every limit
  reverse    one proposition rewritten to state the opposite rule

Detection of the planted proposition measures whether the reviewer can see a defect at all. Flags on the
clean variant, and on propositions we did not touch, measure its false-alarm rate. Only when detection is
high and false alarms are low does the reviewer's verdict on the clean brief tell us anything.

    .venv/bin/python -m product.sim_lawyer --n 3          # smoke
    .venv/bin/python -m product.sim_lawyer --n 24 --workers 4
    .venv/bin/python -m product.sim_lawyer --analyse
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src import paths
from src.llm import client

P = Path(__file__).parent
BRIEFS = P / "data" / "briefs_v2.jsonl"
NARR = P / "data" / "client_narratives.jsonl"
RUNS = P / "data" / "sim_lawyer_runs.jsonl"
OUT = P / "experiments" / "sim_lawyer.json"
REVIEW_PROMPT, DEFECT_PROMPT = "sim_lawyer.v1", "sim_defect.v1"
REVIEWER = "glm-5-3"                       # neither writer nor planner family
DEFECT_MODEL = "qwen3-235b-a22b-instruct-2507"
MAX_WORDS = 12000                          # per judgment shown to the reviewer. 4500 cut the judgment
                                           # behind 53% of propositions, so a holding's passage could be hidden, and inflated the
                                           # false-alarm rate (28.8% truncated vs 11.9% whole)
VARIANTS = ("clean", "miscite", "overstate", "reverse")
SEED = 573


class PV(BaseModel):
    n: int
    verdict: Literal["supported", "overstated", "not_supported", "wrong_case"]
    why: str = ""


class Review(BaseModel):
    propositions: list[PV]
    missing: list[str] = []
    overall: Literal["file_as_is", "needs_edits", "unusable"]
    fix_minutes: int = 0
    problems: list[str] = []


class Defect(BaseModel):
    text: str


def text_index(docs: set[str]) -> dict[str, str]:
    """Judgment text for the docs we need, scanning case_text.jsonl once."""
    out = {}
    pat = re.compile(rb'"doc_id":\s*"([^"]+)"')
    with open(paths.INTERIM / "case_text.jsonl", "rb") as fh:
        for line in fh:
            m = pat.search(line[:80])
            if m and m.group(1).decode() in docs:
                out[m.group(1).decode()] = json.loads(line)["text"]
    return out


def flatten(brief: dict, top: list[str]) -> list[dict]:
    out = []
    for ii, iss in enumerate(brief.get("issues", [])):
        for pi, p in enumerate(iss.get("precedents", [])):
            m = re.fullmatch(r"P(\d+)", p.get("id", ""))
            k = int(m[1]) - 1 if m else -1
            if 0 <= k < len(top):
                out.append({"issue": ii, "pi": pi, "doc": top[k], "text": p["proposition"]})
    for n, p in enumerate(out, 1):
        p["n"] = n
    return out


def plant(props: list[dict], top: list[str], kind: str, rng: random.Random) -> tuple[list[dict], int | None]:
    if kind == "clean" or not props:
        return props, None
    props = [dict(p) for p in props]
    tgt = rng.choice(props)
    if kind == "miscite":
        cited = {p["doc"] for p in props}
        pool = [d for d in top if d not in cited] or [d for d in top if d != tgt["doc"]]
        tgt["doc"] = rng.choice(pool)
    else:
        r = client.complete([{"role": "system", "content": client.load_prompt(DEFECT_PROMPT)},
                             {"role": "user", "content": f"MODE {kind}\n\nPROPOSITION: {tgt['text']}"}],
                            model=DEFECT_MODEL, json_schema=Defect, prompt_id=DEFECT_PROMPT, max_tokens=500)
        if not (r.ok and r.parsed and r.parsed.text.strip()):
            return props, -1
        tgt["text"] = r.parsed.text.strip()
    return props, tgt["n"]


def packet(story: str, brief: dict, props: list[dict], titles: dict, years: dict, texts: dict) -> str:
    lines = ["## CLIENT'S ACCOUNT", story, "", "## BRIEF"]
    by_issue = defaultdict(list)
    for p in props:
        by_issue[p["issue"]].append(p)
    for ii, iss in enumerate(brief.get("issues", [])):
        lines += [f"\nIssue {ii + 1}: {iss['issue']}", f"Assessment: {iss.get('assessment', '')}",
                  f"For the client: {iss.get('client_argument', '')}",
                  f"The other side will argue: {iss.get('opponent_argument', '')}", "Propositions:"]
        for p in by_issue[ii]:
            lines.append(f"  [{p['n']}] Attributed to {titles[p['doc']]} ({years[p['doc']]}): {p['text']}")
    lines += ["", "## JUDGMENTS"]
    for d in dict.fromkeys(p["doc"] for p in props):
        words = (texts.get(d) or "").split()
        body = " ".join(words[:MAX_WORDS]) + (" [...]" if len(words) > MAX_WORDS else "")
        lines += [f"\n### {titles[d]} ({years[d]})", body or "[text unavailable]"]
    return "\n".join(lines)


def review(pk: str, model: str):
    return client.complete([{"role": "system", "content": client.load_prompt(REVIEW_PROMPT)},
                            {"role": "user", "content": pk}],
                           model=model, json_schema=Review, prompt_id=REVIEW_PROMPT, max_tokens=4000,
                           deadline_s=900, attempts=2)


def run(n: int, workers: int, model: str) -> None:
    narr = {r["case_id"]: r["narrative"] for r in map(json.loads, open(NARR)) if r["status"] == "ok"}
    briefs = {r["case_id"]: r for r in map(json.loads, open(BRIEFS))
              if r["arm"] == "grounded" and r["status"] == "ok" and r.get("brief")}
    ids = sorted(set(narr) & set(briefs))
    random.Random(SEED).shuffle(ids)
    ids = ids[:n]
    done = ({(r["case_id"], r["variant"]) for r in map(json.loads, open(RUNS)) if r["review"]}
            if RUNS.exists() else set())          # a dropped review is retried, not counted as done
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    titles = {d: r["title"] for d, r in reg.items()}
    years = {d: r["year"] for d, r in reg.items()}
    need = {d for c in ids for d in briefs[c]["top"]}
    texts = text_index(need)

    jobs = []
    for c in ids:
        base = flatten(briefs[c]["brief"], briefs[c]["top"])
        if len(base) < 2:
            continue
        for kind in VARIANTS:
            if (c, kind) in done:
                continue
            props, planted = plant(base, briefs[c]["top"], kind, random.Random(f"{SEED}{c}{kind}"))
            if planted == -1:
                continue
            jobs.append((c, kind, props, planted))
    random.Random(SEED).shuffle(jobs)
    print(f"{len(ids)} briefs, {len(jobs)} reviews to run with {model}")

    def one(job):
        c, kind, props, planted = job
        pk = packet(narr[c], briefs[c]["brief"], props, titles, years, texts)
        res = review(pk, model)
        rec = {"case_id": c, "variant": kind, "planted_n": planted, "n_props": len(props),
               "annotator": f"sim-lawyer:{model}", "ok": res.ok,
               "review": res.parsed.model_dump() if res.ok and res.parsed else None}
        with open(RUNS, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    with ThreadPoolExecutor(workers) as ex:
        for i, rec in enumerate(ex.map(one, jobs), 1):
            print(f"{i}/{len(jobs)} {rec['case_id']} {rec['variant']:9} parsed={rec['review'] is not None}")


def analyse() -> None:
    last = {}
    for r in map(json.loads, open(RUNS)):
        last[(r["case_id"], r["variant"])] = r                    # a retry replaces the earlier attempt
    recs = list(last.values())
    dropped = sum(1 for r in recs if r["review"] is None)          # rule 3: count drops apart
    recs = [r for r in recs if r["review"]]
    det, fa_clean, fa_untouched = defaultdict(list), [], []
    overall = defaultdict(Counter)
    fix = defaultdict(list)
    for r in recs:
        verd = {p["n"]: p["verdict"] for p in r["review"]["propositions"]}
        overall[r["variant"]][r["review"]["overall"]] += 1
        fix[r["variant"]].append(r["review"]["fix_minutes"])
        for n, v in verd.items():
            if r["variant"] == "clean":
                fa_clean.append(v != "supported")
            elif n == r["planted_n"]:
                det[r["variant"]].append(v != "supported")
            else:
                fa_untouched.append(v != "supported")
    rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
    clean = [r for r in recs if r["variant"] == "clean"]
    res = {"annotator": f"sim-lawyer:{REVIEWER}", "NOT_HUMAN": True, "reviews": len(recs), "dropped": dropped,
           "planted_detection": {k: {"rate": rate(v), "n": len(v)} for k, v in det.items()},
           "false_alarm_clean": {"rate": rate(fa_clean), "n": len(fa_clean)},
           "false_alarm_untouched_in_defective": {"rate": rate(fa_untouched), "n": len(fa_untouched)},
           "overall_verdict": {k: dict(v) for k, v in overall.items()},
           "median_fix_minutes": {k: sorted(v)[len(v) // 2] for k, v in fix.items() if v},
           "clean_problems": [p for r in clean for p in r["review"]["problems"]],
           "clean_missing": [m for r in clean for m in r["review"]["missing"]]}
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("clean_")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=REVIEWER)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--cap", type=int, default=MAX_WORDS, help="words of each judgment shown")
    ap.add_argument("--tag", default="", help="suffix for the runs/result files, e.g. _cap4500")
    a = ap.parse_args()
    MAX_WORDS = a.cap
    RUNS, OUT = RUNS.with_name(f"sim_lawyer_runs{a.tag}.jsonl"), OUT.with_name(f"sim_lawyer{a.tag}.json")
    analyse() if a.analyse else run(a.n, a.workers, a.model)
