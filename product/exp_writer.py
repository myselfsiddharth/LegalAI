"""Which model should write the brief? Speed and mechanical quality on the writer's real input.

With the quote display moved off the critical path, a brief waits on two long generations by
qwen3-235b-a22b-instruct-2507: the plan (~48 s) and the brief itself (~68 s). Every candidate gets the
identical brief.v3 input (guided_brief.writer_body over a stored verify-first run: the story, the issue
memo, the verified authorities A1.. with their locked holdings and the Court's words, UNSUPPORTED
propositions), one call at a time, cache reads off and Voyager's proxy cache bypassed.

Mechanical quality, no judge: parses as BriefV3; every cited id is one of the A-ids; distinct verified
authorities used; facts quoted verbatim from the story; assessment is strong / arguable / weak; gaps
listed. Anything that passes here still needs a quality read before it replaces the writer.

    VOYAGER_NO_CACHE=1 python -m product.exp_writer [--models a,b] [--n 6]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.llm import client
from product.brief import norm
from product.guided_brief import BriefV3, WRITER, setup, writer_body

P = paths.ROOT / "product"
EXP = P / "experiments" / "writer_speed.json"
CANDIDATES = ["qwen3-30b-a3b-instruct-2507", "llama4-scout-17b", "llama4-maverick-17b", "gemma4-31b-it",
              "qwen36-35b-a3b", "qwen35-122b-a10b", "deepseek-v4-1-flash", "glm-5-3-flash", "mimo-v2-6-flash"]
ASSESS = {"strong", "arguable", "weak"}


def one(model, row, head, nar):
    t = time.time()
    r = client.complete([{"role": "system", "content": client.load_prompt("brief.v3")},
                         {"role": "user", "content": writer_body(head, row["propositions"], row["authorities"])}],
                        model=model, json_schema=BriefV3, prompt_id="brief.v3", max_tokens=3000)
    out = {"model": model, "case_id": row["case_id"], "secs": round(time.time() - t, 1), "ok": r.ok,
           "completion_tokens": r.completion_tokens, "parsed": r.parsed is not None}
    if r.parsed is None:
        return out
    b = r.parsed.model_dump()
    ids = {a["id"] for a in row["authorities"]}
    cited = [p["id"].strip() for i in b["issues"] for p in i["precedents"]]
    facts = [f for i in b["issues"] for f in i["facts"]]
    nn = norm(nar)
    return {**out, "issues": len(b["issues"]), "cited": len(cited),
            "invalid_ids": sum(1 for c in cited if c not in ids),
            "authorities_used": len(set(cited) & ids), "authorities_available": len(ids),
            "facts": len(facts), "facts_verbatim": sum(1 for f in facts if len(norm(f)) > 15 and norm(f) in nn),
            "assessment_valid": sum(1 for i in b["issues"] if i["assessment"].strip().lower() in ASSESS),
            "gaps": len(b["gaps"]), "brief": b}


def summary(rows):
    s = {}
    for m in dict.fromkeys(r["model"] for r in rows):
        rs = [r for r in rows if r["model"] == m]
        ok = [r for r in rs if r["parsed"]]
        tot = lambda k: sum(r.get(k, 0) for r in ok)
        s[m] = {"runs": len(rs), "parsed": len(ok), "median_secs": float(np.median([r["secs"] for r in rs])),
                "median_tokens_per_s": float(np.median([r["completion_tokens"] / r["secs"] for r in ok if r["secs"]])) if ok else None,
                "invalid_id_share": round(tot("invalid_ids") / max(1, tot("cited")), 3),
                "authority_use": round(tot("authorities_used") / max(1, tot("authorities_available")), 3),
                "facts_verbatim": round(tot("facts_verbatim") / max(1, tot("facts")), 3),
                "assessment_valid": round(tot("assessment_valid") / max(1, tot("issues")), 3),
                "issues_per_brief": round(tot("issues") / max(1, len(ok)), 2),
                "gaps_per_brief": round(tot("gaps") / max(1, len(ok)), 2)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(CANDIDATES))
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()
    assert os.environ.get("VOYAGER_NO_CACHE") == "1", "set VOYAGER_NO_CACHE=1 for honest timings"
    reg, nar, memo, cards, d, sc, later = setup()
    rows = [r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok" and r["authorities"]]
    random.Random(573).shuffle(rows)
    rows = rows[:args.n]
    heads = {r["case_id"]: (f"## CLIENT'S STORY\n\n{nar[r['case_id']]}\n\n## ISSUE MEMO\n\nIssues: "
                            f"{'; '.join(memo[r['case_id']]['issues'])}\nClaims: {'; '.join(memo[r['case_id']]['claims'])}")
             for r in rows}
    models = args.models.split(",")

    def run_model(m):      # one call at a time per model; models (separate backends) side by side
        out = []
        for r in rows:
            out.append(one(m, r, heads[r["case_id"]], nar[r["case_id"]]))
            print(m, r["case_id"], out[-1]["secs"], out[-1]["parsed"], flush=True)
        return out
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        got = [x for xs in pool.map(run_model, models) for x in xs]
    res = json.loads(EXP.read_text()) if EXP.exists() else {"runs": []}
    res["runs"] = [r for r in res["runs"] if r["model"] not in models] + [{k: v for k, v in g.items() if k != "brief"} for g in got]
    res["summary"] = summary(res["runs"])
    res["baseline"] = WRITER
    EXP.write_text(json.dumps(res, indent=1))
    with open(P / "data" / "writer_speed_runs.jsonl", "a") as f:
        f.write("".join(json.dumps(g) + "\n" for g in got))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
