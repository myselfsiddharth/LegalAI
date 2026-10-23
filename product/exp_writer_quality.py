"""The best brief writer when time does not matter.

exp_writer.py / exp_writer_judge.py chose a writer partly for speed. Here only quality counts. 24
held-out cases (seed-573 shuffle of the stored verify-first runs; the first 12 are the earlier ones),
identical writer input (writer_body), arms = writer x prompt:

  brief.v3   the prompt every brief so far was written with
  brief.v5   v3 + a coverage rule (one issue per memo issue) + four faithfulness rules, one per error
             class the blind read found (invented facts, stretched authorities, unsupported law as
             settled, the opponent's point argued for the client)

Reasoning models get 16,000 tokens and a 15-minute deadline. qwen3-235b-thinking was dropped after 9
of 24 cases (2 wins, 2 losses, 4 ties, 1 unparsed; calls of 20-40 minutes, one 37-minute call that did
not parse) -- not usable as a writer; minimax-m3 produced no parsed brief in 18 tries and stays in the
table as such. A restart without VOYAGER_NO_CACHE replays finished briefs and judgments from cache. Each arm's brief is judged pairwise
against the REFERENCE -- qwen3-235b-instruct + brief.v3, the brief stored for that case -- by glm-5-3
(writer_judge.v1) in both orders; a win needs the same pick both times. Mechanical: parse rate,
invalid ids, memo issues covered (issues written / issues in the memo, capped at 1), verbatim facts.

    VOYAGER_NO_CACHE=1 VOYAGER_TIMEOUT_S=600 VOYAGER_DEADLINE_S=900 python -m product.exp_writer_quality
"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from src.llm import client
from product.brief import norm
from product.exp_writer import ASSESS
from product.exp_writer_judge import judge
from product.guided_brief import BriefV3, setup, writer_body

P = paths.ROOT / "product"
EXP = P / "experiments" / "writer_quality.json"
RUNS = P / "data" / "writer_quality_runs.jsonl"
REASONING = {"qwen3-235b-a22b-thinking-2507", "qwen35-397b-a17b", "deepseek-v4-1-flash"}
ARMS = [("gemma4-31b-it", "brief.v3"), ("gemma4-31b-it", "brief.v5"),
        ("qwen3-235b-a22b-instruct-2507", "brief.v5"),
        ("qwen35-397b-a17b", "brief.v5"), ("minimax-m3", "brief.v5"), ("deepseek-v4-1-flash", "brief.v5")]


def write(model, pid, inp):
    t = time.time()
    r = client.complete([{"role": "system", "content": client.load_prompt(pid)}, {"role": "user", "content": inp}],
                        model=model, json_schema=BriefV3, prompt_id=pid,
                        max_tokens=16000 if model in REASONING else 3000)
    return (r.parsed.model_dump() if r.parsed is not None else None), round(time.time() - t, 1)


def mech(b, row, nar, n_memo):
    ids = {a["id"] for a in row["authorities"]}
    cited = [p["id"].strip() for i in b["issues"] for p in i["precedents"]]
    facts = [f for i in b["issues"] for f in i["facts"]]
    nn = norm(nar)
    return {"issues": len(b["issues"]), "memo_issues": n_memo, "coverage": min(1.0, len(b["issues"]) / max(1, n_memo)),
            "invalid_ids": sum(1 for c in cited if c not in ids), "cited": len(cited),
            "facts": len(facts), "facts_verbatim": sum(1 for f in facts if len(norm(f)) > 15 and norm(f) in nn),
            "assessment_valid": sum(1 for i in b["issues"] if i["assessment"].strip().lower() in ASSESS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    args = ap.parse_args()
    reg, nar, memo, cards, d, sc, later = setup()
    rows = [r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok" and r["authorities"]]
    random.Random(573).shuffle(rows)
    rows = rows[:args.n]
    inputs = {r["case_id"]: writer_body(
        f"## CLIENT'S STORY\n\n{nar[r['case_id']]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[r['case_id']]['issues'])}\n"
        f"Claims: {'; '.join(memo[r['case_id']]['claims'])}", r["propositions"], r["authorities"]) for r in rows}

    def run_arm(arm):                      # one call at a time per arm; arms side by side
        m, pid = arm
        out = []
        for r in rows:
            c = r["case_id"]
            b, secs = write(m, pid, inputs[c])
            rec = {"model": m, "prompt": pid, "case_id": c, "secs": secs, "parsed": b is not None}
            if b is not None:
                rec |= mech(b, r, nar[c], len(memo[c]["issues"]))
                v1, v2 = judge(inputs[c], r["brief"], b), judge(inputs[c], b, r["brief"])
                p1 = {"A": "ref", "B": "arm"}.get(v1["better"], "tie")
                p2 = {"A": "arm", "B": "ref"}.get(v2["better"], "tie")
                rec |= {"winner": p1 if p1 == p2 else "tie",
                        "faith_ref": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2,
                        "faith_arm": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2,
                        "reasons": [v1.get("reason", ""), v2.get("reason", "")], "brief": b}
            print(m, pid, c, secs, rec.get("winner"), flush=True)
            out.append(rec)
        return out
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        got = [x for xs in pool.map(run_arm, ARMS) for x in xs]
    with open(RUNS, "w") as f:
        f.write("".join(json.dumps(g) + "\n" for g in got))

    ref_cov = [min(1.0, len(r["brief"]["issues"]) / max(1, len(memo[r["case_id"]]["issues"]))) for r in rows]
    res = {"n_cases": len(rows), "reference": "qwen3-235b-a22b-instruct-2507 + brief.v3 (stored)", "judge": "glm-5-3, both orders",
           "reference_memo_coverage": round(float(np.mean(ref_cov)), 3), "arms": {}}
    for m, pid in ARMS:
        g = [x for x in got if x["model"] == m and x["prompt"] == pid]
        ok = [x for x in g if x["parsed"]]
        res["arms"][f"{m} + {pid}"] = {
            "parsed": f"{len(ok)}/{len(g)}", "median_secs": float(np.median([x["secs"] for x in g])),
            "arm_wins": sum(x["winner"] == "arm" for x in ok), "ref_wins": sum(x["winner"] == "ref" for x in ok),
            "ties": sum(x["winner"] == "tie" for x in ok),
            "faith_errors_arm": sum(x["faith_arm"] for x in ok), "faith_errors_ref": sum(x["faith_ref"] for x in ok),
            "memo_coverage": round(float(np.mean([x["coverage"] for x in ok])), 3) if ok else None,
            "invalid_ids": sum(x["invalid_ids"] for x in ok),
            "facts_verbatim": round(sum(x["facts_verbatim"] for x in ok) / max(1, sum(x["facts"] for x in ok)), 3)}
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
