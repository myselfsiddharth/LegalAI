"""Is a fast writer as good as qwen3-235b? Pairwise, blind, both orders.

exp_writer.py showed the fast writers pass every mechanical check (parse, valid ids, verbatim facts) at
a quarter of the time. That says nothing about whether the brief is right. Each candidate brief is
paired with the shipped writer's brief for the same input (product/data/guided_briefs.jsonl, written by
brief.v3 from the identical writer_body), and judged by a model of neither family (glm-5-3,
writer_judge.v1) in BOTH orders; a pair counts as a win only if the judge picks the same brief both
times, otherwise a tie. Faithfulness errors are averaged over the two orders.

The judge is an AI and is reported as such. Its agreement with a blind AI read of the first 12
qwen3-30b pairs (claude-opus-5-5, product/data/writer_judge_gold.jsonl) is reported beside it.

    python -m product.exp_writer_judge
"""
from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel

from src import paths
from src.llm import client
from product.guided_brief import setup, writer_body

P = paths.ROOT / "product"
EXP = P / "experiments" / "writer_judge.json"
JUDGE = "glm-5-3"
CANDS = ("qwen3-30b-a3b-instruct-2507", "gemma4-31b-it")


class Verdict(BaseModel):
    faith_errors_A: float = 0
    faith_errors_B: float = 0
    better: str = "tie"
    reason: str = ""


def render(b: dict) -> str:
    """Provisions are left out: the stored baseline briefs have none, so they would unblind the pair."""
    out = []
    for i, iss in enumerate(b["issues"], 1):
        out.append(f"ISSUE {i}: {iss['issue']}  [assessment: {iss['assessment']}]\n  FOR CLIENT: {iss['client_argument']}\n"
                   f"  OTHER SIDE: {iss['opponent_argument']}\n  CITES: {', '.join(p['id'] for p in iss['precedents'])}\n"
                   "  FACTS: " + " | ".join(iss["facts"]))
    out.append("GAPS: " + " | ".join(b.get("gaps", [])))
    return "\n".join(out)


def judge(inp: str, a: dict, b: dict) -> dict:
    r = client.complete([{"role": "system", "content": client.load_prompt("writer_judge.v1")},
                         {"role": "user", "content": f"--- INPUT ---\n{inp}\n\n--- BRIEF A ---\n{render(a)}\n\n--- BRIEF B ---\n{render(b)}"}],
                        model=JUDGE, json_schema=Verdict, prompt_id="writer_judge.v1", max_tokens=4000)
    if not r.ok or r.parsed is None:
        return {"better": "no_answer"}
    v = r.parsed.model_dump()
    v["better"] = v["better"].strip().upper() if v["better"].strip().upper() in ("A", "B") else "tie"
    return v


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    rows = {r["case_id"]: r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok"}
    cand = {}
    for r in map(json.loads, open(P / "data" / "writer_speed_runs.jsonl")):
        if r["model"] in CANDS and r.get("brief"):
            cand[(r["model"], r["case_id"])] = r["brief"]       # the latest run per (model, case)
    jobs = []
    for (m, c), b in sorted(cand.items()):
        head = (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                f"Claims: {'; '.join(memo[c]['claims'])}")
        inp = writer_body(head, rows[c]["propositions"], rows[c]["authorities"])
        jobs.append({"model": m, "case_id": c, "inp": inp, "base": rows[c]["brief"], "cand": b})

    def one(j):
        v1 = judge(j["inp"], j["base"], j["cand"])        # base as A
        v2 = judge(j["inp"], j["cand"], j["base"])        # base as B
        p1 = {"A": "base", "B": "cand"}.get(v1["better"], "tie")
        p2 = {"A": "cand", "B": "base"}.get(v2["better"], "tie")
        return {"model": j["model"], "case_id": j["case_id"], "pick_base_first": p1, "pick_cand_first": p2,
                "winner": p1 if p1 == p2 else "tie",
                "faith_base": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2,
                "faith_cand": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2,
                "reasons": [v1.get("reason", ""), v2.get("reason", "")]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(one, jobs))

    res = {"judge": JUDGE, "prompt": "writer_judge.v1", "baseline": "qwen3-235b-a22b-instruct-2507", "per_model": {}}
    for m in CANDS:
        o = [x for x in out if x["model"] == m]
        res["per_model"][m] = {"pairs": len(o),
                               "base_wins": sum(x["winner"] == "base" for x in o),
                               "cand_wins": sum(x["winner"] == "cand" for x in o),
                               "ties_or_order_flips": sum(x["winner"] == "tie" for x in o),
                               "faith_errors_base": sum(x["faith_base"] for x in o),
                               "faith_errors_cand": sum(x["faith_cand"] for x in o)}
    gold = {(g["model"], g["case_id"]): g for g in map(json.loads, open(P / "data" / "writer_judge_gold.jsonl"))}
    both = [(gold[(x["model"], x["case_id"])]["winner"], x["winner"]) for x in out if (x["model"], x["case_id"]) in gold]
    res["agreement_with_blind_ai_read"] = {"pairs": len(both), "same_winner": sum(a == b for a, b in both),
                                           "judge_tie_or_flip": sum(b == "tie" for _, b in both),
                                           "opposite": sum(a != b and b != "tie" for a, b in both)}
    EXP.write_text(json.dumps(res, indent=1))
    with open(P / "data" / "writer_judge_runs.jsonl", "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in out))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
