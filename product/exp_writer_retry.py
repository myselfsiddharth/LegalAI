"""The deepseek-v4-1-flash briefs that did not parse in exp_writer_quality.py (5 of 24) hit the
16,000-token cap -- 14 of its 33 calls reached it. Rewritten here with a 32,000-token budget and judged
the same way (glm-5-3, writer_judge.v1, both orders) against the reference and against gemma4 + brief.v5,
so deepseek's record covers all 24 cases. Results are added to writer_quality.json and writer_h2h.json.

    VOYAGER_TIMEOUT_S=900 VOYAGER_DEADLINE_S=1500 python -m product.exp_writer_retry
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from src import paths
from src.llm import client
from product.exp_writer_judge import judge
from product.exp_writer_quality import mech
from product.guided_brief import BriefV3, setup, writer_body

P = paths.ROOT / "product"
M = "deepseek-v4-1-flash"


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    rows = {r["case_id"]: r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok"}
    runs = [json.loads(l) for l in open(P / "data" / "writer_quality_runs.jsonl")]
    gemma = {r["case_id"]: r["brief"] for r in runs if r["model"] == "gemma4-31b-it" and r["prompt"] == "brief.v5" and r.get("brief")}
    failed = [r["case_id"] for r in runs if r["model"] == M and not r["parsed"]]

    def one(c):
        inp = writer_body(f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                          f"Claims: {'; '.join(memo[c]['claims'])}", rows[c]["propositions"], rows[c]["authorities"])
        r = client.complete([{"role": "system", "content": client.load_prompt("brief.v5")}, {"role": "user", "content": inp}],
                            model=M, json_schema=BriefV3, prompt_id="brief.v5", max_tokens=32000, deadline_s=1500)
        if r.parsed is None:
            return {"case_id": c, "parsed": False, "completion_tokens": r.completion_tokens}
        b = r.parsed.model_dump()
        out = {"case_id": c, "parsed": True, "completion_tokens": r.completion_tokens, **mech(b, rows[c], nar[c], len(memo[c]["issues"]))}
        for name, other in (("ref", rows[c]["brief"]), ("gemma", gemma[c])):
            v1, v2 = judge(inp, other, b), judge(inp, b, other)
            p1 = {"A": name, "B": "deepseek"}.get(v1["better"], "tie")
            p2 = {"A": "deepseek", "B": name}.get(v2["better"], "tie")
            out[f"vs_{name}"] = {"winner": p1 if p1 == p2 else "tie",
                                 "faith_deepseek": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2,
                                 f"faith_{name}": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2}
        return out
    with ThreadPoolExecutor(max_workers=5) as pool:
        got = list(pool.map(one, failed))
    q = json.loads((P / "experiments" / "writer_quality.json").read_text())
    q["deepseek_retry_32k"] = {"cases": failed, "parsed": sum(g["parsed"] for g in got),
                               "completion_tokens": [g["completion_tokens"] for g in got],
                               "vs_ref": {k: sum(g["vs_ref"]["winner"] == k for g in got if g["parsed"]) for k in ("deepseek", "ref", "tie")},
                               "faith_errors": {"deepseek": sum(g["vs_ref"]["faith_deepseek"] for g in got if g["parsed"]),
                                                "ref": sum(g["vs_ref"]["faith_ref"] for g in got if g["parsed"])},
                               "memo_coverage": [g.get("coverage") for g in got]}
    (P / "experiments" / "writer_quality.json").write_text(json.dumps(q, indent=1))
    h = json.loads((P / "experiments" / "writer_h2h.json").read_text())
    h["deepseek_retry_32k"] = {"vs_gemma": {k: sum(g["vs_gemma"]["winner"] == k for g in got if g["parsed"]) for k in ("deepseek", "gemma", "tie")},
                               "faith_errors": {"deepseek": sum(g["vs_gemma"]["faith_deepseek"] for g in got if g["parsed"]),
                                                "gemma": sum(g["vs_gemma"]["faith_gemma"] for g in got if g["parsed"])}}
    (P / "experiments" / "writer_h2h.json").write_text(json.dumps(h, indent=1))
    with open(P / "data" / "writer_retry_runs.jsonl", "w") as f:
        f.write("".join(json.dumps(g) + "\n" for g in got))
    print(json.dumps({"quality": q["deepseek_retry_32k"], "h2h": h["deepseek_retry_32k"]}, indent=1))


if __name__ == "__main__":
    main()
