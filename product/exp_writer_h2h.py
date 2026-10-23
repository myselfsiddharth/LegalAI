"""Head to head: the two strongest writer arms of exp_writer_quality.py, judged directly against each
other (glm-5-3, writer_judge.v1, both orders; a win needs the same pick both times), on the cases where
both produced a brief. Each was compared only with the old reference before; this asks which is better.

    python -m product.exp_writer_h2h
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from src import paths
from product.exp_writer_judge import judge
from product.guided_brief import setup, writer_body

P = paths.ROOT / "product"
A = ("deepseek-v4-1-flash", "brief.v5")
B = ("gemma4-31b-it", "brief.v5")


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    rows = {r["case_id"]: r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok"}
    runs = [json.loads(l) for l in open(P / "data" / "writer_quality_runs.jsonl")]
    br = {(r["model"], r["prompt"], r["case_id"]): r["brief"] for r in runs if r.get("brief")}
    cases = sorted(c for (m, p, c) in br if (m, p) == A and (*B, c) in br)

    def one(c):
        inp = writer_body(f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                          f"Claims: {'; '.join(memo[c]['claims'])}", rows[c]["propositions"], rows[c]["authorities"])
        a, b = br[(*A, c)], br[(*B, c)]
        v1, v2 = judge(inp, a, b), judge(inp, b, a)
        p1 = {"A": "deepseek", "B": "gemma"}.get(v1["better"], "tie")
        p2 = {"A": "gemma", "B": "deepseek"}.get(v2["better"], "tie")
        return {"case_id": c, "winner": p1 if p1 == p2 else "tie", "picks": [p1, p2],
                "faith_deepseek": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2,
                "faith_gemma": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2,
                "reasons": [v1.get("reason", ""), v2.get("reason", "")]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(one, cases))
    res = {"pairs": len(out), "a": " + ".join(A), "b": " + ".join(B), "judge": "glm-5-3, both orders",
           "deepseek_wins": sum(o["winner"] == "deepseek" for o in out), "gemma_wins": sum(o["winner"] == "gemma" for o in out),
           "ties_or_flips": sum(o["winner"] == "tie" for o in out),
           "faith_errors_deepseek": sum(o["faith_deepseek"] for o in out), "faith_errors_gemma": sum(o["faith_gemma"] for o in out)}
    (P / "experiments" / "writer_h2h.json").write_text(json.dumps(res, indent=1))
    with open(P / "data" / "writer_h2h_runs.jsonl", "w") as f:
        f.write("".join(json.dumps(o) + "\n" for o in out))
    print(json.dumps(res, indent=1))
    for o in out:
        print(o["case_id"], o["winner"], o["faith_deepseek"], o["faith_gemma"], "|", o["reasons"][0][:170])


if __name__ == "__main__":
    main()
