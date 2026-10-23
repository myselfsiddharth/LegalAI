"""The planner, chosen on quality alone.

The planner (prop_plan.v1, qwen3-235b) decides what a brief must establish -- 3 to 6 propositions, both
sides -- and proposes, from the top 12 precedents, the holding each would be cited for; only holdings
the verifier certifies reach the writer. So it bounds both what the brief argues and which authority it
can use. It has only ever seen each precedent's card.

Arms = planner model x prompt, on the 24 cases of exp_writer_quality.py, everything else held fixed:
the live ranking (200 candidates, card rerank, deep read; product.deep_read.order), verifier v2
(no display -- not what is measured), and a fixed writer (gemma4 + brief.v5; see WRITER for why not
deepseek).

  prop_plan.v1   cards only (shipped)
  prop_plan.v3   card + the deep read's one-line reason + the two judgment passages most related to
                 the memo's issues; asked to cover every memo issue and to ground holdings in the passages

Measured per arm: holdings proposed / certified, distinct certified authorities per brief, propositions
left without authority, usefulness of the certified authorities (exp_usefulness.rate: glm-5-3, blind,
card + four passages -- cached ratings reused), and the final brief pairwise against the REFERENCE arm
(qwen3-235b + prop_plan.v1 under the same fixed pipeline) by glm-5-3 in both orders.

    VOYAGER_TIMEOUT_S=900 VOYAGER_DEADLINE_S=1500 python -m product.exp_planner_quality
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from product.deep_read import issues_text, order as deep_order
from product.exp_usefulness import rate
from product.exp_writer_judge import judge
from product.guided_brief import later_for, plan_verify_write, setup, writer_body
from product.verifier_v2 import ACCEPT, best_passages, load_texts, verify_pair_v2

P = paths.ROOT / "product"
EXP = P / "experiments" / "planner_quality.json"
RUNS = P / "data" / "planner_quality_runs.jsonl"
# The writer is held fixed, so only the planner varies. It was deepseek-v4-1-flash (the best writer) until
# 2026-10-23 02:30: its 10-minute generations then failed with connection errors and 500 pages on Voyager
# (11 of 15 in two hours at 12 concurrent calls; short calls still answered). gemma4 + brief.v5 is the
# runner-up writer (16-0-8 against the reference, exp_writer_quality.py) and reliable.
WRITER = {"model": "gemma4-31b-it", "prompt": "brief.v5"}
REASONING = {"deepseek-v4-1-flash", "qwen35-397b-a17b"}
REF = ("qwen3-235b-a22b-instruct-2507", "prop_plan.v1")
ARMS = [REF, ("deepseek-v4-1-flash", "prop_plan.v1"), ("qwen35-397b-a17b", "prop_plan.v1"), ("gemma4-31b-it", "prop_plan.v1"),
        ("qwen3-235b-a22b-instruct-2507", "prop_plan.v3"), ("deepseek-v4-1-flash", "prop_plan.v3")]
TOP = 12


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    rows = [r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok" and r["authorities"]]
    random.Random(573).shuffle(rows)
    cases = [r["case_id"] for r in rows[:24]]
    C = json.loads((P / "data" / "candidates_deep500.json").read_text())
    S = json.loads((P / "data" / "rerank_scores_deep500.json").read_text())
    D, why = defaultdict(dict), {}
    for r in map(json.loads, open(P / "data" / "deep_read_qwen3-235b-a22b-instruct-2507_p200_c3_all.jsonl")):
        D[r["case_id"]][r["doc"]] = r["score"]
        why[(r["case_id"], r["doc"])] = r["why"]
    top = {c: [x for x in deep_order(C[c][:200], S[c], D[c]) if x in cards][:TOP] for c in cases}
    texts = load_texts({x for c in cases for x in top[c]})
    heads = {c: (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                 f"Claims: {'; '.join(memo[c]['claims'])}") for c in cases}

    def items_for(c, prompt):
        out = []
        for x in top[c]:
            it = (x, reg[x]["title"], cards[x])
            if prompt == "prop_plan.v3":
                ps = best_passages(texts.get(x, ""), issues_text(memo[c]), k=2) if texts.get(x) else []
                extra = (f"(why it ranks here) {why[(c, x)]} " if why.get((c, x)) else "") + \
                    " ".join(f"[{i}] {p[:600]}" for i, p in enumerate(ps, 1))
                it = it + (extra,)
            out.append(it)
        return out

    def run(arm, c):
        m, prompt = arm
        yq = reg[c]["year"]

        def verify(doc, holding):
            t = texts.get(doc)
            if not t:
                return {"certified": "no_text", "quote": ""}
            return verify_pair_v2(holding, reg[doc]["title"], t, later_for(later, doc, c, yq), display=False)
        planner = {"model": m, "max_tokens": 16000 if m in REASONING else 3000, "deadline_s": 1500 if m in REASONING else None}
        r = plan_verify_write(heads[c], items_for(c, prompt), verify, plan_prompt=prompt, planner=planner, writer=WRITER, workers=16)
        return {"model": m, "prompt": prompt, "case_id": c, **r}

    def run_arm(arm):          # cases of one arm in parallel, arms side by side
        # 2 at a time: with 6 per arm (~30 concurrent deepseek calls) the endpoint answered with 500 pages
        # and dropped connections -- 27 writer calls failed after four attempts. Successful calls are
        # cached, so a restart replays them.
        with ThreadPoolExecutor(max_workers=3) as pool:
            out = list(pool.map(lambda c: run(arm, c), cases))
        print(arm, "done", flush=True)
        return out
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        got = [x for xs in pool.map(run_arm, ARMS) for x in xs]

    # usefulness of every certified authority (cached where rated before)
    pairs = sorted({(g["case_id"], a["doc"]) for g in got if g["status"] == "ok" for a in g["authorities"]})
    with ThreadPoolExecutor(max_workers=16) as pool:
        rated = dict(zip(pairs, pool.map(lambda p: rate(nar[p[0]], memo[p[0]], reg[p[1]]["title"], cards.get(p[1]),
                                                             texts.get(p[1], ""))[0], pairs)))

    # final brief against the reference arm's brief for the same case
    ref = {g["case_id"]: g for g in got if (g["model"], g["prompt"]) == REF}

    def pair(g):
        c = g["case_id"]
        if (g["model"], g["prompt"]) == REF or g["status"] != "ok" or ref[c]["status"] != "ok":
            return g | {"winner": None}
        # each brief was written from its own planner's verified authorities: the judge sees both inputs,
        # labelled for the brief they belong to, swapped along with the briefs
        inp = writer_body(heads[c], g["propositions"], g["authorities"])
        rinp = writer_body(heads[c], ref[c]["propositions"], ref[c]["authorities"])
        lab = lambda a, b: f"INPUT FOR BRIEF A:\n{a}\n\nINPUT FOR BRIEF B (same story and memo; its own verified authorities):\n{b}"
        v1, v2 = judge(lab(rinp, inp), ref[c]["brief"], g["brief"]), judge(lab(inp, rinp), g["brief"], ref[c]["brief"])
        p1 = {"A": "ref", "B": "arm"}.get(v1["better"], "tie")
        p2 = {"A": "arm", "B": "ref"}.get(v2["better"], "tie")
        return g | {"winner": p1 if p1 == p2 else "tie",
                    "faith_ref": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2,
                    "faith_arm": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2}
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(pair, got))
    with open(RUNS, "w") as f:
        f.write("".join(json.dumps(g, default=str) + "\n" for g in got))

    res = {"n_cases": len(cases), "fixed": {"ranking": "deep read top 12", "verifier": "v2, no display", "writer": WRITER},
           "reference_arm": " + ".join(REF), "judge": "glm-5-3, both orders", "arms": {}}
    for arm in ARMS:
        g = [x for x in got if (x["model"], x["prompt"]) == arm]
        ok = [x for x in g if x["status"] == "ok"]
        checks = [ch for x in ok for ch in x["checks"] if ch.get("doc")]
        cert = [ch for ch in checks if ch["certified"] in ACCEPT]
        auth = [(x["case_id"], a["doc"]) for x in ok for a in x["authorities"]]
        u = [rated.get(p) for p in set(auth) if rated.get(p) is not None]
        props = [p for x in ok for p in x["propositions"]]
        res["arms"][" + ".join(arm)] = {
            "briefs": f"{len(ok)}/{len(g)}", "status": {s: sum(x["status"] == s for x in g) for s in {x["status"] for x in g}},
            "holdings_proposed": len(checks), "certified": len(cert), "certified_share": round(len(cert) / max(1, len(checks)), 3),
            "distinct_authorities_per_brief": round(len(set(auth)) / max(1, len(ok)), 2),
            "propositions_per_brief": round(len(props) / max(1, len(ok)), 2),
            "unsupported_propositions": sum(1 for p in props if not p["authorities"]),
            "authority_usefulness_mean": round(float(np.mean(u)), 3) if u else None,
            "authority_useful_share": round(float(np.mean([v >= 2 for v in u])), 3) if u else None,
            "authority_onpoint_share": round(float(np.mean([v == 3 for v in u])), 3) if u else None,
            **({"vs_ref": {k: sum(x.get("winner") == k for x in ok) for k in ("arm", "ref", "tie")},
                "faith_errors_arm": sum(x.get("faith_arm", 0) for x in ok), "faith_errors_ref": sum(x.get("faith_ref", 0) for x in ok)}
               if arm != REF else {})}
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
