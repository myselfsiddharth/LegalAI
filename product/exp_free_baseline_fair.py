"""A time-fair re-judging of the product against deepseek-v4-1-flash answering from memory.

exp_free_baseline_leak.py: 14% of deepseek's closed-book citations are to judgments a lawyer could not
have had when the dispute arose -- the client's own case (4 of 20 briefs) or later decisions -- because
the test stories retell real decided cases. The product retrieves only earlier judgments. Here those
citations are tagged as unavailable, and the product is represented twice:

  product (gemma writer)      as in exp_free_baseline.py: deep read + deepseek planner + gemma4 writer
  product (deepseek writer)   the deepseek + brief.v5 briefs of exp_writer_quality.py / exp_writer_retry.py
                              (qwen3-235b planner, card-rerank top 12) -- the product's best writer

Judged by brief_compare.v1 (glm-5-3, both orders), unaided and with time-fair CHECK tags.

    python -m product.exp_free_baseline_fair
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from src import paths
from product.brief import party_tokens, resolves
from product.exp_free_baseline import compare, strip_date
from product.guided_brief import setup

P = paths.ROOT / "product"
BASE = "deepseek-v4-1-flash"


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    runs = {(r["system"], r["case_id"]): r for r in map(json.loads, open(P / "data" / "free_baseline_runs.jsonl"))}
    cases = sorted(c for (s, c) in runs if s == BASE)
    heads = {c: (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                 f"Claims: {'; '.join(memo[c]['claims'])}") for c in cases}
    meta = []
    for line in open(P / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        meta.append((r.get("ik_id") or r["doc_id"], r["title"], r["year"], party_tokens(r["title"])))

    def when(case, name):
        yq, own = reg[case]["year"], re.sub(r"\s+on \d.*$", "", reg[case]["title"])
        hits = [(k, y) for k, t, y, tk in meta if party_tokens(name) & tk and resolves(name, t)]
        if hits and (any(k == case for k, _ in hits) or resolves(name, own)):
            return "NOT AVAILABLE: this is the decision in the client's own dispute, which a lawyer advising now would not have"
        if hits and all(y >= yq for _, y in hits):
            return "NOT AVAILABLE: decided after this dispute arose"
        return None
    base = {}
    for c in cases:
        v = json.loads(json.dumps(runs[(BASE, c)]["view"]))
        for iss in v["issues"]:
            for x in iss["cites"]:
                t = when(c, x["name"]) if x["status"] != "not_found" else None
                if t:
                    x["tag"] = t
        base[c] = v

    # the product's deepseek-written briefs, mapped from A-ids to the authority's name and verified holding
    guided = {r["case_id"]: r for r in map(json.loads, open(P / "data" / "guided_briefs.jsonl")) if r["status"] == "ok"}
    ds = {r["case_id"]: r["brief"] for r in map(json.loads, open(P / "data" / "writer_quality_runs.jsonl"))
          if r["model"] == BASE and r.get("brief")}
    from src.llm import client
    from product.guided_brief import BriefV3, writer_body
    for c in cases:     # the 5 rewritten at 32k (exp_writer_retry.py keeps metrics, not briefs): replay from cache
        if c not in ds and c in guided:
            inp = writer_body(heads[c], guided[c]["propositions"], guided[c]["authorities"])
            r = client.complete([{"role": "system", "content": client.load_prompt("brief.v5")}, {"role": "user", "content": inp}],
                                model=BASE, json_schema=BriefV3, prompt_id="brief.v5", max_tokens=32000, deadline_s=1500)
            if r.parsed is not None:
                ds[c] = r.parsed.model_dump()

    def view_ds(c):
        byid = {a["id"]: a for a in guided[c]["authorities"]}
        return {"issues": [{**iss, "cites": [{"name": strip_date(byid[p["id"]]["title"]), "proposition": byid[p["id"]]["holding"],
                                              "tag": "the judgment holds this"} for p in iss["precedents"] if p["id"] in byid]}
                           for iss in ds[c]["issues"]], "gaps": ds[c]["gaps"]}
    products = {"product (gemma writer)": {c: runs[("product", c)]["view"] for c in cases},
                "product (deepseek writer)": {c: view_ds(c) for c in cases if c in ds}}

    def pair(name, c):
        a, b = products[name][c], base[c]
        out = {}
        for tags in (False, True):
            v1, v2 = compare(heads[c], a, b, tags), compare(heads[c], b, a, tags)
            p1 = {"A": "product", "B": "baseline"}.get(v1["better"], "tie")
            p2 = {"A": "baseline", "B": "product"}.get(v2["better"], "tie")
            out["time_fair_tagged" if tags else "unaided"] = {"winner": p1 if p1 == p2 else "tie",
                                                              "reasons": [v1.get("reason", ""), v2.get("reason", "")]}
        return name, c, out
    jobs = [(n, c) for n in products for c in products[n]]
    with ThreadPoolExecutor(max_workers=8) as pool:
        got = list(pool.map(lambda j: pair(*j), jobs))
    res = {"baseline": f"{BASE} closed-book (brief_closed.v2)", "judge": "glm-5-3, both orders", "products": {}}
    for n in products:
        g = [o for nn, _, o in got if nn == n]
        res["products"][n] = {"pairs": len(g), **{k: {w: sum(o[k]["winner"] == w for o in g) for w in ("product", "baseline", "tie")}
                                                for k in ("unaided", "time_fair_tagged")}}
    res["unavailable_citations_tagged"] = sum(1 for v in base.values() for iss in v["issues"] for x in iss["cites"] if x["tag"].startswith("NOT AVAILABLE"))
    (P / "experiments" / "free_baseline_fair.json").write_text(json.dumps(res, indent=1))
    with open(P / "data" / "free_baseline_fair_runs.jsonl", "w") as f:
        f.write("".join(json.dumps({"product": n, "case_id": c, **o}) + "\n" for n, c, o in got))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
