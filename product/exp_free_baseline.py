"""The product against free general-purpose models, on the same client stories.

Every quality figure so far compared the product with its own earlier versions or with the court's own
citations. This is the first external comparison: the strongest general models served free on Voyager,
each given the client's story and issue memo and asked for a research brief citing Supreme Court
precedents from its own knowledge (brief_closed.v2) -- the way a lawyer uses a chatbot. One of them,
deepseek-v4-1-flash, is the product's own planner and writer, so the comparison also shows what the
pipeline adds to the same model.

The product's side is the live pipeline as it runs during the deepseek writer outage, a conservative
choice: deep-read ranking, deepseek planner, gemma4 + brief.v5 writer (the deepseek + prop_plan.v1 arm of
exp_planner_quality.py, same 24 cases).

Per system, mechanically:
  exists      the cited name matches a real Supreme Court judgment (brief.resolves, all 26,638;
              decided after the query still counts -- real law for a lawyer today)
  holds       verifier v2 on the judgment's text certifies the rule it is cited for (the product's
              citations are certified by construction, by the same verifier)
  useful      usefulness judge (exp_usefulness.rate) on every existing cited judgment
  court R     share of the court's own reachable citations that the brief cites
And pairwise against the product's brief (brief_compare.v1, glm-5-3, both orders), twice: unaided (the
judge cannot tell a convincing fabrication from a real case) and with each citation tagged with what the
mechanical check found -- what a lawyer who checks citations would know.

    VOYAGER_TIMEOUT_S=900 VOYAGER_DEADLINE_S=1500 python -m product.exp_free_baseline
"""
from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pydantic import BaseModel

from src import paths
from src.llm import client
from product.brief import party_tokens, resolves
from product.exp_usefulness import rate
from product.guided_brief import setup
from product.proposition_check import Brief as ClosedBrief
from product.verifier_v2 import ACCEPT, load_texts, verify_pair_v2

P = paths.ROOT / "product"
EXP = P / "experiments" / "free_baseline.json"
RUNS = P / "data" / "free_baseline_runs.jsonl"
JUDGE = "glm-5-3"
OURS = ("deepseek-v4-1-flash", "prop_plan.v1")       # arm of planner_quality_runs.jsonl
BASELINES = {"qwen3-235b-a22b-instruct-2507": {}, "gemma4-31b-it": {},
             "gpt-oss-120b": {"max_tokens": 16000, "deadline_s": 1500},
             "qwen35-397b-a17b": {"max_tokens": 16000, "deadline_s": 1500},
             "deepseek-v4-1-flash": {"max_tokens": 32000, "deadline_s": 1500, "attempts": 2}}
SLOW = {"deepseek-v4-1-flash", "qwen35-397b-a17b", "gpt-oss-120b"}


class V(BaseModel):
    faith_errors_A: float = 0
    faith_errors_B: float = 0
    better: str = "tie"
    reason: str = ""


def strip_date(t):
    return re.sub(r"\s+on \d{1,2} \w+,? \d{4}.*$", "", t)


def render(issues, tags):
    out = []
    for n, iss in enumerate(issues, 1):
        cites = "\n".join(f"    - {c['name']} -- cited for: {c['proposition']}" + (f"  [CHECK: {c['tag']}]" if tags else "")
                          for c in iss["cites"])
        out.append(f"ISSUE {n}: {iss['issue']}  [assessment: {iss['assessment']}]\n  FOR CLIENT: {iss['client_argument']}\n"
                   f"  OTHER SIDE: {iss['opponent_argument']}\n  PRECEDENTS:\n{cites or '    (none)'}")
    return "\n".join(out)


def compare(head, a, b, tags):
    body = f"{head}\n\n--- BRIEF A ---\n{render(a['issues'], tags)}\nGAPS: {' | '.join(a['gaps'])}\n\n" \
           f"--- BRIEF B ---\n{render(b['issues'], tags)}\nGAPS: {' | '.join(b['gaps'])}"
    r = client.complete([{"role": "system", "content": client.load_prompt("brief_compare.v1")}, {"role": "user", "content": body}],
                        model=JUDGE, json_schema=V, prompt_id="brief_compare.v1", max_tokens=4000)
    if r.parsed is None:
        return {"better": "tie"}
    v = r.parsed.model_dump()
    v["better"] = v["better"].strip().upper() if v["better"].strip().upper() in ("A", "B") else "tie"
    return v


def main():
    reg, nar, memo, cards, d, sc, later = setup()
    T = {c: set(v) for c, v in d["targets"].items()}
    ours = {g["case_id"]: g for g in map(json.loads, open(P / "data" / "planner_quality_runs.jsonl"))
            if (g["model"], g["prompt"]) == OURS and g["status"] == "ok"}
    cases = sorted(ours)
    heads = {c: (f"## CLIENT'S STORY\n\n{nar[c]}\n\n## ISSUE MEMO\n\nIssues: {'; '.join(memo[c]['issues'])}\n"
                 f"Claims: {'; '.join(memo[c]['claims'])}") for c in cases}

    # 1. closed-book briefs
    def write(m, c):
        kw = BASELINES[m]
        r = client.complete([{"role": "system", "content": client.load_prompt("brief_closed.v2")}, {"role": "user", "content": heads[c]}],
                            model=m, json_schema=ClosedBrief, prompt_id="brief_closed.v2", max_tokens=kw.get("max_tokens", 3000),
                            deadline_s=kw.get("deadline_s"), attempts=kw.get("attempts"))
        return {"model": m, "case_id": c, "brief": r.parsed.model_dump() if r.parsed is not None else None}

    def run_model(m):
        with ThreadPoolExecutor(max_workers=3 if m in SLOW else 8) as pool:
            out = list(pool.map(lambda c: write(m, c), cases))
        print(m, "briefs", sum(o["brief"] is not None for o in out), "/", len(out), flush=True)
        return out
    with ThreadPoolExecutor(max_workers=len(BASELINES)) as pool:
        closed = [x for xs in pool.map(run_model, BASELINES) for x in xs]

    # 2. resolve every cited name over the whole SC corpus
    meta = []
    for line in open(P / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        meta.append((r.get("ik_id") or r["doc_id"], r["title"], r["year"], party_tokens(r["title"])))

    def resolve(name):
        pt = party_tokens(name)
        hits = [(k, t, y) for k, t, y, tk in meta if pt & tk and resolves(name, t)]
        stems = {strip_date(t) for _, t, _ in hits}
        if not hits:
            return None, "not_found"
        if len(stems) > 1:
            return None, "ambiguous"                              # exists, but which judgment is unclear
        return hits[0][0], "exists"
    names = {cite["name"] for o in closed if o["brief"] for iss in o["brief"]["issues"] for cite in iss["precedents"] if cite.get("name")}
    with ThreadPoolExecutor(max_workers=8) as pool:
        res = dict(zip(names, pool.map(resolve, names)))

    # 3. verify existing citations against their judgment; rate usefulness (texts loaded only for those)
    title = {k: t for k, t, _, _ in meta} | {x: reg[x]["title"] for x in reg}
    want = {v[0] for v in res.values() if v[0]} | {a["doc"] for g in ours.values() for a in g["authorities"]}
    texts = load_texts(want)
    jobs = sorted({(o["case_id"], res[c["name"]][0], c["proposition"]) for o in closed if o["brief"]
                   for iss in o["brief"]["issues"] for c in iss["precedents"] if c.get("name") and res[c["name"]][0]})
    with ThreadPoolExecutor(max_workers=16) as pool:
        ver = dict(zip(jobs, pool.map(lambda j: verify_pair_v2(j[2], title[j[1]], texts.get(j[1], ""), display=False)["certified"]
                                      if texts.get(j[1]) else "no_text", jobs)))
    ours_docs = {(c, a["doc"]) for c, g in ours.items() for a in g["authorities"]}
    upairs = sorted({(j[0], j[1]) for j in jobs} | ours_docs)
    with ThreadPoolExecutor(max_workers=16) as pool:
        useful = dict(zip(upairs, pool.map(lambda p: rate(nar[p[0]], memo[p[0]], strip_date(title[p[1]]), cards.get(p[1]),
                                                              texts.get(p[1], ""))[0], upairs)))

    # 4. one normalised view of every brief: issues with cites {name, proposition, doc, tag}
    def tag_closed(c, cite):
        doc, st = res.get(cite.get("name", ""), (None, "not_found"))
        if st == "not_found":
            return doc, "NOT FOUND among Supreme Court judgments"
        if st == "ambiguous":
            return doc, "a judgment of this name exists; which one is unclear, holding not checked"
        v = ver.get((c, doc, cite["proposition"]))
        return doc, ("the judgment holds this" if v in ACCEPT else
                     "exists; its text does NOT SUPPORT this rule" if v == "NOT_SUPPORTED" else
                     "exists; holding could not be confirmed")
    views = {}
    for o in closed:
        if not o["brief"]:
            continue
        iss_out = []
        for iss in o["brief"]["issues"]:
            cites = []
            for cite in iss["precedents"]:
                doc, tag = tag_closed(o["case_id"], cite)
                cites.append({"name": cite.get("name", ""), "proposition": cite["proposition"], "doc": doc, "tag": tag,
                              "status": res.get(cite.get("name", ""), (None, "not_found"))[1],
                              "verdict": ver.get((o["case_id"], doc, cite["proposition"]))})
            iss_out.append({**iss, "cites": cites})
        views[(o["model"], o["case_id"])] = {"issues": iss_out, "gaps": o["brief"]["gaps"]}
    for c, g in ours.items():
        views[("product", c)] = {"issues": [{**iss, "cites": [{"name": strip_date(x["title"]), "proposition": x["holding"], "doc": x["doc"],
                                                                "tag": "the judgment holds this", "status": "exists", "verdict": x["verdict"]}
                                                               for x in iss["precedents"] if x.get("certified")]}
                                            for iss in g["brief"]["issues"]], "gaps": g["brief"]["gaps"]}

    # 5. pairwise against the product, both orders, unaided and tagged
    def pair(m, c):
        a, b = views[("product", c)], views[(m, c)]
        out = {}
        for tags in (False, True):
            v1, v2 = compare(heads[c], a, b, tags), compare(heads[c], b, a, tags)
            p1 = {"A": "product", "B": "baseline"}.get(v1["better"], "tie")
            p2 = {"A": "baseline", "B": "product"}.get(v2["better"], "tie")
            out["tagged" if tags else "unaided"] = {
                "winner": p1 if p1 == p2 else "tie",
                "faith_product": (v1.get("faith_errors_A", 0) + v2.get("faith_errors_B", 0)) / 2,
                "faith_baseline": (v1.get("faith_errors_B", 0) + v2.get("faith_errors_A", 0)) / 2,
                "reasons": [v1.get("reason", ""), v2.get("reason", "")]}
        return (m, c), out
    pjobs = [(m, c) for m in BASELINES for c in cases if (m, c) in views]
    with ThreadPoolExecutor(max_workers=8) as pool:
        pw = dict(pool.map(lambda j: pair(*j), pjobs))

    res_out = {"n_cases": len(cases), "product": "deep-read ranking + deepseek planner + gemma4 brief.v5 writer (planner_quality arm)",
               "baseline_prompt": "brief_closed.v2 (story + issue memo, cite from own knowledge)", "judge": f"{JUDGE}, both orders",
               "systems": {}}
    for sysname in ["product", *BASELINES]:
        vs = [(c, views[(sysname, c)]) for c in cases if (sysname, c) in views]
        cites = [(c, x) for c, v in vs for iss in v["issues"] for x in iss["cites"]]
        n = len(cites)
        exist = [(c, x) for c, x in cites if x["status"] != "not_found"]
        holds = [1 for c, x in cites if x["verdict"] in ACCEPT]
        u = [useful.get((c, x["doc"])) for c, x in cites if x["doc"] and useful.get((c, x["doc"])) is not None]
        rr = [len({x["doc"] for iss in v["issues"] for x in iss["cites"] if x["doc"]} & T[c]) / len(T[c]) for c, v in vs if T.get(c)]
        row = {"briefs": f"{len(vs)}/{len(cases)}", "citations": n, "citations_per_brief": round(n / max(1, len(vs)), 2),
               "exists": round(len(exist) / max(1, n), 3), "not_found": round(1 - len(exist) / max(1, n), 3),
               "verified_holds": round(len(holds) / max(1, n), 3),
               "status": dict(Counter(x["status"] for _, x in cites)),
               "verdicts_on_existing": dict(Counter(str(x["verdict"]) for _, x in exist)),
               "useful_share_of_rated": round(float(np.mean([v >= 2 for v in u])), 3) if u else None,
               "onpoint_share_of_rated": round(float(np.mean([v == 3 for v in u])), 3) if u else None,
               "court_cited_recall": round(float(np.mean(rr)), 3) if rr else None}
        if sysname != "product":
            for k in ("unaided", "tagged"):
                ps = [pw[(sysname, c)][k] for c in cases if (sysname, c) in pw]
                row[f"vs_product_{k}"] = {"product_wins": sum(p["winner"] == "product" for p in ps),
                                          "baseline_wins": sum(p["winner"] == "baseline" for p in ps),
                                          "ties": sum(p["winner"] == "tie" for p in ps),
                                          "faith_product": sum(p["faith_product"] for p in ps),
                                          "faith_baseline": sum(p["faith_baseline"] for p in ps)}
        res_out["systems"][sysname] = row
    EXP.write_text(json.dumps(res_out, indent=1))
    with open(RUNS, "w") as f:
        for (s, c), v in views.items():
            f.write(json.dumps({"system": s, "case_id": c, "view": v, "pairwise": pw.get((s, c))}) + "\n")
    print(json.dumps(res_out, indent=1))


if __name__ == "__main__":
    main()
