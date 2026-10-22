"""One legal point per holding (prop_plan.v2) against bundled holdings (prop_plan.v1), and the latency of
the verify step.

B9 found the judgment supports every certified planner holding but the quote shown covers a compound
holding fully only 8 times in 48. v2 asks the planner for single points. Same 30 held-out cases, same
candidates, same verifier with display; the quote judge (quote_check.v2) is the same for both arms, so
its strictness cancels in the comparison.

  default     v1 vs v2 on 30 cases: holdings proposed and certified, words per holding, compound
              markers, authorities per brief, unsupported propositions, first-quote and displayed-quote
              coverage, court-cited share
  --latency   5 further cases, cache reads off (VOYAGER_NO_CACHE=1 must be set), prop_plan.v1 (shipped),
              verify chains with 6 workers (the old setting) vs 16, one arm after the other
  --ci        paired case bootstrap of each arm against v1, from the saved runs (no calls)
  --latency --interleave   the same 5 cases, both settings back to back per case, order alternated
  --latency --display      the same 5 cases, 16 workers: quote display inline vs after writing (cited
                           authorities only), back to back per case; time to brief and total
                           (--modes after,concurrent: display started with the writer, every survivor)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src import paths
from product.guided_brief import guided, setup
from product.verifier_v2 import ACCEPT, load_texts

P = paths.ROOT / "product"
COMPOUND = re.compile(r"\b(and|especially|even if|as well as|including)\b", re.I)


def run_arm(cases, plan_prompt, workers, ctx, parallel=6, atomize=False, display="inline"):
    reg, nar, memo, cards, d, sc, later, texts = ctx

    def one(c):
        t = time.time()
        r = guided(c, reg, nar, memo, cards, d, sc, later, texts, plan_prompt=plan_prompt, workers=workers, atomize=atomize,
                   display=display)
        return {**r, "secs": round(time.time() - t, 1)}
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        return list(pool.map(one, cases))


def summarise(rows, targets):
    ok = [r for r in rows if r["status"] == "ok"]
    checks = [c for r in rows for c in r.get("checks", []) if c.get("doc")]
    cert = [c for c in checks if c["certified"] in ACCEPT]
    props = [p for r in rows for p in r.get("propositions", [])]
    auth = {(r["case_id"], a["doc"]) for r in ok for a in r["authorities"]}
    words = [len(c["holding"].split()) for c in checks]
    return {
        "briefs": len(ok), "holdings_proposed": len(checks),
        "certified": len(cert), "certified_share": round(len(cert) / max(1, len(checks)), 3),
        "words_per_holding": round(float(np.mean(words)), 1) if words else None,
        "compound_marker_share": round(sum(1 for c in checks if COMPOUND.search(c["holding"])) / max(1, len(checks)), 3),
        "distinct_authorities_per_brief": round(len(auth) / max(1, len(ok)), 2),
        "propositions": len(props), "unsupported_propositions": sum(1 for p in props if not p["authorities"]),
        "first_quote_shows_all": f"{sum(1 for c in cert if c.get('first_coverage') == 'YES')}/{len(cert)}",
        "displayed_quotes_show_all": f"{sum(1 for c in cert if c.get('quote_coverage') == 'YES')}/{len(cert)}",
        "displayed_coverage": dict(Counter(c.get("quote_coverage") for c in cert)),
        "court_cited_share": round(sum(1 for c, x in auth if x in targets.get(c, set())) / max(1, len(auth)), 4),
        "median_secs_per_brief": float(np.median([r["secs"] for r in rows])) if rows else None,
    }


def paired_ci(base="prop_plan.v1", n_boot=5000, seed=0):
    """Each arm against v1 on the same cases, resampling cases: first-quote and displayed coverage (share of
    certified holdings, percentage points) and unsupported propositions (count)."""
    arms = {}
    for r in map(json.loads, open(P / "data" / "atomic_holdings_runs.jsonl")):
        arms.setdefault(r["arm"], {})[r["case_id"]] = r

    def counts(r):
        cert = [c for c in r.get("checks", []) if c.get("doc") and c["certified"] in ACCEPT]
        return [sum(c.get("first_coverage") == "YES" for c in cert), sum(c.get("quote_coverage") == "YES" for c in cert),
                len(cert), sum(1 for p in r.get("propositions", []) if not p["authorities"])]
    cases = sorted(arms[base])
    A = np.array([counts(arms[base][c]) for c in cases])
    rng, out = np.random.default_rng(seed), {}
    for arm in (a for a in arms if a != base):
        B = np.array([counts(arms[arm][c]) for c in cases])

        def diff(ix):
            a, b = A[ix].sum(0), B[ix].sum(0)
            return [100 * (b[0] / b[2] - a[0] / a[2]), 100 * (b[1] / b[2] - a[1] / a[2]), float(b[3] - a[3])]
        pt = diff(np.arange(len(cases)))
        lo, hi = np.percentile([diff(rng.integers(0, len(cases), len(cases))) for _ in range(n_boot)], [2.5, 97.5], axis=0)
        out[arm] = {k: [round(pt[i], 1), round(lo[i], 1), round(hi[i], 1)]
                    for i, k in enumerate(["first_quote_pp", "displayed_pp", "unsupported_props"])}
    return out


def keep_old(res, key):
    """Runs before 2026-10-21 22:45 were served partly from Voyager's proxy cache (identical requests in a
    back-to-back pair answered in ~0.07 s); keep them, labelled, rather than overwrite."""
    if key in res and "proxy_cache_bypassed" not in res[key]:
        res[key + "_proxy_cached"] = res.pop(key)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--latency", action="store_true")
    ap.add_argument("--interleave", action="store_true", help="with --latency: each case under both settings back to back")
    ap.add_argument("--display", action="store_true", help="with --latency: two quote-display orders, 16 workers")
    ap.add_argument("--modes", default="inline,after", help="with --display: two of inline, after, concurrent")
    ap.add_argument("--atomize", action="store_true", help="add the enforced holding_core arm to the saved results")
    ap.add_argument("--ci", action="store_true", help="paired case bootstrap of each arm against v1 from the saved runs")
    args = ap.parse_args()
    if args.ci:
        res = json.loads((P / "experiments" / "atomic_holdings.json").read_text())
        res["paired_vs_v1 [point, 2.5%, 97.5%]"] = paired_ci()
        (P / "experiments" / "atomic_holdings.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res["paired_vs_v1 [point, 2.5%, 97.5%]"], indent=1))
        return
    reg, nar, memo, cards, d, sc, later = setup()
    targets = {c: set(v) for c, v in d["targets"].items()}
    allc = sorted(c for c in d["candidates"] if c in nar and c in memo)
    random.Random(573).shuffle(allc)
    if args.latency:
        assert os.environ.get("VOYAGER_NO_CACHE") == "1", "set VOYAGER_NO_CACHE=1 for an honest timing"
        cases = allc[args.n:args.n + 5]
        texts = load_texts({x for c in cases for x in d["candidates"][c]["memo"]})
        ctx = (reg, nar, memo, cards, d, sc, later, texts)
        out = P / "experiments" / "verify_latency.json"
        if args.display:
            # display inline (every holding's quote check between verifying and writing) against display after
            # writing for cited authorities only; same 5 cases, back to back, order alternated
            m1, m2 = args.modes.split(",")
            key = "display_after_writing" if (m1, m2) == ("inline", "after") else f"display_{m1}_vs_{m2}"
            res = keep_old(json.loads(out.read_text()), key)
            pairs, runs = [], []
            for i, c in enumerate(cases):
                p = {"case_id": c}
                for mode in ((m1, m2) if i % 2 == 0 else (m2, m1)):
                    r = run_arm([c], "prop_plan.v1", 16, ctx, parallel=1, display=mode)[0]
                    ck = r.get("clock_s", {})
                    cited = {(x["doc"], x["holding"]) for iss in r.get("brief", {}).get("issues", [])
                             for x in iss["precedents"] if x.get("certified")}
                    byk = {(ch.get("doc"), ch["holding"]): ch for ch in r.get("checks", [])}
                    cov = [byk[k].get("quote_coverage") for k in cited if k in byk]
                    p[mode] = {"total_s": r["secs"], "status": r["status"],
                               "brief_ready_s": round(ck.get("plan", 0) + ck.get("verify", 0) + ck.get("write", 0), 1),
                               "clock_s": ck, "authorities": len(r.get("authorities", [])), "cited": len(cited),
                               "holdings_displayed": sum(1 for ch in r.get("checks", []) if ch.get("quote_coverage")),
                               "cited_coverage": dict(Counter(cov))}
                    runs.append({"case_id": c, "mode": mode, **r})
                print(p, flush=True)
                pairs.append(p)
            ok = [q for q in pairs if q[m1]["status"] == q[m2]["status"] == "ok"]

            def med(m, k):
                return float(np.median([q[m][k] for q in ok]))
            cov = {m: Counter() for m in (m1, m2)}
            for q in ok:
                for m in cov:
                    cov[m].update(q[m]["cited_coverage"])
            res[key] = {
                "pairs": pairs, "n_ok": len(ok), "proxy_cache_bypassed": True,
                "median_brief_ready_s": {m: med(m, "brief_ready_s") for m in (m1, m2)},
                "median_total_s": {m: med(m, "total_s") for m in (m1, m2)},
                "holdings_displayed": {m: sum(q[m]["holdings_displayed"] for q in ok) for m in cov},
                "cited_coverage": {m: dict(c) for m, c in cov.items()}}
            out.write_text(json.dumps(res, indent=1))
            with open(P / "data" / ("display_latency_runs.jsonl" if key == "display_after_writing" else f"{key}_runs.jsonl"), "w") as f:
                f.write("".join(json.dumps(x) + "\n" for x in runs))
            print(json.dumps({k: v for k, v in res[key].items() if k != "pairs"}, indent=1))
            return
        if args.interleave:
            # the sequential run had a faster endpoint during its second arm (median call 28 s -> 21 s), so run
            # each case under both settings back to back, alternating which goes first, and keep the clock
            res = keep_old(json.loads(out.read_text()), "interleaved")
            pairs = []
            for i, c in enumerate(cases):
                p = {"case_id": c}
                for w in ((6, 16) if i % 2 == 0 else (16, 6)):
                    t0 = time.time()
                    p[f"w{w}"] = run_arm([c], "prop_plan.v1", w, ctx, parallel=1)[0]["secs"]
                    p[f"w{w}_window"] = [round(t0, 1), round(time.time(), 1)]
                print(p, flush=True)
                pairs.append(p)
            ratio = [p["w16"] / p["w6"] for p in pairs]
            res["interleaved"] = {"pairs": pairs, "median_w6": float(np.median([p["w6"] for p in pairs])),
                                  "median_w16": float(np.median([p["w16"] for p in pairs])),
                                  "median_ratio_w16_over_w6": float(np.median(ratio)),
                                  "faster_with_16": sum(r < 1 for r in ratio), "proxy_cache_bypassed": True}
            out.write_text(json.dumps(res, indent=1))
            print(json.dumps(res["interleaved"], indent=1))
            return
        res = {}
        for w in (6, 16):
            rows = run_arm(cases, "prop_plan.v1", w, ctx, parallel=1)   # one brief at a time, as a user would; the shipped planner
            res[f"workers_{w}"] = {"secs": [r["secs"] for r in rows], "median": float(np.median([r["secs"] for r in rows]))}
            print(w, res[f"workers_{w}"], flush=True)
        out.write_text(json.dumps(res, indent=1))
        return
    cases = allc[:args.n]
    texts = load_texts({x for c in cases for x in d["candidates"][c]["memo"]})
    ctx = (reg, nar, memo, cards, d, sc, later, texts)
    if args.atomize:
        res = json.loads((P / "experiments" / "atomic_holdings.json").read_text())
        rows = run_arm(cases, "prop_plan.v2", 16, ctx, atomize=True)
        s = summarise(rows, targets)
        checks = [c for r in rows for c in r.get("checks", []) if c.get("doc")]
        s["holdings_rewritten"] = sum(1 for c in checks if "holding_planned" in c)
        res["prop_plan.v2+holding_core"] = s
        with open(P / "data" / "atomic_holdings_runs.jsonl", "a") as f:
            f.write("".join(json.dumps({"arm": "prop_plan.v2+holding_core", **r}) + "\n" for r in rows))
        (P / "experiments" / "atomic_holdings.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(s, indent=1))
        return
    res, keep = {"cases": len(cases)}, {}
    for arm in ("prop_plan.v1", "prop_plan.v2"):
        rows = run_arm(cases, arm, 16, ctx)
        keep[arm] = rows
        res[arm] = summarise(rows, targets)
        print(arm, json.dumps(res[arm]), flush=True)
    (P / "data" / "atomic_holdings_runs.jsonl").write_text(
        "".join(json.dumps({"arm": a, **r}) + "\n" for a, rows in keep.items() for r in rows))
    (P / "experiments" / "atomic_holdings.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
