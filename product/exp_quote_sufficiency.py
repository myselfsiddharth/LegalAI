"""B9: does the quote a lawyer sees show the holding it is attached to?

Two blind AI-labelled sets separate the two questions B9 conflated:

  judgment support   product/data/verifier_gold_planner.jsonl -- 58 planner-written holdings labelled
                     S / P / N from eight passages each (what the verifier reads). Verifier v2
                     certified 48, all labelled S: no false certification at the judgment level.
  quote sufficiency  the 20-holding audit of §guided -- each certified holding read against ONLY the
                     quote that certified it: 15 clean, 3 overclaimed, 2 not shown.

So the failure is in what is displayed, not what is decided. `display_evidence` checks the quote with
a model that has not read the judgment (quote_check.v1, gpt-oss-120b), re-picks up to two spans of the
Court's words if needed (quote_pick.v1, glm-5-3), and downgrades to PARTIAL when nothing visible shows
the holding.

  1. validate quote_check on the 20 audited holdings (does it agree with the audit?)
  2. run display_evidence on the 48 gold-certified holdings: how often the first quote suffices, how
     often a re-pick fixes it, how often a holding labelled S is downgraded (the cost)
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from src import paths
from product.guided_brief import later_for
from product.verifier_v2 import ACCEPT, display_evidence, evidence, load_texts, quote_ok

P = paths.ROOT / "product"
import sys
V = sys.argv[1] if len(sys.argv) > 1 else "v2"
EXP = P / "experiments" / f"quote_sufficiency_{V}.json"
AUDIT = {0: "PARTLY", 1: "PARTLY", 3: "NO", 4: "NO", 16: "PARTLY"}   # every other audited item: YES


def main() -> None:
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    rows = [json.loads(l) for l in open(P / "data" / "guided_briefs.jsonl")]
    later = defaultdict(list)
    for p in map(json.loads, open(P / "data" / "citedfor_passages.jsonl")):
        later[p["cited"]].append(p)

    # 1. the audit sample, reproduced exactly as drawn (seed 7 over all authorities)
    auth = [x | {"case_id": r["case_id"]} for r in rows for x in r.get("authorities", [])]
    random.Random(7).shuffle(auth)
    audit = auth[:20]
    with ThreadPoolExecutor(max_workers=10) as pool:
        checks = list(pool.map(lambda a: quote_ok(a["holding"], [a["quote"]]), audit))
    agree = [(AUDIT.get(i, "YES"), c["verdict"]) for i, c in enumerate(checks)]
    yes_audit = {i for i in range(20) if AUDIT.get(i, "YES") == "YES"}
    flagged = {i for i, c in enumerate(checks) if c["verdict"] != "YES"}

    # 2. the 48 gold-certified planner holdings
    gold = [json.loads(l) for l in open(P / "data" / "verifier_gold_planner.jsonl")]
    by_key = {(r["case_id"], c["doc"], c["holding"]): c for r in rows for c in r.get("checks", []) if c.get("doc")}
    cert = [g | {"quote": by_key[(g["case_id"], g["doc"], g["proposition"])]["quote"],
                 "certified": g["v2"]} for g in gold if g["v2"] in ACCEPT]
    texts = load_texts({g["doc"] for g in cert})

    def one(g):
        ev, nj = evidence(texts[g["doc"]], g["proposition"],
                          later_for(later, g["doc"], g["case_id"], reg[g["case_id"]]["year"]))
        d = display_evidence({"certified": g["certified"], "quote": g["quote"]}, g["proposition"],
                             reg[g["doc"]]["title"], ev, nj)
        return {"gid": g["gid"], "gold": g["gold"], **d}
    with ThreadPoolExecutor(max_workers=8) as pool:
        out = list(pool.map(one, cert))
    (P / "data" / f"quote_sufficiency_runs_{V}.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))

    res = {
        "audit_validation": {
            "n": 20, "audit_labels": dict(Counter(a for a, _ in agree)),
            "quote_check_verdicts": dict(Counter(c for _, c in agree)),
            "pairs_audit_vs_check": dict(Counter(f"{a}->{c}" for a, c in agree)),
            "audit_problems_flagged": f"{len(flagged - yes_audit)}/{20 - len(yes_audit)}",
            "audit_clean_flagged (false alarms)": f"{len(flagged & yes_audit)}/{len(yes_audit)}",
        },
        "gold_certified": {
            "n": len(out), "gold_labels": dict(Counter(o["gold"] for o in out)),
            "first_quote_shows_all": sum(1 for o in out if o.get("first_coverage", o["quote_coverage"]) == "YES"),
            "displayed_quotes_show_all": sum(1 for o in out if o["quote_coverage"] == "YES"),
            "displayed_coverage": dict(Counter(o["quote_coverage"] for o in out)),
            "quotes_per_holding": dict(Counter(len(o["quotes"]) for o in out)),
        },
    }
    EXP.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
