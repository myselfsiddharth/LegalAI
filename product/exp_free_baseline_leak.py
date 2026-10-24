"""Do closed-book briefs cite the future? The 24 client stories retell real, decided Supreme Court cases.
A model answering from memory can recognise the story and cite the very judgment it was drawn from, or
later ones -- authority a lawyer with a new dispute could not have. The product cannot: it retrieves only
judgments decided before the case, the case itself excluded. Here every closed-book citation of
exp_free_baseline.py is classified against the held-out case's date:

  own_case    the cited name matches the held-out judgment itself
  later       matches only judgments decided in or after the held-out case's year
  earlier     matches a judgment decided before it (available to a lawyer at the time)
  not_found   matches no Supreme Court judgment

    python -m product.exp_free_baseline_leak
"""
from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from src import paths
from product.brief import party_tokens, resolves

P = paths.ROOT / "product"


def main():
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    meta = []
    for line in open(P / "data" / "corpus_all.jsonl"):
        r = json.loads(line)
        meta.append((r.get("ik_id") or r["doc_id"], r["title"], r["year"], party_tokens(r["title"])))
    runs = [json.loads(l) for l in open(P / "data" / "free_baseline_runs.jsonl")]
    cites = [(r["system"], r["case_id"], c["name"]) for r in runs if r["system"] != "product"
             for iss in r["view"]["issues"] for c in iss["cites"] if c.get("name")]

    def classify(item):
        sysname, case, name = item
        yq, own = reg[case]["year"], re.sub(r"\s+on \d.*$", "", reg[case]["title"])
        pt = party_tokens(name)
        hits = [(k, t, y) for k, t, y, tk in meta if pt & tk and resolves(name, t)]
        if not hits:
            return "not_found"
        if any(k == case or resolves(name, own) for k, _, _ in hits):
            return "own_case"
        if all(y >= yq for _, _, y in hits):
            return "later"
        return "earlier"
    with ThreadPoolExecutor(max_workers=8) as pool:
        cls = list(pool.map(classify, cites))
    out = {}
    for sysname in dict.fromkeys(s for s, _, _ in cites):
        k = [c for (s, _, _), c in zip(cites, cls) if s == sysname]
        cases_own = {case for (s, case, _), c in zip(cites, cls) if s == sysname and c == "own_case"}
        n_cases = len({case for s, case, _ in cites if s == sysname})
        out[sysname] = {"citations": len(k), "counts": dict(Counter(k)),
                        "shares": {x: round(v / len(k), 3) for x, v in Counter(k).items()},
                        "briefs_citing_own_case": f"{len(cases_own)}/{n_cases}",
                        "available_at_the_time": round(sum(c == "earlier" for c in k) / len(k), 3)}
    res = {"what": "closed-book citations against the held-out case's own date (exp_free_baseline.py)",
           "product": "retrieves only judgments decided before the case, the case itself excluded: 0 own-case, 0 later by construction",
           "systems": out}
    (P / "experiments" / "free_baseline_leak.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
