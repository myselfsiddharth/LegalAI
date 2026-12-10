"""Chance-corrected agreement (Cohen's kappa) between the two outcome labellers and the two blind readers.

The paper reports raw agreement; ICAIL asks for kappa wherever agreement between annotators is
reported. Both annotator pairs here are automatic (a rule parser and an LLM; two LLM readers), and
the result file says so.

  python -m src.eval.label_kappa
"""
from __future__ import annotations

import json
from collections import Counter

from src import paths
from src.data.label_merge import DECIDED, _load_llm


def kappa(pairs: list[tuple]) -> dict:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return {"n": n, "raw_agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4)}


def main() -> None:
    rules = {json.loads(l)["doc_id"]: json.loads(l)
             for l in open(paths.INTERIM / "outcome_labels.jsonl")}
    llm = _load_llm()
    lab = []
    for d, r in rules.items():                      # the same condition label_merge counts as "both decided"
        m = llm.get(d)
        if r["initiator_outcome"] in DECIDED and m and m["initiator_outcome"] in DECIDED \
                and m.get("quote_grounded"):
            lab.append((r["initiator_outcome"], m["initiator_outcome"]))

    rows = [json.loads(l) for l in open(paths.EXPERIMENTS / "paper1" /
                                        "tail_reading_ai_readers_forum_heldout.jsonl")]
    a, b = "ai_reader:qwen3-235b-a22b", "ai_reader:gemma4-31b-it"
    ok = [r for r in rows if r[a]["status"] == "ok" and r[b]["status"] == "ok"]
    reveal = [(r[a]["reveals"] != "NO", r[b]["reveals"] != "NO") for r in ok]

    out = {"NOTE": "automatic annotators only: a rule parser vs an LLM, and two LLM readers",
           "outcome_labellers_rules_vs_llm": {**kappa(lab), "categories": sorted(DECIDED)},
           "blind_readers_reveals_yes_no": kappa(reveal)}
    p = paths.EXPERIMENTS / "paper1" / "agreement_kappa.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
