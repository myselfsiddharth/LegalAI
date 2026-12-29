"""An independent residue audit: does the sentence the LLM labeller read the outcome from survive
the deletion?

The labeller (llama4-scout-17b) had to quote the operative sentence it relied on, and the quote was
checked verbatim against the judgment. Neither the v3 nor the v4 cut uses these quotes, so the
share of cases whose quote still lies inside w0 (the final 512 words before the cut), or inside the
facts-only baseline, is a residue measure that does not reuse the cut's own patterns. Quotes under
three words are ignored ("Allowed."), since they would match by chance. Matching is on lower-cased,
whitespace-normalised text.

    LEXGRAPH_VERSION=v4 python -m src.eval.quote_residue
-> experiments/paper1/quote_residue_v4.json  (v3 and v4 side by side)
"""
from __future__ import annotations

import json
import re

from src import paths
from src.data.label_merge import load_final
from src.eval.leakage_setback import N_WINDOWS, window

LLM_LABELS = paths.INTERIM / "outcome_labels_llm.jsonl"
SPLITS = ("forum_heldout", "temporal_2004_2013")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def load(version: str) -> dict:
    rows = {}
    for line in open(paths.INTERIM / f"masked_text_{version}.jsonl"):
        r = json.loads(line)
        rows[r["doc_id"]] = (r["masked_text"], r["ildc_style_text"])
    return rows


def main() -> None:
    assert paths.BASE_VERSION == "v4", "run with LEXGRAPH_VERSION=v4"
    quotes = {}
    for line in open(LLM_LABELS):
        r = json.loads(line)
        q = r.get("operative_quote") or ""
        if r.get("ok") and r.get("quote_grounded") and len(q.split()) >= 3:
            quotes[r["doc_id"]] = norm(q)
    final = load_final()
    lab = {d for d, r in final.items() if r["outcome"] in ("WIN", "LOSE")}
    data = {v: load(v) for v in ("v3", "v4")}
    out = {"quotes_used": len(quotes), "labeller": "llama4-scout-17b (AI), grounded quotes",
           "note": "the cuts do not use these quotes; residue = quote inside the text"}
    examples = []
    for scope in ("all_labelled",) + SPLITS:
        if scope == "all_labelled":
            ids = [c for c in data["v4"] if c in lab]
        else:
            sp = json.loads((paths.SPLITS / f"{scope}.json").read_text())
            ids = [c for c in sp["test"] if c in lab]
        res = {}
        for v, rows in data.items():
            # the setback case set: enough text for every window
            ok = [c for c in ids if c in rows and all(window(rows[c][1], i).strip()
                                                      for i in range(N_WINDOWS))]
            withq = [c for c in ok if c in quotes]
            in_w0 = [c for c in withq if quotes[c] in norm(window(rows[c][1], 0))]
            in_base = [c for c in withq if quotes[c] in norm(rows[c][0])]
            res[v] = {"n_cases": len(ok), "n_with_quote": len(withq),
                      "quote_in_w0": len(in_w0), "quote_in_w0_share": round(len(in_w0) / max(1, len(withq)), 4),
                      "quote_in_baseline": len(in_base),
                      "quote_in_baseline_share": round(len(in_base) / max(1, len(withq)), 4)}
            if v == "v4" and scope == "all_labelled":
                examples = [{"doc_id": c, "quote": quotes[c][:200]} for c in in_w0[:40]]
                out["v4_in_w0_ids"] = in_w0
                out["v4_in_baseline_ids"] = in_base
        out[scope] = res
        print(f"{scope:20s} " + "  ".join(
            f"{v}: w0 {r['quote_in_w0']}/{r['n_with_quote']} ({100 * r['quote_in_w0_share']:.1f}%), "
            f"baseline {r['quote_in_baseline']}" for v, r in res.items()))
    out["v4_examples_in_w0"] = examples
    dest = paths.EXPERIMENTS / "paper1" / "quote_residue_v4.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
