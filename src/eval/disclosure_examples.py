"""A seeded random sample of boundary sentences that BOTH AI taggers marked as disclosure.

For the paper's qualitative table: a reader should see what the residue looks like, and a random
draw (not a hand pick) keeps the table from being chosen to flatter the claim. Test cases of the
split only, final window (w0). The sentence roles are AI annotations (two LLM taggers).

  LEXGRAPH_VERSION=v2 python -m src.eval.disclosure_examples --split forum_heldout --n 8
      -> experiments/paper1/disclosure_examples_forum_heldout_v2.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from src import paths
from src.data.label_merge import load_final
from src.eval.reasoning_scrub import TAGGERS, load_tags

DISCLOSURE = {"EXPLICIT", "IMPLICIT"}
SEED = 573


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-words", type=int, default=40)
    a = ap.parse_args()
    test = set(json.loads((paths.SPLITS / f"{a.split}.json").read_text())["test"])
    lab = load_final()
    pool = []
    for (c, w), e in load_tags(a.split).items():
        if w != "w0" or c not in test or any(m not in e for m in TAGGERS):
            continue
        for i, s in enumerate(e["sentences"]):
            roles = {m: e[m][i] for m in TAGGERS}
            if all(r in DISCLOSURE for r in roles.values()) and len(s.split()) <= a.max_words:
                pool.append({"case_id": c, "sentence_index": i, "sentence": s, "roles": roles,
                             "label": lab.get(c, {}).get("outcome")})
    rng = np.random.default_rng(SEED)
    pick = [pool[k] for k in sorted(rng.choice(len(pool), size=min(a.n, len(pool)),
                                               replace=False))]
    out = paths.versioned(paths.EXPERIMENTS / "paper1" / f"disclosure_examples_{a.split}.json")
    out.write_text(json.dumps({
        "note": "seeded random draw (seed 573) from w0 test sentences that both AI taggers marked "
                "EXPLICIT or IMPLICIT, at most --max-words words; AI annotation, not human",
        "split": a.split, "pool_size": len(pool), "n": len(pick), "max_words": a.max_words,
        "examples": pick}, indent=1))
    for p in pick:
        print(f"[{p['label']}] {p['roles']}  {p['sentence']}")
    print(f"pool {len(pool)} -> {out}")


if __name__ == "__main__":
    main()
