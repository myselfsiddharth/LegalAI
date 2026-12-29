"""How far are the corpus-wide setback runs independent of the land runs?

The corpus-wide data contain every land case, so a corpus-wide test set can share cases with a land
test set. This script rebuilds the corpus-wide train/test split exactly as `corpus_scale_setback.py`
does (same usable filter, same seed) and counts, for each pair of land and corpus-wide splits, how
many test cases they share and how many land test cases sit in the corpus-wide *training* set.
It also records the corpus temporal split's year rule.

  LEXGRAPH_VERSION=v4 python -m src.eval.split_overlap
      -> experiments/paper1/split_overlap_v4.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src import paths
from src.data import adapter
from src.eval import corpus_scale_setback as cs

MIN_JOIN = 0.99   # land ids are Indian Kanoon ids, corpus ids are PDF stems: assert the join (rule 4)


def corpus_split(rows: list[dict], split: str) -> tuple[list[str], list[str]]:
    arms_ok, meta = {}, {}
    for r in rows:
        d, t = r["doc_id"], r[paths.ildc_field()]
        w = t.split()
        texts = [r["masked_text"], t] + [cs.window_at(t, i * cs.WINDOW) for i in range(cs.N_WINDOWS)]
        texts.append(cs.scrub_cues(texts[2]))
        texts.append(" ".join(w[:-128]) if len(w) > 178 else "")
        for cut in (256, 512):
            texts.append(" ".join(w[:-cut]) if len(w) > cut + 50 else "")
        arms_ok[d] = all((x or "").strip() for x in texts)
        meta[d] = r["year"]
    usable = [d for d in meta if arms_ok[d]]
    if split == "temporal":
        return ([d for d in usable if 0 < meta[d] <= 2004], [d for d in usable if meta[d] > 2013])
    rng = np.random.default_rng(cs.SEED)
    sh = list(usable)
    rng.shuffle(sh)
    cut = int(len(sh) * 0.8)
    return sh[:cut], sh[cut:]


def main() -> None:
    rows = [json.loads(l) for l in open(cs.SRC)]
    stem = {r.doc_id: Path(r.pdf_path).stem for r in adapter.load()}
    corpus_ids = {r["doc_id"] for r in rows}
    corpus = {s: corpus_split(rows, s) for s in ("temporal", "random")}
    out = {"baseline_version": paths.VERSION or "v1", "corpus_source": str(cs.SRC.relative_to(paths.ROOT)),
           "corpus_temporal_rule": "train year <= 2004, test year > 2013",
           "corpus_sizes": {s: {"train": len(tr), "test": len(te)} for s, (tr, te) in corpus.items()},
           "pairs": {}}
    for land in ("forum_heldout", "temporal_2004_2013"):
        raw = json.loads((paths.SPLITS / f"{land}.json").read_text())["test"]
        lt = {stem[d] for d in raw if d in stem}
        join = len(lt) / len(raw)
        assert join >= MIN_JOIN, f"{land}: only {join:.1%} of test ids map to a PDF stem"
        # Not a join check: the corpus keeps only rule-labelled WIN/LOSE cases, so land cases
        # labelled by the LLM alone are legitimately absent from it.
        in_corpus = len(lt & corpus_ids)
        for s, (tr, te) in corpus.items():
            te_s, tr_s = set(te), set(tr)
            shared = len(lt & te_s)
            out["pairs"][f"{land} vs corpus {s}"] = {
                "land_test": len(raw), "join_rate": round(join, 4),
                "land_test_in_corpus_data": in_corpus, "corpus_test": len(te_s), "shared_test": shared,
                "share_of_corpus_test": round(shared / len(te_s), 4),
                "share_of_land_test": round(shared / len(lt), 4),
                "land_test_in_corpus_train": len(lt & tr_s)}
    dest = paths.versioned(paths.EXPERIMENTS / "paper1" / "split_overlap.json")
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
