"""Data flow, for the paper's data section and the review's request for the selection and labelling
process. Every count the paper gives about the corpus, labels and splits is written here, so it traces
to a result file rather than to the text.

  python -m src.eval.data_flow            -> experiments/paper1/data_flow.json
  LEXGRAPH_VERSION=v2 python -m ...       -> also counts the v2 deletion boundary sources

Counts only. No model is fitted.
"""
from __future__ import annotations

import json
from collections import Counter

from src import paths
from src.data.label_merge import load_final


def main() -> None:
    pdfs = sum(1 for p in (paths.DATA / "raw_pdfs").rglob("*") if p.suffix.lower() == ".pdf")
    labels = load_final()
    out = {
        "corpus_pdfs": pdfs,
        "land_cases": len(labels),
        "land_labels": {
            "outcome": dict(Counter(r["outcome"] for r in labels.values()).most_common()),
            "source": dict(Counter(r["source"] for r in labels.values()).most_common()),
            "both_labellers_decided": sum(r["source"] in ("both", "conflict")
                                          for r in labels.values()),
            "both_agree": sum(r["source"] == "both" for r in labels.values()),
        },
    }
    binary = {d: r for d, r in labels.items() if r["outcome"] in ("WIN", "LOSE")}
    out["land_labels"]["win_lose"] = len(binary)
    out["land_labels"]["win_lose_by_source"] = dict(
        Counter(r["source"] for r in binary.values()).most_common())
    out["land_labels"]["llm_quote_grounded_among_win_lose"] = sum(
        bool(r["llm_quote_grounded"]) for r in binary.values() if r["source"] in ("both", "llm"))

    out["splits"] = {}
    for name in ("forum_heldout", "temporal_2004_2013"):
        s = json.loads((paths.SPLITS / f"{name}.json").read_text())
        row = {"hash": s["hash"]}
        for part in ("train", "dev", "test"):
            ids = [c for c in s[part] if c in binary]
            row[part] = {"n_win_lose": len(ids),
                         "win_share": round(sum(binary[c]["outcome"] == "WIN" for c in ids)
                                            / max(len(ids), 1), 4),
                         "label_source": dict(Counter(binary[c]["source"] for c in ids)
                                              .most_common())}
        overlap = set(s["train"]) & set(s["test"])
        assert not overlap, f"{name}: {len(overlap)} cases in both train and test"
        row["train_test_overlap"] = 0
        out["splits"][name] = row

    cw = paths.INTERIM / "corpus_wide.jsonl"
    if cw.exists():
        rows = [json.loads(l) for l in open(cw)]
        out["corpus_wide_rule_labels"] = {
            "win_lose": len(rows),
            "label": dict(Counter(r["label"] for r in rows).most_common())}

    if paths.VERSION:
        src = Counter()
        with open(paths.masked_text_path()) as f:
            for line in f:
                src[json.loads(line).get("v2_boundary_source")] += 1
        out["v2_boundary_source_land"] = dict(src.most_common())

        # How often the final 512-word window still holds an operative sentence, under the v1
        # (paragraph-granular) cut and the v2 (sentence) cut. Strong forms only (this court's appeal
        # or petition with its disposing verb, or the reporter's closing line), as in the v2
        # deletion's look-back: the tier-agnostic forms also match lower-court history ("the suit
        # was withdrawn"), which reading the match list showed. Forum test cases, WIN/LOSE label.
        from src.data import labels as L
        from src.data.mask import REPORTER_LINE, _operative_extra
        strong = (L.ALLOWED_T1, L.DISMISSED_T1, REPORTER_LINE, _operative_extra(L._PROC_T1))

        def operative_in(w: str) -> bool:
            return any(rx is REPORTER_LINE or not L._negated(w, m)
                       for rx in strong for m in rx.finditer(w))
        test = set(json.loads((paths.SPLITS / "forum_heldout.json").read_text())["test"]) & set(binary)
        hit = Counter()
        n = 0
        with open(paths.masked_text_path()) as f:
            for line in f:
                r = json.loads(line)
                if r["doc_id"] not in test:
                    continue
                n += 1
                for field, tag in (("ildc_style_text_v1", "v1"), ("ildc_style_text", "v2")):
                    w = " ".join((r.get(field) or "").split()[-512:])
                    if w and operative_in(w):
                        hit[tag] += 1
        assert n >= 0.99 * len(test), f"window check joined {n} of {len(test)} forum test cases"
        out["operative_sentence_in_final_512_words_forum_test"] = {
            "n": n, **{t: {"cases": hit[t], "rate": round(hit[t] / n, 4)} for t in ("v1", "v2")}}

    dest = paths.versioned(paths.EXPERIMENTS / "paper1" / "data_flow.json")
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
