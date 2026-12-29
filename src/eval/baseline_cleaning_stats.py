"""Record the facts-only baseline's cleaning counts and the section-heading check in a result file.

`src/data/mask.py` prints these counts when it builds the baseline but writes none of them down, so
the paper's "602 sentences in 505 of 6,954 cases" and "2,400 of 5,300 words" had no file behind
them. This script recomputes them from the built baseline (never by hand) and adds a direct test of
the claim that the judgments have no reliable section headings: the share of cases with a line that
is only a FACTS heading ("FACTS", "THE FACTS", "FACTS OF THE CASE", "BRIEF FACTS", with an optional
colon or number), over every case the baseline was built from.

Run with LEXGRAPH_VERSION=v3 or v4. Output: experiments/paper1/baseline_cleaning_{v3,v4}.json. Under
v4 the disposition counts add the sentences v4's wider order forms remove (`v4_dropped_disposition`) to
v3's, and the file also records how often the cut fell on an operative sentence.
"""
from __future__ import annotations

import json
import os
import re
import statistics
from collections import Counter

from src import paths

FACTS_HEADING = re.compile(
    r"^\s*(?:[IVX0-9]+[.)]\s*)?(?:THE\s+|BRIEF\s+)?FACTS(?:\s+OF\s+THE\s+CASE)?\s*[:.\-]?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def main() -> None:
    ver = paths.BASE_VERSION
    assert ver in ("v3", "v4"), "run with LEXGRAPH_VERSION=v3 or v4"
    masked_path = paths.masked_text_path()
    masked = {}
    with masked_path.open() as f:
        for line in f:
            r = json.loads(line)
            masked[r["doc_id"]] = r

    words_orig, words_masked = [], []
    heading_cases, heading_upper_cases = 0, 0
    n_text = 0
    with paths.CASE_TEXT.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["doc_id"] not in masked:
                continue
            n_text += 1
            text = rec["text"]
            words_orig.append(len(text.split()))
            words_masked.append(len(masked[rec["doc_id"]]["masked_text"].split()))
            hits = FACTS_HEADING.findall(text)
            heading_cases += bool(hits)
            heading_upper_cases += any(h.strip().isupper() for h in hits)
    # A silent join failure would make every count here wrong (rule 4).
    assert n_text / len(masked) >= 0.99, f"join rate {n_text}/{len(masked)}"

    def dropped(r):
        d = list(r["v3_dropped_disposition"] or [])
        if ver == "v4":
            d += list(r.get("v4_dropped_disposition") or [])
        return d
    disp_cases = sum(bool(dropped(r)) for r in masked.values())
    disp_sents = sum(len(dropped(r)) for r in masked.values())
    op_v2 = sum(r.get("v2_boundary_source") == "operative" for r in masked.values())
    op_v4 = sum(r.get("v2_boundary_source") == "operative" or bool(r.get("v4_operative_evidence"))
                for r in masked.values())
    hdr_sents = sum(int(r.get("v3_dropped_header_sentences") or 0) for r in masked.values())
    header_rule = Counter(r["v3_header_rule"] for r in masked.values())

    moved = []
    if ver == "v4":   # words the corrected cut removes that v3's cut (the v2 boundary) kept
        for r in masked.values():
            k = len((r.get("ildc_style_text_v3") or "").split()) - len((r.get("ildc_style_text") or "").split())
            if k > 0:
                moved.append(k)
    out = {
        "baseline_version": ver,
        "source": str(masked_path.relative_to(paths.ROOT)),
        "n_cases": len(masked),
        "n_cases_joined_to_text": n_text,
        "disposition_sentences_removed": disp_sents,
        "cases_with_disposition_removed": disp_cases,
        "header_sentences_removed": hdr_sents,
        "header_rule_counts": dict(header_rule),
        "cut_on_operative_sentence": op_v4 if ver == "v4" else op_v2,
        "cut_region_fallback": len(masked) - (op_v4 if ver == "v4" else op_v2),
        "cut_earlier_than_v3_cases": len(moved) if ver == "v4" else None,
        "cut_earlier_than_v3_median_words": statistics.median(moved) if moved else None,
        "words_original_mean": statistics.fmean(words_orig),
        "words_original_median": statistics.median(words_orig),
        "words_masked_mean": statistics.fmean(words_masked),
        "words_masked_median": statistics.median(words_masked),
        "facts_heading_regex": FACTS_HEADING.pattern,
        "cases_with_facts_heading_line": heading_cases,
        "cases_with_facts_heading_line_share": heading_cases / n_text,
        "cases_with_uppercase_facts_heading": heading_upper_cases,
        "cases_with_uppercase_facts_heading_share": heading_upper_cases / n_text,
    }
    dest = paths.ROOT / "experiments" / "paper1" / f"baseline_cleaning_{ver}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out.items():
        if k != "facts_heading_regex":
            print(f"  {k}: {v}")
    print(f"-> {dest}")


if __name__ == "__main__":
    os.environ.setdefault("LEXGRAPH_VERSION", "v3")
    main()
