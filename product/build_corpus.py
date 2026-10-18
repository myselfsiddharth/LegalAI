"""Every Supreme Court judgment on disk as one corpus for the product: 26,688 PDFs, not 6,954.

The product indexed only the land-dispute subset, but land judgments cite non-land Supreme Court
authority: on the 93 held-out cases, at least 8% of all cited precedents are SC judgments already
on disk yet outside the index (54% were inside it). This builds the full corpus.

Identity. The citation graph keys cases by Indian Kanoon doc id; the PDFs are keyed by filename.
A PDF gets its IK id when its (year, normalised title) matches a title the citation data or the case
registry gives for that id -- the same join as extract_missing.py, with the copy marker ("_1")
stripped BEFORE normalising (gotcha #15). Unmatched PDFs keep a filename id ("f:<stem>"): they are
retrievable, just not usable as evaluation targets. Match rates are printed and asserted.

Text: case_text.jsonl for the land subset, extra_text.jsonl where extracted already, PDFs otherwise.
Output product/data/corpus_all.jsonl (gitignored, regenerable).
"""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

from src import paths
from product.extract_missing import extract, key

OUT = paths.ROOT / "product" / "data" / "corpus_all.jsonl"
MIN_LAND_MATCH = 0.95          # the land registry is the calibration set


def title_of(stem: str) -> tuple[str, int]:
    m = re.match(r"(.+)_on_(\d{1,2})_(\w+)_(\d{4})$", stem)
    if not m:
        return stem.replace("_", " "), 0
    return f"{m.group(1).replace('_', ' ')} on {m.group(2)} {m.group(3)} {m.group(4)}", int(m.group(4))


def main() -> None:
    files = []
    for root, _, fs in os.walk("Data/raw_pdfs"):
        for f in fs:
            if f.lower().endswith(".pdf"):
                stem = re.sub(r"_\d+$", "", os.path.splitext(f)[0])
                files.append((os.path.basename(root), stem, os.path.join(root, f)))
    print(f"{len(files):,} PDFs")

    # IK id <- (year, normalised title), from the case registry and the citation data
    ik: dict[tuple[str, str], str] = {}
    reg = {r["doc_id"]: r for r in map(json.loads, open(paths.CASE_REGISTRY))}
    for d, r in reg.items():
        ik[(str(r["year"]), key(r["title"]))] = d
    for line in open("Data/processed/citations_classified.jsonl"):
        r = json.loads(line)
        ik.setdefault((str(r.get("citing_year") or ""), key(r["citing_case"])), r["citing_doc_id"])
    prefix = {}
    for (y, k), d in ik.items():
        if "" not in (y, k):
            prefix.setdefault(y, []).append((k, d))

    def match(year: str, stem: str) -> str | None:
        t, _ = title_of(stem)
        d = ik.get((year, key(t)))
        if d:
            return d
        k = key(t)
        cands = [dd for kk, dd in prefix.get(year, []) if len(kk) > 15 and (k.startswith(kk) or kk.startswith(k))]
        return cands[0] if len(set(cands)) == 1 else None

    land_texts = {}
    for line in open(paths.INTERIM / "case_text.jsonl"):
        r = json.loads(line)
        land_texts[r["doc_id"]] = r["text"]
    extra = {}
    ep = paths.ROOT / "product" / "data" / "extra_text.jsonl"
    if ep.exists():
        for line in open(ep):
            r = json.loads(line)
            extra[r["doc_id"]] = r["text"]

    rows, need, seen = [], [], set()
    for year, stem, path in files:
        d = match(year, stem)
        doc = d if d and d not in seen else f"f:{stem}"
        seen.add(doc)
        title, y = title_of(stem)
        text = land_texts.get(d) if d else None
        text = text or (extra.get(d) if d else None)
        rows.append({"doc_id": doc, "ik_id": d, "title": title, "year": y or int(year), "pdf": path,
                     "text": text})
        if text is None:
            need.append(len(rows) - 1)

    land_hit = sum(1 for r in rows if r["ik_id"] in land_texts)
    print(f"IK ids matched: {sum(1 for r in rows if r['ik_id']):,}/{len(rows):,}; "
          f"land registry recovered {land_hit:,}/{len(land_texts):,} ({land_hit/len(land_texts):.1%})")
    if land_hit / len(land_texts) < MIN_LAND_MATCH:
        raise SystemExit(f"land calibration {land_hit/len(land_texts):.1%} below {MIN_LAND_MATCH:.0%}: "
                         "the title join is broken -- refusing to write")

    print(f"extracting {len(need):,} PDFs (8 processes)...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, t in zip(need, pool.map(extract, [rows[i]["pdf"] for i in need], chunksize=16)):
            rows[i]["text"] = t
    kept = [r for r in rows if r["text"] and len(r["text"]) > 1000]
    with OUT.open("w") as fh:
        for r in kept:
            fh.write(json.dumps(r) + "\n")
    print(f"-> {OUT}: {len(kept):,} judgments with usable text "
          f"({len(rows) - len(kept):,} dropped as empty or scanned)")


if __name__ == "__main__":
    main()
