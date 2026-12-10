"""Build the blind validation pack for two independent legal experts (pre-submission review, item 2).

Three blocks, each a sheet of one workbook. Every expert receives the same workbook and works
independently. Our own answers (labels, AI tags, model verdicts) never appear in the workbook:
they go to a separate key file that is not sent, so expert answers are not anchored on ours.

  A  outcome labels    100 land cases: 55 where both labellers agreed, 35 labelled by the LLM alone,
                       10 by the rules alone (the land labels in use are 64% / 31% / 4.5% of these
                       kinds, so single-source labels are over-sampled); + 50 corpus-wide cases
                       (rules only). Shown the final part of the judgment the labellers read.
  B  boundary passages 100 forum test cases: the sentences making up the final 256+ words before the
                       v2 deletion boundary, plus 40 control passages ending 512 words earlier; each
                       sentence gets one of the five roles of prompts/sentence_role.v1.md
  C  element verdicts  80 (case, element) pairs from Data/gold/element_gold_tasks.jsonl, shown the
                       extracted facts the model saw; the expert gives their own verdict

Rule 11: the expert sees exactly the evidence the model or labeller saw. Rule 12: expert answers are
imported to files under the expert's (human) annotator name, never merged with AI annotations.

  python -m src.eval.expert_pack --blocks A C      # now
  LEXGRAPH_VERSION=v2 python -m src.eval.expert_pack --blocks B   # once masked_text_v2.jsonl exists
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src import paths

SEED = 573
OUT = paths.GOLD / "expert_pack"
TAIL_CHARS = 3500                     # what the LLM labeller read (src/data/label_llm.ORDER_CHARS)
ROLES = ["EXPLICIT", "IMPLICIT", "HOLDING", "REASONING", "OTHER"]
OUTCOMES = ["APPELLANT_WINS", "APPELLANT_LOSES", "PARTLY", "REMANDED", "OTHER_DISPOSAL",
            "CANNOT_TELL"]
VERDICTS = ["SATISFIED", "NOT_SATISFIED", "NOT_DETERMINABLE"]
NO_DEFINITION = ("(no definition in the vocabulary: read the element by its name, in its ordinary "
                 "meaning in Indian property law)")


def _decade(y: int) -> int:
    return (y // 10) * 10 if y else 0


def _stratified(ids: list[str], year: dict[str, int], n: int, rng) -> list[str]:
    """n ids spread evenly over decades, then random within a decade."""
    by: dict[int, list[str]] = {}
    for c in ids:
        by.setdefault(_decade(year[c]), []).append(c)
    for v in by.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n and any(by.values()):
        for d in sorted(by):
            if by[d] and len(out) < n:
                out.append(by[d].pop())
        i += 1
    return sorted(out)


def _tail(text: str) -> str:
    from src.data.labels import find_order_window
    from src.data.mask import strip_page_furniture
    t = strip_page_furniture(text)
    lo = min(len(t) - TAIL_CHARS, find_order_window(t)[0])
    return t[max(0, lo):].strip()


# ---------------------------------------------------------------------------------------------
def block_a(rng) -> tuple[list[dict], list[dict]]:
    from src.data.label_merge import load_final
    final = load_final()
    src = {d: r["source"] for d, r in final.items() if r["outcome"] in ("WIN", "LOSE")}
    land_text, year = {}, {}
    want = set(src)
    for line in open(paths.CASE_TEXT):
        r = json.loads(line)
        if r["doc_id"] in want and r.get("n_chars", 0) >= 500:
            land_text[r["doc_id"]] = r["text"]
            year[r["doc_id"]] = r.get("year") or 0
    land = []
    for source, n in (("both", 55), ("llm", 35), ("rules", 10)):
        land += _stratified([c for c in land_text if src[c] == source], year, n, rng)

    # corpus-wide, rule labels only, excluding land cases; text re-extracted from the PDF
    from src.data.text import extract_one
    cw, cyear = {}, {}
    for line in open(paths.INTERIM / "corpus_wide.jsonl"):
        r = json.loads(line)
        if r["doc_id"] not in final:
            cw[r["doc_id"]] = r["label"]
            cyear[r["doc_id"]] = r["year"]
    pdfs = {p.stem: p for p in paths.RAW_PDFS.rglob("*") if p.suffix.lower() == ".pdf"}
    pool = _stratified([c for c in cw if c in pdfs], cyear, 80, rng)
    wide = []
    for c in pool:
        try:
            wide.append((c, extract_one(pdfs[c])[0]))
        except Exception:
            continue
        if len(wide) == 50:
            break
    assert len(wide) == 50, f"only {len(wide)} corpus-wide PDFs extracted"

    rows, key = [], []
    items = [(c, land_text[c], final[c]["outcome"], f"land_{src[c]}", year[c]) for c in land] + \
            [(c, t, "WIN" if cw[c] else "LOSE", "corpus_rules_only", cyear[c]) for c, t in wide]
    order = rng.permutation(len(items))
    for k, i in enumerate(order, 1):
        c, text, lab, stratum, y = items[i]
        rows.append({"item": f"A{k:03d}", "year": y, "text_shown": _tail(text),
                     "outcome": "", "confidence": "", "comment": ""})
        key.append({"item": f"A{k:03d}", "case_id": c, "stratum": stratum, "our_label": lab})
    return rows, key


# ---------------------------------------------------------------------------------------------
def block_b(rng) -> tuple[list[dict], list[dict]]:
    assert paths.VERSION == "v2", "block B uses the v2 deletion boundary: set LEXGRAPH_VERSION=v2"
    from src.eval.leakage_setback import window
    from src.eval.reasoning_scrub import sentences
    from src.eval.tail_reading import case_set
    _tr, te, _ylab, _masked, ildc = case_set("forum_heldout")
    # the blind-read sample (tail_reading.main draws it the same way), so experts also check it
    r2 = np.random.default_rng(SEED)
    sample = sorted(r2.choice(te, size=min(150, len(te)), replace=False).tolist())[:100]
    controls = set(sorted(rng.choice(sample, size=40, replace=False).tolist()))

    def suffix(sents, min_words=256):
        k, n = len(sents), 0
        while k > 0 and n < min_words:
            k -= 1
            n += len(sents[k])
        return k

    rows, key, passages = [], [], []
    for c in sample:
        for wname, i in (("w0", 0),) + ((("w1", 1),) if c in controls else ()):
            s = sentences(window(ildc[c], i))
            passages.append((c, wname, s, suffix(s)))
    order = rng.permutation(len(passages))
    for pk, j in enumerate(order, 1):
        c, wname, s, start = passages[j]
        for k in range(start, len(s)):
            rows.append({"passage": f"B{pk:03d}", "sentence": k - start + 1,
                         "text": " ".join(s[k]), "role": "", "comment": ""})
        key.append({"passage": f"B{pk:03d}", "case_id": c, "window": wname,
                    "first_sentence_index_in_window": start, "n_sentences": len(s) - start,
                    "position": "final words before the v2 boundary" if wname == "w0"
                                else "control: ending 512 words before the boundary"})
    return rows, key


# ---------------------------------------------------------------------------------------------
def block_c(rng) -> tuple[list[dict], list[dict]]:
    tasks = [json.loads(l) for l in open(paths.GOLD / "element_gold_tasks.jsonl")]
    cand = []
    for t in tasks:
        for it in t["items"]:
            cand.append((t, it))
    # at most 3 items per case, balanced over the model's verdicts so all three are tested
    by_verdict: dict[str, list] = {}
    for t, it in cand:
        by_verdict.setdefault(it["model_verdict"], []).append((t, it))
    for v in by_verdict.values():
        rng.shuffle(v)
    chosen, per_case = [], Counter()
    while len(chosen) < 80 and any(by_verdict.values()):
        for v in sorted(by_verdict):
            while by_verdict[v]:
                t, it = by_verdict[v].pop()
                if per_case[t["case_id"]] < 3:
                    chosen.append((t, it))
                    per_case[t["case_id"]] += 1
                    break
            if len(chosen) >= 80:
                break
    order = rng.permutation(len(chosen))
    rows, key = [], []
    for k, i in enumerate(order, 1):
        t, it = chosen[i]
        rows.append({
            "item": f"C{k:03d}", "claim": it["claim_name"], "claim_issue": it["claim_issue"],
            "element": it["element_name"],
            # 33 of the 66 elements have no definition in the vocabulary; the model saw only the
            # name, so the reviewer does too, and is told so instead of seeing a blank cell
            "element_definition": it["element_definition"] or NO_DEFINITION,
            "facts_shown": "\n".join(f"{n}. {f}" for n, f in enumerate(t["facts"], 1)),
            "verdict": "", "supporting_fact_numbers": "", "comment": ""})
        key.append({"item": f"C{k:03d}", "case_id": t["case_id"], "element_id": it["element_id"],
                    "model_verdict": it["model_verdict"],   # UNCLEAR <-> NOT_DETERMINABLE
                    "model_quote": it["model_quote"],
                    "stratum": t["stratum"]})
    return rows, key


# ---------------------------------------------------------------------------------------------
def write_sheet(wb, name: str, rows: list[dict], choices: dict[str, list[str]], widths: dict):
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation
    ws = wb.create_sheet(name)
    cols = list(rows[0].keys())
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        ws.append([r[c] for c in cols])
    for j, c in enumerate(cols, 1):
        letter = ws.cell(1, j).column_letter
        ws.column_dimensions[letter].width = widths.get(c, 14)
        for cell in ws[letter][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        if c in choices:
            dv = DataValidation(type="list", formula1='"' + ",".join(choices[c]) + '"',
                                allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"{letter}2:{letter}{len(rows) + 1}")
    ws.freeze_panes = "A2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", default=["A", "C"], choices=["A", "B", "C"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from openpyxl import Workbook, load_workbook

    book = OUT / "expert_pack.xlsx"
    wb = load_workbook(book) if book.exists() else Workbook()
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]
    spec = {
        "A": (block_a, "A_outcomes", {"outcome": OUTCOMES, "confidence": ["HIGH", "MEDIUM", "LOW"]},
              {"text_shown": 110, "comment": 30}),
        "B": (block_b, "B_passages", {"role": ROLES}, {"text": 110, "comment": 30}),
        "C": (block_c, "C_elements", {"verdict": VERDICTS},
              {"claim_issue": 40, "element_definition": 30, "facts_shown": 90, "comment": 30}),
    }
    for b in args.blocks:
        fn, sheet, choices, widths = spec[b]
        rng = np.random.default_rng([SEED, ord(b)])
        rows, key = fn(rng)
        if sheet in wb.sheetnames:
            del wb[sheet]
        write_sheet(wb, sheet, rows, choices, widths)
        kp = OUT / f"KEY_block_{b}_DO_NOT_SEND.jsonl"
        with kp.open("w") as f:
            for k in key:
                f.write(json.dumps(k) + "\n")
        print(f"block {b}: {len(key)} items, {len(rows)} rows -> {sheet}; key -> {kp.name}")
    order = [s for s in ("A_outcomes", "B_passages", "C_elements") if s in wb.sheetnames]
    wb._sheets = [wb[s] for s in order]
    wb.save(book)
    print(f"-> {book}")


if __name__ == "__main__":
    main()
