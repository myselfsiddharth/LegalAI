"""The expert importer reads a returned workbook, rejects values outside the drop-down lists, and
scores agreement against the (unsent) key files, without ever writing into Data/gold in a test."""
import json

import pytest

openpyxl = pytest.importorskip("openpyxl")

from src.eval import expert_import as ei


def _book(path, a_rows, c_rows):
    wb = openpyxl.Workbook()
    del wb["Sheet"]
    ws = wb.create_sheet("A_outcomes")
    ws.append(["item", "year", "text_shown", "outcome", "confidence", "comment"])
    for r in a_rows:
        ws.append(r)
    ws = wb.create_sheet("C_elements")
    ws.append(["item", "claim", "claim_issue", "element", "element_definition", "facts_shown",
               "verdict", "supporting_fact_numbers", "comment"])
    for r in c_rows:
        ws.append(r)
    wb.save(path)


def test_load_and_agree(tmp_path, monkeypatch):
    gold, pack, exp = tmp_path / "gold", tmp_path / "pack", tmp_path / "exp"
    for d in (gold, pack, exp / "paper1"):
        d.mkdir(parents=True)
    monkeypatch.setattr(ei.paths, "GOLD", gold)
    monkeypatch.setattr(ei.paths, "EXPERIMENTS", exp)
    monkeypatch.setattr(ei.paths, "VERSION", "")
    monkeypatch.setattr(ei, "PACK", pack)
    (pack / "KEY_block_A_DO_NOT_SEND.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"item": "A001", "case_id": "1", "stratum": "land_both", "our_label": "WIN"},
        {"item": "A002", "case_id": "2", "stratum": "land_llm_only", "our_label": "LOSE"},
        {"item": "A003", "case_id": "3", "stratum": "land_llm_only", "our_label": "WIN"}]))
    (pack / "KEY_block_C_DO_NOT_SEND.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"item": "C001", "model_verdict": "SATISFIED"},
        {"item": "C002", "model_verdict": "UNCLEAR"}]))
    _book(tmp_path / "x.xlsx",
          [["A001", 1990, "...", "appellant_wins", "HIGH", None],      # lower case is accepted
           ["A002", 1991, "...", "APPELLANT_WINS", "LOW", None],       # disagrees with LOSE
           ["A003", 1992, "...", "REMANDED", "MEDIUM", None]],         # counted apart
          [["C001", "", "", "", "", "", "SATISFIED", "1,2", None],
           ["C002", "", "", "", "", "", "maybe", None, None]])         # outside the list
    ei.load("expertA", tmp_path / "x.xlsx")
    rows = [json.loads(l) for l in open(gold / "expert_annotations_expertA.jsonl")]
    assert all(r["annotator"] == "human_expert:expertA" for r in rows)
    assert {r["item"]: r.get("verdict") for r in rows if r["block"] == "C"} == {
        "C001": "SATISFIED", "C002": None}

    ei.agree()
    out = json.loads((exp / "paper1" / "expert_agreement.json").read_text())
    a = out["A_outcome_labels"]["expertA"]
    assert a["label_agreement_where_expert_gave_win_or_lose"]["k"] == 1
    assert a["label_agreement_where_expert_gave_win_or_lose"]["n"] == 2
    assert a["not_win_or_lose_total"] == {"REMANDED": 1}
    c = out["C_element_verdicts"]["expertA"]
    assert c["model_agreement"] == {"k": 1, "n": 1, "share": 1.0, "ci95": ei.wilson(1, 1)}
