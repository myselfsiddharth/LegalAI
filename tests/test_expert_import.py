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


def test_author_role_and_partial_block_b(tmp_path, monkeypatch):
    """An author check is stored as non-expert human annotation, never as an expert's, and block B
    statistics use only passages whose every sentence was answered."""
    gold, pack, exp = tmp_path / "gold", tmp_path / "pack", tmp_path / "exp"
    for d in (gold, pack, exp / "paper1"):
        d.mkdir(parents=True)
    monkeypatch.setattr(ei.paths, "GOLD", gold)
    monkeypatch.setattr(ei.paths, "EXPERIMENTS", exp)
    monkeypatch.setattr(ei.paths, "VERSION", "v2")
    monkeypatch.setattr(ei, "PACK", pack)
    (pack / "KEY_block_A_DO_NOT_SEND.jsonl").write_text(json.dumps(
        {"item": "A001", "case_id": "1", "stratum": "land_both", "our_label": "WIN"}))
    (pack / "KEY_block_B_DO_NOT_SEND.jsonl").write_text("\n".join(json.dumps(x) for x in [
        {"passage": "B001", "case_id": "c1", "window": "w0", "first_sentence_index_in_window": 0,
         "n_sentences": 2, "position": 0},
        {"passage": "B002", "case_id": "c2", "window": "w1", "first_sentence_index_in_window": 0,
         "n_sentences": 2, "position": 0},
        {"passage": "B003", "case_id": "c3", "window": "w0", "first_sentence_index_in_window": 0,
         "n_sentences": 2, "position": 0}]))
    from src.eval import reasoning_scrub
    tags = {(c, w): {m: ["EXPLICIT", "OTHER"] for m in reasoning_scrub.TAGGERS}
            for c, w in (("c1", "w0"), ("c2", "w1"), ("c3", "w0"))}
    monkeypatch.setattr(reasoning_scrub, "load_tags", lambda split: tags)
    wb = openpyxl.Workbook()
    del wb["Sheet"]
    ws = wb.create_sheet("A_outcomes")
    ws.append(["item", "year", "text_shown", "outcome", "confidence", "comment"])
    ws.append(["A001", 1990, "...", "APPELLANT_WINS", "HIGH", None])
    ws = wb.create_sheet("B_passages")
    ws.append(["passage", "sentence", "text", "role", "comment"])
    for row in (["B001", 1, "s", "EXPLICIT", None], ["B001", 2, "s", "OTHER", None],
                ["B002", 1, "s", "OTHER", None], ["B002", 2, "s", "REASONING", None],
                ["B003", 1, "s", "IMPLICIT", None], ["B003", 2, "s", None, None]):  # B003 partial
        ws.append(row)
    wb.save(tmp_path / "a.xlsx")
    ei.load("author", tmp_path / "a.xlsx", role="author")
    rows = [json.loads(l) for l in open(gold / "author_annotations_author.jsonl")]
    assert all(r["annotator"] == "human_nonexpert_author:author" for r in rows)
    assert not (gold / "expert_annotations_author.jsonl").exists()

    ei.agree("author")
    out = json.loads((exp / "paper1" / "author_check_agreement_v2.json").read_text())
    assert out["annotator_role"] == "human_nonexpert_author" and "NON-EXPERT" in out["NOTE"]
    b = out["B_sentence_roles"]["author"]
    assert b["n_passages_fully_answered"] == 2                 # B003 dropped
    assert b["w0_passages_with_expert_disclosure"]["n"] == 1
    assert b["w1_passages_with_expert_disclosure"] == {"k": 0, "n": 1, "share": 0.0,
                                                       "ci95": ei.wilson(0, 1)}
    assert b["w0_minus_w1_disclosure_share"]["diff"] == 1.0
