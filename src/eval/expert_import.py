"""Import the legal experts' returned workbooks, and score them against our labels and the AI tags.

Two stages (experts):

  python -m src.eval.expert_import load --name expertA --file returned/expertA.xlsx
      -> Data/gold/expert_annotations_expertA.jsonl   (annotator "human_expert:expertA")
  LEXGRAPH_VERSION=v2 python -m src.eval.expert_import agree
      -> experiments/paper1/expert_agreement_v2.json

Rule 12: these files hold HUMAN answers only. They are never merged with the AI annotations; the
agreement stage reads both and reports how far they agree. Use a pseudonym for --name (expertA,
expertB): the file names travel with the code, and the paper is anonymous.

What `agree` reports, per expert and between the two experts (Cohen's kappa, n stated, Wilson 95%
intervals on proportions):
  A  our WIN/LOSE label vs the expert's outcome, by label source (stratum). PARTLY / REMANDED /
     OTHER_DISPOSAL / CANNOT_TELL are counted separately, not forced into WIN or LOSE.
  B  sentence roles: expert vs each AI tagger and vs the AI disclosure rule used by the scrub
     (either tagger EXPLICIT/IMPLICIT). Also the share of w0 vs w1 passages with any expert-marked
     disclosure sentence.
  C  element verdicts: expert vs the model (model UNCLEAR == NOT_DETERMINABLE).

The same pack can be answered by the paper's author when no expert is available (--role author):

  python -m src.eval.expert_import load --role author --name author --file returned/author.xlsx
      -> Data/gold/author_annotations_author.jsonl   (annotator "human_nonexpert_author:author")
  LEXGRAPH_VERSION=v2 python -m src.eval.expert_import agree --role author
      -> experiments/paper1/author_check_agreement_v2.json

An author check is a human check, but by a non-lawyer who knows the hypotheses (while blind to our
labels and AI tags). It is reported as exactly that, never as expert validation. Sheet B may be
answered only in part: the pack's passage order is already shuffled, so the first N passages are a
random subset, and every block-B statistic uses only fully answered passages.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from src import paths
from src.eval.expert_pack import OUT as PACK, OUTCOMES, ROLES, VERDICTS

SHEETS = {"A_outcomes": ("item", {"outcome": OUTCOMES, "confidence": ["HIGH", "MEDIUM", "LOW"]}),
          "B_passages": (("passage", "sentence"), {"role": ROLES}),
          "C_elements": ("item", {"verdict": VERDICTS})}
OUTCOME_TO_LABEL = {"APPELLANT_WINS": "WIN", "APPELLANT_LOSES": "LOSE"}
DISCLOSURE = {"EXPLICIT", "IMPLICIT"}


ROLES_OF_ANNOTATOR = {"expert": "human_expert", "author": "human_nonexpert_author"}


def ann_path(name: str, role: str = "expert") -> Path:
    return paths.GOLD / f"{role}_annotations_{name}.jsonl"


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def prop(k: int, n: int) -> dict:
    return {"k": k, "n": n, "share": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def kappa(a: list, b: list) -> dict:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if len(pairs) < 2:
        return {"n": len(pairs), "kappa": None}
    x, y = zip(*pairs)
    return {"n": len(pairs), "kappa": round(float(cohen_kappa_score(x, y)), 4),
            "raw_agreement": round(sum(i == j for i, j in pairs) / len(pairs), 4)}


# ---------------------------------------------------------------------------------------------
def load(name: str, file: Path, role: str = "expert") -> None:
    from openpyxl import load_workbook
    assert name and "/" not in name, "--name must be a plain pseudonym such as expertA"
    wb = load_workbook(file, read_only=True, data_only=True)
    out, problems = [], Counter()
    for sheet, (key, choices) in SHEETS.items():
        if sheet not in wb.sheetnames:
            problems[f"{sheet}: sheet missing"] += 1
            continue
        rows = list(wb[sheet].iter_rows(values_only=True))
        head = [str(h) for h in rows[0]]
        for r in rows[1:]:
            d = dict(zip(head, r))
            if not any(v not in (None, "") for v in d.values()):
                continue
            rec = {"annotator": f"{ROLES_OF_ANNOTATOR[role]}:{name}", "block": sheet[0]}
            rec.update({k: d.get(k) for k in ((key,) if isinstance(key, str) else key)})
            for col, allowed in choices.items():
                v = (str(d.get(col) or "").strip().upper()) or None
                if v is not None and v not in allowed:
                    problems[f"{sheet}.{col}: value outside the list ({v!r})"] += 1
                    v = None
                if v is None:
                    problems[f"{sheet}.{col}: blank"] += 1
                rec[col] = v
            if sheet == "C_elements":
                rec["supporting_fact_numbers"] = d.get("supporting_fact_numbers")
            rec["comment"] = d.get("comment")
            out.append(rec)
    dest = ann_path(name, role)
    with dest.open("w") as f:
        for rec in out:
            f.write(json.dumps(rec, default=str) + "\n")
    print(f"{len(out)} rows by block: {dict(Counter(r['block'] for r in out))}")
    for k, v in sorted(problems.items()):
        print(f"  check: {k} x{v}")
    print(f"-> {dest}")


# ---------------------------------------------------------------------------------------------
def _key(block: str) -> list[dict]:
    return [json.loads(l) for l in open(PACK / f"KEY_block_{block}_DO_NOT_SEND.jsonl")]


def _experts(role: str = "expert") -> dict[str, list[dict]]:
    return {p.stem.removeprefix(f"{role}_annotations_"): [json.loads(l) for l in open(p)]
            for p in sorted(paths.GOLD.glob(f"{role}_annotations_*.jsonl"))}


def block_a(ann: dict[str, list[dict]]) -> dict:
    key = {k["item"]: k for k in _key("A")}
    res, by_expert = {}, {}
    for name, rows in ann.items():
        got = {r["item"]: r["outcome"] for r in rows if r["block"] == "A"}
        by_expert[name] = got
        strata = defaultdict(Counter)
        for item, k in key.items():
            o = got.get(item)
            s = strata[k["stratum"]]
            if o is None:
                s["blank"] += 1
            elif o in OUTCOME_TO_LABEL:
                s["binary"] += 1
                s["agree"] += OUTCOME_TO_LABEL[o] == k["our_label"]
            else:
                s[o] += 1
        tot = sum((c for c in strata.values()), Counter())
        res[name] = {
            "label_agreement_where_expert_gave_win_or_lose": prop(tot["agree"], tot["binary"]),
            "by_stratum": {st: {"agreement": prop(c["agree"], c["binary"]),
                                "not_win_or_lose": {o: c[o] for o in OUTCOMES[2:] if c[o]},
                                "blank": c["blank"]} for st, c in sorted(strata.items())},
            "not_win_or_lose_total": {o: tot[o] for o in OUTCOMES[2:] if tot[o]}}
    names = sorted(by_expert)
    if len(names) >= 2:
        items = sorted(key)
        res["between_experts"] = kappa([by_expert[names[0]].get(i) for i in items],
                                       [by_expert[names[1]].get(i) for i in items])
    return res


def block_b(ann: dict[str, list[dict]]) -> dict:
    from src.eval.reasoning_scrub import TAGGERS, load_tags
    key = {k["passage"]: k for k in _key("B")}
    tags = load_tags("forum_heldout")
    ai = {}                                  # (passage, sentence) -> {tagger: role}
    missing = 0
    for p, k in key.items():
        e = tags.get((k["case_id"], k["window"]))
        for j in range(k["n_sentences"]):
            i = k["first_sentence_index_in_window"] + j
            if e is None or any(m not in e for m in TAGGERS):
                missing += 1
                continue
            ai[(p, j + 1)] = {m: e[m][i] for m in TAGGERS}
    res = {"ai_tags_missing_sentences": missing}
    by_expert = {}
    for name, rows in ann.items():
        got = {(r["passage"], int(r["sentence"])): r["role"] for r in rows if r["block"] == "B"}
        done = {p for p, k in key.items()
                if all(got.get((p, j + 1)) is not None for j in range(k["n_sentences"]))}
        got = {pk: v for pk, v in got.items() if pk[0] in done}     # partial passages dropped
        by_expert[name] = got
        ks = sorted(k for k in ai if k[0] in done)
        exp = [got.get(k) for k in ks]
        disc = [None if x is None else x in DISCLOSURE for x in exp]
        r = {"n_sentences_answered": sum(x is not None for x in exp),
             "n_passages_fully_answered": len(done)}
        for m in TAGGERS:
            r[f"vs_{m}_5way"] = kappa(exp, [ai[k][m] for k in ks])
            r[f"vs_{m}_disclosure"] = kappa(disc, [ai[k][m] in DISCLOSURE for k in ks])
        ai_rule = [any(ai[k][m] in DISCLOSURE for m in TAGGERS) for k in ks]
        r["vs_scrub_rule_disclosure"] = kappa(disc, ai_rule)
        tp = sum(1 for d, a in zip(disc, ai_rule) if d and a)
        r["scrub_rule_recall_of_expert_disclosure"] = prop(tp, sum(1 for d in disc if d))
        r["scrub_rule_precision"] = prop(tp, sum(1 for d, a in zip(disc, ai_rule)
                                                 if a and d is not None))
        hits = {}
        for w in ("w0", "w1"):
            ps = [p for p, k in key.items() if k["window"] == w and p in done]
            hits[w] = [int(any(got.get((p, j + 1)) in DISCLOSURE
                               for j in range(key[p]["n_sentences"]))) for p in ps]
            r[f"{w}_passages_with_expert_disclosure"] = prop(sum(hits[w]), len(ps))
        if hits["w0"] and hits["w1"]:
            import numpy as np
            rng = np.random.default_rng(573)
            a0, a1 = np.array(hits["w0"]), np.array(hits["w1"])
            d = [rng.choice(a0, len(a0)).mean() - rng.choice(a1, len(a1)).mean()
                 for _ in range(2000)]
            r["w0_minus_w1_disclosure_share"] = {
                "diff": round(float(a0.mean() - a1.mean()), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4),
                         round(float(np.percentile(d, 97.5)), 4)],
                "note": "passage-level bootstrap, 2000 resamples"}
        res[name] = r
    names = sorted(by_expert)
    if len(names) >= 2:
        ks = sorted(set(by_expert[names[0]]) | set(by_expert[names[1]]))
        a, b = ([by_expert[n].get(k) for k in ks] for n in names[:2])
        res["between_experts_5way"] = kappa(a, b)
        res["between_experts_disclosure"] = kappa(
            [None if x is None else x in DISCLOSURE for x in a],
            [None if x is None else x in DISCLOSURE for x in b])
    return res


def block_c(ann: dict[str, list[dict]]) -> dict:
    key = {k["item"]: k for k in _key("C")}
    model = {i: ("NOT_DETERMINABLE" if k["model_verdict"] == "UNCLEAR" else k["model_verdict"])
             for i, k in key.items()}
    res, by_expert = {}, {}
    for name, rows in ann.items():
        got = {r["item"]: r["verdict"] for r in rows if r["block"] == "C"}
        by_expert[name] = got
        items = sorted(key)
        answered = [i for i in items if got.get(i)]
        res[name] = {
            "model_agreement": prop(sum(got[i] == model[i] for i in answered), len(answered)),
            "kappa_vs_model": kappa([got.get(i) for i in items], [model[i] for i in items]),
            "by_model_verdict": {v: prop(sum(got[i] == v for i in answered if model[i] == v),
                                         sum(1 for i in answered if model[i] == v))
                                 for v in VERDICTS}}
    names = sorted(by_expert)
    if len(names) >= 2:
        items = sorted(key)
        res["between_experts"] = kappa([by_expert[names[0]].get(i) for i in items],
                                       [by_expert[names[1]].get(i) for i in items])
    return res


def agree(role: str = "expert") -> None:
    ann = _experts(role)
    assert ann, f"no {role}_annotations_*.jsonl in {paths.GOLD}: run `load` first"
    for name, rows in ann.items():
        assert all(r["annotator"].startswith(ROLES_OF_ANNOTATOR[role] + ":") for r in rows), name
    note = ("Expert answers are human annotation by independent legal experts." if role == "expert"
            else "HUMAN but NON-EXPERT: answers by the paper's author, who is not a lawyer and knew "
                 "the hypotheses, but was blind to our labels, the AI tags and which passages "
                 "were boundary or control passages. Not expert validation.")
    out = {"NOTE": note + " The model side (labels, sentence roles, element verdicts) is AI "
                          "annotation.",
           "annotator_role": ROLES_OF_ANNOTATOR[role],
           "experts": sorted(ann), "A_outcome_labels": block_a(ann)}
    if paths.VERSION == "v2":
        out["B_sentence_roles"] = block_b(ann)
    else:
        out["B_sentence_roles"] = "skipped: set LEXGRAPH_VERSION=v2 (block B uses the v2 tags)"
    if any(r["block"] == "C" for rows in ann.values() for r in rows):
        out["C_element_verdicts"] = block_c(ann)
    stem = "expert_agreement.json" if role == "expert" else "author_check_agreement.json"
    dest = paths.versioned(paths.EXPERIMENTS / "paper1" / stem)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1)[:3000])
    print(f"-> {dest}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("load", "agree"))
    ap.add_argument("--name")
    ap.add_argument("--file", type=Path)
    ap.add_argument("--role", choices=tuple(ROLES_OF_ANNOTATOR), default="expert")
    a = ap.parse_args()
    if a.stage == "load":
        load(a.name, a.file, a.role)
    else:
        agree(a.role)


if __name__ == "__main__":
    main()
