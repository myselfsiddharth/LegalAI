"""Where in the pipeline does the predictive signal go?

Each stage of §6 replaces one representation with a more structured one. This runs the SAME
classifier, the SAME split, the SAME labels and the SAME case set at every rung, so a drop can
only be attributed to the representation change itself:

  1. `masked_text`        the input a predictor is allowed to see (§5.2)
  2. extracted fact text  the atomic propositions of §6.1, as free text
  3. canonical atoms      those facts mapped to the controlled vocabulary of §6.2

Rung 1 -> 2 asks whether extraction throws information away. Rung 2 -> 3 asks whether the
vocabulary can carry it. The case set is restricted to cases present at every rung, because a
comparison across different case sets measures the cases, not the representation.

This is the diagnostic that explains §8's null result: FP-Growth mines the atoms of rung 3, so if
rung 3 is at chance then no pattern over those atoms can be significant, and the absence of
patterns is a property of the vocabulary rather than of the law.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import paths
from src.data.label_merge import load_final
from src.eval import metrics
from src.predict.features import FeatureBuilder

SEED = 573


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    args = ap.parse_args()

    split = json.loads((paths.SPLITS / f"{args.split}.json").read_text())
    labels = {d: (1 if r["outcome"] == "WIN" else 0)
              for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    masked = {json.loads(l)["doc_id"]: json.loads(l)["masked_text"]
              for l in open(paths.masked_text_path())}     # v3: the cleaned baseline
    from src.data.mask import v3_contaminated_ids
    excluded = v3_contaminated_ids()                     # empty outside v3
    fact_text: dict[str, list[str]] = {}
    for line in open(paths.INTERIM / "facts.jsonl"):
        r = json.loads(line)
        fact_text.setdefault(r["case_id"], []).append(r["text"])

    fb = FeatureBuilder()

    def usable(ids):
        return [c for c in ids
                if fb.canon.get(c) and c in labels and masked.get(c) and fact_text.get(c)
                and c not in excluded]

    tr, te = usable(split["train"]), usable(split["test"])
    ytr = np.array([labels[c] for c in tr])
    yte = np.array([labels[c] for c in te])
    if len(tr) < 50 or len(te) < 20:
        raise SystemExit(f"too few cases at every rung (train={len(tr)}, test={len(te)})")

    def lr():
        return LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced",
                                  random_state=SEED)

    results = []
    probs: dict[str, np.ndarray] = {}
    mats: dict[str, tuple] = {}

    def tfidf_rung(name, texts):
        vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=3,
                              sublinear_tf=True, strip_accents="unicode")
        Xtr = vec.fit_transform(texts[c] for c in tr)
        Xte = vec.transform(texts[c] for c in te)
        m = lr().fit(Xtr, ytr)
        probs[name] = m.predict_proba(Xte)[:, 1]
        mats[name] = (Xtr, Xte)
        results.append(metrics.evaluate(yte, m.predict(Xte), probs[name], name=name))
        results[-1]["n_features"] = Xtr.shape[1]

    tfidf_rung("1. masked text", masked)
    tfidf_rung("2. extracted fact text", {c: " ".join(fact_text.get(c, [])) for c in tr + te})

    fb.fit(tr)
    Xtr, Xte = fb.transform(tr), fb.transform(te)
    mask = fb.space.group_mask(["F"])
    m = lr().fit(Xtr[:, mask], ytr)
    results.append(metrics.evaluate(yte, m.predict(Xte[:, mask]),
                                    m.predict_proba(Xte[:, mask])[:, 1],
                                    name="3. canonical atoms"))
    results[-1]["n_features"] = int(mask.sum())

    # the era control (2026-12-10): one-hot decade only, on the same case set
    final = load_final()
    decs = sorted({int(final[c]["year"]) // 10 for c in tr})
    di = {d: i for i, d in enumerate(decs)}
    Dtr = np.zeros((len(tr), len(decs)), dtype=np.float32)
    Dte = np.zeros((len(te), len(decs)), dtype=np.float32)
    for M, ids in ((Dtr, tr), (Dte, te)):
        for i, c in enumerate(ids):
            j = di.get(int(final[c]["year"]) // 10)
            if j is not None:
                M[i, j] = 1.0
    m = lr().fit(Dtr, ytr)
    probs["0b. decade only"] = m.predict_proba(Dte)[:, 1]
    results.append(metrics.evaluate(yte, m.predict(Dte), probs["0b. decade only"],
                                    name="0b. decade only"))
    results[-1]["n_features"] = len(decs)

    # does the text add outcome signal BEYOND era? text + decade one-hot vs decade alone
    from scipy.sparse import csr_matrix, hstack
    for name in ("1. masked text", "2. extracted fact text"):
        Xtr, Xte = mats[name]
        m = lr().fit(hstack([Xtr, csr_matrix(Dtr)]).tocsr(), ytr)
        key = name + " + decade"
        probs[key] = m.predict_proba(hstack([Xte, csr_matrix(Dte)]).tocsr())[:, 1]
        results.append(metrics.evaluate(yte, (probs[key] >= 0.5).astype(int), probs[key],
                                        name=key))

    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    boots = []
    while len(boots) < 2000:
        i = rng.integers(0, len(yte), len(yte))
        if len(set(yte[i].tolist())) == 2:
            boots.append(i)
    era = {}
    for a, b in (("1. masked text", "0b. decade only"),
                 ("2. extracted fact text", "0b. decade only"),
                 ("1. masked text + decade", "0b. decade only"),
                 ("2. extracted fact text + decade", "0b. decade only"),
                 ("1. masked text", "2. extracted fact text")):
        d = np.array([roc_auc_score(yte[i], probs[a][i]) - roc_auc_score(yte[i], probs[b][i])
                      for i in boots])
        point = roc_auc_score(yte, probs[a]) - roc_auc_score(yte, probs[b])
        era[f"{a} - {b}"] = {"diff": round(float(point), 4),
                             "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                      round(float(np.percentile(d, 97.5)), 4)],
                             "ci90": [round(float(np.percentile(d, 5)), 4),
                                      round(float(np.percentile(d, 95)), 4)],
                             "p_le_0": round(float((d <= 0).mean()), 4)}

    maj = metrics.majority_baseline(ytr, yte)
    results.insert(0, metrics.evaluate(yte, maj["global"], name="0. majority"))

    print(f"=== representation ladder, split={args.split} ===")
    print(f"identical case set at every rung: train {len(tr)}, test {len(te)}; "
          f"test WIN rate {yte.mean():.3f}\n")
    for r in results:
        print("  " + metrics.format_row(r) +
              (f"  feats={r['n_features']}" if "n_features" in r else ""))

    by = {r["name"]: r.get("auroc") for r in results if r.get("auroc")}
    print(f"\n  AUROC: " + "  ->  ".join(f"{k.split('. ')[1]} {v:.3f}" for k, v in by.items()))
    print("  chance 0.500")
    t, f_, a = (by.get("1. masked text"), by.get("2. extracted fact text"),
                by.get("3. canonical atoms"))
    if t and f_ and a:
        print(f"\n  extraction (text -> facts):        {t:.3f} -> {f_:.3f}  "
              f"({'preserves' if abs(t-f_) < 0.03 else 'loses'} the signal)")
        print(f"  canonicalisation (facts -> atoms): {f_:.3f} -> {a:.3f}  "
              f"({'preserves' if abs(f_-a) < 0.03 else 'DESTROYS'} the signal)")

    out = paths.versioned(paths.EXPERIMENTS / "paper1" / f"representation_ladder_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "split_hash": split.get("hash"),
                               "n_train": len(tr), "n_test": len(te),
                               "baseline_version": paths.VERSION or "v1",
                               "excluded_contaminated_cases_corpus": len(excluded),
                               "results": results,
                               "era_control": era,
                               "era_control_note": "paired bootstrap, 2000 resamples, same test "
                               "cases; '+ decade' rows append the decade one-hot to the TF-IDF "
                               "features. On a split whose test decades are unseen in training "
                               "the decade control is degenerate."}, indent=1))
    for k, v in era.items():
        print(f"  {k:52s} {v['diff']:+.4f}  95% {v['ci95']}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
