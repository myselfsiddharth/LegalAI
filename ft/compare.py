"""Three-seed summary of the fine-tuned headline arm, and a paired bootstrap against TF-IDF.

ft.train overwrites ft_masked_InLegalBERT.json on every invocation, so the per-seed record lives
here. Seed 0's per-case probabilities were never saved (fixed in ft/train.py afterwards), so its
scores come from commit 63eb0c0 and it is excluded from the paired test; seeds 1 and 2 are paired.
TF-IDF is refit on exactly the ft case set (same split, same masked_text, same 901 test cases), so
the comparison does not inherit a case-set difference from v1's 0.666.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

from src import paths
from src.data.label_merge import load_final

EXP = paths.ROOT / "ft" / "experiments"
SEED = 573
SEED0 = {"auroc": 0.7010, "acc": 0.6648, "source": "commit 63eb0c0; probabilities not saved"}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-seeds", action="store_true",
                    help="use seeds 1, 2 and the re-run of 573 (probabilities saved, Sol, 2026-11-21); "
                         "writes ft_masked_summary_3seeds.json and leaves the two-seed file alone")
    args = ap.parse_args()
    v3 = paths.BASE_VERSION in ("v3", "v4")            # v3, v4: a cleaned facts-only baseline
    seeds = (573, 574, 575) if v3 else ((1, 2, 573) if args.three_seeds else (1, 2))
    arm = f"masked_{paths.BASE_VERSION}" if v3 else "masked"
    split = json.loads((paths.SPLITS / "forum_heldout.json").read_text())
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    text = {}
    for line in open(paths.masked_text_path() if v3 else paths.INTERIM / "masked_text.jsonl"):
        r = json.loads(line)
        if (r.get("masked_text") or "").strip():
            text[r["doc_id"]] = r["masked_text"]

    ft = {s: np.load(EXP / f"probs_{arm}_InLegalBERT_seed{s}.npz") for s in seeds}
    s0 = seeds[0]
    te = [str(c) for c in ft[s0]["case_ids"]]
    for s in seeds:
        assert list(ft[s]["case_ids"]) == list(ft[s0]["case_ids"]), "seeds disagree on case order"
    tr = [c for c in split["train"] if c in ylab and c in text]
    yte = np.array([ylab[c] for c in te]); ytr = np.array([ylab[c] for c in tr])

    v = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                        strip_accents="unicode")
    m = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced", random_state=SEED)
    m.fit(v.fit_transform(text[c] for c in tr), ytr)
    p_tf = m.predict_proba(v.transform(text[c] for c in te))[:, 1]
    tf = {"auroc": float(roc_auc_score(yte, p_tf)), "acc": float(accuracy_score(yte, p_tf > .5))}

    probs = {s: ft[s]["probs"].astype(float) for s in ft}
    if not v3:
        probs["mean12"] = (probs[1] + probs[2]) / 2
    probs["mean_all"] = np.mean([probs[s] for s in seeds], axis=0)
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(yte), len(yte)) for _ in range(2000)]
    idx = [i for i in idx if len(set(yte[i].tolist())) == 2]

    def paired(p, q):
        d = np.array([roc_auc_score(yte[i], p[i]) - roc_auc_score(yte[i], q[i]) for i in idx])
        return {"diff": float(roc_auc_score(yte, p) - roc_auc_score(yte, q)),
                "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "p_le_0": float((d <= 0).mean())}

    runs = {} if (args.three_seeds or v3) else {"seed0": SEED0}
    for s in seeds:
        runs[f"seed{s}"] = {"auroc": float(roc_auc_score(yte, probs[s])),
                            "acc": float(accuracy_score(yte, probs[s] > .5))}
    au = [runs[k]["auroc"] for k in runs]; ac = [runs[k]["acc"] for k in runs]
    out = {"n_test": len(te), "n_train_tfidf": len(tr),
           "finetuned_runs": runs,
           "finetuned_mean": {"auroc": float(np.mean(au)), "auroc_sd": float(np.std(au, ddof=1)),
                              "acc": float(np.mean(ac)), "acc_sd": float(np.std(ac, ddof=1))},
           "tfidf_refit_same_cases": tf,
           "paired_vs_tfidf": {**{f"seed{s}": paired(probs[s], p_tf) for s in seeds},
                               **({} if v3 else {"mean_of_seeds_1_2": paired(probs["mean12"], p_tf)}),
                               "mean_of_saved_seeds": paired(probs["mean_all"], p_tf)},
           "facts_only_arm": arm, "baseline_version": paths.VERSION or "v1",
           "preregistered_boundary": 0.69}
    name = (f"ft_masked_summary_{paths.BASE_VERSION}.json" if v3 else
            "ft_masked_summary_3seeds.json" if args.three_seeds else "ft_masked_summary.json")
    (EXP / name).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
