"""Restrict the 66-cluster soft histogram to one kind of cluster at a time, with paired intervals.

The paper's "the signal is diffuse" argument rests on this decomposition. It was first run ad hoc
(numbers in commit e0481ed's message only), so it had no result file and no intervals. This script
makes it a saved, reproducible result.

The clusters are refitted with the seed, k and data of `v2/name_clusters.py`; the kind labels are
read from that script's saved output. Before any subset is scored, the refit is checked against the
saved run (full-model test AUROC and every cluster's train-only univariate AUROC). If they disagree
the cluster indices do not line up with the names and the script stops rather than score a
mislabelled subset.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data.label_merge import load_final
from src.eval.metrics import equivalence
from src.extract.induced_vocab import load_fact_texts
from v2 import paths
from v2.canon_soft import soft_histogram

SEED = 573
TEMP = 0.25
B = 2000


def fit_score(Htr, ytr, Hte):
    sc = StandardScaler().fit(Htr)
    m = LogisticRegression(max_iter=5000, C=0.5, class_weight="balanced",
                           random_state=SEED).fit(sc.transform(Htr), ytr)
    return m.predict_proba(sc.transform(Hte))[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    ap.add_argument("--k", type=int, default=66)
    args = ap.parse_args()

    from src.paths import versioned as _ver
    named_path = _ver(paths.EXPERIMENTS / f"named_clusters_k{args.k}_{args.split}.json")
    if not named_path.exists():            # v2 reused v1's naming (the case set was unchanged)
        named_path = paths.EXPERIMENTS / f"named_clusters_k{args.k}_{args.split}.json"
    named = json.loads(named_path.read_text())
    split = json.loads((paths.SPLITS / f"{args.split}.json").read_text())
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    facts, X = load_fact_texts()
    by_case: dict[str, list[int]] = {}
    for i, f in enumerate(facts):
        by_case.setdefault(f["case_id"], []).append(i)
    from src.data.mask import v3_contaminated_ids
    _ex = v3_contaminated_ids()                          # v3: drop the 505 contaminated cases
    tr = [c for c in split["train"] if c in by_case and c in ylab and c not in _ex]
    te = [c for c in split["test"] if c in by_case and c in ylab and c not in _ex]
    ytr = np.array([ylab[c] for c in tr])
    yte = np.array([ylab[c] for c in te])

    rows = np.array([i for c in tr for i in by_case[c]])
    km = MiniBatchKMeans(n_clusters=args.k, random_state=SEED, n_init=5,
                         batch_size=2048).fit(X[rows])
    C = km.cluster_centers_
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    Htr = np.vstack([soft_histogram(X[by_case[c]], Cn, TEMP) for c in tr])
    Hte = np.vstack([soft_histogram(X[by_case[c]], Cn, TEMP) for c in te])

    # ---- the refit must be the run that was named ------------------------------------------
    p_all = fit_score(Htr, ytr, Hte)
    full = roc_auc_score(yte, p_all)
    uni = np.array([roc_auc_score(ytr, Htr[:, j]) for j in range(args.k)])
    saved_uni = np.array([r["train_univariate_auroc"] for r in named["clusters"]])
    max_gap = float(np.max(np.abs(np.round(uni, 4) - saved_uni)))
    print(f"refit check: full AUROC {full:.4f} vs saved {named['model_test_auroc']}; "
          f"max univariate gap {max_gap:.4f} over {args.k} clusters")
    if abs(round(full, 4) - named["model_test_auroc"]) > 0.0005 or max_gap > 0.0005:
        raise SystemExit("refit does not reproduce the named run: cluster indices would not match "
                         "their kind labels. Stopping.")

    kinds: dict[str, list[int]] = {}
    for r in named["clusters"]:
        kinds.setdefault(r["kind"] or "unnamed", []).append(r["cluster"])

    subsets = {"all": list(range(args.k))}
    for k, idx in sorted(kinds.items()):
        if len(idx) >= 5:                    # party_entity has 2 clusters; too few to fit alone
            subsets[f"{k} only"] = idx
    subsets["all minus procedural"] = [j for j in range(args.k)
                                       if j not in kinds.get("procedural", [])]
    probs = {name: (p_all if name == "all" else fit_score(Htr[:, idx], ytr, Hte[:, idx]))
             for name, idx in subsets.items()}

    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(yte), len(yte)) for _ in range(B)]
    boots = [b for b in boots if 0 < yte[b].sum() < len(b)]
    results, paired = {}, {}
    for name, p in probs.items():
        results[name] = {"n_clusters": len(subsets[name]), "auroc": round(roc_auc_score(yte, p), 4)}
        if name == "all":
            continue
        d = np.array([roc_auc_score(yte[b], p[b]) - roc_auc_score(yte[b], p_all[b])
                      for b in boots])
        paired[f"{name} - all"] = {"diff": round(results[name]["auroc"] - results["all"]["auroc"], 4),
                                   "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                            round(float(np.percentile(d, 97.5)), 4)],
                                   **equivalence(d)}
    # kinds against each other: "interchangeable" is a claim about these differences
    only = [n for n in probs if n.endswith(" only")]
    for i, a in enumerate(only):
        for b in only[i + 1:]:
            d = np.array([roc_auc_score(yte[x], probs[a][x]) - roc_auc_score(yte[x], probs[b][x])
                          for x in boots])
            paired[f"{a} - {b}"] = {"diff": round(results[a]["auroc"] - results[b]["auroc"], 4),
                                    "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                             round(float(np.percentile(d, 97.5)), 4)],
                                    **equivalence(d)}
            print(f"  {a} - {b}: {paired[f'{a} - {b}']}")
    for name, r in results.items():
        extra = paired.get(f"{name} - all")
        print(f"  {name:24s} {r['n_clusters']:3d} clusters  AUROC {r['auroc']:.4f}"
              + (f"   vs all {extra['diff']:+.4f} [{extra['ci95'][0]:+.4f}, {extra['ci95'][1]:+.4f}]"
                 if extra else ""))

    from src.paths import versioned
    out = versioned(paths.EXPERIMENTS / f"cluster_kind_ablation_k{args.k}_{args.split}.json")
    out.write_text(json.dumps({
        "split": args.split, "k": args.k, "temp": TEMP, "n_train": len(tr), "n_test": len(te),
        "kind_labels_from": f"{named_path.name} "
                            f"({named['model']}, {named['prompt_id']})",
        "refit_check": {"full_auroc": round(full, 4), "saved": named["model_test_auroc"],
                        "max_univariate_gap": round(max_gap, 4)},
        "bootstrap": B, "results": results, "paired": paired}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
