"""Controls for the discretisation short paper, pre-registered 2026-12-28 (PREREG_revision.md).

Four objections from a hostile review, each measured on the ladder's case set (identical train and
test cases for every arm, paired bootstrap, 2,000 resamples, seed 573):

1. Regularisation. Every arm used C=0.5 although the arms differ in scale and dimension. Each arm is
   refitted with C chosen by 5-fold CV on train; its preprocessing is unchanged (TF-IDF and binary
   atoms unscaled, dense arms standardised). The TF-IDF vocabulary is fit on all train cases before
   the CV, as in the paper's arms.
2. Era. arm - decade and (arm + decade) - decade for every arm, at the tuned C, and the fact text
   with every digit removed (does the TF-IDF read years?).
3. Is the soft basis "induced", or any projection of the fact embedding? At k=66 and the paper's
   temperature, the k-means centroids are replaced by random unit directions (20 draws), the top-66
   PCA directions of the train facts, 66 random train facts (20 draws) and k-means with other seeds.
4. Kind-ablation null (forum only, where the clusters were named). 1,000 random subsets of the 66
   clusters at the size of each kind.

Run with LEXGRAPH_VERSION=v3. Output: v2/experiments/disc_controls_{split}_v3.json
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
from scipy.sparse import csr_matrix, hstack, issparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import paths as P
from src.data.label_merge import load_final
from src.data.mask import v3_contaminated_ids
from src.extract.induced_vocab import load_fact_texts
from src.predict.features import FeatureBuilder
from v2 import paths
from v2.canon_soft import hard_histogram, soft_histogram

SEED = 573
TEMP = 0.25            # the CV-selected temperature of both s2 v3 runs
C_GRID = [0.001, 0.01, 0.1, 0.5, 1.0, 10.0, 100.0]
B = 2000
N_DRAWS = 20
N_SUBSETS = 1000


def model(C: float, dense: bool):
    lr = LogisticRegression(max_iter=5000, C=C, class_weight="balanced", random_state=SEED)
    return make_pipeline(StandardScaler(), lr) if dense else lr


def tune_C(Xtr, ytr, dense: bool) -> tuple[float, dict]:
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {C: float(cross_val_score(model(C, dense), Xtr, ytr, scoring="roc_auc", cv=cv).mean())
              for C in C_GRID}
    return max(scores, key=scores.get), {str(k): round(v, 4) for k, v in scores.items()}


def with_decade(X, D):
    return hstack([X, csr_matrix(D)]).tocsr() if issparse(X) else np.hstack([X, D])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    ap.add_argument("--exclude-v4-flagged", action="store_true",
                    help="sensitivity: also drop the cases whose facts-only text the v4 cleaning "
                         "flags (masked_text_v4.jsonl, v4_dropped_disposition)")
    ap.add_argument("--arms-only", action="store_true", help="with --exclude-v4-flagged: skip nulls")
    args = ap.parse_args()
    assert P.BASE_VERSION == "v3", "run with LEXGRAPH_VERSION=v3"

    split = json.loads((P.SPLITS / f"{args.split}.json").read_text())
    final = load_final()
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in final.items() if r["outcome"] in ("WIN", "LOSE")}
    masked = {}
    for line in open(P.masked_text_path()):
        r = json.loads(line)
        masked[r["doc_id"]] = r["masked_text"]
    fact_text: dict[str, list[str]] = {}
    for line in open(P.INTERIM / "facts.jsonl"):
        r = json.loads(line)
        fact_text.setdefault(r["case_id"], []).append(r["text"])
    facts, X = load_fact_texts()
    by_case: dict[str, list[int]] = {}
    for i, f in enumerate(facts):
        by_case.setdefault(f["case_id"], []).append(i)
    fb = FeatureBuilder()
    excluded = v3_contaminated_ids()
    n_v4_extra = 0
    if args.exclude_v4_flagged:
        extra = set()
        for line in open(P.INTERIM / "masked_text_v4.jsonl"):
            r = json.loads(line)
            if r.get("v4_dropped_disposition"):
                extra.add(r["doc_id"])
        n_v4_extra = len(extra - excluded)
        excluded = excluded | extra

    def usable(ids):
        return [c for c in ids if c in ylab and c not in excluded and masked.get(c)
                and fact_text.get(c) and fb.canon.get(c) and c in by_case]

    tr, te = usable(split["train"]), usable(split["test"])
    ytr = np.array([ylab[c] for c in tr])
    yte = np.array([ylab[c] for c in te])
    print(f"case set: train {len(tr)}  test {len(te)}  test WIN {yte.mean():.3f}", flush=True)

    rng = np.random.default_rng(SEED)
    boots = []
    while len(boots) < B:
        i = rng.integers(0, len(yte), len(yte))
        if 0 < yte[i].sum() < len(i):
            boots.append(i)

    def paired(pa, pb):
        d = np.array([roc_auc_score(yte[i], pa[i]) - roc_auc_score(yte[i], pb[i]) for i in boots])
        return {"diff": round(float(roc_auc_score(yte, pa) - roc_auc_score(yte, pb)), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4),
                         round(float(np.percentile(d, 97.5)), 4)],
                "ci90": [round(float(np.percentile(d, 5)), 4), round(float(np.percentile(d, 95)), 4)]}

    # ---------------- the arms ----------------------------------------------------------------
    arms: dict[str, tuple] = {}

    def tfidf(texts):
        vec = TfidfVectorizer(max_features=50_000, ngram_range=(1, 2), min_df=3,
                              sublinear_tf=True, strip_accents="unicode")
        return vec.fit_transform(texts[c] for c in tr), vec.transform(texts[c] for c in te)

    ft = {c: " ".join(fact_text[c]) for c in tr + te}
    arms["masked text"] = (*tfidf(masked), False)
    arms["fact text"] = (*tfidf(ft), False)
    arms["fact text, digits removed"] = (*tfidf({c: re.sub(r"\d", " ", t) for c, t in ft.items()}),
                                         False)
    fb.fit(tr)
    gm = fb.space.group_mask(["F"])
    arms["authored atoms"] = (fb.transform(tr)[:, gm], fb.transform(te)[:, gm], False)

    rows = np.array([i for c in tr for i in by_case[c]])

    def kmeans(k, seed):
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5, batch_size=2048).fit(X[rows])
        C = km.cluster_centers_
        return C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)

    def soft(Cn):
        return (np.vstack([soft_histogram(X[by_case[c]], Cn, TEMP) for c in tr]),
                np.vstack([soft_histogram(X[by_case[c]], Cn, TEMP) for c in te]))

    print("fitting centroids", flush=True)
    C66, C345 = kmeans(66, SEED), kmeans(345, SEED)
    arms["induced hard, k=66"] = (np.vstack([hard_histogram(X[by_case[c]], C66) for c in tr]),
                                  np.vstack([hard_histogram(X[by_case[c]], C66) for c in te]), True)
    arms["induced hard, k=345"] = (np.vstack([hard_histogram(X[by_case[c]], C345) for c in tr]),
                                   np.vstack([hard_histogram(X[by_case[c]], C345) for c in te]), True)
    S66 = soft(C66)
    arms["soft, k=66"] = (*S66, True)
    arms["soft, k=345"] = (*soft(C345), True)
    arms["mean fact embedding"] = (np.vstack([X[by_case[c]].mean(0) for c in tr]),
                                   np.vstack([X[by_case[c]].mean(0) for c in te]), True)

    decs = sorted({int(final[c]["year"]) // 10 for c in tr})
    di = {d: i for i, d in enumerate(decs)}

    def dmat(ids):
        M = np.zeros((len(ids), len(decs)), dtype=np.float32)
        for i, c in enumerate(ids):
            j = di.get(int(final[c]["year"]) // 10)
            if j is not None:
                M[i, j] = 1.0
        return M
    Dtr, Dte = dmat(tr), dmat(te)
    arms["decade only"] = (Dtr, Dte, False)

    # ---------------- 1 + 2: tuned C and the era increment ---------------------------------------
    res, probs = {}, {}
    for name, (Xtr, Xte, dense) in arms.items():
        p05 = model(0.5, dense).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        Cb, cvs = tune_C(Xtr, ytr, dense)
        pt = model(Cb, dense).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        probs[name] = pt
        res[name] = {"n_features": int(Xtr.shape[1]), "auroc_C0.5": round(roc_auc_score(yte, p05), 4),
                     "tuned_C": Cb, "train_cv_auroc_by_C": cvs,
                     "auroc_tuned": round(roc_auc_score(yte, pt), 4)}
        if name != "decade only":
            Ctr, Cte = with_decade(Xtr, Dtr), with_decade(Xte, Dte)
            Cbd, _ = tune_C(Ctr, ytr, dense)
            pd_ = model(Cbd, dense).fit(Ctr, ytr).predict_proba(Cte)[:, 1]
            probs[name + " + decade"] = pd_
            res[name]["plus_decade_tuned_C"] = Cbd
            res[name]["auroc_plus_decade"] = round(roc_auc_score(yte, pd_), 4)
        print(f"  {name:28s} feats {Xtr.shape[1]:6d}  C=0.5 {res[name]['auroc_C0.5']:.3f}  "
              f"tuned C={Cb:<6g} {res[name]['auroc_tuned']:.3f}", flush=True)
    for name in arms:
        if name == "decade only":
            continue
        res[name]["minus_decade"] = paired(probs[name], probs["decade only"])
        res[name]["plus_decade_minus_decade"] = paired(probs[name + " + decade"], probs["decade only"])
        print(f"  {name:28s} - decade {res[name]['minus_decade']}   "
              f"(+decade) - decade {res[name]['plus_decade_minus_decade']}", flush=True)
    comparisons = {}
    for a, b in (("masked text", "fact text"), ("fact text", "authored atoms"),
                 ("fact text", "induced hard, k=66"), ("fact text", "soft, k=66"),
                 ("soft, k=66", "induced hard, k=66"), ("soft, k=345", "induced hard, k=345"),
                 ("fact text", "fact text, digits removed"),
                 ("induced hard, k=345", "authored atoms")):
        comparisons[f"{a} - {b} (tuned C)"] = paired(probs[a], probs[b])
        print(f"  {a} - {b}: {comparisons[f'{a} - {b} (tuned C)']}", flush=True)

    if args.exclude_v4_flagged and args.arms_only:
        dest = P.versioned(paths.EXPERIMENTS / f"disc_controls_{args.split}_exv4.json")
        dest.write_text(json.dumps({"split": args.split, "baseline_version": "v3",
                                    "sensitivity": "v4-flagged cases also excluded",
                                    "n_v4_flagged_extra_excluded_corpus": n_v4_extra,
                                    "n_train": len(tr), "n_test": len(te), "C_grid": C_GRID,
                                    "arms": res, "comparisons": comparisons}, indent=1))
        print(f"-> {dest}")
        return

    # ---------------- 3: is the soft basis induced? ----------------------------------------------
    def soft_auroc(Cn):
        Htr, Hte = soft(Cn)
        p = model(0.5, True).fit(Htr, ytr).predict_proba(Hte)[:, 1]
        return p
    p_ind = model(0.5, True).fit(*S66[:1], ytr).predict_proba(S66[1])[:, 1]
    a_ind = roc_auc_score(yte, p_ind)
    nulls: dict[str, list] = {"random unit directions": [], "random train facts": [],
                              "k-means, other seeds": []}
    rs = np.random.default_rng(SEED + 1)
    for _ in range(N_DRAWS):
        G = rs.standard_normal((66, X.shape[1])).astype(np.float32)
        nulls["random unit directions"].append(soft_auroc(G / np.linalg.norm(G, axis=1, keepdims=True)))
        F = X[rs.choice(rows, 66, replace=False)]
        nulls["random train facts"].append(soft_auroc(F / np.linalg.norm(F, axis=1, keepdims=True)))
    for s in (574, 575, 576, 577):
        nulls["k-means, other seeds"].append(soft_auroc(kmeans(66, s)))
    pca = PCA(n_components=66, random_state=SEED).fit(X[rows]).components_
    p_pca = soft_auroc(pca / np.linalg.norm(pca, axis=1, keepdims=True))
    basis = {"induced k-means (seed 573)": round(a_ind, 4),
             "pca_66": {"auroc": round(roc_auc_score(yte, p_pca), 4),
                        "induced_minus": paired(p_ind, p_pca)}}
    for name, ps in nulls.items():
        a = np.array([roc_auc_score(yte, p) for p in ps])
        mean_p = np.mean(ps, axis=0)
        basis[name] = {"n_draws": len(ps), "auroc_mean": round(float(a.mean()), 4),
                       "auroc_min": round(float(a.min()), 4), "auroc_max": round(float(a.max()), 4),
                       "share_at_or_above_induced": round(float((a >= a_ind).mean()), 4),
                       "induced_minus_first_draw": paired(p_ind, ps[0]),
                       "induced_minus_mean_of_draws": paired(p_ind, mean_p)}
        print(f"  basis {name}: {basis[name]}", flush=True)
    print(f"  basis pca_66: {basis['pca_66']}", flush=True)

    out = {"split": args.split, "baseline_version": "v3", "n_train": len(tr), "n_test": len(te),
           "excluded_contaminated_cases_corpus": len(excluded), "seed": SEED, "bootstrap": B,
           "C_grid": C_GRID, "soft_temp": TEMP, "arms": res, "comparisons": comparisons,
           "soft_basis_null_k66": basis,
           "note": "prereg 2026-12-28; tuned C by 5-fold train CV (TF-IDF vocabulary fit on all "
                   "train before CV); basis nulls scored at C=0.5 as the paper's soft arm"}

    # ---------------- 4: kind-ablation null (forum only) -----------------------------------------
    named_path = P.versioned(paths.EXPERIMENTS / f"named_clusters_k66_{args.split}.json")
    if named_path.exists() and not args.exclude_v4_flagged:
        named = json.loads(named_path.read_text())
        if abs(round(a_ind, 4) - named["model_test_auroc"]) > 0.0005:
            raise SystemExit(f"refit {a_ind:.4f} != named {named['model_test_auroc']}: the cluster "
                             "indices would not match their kind labels")
        kinds: dict[str, list[int]] = {}
        for r in named["clusters"]:
            kinds.setdefault(r["kind"] or "unnamed", []).append(r["cluster"])
        Htr, Hte = S66
        rk = np.random.default_rng(SEED + 2)
        null = {}
        for kind, idx in sorted(kinds.items()):
            if len(idx) < 5:
                continue
            obs = roc_auc_score(yte, model(0.5, True).fit(Htr[:, idx], ytr)
                                .predict_proba(Hte[:, idx])[:, 1])
            sims = []
            for _ in range(N_SUBSETS):
                j = rk.choice(66, len(idx), replace=False)
                sims.append(roc_auc_score(yte, model(0.5, True).fit(Htr[:, j], ytr)
                                          .predict_proba(Hte[:, j])[:, 1]))
            sims = np.array(sims)
            null[kind] = {"n_clusters": len(idx), "auroc": round(float(obs), 4),
                          "null_mean": round(float(sims.mean()), 4),
                          "null_central95": [round(float(np.percentile(sims, 2.5)), 4),
                                             round(float(np.percentile(sims, 97.5)), 4)],
                          "percentile_in_null": round(float((sims < obs).mean()), 4)}
            print(f"  kind {kind}: {null[kind]}", flush=True)
        out["kind_null"] = {"subsets_per_kind": N_SUBSETS, "kind_labels_from": named_path.name,
                            "results": null}

    if args.exclude_v4_flagged:
        out["sensitivity"] = "v4-flagged cases also excluded"
        out["n_v4_flagged_extra_excluded_corpus"] = n_v4_extra
    dest = P.versioned(paths.EXPERIMENTS / f"disc_controls_{args.split}"
                                           f"{'_exv4full' if args.exclude_v4_flagged else ''}.json")
    dest.write_text(json.dumps(out, indent=1))
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
