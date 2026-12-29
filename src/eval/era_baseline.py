"""How much of the facts-only baseline is the era of decision? (reviewer item M7)

The setback test compares windows against the facts-only input. A reader should know how much of that
baseline a model gets from the decade alone, since outcome rates drift over time. This script rebuilds
`leakage_setback.py`'s identical case set (same split, same labels, same usable filter, same seed),
fits class-balanced logistic regression on a decade one-hot, and reports its AUROC with paired
differences against the facts-only and final-window TF-IDF models on the same test cases.

On a temporal split (train <= 2004, test > 2013) the test decades never occur in training, so the
decade model is degenerate there (AUROC 0.5) and is reported only for completeness.

  LEXGRAPH_VERSION=v4 python -m src.eval.era_baseline --split forum_heldout
      -> experiments/paper1/era_baseline_forum_heldout_v4.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from src import paths
from src.data.label_merge import load_final
from src.eval import metrics
from src.eval.leakage_setback import N_WINDOWS, SEED, lr, vec, window

YEAR_SRC = paths.CASE_REGISTRY


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="forum_heldout")
    a = ap.parse_args()
    split = json.loads((paths.SPLITS / f"{a.split}.json").read_text())
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    year = {json.loads(l)["doc_id"]: json.loads(l)["year"] for l in open(YEAR_SRC)}

    masked, ildc = {}, {}
    for line in open(paths.masked_text_path()):
        r = json.loads(line)
        masked[r["doc_id"]] = r["masked_text"]
        ildc[r["doc_id"]] = r[paths.ildc_field()]
    arms = {"masked": masked}
    for i in range(N_WINDOWS):
        arms[f"w{i}"] = {d: window(t, i) for d, t in ildc.items()}
    for cut in (128, 512):   # leakage_setback's usable filter needs these arms non-empty too
        arms[f"ildc_minus{cut}"] = {d: " ".join(t.split()[:-cut]) if len(t.split()) > cut else ""
                                    for d, t in ildc.items()}

    def ok(c):
        return c in ylab and all(arms[x].get(c, "").strip() for x in arms)
    tr = [c for c in split["train"] if ok(c)]
    te = [c for c in split["test"] if ok(c)]
    missing = [c for c in tr + te if not year.get(c)]
    assert len(missing) / len(tr + te) < 0.01, f"{len(missing)} cases have no year"
    ytr = np.array([ylab[c] for c in tr])
    yte = np.array([ylab[c] for c in te])

    probs = {}
    enc = OneHotEncoder(handle_unknown="ignore")
    dec = lambda cs: [[str((year.get(c) or 0) // 10 * 10)] for c in cs]
    m = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced", random_state=SEED)
    m.fit(enc.fit_transform(dec(tr)), ytr)
    probs["decade"] = m.predict_proba(enc.transform(dec(te)))[:, 1]
    for name in ("masked", "w0"):
        v = vec()
        mm = lr().fit(v.fit_transform(arms[name][c] for c in tr), ytr)
        probs[name] = mm.predict_proba(v.transform(arms[name][c] for c in te))[:, 1]

    def paired(x, y):
        rng = np.random.default_rng(SEED)
        d = []
        for _ in range(2000):
            i = rng.integers(0, len(yte), len(yte))
            if len(set(yte[i].tolist())) < 2:
                continue
            d.append(roc_auc_score(yte[i], probs[x][i]) - roc_auc_score(yte[i], probs[y][i]))
        pt = roc_auc_score(yte, probs[x]) - roc_auc_score(yte, probs[y])
        return {"diff": round(float(pt), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)],
                **metrics.equivalence(d)}

    out = {"split": a.split, "baseline_version": paths.VERSION or "v1",
           "n_train": len(tr), "n_test": len(te),
           "test_decades": sorted({dec([c])[0][0] for c in te}),
           "auroc": {k: round(float(roc_auc_score(yte, p)), 4) for k, p in probs.items()},
           "paired": {"masked - decade": paired("masked", "decade"),
                      "w0 - decade": paired("w0", "decade")},
           "note": "decade one-hot into class-balanced LR (C=0.5); identical case set to leakage_setback"}
    dest = paths.versioned(paths.EXPERIMENTS / "paper1" / f"era_baseline_{a.split}.json")
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
