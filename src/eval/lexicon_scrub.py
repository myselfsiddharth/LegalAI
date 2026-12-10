"""A scrub that needs no LLM: is the final-window advantage carried by an outcome vocabulary that
a classifier learns on ANOTHER split?

The sentence-role scrub (reasoning_scrub.py) removes what two LLMs tagged as disclosure, and the
lexical cue audit uses the labeller's own patterns, so neither is independent of a model or of the
labels' construction. Here the vocabulary is learned from data alone:

  1. On split A's training cases (minus any case in split B's test set, since the splits overlap),
     fit the setback test's classifier on the final 512-word window (w0) and take the K n-grams
     with the largest positive and the K with the largest negative weights.
  2. On split B, delete from w0 every sentence containing one of those n-grams (`w0_lexscrub`), and,
     as the control, the same number of words in random whole sentences (`w0_lexrand`).
  3. Score masked, w0, w0_lexscrub and w0_lexrand on split B with the same classifier, paired
     bootstrap on the same test cases.

Reading: if `w0_lexscrub` falls to the facts-only baseline while `w0_lexrand` stays above it, the
advantage sits in sentences using an outcome vocabulary that transfers across splits, which is what
disclosure predicts. Run both directions (A=forum, B=temporal and back).

  LEXGRAPH_VERSION=v3 python -m src.eval.lexicon_scrub --learn forum_heldout --apply temporal_2004_2013
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
from sklearn.metrics import roc_auc_score

from src import paths
from src.eval import metrics
from src.eval.leakage_setback import SEED, lr, vec, window
from src.eval.reasoning_scrub import sentences
from src.eval.tail_reading import case_set

K = 25          # n-grams per direction
MIN_DF = 20     # training windows an n-gram must occur in
CONC = 2.0      # times more w0 windows than w1 windows
B = 2000


def learn_lexicon(split: str, exclude: set[str]) -> tuple[list[str], int]:
    """The K most WIN-weighted and K most LOSE-weighted n-grams of the w0 classifier, among n-grams
    concentrated at the boundary: in at least MIN_DF training windows, and at least CONC times as
    many w0 windows as w1 windows. Without the concentration filter the top weights include party
    words ("respondent", "appellant") that occur in most sentences, and the scrub deletes the
    window rather than a vocabulary."""
    tr, _te, ylab, _masked, ildc = case_set(split)
    tr = [c for c in tr if c not in exclude]
    v = vec()
    X0 = v.fit_transform(window(ildc[c], 0) for c in tr)
    X1 = v.transform(window(ildc[c], 1) for c in tr)
    m = lr().fit(X0, np.array([ylab[c] for c in tr]))
    names = np.array(v.get_feature_names_out())
    df0 = np.asarray((X0 > 0).sum(0)).ravel()
    df1 = np.asarray((X1 > 0).sum(0)).ravel()
    ok = (df0 >= MIN_DF) & (df0 >= CONC * np.maximum(df1, 1))
    coef = np.where(ok, m.coef_[0], 0.0)
    order = np.argsort(coef)
    win = [str(x) for x, c in zip(names[order[::-1]], coef[order[::-1]]) if c > 0][:K]
    lose = [str(x) for x, c in zip(names[order], coef[order]) if c < 0][:K]
    return win + lose, len(tr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", default="forum_heldout")
    ap.add_argument("--apply", default="temporal_2004_2013")
    args = ap.parse_args()

    tr, te, ylab, masked, ildc = case_set(args.apply)
    lex, n_learn = learn_lexicon(args.learn, exclude=set(te))
    print(f"lexicon learned on {args.learn} ({n_learn} training cases, {args.apply} test excluded): "
          f"{K} + {K} n-grams")
    n_win = sum(1 for _ in lex[:K])
    print("  WIN-leaning: " + ", ".join(lex[:15]))
    print("  LOSE-leaning: " + ", ".join(lex[n_win:n_win + 15]))

    analyzer = vec().build_analyzer()
    arms = {a: {} for a in ("masked", "w0", "w1", "w0_lexscrub", "w0_lexrand")}
    removed, share_sents = {}, []
    for c in tr + te:
        w0 = window(ildc[c], 0)
        s0 = sentences(w0)
        hit = []
        for s in s0:
            toks = " " + " ".join(analyzer(" ".join(s))) + " "
            hit.append(any(f" {g} " in toks for g in lex))
        arms["masked"][c] = masked[c]
        arms["w0"][c] = " ".join(" ".join(s) for s in s0)
        arms["w1"][c] = window(ildc[c], 1)
        arms["w0_lexscrub"][c] = " ".join(" ".join(s) for s, h in zip(s0, hit) if not h)
        target = sum(len(s) for s, h in zip(s0, hit) if h)
        removed[c] = target
        share_sents.append(sum(hit) / max(1, len(s0)))
        rng = np.random.default_rng([SEED, zlib.crc32(c.encode())])
        keep, gone = [True] * len(s0), 0
        for k in rng.permutation(len(s0)):
            if gone >= target:
                break
            keep[k] = False
            gone += len(s0[k])
        arms["w0_lexrand"][c] = " ".join(" ".join(s) for s, kp in zip(s0, keep) if kp)

    ytr = np.array([ylab[c] for c in tr])
    yte = np.array([ylab[c] for c in te])
    probs, results = {}, []
    for name, t in arms.items():
        v = vec()
        docs_tr = [t[c] if t[c].strip() else "_empty_" for c in tr]
        docs_te = [t[c] if t[c].strip() else "_empty_" for c in te]
        m = lr().fit(v.fit_transform(docs_tr), ytr)
        probs[name] = m.predict_proba(v.transform(docs_te))[:, 1]
        r = {"name": name, "auroc": round(float(roc_auc_score(yte, probs[name])), 4),
             "mean_words_test": round(float(np.mean([len(t[c].split()) for c in te])), 1),
             "share_empty_test": round(float(np.mean([not t[c].strip() for c in te])), 4)}
        results.append(r)
        print(f"  {name:12s} AUROC={r['auroc']:.3f}  ({r['mean_words_test']:.0f} words, "
              f"{r['share_empty_test']:.0%} empty)")

    rng = np.random.default_rng(SEED)
    boots = [b for b in (rng.integers(0, len(yte), len(yte)) for _ in range(B))
             if 0 < yte[b].sum() < len(b)]

    def paired(a, b):
        d = np.array([roc_auc_score(yte[x], probs[a][x]) - roc_auc_score(yte[x], probs[b][x])
                      for x in boots])
        return {"diff": round(float(roc_auc_score(yte, probs[a]) - roc_auc_score(yte, probs[b])), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4),
                         round(float(np.percentile(d, 97.5)), 4)],
                **metrics.equivalence(d)}

    comps = {}
    for a, b in (("w0", "masked"), ("w1", "masked"), ("w0_lexscrub", "masked"),
                 ("w0_lexrand", "masked"), ("w0_lexrand", "w0_lexscrub"), ("w0", "w0_lexscrub")):
        comps[f"{a} - {b}"] = paired(a, b)
        x = comps[f"{a} - {b}"]
        print(f"  {a + ' - ' + b:24s} {x['diff']:+.4f} {x['ci95']}  90% {x['ci90']}")

    out = paths.versioned(paths.EXPERIMENTS / "paper1" /
                          f"lexicon_scrub_{args.learn}_to_{args.apply}.json")
    out.write_text(json.dumps({
        "question": "does deleting sentences that use an outcome vocabulary learned on another "
                    "split remove the final-window advantage, where deleting as many random "
                    "words does not?",
        "learn_split": args.learn, "apply_split": args.apply, "k_per_direction": K,
        "min_df": MIN_DF, "concentration": CONC,
        "n_learn_train": n_learn, "learn_excludes_apply_test": True,
        "n_train": len(tr), "n_test": len(te), "baseline_version": paths.VERSION or "v1",
        "lexicon_rule": f"top {K} by LR weight each way among n-grams in >= {MIN_DF} training "
                        f"w0 windows and >= {CONC}x as many w0 as w1 windows",
        "lexicon": lex,
        "mean_words_removed_test": round(float(np.mean([removed[c] for c in te])), 1),
        "mean_share_sentences_removed": round(float(np.mean(share_sents)), 4),
        "results": results, "paired": comps, "bootstrap": len(boots),
        "equivalence_delta": metrics.EQUIV_DELTA}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
