"""The setback test with a fine-tuned model: does the cliff survive InLegalBERT?

The paper's setback result (w0 >> facts, w1 ~= facts) was measured with TF-IDF only. A reviewer's
first objection: a strong model may find reasoning signal in w1 that bag-of-words misses, and the
cliff would then be a property of the weak model, not of the text. This module answers it.

Arms are word windows built exactly as in `src/eval/leakage_setback.py`: a 512-word window of the
order-removed text ending `off` words before the deletion boundary. off=0 is w0, off=512 is w1.
The case set is the TF-IDF setback test's own rule (every arm of that test non-empty), so the
numbers sit beside its table on identical cases.

  python -m ft.setback --build            tokenise the window arms into ft/cache/
  python -m ft.setback --train            fine-tune every arm not yet done (resumable)
  python -m ft.setback --masked-seed 573  re-run the facts-only arm, saving its probabilities
  python -m ft.setback --compare          paired bootstrap; writes ft_setback_summary.json

Each trained arm writes its own result file and per-case probabilities as soon as it finishes, so
an interrupted run loses at most one arm. Nothing here overwrites `ft_masked_InLegalBERT.json`.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src import paths as v1

# The corpus modules are imported inside the functions that need them, so the training step runs
# on a machine (Sol) that has only ft/, src/paths.py and the tokenised cache.
WINDOW = 512                          # must equal src.eval.leakage_setback.WINDOW (asserted in build)

MODEL = "law-ai/InLegalBERT"
CACHE = v1.ROOT / "ft" / "cache"
EXP = v1.ROOT / "ft" / "experiments"
OFFSETS = (512, 128, 256, 0)          # w1 first: it is the comparison the objection is about
SEED = 573
MAXLEN = 512
B = 2000


def masked_arm() -> str:
    """The facts-only arm the windows are compared with: v1's seeds for v1 and v2, whose facts-only
    text is identical; under v3 and v4, seeds trained on that version's cleaned text (built by
    ft.data). v4's cleaning removes more order sentences than v3's, so v3's seeds are not reused."""
    return f"masked_{v1.BASE_VERSION}" if v1.BASE_VERSION in ("v3", "v4") else "masked"


def arm_name(off: int) -> str:
    # v2 arms carry the version, so their cache, probabilities and results never touch v1's
    return f"sb_off{off}" + (f"_{v1.VERSION}" if v1.VERSION else "")


def case_set() -> tuple[dict[str, str], dict[str, int], dict[str, str]]:
    """Order-removed text, labels and split membership for the TF-IDF setback test's case set."""
    from src.data.label_merge import load_final
    from src.eval.leakage_setback import N_WINDOWS, scrub_cues, window
    split = json.loads((v1.SPLITS / "forum_heldout.json").read_text())
    ylab = {d: (1 if r["outcome"] == "WIN" else 0)
            for d, r in load_final().items() if r["outcome"] in ("WIN", "LOSE")}
    masked, ildc = {}, {}
    for line in open(v1.masked_text_path()):
        r = json.loads(line)
        masked[r["doc_id"]] = r["masked_text"] or ""
        ildc[r["doc_id"]] = r[v1.ildc_field()] or ""

    def ok(c: str) -> bool:                 # leakage_setback.main's `ok`, arm by arm
        if c not in ylab or not masked.get(c, "").strip():
            return False
        t = ildc.get(c, "")
        if not t.strip():
            return False
        if not all(window(t, i).strip() for i in range(N_WINDOWS)):
            return False
        if not scrub_cues(window(t, 0)).strip():
            return False
        return len(t.split()) > 512         # ildc_minus128 and ildc_minus512 non-empty

    where = {}
    for part in ("train", "dev", "test"):
        for c in split.get(part, []):
            if ok(c):
                where[c] = part
    return {c: ildc[c] for c in where}, {c: ylab[c] for c in where}, where


def build() -> None:
    from transformers import AutoTokenizer
    from src.eval import leakage_setback as LS
    from src.eval.leakage_setback import window_at

    assert LS.WINDOW == WINDOW, "window size drifted from the TF-IDF setback test"
    tok = AutoTokenizer.from_pretrained(MODEL)
    texts, ylab, where = case_set()
    n = {p: sum(1 for v in where.values() if v == p) for p in ("train", "dev", "test")}
    print(f"case set (TF-IDF setback rule): {n}")
    for off in OFFSETS:
        rows = {"train": [], "dev": [], "test": []}
        for c, part in where.items():
            ids = tok(window_at(texts[c], off, WINDOW), add_special_tokens=False)["input_ids"]
            for s in range(0, len(ids), MAXLEN - 2):
                win = ids[s:s + MAXLEN - 2]
                if len(win) < 32:
                    continue
                rows[part].append({"case_id": c, "label": ylab[c],
                                   "input_ids": [tok.cls_token_id] + win + [tok.sep_token_id]})
        a = arm_name(off)
        for part, v in rows.items():
            with (CACHE / f"{a}_{part}.jsonl").open("w") as f:
                for r in v:
                    f.write(json.dumps(r) + "\n")
        meta = {"arm": a, "offset_words": off, "window_words": WINDOW, "model": MODEL,
                "cases": n, "chunks": {k: len(v) for k, v in rows.items()}}
        (CACHE / f"{a}_meta.json").write_text(json.dumps(meta, indent=1))
        print(f"  {a}: chunks {meta['chunks']}")
    if masked_arm() != "masked":
        from ft.data import build as build_masked
        build_masked(masked_arm(), MODEL)


def _save(arm: str, run: dict, extra: dict) -> None:
    cp = run["test_case_probs"]
    ids = sorted(cp)
    np.savez_compressed(EXP / f"probs_{arm}_InLegalBERT_seed{run['seed']}.npz",
                        case_ids=np.array(ids),
                        probs=np.array([cp[c] for c in ids], dtype=np.float32))
    (EXP / f"ft_{arm}_InLegalBERT_seed{run['seed']}.json").write_text(json.dumps({
        "arm": arm, "model": MODEL, "seed": run["seed"], **extra,
        "dev_best": run["dev_best"], "test": run["test"]}, indent=1))


def train(offsets, seed: int, epochs: int, limit: int) -> None:
    import torch
    from ft.train import run_seed

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    for off in offsets:
        a = arm_name(off)
        if (EXP / f"ft_{a}_InLegalBERT_seed{seed}.json").exists() and not limit:
            print(f"[{time.strftime('%H:%M:%S')}] {a} seed {seed}: done already, skipping")
            continue
        print(f"[{time.strftime('%H:%M:%S')}] === {a} (window ends {off} words before the "
              f"boundary) seed {seed} device={device} ===", flush=True)
        r = run_seed(a, MODEL, seed, epochs, 16, 2e-5, device, limit)
        if limit:
            print("  --limit set: smoke test, nothing saved")
            continue
        _save(a, r, {"offset_words": off, "window_words": WINDOW, "epochs": epochs,
                     "device": device, "case_rule": "src/eval/leakage_setback.py ok()"})


def masked_seed(seed: int, epochs: int) -> None:
    import torch
    from ft.train import run_seed

    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    ma = masked_arm()
    if (EXP / f"ft_{ma}_InLegalBERT_seed{seed}.json").exists():
        print(f"{ma} seed {seed}: done already")
        return
    print(f"[{time.strftime('%H:%M:%S')}] === {ma} seed {seed} (probabilities saved) ===",
          flush=True)
    r = run_seed(ma, MODEL, seed, epochs, 16, 2e-5, device)
    _save(ma, r, {"epochs": epochs, "device": device,
                  "note": (f"{v1.BASE_VERSION} cleaned facts-only text" if ma != "masked" else
                           "re-run of the seed whose probabilities were not saved")})


def _probs(arm: str) -> dict[str, np.ndarray]:
    """Per-case probabilities, averaged over every saved seed of an arm."""
    files = sorted(EXP.glob(f"probs_{arm}_InLegalBERT_seed*.npz"))
    acc: dict[str, list[float]] = {}
    for f in files:
        z = np.load(f)
        for c, p in zip(z["case_ids"], z["probs"]):
            acc.setdefault(str(c), []).append(float(p))
    return {c: np.mean(v) for c, v in acc.items()}, [f.stem.split("seed")[-1] for f in files]


def compare() -> None:
    from sklearn.metrics import roc_auc_score

    from src.eval.metrics import equivalence

    _, ylab, where = case_set()
    test = sorted(c for c, p in where.items() if p == "test")
    ma = masked_arm()
    arms = {ma: _probs(ma)}
    for off in sorted(OFFSETS):
        arms[arm_name(off)] = _probs(arm_name(off))
    have = {a: v for a, v in arms.items() if v[0]}
    common = [c for c in test if all(c in v[0] for v in have.values())]
    y = np.array([ylab[c] for c in common])
    P = {a: np.array([v[0][c] for c in common]) for a, v in have.items()}
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
    idx = [i for i in idx if 0 < y[i].sum() < len(i)]

    def auc(p, i=None):
        return roc_auc_score(y if i is None else y[i], p if i is None else p[i])

    res = {a: {"auroc": round(auc(P[a]), 4), "seeds": have[a][1]} for a in P}
    paired = {}
    pairs = [(a, ma) for a in P if a != ma]
    if arm_name(0) in P:
        pairs += [(arm_name(0), a) for a in P if a.startswith("sb_") and a != arm_name(0)]
    for a, b in pairs:
        d = np.array([auc(P[a], i) - auc(P[b], i) for i in idx])
        paired[f"{a} - {b}"] = {"diff": round(auc(P[a]) - auc(P[b]), 4),
                                "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                         round(float(np.percentile(d, 97.5)), 4)],
                                "ci90": [round(float(np.percentile(d, 5)), 4),
                                         round(float(np.percentile(d, 95)), 4)],
                                **equivalence(d)}
    out = {"model": MODEL, "split": "forum_heldout", "n_test_common": len(common),
           "window_words": WINDOW, "bootstrap": B,
           "facts_only_arm": ma,
           "note": f"{ma} = mean of saved facts-only seeds; each sb_offK = 512-word window ending "
                   "K words before the deletion boundary (sb_off512 is w1)",
           "results": res, "paired": paired}
    v1.versioned(EXP / "ft_setback_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--masked-seed", type=int, default=None)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--offsets", type=int, nargs="+", default=list(OFFSETS))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap train chunks")
    a = ap.parse_args()
    if a.build:
        build()
    if a.train:
        train(a.offsets, a.seed, a.epochs, a.limit)
    if a.masked_seed is not None:
        masked_seed(a.masked_seed, a.epochs)
    if a.compare:
        compare()


if __name__ == "__main__":
    main()
