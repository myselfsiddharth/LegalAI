"""Is the boundary advantage outcome DISCLOSURE, or dispositive REASONING concentrated near the end?

Pre-registered in experiments/paper1/PREREG_revision.md (section B) before any run. Read that first:
the arms, the comparisons and the readings were fixed there, and this module implements them.

The setback test shows the advantage of the final window (w0) sits within ~128-256 words of the
deletion boundary. A judge may also put the most decisive reasoning there, so position alone cannot
separate disclosure from concentrated reasoning. Here every sentence of w0 and of w1 (the window
ending 512 words earlier) is tagged with a role, and the model is retrained on windows with the
disclosure removed:

    EXPLICIT   this court's overall outcome stated (disposition, consequential order, costs, overall
               conclusion about the appeal or the decision under challenge)
    IMPLICIT   the outcome signalled but not stated
    HOLDING    this court's conclusion on one issue, without the overall outcome
    REASONING  analysis without a conclusion of this court
    OTHER      facts, history, lower courts, counsel's submissions, citations, fragments

THE TAGS ARE AI ANNOTATION, NOT HUMAN. Two open-weight LLMs tag blind (one window per call, w0 and w1
windows shuffled together, no position, label or case context). Calls that never return are counted
as dropped, separately from schema failures and from count mismatches. A case enters the scored set
only if both taggers returned a valid tag list for both of its windows.

    python -m src.eval.reasoning_scrub tag   --split forum_heldout [--limit 20] [--workers 8]
    python -m src.eval.reasoning_scrub score --split forum_heldout
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from src import paths
from src.eval import metrics
from src.eval.leakage_setback import WINDOW, lr, vec, window
from src.eval.tail_reading import case_set
from src.llm import client

SEED = 573
B = 2000
PROMPT_ID = "sentence_role.v1"
TAGGERS = ("qwen3-235b-a22b", "gemma4-31b-it")
ROLES = ("EXPLICIT", "IMPLICIT", "HOLDING", "REASONING", "OTHER")
DISCLOSURE = {"EXPLICIT", "IMPLICIT"}
REASONING = {"HOLDING", "REASONING"}
WINDOWS = {"w0": 0, "w1": 1}


# ---------------------------------------------------------------------------------------------
# sentences
# ---------------------------------------------------------------------------------------------
# Words that end in a full stop without ending a sentence in Indian judgments. Over-splitting is
# the lesser error (a fragment is tagged OTHER), but splitting "S. 53A" or "Ltd." on every
# occurrence would make a quarter of the units fragments.
_ABBR = {
    "mr", "mrs", "ms", "dr", "smt", "shri", "sri", "hon'ble", "honble", "no", "nos", "s", "ss",
    "sec", "secs", "art", "arts", "cl", "o", "r", "rs", "vs", "v", "ltd", "co", "corpn", "pvt",
    "inc", "i.e", "e.g", "viz", "etc", "para", "paras", "p", "pp", "vol", "ch", "cf", "ibid",
    "supra", "j", "jj", "cj", "air", "scc", "scr", "cr", "crl", "civ", "govt", "dist", "distt",
    "st", "u/s", "w.e.f", "approx", "anr", "ors", "asstt", "addl", "sh", "km", "ft", "sq", "yds",
    "a.i.r", "s.c.r", "s.c.c", "m.p", "u.p", "a.p", "h.p", "j.k", "c.p.c", "cr.p.c", "i.p.c",
}
_END = re.compile(r"[.?!][\"')\]]*$")


def sentences(text: str) -> list[list[str]]:
    """Split a window into sentences, as word lists, so arms rebuild the window word for word."""
    out, cur = [], []
    for w in text.split():
        cur.append(w)
        if not _END.search(w):
            continue
        core = re.sub(r"[\"')\]]*$", "", w).rstrip(".?!").lstrip("(\"'[").lower()
        if core in _ABBR or re.fullmatch(r"[a-z]", core) or re.fullmatch(r"\d{1,3}", core):
            continue                         # abbreviation, an initial, or "para 12." numbering
        out.append(cur)
        cur = []
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------------------------
# tagging
# ---------------------------------------------------------------------------------------------
class Tag(BaseModel):
    i: int
    role: Literal["EXPLICIT", "IMPLICIT", "HOLDING", "REASONING", "OTHER"]


class Tags(BaseModel):
    roles: list[Tag]


def tag_window(model: str, sents: list[list[str]]) -> dict:
    numbered = "\n".join(f"[{k + 1}] {' '.join(s)}" for k, s in enumerate(sents))
    msgs = [{"role": "system", "content": client.load_prompt(PROMPT_ID)},
            {"role": "user", "content": f"## EXCERPT ({len(sents)} sentences)\n\n{numbered}"}]
    for attempt in (1, 2):
        r = client.complete(msgs, model=model, json_schema=Tags, prompt_id=PROMPT_ID,
                            max_tokens=40 * len(sents) + 200)
        if not r.ok:
            return {"status": "dropped", "error": r.error}
        if r.parsed is None:
            return {"status": "schema_fail", "raw": r.text[:300]}
        got = {t.i: t.role for t in r.parsed.roles}
        if sorted(got) == list(range(1, len(sents) + 1)):
            return {"status": "ok", "roles": [got[k] for k in range(1, len(sents) + 1)],
                    "attempts": attempt}
        # the list does not cover the sentences one-to-one: ask once more, with the count stated
        msgs = msgs + [{"role": "assistant", "content": r.text},
                       {"role": "user", "content":
                        f"Your list has {len(r.parsed.roles)} entries with numbers "
                        f"{sorted(got)[:5]}... There are exactly {len(sents)} sentences, numbered "
                        f"1 to {len(sents)}. Reply again with exactly one entry for each."}]
    return {"status": "count_mismatch", "n_sentences": len(sents), "n_returned": len(got)}


def tags_path(split: str):
    base = paths.EXPERIMENTS / "paper1" / f"sentence_roles_ai_{split}.jsonl"
    if paths.BASE_VERSION == "v3":
        # v3 cleans the facts-only baseline and keeps the v2 cuts: the windows, and so their tags,
        # are v2's. Scoring reads each window from its tag record, so v3 scores the v2 windows.
        return base.with_name(f"{base.stem}_v2{base.suffix}")
    return paths.versioned(base)


def seed_v4_tags(split: str) -> None:
    """v4 moves the cut in ~10% of cases. A v4 window whose sentences are identical to its v2
    window keeps the v2 tag records (copied by this function, never by hand); every other window
    is tagged afresh by the same taggers and prompt. Runs once, when the v4 tag file is absent."""
    out = tags_path(split)
    if out.exists():
        return
    _, _, _, _, ildc = case_set(split)
    want = {}
    for c, t in ildc.items():
        for wname, i in WINDOWS.items():
            want[(c, wname)] = [" ".join(x) for x in sentences(window(t, i))]
    src = paths.EXPERIMENTS / "paper1" / f"sentence_roles_ai_{split}_v2.jsonl"
    kept = moved = 0
    with out.open("w") as f:
        for line in open(src):
            r = json.loads(line)
            if r["tag"]["status"] != "ok":
                continue
            if want.get((r["case_id"], r["window"])) == r["sentences"]:
                r["carried_from"] = "v2"
                f.write(json.dumps(r) + "\n")
                kept += 1
            else:
                moved += 1
    print(f"v4 tags seeded from v2: {kept} records carried (window unchanged), {moved} not carried")


def run_tag(split: str, limit: int, workers: int) -> None:
    assert paths.BASE_VERSION != "v3", "v3 scores the v2 tags; tag under LEXGRAPH_VERSION=v2"
    if paths.BASE_VERSION == "v4":
        seed_v4_tags(split)        # windows unchanged from v2 keep their v2 tags
    tr, te, ylab, masked, ildc = case_set(split)
    print(f"case set: train {len(tr)}, test {len(te)}")
    cases = tr + te
    if limit:
        rng = np.random.default_rng(SEED)
        cases = sorted(rng.choice(te, size=min(limit, len(te)), replace=False).tolist())
        print(f"PILOT: {len(cases)} test cases only")

    out = tags_path(split) if not limit else tags_path(split).with_name(
        f"sentence_roles_ai_{split}_pilot{limit}.jsonl")
    done = set()
    if out.exists():
        for line in open(out):
            r = json.loads(line)
            if r["tag"]["status"] == "ok":   # anything that failed is retried on a rerun
                done.add((r["case_id"], r["window"], r["model"]))   # jobs are keyed by model
    jobs = []
    for c in cases:
        for wname, i in WINDOWS.items():
            s = sentences(window(ildc[c], i))
            for m in TAGGERS:
                if (c, wname, m) not in done:
                    jobs.append((c, wname, m, s))
    rng = np.random.default_rng(SEED)
    jobs = [jobs[k] for k in rng.permutation(len(jobs))]   # w0 and w1 interleaved, blind
    print(f"{len(done)} tagged already; {len(jobs)} calls to make ({workers} workers)", flush=True)

    lock = threading.Lock()
    status = Counter()
    trset = set(tr)

    def one(job):
        c, wname, m, s = job
        t = tag_window(m, s)
        rec = {"case_id": c, "window": wname, "tagger": f"ai_tagger:{m}", "model": m,
               "split": "train" if c in trset else "test",
               "sentences": [" ".join(x) for x in s], "tag": t}
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            status[t["status"]] += 1
            n = sum(status.values())
            if n % 200 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)}  {dict(status)}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(one, jobs))
    print(f"done: {dict(status)} -> {out}")


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------
def load_tags(split: str) -> dict:
    """(case, window) -> {"sentences": [...], tagger: [roles]} keeping the last ok record."""
    by = {}
    for line in open(tags_path(split)):
        r = json.loads(line)
        k = (r["case_id"], r["window"])
        e = by.setdefault(k, {"sentences": r["sentences"], "status": {}})
        e["status"][r["model"]] = r["tag"]["status"]
        if r["tag"]["status"] == "ok":
            e[r["model"]] = r["tag"]["roles"]
    return by


def join(sents, keep) -> str:
    return " ".join(s for s, k in zip(sents, keep) if k)


def last_words(text: str, k: int) -> str:
    w = text.split()
    return " ".join(w[len(w) - k:]) if k > 0 else ""


def run_score(split: str, explicit: bool = False) -> None:
    tr, te, ylab, masked, ildc = case_set(split)
    tags = load_tags(split)

    def complete(c):
        return all(m in tags.get((c, w), {}) for w in WINDOWS for m in TAGGERS)

    drop_tr = [c for c in tr if not complete(c)]
    drop_te = [c for c in te if not complete(c)]
    tr = [c for c in tr if complete(c)]
    te = [c for c in te if complete(c)]
    calls = Counter(s for e in tags.values() for s in e["status"].values())
    print(f"tag calls by status: {dict(calls)}")
    print(f"cases with complete tags: train {len(tr)} (dropped {len(drop_tr)}), "
          f"test {len(te)} (dropped {len(drop_te)})")
    assert len(te) >= 0.95 * (len(te) + len(drop_te)), "over 5% of test cases lack tags"

    m1, m2 = TAGGERS
    arms = {a: {} for a in ("masked", "w0", "w1", "w0_nodisc", "w0_nodisc_both",
                            "w0_nodisc_nohold", "w0_randdel", "w0_disc_only", "w1_nodisc",
                            "w0_reason", "w1_reason", "w0_posdel")}
    if explicit:
        # POST HOC (2026-12-29, review item; not pre-registered): delete only sentences that state the
        # outcome (EXPLICIT), keeping the evaluative IMPLICIT ones, plus a volume-matched random control.
        # Written to a separate file; the pre-registered arms above are untouched.
        for a in ("w0_noexpl", "w0_noexpl_both", "w0_noexpl_randdel"):
            arms[a] = {}
    expl_words = {}
    removed_words, desc = {}, Counter()
    pos_roles = {"w0_last128": Counter(), "w0_rest": Counter(), "w1": Counter()}
    for c in tr + te:
        arms["masked"][c] = masked[c]
        parts = {}
        for w in WINDOWS:
            e = tags[(c, w)]
            s, r1, r2 = e["sentences"], e[m1], e[m2]
            disc_any = [a in DISCLOSURE or b in DISCLOSURE for a, b in zip(r1, r2)]
            disc_both = [a in DISCLOSURE and b in DISCLOSURE for a, b in zip(r1, r2)]
            hold_any = [a == "HOLDING" or b == "HOLDING" for a, b in zip(r1, r2)]
            reason = [a in REASONING and b in REASONING for a, b in zip(r1, r2)]
            parts[w] = dict(s=s, disc_any=disc_any, disc_both=disc_both, hold_any=hold_any,
                            reason=reason)
            # where in the text each role sits (descriptive; words counted, tagger 1 and 2 pooled)
            n_words = sum(len(x.split()) for x in s)
            seen = 0
            for x, a, b in zip(s, r1, r2):
                nw = len(x.split())
                bucket = ("w1" if w == "w1" else
                          "w0_last128" if seen + nw > n_words - 128 else "w0_rest")
                pos_roles[bucket][a] += nw
                pos_roles[bucket][b] += nw
                seen += nw
        p0, p1 = parts["w0"], parts["w1"]
        s0 = p0["s"]
        arms["w0"][c] = " ".join(s0)
        arms["w1"][c] = " ".join(p1["s"])
        arms["w0_nodisc"][c] = join(s0, [not d for d in p0["disc_any"]])
        arms["w0_nodisc_both"][c] = join(s0, [not d for d in p0["disc_both"]])
        arms["w0_nodisc_nohold"][c] = join(s0, [not (d or h) for d, h in
                                                zip(p0["disc_any"], p0["hold_any"])])
        arms["w0_disc_only"][c] = join(s0, p0["disc_any"])
        arms["w1_nodisc"][c] = join(p1["s"], [not d for d in p1["disc_any"]])
        if explicit:
            e0 = tags[(c, "w0")]
            ex_any = [a == "EXPLICIT" or b == "EXPLICIT" for a, b in zip(e0[m1], e0[m2])]
            ex_both = [a == "EXPLICIT" and b == "EXPLICIT" for a, b in zip(e0[m1], e0[m2])]
            arms["w0_noexpl"][c] = join(s0, [not d for d in ex_any])
            arms["w0_noexpl_both"][c] = join(s0, [not d for d in ex_both])
            tgt = sum(len(x.split()) for x, d in zip(s0, ex_any) if d)
            expl_words[c] = tgt
            erng = np.random.default_rng([SEED, zlib.crc32(c.encode()), 1])
            keep_e, gone_e = [True] * len(s0), 0
            for k in erng.permutation(len(s0)):
                if gone_e >= tgt:
                    break
                keep_e[k] = False
                gone_e += len(s0[k].split())
            arms["w0_noexpl_randdel"][c] = join(s0, keep_e)
        # the deletion control: random whole sentences, removing the same volume per case
        target = sum(len(x.split()) for x, d in zip(s0, p0["disc_any"]) if d)
        removed_words[c] = target
        rng = np.random.default_rng([SEED, zlib.crc32(c.encode())])
        keep, gone = [True] * len(s0), 0
        for k in rng.permutation(len(s0)):
            if gone >= target:
                break
            keep[k] = False
            gone += len(s0[k].split())
        arms["w0_randdel"][c] = join(s0, keep)
        # the position-matched control (2026-12-10): the same volume of NON-disclosure sentences,
        # taken nearest the disclosure sentences (ties: nearer the boundary). Disclosure sits late
        # in the window; this deletes from the same place without deleting disclosure.
        dpos = [k for k, d in enumerate(p0["disc_any"]) if d]
        if dpos:
            cand = sorted((k for k, d in enumerate(p0["disc_any"]) if not d),
                          key=lambda k: (min(abs(k - j) for j in dpos), -k))
        else:
            cand = []
        keep_p, gone = [True] * len(s0), 0
        for k in cand:
            if gone >= target:
                break
            keep_p[k] = False
            gone += len(s0[k].split())
        arms["w0_posdel"][c] = join(s0, keep_p)
        desc["posdel_words_short"] += max(0, target - gone)   # too little non-disclosure text left
        # reasoning only, volume-matched per case: both truncated to the final k words
        r0 = join(s0, p0["reason"])
        r1_ = join(p1["s"], p1["reason"])
        k = min(len(r0.split()), len(r1_.split()))
        arms["w0_reason"][c] = last_words(r0, k)
        arms["w1_reason"][c] = last_words(r1_, k)
        desc["reason_matched_words"] += k
        desc["reason_empty"] += int(k == 0)

    ytr = np.array([ylab[c] for c in tr])
    yte = np.array([ylab[c] for c in te])
    probs, results = {}, []
    for name, t in arms.items():
        v = vec()
        try:
            Xtr = v.fit_transform(t[c] for c in tr)
        except ValueError:                   # an arm empty everywhere has no vocabulary
            probs[name] = np.full(len(te), 0.5)
            results.append({"name": name, "auroc": 0.5, "note": "empty vocabulary"})
            continue
        m = lr().fit(Xtr, ytr)
        pr = m.predict_proba(v.transform(t[c] for c in te))[:, 1]
        probs[name] = pr
        r = metrics.evaluate(yte, m.predict(v.transform(t[c] for c in te)), pr, name=name)
        r["mean_words_test"] = round(float(np.mean([len(t[c].split()) for c in te])), 1)
        r["share_empty_test"] = round(float(np.mean([not t[c].strip() for c in te])), 4)
        results.append(r)
        print(f"  {name:18s} AUROC={r['auroc']:.3f}  ({r['mean_words_test']:.0f} words, "
              f"{r['share_empty_test']:.0%} empty)")

    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(yte), len(yte)) for _ in range(B)]
    boots = [b for b in boots if 0 < yte[b].sum() < len(b)]

    def auc(name, b=None):
        return roc_auc_score(yte if b is None else yte[b], probs[name] if b is None else probs[name][b])

    def paired(a, b):
        d = np.array([auc(a, x) - auc(b, x) for x in boots])
        return {"diff": round(auc(a) - auc(b), 4),
                "ci95": [round(float(np.percentile(d, 2.5)), 4),
                         round(float(np.percentile(d, 97.5)), 4)],
                "ci_excludes_zero": bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0),
                **metrics.equivalence(d)}

    comps = {}
    for a, b in (("w0", "masked"), ("w1", "masked"),
                 ("w0_nodisc", "masked"),                     # primary 1
                 ("w0_randdel", "w0_nodisc"),                 # primary 2
                 ("w0_reason", "w1_reason"),                  # primary 3
                 ("w0_nodisc_both", "masked"), ("w0_nodisc_nohold", "masked"),
                 ("w0_disc_only", "masked"), ("w1_nodisc", "masked"),
                 ("w0_nodisc", "w1_nodisc"), ("w0_reason", "masked"), ("w1_reason", "masked"),
                 ("w0", "w0_nodisc"), ("w0", "w0_randdel"),
                 ("w0_posdel", "w0_nodisc"), ("w0_posdel", "masked"), ("w0", "w0_posdel")):
        comps[f"{a} - {b}"] = paired(a, b)
        x = comps[f"{a} - {b}"]
        print(f"  {a + ' - ' + b:28s} {x['diff']:+.4f} {x['ci95']}  90% {x['ci90']}"
              f"{'  EQUIV' if x['equivalent_at_delta'] else ''}")

    if explicit:
        ex = {}
        for a, b in (("w0_noexpl", "masked"), ("w0_noexpl_both", "masked"),
                     ("w0_noexpl_randdel", "w0_noexpl"), ("w0", "w0_noexpl"),
                     ("w0_noexpl", "w0_nodisc"), ("w0_nodisc", "masked"), ("w0", "masked")):
            ex[f"{a} - {b}"] = paired(a, b)
            print(f"  [explicit-only] {a + ' - ' + b:28s} {ex[f'{a} - {b}']['diff']:+.4f} "
                  f"{ex[f'{a} - {b}']['ci95']}")
        out = paths.versioned(paths.EXPERIMENTS / "paper1" / f"reasoning_scrub_explicit_{split}.json")
        out.write_text(json.dumps({
            "WARNING": "AI ANNOTATION by two LLMs, not human. POST HOC arm (2026-12-29), not "
                       "pre-registered: added after review to separate outcome-stating (EXPLICIT) "
                       "from outcome-signalling (IMPLICIT) sentences.",
            "split": split, "n_train": len(tr), "n_test": len(te),
            "baseline_version": paths.VERSION or "v1",
            "rule": "w0_noexpl: delete sentences either tagger calls EXPLICIT; _both: both taggers; "
                    "_randdel: same words per case deleted at random",
            "mean_words_removed_explicit_test": round(float(np.mean([expl_words[c] for c in te])), 1),
            "results": [r for r in results if r["name"].startswith(("w0_noexpl", "w0", "masked"))],
            "paired": ex}, indent=1))
        print(f"-> {out}")
        return

    # primary 4: the share of the boundary advantage that disclosure carries
    num = np.array([auc("w0", x) - auc("w0_nodisc", x) for x in boots])
    den = np.array([auc("w0", x) - auc("masked", x) for x in boots])
    share = num / den
    share_res = {"share": round((auc("w0") - auc("w0_nodisc")) / (auc("w0") - auc("masked")), 4),
                 "ci95": [round(float(np.percentile(share, 2.5)), 4),
                          round(float(np.percentile(share, 97.5)), 4)]}
    print(f"  share of the w0 advantage removed by the scrub: {share_res}")

    # sensitivity (PREREG deviation 2026-12-10): test cases whose v2 boundary was an operative
    # sentence, not the region fallback. Same fitted models; comparisons re-bootstrapped on the subset.
    sens = {"boundary_source_available": bool(paths.VERSION)}
    if paths.VERSION:
        src_of = {}
        with open(paths.masked_text_path()) as f:
            for line in f:
                r = json.loads(line)
                src_of[r["doc_id"]] = r.get("v2_boundary_source")
        join_rate = sum(c in src_of for c in te) / len(te)
        assert join_rate >= 0.99, f"boundary-source join matched only {join_rate:.1%} of test cases"
        idx = np.array([i for i, c in enumerate(te) if src_of.get(c) == "operative"])
        ys = yte[idx]
        srng = np.random.default_rng(SEED)      # seeded once: one generator for all draws
        sboots = [idx[b] for b in (srng.integers(0, len(idx), len(idx))
                                   for _ in range(B)) if 0 < yte[idx[b]].sum() < len(b)]
        assert len({tuple(x[:20]) for x in sboots[:50]}) > 1, "subset bootstraps are identical"
        def pair_sub(a, b):
            d = np.array([auc(a, x) - auc(b, x) for x in sboots])
            full_d = roc_auc_score(ys, probs[a][idx]) - roc_auc_score(ys, probs[b][idx])
            return {"diff": round(float(full_d), 4),
                    "ci95": [round(float(np.percentile(d, 2.5)), 4),
                             round(float(np.percentile(d, 97.5)), 4)],
                    **metrics.equivalence(d)}
        sens.update({
            "subset": "test cases with v2_boundary_source == 'operative'",
            "n_test_subset": int(len(idx)), "n_test_region_fallback": int(len(te) - len(idx)),
            "paired": {f"{a} - {b}": pair_sub(a, b) for a, b in (
                ("w0", "masked"), ("w0_nodisc", "masked"), ("w0_randdel", "w0_nodisc"),
                ("w0_posdel", "w0_nodisc"), ("w0_reason", "w1_reason"))}})
        for k, v in sens["paired"].items():
            print(f"  [operative-only n={len(idx)}] {k:24s} {v['diff']:+.4f} {v['ci95']}")

    # how far the two AI taggers agree, sentence by sentence
    a1, a2 = [], []
    for c in te:
        for w in WINDOWS:
            a1 += tags[(c, w)][m1]
            a2 += tags[(c, w)][m2]
    agree = {
        "n_sentences_test": len(a1),
        "kappa_5way": round(float(cohen_kappa_score(a1, a2)), 4),
        "kappa_disclosure_vs_not": round(float(cohen_kappa_score(
            [x in DISCLOSURE for x in a1], [x in DISCLOSURE for x in a2])), 4),
        "raw_agreement_5way": round(float(np.mean([x == y for x, y in zip(a1, a2)])), 4)}
    print(f"  tagger agreement (test sentences): {agree}")

    roles_by_position = {}
    for k, cnt in pos_roles.items():
        tot = sum(cnt.values())
        roles_by_position[k] = {r: round(cnt[r] / tot, 4) for r in ROLES}
        print(f"  word share by role, {k:11s} " +
              "  ".join(f"{r[:4]} {cnt[r] / tot:.3f}" for r in ROLES))

    p = comps["w0_nodisc - masked"]
    q = comps["w0_reason - w1_reason"]
    full = comps["w0 - masked"]["diff"]
    if (p["equivalent_at_delta"] or (p["diff"] < 0.03 and not p["ci_excludes_zero"])) \
            and comps["w0_randdel - w0_nodisc"]["ci95"][0] > 0 and not q["ci_excludes_zero"]:
        reading = "LEAKAGE (pre-registered reading 1)"
    elif p["ci95"][0] > 0 and p["diff"] >= full / 2 and q["ci95"][0] > 0:
        reading = "REASONING CONCENTRATION (pre-registered reading 2)"
    else:
        reading = "MIXED (pre-registered reading 3): report the share"
    print(f"\n  READING: {reading}")

    out = paths.versioned(paths.EXPERIMENTS / "paper1" / f"reasoning_scrub_{split}.json")
    out.write_text(json.dumps({
        "WARNING": "The sentence roles are AI ANNOTATION by two LLMs, not human. Never report as "
                   "expert or gold.",
        "preregistration": "experiments/paper1/PREREG_revision.md section B",
        "split": split, "taggers": [f"ai_tagger:{m}" for m in TAGGERS], "prompt_id": PROMPT_ID,
        "window_words": WINDOW, "n_train": len(tr), "n_test": len(te),
        "dropped_cases_incomplete_tags": {"train": len(drop_tr), "test": len(drop_te)},
        "tag_calls_by_status": dict(calls),
        "consensus": {"disclosure": "either tagger EXPLICIT or IMPLICIT (primary); both "
                                    "(w0_nodisc_both)", "reasoning": "both taggers HOLDING or "
                                    "REASONING"},
        "mean_words_removed_by_scrub_test": round(float(np.mean([removed_words[c] for c in te])), 1),
        "reason_arms_empty_cases": desc["reason_empty"],
        "posdel_words_short_total": desc["posdel_words_short"],
        "baseline_version": paths.VERSION or "v1",
        "windows_from": str(tags_path(split).name),
        "results": results, "paired": comps, "share_of_advantage_removed": share_res,
        "sensitivity_operative_boundary_only": sens,
        "tagger_agreement": agree, "role_word_share_by_position": roles_by_position,
        "equivalence_delta": metrics.EQUIV_DELTA, "bootstrap": len(boots), "reading": reading},
        indent=1))
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("tag", "score"))
    ap.add_argument("--split", default="forum_heldout")
    ap.add_argument("--limit", type=int, default=0, help="pilot: tag this many test cases only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--explicit-only", action="store_true",
                    help="post hoc (2026-12-29): EXPLICIT-only scrub arms, separate output file")
    args = ap.parse_args()
    if args.stage == "tag":
        run_tag(args.split, args.limit, args.workers)
    else:
        run_score(args.split, explicit=args.explicit_only)


if __name__ == "__main__":
    main()
