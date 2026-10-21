"""Fine-tune a cross-encoder on court citation pairs, then rerank the 93 test candidate lists.

Runs on a Sol GPU (see sol/job.slurm); works on CPU for a --smoke run. Self-contained: needs only
sol/data/*.jsonl|json, torch and transformers.

Loss: listwise -- for each positive, softmax cross-entropy over [pos, its 9 negatives] (the positive
must score highest). Model: law-ai/InLegalBERT (Indian legal pretraining). Max 512 tokens, query
first (truncated to 256), card second.

Evaluation (same top-50 lists the product reranks; targets = reachable court-cited precedents):
  ce        cross-encoder score alone
  llm       the product's current LLM reranker (rerank.v1 scores, 0-3)
  fused     llm score + ce rank as tie-break -> rank by llm first, then ce   (cheap combination)
  rrf       reciprocal-rank fusion of ce and llm orders
Per test set: all 93, and the >=2010 slice (the honest one for the pre2010 model). Paired
bootstrap CI for R@10 against llm.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

D = Path(__file__).resolve().parent / "data"


def encode(tok, qs, ds, dev):
    b = tok(qs, ds, truncation="longest_first", max_length=512, padding=True, return_tensors="pt")
    return {k: v.to(dev) for k, v in b.items()}


def train(args, dev):
    rows = [json.loads(l) for l in open(D / f"pairs_{args.train}.jsonl")]
    cards = {r["doc_id"]: r["text"] for r in map(json.loads, open(D / "cards.jsonl"))}
    random.Random(args.seed).shuffle(rows)
    if args.smoke:
        rows = rows[:64]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (len(rows) // args.bs + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.06)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    model.train()
    t0, step = time.time(), 0
    for ep in range(args.epochs):
        for i in range(0, len(rows), args.bs):
            batch = rows[i:i + args.bs]
            qs, ds = [], []
            for r in batch:
                group = [r["pos"]] + r["neg"][:9]
                group += [r["neg"][0]] * (10 - len(group)) if r["neg"] else [r["pos"]] * (10 - len(group))
                qs += [r["query"][:1500]] * 10
                ds += [cards[x] for x in group]
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = model(**encode(tok, qs, ds, dev)).logits.view(-1, 10)
                loss = F.cross_entropy(logits.float(), torch.zeros(len(batch), dtype=torch.long, device=dev))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0 or args.smoke:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    return tok, model


@torch.no_grad()
def score_test(tok, model, dev, limit=0):
    cards = {r["doc_id"]: r["text"] for r in map(json.loads, open(D / "cards.jsonl"))}
    test = json.loads((D / "test.json").read_text())
    if limit:
        test = dict(list(test.items())[:limit])
    model.eval()
    out = {}
    for c, q in test.items():
        ids = [x for x in q["candidates"] if x in cards]
        s = []
        for i in range(0, len(ids), 25):
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                s += model(**encode(tok, [q["query"][:1500]] * len(ids[i:i + 25]),
                                    [cards[x] for x in ids[i:i + 25]], dev)).logits.view(-1).float().tolist()
        out[c] = dict(zip(ids, s))
    return test, out


@torch.no_grad()
def control(tok, model, dev, limit=0):
    """In-distribution capability control: held-out citing judgments, BM25 top-50 card lists."""
    cards = {r["doc_id"]: r["text"] for r in map(json.loads, open(D / "cards.jsonl"))}
    held = json.loads((D / "heldout.json").read_text())
    if limit:
        held = dict(list(held.items())[:limit])
    model.eval()
    bm, ce = [], []
    for c, q in held.items():
        ids = q["candidates"]
        s = []
        for i in range(0, len(ids), 25):
            with torch.autocast(device_type=dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                s += model(**encode(tok, [q["query"][:1500]] * len(ids[i:i + 25]),
                                    [cards[x] for x in ids[i:i + 25]], dev)).logits.view(-1).float().tolist()
        t = set(q["targets"])
        rk = [x for _, x in sorted(zip(s, ids), key=lambda z: -z[0])]
        bm.append(len(set(ids[:10]) & t) / len(t))
        ce.append(len(set(rk[:10]) & t) / len(t))
    bm, ce = np.array(bm), np.array(ce)
    return {"n": len(held), "bm25_r10": round(float(bm.mean()), 4), "ce_r10": round(float(ce.mean()), 4),
            "ce_minus_bm25": round(float((ce - bm).mean()), 4)}


def evaluate(test, ce, seed=573):
    def rank(c, key):
        lst = test[c]["candidates"]
        return sorted(lst, key=lambda x: (key(c, x), lst.index(x)))
    llm = lambda c, x: -test[c]["llm_scores"].get(x, 1)
    cek = lambda c, x: -ce[c].get(x, -1e9)
    fused = lambda c, x: (-test[c]["llm_scores"].get(x, 1), -ce[c].get(x, -1e9))

    def rrf_rank(c):
        a, b = rank(c, llm), rank(c, cek)
        s = {x: 1 / (60 + a.index(x)) + 1 / (60 + b.index(x)) for x in a}
        return sorted(a, key=lambda x: -s[x])
    arms = {"llm": lambda c: rank(c, llm), "ce": lambda c: rank(c, cek), "fused": lambda c: rank(c, fused),
            "rrf": rrf_rank, "retrieval_order": lambda c: test[c]["candidates"]}
    res = {}
    for sl, keep in (("all", lambda c: True), ("from2010", lambda c: test[c]["year"] >= 2010)):
        qs = [c for c in test if keep(c) and test[c]["targets"]]
        r10 = {}
        for a, f in arms.items():
            r10[a] = np.array([len(set(f(c)[:10]) & set(test[c]["targets"])) / len(test[c]["targets"]) for c in qs])
        rng = np.random.default_rng(seed)
        res[sl] = {"n": len(qs)}
        for a in arms:
            d = r10[a] - r10["llm"]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            res[sl][a] = {"r10": round(float(r10[a].mean()), 4), "vs_llm": round(float(d.mean()), 4),
                          "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="pre2010", choices=["pre2010", "all"])
    ap.add_argument("--model", default="law-ai/InLegalBERT")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8, help="positives per step (x10 sequences)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=573)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(D.parent / "results"))
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}; train={args.train} model={args.model}", flush=True)
    tok, model = train(args, dev)
    test, ce = score_test(tok, model, dev, limit=5 if args.smoke else 0)
    res = {"args": vars(args), "metrics": evaluate(test, ce)}
    if (D / "heldout.json").exists():
        res["control_in_distribution"] = control(tok, model, dev, limit=5 if args.smoke else 0)
        print("control:", res["control_in_distribution"], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.train}_{args.model.split('/')[-1]}_s{args.seed}{'_smoke' if args.smoke else ''}"
    (out / f"ce_{tag}.json").write_text(json.dumps(res, indent=1))
    (out / f"ce_scores_{tag}.json").write_text(json.dumps(ce))
    print(json.dumps(res["metrics"], indent=1))


if __name__ == "__main__":
    main()
