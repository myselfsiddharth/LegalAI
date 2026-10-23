"""Second-stage rerank that reads the judgment (deep_read.v1), shared by the evaluation
(exp_deep_read.py) and the live pipeline.

The card reranker scores 0-3 from a short card; in a 200-deep pool a median of 26 candidates tie at 3.
Each of those is read here -- card plus the four passages of the judgment most related to the memo's
issues -- and scored 0-100 for how likely a lawyer arguing this client's case would cite it. On 93
held-out narratives this lifts on-point precision of the top 10 by +3.7 points [+1.4, +5.9] judged from
passages, and +3.2 [+1.3, +5.3] judged from cards alone (product/experiments/usefulness_*.json);
court-cited recall is unchanged.
"""
from __future__ import annotations

from pydantic import BaseModel

from src.llm import client
from product.rerank import render_card
from product.verifier_v2 import best_passages

PROMPT = "deep_read.v1"
MODEL = "qwen3-235b-a22b-instruct-2507"


class Read(BaseModel):
    score: int = 0
    issue: str = ""
    why: str = ""


def issues_text(memo: dict) -> str:
    return " ".join(memo["issues"]) + " " + " ".join(memo.get("doctrines", []))


def read_one(query: str, issues: str, title: str, card: dict | None, text: str, model: str = MODEL,
             max_tokens: int = 600) -> dict:
    """{"score": 0-100 or None if unparsed, "issue", "why"}."""
    ps = best_passages(text, issues, k=4) if text else []
    body = (query + "\n\n## CANDIDATE JUDGMENT\n\n" + render_card(1, title, card)
            + "\n\nPassages from the judgment:\n" + "\n\n".join(f"[{i}] {p[:1200]}" for i, p in enumerate(ps, 1)))
    r = client.complete([{"role": "system", "content": client.load_prompt(PROMPT)},
                         {"role": "user", "content": body}], model=model, json_schema=Read,
                        prompt_id=PROMPT, max_tokens=max_tokens)
    if r.parsed is None:
        return {"score": None, "issue": "", "why": ""}
    return {"score": max(0, min(100, r.parsed.score)), "issue": r.parsed.issue, "why": r.parsed.why}


def order(cands: list[str], card: dict, deep: dict) -> list[str]:
    """Deep-read candidates by read score (card score, then first-stage rank, break ties), then the
    rest in card-rerank order. `cands` is the first-stage order."""
    pos = {x: i for i, x in enumerate(cands)}
    read = [x for x in cands if deep.get(x) is not None]
    rest = sorted((x for x in cands if deep.get(x) is None), key=lambda x: (-card.get(x, 1), pos[x]))
    return sorted(read, key=lambda x: (-deep[x], -card.get(x, 1), pos[x])) + rest
