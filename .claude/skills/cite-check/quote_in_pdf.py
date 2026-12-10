#!/usr/bin/env python3
"""Is this quote (or close paraphrase) actually in that PDF?

  quote_in_pdf.py paper.pdf "not simply from vocabulary discretization alone"
  quote_in_pdf.py paper.pdf --file quotes.txt        # one quote per line

Extracts text with pdftotext, normalises ligatures, hyphenation, quotes and whitespace, then reports
for each quote: EXACT (verbatim after normalisation), CLOSE (best window >= 0.85 similar: likely
reformatted, check by eye) or ABSENT (best < 0.85: do not attribute it to this paper). Prints the best
matching passage and its page so the claim can be checked in context.
"""
import argparse
import difflib
import re
import subprocess
import sys


def norm(s: str) -> str:
    s = s.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi")
    s = re.sub(r"[‘’‚′]", "'", s)
    s = re.sub(r"[“”„″]", '"', s)
    s = re.sub(r"[‐-―−]", "-", s)
    s = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", s)  # de-hyphenate line breaks
    return re.sub(r"\s+", " ", s).strip().lower()


def pages(pdf: str):
    out = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"pdftotext failed: {out.stderr.strip()}")
    return [norm(p) for p in out.stdout.split("\f")]


def best_window(q: str, text: str):
    words, qw = text.split(" "), q.split(" ")
    n = len(qw)
    best = (0.0, "")
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(q)
    step = max(1, n // 4)
    for i in range(0, max(1, len(words) - n + 1), step):
        for span in (n - 2, n, n + 3):
            w = " ".join(words[i:i + max(span, 1)])
            sm.set_seq1(w)
            if sm.real_quick_ratio() < best[0] or sm.quick_ratio() < best[0]:
                continue
            r = sm.ratio()
            if r > best[0]:
                best = (r, w)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("quote", nargs="?")
    ap.add_argument("--file")
    a = ap.parse_args()
    quotes = [a.quote] if a.quote else [l.strip() for l in open(a.file) if l.strip()]
    pg = pages(a.pdf)
    for q in quotes:
        nq = norm(q)
        hit = next((i for i, p in enumerate(pg) if nq in p), None)
        if hit is not None:
            print(f"EXACT  p.{hit + 1}  \"{q}\"")
            continue
        r, w, page = max(((*best_window(nq, p), i) for i, p in enumerate(pg)), key=lambda t: t[0])
        verdict = "CLOSE " if r >= 0.85 else "ABSENT"
        print(f"{verdict} p.{page + 1}  sim={r:.2f}  \"{q}\"\n        best passage: \"{w}\"")


if __name__ == "__main__":
    main()
