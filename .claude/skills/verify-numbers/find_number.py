#!/usr/bin/env python3
"""Trace numbers to the result files that produced them.

  find_number.py 0.695                 # where does this value come from?
  find_number.py 0.695 --scale 100     # also match 69.5 (percent) and its inverse
  find_number.py --tex paper/icail2027/main.tex      # list every decimal in a doc, traced or not
  find_number.py --tex main.tex --untraced           # only the ones no result file contains

A value "matches" a numeric leaf when the leaf, rounded to the number of decimals written, equals it
(sign ignored, so "+0.111" and "-0.111" both match 0.111; a written "69.5%" also tries 0.695). Matching is
evidence, not proof: the auditor still has to check the matched key means what the text says.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIRS = ["experiments", "v2/experiments", "ft/experiments", "product/experiments"]
NUM = re.compile(r"(?<![\w.\\])[+\-−]?\d+\.\d+")


def leaves(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:5000]):
            yield from leaves(v, f"{path}[{i}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield path, float(obj)


def load_index():
    index = []
    for d in DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for f in sorted(base.rglob("*.json")) + sorted(base.rglob("*.jsonl")):
            rel = str(f.relative_to(ROOT))
            try:
                if f.suffix == ".jsonl":
                    for n, line in enumerate(f.open()):
                        if n >= 20000:
                            break
                        if line.strip():
                            index += [(rel, f"L{n+1}.{p}", v) for p, v in leaves(json.loads(line))]
                else:
                    index += [(rel, p, v) for p, v in leaves(json.load(f.open()))]
            except Exception as e:  # unreadable file is reported, never silently skipped
                print(f"[skip] {rel}: {e}", file=sys.stderr)
    return index


def matches(text, index, scale=None):
    t = text.replace("−", "-").lstrip("+-")
    dec = len(t.split(".")[1]) if "." in t else 0
    target = float(t)
    # (candidate value, decimals to compare at): 69.5 with scale 100 also tries 0.695 at 3 decimals
    cands = [(target, dec)]
    if scale:
        shift = len(str(int(scale))) - 1
        cands += [(target / scale, dec + shift), (target * scale, max(dec - shift, 0))]
    out = []
    for rel, p, v in index:
        if any(round(abs(v), d) == round(c, d) for c, d in cands):
            out.append((rel, p, v))
    # Summary-level keys first: per-case rows and deep array indices match by chance far more often.
    def noise(hit):
        p = hit[1].lower()
        return (p.count("[") + 5 * any(k in p for k in ("per_case", "per_item", "probabilit", "reliability"))
                + 2 * p.startswith("l")
                + 5 * bool(re.search(r"(^|\.)\d{4,}", p)), len(p))
    return sorted(out, key=noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("value", nargs="?")
    ap.add_argument("--tex", help="document to scan (.tex or .md)")
    ap.add_argument("--untraced", action="store_true")
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--max", type=int, default=8, help="max hits shown per value")
    a = ap.parse_args()
    index = load_index()
    print(f"# indexed {len(index):,} numeric leaves under {', '.join(DIRS)}", file=sys.stderr)

    if a.value:
        hits = matches(a.value, index, a.scale)
        for rel, p, v in hits[: a.max * 5]:
            print(f"{rel} :: {p} = {v}")
        if not hits:
            print(f"NO MATCH for {a.value}")
        return

    if a.tex:
        lines = Path(a.tex).read_text().splitlines()
        seen = {}
        for ln, line in enumerate(lines, 1):
            if line.lstrip().startswith("%"):
                continue
            for m in NUM.finditer(line):
                s = m.group()
                if s not in seen:
                    seen[s] = (ln, matches(s, index, 100 if "\\%" in line[m.end():m.end() + 3] else None))
        n_un = 0
        for s, (ln, hits) in seen.items():
            if hits and a.untraced:
                continue
            n_un += not hits
            where = "; ".join(f"{r}::{p}" for r, p, _ in hits[: a.max]) if hits else "UNTRACED"
            more = f" (+{len(hits) - a.max} more)" if len(hits) > a.max else ""
            print(f"L{ln}\t{s}\t{where}{more}")
        print(f"# {len(seen)} distinct decimals, {n_un} untraced", file=sys.stderr)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
