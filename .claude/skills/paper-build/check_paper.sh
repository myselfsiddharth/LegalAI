#!/bin/bash
# Build the ICAIL paper and run submission checks: page limit, LaTeX warnings, anonymity.
# Usage: bash .claude/skills/paper-build/check_paper.sh [paper_dir]   (default paper/icail2027)
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
DIR="${1:-$ROOT/paper/icail2027}"
LIMIT=10   # ICAIL 2027 long paper: 10 pages including references
cd "$DIR" || { echo "no such dir: $DIR"; exit 1; }

echo "== build (tectonic, keeping the log)"
if ! tectonic --keep-logs main.tex >/tmp/paper_build_$$.out 2>&1; then
  tail -30 /tmp/paper_build_$$.out; echo "BUILD FAILED"; exit 1
fi
echo "ok"

echo "== pages"
pages=$(pdfinfo main.pdf | awk '/^Pages:/{print $2}')
echo "$pages pages (limit $LIMIT incl. references)"; [ "$pages" -gt "$LIMIT" ] && echo "OVER LIMIT"

echo "== LaTeX warnings"
grep -E "undefined|Citation .* undefined|Reference .* undefined|multiply defined" main.log | sort -u | head -20 || true
printf "overfull hboxes: %s\n" "$(grep -c '^Overfull \\hbox' main.log)"
grep -A1 '^Overfull \\hbox' main.log | grep -oE 'lines [0-9]+--[0-9]+' | head -5 | sed 's/^/  at /'

echo "== anonymity (non-comment .tex lines, PDF text, PDF metadata)"
terms='Arizona|\bASU\b|\bSol\b supercomputer|Voyager|LexGraph|LegalAI|Templeton'
LOCAL="$ROOT/.claude/anon_terms.local.txt"   # personal names, one per line, gitignored
if [ -f "$LOCAL" ]; then extra=$(grep -v '^\s*$' "$LOCAL" | paste -sd'|' -); [ -n "$extra" ] && terms="$terms|$extra"; fi
found=0
for f in *.tex *.bib; do
  hits=$(grep -nEi "$terms" "$f" | grep -vE '^[0-9]+:\s*%')
  [ -n "$hits" ] && { echo "-- $f"; echo "$hits" | head -10; found=1; }
done
pt=$(pdftotext main.pdf - | grep -nEi "$terms")
[ -n "$pt" ] && { echo "-- main.pdf text"; echo "$pt" | head -10; found=1; }
meta=$(pdfinfo main.pdf | grep -Ei '^(Author|Creator|Producer|Title|Subject|Keywords):' | grep -Ei "$terms")
[ -n "$meta" ] && { echo "-- PDF metadata"; echo "$meta"; found=1; }
grep -q 'documentclass\[[^]]*anonymous' main.tex || { echo "-- acmart 'anonymous' option missing"; found=1; }
[ $found = 0 ] && echo "clean"
echo "== self-citation phrasing (review it by eye)"
grep -nEi "our (previous|prior|earlier) work|we previously|in \[?our\]? (earlier|prior)" main.tex | head -5 || true
rm -f /tmp/paper_build_$$.out
