#!/bin/bash
# SessionStart: a few lines of live research context for Claude. Fast, read-only, never fails.
cd "${CLAUDE_PROJECT_DIR:-.}" 2>/dev/null || exit 0
python3 - <<'EOF' 2>/dev/null
import datetime as d
left = (d.date(2027, 1, 28) - d.date.today()).days
if left >= 0:
    print(f"ICAIL 2027 paper deadline: {left} days left (2027-01-28). Checklist: paper/icail2027/README.md")
EOF
n=$(git status --porcelain -- '*experiments/*' 2>/dev/null | grep -c .)
if [ "${n:-0}" -gt 0 ]; then
  echo "Uncommitted result files: $n (git status -- '*experiments/*'). Results not in git are not part of the record."
fi
exit 0
