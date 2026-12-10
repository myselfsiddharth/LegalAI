---
name: verify-numbers
description: Use after editing the ICAIL paper, the report, or any write-up, and before any submission, to trace every number in the document to the experiments/*.json result file that produced it and flag numbers that are untraced, stale, or misdescribed.
---

# Verify numbers against the result files

The record is `experiments/`, `v2/experiments/`, `ft/experiments/`, `product/experiments/`. The report
(`writeup/LexGraph_Report.tex`) is **not** a source: it is known to be wrong in places (see the
discrepancy table in `paper/icail2027/README.md`).

## Steps
1. **Scan the document**:
   ```bash
   python3 .claude/skills/verify-numbers/find_number.py --tex paper/icail2027/main.tex --untraced
   ```
   It lists every decimal that matches no numeric leaf in any result file. Each needs a source, or it
   needs fixing. Integers such as n, counts and word offsets are not scanned, so check them by hand
   (`find_number.py 885`).
2. **Check the traced ones mean what the text says.** A match is evidence, not proof: with ~47k numeric
   leaves, a 3-decimal value can match by chance. For every headline claim (abstract, intro,
   contributions, tables, figure captions), run `find_number.py <value>`, open the matched file and key,
   and confirm:
   - same quantity (AUROC vs accuracy, mean vs median, diff vs level)
   - same split (`forum_heldout`, temporal, random, ILDC), same n, same seeds
   - interval and significance as stated in the text
   - rounding is honest (0.0965 → "0.097", not "0.10")
3. **Check derived numbers** (differences, ratios, "4–7×") by recomputing them from the source values.
4. **Report** as a table: `line | text says | file::key | value | verdict (OK / MISMATCH / UNTRACED / WRONG-QUANTITY)`.
   Propose the fix for each problem. Do not silently "correct" the paper toward the file without showing
   the diff: the user decides.

For a large document, or before submission, the `numbers-auditor` subagent runs this whole
procedure read-only. Spawn it in parallel with `reviewer-2`.
