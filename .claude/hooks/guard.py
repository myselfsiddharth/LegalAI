#!/usr/bin/env python3
"""PreToolUse guard for the LexGraph research repo.

Blocks (exit 2, reason on stderr -> shown to Claude) the actions that have cost this project before or
would damage the research record:
  * `unzip` on anything (AGENTS.md rule 5: invalid UTF-8 names make it abort silently with exit 0)
  * hand edits to result files (*/experiments/*.json|jsonl|npz): results come from scripts only
  * edits to .env, the licensed ILDC release, or the raw PDF corpus
  * force-adding Data/ildc to git, deleting result or corpus directories
  * any Sci-Hub use through the paper-search MCP server
Anything else passes (exit 0). The guard never reads file contents.
"""
import json
import re
import sys

RESULT_FILE = re.compile(r"(^|/)experiments/.*\.(json|jsonl|npz)$")
PROTECTED = [
    (re.compile(r"(^|/)\.env$"), ".env holds the API keys; edit it yourself, outside Claude."),
    (re.compile(r"(^|/)Data/ildc/"), "Data/ildc/ is the ILDC authors' licensed release: read-only, never modified or committed."),
    (re.compile(r"(^|/)Data/raw_pdfs/"), "Data/raw_pdfs/ is the source corpus (26,688 PDFs): read-only."),
]


def block(reason: str) -> None:
    print(f"Blocked by .claude/hooks/guard.py: {reason}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)  # never break the session on a malformed payload
    tool = data.get("tool_name", "")
    inp = data.get("tool_input", {}) or {}

    if tool in ("Edit", "Write", "MultiEdit", "NotebookEdit"):
        path = inp.get("file_path") or inp.get("notebook_path") or ""
        if RESULT_FILE.search(path):
            block("result files under experiments/ are written by scripts, never by hand. "
                  "Fix the script that produces this file and rerun it (see experiment-protocol skill).")
        for pat, why in PROTECTED:
            if pat.search(path):
                block(why)

    elif tool == "Bash":
        cmd = inp.get("command", "")
        if re.search(r"(^|[\s;&|(])unzip(\s|$)", cmd):
            block("never `unzip` here (AGENTS.md rule 5). Use Python zipfile with sanitised names and verify the file count.")
        if re.search(r"\bgit\s+add\b", cmd) and re.search(r"(-f\b|--force)", cmd) and "ildc" in cmd.lower():
            block("ILDC is licensed and must never be committed.")
        if re.search(r"\brm\s+-[a-zA-Z]*r", cmd) and re.search(
                r"(experiments|Data/raw_pdfs|Data/ildc|Data/gold)(/|\s|$)", cmd):
            block("recursive delete of a result, gold or corpus directory. Ask the user to do it if it is really intended.")
        if re.search(r"(^|[\s;&|(])(cat|less|more|head|tail)\s+[^|;&]*\.env(\s|$)", cmd):
            block("do not print .env (API keys). Check a variable is set with: grep -c '^NAME=' .env")

    elif tool.startswith("mcp__paper-search__"):
        if "scihub" in tool.lower() or inp.get("use_scihub") in (True, "true", "True", 1):
            block("Sci-Hub is not used in this project. Use open-access sources, the arXiv server, or ask the user for the PDF.")

    sys.exit(0)


if __name__ == "__main__":
    main()
