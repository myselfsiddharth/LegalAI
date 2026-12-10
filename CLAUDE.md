@AGENTS.md

# Claude Code specifics

Everything above comes from `AGENTS.md`, the project rules shared with every agent. Edit project facts
there, not here. This section covers only Claude Code tooling. Personal machine details (Sol account,
paths) are in `CLAUDE.local.md`, which is gitignored.

## How to work here

- **Starting a task: read before acting.** For paper work, read `paper/icail2027/README.md`. For
  product work, read `product/RESULTS.md`. For anything quantitative, read the result JSON itself.
- **Plan non-trivial experiments before running them.** State the hypothesis, the control, the metric
  with its interval, and the file the result will be written to. Then run it.
- **Never edit result files by hand** (`*/experiments/*.json|jsonl|npz`). A hook blocks it. Fix the
  script and rerun it.
- **After an experiment:** write the result file, then update whichever record it belongs to (the paper
  or `product/RESULTS.md`), then save a memory if a decision was made.
- Long jobs run detached (`run_in_background`, `caffeinate`). Do not poll them, and do not kill them for being slow.

## Project skills (`.claude/skills/`)

| skill | use it when |
|---|---|
| `experiment-protocol` | before designing, running or reporting any experiment or number |
| `verify-numbers` | after editing the paper or report; traces every number to a result file |
| `cite-check` | before adding or quoting a reference; checks it exists and the quote is in the PDF |
| `lit-review` | positioning or related work: finding and verifying prior work |
| `paper-build` | after any paper edit: build, page count, warnings, anonymity scan (also `/paper-build`) |

General skills worth reaching for: `superpowers:brainstorming` before new research directions,
`superpowers:systematic-debugging` for pipeline failures, `anthropic-skills:deep-research` for broad
literature sweeps, `anthropic-skills:pdf` for reading papers.

## Subagents (`.claude/agents/`)

- `reviewer-2`: a hostile ICAIL reviewer. Run it on a draft section before calling it done.
- `numbers-auditor`: read-only. Traces every number in a document to `experiments/` and reports
  mismatches. Run it before any submission.
- `lit-scout`: searches arXiv, Semantic Scholar, Crossref and the web for prior work. It returns only
  references it verified, with links.

Spawn them only when the user asks or a skill says to. Run independent audits in parallel.

## MCP servers

`.mcp.json` provides these:
- `arxiv`: search, abstracts, full text, LaTeX source and citation graph. Papers are saved to `Docs/papers/`.
- `paper-search`: Semantic Scholar, Crossref, OpenAlex, dblp, SSRN, Google Scholar and more. **Never
  use its Sci-Hub tools or `use_scihub`.** They are denied in settings and blocked by a hook.
- `huggingface`: models, datasets and papers on the Hub (InLegalBERT, ILDC, IL-TUR). It needs a one-time
  OAuth: run `/mcp`, choose huggingface, then authenticate.

These come from user-level plugins: `context7` for library docs (use it before writing code against
transformers, sklearn or streamlit), Exa for web search, and Playwright or Chrome DevTools for the
Streamlit UI.

## Hooks (`.claude/settings.json`)

- **PreToolUse guard** (`.claude/hooks/guard.py`) blocks: `unzip`; edits to `.env`, `Data/ildc/`,
  `Data/raw_pdfs/` and result files; force-adding ILDC to git; deleting result directories; Sci-Hub.
- **SessionStart** (`.claude/hooks/session_context.sh`) prints the days left to the ICAIL deadline and
  any uncommitted result files.
