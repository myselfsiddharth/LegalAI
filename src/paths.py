"""Canonical paths. One place, so no module guesses at layout.

NOTE on case: the spec writes `data/`, but this repo already has `Data/` and
macOS APFS is case-insensitive -- `data/` and `Data/` resolve to the same inode here.
We standardise on `Data/` so the same code works on a case-SENSITIVE filesystem
(Linux CI, a teammate on Linux) where the two would be different directories.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "Data"
RAW_PDFS = DATA / "raw_pdfs"
DATASET = DATA / "Legal AI Dataset"
LAND_XLSX = DATASET / "filtered_land_disputes.xlsx"
CITATIONS_DIR = DATASET / "citations"

INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
GOLD = DATA / "gold"
PATTERNS = DATA / "patterns"
SPLITS = DATA / "splits"
CACHE = DATA / "cache"

ONTOLOGY = ROOT / "ontology"
PROMPTS = ROOT / "prompts"
EXPERIMENTS = ROOT / "experiments"

# Stage 0 outputs
CASE_REGISTRY = INTERIM / "case_registry.jsonl"
CASE_TEXT = INTERIM / "case_text.jsonl"

for _d in (INTERIM, PROCESSED, GOLD, PATTERNS, SPLITS, CACHE):
    _d.mkdir(parents=True, exist_ok=True)


# ---- Paper revision VERSION 2 (2026-12-09) ---------------------------------------------------------
# Not related to the v2/ folder (the element rebuild). This is the exact-boundary deletion of the
# operative order: see src/data/mask.py (MaskedCase, the v2 fields) and
# experiments/paper1/PREREG_revision.md. Unset, every script reads and writes exactly what it did
# before, so no v1 result is ever overwritten.
#   LEXGRAPH_VERSION=v2       primary: the decision deleted from its first operative sentence on
#   LEXGRAPH_VERSION=v2concl  the concluding passage deleted too
# ---- VERSION 3 (2026-12-10): the v2 cuts on a cleaned baseline. The facts-only text loses the
# reporter's header (Author/Bench lines, CITATOR INFO, ACT and HEADNOTE: everything before the
# judgment heading except the title) and every strong disposition sentence anywhere in the
# judgment, including the orders of earlier opinions. The order-removed text loses the header and
# the headnote too. v1 and v2 files are untouched; v3 reads and writes *_v3 files.
#   LEXGRAPH_VERSION=v3       primary
#   LEXGRAPH_VERSION=v3concl  the concluding passage deleted too
VERSION = os.environ.get("LEXGRAPH_VERSION", "").strip()
assert VERSION in ("", "v2", "v2concl", "v3", "v3concl", "v4", "v4concl"), f"unknown LEXGRAPH_VERSION={VERSION!r}"
BASE_VERSION = VERSION.removesuffix("concl")     # "" | v2 | v3 | v4: which masked/corpus file to read
CLEAN_BASELINE = BASE_VERSION in ("v3", "v4")    # v4 = the v3 cleaned baseline + the v4 cut


def masked_text_path() -> Path:
    """masked_text.jsonl (v1), masked_text_v2.jsonl (v2, v2concl) or masked_text_v3.jsonl."""
    return INTERIM / (f"masked_text_{BASE_VERSION}.jsonl" if VERSION else "masked_text.jsonl")


def corpus_wide_path() -> Path:
    return INTERIM / (f"corpus_wide_{BASE_VERSION}.jsonl" if VERSION else "corpus_wide.jsonl")


def ildc_field() -> str:
    """The order-removed text field to read. In the v2/v3 files `ildc_style_text` IS that
    version's primary."""
    return "ildc_style_text_concl" if VERSION.endswith("concl") else "ildc_style_text"


def versioned(path: Path) -> Path:
    """A result path with the version appended to its stem: x.json -> x_v2.json."""
    return path.with_name(f"{path.stem}_{VERSION}{path.suffix}") if VERSION else path
