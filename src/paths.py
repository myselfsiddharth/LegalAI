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
VERSION = os.environ.get("LEXGRAPH_VERSION", "").strip()
assert VERSION in ("", "v2", "v2concl"), f"unknown LEXGRAPH_VERSION={VERSION!r}"


def masked_text_path() -> Path:
    """masked_text.jsonl (v1) or masked_text_v2.jsonl; both versions share masked_text exactly."""
    return INTERIM / ("masked_text_v2.jsonl" if VERSION else "masked_text.jsonl")


def corpus_wide_path() -> Path:
    return INTERIM / ("corpus_wide_v2.jsonl" if VERSION else "corpus_wide.jsonl")


def ildc_field() -> str:
    """The order-removed text field to read. In the v2 files `ildc_style_text` IS the v2 primary."""
    return "ildc_style_text_concl" if VERSION == "v2concl" else "ildc_style_text"


def versioned(path: Path) -> Path:
    """A result path with the version appended to its stem: x.json -> x_v2.json."""
    return path.with_name(f"{path.stem}_{VERSION}{path.suffix}") if VERSION else path
