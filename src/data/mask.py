"""Stage 1 (§5.2): build `masked_text` -- the only text a predictor is allowed to see.

§0.4 calls leakage the single most important correctness rule in the project, so this module
is deliberately conservative: when a unit's role is unclear it is EXCLUDED, because a false
"facts" label silently inflates every downstream number while a false "analysis" label only
costs recall.

What survives: the facts narrative, the pleadings and prayers, and each side's arguments as
summarised by the court.
What is removed: the court's analysis, the operative order, the HEADNOTE, and any sentence
carrying an outcome cue.

## The HEADNOTE

79.5% of pre-2000 judgments carry one and 0.0% of post-2000 judgments do. It states the
outcome outright and lists the authorities relied on, so it is pure leakage and is dropped
whole. Note the consequence for §5.3: because its presence is almost perfectly determined by
era, a train-on-old / test-on-new split conflates "later in time" with "structurally
different document". That confound survives the masking and has to be reported, not masked
away -- which is why the court-held-out split is run alongside.

## Prior-court disposition: separated, not deleted

19.2% of outcome-shaped cues sit in the FIRST 30% of a judgment. Those are the procedural
recital -- "the High Court dismissed the suit" -- not this court's holding. That text is
simultaneously a legitimate fact about the case's history and the strongest single predictor
available, because an apex court affirms far more often than it reverses.

Deleting it would remove real facts; keeping it silently would let a model win by reading the
court below. So it goes into its own channel, `prior_court_text`, excluded from
`masked_text`. §10.2's ablation then runs with and without it, and the gap measures how much
of any headline accuracy is the shortcut rather than the law.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, asdict, field
from functools import lru_cache

from src import paths
from src.data.segment import Unit, segment

# --- outcome cues: sentence-level scrub, applied regardless of a unit's role -------------
OUTCOME_CUE = re.compile(
    r"\b(?:we\s+(?:hold|allow|dismiss|set\s+aside|quash|decree|direct|conclude|are\s+of\s+the"
    r"\s+(?:view|opinion))"
    r"|in\s+the\s+result|in\s+the\s+premises|for\s+the\s+(?:foregoing|aforesaid|above)\s+reasons"
    r"|(?:appeal|appeals|petition|petitions|suit|suits|slp)\s+(?:is|are|stands?|shall\s+stand)"
    r"\s+(?:hereby\s+)?(?:allowed|dismissed|rejected|accepted|partly\s+allowed)"
    r"|(?:is|are)\s+hereby\s+(?:allowed|dismissed|quashed|set\s+aside)"
    r"|no\s+order\s+as\s+to\s+costs|with\s+costs\s+throughout"
    r"|appeal\s+(?:allowed|dismissed)\s*\.|petition\s+(?:allowed|dismissed)\s*\."
    r"|we\s+find\s+(?:no\s+)?(?:merit|force|substance)"
    r"|cannot\s+be\s+sustained|deserves?\s+to\s+be\s+(?:allowed|dismissed))\b", re.I)

# --- the court's own reasoning: exclude the unit -----------------------------------------
ANALYSIS_CUE = re.compile(
    r"\b(?:in\s+our\s+(?:opinion|view|judgment)|we\s+are\s+(?:unable|satisfied|inclined|not)"
    r"|it\s+is\s+(?:well\s+settled|settled\s+law|trite)|the\s+law\s+is\s+well\s+settled"
    r"|we\s+(?:agree|disagree|concur)|in\s+our\s+considered\s+(?:opinion|view)"
    r"|we\s+(?:see|find)\s+no\s+(?:reason|ground|merit|infirmity)"
    r"|the\s+(?:contention|submission|argument)\s+(?:is|must)\s+(?:not\s+)?"
    r"(?:be\s+)?(?:accepted|rejected|devoid)"
    r"|there\s+is\s+(?:no\s+)?(?:merit|force|substance)\s+in|rightly\s+held"
    r"|we\s+have\s+(?:carefully\s+)?(?:considered|examined|perused))\b", re.I)

# --- a party's argument, as summarised by the court: KEEP ---------------------------------
ARGUMENT_CUE = re.compile(
    r"\b(?:learned\s+(?:counsel|senior\s+counsel|advocate|Attorney|Solicitor)"
    r"|(?:it\s+(?:is|was)\s+(?:contended|submitted|urged|argued|pleaded))"
    r"|(?:contended|submitted|urged|argued)\s+(?:that|before\s+us|on\s+behalf)"
    r"|on\s+behalf\s+of\s+the\s+(?:appellant|respondent|petitioner|plaintiff|defendant)"
    r"|the\s+(?:appellant|respondent|petitioner)'?s?\s+(?:case|contention|submission)\s+is)\b",
    re.I)

# --- pleadings and prayers: KEEP ----------------------------------------------------------
PLEADING_CUE = re.compile(
    r"\b(?:filed\s+a\s+suit|instituted\s+a\s+suit|suit\s+for\s+(?:declaration|possession|partition"
    r"|specific\s+performance|injunction|cancellation|redemption)"
    r"|prayed\s+for|prayer\s+(?:is|was|clause)|sought\s+a\s+declaration|plaint|written\s+statement"
    r"|relief\s+(?:claimed|sought)|cause\s+of\s+action)\b", re.I)

# --- page furniture: STRIPPED from the text, not used to classify a unit ------------------
#
# The extractor interleaves a page footer ("Indian Kanoon - http://indiankanoon.org/doc/123/ 7")
# at every page boundary. Treating that as a CAPTION cue made any unit spanning a page break a
# caption, which discarded the argument text inside it: measured over 400 judgments, 245 argument
# units were lost to this pattern alone. Page furniture is removed before segmentation instead.
PAGE_FURNITURE = re.compile(
    r"Indian\s+Kanoon\s*-+\s*https?://\S*indiankanoon\.org\S*\s*\d*"
    r"|https?://\S*indiankanoon\.org\S*", re.I)


def strip_page_furniture(text: str) -> str:
    return PAGE_FURNITURE.sub(" ", text)


# --- the case caption / reporting apparatus: drop -----------------------------------------
CAPTION_CUE = re.compile(
    r"Equivalent\s+citations|From\s+the\s+Judgment"
    r"|^\s*(?:HEADNOTE|JUDGMENT|J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|ORDER)\s*:?\s*$"
    # A counsel LISTING, which is apparatus: "For the Appellant: Mr X, Senior Advocate". It must
    # be followed by a colon or sit at the start of a line. Without that constraint it matched
    # "learned counsel for the appellant submitted ...", losing 338 argument units in 400
    # judgments -- ordinary argument text, which is exactly what §5.2 means to KEEP.
    r"|(?:^|\n)\s*For\s+the\s+(?:Appellant|Respondent|Petitioner)s?\s*[:\-]"
    r"|For\s+the\s+(?:Appellant|Respondent|Petitioner)s?\s*:\s*(?:M/s|Mr|Mrs|Ms|Shri|Sri|Dr)\b"
    r"|Appeal\s+by\s+Special\s+Leave"
    r"|The\s+Judgment\s+of\s+the\s+Court\s+was\s+delivered", re.I | re.M)

HEADNOTE_START = re.compile(r"^\s*HEADNOTE\s*:?\s*$", re.M | re.I)
# The HEADNOTE runs until the judgment proper begins.
JUDGMENT_START = re.compile(
    r"^\s*(?:J\s*U\s*D\s*G\s*M\s*E\s*N\s*T|JUDGMENT|JUDGEMENT|ORDER)\s*:?\s*$", re.M)

PRIOR_COURT_DISPOSITION = re.compile(
    r"\b(?:the\s+)?(?:High\s+Court|trial\s+court|trial\s+Judge|First\s+Appellate\s+Court"
    r"|lower\s+appellate\s+court|District\s+Judge|Subordinate\s+Judge|Civil\s+Judge"
    r"|Division\s+Bench|learned\s+Single\s+Judge|Tribunal|Collector|Land\s+Acquisition\s+Officer)\b"
    r"[^.]{0,140}?\b(?:dismissed|allowed|decreed|rejected|set\s+aside|upheld|affirmed|confirmed"
    r"|remanded|quashed|granted|refused|declined|reversed)\b", re.I)

KEEP_ROLES = {"facts", "pleadings", "arguments"}

# An ILDC-style input, for the comparison in src/eval/reasoning_ablation.py.
#
# Malik et al. (ACL 2021) construct ILDC by deleting "end section(s) directly stating the decision
# ... since that is what we aim to predict", and state that they "consider (along with the facts)
# the entire case (except the judgment)". So the court's REASONING is retained; only the
# disposition is removed. Their best model reads the last 512 tokens, which they justify because
# "the last parts of case proceedings usually contain the main information about the case and the
# rationale behind the judgment".
#
# §5.2 of this project excludes the analysis section as well, on the ground that reasoning is
# written knowing the outcome. These two role sets make that difference measurable on identical
# cases rather than argued about.
ILDC_STYLE_ROLES = KEEP_ROLES | {"analysis", "unclear", "headnote", "caption"}
ILDC_STYLE_NO_HEADNOTE_ROLES = KEEP_ROLES | {"analysis", "unclear", "caption"}


@dataclass
class MaskedCase:
    doc_id: str
    year: int
    masked_text: str
    ildc_style_text: str                       # + the court's reasoning; order still removed
    ildc_style_no_headnote: str                # same, minus the pre-2000 HEADNOTE artifact
    prior_court_text: str                      # the shortcut channel, kept out of masked_text
    n_chars_original: int
    n_chars_masked: int
    kept_spans: list[list[int]] = field(default_factory=list)
    unit_roles: list[str] = field(default_factory=list)
    role_counts: dict = field(default_factory=dict)
    dropped_sentences_outcome_cue: int = 0
    headnote_dropped_chars: int = 0
    order_region_start: int | None = None
    # ---- VERSION 2 (2026-12-09). ildc_style_text above is v1 and stays byte-identical, so every
    # v1 result reproduces. v1 keeps or drops a whole unit by where it STARTS, so the judgment's last
    # paragraph, which starts before the order boundary and runs past it, was kept whole, operative
    # order included (an operative disposition sentence in 32% of forum w0 windows). v2 cuts at an
    # exact character. See experiments/paper1/PREREG_revision.md, Deviations.
    #   v2        deletes from the first operative disposition sentence on; the concluding passage
    #             before it ("For the foregoing reasons ...") is KEPT. What a benchmark builder who
    #             deletes "the decision" produces. Primary.
    #   v2_concl  also deletes the concluding passage: cut at the order region's start (200 chars
    #             before the last concluding formula), or at the operative sentence if earlier.
    ildc_style_text_v2: str = ""
    ildc_style_no_headnote_v2: str = ""
    ildc_style_text_v2_concl: str = ""
    v2_boundary: int | None = None
    v2_boundary_source: str = ""              # operative | region_fallback (no operative sentence)
    v2_operative_evidence: str = ""           # the sentence the cut starts at, for audit
    # ---- VERSION 3 (2026-12-10). The same v2 cuts; a cleaned baseline. See v3_header_end and
    # strong_disposition below. Every field above stays byte-identical.
    #   masked_text_v3       masked_text minus the reporter's header (everything before the judgment
    #                        heading except the title: Author/Bench lines, CITATOR INFO, ACT,
    #                        HEADNOTE) and minus every strong disposition sentence anywhere in the
    #                        judgment, e.g. the order of an earlier opinion in a split bench.
    #   ildc_style_text_v3   the v2 cut text minus that header and the headnote, so the text before
    #                        the final window carries no reporter summary.
    masked_text_v3: str = ""
    ildc_style_text_v3: str = ""
    ildc_style_text_v3_concl: str = ""
    v3_header_end: int = 0
    v3_header_rule: str = ""                  # judgment_heading | label_lines | none
    v3_dropped_disposition: list[str] = field(default_factory=list)
    v3_dropped_header_sentences: int = 0
    # ---- VERSION 4 (2026-12-28). The v3 baseline unchanged; the cut also recognises this court's
    # order in the forms the v2/v3 strong patterns missed (adverbs set off by commas, a pronoun
    # subject, the first person: "the appeals are, therefore, dismissed", "It is accordingly
    # dismissed", "We therefore allow the appeal"). Found by an independent check: the LLM labeller's
    # grounded operative quote lay inside w0 in 7.7% of forum test cases under v3, typically
    # because the cut fell on the reporter's closing line after a missed order sentence.
    ildc_style_text_v4: str = ""
    ildc_style_text_v4_concl: str = ""
    v4_boundary: int | None = None
    v4_operative_evidence: str = ""
    # the v3 baseline minus the sentences the v4 forms flag (same submission/conditional/history
    # filters as v3); v4_dropped_disposition lists only the sentences v3 had kept
    masked_text_v4: str = ""
    v4_dropped_disposition: list[str] = field(default_factory=list)


def _classify(unit: Unit, order_start: int, frac: float) -> str:
    """Assign a role to one unit. Conservative by construction: anything that reaches the
    court's reasoning, or sits inside the order region, is excluded."""
    t = unit.text
    if unit.start >= order_start:
        return "order"
    if CAPTION_CUE.search(t) and len(t) < 1200:
        return "caption"
    if ANALYSIS_CUE.search(t):
        return "analysis"                       # checked before arguments: a unit that both
                                                # recites a submission and rules on it is analysis
    if ARGUMENT_CUE.search(t):
        return "arguments"
    if PLEADING_CUE.search(t):
        return "pleadings"
    if frac < 0.45:
        return "facts"                          # early, no reasoning markers -> narrative
    return "unclear"                            # excluded; see module docstring


# The reporter's closing line in older judgments: "Appeal dismissed.", "Appeals allowed." Capitalised
# and verb-final, so the labeller's patterns (which need "is/are ... allowed") miss it.
REPORTER_LINE = re.compile(
    r"\b(?:Civil |Criminal )?(?:Appeals?|Petitions?|Writ Petitions?|Special Leave Petitions?)"
    r"\s+(?:partly\s+|partially\s+)?(?:allowed|dismissed|disposed of|accepted|rejected)\b")
# The labeller's patterns need the verb right after "is/are": they miss "the appeal is accordingly
# dismissed" and "... in this appeal, which is dismissed accordingly". Found by reading the v2
# fallback cases (2026-12-09).
def _operative_extra(proc: str | None = None):
    from src.data import labels as L
    proc = proc or L._PROC
    adv = r"(?:(?:accordingly|hereby|therefore|thus|consequently|also|liable to be|bound to be)\s+)*"
    return re.compile(
        rf"\b{proc}\b{L._GAP}\b(?:is|are|stands?|shall stand|must be|deserves? to be|be)\s+{adv}"
        rf"(?:partly\s+|partially\s+)?(?:allowed|dismissed|rejected|accepted|disposed of)\b"
        rf"|\bwhich\s+(?:is|are|stands?)\s+{adv}(?:allowed|dismissed|disposed of)\b", re.I)


def operative_forms_v4() -> tuple:
    """This court's order in the forms the v2/v3 strong patterns miss. Used by the v4 cut only (in
    the look-back as well as the order region); the v3 baseline cleaning is unchanged."""
    from src.data import labels as L
    proc, gap = L._PROC, L._GAP
    adv = (r"(?:[\s,.]*\b(?:accordingly|hereby|therefore|thus|hence|consequently|also|so|be|stand"
           r"|liable\s+to\s+be|bound\s+to\s+be|required\s+to\s+be)\b)*[\s,]*")
    verb_p = r"(?:partly\s+|partially\s+|in\s+part\s+)?(?:allowed|dismissed|rejected|accepted)\b"
    obj = rf"(?:{proc}|it|them|both|all|each|judgments?|decrees?|orders?|decision|conviction|award)"
    passive = re.compile(
        rf"\b(?:{proc}|it|they)\b{gap}\b(?:is|are|will|shall|must|would|should|stands?)\b{adv}{verb_p}",
        re.I)
    pron_obj = rf"(?:(?:it|them|both)\b|(?:the|this|these|all|each)\b[^.]{{0,40}}?\b{proc}\b)"
    fails = re.compile(rf"\b{proc}\b{gap}\b(?:[\s,.]*\b(?:therefore|accordingly|thus|hence|must|also)\b)*"
                       rf"[\s,.]*(?:fails?|succeeds?)\b", re.I)
    # first person, case-sensitive "We"/"we"/"I" so that a list marker "(i)" does not count
    active = re.compile(
        rf"\b(?:[Ww]e|I)\b(?:[\s,]+(?i:would|must|do|hereby|accordingly|therefore|thus|hence"
        rf"|consequently|also|so|partly|partially))*[\s,]+(?i:allow|dismiss|accept|reject|set\s+aside|quash|uphold"
        rf"|affirm|confirm)\b(?=[^.]{{0,60}}?\b(?i:{obj})\b)")
    and_active = re.compile(
        rf"\band[\s,]+(?:(?:accordingly|therefore|hence|thus|would)[\s,]+)*(?:allow|dismiss|accept|reject)"
        rf"\s+(?={pron_obj})", re.I)
    set_aside = re.compile(
        r"\b(?:judgments?|orders?|decrees?|conviction|award|notification)\b[^.]{0,90}?"
        r"\b(?:is|are|stands?|must|shall|will|should)\s+(?:(?:hereby|accordingly|therefore|thus|be)[\s,]+)*"
        r"(?:set\s+aside|quashed)\b", re.I)
    return (passive, fails, active, and_active, set_aside)


OPERATIVE_LOOKBACK = 1500     # chars searched before the order region (see operative_start)
_SENT_END = re.compile(r"[.?!][\"')\]]*\s+")
_NOT_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Smt|Shri|No|Nos|S|Ss|Sec|Art|Cl|Rs|vs|v|Ltd|Co|Pvt|"
                      r"viz|etc|para|pp|p|J|JJ|CJ|[A-Z])|\d{1,3})$")


def operative_start(text: str, order_start: int, extra: tuple = ()) -> tuple[int | None, str]:
    """Character offset where THIS court's operative disposition begins, searching the order
    region, and the sentence found there. None when no operative sentence is found.

    Uses the labeller's own disposition patterns (tier-agnostic, so a consequential "the suit is
    decreed / the writ petition stands dismissed" also counts), PARTIAL, REMAND, OTHER ("disposed
    of", "withdrawn"), and the reporter's closing line. Negated verbs are skipped exactly as the
    labeller skips them. The cut moves back to the start of the matched sentence, so "For the
    foregoing reasons, the appeal is dismissed." is deleted whole while the sentences before it stay.
    """
    from src.data import labels as L
    # The labeller's region starts 200 chars before the LAST concluding formula, which sometimes
    # follows the order ("Accordingly, the parties shall bear their own costs."). The search
    # therefore starts OPERATIVE_LOOKBACK chars earlier, never before 60% of the document. A cut
    # that lands early deletes some reasoning, which can only understate leakage.
    lo = max(int(len(text) * 0.6), order_start - OPERATIVE_LOOKBACK)
    lo = min(lo, order_start)
    region = text[lo:]
    off = order_start - lo
    hits = []
    # Inside the order region every disposition form counts. In the look-back only the strong forms
    # do (this court's appeal or SLP with its verb, or the reporter's line): reading the look-back
    # cuts showed an interim "application is rejected" and a quoted precedent's "petition is
    # allowed" cutting away real reasoning.
    strong = (L.ALLOWED_T1, L.DISMISSED_T1, REPORTER_LINE, _operative_extra(L._PROC_T1)) + tuple(extra)
    every = (L.ALLOWED, L.DISMISSED, L.PARTIAL, L.REMAND, L.OTHER, REPORTER_LINE, _operative_extra())
    for rx in every + strong:
        for m in rx.finditer(region):
            if m.start() < off and rx not in strong:
                continue
            if rx is not REPORTER_LINE and L._negated(region, m):
                continue
            if rx in extra and re.match(r"\s+to\b", region[m.end():]):
                continue                     # "they are allowed to", "we allow the party to"
            hits.append(m.start())
            break
    if not hits:
        return None, ""
    p = min(hits)
    start = 0
    for m in _SENT_END.finditer(region, 0, p):
        if not _NOT_END.search(region[max(0, m.start() - 6):m.start()]):
            start = m.end()
    ev = region[start:start + 240].replace("\n", " ")
    return lo + start, ev


# ---- VERSION 3 helpers --------------------------------------------------------------------------
# The case title, "X vs Y on 14 March, 1950", which states the parties and nothing decided. Kept.
TITLE_RX = re.compile(r"\A.{0,400}?\bon\s+\d{1,2}\s+[A-Z][a-z]+,?\s+\d{4}", re.S)
# Reporter header lines. A judgment heading after half the document is an ORDER heading at the end,
# never the start of the judgment (99% of headings fall in the first 41% of the text).
HEADER_LABEL = re.compile(
    r"^\s*(?:Equivalent\s+citations|Author|Bench|CITATOR\s+INFO|CITATION|DATE\s+OF\s+JUDGMENT"
    r"|PETITIONER|RESPONDENT|ACT|HEADNOTE|CASE\s+NO\.?)\s*:", re.M)
HEADER_MAX_FRAC = 0.5
HEADER_LABEL_WINDOW = 3000


def header_end(text: str) -> tuple[int, str]:
    """Character offset where the reporter's header ends, and the rule that found it."""
    jm = JUDGMENT_START.search(text)
    if jm and jm.start() < HEADER_MAX_FRAC * len(text):
        return jm.end(), "judgment_heading"
    last = None
    for m in HEADER_LABEL.finditer(text, 0, min(len(text), HEADER_LABEL_WINDOW)):
        last = m
    if last is not None:
        nl = text.find("\n", last.end())
        return (nl if nl >= 0 else len(text)), "label_lines"
    return 0, "none"


@lru_cache(maxsize=1)
def _strong_forms():
    from src.data import labels as L
    return (L.ALLOWED_T1, L.DISMISSED_T1, REPORTER_LINE, _operative_extra(L._PROC_T1))


# What the strong forms must not take out of a facts-only text: a party's submission (argument is
# kept by design), a conditional or a question, and a lower forum's history. Reading the first
# match list (991 sentences) found these, and matches spanning a long gap ("appeal centres round the
# point as to who ... succeed"), among the court's own dispositions.
_SUBMISSION = re.compile(r"\b(?:submit\w*|contend\w*|contention|urg\w+|argu\w+|pray\w*|plea"
                         r"|plead\w*|counsel|it\s+is\s+stated|grounds?\s+of\s+appeal)\b", re.I)
_SUBMISSION_V4 = re.compile(r"\b(?:alleg\w*|aver\w*|claim\w*|sought|seeking)\b", re.I)
_CONDITIONAL = re.compile(r"\b(?:if|whether|unless)\b", re.I)
_HISTORY = re.compile(r"\b(?:came\s+to\s+be|was\s+to\s+stand|had\s+been|were|was)\b", re.I)
STRONG_MAX_SPAN = 60          # chars, for a match ending in succeed/fail
STRONG_MAX_SPAN_VERB = 110    # for one ending in an operative verb: '... are accordingly dismissed'


def strong_disposition(s: str, forms: tuple | None = None) -> str:
    """The matched words if `s` states this court's disposition of its appeal or petition in the
    strong forms the v2 cut uses (its own verb, or the reporter's line), else "". Negated verbs are
    skipped as the labeller skips them; so are submissions, conditionals, history and long spans."""
    from src.data import labels as L
    for rx in (forms or _strong_forms()):
        for m in rx.finditer(s):
            if rx is REPORTER_LINE:
                return m.group(0)
            w = m.group(0)
            if L._negated(s, m) or re.search(r"disposed\s+of", w, re.I) or w.lower().startswith("which"):
                continue                     # "disposed of" does not say which way it went
            if len(w) > STRONG_MAX_SPAN and not (len(w) <= STRONG_MAX_SPAN_VERB and re.search(
                    r"\b(?:allowed|dismissed|rejected|accepted)$", w, re.I)):
                continue
            if re.match(r"\s+to\b", s[m.end():]):
                continue                     # "cannot be allowed to be taken", "allowed to amend"
            if _SUBMISSION.search(s) or _CONDITIONAL.search(s[:m.start()]) or _HISTORY.search(w):
                continue
            if forms is not None and (_SUBMISSION_V4.search(s) or re.match(r"\s+that\b", s[m.end():])
                                      or re.search(r"liable\s+to\s+be|should\s+stand", w, re.I)):
                continue                     # v4 only: a party's case, "it must be accepted that",
                                             # a pleaded "liable to be dismissed", a decree's term
            return w
    return ""


def v3_contaminated_ids() -> set[str]:
    """Under LEXGRAPH_VERSION=v3: the cases whose v1/v2 facts-only text held a strong disposition
    sentence. Facts were extracted by LLM from that text, so the discretisation comparisons drop
    these cases rather than trust facts that may restate the outcome. Empty outside v3."""
    if paths.BASE_VERSION not in ("v3", "v4"):
        return set()
    out = set()
    with open(paths.masked_text_path()) as f:
        for line in f:
            r = json.loads(line)
            if r.get("v3_dropped_disposition") or r.get("v4_dropped_disposition"):
                out.add(r["doc_id"])
    return out


def mask_case(rec: dict, order_already_removed: bool = False) -> MaskedCase:
    """`order_already_removed=True` for a corpus whose disposition is already deleted -- ILDC, for
    instance, where the authors removed the end sections stating the decision. Excluding an order
    region that is not there would discard real reasoning text and understate what the mask costs."""
    text = strip_page_furniture(rec["text"])
    n = len(text)

    # 1. HEADNOTE: drop whole. Pure leakage (states outcome, lists authorities).
    head_lo = head_hi = None
    hm = HEADNOTE_START.search(text)
    if hm:
        jm = JUDGMENT_START.search(text, hm.end())
        head_lo, head_hi = hm.start(), (jm.start() if jm else min(n, hm.start() + 12000))

    # 2. Operative order region: everything from here on is excluded.
    from src.data.labels import find_order_window
    # `order_already_removed` sets the boundary past the end, so no unit is classified as the
    # order. Needed for a corpus whose disposition the publishers already deleted (ILDC); excluding
    # an order region that is not there would discard real reasoning and understate the mask's cost.
    if order_already_removed:
        order_start = n + 1                 # nothing to exclude; the publishers removed it
    else:
        order_start = find_order_window(text)[0]
        # `find_order_window` is generous by design (it must be able to find an order that IS the
        # whole text). Masking cannot act on that: a window starting at 0 classifies every unit as
        # the order and discards the judgment. Measured before this clamp, 59 cases (0.85%) had
        # order_start == 0 and all 59 produced unusable masked text -- a third of every unusable
        # case. The order region is therefore never allowed to begin before 70% of the document.
        order_start = max(order_start, int(n * 0.70))

    units = segment(text)
    kept: list[tuple[int, int, str]] = []
    prior_bits: list[str] = []
    roles, counts = [], Counter()
    dropped_cue = 0

    ildc_keep: list[str] = []
    ildc_keep_nh: list[str] = []
    # v2 boundaries (see the field comments on MaskedCase)
    op_at, op_ev = operative_start(text, order_start)
    b_v2 = op_at if op_at is not None else order_start
    b_concl = min(order_start, op_at) if op_at is not None else order_start
    keep_v2: list[str] = []
    keep_v2_nh: list[str] = []
    keep_concl: list[str] = []
    # v4: the same search with the missed forms added; never later than the v2 cut
    op4_at, op4_ev = operative_start(text, order_start, extra=operative_forms_v4())
    if op4_at is None or op4_at > b_v2:      # never later than the v2 cut, fallback included
        op4_at, op4_ev = op_at, op_ev
    b_v4 = op4_at if op4_at is not None else order_start
    b_v4_concl = min(order_start, op4_at) if op4_at is not None else order_start
    keep_v4: list[str] = []
    keep_v4_concl: list[str] = []
    # v3
    h_end, h_rule = header_end(text)
    tm = TITLE_RX.match(text)
    title = tm.group(0).strip() if (tm and h_end >= tm.end()) else ""
    keep_v3: list[str] = [title] if title else []
    keep_v3_concl: list[str] = [title] if title else []
    keep_v4 += [title] if title else []
    keep_v4_concl += [title] if title else []
    kept_v3: list[str] = [title] if title else []
    kept_v4: list[str] = [title] if title else []
    v4_disp: list[str] = []
    forms4 = _strong_forms() + operative_forms_v4()
    v3_disp: list[str] = []
    v3_hdr = 0
    for u in units:
        frac = u.start / max(1, n)
        role = _classify(u, order_start, frac)
        # The HEADNOTE is a span, not a unit. Marking any OVERLAPPING unit as headnote once
        # discarded whole judgments whenever segmentation was coarse, so the span is applied
        # per sentence below and only a unit lying ENTIRELY inside it is relabelled here.
        if head_lo is not None and u.start >= head_lo and u.end <= head_hi:
            role = "headnote"
        roles.append(role)
        counts[role] += 1

        # ILDC-style arms: everything except the operative order. The HEADNOTE variant exists
        # because a pre-2000 headnote lists the outcome and the authorities outright, which is an
        # artifact of this corpus rather than of ILDC's construction.
        in_headnote = head_lo is not None and u.start < head_hi and u.end > head_lo
        if role in ILDC_STYLE_ROLES:
            ildc_keep.append(u.text)

        if role in ILDC_STYLE_NO_HEADNOTE_ROLES and not in_headnote:
            ildc_keep_nh.append(u.text)
        # v2: exact character cuts. Roles do not matter here: before the order region every unit
        # is in ILDC_STYLE_ROLES, and a unit that starts inside the region keeps only what precedes
        # the boundary (nothing, when the boundary is the region start).
        for b, sink in ((b_v2, keep_v2), (b_concl, keep_concl)):
            if u.start < b:
                part = u.text[:b - u.start]
                if part.strip():
                    sink.append(part)
        if u.start < b_v2 and not in_headnote and role != "headnote":
            part = u.text[:b_v2 - u.start]
            if part.strip():
                keep_v2_nh.append(part)
        # v3: the same cuts, from the end of the header on, headnote excluded
        if not in_headnote and role != "headnote":
            lo = max(u.start, h_end)
            for b, sink in ((b_v2, keep_v3), (b_concl, keep_v3_concl),
                            (b_v4, keep_v4), (b_v4_concl, keep_v4_concl)):
                if lo < min(u.end, b):
                    part = u.text[lo - u.start:min(u.end, b) - u.start]
                    if part.strip():
                        sink.append(part)

        if role not in KEEP_ROLES:
            continue

        # 3. Sentence-level scrub inside kept units.
        for s_lo, s_hi, s in u.sentences():
            if head_lo is not None and s_lo < head_hi and s_hi > head_lo:
                continue                        # sentence falls in the HEADNOTE span
            if OUTCOME_CUE.search(s):
                dropped_cue += 1
                continue
            if PRIOR_COURT_DISPOSITION.search(s):
                prior_bits.append(s.strip())    # separated, not deleted
                continue
            kept.append((s_lo, s_hi, s))
            # v3: the same sentence, unless it is header or a strong disposition
            if s_hi <= h_end:
                v3_hdr += 1
                continue
            s3 = s[max(0, h_end - s_lo):] if s_lo < h_end else s
            if s_lo < HEADER_LABEL_WINDOW and HEADER_LABEL.search(s3):
                v3_hdr += 1
                continue
            hit = strong_disposition(s3)
            if hit:
                v3_disp.append(s3.strip()[:300])
                continue
            # v4: the same filters with the forms the v3 patterns missed
            if strong_disposition(s3, forms4):
                v4_disp.append(s3.strip()[:300])
            elif s3.strip():
                kept_v4.append(s3)
            if s3.strip():
                kept_v3.append(s3)

    masked = "\n".join(s for _, _, s in kept)
    return MaskedCase(
        doc_id=rec["doc_id"], year=rec["year"],
        masked_text=masked,
        ildc_style_text="\n".join(ildc_keep),
        ildc_style_no_headnote="\n".join(ildc_keep_nh),
        ildc_style_text_v2="\n".join(keep_v2),
        ildc_style_no_headnote_v2="\n".join(keep_v2_nh),
        ildc_style_text_v2_concl="\n".join(keep_concl),
        v2_boundary=b_v2,
        v2_boundary_source="operative" if op_at is not None else "region_fallback",
        v2_operative_evidence=op_ev,
        masked_text_v3="\n".join(kept_v3),
        ildc_style_text_v3="\n".join(keep_v3),
        ildc_style_text_v3_concl="\n".join(keep_v3_concl),
        v3_header_end=h_end, v3_header_rule=h_rule,
        v3_dropped_disposition=v3_disp, v3_dropped_header_sentences=v3_hdr,
        ildc_style_text_v4="\n".join(keep_v4), ildc_style_text_v4_concl="\n".join(keep_v4_concl),
        v4_boundary=b_v4, v4_operative_evidence=op4_ev,
        masked_text_v4="\n".join(kept_v4), v4_dropped_disposition=v4_disp,
        prior_court_text="\n".join(prior_bits),
        n_chars_original=n, n_chars_masked=len(masked),
        kept_spans=[[lo, hi] for lo, hi, _ in kept],
        unit_roles=roles, role_counts=dict(counts),
        dropped_sentences_outcome_cue=dropped_cue,
        headnote_dropped_chars=(head_hi - head_lo) if head_lo is not None else 0,
        order_region_start=order_start,
    )


def versioned_record(d: dict) -> dict:
    """v1 file: exactly the v1 schema. v2 file: `ildc_style_text` IS the v2 primary, so every reader
    switches by file alone; v1's text is kept beside it as `ildc_style_text_v1`. v3 file: the same,
    with `masked_text` and `ildc_style_text` the v3 texts, v1/v2's kept beside them."""
    v2 = {k: d.pop(k) for k in ("ildc_style_text_v2", "ildc_style_no_headnote_v2",
                                "ildc_style_text_v2_concl", "v2_boundary", "v2_boundary_source",
                                "v2_operative_evidence")}
    v3 = {k: d.pop(k) for k in ("masked_text_v3", "ildc_style_text_v3", "ildc_style_text_v3_concl",
                                "v3_header_end", "v3_header_rule", "v3_dropped_disposition",
                                "v3_dropped_header_sentences")}
    v4 = {k: d.pop(k) for k in ("ildc_style_text_v4", "ildc_style_text_v4_concl", "v4_boundary",
                                "v4_operative_evidence", "masked_text_v4", "v4_dropped_disposition")}
    if not paths.VERSION:
        return d
    d["ildc_style_text_v1"] = d["ildc_style_text"]
    d["ildc_style_no_headnote_v1"] = d["ildc_style_no_headnote"]
    d.update({k: v2[k] for k in ("v2_boundary", "v2_boundary_source", "v2_operative_evidence")})
    if paths.BASE_VERSION == "v2":
        d["ildc_style_text"] = v2["ildc_style_text_v2"]
        d["ildc_style_no_headnote"] = v2["ildc_style_no_headnote_v2"]
        d["ildc_style_text_concl"] = v2["ildc_style_text_v2_concl"]
        return d
    # v3
    d["masked_text_v1v2"] = d["masked_text"]
    d["masked_text"] = v3["masked_text_v3"]
    d["n_chars_masked"] = len(d["masked_text"])
    d["ildc_style_text_v2"] = v2["ildc_style_text_v2"]
    d["ildc_style_text"] = v3["ildc_style_text_v3"]
    d["ildc_style_no_headnote"] = v3["ildc_style_text_v3"]     # already headnote-free
    d["ildc_style_text_concl"] = v3["ildc_style_text_v3_concl"]
    d.update({k: v3[k] for k in ("v3_header_end", "v3_header_rule", "v3_dropped_disposition",
                                 "v3_dropped_header_sentences")})
    if paths.BASE_VERSION == "v4":
        # v4: the v4 baseline and the v4 cut. v3's texts kept beside them.
        d["masked_text_v3"] = d["masked_text"]
        d["masked_text"] = v4["masked_text_v4"]
        d["n_chars_masked"] = len(d["masked_text"])
        d["v4_dropped_disposition"] = v4["v4_dropped_disposition"]
        d["ildc_style_text_v3"] = d["ildc_style_text"]
        d["ildc_style_text"] = v4["ildc_style_text_v4"]
        d["ildc_style_no_headnote"] = v4["ildc_style_text_v4"]
        d["ildc_style_text_concl"] = v4["ildc_style_text_v4_concl"]
        d["v4_boundary"] = v4["v4_boundary"]
        d["v4_operative_evidence"] = v4["v4_operative_evidence"]
    return d


def main() -> None:
    out_path = paths.masked_text_path()       # masked_text_v2.jsonl under LEXGRAPH_VERSION=v2
    role_totals, stats = Counter(), Counter()
    ratios = []
    n_cases = 0
    with out_path.open("w") as out, paths.CASE_TEXT.open() as f:
        for line in f:
            rec = json.loads(line)
            if rec["n_chars"] < 500:
                stats["skipped_no_text"] += 1
                continue
            mc = mask_case(rec)
            out.write(json.dumps(versioned_record(asdict(mc))) + "\n")
            n_cases += 1
            for k, v in mc.role_counts.items():
                role_totals[k] += v
            stats["dropped_cue_sentences"] += mc.dropped_sentences_outcome_cue
            if mc.headnote_dropped_chars:
                stats["cases_with_headnote"] += 1
            if mc.prior_court_text:
                stats["cases_with_prior_court_text"] += 1
            if len(mc.masked_text_v4 if paths.BASE_VERSION == "v4" else mc.masked_text_v3
                   if paths.BASE_VERSION == "v3" else mc.masked_text) < 500:
                stats["masked_too_short"] += 1
            stats["v3_header_" + mc.v3_header_rule] += 1
            stats["v3_cases_disposition_dropped"] += bool(mc.v3_dropped_disposition)
            stats["v3_disposition_sentences"] += len(mc.v3_dropped_disposition)
            stats["v4_cases_disposition_dropped"] += bool(mc.v4_dropped_disposition)
            stats["v4_disposition_sentences"] += len(mc.v4_dropped_disposition)
            stats["v4_cut_moved"] += (mc.v4_boundary != mc.v2_boundary)
            ratios.append(mc.n_chars_masked / max(1, mc.n_chars_original))

    import statistics
    print(f"masked text: {n_cases} cases -> {out_path}")
    print(f"  retained fraction of original chars: median {statistics.median(ratios):.1%}, "
          f"mean {statistics.fmean(ratios):.1%}")
    print(f"  cases whose masked text is under 500 chars (unusable): {stats['masked_too_short']} "
          f"({100*stats['masked_too_short']/n_cases:.1f}%)")
    print(f"  HEADNOTE found and dropped: {stats['cases_with_headnote']} "
          f"({100*stats['cases_with_headnote']/n_cases:.1f}%)")
    print(f"  prior-court disposition separated: {stats['cases_with_prior_court_text']} "
          f"({100*stats['cases_with_prior_court_text']/n_cases:.1f}%)")
    print(f"  outcome-cue sentences scrubbed from KEPT units: {stats['dropped_cue_sentences']:,}")
    if paths.BASE_VERSION in ("v3", "v4"):
        print(f"  v3 header rule: " + ", ".join(f"{k[10:]} {v}" for k, v in stats.items()
                                               if k.startswith("v3_header_")))
        print(f"  v3 strong disposition sentences dropped: {stats['v3_disposition_sentences']} in "
              f"{stats['v3_cases_disposition_dropped']} cases")
    if paths.BASE_VERSION == "v4":
        print(f"  v4 further disposition sentences dropped: {stats['v4_disposition_sentences']} in "
              f"{stats['v4_cases_disposition_dropped']} cases; v4 cut earlier than v2/v3 in "
              f"{stats['v4_cut_moved']} cases")
    print("\n  unit roles across all cases:")
    tot = sum(role_totals.values())
    for k, v in role_totals.most_common():
        flag = "KEEP" if k in KEEP_ROLES else "drop"
        print(f"    {k:10s} {v:7d}  {100*v/tot:5.1f}%  [{flag}]")


if __name__ == "__main__":
    main()
