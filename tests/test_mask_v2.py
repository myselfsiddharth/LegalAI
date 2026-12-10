"""The v2 deletion boundary (src/data/mask.py). v1 kept the judgment's last paragraph whole when it
straddled the order boundary, operative order included; v2 cuts at an exact character."""
from src.data.mask import mask_case, operative_start

# numbered paragraphs, so segmentation works by paragraph as it does on real judgments
REASONING = "\n".join(f"{i}. " + " ".join(f"The evidence on point {i}.{k} was weighed by us with care."
                                         for k in range(40)) for i in range(1, 12))
TAIL = ("For the foregoing reasons we find no merit in the appeal. "
        "The appeal is accordingly dismissed with costs. "
        "Appeal dismissed.")


def _case(tail: str) -> dict:
    # the final paragraph starts well before the order boundary (200 chars before the concluding
    # formula) and runs through the order: the straddle v1 mishandles
    text = REASONING + "\n12. " + "We have weighed every submission made before us. " * 12 + tail
    return {"doc_id": "t", "year": 2001, "text": text, "n_chars": len(text)}


def test_v2_keeps_the_conclusion_and_drops_the_order():
    mc = mask_case(_case(TAIL))
    assert mc.v2_boundary_source == "operative"
    assert "we find no merit in the appeal" in mc.ildc_style_text_v2
    assert "accordingly dismissed" not in mc.ildc_style_text_v2
    assert "Appeal dismissed" not in mc.ildc_style_text_v2
    assert "no merit" not in mc.ildc_style_text_v2_concl       # concl also drops the conclusion


def test_v1_field_is_unchanged_and_still_straddles():
    mc = mask_case(_case(TAIL))
    # the v1 behaviour this revision documents: the straddling unit is kept whole
    assert "accordingly dismissed" in mc.ildc_style_text


def test_reporter_line_is_operative():
    text = REASONING + " We see no reason to differ. N.V.K. Appeal dismissed. X vs Y on 1 May, 1960"
    at, ev = operative_start(text, int(len(text) * 0.9))
    assert at is not None and ev.lstrip().startswith(("N.V.K.", "Appeal dismissed"))
