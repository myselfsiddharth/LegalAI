"""The v3 cleaned baseline (src/data/mask.py): the reporter's header and every strong disposition
sentence leave the facts-only text; the v2 cut and the v1/v2 fields are unchanged."""
from src.data.mask import mask_case, strong_disposition

HEADER = ("Gnanambal Ammal vs T. Raju Ayyar And Others on 21 October, 1950\n"
          "Equivalent citations: 1951 AIR 103\nAuthor: B.K. Mukherjea\n"
          "Bench: B.K. Mukherjea, Saiyid Fazal Ali\n"
          "CITATOR INFO :\nRF 1961 SC1302 (15)\nHEADNOTE:\nThe appeal was allowed with costs.\n"
          "JUDGMENT:\n")
FACTS = "\n".join(f"{i}. " + " ".join(f"The plaintiff owned plot {i}{k} and leased it in 1940."
                                    for k in range(30)) for i in range(1, 6))
OPINION_1 = ("\n6. SASTRI J.-In my opinion this appeal must be allowed. "
             "The respondent took possession of the land. ")
REASONING = "\n".join(f"{i}. " + " ".join(f"We considered point {i}.{k} with care."
                                        for k in range(40)) for i in range(7, 14))
TAIL = "\n14. For these reasons the appeal is accordingly allowed with costs. Appeal allowed."


def _case() -> dict:
    text = HEADER + FACTS + OPINION_1 + REASONING + TAIL
    return {"doc_id": "t", "year": 1950, "text": text, "n_chars": len(text)}


def test_header_leaves_the_v3_baseline_but_the_title_stays():
    mc = mask_case(_case())
    assert mc.v3_header_rule == "judgment_heading"
    for s in ("Author:", "Bench:", "CITATOR", "Equivalent citations", "RF 1961"):
        assert s not in mc.masked_text_v3
    assert mc.masked_text_v3.startswith("Gnanambal Ammal vs T. Raju Ayyar")
    assert "plot 11" in mc.masked_text_v3


def test_v3_ildc_text_has_no_header_or_headnote_and_the_same_cut():
    mc = mask_case(_case())
    assert "Author:" not in mc.ildc_style_text_v3
    assert "was allowed with costs" not in mc.ildc_style_text_v3      # the headnote
    assert "accordingly allowed" not in mc.ildc_style_text_v3
    assert mc.ildc_style_text_v2.split()[-50:] == mc.ildc_style_text_v3.split()[-50:]


def test_strong_forms():
    assert strong_disposition("Appeal dismissed.")
    assert strong_disposition("The appeals, therefore, fail and are dismissed with costs.")
    assert strong_disposition("In my opinion this appeal must be allowed.")
    # a submission, a conditional, a lower forum's history and a neutral form are kept
    assert not strong_disposition("It was, therefore, submitted that the appeals are liable to be "
                                  "dismissed.")
    assert not strong_disposition("If the appellants in these appeals succeed on this point, the "
                                  "rest does not arise.")
    assert not strong_disposition("The first appeal also came to be dismissed.")
    assert not strong_disposition("The appeal stands disposed of accordingly.")


def test_earlier_opinion_order_leaves_v3_only():
    mc = mask_case(_case())
    # v1/v2's facts-only text keeps the first opinion's disposition (the documented contamination);
    # v3 drops it and records it
    assert "this appeal must be allowed" in mc.masked_text
    assert "this appeal must be allowed" not in mc.masked_text_v3
    assert any("must be allowed" in s for s in mc.v3_dropped_disposition)
