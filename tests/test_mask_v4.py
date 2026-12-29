"""The v4 cut: this court's order in the forms the v2/v3 strong patterns missed, and what must not
count. Positives are verbatim from the LLM labeller's grounded quotes that lay inside w0 under v3."""
import pytest

from src.data.mask import _strong_forms, operative_forms_v4, operative_start, strong_disposition

F4 = _strong_forms() + operative_forms_v4()

POSITIVE = [
    "The appeals are, therefore, dismissed but with no costs.",
    "We therefore dismiss the appeal with costs.",
    "We, therefore, set aside the judgment of the High Court and allow this appeal.",
    "It is accordingly dismissed with costs.",
    "For the reasons given above this appeal fails and is dismissed with costs.",
    "We accordingly allow the appeals and dismiss the writ petitions of the respondents.",
    "We hold that there is no force in this appeal and dismiss it with costs.",
    "The appeal is therefore dismissed with costs.",
    "In the result, we dismiss both the appeals as incompetent.",
    "The decree passed by the High Court must therefore be set aside.",
]

NEGATIVE = [
    "It was submitted that the appeal is, therefore, liable to be dismissed.",
    "Counsel urged that we should allow the appeal.",
    "The respondents alleged that the suit must be dismissed on the ground of limitation.",
    "It must be accepted that they had no objection to the acquisition.",
    "(i) set aside the order of the High Court;",
    "The trial court dismissed the suit in 1971.",
    "We do not think it necessary to allow the amendment at this stage.",
]


@pytest.mark.parametrize("s", POSITIVE)
def test_v4_forms_catch_missed_orders(s):
    assert any(rx.search(s) for rx in operative_forms_v4()), s


@pytest.mark.parametrize("s", NEGATIVE)
def test_v4_baseline_cleaning_keeps_non_orders(s):
    assert strong_disposition(s, F4) == "", s


def test_v4_cut_moves_before_missed_order():
    # the v3 cut fell on the reporter's line and kept the court's order sentence in w0
    body = "The facts are these. " * 200 + "The High Court was right in its view of the deed. "
    text = body + "We therefore dismiss the appeal with costs. Appeal dismissed."
    order_start = text.index("Appeal dismissed.")
    v3_at, _ = operative_start(text, order_start)
    v4_at, ev = operative_start(text, order_start, extra=operative_forms_v4())
    assert text[v3_at:].startswith("Appeal dismissed.")
    assert text[v4_at:].startswith("We therefore dismiss the appeal")
