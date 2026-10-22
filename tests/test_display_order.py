"""Quote display after writing: only cited authorities are displayed, certifications never change, and a
deferred run leaves the display to the caller. No model calls -- the planner and writer are stubbed."""
from types import SimpleNamespace

from product import guided_brief as gb


def _stub_client(monkeypatch, cite):
    plan = gb.Plan(propositions=[
        gb.Prop(proposition="lease determined", candidates=[gb.Cand(id="P1", holding="h1"), gb.Cand(id="P2", holding="h2")]),
        gb.Prop(proposition="no waiver", side="opponent", candidates=[gb.Cand(id="P3", holding="h3")]),
    ])
    brief = gb.BriefV3(issues=[gb.IssueV3(issue="i", client_argument="c", opponent_argument="o",
                                          precedents=[{"id": a} for a in cite])])

    def complete(messages, model=None, json_schema=None, prompt_id=None, max_tokens=None):
        return SimpleNamespace(ok=True, parsed=plan if json_schema is gb.Plan else brief)
    monkeypatch.setattr(gb.client, "complete", complete)
    monkeypatch.setattr(gb.client, "load_prompt", lambda pid: "")


ITEMS = [(f"d{i}", f"T{i}", {"issues_decided": [], "holdings": []}) for i in (1, 2, 3)]


def _verify(doc, holding):
    return {"certified": "NOT_SUPPORTED" if holding == "h2" else "SUPPORTED", "quote": f"q-{holding}"}


def test_display_runs_for_cited_authorities_only(monkeypatch):
    _stub_client(monkeypatch, cite=["A1"])          # survivors: A1 (h1), A2 (h3); the brief cites A1 only
    seen = []

    def show(doc, holding, cert):
        seen.append((doc, holding))
        return {**cert, "quotes": ["x", "y"], "missing": "the outcome", "quote_coverage": "PARTLY"}
    r = gb.plan_verify_write("head", ITEMS, _verify, show=show)
    assert seen == [("d1", "h1")]
    a1, a2 = r["authorities"]
    assert a1["quotes"] == ["x", "y"] and a1["missing"] == "the outcome" and a1["certified"] == "SUPPORTED"
    assert a2["quotes"] == ["q-h3"] and a2.get("quote_coverage") is None
    p = r["brief"]["issues"][0]["precedents"][0]
    assert p["quotes"] == ["x", "y"] and p["missing"] == "the outcome" and p["verdict"] == "SUPPORTED"
    assert not r["display_pending"] and set(r["clock_s"]) == {"plan", "verify", "write", "display"}


def test_deferred_display_is_left_to_the_caller(monkeypatch):
    _stub_client(monkeypatch, cite=["A1", "A2"])
    r = gb.plan_verify_write("head", ITEMS, _verify, show=lambda *a: (_ for _ in ()).throw(AssertionError),
                             defer_display=True)
    assert r["display_pending"] is True
    assert "display" not in r["clock_s"]


def test_display_cited_deduplicates():
    calls = []
    got = gb.display_cited([("d1", "h", {"quote": "q"}), ("d1", "h", {"quote": "q"}), ("d2", "h", {"quote": "q"})],
                           lambda d, h, c: calls.append(d) or {"quotes": [d]})
    assert sorted(calls) == ["d1", "d2"] and got[("d2", "h")]["quotes"] == ["d2"]
