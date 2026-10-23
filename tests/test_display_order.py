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

    def complete(messages, model=None, json_schema=None, prompt_id=None, max_tokens=None, **kw):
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
    r = gb.plan_verify_write("head", ITEMS, _verify, show=show, concurrent=False)
    assert seen == [("d1", "h1")]
    a1, a2 = r["authorities"]
    assert a1["quotes"] == ["x", "y"] and a1["missing"] == "the outcome" and a1["certified"] == "SUPPORTED"
    assert a2["quotes"] == ["q-h3"] and a2.get("quote_coverage") is None
    p = r["brief"]["issues"][0]["precedents"][0]
    assert p["quotes"] == ["x", "y"] and p["missing"] == "the outcome" and p["verdict"] == "SUPPORTED"
    assert not r["display_pending"] and set(r["clock_s"]) == {"plan", "verify", "write", "display", "display_wait"}


def test_deferred_display_is_left_to_the_caller(monkeypatch):
    _stub_client(monkeypatch, cite=["A1", "A2"])
    r = gb.plan_verify_write("head", ITEMS, _verify, show=lambda *a: (_ for _ in ()).throw(AssertionError),
                             defer_display=True, concurrent=False)
    assert r["display_pending"] is True
    assert "display" not in r["clock_s"]


def test_concurrent_display_covers_every_survivor_and_never_changes_a_verdict(monkeypatch):
    _stub_client(monkeypatch, cite=["A1"])
    seen = []

    def show(doc, holding, cert):
        seen.append(holding)
        return {**cert, "certified": "NOT_SUPPORTED", "quotes": [doc], "missing": "", "quote_coverage": "YES"}
    r = gb.plan_verify_write("head", ITEMS, _verify, show=show)            # concurrent is the default
    assert sorted(seen) == ["h1", "h3"]                                     # uncited survivor A2 too; refused h2 never
    assert [a["certified"] for a in r["authorities"]] == ["SUPPORTED", "SUPPORTED"]
    assert [a["quotes"] for a in r["authorities"]] == [["d1"], ["d3"]]


def test_concurrent_deferred_hands_back_the_running_display(monkeypatch):
    _stub_client(monkeypatch, cite=["A1", "A2"])
    r = gb.plan_verify_write("head", ITEMS, _verify, defer_display=True,
                             show=lambda d, h, c: {**c, "quotes": [h], "missing": ""})
    assert r["display_pending"] is True
    assert {k: f.result()["quotes"] for k, f in r["display_futures"].items()} == {("d1", "h1"): ["h1"], ("d3", "h3"): ["h3"]}


def test_display_cited_deduplicates():
    calls = []
    got = gb.display_cited([("d1", "h", {"quote": "q"}), ("d1", "h", {"quote": "q"}), ("d2", "h", {"quote": "q"})],
                           lambda d, h, c: calls.append(d) or {"quotes": [d]})
    assert sorted(calls) == ["d1", "d2"] and got[("d2", "h")]["quotes"] == ["d2"]


def test_writer_falls_back_and_records_who_wrote(monkeypatch):
    plan = gb.Plan(propositions=[gb.Prop(proposition="p", candidates=[gb.Cand(id="P1", holding="h1")])])
    brief = gb.BriefV3(issues=[gb.IssueV3(issue="i", client_argument="c", opponent_argument="o", precedents=[{"id": "A1"}])])
    seen = []

    def complete(messages, model=None, json_schema=None, prompt_id=None, max_tokens=None, attempts=None, **kw):
        seen.append((model, prompt_id, attempts))
        if json_schema is gb.Plan:
            return SimpleNamespace(ok=True, parsed=plan)
        return SimpleNamespace(ok=model != "slow", parsed=None if model == "slow" else brief)
    monkeypatch.setattr(gb.client, "complete", complete)
    monkeypatch.setattr(gb.client, "load_prompt", lambda pid: "")
    spec = {"model": "slow", "prompt": "brief.v6", "attempts": 2, "fallback": {"model": "fast", "prompt": "brief.v6"}}
    r = gb.plan_verify_write("head", ITEMS[:1], _verify, writer=spec)
    assert r["status"] == "ok" and r["brief"]["written_by"] == "fast + brief.v6"
    assert ("slow", "brief.v6", 2) in seen and ("fast", "brief.v6", None) in seen


def test_planner_falls_back_and_records_who_planned(monkeypatch):
    plan = gb.Plan(propositions=[gb.Prop(proposition="p", candidates=[gb.Cand(id="P1", holding="h1")])])
    brief = gb.BriefV3(issues=[gb.IssueV3(issue="i", client_argument="c", opponent_argument="o", precedents=[{"id": "A1"}])])

    def complete(messages, model=None, json_schema=None, prompt_id=None, max_tokens=None, **kw):
        if json_schema is gb.Plan:
            return SimpleNamespace(ok=True, parsed=None if model == "slow" else plan)
        return SimpleNamespace(ok=True, parsed=brief)
    monkeypatch.setattr(gb.client, "complete", complete)
    monkeypatch.setattr(gb.client, "load_prompt", lambda pid: "")
    r = gb.plan_verify_write("head", ITEMS[:1], _verify, planner={"model": "slow", "attempts": 2, "fallback": {"model": "fast"}})
    assert r["status"] == "ok" and r["brief"]["planned_by"] == "fast + prop_plan.v1"
