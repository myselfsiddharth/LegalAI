"""reasoning_scrub tag must skip (case, window, model) triples already tagged ok. A key mismatch once
made every rerun re-tag the whole split."""
import json

from src.eval import reasoning_scrub as rs


def test_resume_skips_done(tmp_path, monkeypatch):
    out = tmp_path / "tags.jsonl"
    monkeypatch.setattr(rs, "tags_path", lambda split: out)
    monkeypatch.setattr(rs, "case_set", lambda split: (["a"], ["b"], {}, {}, {"a": "x " * 600,
                                                                              "b": "y " * 600}))
    monkeypatch.setattr(rs, "window", lambda text, i: "One sentence here. Another one there.")
    done = [{"case_id": c, "window": w, "tagger": f"ai_tagger:{m}", "model": m,
             "tag": {"status": "ok", "roles": ["OTHER", "OTHER"]}}
            for c in ("a", "b") for w in rs.WINDOWS for m in rs.TAGGERS]
    out.write_text("".join(json.dumps(r) + "\n" for r in done))
    calls = []
    monkeypatch.setattr(rs, "tag_window", lambda m, s: calls.append(m) or {"status": "ok"})
    rs.run_tag("x", 0, 2)
    assert calls == []
