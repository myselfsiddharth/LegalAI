import time

import pytest

from src.llm import client


def test_deadline_cuts_a_call_that_never_returns(monkeypatch):
    monkeypatch.setattr(client, "DEADLINE_S", 0.5)
    t0 = time.time()
    with pytest.raises(TimeoutError):
        client._with_deadline(time.sleep, 30)
    assert time.time() - t0 < 3


def test_deadline_passes_results_through(monkeypatch):
    monkeypatch.setattr(client, "DEADLINE_S", 5)
    assert client._with_deadline(lambda a, b=0: a + b, 2, b=3) == 5
