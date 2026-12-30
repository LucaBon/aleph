"""``ask``'s cached answers fall with everything their prose cites, including a
claim the model cited without having been shown it."""
from __future__ import annotations

import json

import pytest

from citefall.db import Store, check_invariants
from citefall.query import query

Q = "battery capacity"


class FakeLLM:
    def __init__(self, answer, verdict="GROUNDED", reason="ok"):
        self.answer, self.verdict, self.reason = answer, verdict, reason

    def complete(self, *a, **k):
        return self.answer

    def complete_json(self, *a, **k):
        return {"verdict": self.verdict, "reason": self.reason}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    for subject, text in (("battery", "Battery capacity is 88%."),
                          ("tyre", "Tyres wear out slowly.")):
        sid = s.add_source(subject, text)
        s.add_claim(sid, subject, "is", text, 0, len(text), 0.9)
    yield s
    s.close()


def _cached(store):
    return store.stats()["cached_views"]


def test_view_falls_with_a_cited_claim_that_was_not_shown(store):
    r = query(store, FakeLLM("Capacity is 88% [claim:1]. Tyres wear [claim:2]."), Q)
    assert r.claim_ids_used == [1, 2]
    assert 2 not in r.claim_ids_unused
    assert query(store, FakeLLM("unused"), Q).from_cache
    store.retract_source(2, "wrong")
    assert _cached(store) == 0


@pytest.mark.parametrize("ref", ["claim:99", "concept:99", "claim:2", "concept:1"])
def test_view_citing_something_uncitable_is_not_cached(store, ref):
    store.add_concept("tyre", "Tyres wear", "summary", 0.9, [(2, "primary")])  # a draft
    store.retract_source(2, "wrong")
    r = query(store, FakeLLM(f"Capacity is 88% [claim:1]. More [{ref}]."), Q)
    assert "Capacity" in r.answer and 1 in r.claim_ids_used
    assert _cached(store) == 0
    assert check_invariants(store.conn) == []


def test_a_refresh_that_cannot_be_cached_drops_the_older_view(store):
    query(store, FakeLLM("Capacity is 88% [claim:1]."), Q)
    query(store, FakeLLM("Capacity is 88% [claim:99]."), Q, use_cache=False)
    assert _cached(store) == 0


def test_invariant_check_reports_unindexed_citations(store):
    query(store, FakeLLM("Capacity is 88% [claim:1]. Tyres wear [claim:2]."), Q)
    store.conn.execute("UPDATE view_cache SET claim_ids = ?", (json.dumps([1]),))
    [v] = check_invariants(store.conn)
    assert (v["kind"], v["ref"]) == ("view_citation_not_indexed", "claim:2")


def test_ids_named_by_the_verifier_are_not_citations(store):
    llm = FakeLLM("Capacity is 88% [claim:1].", "PARTIAL", "see [claim:2]")
    assert "[claim:2]" in query(store, llm, Q).answer
    assert _cached(store) == 1
    assert check_invariants(store.conn) == []
