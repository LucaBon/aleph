"""``ask`` never presents a citation of something that can't be cited (retracted,
superseded, missing, a concept that isn't active or attested) as verified, even
when the LLM verifier would say the span supports the sentence."""
from __future__ import annotations

import json

import pytest

from builders import add_attested_concept, add_claim
from citefall.cli import main
from citefall.db import Store
from citefall.query import query
from citefall.verifier import LayeredVerifier

Q = "battery capacity"
LIVE, GONE = "Battery capacity is 88%.", "Battery capacity is 41%."


class CountingLLM:
    """Answers with fixed prose; the verifier finds everything GROUNDED (or
    raises ``error``) and records the sentences it was asked about."""

    def __init__(self, answer, error=None):
        self.answer, self.error, self.checked = answer, error, []

    def complete(self, *a, **k):
        return self.answer

    def complete_json(self, system, user, **k):
        self.checked.append(user)
        if self.error:
            raise self.error
        return {"verdict": "GROUNDED", "reason": "ok"}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    add_claim(s, LIVE)   # claim 1
    add_claim(s, GONE)   # claim 2, source 2
    yield s
    s.close()


def _retracted(s):
    s.retract_source(2, "wrong")
    return "claim:2", "claim 2 is retracted"


def _superseded(s):
    s.supersede_claim(2, 1)
    return "claim:2", "claim 2 is superseded"


def _missing_claim(s):
    return "claim:99", "cited claim 99 not found"


def _missing_concept(s):
    return "concept:99", "cited concept 99 not found"


def _draft(s):
    c = s.add_concept("battery", "Capacity varies", "summary", 0.9, [(1, "primary")])
    return f"concept:{c}", f"concept {c} is draft"


def _stale(s):
    c = add_attested_concept(s, 2)
    s.retract_source(2, "wrong")
    return f"concept:{c}", f"concept {c} is stale"


CASES = [_retracted, _superseded, _missing_claim, _missing_concept, _draft, _stale]


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_uncitable_ref_is_flagged_without_an_llm_call(store, case, layered):
    ref, reason = case(store)
    llm = CountingLLM(f"The figure is lower [{ref}].")
    r = query(store, llm, Q, verifier=LayeredVerifier(llm=llm) if layered else None)
    [c] = r.citations
    assert (c.verdict, c.reason) == ("UNCITABLE", reason)
    assert f"- [UNCITABLE] `[{ref}]` — {reason}" in r.answer
    assert llm.checked == []
    assert store.stats()["cached_views"] == 0


@pytest.mark.parametrize("case", CASES)
def test_no_verify_flags_only_the_uncitable_sentence(store, case):
    ref, reason = case(store)
    llm = CountingLLM(f"It is 88% [claim:1]. The figure is lower [claim:1][{ref}].")
    r = query(store, llm, Q, verify=False)
    [c] = r.citations
    assert (c.verdict, c.reason) == ("UNCITABLE", reason)
    assert 1 in c.claim_ids and list(c.per_ref) == [(ref.split(":")[0], int(ref.split(":")[1]))]
    assert f"[UNCITABLE] `[{ref}]`" in r.answer and llm.checked == []


def test_no_verify_leaves_valid_citations_unjudged(store):
    r = query(store, CountingLLM("It is 88% [claim:1]."), Q, verify=False)
    assert r.citations == [] and r.answer == "It is 88% [claim:1]."


@pytest.mark.parametrize("error", [None, RuntimeError("down")])
def test_mixed_sentence_checks_the_valid_ref_and_takes_the_worst_verdict(store, error):
    _retracted(store)
    llm = CountingLLM("It is 88% or 41% [claim:1, claim:2, claim:99].", error)
    [c] = query(store, llm, Q).citations
    assert c.verdict == "UNCITABLE"  # a failed call on claim 1 doesn't hide it
    assert c.reason == "claim 2 is retracted; cited claim 99 not found"
    assert c.per_ref["claim", 1][0] == ("ERROR" if error else "GROUNDED")
    assert len(llm.checked) == 1 and GONE not in llm.checked[0]


def test_layered_verifier_takes_no_evidence_from_an_uncitable_claim(store):
    _retracted(store)
    llm = CountingLLM("Capacity is 88% or 41% [claim:1][claim:2].")
    [c] = query(store, llm, Q, verifier=LayeredVerifier(llm=llm)).citations
    assert c.per_ref["claim", 1][0] == "UNGROUNDED"  # 41% is only in claim 2
    assert c.verdict == "UNCITABLE"


def test_include_retracted_verifies_as_usual_and_names_the_claim(store):
    _retracted(store)
    llm = CountingLLM("It is 88% [claim:1]. It was put at 41% (retracted) [claim:2].")
    r = query(store, llm, Q, context={"include_retracted": True})
    assert [c.verdict for c in r.citations] == ["GROUNDED", "GROUNDED"]
    assert len(llm.checked) == 2 and "Verifier flags" not in r.answer
    assert "**Retracted claims cited**" in r.answer.splitlines()[-1]
    assert r.answer.endswith(": 2") and r.retracted_claim_ids_used == [2]


def test_include_retracted_admits_nothing_else(store):
    store.supersede_claim(2, 1)
    r = query(store, CountingLLM("It is 41% [claim:2]."), Q,
              context={"include_retracted": True})
    assert r.citations[0].verdict == "UNCITABLE"
    assert r.retracted_claim_ids_used == []


def test_a_cached_view_citing_something_uncitable_is_regenerated(store):
    query(store, CountingLLM("It is 41% [claim:2]."), Q)
    # as an older version, or an edit outside Store, could have left it
    store.conn.execute("UPDATE claims SET status = 'retracted' WHERE id = 2")
    r = query(store, CountingLLM("It is 41% [claim:2]."), Q)
    assert not r.from_cache and r.citations[0].verdict == "UNCITABLE"


def test_ask_json_reports_it(store, tmp_path, capsys):
    _retracted(store)
    store.conn.commit()
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps([
        {"match": {"system_contains": "You answer a question"},
         "response": "It is 41% [claim:2]."},
        {"match": {"system_contains": ""},
         "response": {"verdict": "GROUNDED", "reason": "ok"}}]))
    assert main(["--db", str(tmp_path / "t.db"), "--mock-llm", str(fx),
                 "ask", Q, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["citations"][0]["verdict"] == "UNCITABLE"
    assert out["citations"][0]["reason"] == "claim 2 is retracted"
    assert out["retracted_claim_ids_used"] == [2]
    assert "Verifier flags" in out["answer"]
