"""``ask`` names the cited claims and concepts the synthesizer wasn't given, fresh or cached,
and leaves their verdicts alone."""
from __future__ import annotations

import json

import pytest

from builders import add_attested_concept, add_claim
from citefall.cli import main
from citefall.db import Store, check_invariants
from citefall.query import _NOT_SHOWN_NOTE, query
from test_uncitable_citations import CountingLLM

Q = "battery capacity"
IT = {"jurisdiction": "IT"}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    for text in ("Battery capacity is 88%.", "Battery capacity is 41%."):
        add_claim(s, text)
    for sid, where in ((1, "IT"), (2, "US")):
        s.set_source_metadata(sid, "legal", {"jurisdiction": where})
    yield s
    s.close()


def test_claim_left_out_by_the_context_is_named_fresh_and_cached(store):
    llm = CountingLLM("It is 88% [claim:1]. It is 41% [claim:2].")
    fresh = query(store, llm, Q, context=IT)
    cached = query(store, llm, Q, context=IT)
    assert cached.from_cache and [c.verdict for c in fresh.citations] == ["GROUNDED"] * 2
    for r in (fresh, cached):
        assert r.claim_ids_not_shown == [2]
        assert r.answer.count(_NOT_SHOWN_NOTE) == 1 and r.answer.endswith("claims 2")
    assert check_invariants(store.conn) == []


def test_answer_cached_before_the_note_gets_it(store):
    query(store, CountingLLM("It is 41% [claim:2]."), Q, context=IT)
    store.conn.execute("UPDATE view_cache SET response = 'It is 41% [claim:2].'")
    r = query(store, CountingLLM("unused"), Q, context=IT)
    assert r.from_cache and _NOT_SHOWN_NOTE in r.answer


def test_nothing_is_said_when_what_was_shown_is_unknown(store):
    query(store, CountingLLM("It is 88% [claim:1]."), Q)
    store.conn.execute("UPDATE view_cache SET considered_claim_ids = '[]'")
    r = query(store, CountingLLM("unused"), Q)
    assert r.from_cache and r.claim_ids_not_shown == [] and _NOT_SHOWN_NOTE not in r.answer


def test_no_note_when_every_cited_claim_was_shown(store):
    r = query(store, CountingLLM("It is 88% or 41% [claim:1,2]."), Q)
    assert r.answer == "It is 88% or 41% [claim:1,2]." and r.claim_ids_not_shown == []


def test_no_verify_still_names_it(store):
    r = query(store, CountingLLM("It is 41% [claim:2]."), Q, context=IT, verify=False)
    assert _NOT_SHOWN_NOTE in r.answer and r.citations == []


def test_an_uncitable_claim_is_flagged_not_noted(store):
    store.retract_source(2, "wrong")
    r = query(store, CountingLLM("It is 41% [claim:2][claim:99]."), Q)
    assert r.citations[0].verdict == "UNCITABLE" and r.claim_ids_not_shown == []


def test_admitted_retracted_claim_outside_the_context_gets_both_notes(store):
    store.retract_source(2, "wrong")
    r = query(store, CountingLLM("It is 41% [claim:2]."), Q,
              context={**IT, "include_retracted": True})
    assert r.retracted_claim_ids_used == r.claim_ids_not_shown == [2]
    assert "**Retracted claims cited**" in r.answer and _NOT_SHOWN_NOTE in r.answer


def test_ask_json_lists_it(store, tmp_path, capsys):
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps([
        {"match": {"system_contains": "You answer a question"},
         "response": "It is 41% [claim:2]."},
        {"match": {"system_contains": ""},
         "response": {"verdict": "GROUNDED", "reason": "ok"}}]))
    assert main(["--db", str(tmp_path / "t.db"), "--mock-llm", str(fx), "ask", Q,
                 "--json", "--context", json.dumps(IT)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["claim_ids_not_shown"] == [2] and "not shown to the model" in out["answer"]


def test_concept_not_retrieved_is_named_fresh_and_cached(store):
    c = add_attested_concept(store, 1, subject="tyre", statement="Tyres wear slowly")
    llm = CountingLLM(f"It is 88% [claim:1]. Tyres wear [concept:{c}].")
    fresh, cached = query(store, llm, Q), query(store, llm, Q)
    assert cached.from_cache and [x.verdict for x in fresh.citations] == ["GROUNDED"] * 2
    for r in (fresh, cached):
        assert (r.claim_ids_not_shown, r.concept_ids_not_shown) == ([], [c])
        assert r.answer.count(_NOT_SHOWN_NOTE) == 1 and r.answer.endswith(f"concepts {c}")
    assert check_invariants(store.conn) == []


def test_claims_and_concepts_share_one_note(store):
    c = add_attested_concept(store, 1, subject="tyre", statement="Tyres wear slowly")
    r = query(store, CountingLLM(f"Both [claim:2][concept:{c}]."), Q, context=IT)
    assert r.answer.endswith(f"claims 2; concepts {c}")


def test_shown_or_uncitable_concept_gets_no_note(store):
    c = add_attested_concept(store, 1)  # subject "battery": retrieved
    r = query(store, CountingLLM(f"Scopes differ [concept:{c}][concept:99]."), Q)
    assert r.concept_ids_not_shown == [] and _NOT_SHOWN_NOTE not in r.answer


def test_rationale_of_a_shown_reconcile_counts_as_shown(store):
    c = add_attested_concept(store, 1, subject="tyre", statement="Tyres wear slowly")
    ct = store.add_contradiction(1, 2)
    store.update_contradiction_disposition(ct, "reconcile", rule="scopes differ",
                                           rationale_concept_id=c)
    r = query(store, CountingLLM(f"Scopes differ [concept:{c}]."), Q)
    assert r.concept_ids_not_shown == [] and _NOT_SHOWN_NOTE not in r.answer
