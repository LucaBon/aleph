"""What ask, compose and search find and show."""
from __future__ import annotations

import json

import pytest

from builders import add_attested_concept as _concept, add_claim as _claim
from citefall.cli import main
from citefall.contradictions import dispose
from citefall.db import Store
from citefall.query import (
    _claims_with_spans, _format_dispositions_block, _group_by_disposition,
    _retrieve_claims, _retrieve_concepts, query,
)
from citefall.retrieval import FTSRetriever, KeywordRetriever


# ---------- context filter ----------

@pytest.fixture
def mostly_french(store):
    for n in range(39):
        _claim(store, f"battery law number {n}", subject="battery law")
    it = _claim(store, "a battery law, among several others, that also applies here")
    for sid in range(1, 41):
        store.set_source_metadata(sid, "legal", {"jurisdiction": "IT" if sid == 40 else "FR"})
    return it


@pytest.mark.parametrize("retriever", [FTSRetriever, KeywordRetriever])
def test_the_context_filter_does_not_hide_lower_ranked_claims(store, mostly_french, retriever):
    rows, found = _retrieve_claims(store, retriever(store), ["battery", "law"], 5,
                                   {"jurisdiction": "IT"})
    assert ([r["id"] for r in rows], found) == ([mostly_french], True)
    rows, _ = _retrieve_claims(store, retriever(store), ["battery", "law"], 5,
                               {"jurisdiction": "FR"})
    assert len(rows) == 5


class AskLLM:
    model = "fake"

    def __init__(self, answer):
        self.answer = answer

    def complete(self, system, user, max_tokens=2048):
        self.prompt = user
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        return {"verdict": "GROUNDED", "reason": "r"}


def test_ask_and_compose_find_the_only_claim_in_context(store, cli, mostly_french):
    context = {"jurisdiction": "IT"}
    result = query(store, AskLLM(f"It applies [claim:{mostly_french}]."), "battery law",
                   context=context)
    assert result.claim_ids_used == [mostly_french]
    data = cli("compose", "--query", "battery law", "--context", json.dumps(context))[1]
    assert [c["claim_id"] for c in data["retrieved_claims"]] == [mostly_french]


# ---------- attested concepts ----------

def test_ask_shows_attested_concepts_and_no_missing_rationale(store, cli, capsys, db, tmp_path):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    concept = _concept(store, a, statement="battery capacity depends on temperature")
    dispose(store, store.add_contradiction(a, b), "reconcile", rule="different premises")
    llm = AskLLM(f"It depends [concept:{concept}].")
    result = query(store, llm, "battery percent")
    assert result.concept_ids_used == [concept]
    assert f"[concept:{concept}] (0.70, synthesis, attested)" in llm.prompt
    assert "rule: different premises" in llm.prompt and "concept:None" not in llm.prompt

    # compose keeps the two tiers apart
    data = cli("compose", "--query", "battery percent")[1]
    assert (data["active_concepts"], [c["concept_id"] for c in data["attested_concepts"]]) == (
        [], [concept])

    # --json reports the concepts too, from the cache as well
    fixtures = tmp_path / "f.json"
    fixtures.write_text("[]")
    capsys.readouterr()
    assert main(["--db", str(db), "--mock-llm", str(fixtures), "ask", "battery percent",
                 "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["concept_ids_used"] == [concept]


def test_a_reconcile_with_a_rationale_still_cites_it():
    block = _format_dispositions_block({"reconciled": [(1, 2, "r", 7)]})
    assert block.endswith("rule: r — rationale: [concept:7]")


def test_linked_replications_are_one_group(store):
    ids = [_claim(store, f"text {n}") for n in range(1, 5)]
    a, b, c, d = ids
    for pair in ((a, b), (c, d), (b, c)):
        dispose(store, store.add_contradiction(*pair), "replicate")
    rows = _claims_with_spans(store, ids, False)
    assert _group_by_disposition(store, rows)["replications"] == [ids]


# ---------- singular and plural in search ----------

@pytest.mark.parametrize("retriever", [FTSRetriever, KeywordRetriever])
@pytest.mark.parametrize("locale,subject,term", [
    ("it", "aggravante", "aggravanti"), ("it", "le sentenze", "sentenze"),
    ("en", "battery", "batteries"), ("en", "Glasses", "glasses")])
def test_a_plural_finds_the_singular_subject(db, retriever, locale, subject, term):
    with Store(db, locale=locale) as s:
        c = _claim(s, "x1", subject=subject)
        plural_in_object = _claim(s, f"many {term} here", subject="other")
        assert {r["id"] for r in retriever(s).search([term])} == {c, plural_in_object}
        s.retract_source(2, "r")
        concept = _concept(s, c, subject=s.resolve_subject(subject), statement="y")
        assert [k["id"] for k in _retrieve_concepts(s, [term])] == [concept]


def test_the_singular_matches_whole_words_only(store):
    _claim(store, "scarce", subject="lithium")
    assert KeywordRetriever(store).search(["cars"]) == []
