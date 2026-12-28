"""Revalidating an active concept that its claims no longer support."""
from __future__ import annotations

import json

import pytest

from builders import add_claim, add_attested_concept, contradiction_row
from citefall.concepts import validate_concept
from citefall.contradictions import dispose


class _LLM:
    def __init__(self, reply):
        self.reply = reply

    def complete_json(self, system, user):
        return self.reply


UNGROUNDED = {"verdict": "UNGROUNDED", "reason": "overreach"}


def _active(store, *claims):
    concept = add_attested_concept(store, *claims)
    store.update_concept_status(concept, "active", validation_verdict="GROUNDED")
    return concept


def test_ungrounded_takes_the_concept_out_of_use_and_asks_for_review(store):
    a, b = add_claim(store, "90% capacity"), add_claim(store, "70% capacity")
    concept = _active(store, a, b)
    ct = store.add_contradiction(a, b)
    dispose(store, ct, disposition="reconcile", rule="by scope",
            rationale_concept_id=concept)
    before = contradiction_row(store, ct)["disposition"]
    store.cache_view("q", f"It varies [concept:{concept}].", [], [concept])
    assert store.conn.execute("SELECT COUNT(*) FROM view_cache").fetchone()[0] == 1

    assert validate_concept(store, _LLM(UNGROUNDED), concept) == ("UNGROUNDED", "overreach")

    row = store.get_concept(concept)
    assert (row["status"], row["validation_verdict"]) == ("stale", "UNGROUNDED")
    assert store.conn.execute("SELECT COUNT(*) FROM view_cache").fetchone()[0] == 0
    reopened = contradiction_row(store, ct)
    assert (reopened["disposition"], reopened["reopened_from"]) == ("unresolved", before)
    [review] = store.list_reviews(item_type="concept")
    assert (review["concept_id"], review["reason"]) == (concept, "ungrounded")
    assert json.loads(review["details"]) == {
        "validation_reason": "overreach", "concept_status": "active"}
    assert store.check_invariants() == []

    validate_concept(store, _LLM(UNGROUNDED), concept)  # already out: no second request
    assert len(store.list_reviews(item_type="concept", status="all")) == 1


@pytest.mark.parametrize("reply", [
    {"verdict": "PARTIAL", "reason": "r"}, {"verdict": "maybe"}, {}, ["UNGROUNDED"]])
def test_partial_or_unreadable_replies_demote_nothing(store, reply):
    concept = _active(store, add_claim(store, "90% capacity"))
    validate_concept(store, _LLM(reply), concept)
    row = store.get_concept(concept)
    assert row["status"] == "active" and row["validation_reason"]
    assert store.list_reviews(item_type="concept") == []


def test_an_attested_concept_is_queued_but_stays_citable(store):
    concept = add_attested_concept(store, add_claim(store, "90% capacity"))
    store.cache_view("q", f"It varies [concept:{concept}].", [], [concept])
    validate_concept(store, _LLM(UNGROUNDED), concept)
    row = store.get_concept(concept)
    assert (row["status"], row["validation_verdict"]) == ("attested", "UNGROUNDED")
    assert store.conn.execute("SELECT COUNT(*) FROM view_cache").fetchone()[0] == 1
    [review] = store.list_reviews(item_type="concept")
    assert (review["concept_id"], review["reason"]) == (concept, "ungrounded")

    # The reviewer sides with the attestation: the same finding isn't asked again...
    store.resolve_review(review["id"], "accepted", resolved_by="luca")
    validate_concept(store, _LLM(UNGROUNDED), concept)
    assert store.list_reviews(item_type="concept") == []
    # ...but a demotion later on is another matter.
    validate_concept(store, _LLM({"verdict": "GROUNDED", "reason": "ok"}), concept)
    validate_concept(store, _LLM(UNGROUNDED), concept)
    assert store.get_concept(concept)["status"] == "stale"
    assert len(store.list_reviews(item_type="concept")) == 1


def test_a_draft_is_neither_changed_nor_queued(store):
    a = add_claim(store, "90% capacity")
    draft = store.add_concept("battery", "s", "summary", 0.7, [(a, "premise")])
    validate_concept(store, _LLM(UNGROUNDED), draft)
    assert store.get_concept(draft)["status"] == "draft"
    assert store.list_reviews(item_type="concept") == []


def test_cli_names_the_review_and_what_accepting_it_leaves_to_do(store, cli, tmp_path):
    concept = _active(store, add_claim(store, "90% capacity"))
    fixtures = tmp_path / "f.json"
    fixtures.write_text(json.dumps([{"match": {"default": True}, "response": UNGROUNDED}]))
    code, data = cli("concept-validate", concept, "--mock-llm", fixtures)
    assert code == 0 and data["status"] == "stale", data
    code, resolved = cli("review-resolve", data["review_id"],
                         "--decision", "accepted", "--by", "luca")
    assert code == 0 and "concept-rebuild" in resolved["next_step"]
    assert store.get_concept(concept)["status"] == "stale"


def test_cli_on_an_attested_concept(store, cli, tmp_path):
    concept = add_attested_concept(store, add_claim(store, "90% capacity"))
    fixtures = tmp_path / "f.json"
    fixtures.write_text(json.dumps([{"match": {"default": True}, "response": UNGROUNDED}]))
    _, data = cli("concept-validate", concept, "--mock-llm", fixtures)
    assert data["status"] == "attested" and "stays citable" in data["note"]
    _, resolved = cli("review-resolve", data["review_id"],
                      "--decision", "accepted", "--by", "luca")
    assert "next_step" not in resolved  # already in use: nothing to restore
