"""Changing a disposition replaces its rule. The old rule used to stay, and
its rationale concept going stale reopened the new decision."""
from __future__ import annotations

import pytest

from citefall.contradictions import dispose
from citefall.db import Store


@pytest.fixture
def db(tmp_path):
    return tmp_path / "t.db"


@pytest.fixture
def store(db):
    with Store(db) as s:
        yield s


def _claims(store, *texts):
    out = []
    for text in texts:
        sid = store.add_source(f"{text}.txt", text)
        out.append(store.add_claim(sid, "battery", "has", text, 0, len(text), 0.8))
    return out


def _coexisting(store):
    """A contradiction disposed `coexist` on a concept resting on claim ``c``."""
    a, b, c = _claims(store, "90 percent", "47 percent", "cold slows it")
    concept = store.add_concept("battery", "scope differs", "synthesis", 0.7, [(c, "premise")])
    store.attest_concept(concept, attested_by="t", rationale="checked")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "coexist", rule="different scope", rationale_concept_id=concept)
    return ct, a, b, c


def _row(store, ct):
    return store.conn.execute(
        "SELECT ct.disposition, cr.rule, cr.rationale_concept_id FROM contradictions ct "
        "LEFT JOIN contradiction_rules cr ON cr.contradiction_id = ct.id WHERE ct.id = ?",
        (ct,)).fetchone()


@pytest.mark.parametrize("disposition", ["dispute", "gap", "replicate", "supersede", "retracted"])
def test_a_new_disposition_without_a_rule_drops_the_old_one(store, disposition):
    ct, a, b, c = _coexisting(store)
    kwargs = {"keep": a, "drop": b} if disposition in ("supersede", "retracted") else {}
    dispose(store, ct, disposition, **kwargs)
    assert (_row(store, ct)["rule"], _row(store, ct)["rationale_concept_id"]) == (None, None)

    # the old rationale goes stale: no concern of the new decision
    [other] = _claims(store, "heat speeds it")
    store.supersede_claim(c, other)
    assert _row(store, ct)["disposition"] == disposition
    assert store.check_invariants() == []


def test_a_new_rule_replaces_the_old_one_whole(store):
    ct, *_ = _coexisting(store)
    dispose(store, ct, "distinguish", rule="different packs")
    row = _row(store, ct)
    assert (row["rule"], row["rationale_concept_id"]) == ("different packs", None)


def test_a_reopened_contradiction_keeps_the_rule_that_was_reopened(store):
    ct, a, b, c = _coexisting(store)
    [other] = _claims(store, "heat speeds it")
    store.supersede_claim(c, other)
    row = _row(store, ct)
    assert (row["disposition"], row["rule"]) == ("unresolved", "different scope")


def test_opening_an_older_store_drops_only_outdated_rules(db):
    with Store(db) as s:
        stale, *_ = _coexisting(s)
        reopened, _, _, c = _coexisting_again(s, "x")
        current, *_ = _coexisting_again(s, "y")
        s.supersede_claim(c, _claims(s, "z")[0])
        # what re-disposing left behind: the disposition is newer than the rule
        s.conn.execute("UPDATE contradictions SET disposition = 'dispute', "
                       "disposition_at = disposition_at + 60 WHERE id = ?", (stale,))
        s.conn.execute("UPDATE store_config SET value = '2' WHERE key = 'schema_version'")
        s.conn.commit()
    with Store(db) as s:
        assert _row(s, stale)["rule"] is None
        assert _row(s, reopened)["rule"] == _row(s, current)["rule"] == "different scope"


def _coexisting_again(store, tag):
    a, b, c = _claims(store, f"90 {tag}", f"47 {tag}", f"cold {tag}")
    concept = store.add_concept("battery", tag, "synthesis", 0.7, [(c, "premise")])
    store.attest_concept(concept, attested_by="t", rationale="checked")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "coexist", rule="different scope", rationale_concept_id=concept)
    return ct, a, b, c


@pytest.mark.parametrize("disposition", ["supersede", "retracted"])
def test_a_rationale_cannot_rest_on_the_claim_it_drops(store, disposition):
    a, b = _claims(store, "90 percent", "47 percent")
    concept = store.add_concept("battery", "low", "summary", 0.7, [(b, "premise")])
    store.attest_concept(concept, attested_by="t", rationale="checked")
    ct = store.add_contradiction(a, b)
    with pytest.raises(ValueError, match="rationale_concept_rests_on_dropped_claim"):
        dispose(store, ct, disposition, keep=a, drop=b, rule="r", rationale_concept_id=concept)
    assert store.get_claim(b)["status"] == "active"
