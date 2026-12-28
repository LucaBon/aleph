"""Aliases: undoing, overwriting and reading through them."""
from __future__ import annotations

import pytest

from builders import add_attested_concept as _concept, add_claim as _claim


# ---------- aliases ----------

def test_undo_restores_claims_added_after_the_merge(store):
    store.add_alias("pack", "cell")
    store.add_alias("cell", "battery")
    under_pack, under_cell = _claim(store, "a", subject="pack"), _claim(store, "b", subject="cell")
    own = _claim(store, "c", subject="battery")

    def subjects():
        return [store.get_claim(i)["subject"] for i in (under_pack, under_cell, own)]

    assert subjects() == ["battery"] * 3
    assert store.undo_alias("cell")["claims_restored"] == [under_pack, under_cell]
    assert subjects() == ["cell", "cell", "battery"]
    store.undo_alias("pack")
    assert subjects() == ["pack", "cell", "battery"]


def test_force_moves_the_claims_already_merged(store):
    before = _claim(store, "a", subject="pack")
    store.add_alias("pack", "cell")
    after, own = _claim(store, "b", subject="pack"), _claim(store, "c", subject="cell")
    store.cache_view("q", f"x [claim:{before}]", [before])
    concept = _concept(store, before)

    assert store.add_alias("pack", "battery", force=True)["claims_rewritten"] == 2

    def subjects():
        return [store.get_claim(i)["subject"] for i in (before, after, own)]

    assert subjects() == ["battery", "battery", "cell"]
    assert store.get_cached_view("q") is None
    assert store.get_concept(concept)["status"] == "stale"
    store.undo_alias("pack")
    assert subjects() == ["cell"] * 3
    store.undo_alias("pack")
    assert subjects() == ["pack", "pack", "cell"]


def _subject(store, claim):
    return store.get_claim(claim)["subject"]


def test_undoing_a_forced_alias_takes_the_claim_off_the_chain(store):
    # cell -> battery is overwritten by cell -> pack -> battery, then restored:
    # the claim no longer goes through pack, so undoing pack must not move it.
    store.add_alias("pack", "battery")
    claim = _claim(store, "a", subject="cell")
    store.add_alias("cell", "battery")
    store.add_alias("cell", "pack", force=True)
    store.undo_alias("cell")
    assert _subject(store, claim) == "battery"
    assert store.undo_alias("pack")["claims_restored"] == []
    assert _subject(store, claim) == store.resolve_subject("cell") == "battery"
    store.undo_alias("cell")
    assert _subject(store, claim) == "cell"


@pytest.mark.parametrize("claim_first", [True, False])
@pytest.mark.parametrize("change_pack", [
    lambda s: s.undo_alias("pack"),
    lambda s: s.add_alias("pack", "motor", force=True),
])
def test_overwriting_an_alias_takes_the_claim_off_the_old_chain(store, claim_first, change_pack):
    if claim_first:
        claim = _claim(store, "a", subject="cell")
    store.add_alias("cell", "pack")
    store.add_alias("pack", "battery")
    if not claim_first:
        claim = _claim(store, "a", subject="cell")
    store.add_alias("cell", "battery", force=True)  # no longer through pack
    change_pack(store)
    assert _subject(store, claim) == store.resolve_subject("cell") == "battery"


def test_undoing_an_alias_takes_the_claim_off_the_rest_of_the_chain(store):
    store.add_alias("pack", "battery")
    store.add_alias("cell", "pack")
    claim = _claim(store, "a", subject="cell")
    store.undo_alias("cell")
    store.add_alias("battery", "cell")  # pack -> battery -> cell
    store.undo_alias("pack")
    assert _subject(store, claim) == store.resolve_subject("cell") == "cell"


def test_a_claim_that_returns_to_a_chain_is_covered_again(store):
    store.add_alias("pack", "motor")
    store.add_alias("pack", "battery", force=True)  # two live merges of pack
    store.add_alias("cell", "pack")
    claim = _claim(store, "a", subject="cell")
    store.add_alias("cell", "engine", force=True)
    store.undo_alias("cell")
    subjects = [_subject(store, claim)]
    for alias in ("pack", "pack", "cell"):
        assert store.undo_alias(alias)["claims_restored"] == [claim]
        subjects.append(_subject(store, claim))
    assert subjects == ["battery", "motor", "pack", "cell"]


def test_long_chains_are_followed_to_the_end(store):
    names = [f"part {c}" for c in "abcdefghijklmno"]
    claim = _claim(store, "a", subject=names[0])
    for a, b in zip(names, names[1:]):
        store.add_alias(a, b)
    assert _subject(store, claim) == store.resolve_subject(names[0]) == names[-1]
    assert store.add_alias(names[-1], names[0])["note"] == "would-create-cycle"


def test_concepts_are_found_through_the_alias(store, cli):
    support = _claim(store, "a", subject="battery")
    concept = _concept(store, support, subject="pack")
    store.add_alias("pack", "battery")
    for subject in ("pack", "battery"):
        data = cli("concept-list", "--subject", subject)[1]
        assert [c["concept_id"] for c in data["concepts"]] == [concept]
    assert store.get_concept(concept)["subject"] == "pack"  # never edited in place
    report = cli("report-json")[1]
    assert report["hints"]["subjects_without_concepts"] == []
    assert report["concepts"]["by_subject"] == [{"subject": "battery", "count": 1}]
