"""Aliases: undoing, overwriting and reading through them."""
from __future__ import annotations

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
