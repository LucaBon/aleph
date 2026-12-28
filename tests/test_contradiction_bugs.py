"""Contradictions: resolving, listing and scanning them."""
from __future__ import annotations

import pytest

from builders import add_attested_concept as _concept, add_claim as _claim, contradiction_row as _row
from citefall import authority
from citefall.contradictions import classify_pair, detect_all, dispose


# ---------- contradiction-resolve ----------

@pytest.mark.parametrize("how", ["retracted", "superseded"])
def test_resolve_refuses_to_keep_an_inactive_claim(store, cli, how):
    a, b, c = (_claim(store, t) for t in ("90 percent", "47 percent", "91 percent"))
    ct = store.add_contradiction(a, b)
    if how == "retracted":
        store.retract_source(1, "fabricated")
    else:
        store.supersede_claim(a, c)
    code, error = cli("contradiction-resolve", ct, "--keep", a)
    assert (code, error["code"]) == (1, "contradiction_member_inactive")
    assert _row(store, ct)["status"] == "open"
    assert store.check_invariants() == []


@pytest.mark.parametrize("drop", [False, True])
def test_resolve_replaces_an_earlier_disposition(store, cli, drop):
    a, b, c = (_claim(store, t) for t in ("90 percent", "47 percent", "cold slows it"))
    concept = _concept(store, c)
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "coexist", rule="r", rationale_concept_id=concept)

    code, data = cli("contradiction-resolve", ct, "--keep", a, *(["--drop", b] if drop else []))
    assert (code, data["replaced_disposition"]) == (0, "coexist")
    store.update_concept_status(concept, "invalidated")
    row = _row(store, ct)
    assert (row["status"], row["disposition"], row["resolved_to"]) == ("resolved", "unresolved", a)
    assert store.conn.execute("SELECT COUNT(*) FROM contradiction_rules").fetchone()[0] == 0
    assert store.check_invariants() == []


def test_resolve_takes_back_a_replicate_bump(store):
    a, b = _claim(store, "90 percent"), _claim(store, "ninety percent")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "replicate")
    store.resolve_contradiction(ct, a)
    assert store.get_claim(a)["confidence"] == pytest.approx(0.8)


def test_resolve_keeps_a_matching_supersede(store, cli):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "supersede", keep=a, drop=b)
    code, data = cli("contradiction-resolve", ct, "--keep", a)
    assert code == 0 and "replaced_disposition" not in data
    assert _row(store, ct)["disposition"] == "supersede"


# ---------- a contradiction with an inactive side ----------

def test_a_contradiction_is_not_open_while_a_side_is_out(store, cli):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    ct = store.add_contradiction(a, b)
    store.retract_source(2, "fabricated")
    assert store.list_contradictions() == []
    assert cli("stats-json")[1]["contradictions_open"] == 0
    assert cli("report-json")[1]["contradictions"]["open"] == 0
    [entry] = cli("contradiction-list", "--all")[1]["contradictions"]
    assert entry["inactive_claim_ids"] == [b]
    code, error = cli("contradiction-dispose", ct, "--disposition", "dispute")
    assert code == 1 and "next_step" in error["details"]

    authority.unretract_source(store, 2, "it was fine")
    assert [r["id"] for r in store.list_contradictions()] == [ct]


def test_supersede_records_what_claim_supersede_already_did(store):
    a, b, c = (_claim(store, t) for t in ("90 percent", "47 percent", "91 percent"))
    ab, bc = store.add_contradiction(a, b), store.add_contradiction(b, c)
    store.supersede_claim(b, a)
    dispose(store, ab, "supersede", keep=a, drop=b)
    assert _row(store, ab)["resolved_to"] == a
    # b already yielded to a; c can't take its place
    with pytest.raises(ValueError, match="contradiction_member_inactive"):
        dispose(store, bc, "supersede", keep=c, drop=b)
    assert store.check_invariants() == []


# ---------- contradiction-scan ----------

class ScanLLM:
    model = "fake"

    def __init__(self, fail=False):
        self.fail = fail

    def complete_json(self, system, user, max_tokens=4096):
        if self.fail:
            raise RuntimeError("rate limited")
        return {"contradicts": True, "kind": "numeric", "candidate_disposition": "dispute"}


def _at(store, claim, when):
    store.conn.execute("UPDATE claims SET extracted_at = ? WHERE id = ?", (when, claim))
    store.conn.commit()


def test_scan_since_compares_new_claims_with_old_ones(store):
    old = [_claim(store, "90 percent"), _claim(store, "47 percent")]
    # says what an old claim says: the pair with the other old one is still new
    dup = store.add_claim(1, "battery", "has", "90 percent", 0, 5, 0.8)
    new = _claim(store, "12 percent")
    for c in old:
        _at(store, c, 100)
    for c in (dup, new):
        _at(store, c, 200)
    found = detect_all(store, ScanLLM(), since=150)["new_contradictions"]
    pairs = {frozenset((c["claim_a"], c["claim_b"])) for c in found}
    assert pairs == {frozenset((dup, new)), frozenset((dup, old[1])), frozenset((new, old[1]))}
    assert detect_all(store, ScanLLM(), since=300)["pairs_checked"] == 0


def test_scan_reports_failed_checks(store):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    out = detect_all(store, ScanLLM(fail=True))
    assert (out["pairs_checked"], out["pairs_failed"]) == (1, 1)
    assert out["errors"] == [
        {"claim_a": a, "claim_b": b, "error": "RuntimeError: rate limited"}]


@pytest.mark.parametrize("pos,neg", [("causes", "prevents"), ("allows", "disallows"),
                                     ("permits", "forbids"), ("is", "is not")])
@pytest.mark.parametrize("same_object", [False, True])
def test_opposite_predicates_are_a_negation(store, cli, pos, neg, same_object):
    a = _claim(store, "fire", predicate=pos)
    text = "fire" if same_object else "smoke"
    b = store.add_claim(store.add_source("b.txt", f"b {text}"), "battery", neg, text, 2,
                        2 + len(text), 0.8)
    got = classify_pair(store, store.get_claim(a), store.get_claim(b))
    assert got is not None and got.kind == "negation"
    assert cli("contradiction-add", a, b)[1]["created"] is True
