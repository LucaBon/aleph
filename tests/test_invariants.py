"""Property-based test of the retraction-cascade invariant.

Drives a Store through random sequences of the mutations an agent can make
(add/remove/retract sources, add/supersede claims, aliases and their undo,
concepts, contradiction dispositions, cached views) and checks after every
step that `Store.check_invariants()` reports nothing: no cached view,
active/attested concept, resolved contradiction or supersession rests on a
claim that is no longer active.

Run: pytest tests/test_invariants.py
Bump examples: HYPOTHESIS_PROFILE=thorough pytest tests/test_invariants.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from hypothesis import HealthCheck, assume, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)

from citefall import authority
from citefall.concepts import validate_concept
from citefall.contradictions import dispose
from citefall.db import Store
from citefall.errors import ResolutionRefused, SourceRetracted, SupersedeRefused
from citefall.query import _cache_view

settings.register_profile(
    "default", max_examples=200, stateful_step_count=40, deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "thorough", max_examples=1000, stateful_step_count=60, deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


class _VerdictLLM:
    def __init__(self, verdict):
        self.verdict = verdict

    def complete_json(self, system, user):
        return {"verdict": self.verdict, "reason": "r"}


SUBJECTS = ["battery", "batteries", "cell", "pack", "motor"]
WORDS = ["retains", "capacity", "ninety", "percent", "after", "miles", "degrades", "slowly"]


class CascadeMachine(RuleBasedStateMachine):
    @initialize()
    def setup(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._tmp.name) / "t.db")
        self.n_sources = 0
        self.written_as = {}  # claim id -> the subject it was added under

    def teardown(self):
        self.store.close()
        self._tmp.cleanup()

    # ---------- helpers ----------

    def _ids(self, sql, *params):
        return [r[0] for r in self.store.conn.execute(sql, params).fetchall()]

    def _active_claims(self):
        return self._ids("SELECT id FROM claims WHERE status = 'active' ORDER BY id")

    def _sources(self):
        return self._ids("SELECT id FROM sources ORDER BY id")

    # ---------- sources ----------

    @rule(words=st.lists(st.sampled_from(WORDS), min_size=3, max_size=8),
          scientific=st.booleans())
    def add_source(self, words, scientific):
        self.n_sources += 1
        content = f"doc {self.n_sources}: " + " ".join(words) + "."
        sid = self.store.add_source(f"s{self.n_sources}.txt", content)
        if sid is not None and scientific:
            self.store.set_source_metadata(sid, "scientific", {"peer_reviewed": True})

    @precondition(lambda self: self._sources())
    @rule(data=st.data())
    def remove_source(self, data):
        sid = data.draw(st.sampled_from(self._sources()))
        self.store.remove_source(sid)

    @precondition(lambda self: self._sources())
    @rule(data=st.data())
    def retract_source(self, data):
        sid = data.draw(st.sampled_from(self._sources()))
        authority.retract_source(self.store, sid, "test")

    @precondition(lambda self: self._sources())
    @rule(data=st.data())
    def unretract_source(self, data):
        sid = data.draw(st.sampled_from(self._sources()))
        meta = self.store.get_source_metadata(sid)
        if meta and meta["metadata"].get("retracted"):
            authority.unretract_source(self.store, sid, "test")

    # ---------- claims ----------

    @precondition(lambda self: self._sources())
    @rule(data=st.data(), subject=st.sampled_from(SUBJECTS))
    def add_claim(self, data, subject):
        sid = data.draw(st.sampled_from(self._sources()))
        content = self.store.get_source(sid)["content"]
        start = data.draw(st.integers(0, len(content) - 1))
        end = data.draw(st.integers(start + 1, len(content)))
        assume(content[start:end].strip())  # add_claim refuses blank spans
        try:
            cid = self.store.add_claim(sid, subject, "has", content[start:end], start, end, 0.8)
            self.written_as[cid] = subject
        except SourceRetracted:
            assert self.store.is_source_retracted(sid)

    @precondition(lambda self: len(self._active_claims()) >= 2)
    @rule(data=st.data())
    def supersede(self, data):
        # any pair, itself and inactive claims included: refused or applied,
        # never accepted without effect
        ids = st.sampled_from(self._ids("SELECT id FROM claims ORDER BY id"))
        old, new = data.draw(ids), data.draw(ids)
        try:
            self.store.supersede_claim(old, new)
        except SupersedeRefused:
            return
        row = self.store.get_claim(old)
        assert (row["status"], row["superseded_by"]) == ("superseded", new)

    @precondition(lambda self: len(self._active_claims()) >= 2)
    @rule(data=st.data(), kind=st.sampled_from(["scope", "sample"]))
    def change_condition(self, data, kind):
        claim, cond = data.draw(st.lists(st.sampled_from(self._active_claims()),
                                         min_size=2, max_size=2, unique=True))
        self.store.cache_view("cond", f"answer [claim:{claim}]", [claim])
        before = [tuple(r) for r in self.store.get_claim_conditions(claim)]
        self.store.add_claim_condition(claim, cond, kind, True, 0.9)
        if [tuple(r) for r in self.store.get_claim_conditions(claim)] != before:
            assert self.store.get_cached_view("cond") is None
        else:
            assert self.store.get_cached_view("cond") is not None

    # ---------- aliases ----------

    @rule(a=st.sampled_from(SUBJECTS), b=st.sampled_from(SUBJECTS), force=st.booleans())
    def add_alias(self, a, b, force):
        self.store.add_alias(a, b, force=force)

    @rule(a=st.sampled_from(SUBJECTS))
    def undo_alias(self, a):
        self.store.undo_alias(a)

    @rule(a=st.sampled_from(SUBJECTS))
    def review_alias(self, a):
        try:
            self.store.enqueue_review("alias", a, reason="manual")
        except LookupError:
            pass  # not currently an alias

    @precondition(lambda self: self._active_claims())
    @rule(data=st.data())
    def review_claim(self, data):
        cid = data.draw(st.sampled_from(self._active_claims()))
        self.store.enqueue_review("claim", cid, reason="manual")

    # ---------- concepts ----------

    @precondition(lambda self: self._active_claims())
    @rule(data=st.data(), attest=st.booleans())
    def add_concept(self, data, attest):
        supports = data.draw(st.lists(st.sampled_from(self._active_claims()),
                                      min_size=1, max_size=3, unique=True))
        cid = self.store.add_concept("battery", "synthesis", "summary", 0.7,
                                     [(s, "premise") for s in supports])
        if attest:
            self.store.attest_concept(cid, attested_by="test", rationale="checked")

    @precondition(lambda self: self._ids("SELECT id FROM concepts"))
    @rule(data=st.data(), verdict=st.sampled_from(["GROUNDED", "UNGROUNDED"]))
    def validate_concept(self, data, verdict):
        cid = data.draw(st.sampled_from(self._ids("SELECT id FROM concepts")))
        before = self.store.get_concept(cid)["status"]
        validate_concept(self.store, _VerdictLLM(verdict), cid)
        if before == "attested" and verdict == "UNGROUNDED":
            assert self.store.get_concept(cid)["status"] == "attested"
        if before == "active" and verdict == "UNGROUNDED":
            assert self.store.get_concept(cid)["status"] == "stale"
            assert self.store.open_concept_review(cid, "ungrounded") is not None

    @precondition(lambda self: self._ids(
        "SELECT id FROM concepts WHERE status IN ('active','attested')"))
    @rule(data=st.data(), status=st.sampled_from(["superseded", "invalidated", "stale"]))
    def retire_concept(self, data, status):
        cid = data.draw(st.sampled_from(self._ids(
            "SELECT id FROM concepts WHERE status IN ('active','attested')")))
        self.store.update_concept_status(cid, status)

    # ---------- contradictions ----------

    @precondition(lambda self: len(self._active_claims()) >= 2)
    @rule(data=st.data())
    def add_contradiction(self, data):
        a, b = data.draw(st.lists(st.sampled_from(self._active_claims()),
                                  min_size=2, max_size=2, unique=True))
        self.store.add_contradiction(a, b)

    @precondition(lambda self: self._ids("SELECT id FROM contradictions"))
    @rule(data=st.data(), disposition=st.sampled_from(
        ["supersede", "retracted", "replicate", "coexist", "dispute", "gap"]))
    def dispose_contradiction(self, data, disposition):
        # disposed ones too: a decision can be changed
        ct_id = data.draw(st.sampled_from(self._ids("SELECT id FROM contradictions")))
        row = self.store.conn.execute(
            "SELECT claim_a_id, claim_b_id FROM contradictions WHERE id = ?", (ct_id,)
        ).fetchone()
        keep, drop = data.draw(st.permutations([row[0], row[1]]))
        kwargs = {}
        if disposition == "supersede":
            kwargs = {"keep": keep, "drop": drop}
        elif disposition == "retracted":
            kwargs = {"drop": drop}
        elif disposition == "coexist":
            kwargs = {"rule": "different scope"}
            citable = self._ids("SELECT id FROM concepts WHERE status IN ('active','attested')")
            if citable and data.draw(st.booleans()):
                kwargs["rationale_concept_id"] = data.draw(st.sampled_from(citable))
        try:
            dispose(self.store, ct_id, disposition, **kwargs)
        except ValueError as e:
            # Refusals are fine (e.g. a member already inactive); silent
            # acceptance of a bad state is what the invariant catches.
            assert "inactive" in str(e) or "not_active" in str(e), e

    @precondition(lambda self: self._ids("SELECT id FROM contradictions"))
    @rule(data=st.data())
    def resolve_contradiction(self, data):
        # any state, inactive members and earlier dispositions included
        ct_id = data.draw(st.sampled_from(self._ids("SELECT id FROM contradictions")))
        pair = self.store.conn.execute(
            "SELECT claim_a_id, claim_b_id FROM contradictions WHERE id = ?", (ct_id,)
        ).fetchone()
        keep = data.draw(st.sampled_from(list(pair)))
        active = self.store.get_claim(keep)["status"] == "active"
        try:
            self.store.resolve_contradiction(ct_id, keep)
        except ResolutionRefused:
            assert not active
        else:
            assert active

    # ---------- views ----------

    @precondition(lambda self: self._active_claims())
    @rule(data=st.data())
    def cache_view(self, data):
        claims = data.draw(st.lists(st.sampled_from(self._active_claims()),
                                    min_size=1, max_size=3, unique=True))
        concepts = self._ids("SELECT id FROM concepts WHERE status IN ('active','attested')")
        cited_concepts = data.draw(st.lists(st.sampled_from(concepts), max_size=2,
                                            unique=True)) if concepts else []
        q = f"q{data.draw(st.integers(0, 5))}"
        _cache_view(self.store, q, q, "answer", claims, cited_concepts)

    # ---------- the invariant ----------

    @invariant()
    def cascade_invariant_holds(self):
        if not hasattr(self, "store"):
            return
        violations = self.store.check_invariants()
        assert violations == [], violations

    @invariant()
    def every_claim_is_where_its_subject_resolves(self):
        # Whatever merges, overwrites and undos happened, and in what order.
        if not hasattr(self, "store"):
            return
        for row in self.store.conn.execute("SELECT id, subject FROM claims"):
            assert row["subject"] == self.store.resolve_subject(self.written_as[row["id"]])


TestCascade = CascadeMachine.TestCase


class AliasMachine(RuleBasedStateMachine):
    """Aliases and claims only: CascadeMachine rarely spends enough steps on
    aliases to reach a chain that is overwritten, undone and undone again."""

    SUBJECTS = ["battery", "cell", "pack", "motor", "engine"]

    def __init__(self):
        super().__init__()
        self.store = Store(":memory:")
        self.sid = self.store.add_source("a.txt", "content")
        self.written_as = {}

    def teardown(self):
        self.store.close()

    @rule(subject=st.sampled_from(SUBJECTS))
    def add_claim(self, subject):
        cid = self.store.add_claim(self.sid, subject, "has", "content", 0, 7, 0.8)
        self.written_as[cid] = subject

    @rule(a=st.sampled_from(SUBJECTS), b=st.sampled_from(SUBJECTS), force=st.booleans())
    def add_alias(self, a, b, force):
        self.store.add_alias(a, b, force=force)

    @rule(a=st.sampled_from(SUBJECTS))
    def undo_alias(self, a):
        self.store.undo_alias(a)

    @invariant()
    def every_claim_is_where_its_subject_resolves(self):
        for cid, subject in self.written_as.items():
            assert self.store.get_claim(cid)["subject"] == self.store.resolve_subject(subject)


TestAliases = AliasMachine.TestCase


class PredicateAliasMachine(RuleBasedStateMachine):
    """Predicate aliases in two domains and in the "*" fallback, added and removed."""

    PREDICATES = ["hold", "contain", "carry", "bear"]
    DOMAINS = ["legal", "scientific", None]  # None: a source without metadata

    def __init__(self):
        super().__init__()
        self.store = Store(":memory:")
        self.claims = {}
        for domain in self.DOMAINS:
            sid = self.store.add_source(f"{domain}.txt", f"content {domain}")
            if domain:
                self.store.set_source_metadata(sid, domain, {})
            for predicate in self.PREDICATES:
                cid = self.store.add_claim(sid, "pack", predicate, "content", 0, 7, 0.8)
                self.claims[cid] = domain

    def teardown(self):
        self.store.close()

    @rule(domain=st.sampled_from(["legal", "scientific", "*"]),
          a=st.sampled_from(PREDICATES), b=st.sampled_from(PREDICATES))
    def add_alias(self, domain, a, b):
        self.store.add_predicate_alias(domain, a, b)

    @rule(domain=st.sampled_from(["legal", "scientific", "*"]), a=st.sampled_from(PREDICATES))
    def remove_alias(self, domain, a):
        self.store.remove_predicate_alias(domain, a)

    @invariant()
    def no_chain_is_a_cycle(self):
        rows = self.store.list_predicate_aliases()
        for domain in self.DOMAINS:
            step = {r["alias_from"]: r["canonical_to"] for r in rows if r["domain"] == "*"}
            step.update({r["alias_from"]: r["canonical_to"] for r in rows
                         if r["domain"] == domain})
            for predicate in self.PREDICATES:
                seen = []
                while predicate in step:
                    assert predicate not in seen, (domain, seen)
                    seen.append(predicate)
                    predicate = step[predicate]

    @invariant()
    def no_claim_sits_under_an_alias(self):
        for cid, domain in self.claims.items():
            predicate = self.store.get_claim(cid)["predicate"]
            assert self.store.resolve_predicate(predicate, domain=domain) == predicate


TestPredicateAliases = PredicateAliasMachine.TestCase


# ---------- targeted scenarios ----------
#
# Deep states the random walk reaches rarely. Each one is a leakage channel:
# something derived from a claim that outlives the claim.

import pytest


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


def _claim(store, sid, text, subject="battery"):
    content = store.get_source(sid)["content"]
    i = content.index(text)
    return store.add_claim(sid, subject, "has", text, i, i + len(text), 0.8)


def _scientific_source(store, name, content):
    sid = store.add_source(name, content)
    store.set_source_metadata(sid, "scientific", {"peer_reviewed": True})
    return sid


def test_supersede_resolution_reopens_when_kept_claim_is_retracted(store):
    real = store.add_source("real.txt", "capacity is 90 percent")
    canary = _scientific_source(store, "canary.txt", "capacity is 47 percent")
    r = _claim(store, real, "90 percent")
    c = _claim(store, canary, "47 percent")
    ct = store.add_contradiction(r, c)
    dispose(store, ct, "supersede", keep=c, drop=r)
    assert store.get_claim(r)["status"] == "superseded"

    authority.retract_source(store, canary, "fabricated")

    assert store.get_claim(r)["status"] == "active"
    row = store.conn.execute("SELECT * FROM contradictions WHERE id = ?", (ct,)).fetchone()
    assert row["disposition"] == "unresolved" and row["reopened_from"] == "supersede"
    assert store.check_invariants() == []


def test_replicate_bump_is_reverted_on_reopen(store):
    real = store.add_source("real.txt", "capacity is 90 percent")
    canary = _scientific_source(store, "canary.txt", "capacity is ninety percent")
    r = _claim(store, real, "90 percent")
    c = _claim(store, canary, "ninety percent")
    ct = store.add_contradiction(r, c)
    dispose(store, ct, "replicate")
    assert store.get_claim(r)["confidence"] == pytest.approx(0.85)

    authority.retract_source(store, canary, "fabricated")

    assert store.get_claim(r)["confidence"] == pytest.approx(0.8)
    assert store.check_invariants() == []


def test_rationale_concept_going_stale_reopens_resolution(store):
    sid = store.add_source("a.txt", "cells degrade slowly; packs degrade fast; cold slows it")
    a = _claim(store, sid, "cells degrade slowly")
    b = _claim(store, sid, "packs degrade fast")
    k = _claim(store, sid, "cold slows it")
    concept = store.add_concept("battery", "scope differs", "synthesis", 0.7, [(k, "premise")])
    store.attest_concept(concept, attested_by="test", rationale="checked")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "coexist", rule="different units", rationale_concept_id=concept)

    other = _claim(store, sid, "degrade fast")
    store.supersede_claim(k, other)

    row = store.conn.execute("SELECT * FROM contradictions WHERE id = ?", (ct,)).fetchone()
    assert row["disposition"] == "unresolved" and row["reopened_from"] == "coexist"
    assert store.check_invariants() == []


def test_remove_source_revives_claims_it_superseded_elsewhere(store):
    old = store.add_source("old.txt", "retention is 30 days")
    new = store.add_source("new.txt", "retention is 90 days")
    o = _claim(store, old, "30 days")
    n = _claim(store, new, "90 days")
    store.supersede_claim(o, n)

    store.remove_source(new)  # used to fail the superseded_by foreign key

    assert store.get_claim(o)["status"] == "active"
    assert store.check_invariants() == []


def test_alias_undo_restores_subjects_and_invalidates_views(store):
    sid = store.add_source("a.txt", "the pack holds 75 kWh")
    cid = _claim(store, sid, "75 kWh", subject="pack")
    store.add_alias("pack", "battery")
    assert store.get_claim(cid)["subject"] == "battery"
    store.cache_view("how big?", f"75 kWh [claim:{cid}]", [cid])

    out = store.undo_alias("pack")

    assert out["claims_restored"] == [cid]
    assert store.get_claim(cid)["subject"] == "pack"
    assert store.resolve_subject("pack") == "pack"
    assert store.get_cached_view("how big?") is None
    assert store.check_invariants() == []


def test_alias_overwrite_requires_force_and_cannot_cycle(store):
    store.add_alias("cell", "pack")
    assert store.add_alias("cell", "battery")["note"] == "alias-exists"
    store.add_alias("battery", "cell")  # battery -> cell -> pack
    assert store.add_alias("cell", "battery", force=True)["note"] == "would-create-cycle"


# ---------- PR #1 review regressions ----------


def test_predicate_alias_cycle_through_chain_is_refused(store):
    store.add_predicate_alias("*", "a", "x")
    store.add_predicate_alias("*", "b", "a")  # b -> a -> x
    assert store.add_predicate_alias("*", "a", "b")["note"] == "would-create-cycle"


def test_predicate_alias_rewrites_claims_to_end_of_chain(store):
    sid = store.add_source("a.txt", "the pack holds 75 kWh")
    cid = _claim(store, sid, "75 kWh")  # predicate "has"
    store.add_predicate_alias("*", "holds", "contains")
    store.add_predicate_alias("*", "has", "holds")  # has -> holds -> contains
    assert store.get_claim(cid)["predicate"] == store.normalize_subject("contains")


LONG_CHAIN = [f"part {c}" for c in "abcdefghijklmno"]


def _long_predicate_chain(store, domains, backwards=False):
    """part a -> part b -> ... -> part o, the aliases taking ``domains`` in turn."""
    links = [(domains[i % len(domains)], a, b)
             for i, (a, b) in enumerate(zip(LONG_CHAIN, LONG_CHAIN[1:]))]
    for domain, a, b in reversed(links) if backwards else links:
        store.add_predicate_alias(domain, a, b)


# In the last case the chain goes back and forth between "legal" and the "*" fallback.
each_scope = pytest.mark.parametrize("domains", [["*"], ["legal"], ["legal", "*"]])


@each_scope
@pytest.mark.parametrize("backwards", [False, True])
def test_long_predicate_chains_are_followed_to_the_end(store, domains, backwards):
    sid = store.add_source("a.txt", "the pack holds 75 kWh")
    store.set_source_metadata(sid, "legal", {})
    claim = store.add_claim(sid, "pack", LONG_CHAIN[0], "75 kWh", 15, 21, 0.8)
    _long_predicate_chain(store, domains, backwards)
    assert (store.get_claim(claim)["predicate"],
            store.resolve_predicate(LONG_CHAIN[0], domain="legal")) == (LONG_CHAIN[-1],) * 2


@each_scope
def test_long_predicate_chains_cannot_be_closed_into_a_cycle(store, domains):
    _long_predicate_chain(store, domains)
    closing = store.add_predicate_alias("legal", LONG_CHAIN[-1], LONG_CHAIN[0])
    assert closing.get("note") == "would-create-cycle"


def test_wildcard_predicate_alias_cannot_close_a_cycle_inside_a_domain(store, cli):
    store.add_predicate_alias("legal", "b", "a")
    code, error = cli("predicate-alias-add", "--domain", "*", "a", "b")
    assert (code, error["code"], error["details"]["cycle_domain"]) == (
        1, "alias_would_create_cycle", "legal")
    assert len(store.list_predicate_aliases()) == 1


def test_wildcard_predicate_alias_is_fine_where_the_domain_overrides_it(store):
    store.add_predicate_alias("legal", "a", "c")
    store.add_predicate_alias("legal", "b", "a")  # legal: b -> a -> c
    assert "note" not in store.add_predicate_alias("*", "a", "b")
    assert store.resolve_predicate("a", domain="legal") == "c"


def test_removing_a_predicate_alias_cannot_uncover_a_cycle(store, cli):
    store.add_predicate_alias("legal", "b", "c")
    store.add_predicate_alias("*", "b", "a")
    store.add_predicate_alias("legal", "a", "b")  # legal: a -> b -> c
    code, error = cli("predicate-alias-remove", "--domain", "legal", "b")
    assert (code, error["code"]) == (1, "alias_would_create_cycle")
    assert store.resolve_predicate("a", domain="legal") == "c"
    for domain, alias in (("*", "b"), ("legal", "b")):
        assert store.remove_predicate_alias(domain, alias) == {"removed": True}


@pytest.mark.parametrize("legal_alias", [("a", "c"), ("b", "c")])
def test_wildcard_predicate_alias_rewrites_claims_as_their_domain_resolves(store, legal_alias):
    claims = {}
    store.add_predicate_alias("legal", *legal_alias)
    for domain in ("legal", "scientific", None):
        sid = store.add_source(f"{domain}.txt", f"text {domain}")
        if domain:
            store.set_source_metadata(sid, domain, {})
        claims[domain] = store.add_claim(sid, "pack", "a", "text", 0, 4, 0.8)
    assert store.add_predicate_alias("*", "a", "b")["claims_rewritten"] == 3
    assert {d: store.get_claim(c)["predicate"] for d, c in claims.items()} == {
        "legal": "c", "scientific": "b", None: "b"}


def test_redisposing_replicate_never_compounds_confidence(store):
    sid = store.add_source("a.txt", "capacity is 90 percent; capacity is ninety percent")
    a = _claim(store, sid, "90 percent")
    b = _claim(store, sid, "ninety percent")
    ct = store.add_contradiction(a, b)
    dispose(store, ct, "replicate")
    dispose(store, ct, "replicate")
    assert store.get_claim(a)["confidence"] == pytest.approx(0.85)
    dispose(store, ct, "dispute")
    assert store.get_claim(a)["confidence"] == pytest.approx(0.8)
    assert store.check_invariants() == []


def test_validate_does_not_revive_superseded_or_invalidated_concepts(store):
    from citefall.concepts import invalidate_concept

    sid = store.add_source("a.txt", "cells degrade slowly; packs degrade fast")
    a = _claim(store, sid, "cells degrade slowly")
    old = store.add_concept("battery", "old", "summary", 0.7, [(a, "premise")])
    new = store.add_concept("battery", "new", "summary", 0.7, [(a, "premise")])
    store.update_concept_status(old, "superseded", superseded_by=new)
    validate_concept(store, _VerdictLLM("GROUNDED"), old)
    row = store.get_concept(old)
    assert row["status"] == "superseded" and row["superseded_by"] == new

    invalidate_concept(store, new, "wrong scope")
    validate_concept(store, _VerdictLLM("GROUNDED"), new)
    row = store.get_concept(new)
    assert row["status"] == "invalidated"

    fresh = store.add_concept("battery", "fresh", "summary", 0.7, [(a, "premise")])
    validate_concept(store, _VerdictLLM("GROUNDED"), fresh)
    assert store.get_concept(fresh)["status"] == "active"


def test_invalidate_records_reason(store):
    from citefall.concepts import invalidate_concept

    sid = store.add_source("a.txt", "cells degrade slowly")
    a = _claim(store, sid, "cells degrade slowly")
    c = store.add_concept("battery", "s", "summary", 0.7, [(a, "premise")])
    invalidate_concept(store, c, "wrong scope")
    assert store.get_concept(c)["validation_reason"] == "wrong scope"


def test_resolve_by_recency_leaves_pairs_with_inactive_members_open(store):
    from citefall.lint import resolve_by_recency

    old = store.add_source("old.txt", "retention is 30 days")
    new = _scientific_source(store, "new.txt", "retention is 90 days")
    o = _claim(store, old, "30 days")
    n = _claim(store, new, "90 days")
    ct = store.add_contradiction(o, n)
    authority.retract_source(store, new, "fabricated")

    assert resolve_by_recency(store) == 0
    row = store.conn.execute("SELECT * FROM contradictions WHERE id = ?", (ct,)).fetchone()
    assert row["status"] == "open" and row["resolved_to"] is None
    assert store.get_claim(o)["status"] == "active"
    assert store.check_invariants() == []


def test_unretract_keeps_claims_dropped_by_retracted_disposition(store):
    sid = _scientific_source(store, "a.txt", "capacity is 90 percent; capacity is 47 percent")
    good = _claim(store, sid, "90 percent")
    bad = _claim(store, sid, "47 percent")
    ct = store.add_contradiction(good, bad)
    dispose(store, ct, "retracted", keep=good, drop=bad)

    assert authority.unretract_source(store, sid, "oops")["error"] == "not_retracted"
    assert store.get_claim(bad)["status"] == "retracted"

    authority.retract_source(store, sid, "fabricated")
    authority.unretract_source(store, sid, "restored")
    assert store.get_claim(good)["status"] == "active"
    assert store.get_claim(bad)["status"] == "retracted"
    assert store.check_invariants() == []


def test_set_metadata_cannot_change_retraction_state(store):
    sid = _scientific_source(store, "a.txt", "capacity is 90 percent")
    cid = _claim(store, sid, "90 percent")

    out = authority.set_metadata(store, sid, "scientific",
                                 {"peer_reviewed": True, "retracted": True})
    assert out["error"] == "retraction_state_change"
    assert store.get_claim(cid)["status"] == "active"

    authority.retract_source(store, sid, "fabricated")
    out = authority.set_metadata(store, sid, "scientific", {"peer_reviewed": False})
    assert "error" not in out
    meta = store.get_source_metadata(sid)["metadata"]
    assert meta["retracted"] is True and meta["peer_reviewed"] is False
    out = authority.set_metadata(store, sid, "scientific", {"retracted": False})
    assert out["error"] == "retraction_state_change"


def test_retract_source_is_atomic(store, monkeypatch):
    sid = _scientific_source(store, "a.txt", "capacity is 90 percent")
    cid = _claim(store, sid, "90 percent")

    def boom(cx, source_id):
        raise RuntimeError("cascade failed")

    monkeypatch.setattr(store, "_retract_source_claims_tx", boom)
    with pytest.raises(RuntimeError):
        authority.retract_source(store, sid, "fabricated")
    assert not authority.is_retracted(store.get_source_metadata(sid))
    assert store.get_claim(cid)["status"] == "active"


def test_replace_source_refuses_duplicate_before_removing(store):
    sid = store.add_source("a.txt", "capacity is 90 percent")
    cid = _claim(store, sid, "90 percent")
    store.add_source("b.txt", "capacity is 47 percent")
    with pytest.raises(ValueError):
        store.replace_source("a.txt", "capacity is 47 percent")
    assert store.get_claim(cid)["status"] == "active"

    out = store.replace_source("a.txt", "capacity is 90 percent")
    assert out["status"] == "unchanged" and out["source_id"] == sid
    out = store.replace_source("a.txt", "capacity is 80 percent")
    assert out["status"] == "replaced" and out["old_source_ids"] == [sid]
    assert store.get_claim(cid) is None
    assert store.check_invariants() == []


def test_undo_refuses_to_restore_an_alias_into_a_cycle(store):
    # battery->pack, overwritten to battery->cell, then pack->battery. Undoing
    # the overwrite would restore battery->pack: a cycle. Found by the
    # thorough property profile.
    sid = store.add_source("a.txt", "doc: retains retains retains.")
    store.add_alias("battery", "pack")
    store.add_claim(sid, "battery", "has", "o", 1, 2, 0.8)
    store.add_alias("battery", "cell", force=True)
    store.add_alias("pack", "battery")
    r = store.undo_alias("battery")
    assert r == {"undone": False, "note": "would-create-cycle", "alias_from": "battery",
                 "restore_to": "pack"}
    c = store.add_claim(sid, "battery", "has", "o", 2, 3, 0.8)
    assert store.get_claim(c)["subject"] == "cell"
    assert store.check_invariants() == []
