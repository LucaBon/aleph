"""Regressions for failures that broke a guarantee without saying so: an
answer nobody checked, an ingest that lost claims, a cache that outlived what
it rested on, a claim active when it shouldn't be."""
from __future__ import annotations

import json

import pytest

from citefall import authority, conditions
from citefall.citations import parse_citations
from citefall.cli import main
from citefall.contradictions import dispose
from citefall.db import Store, view_cache_key
from citefall.errors import SourceRetracted, SupersedeRefused
from citefall.ingest import ingest_file
from citefall.query import _cache_view, query
from citefall.verifier import LayeredVerifier

SPAN = "Packs retain 90% capacity."
Q = "pack capacity"


class AskLLM:
    """Writes ``answer`` and returns ``verdict`` for every check."""

    model = "fake"

    def __init__(self, answer, verdict="GROUNDED"):
        self.answer, self.verdict = answer, verdict
        self.syntheses = self.checks = 0

    def complete(self, system, user, max_tokens=2048):
        self.syntheses += 1
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        self.checks += 1
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return {"verdict": self.verdict, "reason": "r"}


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.db") as s:
        yield s


@pytest.fixture
def claim(store):
    return _claim(store, SPAN)


def _claim(store, text, path=None):
    sid = store.add_source(path or f"{text}.txt", text)
    return store.add_claim(sid, "pack", "retains", text, 0, len(text), 0.9)


def _concept(store, claim_id):
    cid = store.add_concept("pack", "packs retain capacity", "summary", 0.9,
                            [(claim_id, "premise")])
    store.update_concept_status(cid, "active")
    return cid


def _cli(capsys, store, *argv):
    capsys.readouterr()
    code = main(["--db", store.conn.execute("PRAGMA database_list").fetchone()["file"], *map(str, argv)])
    return code, json.loads(capsys.readouterr().out)


# ---------- 1. mixed and repeated citations ----------

@pytest.mark.parametrize("text,refs", [
    ("[claim:7]", [("claim", 7)]),
    ("[claim:1, 2]", [("claim", 1), ("claim", 2)]),
    ("[claim:7,concept:3]", [("claim", 7), ("concept", 3)]),
    ("[claim:1, claim:2]", [("claim", 1), ("claim", 2)]),
    ("[concept:3; claim:1,2]", [("concept", 3), ("claim", 1), ("claim", 2)]),
    ("[claim:x] [note:1] [1]", []),
])
def test_every_citation_form_the_prompt_asks_for_is_read(text, refs):
    assert parse_citations(text) == refs


@pytest.mark.parametrize("after_the_stop", [False, True])
def test_a_mixed_citation_is_verified_and_dies_with_its_source(store, claim, after_the_stop):
    concept = _concept(store, claim)
    cite = f"[claim:{claim},concept:{concept}]"
    answer = f"Packs retain 90%. {cite}" if after_the_stop else f"Packs retain 90% {cite}."
    llm = AskLLM(answer)
    result = query(store, llm, Q)
    assert llm.checks == 2
    assert (result.claim_ids_used, result.concept_ids_used) == ([claim], [concept])
    assert store.get_cached_view(Q) is not None

    store.retract_source(1, "fabricated")
    assert store.get_cached_view(Q) is None


def test_ask_flags_an_ungrounded_mixed_citation(store, claim):
    llm = AskLLM(f"Packs retain 999% [claim:{claim}, claim:{claim}].", "UNGROUNDED")
    assert "[UNGROUNDED]" in query(store, llm, Q).answer


def test_layered_verifier_does_not_read_citation_ids_as_facts(store, claim):
    checked = LayeredVerifier().verify(f"{SPAN[:-1]} [claim:{claim},concept:3].", SPAN)
    assert checked.verdict == "SUPPORTED"


def test_a_view_cached_with_unread_citations_is_reported_and_not_served(store, claim):
    # what earlier versions stored: prose citing a claim, empty index
    _cache_view(store, view_cache_key(Q), Q, "placeholder", [claim], [])
    store.conn.execute("UPDATE view_cache SET response = ?, claim_ids = '[]'",
                       (f"Old [claim:{claim}, claim:{claim}].",))
    store.conn.commit()
    assert store.check_invariants() != []
    llm = AskLLM(f"New [claim:{claim}].")
    assert "New" in query(store, llm, Q).answer
    assert store.check_invariants() == []


# ---------- 2. failed ingest ----------

class ExtractLLM:
    """Extracts the marker sentence of each chunk; fails on ``bad`` markers."""

    model = "fake"
    MARKERS = ("Alpha is 1.", "Omega is 2.")

    def __init__(self, *bad, not_a_list=False):
        self.bad, self.not_a_list = bad, not_a_list
        self.calls = 0

    def complete_json(self, system, user, max_tokens=4096):
        self.calls += 1
        for m in self.MARKERS:
            if m in user:
                if m in self.bad:
                    if self.not_a_list:
                        return {"oops": 1}
                    raise RuntimeError("429")
                return [{"subject": m.split()[0], "predicate": "is", "object": m[-2],
                         "span": m, "confidence": 0.9}]
        return []


@pytest.fixture
def long_file(tmp_path):
    p = tmp_path / "long.txt"
    filler = "\n\n".join(["Nothing to see in this paragraph." * 10] * 60)
    p.write_text(f"Alpha is 1.\n\n{filler}\n\nOmega is 2.", encoding="utf-8")
    return p


def _spans(store):
    return sorted(store.get_span_text(r["id"]) for r in store.conn.execute(
        "SELECT id FROM claims WHERE status = 'active'"))


def test_a_failed_ingest_says_so_and_can_be_retried(store, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1.", encoding="utf-8")
    first = ingest_file(store, ExtractLLM("Alpha is 1."), p)
    assert (first["status"], first["chunks_failed"], first["claims_added"]) == ("failed", 1, 0)
    assert "429" in first["errors"][0]

    second = ingest_file(store, ExtractLLM(), p)
    assert (second["status"], second["resumed"]) == ("ingested", True)
    assert second["source_id"] == first["source_id"]
    assert _spans(store) == ["Alpha is 1."]
    assert ingest_file(store, ExtractLLM(), p)["reason"] == "already ingested"


@pytest.mark.parametrize("not_a_list", [False, True])
def test_only_the_failed_chunks_are_retried(store, long_file, not_a_list):
    first = ingest_file(store, ExtractLLM("Omega is 2.", not_a_list=not_a_list), long_file)
    assert (first["status"], first["chunks_failed"]) == ("partial", 1)
    assert first["chunks"] > 1 and _spans(store) == ["Alpha is 1."]

    retry = ExtractLLM()
    second = ingest_file(store, retry, long_file)
    assert (second["status"], retry.calls) == ("ingested", 1)
    assert _spans(store) == ["Alpha is 1.", "Omega is 2."]


def test_resuming_an_interrupted_chunk_adds_no_duplicates(store, tmp_path, monkeypatch):
    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1.", encoding="utf-8")

    def killed(*a):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(store, "finish_chunk", killed)
        with pytest.raises(KeyboardInterrupt):
            ingest_file(store, ExtractLLM(), p)
    assert _spans(store) == ["Alpha is 1."]
    result = ingest_file(store, ExtractLLM(), p)
    assert (result["status"], result["claims_added"]) == ("ingested", 0)
    assert _spans(store) == ["Alpha is 1."]


def test_a_failed_conditions_pass_stores_no_unconditioned_claims(store, tmp_path, monkeypatch):
    from citefall import ingest

    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1. Only in the lab.", encoding="utf-8")

    def fails(*a):
        raise RuntimeError("429")

    with monkeypatch.context() as m:
        m.setattr(ingest, "_extract_scope_claims", fails)
        first = ingest_file(store, ExtractLLM(), p, extract_conditions=True)
    assert (first["status"], first["claims_added"]) == ("failed", 0)

    def scope(store, llm, source_id, text):
        i = text.index("Only")
        return [(store.add_claim(source_id, "test", "in", "lab", i, len(text), 0.9), "scope")]

    # the pre-pass result survives a failed chunk, and isn't extracted twice
    with monkeypatch.context() as m:
        m.setattr(ingest, "_extract_scope_claims", scope)
        assert ingest_file(store, ExtractLLM("Alpha is 1."), p,
                           extract_conditions=True)["status"] == "failed"
    assert ingest_file(store, ExtractLLM(), p)["status"] == "ingested"
    alpha = store.conn.execute("SELECT id FROM claims WHERE span_start = 0").fetchone()["id"]
    assert [c["kind"] for c in store.get_claim_conditions(alpha)] == ["scope"]
    assert store.stats()["claims_active"] == 2


def test_removing_a_failed_source_forgets_its_pending_chunks(store, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1.", encoding="utf-8")
    sid = ingest_file(store, ExtractLLM("Alpha is 1."), p)["source_id"]
    store.remove_source(sid)
    assert store.pending_chunks(sid) == []


def test_the_cli_reports_a_failed_ingest(store, tmp_path, monkeypatch, capsys):
    from citefall import cli

    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1.", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setattr(cli, "_llm", lambda args: ExtractLLM("Alpha is 1."))
    assert main(["--db", store.conn.execute("PRAGMA database_list").fetchone()["file"], "ingest", str(p)]) == 1
    assert "FAILED: 1 of 1 chunks" in capsys.readouterr().out


# ---------- 3. verifier errors ----------

def test_a_verifier_error_is_not_cached(store, claim):
    answer = f"Packs retain 90% [claim:{claim}]."
    assert "[ERROR]" in query(store, AskLLM(answer, RuntimeError("429")), Q).answer
    assert store.get_cached_view(Q) is None

    retry = query(store, AskLLM(answer), Q)
    assert "[ERROR]" not in retry.answer
    assert store.get_cached_view(Q) is not None


def test_a_verifier_error_cached_by_an_earlier_version_is_not_served(store, claim):
    answer = f"Packs retain 90% [claim:{claim}]."
    failed = query(store, AskLLM(answer, RuntimeError("429")), Q).answer
    _cache_view(store, view_cache_key(Q), Q, failed, [claim], [])
    llm = AskLLM(answer)
    assert "[ERROR]" not in query(store, llm, Q).answer
    assert llm.syntheses == 1


def test_a_real_flag_is_still_cached(store, claim):
    llm = AskLLM(f"Packs retain 95% [claim:{claim}].", "UNGROUNDED")
    query(store, llm, Q)
    assert "[UNGROUNDED]" in query(store, llm, Q).answer
    assert llm.syntheses == 1


# ---------- 4. metadata and conditions ----------

def _ask_as_of(store, claim, date):
    return query(store, AskLLM(f"Packs retain 90% [claim:{claim}]."), Q,
                 context={"date": date})


def test_an_expired_source_leaves_the_cached_answer(store, claim):
    meta = {"jurisdiction": "IT", "authority_level": 1}
    store.set_source_metadata(1, "legal", meta)
    assert _ask_as_of(store, claim, "2025-01-01").claim_ids_used == [claim]
    store.set_source_metadata(1, "legal", {**meta, "expires_at": "2020-01-01"})
    assert _ask_as_of(store, claim, "2025-01-01").claim_ids_used == []


def test_rewriting_the_same_metadata_or_condition_keeps_views(store, claim):
    cond = _claim(store, "Only in the lab.")
    store.set_source_metadata(1, "generic", {"a": 1})
    store.add_claim_condition(claim, cond, "scope", True, 0.9)
    store.cache_view(Q, f"90% [claim:{claim}]", [claim])
    store.set_source_metadata(1, "generic", {"a": 1})
    store.add_claim_condition(claim, cond, "scope", True, 0.9)
    assert store.get_cached_view(Q) is not None


def test_changing_conditions_drops_views_citing_the_claim(store, claim):
    cond = _claim(store, "Only in the lab.")
    for change in (
        lambda: store.add_claim_condition(claim, cond, "scope", True, 0.9),
        lambda: store.add_claim_condition(claim, cond, "sample", True, 0.9),
        lambda: conditions.unlink_condition(store, claim, cond),
    ):
        store.cache_view(Q, f"90% [claim:{claim}]", [claim])
        change()
        assert store.get_cached_view(Q) is None


def test_source_authority_set_also_drops_views_that_left_the_source_out(store, claim, capsys):
    other = _claim(store, "Packs weigh 480 kg.")
    store.cache_view(Q, f"480 kg [claim:{other}]", [other])
    argv = ("source-authority-set", 1, "--domain", "generic",
            "--metadata", '{"note": "x"}')
    code, out = _cli(capsys, store, *argv)
    assert code == 0, out
    assert store.get_cached_view(Q) is None


# ---------- 5. claims on a retracted source ----------

def test_a_retracted_source_takes_no_new_claims(store, claim, capsys):
    store.retract_source(1, "fabricated")
    with pytest.raises(SourceRetracted):
        store.add_claim(1, "pack", "has", "Packs", 0, 5, 0.9)
    code, out = _cli(capsys, store, "claim-add", "--source-id", 1, "--subject", "s",
                     "--predicate", "p", "--object", "o", "--span", "Packs")
    assert (code, out["error"]["code"]) == (1, "source_retracted")
    assert store.stats()["claims_active"] == 0

    authority.unretract_source(store, 1, "mistake")
    assert store.add_claim(1, "pack", "has", "Packs", 0, 5, 0.9)


def test_ingest_does_not_resume_a_retracted_source(store, tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("Alpha is 1.", encoding="utf-8")
    sid = ingest_file(store, ExtractLLM("Alpha is 1."), p)["source_id"]
    store.retract_source(sid, "fabricated")
    assert ingest_file(store, ExtractLLM(), p)["reason"] == "source is retracted"


def test_invariant_check_reports_active_claims_of_a_retracted_source(store, claim):
    store.retract_source(1, "fabricated")
    assert store.check_invariants() == []
    store.conn.execute("UPDATE claims SET status = 'active'")
    store.conn.commit()
    assert {"kind": "active_claim_in_retracted_source", "claim_id": claim,
            "source_id": 1} in store.check_invariants()


# ---------- 6. supersede ----------

def test_supersede_refuses_what_would_not_take_effect(store, claim, capsys):
    gone = _claim(store, "Packs retain 47% capacity.")
    store.retract_source(2, "fabricated")
    for old, new, code in [
        (claim, claim, "supersede_self"),
        (claim, gone, "successor_inactive"),
        (gone, claim, "superseded_claim_retracted"),
        (claim, 99, "claim_not_found"),
    ]:
        with pytest.raises(SupersedeRefused) as e:
            store.supersede_claim(old, new)
        assert e.value.code == code
        assert store.get_claim(claim)["status"] == "active"
        if new != 99:
            exit_code, out = _cli(capsys, store, "claim-supersede", old, new)
            assert (exit_code, out["error"]["code"]) == (1, code)


def test_a_claim_dropped_as_retracted_stays_out(store, claim):
    wrong = _claim(store, "Packs retain 47% capacity.")
    later = _claim(store, "Packs retain 88% capacity.")
    ct = store.add_contradiction(claim, wrong)
    dispose(store, ct, "retracted", drop=wrong)
    with pytest.raises(SupersedeRefused):
        store.supersede_claim(wrong, later)
    store.remove_source(3)
    assert store.get_claim(wrong)["status"] == "retracted"


@pytest.mark.parametrize("disposition", ["supersede", "retracted"])
def test_dispose_refuses_to_keep_and_drop_the_same_claim(store, claim, disposition):
    ct = store.add_contradiction(claim, _claim(store, "Packs retain 47% capacity."))
    with pytest.raises(ValueError, match="keep_and_drop_must_differ"):
        dispose(store, ct, disposition, keep=claim, drop=claim)
    assert store.get_claim(claim)["status"] == "active"


def test_resolving_a_disputed_contradiction_by_dropping_a_claim_sticks(store, claim, capsys):
    wrong = _claim(store, "Packs retain 47% capacity.")
    ct = store.add_contradiction(claim, wrong)
    dispose(store, ct, "dispute")
    code, out = _cli(capsys, store, "contradiction-resolve", ct, "--keep", claim, "--drop", wrong)
    assert code == 0, out
    row = store.conn.execute("SELECT * FROM contradictions WHERE id = ?", (ct,)).fetchone()
    assert (row["status"], row["resolved_to"]) == ("resolved", claim)
    assert store.get_claim(wrong)["status"] == "superseded"
    assert store.check_invariants() == []
