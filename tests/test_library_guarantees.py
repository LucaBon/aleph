"""Guarantees that hold for any caller of ``Store``, not only the CLI."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

import citefall
from citefall import authority
from citefall.cli import main
from citefall.db import Store
from citefall.errors import (
    CitefallError, DuplicateContent, InactiveCitation, InvalidSpan,
    MissingDependency, RetractionRefused, SourceNotFound, UncitableConcept,
)

TEXT = "Data are kept for 30 days. Backups are kept for 90 days."


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.db") as s:
        yield s


def _claim(store, sid, quote):
    start = store.get_source(sid)["content"].index(quote)
    return store.add_claim(sid, "data", "are", quote, start, start + len(quote), 0.9)


# ---------- spans ----------

@pytest.mark.parametrize("start,end", [
    (-1, 5),          # what str.find returns for a quote that isn't there
    (0, len(TEXT) + 1),
    (900, 950),
    (5, 5),
    (8, 4),
    (4, 5),           # a lone space
])
def test_add_claim_refuses_a_span_that_selects_no_text(store, start, end):
    sid = store.add_source("p.md", TEXT)
    with pytest.raises(InvalidSpan) as e:
        store.add_claim(sid, "data", "are", "kept", start, end, 0.9)
    assert (e.value.source_id, e.value.start, e.value.end) == (sid, start, end)
    assert store.stats()["claims_active"] == 0


def test_add_claim_refuses_an_unknown_source(store):
    with pytest.raises(SourceNotFound):
        store.add_claim(9, "data", "are", "kept", 0, 4, 0.9)


def test_claim_add_refuses_an_empty_span(tmp_path, capsys):
    db, src = tmp_path / "c.db", tmp_path / "p.md"
    src.write_text(TEXT, encoding="utf-8")
    main(["--db", str(db), "source-add", str(src)])
    capsys.readouterr()
    assert main(["--db", str(db), "claim-add", "--source-id", "1", "--subject", "s",
                 "--predicate", "p", "--object", "o", "--span", ""]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "span_not_in_source"


def test_invariant_check_reports_bad_spans_from_older_stores(store):
    sid = store.add_source("p.md", TEXT)
    good, bad = _claim(store, sid, "Data are kept"), _claim(store, sid, "Backups")
    assert store.check_invariants() == []
    store.conn.execute("UPDATE claims SET span_start = -1, span_end = 5 WHERE id = ?", (bad,))
    store.conn.commit()
    assert [(v["kind"], v["claim_id"]) for v in store.check_invariants()] == [
        ("claim_span_not_in_source", bad)]
    # reported, not repaired
    assert store.get_claim(bad)["span_start"] == -1


# ---------- views ----------

def test_a_view_falls_with_a_claim_it_cites_but_did_not_declare(store):
    a, b = store.add_source("a.md", TEXT), store.add_source("b.md", "Logs are kept.")
    ca, cb = _claim(store, a, "Data are kept"), _claim(store, b, "Logs are kept")
    store.cache_view("q", f"Data are kept [claim:{ca}].", [cb])
    assert json.loads(store.get_cached_view("q")["claim_ids"]) == [ca, cb]
    store.retract_source(a, "wrong")
    assert store.get_cached_view("q") is None


def test_an_undeclared_inactive_citation_is_refused(store):
    a = store.add_source("a.md", TEXT)
    ca = _claim(store, a, "Data are kept")
    with pytest.raises(InactiveCitation) as e:
        store.cache_view("q", f"X [claim:{ca}]. Y [claim:77].", [ca])
    assert e.value.claim_ids == [77]
    with pytest.raises(UncitableConcept) as e:
        store.cache_view("q", f"X [claim:{ca}]. Y [concept:5].", [ca])
    assert e.value.concept_ids == [5]


def test_a_new_claim_leaves_other_views_alone(store):
    a = store.add_source("a.md", TEXT)
    ca = _claim(store, a, "Data are kept")
    store.cache_view("q", f"Data are kept [claim:{ca}].", [ca])
    _claim(store, a, "Backups")
    assert store.get_cached_view("q") is not None


# ---------- retraction ----------

@pytest.mark.parametrize("domain", [None, "legal", "policy", "corporate", "generic"])
def test_any_source_can_be_retracted_and_restored(store, domain):
    sid = store.add_source("p.md", TEXT)
    if domain:
        assert "error" not in authority.set_metadata(store, sid, domain, {"version": "2"})
    cid = _claim(store, sid, "Data are kept")
    assert store.retract_source(sid, "withdrawn") == 1
    meta = store.get_source_metadata(sid)
    assert authority.is_retracted(meta)
    assert meta["metadata"]["retraction_reason"] == "withdrawn"
    assert store.get_claim(cid)["status"] == "retracted"
    authority.unretract_source(store, sid, "reinstated")
    assert store.get_claim(cid)["status"] == "active"
    assert store.check_invariants() == []


def test_metadata_cannot_flip_retraction_on_any_domain(store):
    sid = store.add_source("p.md", TEXT)
    assert authority.set_metadata(store, sid, "policy", {"retracted": True})[
        "error"] == "retraction_state_change"
    store.retract_source(sid, "withdrawn")
    # moving a retracted source to another domain keeps it retracted
    assert "error" not in authority.set_metadata(store, sid, "policy", {"version": "2"})
    assert authority.is_retracted(store.get_source_metadata(sid))


@pytest.mark.parametrize("reason", ["", "  ", None])
def test_retraction_needs_a_reason(store, reason):
    sid = store.add_source("p.md", TEXT)
    cid = _claim(store, sid, "Data are kept")
    with pytest.raises(RetractionRefused) as e:
        store.retract_source(sid, reason)
    assert e.value.code == "missing_reason"
    assert store.get_claim(cid)["status"] == "active"


def test_retracting_an_unknown_source(store):
    with pytest.raises(SourceNotFound):
        store.retract_source(9, "x")


# ---------- errors, dependencies, import ----------

def test_a_refused_store_is_closed(tmp_path):
    db = tmp_path / "it.db"
    Store(db, locale="it").close()
    with pytest.raises(ValueError):
        Store(db, locale="en")
    db.unlink()  # fails on Windows while a connection is open


def test_replace_source_names_the_duplicate(store):
    sid = store.add_source("a.md", TEXT)
    with pytest.raises(DuplicateContent) as e:
        store.replace_source("b.md", TEXT)
    assert e.value.existing_source_id == sid


def test_errors_stay_catchable_as_before():
    for err in (InvalidSpan, SourceNotFound, DuplicateContent, InactiveCitation,
                UncitableConcept, RetractionRefused):
        assert issubclass(err, CitefallError) and issubclass(err, ValueError)
        assert getattr(citefall, err.__name__) is err


def test_llm_without_anthropic_says_what_to_install(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(MissingDependency, match="pip install anthropic"):
        citefall.LLM()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("ALEPH_LLM_FIXTURES", raising=False)
    db = str(tmp_path / "m.db")
    assert main(["--db", db, "contradiction-scan"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "missing_dependency"
    assert main(["--db", db, "ask", "q"]) == 2
    assert "pip install anthropic" in capsys.readouterr().err


def test_import_has_no_side_effects():
    code = ("import sys, logging, citefall; lg = logging.getLogger('citefall'); "
            "assert 'anthropic' not in sys.modules; assert lg.propagate; "
            "assert [type(h) for h in lg.handlers] == [logging.NullHandler]")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_piped_output_is_utf8(tmp_path):
    src = tmp_path / "arrow.txt"
    src.write_text("A → B", encoding="utf-8")
    env_cmd = [sys.executable, "-X", "utf8=0", "-m", "citefall.cli", "--db", str(tmp_path / "u.db")]
    for args in (["source-add", str(src)], ["source-get", "1"]):
        out = subprocess.run(env_cmd + args, capture_output=True, check=True).stdout
    assert json.loads(out.decode("utf-8"))["data"]["content"] == "A → B"
