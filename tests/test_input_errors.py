"""Bad input gets an error, never a crash or a half-done write."""
from __future__ import annotations

import json

import pytest

from builders import add_claim as _claim
from citefall import authority
from citefall.cli import main
from citefall.errors import InvalidConfidence


# ---------- crashes ----------

@pytest.mark.parametrize("command", [("compose", "--query", "battery"),
                                     ("counter-evidence", "--claim-ids", "1")])
@pytest.mark.parametrize("context,code", [
    ("[]", "invalid_context"), ("{", "invalid_context"),
    ('{"jurisdiction": 5}', "invalid_context"),
    ('{"date": "soon"}', "invalid_context_date"), ('{"date": [1]}', "invalid_context_date")])
def test_a_bad_context_is_an_error(store, cli, command, context, code):
    _claim(store, "90 percent")
    exit_code, error = cli(*command, "--context", context)
    assert (exit_code, error["code"]) == (1, code)


def test_ask_refuses_a_bad_context(db, tmp_path, capsys):
    fixtures = tmp_path / "f.json"
    fixtures.write_text("[]")
    assert main(["--db", str(db), "--mock-llm", str(fixtures), "ask", "q",
                 "--context", "[]"]) == 2
    assert "JSON object" in capsys.readouterr().err


def test_counter_evidence_takes_an_iso_date(store, cli):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    store.add_contradiction(a, b)
    store.set_source_metadata(2, "legal", {"expires_at": 0})
    context = ("--context", '{"date": "2026-01-01"}')
    assert cli("counter-evidence", "--claim-ids", a)[1]["counter_evidence"] != []
    assert cli("counter-evidence", "--claim-ids", a, *context)[1]["counter_evidence"] == []


def test_mistyped_metadata_does_not_break_readers(store, cli):
    a, b = _claim(store, "battery at 90 percent"), _claim(store, "battery at 47 percent")
    store.add_contradiction(a, b)
    for sid, bad in ((1, "high"), (2, "low")):
        code, data = cli("source-authority-set", sid, "--domain", "legal", "--metadata", json.dumps(
            {"jurisdiction": 39, "effective_at": "someday", "expires_at": [], "issued_at": "x",
             "authority_level": bad, "specificity": {}, "authority_type": ["statute"]}))
        assert code == 0 and len(data["validation_errors"]) == 7
    context = json.dumps({"jurisdiction": "IT", "date": "2026-01-01"})
    data = cli("compose", "--query", "battery", "--context", context)[1]
    assert len(data["retrieved_claims"]) == 2
    assert cli("source-authority-get", 1)[1]["authority_rank"] == [0, 0, 0]
    assert cli("report-json")[0] == 0
    from citefall.lint import resolve_by_source_date
    assert [s["reason"] for s in resolve_by_source_date(store)["skipped"]] == ["unranked"]


def test_an_iso_expiry_date_still_expires_the_source(store):
    meta = {"domain": "legal", "metadata": {"expires_at": "2020-01-01"}}
    assert not authority.is_effective_at(meta, 1767225600)  # 2026-01-01
    assert authority.is_effective_at(meta, 1546300800)      # 2019-01-01


def test_a_support_listed_twice_is_an_error(store, cli):
    c = _claim(store, "90 percent")
    code, error = cli("concept-add", "--subject", "battery", "--statement", "s", "--support",
                      f"{c}:premise,{c}:corroborating", "--skip-validation")
    assert (code, error["code"]) == (1, "invalid_support")
    assert error["details"]["repeated_claim_ids"] == [c]


@pytest.mark.parametrize("command", [
    ("view-cache", "q", "x [claim:1]", "--claim-ids", "x"),
    ("counter-evidence", "--claim-ids", "x")])
def test_claim_ids_that_are_not_numbers_are_an_error(cli, command):
    code, error = cli(*command)
    assert (code, error["code"]) == (1, "invalid_claim_ids")


def test_stats_reports_a_locale_conflict(store, db, cli, capsys):
    assert main(["--db", str(db), "stats", "--locale", "it"]) == 2
    assert "store locale is 'en'" in capsys.readouterr().err
    assert cli("--locale", "it", "stats-json")[1]["code"] == "invalid_locale"


@pytest.mark.parametrize("content", [None, "{", "{}", "[1]"])
def test_bad_llm_fixtures_are_an_error(cli, db, tmp_path, capsys, content):
    f = tmp_path / "f.json"
    if content is not None:
        f.write_text(content)
    code, error = cli("--mock-llm", f, "contradiction-scan")
    assert (code, error["code"]) == (1, "invalid_fixtures")
    assert main(["--db", str(db), "--mock-llm", str(f), "lint"]) == 2
    assert str(f) in capsys.readouterr().err


# ---------- minor ----------

def test_concept_add_without_a_key_leaves_no_draft(store, cli, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ALEPH_LLM_FIXTURES", raising=False)
    c = _claim(store, "90 percent")
    code, error = cli("concept-add", "--subject", "battery", "--statement", "s",
                      "--support", f"{c}:premise")
    assert (code, error["code"]) == (2, "missing_api_key")
    assert store.list_concepts() == []


@pytest.mark.parametrize("value", ["95", "-0.1", "nan"])
def test_confidence_is_between_0_and_1(store, cli, value):
    a, b = _claim(store, "90 percent"), _claim(store, "47 percent")
    for command in (
        ("claim-add", "--source-id", 1, "--subject", "s", "--predicate", "p", "--object", "o",
         "--span", "90 percent"),
        ("concept-add", "--subject", "s", "--statement", "s", "--support", f"{a}:premise",
         "--skip-validation"),
        ("claim-condition-add", "--claim", a, "--condition", b, "--kind", "scope"),
    ):
        code, error = cli(*command, f"--confidence={value}")
        assert (code, error["code"]) == (1, "invalid_confidence"), command
    assert store.stats()["claims_active"] == 2 and store.list_concepts() == []
    with pytest.raises(InvalidConfidence):
        store.add_claim(1, "s", "p", "o", 0, 5, float(value))
