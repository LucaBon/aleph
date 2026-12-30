"""view-cache checks agent-written answers before storing them, and view-get
and ask never pass an unchecked one off as verified."""
from __future__ import annotations

import json

import pytest

from citefall.cli import main
from citefall.db import Store
from citefall.query import query
from citefall.views import split_view

SPAN = "Model S packs retain about 90% of their original capacity."
OTHER = "The warranty covers 8 years."
Q = "how do packs age?"


@pytest.fixture
def aleph(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ALEPH_ENTAILER", raising=False)
    db = str(tmp_path / "a.db")

    def run(*args):
        capsys.readouterr()
        rc = main(["--db", db, *map(str, args)])
        env = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert (rc == 0) == env["ok"], env
        return env["data"] if env["ok"] else env["error"]

    src = tmp_path / "s.txt"
    src.write_text(f"{SPAN} {OTHER}", encoding="utf-8")
    sid = run("source-add", src)["source_id"]
    for obj, span in (("about 90% capacity", SPAN), ("8 years", OTHER)):
        run("claim-add", "--source-id", sid, "--subject", "pack",
            "--predicate", "has", "--object", obj, "--span", span)
    run.db = db
    return run


INVENTED = "Packs also power robots [claim:1]."


def test_unconfirmed_view_is_stored_as_unverified(aleph):
    # The case that motivated the check: a real citation on an invented fact.
    d = aleph("view-cache", Q, INVENTED)
    assert d["verification"]["status"] == "unverified"
    assert d["verification"]["attested_by"] is None
    assert "--attested-by" in d["next_step"]
    v = aleph("view-get", Q)
    assert v["verification"]["status"] == "unverified"
    assert v["verification"]["sentences"][0]["verdict"] == "UNCERTAIN"
    assert "unverified" in v["note"]


def test_blank_attestor_leaves_the_view_unverified(aleph):
    d = aleph("view-cache", Q, INVENTED, "--attested-by", "  ")
    assert d["verification"]["status"] == "unverified"


def test_rejected_sentence_is_refused_not_stored_as_unverified(aleph):
    for flags in ([], ["--allow-flagged"]):
        e = aleph("view-cache", Q, "Packs retain 95% of capacity [claim:1].", *flags)
        assert e["code"] == "view_sentence_unsupported"
    assert aleph("view-get", Q) == {"cached": False}


@pytest.mark.parametrize("text,flags,status", [
    (f"{SPAN[:-1]} [claim:1].", [], "supported"),
    (INVENTED, ["--attested-by", "me"], "attested"),
    ("Packs retain 95% [claim:1].", ["--attested-by", "me", "--allow-flagged"], "flagged"),
])
def test_unverified_view_never_replaces_a_checked_one(aleph, text, flags, status):
    aleph("view-cache", Q, text, *flags)
    e = aleph("view-cache", Q, INVENTED)
    assert e["code"] == "view_already_checked"
    assert aleph("view-get", Q)["verification"]["status"] == status


def test_unverified_view_can_be_replaced_and_falls_with_its_claim(aleph):
    aleph("view-cache", Q, INVENTED)
    aleph("view-cache", Q, "Packs power boats [claim:1].")
    assert "boats" in aleph("view-get", Q)["response"]
    aleph("source-retract", 1, "--reason", "wrong")
    assert aleph("view-get", Q) == {"cached": False}


def test_verbatim_restatement_needs_no_attestor(aleph):
    d = aleph("view-cache", Q, f"{SPAN[:-1]} [claim:1].")
    assert d["verification"]["status"] == "supported"
    # an attestor adds nothing here, so none is credited
    d = aleph("view-cache", Q, f"{SPAN[:-1]} [claim:1].", "--attested-by", "me")
    assert d["verification"]["attested_by"] is None


def test_attested_view_says_who_vouched_for_what(aleph):
    aleph("view-cache", Q, "Packs keep most of their capacity [claim:1].",
          "--attested-by", "agent-x")
    v = aleph("view-get", Q)["verification"]
    assert (v["status"], v["attested_by"]) == ("attested", "agent-x")
    assert v["sentences"][0]["verdict"] == "UNCERTAIN"
    assert v["sentences"][0]["refs"] == ["claim:1"]


def test_attesting_does_not_override_a_rejected_number(aleph):
    args = ("view-cache", Q, "Packs retain 95% of capacity [claim:1].")
    assert aleph(*args, "--attested-by", "me")["code"] == "view_sentence_unsupported"
    # nor is the override anonymous
    assert aleph(*args, "--allow-flagged")["code"] == "view_sentence_unsupported"
    assert aleph("view-get", Q) == {"cached": False}
    aleph(*args, "--allow-flagged", "--attested-by", "me")
    assert aleph("view-get", Q)["verification"]["status"] == "flagged"


def test_uncited_sentence_is_reported(aleph):
    d = aleph("view-cache", Q, f"{SPAN[:-1]} [claim:1].\n- Robots use them too")
    assert d["verification"]["status"] == "unverified"
    assert [s["verdict"] for s in d["verification"]["sentences"]] == ["SUPPORTED", "UNCITED"]
    assert aleph("view-cache", Q, "No citations.", "--claim-ids", "1",
                 "--attested-by", "me")["code"] == "view_has_no_citations"


def test_a_co_cited_fact_does_not_reject_the_sentence(aleph):
    d = aleph("view-cache", Q, "Packs keep 90% and are covered for 8 years "
              "[claim:1][claim:2].", "--attested-by", "me")
    assert d["verification"]["status"] == "attested"


def test_claims_cited_only_in_the_text_still_invalidate_the_view(aleph):
    aleph("view-cache", Q, f"{SPAN[:-1]} [claim:1]. {OTHER[:-1]} [claim:2].",
          "--claim-ids", "1")
    assert aleph("view-get", Q)["claim_ids"] == [1, 2]
    aleph("claim-supersede", 2, 1)
    assert aleph("view-get", Q) == {"cached": False}


def test_unknown_claim_is_refused(aleph):
    e = aleph("view-cache", Q, "Packs last [claim:99].", "--attested-by", "me")
    assert e["code"] == "view_cites_inactive_claim"
    assert e["details"]["inactive_claim_ids"] == [99]


def test_concept_citations_are_checked_and_tracked(aleph):
    k = aleph("concept-add", "--subject", "pack", "--statement", "Packs age slowly",
              "--support", '[[1,"premise"]]', "--skip-validation")["concept_id"]
    args = ("view-cache", Q, f"Packs age slowly [concept:{k}].", "--attested-by", "me")
    assert aleph(*args)["code"] == "view_cites_uncitable_concept"  # still a draft
    aleph("concept-attest", k, "--attested-by", "me", "--rationale", "read the span")
    assert aleph(*args)["concept_ids"] == [k]
    aleph("concept-invalidate", k, "--reason", "wrong")
    assert aleph("view-get", Q) == {"cached": False}


class _LLM:
    calls = 0

    def complete(self, *a, **k):
        self.calls += 1
        return f"{SPAN[:-1]} [claim:1]."

    def complete_json(self, *a, **k):
        return {"verdict": "GROUNDED", "reason": ""}


def test_ask_does_not_serve_an_agent_written_view(aleph):
    q = "what capacity do packs retain?"
    aleph("view-cache", q, "Packs keep going [claim:1].", "--attested-by", "me")
    llm = _LLM()
    store = Store(aleph.db)
    try:
        assert query(store, llm, q).from_cache is False
        assert query(store, llm, q).from_cache is True
        assert llm.calls == 1
    finally:
        store.close()
    assert aleph("view-get", q)["verification"] == {"method": "ask"}


def test_view_cached_before_the_check_existed_reads_as_unverified(aleph):
    store = Store(aleph.db)
    store.cache_view(Q, "Old [claim:1].", [1])
    store.close()
    assert aleph("view-get", Q)["verification"]["status"] == "unverified"


@pytest.mark.parametrize("text,expected", [
    ("A is 5. [claim:1] B is 7. [claim:2]", ["A is 5. [claim:1]", "B is 7. [claim:2]"]),
    ("Vale. È escluso [claim:1].", ["Vale.", "È escluso [claim:1]."]),
    ("1. First [claim:1]\n2. Second", ["First [claim:1]", "Second"]),
    ("See Fig. A for it [claim:1].", ["See Fig. A for it [claim:1]."]),
    ("---\n\n[claim:1]", []),
])
def test_split_view(text, expected):
    assert split_view(text) == expected
