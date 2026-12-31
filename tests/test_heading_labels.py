"""Verifiers are never shown a heading, only labels computed from it."""
import importlib

import pytest

from citefall.db import Store
from citefall.fidelity import passage
from citefall.labels import labels
from citefall.query import query
from citefall.verifier import LABELS_RULE, LayeredVerifier
from citefall.verifier_eval import evaluate
from citefall.views import check_view

Q = importlib.import_module("citefall.query")


class FakeLLM:
    def __init__(self, answer="Fine."):
        self.answer, self.checks = answer, []

    def complete(self, system, user, max_tokens=2048):
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        self.checks.append((system, user))
        return {"verdict": "GROUNDED", "reason": ""}


class Entailer:
    def __init__(self):
        self.premises = []

    def predict(self, premise, hypothesis):
        self.premises.append(premise)
        return {}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


def add(store, name, text, *spans):
    sid = store.add_source(name, text)
    return [store.add_claim(sid, "widget", "is", "described", text.index(s),
                            text.index(s) + len(s), 0.9) for s in spans]


# ---------- what is a label ----------

@pytest.mark.parametrize("heading,label", [
    ("Art. 12 - Sanzioni da 100 a 500 euro", "article 12"),
    ("Art. 575 Codice Penale - Omicidio", "article 575"),
    ("Art. 62 bis Codice Penale", "article 62-bis"),
    ("Art. 416-bis.1 - Aggravanti", "article 416-bis.1"),
    ("Art. 2043 - Risarcimento", "article 2043"),  # a number, not a year
    ("ARTICOLO 5 - OGGETTO", "article 5"),
    ("**Article IV**: Scope", "article IV"),
    ("Article 5 (repealed)", "article 5"),
    ("Art. 1, comma 2", "article 1"),
    ("Comma 2", "paragraph 2"),
    # the code or law it is of
    ("Art. 577 c.p.", "article 577"),
    ("Art. 577 c.p. - Altre circostanze aggravanti", "article 577"),
    ("Art. 577 cod. pen. – Ergastolo", "article 577"),
    ("Art. 577 del codice penale", "article 577"),
    ("Art. 192 c.p.p. Valutazione della prova", "article 192"),
    ("Art. 192 del codice di procedura penale - Prova", "article 192"),
    ("Art. 186 del codice della strada", "article 186"),
    ("Art. 62 n. 2 c.p. - Provocazione", "article 62"),
    ("Art. 12 comma 3 - Sanzioni", "article 12"),
    ("Art. 3 della Costituzione", "article 3"),
    ("Art. 18 della legge 20 maggio 1970, n. 300", "article 18"),
    ("Art. 18 l. 300/1970 - Reintegrazione", "article 18"),
    ("Article 5 of the Civil Code (fines of 5 euros)", "article 5"),
    ("1. In breve", "section 1"),
    ("## v2 (released 2024-10, current)", "version 2 (v2)"),
    ("## Versione 2.1 - novità", "version 2.1 (v2.1)"),
    ("## Version 2 Released October 2024", "version 2 (v2)"),
    ("## [1.2.0] - 2024-05-01", "version 1.2.0 (v1.2.0)"),
    ("# Release 4.2: notes", "release 4.2"),
    ("### 3.2 Payment within 30 days", "section 3.2"),
    ("## 3. Payment", "section 3"),
    ("Section 230(c)(1)", "section 230"),
    ("§ 1983 Civil action", "section 1983"),
    ("Capo II - Dei delitti", "chapter II"),
    ("Allegato B: tariffe", "annex B"),
    ("Appendix A Proofs", "appendix A"),
])
def test_label(heading, label):
    assert labels([heading]) == [label]


@pytest.mark.parametrize("heading", [
    "# Loans (max 6 books)", "# Parking permits", "Omicidio", "Part of the plan",
    # years, dates, times
    "## Policy 2022", "## Version 2024-10", "## Version 2024.1", "2024 Results",
    "## 2024. Results", "12.10.2024 Update", "12. Maggio", "12. May", "9.05 Opening", "Art. 3 Maggio",
    # quantities
    "# 14 Days to Return", "## 5 Things to know", "3.5 Million users", "2.5 GB Limit", "2.4 GHz band", "4.5 Stars",
    "Release 10 Days early", "1.000.000 users",
    # what the heading says about the number
    "Part 2 of 5", "Version 3 is no longer supported", "Version 3 Is No Longer Supported",
    "Article 5 repealed", "Art. 15 c.p. abrogato", "Art. 577 del codice penale abrogato",
    "Art. 5 della legge è nullo", "Article 5 of the Convention is void",
    "Article 5 of the contract",
    # more than one place, or another one
    "Art. 5-7", "Art. 5, 6 e 7", "Art. 5 e 6", "Art. 5 e 6 c.p.", "v1 vs v2", "v1, v2 and v3", "v1/v2",
    "v1 - v2 migration", "Section 2.1 - 2.4", "Migrating from v1 to v2",
    "Corte di Cassazione (art. 62 n. 2 c.p.)",
    # not a division or a version
    "Legge 19 luglio 2019, n. 69", "Phase 2: Fidelity", "V8 Engines", "Policy 12 - Refunds",
])
def test_no_label(heading):
    assert labels([heading]) == []


def test_labels_of_nested_headings():
    assert labels(["Titolo II", "Art. 5 - Oggetto"]) == ["title II", "article 5"]
    assert labels(["## v2", "### Limits"]) == ["version 2 (v2)"]
    assert labels(["## v2 (replaces v1)"]) == ["version 2 (v2)"]
    # below, the text is about another version: no label is better than a wrong one
    assert labels(["## v2", "### Behaviour in v1"]) == []


# ---------- no heading reaches a verifier ----------

SECRET = ("zebra", "777", "2031-12")
LIMITS = """# Zebra limits, 777 per hour

## v2 (777 requests, since 2031-12)
Clients of v1 were slower. Their page size was 50 items. The limit is 200 requests.
### Zebra: 777
Other text.

Zebra underlined, 777
---------------------
Last text.

## Zebra fee of 777 euros for:

- late returns
- lost items
"""
SPANS = ("Their page size was 50 items.", "The limit is 200 requests.", "late returns",
         "Other text.", "Last text.")


@pytest.mark.parametrize("layered", [False, True])
def test_no_prompt_shows_a_heading(store, layered):
    ids = add(store, "limits.md", LIMITS, *SPANS)
    llm = FakeLLM("Pages had some items [claim:1]. It is bounded [claim:2]. Returns [claim:3]. "
                  "Other [claim:4]. Last [claim:5]. All together [claim:1,2,3,4,5].")
    entailer = Entailer()
    query(store, llm, "widget", verifier=LayeredVerifier(llm, entailer) if layered else None)
    assert len(llm.checks) == 5 + len(ids)
    for text in [t for check in llm.checks for t in check] + entailer.premises:
        assert not [w for w in SECRET if w in text.lower()], text
    assert len(entailer.premises) == (10 if layered else 0)
    assert any("Where the span is: version 2 (v2)" in user for _, user in llm.checks)
    assert any("(from version 2 (v2))" in user for _, user in llm.checks)


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("answer", [
    # uncited items and introductions are checked with a cited item (_split_answer)
    "Some fees:\n\n1. Returns if:\n   - early\n   - late [claim:3]\n2. Pages [claim:1,2]\n3. More",
    "They are due for:\n- anything\n- late returns [claim:3]",
    "Due [claim:2] for:\n- pages [claim:1]\n- late returns [claim:3]\n- other",
])
def test_no_heading_with_the_introductions_of_an_answer(store, answer, layered):
    add(store, "limits.md", LIMITS, *SPANS)
    llm, entailer = FakeLLM(answer), Entailer()
    query(store, llm, "widget", verifier=LayeredVerifier(llm, entailer) if layered else None)
    assert llm.checks and bool(entailer.premises) == layered
    for text in [t for check in llm.checks for t in check] + entailer.premises:
        assert not [w for w in SECRET if w in text.lower()], text


def test_a_list_marker_is_no_value_that_only_a_heading_states():
    v = LayeredVerifier(None)
    heading = ["# Rules: 7 cases"]
    assert v.verify("Cases:\n7. late", "late", "late", heading).reason == "no layer could decide"
    assert v.verify("There are 7 cases", "late", "late", heading).reason == (
        "only a heading states: 7")


def test_the_text_around_shows_when_it_is_about_another_version(store):
    add(store, "limits.md", LIMITS, *SPANS)
    llm = FakeLLM("In v2 the page size is 50 items [claim:1].")
    query(store, llm, "widget")
    [(system, user)] = llm.checks
    assert LABELS_RULE in system and Q.VERIFY_AROUND_RULE in system
    assert "Clients of v1 were slower." in user


def test_without_a_label_the_prompt_is_the_plain_one(store):
    text = "# Refund policy: 14 days\n\nItems must be unused."
    add(store, "a.md", text, "Items must be unused.")
    sentence = "Items must be unused within 14 days [claim:1]."
    llm = FakeLLM(sentence)
    query(store, llm, "widget")
    assert llm.checks == [(Q.VERIFY_SYSTEM, Q.VERIFY_USER_TEMPLATE.format(
        span="Items must be unused.", sentence=sentence))]


def test_the_fidelity_check_still_reads_the_heading_introducing_a_list():
    text = "## Not allowed:\n\n- smoking indoors\n"
    at = text.index("smoking")
    p = passage(text, at, at + len("smoking indoors"))
    assert p.lead_in == "## Not allowed:" and "Not allowed" in p.context
    assert "Not allowed" not in p.text + p.statement


@pytest.mark.parametrize("text,found", [
    ("Fines of 5 euros\n----------------\nPaid here.", ["Fines of 5 euros"]),
    ("Doc\n===\n\nFees\n---\nPaid here.", ["Doc", "Fees"]),
    ("Doc text.\n\n---\n\nPaid here.", []),                # a rule
    ("Fee | Due\n--- | ---\n5 | 6\n\nPaid here.", []),       # a table
    ("- item\n---\nPaid here.", []),
    ("---\ntitle: x\n---\nPaid here.", []),                 # front matter
    ("Two lines\nof text\n---\nPaid here.", []),
    ("```\nx\n---\n```\nPaid here.", []),
])
def test_underlined_headings(text, found):
    at = text.index("Paid here.")
    p = passage(text, at, at + len("Paid here."))
    assert p.headings == found
    if found:
        assert (p.statement, p.text) == ("", "Paid here.")


# ---------- a fact only a heading states is no evidence ----------

@pytest.mark.parametrize("sentence,verdict", [
    ("In v2 it is per key.", "UNCERTAIN"),
    ("In version 2 it is per key.", "UNCERTAIN"),
    ("In version 3 it is per key.", "UNSUPPORTED"),
    ("The limit is 777 requests per key.", "UNCERTAIN"),  # only the heading says so
    ("The limit is 778 requests per key.", "UNSUPPORTED"),
])
def test_deterministic_layer(store, sentence, verdict):
    text = "## v2 (777 requests)\n\nThe limit is per key."
    add(store, "a.md", text, "The limit is per key.")
    [result] = check_view(store, f"{sentence[:-1]} [claim:1].")
    assert result["verdict"] == verdict
    assert ("only a heading states: 777" == result["reason"]) == ("777" in sentence)


def test_a_model_is_not_asked_about_a_value_only_a_heading_states():
    llm = FakeLLM()
    r = LayeredVerifier(llm).verify("The limit is 777 per key.", "The limit is per key.", "",
                                    ["## v2 (777 requests)"])
    assert (r.verdict, r.layer, llm.checks) == ("UNCERTAIN", "deterministic", [])


def test_fact_in_a_co_cited_heading(store):
    add(store, "a.txt", "Support answers by mail.", "Support answers by mail.")
    add(store, "b.md", "# Refunds: 14 days\n\nItems must be unused.", "Items must be unused.")
    text = "Support answers by mail within {} and items must be unused [claim:1,2]."
    assert check_view(store, text.format("14 days"))[0]["verdict"] == "UNCERTAIN"
    assert check_view(store, text.format("15 days"))[0]["verdict"] == "UNSUPPORTED"
    assert check_view(store, text.format("reason"))[0]["verdict"] == "UNCERTAIN"


@pytest.mark.parametrize("name", ["baseline", "layered"])
def test_eval_turns_headings_into_labels(name):
    llm = FakeLLM()
    evaluate([{"id": "h", "span": "It is 200.", "sentence": "In v2 it is 200.",
               "headings": ["## v2 (zebra)"], "label": "SUPPORTED", "labeler": "draft:x",
               "co_cited": [{"span": "So is it.", "headings": ["Art. 3 - Zebra"]}]}],
             name, llm)
    [(system, user)] = llm.checks
    assert LABELS_RULE in system and "zebra" not in user.lower()
    assert "version 2 (v2)" in user and "(from article 3)\nSo is it." in user
