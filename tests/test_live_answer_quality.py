"""Three failures seen with a real model: a claim whose topic only the
document's title names isn't found, correct sentences about list items are
flagged, and the answer isn't in the question's language."""
from __future__ import annotations

import importlib

import pytest

from citefall.db import Store
from citefall.fidelity import headings, passage
from citefall.ingest import _locate_joined_quote, ingest_file
from citefall.query import _parse_citations, _split_answer, query
from citefall.retrieval import FTSRetriever, HeadingRetriever, KeywordRetriever, default_retriever
from citefall.verifier import HEADINGS_RULE, LayeredVerifier, baseline_verdict
from citefall.verifier_eval import evaluate
from citefall.views import check_view

Q = importlib.import_module("citefall.query")  # the package exports the function

POLICY = """Policy 12 - Refunds

Whoever returns an item within 30 days gets the full price back.

A fee of 15% applies if the item is returned:

1) without its box or manual, or
   without the receipt;

2) after 30 days;

- by courier.

The fee is 40%, if the item is damaged, used, or lost by the buyer.
"""


class FakeLLM:
    """Writes ``answer``, grounds everything, records the prompts."""

    def __init__(self, answer="Fine.", verdict="GROUNDED"):
        self.answer, self.verdict = answer, verdict
        self.synthesis, self.checks = [], []

    def complete(self, system, user, max_tokens=2048):
        self.synthesis.append((system, user))
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        self.checks.append((system, user))
        return {"verdict": self.verdict, "reason": "r"}


def add(store, sid, text, span, subject="buyer", predicate="p", obj="o", **kw):
    at = text.index(span)
    return store.add_claim(sid, subject, predicate, obj, at, at + len(span), 0.9, **kw)


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


@pytest.fixture
def policy(store):
    sid = store.add_source("policy.txt", POLICY)
    return [add(store, sid, POLICY, span) for span in (
        "Whoever returns an item within 30 days gets the full price back.",
        "2) after 30 days", "by courier", "lost by the buyer")]


# ---------- headings ----------

MD = """# Guide

Intro.

## Setup
### Linux
Run it.
```
# not a heading
```
More.
## Use
Go."""


def test_headings():
    assert headings(MD, MD.index("Intro")) == ["# Guide"]
    assert headings(MD, MD.index("More")) == ["# Guide", "## Setup", "### Linux"]
    assert headings(MD, MD.index("Go.")) == ["# Guide", "## Use"]
    assert headings(MD, 2) == []  # a heading isn't under itself
    assert headings(POLICY, 100) == ["Policy 12 - Refunds"]
    assert headings("A sentence, not a title.\n\nText.", 30) == []
    assert headings("First line\nof a paragraph.\n\nText.", 30) == []
    assert headings("", 0) == headings("\n\n", 1) == []


# ---------- what a span is read with ----------

def _passage(span, text=POLICY):
    at = text.index(span)
    return passage(text, at, at + len(span))


@pytest.mark.parametrize("span,sentence", [
    ("without its box", "1) without its box or manual, or\n   without the receipt;"),
    ("without the receipt", "1) without its box or manual, or\n   without the receipt;"),
    ("2) after 30 days", "2) after 30 days;"),
    ("by courier", "- by courier."),
])
def test_list_item_comes_with_the_line_introducing_the_list(span, sentence):
    p = _passage(span)
    assert p.lead_in == "A fee of 15% applies if the item is returned:"
    assert p.sentence == sentence  # never the other items
    assert p.statement == f"{p.lead_in}\n{sentence}"
    assert p.context.startswith("Policy 12 - Refunds\nA fee of 15%")


def test_clause_comes_with_its_sentence():
    p = _passage("lost by the buyer")
    assert p.lead_in == ""
    assert p.statement == "The fee is 40%, if the item is damaged, used, or lost by the buyer."


def test_whole_statement_needs_nothing_else():
    assert _passage("Whoever returns an item within 30 days gets the full price back").statement == ""


def test_lists_without_an_introduction_or_after_one():
    assert _passage("two", "Things.\n\n- one\n- two").lead_in == ""
    assert _passage("two", "Pick:\n\nProse.\n\n- one\n- two").lead_in == ""
    # tight, nested, and with a sibling that has its own list
    text = "We ship:\n- toys\n  if small:\n  - balls\n  - cars\n- books"
    assert _passage("books", text).lead_in == "We ship:"
    assert _passage("cars", text).lead_in == "We ship:\n- toys\n  if small:"


def test_only_the_last_sentence_introduces_the_list():
    text = "Shipping is free. See art. 5 for details. Refunds are due if:\n\n- late"
    assert _passage("late", text).lead_in == "Refunds are due if:"


# ---------- fidelity ----------

def test_list_item_is_not_flagged_for_what_the_introduction_says(store):
    sid = store.add_source("policy.txt", POLICY)
    ok = add(store, sid, POLICY, "2) after 30 days",
             proposition="Policy 12 sets a fee of 15% for an item returned after 30 days.")
    bad = add(store, sid, POLICY, "by courier",
              proposition="A fee of 40% applies to an item returned by courier.")
    assert store.open_claim_review(ok, "fidelity") is None
    assert store.check_claim_fidelity(ok) == []
    # 40% is the next paragraph's fee
    assert [i.value for i in store.check_claim_fidelity(bad)] == ["40"]
    assert store.open_claim_review(bad, "fidelity")


def test_elided_article_is_not_a_name(store):
    from citefall.fidelity import check_fidelity
    assert check_fidelity("L'articolo tutela la vita. Dell'ente", "la norma tutela la vita") == []
    assert [i.value for i in check_fidelity("L'Aquila è grande", "Roma è grande")] == ["Aquila"]


# ---------- quotes joining an introduction and an item ----------

LEAD = "A fee of 15% applies if the item is returned:\n\n"


@pytest.mark.parametrize("quote,span", [
    (LEAD + "2) after 30 days", "2) after 30 days"),
    # what the quote skips stays in the span
    (LEAD + "1) [...] without the receipt",
     "1) without its box or manual, or\n   without the receipt"),
    (LEAD + "without the receipt", "1) without its box or manual, or\n   without the receipt"),
    ("The fee is 40%, if the item is [...] lost by the buyer",
     "The fee is 40%, if the item is damaged, used, or lost by the buyer"),
    ("if the item is … lost by the buyer.", "if the item is damaged, used, or lost by the buyer."),
    # the introduction quoted only in part
    ("A fee of 15% applies [...] by courier", None),
    ("if the item is returned:\n2) after 30 days", None),
    # not one statement, or not what the source says
    (LEAD + "[...] lost by the buyer", None),
    ("The fee is 40%, if [...] by courier", None),
    (LEAD.replace("15", "16") + "2) after 30 days", None),
    (LEAD + "2) after 31 days", None),
    ("The fee is waived [...] lost by the buyer", None),
    ("lost by the buyer [...] The fee is 40%", None),
    ("by plane", None), ("[...]", None), ("A fee: [...] .", None),
])
def test_joined_quote(quote, span):
    at = _locate_joined_quote(POLICY, quote, 0, len(POLICY))
    assert (POLICY[slice(*at)] if at else None) == span


NOT_ALLOWED = "The following is not allowed:\n- smoking indoors\n- pets"


@pytest.mark.parametrize("text,quote,obj,stored", [
    ("Members are not, in any case, entitled to a refund.",
     "Members are [...] entitled to a refund", "entitled to a refund", True),
    ("I soci non hanno, salvo eccezioni, diritto al rimborso.",
     "I soci [...] diritto al rimborso", "diritto al rimborso", True),
    ("Allowed on site:\n- never, under any rule, smoking", "Allowed on site:\n[...] smoking",
     "smoking", True),
    (NOT_ALLOWED, "The following is not allowed:\nsmoking indoors", "smoking indoors", True),
    (NOT_ALLOWED, "smoking indoors", "smoking indoors", True),  # an ordinary quote
    (NOT_ALLOWED, "The following [...] smoking indoors", "smoking indoors", False),
    (NOT_ALLOWED, "allowed:\nsmoking indoors", "smoking indoors", False),
])
def test_a_negation_the_quote_or_the_claim_drops_is_flagged(
        store, tmp_path, text, quote, obj, stored):
    class Extractor(FakeLLM):
        def complete_json(self, system, user, max_tokens=4096):
            return [{"subject": "x", "predicate": "is", "object": obj, "span": quote,
                     "confidence": 0.9}]

    path = tmp_path / "s.txt"
    path.write_text(text, encoding="utf-8")
    r = ingest_file(store, Extractor(), path)
    assert (r["claims_added"], r["claims_dropped_ungrounded"]) == ((1, 0) if stored else (0, 1))
    if stored:
        assert r["claims_flagged_fidelity"] == 1
        assert [i.direction for i in store.check_claim_fidelity(1)] == ["dropped"]


# ---------- retrieval by heading ----------

def test_claim_is_found_by_its_documents_title(store, policy):
    other = store.add_source("o.txt", "Policy 13 - Gift cards, refunds and exchanges\n\nNo cash.")
    late = store.add_claim(other, "x", "is", "y", 47, 55, 0.9)
    assert FTSRetriever(store).search(["refunds"]) == []
    # the title that says little else first, then by position
    ids = [r["id"] for r in HeadingRetriever(store).search(["refund"])]
    assert ids == [*policy, late]
    assert [r["id"] for r in HeadingRetriever(store).search(["refunds"], 2)] == policy[:2]
    assert [r["id"] for r in default_retriever(store).search(["refunds"])] == ids
    assert HeadingRetriever(store).search(["fund"]) == []  # whole words
    assert HeadingRetriever(store).search([]) == []


def test_default_retriever_without_fts(store, policy):
    store.fts_enabled = False
    r = default_retriever(store)
    assert isinstance(r.retrievers[0], KeywordRetriever)
    assert [x["id"] for x in r.search(["refunds"])] == policy


def test_headings_find_only_live_claims(store, policy):
    store.retract_source(1, "withdrawn")
    r = default_retriever(store)
    assert r.search(["refunds"]) == []
    assert len(r.search(["refunds"], include_retracted=True)) == 4


# ---------- the answer, split for the verifier ----------

@pytest.mark.parametrize("answer,expected", [
    ("One [claim:1]. Two [claim:2].", [("One [claim:1].", []), ("Two [claim:2].", [])]),
    ("A fee applies:\n\n* late [claim:2].\n* by courier. [claim:3]\n\nNo more [claim:1].",
     [("A fee applies:\n* late [claim:2].", []),
      ("A fee applies:\n* by courier. [claim:3]", []),
      ("No more [claim:1].", [])]),
    # what the introduction cites is evidence for the items
    ("A 15% fee [claim:2]:\n- late [claim:3]",
     [("A 15% fee [claim:2]:", []), ("A 15% fee:\n- late [claim:3]", [2])]),
    # a cited sentence stands on its own
    ("A fee applies [claim:2].\n- late [claim:3]",
     [("A fee applies [claim:2].", []), ("- late [claim:3]", [])]),
    # nested
    ("Fees:\n1. 15% if:\n   - late [claim:2]\n   - sent [claim:3]\n2. 40% if lost [claim:4]",
     [("Fees:\n15% if:\n- late [claim:2]", []), ("Fees:\n15% if:\n- sent [claim:3]", []),
      ("Fees:\n2. 40% if lost [claim:4]", [])]),
    # an uncited item is checked with a cited one, as when a list was one sentence
    ("Fees:\n- late\n- sent [claim:3]\n- lost", [("Fees:\n- late\n- sent [claim:3]\n- lost", [])]),
    ("It is 15% [claim:2].\n- or 90%", [("It is 15% [claim:2].\n- or 90%", [])]),
])
def test_split_answer(answer, expected):
    units = [u for u in _split_answer(answer) if _parse_citations(u[0])]
    assert units == expected
    assert sorted(r for s, _ in units for r in _parse_citations(s)) == sorted(_parse_citations(answer))


# ---------- the default verifier ----------

def test_whole_statement_cited_alone_is_checked_as_before(store):
    span = "Whoever returns an item within 30 days gets the full price back."
    add(store, store.add_source("plain.txt", span), span, span)  # no headings
    llm = FakeLLM("Returns get the full price back [claim:1].")
    query(store, llm, "buyer")
    assert llm.checks == [(Q.VERIFY_SYSTEM, Q.VERIFY_USER_TEMPLATE.format(
        span=span, sentence="Returns get the full price back [claim:1]."))]


def test_each_item_is_checked_against_its_own_claim_and_introduction(store, policy):
    llm = FakeLLM("The fee is 15% if returned:\n- late [claim:2]\n- by courier [claim:3]")
    result = query(store, llm, "refunds")
    assert [c.claim_ids for c in result.citations] == [[2], [3]]
    for (system, user), span, other in zip(llm.checks, ("after 30 days", "by courier"),
                                           ("by courier", "after 30 days")):
        assert system.startswith(Q.VERIFY_WITH_CONTEXT_SYSTEM)
        assert "A fee of 15% applies if the item is returned:" in user
        assert "The fee is 15% if returned:" in user.split("Sentence:")[1]
        assert span in user and other not in user


def test_other_cited_spans_are_evidence(store, policy):
    llm = FakeLLM("It is 15% by courier and 40% if lost [claim:3,4].")
    query(store, llm, "refunds")
    for _, user in llm.checks:
        assert "The fee is 40%, if the item is damaged" in user
        assert "A fee of 15% applies" in user


def test_a_retracted_claim_in_the_introduction_lends_no_evidence(store, policy):
    store.conn.execute("UPDATE claims SET status = 'retracted' WHERE id = 4")
    llm = FakeLLM("It is 40% if lost [claim:4]:\n- late [claim:2]")
    result = query(store, llm, "refunds")
    assert [c.verdict for c in result.citations] == ["UNCITABLE", "GROUNDED"]
    assert all("damaged" not in user for _, user in llm.checks)


def test_rejections_still_flag_each_item(store, policy):
    llm = FakeLLM("The fee is 90% if:\n- late [claim:2]\n- by courier [claim:3]", "PARTIAL")
    result = query(store, llm, "refunds")
    assert [c.verdict for c in result.citations] == ["PARTIAL"] * 2
    assert "[PARTIAL] `[claim:2]`" in result.answer and "[PARTIAL] `[claim:3]`" in result.answer


def test_eval_baseline_reads_a_fragment_in_its_context():
    llm = FakeLLM()
    context = "The fee is 40%, if the item is damaged or lost."
    baseline_verdict(llm, "Lost items cost 40%.", "lost", context)
    baseline_verdict(llm, "Lost items cost 40%.", context, context)
    assert [s for s, _ in llm.checks] == [Q.VERIFY_WITH_CONTEXT_SYSTEM, Q.VERIFY_SYSTEM]


# ---------- headings: they place the text, the text decides ----------

LIMITS = """# Limits

## v2 (90 requests)

Clients of v1 were slower. Their page size was 50 items. The limit is 200 requests.
"""


@pytest.fixture
def limits(store):
    sid = store.add_source("limits.md", LIMITS)
    return [add(store, sid, LIMITS, span) for span in (
        "Their page size was 50 items.", "The limit is 200 requests.")]


def test_default_verifier_reads_headings_and_the_text_to_check_them(store, limits):
    llm = FakeLLM("In v2 the page size is 50 items [claim:1].")
    query(store, llm, "limits")
    [(system, user)] = llm.checks
    assert HEADINGS_RULE in system and Q.VERIFY_AROUND_RULE in system
    assert "# Limits\n## v2 (90 requests)" in user
    assert "Clients of v1 were slower." in user  # what contradicts the heading
    assert "\nOnly a heading states: v2\n" in user


def test_neighbouring_list_items_are_not_shown(store, policy):
    llm = FakeLLM("By courier it is 15% [claim:3].")
    query(store, llm, "refunds")
    [(_, user)] = llm.checks
    assert "Policy 12 - Refunds" in user and "after 30 days" not in user


def test_co_cited_passages_keep_their_own_headings(store, limits, policy):
    llm = FakeLLM("The limit is 200 and a lost item costs 40% [claim:2,6].")
    query(store, llm, "limits refunds")
    assert "(under the headings: Policy 12 - Refunds)" in llm.checks[0][1]
    assert "(under the headings: # Limits > ## v2 (90 requests))" in llm.checks[1][1]


def test_layered_verifier_tells_headings_from_text():
    llm = FakeLLM()
    LayeredVerifier(llm).verify("In v2 the limit is 90 requests.", "The limit is per key.",
                                "The limit is per key.", ["## v2 (90 requests)"])
    [(system, user)] = llm.checks
    assert HEADINGS_RULE in system
    assert "Headings the span falls under:" in user
    assert "Only a heading states:" in user and "90" in user.split("Only a heading")[1]
    # without an LLM, what only a heading states is never accepted
    assert LayeredVerifier(None).verify(
        "The limit is 90 requests.", "The limit is per key.", "",
        ["## v2 (90 requests)"]).verdict == "UNCERTAIN"


def test_entailment_does_not_read_headings():
    class Entailer:
        def predict(self, premise, hypothesis):
            self.premise = premise
            return {}
    e = Entailer()
    LayeredVerifier(None, e).verify("In v2 it is per key.", "The limit is per key.", "",
                                    ["## v2 (90 requests)"])
    assert e.premise == "The limit is per key."


# "14 days" is only in the heading of the other claim the sentence cites
RETURNS = "Support answers returns by mail within 14 days and items must be unused."


@pytest.fixture
def returns(store):
    mail = add(store, store.add_source("a.txt", "Support answers returns by mail."),
               "Support answers returns by mail.", "Support answers returns by mail.")
    text = "# Refund policy: 14 days to return\n\nItems must be unused."
    unused = add(store, store.add_source("b.md", text), text, "Items must be unused.")
    return f"{RETURNS[:-1]} [claim:{mail},{unused}]."


def test_default_verifier_gets_the_rule_for_a_co_cited_heading(store, returns):
    llm = FakeLLM(returns)
    query(store, llm, "buyer")
    assert len(llm.checks) == 2
    for system, user in llm.checks:
        assert "14 days to return" in user and HEADINGS_RULE in system
        assert "\nOnly a heading states: 14\n" in user  # not the cited claims' IDs
    assert Q.VERIFY_AROUND_RULE not in llm.checks[0][0]  # no text around to speak of


def test_layered_verifier_keeps_co_cited_headings_apart(store, returns):
    class Entailer:
        premises = []

        def predict(self, premise, hypothesis):
            self.premises.append(premise)
            return {}
    llm = FakeLLM(returns)
    query(store, llm, "buyer", verifier=LayeredVerifier(llm, Entailer()))
    assert len(llm.checks) == 2
    for system, user in llm.checks:
        assert HEADINGS_RULE in system
        assert "14" in user.split("Only a heading states:")[1].split("\n")[0]
    assert all("Items must be unused." in p and "14 days" not in p
               for p in Entailer.premises)
    # a number that neither the texts nor the headings have is still rejected
    wrong = returns.replace("14", "15")
    result = query(store, FakeLLM(wrong), "buyer", use_cache=False,
                   verifier=LayeredVerifier(None))
    assert [c.verdict for c in result.citations] == ["UNGROUNDED"]


def test_view_check_reads_the_headings_of_every_cited_claim(store):
    text = ("## Policy 2022\n\nLogs are kept for 90 days.\n\n"
            "## Policy 2024\n\nLogs are kept for 365 days.\n")
    sid = store.add_source("logs.md", text)
    for span in ("Logs are kept for 90 days.", "Logs are kept for 365 days."):
        add(store, sid, text, span)
    right = "Logs are kept for 90 days in 2022 and 365 days in 2024 [claim:1,2]."
    assert [r["verdict"] for r in check_view(store, right)] == ["UNCERTAIN"]
    wrong = right.replace("2024", "2025")
    assert [r["verdict"] for r in check_view(store, wrong)] == ["UNSUPPORTED"]


def test_headings_pairs_are_evaluated_with_their_headings():
    llm = FakeLLM()
    evaluate([{"id": "h", "span": "It is 200.", "sentence": "In v2 it is 200.",
               "headings": ["## v2"], "label": "SUPPORTED", "labeler": "draft:x"}],
             "baseline", llm)
    assert "## v2" in llm.checks[0][1]


# ---------- the layered verifier ----------

@pytest.mark.parametrize("sentence,verdict", [
    ("Under policy 12, a late return costs 15% [claim:2].", "UNCERTAIN"),  # left to the LLM
    ("A late return costs 40% [claim:2].", "UNGROUNDED"),
    ("Under policy 13, a late return costs 15% [claim:2].", "UNGROUNDED"),
    ("A late return costs 15 euros [claim:2].", "UNGROUNDED"),
    ("A late return is not charged 15% [claim:2].", "UNGROUNDED"),
])
def test_layered_verifier_reads_the_introduction_and_rejects_the_rest(
        store, policy, sentence, verdict):
    result = query(store, FakeLLM(sentence), "refunds", verifier=LayeredVerifier(None))
    assert [c.verdict for c in result.citations] == [verdict]


# ---------- language ----------

def test_the_answer_is_asked_for_in_the_questions_language(store, policy):
    llm = FakeLLM()
    query(store, llm, "Quanto costa il refund?")
    system, user = llm.synthesis[0]
    assert "in the language of the question" in system
    assert user.endswith("in the language of the question: Quanto costa il refund?")
