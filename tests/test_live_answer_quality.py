"""Three failures seen with a real model: a claim whose topic only the
document's title names isn't found, correct sentences about list items are
flagged, and the answer isn't in the question's language."""
from __future__ import annotations

import importlib
import re

import pytest
from hypothesis import given, settings, strategies as st

from citefall.db import Store
from citefall.fidelity import headings, passage
from citefall.ingest import _locate_joined_quote, ingest_file
from citefall.query import _parse_citations, _split_answer, query
from citefall.retrieval import FTSRetriever, HeadingRetriever, KeywordRetriever, default_retriever
from citefall.verifier import (
    LayeredVerifier, _strip_citations, _strip_markers, baseline_verdict,
)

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
    # and takes along what introduces it, wherever it is joined: to the next
    # item of the outer list,
    ("Fees:\n- 90% if:\n  - late\n- lost: 40% [claim:4]\n- sent: 15% [claim:3]",
     [("Fees:\n- 90% if:\n  - late\n- lost: 40% [claim:4]", []),
      ("Fees:\n- sent: 15% [claim:3]", [])]),
    # two levels up,
    ("Fees:\n- 90%:\n  1. if:\n     - late\n     - sent\n- lost: 40% [claim:4]",
     [("Fees:\n- 90%:\n  1. if:\n    - late\n    - sent\n- lost: 40% [claim:4]", [])]),
    # to an item further in, whose introduction it must not seem to be under,
    ("Fees:\n- late\n- 90%:\n  - lost [claim:4]",
     [("Fees:\n- late\n- 90%:\n  - lost [claim:4]", [])]),
    # to the one before, when nothing follows,
    ("Fees:\n- lost: 40% [claim:4]\n- 90% if:\n  - late",
     [("Fees:\n- lost: 40% [claim:4]\n- 90% if:\n  - late", [])]),
    # with what the introduction cites as evidence,
    ("Fees:\n- 15% [claim:2] if:\n  - late\n- lost: 40% [claim:4]",
     [("Fees:\n- 15% [claim:2] if:", []),
      ("Fees:\n- 15% if:\n  - late\n- lost: 40% [claim:4]", [2])]),
    # but the last of an inner list to one it shares the introduction with
    ("Fees:\n- 15% if:\n  - late [claim:2]\n  - sent\n- lost: 40% [claim:4]",
     [("Fees:\n15% if:\n- late [claim:2]\n- sent", []), ("Fees:\n- lost: 40% [claim:4]", [])]),
    ("Fees [claim:1]:\n- late\n- sent", [("Fees [claim:1]:\n- late\n- sent", [])]),
    ("Fees:\n- 15% [claim:2] if:\n  - late", [("Fees:\n- 15% [claim:2] if:\n  - late", [])]),
    # an item without text introduces nothing
    ("- 90%:\n  - \n- lost [claim:4]", [("- 90%:\n- lost [claim:4]", [])]),
    # a number put first by a line break is no marker, and a marker isn't
    # made to look like one by the line it comes to stand below
    ("The fee is\n90) if late [claim:2]", [("The fee is\n90) if late [claim:2]", [])]),
    ("Fees\n1. late [claim:2]\n2. sent [claim:3]",
     [("Fees\n1. late [claim:2]", []), ("Fees\n\n2. sent [claim:3]", [])]),
])
def test_split_answer(answer, expected):
    units = [u for u in _split_answer(answer) if _parse_citations(u[0])]
    assert units == expected
    assert sorted(r for s, _ in units for r in _parse_citations(s)) == sorted(_parse_citations(answer))


@st.composite
def list_answers(draw):
    """An answer that is one nested list, and the names of the lines each item
    is under. Every line has its own name, and no digits but its marker's."""
    lines, under, cited = [], {}, []

    def line(prefix, above, opens):
        name = "x" + "".join(chr(ord(c) + 49) for c in str(len(lines))) + "x"
        cites = draw(st.booleans())
        if cites:
            cited.append(len(cited) + 1)
        lines.append(prefix + name + (f" [claim:{cited[-1]}]" if cites else "")
                     + (":" if opens and (cites or draw(st.booleans())) else ""))
        under[name] = above
        return name

    def items(depth, above):
        style = draw(st.sampled_from(["-", "*", "#.", "#)"]))
        for n in range(1, draw(st.integers(1, 3)) + 1):
            opens = depth < 3 and draw(st.booleans())
            name = line("    " * depth + style.replace("#", str(n)) + " ", above, opens)
            if opens:
                items(depth + 1, [*above, name])

    items(0, [line("", [], True)] if draw(st.booleans()) else [])
    return "\n".join(lines), under, cited


@settings(deadline=None)
@given(list_answers())
def test_no_text_of_a_list_goes_unchecked(case):
    answer, under, cited = case
    checked = [t for t, _ in _split_answer(answer) if _parse_citations(t)]
    assert sorted(i for t in checked for _, i in _parse_citations(t)) == cited
    for text in checked:
        assert not re.search(r"\d", _strip_citations(_strip_markers(text)))
        names = re.findall(r"x\w+x", text)
        for k, name in enumerate(names):  # each below all that introduces it
            assert set(under[name]) <= set(names[:k])
    if cited:
        assert {n for t in checked for n in re.findall(r"x\w+x", t)} == set(under)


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


# ---------- the layered verifier ----------

@pytest.mark.parametrize("sentence,verdict", [
    ("A late return costs 15% [claim:2].", "UNCERTAIN"),  # left to the LLM
    # only the title says 12, and a policy's number is no label
    ("Under policy 12, a late return costs 15% [claim:2].", "UNCERTAIN"),
    ("A late return costs 40% [claim:2].", "UNGROUNDED"),
    ("Under policy 13, a late return costs 15% [claim:2].", "UNGROUNDED"),
    ("A late return costs 15 euros [claim:2].", "UNGROUNDED"),
    ("A late return is not charged 15% [claim:2].", "UNGROUNDED"),
])
def test_layered_verifier_reads_the_introduction_and_rejects_the_rest(
        store, policy, sentence, verdict):
    result = query(store, FakeLLM(sentence), "refunds", verifier=LayeredVerifier(None))
    assert [c.verdict for c in result.citations] == [verdict]


@pytest.mark.parametrize("sentence,verdict", [
    ("3. Late returns cost 15%.", "UNCERTAIN"),
    ("Fees:\n3) Late returns cost 15%.", "UNCERTAIN"),
    ("Fees\n1. late\n2. charged 15%", "UNCERTAIN"),
    ("Fees\n\n2. charged 15%", "UNCERTAIN"),
    ("2) late [claim:2]\n7) charged 15%", "UNCERTAIN"),
    # only the marker is ignored
    ("3. Late returns cost 90%.", "UNSUPPORTED"),
    ("3. 90% is charged on late returns.", "UNSUPPORTED"),
    ("90% is charged on late returns.", "UNSUPPORTED"),
    ("3 late returns cost 15%.", "UNSUPPORTED"),
    ("2.5 late returns cost 15%.", "UNSUPPORTED"),
    ("The fee is\n90. Late returns cost 15%.", "UNSUPPORTED"),
    ("- late returns cost\n90) or 15%", "UNSUPPORTED"),
    ("1. Late returns cost\n90. Then 15%.", "UNSUPPORTED"),
])
def test_a_list_marker_is_not_a_fact(sentence, verdict):
    span = "Late returns are charged 15%."
    assert LayeredVerifier(None).verify(sentence, span, span).verdict == verdict


def test_an_item_does_not_restate_the_span_under_a_wrong_introduction():
    span = "late returns"
    for item in ("- late returns", "3. late returns", "Never charged:\n3. late returns"):
        assert LayeredVerifier(None).verify(item, span).verdict != "SUPPORTED"


@pytest.mark.parametrize("intro", ["Fees:", "Fees"])
def test_a_wrong_amount_over_uncited_items_reaches_the_verifiers(store, policy, intro):
    answer = (f"{intro}\n1. 90% if:\n   - late\n2. lost: 40% [claim:4]\n"
              "3. sent: 15% [claim:3]")
    result = query(store, FakeLLM(answer), "refunds", verifier=LayeredVerifier(None))
    assert [c.verdict for c in result.citations] == ["UNGROUNDED", "UNCERTAIN"]
    llm = FakeLLM(answer)
    query(store, llm, "refunds", use_cache=False)
    assert "1. 90% if:\n  - late\n2. lost: 40% [claim:4]" in llm.checks[0][1]
    assert "90%" not in llm.checks[1][1]


# ---------- language ----------

def test_the_answer_is_asked_for_in_the_questions_language(store, policy):
    llm = FakeLLM()
    query(store, llm, "Quanto costa il refund?")
    system, user = llm.synthesis[0]
    assert "in the language of the question" in system
    assert user.endswith("in the language of the question: Quanto costa il refund?")
