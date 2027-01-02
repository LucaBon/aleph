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
    INTRODUCES_LIST_RULE, LIST_ITEM_RULE, LayeredVerifier, baseline_verdict, stated_text,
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

# (text, introduction, evidence beyond its own citations); an introduction
# checked on its own is marked "intro"
@pytest.mark.parametrize("answer,expected", [
    ("One [claim:1]. Two [claim:2].", [("One [claim:1].", "", []), ("Two [claim:2].", "", [])]),
    ("A fee applies:\n\n* late [claim:2].\n* by courier. [claim:3]\n\nNo more [claim:1].",
     [("intro", "A fee applies:", "", [2, 3]),
      ("* late [claim:2].", "A fee applies:", []),
      ("* by courier. [claim:3]", "A fee applies:", []),
      ("No more [claim:1].", "", [])]),
    # what the introduction cites is evidence for the items, and it is already
    # a sentence with its own citations
    ("A 15% fee [claim:2]:\n- late [claim:3]\n- sent [claim:4]",
     [("A 15% fee [claim:2]:", "", []), ("- late [claim:3]", "A 15% fee:", [2]),
      ("- sent [claim:4]", "A 15% fee:", [2])]),
    # a cited sentence stands on its own
    ("A fee applies [claim:2].\n- late [claim:3]\n- sent [claim:4]",
     [("A fee applies [claim:2].", "", []), ("- late [claim:3]", "", []),
      ("- sent [claim:4]", "", [])]),
    # one sentence in the list: it is a single sentence with the introduction
    ("A fee applies:\n- late [claim:2]", [("A fee applies:\n- late [claim:2]", "", [])]),
    ("A 15% fee [claim:2]:\n- late [claim:3]",
     [("A 15% fee [claim:2]:", "", []), ("A 15% fee:\n- late [claim:3]", "", [2])]),
    # an item of several sentences
    ("Changes:\n- Paging: it was 50 [claim:2]. Now it is 500 [claim:3].",
     [("intro", "Changes:", "", [2, 3]), ("- Paging: it was 50 [claim:2].", "Changes:", []),
      ("Now it is 500 [claim:3].", "Changes:", [])]),
    # nested
    ("Fees:\n1. 15% if:\n   - late [claim:2]\n   - sent [claim:3]\n2. 40% if lost [claim:4]",
     [("intro", "Fees:", "", [2, 3, 4]), ("intro", "15% if:", "Fees:", [2, 3]),
      ("- late [claim:2]", "Fees:\n15% if:", []), ("- sent [claim:3]", "Fees:\n15% if:", []),
      ("2. 40% if lost [claim:4]", "Fees:", [])]),
    ("Fees:\n1. 15% if:\n   - late [claim:2]\n2. 40% if lost [claim:4]",
     [("intro", "Fees:", "", [2, 4]), ("15% if:\n- late [claim:2]", "Fees:", []),
      ("2. 40% if lost [claim:4]", "Fees:", [])]),
    ("Fees [claim:1]:\n- 15% if:\n  - late [claim:2]\n  - sent [claim:3]",
     [("Fees [claim:1]:", "", []), ("intro", "15% if:", "Fees:", [2, 3, 1]),
      ("- late [claim:2]", "Fees:\n15% if:", [1]), ("- sent [claim:3]", "Fees:\n15% if:", [1])]),
    # uncited items take along what introduces them, wherever they are joined:
    # to the next item of the outer list,
    ("Fees:\n- 90% if:\n  - late\n- lost: 40% [claim:4]\n- sent: 15% [claim:3]",
     [("intro", "Fees:", "", [4, 3]),
      ("- 90% if:\n  - late\n- lost: 40% [claim:4]", "Fees:", []),
      ("- sent: 15% [claim:3]", "Fees:", [])]),
    # two levels up,
    ("Fees:\n- 90%:\n  1. if:\n     - late\n     - sent\n- lost: 40% [claim:4]",
     [("Fees:\n- 90%:\n  1. if:\n    - late\n    - sent\n- lost: 40% [claim:4]", "", [])]),
    # to the one before, when nothing follows,
    ("Fees:\n- lost: 40% [claim:4]\n- 90% if:\n  - late",
     [("Fees:\n- lost: 40% [claim:4]\n- 90% if:\n  - late", "", [])]),
    # with what the introduction cites as evidence,
    ("Fees:\n- 15% [claim:2] if:\n  - late\n- lost: 40% [claim:4]\n- sent [claim:3]",
     [("intro", "Fees:", "", [2, 4, 3]), ("- 15% [claim:2] if:", "Fees:", []),
      ("- 15% if:\n  - late\n- lost: 40% [claim:4]", "Fees:", [2]),
      ("- sent [claim:3]", "Fees:", [])]),
    # but the last of an inner list to one it shares the introduction with
    ("Fees:\n- 15% if:\n  - late [claim:2]\n  - sent\n- lost: 40% [claim:4]",
     [("intro", "Fees:", "", [2, 4]), ("15% if:\n- late [claim:2]\n- sent", "Fees:", []),
      ("- lost: 40% [claim:4]", "Fees:", [])]),
    ("Fees [claim:1]:\n- late\n- sent", [("Fees [claim:1]:\n- late\n- sent", "", [])]),
    # to an item further in, whose introduction it must not seem to be under,
    ("Fees:\n- late\n- 90%:\n  - lost [claim:4]",
     [("Fees:\n- late\n- 90%:\n  - lost [claim:4]", "", [])]),
    ("Fees:\n- 15% [claim:2] if:\n  - late", [("Fees:\n- 15% [claim:2] if:\n  - late", "", [])]),
    # an item without text introduces nothing
    ("- 90%:\n  - \n- lost [claim:4]", [("- 90%:\n- lost [claim:4]", "", [])]),
    # text over a title introduces all the lists with a title that follow
    ("Fees and terms:\n\n**Fees**\n- late [claim:2]\n- sent [claim:3]\n\n"
     "Free [claim:1].\n\n**Terms**\n- lost [claim:4]\n\nElse:\n- new [claim:1]",
     [("intro", "Fees and terms:", "", [2, 3, 4]), ("intro", "**Fees**", "Fees and terms:", [2, 3]),
      ("- late [claim:2]", "Fees and terms:\n**Fees**", []),
      ("- sent [claim:3]", "Fees and terms:\n**Fees**", []), ("Free [claim:1].\n\n**Terms**", "", []),
      ("- lost [claim:4]", "Fees and terms:", []), ("Else:\n- new [claim:1]", "", [])]),
    # a full sentence there is checked with what they all cite, but the items
    # are not read after it: the other lists' topics were held against them
    ("Fees and terms changed.\n\n**Fees**\n- late [claim:2]\n- sent [claim:3]\n\n"
     "**Terms**\n- lost [claim:4]",
     [("intro", "Fees and terms changed.", "", [2, 3, 4]),
      ("intro", "**Fees**", "Fees and terms changed.", [2, 3]),
      ("- late [claim:2]", "**Fees**", []), ("- sent [claim:3]", "**Fees**", []),
      ("**Terms**\n- lost [claim:4]", "", [])]),
    ("A 15% fee [claim:2]:\n\n**Cases**\n- late\n- lost [claim:4]",
     [("A 15% fee [claim:2]:", "", []),
      ("A 15% fee:\n**Cases**\n- late\n- lost [claim:4]", "", [2])]),
    ("A 15% fee [claim:2]:\n\n**Cases**\n- late",
     [("A 15% fee [claim:2]:\n**Cases**\n- late", "", [])]),
    # a cited full sentence stands on its own, with the title
    ("It is 15% [claim:2].\n\n## Late\n- or 90%",
     [("It is 15% [claim:2].\n\n## Late\n- or 90%", "", [])]),
    # a number put first by a line break is no marker, and a marker isn't
    # made to look like one by the line it comes to stand below
    ("The fee is\n90) if late [claim:2]", [("The fee is\n90) if late [claim:2]", "", [])]),
    ("Fees\n1. late [claim:2]\n2. sent [claim:3]",
     [("intro", "Fees", "", [2, 3]), ("1. late [claim:2]", "Fees", []),
      ("2. sent [claim:3]", "Fees", [])]),
    ("Fees\n\n2. sent [claim:3]", [("Fees\n\n2. sent [claim:3]", "", [])]),
    # an uncited item is checked with a cited one, as when a list was one sentence
    ("Fees:\n- late\n- sent [claim:3]\n- lost",
     [("Fees:\n- late\n- sent [claim:3]\n- lost", "", [])]),
    ("It is 15% [claim:2].\n- or 90%", [("It is 15% [claim:2].\n- or 90%", "", [])]),
])
def test_split_answer(answer, expected):
    units = [u for u in _split_answer(answer) if u.is_introduction or _parse_citations(u.text)]
    assert [(*["intro"] * u.is_introduction, u.text, u.introduction,
             [i for _, i in u.evidence]) for u in units] == expected
    assert (sorted(r for u in units for r in _parse_citations(u.text))
            == sorted(_parse_citations(answer)))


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
    units = [u for u in _split_answer(answer) if u.is_introduction or _parse_citations(u.text)]
    assert sorted(i for u in units for _, i in _parse_citations(u.text)) == cited
    checked = [f"{u.introduction}\n{u.text}" for u in units]
    for unit, text in zip(units, checked):
        assert not re.search(r"\d", stated_text(unit.text, unit.introduction))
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


def test_each_item_is_checked_against_its_own_claim_after_the_introduction(store, policy):
    llm = FakeLLM("The fee is 15% if returned:\n- late [claim:2]\n- by courier [claim:3]")
    result = query(store, llm, "refunds")
    assert [(c.is_introduction, c.claim_ids) for c in result.citations] == [
        (True, [2, 3]), (False, [2]), (False, [3])]
    assert result.claim_ids_used == [2, 3]
    (system, user), *items = llm.checks
    assert system.startswith(Q.VERIFY_INTRODUCTION_SYSTEM) and LIST_ITEM_RULE not in system
    assert "after 30 days" in user and "by courier" in user
    assert user.split("Introduction:")[1].split("\n")[0] == " The fee is 15% if returned:"
    for (system, user), span, other in zip(items, ("after 30 days", "by courier"),
                                           ("by courier", "after 30 days")):
        assert system.startswith(Q.VERIFY_WITH_CONTEXT_SYSTEM) and LIST_ITEM_RULE in system
        assert "A fee of 15% applies if the item is returned:" in user
        # read as in the answer: the introduction, then the item
        assert user.split("Sentence:")[1].startswith(" The fee is 15% if returned:\n- ")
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


class Judge(FakeLLM):
    """Rejects a check for each (kind, text) of ``wrong`` it matches: "intro"
    or "item", and what the prompt must contain."""

    def __init__(self, answer, *wrong):
        super().__init__(answer)
        self.wrong = wrong

    def complete_json(self, system, user, max_tokens=4096):
        super().complete_json(system, user, max_tokens)
        kind = "intro" if system.startswith(Q.VERIFY_INTRODUCTION_SYSTEM) else "item"
        bad = any(k == kind and t in user for k, t in self.wrong)
        return {"verdict": "PARTIAL" if bad else "GROUNDED", "reason": f"{kind} is wrong"}


def test_an_introduction_wrong_for_every_item_flags_them_all(store, policy):
    llm = Judge("The fee is 90% if:\n- late [claim:2]\n- by courier [claim:3]",
                ("intro", "90%"), ("item", "90%"))
    result = query(store, llm, "refunds")
    assert [c.verdict for c in result.citations] == ["PARTIAL"] * 3
    assert "[PARTIAL] `[claim:2]`" in result.answer and "[PARTIAL] `[claim:3]`" in result.answer


def test_an_introduction_wrong_for_one_item_flags_that_item(store, policy):
    # 15% is right for claim 2; claim 4's own words are right, but at 40%
    llm = Judge("The fee is 15% if:\n- late [claim:2]\n- lost by the buyer [claim:4]",
                ("item", "The fee is 15% if:\n- lost by the buyer [claim:4]"))
    result = query(store, llm, "refunds")
    assert [c.verdict for c in result.citations] == ["GROUNDED", "GROUNDED", "PARTIAL"]


def test_a_topic_no_item_covers_flags_the_introduction_alone(store, policy):
    llm = Judge("Fees and gift cards:\n- late: 15% [claim:2]\n- lost: 40% [claim:4]",
                ("intro", "gift cards"))
    result = query(store, llm, "refunds")
    intro = result.citations[0]
    assert (intro.sentence, intro.is_introduction) == ("Fees and gift cards:", True)
    assert [c.verdict for c in result.citations] == ["PARTIAL", "GROUNDED", "GROUNDED"]
    # it has no citation to be named by, so the flag says what it is
    assert result.answer.endswith(
        "**Verifier flags:**\n- [PARTIAL] the line introducing a list "
        "(checked against claims 2, 4) — intro is wrong\n  > Fees and gift cards:")
    # and it stays flagged when served from the cache
    again = query(store, llm, "refunds")
    assert again.from_cache and again.answer == result.answer


def test_an_introduction_gets_no_evidence_from_uncitable_claims(store, policy):
    store.conn.execute("UPDATE claims SET status = 'retracted' WHERE id = 4")
    answer = "Fees:\n- late [claim:2]\n- lost [claim:4]"
    llm = FakeLLM(answer)
    result = query(store, llm, "refunds")
    assert [c.verdict for c in result.citations] == ["GROUNDED", "GROUNDED", "UNCITABLE"]
    assert result.citations[0].claim_ids == [2]
    assert all("damaged" not in user for _, user in llm.checks)
    # nothing left to check it against: flagged without asking
    store.conn.execute("UPDATE claims SET status = 'retracted' WHERE id = 2")
    llm = FakeLLM(answer)
    result = query(store, llm, "refunds", use_cache=False)
    assert [c.verdict for c in result.citations] == ["UNGROUNDED", "UNCITABLE", "UNCITABLE"]
    assert llm.checks == []
    # without the verifier only what can't be cited is reported
    result = query(store, llm, "refunds", verify=False)
    assert [c.is_introduction for c in result.citations] == [False, False]


def test_an_answer_whose_introduction_check_failed_is_not_cached(store, policy):
    class Fails(FakeLLM):
        def complete_json(self, system, user, max_tokens=4096):
            if system.startswith(Q.VERIFY_INTRODUCTION_SYSTEM):
                raise RuntimeError("503")
            return super().complete_json(system, user, max_tokens)

    result = query(store, Fails("Fees:\n- late [claim:2]\n- lost [claim:4]"), "refunds")
    assert [c.verdict for c in result.citations] == ["ERROR", "GROUNDED", "GROUNDED"]
    assert not query(store, FakeLLM(), "refunds").from_cache


def test_one_extra_check_per_list(store, policy):
    llm = FakeLLM("Fees:\n1. 15% if:\n   - late [claim:2]\n   - sent [claim:3]\n"
                  "2. 40% if lost [claim:4]")
    query(store, llm, "refunds")
    intros = [u for s, u in llm.checks if s.startswith(Q.VERIFY_INTRODUCTION_SYSTEM)]
    assert len(llm.checks) == 5 and len(intros) == 2
    # each is checked for what it says itself: the outer line is checked on its
    # own and with every item, and its topics are not held against the inner one
    assert "Introduction: Fees:\n" in intros[0]
    assert "Introduction: 15% if:\n" in intros[1] and "Fees:" not in intros[1]
    assert not any(LIST_ITEM_RULE in s for s, _ in llm.checks
                   if s.startswith(Q.VERIFY_INTRODUCTION_SYSTEM))
    items = [u for s, u in llm.checks if not s.startswith(Q.VERIFY_INTRODUCTION_SYSTEM)]
    assert all("Sentence: Fees:\n" in u for u in items)
    assert sum("Fees:\n15% if:" in u for u in items) == 2
    assert "damaged" in intros[0] and "damaged" not in intros[1]


def test_items_and_introductions_can_rest_on_concepts(store, policy):
    cid = store.add_concept("refund", "Late returns cost 15%.", "summary", 0.9,
                            [(2, "premise")])
    store.update_concept_status(cid, "active")
    llm = FakeLLM(f"Refund fees:\n- late: 15% [concept:{cid}]\n- lost: 40% [claim:4]")
    result = query(store, llm, "refunds")
    assert (result.citations[0].claim_ids, result.citations[0].concept_ids) == ([4], [cid])
    assert "after 30 days" in llm.checks[0][1] and "damaged" in llm.checks[0][1]
    system, user = llm.checks[1]
    assert system.startswith(Q.VERIFY_CONCEPT_SYSTEM) and LIST_ITEM_RULE in system
    assert "Refund fees:" in user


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
    assert [c.verdict for c in result.citations] == ["UNCERTAIN", "UNGROUNDED", "UNCERTAIN"]
    llm = FakeLLM(answer)
    query(store, llm, "refunds", use_cache=False)
    assert "1. 90% if:\n  - late\n2. lost: 40% [claim:4]" in llm.checks[1][1]
    assert "90%" not in llm.checks[0][1] and "90%" not in llm.checks[2][1]


@pytest.mark.parametrize("answer,verdicts", [
    # 40% is only in claim 4's text and 15% only in claim 2's
    ("Fees of 15% and 40%:\n- late [claim:2]\n- lost [claim:4]", ["UNCERTAIN"] * 3),
    ("Fees of 15% and 90%:\n- late [claim:2]\n- lost [claim:4]",
     ["UNGROUNDED", "UNCERTAIN", "UNCERTAIN"]),
    ("No fee applies:\n- late [claim:2]\n- lost [claim:4]",
     ["UNGROUNDED", "UNCERTAIN", "UNCERTAIN"]),
    # an item's own number is checked as ever, even if the introduction has it too
    ("Fees of 90%:\n- late: 90% [claim:2]\n- lost: 40% [claim:4]",
     ["UNGROUNDED", "UNGROUNDED", "UNCERTAIN"]),
    # an item restating its span is not enough: the introduction may be wrong
    ("The fee is 40% if:\n2) after 30 days [claim:2]\n- lost by the buyer [claim:4]",
     ["UNCERTAIN"] * 3),
])
def test_layered_verifier_on_lists(store, policy, answer, verdicts):
    result = query(store, FakeLLM(answer), "refunds", verifier=LayeredVerifier(None))
    assert [c.verdict for c in result.citations] == verdicts


def test_layered_verifier_tells_the_llm_about_the_list(store, policy):
    llm = FakeLLM("Fees of 15% and 40%:\n- late [claim:2]\n- lost [claim:4]", "SUPPORTED")
    result = query(store, llm, "refunds", verifier=LayeredVerifier(llm))
    assert [c.verdict for c in result.citations] == ["GROUNDED"] * 3
    (intro, seen), (item, user), _ = llm.checks
    assert INTRODUCES_LIST_RULE in intro and LIST_ITEM_RULE not in intro
    assert "after 30 days" in seen and "damaged" in seen
    assert LIST_ITEM_RULE in item and INTRODUCES_LIST_RULE not in item
    assert "40" in user.split("A lexical check noted")[1].split("\n")[0]


# ---------- language ----------

def test_the_answer_is_asked_for_in_the_questions_language(store, policy):
    llm = FakeLLM()
    query(store, llm, "Quanto costa il refund?")
    system, user = llm.synthesis[0]
    assert "in the language of the question" in system
    assert user.endswith("in the language of the question: Quanto costa il refund?")
