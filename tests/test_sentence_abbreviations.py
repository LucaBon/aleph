"""The sentence around a quote goes on after an abbreviation, and still ends
where a sentence does, also when its last word is an abbreviation."""
from __future__ import annotations

import pytest

from citefall.db import Store
from citefall.fidelity import _context_window_v2, check_fidelity, context_window, passage
from citefall.ingest import _locate_joined_quote
from citefall.query import query

CASS = ('1. Cass. pen. Sez. V, sentenza n. 2725/2020: "il tradimento non integra l\'attenuante della '
        'provocazione" di cui all\'art. 62 n. 2 c.p. e non giustifica una riduzione della pena per '
        'reati quali gli atti persecutori (stalking). Il coinvolgimento di un terzo non rileva.')


def _sentence(text: str, span: str) -> str:
    at = text.index(span)
    return passage(text, at, at + len(span)).sentence


@pytest.mark.parametrize("text", [
    "Il fatto di cui all'art. 62 n. 2 c.p. e all'art. 5 non rileva qui.",
    "The rule in e.g. Smith vs. Jones, at p. 12 and No. 5, applies to Dr. Brown here.",
    "Members pay approx. 50 euros, i.e. $5 a month, from Dec. 2019 to 5 p.m. on the last day.",
    "La riforma del D.L. 93/2013, vol. II, cfr. Rossi, conferma quanto dice il prof. Bianchi qui.",
    "Items such as boxes, etc. are returned by Acme Inc. at its own expense.",
    'He asked "why?" and left without a word.',
    "Come previsto dall'art.\n62 del codice, la pena è ridotta.",
    "- fees, taxes, etc. and fines",
])
def test_a_stop_inside_a_sentence(text):
    last = text.split()[-1]
    assert _sentence(f"Before it. {text} After it." if text[0] != "-" else text, last) == text


@pytest.mark.parametrize("first, second", [
    ("La pena è quella dell'art. 577 c.p.", "La separazione non rileva."),
    ("It is sold by Acme Inc.", "Members pay 5 euros."),
    ("They return boxes, etc.", "Members pay 5 euros."),
    ("The shop closes at 5 p.m.", "Members pay 5 euros."),
    ("The answer is no.", "Members pay 5 euros."),
    ("It is sent at no cost.", "5 members pay."),
    ("The letter was sent.", "5 members pay."),
    ("The limit is 5.", "10 members pay."),
    ("They chose plan B.", "Members pay 5 euros."),
    ("It is a work of art.", "I paid 5 euros."),
    ("Is it due?", "5 members pay."),
    ("The fee rose.", "iPhone users pay."),
    ("See the source.", "[authority.py](a.py) has it."),
    ("Ai sensi dell'art. 62 c.p.", '"Non è punibile" chi agisce così.'),
    ("Ai sensi dell'art. 62 c.p.\n", "b) fatto ingiusto altrui"),
    ("the fee is due.", "members pay it."),  # a text without capitals
])
def test_a_stop_that_ends_a_sentence(first, second):
    text = f"{first} {second}"
    assert _sentence(text, first.split()[0]) == first.strip()
    assert _sentence(text, second.split()[-1]) == second


def test_a_span_over_two_sentences_and_paragraphs():
    text = "One is art. 5 c.p. and two. Three is four. Five.\n\nSix c.p. and seven."
    assert _sentence(text, "two. Three") == "One is art. 5 c.p. and two. Three is four."
    assert _sentence(text, "seven") == "Six c.p. and seven."
    assert _sentence(text, "Five") == "Five."


def test_wrong_facts_from_the_next_sentence_are_still_caught():
    """The next sentence must not lend its number, nor its negation."""
    text = ("Zero. Uno. La pena dell'art. 577 c.p. è di 24 anni ai sensi del c.p. La separazione non la "
            "riduce sotto i 21 anni. Fine.")
    at = text.index("è di 24 anni")
    sentence = passage(text, at, at + 12).sentence
    assert "21" not in sentence and "577" in sentence
    assert [i.value for i in check_fidelity("La pena è di 21 anni", "è di 24 anni", sentence)] == ["21"]
    assert [i.direction for i in check_fidelity("La pena non è di 24 anni", "è di 24 anni", sentence)
            ] == ["added"]


def test_a_dropped_negation_before_an_abbreviation_is_caught():
    text = "Members are not, under art. 5 c.p. or any rule, entitled to a refund."
    at = text.index("entitled to a refund")
    p = passage(text, at, at + 20)
    issues = check_fidelity("Members are entitled to a refund", p.span, p.context, p.lead_in,
                            p.outside_span)
    assert [(i.kind, i.direction) for i in issues] == [("negation", "dropped")]


def test_stored_windows_do_not_change():
    at = CASS.index("non giustifica")
    assert context_window(CASS, at, at + 14) == _context_window_v2(CASS, at, at + 14)
    assert _context_window_v2(CASS, at, at + 14, radius=0)[0] == CASS.index("e non giustifica")


def test_a_quote_joined_across_an_abbreviation():
    quote = "il tradimento [...] non giustifica una riduzione della pena"
    lo, hi = _locate_joined_quote(CASS, quote, 0, len(CASS))
    assert CASS[lo:hi].startswith("il tradimento non integra")
    assert CASS[lo:hi].endswith("riduzione della pena")
    assert _locate_joined_quote(CASS, "il tradimento [...] un terzo non rileva", 0, len(CASS)) is None


class FakeLLM:
    def complete(self, system, user, max_tokens=2048):
        return "Il tradimento non giustifica una riduzione della pena [claim:1]."

    def complete_json(self, system, user, max_tokens=4096):
        self.check = user
        return {"verdict": "GROUNDED" if "il tradimento" in user else "PARTIAL", "reason": "r"}


def test_ask_shows_the_verifier_the_whole_sentence(tmp_path):
    store, llm = Store(tmp_path / "t.db"), FakeLLM()
    try:
        sid = store.add_source("cass.txt", CASS)
        lo, hi = CASS.index("non giustifica"), CASS.index(". Il coinvolgimento")
        store.add_claim(sid, "tradimento", "non giustifica", "una riduzione della pena", lo, hi, 0.9)
        r = query(store, llm, "il tradimento giustifica una riduzione della pena?")
        assert [c.verdict for c in r.citations] == ["GROUNDED"]
        assert "il coinvolgimento" not in llm.check.lower()
    finally:
        store.close()
