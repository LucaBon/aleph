""""No, X is not Y" answers a question: its "No" adds no negation to one the
source states. "No, X is Y" still counts as a denial, and so does "no refund"."""
from __future__ import annotations

import importlib

import pytest

from citefall.db import Store
from citefall.fidelity import check_fidelity
from citefall.query import query
from citefall.verifier import LayeredVerifier
from citefall.views import check_view

Q = importlib.import_module("citefall.query")

IT = "il tradimento non integra l'attenuante della provocazione"
EN = "Betrayal is not a mitigating factor"


def _added(claim: str, span: str) -> bool:
    return any(i.kind == "negation" and i.direction == "added" for i in check_fidelity(claim, span))


RIGHT = [
    (f"No, {IT}.", IT),
    (f"No, {EN[0].lower()}{EN[1:]}.", EN),
    ("No, betrayal isn't a mitigating factor", EN),
    (f"**No.** {IT}", IT),
    (f"No — {EN}", EN),
    (f"Risposta: no, {IT}", IT),
    (f"In breve, no, {IT}", IT),
    (f"In sintesi:\n- No, {IT}", IT),
    ("No, there is no refund for late items", "There is no refund for late items"),
    ("No, if the item is late, no refund is due", "No refund is due if the item is late"),
    ("No, 5 members did not pay", "5 members did not pay"),
    ("No, il socio non merita il rimborso", "il socio non merita il rimborso"),
    ("No, il fatto non è punibile", "il fatto non è punibile"),
    ("No, la Corte ha stabilito che il tradimento non integra l'attenuante", f"La Corte: {IT}"),
]


@pytest.mark.parametrize("claim, span", RIGHT)
def test_answer_particle_adds_no_negation(claim, span):
    assert not _added(claim, span)
    assert LayeredVerifier(None).verify(claim, span).verdict != "UNSUPPORTED"


AFFIRMED = [  # the source says the rest word for word, so "No" may be the wrong answer
    "Betrayal is a mitigating factor",
    "Betrayal is a mitigating factor, not an excuse",
    "È un'attenuante, non una scusante",
    "The limit is 5 and not 6",
    "The fee is due and is not waived",
    "The fee is due, and members are not fined",
    "The fee is due but members are not fined",
    "The fee is due because the item is not late",
    "The fee is due, which is not waived",
    "The fee is due. It is not waived",
    "Members who do not pay get a refund",
    "If members do not pay, they get a refund",
    "Members get a refund without asking",
    "I non soci pagano la quota",
    "Il colpevole ha commesso un delitto non colposo",
    "Aggrava il reato l'uso di armi non dichiarate",
]


@pytest.mark.parametrize("source", AFFIRMED)
def test_no_before_an_affirmation_still_counts(source):
    assert not _added(source, source)
    assert _added(f"No, {source[0].lower()}{source[1:]}", source)


@pytest.mark.parametrize("claim, span", [
    ("No, il tradimento non integra l'attenuante", "il tradimento integra l'attenuante"),
    ("No, betrayal is not a mitigating factor", "Betrayal is a mitigating factor"),
    ("No, il tradimento integra l'attenuante", IT),  # contradicts the source
    ("No refund is due", "A refund is due"),
    ("No.", "Members get a refund"),
    ("Members pay. No, they pay twice", "Members pay. They pay twice"),
])
def test_wrong_sentences_are_still_rejected(claim, span):
    assert _added(claim, span)
    assert LayeredVerifier(None).verify(claim, span).verdict == "UNSUPPORTED"


def test_other_errors_after_the_particle_are_still_rejected():
    span = "The fee of 15% is not refundable"
    assert LayeredVerifier(None).verify("No, the fee of 15% is not refundable", span).verdict == "UNCERTAIN"
    assert LayeredVerifier(None).verify("No, the fee of 40% is not refundable", span).verdict == "UNSUPPORTED"


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    sid = s.add_source("a.txt", f"{EN}.")
    s.add_claim(sid, "betrayal", "is not", "a mitigating factor", 0, len(EN), 0.9)
    yield s
    s.close()


class FakeLLM:
    """Writes ``answer`` and supports whatever reaches it."""

    def __init__(self, answer):
        self.answer, self.checks = answer, 0

    def complete(self, system, user, max_tokens=2048):
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        self.checks += 1
        return {"verdict": "SUPPORTED", "reason": "r"}


@pytest.mark.parametrize("answer, verdict, checks", [
    ("No, betrayal is not a mitigating factor [claim:1].", "GROUNDED", 1),
    ("No, betrayal is a mitigating factor [claim:1].", "UNGROUNDED", 0),
])
def test_ask_and_view_cache(store, answer, verdict, checks):
    llm = FakeLLM(answer)
    r = query(store, llm, "is betrayal a mitigating factor?", verifier=LayeredVerifier(llm))
    assert [c.verdict for c in r.citations] == [verdict]
    assert llm.checks == checks
    # without an LLM nothing confirms the sentence, but nothing refuses it either
    assert check_view(store, answer)[0]["verdict"] == ("UNCERTAIN" if checks else "UNSUPPORTED")
