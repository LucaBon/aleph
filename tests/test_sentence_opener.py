"""A word is no entity when only its place in the sentence capitalizes it.
A name that opens a sentence still is: a wrong subject is what the entity
check is for."""
from __future__ import annotations

import pytest

from citefall.fidelity import check_fidelity

SPAN = "3) l'avere agito per motivi futili"
FEE = "the fee was raised by the board"


def _entities(claim: str, span: str) -> list[str]:
    return [i.value for i in check_fidelity(claim, span) if i.kind == "entity"]


@pytest.mark.parametrize("claim, span", [
    # verb forms
    ("Costituisce aggravante l'avere agito per motivi futili", SPAN),
    ("Stabiliscono aggravanti i motivi futili", SPAN),
    ("Trattandosi di motivi futili, avere agito", SPAN),
    # a verb, shown by the article after it
    ("Raises the fee", FEE),
    ("Requires an increase", FEE),
    ("Prevede un aumento", "un aumento è previsto"),
    ("Aggrava il reato avere agito per motivi futili", SPAN),
    # function words
    ("Nei motivi futili", SPAN),
    ("Chiunque avere agito", SPAN),
    ("Quest'ultimo ha agito", SPAN),
    ("Durante il giudizio", "nel giudizio"),
    ("Salvo che il fatto", "il fatto"),
    ("Subsequent fee", FEE),
    ("Every fee was raised", FEE),
    ("Don't raise it", "do not raise it"),
    ("Prior to that, the fee was raised", FEE),
])
def test_opening_word_is_not_an_entity(claim, span):
    assert _entities(claim, span) == []


@pytest.mark.parametrize("before", [
    "The fee was raised. ", "Fee: ", '"', "«", "- ", "3) ", "1. **", "the fee\n", "The fee? ",
])
def test_every_place_a_sentence_can_open(before):
    assert _entities(f"{before}Raises the fee", FEE + " 1 3") == []
    assert _entities(f"{before}Anthropic raised", FEE + " 1 3") == ["Anthropic"]


@pytest.mark.parametrize("name", [
    "Anthropic", "Marco", "Rosa", "Apple", "Costa", "Milano", "Will", "May Smith", "Dalla",
    "Salvo", "Durante", "Secondo", "Prima", "Orlando", "Cesare", "Roversi", "Entebbe", "Boeing",
    "Alfred", "Williams", "Target", "Case", "Norma", "ISTAT", "NATO", "OpenAI", "Goldman Sachs",
    "Rosa Bianchi", "D'Angelo", "Next",
])
@pytest.mark.parametrize("rest", [
    "raised the fee", "paid", "has raised it", "ha pagato", "la paga", "l'ha pagata", "a marzo paga",
    "il 3 marzo ha pagato", "the following year raised the fee", "il mese scorso ha pagato",
    "the company has raised the fee",
])
def test_a_name_that_opens_the_sentence_is_flagged(name, rest):
    if name in ("Durante", "Secondo", "Prima") and rest.startswith(("la ", "l'", "il ")):
        pytest.skip("reads as the preposition: a known limit")
    found = _entities(f"{name} {rest}", FEE)
    # "May" alone is the month, for the date check.
    assert set(found) == {name.replace("D'", "")} or set(found) == set(name.split()) - {"May"}


def test_only_the_opening_word_is_excused():
    assert _entities("the fee, Every raised", FEE) == ["Every"]
    assert _entities("Mr. Every raised the fee", "mr. x raised the fee") == ["Every"]
    assert _entities("Every fee was raised by Every", FEE) == ["Every"]
    # A common noun may be the wrong subject.
    assert _entities("Landlords raised the fee", "tenants raised the fee") == ["Landlords"]


def test_a_name_after_the_opening_word_is_still_flagged():
    assert _entities("Raises the Anthropic fee", FEE) == ["Raises", "Anthropic"]
    assert _entities("Nei casi di Anthropic", "nei casi") == ["Anthropic"]
