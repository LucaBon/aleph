"""A negation in the line introducing a list: does it deny the items?"""
from __future__ import annotations

import pytest

from citefall.fidelity import check_fidelity, passage


def _dropped(lead_in, item, claim):
    text = f"{lead_in}\n- {item}\n- something else"
    at = text.index(item, len(lead_in))
    p = passage(text, at, at + len(item))
    assert p.lead_in
    return [i.value for i in check_fidelity(claim, p.span, p.context, p.lead_in, p.outside_span)
            if i.direction == "dropped"]


@pytest.mark.parametrize("lead_in", [
    "The following is not allowed:",
    "The following is not allowed, even with permission:",
    "That is not allowed, even for members:",
    "Not allowed unless authorised:",
    "Not allowed until further notice:",
    "Not allowed (see art. 5):",
    "None of these is allowed:",
    "There is no charge for:",
    "Items that are not allowed on site:",
    "Persons who are not entitled to a refund, by law:",
    "If you are a member, you cannot:",
    "Unless not applicable, the following is not allowed:",
    "Members are not only late, they also cannot:",
    "A fee applies if the item is not returned:",
    "A refund is due to members who have not:",
    "Members may enter without:",
    "Members may enter without the following documents:",
    "The following are not allowed, but may be authorised:",
    "Things that are not allowed are:",
    "The cases where no refund is due are the following:",
    "Cases where no refund is due:",
    "Le condotte che non sono consentite sono le seguenti:",
    "Non è consentito:",
    "Non è consentito se non autorizzato:",
    "Non è consentito prima delle otto:",
    "Non hanno diritto al rimborso:",
    "Non hanno, salvo eccezioni, diritto al rimborso:",
    "Non hanno invece diritto al rimborso:",
    "Non hanno diritto al rimborso, salvo diverso accordo:",
    "Non sono punibili:",
    "Se il fatto è lieve, non sono punibili:",
    "Quando non è grave il fatto, non sono punibili:",
    "Casi in cui non spetta il rimborso:",
    "In nessun caso è consentito:",
])
def test_a_negation_of_the_clause_the_list_completes_is_flagged(lead_in):
    # the claim doesn't repeat the denied word
    assert len(_dropped(lead_in, "smoking indoors", "smoking indoors is fine")) == 1


def test_a_negation_introducing_an_outer_list_denies_the_inner_items():
    text = "Not allowed:\n- on site:\n  - smoking"
    at = text.index("smoking")
    p = passage(text, at, at + 7)
    assert p.lead_in == "Not allowed:\n- on site:"
    assert check_fidelity("smoking is fine", p.span, p.context, p.lead_in)[0].value == "Not"


@pytest.mark.parametrize("lead_in", [
    "Members who do not cancel get:",
    "Members who do not cancel within 30 days are entitled to:",
    "Members, who have not paid, get:",
    "Unless not applicable, members get:",
    "If they do not pay, or do not cancel, members get:",
    "If you do not cancel you get:",
    "If no refund is due you get:",
    "Not being guests, members get:",
    "Members get not only a card but also:",
    "The section on use without an invitation would:",
    "Not only members get:",
    "Whether or not they pay, members get:",
    "Members get (if not late) the following:",
    "Members get, for no more than 30 days:",
    "For non-obvious cases, members get:",
    "Without an invitation, members get:",
    "At no extra cost members get:",
    "Fees are not refundable; they cover:",
    "Refunds are not automatic, but members get:",
    "Refunds are not granted unless:",
    "Refunds are not granted unless the item is:",
    "Refunds are not granted unless one of the following applies:",
    "Defaults to `None`. When `None`, returns:",
    "Attenuano la pena, quando non ne sono elementi essenziali, le circostanze seguenti:",
    "Se il fatto non costituisce più grave reato, è punito chi:",
    "Chi non disdice riceve:",
    "I non residenti ricevono:",
    "I soci che non hanno disdetto ricevono:",
    "Chiunque, non essendo socio, riceve:",
    "Non solo i soci ricevono:",
    "I soci ricevono, per non più di 30 giorni:",
    "I soci ricevono, per un periodo non superiore a 30 giorni:",
    "Il rimborso non spetta se non:",
    "Il rimborso non spetta, salvo:",
    "Confronta il testo, senza eccezioni:",
])
def test_a_negation_of_another_clause_is_not_flagged(lead_in):
    assert _dropped(lead_in, "a full refund", "a full refund") == []


@pytest.mark.parametrize("lead_in,claim", [
    ("Members who do not cancel get:", "Members who cancel get a full refund."),
    ("If the item is not damaged, members get:", "If the item is damaged, members get a full refund."),
    ("Quando il socio non disdice, spetta:", "Se il socio disdice, spetta a full refund."),
])
def test_a_side_clause_the_claim_turns_around_is_flagged(lead_in, claim):
    assert _dropped(lead_in, "a full refund", claim) == ["non" if "Quando" in lead_in else "not"]


def test_a_claim_that_keeps_the_negation_is_not_flagged():
    assert _dropped("Non sono punibili:", "i minori", "I minori non sono punibili.") == []


def test_a_side_clause_does_not_hide_a_negation_in_the_item():
    assert _dropped("If not late, members get:", "no refund", "Members get a refund") == ["no"]
