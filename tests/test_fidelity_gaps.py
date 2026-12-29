"""What the fidelity checker used to miss or get wrong: a negation just
outside the quote, numbers written as words."""
from __future__ import annotations

import pytest

from citefall.db import Store
from citefall.fidelity import check_fidelity, passage
from citefall.verifier import LayeredVerifier


def _dropped(text, quote, claim):
    at = text.index(quote)
    p = passage(text, at, at + len(quote))
    return [i.value for i in check_fidelity(claim, p.span, p.context, p.lead_in, p.around)
            if i.direction == "dropped"]


# ---------- a negation just outside the quote ----------

@pytest.mark.parametrize("text,quote,claim", [
    ("I soci non hanno diritto al rimborso.", "diritto al rimborso",
     "hanno diritto al rimborso"),
    ("I soci non hanno mai avuto alcun diritto al rimborso.", "diritto al rimborso",
     "I soci hanno diritto al rimborso."),
    ("I soci non hanno più diritto al rimborso.", "diritto al rimborso", "hanno diritto al rimborso"),
    ("I soci non hanno, salvo eccezioni, diritto al rimborso.", "diritto al rimborso",
     "hanno diritto al rimborso"),
    ("I soci non hanno diritto al rimborso, ma hanno diritto a uno sconto.",
     "diritto al rimborso", "I soci hanno diritto al rimborso."),
    ("La società non rimborsa le spese di viaggio.", "le spese di viaggio",
     "La società rimborsa le spese di viaggio."),
    ("Nessun socio ha diritto al rimborso.", "ha diritto al rimborso",
     "Il socio ha diritto al rimborso."),
    ("Non è vero che i soci hanno diritto al rimborso.", "i soci hanno diritto al rimborso",
     "I soci hanno diritto al rimborso."),
    ("Il rimborso del biglietto non è dovuto.", "Il rimborso del biglietto",
     "Il rimborso del biglietto è dovuto."),
    ("Members are not entitled to a refund.", "entitled to a refund", "are entitled to a refund"),
    ("Members don't currently have the right to a refund.", "right to a refund",
     "Members have the right to a refund."),
    ("Members are not, in any case, entitled to a refund.", "entitled to a refund",
     "Members are entitled to a refund."),
    ("Members have no right to a refund.", "right to a refund", "have the right to a refund"),
    ("No member is entitled to a refund.", "is entitled to a refund",
     "A member is entitled to a refund."),
    ("Refunds on tickets are not granted.", "Refunds on tickets", "Refunds on tickets are granted."),
])
def test_a_claim_that_loses_the_negation_before_its_quote_is_flagged(text, quote, claim):
    assert len(_dropped(text, quote, claim)) == 1


@pytest.mark.parametrize("text,quote,claim", [
    # about another clause
    ("Chi non paga entro 30 giorni perde il diritto al rimborso.", "perde il diritto al rimborso",
     "Il diritto al rimborso si perde dopo 30 giorni."),
    ("Page size is fixed at 50 items and cannot be configured.", "fixed at 50 items",
     "Page size is fixed at 50 items."),
    ("Members who have not paid lose the right to vote.", "lose the right to vote",
     "Late members lose the right to vote."),
    ("Refunds go to members, not guests.", "Refunds go to members", "Refunds go to members."),
    ("No member may lend the card, which is valid for one year.", "valid for one year",
     "The member card is valid for one year."),
    # the same word, denied of something else
    ("Cursors are not supported in v1; offsets are supported.", "offsets are supported",
     "Offsets are supported."),
    ("Chi non è socio paga 10 euro, mentre il socio entra gratis.", "entra gratis",
     "Il socio entra gratis."),
    ("I soci non hanno diritto di voto, ma hanno diritto a uno sconto.", "diritto a uno sconto",
     "I soci hanno diritto a uno sconto."),
    # not denials
    ("Non solo i soci hanno diritto al rimborso.", "hanno diritto al rimborso",
     "I soci hanno diritto al rimborso."),
    ("Not only members are entitled to a refund.", "entitled to a refund",
     "Members are entitled to a refund."),
    ("Members and non-members are entitled to a refund.", "entitled to a refund",
     "Members are entitled to a refund."),
    ("Whether or not members pay, a refund is due.", "a refund is due",
     "Members are due a refund."),
    ("La pagina mostra non più di 50 elementi.", "50 elementi", "La pagina mostra 50 elementi."),
    ("| a | `None` |\n| b | `Answer` |", "`Answer`", "b returns an answer"),
    # it holds, with a condition
    ("Refunds are not paid until 30 days after the return.", "30 days after the return",
     "Refunds are paid 30 days after the return."),
    ("Refunds are not granted unless the item is damaged.", "the item is damaged",
     "Refunds are granted if the item is damaged."),
    ("Il rimborso non spetta se non ai soci.", "ai soci", "Il rimborso spetta ai soci."),
    ("Members are entitled to a refund unless they are late.", "entitled to a refund",
     "Members are entitled to a refund."),
    # the claim keeps it
    ("I soci non hanno diritto al rimborso.", "diritto al rimborso",
     "I soci non hanno diritto al rimborso."),
])
def test_a_negation_about_something_else_is_not_flagged(text, quote, claim):
    assert _dropped(text, quote, claim) == []


def test_the_claim_is_stored_and_queued(tmp_path):
    store = Store(tmp_path / "t.db")
    text = "Premessa. I soci non hanno diritto al rimborso. Altro."
    sid = store.add_source("s.txt", text)
    at = text.index("diritto")
    cid = store.add_claim(sid, "soci", "hanno", "diritto al rimborso", at,
                          at + len("diritto al rimborso"), 0.9)
    assert store.get_claim(cid)["status"] == "active"
    assert store.open_claim_review(cid, "fidelity")
    assert [i.direction for i in store.check_claim_fidelity(cid)] == ["dropped"]
    store.close()


def test_a_dropped_negation_never_rejects_a_sentence():
    r = LayeredVerifier().verify("I soci hanno diritto al rimborso.",
                                 "I soci non hanno diritto al rimborso")
    assert r.verdict == "UNCERTAIN"
