"""What the fidelity checker used to miss or get wrong: a negation just
outside the quote, numbers written as words."""
from __future__ import annotations

import pytest

from citefall.db import Store
from citefall.fidelity import check_fidelity, passage
from citefall.numwords import number_words
from citefall.verifier import LayeredVerifier


def _dropped(text, quote, claim):
    at = text.index(quote)
    p = passage(text, at, at + len(quote))
    return [i.value for i in check_fidelity(claim, p.span, p.context, p.lead_in, p.outside_span)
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


# ---------- numbers written as words ----------

@pytest.mark.parametrize("text,values", [
    ("ventiquattro a trenta anni", [24, 30]),
    ("ventuno, ventitré, trentotto, centoventi, centotto, duemila", [21, 23, 38, 120, 108, 2000]),
    ("duemilacinquecento; tre mila; due milioni cinquecentomila; mille", [2500, 3000, 2500000, 1000]),
    ("twenty-four to thirty", [24, 30]),
    ("one hundred and five, two thousand five hundred, a million", [105, 2500, 1000000]),
    ("between two hundred and three hundred", [200, 300]),
    ("five six", [5, 6]),
    ("cinque per cento", [5]),
    ("weekend, tension, dueling, seicentesco, millesimato", []),
])
def test_number_words(text, values):
    assert [n.value for n in number_words(text) if not n.ambiguous] == values


def test_ordinals_and_words_that_may_not_be_numbers():
    assert [(n.value, n.ordinal) for n in number_words("il ventitreesimo e il terzo, the twenty-first")
            ] == [(23, True), (3, True), (21, True)]
    for text in ("se sei socio", "una pagina e un rigo", "uno di loro", "no one, one of them",
                 "is due to 3 errors", "no one and one"):
        assert all(n.ambiguous for n in number_words(text)), text
    for text in ("da uno a cinque anni", "one to five", "sei o sette", "uno o due"):
        assert not any(n.ambiguous for n in number_words(text)), text


@pytest.mark.parametrize("sentence,span", [
    ("La pena va da 24 a 30 anni.", "la reclusione da ventiquattro a trenta anni"),
    ("La pena va da ventiquattro a trenta anni.", "la reclusione da 24 a 30 anni"),
    ("La pena è di almeno 21 anni.", "non inferiore ad anni ventuno"),
    ("La pena va da 1 a 6 anni.", "la reclusione da uno a sei anni"),
    ("Dura 6 mesi.", "dura sei mesi"),
    ("Costa 2500 euro.", "costa duemilacinquecento euro"),
    ("Costa il 5%.", "costa il cinque per cento"),
    ("It lasts twenty-four days.", "lasts 24 days"),
    ("It lasts 1 year.", "lasts one year"),
    ("It ran on eight GPUs.", "ran on 8 GPUs"),
    ("It returns 1 item.", "returns one item"),
    ("Vale il comma 2.", "vale il secondo comma"),
    ("Valgono i commi 2 e 4.", "di cui al secondo e al quarto comma"),
    ("See the 2nd paragraph.", "see the second paragraph"),
    # seconds, or an ordinal
    ("The timeout is 30 seconds.", "There is a thirty-second timeout."),
    ("The timeout is 20 seconds.", "Requests have a twenty second timeout."),
    ("It lasts 60 seconds, then 90 seconds.", "a sixty-second or ninety second wait"),
    ("The limit is 120 seconds.", "a one hundred twenty second limit"),
    ("It has a thirty-second timeout.", "the timeout is 30 seconds"),
    ("The 22nd amendment.", "the twenty-second amendment"),
    ("The twenty-second amendment.", "the 22nd amendment"),
])
def test_a_number_is_the_same_in_words_and_in_digits(sentence, span):
    assert [i for i in check_fidelity(sentence, span) if i.kind in ("number", "unit")] == []


@pytest.mark.parametrize("sentence,span", [
    ("La pena è di 24 anni.", "la pena è di ventitré anni"),
    ("La pena è di ventitré anni.", "la pena è di 24 anni"),
    ("La pena è di ventitré anni.", "la pena è di ventiquattro anni"),
    ("La pena va da due a cinque anni.", "da uno a cinque anni"),
    ("Dura 6 mesi.", "dura sette mesi"),
    ("Dura 6 mesi.", "se sei socio, dura sette mesi"),   # "you are"
    ("Costa 1 euro.", "una tessera costa 3 euro"),       # an article
    ("It costs 1 dollar.", "one of them costs 3 dollars"),
    ("It takes 2 days.", "payment is due in 3 days"),     # English "due"
    ("It takes 2 days.", "the second try takes 3 days"),  # an ordinal, another noun
    ("Vale il comma 3.", "vale il secondo comma"),
    ("Vale il comma 2.", "secondo il comma 5"),            # "according to"
    ("It lasts twenty-four days.", "lasts 42 days"),
    ("The timeout is 32 seconds.", "There is a thirty-second timeout."),
    ("The 32-second timeout.", "the thirty-second timeout"),
    ("A 32 second timeout.", "a thirty-second timeout"),
    ("The 32-minute timeout.", "the thirty-second timeout"),
    ("The timeout is 30 minutes.", "a thirty-second timeout"),
    ("The limit is 122 seconds.", "a one hundred twenty second limit"),
    ("Il termine è di 2 giorni.", "il secondo giorno"),  # an ordinal is no quantity
    ("It lasts 24 days.", "lasts twenty-four hours"),
])
def test_a_wrong_number_is_rejected_in_words_too(sentence, span):
    assert LayeredVerifier().verify(sentence, span).verdict == "UNSUPPORTED"


@pytest.mark.parametrize("sentence,span", [
    ("The two methods work.", "Method A and method B work."),
    ("Dopo un anno scade.", "scade annualmente"),
    ("Le tre ipotesi:", "a) morte; b) lesioni; c) danno"),
])
def test_a_small_number_in_words_only_hints(sentence, span):
    # it can be the writer's own count; a digit still rejects
    r = LayeredVerifier().verify(sentence, span)
    assert r.verdict == "UNCERTAIN" and [i["direction"] for i in r.issues if i["kind"] == "number"
                                         ] == ["word"]


def test_an_article_or_an_ordinal_in_a_sentence_is_not_a_number():
    assert not check_fidelity("Una norma, uno dei casi, tu sei qui, one of them, secondo la legge.",
                              "norma casi them")
