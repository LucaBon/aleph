"""A singular finds its plural (and the reverse) in text stored as written:
claim objects and concept statements, on every search path."""
from __future__ import annotations

import json

import pytest

from citefall.cli import main
from citefall.db import Store
from citefall.normalization import get_normalizer
from citefall.query import _retrieve_concepts, query
from citefall.retrieval import FTSRetriever, KeywordRetriever

RETRIEVERS = pytest.mark.parametrize("retriever", [FTSRetriever, KeywordRetriever])

# (locale, search term, text of the object or statement)
PAIRS = [
    ("en", "battery", "spare batteries, sold separately"),
    ("en", "battery", "Batteries"),
    ("en", "batteries", "one battery."),
    ("en", "box", "wooden boxes"),
    ("en", "key", "spare keys"),
    ("it", "aggravante", "le aggravanti, se concorrono"),
    ("it", "aggravanti", "un'aggravante"),
    ("it", "circostanza", "le circostanze del reato"),
    ("it", "circostanze", "ogni circostanza"),
    ("it", "norma", "le norme penali"),
    ("it", "legge", "Leggi speciali"),
    ("it", "omicidio", "gli omicidi (dolosi)"),
    ("it", "problema", "i problemi applicativi"),
    ("it", "elenco", "gli elenchi"),
    ("it", "minaccia", "gravi minacce"),
    ("it", "l'aggravante", "le aggravanti"),
]

# Terms that must not find the text.
UNRELATED = [
    ("en", "cars", "scarce goods"),
    ("en", "battery", "batteriesque"),
    ("en", "52", "the year 1952"),
    ("it", "52", "anno 1952"),
    ("it", "colpa", "colpi di pistola"),
    ("it", "pena", "penisola"),
    ("it", "arte", "partito"),
    ("it", "atto", "cattivi"),
    ("it", "caso", "casistica"),
]


def _add(store, obj, subject="subject x"):
    text = f"{subject} has {obj}"
    n = store.conn.total_changes  # the same text twice would be one source
    sid = store.add_source(f"{n}.txt", f"{text}\n{n}")
    return store.add_claim(sid, subject, "has", obj, 0, len(text), 0.9)


def _concept(store, claim_id, subject, statement):
    cid = store.add_concept(subject, statement, "summary", 0.9, [(claim_id, "premise")])
    store.update_concept_status(cid, "active")
    return cid


@RETRIEVERS
@pytest.mark.parametrize("locale,term,text", PAIRS)
def test_claim_object_is_found(tmp_path, retriever, locale, term, text):
    with Store(tmp_path / "t.db", locale=locale) as s:
        want = _add(s, text)
        _add(s, "nothing relevant")
        assert [r["id"] for r in retriever(s).search([term])] == [want]


@RETRIEVERS
@pytest.mark.parametrize("locale,term,text", UNRELATED)
def test_unrelated_text_is_not_found(tmp_path, retriever, locale, term, text):
    with Store(tmp_path / "t.db", locale=locale) as s:
        cid = _add(s, text)
        _concept(s, cid, "topic", text)
        assert retriever(s).search([term]) == []
        assert _retrieve_concepts(s, [term]) == []


@pytest.mark.parametrize("locale,term,text", PAIRS)
def test_concept_is_found_by_statement_and_subject(tmp_path, locale, term, text):
    with Store(tmp_path / "t.db", locale=locale) as s:
        claim = _add(s, "nothing relevant")
        by_statement = _concept(s, claim, "topic", text)
        by_subject = _concept(s, claim, text, "nothing relevant")
        _concept(s, claim, "topic", "nothing relevant")
        assert {c["id"] for c in _retrieve_concepts(s, [term])} == {by_statement, by_subject}


def test_a_term_counts_once_however_many_forms_match(tmp_path):
    with Store(tmp_path / "t.db") as s:
        _add(s, "one battery among many batteries")
        assert s.search_claims(["battery"])[0]["hits"] == 1


@pytest.mark.parametrize("locale,question,text", [
    ("en", "Which battery is spare?", "spare batteries"),
    ("it", "Quando si applica l'aggravante?", "le aggravanti, se concorrono"),
])
@pytest.mark.parametrize("backend", ["fts", "keyword"])
def test_ask_and_compose_find_the_plural(
        tmp_path, monkeypatch, capsys, locale, question, text, backend):
    monkeypatch.setenv("ALEPH_RETRIEVER", backend)
    db = tmp_path / "t.db"

    class Synthesizer:
        def complete(self, system, user, max_tokens=0):
            assert text in user
            return f"Answer [claim:{cid}]."

    with Store(db, locale=locale) as s:
        cid = _add(s, text)
        assert query(s, Synthesizer(), question, verify=False).claim_ids_used == [cid]
    assert main(["--db", str(db), "compose", "--query", question]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert [c["claim_id"] for c in data["retrieved_claims"]] == [cid]


@pytest.mark.parametrize("locale,word,plurals", [
    ("en", "battery", ["batteries"]),
    ("en", "key", ["keys"]),
    ("en", "glass", ["glasses"]),
    ("en", "tesla battery", ["tesla batteries"]),
    ("en", "", []),
    ("it", "circostanza aggravante", ["circostanza aggravanti"]),
    ("it", "rinvio", ["rinvi", "rinvii"]),
    ("it", "colpa", ["colpe"]),
    ("it", "responsabilità", []),
    ("it", "bar", []),
])
def test_plurals(locale, word, plurals):
    assert get_normalizer(locale).plurals(word) == plurals


def test_fts_ranks_the_forms_of_a_word_as_one_word(tmp_path):
    """Scores equal those of a store that spells every form the same way."""
    texts = ["spare batteries and one battery", "battery", "batteries", "battery case",
             "old cars", *(f"filler {i}" for i in range(12))]
    scores = []
    for i, change in enumerate((str, lambda t: t.replace("batteries", "battery"))):
        with Store(tmp_path / f"{i}.db") as s:
            for t in texts:
                _add(s, change(t))
            rows = s.search_claims_fts(["battery", "batteries", "car"])
            scores.append({r["id"]: r["bm25_score"] for r in rows})
    assert len(scores[0]) == 5
    assert scores[0] == pytest.approx(scores[1])


def test_fts_scores_a_term_without_other_forms_as_fts5_does(tmp_path):
    with Store(tmp_path / "t.db") as s:
        for t in ("spare battery case", "battery", "case", *(f"filler {i}" for i in range(9))):
            _add(s, t)
        native = dict(s.conn.execute(
            "SELECT rowid, bm25(claims_fts) FROM claims_fts "
            "WHERE claims_fts MATCH 'battery OR case'").fetchall())
        rows = s.search_claims_fts(["battery", "case"])
        assert {r["id"]: r["bm25_score"] for r in rows} == pytest.approx(native)
