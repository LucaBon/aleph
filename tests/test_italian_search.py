"""Search over Italian legal text: accents, article numbers, apostrophes."""
from __future__ import annotations

import json
import unicodedata

import pytest

from citefall.cli import main
from citefall.db import Store
from citefall.keywords import extract_keywords
from citefall.query import _retrieve_concepts
from citefall.retrieval import FTSRetriever, KeywordRetriever

CLAIMS = [
    ("responsabilità dell'ente", "deriva da", "reato commesso nel suo interesse"),
    ("articolo 575", "punisce", "l'omicidio volontario"),
    ("articolo 52", "prevede", "la legittima difesa"),
    ("l'aggravante", "riguarda", "il fatto commesso nel 1952"),
]


def _add(store, subject, predicate="è", obj="previsto"):
    text = f"{subject} {predicate} {obj}"
    sid = store.add_source(f"{text}.txt", text)
    return store.add_claim(sid, subject, predicate, obj, 0, len(text), 0.9)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "t.db", locale="it") as s:
        for c in CLAIMS:
            _add(s, *c)
        yield s


@pytest.mark.parametrize("question,keywords", [
    ("Qual è la responsabilità dell'ente?", ["responsabilità", "ente"]),
    ("cosa prevede l’articolo 52?", ["prevede", "articolo", "52"]),
    ("art. 52-bis c.p.", ["art", "52-bis"]),
    ("d.lgs. 231/2001", ["lgs", "231", "2001"]),
    ("tasso dello 0,5%", ["tasso", "0,5"]),
    ("Does the battery's capacity drop at 0.5 C?", ["battery", "capacity", "drop", "0.5"]),
    ("che cosa sono", []),
])
def test_extract_keywords(question, keywords):
    assert extract_keywords(question) == keywords


def test_a_decomposed_accent_is_the_same_word():
    nfd = unicodedata.normalize("NFD", "responsabilità")
    assert extract_keywords(nfd) == ["responsabilità"]


@pytest.mark.parametrize("retriever", [FTSRetriever, KeywordRetriever])
@pytest.mark.parametrize("question,first", [
    ("responsabilità", 1),
    ("che cosa prevede l'articolo 52?", 3),
    ("articolo 575", 2),
    ("omicidio", 2),
    ("aggravante", 4),
    ("52", 3),
    ("quando risponde l'ente", 1),
])
def test_search_ranks_the_right_claim_first(store, retriever, question, first):
    hits = [r["id"] for r in retriever(store).search(extract_keywords(question))]
    assert hits and hits[0] == first


@pytest.mark.parametrize("retriever", [FTSRetriever, KeywordRetriever])
def test_a_number_matches_whole(store, retriever):
    assert [r["id"] for r in retriever(store).search(["52"])] == [3]


def test_fts_takes_a_term_with_an_apostrophe(store):
    assert [r["id"] for r in store.search_claims_fts(["dell'ente"])] == [1]


def test_concepts_are_found_by_article_number(store):
    for n in (52, 575):
        cid = store.add_concept(f"articolo {n}", f"Contenuto dell'art. {n}", "summary", 0.9,
                                [(1, "premise")])
        store.update_concept_status(cid, "active")
    assert [c["subject"] for c in _retrieve_concepts(store, ["52"])] == ["articolo 52"]


def test_compose_finds_a_claim_by_article_number(store, capsys):
    db = store.conn.execute("PRAGMA database_list").fetchone()["file"]
    assert main(["--db", db, "compose", "--query", "Cosa dice l'art. 52?"]) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert [c["claim_id"] for c in data["retrieved_claims"]] == [3]


# ---------- subjects ----------

@pytest.mark.parametrize("raw,canonical", [
    ("l'omicidio", "omicidio"),
    ("L’omicidio", "omicidio"),
    ("un'aggravante", "aggravante"),
    ("gl'italiani", "italiano"),
    ("responsabilità dell'ente", "responsabilità dell ente"),
    ("'omicidio'", "omicidio"),
    ("po' di tempo", "po di tempo"),
])
def test_italian_subjects_split_at_the_apostrophe(tmp_path, raw, canonical):
    with Store(tmp_path / "n.db", locale="it") as s:
        assert s.resolve_subject(raw) == canonical
        assert s.resolve_subject(canonical) == canonical


def test_english_subjects_are_unchanged(tmp_path):
    with Store(tmp_path / "en.db") as s:
        assert s.resolve_subject("the driver's license") == "the drivers license"


def test_a_store_with_glued_subjects_keeps_them_until_aliased(store):
    old = _add(store, "omicidio colposo")
    store.conn.execute("UPDATE claims SET subject = 'lomicidio' WHERE id = ?", (old,))
    store.conn.commit()
    new = _add(store, "l'omicidio", obj="punito")
    assert store.get_claim(new)["subject"] == "lomicidio"

    assert store.add_alias("lomicidio", "omicidio")["claims_rewritten"] == 2
    later = _add(store, "l'omicidio", obj="doloso")
    assert {store.get_claim(i)["subject"] for i in (old, new, later)} == {"omicidio"}
    assert store.check_invariants() == []
