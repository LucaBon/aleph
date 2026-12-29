"""``ask`` checks each sentence against its own citations, wherever the model
put them. A citation after the full stop used to become a sentence of its own
(or open the next one), so the sentence it belonged to was never verified."""
from __future__ import annotations

import pytest

from citefall.db import Store
from citefall.query import _split_sentences, query

SPANS = ["Tests found 88% capacity.", "Packs weigh 480 kg.", "Packs last 8 years."]


class RecordingLLM:
    """Returns a fixed answer and records every (span, sentence) it verifies."""

    def __init__(self, answer):
        self.answer = answer
        self.checked = []

    def complete(self, system, user, max_tokens=2048):
        return self.answer

    def complete_json(self, system, user, max_tokens=4096):
        span = user.split("---")[1].strip()  # co-cited spans come after it
        self.checked.append((SPANS.index(span) + 1, user))
        return {"verdict": "GROUNDED", "reason": "ok"}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    for i, text in enumerate(SPANS):
        sid = s.add_source(f"s{i}.txt", text)
        assert s.add_claim(sid, "pack", "has", text, 0, len(text), 0.9) == i + 1
    yield s
    s.close()


@pytest.mark.parametrize("answer,expected", [
    # before the full stop
    ("Tests found 88% capacity [claim:1]. Packs weigh 480 kg [claim:2].",
     [("Tests found 88% capacity [claim:1].", [1]),
      ("Packs weigh 480 kg [claim:2].", [2])]),
    # after it
    ("Tests found 88% capacity. [claim:1] Packs weigh 480 kg. [claim:2]",
     [("Tests found 88% capacity. [claim:1]", [1]),
      ("Packs weigh 480 kg. [claim:2]", [2])]),
    # several citations, on both sides
    ("Tests found 88% capacity [claim:1]. [claim:2] [claim:3] Packs weigh 480 kg. [claim:2,3]",
     [("Tests found 88% capacity [claim:1]. [claim:2] [claim:3]", [1, 2, 3]),
      ("Packs weigh 480 kg. [claim:2,3]", [2, 3])]),
    # an uncited sentence borrows nothing from its neighbours
    ("Tests found 88% capacity. [claim:1] Nobody knows why. Packs weigh 480 kg. [claim:2]",
     [("Tests found 88% capacity. [claim:1]", [1]),
      ("Packs weigh 480 kg. [claim:2]", [2])]),
])
def test_each_sentence_is_verified_against_its_own_citations(store, answer, expected):
    llm = RecordingLLM(answer)
    result = query(store, llm, "pack capacity")
    assert [(c.sentence, c.claim_ids) for c in result.citations] == expected
    checks = [(cid, sentence) for sentence, ids in expected for cid in ids]
    assert [cid for cid, _ in llm.checked] == [cid for cid, _ in checks]
    for (_, prompt), (_, sentence) in zip(llm.checked, checks):
        assert sentence in prompt
    assert result.claim_ids_used == sorted({cid for cid, _ in checks})


@pytest.mark.parametrize("text,expected", [
    ("A is 5. Unsourced. B is 7. [claim:2]", ["A is 5.", "Unsourced.", "B is 7. [claim:2]"]),
    ("A is 5. [concept:1]", ["A is 5. [concept:1]"]),
    ("- A is 5. [claim:1]\n- B is 7. [claim:2]", ["- A is 5. [claim:1]", "- B is 7. [claim:2]"]),
    ("It covers cells, packs, etc. [claim:1] B is 7 [claim:2].",
     ["It covers cells, packs, etc. [claim:1]", "B is 7 [claim:2]."]),
    # alone on the next line it closes the sentence above; opening a line of
    # text it belongs to that line
    ("A is 5.\n[claim:1]\nB is 7.\n[claim:2]", ["A is 5. [claim:1]", "B is 7. [claim:2]"]),
    ("A is 5 [claim:1].\n[claim:2] B is 7.", ["A is 5 [claim:1].", "[claim:2] B is 7."]),
])
def test_split_sentences(text, expected):
    assert _split_sentences(text) == expected
