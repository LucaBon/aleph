"""Adding sources: which one it is, and no claim stored twice."""
from __future__ import annotations

from citefall.ingest import _chunk_text, ingest_file


# ---------- source-add ----------

def test_source_add_names_the_source_with_that_content(cli, tmp_path):
    f, other = tmp_path / "a.txt", tmp_path / "b.txt"
    f.write_text("version one")
    first = cli("source-add", f)[1]["source_id"]
    f.write_text("version two")
    assert cli("source-add", f)[1]["source_id"] != first
    f.write_text("version one")
    other.write_text("version one")
    for path in (f, other):
        data = cli("source-add", path)[1]
        assert (data["status"], data["source_id"], data["path"]) == (
            "already_ingested", first, str(f))


# ---------- overlapping chunks ----------

class ExtractLLM:
    """Extracts the same fact from every chunk that contains it."""
    model = "fake"

    def __init__(self, fact, **item):
        self.fact, self.item = fact, item

    def complete_json(self, system, user, max_tokens=4096):
        if self.fact not in user:
            return []
        if "limitation" in system and "kind" in system:
            return [{"subject": "pack", "predicate": "x", "object": self.fact,
                     "span": self.fact, "kind": "scope"}]
        return [{"subject": "pack", "predicate": "holds", "object": self.fact,
                 "span": self.fact, **self.item}]


def test_the_chunk_overlap_does_not_duplicate_claims(store, tmp_path):
    fact = "exactly 75 kWh"
    text = "word " * 4000
    start = _chunk_text(text)[1][0] + 20
    text = text[:start] + fact + text[start + len(fact):]
    assert sum(fact in chunk for _, chunk in _chunk_text(text)) == 2
    f = tmp_path / "long.txt"
    f.write_text(text)
    assert ingest_file(store, ExtractLLM(fact), f)["claims_added"] == 1
    assert store.stats()["claims_active"] == 1


def test_a_scope_claim_extracted_again_is_not_its_own_condition(store, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("Only in the lab.")
    llm = ExtractLLM("Only in the lab.", predicate="applies-to")
    out = ingest_file(store, llm, f, extract_conditions=True)
    assert (out["status"], out["claims_added"]) == ("ingested", 0)
    assert store.stats()["claims_active"] == 1


def test_ingest_drops_and_reports_an_impossible_confidence(store, tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("90 percent")
    out = ingest_file(store, ExtractLLM("90 percent", confidence=95), f)
    assert (out["claims_added"], out["claims_dropped_ungrounded"]) == (0, 1)
    assert "95" in out["dropped"][0]["message"]
