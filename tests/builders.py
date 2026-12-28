"""Short ways to build a store's contents."""
from __future__ import annotations


def add_claim(store, text, subject="battery", predicate="has", source=None):
    sid = source or store.add_source(f"{text}.txt", text)
    return store.add_claim(sid, subject, predicate, text, 0, len(text), 0.8)


def add_attested_concept(store, *claims, subject="battery", statement="scope differs"):
    cid = store.add_concept(subject, statement, "synthesis", 0.7,
                            [(c, "premise") for c in claims])
    store.attest_concept(cid, attested_by="t", rationale="checked")
    return cid


def contradiction_row(store, ct):
    return store.conn.execute("SELECT * FROM contradictions WHERE id = ?", (ct,)).fetchone()
