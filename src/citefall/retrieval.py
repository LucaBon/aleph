"""Pluggable retrieval: the ``Retriever`` protocol and its implementations.

``query.query()`` depends on this protocol, not on ``Store.search_claims``
directly. Swapping in BM25 / FTS / embeddings no longer requires rewriting
``Store``.

Implementations shipped here:

- ``KeywordRetriever`` wraps ``Store.search_claims`` (substring LIKE over
  triples). The lowest-common-denominator backend; always available.
- ``FTSRetriever`` uses SQLite FTS5 (BM25, word-tokenized, stopword-aware).
  Part of the default when the store advertises ``fts_enabled``.
- ``HeadingRetriever`` finds claims by the title and headings of the source
  text they come from. ``default_retriever`` fuses it with the lexical one.
- ``HybridRetriever`` (Phase 3) fuses several retrievers by reciprocal
  rank fusion; ``ALEPH_RETRIEVER=hybrid`` fuses lexical with embeddings.
- ``EmbeddingRetriever`` (P2.3) uses ``sentence-transformers`` to compute
  dense embeddings of claim triples and ranks by cosine similarity to the
  query. Vectors are cached in a new ``claim_embeddings`` table keyed by
  ``(claim_id, model_name)`` and recomputed lazily when the claim text
  changes. This is an *optional* dependency; importing the class without
  the package raises a clear ``RuntimeError``.

Selecting a retriever:

- Code: pass ``retriever=MyRetriever(store)`` to ``query.query()``.
- Env: set ``ALEPH_RETRIEVER=fts`` | ``keyword`` | ``embedding`` and let
  ``default_retriever(store)`` pick. Defaults to FTS, when available, fused
  with headings.

Writing a new retriever
-----------------------

Implement the single-method ``Retriever`` protocol::

    class MyRetriever:
        def search(self, keywords: list[str], limit: int = 30) -> list[Row]:
            ...

Each returned row must expose, at minimum: ``id``, ``subject``,
``predicate``, ``object``, ``confidence``, ``source_id``, ``span_text``.
Returning ``sqlite3.Row`` objects (as the built-ins do) is the simplest
path; any mapping/Row-like object that supports ``row["..."]`` access also
works. Ranking is the retriever's job — the rest of the pipeline treats
the list as ordered.
"""
from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import time
from collections import Counter
from typing import Optional, Protocol

from .db import Store, _statuses_sql
from .fidelity import sections
from .keywords import is_searchable, split_words


class Retriever(Protocol):
    """Returns ranked claim rows for a keyword query.

    Each returned row must expose at minimum the columns used by the synthesizer:
    ``id``, ``subject``, ``predicate``, ``object``, ``confidence``,
    ``source_id``, and ``span_text``. The rest of the pipeline is agnostic
    about ranking, so a new retriever only has to produce an ordered list.
    """

    def search(self, keywords: list[str], limit: int = 30) -> list[sqlite3.Row]:
        """Return active claims only. Retrievers that also accept an
        ``include_retracted: bool`` keyword support the ``include_retracted``
        query context; ``query()`` passes it only when a context asks."""
        ...


class KeywordRetriever:
    """LIKE-substring keyword search with count-based ranking.

    When ``expand_aliases=True`` (WS-E.1), the keyword list is augmented with
    every alias-from predicate that resolves to one of the supplied keywords
    in ``domain``. Default behavior is unchanged so existing callers continue
    to work.
    """

    def __init__(
        self, store: Store, *,
        expand_aliases: bool = False,
        domain: Optional[str] = None,
    ):
        self.store = store
        self.expand_aliases = expand_aliases
        self.domain = domain

    def search(
        self, keywords: list[str], limit: int = 30, *,
        include_retracted: bool = False,
    ) -> list[sqlite3.Row]:
        return self.store.search_claims(
            keywords, limit=limit,
            expand_aliases=self.expand_aliases, domain=self.domain,
            include_retracted=include_retracted,
        )


class FTSRetriever:
    """FTS5-based retrieval ranked by BM25.

    Better than the keyword retriever at: word-boundary matching (won't match
    "ion" inside "million"), stopword handling, and multi-term scoring. Requires
    the store's FTS5 index to be initialized (see ``Store.fts_enabled``).

    Mirrors :class:`KeywordRetriever` for the ``expand_aliases`` / ``domain``
    kwargs (WS-E.1).
    """

    def __init__(
        self, store: Store, *,
        expand_aliases: bool = False,
        domain: Optional[str] = None,
    ):
        self.store = store
        self.expand_aliases = expand_aliases
        self.domain = domain

    def search(
        self, keywords: list[str], limit: int = 30, *,
        include_retracted: bool = False,
    ) -> list[sqlite3.Row]:
        return self.store.search_claims_fts(
            keywords, limit=limit,
            expand_aliases=self.expand_aliases, domain=self.domain,
            include_retracted=include_retracted,
        )


# ---------------------------------------------------------------------------
# EmbeddingRetriever (P2.3)
#
# Stores dense vectors in an auxiliary table; caches per-(claim_id, model)
# so vectors don't regenerate on every query. The table is created lazily
# the first time the retriever is constructed, keeping the core schema
# free of a sentence-transformers dependency.
# ---------------------------------------------------------------------------

_EMBEDDING_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS claim_embeddings (
    claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    triple_sha256 TEXT NOT NULL,
    vector BLOB NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (claim_id, model_name)
);
CREATE INDEX IF NOT EXISTS idx_claim_embeddings_model
    ON claim_embeddings(model_name);
"""


def _triple_hash(subject: str, predicate: str, object_: str) -> str:
    """Hash of the triple so a changed claim invalidates its vector."""
    raw = f"{subject}\x1f{predicate}\x1f{object_}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class EmbeddingRetriever:
    """Dense-embedding retrieval with cached per-claim vectors.

    Requires ``sentence-transformers``. The default model is multilingual
    so it works with the English + Italian corpora the project targets.
    Pass ``model=`` to override. Vectors are cached in the store's
    ``claim_embeddings`` table and transparently re-encoded when a claim's
    triple text changes.
    """

    _DEFAULT_MODEL = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    def __init__(
        self,
        store: Store,
        *,
        model: str = _DEFAULT_MODEL,
        top_pool: int = 500,
    ):
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "EmbeddingRetriever requires sentence-transformers "
                "(`pip install sentence-transformers`). "
                "Use FTSRetriever or KeywordRetriever if you don't want "
                "the extra dependency."
            ) from e

        self.store = store
        self.model_name = model
        self.top_pool = top_pool
        # Import lazily so the module is importable even without the
        # optional package — only constructing the retriever pays the cost.
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model)
        self._ensure_table()
        try:
            import numpy  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                "EmbeddingRetriever requires numpy"
            ) from e

    def _ensure_table(self) -> None:
        self.store.conn.executescript(_EMBEDDING_TABLE_SCHEMA)
        self.store.conn.commit()

    def _encode(self, text: str):
        import numpy as np
        vec = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype="float32")

    def _vector_for(self, claim) -> bytes:
        """Return cached bytes for a claim, (re)encoding if stale."""
        import numpy as np
        th = _triple_hash(claim["subject"], claim["predicate"], claim["object"])
        row = self.store.conn.execute(
            "SELECT triple_sha256, vector FROM claim_embeddings "
            "WHERE claim_id = ? AND model_name = ?",
            (claim["id"], self.model_name),
        ).fetchone()
        if row is not None and row["triple_sha256"] == th:
            return row["vector"]
        triple = f"{claim['subject']} {claim['predicate']} {claim['object']}"
        vec = self._encode(triple)
        blob = vec.tobytes()
        with self.store.tx() as cx:
            cx.execute(
                "INSERT OR REPLACE INTO claim_embeddings "
                "(claim_id, model_name, triple_sha256, vector, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (claim["id"], self.model_name, th, blob, time.time()),
            )
        return blob

    def search(
        self, keywords: list[str], limit: int = 30, *,
        include_retracted: bool = False,
    ) -> list[sqlite3.Row]:
        if not keywords:
            return []
        import numpy as np
        query_vec = self._encode(" ".join(keywords))

        # Candidate pool: take the top ``top_pool`` most recent active claims
        # so encoding cost stays bounded on large stores. Scored against the
        # full query vector. A search deeper than the pool widens it. For smaller stores this is effectively "all".
        rows = self.store.conn.execute(
            "SELECT c.*, "
            "  SUBSTR(s.content, c.span_start + 1, c.span_end - c.span_start) "
            "    AS span_text "
            "FROM claims c JOIN sources s ON c.source_id = s.id "
            f"WHERE c.status IN ({_statuses_sql(include_retracted)}) "
            "ORDER BY c.extracted_at DESC LIMIT ?",
            (max(self.top_pool, limit),),
        ).fetchall()
        if not rows:
            return []

        vectors = np.stack([
            np.frombuffer(self._vector_for(r), dtype="float32")
            for r in rows
        ])
        scores = vectors @ query_vec  # cosine since both are unit-normalized
        order = np.argsort(-scores)[:limit]
        return [rows[int(i)] for i in order]


# ---------------------------------------------------------------------------
# HeadingRetriever
# ---------------------------------------------------------------------------

class HeadingRetriever:
    """Finds claims by the headings of their source they fall under.

    A text often names its topic only in its title: under "Refunds", a
    sentence says "Requests must arrive within 30 days", and nothing in the
    claim mentions refunds. Headings are read from the source, so this works
    for every claim already stored, whoever wrote it.

    Sections rank by the search terms in their headings, rare terms counting
    more, then by how much of the headings the terms make up ("Refunds" before
    "Refunds, exchanges and store credit"); claims of a section by position,
    since a section opens with what it is about.
    """

    def __init__(self, store: Store):
        self.store = store

    def search(
        self, keywords: list[str], limit: int = 30, *,
        include_retracted: bool = False,
    ) -> list[sqlite3.Row]:
        terms = {frozenset({k.lower(), *self.store.search_forms(k)})
                 for k in keywords if is_searchable(k)}
        if not terms:
            return []
        found = []  # (source id, start, end, terms matched, share of the headings)
        total = 0
        for source_id, content in self.store.conn.execute(
                "SELECT id, content FROM sources ORDER BY id"):
            parts = sections(content)
            for i, (start, path) in enumerate(parts):
                words = split_words(" ".join(path))
                if not words:
                    continue
                total += 1
                matched = [t for t in terms if t.intersection(words)]
                if matched:
                    end = parts[i + 1][0] if i + 1 < len(parts) else len(content)
                    share = sum(w in t for w in words for t in matched) / len(words)
                    found.append((source_id, start, end, matched, share))
        hits = Counter(t for *_, matched, _ in found for t in matched)
        weight = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in hits.items()}
        found.sort(key=lambda f: (-sum(weight[t] for t in f[3]), -f[4], f[0], f[1]))
        out: list[sqlite3.Row] = []
        for source_id, start, end, *_ in found:
            if len(out) >= limit:
                break
            out += self.store.conn.execute(
                "SELECT c.*, SUBSTR(s.content, c.span_start + 1, c.span_end - c.span_start) "
                "AS span_text FROM claims c JOIN sources s ON c.source_id = s.id "
                "WHERE c.source_id = ? AND c.span_start >= ? AND c.span_start < ? "
                f"AND c.status IN ({_statuses_sql(include_retracted)}) "
                "ORDER BY c.span_start, c.id LIMIT ?",
                (source_id, start, end, limit - len(out))).fetchall()
        return out


# ---------------------------------------------------------------------------
# HybridRetriever (Phase 3): reciprocal rank fusion
# ---------------------------------------------------------------------------

class HybridRetriever:
    """Fuses several retrievers' rankings by reciprocal rank fusion.

    Each claim scores ``sum(1 / (k + rank))`` over the lists it appears in
    (rank starting at 1); ``k=60`` is the usual constant. RRF uses ranks
    only, so BM25 scores and cosine similarities never have to be put on
    one scale. Ties break by the claim's best single rank, then by id.
    Each retriever is asked for ``max(pool, limit)`` candidates.
    """

    def __init__(self, retrievers: list, *, k: int = 60, pool: int = 50):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = list(retrievers)
        self.k = k
        self.pool = pool

    def search(
        self, keywords: list[str], limit: int = 30, *,
        include_retracted: bool = False,
    ) -> list:
        if not keywords:
            return []
        n = max(self.pool, limit)
        score: dict[int, float] = {}
        best: dict[int, int] = {}
        rows: dict[int, object] = {}
        # Like query._retrieve_claims: pass include_retracted only when asked, so
        # retrievers implementing the minimal protocol still work.
        extra = {"include_retracted": True} if include_retracted else {}
        for retriever in self.retrievers:
            for rank, row in enumerate(retriever.search(keywords, n, **extra), 1):
                cid = row["id"]
                score[cid] = score.get(cid, 0.0) + 1.0 / (self.k + rank)
                best[cid] = min(best.get(cid, rank), rank)
                rows.setdefault(cid, row)
        order = sorted(score, key=lambda c: (-score[c], best[c], c))
        return [rows[c] for c in order[:limit]]


def hybrid_retriever(store: Store) -> HybridRetriever:
    """Lexical (FTS5, else keyword) fused with embeddings. Needs the
    optional ``embeddings`` extra."""
    lexical = FTSRetriever(store) if getattr(store, "fts_enabled", False) \
        else KeywordRetriever(store)
    return HybridRetriever([lexical, EmbeddingRetriever(store)])


def default_retriever(store: Store) -> Retriever:
    """Pick the best retriever available for this store.

    Respects the ``ALEPH_RETRIEVER`` env var (``keyword`` | ``fts`` |
    ``embedding`` | ``hybrid``). Otherwise words (FTS5 when the store
    advertises it, else keyword) fused with headings (``HeadingRetriever``). Retrievers are constructed lazily — nothing pays the
    embedding-model import cost unless the caller asks for it.
    """
    pick = os.environ.get("ALEPH_RETRIEVER", "").lower() or None
    if pick == "hybrid":
        return hybrid_retriever(store)
    if pick == "embedding":
        return EmbeddingRetriever(store)
    if pick == "keyword":
        return KeywordRetriever(store)
    if pick == "fts":
        return FTSRetriever(store)
    lexical = FTSRetriever(store) if getattr(store, "fts_enabled", False) \
        else KeywordRetriever(store)
    return HybridRetriever([lexical, HeadingRetriever(store)])
