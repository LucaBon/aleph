"""Checks an agent-written view before it is cached (``view-cache``).

``ask`` verifies its own prose with an LLM. In agent mode the caller writes the
prose, so this module checks what can be checked without one: every sentence
goes through the layered verifier's non-LLM layers against the claims and
concepts it cites. Whatever they can't confirm needs a named attestor, and the
per-sentence result is stored with the view, so "someone vouched for this" is
never confused with "the span supports this".

Sentence verdicts: SUPPORTED, UNSUPPORTED or UNCERTAIN (``aleph.verifier``),
plus UNCITED for prose with no ``[claim:ID]`` / ``[concept:ID]``.
"""
from __future__ import annotations

import re
from typing import Optional

from .db import Store
from .query import _ABBREVIATIONS, CITE_RE, _parse_citations
from .verifier import SUPPORTED, UNCERTAIN, UNSUPPORTED, LayeredVerifier

UNCITED = "UNCITED"
_SEVERITY = {SUPPORTED: 0, UNCERTAIN: 1, UNSUPPORTED: 2}

_LIST_MARKER = re.compile(r"^\s*(?:(?:[#>*+-]+|\d+[.)])\s+)+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ\[])")
_LEADING_CITATIONS = re.compile(rf"^(?:{CITE_RE.pattern}[\s.;,]*)+")


def split_view(text: str) -> list[str]:
    """Sentences of a view, one line at a time so that an uncited bullet can't
    borrow the next bullet's citation. Splitting too much is the safe side: a
    stray fragment is UNCITED, while a missed split hides an uncited sentence.
    Citations written after the full stop go back to the sentence they follow."""
    out: list[str] = []
    for line in text.splitlines():
        parts: list[str] = []
        for part in _SENTENCE_BREAK.split(_LIST_MARKER.sub("", line).strip()):
            lead = _LEADING_CITATIONS.match(part)
            if lead and parts:
                parts[-1] += " " + lead.group(0).strip()
                part = part[lead.end():]
            if not part.strip():
                continue
            if parts and parts[-1].endswith(_ABBREVIATIONS):
                parts[-1] += " " + part
            else:
                parts.append(part)
        out += parts
    # keep only what says something: not table rules, not bare citations
    return [s for s in out if re.search(r"[^\W_]", CITE_RE.sub("", s))]


def _evidence(store: Store, kind: str, ref_id: int) -> tuple[str, str]:
    """(span, context) a citation points at. A concept's span is the union of
    its supports' spans, as in ``ask``."""
    if kind == "claim":
        return store.get_span_text(ref_id) or "", store.get_context_text(ref_id) or ""
    spans = [store.get_span_text(s["claim_id"]) or ""
             for s in store.get_concept_supports(ref_id)]
    return "\n".join(s for s in spans if s), ""


def check_view(store: Store, text: str, entailer=None) -> list[dict]:
    """One ``{sentence, verdict, refs, reason}`` per sentence of ``text``.
    Cited claims and concepts must exist (``Store.cache_view`` refuses the
    view otherwise)."""
    verifier = LayeredVerifier(llm=None, entailer=entailer)
    results = []
    for sentence in split_view(text):
        refs = list(dict.fromkeys(_parse_citations(sentence)))
        if not refs:
            results.append({"sentence": sentence, "verdict": UNCITED, "refs": [],
                            "reason": "no citation"})
            continue
        evidence = {ref: _evidence(store, *ref) for ref in refs}
        worst = None
        for ref, (span, context) in evidence.items():
            # a fact from a co-cited span must not reject this citation
            others = [s for r, (s, _) in evidence.items() if r != ref]
            r = verifier.verify(sentence, span,
                                "\n".join(t for t in [context, *others] if t))
            if worst is None or _SEVERITY[r.verdict] > _SEVERITY[worst.verdict]:
                worst = r
        results.append({"sentence": sentence, "verdict": worst.verdict,
                        "refs": [f"{k}:{i}" for k, i in refs],
                        "reason": worst.reason})
    return results


def verification_record(results: list[dict], attested_by: Optional[str]) -> dict:
    """What is stored with the view. ``status`` is ``supported`` (every sentence
    confirmed by a check), ``attested`` (the rest vouched for by
    ``attested_by``) or ``flagged`` (also contains sentences a check rejected)."""
    verdicts = {r["verdict"] for r in results}
    if UNSUPPORTED in verdicts:
        status = "flagged"
    elif verdicts <= {SUPPORTED}:
        status = "supported"
    else:
        status = "attested"
    return {"method": "agent", "status": status,
            "attested_by": None if status == "supported" else attested_by,
            "sentences": results}
