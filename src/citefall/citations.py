"""The one definition of a citation token.

``ask`` verifies, indexes and invalidates a view by the citations in its
prose, so a form the synthesizer writes and this module doesn't read is a
sentence nobody checked and a view that outlives its source.

Accepted: ``[claim:1]``, ``[claim:1,2]``, ``[concept:3]``, and lists that
repeat or mix the kind, ``[claim:1, claim:2]`` and ``[claim:1,concept:3]``.
A bare ID takes the kind before it: ``[claim:1,concept:3,4]`` cites concept 4.
"""
from __future__ import annotations

import re

# No capture groups: callers embed the pattern in larger ones.
CITE_RE = re.compile(r"\[(?:claim|concept):(?:[0-9,;\s]|(?:claim|concept):)+\]")
_ITEM = re.compile(r"(?:(claim|concept):)?\s*([0-9]+)")


def parse_citations(text: str) -> list[tuple[str, int]]:
    """Every ``(kind, id)`` cited in ``text``, in order."""
    refs: list[tuple[str, int]] = []
    for token in CITE_RE.finditer(text):
        kind = ""
        for item in _ITEM.finditer(token[0]):
            kind = item[1] or kind
            refs.append((kind, int(item[2])))
    return refs
