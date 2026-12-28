"""Search terms: how a question is split, and which terms are searchable.

One definition for every keyword search (claims, concepts, ``ask``,
``compose``), so a term one step keeps isn't dropped by the next.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

# A word (accented letters and inner hyphens included: "52-bis") or a decimal
# number. An apostrophe separates words: "dell'ente" is "dell" + "ente".
_WORD = re.compile(r"\d+(?:[.,]\d+)+|[^\W_]+(?:-[^\W_]+)*")

# English and Italian function words, applied together: a question's language
# isn't known, and none of these is worth searching in the other language.
_STOP = frozenset("""
    the and for with what when where how why are was were does did from that
    this those these about between compare relate relates tell

    che chi cosa qual quale quali quando dove come perché quanto quanta quanti
    quante del dello della dell dei degli delle nel nello nella nell nei negli
    nelle sul sullo sulla sull sui sugli sulle dal dallo dalla dall dai dagli
    dalle allo alla all agli alle con per tra fra gli una uno non sono può
    questo questa quest questi queste quello quella quell quegli quelli quelle
""".split())


def is_searchable(term: str) -> bool:
    """Short words are noise; short numbers aren't ("articolo 52")."""
    return len(term) > 2 or any(c.isdigit() for c in term)


def extract_keywords(query: str) -> list[str]:
    words = _WORD.findall(unicodedata.normalize("NFC", query).lower())
    return [w for w in words if w not in _STOP and is_searchable(w)]


def match_sql(expr: str, term: str, canonical: Optional[str] = None) -> tuple[str, list[str]]:
    """SQL condition, and its parameters, for ``term`` occurring in ``expr``.
    A number must match whole: "52" isn't in "1952". So must ``canonical``,
    the form subjects are stored in ("battery" for "batteries"): it is an
    extra way to match, and as a substring "cars" would find "scarce"."""
    if term.isascii() and term.isdigit():
        return f"(' ' || {expr} || ' ') GLOB ?", [f"*[^0-9]{term}[^0-9]*"]
    if canonical is None:
        return f"{expr} LIKE ?", [f"%{term}%"]
    return (f"({expr} LIKE ? OR (' ' || {expr} || ' ') LIKE ?)",
            [f"%{term}%", f"% {canonical} %"])
