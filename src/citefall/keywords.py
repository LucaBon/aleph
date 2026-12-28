"""Search terms: how a question is split, and which terms are searchable.

One definition for every keyword search (claims, concepts, ``ask``,
``compose``), so a term one step keeps isn't dropped by the next.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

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


def split_words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text).lower())


def extract_keywords(query: str) -> list[str]:
    return [w for w in split_words(query) if w not in _STOP and is_searchable(w)]


# Letters and digits for GLOB, which has no \w: a word ends where one of these
# doesn't follow, as in the FTS5 index ("batteries," and "«batteries»" count).
_LETTER = "0-9A-Za-z\u00aa\u00b5\u00ba\u00c0-\u024f"


def match_sql(expr: str, term: str, forms: Iterable[str] = ()) -> tuple[str, list[str]]:
    """SQL condition, and its parameters, for ``term`` occurring in ``expr``.
    A number must match whole: "52" isn't in "1952". So must each of
    ``forms``, the term's other inflections (``Store.search_forms``): they
    are extra ways to match, and as a substring "car", tried for "cars",
    would find "scarce"."""
    if term.isascii() and term.isdigit():
        return f"(' ' || {expr} || ' ') GLOB ?", [f"*[^0-9]{term}[^0-9]*"]
    conds, params = [f"{expr} LIKE ?"], [f"%{term}%"]
    for form in forms:
        # LIKE first: it rejects most rows much faster than GLOB does.
        conds.append(f"({expr} LIKE ? AND (' ' || LOWER({expr}) || ' ') GLOB ?)")
        params += [f"%{form}%", f"*[^{_LETTER}]{form}[^{_LETTER}]*"]
    return f"({' OR '.join(conds)})", params
