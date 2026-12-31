"""Labels: where in its source a text is, computed from the headings above it.

A verifier is never shown a heading: models take what it says (an amount, a
date, a condition) for evidence, even when told not to. It is shown only labels
such as "article 577" or "version 2 (v2)": a kind of division or version, plus
its identifier. The rest of the heading never reaches it.

A heading gives a label only if it *opens* with one, and what follows can't
change what the label means. In doubt it gives none: the cost is a correct
sentence flagged, not a wrong one accepted. So these give nothing:

- topics ("Parking permits"), and names of documents ("Legge 19 luglio 2019, n. 69");
- years and dates, also as a version ("Version 2024-10"): they are often facts
  ("released 2024-10"), and a label can't tell which;
- quantities ("14 Days to return", "3.5 Million users");
- a number the heading goes on to say something about ("Version 3 is no longer
  supported", "Part 2 of 5"), and more than one place ("v1 vs v2", "Art. 5-7");
- steps and phases ("Phase 2"), which divide the work and not the text.
"""
from __future__ import annotations

import re

from .fidelity import _MAIN_VERB, _MONTHS, _SCALES, _UNITS

_ROMAN = r"[IVXLC]+"
# "62", "62-bis", "62 bis", "416-bis.1", "12a", "3.2"
_NUMBER = (r"\d{1,4}(?:[-\s]?(?i:bis|ter|quater|quinquies|sexies|septies|octies|novies|decies)\b"
           r"|[a-z]\b)?(?:\.\d{1,3})*")
_VERSION = r"\d+(?:\.(?:\d+|x\b))*(?:[-.]?(?:alpha|beta|rc|dev)[-.]?\d*)?"

# kind -> how it is written, what identifies it
_KINDS = {
    "article": (r"art\.?|articolo|article", rf"{_NUMBER}|{_ROMAN}"),
    "section": (r"sections?|sezione|sec\.|sez\.|§", rf"{_NUMBER}|{_ROMAN}|[A-Z]"),
    "paragraph": (r"paragraph|paragrafo|para?\.|comma", rf"{_NUMBER}|{_ROMAN}"),
    "chapter": (r"chapter|capitolo|capo|cap\.|ch\.", rf"{_NUMBER}|{_ROMAN}"),
    "title": (r"title|titolo", rf"{_NUMBER}|{_ROMAN}"),
    "book": (r"libro", rf"{_NUMBER}|{_ROMAN}"),
    "part": (r"part|parte", rf"{_NUMBER}|{_ROMAN}|[A-Z]"),
    "annex": (r"annex|allegato", rf"{_NUMBER}|{_ROMAN}|[A-Z]"),
    "appendix": (r"appendix|appendice", rf"{_NUMBER}|{_ROMAN}|[A-Z]"),
    "version": (r"version|versione|ver\.|v\.?", _VERSION),
    "release": (r"release|rel\.", _VERSION),
}
_PLACES = [(kind, re.compile(rf"(?<!\w)(?i:{words})\s*(?P<id>{ident})(?!\w)"))
           for kind, (words, ident) in _KINDS.items()]
# "3.2 Payment", "3. Payment", "3.2 - Payment"; not "5 Things to know"
_NUMBERED = re.compile(r"(?P<id>\d{1,3}(?:\.\d{1,3})+(?=[.):\s])|\d{1,3}(?=[.)]\s))(?=\W*[^\W\d_])")
# The code or law an article is of, and a finer place in it: "Art. 577 c.p.",
# "Art. 62 n. 2 cod. pen.", "Art. 5 della legge n. 300/1970", "Article 5 of the Convention".
_OF_LAW = re.compile(
    r"(?:,?\s+(?i:comma|co\.|n\.|lett\.)\s*[\w-]+){0,2}"
    r"(?:\s+(?i:(?:(?:del|della|dello|of(?:\s+the)?)\s+|dell['’]\s*)?(?:"
    r"c\.?\s?[pc]\.?(?:\s?[pc]\.?)?"
    r"|cod(?:\.|ice\b)(?:\s*(?:di\s+)?proc(?:\.|edura\b))?(?:\s*(?:pen|civ)(?:\.|[ai]le\b))?"
    r"(?:\s+del(?:la)?\s+\w+)?"
    r"|cost(?:\.|ituzione\b)"
    r"|(?:legge|l\.|decreto(?:[-\s]legge|\s+legislativo)?|d\.\s?l(?:gs)?\.|d\.\s?p\.\s?r\.)"
    r"(?:\s*\d{1,2}\s+[a-z]+\s+\d{4},?)?(?:\s*(?:n\.\s*)?\d+(?:/\d+)?(?:\s+del\s+\d{4})?)?"
    r"))|\s+(?:(?:del|della|dello|of(?:\s+the)?)\s+|dell['’]\s*)[A-ZÀ-Ý]\w*(?:\s+[A-ZÀ-Ý]\w*)*"
    r")?(?!\w)")
# "1.2.0", "[1.2.0] - 2024-05-01"
_BARE_VERSION = re.compile(r"\[?v?(?P<id>\d+\.\d+\.\d+(?:-[a-z]+[.\d]*)?)(?!\w|\.\d)\]?(?=\s*(?:$|[-–—(]))")

_MONTH = re.compile(rf"(?:{'|'.join(_MONTHS)})\b", re.IGNORECASE)
_YEAR = re.compile(r"(?:19|20)\d\d")
# What may separate a label from the rest of its heading.
_SEPARATOR = re.compile(r"\s*(?:$|[\])]*[.:;,|)\]-](?=[\s(]|$)|[(\[]|[–—](?!\d))[\s\W]*")
# After a label without a separator, these don't open its title.
_NO_TITLE = re.compile(
    r"(?:and|or|vs|to|of|in|on|at|for|with|from|until|e|ed|o|a|al|di|del\w*|"
    + "|".join(re.escape(u) for u in [*_UNITS, *_SCALES])
    + r"|[kmg]?hz|kb|cm|mm|ml|stars?|stelle)\b", re.IGNORECASE)


def _is_place(kind: str, ident: str) -> bool:
    """Not a year ("Version 2024.1") or a time or date ("9.05"). An article or a
    section may have such a number ("Art. 2043", "§ 1983")."""
    parts = re.split(r"[.-]", ident)
    return kind in ("article", "section") and len(parts) == 1 or not any(
        _YEAR.fullmatch(p) or re.fullmatch(r"0\d+", p) for p in parts)


def _places(text: str) -> list[tuple[str, str, int, int]]:
    """(kind, identifier, start, end) of every place ``text`` names."""
    return [(kind, re.sub(r"[-\s]+", "-", m["id"]), m.start(), m.end())
            for kind, pattern in _PLACES for m in pattern.finditer(text)
            if _is_place(kind, m["id"])]


def _opening(line: str) -> tuple[str, str] | None:
    """The (kind, identifier) a heading opens with, if it says where the text
    below is, and nothing else."""
    line = re.sub(r"[*_`]", "", line.lstrip("# \t")).rstrip("# \t")
    if m := _BARE_VERSION.match(line):
        kind, ident, end = "version", m["id"], m.end()
    elif m := _NUMBERED.match(line):
        kind, ident, end = "section", m["id"], m.end()
        if not _is_place("numbered", ident):
            return None
    else:
        first = next((p for p in _places(line) if line[:p[2]].strip("[(") == ""), None)
        if first is None:
            return None
        kind, ident, _, end = first
    rest = line[_OF_LAW.match(line, end).end():]
    if separator := _SEPARATOR.match(rest):
        # "Art. 5, 6", "v1, v2", "Section 2.1 - 2.4"
        after = rest[separator.end():]
        if (rest.lstrip().startswith(",") and after[:1].isdigit()
                or _MONTH.match(after)  # "12. Maggio"
                or re.fullmatch(r"[\d.]+", after) and not _YEAR.fullmatch(after)
                or any(p[0] == kind and p[2] == 0 for p in _places(after))):
            return None
    else:
        title = rest.strip()
        if (not rest[0].isspace() or not title[0].isupper()
                or _NO_TITLE.match(title) or _MAIN_VERB.match(title) or _MONTH.match(title)
                or re.match(r"V\d", line)):  # "V8 Engines"
            return None
    return kind, ident


def labels(headings) -> list[str]:
    """What a verifier may know of the ``headings`` a text falls under
    (outermost first): "article 577", "version 2 (v2)", ... An outer label is
    dropped when a heading below it names another place of the same kind
    ("## v2" > "### Behaviour in v1")."""
    found: list[tuple[str, str]] = []
    for line in headings:
        named = {(kind, ident) for kind, ident, _, _ in _places(line)}
        own = _opening(line)
        named |= {own} if own else set()
        found = [f for f in found if not any(k == f[0] and i != f[1] for k, i in named)]
        if own and own not in found:
            found.append(own)
    return [f"{kind} {ident}" + (f" (v{ident})" if kind == "version" else "")
            for kind, ident in found]
