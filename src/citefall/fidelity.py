"""Deterministic claim-fidelity checks (Phase 2).

The verbatim-span contract proves a claim points at real source text. It does
not prove the claim says what that text says: an extractor can copy the right
span and still write 80% for 90%, drop a "not", or swap the entity. This
module catches the mechanical versions of those errors without an LLM.

Every number, date, unit, negation and entity in the claim must appear in the
span or in what it is read with (:class:`Passage`): its context window, the line
introducing the list it is an item of, the headings above it. Negation is checked in both directions:
a claim may not add a negation the text lacks, nor drop one the *span* states,
one that denies the items of the list it belongs to, or one its sentence puts
on what the claim says.

The checker only flags. Flags go to the review queue; they never block a
write, because a faithful paraphrase can still trip a lexical check
("a quarter" vs "25%"). Numbers written as words are read by
:mod:`citefall.numwords`. The verbatim-span check stays the only hard gate.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from .numwords import NumberWord, noun_after, noun_of_list, number_words

# ---------- context window ----------

_SENTENCE_BREAK = re.compile(r"[.!?][\"')\]]*\s+")


def context_window(
    text: str, start: int, end: int, *, radius: int = 1, max_chars: int = 600,
) -> tuple[int, int]:
    """Offsets of the span's enclosing sentence plus ``radius`` sentences on
    each side, never crossing a paragraph break, capped at ``max_chars``
    (trimmed symmetrically around the span). Always contains ``[start, end)``.

    To change how windows are computed, write a new function and point this
    one at it. Never edit :func:`_context_window_v2`: schema migration 2
    backfilled existing stores with it.
    """
    return _context_window_v2(text, start, end, radius=radius, max_chars=max_chars)


def _context_window_v2(
    text: str, start: int, end: int, *, radius: int = 1, max_chars: int = 600,
) -> tuple[int, int]:
    """Frozen: the windowing schema migration 2 wrote. See context_window."""
    if not 0 <= start <= end <= len(text):
        return start, end
    para_start = text.rfind("\n\n", 0, start)
    para_start = 0 if para_start < 0 else para_start + 2
    para_end = text.find("\n\n", end)
    para_end = len(text) if para_end < 0 else para_end
    para_start = min(para_start, start)
    para_end = max(para_end, end)

    # Sentence start offsets within the paragraph.
    starts = [para_start] + [
        m.end() for m in _SENTENCE_BREAK.finditer(text, para_start, para_end)
    ]
    first = max(i for i, s in enumerate(starts) if s <= start)
    last = max(i for i, s in enumerate(starts) if s < end) if end > start else first
    lo = starts[max(0, first - radius)]
    hi_idx = last + radius + 1
    hi = starts[hi_idx] if hi_idx < len(starts) else para_end

    budget = max(0, max_chars - (end - start))
    left = budget // 2
    lo = max(lo, start - left)
    hi = min(hi, end + (budget - left))

    while lo < start and text[lo].isspace():
        lo += 1
    while hi > end and text[hi - 1].isspace():
        hi -= 1
    return lo, hi


# ---------- where a span sits ----------

# "- x", "3) x", "a. x", "(iv) x", "5-bis) x", "5.1) x"
_LIST_ITEM = re.compile(
    r"([ \t]*)(?:[-*+•–—]|\(?(?:\d{1,3}(?:[.-]\w{1,10})*|[a-zA-Z]|[ivxIVX]{1,5})[.)])[ \t]+")
_MD_HEADING = re.compile(r"(#{1,6})[ \t]+\S")
_UNDERLINE = re.compile(r" {0,3}(?:={2,}|-{2,})")
# Unlike _SENTENCE_BREAK, doesn't stop at "art. 5" or "e.g. this".
_SENTENCE_START = re.compile(r"[.!?][\"')\]]*\s+(?=[\"'(\[]?[A-ZÀ-ÖØ-Þ])")
_MAX_TITLE = 300
_MAX_SENTENCE = 2000

# Abbreviations, by what may follow their full stop inside a sentence. English
# or Italian words ("cost.", "sent.", "on.", "all.", "set.") are left out: they
# really end sentences.
# A title or a word that always announces something: never the last word.
_BEFORE_ANYTHING = re.compile(
    r"mrs?|ms|messrs|dr|prof|hon|rev|st|mt|dott|dott\.ssa|sigg?|sig\.ra|avv"
    r"|vs|cfr?|viz|e\.g|i\.e|sez", re.IGNORECASE)
# Announces a number: "art. 62", "No. 5", "approx. 50", "vol. II", "Dec. 2019".
_BEFORE_NUMBER = re.compile(
    r"artt?|nn?|nos?|nr|num|sect?|para?|pp?|pagg?|cc?|co|ch|vol|figg?|tab|reg|lett|vv?|ss?|ll?"
    r"|approx|ca|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|genn?|febbr?|giu|lug|ott|dic",
    re.IGNORECASE)
_DOTTED = re.compile(r"[^\W\d_](?:\.[^\W\d_]{1,4})*")  # "c.p", "d.lgs", "U.S", an initial
_WORD_BEFORE = re.compile(r"[^\W\d_]+(?:\.[^\W\d_]+)*$")
_OPENING_MARKS = re.compile(r"[\"'“‘«(\[]*")
_NEXT_NUMBER = re.compile(r"[$€£]?\s?\d|(?!I\b)[IVXLC]+\b")


def _ends_sentence(text: str, sentence_start: int, stop: re.Match) -> bool:
    """Does ``stop``, a match of _SENTENCE_BREAK, end the sentence that starts
    at ``sentence_start``?

    Not every full stop does: "di cui all'art. 62 c.p. e non giustifica". But an
    abbreviation can also be the last word ("ai sensi dell'art. 577 c.p. La
    separazione ..."), so what follows decides. In doubt the sentence ends: a
    neighbouring one can hide a wrong number or a missing negation.
    """
    pos = _OPENING_MARKS.match(text, stop.end()).end()
    if "\n" in stop[0] and _LIST_ITEM.match(text, stop.end()):
        return True
    word = _WORD_BEFORE.search(text, max(sentence_start, stop.start() - 20), stop.start())
    abbreviation = word[0] if word and stop[0][0] == "." else ""
    following = re.compile(r"[^\W\d_]+").match(text, pos)
    if following and following[0].islower():
        # A capital opens a sentence, unless the text doesn't use them. After a
        # mark it may not: 'See it. [authority.py](...)'.
        first = re.compile(r"[^\W\d_]").search(text, sentence_start, stop.start())
        capitals = first and first[0].isupper() and pos == stop.end()
        return not (capitals or _DOTTED.fullmatch(abbreviation)
                    or _BEFORE_ANYTHING.fullmatch(abbreviation)
                    or _BEFORE_NUMBER.fullmatch(abbreviation)
                    or abbreviation.lower() in {"etc", "ecc", "inc", "ltd", "corp", "jr", "sr"})
    if _BEFORE_ANYTHING.fullmatch(abbreviation):
        return False
    if _NEXT_NUMBER.match(text, pos) and _BEFORE_NUMBER.fullmatch(abbreviation):
        return False
    # "D.L. 93/2013": such a number opens no sentence.
    return not (_DOTTED.fullmatch(abbreviation) and re.compile(r"\d+/\d").match(text, pos))


def _sentence(text: str, start: int, end: int) -> tuple[int, int]:
    """Offsets of the sentence or sentences ``[start, end)`` is in, within its
    paragraph and at most _MAX_SENTENCE long. Computed whenever a claim is read,
    so it can change freely, unlike the stored :func:`context_window`."""
    lo = text.rfind("\n\n", 0, start)
    lo = 0 if lo < 0 else min(lo + 2, start)
    hi = text.find("\n\n", end)
    hi = len(text) if hi < 0 else hi
    for stop in _SENTENCE_BREAK.finditer(text, lo, hi):
        if not _ends_sentence(text, lo, stop):
            continue
        if stop.end() <= start:
            lo = stop.end()
        elif stop.end() >= end:
            hi = stop.end()
            break
    budget = max(0, _MAX_SENTENCE - (end - start))
    lo, hi = max(lo, start - budget // 2), min(hi, end + budget - budget // 2)
    while lo < start and text[lo].isspace():
        lo += 1
    while hi > end and text[hi - 1].isspace():
        hi -= 1
    return lo, hi


def _lines(text: str, end: int) -> list[tuple[int, str]]:
    """(offset, line) for the lines starting before ``end``."""
    out, pos = [], 0
    for line in text.splitlines(keepends=True):
        if pos >= end:
            break
        out.append((pos, line.rstrip()))
        pos += len(line)
    return out


def _headings(text: str) -> list[tuple[int, int, list[str]]]:
    """(start, end, path) of each heading of ``text``: the Markdown ones ("# x",
    or a line of its own underlined with "===" or "---"), and for a document
    that opens with a title line, that line. ``path`` is the heading and those
    above it, outermost first, verbatim."""
    out: list[tuple[int, int, list[str]]] = []
    path: list[tuple[int, str]] = []  # (level, line)
    fenced = False
    lines = _lines(text, len(text))
    first = next((i for i, (_, line) in enumerate(lines) if line), None)
    for i, (offset, line) in enumerate(lines):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        title = line.strip()
        if fenced or not title:
            continue
        m = _MD_HEADING.match(line)
        below = lines[i + 1][1] if i + 1 < len(lines) else None
        alone = (not i or not lines[i - 1][1] or bool(out) and out[-1][1] == offset) and (
            len(title) <= _MAX_TITLE and not _LIST_ITEM.match(line))
        last = i
        if m:
            level = len(m[1])
        elif (alone and below and _UNDERLINE.fullmatch(below)
                and title[0] not in ">|" and not _UNDERLINE.fullmatch(line)):
            level, last = 1 if "=" in below else 2, i + 1
        elif i == first and below == "" and alone and title[-1] not in ".:;,!?":
            level, line = 0, title
        else:
            continue
        path = [h for h in path if h[0] < level] + [(level, line)]
        end = lines[last + 1][0] if last + 1 < len(lines) else len(text)
        out.append((offset, end, [h for _, h in path]))
    return out


def sections(text: str) -> list[tuple[int, list[str]]]:
    """(offset, headings above it, outermost first) for each stretch of
    ``text`` with its own headings (:func:`_headings`); the first has none."""
    return [(0, []), *((end, path) for _, end, path in _headings(text))]


def headings(text: str, pos: int) -> list[str]:
    """The headings ``pos`` falls under, outermost first (see :func:`sections`)."""
    return [path for start, path in sections(text) if start <= pos][-1]


def _list_item(text: str, start: int) -> tuple[str, tuple[int, int]] | None:
    """If ``start`` is in a list item: the text that introduces the list (""
    if nothing ending in a colon does), and the item's offsets."""
    lines = _lines(text, start + 1)
    i = len(lines) - 1
    while i >= 0 and lines[i][1] and not _LIST_ITEM.match(lines[i][1]):
        i -= 1
    if i < 0 or not lines[i][1]:
        return None
    item_start = lines[i][0]
    item_end = item_start
    for n, line in enumerate(text[item_start:].splitlines(keepends=True)):
        if n and (not line.strip() or _LIST_ITEM.match(line)):
            break
        item_end += len(line)
    bounds = (item_start, item_end)

    indent = len(_LIST_ITEM.match(lines[i][1])[1])
    below = indent  # indent of the nearest item below the line being read
    while i > 0:
        i -= 1
        line = lines[i][1]
        if not line:
            continue
        marker = _LIST_ITEM.match(line)
        if marker and len(marker[1]) >= indent:  # a sibling, or a sibling's child
            below = len(marker[1])
            continue
        # The paragraph (or parent item) this line ends.
        top = i
        while top > 0 and not _LIST_ITEM.match(lines[top][1]) and lines[top - 1][1]:
            top -= 1
        top_marker = _LIST_ITEM.match(lines[top][1])
        if line.endswith(":") and below <= indent:
            lead_start, lead_end = lines[top][0], lines[i][0] + len(line)
            for m in _SENTENCE_START.finditer(text, lead_start, lead_end):
                lead_start = m.end()
            lead = text[lead_start:lead_end].strip()
            outer = _list_item(text, lines[top][0]) if top_marker else None
            return "\n".join(t for t in [outer[0] if outer else "", lead] if t), bounds
        if not top_marker or len(top_marker[1]) < indent:
            break
        i, below = top, len(top_marker[1])  # the wrapped text of a sibling
    return "", bounds


@dataclass(frozen=True)
class Passage:
    """What a span has to be read with. A span is often a fragment: a list
    item whose penalty, limit or subject is stated by the line introducing the
    list, or a clause of a longer sentence. All of it is source text, derived
    from the source and the span's offsets, never stored."""
    span: str
    headings: list[str]
    lead_in: str    # what introduces the list the span is an item of
    sentence: str   # the sentence or list item around the span
    window: str     # the neighbouring sentences too (context_window)
    sentence_start: int  # offset of ``sentence``
    span_start: int = 0  # offset of ``span``

    @property
    def _intro(self) -> str:
        """``lead_in`` without the lines that are headings ("## Not allowed:")."""
        return "\n".join(line for line in self.lead_in.split("\n")
                         if not _MD_HEADING.match(line))

    @property
    def outside_span(self) -> tuple[str, str]:
        """``sentence`` before and after the span."""
        at = self.span_start - self.sentence_start
        return self.sentence[:at], self.sentence[at + len(self.span):]

    @property
    def statement(self) -> str:
        """The lead-in and the sentence the span is part of, or "" when the
        span already is that whole statement."""
        text = "\n".join(t for t in (self._intro, self.sentence) if t)
        strip = " \t\n.;:,!?"
        return "" if text.strip(strip) == self.span.strip(strip) else text

    @property
    def text(self) -> str:
        """The lead-in and the neighbouring sentences, without the headings."""
        return "\n".join(t for t in (self._intro, self.window) if t)

    @property
    def around(self) -> str:
        """The neighbouring sentences, to check the labels against. Not for a
        list item: its neighbours are the other items, about other cases."""
        return "" if self.lead_in else self.window

    @property
    def context(self) -> str:
        """Everything: headings, lead-in, neighbouring sentences. For the
        fidelity checker only: never show a verifier a heading."""
        return "\n".join(t for t in (*self.headings, self.text) if t)


def passage(text: str, start: int, end: int,
            window: tuple[int, int] | None = None) -> Passage:
    """The :class:`Passage` of ``text[start:end]``. ``window`` is the claim's
    stored context window, if it has one."""
    lo, hi = window or context_window(text, start, end)
    s_lo, s_hi = _sentence(text, start, end)
    lead_in, item = _list_item(text, start) or ("", None)
    if item:  # a list without blank lines is one "sentence": keep to the item
        s_lo, s_hi = min(start, max(s_lo, item[0])), max(end, min(s_hi, item[1]))
    if lead_in and lead_in in text[s_lo:s_hi]:
        lead_in = ""
    # A heading without a blank line around it isn't part of the sentence.
    lo, hi = min(lo, s_lo), max(hi, s_hi)
    for above, below, _ in _headings(text):
        if below <= start:
            lo, s_lo = max(lo, below), max(s_lo, below)
        elif above >= end:
            hi, s_hi = min(hi, above), min(s_hi, above)
    while s_lo < start and text[s_lo].isspace():
        s_lo += 1
    return Passage(text[start:end], headings(text, start), lead_in,
                   text[s_lo:s_hi].strip(), text[lo:hi].strip(), s_lo, start)


# ---------- fidelity ----------

@dataclass(frozen=True)
class FidelityIssue:
    kind: str      # number | date | unit | negation | entity
    value: str
    message: str
    direction: str | None = None  # negation: added | dropped; number: sign | word

    def to_dict(self) -> dict:
        d = {"kind": self.kind, "value": self.value, "message": self.message}
        if self.direction:
            d["direction"] = self.direction
        return d


_MONTHS = {
    # English
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
    # Italian
    "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5,
    "giugno": 6, "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10,
    "novembre": 11, "dicembre": 12,
}
# "may" is too common a word to treat as a month on its own.
_MONTH_RE = re.compile(
    r"\b(" + "|".join(m for m in _MONTHS if m != "may") + r")\b", re.IGNORECASE,
)
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_DMY_DATE = re.compile(r"(?<!\d)(\d{1,2})[/.](\d{1,2})[/.](\d{4})(?!\d)")

# Longest alternatives first so "per cent" wins over "per".
_UNITS = {
    "%": "pct", "percent": "pct", "per cent": "pct", "per cento": "pct",
    "percento": "pct",
    "km": "km", "kilometers": "km", "kilometres": "km", "chilometri": "km",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "kg": "kg", "kilograms": "kg", "chili": "kg",
    "lb": "lb", "lbs": "lb", "pounds": "lb",
    "g": "g", "grams": "g", "mg": "mg",
    "ms": "ms", "milliseconds": "ms",
    "s": "s", "sec": "s", "second": "s", "seconds": "s", "secondi": "s",
    "min": "min", "minutes": "min", "minuti": "min",
    "h": "h", "hours": "h", "ore": "h",
    "kwh": "kwh", "kw": "kw", "w": "w",
    "mb": "mb", "gb": "gb", "tb": "tb",
    "day": "day", "days": "day", "giorni": "day", "giorno": "day",
    "week": "week", "weeks": "week", "settimane": "week",
    "month": "month", "months": "month", "mesi": "month", "mese": "month",
    "year": "year", "years": "year", "anni": "year", "anno": "year",
    "usd": "usd", "$": "usd", "dollar": "usd", "dollars": "usd", "dollari": "usd",
    "eur": "eur", "€": "eur", "euro": "eur", "euros": "eur", "£": "gbp",
}
# "pounds" is a weight or a currency.
_SAME_UNIT = {frozenset({"lb", "gbp"})}
_UNIT_ALT = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
# Scale words multiply the number: "5 million" is 5000000, not 5.
_SCALES = {
    "thousand": 10**3, "k": 10**3, "mila": 10**3,
    "million": 10**6, "millions": 10**6, "milione": 10**6, "milioni": 10**6,
    "billion": 10**9, "billions": 10**9, "bn": 10**9, "miliardo": 10**9,
    "miliardi": 10**9, "trillion": 10**12,
}
_SCALE_ALT = "|".join(sorted(_SCALES, key=len, reverse=True))
_NUMBER = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)*)"
    r"(?:\s?(" + _SCALE_ALT + r")(?![\w]))?"
    r"(?:\s?(" + _UNIT_ALT + r")(?![\w]))?",
    re.IGNORECASE,
)
# What may stand right before a number: a minus sign ("-5", "-$5", "$-5") and
# a currency symbol. A dash after a word or a number is a hyphen or a range
# ("GPT-4", "5-10", "5 -10"), and so is one followed by a space.
_SIGN_AND_CURRENCY = re.compile(
    r"(?P<sign>(?:(?<=[\s(\[=:<>~≈\"'“‘,;])|(?<![\s\S]))(?<!\d\s)[-−–])?"
    r"(?P<currency>[$€£]\s?)?(?P<inner>(?<=[$€£])[-−–])?$")
# After a number in words, a unit of one or two letters is another word ("due mi").
_UNIT_AFTER_WORD = re.compile(
    r"[\s-]?(" + "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True)
                        if len(u) > 2 or u in ("%", "$", "€", "£", "km", "kg"))
    + r")(?!\w)", re.IGNORECASE)
# Tokens mixing letters and digits (v2, GPT-4, B2B) are identifiers; "2nd" isn't.
_IDENTIFIER = re.compile(r"\b(?!\d+(?:st|nd|rd|th)\b)(?=\w*[A-Za-z])(?=\w*\d)[\w]+(?:-\w+)*\b")

_NEGATION_WORDS = (
    r"not|never|none|neither|nor|without|cannot|"
    r"non|mai|nessun[oa]?|né|senza|neppure|nemmeno"
)
# "no" but not the abbreviation "No. 5"; contractions with either apostrophe.
_NEGATION = re.compile(
    rf"\b(?:{_NEGATION_WORDS})\b|\bno\b(?!\.?\s*\d)|n['’]t\b", re.IGNORECASE,
)
_TOKEN = re.compile(r"[\w'’]+")
_AUXILIARIES = {
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did",
    "has", "have", "had", "will", "would", "can", "could", "may", "might",
    "shall", "should", "must", "longer", "è", "sono", "era", "erano", "ha",
    "hanno", "viene", "vengono", "si",
}

_STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "in", "on",
    "at", "of", "for", "by", "to", "and", "or", "but", "if", "when", "as",
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "da", "del",
    "della", "dei", "nel", "nella", "per", "con", "e", "o", "se", "che",
}
_CAPITALIZED = re.compile(r"\b[A-ZÀ-Ý][\w'’-]*")
# "L'articolo" is "articolo" with an elided article, not a name.
_ELISION = re.compile(r"^(?:l|un|d|(?:de|ne|a|su|da|que|co)ll?)['’](?=\w)", re.IGNORECASE)


def _canon(digits: str, scale: int) -> str:
    return format((Decimal(digits) * scale).normalize(), "f")


def _number_values(raw: str, scale: int = 1) -> set[str]:
    """The values a written number can mean, canonicalized. A separator is
    dropped only when it groups thousands; otherwise it is a decimal point
    (so 9.0 stays 9, never 90). "2,500" is ambiguous (en 2500, it 2.5) and
    yields both."""
    seps = [c for c in raw if c in ".,"]
    if not seps:
        return {_canon(raw, scale)}
    if len(set(seps)) == 2:  # 1,234.5 or 1.234,5: the last separator is decimal
        dec = raw[max(raw.rfind("."), raw.rfind(","))]
        thou = "," if dec == "." else "."
        return {_canon(raw.replace(thou, "").replace(dec, "."), scale)}
    sep = seps[0]
    head, *groups = raw.split(sep)
    grouped = len(head) <= 3 and all(len(g) == 3 for g in groups)
    if len(groups) > 1:  # 1,000,000: only a thousands grouping reads as a number
        return {_canon(raw.replace(sep, ""), scale)} if grouped else {raw}
    values = {_canon(raw.replace(sep, "."), scale)}
    if grouped:
        values.add(_canon(raw.replace(sep, ""), scale))
    return values


def _strip_dates(text: str) -> tuple[str, list[tuple[str, set[tuple]]]]:
    """Remove numeric dates; return them as (as written, possible (y, m, d)).
    ISO order is unambiguous; d/m/y may also be m/d/y."""
    dates: list[tuple[str, set[tuple]]] = []

    def iso(m):
        dates.append((m[0], {(int(m[1]), int(m[2]), int(m[3]))}))
        return " "

    def dmy(m):
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        dates.append((m[0], {(y, b, a), (y, a, b)}))
        return " "

    text = _ISO_DATE.sub(iso, text)
    text = _DMY_DATE.sub(dmy, text)
    return text, dates


def _unit_after_word(text: str, n: NumberWord) -> str | None:
    m = _UNIT_AFTER_WORD.match(text, n.end)
    return _UNITS[m[1].lower()] if m else None


def _is_count(n: NumberWord, unit: str | None) -> bool:
    """A small number in words may be the writer's own count or an article
    ("the two methods", "un anno"), where a digit would state a quantity."""
    return not n.beside_number and (n.value == 1 or n.value <= 12 and unit is None)


def _same_noun(a: str | None, b: str | None) -> bool:
    return bool(a and b) and _stem(a) == _stem(b)


def _in_words(value: str, claim: str, at: re.Match, evidence: str,
              doubtful: list[NumberWord]) -> bool:
    """Is a number of the claim, written in digits at ``at``, one of the
    evidence's words that may not be numbers? Only if it goes with the same
    noun, and an ordinal is no quantity ("2 days" isn't "the second day"):
    "2nd paragraph" or "paragraph 2" is "the second paragraph", "1 item"
    is "one item"."""
    quantity = _UNIT_AFTER_WORD.match(claim, at.end(1))
    for n in doubtful:
        if str(n.value) != value or n.ordinal and quantity:
            continue
        if n.ordinal:
            nouns = noun_of_list(evidence, n.start, n.end)
            if any(_same_noun(a, b) for a in noun_of_list(claim, at.start(1), at.end(1))
                   for b in nouns):
                return True
        elif _same_noun(noun_after(claim, at.end(1)), noun_after(evidence, n.end)):
            return True
    return False


def _numbers(text: str) -> list[tuple[str, set[str], str | None, re.Match]]:
    """(as written, possible values, canonical unit or None, match) for the
    numbers written in digits, dates removed."""
    out = []
    for m in _NUMBER.finditer(text):
        scale = _SCALES[m[2].lower()] if m[2] else 1
        unit = _UNITS.get(m[3].lower()) if m[3] else None
        written = m[1] + (f" {m[2]}" if m[2] else "")
        values = _number_values(m[1], scale)
        before = _SIGN_AND_CURRENCY.search(text, max(0, m.start() - 6), m.start())
        if before["currency"]:
            unit = _UNITS[before["currency"].strip()]
        if before["sign"] or before["inner"]:
            written = "-" + written
            values = {v if v == "0" else "-" + v for v in values}
        out.append((written, values, unit, m))
    return out


def _unit_matches(unit: str, found: set) -> bool:
    return unit in found or any(frozenset({unit, u}) in _SAME_UNIT for u in found)


def _opposite(value: str) -> str:
    return value[1:] if value.startswith("-") else "-" + value


def _first_negation(text: str) -> str | None:
    m = _NEGATION.search(text)
    return m[0] if m else None


def _is_negation(token: str) -> bool:
    return bool(_NEGATION.fullmatch(token)) or bool(re.search(r"n['’]t$", token))


def _negated_heads(text: str) -> list[str]:
    """The word each negation in ``text`` applies to: the next token that
    isn't an auxiliary ("is not *safe*", "did not *improve*")."""
    toks = [t.lower() for t in _TOKEN.findall(text)]
    heads = []
    for i, t in enumerate(toks):
        if not _is_negation(t):
            continue
        for nxt in toks[i + 1:i + 4]:
            if nxt not in _AUXILIARIES and not _is_negation(nxt):
                heads.append(nxt)
                break
    return heads


def _stem(word: str) -> str:
    return word[:max(4, len(word) - 2)]


def _mentions(text: str, head: str) -> bool:
    stem = _stem(head)
    return any(t.lower().startswith(stem) for t in _TOKEN.findall(text))


_CLAUSE_TOKEN = re.compile(r"[\w'’]+|[;:.!?,]")


def _negation_near(text: str, head: str, window: int = 3) -> bool:
    """Does a negation precede a form of ``head`` within ``window`` tokens of
    the same clause?"""
    stem = _stem(head)
    toks = [t.lower() for t in _CLAUSE_TOKEN.findall(text)]
    for i, tok in enumerate(toks):
        if not tok.startswith(stem):
            continue
        for prev in reversed(toks[max(0, i - window):i]):
            if prev in ";:.!?,":
                break
            if _is_negation(prev):
                return True
    return False


# ---------- a negation the quote leaves out ----------

# Words that can stand between a negation and the word it denies ("do not
# *have the right*", "non possono *avere alcun diritto*").
_LIGHT_WORDS = _AUXILIARIES | _STOPWORDS | {
    "any", "all", "some", "such", "their", "his", "her", "our", "your", "from", "with",
    "there", "having", "ever", "yet", "even", "always",
    "ai", "al", "allo", "alla", "alle", "agli", "dello", "delle", "degli", "nei", "nello",
    "nelle", "negli", "dal", "dalla", "dai", "dalle", "sul", "sulla", "sui", "sulle", "su",
    "alcun", "alcuno", "alcuna", "ho", "hai", "abbiamo", "avete", "abbia", "abbiano",
    "avere", "aver", "avuto", "aveva", "avevano", "avrà", "avranno", "avrebbe", "essere", "sia",
    "siano", "sarà", "saranno", "stato", "stata", "stati", "state", "può", "possono",
    "possa", "possano", "potrà", "potranno", "deve", "devono", "debba", "debbano", "dovrà",
    "più", "ancora", "sempre", "anche", "ci", "vi", "ne", "gli", "loro",
}
# A negation with one of these denies nothing by itself: "not only members",
# "non più di 50", "non-members", "whether or not", "no. 5".
_NOT_A_DENIAL = re.compile(
    r"-|\s+(?:only|just|merely|solely|solo|soltanto|solamente|unicamente"
    r"|più\s+(?:di|del\w*|che))\b", re.IGNORECASE)
_WHETHER_OR = re.compile(r"\bwhether\s+or\s+$", re.IGNORECASE)
_NOT_TRUE_THAT = re.compile(
    r"\s*(?:(?:is|was|è|sia|era)\s+)?(?:true|the\s+case|vero)\s+(?:that|che)\b", re.IGNORECASE)
# "Not paid until 30 days have passed", "non spetta se non ai soci": what
# follows holds, although the main verb is negated.
_EXCEPTION = re.compile(
    r"\b(?:unless|until|till|before|except|but|other\s+than|se\s+non|finché|fino\s+a\w*|prima"
    r"|salvo|tranne|eccetto|fuorché|ma|bensì)\b", re.IGNORECASE)
# These deny their noun, so only what is said of it in the same clause.
_NEGATIVE_DETERMINER = re.compile(r"no|none|neither|nessun[oa]?", re.IGNORECASE)
_OTHER_CLAUSE = re.compile(r",|\b(?:which|who|that|and|che|cui|e|ed)\b", re.IGNORECASE)
_WORD_OR_BREAK = re.compile(r"[\w'’]+|[,;:.!?|]")


def _denied_word(text: str, pos: int) -> re.Match | None:
    """The word a negation ending at ``pos`` applies to: the next one with a
    meaning of its own, in the same clause."""
    if m := _NOT_TRUE_THAT.match(text, pos):
        pos = m.end()
    for _ in range(8):
        m = _WORD_OR_BREAK.search(text, pos)
        if m is None or m[0] in ";:.!?|":
            return None
        pos = m.end()
        if m[0] == ",":  # "not, in any case, entitled"
            pos = text.find(",", pos) + 1
            if not pos:
                return None
            continue
        word = _ELISION.sub("", m[0].lower())
        adverb = word.endswith(("ly", "mente")) and word != "diversamente"
        if not (word in _LIGHT_WORDS or adverb or _is_negation(word)):
            return m
    return None


def _negation_around(claim: str, before: str, span: str, after: str) -> str | None:
    """A negation in the span's sentence but outside the span that denies what
    the (affirmative) claim says, or None.

    Most negations around a quote are about something else ("whoever does not
    pay in 30 days loses the right to a refund"). One counts only if the claim
    repeats the very word it denies ("members do *not* have the *right* to a
    refund"), and the sentence doesn't also affirm that word. A claim that
    puts the denied word differently is therefore missed.
    """
    text = before + span + after
    lo, hi = len(before), len(before) + len(span)
    negations = [m for m in _NEGATION.finditer(text)]
    denied = {}  # offset of the word -> negation
    for neg in negations:
        word = _denied_word(text, neg.end())
        if word:
            denied[word.start()] = neg, word
    for neg, word in denied.values():
        if lo <= neg.start() < hi or _NOT_A_DENIAL.match(text, neg.end()):
            continue
        if _WHETHER_OR.search(text, 0, neg.start()):
            continue
        if text[:neg.start()].lower().endswith("se ") and negations[0] is not neg:
            continue  # the exception to an earlier negation: "non ... se non"
        stem = _stem(_ELISION.sub("", word[0].lower()))
        if not re.search(rf"(?<!\w){re.escape(stem)}" + ("" if len(stem) > 3 else r"(?!\w)"),
                         claim.lower()):
            continue
        if not lo <= word.start() < hi:  # the claim's word may come from elsewhere
            if ";" in text[word.end():lo] or ";" in text[hi:neg.start()]:
                continue
            if any(_ELISION.sub("", t[0].lower()).startswith(stem) and t.start() not in denied
                   for t in _TOKEN.finditer(text)):
                continue
            if _EXCEPTION.search(text[word.end():lo]):
                continue
            if _NEGATIVE_DETERMINER.fullmatch(neg[0]) and (
                    neg.start() >= hi or _OTHER_CLAUSE.search(text[word.end():lo])):
                continue
        return neg[0]
    return None


# ---------- a negation in the line introducing a list ----------

# Opens a side clause that a comma closes: "if not cancelled, members get:".
_SIDE_CLAUSE = re.compile(
    r"\b(?:if|unless|when|whenever|where|because|since|although|though|once|whether|provided"
    r"|as\s+long\s+as|except|se|quando|qualora|poiché|perché|siccome|sebbene|benché|ancorché"
    r"|allorché|purché|finché|affinché|laddove|ove|dove|(?:caso|casi)\s+in\s+cui|salvo|tranne"
    r"|eccetto|a\s+meno\s+che)\b", re.IGNORECASE)
# These also open a title, which a comma doesn't end ("Members who cannot vote,
# by law:"), so their clause ends only where the main verb comes.
_RELATIVE = re.compile(
    r"\b(?:who|whom|whose|whoever|which|that|chi|chiunque|che|cui|quale|quali)\b", re.IGNORECASE)
# Verbs of a main clause a list can complete, after a side clause without a
# comma ("members who do not cancel *get*:").
_MAIN_VERB = re.compile(
    r"(?<!\bto )(?<!\band )(?<!\bor )(?<!\be )(?<!\bed )(?<!\bo )"
    r"\b(?:is|are|was|were|has|have|had|will|would|can|could|may|might|shall|should|must"
    r"|gets?|receives?|pays?|owes?|loses?|keeps?|needs?|includes?"
    r"|è|sono|era|erano|ha|hanno|sarà|saranno|può|possono|deve|devono|va|vanno|viene|vengono"
    r"|riceve|ricevono|ottiene|ottengono|perde|perdono|paga|pagano|conserva|conservano"
    r"|mantiene|mantengono|risponde|rispondono|spetta|spettano)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r",(?!\d)|[;:—–]")
# "no more than 50", "non oltre 50": a limit, not a denial.
_LIMIT = re.compile(
    r"\s+(?:(?:more|less|fewer|later|earlier|longer|greater|higher|lower)\s+than"
    r"|meno\s+(?:di|del\w*|che)|oltre|(?:inferior|superior)[ei])\b", re.IGNORECASE)
# "i non residenti", "ai non soci": who they are, not what is denied.
_NON_NOUN = re.compile(
    r"\b(?:il|lo|la|i|gli|le|(?:a|da|de|ne|su)(?:l|i|llo|lla|lle|gli))\s+$", re.IGNORECASE)
_NOT_BEING = re.compile(r"\s+(?:being|having|\w+ndo)\b", re.IGNORECASE)
_NEW_CLAUSE = re.compile(r";|\b(?:but|whereas|ma|bensì)\b|,\s*(?:while|mentre)\b", re.IGNORECASE)
# "Things that are not allowed *are:*" says what the items are.
_COPULA = re.compile(r"is|are|was|were|includes?|è|sono|era|erano", re.IGNORECASE)
_WITHOUT = re.compile(r"without|senza", re.IGNORECASE)
_WITH_NO = re.compile(r"\b(?:with|at)\s+$", re.IGNORECASE)
_THE_LIST = re.compile(r"\b(?:following|these|seguent[ei]|quest[ei])\b", re.IGNORECASE)
_LIST_IS_SUBJECT = re.compile(r"\b(?:following|seguent[ei])\b", re.IGNORECASE)
# Not the clause the list completes: "(if not late)", "`None`".
_ASIDE = re.compile(r"\([^()]*\)(?!\s*:?\s*$)|`[^`]*`")


def _nothing_but_the_list(rest: str) -> bool:
    return all(w.lower() in _LIGHT_WORDS or _THE_LIST.fullmatch(w) for w in _TOKEN.findall(rest))


def _reaches_list(rest: str) -> bool:
    """Does what precedes ``rest``, the end of a lead-in, apply to the items?
    Yes if ``rest`` names the list ("without the following documents:") or
    leaves the phrase open ("unless the item is:")."""
    if _CLAUSE_END.search(rest.rstrip(" :*_")):
        return False
    words = _TOKEN.findall(rest)
    return bool(_THE_LIST.search(rest)) or not words or words[-1].lower() in _LIGHT_WORDS


def _in_side_clause(text: str, neg: re.Match) -> bool:
    """Is ``neg`` in a clause that ends before the list ``text`` introduces?"""
    ends = [m.end() for m in _CLAUSE_END.finditer(text, 0, neg.start())]
    start = ends[-1] if ends else 0
    # "if they do not pay, or do not cancel, members get:"
    while ends and re.match(r"\s*(?:or|nor|and|o|né|e|ed)\b", text[start:], re.IGNORECASE):
        ends.pop()
        start = ends[-1] if ends else 0
    before = text[start:neg.start()]
    side = _SIDE_CLAUSE.search(before) or _NOT_BEING.match(text, neg.end())
    # "That is not allowed:" isn't a relative clause.
    relative = [m for m in _RELATIVE.finditer(before)
                if m[0].lower() != "that" or before[:m.start()].strip()]
    if not (side or relative):
        return False
    closed = _CLAUSE_END.search(text.rstrip(" :*_"), neg.end())
    if closed and (side or start and not before[:relative[0].start()].strip()):
        return True  # also "members, who have not paid, get:"
    word = _denied_word(text, neg.end())
    verbs = list(_MAIN_VERB.finditer(text, word.end())) if word else []
    if _NEGATIVE_DETERMINER.fullmatch(neg[0]):
        verbs = verbs[1:]  # "if no refund *is* due, ..." is the side clause's own
    if not verbs or _RELATIVE.search(text, word.end(), verbs[0].start()):
        return False
    return not (_COPULA.fullmatch(verbs[-1][0]) and _nothing_but_the_list(text[verbs[-1].end():]))


def _negation_of_list(lead_in: str) -> str | None:
    """A negation in ``lead_in`` that denies the items of the list it
    introduces, whatever words a claim uses for them, or None.

    It does if it belongs to the clause the list completes ("the following is
    *not* allowed:", "a fee applies if the item is *not*:"), and doesn't if its
    own clause ends earlier ("if it is *not* late, the member gets:"). Clauses
    are told apart by a few function words, without parsing: when in doubt,
    the negation counts.
    """
    for text in re.split(r"(?<=:)\n", lead_in):  # one per level of a nested list
        text = _ASIDE.sub(lambda m: " " * len(m[0]), text)
        negations = list(_NEGATION.finditer(text))
        for neg in negations:
            end = neg.end()
            if _NOT_A_DENIAL.match(text, end) or _LIMIT.match(text, end):
                continue
            if _WHETHER_OR.search(text, 0, neg.start()):
                continue
            if neg[0].lower() == "non" and _NON_NOUN.search(text, 0, neg.start()):
                continue
            if text[:neg.start()].lower().endswith("se ") and negations[0] is not neg:
                continue  # "non ... se non", an exception
            if (_WITHOUT.fullmatch(neg[0]) or neg[0].lower() == "no"
                    and _WITH_NO.search(text, 0, neg.start())) and not (
                        _nothing_but_the_list(text[end:]) or _THE_LIST.search(text, end)):
                continue
            if not _LIST_IS_SUBJECT.search(text, 0, neg.start()) and (
                    _NEW_CLAUSE.search(text, end)
                    # the items are the exceptions
                    or any(_reaches_list(text[m.end():]) for m in _EXCEPTION.finditer(text, end))):
                continue
            if not _in_side_clause(text, neg):
                return neg[0]
    return None


# ---------- "No, ..." as an answer ----------

# "No, betrayal is not ...", "**No.** Il tradimento non ...": the answer to a
# question. Not the determiner ("No refund is due"), nor "No. 5".
_ANSWER_NO = re.compile(
    r"\bno\b(?!\.\s*\d)[*_\"'”’»)]*\s*(?:[,.;:!]|[-–—](?=\s))[*_\"'”’»)]*\s*", re.IGNORECASE)
_CLAUSE_START = re.compile(
    r",(?!\d)|[;:—–(]|\b(?:and|or|but|while|whereas|e|ed|o|ma|bensì|mentre)\b", re.IGNORECASE)
_BUT = re.compile(r"[;]|\b(?:but|while|whereas|ma|bensì|mentre)\b", re.IGNORECASE)
_ANY_WORD = re.compile(r"\w")
# "un delitto non colposo", "atti non previsti": the noun is qualified, nothing is
# denied. Without the endings that verbs have too ("non merita", "non muta", "non arriva").
_NON_ADJECTIVE = re.compile(
    r"\s+\w{2,}(?:os[oaie]|iv[oie]|bil[ei]|at[oaie]|ut[oie]|it[oie])\b", re.IGNORECASE)


def _denies(answer: str) -> bool:
    """Does ``answer``, the sentence after "No,", deny something in its main
    clause? Told by function words, as in :func:`_in_side_clause`, but here in
    doubt it doesn't: "No, betrayal is a mitigating factor, not an excuse" may
    be the wrong answer to "is it a mitigating factor?"."""
    for neg in _NEGATION.finditer(answer):
        at, end = neg.start(), neg.end()
        if (_NOT_A_DENIAL.match(answer, end) or _LIMIT.match(answer, end)
                or _WITHOUT.fullmatch(neg[0]) or _WHETHER_OR.search(answer, 0, at)
                or _WITH_NO.search(answer, 0, at)
                or neg[0].lower() == "non" and (
                    _NON_NOUN.search(answer, 0, at) or _NON_ADJECTIVE.match(answer, end))):
            continue
        if _BUT.search(answer, 0, at):
            return False
        starts = list(_CLAUSE_START.finditer(answer, 0, at))
        clause = starts[-1].end() if starts else 0
        before = answer[clause:at]
        if starts:
            # "a crime and is not excused"
            joined = starts[-1][0][0].isalpha() and all(
                w.lower() in _LIGHT_WORDS for w in _TOKEN.findall(before))
            # ", not an excuse", ", non una scusante"; but ", non integra"
            after = _TOKEN.search(answer, end)
            contrast = not _ANY_WORD.search(before) and (
                neg[0].lower() == "not" or not after or after[0].lower() in _STOPWORDS)
            if joined or contrast:
                continue
        # An earlier clause already affirms something: "the fee is due, and
        # members are not fined".
        bounds = [0, *(m.end() for m in starts)]
        if any(_MAIN_VERB.search(answer, lo, hi)
               and not _SIDE_CLAUSE.search(answer, lo, hi) and not _RELATIVE.search(answer, lo, hi)
               for lo, hi in zip(bounds, bounds[1:])):
            continue
        # "... is due because it is not late", "..., which is not waived"
        side = _SIDE_CLAUSE.search(before)
        relative = _RELATIVE.match(before.lstrip())
        if (side and _ANY_WORD.search(answer[:clause + side.start()])
                or relative and _ANY_WORD.search(answer[:clause])):
            continue
        if not _in_side_clause(answer, neg):
            return True
    return False


def _without_answer_no(claim: str) -> str:
    """``claim`` without each "No," that answers a question and is followed by
    a denial: it repeats that denial, and adds none of its own. Any other stays
    and counts as a negation, since "No, X is Y" may contradict a source that
    says X is Y, and what was asked isn't known here."""
    out, pos = [], 0
    for m in _ANSWER_NO.finditer(claim):
        if m.start() < pos or not (_opens_sentence(claim, m.start())
                                   or claim[:m.start()].rstrip().endswith(",")):
            continue
        lo = m.end()
        hi = _sentence(claim, lo, lo + 1)[1] if lo < len(claim) else lo
        if _denies(claim[lo:hi].split("\n")[0]):
            out.append(claim[pos:m.start()])
            pos = lo
    return "".join(out) + claim[pos:]


# ---------- a capital that only opens a sentence ----------

# Closed-class words: they open sentences and hardly ever name anybody. Left out
# because they are also names or companies: will, may, do, so, down, next; su, ma,
# mai, vi, ho, dalla, otto.
_FUNCTION_WORDS = _STOPWORDS | (_AUXILIARIES - {"will", "may", "do"}) | set("""
    all any both each every either neither no none nor not another other such same some
    several many most much more few fewer less least only also even just never always often
    he she we you they his her our their your my one ones there here nothing nobody
    everyone everything anyone anything someone something
    who whoever whom whose which whichever what whatever where wherever why how
    about above across after against along alongside although amid among around because
    before behind below beneath beside besides between beyond despite during except excluding
    from given including inside instead into off once onto out outside over per
    provided since than then though through throughout till together toward towards under
    unless unlike until up upon via whenever whereas whether while with within without yet
    therefore thus however moreover furthermore otherwise nevertheless nonetheless hence
    accordingly consequently meanwhile additionally finally
    first second third last previous subsequent following further additional certain
    various two three four five six seven eight nine ten

    avere aver avendo essere essendo sia siano sarà saranno fu furono può possono deve devono
    va vanno
    ad al allo alla alle agli ai dello delle degli nello nelle nei negli
    dal dallo dalle dai dagli sul sullo sulla sulle sui sugli in tra fra senza contro verso presso
    mediante tramite entro oltre dopo fino sino tranne eccetto nonostante malgrado
    sotto sopra dentro fuori attraverso insieme
    quando qualora poiché perché siccome sebbene benché affinché finché mentre laddove ove c
    come anche inoltre tuttavia però quindi pertanto dunque infine invece né neppure nemmeno
    neanche nonché
    chi chiunque cosa cui quale quali qualunque qualsiasi quanto quanti quante quanta
    ogni ognuno ognuna ciascun ciascuno ciascuna nessun nessuno nessuna alcun alcuno alcuna
    alcuni alcune niente nulla qualcuno tutti tutte tutto tutta entrambi entrambe
    altri altre altro altra
    molti molte pochi poche diversi diverse vari varie tale tali stesso stessa stessi stesse
    questo questa questi queste quello quella quelli quelle quel quei quegli ciò
    esso essa essi esse egli loro suo sua suoi ci ne non più meno solo soltanto già ancora
    sempre così precedente precedenti successivo successiva successivi successive
    seguente seguenti ulteriore ulteriori da od ovvero oppure due tre quattro cinque sei
    sette nove dieci
""".split())
# Prepositions that are also names: only before what a preposition takes. So
# "Durante la paga" is missed; "Salvo", a common first name, isn't.
_OR_A_NAME = re.compile(
    r"(?:prior\s+to|salvo\s+(?:che|quanto)\b"
    r"|(?:durante|secondo|prima|dove)\s+(?:(?:il|lo|la|i|gli|le|un|uno|una"
    r"|che|quanto|di|del|dello|della|dei|degli|delle)\b|(?:l|un|dell)['’]))", re.IGNORECASE)
# Endings of Italian verbs that no name was found to have ("costituisce",
# "stabiliscono", "applicarono", "prevedrebbe", "trattandosi"), checked against
# lists of first names, surnames and cities. Others end names too: "-ando"
# (Fernando), "-are" (Cesare), "-ano" (Stefano), "-ersi" (Roversi), and in
# English "-ing" (Boeing), "-ed" (Alfred), "-s" (Williams).
_VERB_ENDING = re.compile(r"\w{2,}(?:isc(?:e|ono)|[aei]rono|rebbe(?:ro)?|[ae]ndosi)")
# What follows a verb, and not a name: "Raises *the* fee", "Prevede *un*
# limite". Not "la", "lo", "gli", "le", "l'", which may be pronouns ("Marco *la*
# paga"), nor "a" ("Marco *a* Roma").
_DETERMINER = re.compile(
    r"\s+(?:(?:the|an|any|its|their|his|her|our|your|il|i|un|uno|una)\s+|un['’])"
    r"(?P<next>[\w'’-]+)(?:\s+(?P<then>[\w'’-]+))?")
_CONTRACTION = re.compile(
    r"\w+n['’]t|(?:i|you|he|she|it|we|they|there|who|what)['’](?:re|ll|ve|m|d)"
    r"|(?:c|com|dov|quand|quest|quell|tutt|anch|dev)['’]\w+")
# "Anthropic *the* following *year* ...", "Marco *il* 5 *maggio* ..."
_TIME = re.compile(
    r"\d.*|days?|weeks?|months?|quarters?|years?|time|night|morning|evening|\w{3,6}day"
    r"|giorn[oi]|settiman[ae]|mes[ei]|trimestre|semestre|ann[oi]|tempo|primo|mattin[oa]|sera"
    r"|lunedì|martedì|mercoledì|giovedì|venerdì|sabato|" + "|".join(_MONTHS), re.IGNORECASE)

# What may stand between a break and the sentence it opens: quotes, Markdown
# emphasis, a list marker.
_OPENING = r"[\s\"'“”‘’«»(\[*_`]*"
_OPENS_SENTENCE = re.compile(
    r"(?:^|\n|(?P<stop>\S*)[.!?…:][\"'”’»)\]*_]*\s)"
    rf"(?:{_OPENING}{_LIST_ITEM.pattern})?{_OPENING}$")
# A full stop after one of these, or after an initial, ends no sentence.
_ABBREVIATION = re.compile(
    r"(?:\W*|.*[\W_])(?:[^\W\d_]|mrs?|ms|dr|prof|st|jr|sr|vs|no|inc|corp|co|ltd|dept"
    r"|sigg?|sig\.ra|dott|dott\.ssa|avv|ing|geom|rag|on|art|artt|cass|cost|cod|pen|civ|proc|sez|sent|cfr|pag|spett)",
    re.IGNORECASE)


def _opens_sentence(text: str, pos: int) -> bool:
    before = text[max(0, pos - 80):pos]
    m = _OPENS_SENTENCE.search(before)
    return bool(m) and not (m["stop"] and before[m.end("stop")] == "."
                            and _ABBREVIATION.fullmatch(m["stop"]))


def _only_opens_sentence(claim: str, m: re.Match, word: str) -> bool:
    """Is ``word``, matched at ``m``, capitalized because it opens a sentence,
    and not because it is a name?

    A name can open a sentence too ("Anthropic raised the fee"), so its place
    isn't enough: the word must be one that can't be a name there, a function
    word or a verb. A common noun isn't excused: as the subject of a sentence,
    one the source doesn't have may be the wrong one, and many are names too
    ("Rosa", "Case"). In doubt the word counts as a name, since a needless
    review costs less than a missed wrong name.
    """
    if any(c.isupper() for c in word[1:]) or not _opens_sentence(claim, m.start()):
        return False  # "ISTAT", "OpenAI"
    low = word.lower()
    if (low in _FUNCTION_WORDS or _VERB_ENDING.fullmatch(low) or _CONTRACTION.fullmatch(low)
            or _OR_A_NAME.match(claim, m.start())):
        return True
    after = _DETERMINER.match(claim, m.end())
    return bool(after) and not (  # "Alexander the Great", "Marco il fornaio paga ..."
        after["next"][0].isupper() or _MAIN_VERB.fullmatch(after["then"] or "")
        or any(_TIME.fullmatch(after[w] or "") for w in ("next", "then")))


def _is_year(raw: str) -> bool:
    return raw.isdigit() and len(raw) == 4 and 1000 <= int(raw) <= 2099


def check_fidelity(
    claim: str, span: str, context: str = "", lead_in: str = "",
    around: tuple[str, str] = ("", ""),
) -> list[FidelityIssue]:
    """Issues where ``claim`` states something ``span`` + ``context`` do not.

    ``claim`` is the claim's proposition, or its triple rendered as text.
    ``lead_in`` introduces the list the span is an item of: a negation in it
    that denies the items (:func:`_negation_of_list`) counts as if the span
    itself were negated, any other only if the claim repeats the word it
    denies. ``around`` is the span's sentence before and after it: a negation
    there counts only if it denies what the claim says (:func:`_negation_around`).

    A capitalized word counts as an entity, unless it is only capitalized
    because it opens a sentence (:func:`_only_opens_sentence`).
    """
    issues: list[FidelityIssue] = []
    evidence = f"{span}\n{context}" if context else span
    evidence_lower = evidence.lower()

    claim_rest, claim_dates = _strip_dates(claim)
    evidence_rest, evidence_dates = _strip_dates(evidence)

    ev_date_values = set().union(*(v for _, v in evidence_dates))
    for written, values in claim_dates:
        if not values & ev_date_values:
            issues.append(FidelityIssue(
                "date", written, f"date {written} not found in span or context"))

    for m in _MONTH_RE.finditer(claim_rest):
        if not re.search(rf"\b{m[1]}\b", evidence_lower, re.IGNORECASE):
            issues.append(FidelityIssue(
                "date", m[1], f"month {m[1]!r} not found in span or context"))

    ev_units: dict[str, set] = {}
    for _written, values, unit, _m in _numbers(evidence_rest):
        for v in values:
            ev_units.setdefault(v, set()).add(unit)
    doubtful = []  # number words that usually aren't numbers, and ordinals
    for n in number_words(evidence_rest):
        unit = None if n.ordinal else _unit_after_word(evidence_rest, n)
        if n.ordinal or n.ambiguous and unit is None:
            doubtful.append(n)
        else:
            ev_units.setdefault(str(n.value), set()).add(unit)
    stated = [(raw, values, unit, None) for raw, values, unit, m in _numbers(claim_rest)
              if not any(_in_words(v, claim_rest, m, evidence_rest, doubtful)
                         and v not in ev_units for v in values)]
    for n in number_words(claim_rest):
        unit = _unit_after_word(claim_rest, n)
        if not (n.ordinal or n.or_ordinal) and (unit or not n.ambiguous):
            stated.append((n.written, {str(n.value)}, unit, "word" if _is_count(n, unit) else None))
    for raw, values, unit, direction in stated:
        found = set().union(*(ev_units.get(v, set()) for v in values))
        if any(_opposite(v) in ev_units for v in values) and not found:
            issues.append(FidelityIssue(
                "number", raw, f"{raw} appears with the opposite sign in the source",
                "sign"))
        elif not found:
            kind = "date" if _is_year(raw) else "number"
            issues.append(FidelityIssue(
                kind, raw, f"{raw} not found in span or context", direction))
        elif unit is not None and None not in found and not _unit_matches(unit, found):
            issues.append(FidelityIssue(
                "unit", f"{raw} {unit}",
                f"{raw} appears with unit {sorted(u for u in found if u)} in the "
                f"source, not {unit}"))

    # Added negation is checked locally: some negation elsewhere in the
    # evidence ("Y is not tested; X is safe") doesn't license "X is not safe".
    # A negated word the evidence doesn't contain can't be compared locally
    # (the predicate may say "non si applica" where the span says "esclusa");
    # then any negation in the evidence counts.
    denials = _without_answer_no(claim)
    claim_neg = bool(_NEGATION.search(denials))
    heads = [h for h in _negated_heads(denials) if _mentions(evidence, h)]
    unmatched = [h for h in heads if not _negation_near(evidence, h)]
    if claim_neg and (unmatched if heads else not _NEGATION.search(evidence)):
        issues.append(FidelityIssue(
            "negation", unmatched[0] if unmatched else _NEGATION.search(denials)[0],
            "claim negates something the span and context don't", "added"))
    elif not claim_neg and (dropped := _negation_of_list(lead_in) or _first_negation(span)
                            or _negation_around(claim, f"{lead_in}\n", span, "")):
        issues.append(FidelityIssue(
            "negation", dropped,
            "span is negated but the claim is not", "dropped"))
    elif not claim_neg and (left_out := _negation_around(claim, around[0], span, around[1])):
        issues.append(FidelityIssue(
            "negation", left_out,
            "the sentence around the span denies what the claim says", "dropped"))

    seen: set[str] = set()
    for m in _IDENTIFIER.finditer(claim):
        tok = m[0]
        found = re.search(rf"(?<!\w){re.escape(tok.lower())}(?!\w)", evidence_lower)
        if tok.lower() not in seen and not found:
            seen.add(tok.lower())
            issues.append(FidelityIssue(
                "entity", tok, f"identifier {tok!r} not found in span or context"))
    for m in _CAPITALIZED.finditer(claim):
        tok = _ELISION.sub("", re.sub(r"['’]s$", "", m[0]))
        if tok[:1].islower():
            continue
        low = tok.lower()
        if low in _STOPWORDS or low in _MONTHS or low in seen:
            continue
        if not re.search(rf"(?<!\w){re.escape(low)}(?!\w)", evidence_lower):
            if _only_opens_sentence(claim, m, tok):
                continue  # not "seen": the same word may name something later
            seen.add(low)
            issues.append(FidelityIssue(
                "entity", tok, f"entity {tok!r} not found in span or context"))
    return issues
