"""Numbers written as words, in Italian and English.

Used by the fidelity checker, so that "24" and "ventiquattro" are the same
number and "24" and "ventitré" are not. Many number words are also something
else ("una", "one", "sei" = "you are", English "due"), so each number found
says how sure its reading is, and the caller decides what to do with it.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from .keywords import extract_keywords

# ---------- vocabulary ----------

_IT_UNITS = "uno due tre quattro cinque sei sette otto nove".split()
_IT_TEENS = ("dieci undici dodici tredici quattordici quindici sedici diciassette "
             "diciotto diciannove").split()
_IT_TENS = "venti trenta quaranta cinquanta sessanta settanta ottanta novanta".split()
_EN_SMALL = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
             "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_EN_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def _italian_below_1000() -> dict[str, int]:
    """Every spelling of 1-999, without accents: "ventuno", "ventun",
    "trentotto", "centotto" and "centootto", "centottanta"."""
    below = {w: n for n, w in enumerate(_IT_UNITS, 1)}
    below |= {w: n for n, w in enumerate(_IT_TEENS, 10)}
    for t, tens in enumerate(_IT_TENS, 2):
        below[tens] = t * 10
        for u, unit in enumerate(_IT_UNITS, 1):
            below[(tens[:-1] if unit in ("uno", "otto") else tens) + unit] = t * 10 + u
        below[tens[:-1] + "un"] = t * 10 + 1
    out = dict(below)
    for h, hundreds in enumerate(["cento", *(u + "cento" for u in _IT_UNITS[1:])], 1):
        out[hundreds] = h * 100
        for word, n in below.items():
            out[hundreds + word] = h * 100 + n
            if word.startswith("ott"):
                out[hundreds[:-1] + word] = h * 100 + n
    return out


_IT = _italian_below_1000()
_EN = {w: n for n, w in enumerate(_EN_SMALL)} | {w: n * 10 for n, w in enumerate(_EN_TENS, 2)}
_EN_SCALES = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9,
              "trillion": 10**12}
_IT_SCALES = {"mila": 10**3, "milione": 10**6, "milioni": 10**6, "miliardo": 10**9,
              "miliardi": 10**9}
# Words that are usually not numbers.
_AMBIGUOUS = {"un", "uno", "una", "one", "sei", "due"}

_EN_ORDINALS = {w: n for n, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split(), 1)}
_EN_ORDINALS |= {w + "th": n for n, w in enumerate(_EN_SMALL) if n > 12}
_EN_ORDINALS |= {w[:-1] + "ieth": n * 10 for n, w in enumerate(_EN_TENS, 2)}
_IT_ORDINALS = {w: n for n, w in enumerate(
    "primo secondo terzo quarto quinto sesto settimo ottavo nono decimo".split(), 1)}
_IT_ORDINALS |= {(w if n % 10 in (3, 6) and n > 20 else w[:-1]) + "esimo": n
                 for w, n in _IT.items() if 11 <= n <= 100}


def _plain(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word.lower())
                   if not unicodedata.combining(c))


def _italian(word: str) -> int | None:
    """The value of one Italian word: "ventitré", "duemilacinquecento"."""
    if word in _IT:
        return _IT[word]
    for thousand in ("mille", "mila"):
        head, found, tail = word.partition(thousand)
        if found and bool(head) == (thousand == "mila") and head != "uno":
            if (not head or head in _IT) and (not tail or tail in _IT):
                return _IT.get(head, 1) * 1000 + _IT.get(tail, 0)
    return None


def _ordinal(word: str) -> int | None:
    if word in _EN_ORDINALS:
        return _EN_ORDINALS[word]
    return _IT_ORDINALS.get(word[:-1] + "o") if word[-1:] in "oaie" else None


# ---------- reading a text ----------

_WORD = re.compile(r"[^\W\d_]+")
_SPACE = re.compile(r"\s+|\s*-\s*")
_IT_BETWEEN = r"\s*[-–/]\s*|\s+(?:a|ad|al|ai|alle|o|e|ed)\s+"
_EN_BETWEEN = r"\s*[-–/]\s*|\s+(?:to|or|and|through)\s+"
# Between an ordinal and its noun: "the second and third paragraph".
_LIST_WORDS = {"e", "ed", "o", "al", "and", "or"}


@dataclass(frozen=True)
class NumberWord:
    written: str
    value: int
    start: int
    end: int
    ordinal: bool = False
    ambiguous: bool = False    # usually not a number, and nothing here says it is
    beside_number: bool = False  # one end of a range or of a list of numbers
    or_ordinal: bool = False   # "thirty" in "thirty-second": 30 seconds, or the 32nd


def number_words(text: str) -> list[NumberWord]:
    """The numbers written as words in ``text``, in order."""
    words = [(m.start(), m.end(), _plain(m[0])) for m in _WORD.finditer(text)]
    found: list[tuple] = []  # (first word, last word, value, language, ordinal)
    i = 0
    while i < len(words):
        hit = _english_at(text, words, i) or _italian_at(text, words, i)
        if hit is None:
            value = _ordinal(words[i][2])
            hit = None if value is None else (i, value, "", True)
        if hit is None:
            i += 1
            continue
        last, value, language, ordinal = hit
        found.append((i, last, value, language, ordinal))
        i = last + 1

    starts = {words[f][0]: (lang, v) for f, _, v, lang, o in found if not o}
    ends = {words[la][1]: (lang, v) for _, la, v, lang, o in found if not o}

    def another(neighbour) -> bool:  # not "one and one"
        return bool(neighbour) and neighbour[0] == language and neighbour[1] != value

    out = []
    for first, last, value, language, ordinal in found:
        start, end = words[first][0], words[last][1]
        between = _EN_BETWEEN if language == "en" else _IT_BETWEEN
        after = re.compile(between).match(text, end)
        before = re.search(f"(?:{between})$", text[max(0, start - 12):start])
        b = start - len(before[0]) if before else -1
        beside = not ordinal and bool(
            after and (text[after.end():after.end() + 1].isdigit()
                       or another(starts.get(after.end())))
            or before and b > 0 and (text[b - 1].isdigit() or another(ends.get(b))))
        out.append(NumberWord(
            text[start:end], value, start, end, ordinal,
            first == last and words[first][2] in _AMBIGUOUS and not beside, beside))
        if ordinal and last > first and words[last][2] == "second":
            end = words[last - 1][1]
            out.append(NumberWord(text[start:end], value - 2, start, end, or_ordinal=True))
    return out


def _joined(text: str, words: list, i: int) -> bool:
    """Is word ``i`` separated from the one before only by a space or hyphen?"""
    return i < len(words) and bool(_SPACE.fullmatch(text, words[i - 1][1], words[i][0]))


def _english_at(text: str, words: list, i: int):
    word = words[i][2]
    if word not in _EN and not (
            word == "a" and _joined(text, words, i + 1) and words[i + 1][2] in _EN_SCALES):
        return None
    total, group, smallest = 0, _EN.get(word, 1), 10**15
    last = i
    # "between two hundred and three hundred" is two numbers
    may_say_and = not (i and words[i - 1][2] == "between")
    while _joined(text, words, last + 1):
        n = last + 1
        nxt = words[n][2]
        if nxt == "and":
            if not (may_say_and and _joined(text, words, n + 1)
                    and (group % 100 == 0) and words[last][2] in _EN_SCALES
                    and words[n + 1][2] in _EN):
                break
            if _joined(text, words, n + 2) and words[n + 2][2] in _EN_SCALES:
                break
            n += 1
            nxt = words[n][2]
        if nxt in _EN_SCALES:
            scale = _EN_SCALES[nxt]
            if scale == 100 and 0 < group < 20:
                group *= 100
            elif scale > 100 and group and scale < smallest:
                total, group, smallest = total + group * scale, 0, scale
            else:
                break
        elif nxt in _EN and _EN[nxt]:
            value = _EN[nxt]
            tens_and_unit = value < 10 and 20 <= group % 100 and group % 10 == 0
            after_scale = group % 100 == 0 and words[last][2] in _EN_SCALES
            if not (tens_and_unit or after_scale):
                break
            group += value
        elif nxt in _EN_ORDINALS and _EN_ORDINALS[nxt] < 10 and 20 <= group % 100 \
                and group % 10 == 0:
            return n, total + group + _EN_ORDINALS[nxt], "en", True
        else:
            break
        last = n
    return last, total + group, "en", False


def _italian_at(text: str, words: list, i: int):
    word = words[i][2]
    if word == "cento" and i and words[i - 1][2] == "per":  # "5 per cento"
        return None
    value = 1 if word in ("un", "una") else _italian(word)
    if value is None:
        return None
    total, last = 0, i
    while _joined(text, words, last + 1):
        nxt = words[last + 1][2]
        if nxt in _IT_SCALES and value and value < 1000 and _IT_SCALES[nxt] < (total or 10**15):
            total, value = total + value * _IT_SCALES[nxt], 0
        else:
            more = _italian(nxt)
            room = 10**6 if not value else 1000 if value % 1000 == 0 else \
                100 if value % 100 == 0 else 0
            if more is None or not 10 <= more < room:
                break
            value += more
        last += 1
    return last, total + value, "it", False


def noun_after(text: str, end: int) -> str | None:
    """The word right after a number, if nothing but a space (or an
    apostrophe: "un'ora") separates them."""
    m = re.compile(r"(?:st|nd|rd|th|[°ºª])?(?:\s+|['’])([^\W\d_]+)").match(text, end)
    return m[1].lower() if m else None


def noun_of_list(text: str, start: int, end: int) -> set[str]:
    """What an ordinal, or a number used as a label, counts: the nearest noun on
    each side, past the rest of a list ("the second and third paragraph",
    "commi 2 e 4")."""
    out = set()
    after = re.sub(r"^(?:st|nd|rd|th)\b", "", text[end:end + 60])  # "2nd paragraph"
    for tokens in (re.findall(r"[^\W_]+|[^\s\w]", after),
                   re.findall(r"[^\W_]+|[^\s\w]", text[max(0, start - 60):start])[::-1]):
        for t in tokens:
            t = t.lower()
            if t in _LIST_WORDS or t.isdigit() or t in ",°ºª" or _ordinal(_plain(t)):
                continue
            if extract_keywords(t):  # not an article: "the 32-second" / "the second"
                out.add(t)
            break
    return out
