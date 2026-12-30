"""Layered citation verifier (Phase 2).

Judges whether a sentence is supported by the span it cites (plus that
span's context window) in up to three layers, cheapest first. Each layer
either decides or passes; the first decision wins.

1. **Deterministic.** A sentence that restates the whole span verbatim is
   SUPPORTED. A
   sentence stating a number, date, unit or negation the span and context
   don't is UNSUPPORTED (the fidelity checker). Entity flags and dropped
   negations don't decide; they are passed to the LLM layer as hints.
2. **Entailment** (optional). An NLI model's entailment or contradiction
   probability above a threshold decides; anything in between passes.
3. **LLM.** Asked for SUPPORTED / UNSUPPORTED / UNCERTAIN. A failed call or
   an off-vocabulary answer is UNCERTAIN, never a silent UNSUPPORTED.

Verdicts: SUPPORTED, UNSUPPORTED, or UNCERTAIN (no layer could decide; a
human should look). ``baseline_verdict`` runs the verifier ``ask`` uses by
default on the same three-way scale, so the two can be compared on the
labeled eval set (``citefall.verifier_eval``).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

from .citations import CITE_RE
from .fidelity import check_fidelity, passage
from .log import log

SUPPORTED = "SUPPORTED"
UNSUPPORTED = "UNSUPPORTED"
UNCERTAIN = "UNCERTAIN"
VERDICTS = (SUPPORTED, UNSUPPORTED, UNCERTAIN)

# Fidelity issues that reject on their own. A number with the opposite sign is
# only a hint: "fell 5%" is a faithful reading of "-5%". So is a small number in
# words, which may be the writer's own count ("the two exceptions"). So are entity flags
# and a dropped negation: a sentence may restate the positive half of a
# negated span ("fixed at 50 items" from "fixed at 50 items and cannot be
# configured"), and a capitalized opener isn't a fabricated name.
def _rejects(issue: dict) -> bool:
    if issue["kind"] == "negation":
        return issue.get("direction") == "added"
    return issue["kind"] in {"number", "date", "unit"} and issue.get("direction") not in {
        "sign", "word"}

_CITATION = re.compile(rf"\s*{CITE_RE.pattern}")

# A line opening with a list marker: its indentation, and the marker's number.
_LIST_LINE = re.compile(r"([ \t]*)(?:[-*+•–]|\(?(\d{1,3})[.)]|\(?[a-zA-Z][.)])[ \t]+")


@dataclass
class VerifierResult:
    verdict: str        # SUPPORTED | UNSUPPORTED | UNCERTAIN
    layer: str          # deterministic | entailment | llm | none
    reason: str = ""
    issues: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "layer": self.layer,
                "reason": self.reason, "issues": self.issues}


class Entailer(Protocol):
    def predict(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Probabilities keyed ``entailment``, ``contradiction``, ``neutral``."""


class CrossEncoderEntailer:
    """NLI entailment via a sentence-transformers cross-encoder (optional
    ``embeddings`` extra). Label order comes from the model's ``id2label``;
    the fallback is the default model's (contradiction, entailment, neutral)."""

    LABELS = ("contradiction", "entailment", "neutral")

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-base"):
        from sentence_transformers import CrossEncoder  # optional dependency

        self.model = CrossEncoder(model_name)

    def _labels(self) -> tuple[str, ...]:
        id2label = getattr(getattr(self.model, "config", None), "id2label", None)
        if not id2label:
            return self.LABELS
        labels = tuple(str(id2label[i]).lower() for i in sorted(id2label))
        if not {"entailment", "contradiction"} <= set(labels):
            raise ValueError(f"not an NLI model: labels {labels}")
        return labels

    def predict(self, premise: str, hypothesis: str) -> dict[str, float]:
        scores = [float(x) for x in self.model.predict([(premise, hypothesis)])[0]]
        already_probs = min(scores) >= 0 and abs(sum(scores) - 1) < 1e-3
        if not already_probs:  # logits: softmax them
            top = max(scores)
            exps = [math.exp(x - top) for x in scores]
            scores = [e / sum(exps) for e in exps]
        return dict(zip(self._labels(), scores))


def default_entailer() -> Optional[Entailer]:
    """``ALEPH_ENTAILER=nli`` (optionally ``ALEPH_ENTAILER_MODEL``) turns the
    entailment layer on; it is off by default."""
    if os.environ.get("ALEPH_ENTAILER", "").lower() != "nli":
        return None
    model = os.environ.get("ALEPH_ENTAILER_MODEL")
    return CrossEncoderEntailer(model) if model else CrossEncoderEntailer()


VERIFY_LAYERED_SYSTEM = """You are a verifier. Given a source span, the text
around it, and a sentence that cites the span, decide whether the span
(read in its context) supports the sentence.

Reply in JSON: {"verdict": "SUPPORTED" | "UNSUPPORTED" | "UNCERTAIN", "reason": "one short sentence"}

- SUPPORTED: every factual element of the sentence is stated or clearly implied by the span in its context.
- UNSUPPORTED: the sentence adds, changes, overstates or contradicts something.
- UNCERTAIN: you cannot tell from this text alone.

Judge only what the text says, not whether the sentence is true."""

# Shared with ask's default verifier. Headings place the text; the text decides.
HEADINGS_RULE = """The headings the text falls under may be given too.
- A heading tells what the text below it is about: its topic, document,
  article, version or date. The sentence may name these from a heading alone.
- A heading is no evidence for anything else. What the source provides, such
  as a rule, amount, limit, condition or effect, must be stated by the text,
  even if a heading gives it.
- Always check the headings against the text. The text is more precise: where
  it gives another value, or is about another version, case or date than the
  heading, follow the text. A sentence that takes the heading's side against
  the text is not supported."""

# Shared with ask's default verifier too.
LIST_ITEM_RULE = """The sentence is part of a list, and what introduces the list is given with it.
- Read the sentence as following the introduction. Whatever the introduction
  says holds for each item (a rule, amount, penalty, condition, date, negation)
  is then part of what the sentence says, and must be supported for this very
  item. If it is wrong or unsupported for this item, so is the sentence, even
  when its own words are right and the introduction is right for other items.
- The introduction may also say what the list as a whole is about, such as
  topics that other items deal with. That is checked separately: don't hold it
  against a sentence that is not about it."""

INTRODUCES_LIST_RULE = """The sentence introduces a list. The span and its context are the passages the
items of the list cite. Judge the sentence against all of them together; the
span alone need not support it. If it states nothing and only announces the
list, it is supported."""

VERIFY_LAYERED_USER_TEMPLATE = """Source span:
---
{span}
---

Context around the span:
---
{context}
---
{headings}{hints}
Sentence: {sentence}

Verdict (JSON)."""


def headings_block(headings) -> str:
    """The headings as a prompt section, outermost first ("" if none)."""
    if not headings:
        return ""
    return "\nHeadings the span falls under:\n---\n" + "\n".join(headings) + "\n---\n"


# Another passage the sentence cites: its text, and the headings it falls under.
CoCited = tuple[str, Sequence[str]]


def co_cited_text(passage: CoCited) -> str:
    """A co-cited passage as shown in a prompt. Its headings are labelled, so
    a prompt with one also needs :data:`HEADINGS_RULE`."""
    text, headings = passage
    return f"(under the headings: {' > '.join(headings)})\n{text}" if headings else text


def with_introduction(sentence: str, introduction: str) -> str:
    """The sentence as shown in a prompt, with what introduces the list it is
    in. A prompt showing one also needs :data:`LIST_ITEM_RULE`."""
    if not introduction:
        return sentence
    return f"{sentence}\n\nThe list it is in is introduced by:\n---\n{introduction}\n---"


def list_marker(line: str, above: Sequence[str] = ()) -> Optional[re.Match]:
    """The marker ``line`` opens with, if it is a list item (group 1 is its
    indentation). ``above`` is the lines before it.

    A number may be the text's own instead ("The fee is\\n90. Late returns"),
    so, much as in Markdown, only 1 opens an item right below a line that
    breaks off, unless the lines above are a numbered list already."""
    m = _LIST_LINE.match(line)
    if not m or m[2] in (None, "1"):
        return m
    for n, before in enumerate(map(str.strip, reversed(above))):
        if not before or n == 0 and (before[-1] in ".:;!?*_]" or before[0] == "#"):
            return m
        if (other := _LIST_LINE.match(before)) and other[2]:
            return m
    return None if above else m


def _strip_markers(text: str) -> str:
    """``text`` without its list markers: their numbers state nothing."""
    lines = text.splitlines()
    return "\n".join(line[m.end():] if (m := list_marker(line, lines[:n])) else line
                     for n, line in enumerate(lines))


def only_in_headings(sentence: str, span: str, context: str,
                     headings: Sequence[str] = (),
                     co_cited: Sequence[CoCited] = ()) -> tuple[list[dict], str]:
    """The fidelity issues of ``sentence`` against everything it was given, and
    a line for the prompt naming what only a heading states ("" if nothing):
    models overlook that a value they were shown isn't in the text."""
    text = "\n".join(t for t in [context, *(t for t, _ in co_cited)] if t)
    all_headings = [*headings, *(h for _, hs in co_cited for h in hs)]
    in_text = [i.to_dict() for i in check_fidelity(sentence, span, text)]
    if not all_headings:
        return in_text, ""
    issues = [i.to_dict() for i in check_fidelity(
        sentence, span, "\n".join([*all_headings, text]))]
    values = [i["value"] for i in in_text if i not in issues]
    return issues, f"\nOnly a heading states: {'; '.join(values)}\n" if values else ""


def _strip_citations(sentence: str) -> str:
    return _CITATION.sub("", sentence).strip()


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().rstrip(".!?;:").strip().lower()


def stated_text(sentence: str, introduction: str = "") -> str:
    """What the sentence states, for the fidelity check: read after its
    introduction, without citations and list markers."""
    return "\n".join(_strip_citations(_strip_markers(t)) for t in (introduction, sentence) if t)


class LayeredVerifier:
    def __init__(
        self,
        llm=None,
        entailer: Optional[Entailer] = None,
        *,
        entail_threshold: float = 0.9,
        contradict_threshold: float = 0.9,
    ):
        self.llm = llm
        self.entailer = entailer
        self.entail_threshold = entail_threshold
        self.contradict_threshold = contradict_threshold

    def verify(self, sentence: str, span: str, context: str = "",
               headings: Sequence[str] = (),
               co_cited: Sequence[CoCited] = (), *, introduction: str = "",
               introduces_list: bool = False) -> VerifierResult:
        """``context`` is the text around the span, ``co_cited`` the other
        passages the sentence cites. ``headings``, and those of a co-cited
        passage, say what the text is about and are evidence for nothing else
        (:data:`HEADINGS_RULE`), so no layer accepts on them alone.

        ``introduction`` is what introduces the list the sentence is in. The
        two are read together, but a number or a negation of the introduction
        may be about other items, so there it is only a hint for the LLM.
        ``introduces_list`` marks a sentence that introduces a list itself;
        the passages are then those its items cite."""
        stated = stated_text(sentence, introduction)
        words = stated_text(sentence)
        sentence = _strip_citations(sentence)
        whole = f"{introduction}\n{sentence}" if introduction else sentence

        # 1. deterministic. A list marker is no fact to check, but it stays in
        # the comparison with the span: an item is not a restatement. Only a
        # restatement of the whole span counts: any fragment can drop what
        # scopes it ("It is false that ...", "Suppose ...").
        if _normalize(sentence) and _normalize(whole) == _normalize(span):
            return VerifierResult(SUPPORTED, "deterministic", "sentence restates the span")
        evidence = "\n".join(t for t in [context, *(t for t, _ in co_cited)] if t)
        all_headings = [*headings, *(h for _, hs in co_cited for h in hs)]
        issues, hints = only_in_headings(stated, span, context, headings, co_cited)
        rejecting = [i for i in issues if _rejects(i)]
        if introduction and rejecting:
            rejecting = [i.to_dict() for i in check_fidelity(
                words, span, "\n".join([*all_headings, evidence])) if _rejects(i.to_dict())]
        if rejecting:
            return VerifierResult(
                UNSUPPORTED, "deterministic",
                "; ".join(i["message"] for i in rejecting), issues)

        # 2. entailment
        if self.entailer is not None:
            scores = self.entailer.predict(evidence or span, stated)
            if scores.get("entailment", 0.0) >= self.entail_threshold:
                return VerifierResult(
                    SUPPORTED, "entailment",
                    f"entailment p={scores['entailment']:.2f}", issues)
            if scores.get("contradiction", 0.0) >= self.contradict_threshold:
                return VerifierResult(
                    UNSUPPORTED, "entailment",
                    f"contradiction p={scores['contradiction']:.2f}", issues)

        # 3. LLM
        if self.llm is None:
            return VerifierResult(UNCERTAIN, "none", "no layer could decide", issues)
        if issues:
            hints += ("\nA lexical check noted (possibly harmless, e.g. a sentence "
                     "opener): " + "; ".join(i["message"] for i in issues) + "\n")
        try:
            result = self.llm.complete_json(
                "\n\n".join([VERIFY_LAYERED_SYSTEM]
                            + [HEADINGS_RULE] * bool(all_headings)
                            + [LIST_ITEM_RULE] * bool(introduction)
                            + [INTRODUCES_LIST_RULE] * introduces_list),
                VERIFY_LAYERED_USER_TEMPLATE.format(
                    span=span, hints=hints,
                    context="\n".join(
                        t for t in [context, *map(co_cited_text, co_cited)] if t) or span,
                    headings=headings_block(headings),
                    sentence=with_introduction(sentence, introduction)),
                max_tokens=256,
            )
        except Exception as e:
            log("layered_verifier_error", level="warning",
                error=type(e).__name__, message=str(e))
            return VerifierResult(UNCERTAIN, "llm", f"verifier error: {e}", issues)
        if not isinstance(result, dict):
            return VerifierResult(UNCERTAIN, "llm", "verifier returned no verdict", issues)
        verdict = str(result.get("verdict", "")).upper()
        reason = str(result.get("reason", ""))
        if verdict not in VERDICTS:
            return VerifierResult(
                UNCERTAIN, "llm", f"off-vocabulary verdict {verdict!r}", issues)
        return VerifierResult(verdict, "llm", reason, issues)


def baseline_verdict(llm, sentence: str, span: str, context: str = "",
                     headings: Sequence[str] = (),
                     co_cited: Sequence[CoCited] = ()) -> VerifierResult:
    """The verifier ``ask`` uses by default, on the three-way scale. As in
    ``ask``, a span that is a fragment is read with the statement around it,
    here as far as ``context`` shows it:
    GROUNDED -> SUPPORTED; PARTIAL / UNGROUNDED -> UNSUPPORTED; a failed
    call (ERROR) -> UNCERTAIN."""
    from .query import _verify_span

    at = context.find(span)
    p = passage(context, at, at + len(span)) if span and at >= 0 else None
    verdict, reason = _verify_span(
        llm, span, sentence, statement=p.statement if p else "", headings=headings,
        co_cited=co_cited, around="" if p and p.lead_in else context)
    mapped = {"GROUNDED": SUPPORTED, "ERROR": UNCERTAIN}.get(verdict, UNSUPPORTED)
    return VerifierResult(mapped, "llm", reason)
