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
_LIST_LINE = re.compile(r"([ \t]*)(?:[-*+•–]|(\d{1,3})[.)]|[a-zA-Z][.)])[ \t]+")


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

VERIFY_LAYERED_USER_TEMPLATE = """Source span:
---
{span}
---

Context around the span:
---
{context}
---
{hints}
Sentence: {sentence}

Verdict (JSON)."""


def list_marker(line: str, above: Sequence[str] = ()) -> Optional[re.Match]:
    """The marker ``line`` opens with, if it is a list item (group 1 is its
    indentation). ``above`` is the lines before it.

    A number may be the text's own instead ("The fee is\\n90. Late returns"),
    so below a line that breaks off only 1 opens an item, much as in Markdown,
    or the number after that of an item above."""
    m = _LIST_LINE.match(line)
    if not m or not above or m[2] in (None, "1"):
        return m
    last = above[-1].strip()
    if not last or last[-1] in ".:;!?*_]" or last[0] == "#":
        return m
    for before in reversed(above):
        if not before.strip():
            break
        other = _LIST_LINE.match(before)
        if other and other[2] and int(other[2]) == int(m[2]) - 1:
            return m
    return None


def _strip_markers(text: str) -> str:
    """``text`` without its list markers: their numbers state nothing."""
    lines = text.splitlines()
    return "\n".join(line[m.end():] if (m := list_marker(line, lines[:n])) else line
                     for n, line in enumerate(lines))


def _strip_citations(sentence: str) -> str:
    return _CITATION.sub("", sentence).strip()


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().rstrip(".!?;:").strip().lower()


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

    def verify(self, sentence: str, span: str, context: str = "") -> VerifierResult:
        stated = _strip_citations(_strip_markers(sentence))
        sentence = _strip_citations(sentence)

        # 1. deterministic. Only a restatement of the whole span counts: any
        # fragment can drop what scopes it ("It is false that ...",
        # "Suppose ..."). A list marker is no fact to check, but it stays in
        # this comparison: an item read under its introduction restates nothing.
        if _normalize(sentence) and _normalize(sentence) == _normalize(span):
            return VerifierResult(SUPPORTED, "deterministic", "sentence restates the span")
        issues = [i.to_dict() for i in check_fidelity(stated, span, context)]
        rejecting = [i for i in issues if _rejects(i)]
        if rejecting:
            return VerifierResult(
                UNSUPPORTED, "deterministic",
                "; ".join(i["message"] for i in rejecting), issues)

        # 2. entailment
        if self.entailer is not None:
            scores = self.entailer.predict(context or span, sentence)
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
        hints = ""
        if issues:
            hints = ("\nA lexical check noted (possibly harmless, e.g. a sentence "
                     "opener): " + "; ".join(i["message"] for i in issues) + "\n")
        try:
            result = self.llm.complete_json(
                VERIFY_LAYERED_SYSTEM,
                VERIFY_LAYERED_USER_TEMPLATE.format(
                    span=span, context=context or span, hints=hints, sentence=sentence),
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


def baseline_verdict(llm, sentence: str, span: str, context: str = "") -> VerifierResult:
    """The verifier ``ask`` uses by default, on the three-way scale. As in
    ``ask``, a span that is a fragment is read with the statement around it,
    here as far as ``context`` shows it:
    GROUNDED -> SUPPORTED; PARTIAL / UNGROUNDED -> UNSUPPORTED; a failed
    call (ERROR) -> UNCERTAIN."""
    from .query import _verify_span

    at = context.find(span)
    statement = passage(context, at, at + len(span)).statement if span and at >= 0 else ""
    verdict, reason = _verify_span(llm, span, sentence, statement=statement)
    mapped = {"GROUNDED": SUPPORTED, "ERROR": UNCERTAIN}.get(verdict, UNSUPPORTED)
    return VerifierResult(mapped, "llm", reason)
