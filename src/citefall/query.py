"""Query pipeline: question -> claim retrieval -> view synthesis -> verifier pass.

Views are NOT stored as files. They're generated on demand from claims and
verified against their source spans before being returned. If a sentence can't
be grounded in the claim it cites, it gets flagged.

Phase 2 extensions: concept retrieval, context filtering, disposition-aware
grouping, concept citation verification, SYNTHESIZE_V2 prompt.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .citations import CITE_RE, parse_citations as _parse_citations
from .db import Store, _statuses_sql, view_cache_key
from .errors import InactiveCitation, InvalidContext, UncitableConcept
from .keywords import extract_keywords as _extract_keywords, is_searchable, match_sql
from .llm import LLM
from .log import log
from .retrieval import Retriever, default_retriever
from .verifier import (
    LABELS_RULE, LIST_ITEM_RULE, CoCited, any_label, co_cited_text, list_marker, where_block,
    with_introduction,
)

# ---------------------------------------------------------------------------
# Verdict ordering (worst wins when aggregating a multi-citation sentence).
# ERROR means the verifier itself failed (couldn't decide). UNGROUNDED means
# the verifier decided the span does not support the sentence. Both surface
# as non-GROUNDED but have very different meanings for the caller. UNCITABLE
# means nothing was checked because the ref can't be cited at all (retracted,
# superseded, missing...): it ranks worst, so that a failed call on another ref
# of the sentence doesn't hide it.
# ---------------------------------------------------------------------------
# UNCERTAIN comes only from the opt-in layered verifier: no layer could decide.
_VERDICT_RANK = {"GROUNDED": 0, "PARTIAL": 1, "UNCERTAIN": 1.5, "UNGROUNDED": 2, "ERROR": 3,
                 "UNCITABLE": 4}

# Layered-verifier verdicts on ask's scale.
_LAYERED_TO_ASK = {"SUPPORTED": "GROUNDED", "UNSUPPORTED": "UNGROUNDED",
                   "UNCERTAIN": "UNCERTAIN"}

# ---------------------------------------------------------------------------
# Prompts — v1 kept for reference; v2 is always used now.
# ---------------------------------------------------------------------------

SYNTHESIZE_SYSTEM = """You answer a question using ONLY the provided claims.

Rules:
- Every factual sentence must end with one or more citations: [claim:ID] or [claim:ID,ID].
- Use only claim IDs present in the provided list. Never invent IDs.
- Do not add facts that aren't in the claims. If coverage is incomplete, say so explicitly.
- Keep it tight. Prefer short, specific sentences — each one anchored to a claim.
- Group related claims into coherent prose, but preserve the specificity of each claim.
- If claims disagree, surface the disagreement rather than picking one silently.

Format: plain markdown. No headings unless the answer genuinely has sections.
Start with a direct answer to the question."""


SYNTHESIZE_USER_TEMPLATE = """Question: {query}

Available claims (use only these — each has an ID you must cite):
{claims_block}

Write the answer now."""


# --- SYNTHESIZE_V2 (verbatim from 90-prompts.md) ---

SYNTHESIZE_V2_SYSTEM = """You answer a question using ONLY the provided claims and concepts.

Rules:
- Write the whole answer in the language of the question, whatever the
  language of the claims and of these instructions. This also goes for
  saying that the claims don't cover the question, and for the fixed
  phrases below.
- Every factual sentence must end with one or more citations.
  Claim citation: [claim:ID] or [claim:ID,ID]
  Concept citation: [concept:ID]
  Sentences may mix both: [claim:7,concept:3]
- Use only claim IDs and concept IDs present in the provided lists.
- Do not add facts that aren't in the claims/concepts. If coverage is
  incomplete, say so explicitly.
- Keep it tight. Prefer short, specific sentences anchored to evidence.
- NEVER silently pick a side of a disposed contradiction. The
  'dispositions' block below tells you how to present each pair.

Dispositions handling (read carefully — this is the core of the answer's
epistemic shape):

- replicate: Present as ONE finding with all member IDs cited together.
  Example: "Finding X is supported by multiple studies [claim:12,47,88]."
  Do NOT list them as separate findings.

- reconcile: Present both findings WITH their conditions, then the
  reconciling rule. Cite the rule via its concept ID. Example:
  "Under sample S1, X is observed [claim:A]. Under sample S2, Y is observed
  instead [claim:B]. The apparent disagreement is explained by the
  reconciling mechanism [concept:C]."

- coexist: Present both findings WITH their scopes. Example:
  "Under scope_A, X [claim:A]. Under scope_B, Y [claim:B]."
  The scopes come from each claim's source metadata (jurisdiction, date,
  authority_level).

- distinguish: Present both as SEPARATE non-conflicting findings with a
  brief note that their scopes do not overlap. Example: "X applies to
  adults [claim:A]. Y applies to minors [claim:B]. The two do not
  overlap."

- dispute: Present both, flag the disagreement openly. Example: "Study A
  finds X [claim:A]; study B finds Y [claim:B]. The field has not
  resolved this."

- gap: Present both, surface as an open question. Use this exact phrase:
  "Findings conflict [claim:A, claim:B]. No scope difference was
  identified; an unstated premise may explain the divergence. Flagged
  for expert review."

- unresolved: A conflict that was detected but not yet disposed of.
  Present both claims, say plainly that they conflict and that the
  conflict is unresolved. Do not pick one. Example: "One source reports X
  [claim:A]; another reports Y [claim:B]. This conflict has not been
  resolved."

- supersede / retracted: Do not present the superseded or retracted claim
  as a live finding. If context requests include_retracted, you may
  mention it with an explicit annotation like "(retracted)".

If a claim or concept was retrieved but you do not cite it, that is fine
— not every retrieved item must be used. Some claims are included because
they conflict with, or state a condition of, a retrieved claim ("included
because: ..."); a condition tells you when the claim it scopes applies.

Format: plain markdown. No headings unless the answer genuinely has
sections. Start with a direct answer to the question."""


SYNTHESIZE_V2_USER_TEMPLATE = """Question: {query}

Context (filter constraints applied to retrieval):
{context_block}

Claims (ID, confidence, S — P — O, source span excerpt, source metadata):
{claims_block}

Concepts (ID, statement, inference_type, supporting claim IDs):
{concepts_block}

Dispositions (pre-computed from the retrieved claims):
{dispositions_block}

Write the answer now, in the language of the question: {query}"""


# --- VERIFY (claim-level, unchanged from v1) ---

VERIFY_SYSTEM = """You are a verifier. Given a source span and a sentence that
cites it, determine whether the sentence is supported by the span.

Reply in JSON: {"verdict": "GROUNDED" | "PARTIAL" | "UNGROUNDED", "reason": "one short sentence"}

- GROUNDED: every factual element of the sentence is stated or clearly implied by the span.
- PARTIAL: some of the sentence is supported, but it adds or changes something.
- UNGROUNDED: the span does not support the sentence."""


VERIFY_USER_TEMPLATE = """Source span:
---
{span}
---

Sentence: {sentence}

Verdict (JSON)."""


# Used instead when the span isn't the whole evidence: it is a fragment of a
# longer statement, or the sentence cites other claims too. A span that is a
# whole statement and is cited alone keeps the prompt above, unchanged.
VERIFY_WITH_CONTEXT_SYSTEM = """You are a verifier. Given a source span and a sentence that
cites it, determine whether the sentence is supported.

The span may come with:
- the statement it is part of. It tells how to read the span: a list item
  falls under what the line introducing the list says, a clause under the rest
  of its sentence.
- the other passages the same sentence cites.

Check two things:
1. Is every factual element of the sentence (who, what, how much, when, under
   which condition) stated or clearly implied by the span, its statement and
   the other cited passages, taken together? Each fact must go with what the
   source says it about: a value the source gives for one case doesn't support
   the sentence giving it for another.
2. Does the span itself support some part of the sentence? The statement around
   it may mention other cases. A sentence about those only is not supported by
   this span.

Reply in JSON: {"verdict": "GROUNDED" | "PARTIAL" | "UNGROUNDED", "reason": "one short sentence"}

- GROUNDED: both are true.
- PARTIAL: 2 is true, but the sentence adds or changes something.
- UNGROUNDED: 2 is false, or the source contradicts the sentence."""


VERIFY_WITH_CONTEXT_USER_TEMPLATE = """Source span:
---
{span}
---
{evidence}
Sentence: {sentence}

Verdict (JSON)."""


# Added to VERIFY_WITH_CONTEXT_SYSTEM, with LABELS_RULE, when the span has a label.
VERIFY_AROUND_RULE = """
- The text around the span, if given, is there to see what the span is about
  ("in that case", "until then"). A fact stated only there is not supported by
  this span."""


# The line introducing a list, when it cites nothing itself (see _split_answer).
VERIFY_INTRODUCTION_SYSTEM = """You are a verifier. An answer has a list whose items cite passages
of the sources. Given the line introducing the list and all the passages the
items cite, determine whether the passages, taken together, support what the
introduction says.

Reply in JSON: {"verdict": "GROUNDED" | "PARTIAL" | "UNGROUNDED", "reason": "one short sentence"}

- GROUNDED: everything the introduction states (who, what, how much, when,
  under which condition, what is or isn't so) is stated or clearly implied by
  the passages, each part by at least one of them, and every topic it says the
  list covers is covered by at least one. An introduction that states nothing
  and only announces a list is GROUNDED too.
- PARTIAL: some of it is supported, but it adds or changes something.
- UNGROUNDED: the passages do not support it, or contradict it.

The introduction need not mention everything the passages say. In your reason,
name what is not supported."""


VERIFY_INTRODUCTION_USER_TEMPLATE = """Passages the items cite:
---
{passages}
---

Introduction: {sentence}

Verdict (JSON)."""


# --- VERIFY_CONCEPT (verbatim from 90-prompts.md) ---

VERIFY_CONCEPT_SYSTEM = """You are a verifier for concept citations. Given a concept's supporting
source spans (a set, not a single span) and a sentence that cites the
concept, determine whether the sentence is supported by the UNION of the
spans.

Rules:
- GROUNDED: every factual element of the sentence is supported by at
  least one of the spans.
- PARTIAL: some factual elements are supported but others are not.
- UNGROUNDED: the spans collectively do not support the sentence.

Do not judge whether the sentence is true in the world. Judge only whether
it follows from the spans taken together.

Reply in JSON:
{"verdict": "GROUNDED" | "PARTIAL" | "UNGROUNDED", "reason": "one short sentence"}"""


VERIFY_CONCEPT_USER_TEMPLATE = """Supporting spans (bracketed blocks):
{spans_block}

Sentence: {sentence}

Verdict (JSON)."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Citation:
    sentence: str
    claim_ids: list[int]
    concept_ids: list[int] = field(default_factory=list)
    verdict: str = "GROUNDED"  # aggregate, one of _VERDICT_RANK
    reason: str = ""           # aggregate reason (the worst ref's reason)
    # per-claim verdicts for multi-citation sentences. Empty when no cited claim
    # could be verified (e.g. all missing).
    per_claim: dict[int, tuple[str, str]] = field(default_factory=dict)
    # per-ref verdicts keyed by (kind, id). Superset of per_claim for backward compat.
    per_ref: dict[tuple[str, int], tuple[str, str]] = field(default_factory=dict)
    # The lines introducing the list it is in. A list item is read with them;
    # an introduction is checked without.
    introduction: str = ""
    # True when ``sentence`` is such a line itself. It has no citation of its
    # own: claim_ids and concept_ids are what it was checked against.
    is_introduction: bool = False


@dataclass
class QueryResult:
    query: str
    answer: str  # annotated markdown with flags
    citations: list[Citation]
    claim_ids_used: list[int]
    concept_ids_used: list[int] = field(default_factory=list)
    from_cache: bool = False
    # Shown to the synthesizer but not cited ("evidence considered but not
    # used"). Recomputed on a cache hit, dropping claims no longer active.
    claim_ids_unused: list[int] = field(default_factory=list)
    # Uncited sides of conflicts involving cited claims (counter_evidence()).
    # Always computed at read time, so it reflects the current contradictions.
    counter_evidence: list[dict] = field(default_factory=list)
    # Cited claims that are retracted. Under ``include_retracted`` they are
    # checked like any other, so only this (and a note in the answer) tells.
    retracted_claim_ids_used: list[int] = field(default_factory=list)
    # Cited claims and concepts the synthesizer wasn't given: retrieval missed
    # them or the context filter left them out. Their verdicts stand; a note in
    # the answer names them. Uncitable refs are flagged instead, not listed.
    claim_ids_not_shown: list[int] = field(default_factory=list)
    concept_ids_not_shown: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_claims_block_v2(
    claims_with_spans: list[tuple], store: Store,
    included_because: Optional[dict[int, str]] = None,
) -> str:
    """Format claims block for SYNTHESIZE_V2 user template. Each claim lists
    its conditions that are also in the block, and expanded claims say why
    they were included."""
    included_because = included_because or {}
    shown = {claim["id"] for claim, _ in claims_with_spans}
    lines = []
    for claim, span in claims_with_spans:
        # Get source metadata compact form
        meta = store.get_source_metadata(claim["source_id"])
        meta_compact = "none"
        if meta:
            meta_compact = json.dumps(
                {"domain": meta["domain"], **meta["metadata"]},
                default=str,
            )
        entry = (
            f"[claim:{claim['id']}] ({claim['confidence']:.2f}) "
            f"{claim['subject']} — {claim['predicate']} — {claim['object']}\n"
            f"    source span: {span[:300]!r}{'...' if len(span) > 300 else ''}\n"
            f"    source metadata: {meta_compact}"
        )
        conds = [
            f"[claim:{c['condition_claim_id']}] ({c['kind']}, "
            f"{'explicit' if c['explicit'] else 'inferred'})"
            for c in store.get_claim_conditions(claim["id"])
            if c["condition_claim_id"] in shown
        ]
        if conds:
            entry += "\n    conditions: " + ", ".join(conds)
        if claim["id"] in included_because:
            entry += f"\n    included because: {included_because[claim['id']]}"
        lines.append(entry)
    return "\n\n".join(lines) if lines else "none"


def _format_concepts_block(concept_rows: list) -> str:
    """Format concepts block for SYNTHESIZE_V2 user template."""
    if not concept_rows:
        return "none"
    lines = []
    for c in concept_rows:
        lines.append(
            f"[concept:{c['id']}] ({c['confidence']:.2f}, {c['inference_type']}"
            f"{', attested' if c['status'] == 'attested' else ''}) "
            f"{c['statement']}\n"
            f"    supporting claims: {c.get('_support_claim_ids_csv', 'unknown')}"
        )
    return "\n\n".join(lines) if lines else "none"


def _format_dispositions_block(groups: dict) -> str:
    """Format dispositions block for SYNTHESIZE_V2 user template."""
    lines = []
    for pair in groups.get("replications", []):
        ids_str = ",".join(str(i) for i in pair)
        lines.append(f"- replicate: [claim:{ids_str}]")
    for a, b, rule, cid in groups.get("reconciled", []):
        lines.append(
            f"- reconcile: [claim:{a}] vs [claim:{b}] — rule: {rule}"
            + (f" — rationale: [concept:{cid}]" if cid is not None else "")
        )
    for a, b, rule, applies_when in groups.get("coexisting", []):
        lines.append(
            f"- coexist: [claim:{a}] vs [claim:{b}] — rule: {rule} "
            f"— applies_when: {json.dumps(applies_when, default=str)}"
        )
    for a, b, rule in groups.get("distinguished", []):
        lines.append(
            f"- distinguish: [claim:{a}] vs [claim:{b}] — rule: {rule}"
        )
    for a, b in groups.get("disputed", []):
        lines.append(f"- dispute: [claim:{a}] vs [claim:{b}]")
    for a, b in groups.get("gaps", []):
        lines.append(f"- gap: [claim:{a}] vs [claim:{b}]")
    for a, b in groups.get("unresolved", []):
        lines.append(f"- unresolved: [claim:{a}] vs [claim:{b}]")
    return "\n".join(lines) if lines else "none"


# Abbreviations that end in a period but don't close a sentence. When the naive
# splitter breaks on them, we re-merge post-hoc. Kept small on purpose.
_ABBREVIATIONS = (
    "Dr.", "Mr.", "Mrs.", "Ms.", "St.",
    "e.g.", "i.e.", "etc.", "vs.", "cf.",
    "No.", "Fig.", "a.m.", "p.m.",
)


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])(\s+)(?=[A-ZÀ-ÖØ-Þ\[])")
_LEADING_CITATIONS = re.compile(rf"^(?:{CITE_RE.pattern}[\s.;,]*)+")


def _split_sentences(text: str) -> list[str]:
    """Rough sentence split that preserves markdown structure. Citations
    written after the full stop go back to the sentence they follow, so each
    sentence is checked against its own citations. Citations that open a new
    line stay with that line's text, unless they are alone on it."""
    # the break is captured, so pieces alternate sentence, whitespace, sentence...
    pieces = _SENTENCE_BREAK.split(text.strip())
    out: list[str] = []
    for i in range(0, len(pieces), 2):
        part = pieces[i]
        opens_line = i > 0 and "\n" in pieces[i - 1]
        lead = _LEADING_CITATIONS.match(part)
        if lead and out and (
            not opens_line or "\n" in lead.group(0) or lead.end() == len(part)
        ):
            out[-1] += " " + lead.group(0).strip()
            part = part[lead.end():]
        part = part.strip()
        if not part:
            continue
        # a break after a known abbreviation was spurious: glue it back
        if out and out[-1].endswith(_ABBREVIATIONS):
            out[-1] += " " + part
        else:
            out.append(part)
    return out


# A line holding only citations.
_CITATIONS_LINE = re.compile(rf"^\s*(?:{CITE_RE.pattern}[\s.;,]*)+$")

# A line that is a title: a Markdown heading, or wholly in bold.
_TITLE = r"[ \t]*(?:#{1,6}[ \t]+\S.*|\*\*[^*\n]+\*\*:?|__[^_\n]+__:?)[ \t]*"
_OPENS_WITH_TITLE = re.compile(rf"\s*{_TITLE}(?:\n|$)")
_TITLE_AT_END = re.compile(rf"\n{_TITLE}$")
_ABOVE_TITLES = -2


@dataclass(eq=False)
class _Lead:
    """A line of an answer that introduces a list."""
    indent: int        # -1 for prose, _ABOVE_TITLES for the text above a title
    marker: str        # "" for prose
    text: str          # without citations
    refs: list[tuple[str, int]]  # what it cites


@dataclass
class _Part:
    """A sentence of an answer, and its place in the lists it is in."""
    text: str
    under: list[_Lead] = field(default_factory=list)  # outermost first
    lead: Optional[_Lead] = None  # what it is itself, if it introduces a list


@dataclass
class _Unit:
    """A sentence of an answer as it is to be verified."""
    text: str
    # The lines introducing the lists it is in, outermost first. It is read
    # after them, but what they say of the list as a whole is checked apart.
    introduction: str = ""
    # Refs that are evidence too, though ``text`` doesn't cite them: what the
    # introduction cites or, for an introduction, what the items cite.
    evidence: list[tuple[str, int]] = field(default_factory=list)
    is_introduction: bool = False


def _shared_leads(parts: list[_Part]) -> list[_Lead]:
    """The lines introducing a list that all of ``parts`` are under."""
    return [x for x in parts[0].under if all(x in p.under for p in parts)]


def _join_parts(parts: list[_Part], apart: list[_Lead]) -> _Unit:
    """``parts`` as one text to verify, with every line introducing a list that
    one of them is in, and what those lines cite. The lines that all are under
    come first, or are the ``introduction`` if they are to be checked
    ``apart``; the others are items, with theirs indented below."""
    shared = _shared_leads(parts)
    written = [x.text for x in shared if x not in apart]
    leads = list(shared)
    evidence = [r for x in shared for r in x.refs]

    def write_item(text: str) -> None:
        above = "\n".join(written).splitlines()
        # set apart a number that would read as the end of the line above
        if above and list_marker(text) and not list_marker(text, above):
            written.append("")
        written.append(text)

    for part in parts:
        depth = 0
        for x in part.under:
            if x in shared:
                continue
            if x not in leads:
                leads.append(x)
                evidence += x.refs
                write_item("  " * depth + x.marker + x.text)
            depth += bool(x.marker)
        write_item("  " * depth + part.text)
        if part.lead:
            leads.append(part.lead)
    # A full sentence above titled lists isn't completed by their items. It is
    # only checked on its own: read with an item, what it says of the other
    # lists was held against that item.
    return _Unit("\n".join(written), "\n".join(
        x.text for x in shared
        if x in apart and (x.indent > _ABOVE_TITLES or x.text.endswith(":"))), evidence)


def _split_answer(text: str) -> list[_Unit]:
    """The sentences of an answer as they are to be verified. Prose splits as
    in :func:`_split_sentences`. Each list item is a sentence of its own,
    checked against its own citations and read after the line that introduces
    the list, without which it says nothing ("- with premeditation").

    That line may say more than one item does ("Limits and paging changed:"),
    so it is a sentence itself: with its own citations if it has any, else
    with those of all its items. If only one sentence follows it, the two are
    a single sentence instead: the evidence would be the same.

    Text above a title that opens a list introduces every list with a title
    that follows, not only the first: "Limits and paging changed." stands for
    "**Limits**" and "**Paging**", and is checked with what both cite. The
    items are read after it only if it ends with a colon.

    An item with no citation stays joined to the next one (the last of a list
    to the previous), so that it doesn't go unchecked, and takes along the
    lines introducing it that the other item isn't under."""
    # 1. blocks: [indent or None for prose, marker, text]
    blocks: list[list] = []
    after_blank = False
    lines = text.strip().splitlines()
    for n, line in enumerate(lines):
        marker = list_marker(line, lines[:n])
        if marker:
            blocks.append([len(marker[1]), marker[0].lstrip(), line[marker.end():]])
        elif blocks and (blocks[-1][0] is None or not after_blank or not line.strip()
                         or line[0].isspace() or _CITATIONS_LINE.match(line)):
            blocks[-1][2] += "\n" + line
        else:
            blocks.append([None, "", line])
        after_blank = not line.strip()
    blocks = [b for b in blocks if b[2].strip()]  # an empty item says nothing

    def introduces(indent: int, marker: str, line: str) -> Optional[_Lead]:
        refs = _parse_citations(line)
        intro = re.sub(rf"\s*{CITE_RE.pattern}", "", line).strip()
        # A cited full sentence before a list stands on its own.
        return None if refs and not intro.endswith(":") else _Lead(indent, marker, intro, refs)

    # 2. sentences: each a cited part, or prose, with the uncited items joined to it
    out: list[list[_Part]] = []
    leads: list[_Lead] = []
    above_titles: list[_Lead] = []  # the text over the lists with a title, if any
    waiting: list[_Part] = []   # uncited items not yet joined to a cited one
    for n, (indent, marker, body) in enumerate(blocks):
        below = blocks[n + 1][0] if n + 1 < len(blocks) else None  # None: no item
        opens_list = below is not None and (indent is None or below > indent)
        parts = _split_sentences(body)
        if indent is None:
            leads = []
            title = _TITLE_AT_END.search(parts[-1]) if opens_list else None
            over = introduces(_ABOVE_TITLES, "", parts[-1][:title.start()]) if title else None
            if over:
                above_titles = [over]
                parts[-1] = parts[-1][:title.start()].strip()
            if title or opens_list and _OPENS_WITH_TITLE.match(body):
                leads = above_titles
            out += [[_Part(p)] for p in parts]
            if over:
                out[-1][-1].lead = over
                leads = [*leads, _Lead(-1, "", title[0].strip(), [])]
                continue
        else:
            leads = [x for x in leads if x.indent < indent]
            for i, part in enumerate(parts):
                if i == 0:
                    part = marker + part
                if not _parse_citations(part):
                    if opens_list and i == len(parts) - 1:
                        break  # it introduces the items below it
                    waiting.append(_Part(part, leads))
                    continue
                out.append([*waiting, _Part(part, leads)])
                waiting = []
            # The last items of a list go with the one before them, if it is in
            # the same list or there is no other left to join them to.
            if waiting and (below is None or below < indent and out
                            and out[-1][-1].under == leads):
                if out:
                    out[-1] += waiting
                waiting = []
        if opens_list:
            lead = introduces(-1 if indent is None else indent, marker, parts[-1])
            if lead:
                leads = [*leads, lead]
                if indent is None or lead.refs:
                    out[-1][-1].lead = lead

    # 3. introductions: joined to an only sentence, or apart from several
    below: dict[_Lead, list[list[_Part]]] = {}
    for parts in out:
        for x in _shared_leads(parts):
            below.setdefault(x, []).append(parts)
    apart = [x for x, sentences in below.items() if len(sentences) > 1]
    units: list[_Unit] = []
    for parts in out:
        shared = _shared_leads(parts)
        for n, x in enumerate(shared):
            if x in apart and below[x][0] is parts and not x.refs:
                refs = [r for ps in below[x] for p in ps for r in _parse_citations(p.text)]
                units.append(_Unit(
                    x.text, "\n".join(y.text for y in shared[:n]),
                    list(dict.fromkeys(refs + [r for y in shared[:n] for r in y.refs])),
                    is_introduction=True))
        units.append(_join_parts(parts, apart))
    return units


def _parse_claim_ids(sentence: str) -> list[int]:
    """Backward-compat helper: extract just claim IDs from a sentence."""
    return [cid for kind, cid in _parse_citations(sentence) if kind == "claim"]


# ---------------------------------------------------------------------------
# Retrieval: concepts
# ---------------------------------------------------------------------------

def _retrieve_concepts(
    store: Store, keywords: list[str], limit: int = 10,
    statuses: tuple[str, ...] = ("active", "attested"),
) -> list:
    """Concept retrieval: keyword match on subject OR statement, filter to the
    citable ``statuses``, ordered by confidence then by when the concept was
    validated or attested."""
    if not keywords:
        return []
    kws = [k.lower() for k in keywords if is_searchable(k)]
    if not kws:
        return []

    # Build LIKE clauses matching any keyword against subject or statement
    like_clauses = []
    params = []
    for k in kws:
        clause, clause_params = match_sql(
            "LOWER(subject || ' ' || statement)", k, store.search_forms(k))
        like_clauses.append(clause)
        params.extend(clause_params)

    where = " OR ".join(like_clauses)
    sql = (
        f"SELECT * FROM concepts WHERE status IN ({','.join('?' * len(statuses))}) "
        f"AND ({where}) "
        f"ORDER BY confidence DESC, COALESCE(last_validated_at, attested_at) DESC LIMIT ?"
    )
    params = [*statuses, *params, limit]
    rows = store.conn.execute(sql, params).fetchall()

    # Enrich each row with supporting claim IDs for the template
    enriched = []
    for row in rows:
        # Convert sqlite3.Row to a mutable dict
        d = dict(row)
        supports = store.get_concept_supports(row["id"])
        d["_support_claim_ids_csv"] = ",".join(
            str(s["claim_id"]) for s in supports
        )
        # Wrap in a simple namespace so d["key"] works
        enriched.append(_DictRow(d))
    return enriched


class _DictRow:
    """Minimal dict-like wrapper so enriched concept rows work with [] access."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def get(self, key, default=None):
        return self._data.get(key, default)

    def keys(self):
        return self._data.keys()


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

def parse_context(raw: Optional[str]) -> Optional[dict]:
    """The ``--context`` argument as :func:`query` takes it: a JSON object
    whose ``date`` may be ISO (converted to unix seconds). Raises
    :class:`InvalidContext`."""
    if not raw:
        return None
    try:
        context = json.loads(raw)
    except json.JSONDecodeError as e:
        raise InvalidContext(f"--context is not valid JSON: {e}") from None
    if not isinstance(context, dict):
        raise InvalidContext(
            f"--context must be a JSON object, got {type(context).__name__}")
    for key in ("jurisdiction", "domain"):
        if not isinstance(context.get(key), (str, type(None))):
            raise InvalidContext(f"context.{key} must be a string")
    date = context.get("date")
    if isinstance(date, str):
        try:
            context["date"] = datetime.fromisoformat(date).timestamp()
        except (ValueError, OverflowError, OSError) as e:
            raise InvalidContext(f"context.date is not ISO parseable: {e}",
                                 "invalid_context_date") from None
    elif date is not None and (isinstance(date, bool) or not isinstance(date, (int, float))):
        raise InvalidContext("context.date must be an ISO date or unix seconds",
                             "invalid_context_date")
    return context


def _retrieve_claims(
    store: Store, retr, keywords: list[str], limit: int, context: Optional[dict],
) -> tuple[list, bool]:
    """The best ``limit`` claims that pass the context filter, and whether the
    search found any before filtering.

    Retrievers rank without knowing the context, so when the filter leaves
    fewer than ``limit`` claims the search goes deeper, until it has enough
    or has seen every match. Retracted claims are asked for only when the
    context sets ``include_retracted``."""
    extra = {"include_retracted": True} if (context or {}).get("include_retracted") else {}
    depth = limit
    while True:
        rows = retr.search(keywords, limit=depth, **extra)
        kept = _filter_claims_by_context(store, rows, context)
        if len(kept) == len(rows) or len(rows) < depth:
            return (kept if depth == limit else kept[:limit]), bool(rows)
        if len(kept) >= limit:
            return kept[:limit], True
        depth *= 4


def _filter_claims_by_context(
    store: Store, claim_rows: list, context: Optional[dict],
) -> list:
    """Drop retracted (unless context.include_retracted=True) and apply
    jurisdiction/date/domain filters. Log drop counts."""
    from . import authority

    if context is None:
        context = {}

    include_retracted = context.get("include_retracted", False)
    ctx_jurisdiction = context.get("jurisdiction")
    ctx_date = context.get("date")
    ctx_domain = context.get("domain")

    kept = []
    drop_count = 0

    for row in claim_rows:
        meta = store.get_source_metadata(row["source_id"])

        # --- retracted filter ---
        if meta and authority.is_retracted(meta) and not include_retracted:
            log("context_filter_drop", level="info",
                claim_id=row["id"], reason="retracted")
            drop_count += 1
            continue

        # No metadata → no further filtering; keep
        if meta is None:
            kept.append(row)
            continue

        # --- jurisdiction filter ---
        if ctx_jurisdiction:
            source_jurisdiction = authority.typed_field(
                meta.get("metadata", {}), "jurisdiction")
            if source_jurisdiction is not None:
                # Keep if exact match or prefix match (e.g. US-CA keeps US-CA-LA)
                if not (
                    source_jurisdiction == ctx_jurisdiction
                    or source_jurisdiction.startswith(ctx_jurisdiction + "-")
                ):
                    log("context_filter_drop", level="info",
                        claim_id=row["id"], reason="jurisdiction_mismatch")
                    drop_count += 1
                    continue

        # --- date / effective_at filter ---
        if ctx_date is not None:
            if not authority.is_effective_at(meta, ctx_date):
                log("context_filter_drop", level="info",
                    claim_id=row["id"], reason="not_effective_at_date")
                drop_count += 1
                continue

        # --- domain filter ---
        if ctx_domain:
            if meta["domain"] != ctx_domain:
                log("context_filter_drop", level="info",
                    claim_id=row["id"], reason="domain_mismatch")
                drop_count += 1
                continue

        kept.append(row)

    if drop_count:
        log("context_filter_summary", level="info",
            total=len(claim_rows), kept=len(kept), dropped=drop_count)

    return kept


# ---------------------------------------------------------------------------
# Disposition-aware grouping
# ---------------------------------------------------------------------------

def _claims_with_spans(store: Store, ids: list[int], include_retracted: bool) -> list:
    """Claim rows shaped like a retriever's (with ``span_text``), by id."""
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    rows = store.conn.execute(
        "SELECT c.*, SUBSTR(s.content, c.span_start + 1, c.span_end - c.span_start) "
        "AS span_text FROM claims c JOIN sources s ON c.source_id = s.id "
        f"WHERE c.id IN ({marks}) AND c.status IN ({_statuses_sql(include_retracted)})",
        ids,
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return [by_id[i] for i in ids if i in by_id]


# How an expanded claim relates to the retrieved one, by disposition, so a
# replication isn't pitched to the synthesizer as a conflict.
_RELATION_BY_DISPOSITION = {
    "replicate": "replicates",
    "coexist": "coexists with",
    "distinguish": "is distinguished from",
    "reconcile": "is reconciled with",
    "dispute": "disputes",
    "gap": "has an unexplained conflict with",
}


def _expand_evidence(
    store: Store, claim_rows: list, context: Optional[dict], limit: int,
) -> tuple[list, dict[int, str]]:
    """Add claims that conflict with, or are conditions of, retrieved claims.

    Retrieval matches words; the claim that contradicts or scopes a
    retrieved claim may share none of them. Added claims go through the
    same context filter, at most ``limit`` of them, in retrieval order.
    Returns (rows, {added claim id: why it was included}).
    """
    have = {r["id"] for r in claim_rows}
    candidates: dict[int, str] = {}
    for row in claim_rows:
        cid = row["id"]
        for x in store.conn.execute(
            "SELECT claim_a_id, claim_b_id, status, disposition FROM contradictions x "
            f"WHERE (claim_a_id = ? OR claim_b_id = ?) AND NOT {_KEEP_RESOLVED_SQL} "
            "ORDER BY id", (cid, cid),
        ):
            other = x["claim_b_id"] if x["claim_a_id"] == cid else x["claim_a_id"]
            if other in have or _senses_differ(store, cid, other):
                continue
            relation = "conflicts with" if x["status"] == "open" else \
                _RELATION_BY_DISPOSITION.get(x["disposition"], "conflicts with")
            candidates.setdefault(other, f"{relation} [claim:{cid}]")
        for cond in store.get_claim_conditions(cid):
            other = cond["condition_claim_id"]
            if other not in have:
                candidates.setdefault(other, f"{cond['kind']} condition of [claim:{cid}]")
    if not candidates or limit <= 0:
        return claim_rows, {}
    include_retracted = bool((context or {}).get("include_retracted"))
    extra = _claims_with_spans(store, list(candidates), include_retracted)
    extra = _filter_claims_by_context(store, extra, context)[:limit]
    return list(claim_rows) + extra, {r["id"]: candidates[r["id"]] for r in extra}


def _group_by_disposition(store: Store, claim_rows: list) -> dict:
    """Lookup contradictions where either claim is in the retrieved set and
    build groups by disposition type. Unresolved pairs are grouped only when
    both claims are in the set.

    WS-E.2: when both claims of a contradiction have predicate-sense
    assignments and the senses differ, skip the pair — different relations
    are not the same kind of contradiction even when the surface predicate
    matches.
    """
    claim_id_set = {row["id"] for row in claim_rows}
    if not claim_id_set:
        return {
            "replications": [], "reconciled": [], "coexisting": [],
            "distinguished": [], "disputed": [], "gaps": [], "unresolved": [],
        }

    # Every contradiction touching the set (not a store-wide top-N, which
    # would drop old conflicts of the claims actually shown).
    ids = sorted(claim_id_set)
    marks = ",".join("?" * len(ids))
    all_contradictions = store.conn.execute(
        "SELECT ct.*, cr.rule, cr.applies_when, cr.rationale_concept_id "
        "FROM contradictions ct "
        "LEFT JOIN contradiction_rules cr ON ct.id = cr.contradiction_id "
        f"WHERE ct.claim_a_id IN ({marks}) OR ct.claim_b_id IN ({marks}) "
        "ORDER BY ct.id",
        (*ids, *ids),
    ).fetchall()

    groups: dict = {
        "replications": [],
        "reconciled": [],
        "coexisting": [],
        "distinguished": [],
        "disputed": [],
        "gaps": [],
        "unresolved": [],
    }

    for ct in all_contradictions:
        a_id = ct["claim_a_id"]
        b_id = ct["claim_b_id"]
        disposition = ct["disposition"]

        # Skip if neither claim is in the retrieved set
        if a_id not in claim_id_set and b_id not in claim_id_set:
            continue
        # WS-E.2: if both claims have differing predicate senses, treat them
        # as different relations and skip the disposition group.
        a_sense = store.conn.execute(
            "SELECT sense_id FROM claim_predicate_senses WHERE claim_id = ?",
            (a_id,),
        ).fetchone()
        b_sense = store.conn.execute(
            "SELECT sense_id FROM claim_predicate_senses WHERE claim_id = ?",
            (b_id,),
        ).fetchone()
        if (
            a_sense is not None and b_sense is not None
            and a_sense["sense_id"] != b_sense["sense_id"]
        ):
            continue

        # Unresolved means open (never disposed, or reopened). A legacy
        # `contradiction-resolve --keep` leaves disposition at its default but
        # status resolved: settled, so not shown. Unresolved pairs are shown
        # only when both sides are in the set, so both can be presented.
        if ct["status"] == "open":
            if a_id in claim_id_set and b_id in claim_id_set:
                groups["unresolved"].append((a_id, b_id))
            continue
        if disposition is None or disposition == "unresolved":
            continue

        rule = ct["rule"] or ""
        applies_when_raw = ct["applies_when"]
        rationale_concept_id = ct["rationale_concept_id"]

        applies_when = None
        if applies_when_raw:
            try:
                applies_when = json.loads(applies_when_raw) if isinstance(applies_when_raw, str) else applies_when_raw
            except (json.JSONDecodeError, TypeError):
                applies_when = None

        if disposition == "replicate":
            # The pair may link groups built so far: merge them all.
            linked = [g for g in groups["replications"] if a_id in g or b_id in g]
            groups["replications"] = [
                g for g in groups["replications"] if g not in linked]
            groups["replications"].append({a_id, b_id}.union(*linked))
        elif disposition == "reconcile":
            groups["reconciled"].append(
                (a_id, b_id, rule, rationale_concept_id)
            )
        elif disposition == "coexist":
            groups["coexisting"].append(
                (a_id, b_id, rule, applies_when or {})
            )
        elif disposition == "distinguish":
            groups["distinguished"].append((a_id, b_id, rule))
        elif disposition == "dispute":
            groups["disputed"].append((a_id, b_id))
        elif disposition == "gap":
            groups["gaps"].append((a_id, b_id))
        # supersede / retracted: already filtered out by _filter_claims_by_context

    # Convert replication sets to sorted lists
    groups["replications"] = [sorted(s) for s in groups["replications"]]

    return groups


# ---------------------------------------------------------------------------
# Cache helpers (bypass Store.get_cached_view / cache_view for new hash)
# ---------------------------------------------------------------------------

def _compute_cache_hash(question: str, context: Optional[dict]) -> str:
    return view_cache_key(question, context)


def _get_cached_view(store: Store, query_hash: str):
    """Look up a view ``ask`` itself wrote, by precomputed hash. Agent-written
    views (``view-cache``) share the key but never went through the LLM
    verifier, so ``ask`` regenerates instead of serving one as its own. So it
    does for views earlier versions cached with a failed verifier call, or
    with citations they didn't read (see :func:`_views_unindexed_refs`), and
    for any view citing something no longer citable."""
    row = store.conn.execute(
        "SELECT * FROM view_cache WHERE query_hash = ?", (query_hash,)
    ).fetchone()
    if row is None or json.loads(row["verification"] or "{}").get("method") != "ask":
        return None
    if _views_unindexed_refs(row) or _ERROR_FLAG in row["response"]:
        return None
    if store.uncitable_refs(_indexed_refs(row)):
        return None
    return row


def _indexed_refs(row) -> set[tuple[str, int]]:
    return ({("claim", i) for i in json.loads(row["claim_ids"] or "[]")}
            | {("concept", i) for i in json.loads(row["concept_ids"] or "[]")})


def _views_unindexed_refs(row) -> set[tuple[str, int]]:
    """Refs a cached view cites that its index misses. Nothing would drop the
    view when they go, and nothing checked the sentences citing them."""
    return set(_parse_citations(row["response"].split(_FLAGS_FOOTER)[0])) - _indexed_refs(row)


def _cache_view(
    store: Store, query_hash: str, question: str, response: str,
    claim_ids: list[int], concept_ids: list[int],
    considered_claim_ids: Optional[list[int]] = None,
    concept_ids_not_shown: list[int] = (),
) -> None:
    """Write to view_cache with the new hash, including concept_ids.

    ``claim_ids`` and ``concept_ids`` are everything the prose cites. If one
    is unknown or no longer citable the view isn't cached: it would be stale
    as soon as it was written.

    ``considered_claim_ids`` (everything shown to the synthesizer) is not an
    invalidation index: the prose doesn't depend on uncited claims, so it is
    filtered to active claims when read instead. ``concept_ids_not_shown``
    is stored because the concepts shown are not."""
    claim_ids, concept_ids = sorted(claim_ids), sorted(concept_ids)
    with store.tx():
        try:
            store.check_view_refs(claim_ids, concept_ids)
        except (InactiveCitation, UncitableConcept) as e:
            # An older view under this key would otherwise outlive the refresh.
            store.conn.execute("DELETE FROM view_cache WHERE query_hash = ?", (query_hash,))
            log("view_not_cached", level="warning", code=e.code, message=str(e))
            return
        store.conn.execute(
            "INSERT OR REPLACE INTO view_cache "
            "(query_hash, query, response, claim_ids, concept_ids, generated_at, "
            " considered_claim_ids, verification) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (query_hash, question, response,
             json.dumps(claim_ids), json.dumps(concept_ids), time.time(),
             json.dumps(sorted(considered_claim_ids or [])),
             json.dumps({"method": "ask"} | (
                 {"concept_ids_not_shown": list(concept_ids_not_shown)}
                 if concept_ids_not_shown else {}))),
        )


# A conflict is live while it is open (detected, never disposed, or reopened
# by the cascade) or disposed as dispute / gap. coexist / distinguish /
# reconcile carry a rule saying when each side applies; replicate is
# agreement; supersede / retracted and the legacy `contradiction-resolve
# --keep` (status resolved, disposition left at its default) settle it.
_COUNTER_DISPOSITIONS = ("dispute", "gap")
_LIVE_CONFLICT_SQL = (
    "(x.status = 'open' OR x.disposition IN ("
    + ", ".join(f"'{d}'" for d in _COUNTER_DISPOSITIONS) + "))"
)
# Settled with one side kept: the other side is no longer part of the picture.
_KEEP_RESOLVED_SQL = (
    "(x.status = 'resolved' AND COALESCE(x.disposition, 'unresolved') "
    "IN ('unresolved', 'supersede', 'retracted'))"
)


def _senses_differ(store: Store, a_id: int, b_id: int) -> bool:
    """WS-E.2: both claims have predicate senses and they differ, so the
    pair is two different relations, not a conflict."""
    rows = store.conn.execute(
        "SELECT claim_id, sense_id FROM claim_predicate_senses WHERE claim_id IN (?, ?)",
        (a_id, b_id),
    ).fetchall()
    senses = {r["claim_id"]: r["sense_id"] for r in rows}
    return len(senses) == 2 and senses[a_id] != senses[b_id]


def counter_evidence(
    store: Store, cited_claim_ids, context: Optional[dict] = None,
) -> list[dict]:
    """For each cited claim, the active, uncited claims it is in a live
    conflict with (an open contradiction, or one disposed as dispute or
    gap). An answer that cites one side of such a conflict and not the
    other is presenting a contested fact as settled. Counter claims go
    through the same context filter as retrieval, and pairs with differing
    predicate senses (WS-E.2) are not conflicts."""
    cited = set(cited_claim_ids)
    if not cited:
        return []
    marks = ",".join("?" * len(cited))
    rows = store.conn.execute(
        f"""
        SELECT x.id, x.claim_a_id, x.claim_b_id,
               CASE WHEN x.status = 'open' THEN 'unresolved' ELSE x.disposition END
                   AS disposition
        FROM contradictions x
        JOIN claims a ON a.id = x.claim_a_id
        JOIN claims b ON b.id = x.claim_b_id
        WHERE (x.claim_a_id IN ({marks}) OR x.claim_b_id IN ({marks}))
          AND a.status = 'active' AND b.status = 'active'
          AND {_LIVE_CONFLICT_SQL}
        ORDER BY x.id
        """,
        (*cited, *cited),
    ).fetchall()
    candidates = []
    for r in rows:
        if _senses_differ(store, r["claim_a_id"], r["claim_b_id"]):
            continue
        for mine, other in ((r["claim_a_id"], r["claim_b_id"]),
                            (r["claim_b_id"], r["claim_a_id"])):
            if mine in cited and other not in cited:
                candidates.append({"cited_claim_id": mine, "counter_claim_id": other,
                                   "contradiction_id": r["id"],
                                   "disposition": r["disposition"]})
    if not candidates or not context:
        return candidates
    allowed = {row["id"] for row in _filter_claims_by_context(
        store, _claims_with_spans(store, sorted({c["counter_claim_id"] for c in candidates}),
                                  bool(context.get("include_retracted"))),
        context)}
    return [c for c in candidates if c["counter_claim_id"] in allowed]


def _claim_ids_with_status(store: Store, ids, include_retracted: bool = False) -> set[int]:
    """The ids still retrievable: active, or retracted too when the context
    asks for retracted claims (as retrieval does)."""
    ids = list(ids)
    if not ids:
        return set()
    marks = ",".join("?" * len(ids))
    return {r[0] for r in store.conn.execute(
        f"SELECT id FROM claims WHERE status IN ({_statuses_sql(include_retracted)}) "
        f"AND id IN ({marks})", ids)}


# ---------------------------------------------------------------------------
# Main query pipeline
# ---------------------------------------------------------------------------

def query(
    store: Store,
    llm: LLM,
    question: str,
    retrieve_k: int = 30,
    verify: bool = True,
    use_cache: bool = True,
    context: Optional[dict] = None,
    retriever: Retriever | None = None,
    concept_k: Optional[int] = None,
    verifier=None,
    expand: bool = True,
) -> QueryResult:
    """Run the full question -> verified answer pipeline.

    `retriever` defaults to FTS5 if the store supports it, else keyword
    substring search. Pass an explicit Retriever to plug in a different
    backend (e.g. embeddings) without touching this function.

    `context` is a dict with optional keys: jurisdiction, date, domain,
    include_retracted.  When None, only retraction filtering applies.

    `concept_k` controls how many concepts to retrieve (default max(5, retrieve_k // 3)).

    `verifier` swaps the claim-citation check for a
    :class:`~citefall.verifier.LayeredVerifier` (opt-in until the verifier eval
    shows it beats the default). Its verdicts map SUPPORTED -> GROUNDED,
    UNSUPPORTED -> UNGROUNDED, UNCERTAIN -> UNCERTAIN; reasons are prefixed
    with the deciding layer. Concept citations keep the union-of-spans check.
    With a `verifier`, `expand=False` or `verify=False`, the view cache is
    bypassed (neither read nor written).

    A citation of something that can't be cited (:meth:`Store.uncitable_refs`)
    is UNCITABLE, without an LLM call. That holds under ``verify=False`` too:
    ``citations`` then lists only the sentences containing one. The exception
    is a retracted claim when the context sets ``include_retracted``: it is
    checked against its span as usual, and the answer names it as retracted.

    `expand` (default on) adds claims that conflict with, or are conditions
    of, retrieved claims — up to ``retrieve_k // 2`` of them.
    """
    # --- cache check ---
    # Views are cached under ask's defaults (verified by the LLM verifier,
    # expansion on). A
    # view built any other way is neither served from nor written to the
    # cache (see step 8).
    default_view = verifier is None and expand and verify
    if not default_view:
        use_cache = False
    cache_hash = _compute_cache_hash(question, context)
    if use_cache:
        cached = _get_cached_view(store, cache_hash)
        if cached:
            concept_ids_cached = []
            try:
                concept_ids_cached = json.loads(cached["concept_ids"])
            except (json.JSONDecodeError, TypeError, KeyError):
                pass
            used = json.loads(cached["claim_ids"])
            considered = json.loads(cached["considered_claim_ids"] or "[]")
            # nothing recorded (a view older than the column): can't tell
            not_shown = sorted(set(used) - set(considered)) if considered else []
            concepts_not_shown = json.loads(cached["verification"]).get(
                "concept_ids_not_shown", [])
            return QueryResult(
                query=question,
                answer=_note_not_shown(cached["response"], not_shown, concepts_not_shown),
                citations=[],
                claim_ids_used=used,
                concept_ids_used=concept_ids_cached,
                from_cache=True,
                claim_ids_unused=sorted(
                    _claim_ids_with_status(
                        store, considered, bool((context or {}).get("include_retracted")))
                    - set(used)),
                counter_evidence=counter_evidence(store, used, context),
                claim_ids_not_shown=not_shown,
                concept_ids_not_shown=concepts_not_shown,
            )

    # 1. retrieve claims, filtered by context (retracted, jurisdiction, date, domain)
    keywords = _extract_keywords(question)
    retr = retriever if retriever is not None else default_retriever(store)
    claim_rows, found = _retrieve_claims(store, retr, keywords, retrieve_k, context)
    if not found:
        return QueryResult(
            query=question,
            answer=(
                "_No relevant claims in the knowledge base. Ingest more sources, "
                "or check whether this topic is covered by what you've ingested._"
            ),
            citations=[],
            claim_ids_used=[],
            concept_ids_used=[],
            from_cache=False,
        )

    if not claim_rows:
        return QueryResult(
            query=question,
            answer=(
                "_All retrieved claims were filtered out by context constraints. "
                "Try broadening the context or ingesting more sources._"
            ),
            citations=[],
            claim_ids_used=[],
            concept_ids_used=[],
            from_cache=False,
        )

    # 2b. expand to conflicting and condition claims
    included_because: dict[int, str] = {}
    if expand:
        claim_rows, included_because = _expand_evidence(
            store, claim_rows, context, retrieve_k // 2)

    # 3. retrieve concepts
    if concept_k is None:
        concept_k = max(5, retrieve_k // 3)
    concept_rows = _retrieve_concepts(store, keywords, limit=concept_k)

    # 4. disposition-aware grouping
    disposition_groups = _group_by_disposition(store, claim_rows)

    # span_text is joined inline by the retriever — no per-claim round-trip
    claims_with_spans = [(row, row["span_text"] or "") for row in claim_rows]

    # 5. synthesize view (always v2)
    claims_block = _format_claims_block_v2(claims_with_spans, store, included_because)
    concepts_block = _format_concepts_block(concept_rows)
    dispositions_block = _format_dispositions_block(disposition_groups)
    context_block = json.dumps(context, default=str) if context else "none"

    answer = llm.complete(
        SYNTHESIZE_V2_SYSTEM,
        SYNTHESIZE_V2_USER_TEMPLATE.format(
            query=question,
            context_block=context_block,
            claims_block=claims_block,
            concepts_block=concepts_block,
            dispositions_block=dispositions_block,
        ),
        max_tokens=2048,
    )

    # split once: both verification and cache-key computation walk the sentences
    units = _split_answer(answer)
    retrieved_ids = {r["id"] for r in claim_rows}

    # What can't be cited is rejected before, and regardless of, the verifier:
    # its span may well support the sentence. The caller can admit retracted
    # claims; they are then verified, and named as retracted in the answer.
    cited = {ref for unit in units for ref in _parse_citations(unit.text)}
    not_citable = store.uncitable_refs(sorted(cited))
    retracted_used = sorted(
        i for (k, i), status in not_citable.items() if k == "claim" and status == "retracted")
    admitted = retracted_used if (context or {}).get("include_retracted") else []
    rejected = {
        (k, i): ("UNCITABLE", f"{k} {i} is {status}" if status else f"cited {k} {i} not found")
        for (k, i), status in not_citable.items() if k != "claim" or i not in admitted}

    # 6. verifier pass: for each cited ref in each sentence, check grounding
    citations: list[Citation] = []
    if verify or rejected:
        for unit in units:
            sent = unit.text
            if unit.is_introduction:
                if verify:
                    citations.append(_check_introduction(
                        llm, verifier, store, unit, rejected.keys()))
                continue
            cited_refs = _parse_citations(sent)
            if not cited_refs or not (verify or rejected.keys() & set(cited_refs)):
                continue
            per_ref: dict[tuple[str, int], tuple[str, str]] = {}
            per_claim: dict[int, tuple[str, str]] = {}
            sent_claim_ids = [i for k, i in cited_refs if k == "claim"]
            sent_concept_ids = [i for k, i in cited_refs if k == "concept"]
            for kind, cid in cited_refs:
                if (kind, cid) in rejected:
                    verdict_reason = rejected[kind, cid]
                elif not verify:
                    continue
                elif kind == "claim":
                    others = [c for c in dict.fromkeys(
                                  sent_claim_ids + [i for k, i in unit.evidence if k == "claim"])
                              if c != cid and ("claim", c) not in rejected]
                    if verifier is not None:
                        verdict_reason = _verify_layered(
                            verifier, store, sent, cid, others, unit.introduction)
                    else:
                        verdict_reason = _verify_one(
                            llm, store, sent, cid, others, unit.introduction)
                else:
                    verdict_reason = _verify_concept_citation(
                        llm, store, sent, cid, unit.introduction)
                per_ref[(kind, cid)] = verdict_reason
                if kind == "claim":
                    per_claim[cid] = verdict_reason

            all_verdicts = [v for v, _ in per_ref.values()]
            agg_verdict = _aggregate_verdict(all_verdicts)
            reasons = [r for v, r in per_ref.values() if v == agg_verdict]
            # name every uncitable ref: nothing else in --json does
            agg_reason = "; ".join(reasons) if agg_verdict == "UNCITABLE" else reasons[0]
            citations.append(Citation(
                sentence=sent,
                claim_ids=sent_claim_ids,
                concept_ids=sent_concept_ids,
                verdict=agg_verdict,
                reason=agg_reason,
                per_claim=per_claim,
                per_ref=per_ref,
                introduction=unit.introduction,
            ))

    # 7. annotate answer with verdicts
    annotated = _annotate_answer(answer, citations)
    if admitted:
        annotated += ("\n\n---\n**Retracted claims cited** (the context sets "
                      "`include_retracted`): " + ", ".join(map(str, admitted)))

    not_shown = sorted(
        i for k, i in cited - rejected.keys() if k == "claim" and i not in retrieved_ids)
    # The dispositions block gives a reconcile rule under its rationale concept
    # and asks for that citation, so the concept counts as shown.
    concepts_shown = {c["id"] for c in concept_rows} | {
        rationale for *_, rationale in disposition_groups["reconciled"]}
    concepts_not_shown = sorted(
        i for k, i in cited - rejected.keys() if k == "concept" and i not in concepts_shown)
    annotated = _note_not_shown(annotated, not_shown, concepts_not_shown)

    # What the prose rests on: every existing claim or concept it cites, shown
    # to the synthesizer or not. IDs that don't exist are left out here, and
    # keep the view out of the cache (see _cache_view).
    missing = {ref for ref, status in not_citable.items() if status is None}
    claim_ids_used = sorted(i for k, i in cited - missing if k == "claim")
    concept_ids_used = sorted(i for k, i in cited - missing if k == "concept")

    # 8. cache (refreshed even under use_cache=False; only a non-default
    # view stays out of it, and one whose verifier failed: caching it would
    # turn a transient API error into a permanent flag)
    verifier_failed = any(
        v == "ERROR" for c in citations
        for v in [c.verdict, *(v for v, _ in c.per_ref.values())])
    if default_view and verifier_failed:
        log("view_not_cached", level="warning", code="verifier_error",
            message="a verifier call failed; the next ask will retry")
    elif default_view:
        _cache_view(
            store, cache_hash, question, annotated,
            [i for k, i in cited if k == "claim"],
            [i for k, i in cited if k == "concept"], sorted(retrieved_ids),
            concepts_not_shown,
        )

    return QueryResult(
        query=question,
        answer=annotated,
        citations=citations,
        claim_ids_used=claim_ids_used,
        concept_ids_used=concept_ids_used,
        from_cache=False,
        claim_ids_unused=sorted(retrieved_ids - set(claim_ids_used)),
        counter_evidence=counter_evidence(store, claim_ids_used, context),
        retracted_claim_ids_used=retracted_used,
        claim_ids_not_shown=not_shown,
        concept_ids_not_shown=concepts_not_shown,
    )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _co_cited(store: Store, claim_ids) -> list[CoCited]:
    """What the other claims cited by a sentence contribute as evidence: each
    span, inside the statement it is part of, with the headings it is under."""
    passages = [p for c in claim_ids if (p := store.get_passage(c)) is not None]
    return [(p.statement or p.span, p.headings) for p in passages]


def _verify_one(
    llm: LLM, store: Store, sentence: str, claim_id: int, co_cited: list[int] = (),
    introduction: str = "",
) -> tuple[str, str]:
    """Verify a sentence against one cited claim's span, read in the statement
    it is part of, with where it is in the source, and together with the other
    claims the sentence cites. A list item is read after its ``introduction``.

    Returns (verdict, reason). Verdict is one of GROUNDED | PARTIAL | UNGROUNDED
    | ERROR. ERROR means the verifier itself couldn't decide (parse/API failure),
    distinct from UNGROUNDED (the verifier decided the span does not support it).
    """
    p = store.get_passage(claim_id)
    if p is None:
        return "UNGROUNDED", "cited claim not found"
    return _verify_span(llm, p.span, sentence, statement=p.statement,
                        headings=p.headings, around=p.around,
                        co_cited=_co_cited(store, co_cited), claim_id=claim_id,
                        introduction=introduction)


def _verify_layered(
    verifier, store: Store, sentence: str, claim_id: int, co_cited: list[int] = (),
    introduction: str = "",
) -> tuple[str, str]:
    """Verify with a LayeredVerifier, against the span and its context
    (:class:`~citefall.fidelity.Passage`).
    A sentence citing several claims ("A is 5 and B is 7 [claim:1][claim:2]")
    is checked against the other cited spans too, so a fact from claim 2
    doesn't make claim 1's check reject the sentence."""
    p = store.get_passage(claim_id)
    if p is None:
        return "UNGROUNDED", "cited claim not found"
    r = verifier.verify(sentence, p.span, p.text, p.headings, _co_cited(store, co_cited),
                        introduction=introduction)
    return _LAYERED_TO_ASK[r.verdict], f"[{r.layer}] {r.reason}"


def _verify_span(
    llm: LLM, span: str, sentence: str, *, statement: str = "",
    headings: list[str] = (), around: str = "",
    co_cited: list[CoCited] = (), claim_id: Optional[int] = None,
    introduction: str = "",
) -> tuple[str, str]:
    """The LLM span check behind :func:`_verify_one`, on a raw span. Also the
    baseline the layered verifier is measured against. ``around``, the text
    around the span, is only used to check the labels against. The model sees
    the labels of ``headings``, never their text."""
    sentence = with_introduction(sentence, introduction)
    system, user = VERIFY_SYSTEM, VERIFY_USER_TEMPLATE.format(span=span, sentence=sentence)
    evidence = ""
    if statement:
        evidence += f"\nThe statement the span is part of:\n---\n{statement}\n---\n"
    if where := where_block(headings):
        evidence += where
        if around.strip() not in ("", span.strip(), statement.strip()):
            evidence += f"\nThe text around the span:\n---\n{around}\n---\n"
    if co_cited:
        evidence += ("\nOther passages the sentence cites:\n---\n"
                     + "\n---\n".join(map(co_cited_text, co_cited)) + "\n---\n")
    if evidence:
        system = VERIFY_WITH_CONTEXT_SYSTEM
        if any_label(headings, co_cited):
            system += "\n\n" + LABELS_RULE + (VERIFY_AROUND_RULE if where else "")
        user = VERIFY_WITH_CONTEXT_USER_TEMPLATE.format(
            span=span, evidence=evidence, sentence=sentence)
    if introduction:
        system += "\n\n" + LIST_ITEM_RULE
    return _ask_verdict(llm, system, user, claim_id=claim_id)


def _ask_verdict(llm: LLM, system: str, user: str, **logged) -> tuple[str, str]:
    """(verdict, reason) from the LLM: ERROR if the call failed, UNGROUNDED if
    the reply names no verdict."""
    try:
        result = llm.complete_json(system, user, max_tokens=256)
        verdict = str(result.get("verdict", "UNGROUNDED")).upper()
        if verdict not in {"GROUNDED", "PARTIAL", "UNGROUNDED"}:
            verdict = "UNGROUNDED"
        reason = str(result.get("reason", ""))
        return verdict, reason
    except Exception as e:
        log(
            "verifier_error",
            level="warning",
            **logged,
            error=type(e).__name__,
            message=str(e),
        )
        return "ERROR", f"verifier error: {e}"


def _check_introduction(
    llm: LLM, verifier, store: Store, unit: _Unit, rejected,
) -> Citation:
    """Check the line introducing a list against everything its items cite,
    taken together. What can't be cited is no evidence here either.

    The lines above it, if its list is inside another, aren't shown: they are
    checked on their own, and with each item. Shown here, a topic they name
    ("limits and paging") was held against a line about one ("**Paging**")."""
    refs = [r for r in unit.evidence if r not in rejected]
    claim_ids = [i for k, i in refs if k == "claim"]
    concept_ids = [i for k, i in refs if k == "concept"]
    passages = _co_cited(store, claim_ids) + [
        (span, []) for i in concept_ids for sup in store.get_concept_supports(i)
        if (span := store.get_span_text(sup["claim_id"]))]
    if not passages:
        verdict, reason = "UNGROUNDED", "nothing its items cite can be used as evidence"
    elif verifier is not None:
        (text, headings), *others = passages
        r = verifier.verify(unit.text, text, text, headings, others, introduces_list=True)
        verdict, reason = _LAYERED_TO_ASK[r.verdict], f"[{r.layer}] {r.reason}"
    else:
        system = VERIFY_INTRODUCTION_SYSTEM
        if any_label((), passages):
            system += "\n\n" + LABELS_RULE
        verdict, reason = _ask_verdict(llm, system, VERIFY_INTRODUCTION_USER_TEMPLATE.format(
            passages="\n---\n".join(map(co_cited_text, passages)),
            sentence=unit.text), claim_ids=claim_ids)
    return Citation(
        sentence=unit.text, claim_ids=claim_ids, concept_ids=concept_ids, verdict=verdict,
        reason=reason, introduction=unit.introduction, is_introduction=True)


def _verify_concept_citation(
    llm: LLM, store: Store, sentence: str, concept_id: int, introduction: str = "",
) -> tuple[str, str]:
    """Verify a sentence against a concept's supporting claim spans (union).

    Fetches all support claims, collects their spans, and asks the LLM
    whether the sentence is supported by the UNION of those spans.
    Returns (verdict, reason).
    """
    supports = store.get_concept_supports(concept_id)
    if not supports:
        return "UNGROUNDED", "concept has no supporting claims"

    spans_parts = []
    for sup in supports:
        span = store.get_span_text(sup["claim_id"])
        if span:
            spans_parts.append(
                f"--- span (claim_id={sup['claim_id']}) ---\n{span}"
            )

    if not spans_parts:
        return "UNGROUNDED", "no spans found for concept supports"

    spans_block = "\n".join(spans_parts)

    try:
        result = llm.complete_json(
            VERIFY_CONCEPT_SYSTEM + ("\n\n" + LIST_ITEM_RULE if introduction else ""),
            VERIFY_CONCEPT_USER_TEMPLATE.format(
                spans_block=spans_block,
                sentence=with_introduction(sentence, introduction),
            ),
            max_tokens=256,
        )
        verdict = str(result.get("verdict", "UNGROUNDED")).upper()
        if verdict not in {"GROUNDED", "PARTIAL", "UNGROUNDED"}:
            verdict = "UNGROUNDED"
        reason = str(result.get("reason", ""))
        return verdict, reason
    except Exception as e:
        log(
            "concept_verifier_error",
            level="warning",
            concept_id=concept_id,
            error=type(e).__name__,
            message=str(e),
        )
        return "ERROR", f"concept verifier error: {e}"


def _aggregate_verdict(verdicts) -> str:
    """Worst verdict wins. Empty iterator aggregates to GROUNDED (caller
    already guarantees there's at least one cited ref when used)."""
    worst = "GROUNDED"
    for v in verdicts:
        if _VERDICT_RANK.get(v, 2) > _VERDICT_RANK.get(worst, 0):
            worst = v
    return worst


_FLAGS_FOOTER = "\n\n---\n**Verifier flags:**"
_ERROR_FLAG = "\n- [ERROR] `["  # how _annotate_answer lists a failed verifier call


_NOT_SHOWN_NOTE = "\n\n---\n**Cited but not shown to the model**"


def _note_not_shown(answer: str, claim_ids: list[int], concept_ids: list[int]) -> str:
    """Name the cited claims and concepts the synthesizer wasn't given. Bare IDs, since a
    citation token would read as part of the prose. A cached answer already
    has the note, unless an earlier version wrote it."""
    named = "; ".join(f"{kind} {', '.join(map(str, ids))}" for kind, ids in
                      (("claims", claim_ids), ("concepts", concept_ids)) if ids)
    if not named or _NOT_SHOWN_NOTE in answer:
        return answer
    return (f"{answer}{_NOT_SHOWN_NOTE} (not retrieved for this question, or outside "
            f"its context): {named}")


def _annotate_answer(answer: str, citations: list[Citation]) -> str:
    """Append a warning footer listing every non-GROUNDED per-ref verdict.

    For multi-citation sentences, each failing ref gets its own line so the
    caller can see which specific claim(s)/concept(s) the verifier rejected.
    """
    flagged = [c for c in citations if c.verdict != "GROUNDED"]
    if not flagged:
        return answer
    lines = [_FLAGS_FOOTER]
    for c in flagged:
        if c.is_introduction:  # no citation of its own to name
            checked = "; ".join(f"{kind} {', '.join(map(str, ids))}" for kind, ids in
                                (("claims", c.claim_ids), ("concepts", c.concept_ids)) if ids)
            lines.append(f"- [{c.verdict}] the line introducing a list"
                         f"{f' (checked against {checked})' if checked else ''} — {c.reason}")
        # prefer per-ref detail when available
        elif c.per_ref:
            for (kind, cid), (v, r) in c.per_ref.items():
                if v == "GROUNDED":
                    continue
                lines.append(f"- [{v}] `[{kind}:{cid}]` — {r}")
        elif c.per_claim:
            for cid in c.claim_ids:
                v, r = c.per_claim.get(cid, (c.verdict, c.reason))
                if v == "GROUNDED":
                    continue
                lines.append(f"- [{v}] `[claim:{cid}]` — {r}")
        else:
            ids = ",".join(str(i) for i in c.claim_ids)
            lines.append(f"- [{c.verdict}] `[claim:{ids}]` — {c.reason}")
        lines.append(f"  > {c.sentence[:160]}{'...' if len(c.sentence) > 160 else ''}")
    return answer + "\n".join(lines)
