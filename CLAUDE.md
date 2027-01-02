# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: Aleph

The distribution and import name is `citefall` (`src/citefall`). The `aleph` command, the `ALEPH_*` variables and the default `aleph.db` / `~/.aleph` paths keep the old name on purpose, so existing setups go on working.

A stateless-view knowledge base for LLMs. The core invariant: **atomic claims with verbatim source spans are the only compounding primitive; every prose "view" is ephemeral, regenerated on demand, and verified sentence-by-sentence against cited source spans.** Never treat generated prose as a source of truth, and never edit it in place — fix the underlying claims and let views regenerate.

Four first-class node types sit on top of claims, each with its own persistence and lifecycle: **concepts** (higher-order propositions grounded by claim sets), **conditions** (claim→claim links for scope/method/sample/limitation/assumption), **contradictions with dispositions** (typed conflicts resolved by an explicit vocabulary), and **source metadata** (per-domain authority/provenance).

## Commands

### Install (editable, for development)
```bash
pip install -e .
```
Installs the `aleph` console script (entry point `citefall.cli:main`).

### Running tests
Two end-to-end scripts plus a pytest property suite (`pip install -e .[dev]`).

```bash
# Full pipeline (ingest → ask → cache → lint → resolve → cascade-delete)
# against a deterministic FakeLLM. No API key.
python tests/e2e_fake_llm.py

# Agent-mode CLI test: spawns `aleph` subprocesses, exercises every
# agent-facing subcommand, no LLM involved.
python tests/e2e_agent_mode.py

# Property-based test of the retraction-cascade invariant (hypothesis) plus
# targeted leakage scenarios. HYPOTHESIS_PROFILE=thorough for 1000 examples.
pytest tests/test_invariants.py

# Canary leakage benchmark: inject a fabricated source, let it influence
# views/concepts/dispositions, retract it, regenerate, search for traces.
python benchmark/canary.py

# Everything above in one command (tests/test_scripts.py wraps the scripts).
pytest
```

Both e2e scripts import the installed `aleph` package, so run `pip install -e .[dev]` first; `e2e_agent_mode.py` needs the `aleph` console script on `PATH`.

### API-mode commands (require `ANTHROPIC_API_KEY` and the `anthropic` extra: `pip install -e .[anthropic]`; or `GEMINI_API_KEY` and a `gemini-*` model, no extra)
```bash
aleph ingest PATH [PATH ...] [--extract-conditions]  # recurses; .txt/.md/.markdown only
aleph ask "question" [-k 30] [--no-verify] [--no-cache] [--json] [--context JSON] [--verifier llm|layered] [--no-expand]
aleph lint [--resolve-by-recency]   # by source date; legal: level (also across nested jurisdictions), then date (same jurisdiction only); mixed-domain, unknown/cross/nested-jurisdiction, unranked, lex-specialis, cross-subject, undated pairs stay open
aleph show [CLAIM_ID] [--limit 50]
aleph sources
aleph remove SOURCE_ID
aleph stats
aleph clear-cache
```
Global flags: `--db PATH` (default: `./aleph.db` if it exists, else `~/.aleph/aleph.db`), `--model MODEL` (default: `$ALEPH_MODEL`, else `claude-opus-4-7`, or `gemini-3.5-flash-lite` when only `GEMINI_API_KEY` is set).

- `ingest` stores the source together with one `ingest_pending` row per chunk and deletes each row once its chunk is extracted. `status` is `ingested`, `partial`, `failed` or `skipped`; ingesting a partial or failed file again retries only the pending chunks (exit code 1 while any fail).
- `ingest` reports per file: claims added, dropped (ungrounded) and flagged for fidelity review, LLM token usage, list-price cost, and cost per 1k source tokens (source tokens estimated as chars / 4; unknown model price ⇒ cost `None`, never a guess). Prices live in `PRICES_PER_MTOK` in [llm.py](src/citefall/llm.py).
- `--verifier layered` swaps ask's claim-citation check for the layered verifier (see "Claim fidelity and the layered verifier" below). Default stays `llm` until the verifier eval shows the layered one is better.
- `ask` also reports `claim_ids_unused` (shown to the synthesizer, not cited) and `counter_evidence` (uncited sides of live conflicts with cited claims), both recomputed on every read including cache hits. `--no-expand`, `--no-verify` and a non-default `--verifier` build a view that is neither read from nor written to the cache.
- `--extract-conditions` runs a pre-pass that extracts scope/method/sample/limitation/assumption claims from the whole document, then links every atomic claim from the same source to the whole scope set as `explicit=True` conditions. Opt-in (off by default).
- `--context` accepts a JSON object with optional keys `{jurisdiction, date, domain, include_retracted}`. It must be an object, with string `jurisdiction`/`domain` (`query.parse_context`, shared by `ask`, `compose` and `counter-evidence`). Claims are filtered by source metadata before synthesis, and the search goes deeper (`query._retrieve_claims`) until `-k` claims pass the filter: retracted claims are dropped unless `include_retracted`; jurisdiction matches exact or dotted-prefix (`US-CA` keeps `US-CA-LA`); `date` (ISO or epoch) is compared against `effective_at`/`expires_at` on the source; `domain` matches `source_metadata.domain`. The cache key is `sha256(question || json(context, sort_keys=True))`, so different contexts cache independently.

### Agent-mode commands (no API key; JSON stdout, one object per call)
Everything Claude Code drives. All commands are registered in [src/citefall/agent_cli.py](src/citefall/agent_cli.py) via `register_agent_commands`. Every agent-mode call emits a single JSON envelope: `{"ok": true, "data": {...}}` on success, `{"ok": false, "error": {"code", "message", "details"}}` on failure.

Grouped by workstream:

- **Sources** — `source-add` (`already_ingested` names the source holding the same content, whatever its path), `source-replace` (atomic remove+re-add at a given path), `source-get`, `source-list`, `source-remove`, `source-yield` (per-source claim density for triage).
- **Claims** — `claim-add` (optional `--proposition`, `--conditions id:kind,id:kind,...`; the response carries `fidelity_issues` and `review_id`), `claim-get` (includes `proposition` and `context_text`), `claim-fidelity-check [ID | --all] [--enqueue]`, `claim-search` (FTS5 if available, else LIKE; `--compact` / `--fields` for compact output), `claim-by-subject` (same projection flags), `claim-supersede`, `subjects`.
- **Review queue (Phase 2)** — `review-list [--status open|accepted|rejected|obsolete|all] [--type claim|contradiction|concept|alias]`, `review-add --type T (--id N | --alias FROM)`, `review-resolve ID --decision accepted|rejected --by WHO` (records the decision only; a rejection's `next_step` names the command that actually fixes the item).
- **Aliases** — `alias-add` (refuses to overwrite an existing alias without `--force`), `alias-list`, `alias-log` (merge events), `alias-undo FROM` (restores the subjects a merge rewrote, claims added since included). `--force` also moves the claims the old alias had merged.
- **Contradictions (manual)** — `contradiction-add` (takes `CLAIM_A CLAIM_B` or `--claim-a/--claim-b`; `--cross-subject --relation-kind X --justification Y` is the P1.6 escape valve for doctrinal tensions across subjects), `contradiction-list [--disposition D] [--kind K] [--cross-subject-filter any|only|exclude] [--all]` (without `--all`: open, with both sides active; `_OPEN_SQL` in db.py, shared by `stats` and `report`), `contradiction-resolve` (`Store.resolve_contradiction`: `--keep` must be active; an earlier disposition is replaced whole and named in `replaced_disposition`).
- **Contradictions (typed/disposition-aware, WS-B)** — `contradiction-scan` (LLM; `--since` keeps pairs with at least one new claim; `errors` lists pairs whose LLM call failed), `contradiction-dispose` (`--rationale-concept` accepts both `active` and `attested` concepts), `contradiction-get`, `contradiction-rule-get`.
- **Concepts (WS-A)** — `concept-add` (accepts legacy colon OR JSON `--support`), `concept-derive` (LLM), `concept-get`, `concept-list`, `concept-validate` (LLM), `concept-rebuild` (LLM), `concept-attest` (P1.2: agent-driven `draft → attested` with attestor trail), `concept-supersede`, `concept-invalidate`.
- **Source authority (WS-C)** — `source-authority-set` (metadata includes optional `fetch_method` + `provenance_notes`), `source-authority-get`, `source-list-by-domain`, `source-retract` (any domain; `--reason` required), `source-unretract`.
- **Claim conditions (WS-D)** — `claim-condition-add`, `claim-condition-remove`, `claim-conditions-list`, `claim-condition-extract` (LLM).
- **Diagnostics / agent-mode synthesis** — `counter-evidence --claim-ids CSV` (uncited sides of open/dispute/gap conflicts with the claims an answer cites), `invariant-check` (reports every view/concept/resolution/supersession resting on an inactive claim; see "The retraction cascade" below), `provenance CLAIM_ID` (one-shot claim→source→authority→conditions→concepts→contradictions walk; P2.4), `compose --query "…" [--no-expand]` (retrieval + expansion + disposition brief without an LLM, the agent-mode counterpart to `ask`; P2.5; each claim carries `included_because`, dispositions include `unresolved`), `report-json` (full diagnostic snapshot; P2.2).
- **Views** — `view-get` (includes `verification`), `view-cache` (checks each sentence first; `--attested-by WHO`, `--allow-flagged`), `cache-clear`.
- **Stats** — `stats-json`.
- **Store config** — `config-get [KEY]`, `config-set KEY VALUE` (currently `locale`).

LLM-calling agent commands (`concept-derive`, `concept-validate`, `concept-rebuild`, `contradiction-scan`, `claim-condition-extract`) need `ANTHROPIC_API_KEY` even though they're agent-mode; the subparser-time check in [cli.py:20](src/citefall/cli.py#L20) `LLM_COMMANDS` gates them alongside the API-mode commands. They can also be satisfied in an offline run by pointing `--mock-llm PATH` or `ALEPH_LLM_FIXTURES=PATH` at a JSON/YAML fixtures file (P2.1); the [`MockLLM`](src/citefall/llm.py) adapter matches fixtures by system-prompt / user-prompt substrings or sha256 hashes and returns canned responses, so the same code path runs in CI against a deterministic adapter.

### Agent-mode-first workflow (no API key)

The full Aleph runbook survives without a live LLM. The honesty contracts — verbatim spans, deterministic disposition vocabulary, cached view invalidation — don't depend on the synthesizer being present. The agent-mode counterpart of each LLM-gated workflow:

| API-mode / LLM step | Agent-mode counterpart |
|---|---|
| `aleph ingest` (API extracts claims) | Agent reads files, calls `claim-add` per claim; `source-yield` surfaces thin extractions |
| `aleph ask` (synthesizes + verifies) | `compose --query "…"` emits the retrieval/disposition brief; the agent writes the prose and cites IDs itself |
| `concept-validate` (LLM GROUNDED check) | `concept-attest` records an attestor + rationale; `contradiction-dispose --rationale-concept` accepts attested concepts alongside active ones |
| `concept-derive` / `concept-rebuild` | `concept-add --skip-validation` then `concept-attest` once the agent has audited the support spans |
| `contradiction-scan` (LLM pair judgement) | `report-json` lists same-subject candidate pairs; agent runs `contradiction-add` by hand |
| Provenance audit | `provenance CLAIM_ID` walks the full chain in one call |

What's lost without the LLM: no auto extraction, no per-sentence verifier, no automated contradiction scan. What's not lost: grounding (verbatim-span check), citation integrity, disposition discipline, cache invalidation, and — with `concept-attest` — a principled promotion path for concepts.

See the [aleph-case skill](skills/aleph-case/) for the full agent-mode runbook used on the Italian criminal-law corpus that inspired these proposals.

Example:
```bash
aleph --db aleph.db claim-add --source-id 1 --subject "tesla battery" \
  --predicate "retains" --object "90% capacity at 200k mi" \
  --span "retain about 90% of their original capacity" --confidence 0.9 \
  --conditions 12:sample,17:method
```

### Verifier eval (Phase 2)
```bash
python -m citefall.verifier_eval --pairs benchmark/verifier_eval/pairs.jsonl \
    --verifier deterministic|baseline|layered [--mock-llm F] [--out R.json]
```
`deterministic` needs no key; `baseline` (ask's default check) and `layered` call the LLM. The shipped pairs carry draft labels (`labeler: draft:claude`), so reports say `labels_status: draft` and their rates are not publishable; see [benchmark/verifier_eval/README.md](benchmark/verifier_eval/README.md).

### Retrieval eval (Phase 3)
```bash
python -m citefall.retrieval_eval (--db aleph.db | --from-ground-truth benchmark/ground_truth.json) \
    --queries Q.jsonl --retriever default,fts,keyword,headings,embedding,hybrid -k 10 [--out R.json]
```
Recall@k with relevant claims named by `source` + `span_contains`. Shipped query sets are draft-labeled; see [benchmark/retrieval_eval/README.md](benchmark/retrieval_eval/README.md).

### Environment
- `ANTHROPIC_API_KEY` — required for the `LLM_COMMANDS` set (API-mode `ingest`/`ask`/`lint` plus the agent-mode LLM-calling commands listed above). Gated in [cli.py:263](src/citefall/cli.py#L263).
- `GEMINI_API_KEY` — the same, for `gemini-*` models. `llm.missing_api_key(model)` is the one check of which key a model needs.
- `ALEPH_MODEL` — default model override ([llm.py](src/citefall/llm.py)).
- `ALEPH_ENTAILER=nli` (optional `ALEPH_ENTAILER_MODEL`) — turns on the layered verifier's NLI entailment layer (needs the `embeddings` extra).

## Architecture

### Two execution modes share one store
- **Agent mode** — no LLM in-process (with the five listed exceptions). Claude Code or another agent is the reasoning engine; these commands persist/retrieve. Handlers live in [src/citefall/agent_cli.py](src/citefall/agent_cli.py) and emit a single JSON object per invocation via `_ok`/`_err`.
- **API mode** — the same code path calls the LLM itself via [src/citefall/llm.py](src/citefall/llm.py). The set of LLM-requiring commands is the literal `LLM_COMMANDS` constant at [cli.py:20](src/citefall/cli.py#L20).

Both modes read and write the same SQLite schema, so an agent session and a batch script can share a knowledge base.

### The compounding asymmetry
Left side of the pipeline is permanent and deterministic; right side is ephemeral and probabilistic. Do not blur this line:

- **Sources** ([db.py](src/citefall/db.py), table `sources`) — immutable, sha256-hashed, re-ingest is a no-op. `source-replace` is the atomic primitive for in-place updates.
- **Source metadata** (`source_metadata`) — typed per-domain JSON blob (`legal | scientific | policy | corporate | generic`). Fields are validated (not fabricated) in [authority.py](src/citefall/authority.py); without `--strict` mistyped ones are still stored, so read them through `authority.typed_field` (which returns None for them) rather than `.get`. Authority ranking is deterministic: legal uses `(authority_level, specificity, issued_at)`; scientific uses `(peer_reviewed, citation_count, published_at)`. Any source can be retracted, with a recorded reason (a source without metadata gets the `generic` domain); it's atomic over metadata + claims + concept staleness + view cache. `Store.retract_source(id, reason)` and `authority.retract_source` are the same operation. Retraction state changes only through `source-retract` / `source-unretract` (`source-authority-set` refuses with `retraction_state_change`). `claims.retracted_cause` (`source` | `disposition`) lets unretract revive only what the source retraction took out, never a claim a `retracted` disposition dropped.
- **Claims** (`claims`) — `(subject, predicate, object, span_start, span_end, confidence, status)` tuples with `status ∈ {active, superseded, retracted}`. The span is the canonical form; the triple is just the index card. `add_claim` normalizes subject + predicate through `resolve_subject` (alias-aware), so three users writing "Tesla Batteries" / "tesla battery" / "Tesla Battery" collapse to one subject. `confidence` must be in 0-1 (`InvalidConfidence`). `subject_aliases` provides manual canonicalization — aliases rewrite existing claims atomically, invalidate cached views, and **mark dependent concepts stale**.
- **Claim conditions** (`claim_conditions`, WS-D) — a claim→claim link describing WHEN the target claim applies. `kind ∈ {sample, method, scope, limitation, assumption}`. `explicit=True` means stated verbatim; `explicit=False` means LLM-inferred. Never silently flip inferred to explicit — this is the honesty contract. `conditions_overlap(a, b)` (Jaccard) feeds contradiction disposition: if overlap is 0 or None, `reconcile` is downgraded to `dispute` (Invariant 3 in [contradictions.py](src/citefall/contradictions.py)).
- **Concepts** (`concepts`, WS-A) — higher-order propositions grounded by a set of supporting claims. `inference_type ∈ {summary, generalization, synthesis}`. Lifecycle: `draft → active` after an LLM validator returns `GROUNDED` against the union of supporting spans, OR `draft → attested` via `concept-attest` (agent records an `attested_by` identifier + free-text `attestation_rationale` — the P1.2 escape hatch for fully-agent-mode runs); `active → stale` when `concept-validate` returns an explicit `UNGROUNDED` (`Store.record_ungrounded_concept`: cascade plus a `review_queue` item, reason `ungrounded`, in one transaction; an `attested` concept is queued but stays `attested`; `PARTIAL` or an unreadable reply does neither); `active → stale` / `attested → stale` when any support claim is superseded/retracted/alias-rewritten (via `mark_concepts_stale_for_claims`); `stale → new concept` via `concept-rebuild`, which always creates a new row and supersedes the old (concepts are never mutated in place). v1 constraint: concepts cannot support other concepts — supports must be claims. `contradiction-dispose --rationale-concept` accepts both `active` and `attested`; `draft` concepts cannot be cited (the `concept-add` response surfaces a `"note"` when status stays at `draft` to make this explicit).
- **Contradictions** (`contradictions` + `contradiction_rules`) — first-class nodes with:
  - `kind`: `numeric | categorical | negation | temporal | normative | unknown` (typed pre-filter classifier in `classify_pair`; `_NEGATION_PAIRS` are compared after normalization, and are the only pairs that conflict with identical objects).
  - `disposition`: `supersede | coexist | distinguish | reconcile | replicate | dispute | retracted | gap | unresolved` — the explicit vocabulary for resolution. Rules:
    - `coexist | distinguish | reconcile` require a `rule` string (and optionally `applies_when` JSON predicate and a `rationale_concept_id` pointing to an `active` or `attested` concept).
    - `supersede | retracted` require `keep`/`drop` claim IDs.
    - Re-disposing replaces the whole `contradiction_rules` row (deletes it when the new disposition has no rule); a reopen keeps it as the record of what was reopened.
    - `replicate` bumps both claims' confidence by +0.05 (capped at 1.0).
  - `candidate_disposition` + `overlap_score` are written by the detector and preserved as the LLM's recommendation separate from the human/agent decision.
  - `cross_subject` + `relation_kind` + `justification` (P1.6) carry the same-subject-check escape valve. Set by `contradiction-add --cross-subject --relation-kind X --justification Y` where `X ∈ {regime-supersedes, rule-limits-rule, doctrinal-cross-ref}`. Cross-subject rows are surfaced distinctly in `contradiction-list` (via `--cross-subject-filter`) and in `contradiction-get`.
  - `list_contradictions_full` LEFT JOINs with `contradiction_rules` for the combined view.
- **Views** (`view_cache`) — generated prose answers keyed by `sha256(question || json(context, sort_keys=True))`. Both `claim_ids` and `concept_ids` are stored. Invalidation is automatic in all the places that mutate the claim/concept graph (`supersede_claim`, `retract_source`, `add_alias`, `contradiction` dispose side-effects, `update_concept_status` to `superseded|invalidated`, `remove_source`) and the contradiction graph (every `add_contradiction*`, `update_contradiction_disposition`, the cascade's reopen, legacy `contradiction-resolve`: `_invalidate_cache_for_contradiction_tx` drops views citing either side). A legacy `contradiction-resolve --keep` without `--drop` counts as settled: its losing claim stays active but is excluded from expansion and counter-evidence. `Store.add_claim` leaves cached views alone (a new claim takes no support away from them); `claim-add` and `ingest` clear the cache because `ask`'s answers may now be incomplete. `Store.cache_view` indexes every ID cited in the text, declared or not. Cache helpers: `_invalidate_cache_for_claims` and `_invalidate_cache_for_concepts` in [db.py](src/citefall/db.py).

### The grounding invariant
A claim that cannot be located as a verbatim substring of its source is refused at write time:
- [db.py:Store.add_claim](src/citefall/db.py) raises `InvalidSpan` for offsets that select no text (`str.find`'s -1 included) and `SourceNotFound` for an unknown source, whoever the caller is. A retracted source raises `SourceRetracted`. `check_invariants` reports such claims in older stores (`claim_span_not_in_source`) and never repairs them.
- [ingest.py:_locate_span](src/citefall/ingest.py) drops ungrounded claims from LLM extraction. A whitespace-tolerant fallback recovers legitimate spans where the LLM collapsed whitespace, but never paraphrases. `_locate_joined_quote` handles a quote that joins a list's introduction, or the start of a sentence, to a later fragment: the span is one contiguous stretch that keeps what the quote skipped (from the first piece to the last in a sentence, from the start of the item in a list), so that a hidden "not" reaches the fidelity checker. Every piece must be verbatim and in order in one `Passage` statement, and the introduction quoted whole.
- [agent_cli.py:cmd_claim_add](src/citefall/agent_cli.py) uses `content.find(span)` — there is no fuzzy match at the agent boundary. If your agent-composed span doesn't appear verbatim in the source, the write fails.

Concepts have a looser analog: the validator prompt requires every factual element of a concept's statement to be supported by the *union* of its support spans, returning `GROUNDED | PARTIAL | UNGROUNDED`. Only `GROUNDED` promotes a concept from `draft` to `active`.

### Claim fidelity and the layered verifier (Phase 2)
- Every claim stores an optional `proposition` (the claim as one sentence; the triple is its index) and a context window (`context_start`/`context_end`: enclosing sentence ± one, never across a paragraph break, ≤ 600 chars) computed at write time by `fidelity.context_window`.
- `fidelity.passage` (`Store.get_passage`) derives, at read time and from source text only, what a span must be read with: `headings` (document title line, Markdown headings, `#` or underlined), `lead_in` (the line introducing the list the span is an item of), `sentence` (the enclosing sentence or list item, never the other items), `window` (the stored one). `Passage.context` is all of it, for the fidelity checker only: its flags are reviews, so whole headings are tolerated there. `Passage.statement` is lead-in + sentence. **No verifier is ever shown the text of a heading**, not even with a rule: models took amounts, dates and conditions in it for evidence. `statement`, `text` and `around` leave headings out, also one with no blank line below it or one that introduces a list. Prompts and the entailer get labels instead, computed where the prompt is built (`where_block`, `co_cited_text`; [labels.py](src/citefall/labels.py)): a kind of division or version plus its identifier ("article 577", "version 2 (v2)"), only when a heading opens with it (a code's name may follow: "Art. 577 c.p. - ..."). The layered verifier takes the headings only to say why it can't decide: a value they alone state is UNCERTAIN ("only a heading states: 2022"), without an LLM call; one found nowhere is UNSUPPORTED. Topics, document names, years, dates and quantities are never labels; in doubt there is no label, since a correct sentence flagged costs less than a wrong one accepted. Any prompt with a label, a co-cited claim's included, carries `verifier.LABELS_RULE`: it says where the text is, and where the text speaks of another place the text wins. Nothing of it is stored, so changing it needs no migration.
- `Store.add_claim` runs `fidelity.check_fidelity` on the claim's proposition, else predicate + object (the subject is an index label, so it isn't checked), against span + `Passage.context`: numbers, dates, units, negation (added or dropped) and entities must appear there. A number keeps its sign and currency symbol; the opposite sign gives a `number` issue with `direction: "sign"`. Issues queue the claim in `review_queue` (reason `fidelity`) in the same transaction. **Flags never refuse a write** — the verbatim-span check stays the only hard gate.
- Numbers in words (Italian, English) are read by [numwords.py](src/citefall/numwords.py): 24 is "ventiquattro", not "ventitré". In the source, words that usually aren't numbers ("una", "one", "sei", "due") count only with a unit, in a range, or before the noun the claim counts, and ordinals only with the same noun ("comma 2" / "secondo comma"), never for a quantity ("2 giorni"); "thirty-second" is both 30 seconds and the 32nd. In the claim, an ordinal is never checked, and a small number without a unit gives `direction: "word"`, since it can be the writer's own count.
- A negation in the span's sentence but outside the span (`Passage.outside_span`, `_negation_around`) gives a `dropped` issue only when the claim repeats the word it denies: most negations around a quote concern something else. Only claims get this check; the layered verifier and `view-cache` don't pass `around`.
- The "No," that answers a question (`_without_answer_no`) isn't an added negation when what follows it denies something in its main clause (`_denies`): "No, betrayal is not a mitigating factor". Before an affirmation it still counts, so `--verifier layered` and `view-cache` reject "No, the limit is 5" even when the source says the limit is 5: the question isn't known to the checker, and "No" may be the wrong answer. When in doubt it counts. A restatement of the span with "No," in front isn't SUPPORTED without an LLM.
- A negation in a list's lead-in gives a `dropped` issue in two cases. `_negation_of_list`: it belongs to the clause the list completes, so it denies every item whatever words the claim uses ("Non sono punibili:"). Otherwise, in a clause that ends before the list ("quando non ne sono elementi costitutivi, ..."), an exception or a limit, `_negation_around` applies: only if the claim repeats the word it denies. Clauses are told apart by function words, a comma and a short list of verbs; when in doubt the negation counts, since a needless review costs less than a missed one.
- `fidelity._sentence` finds a `Passage`'s sentence at read time. A full stop doesn't end it before a lower-case word, unless the text doesn't use capitals or an opening mark comes first, nor after an abbreviation that announces what follows (`_BEFORE_ANYTHING`: "Dr.", "sez."; `_BEFORE_NUMBER`: "art. 62"; "D.L. 93/2013"). Before a capital, one that can be a last word ("c.p.", "etc.", "Inc.") does end it. When in doubt the sentence ends, since a neighbouring one can hide a wrong number or a missing negation. The stored context window is separate and still breaks at every full stop: `_context_window_v2` and `_SENTENCE_BREAK` are frozen with schema migration 2.
- Entities are the claim's capitalized words. One that opens a sentence is skipped only if it can't be a name there (`_only_opens_sentence`): a function word (`_FUNCTION_WORDS`, without those that are also names: "Will", "Dalla"), an Italian verb ending no name has (`_VERB_ENDING`), or a word followed by an article ("Raises the fee"). Position alone is never enough ("Anthropic raised the fee"). Two signals were measured and rejected: "in lower case elsewhere in the source" lost names that are also common words ("Case", "Norma"), and "another inflection is in the evidence" gained almost nothing. When in doubt it flags.
- `review_queue` rows target exactly one claim/contradiction/concept (FK `ON DELETE CASCADE`) or alias (`alias_from`, with the merge's `canonical_to` recorded in `details`; overwriting or undoing the alias closes its reviews as `obsolete`, and `check_invariants` reports `open_review_without_target` otherwise). At most one open row per (target, reason) (unique partial index). Re-enqueueing a finding identical to an accepted/rejected one returns that decision instead of re-queuing. `resolve_review` only records `accepted | rejected`; don't make it mutate the target.
- `verifier.LayeredVerifier`: deterministic (verbatim restatement of the *whole* span ⇒ SUPPORTED, never a fragment; added number/date/unit/negation ⇒ UNSUPPORTED; entity flags, dropped negations, opposite signs and small numbers in words are only hints; list markers (`list_marker`, the one definition, shared with `_split_answer`) are left out of the check of facts, but not of the restatement check) → optional entailer → LLM (`SUPPORTED | UNSUPPORTED | UNCERTAIN`; a failed or off-vocabulary call is UNCERTAIN, never UNSUPPORTED). In `ask` it maps SUPPORTED→GROUNDED, UNSUPPORTED→UNGROUNDED, UNCERTAIN→UNCERTAIN (ranked between PARTIAL and UNGROUNDED); a multi-citation sentence is checked against each cited span plus the other cited spans; a list item is checked together with its `introduction`, whose numbers and negations are only hints there, because they may be about other items (the check of the introduction itself, `introduces_list=True`, rejects those no item's source has); a layered `ask` bypasses the view cache. `verifier.baseline_verdict` wraps `query._verify_span` — the exact check ask uses by default — so the eval compares like with like.

- **Agent-written views** ([views.py](src/citefall/views.py)): `view-cache` runs every sentence through the layered verifier without its LLM layer. UNSUPPORTED sentences are refused unless `--allow-flagged` *and* `--attested-by`; UNCERTAIN or uncited ones leave the view `unverified` unless `--attested-by` vouches for them. The per-sentence result is stored in `view_cache.verification` (`supported | attested | unverified | flagged`), so an attestation never reads as a check that passed and a gap is always labelled (`view-get` adds a `note`). An unverified view never replaces a checked or attested one (`view_already_checked`). Cited IDs come from the text (plus `--claim-ids`), and concepts must be `active` or `attested`. `ask` only serves views with `method: "ask"`: it regenerates over agent-written ones and over views cached before the column existed.

### The query pipeline ([src/citefall/query.py](src/citefall/query.py))
The pipeline is always `SYNTHESIZE_V2` — v1 prompts are kept in the file for reference only.

1. **Cache check** — hash is `sha256(question.lower().strip() || json(context, sort_keys=True))`. Hit returns immediately, including both `claim_ids` and `concept_ids`; a cached view citing something no longer citable is regenerated instead.
2. **Retrieve claims** — keywords come from [keywords.py](src/citefall/keywords.py) (`extract_keywords`, `is_searchable`, `match_sql`: the one definition of a search term, shared by claim, concept and `compose` search; Unicode words, numbers of any length, English + Italian stopwords). Each term also matches, as whole words, its other forms (`Store.search_forms`): the canonical one subjects are stored in ("batteries" finds "battery") and the plurals of that (`Normalizer.plurals`), since objects and concept statements are stored as written. FTS scores all forms of a term as one word (`Store._bm25_by_term`; FTS5's own `bm25()` would count them as separate terms), and exactly as `bm25()` does when only one form occurs. `Retriever.search(keywords, limit)` from [retrieval.py](src/citefall/retrieval.py). `HybridRetriever` fuses retrievers by RRF (`ALEPH_RETRIEVER=hybrid` = lexical + embeddings). Defaults to `FTSRetriever` (SQLite FTS5 + BM25) when the store has `claims_fts` available, else `KeywordRetriever` (LIKE-based scoring), fused with `HeadingRetriever`: claims under a title or heading that has the search terms, since a text often names its topic only there. Plug in a different backend by passing an explicit `retriever=` — the rest of the pipeline is agnostic.
3. **Context filter** — `_filter_claims_by_context` drops retracted (unless `include_retracted`) and filters by jurisdiction/date/domain using `source_metadata`. Drops are logged.
3b. **Expand** (`_expand_evidence`, on unless `expand=False`) — add up to `retrieve_k // 2` claims that conflict with or are conditions of retrieved claims, context-filtered, each with an "included because" note; the claims block also lists each claim's conditions.
4. **Retrieve concepts** — keyword match on `subject` OR `statement`, filtered to `active` and `attested` (labelled as such in the prompt), ordered by confidence then by validation or attestation time. Default cap is `max(5, retrieve_k // 3)`.
5. **Disposition grouping** — `_group_by_disposition` looks up every contradiction touching the claim set (open ones as `unresolved`; legacy `contradiction-resolve` rows are settled and skipped) and bundles them into `replications | reconciled | coexisting | distinguished | disputed | gaps | unresolved` (unresolved only when both sides are in the set; the prompt says to present both and call the conflict unresolved). This block is shown to the synthesizer so it can present conflicts honestly instead of picking a side.
6. **Synthesize** — `SYNTHESIZE_V2_SYSTEM` + template. Each factual sentence ends with `[claim:ID]` and/or `[concept:ID]` citations. The answer is in the question's language. The prompt has per-disposition handling instructions (e.g. `replicate` ⇒ one sentence citing all member IDs; `gap` ⇒ use the exact "Flagged for expert review" phrasing).
7. **Verify** — per-sentence, per-reference. Citation tokens are defined once, in [citations.py](src/citefall/citations.py); mixed and repeated kinds (`[claim:7,concept:3]`) count. `_split_sentences` (shared with `views.split_view`) moves citations written after the full stop back to the sentence they follow. `_split_answer` (ask only) makes each list item a sentence of its own, shown with the line introducing the list under `verifier.LIST_ITEM_RULE`: what the introduction says holds for each item must be supported for that item, but topics that only other items deal with aren't held against it. An introduction with citations is a sentence like any other, and what it cites counts as evidence for the items. One without is checked once (`_check_introduction`, `VERIFY_INTRODUCTION_SYSTEM`) against all that its items cite, minus what is UNCITABLE; with no evidence left it is UNGROUNDED without an LLM call. The lines above a nested one are not shown in its check, only with the items: shown there, their other topics were held against it. It is reported as a `Citation` with `is_introduction`, and named in words in the footer, since it has no citation token. Text above a title that opens a list (`_TITLE`: a Markdown heading or a line wholly in bold) is an introduction of all the titled lists that follow (`above_titles`), not only of the first; the items are read after it only if it ends with a colon, since a full sentence there is checked on its own. When a list has a single cited sentence, the introduction is joined to it instead: same evidence, no extra call. An uncited item is joined to a cited one (the next, or the previous at the end of its list) with the introductions that one isn't under (`_join_parts`): no text of a list with a citation may go unchecked. A list without any is uncited prose, which `ask` doesn't check. `[claim:ID]` goes through `VERIFY_SYSTEM` against the claim's span, when that is a whole statement cited alone and without a label. Otherwise it goes through `VERIFY_WITH_CONTEXT_SYSTEM`, which adds the statement the span is part of (`Passage.statement`: list lead-in and enclosing sentence) and the other cited claims' statements, and still requires the span itself to support part of the sentence. The labels of the span and of each co-cited claim (`labels.labels`, never the headings) are given too, and with a label of its own the span also comes with the sentences around it (`Passage.around`, not for list items) to check the label against: see `LABELS_RULE`; `[concept:ID]` goes through `VERIFY_CONCEPT_SYSTEM` against the *union* of the concept's support spans. Verdicts are `GROUNDED | PARTIAL | UNGROUNDED | ERROR | UNCITABLE` (ERROR is a verifier-itself failure, distinct from UNGROUNDED). A ref in `Store.uncitable_refs` (the one definition of what a view may cite, shared with `check_view_refs`: active claims, `active`/`attested` concepts) is UNCITABLE without an LLM call, ranks worst, and lends no evidence to co-cited claims; `--no-verify` still reports these, and then `citations` lists only the sentences containing one. Under `include_retracted` a retracted claim is verified as usual and keeps its verdict, but the answer ends with a "**Retracted claims cited**" note and `retracted_claim_ids_used` lists it. A citable claim or concept that wasn't shown to the synthesizer (not retrieved, or outside the context) is verified like any other and may be cached, but the answer ends with a "**Cited but not shown to the model**" note and `claim_ids_not_shown` / `concept_ids_not_shown` lists it. On a cache hit the claims are `claim_ids` minus `considered_claim_ids`; the concepts are read from the view's `verification`. The rationale concept of a shown `reconcile` counts as shown, since the prompt asks to cite it. Worst verdict wins at the sentence level; `_annotate_answer` lists every non-GROUNDED ref individually in the "**Verifier flags**" footer.
8. **Cache** — write `{claim_ids, concept_ids}`: every ID the prose cites, shown to the synthesizer or not. If a cited ID doesn't exist or isn't citable (`include_retracted` makes no exception), the view is not cached (`view_not_cached` in the log) and any older view under the key is dropped, plus `considered_claim_ids` (everything shown; not an invalidation index — filtered to active claims on read). Only default views (verified with the LLM verifier, expansion on) are cached, and never one with an `ERROR` verdict. Adding, disposing, reopening or resolving a contradiction invalidates views citing either side (`_invalidate_cache_for_contradiction_tx`).
9. **Read-time extras** — `claim_ids_unused` and `counter_evidence(store, cited)` are computed on every read, fresh or cached, so they never go stale in cached prose.

### Errors ([src/citefall/errors.py](src/citefall/errors.py))
Typed errors derive from `CitefallError`, with a stable `code` (the one the CLI envelope emits) and details as attributes. Those that replaced a bare `ValueError` still subclass it. `main` turns any `CitefallError` a command doesn't handle into the JSON envelope (or a stderr message, exit 2, in API mode). Use them in new library code instead of encoding IDs in a message; some older paths (e.g. `contradictions.dispose`) still raise plain `ValueError`.

### LLM adapter boundary ([src/citefall/llm.py](src/citefall/llm.py))
`LLM.complete` and `LLM.complete_json` are the only two methods any other module calls. `complete_json` strips ```json fences and retries once with a "re-emit as strict JSON" nudge on parse failure. `LLM` (Anthropic) and `GeminiLLM` (OpenAI-compatible endpoint, stdlib only) share retries and JSON handling in `_Adapter`; `make_llm(model)` picks one by model name, and callers use it rather than a class. Gemini counts thinking in `max_tokens`, so its adapter adds `THINKING_TOKENS` to the caller's limit. To add a provider, change this file only — nothing else imports an SDK. `anthropic` is an optional extra, imported only when `LLM()` is constructed; the rest of aleph has no dependencies, and `import citefall` must stay free of side effects (no log handlers, no SDK import).

### Subject normalization ([src/citefall/normalization.py](src/citefall/normalization.py))
Deterministic and locale-aware. The `Normalizer` protocol exposes `normalize(s: str) -> str`, which decides how subjects are stored, and `plurals(s: str) -> list[str]`, used only to widen a search (it may propose non-words, never use it to store anything); two implementations ship:

- **`EnglishNormalizer`** (locale `en`, default): lowercase → collapse whitespace → strip non-`\w\s-` → singularize the last word with simple rules (`-ies → -y`, `-sses → -ss`, trailing `-s` unless `-ss`/`-us`).
- **`ItalianNormalizer`** (locale `it`, P1.3): adds Italian suffix rules (`-zioni → -zione`, `-nti → -nte`, `-nze → -nza`, `-che → -ca`, fallback `-i → -o`); preserves invariants ending in a stressed vowel (`-ità`, `-tù`, …). Apostrophes separate words and a leading elided article is dropped (`l'omicidio` → `omicidio`). `Store.normalize_subject` keeps the older glued form (`lomicidio`) in a store that already uses it, until it is aliased.

Every `add_claim` and both sides of `resolve_subject` dispatch through `Store.normalize_subject`, which calls the store's configured normalizer. Pass `--locale it` the first time you open a store (or `config-set locale it` later) to switch. Existing aliases were normalized under the old locale's rules, so switching mid-corpus is a deliberate migration — `Store.__init__` refuses to switch implicitly.

### Retrieval pluggability ([src/citefall/retrieval.py](src/citefall/retrieval.py))
`query.query()` calls the `Retriever` protocol, not `Store.search_claims` directly. These implementations ship: `KeywordRetriever` (LIKE), `HeadingRetriever` (titles and headings, read from the sources at search time), `FTSRetriever` (FTS5 + BM25), `EmbeddingRetriever` (sentence-transformers + cached `claim_embeddings` table; optional dep). `default_retriever(store)` honours `ALEPH_RETRIEVER=keyword|fts|embedding|hybrid` and otherwise fuses FTS (when available, else LIKE) with headings by RRF. Plug in a new backend by implementing the single-method protocol and passing `retriever=` to `query()` — the rest of the pipeline is agnostic.

### Storage layout
`Store` is the only class that knows SQLite ([src/citefall/db.py](src/citefall/db.py)). The `SCHEMA` constant is applied with `CREATE TABLE IF NOT EXISTS`, plus `_run_alters` for idempotent column additions (each `ALTER` swallows SQLite's "duplicate column" error). `_init_fts` sets up the `claims_fts` virtual table, triggers, and a backfill; if FTS5 isn't available (ancient/stripped SQLite build) the store silently falls back to LIKE search. `PRAGMA foreign_keys = ON`, `journal_mode = WAL`, `busy_timeout = 5000` — the minimum viable multi-writer story for SQLite.

Tables:
- `sources`, `claims`, `subject_aliases`, `contradictions`, `view_cache` — the original core.
- `concepts`, `concept_supports` — WS-A.
- `claim_conditions` — WS-D.
- `source_metadata` — WS-C.
- `contradiction_rules` — WS-B (rule + applies_when + rationale_concept_id).
- `claims_fts` — FTS5 virtual table with triggers mirroring INSERT/DELETE/UPDATE on `claims`. `_init_fts` rebuilds it when its docsize count differs from `claims` (stores created before FTS).
- `review_queue` — Phase 2 (schema migration 2).
- `ingest_pending` — chunks an ingest still has to extract, with the conditions pre-pass result.

Schema version 3 deletes rules left by an earlier disposition. Schema version 2 (`MIGRATIONS` in db.py; each migration runs inside an explicit `BEGIN`, since sqlite3 would otherwise autocommit DDL) adds `claims.{proposition, context_start, context_end}` (context backfilled with the frozen `fidelity._context_window_v2` — never edit it; change `context_window` instead — proposition left NULL) and `review_queue`. New stores run it too.

Additional columns added via `_run_alters`:
- `contradictions.{kind, disposition, disposition_at, candidate_disposition, overlap_score}`
- `view_cache.concept_ids` (JSON list, default `'[]'`)
- `view_cache.considered_claim_ids` (JSON list, Phase 3)
- `view_cache.verification` (JSON, nullable: how the view was checked; NULL reads as `unverified`)

### The retraction cascade
`supersede_claim` raises `SupersedeRefused` unless the successor is another, active claim and the old claim isn't retracted: the cascade would undo anything else.

Every path that takes claims out of the active set (`supersede_claim`, `retract_source`, `remove_source`, the `retracted` disposition) calls `Store._on_claims_deactivated_tx`, which:
1. drops cached views citing the claims;
2. marks dependent concepts stale, which also drops views citing those concepts and reopens contradictions using them as rationale;
3. revives claims whose supersession chain no longer ends in an active claim (`_revive_orphaned_supersessions_tx`);
4. reopens resolved contradictions whose resolution rested on the claims.

A reopen sets `disposition='unresolved'`, records `reopened_from` and `reopened_cause`, and reverts replicate confidence bumps (stored per claim in `confidence_delta_a` and `confidence_delta_b`). For keep/drop resolutions, only the kept claim (`resolved_to`) leaving triggers a reopen. `check_invariants` in `db.py` checks exactly the states this cascade rules out; keep the two in step, and extend `tests/test_invariants.py` when adding a mutation.

Alias merges are logged in `alias_events` and `alias_rewrites` (one row per claim the merge covers: rewritten by it, or added later under a subject that resolves through it, one row per alias in the chain), so `undo_alias` and `--force` can move them. When either takes a claim off a chain, `_unlog_alias_claims_tx` deletes its rows for the live merges it no longer resolves through; rows of undone events stay as history. The invariant: a claim's subject is always what the subject it was written under resolves to (tests/test_invariants.py). Concepts keep the subject they were written under; `Store.list_concepts` and `report` resolve it when reading.

## When modifying this codebase
- **Changing retrieval**: prefer a new `Retriever` subclass in [retrieval.py](src/citefall/retrieval.py) and a `default_retriever` tweak. `Store.search_claims` and `Store.search_claims_fts` are the existing backends; don't push ranking decisions into `query()`.
- **Changing the LLM provider**: change `src/citefall/llm.py` only (an `_Adapter` subclass, and its models in `make_llm` and `missing_api_key`). Preserve `complete`/`complete_json`.
- **Changing the storage backend** (e.g. Postgres): the target is `Store`; the schema ports over. Keep `clear_cache` / cascade semantics and the two `_invalidate_cache_for_*` helpers intact.
- **Adding an agent command**: add the handler to [agent_cli.py](src/citefall/agent_cli.py), register it inside `register_agent_commands` (it returns the set of registered command names, so the dispatcher in [cli.py](src/citefall/cli.py) picks it up without a hand-maintained list). Agent commands take `(args, store)`; API-mode ones take `(args)`. If the new command needs an LLM, add its name to the `LLM_COMMANDS` set at [cli.py:20](src/citefall/cli.py#L20).
- **Any mutation that could make a cached view stale** must invalidate in the same transaction. For claims leaving the active set, call `self._on_claims_deactivated_tx(cx, claim_ids, cause=...)`. For other claim mutations (e.g. subject rewrites), use `_invalidate_cache_for_claims(cx, claim_ids, cause=...)` and `_mark_concepts_stale_for_claims_tx(cx, claim_ids, cause=...)` together; for concept mutations use `_invalidate_cache_for_concepts`; for a claim's conditions or its source's metadata, `_invalidate_cache_for_claims` alone; for anything that adds a contradiction or changes its status/disposition, `_invalidate_cache_for_contradiction_tx`. The existing patterns live in `supersede_claim`, `add_alias`, `remove_source`, `retract_source`, `update_concept_status`, and `contradictions.dispose`.
- **The `--span` contract on `claim-add` is verbatim substring match**. Don't add fuzzy-match fallbacks at the agent boundary — ungrounded claims must fail loudly, not silently drift. The ingest path has a whitespace-tolerant fallback but never paraphrases.
- **Never silently flip `explicit` on a claim_condition** from False to True. Inferred conditions stay inferred until a human/agent upgrades them.
- **Never silently override a disposition**. `coexist | distinguish | reconcile` require a `rule`; `supersede | retracted` require `keep/drop`. The validators in `contradictions.dispose` are the authoritative gate.
- **Concepts are never mutated in place** once active. Use `concept-rebuild` (creates a new row and supersedes the old) or `concept-invalidate`. `update_concept_status` to `superseded | invalidated` invalidates cached views citing the concept.
