# Changelog

## Unreleased

- Gemini models can be used in place of Claude (`GEMINI_API_KEY`, `--model gemini-...`), with no extra package. Library: `GeminiLLM`, `make_llm`, and `LLMRequestFailed` for a request Gemini refuses or doesn't answer.
- `ask` now reads mixed and repeated citations (`[claim:7,concept:3]`, `[claim:1, claim:2]`). They used to go unverified, and the cached answer survived the retraction of its source. Affected cached answers are regenerated, and `invariant-check` reports them.
- `ask` flags a citation of anything that can't be cited: a retracted or superseded claim, a concept that isn't `active` or `attested`, an ID that doesn't exist. The sentence gets the new verdict `UNCITABLE` in the answer's flags and in `--json`, without an LLM call. Such a sentence could read as `GROUNDED`, because the verifier only compared it with the claim's span; an unknown claim ID was `UNGROUNDED`. `--no-verify` flags them too. With `include_retracted`, retracted claims are still checked as usual, and the answer and `retracted_claim_ids_used` name them.
- `ask` says when an answer cites a claim or concept the model wasn't given, for example a claim that `--context` leaves out: a note in the answer, and `claim_ids_not_shown` and `concept_ids_not_shown` in `--json`. The verdict doesn't change. Answers already cached get the note for claims, not for concepts.
- An ingest whose extraction fails reports `failed` or `partial` (and exits 1) instead of `ingested`. Ingesting the file again retries only the missing chunks. A file whose extraction failed under an earlier version still reads as "already ingested": run `aleph remove` on it, then ingest it again.
- An answer whose verifier call failed is no longer cached.
- Changing a source's metadata or a claim's conditions drops the cached answers citing them.
- A retracted source takes no new claims (`source_retracted`), and `invariant-check` reports any it already has (`active_claim_in_retracted_source`).
- `claim-supersede` refuses a successor that is inactive or the claim itself, and a claim that is already retracted. It used to report success and change nothing.
- Changing a contradiction's disposition replaces its rule and rationale concept. The old ones used to stay when the new disposition had none, and could reopen it. Schema version 3 removes such leftovers when a store is opened; earlier versions then refuse to open that store.
- Search keeps accented letters ("responsabilità") and short numbers ("articolo 52"), splits words at apostrophes ("dell'ente"), and ignores common Italian function words. In keyword search a number matches whole: "52" no longer finds "1952".
- With locale `it`, "l'omicidio" and "omicidio" are the same subject. It used to become "lomicidio"; a store that already has such a subject keeps it until you run `aleph alias-add lomicidio omicidio`.
- `contradiction-dispose` refuses the same claim as `--keep` and `--drop`. `contradiction-resolve --drop` on a disputed contradiction no longer leaves it open.
- `contradiction-resolve --keep` refuses an inactive claim, and replaces an earlier disposition whole (rule, rationale concept and replicate bump); the response names it in `replaced_disposition`.
- A contradiction with a retracted or superseded side no longer counts as open in `contradiction-list`, `stats` and `report`, since nothing can be decided about it. It counts again if that claim comes back. `contradiction-list --all` names the inactive side in `inactive_claim_ids`.
- `contradiction-scan --since` also compares new claims with old ones. `contradiction-scan` and `lint` report the pairs whose LLM call failed (`pairs_failed`, `errors`).
- Opposite predicates such as "causes" / "prevents" are recognized, also when both claims have the same object.
- `ask` and `compose` keep searching when `--context` rejects the best-ranked claims. They used to filter only the first `-k`, and could find nothing.
- `ask` uses attested concepts, not just active ones; `ask --json` reports `concept_ids_used`. Linked replications (1-2-3 and 3-4) are one group. Answers already cached stay as they are: run `aleph clear-cache` to regenerate them.
- A singular search term also finds its plural, in subjects, predicates, objects and concepts ("battery" finds "batteries", "circostanza" finds "circostanze"), except irregular ones ("men", "uomini"). A plural finds the singular when the store's locale rules reduce it to that ("batteries", "aggravanti", but not "searches", "leggi" or "norme"). Full-text ranking counts the forms of a word as one word.
- `ingest` no longer stores a claim twice when it falls in the overlap between two chunks. Duplicates already stored remain.
- `source-add` returns the id (and path) of the source that has the same content. It used to return another version of the file, or null.
- `alias-undo` also restores claims added after the merge, and `alias-add --force` moves the claims already merged. Neither covers claims added through an alias under an earlier version: which subject they were written under was not recorded. `concept-list --subject` finds concepts written under an aliased subject.
- Undoing or overwriting linked aliases no longer leaves a claim under the wrong subject: `alias-undo` and `alias-add --force` could move a claim that had stopped resolving through that alias. Chains of more than 10 aliases are followed to the end, and can no longer be closed into a cycle. A store in which linked aliases were already undone or overwritten may keep leftover records, which can still misplace a claim on a later undo; claims already misplaced stay where they are.
- A confidence outside 0-1 is refused (`invalid_confidence`); `ingest` drops and reports such a claim. Values already stored are not changed.
- The fidelity checker tells 5 from -5 and $5 from €5. A wrong sign flags a claim for review, but doesn't by itself reject a sentence ("fell 5%" is a fair reading of "-5%"). Run `aleph claim-fidelity-check --all --enqueue` to check existing claims.
- `ingest` reports the cost of the current Fable, Opus and Sonnet models, which was `null`, and uses each model's own cache-read price.
- Chains of more than 10 predicate aliases are followed to the end, also by the check that refuses an alias closing a cycle. In an existing store they resolve correctly at once, but claims already left under a predicate partway along the chain keep it, and a cycle already closed stays until you remove one of its aliases with `aleph predicate-alias-remove`.
- A `*` predicate alias takes each domain's own aliases into account. It is refused if it closes a cycle inside a domain (`cycle_domain` names it), and it rewrites a claim to what the predicate resolves to in the claim's domain. `predicate-alias-remove` refuses to remove a domain alias when falling back to the `*` one would close a cycle. Claims an earlier version rewrote without regard to their domain, and cycles it let through, stay as they are.
- `concept-add` without an API key no longer leaves a draft behind.
- An `active` concept that `concept-validate` finds `UNGROUNDED` goes `stale` and is queued for review (reason `ungrounded`): views citing it are dropped and contradictions it justified reopen. It used to stay citable. An `attested` one is queued too, but stays citable: only a reviewer can overrule the attestation. `PARTIAL` and unreadable replies do neither. Concepts already marked `UNGROUNDED` stay `active` until validated again.
- Invalid input gives an error instead of a crash: `--context` that isn't an object or has mistyped values, claim ids that aren't numbers, a support listed twice, a conflicting `--locale` on `stats` and other API-mode commands, missing or malformed LLM fixtures. `counter-evidence --context` takes ISO dates. Mistyped source metadata, which `source-authority-set` stores with a warning, no longer breaks `compose`.

## 0.1.0

First release on PyPI. The package and import name is `citefall`; the command is `aleph`.

- Claims must quote their source verbatim; anything else is refused at write time.
- Retracting a source or claim invalidates every cached answer, concept and contradiction resolution that rested on it.
- Agent mode (no API key) has no dependencies. API mode needs the `anthropic` extra.

Known limit: the verifier's accuracy has not been measured against human labels, so treat its verdicts as a triage signal.
