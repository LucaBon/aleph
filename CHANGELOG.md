# Changelog

## Unreleased

- `ask` now reads mixed and repeated citations (`[claim:7,concept:3]`, `[claim:1, claim:2]`). They used to go unverified, and the cached answer survived the retraction of its source. Affected cached answers are regenerated, and `invariant-check` reports them.
- An ingest whose extraction fails reports `failed` or `partial` (and exits 1) instead of `ingested`. Ingesting the file again retries only the missing chunks. A file whose extraction failed under an earlier version still reads as "already ingested": run `aleph remove` on it, then ingest it again.
- An answer whose verifier call failed is no longer cached.
- Changing a source's metadata or a claim's conditions drops the cached answers citing them.
- A retracted source takes no new claims (`source_retracted`), and `invariant-check` reports any it already has (`active_claim_in_retracted_source`).
- `claim-supersede` refuses a successor that is inactive or the claim itself, and a claim that is already retracted. It used to report success and change nothing.
- Changing a contradiction's disposition replaces its rule and rationale concept. The old ones used to stay when the new disposition had none, and could reopen it. Schema version 3 removes such leftovers when a store is opened; earlier versions then refuse to open that store.
- Search keeps accented letters ("responsabilità") and short numbers ("articolo 52"), splits words at apostrophes ("dell'ente"), and ignores common Italian function words. In keyword search a number matches whole: "52" no longer finds "1952".
- With locale `it`, "l'omicidio" and "omicidio" are the same subject. It used to become "lomicidio"; a store that already has such a subject keeps it until you run `aleph alias-add lomicidio omicidio`.
- `contradiction-dispose` refuses the same claim as `--keep` and `--drop`. `contradiction-resolve --drop` on a disputed contradiction no longer leaves it open.

## 0.1.0

First release on PyPI. The package and import name is `citefall`; the command is `aleph`.

- Claims must quote their source verbatim; anything else is refused at write time.
- Retracting a source or claim invalidates every cached answer, concept and contradiction resolution that rested on it.
- Agent mode (no API key) has no dependencies. API mode needs the `anthropic` extra.

Known limit: the verifier's accuracy has not been measured against human labels, so treat its verdicts as a triage signal.
