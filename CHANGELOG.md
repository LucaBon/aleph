# Changelog

## 0.1.0

First release on PyPI. The package and import name is `citefall`; the command is `aleph`.

- Claims must quote their source verbatim; anything else is refused at write time.
- Retracting a source or claim invalidates every cached answer, concept and contradiction resolution that rested on it.
- Agent mode (no API key) has no dependencies. API mode needs the `anthropic` extra.

Known limit: the verifier's accuracy has not been measured against human labels, so treat its verdicts as a triage signal.
