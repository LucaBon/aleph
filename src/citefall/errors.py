"""Typed errors. Every one has a stable ``code`` and carries its details as
attributes, so callers never parse a message.

Errors that replaced a bare ``ValueError`` still subclass it, and keep its
``"code:ids"`` text, so existing ``except ValueError`` code keeps working.
"""
from __future__ import annotations


class CitefallError(Exception):
    """Base class of the errors Aleph raises on purpose."""

    code = "error"


class SourceNotFound(CitefallError, ValueError):
    code = "source_not_found"

    def __init__(self, source_id: int):
        self.source_id = source_id
        super().__init__(f"no source with id {source_id}")


class InvalidSpan(CitefallError, ValueError):
    """The offsets don't select any text of the source."""

    code = "span_not_in_source"

    def __init__(self, source_id: int, start: int, end: int, length: int):
        self.source_id, self.start, self.end, self.length = source_id, start, end, length
        super().__init__(
            f"span [{start}:{end}] selects no text of source {source_id} "
            f"(length {length}); a claim needs a verbatim, non-blank span")


class SourceRetracted(CitefallError, ValueError):
    """A retracted source takes no new claims: they would be active."""

    code = "source_retracted"

    def __init__(self, source_id: int):
        self.source_id = source_id
        super().__init__(
            f"source {source_id} is retracted; unretract it before adding claims")


class SupersedeRefused(CitefallError, ValueError):
    """``code`` is ``claim_not_found``, ``supersede_self``,
    ``successor_inactive`` or ``superseded_claim_retracted``."""

    def __init__(self, code: str, claim_id: int, message: str):
        self.code, self.claim_id = code, claim_id
        super().__init__(f"{code}:{message}")


class DuplicateContent(CitefallError, ValueError):
    code = "duplicate_content"

    def __init__(self, existing_source_id: int):
        self.existing_source_id = existing_source_id
        super().__init__(f"{self.code}:{existing_source_id}")


class InactiveCitation(CitefallError, ValueError):
    """A view cites claims that are missing or no longer active."""

    code = "view_cites_inactive_claim"

    def __init__(self, claim_ids: list[int]):
        self.claim_ids = claim_ids
        super().__init__(f"{self.code}:" + ",".join(map(str, claim_ids)))


class UncitableConcept(CitefallError, ValueError):
    """A view cites concepts that are missing or not active/attested."""

    code = "view_cites_uncitable_concept"

    def __init__(self, concept_ids: list[int]):
        self.concept_ids = concept_ids
        super().__init__(f"{self.code}:" + ",".join(map(str, concept_ids)))


class RetractionRefused(CitefallError, ValueError):
    """``code`` is ``missing_reason``."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class SchemaVersionError(CitefallError, RuntimeError):
    """The store was written by a newer aleph than this one."""

    code = "schema_too_new"


class InvalidLocale(CitefallError, ValueError):
    """An unknown locale, or one that conflicts with the store's."""

    code = "invalid_locale"


class InvalidFixtures(CitefallError, ValueError):
    """The MockLLM fixtures file is missing or can't be read."""

    code = "invalid_fixtures"


class InvalidConfidence(CitefallError, ValueError):
    """A confidence outside 0-1 would outrank every honest one."""

    code = "invalid_confidence"

    def __init__(self, value):
        self.value = value
        super().__init__(f"confidence must be between 0 and 1, got {value!r}")


class InvalidContext(CitefallError, ValueError):
    """``code`` is ``invalid_context`` or ``invalid_context_date``."""

    def __init__(self, message: str, code: str = "invalid_context"):
        self.code = code
        super().__init__(message)


class ResolutionRefused(CitefallError, ValueError):
    """``code`` is ``contradiction_not_found``, ``contradiction_invalid`` or
    ``contradiction_member_inactive``."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class LLMRequestFailed(CitefallError, RuntimeError):
    """The LLM's API refused a request, stayed unreachable or gave no answer."""

    code = "llm_request_failed"


class MissingDependency(CitefallError, RuntimeError):
    """An optional package is needed for this feature."""

    code = "missing_dependency"
