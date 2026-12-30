"""Thin LLM adapters: Anthropic by default, Gemini for ``gemini-*`` models.

The interface is just two functions: `complete` (prose) and `complete_json` (structured).
If you want OpenAI or a local model, change this file only: callers get their
adapter from :func:`make_llm`.

A deterministic :class:`MockLLM` adapter (P2.1) is also provided here for
tests and offline CI. It reads a fixtures file mapping
``(system_prompt_hash, user_prompt_hash)`` to a canned response, so the
full pipeline (ingest, ask, verifier, contradiction-scan,
concept-validate, …) can exercise its golden paths without a live API
key.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from .errors import InvalidFixtures, LLMRequestFailed, MissingDependency
from .log import log


DEFAULT_MODEL = "claude-opus-4-7"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def default_model() -> str:
    """``$ALEPH_MODEL``, else :data:`DEFAULT_MODEL`, or
    :data:`DEFAULT_GEMINI_MODEL` when only Gemini's key is set. Read when
    asked, so that importing aleph doesn't freeze the environment."""
    if os.environ.get("ALEPH_MODEL"):
        return os.environ["ALEPH_MODEL"]
    if os.environ.get("GEMINI_API_KEY") and not os.environ.get("ANTHROPIC_API_KEY"):
        return DEFAULT_GEMINI_MODEL
    return DEFAULT_MODEL


def _is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


def missing_api_key(model: Optional[str] = None) -> Optional[str]:
    """What to tell the user if the key ``model`` needs isn't set, else None."""
    if _is_gemini(model or default_model()):
        return None if os.environ.get("GEMINI_API_KEY") else "GEMINI_API_KEY not set"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return None
    return "ANTHROPIC_API_KEY not set (or set GEMINI_API_KEY and use a gemini-* model)"


def make_llm(model: Optional[str] = None) -> "LLM | GeminiLLM":
    """The adapter for ``model`` (default: :func:`default_model`)."""
    model = model or default_model()
    return GeminiLLM(model=model) if _is_gemini(model) else LLM(model=model)


# First-party API list prices, USD per million tokens: (input, output).
# Cache writes (5-minute TTL) bill at 1.25x input; for cache reads see below.
# From https://platform.claude.com/docs/en/about-claude/pricing on 2026-12-28;
# re-check before quoting costs. A model missing here reports cost as unknown
# (None) rather than a guess. claude-haiku-5-5 is left out on purpose: its
# price depends on each prompt's length, which Usage doesn't keep.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-6": (4.0, 20.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-6": (2.0, 10.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    # https://ai.google.dev/gemini-api/docs/pricing, paid tier, 2026-12-28.
    # Output includes thinking tokens. gemini-3.6-flash and 3.8-flash are left
    # out: their price doubles on 2027-01-01.
    "gemini-3.5-flash-lite": (0.3, 2.5),
}

# Price of a cache read, as a multiple of the input price.
CACHE_READ_MULTIPLIER = 0.1
CACHE_READ_MULTIPLIERS: dict[str, float] = {
    "claude-fable-5-2": 0.025,
    "claude-fable-5-1": 0.025,
    "claude-opus-5-6": 0.05,
    "claude-opus-5-5": 0.05,
    "claude-sonnet-5-6": 0.05,
    "claude-sonnet-5-5": 0.05,
}


@dataclass
class Usage:
    """Token usage accumulated over an adapter's calls."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    def add(self, **tokens) -> None:
        self.calls += 1
        for k, v in tokens.items():
            setattr(self, k, getattr(self, k) + int(v or 0))

    def minus(self, earlier: "Usage") -> "Usage":
        return Usage(**{k: v - getattr(earlier, k) for k, v in asdict(self).items()})

    def copy(self) -> "Usage":
        return Usage(**asdict(self))

    def to_dict(self) -> dict:
        return asdict(self)


def cost_usd(model: str, usage: Usage) -> Optional[float]:
    """List-price cost of ``usage`` on ``model``, or None if the model's price
    is unknown."""
    price = PRICES_PER_MTOK.get(model)
    if price is None:
        return None
    inp, out = price
    cache_read = CACHE_READ_MULTIPLIERS.get(model, CACHE_READ_MULTIPLIER)
    return (
        usage.input_tokens * inp
        + usage.cache_creation_input_tokens * inp * 1.25
        + usage.cache_read_input_tokens * inp * cache_read
        + usage.output_tokens * out
    ) / 1_000_000


class _Adapter:
    """What the adapters share: retries, usage, and JSON on top of ``complete``.

    A subclass sets ``_retryable``, the exceptions worth another attempt."""

    _retryable: tuple = ()

    def __init__(self, model: str, max_attempts: Optional[int], backoff_base: Optional[float]):
        self.model = model
        if max_attempts is None:
            max_attempts = int(os.environ.get("ALEPH_LLM_MAX_ATTEMPTS", "3"))
        if backoff_base is None:
            backoff_base = float(os.environ.get("ALEPH_LLM_BACKOFF_BASE", "0.5"))
        self.max_attempts = max(1, max_attempts)
        self.backoff_base = backoff_base
        self.usage = Usage()

    def _with_retries(self, call):
        """``call()``, retried with exponential backoff on ``_retryable``.
        Other errors (4xx, validation) bubble up immediately."""
        for attempt in range(self.max_attempts):
            try:
                return call()
            except self._retryable as e:
                if attempt == self.max_attempts - 1 or getattr(e, "give_up", False):
                    log(
                        "llm_retry_exhausted",
                        level="error",
                        attempts=attempt + 1,
                        error=type(e).__name__,
                    )
                    raise
                delay = self.backoff_base * (2 ** attempt) + random.uniform(0, 0.25)
                # The API may say when to come back; retrying sooner is wasted.
                delay = max(delay, getattr(e, "retry_after", None) or 0)
                log(
                    "llm_retry",
                    level="warning",
                    attempt=attempt + 1,
                    max_attempts=self.max_attempts,
                    error=type(e).__name__,
                    delay_s=round(delay, 3),
                )
                time.sleep(delay)

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> str:
        raise NotImplementedError

    def complete_json(self, system: str, user: str, max_tokens: int = 4096) -> list | dict:
        """Ask for JSON; strip fences; parse. Retries once on parse failure."""
        raw = self.complete(system + "\n\nReturn ONLY valid JSON. No prose, no markdown fences.",
                            user, max_tokens=max_tokens)
        try:
            return _parse_json(raw)
        except ValueError:
            # one retry with a sharper nudge
            fix_prompt = (
                f"The previous response was not valid JSON. Here it is:\n\n{raw}\n\n"
                "Re-emit as strict JSON only, with no other text."
            )
            raw2 = self.complete(system, fix_prompt, max_tokens=max_tokens)
            return _parse_json(raw2)


class LLM(_Adapter):
    """Anthropic adapter. Needs the ``anthropic`` package, imported only here.

    Transport failures, timeouts, 429s and 5xx are retried ``max_attempts``
    times (default ``$ALEPH_LLM_MAX_ATTEMPTS`` or 3) with exponential backoff
    from ``backoff_base`` seconds (``$ALEPH_LLM_BACKOFF_BASE`` or 0.5). Other
    4xx errors fail immediately.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_attempts: Optional[int] = None,
        backoff_base: Optional[float] = None,
    ):
        try:
            import anthropic
        except ImportError as e:
            raise MissingDependency(
                "the default LLM adapter needs the `anthropic` package "
                "(pip install anthropic)") from e
        self._retryable = (
            anthropic.APIConnectionError, anthropic.APITimeoutError,
            anthropic.RateLimitError, anthropic.InternalServerError,
        )
        self.client = anthropic.Anthropic(
            api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        super().__init__(model or os.environ.get("ALEPH_MODEL") or DEFAULT_MODEL,
                         max_attempts, backoff_base)

    def _create(self, system: str, user: str, max_tokens: int):
        resp = self._with_retries(lambda: self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        ))
        u = getattr(resp, "usage", None)
        if u is not None:
            self.usage.add(**{
                k: getattr(u, k, 0)
                for k in ("input_tokens", "output_tokens",
                          "cache_creation_input_tokens",
                          "cache_read_input_tokens")
            })
        return resp

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> str:
        resp = self._create(system, user, max_tokens)
        # concatenate all text blocks
        parts = []
        for block in resp.content:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "".join(parts).strip()


class GeminiLLM(_Adapter):
    """Gemini adapter, on the API's OpenAI-compatible endpoint. Needs only the
    standard library and ``GEMINI_API_KEY``.

    Retries like :class:`LLM`, but when Gemini says how long to wait (the free
    tier allows few requests a minute) waits that long. A request that fails for good, or that Gemini
    declines to answer, raises :class:`LLMRequestFailed`.
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    TIMEOUT_S = 120
    # Gemini counts its thinking in max_tokens, callers count only the answer:
    # without room for both, a 256-token verdict comes back cut or empty.
    THINKING_TOKENS = 8192

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_attempts: Optional[int] = None,
        backoff_base: Optional[float] = None,
    ):
        super().__init__(model or DEFAULT_GEMINI_MODEL, max_attempts, backoff_base)
        self._retryable = (_TransientError,)
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or ""

    def _post(self, body: dict) -> dict:
        """One HTTP request. Tests replace this."""
        req = urllib.request.Request(
            self.URL, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self._api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.TIMEOUT_S) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            detail = _gemini_error(e.read())
            # The first line says what happened; quota errors add links and metrics.
            message = f"Gemini API error {e.code}: {detail.strip().splitlines()[0] if detail.strip() else ''}"
            if e.code == 429 or e.code >= 500:
                raise _TransientError(message, _retry_after(detail)) from e
            raise LLMRequestFailed(message) from e
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise _TransientError(f"Gemini API unreachable: {e}") from e

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> str:
        resp = self._with_retries(lambda: self._post({
            "model": self.model,
            "max_tokens": max_tokens + self.THINKING_TOKENS,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }))
        u = resp.get("usage") or {}
        prompt = u.get("prompt_tokens") or 0
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        self.usage.add(
            input_tokens=prompt - cached,
            cache_read_input_tokens=cached,
            # completion_tokens leaves out the thinking, which is billed as output
            output_tokens=max((u.get("total_tokens") or 0) - prompt,
                              u.get("completion_tokens") or 0))
        choice = (resp.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        reason = choice.get("finish_reason")
        if not text:
            raise LLMRequestFailed(f"Gemini returned no text (finish reason: {reason})")
        if reason != "stop":
            log("llm_incomplete", level="warning", model=self.model, finish_reason=reason)
        return text


class _TransientError(LLMRequestFailed):
    """Worth another attempt: no connection, timeout, 429 or 5xx."""

    # A per-minute quota frees up within this; a daily one doesn't.
    MAX_WAIT_S = 65

    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.give_up = retry_after is not None and retry_after > self.MAX_WAIT_S


def _retry_after(message: str) -> Optional[float]:
    """Seconds to wait, from "Please retry in 37.08s" (or "1h2m3s", "250ms")."""
    m = re.search(r"retry in ((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", message)
    if not m:
        return None
    unit = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * unit[u]
               for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1)))


def _gemini_error(body: bytes) -> str:
    """The message in an error body, which is an object or a list of one."""
    text = body.decode("utf-8", "replace")
    try:
        data = json.loads(text)
        return (data[0] if isinstance(data, list) else data)["error"]["message"]
    except (ValueError, LookupError, TypeError):
        return text[:300]


def _parse_json(text: str) -> list | dict:
    text = text.strip()
    # strip common fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # fallback: find the first { or [ and match to the last } or ]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"[\[{]", text)
        if not m:
            raise ValueError(f"No JSON found in response: {text[:200]}")
        start = m.start()
        # try trailing } or ]
        for end in range(len(text), start, -1):
            chunk = text[start:end]
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                continue
        raise ValueError(f"Could not parse JSON: {text[:200]}")


# ---------------------------------------------------------------------------
# MockLLM (P2.1)
#
# A deterministic, API-key-free adapter for CI and developer smoke tests.
# Fixtures are keyed by (sha256 of system prompt, sha256 of user prompt);
# misses fall back to any configured ``default`` entry, then to a
# contract-preserving stub. ``complete_json`` returns parsed JSON like the
# real adapter does.
#
# Fixture file format (JSON or YAML):
#
#   [
#     {
#       "match": {
#         "system_contains": "You extract atomic claims",
#         "user_contains": "tesla"
#       },
#       "response": "<string OR object — object serializes to JSON>"
#     },
#     {
#       "match": {
#         "system_hash": "<sha256 hex>",
#         "user_hash":  "<sha256 hex>"
#       },
#       "response": {...}
#     }
#   ]
#
# Two equivalent matcher styles are supported so hand-authored fixtures can
# use substring matching (readable) while recorded fixtures can pin exact
# hashes (airtight).
# ---------------------------------------------------------------------------


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class MockLLM:
    """Deterministic offline LLM adapter driven by a fixtures file.

    Accepts the same two methods as :class:`LLM`. Loads fixtures from the
    path passed to the constructor (YAML or JSON; YAML requires PyYAML).
    """

    def __init__(self, fixtures_path: str | os.PathLike, model: str = "mock"):
        self.model = model
        self.calls = 0
        self.fixtures_path = Path(fixtures_path)
        self._fixtures: list[dict] = self._load(self.fixtures_path)
        # Keep the same surface as LLM so callers can't tell the difference
        # when they only touch .complete / .complete_json.
        self.max_attempts = 1
        self.backoff_base = 0.0
        self.usage = Usage()  # canned responses cost nothing

    @staticmethod
    def _load(path: Path) -> list[dict]:
        if not path.is_file():
            raise InvalidFixtures(f"MockLLM fixtures not found: {path}")
        raw = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
            except ImportError as e:
                raise MissingDependency(
                    "MockLLM YAML fixtures require PyYAML "
                    "(`pip install pyyaml`); use .json instead"
                ) from e
            try:
                data = yaml.safe_load(raw)
            except yaml.YAMLError as e:
                raise InvalidFixtures(f"MockLLM fixtures {path} are not valid YAML: {e}") from e
        else:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as e:
                raise InvalidFixtures(f"MockLLM fixtures {path} are not valid JSON: {e}") from e
        if not isinstance(data, list) or not all(isinstance(e, dict) for e in data):
            raise InvalidFixtures(
                f"MockLLM fixtures {path} must be a list of objects at top level")
        return data

    def _match(self, system: str, user: str) -> Optional[dict]:
        """Find the first fixture whose ``match`` block is satisfied."""
        s_hash = _sha256(system)
        u_hash = _sha256(user)
        default: Optional[dict] = None
        for entry in self._fixtures:
            match = entry.get("match") or {}
            if match.get("default"):
                default = entry
                continue
            sh = match.get("system_hash")
            uh = match.get("user_hash")
            if sh and sh != s_hash:
                continue
            if uh and uh != u_hash:
                continue
            sc = match.get("system_contains")
            uc = match.get("user_contains")
            if sc and sc not in system:
                continue
            if uc and uc not in user:
                continue
            return entry
        return default

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> str:
        self.calls += 1
        entry = self._match(system, user)
        if entry is None:
            log("mockllm_miss", level="warning",
                system_hash=_sha256(system), user_hash=_sha256(user))
            # Contract-preserving stub: UNKNOWN for prose, empty JSON
            # structure for complete_json's re-parse path.
            return "UNKNOWN"
        resp = entry.get("response")
        if isinstance(resp, str):
            return resp
        return json.dumps(resp, ensure_ascii=False)

    def complete_json(
        self, system: str, user: str, max_tokens: int = 4096,
    ) -> list | dict:
        self.calls += 1
        entry = self._match(system, user)
        if entry is None:
            log("mockllm_miss_json", level="warning",
                system_hash=_sha256(system), user_hash=_sha256(user))
            # UNGROUNDED-safe empty default: empty list is accepted by
            # extractors and detectors as "no items found".
            return []
        resp = entry.get("response")
        if isinstance(resp, (list, dict)):
            return resp
        if isinstance(resp, str):
            return _parse_json(resp)
        raise ValueError(
            f"MockLLM fixture response must be str/list/dict, got "
            f"{type(resp).__name__}"
        )


def from_env(model: Optional[str] = None) -> "LLM | GeminiLLM | MockLLM":
    """Construct an LLM from environment: honours ``ALEPH_LLM_FIXTURES`` so
    that setting it swaps in the MockLLM transparently for every caller."""
    fixtures = os.environ.get("ALEPH_LLM_FIXTURES")
    if fixtures:
        return MockLLM(fixtures)
    return make_llm(model)
