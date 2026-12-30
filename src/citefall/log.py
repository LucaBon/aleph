"""Structured logging for Aleph: one JSON object per event.

Aleph's correctness depends on operator introspection — the worst outcomes
(silently dropped claims, stale caches, verifier errors coerced to UNGROUNDED)
are invisible without this. Keep the surface tiny: one `log(event, **fields)`
helper on the standard ``citefall`` logger.

As a library Aleph attaches no output of its own: the host application's
logging configuration decides. The CLI calls :func:`configure_cli_logging`,
which writes JSONL to stderr at ``ALEPH_LOG`` (default ``warning``).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time

_logger = logging.getLogger("citefall")
_logger.addHandler(logging.NullHandler())


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at the time of the event."""

    def __init__(self):
        logging.Handler.__init__(self)
        self.setFormatter(logging.Formatter("%(message)s"))

    @property
    def stream(self):
        return sys.stderr


def configure_cli_logging() -> None:
    """Send Aleph's events to stderr as JSONL. Safe to call repeatedly."""
    set_level(os.environ.get("ALEPH_LOG", "warning"))
    _logger.propagate = False
    if not any(isinstance(h, _StderrHandler) for h in _logger.handlers):
        _logger.addHandler(_StderrHandler())


def set_level(level: str) -> None:
    """Override the log level at runtime (e.g. from a test)."""
    _logger.setLevel(getattr(logging, level.upper(), logging.WARNING))


def log(event: str, level: str = "info", **fields) -> None:
    """Emit a single JSONL event. Fields are arbitrary structured context."""
    lvl = getattr(logging, level.upper(), logging.INFO)
    if not _logger.isEnabledFor(lvl):
        return
    payload = {"t": round(time.time(), 3), "level": level, "event": event, **fields}
    _logger.log(lvl, json.dumps(payload, default=str, ensure_ascii=False))
