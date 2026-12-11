"""Boundary validation for values arriving from a CLI flag, an MCP host's JSON,
or library code. Fail fast with a typed error and a remediation hint — never let
a bad value reach SQL, where it becomes a frozen timeline or a raw sqlite error.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from .errors import MemTreeError, TimestampError

# A memory is a note, not a document: bge-m3 reads at most 8,192 tokens (about 32k
# characters), so text past that could only ever be found by keyword.
MAX_TEXT_CHARS = 32_768

# Epoch SECONDS. 0 = 1970-01-01; MAX = 9999-12-31T23:59:59Z. A millisecond epoch
# (~1.8e12 today) lands far above MAX — that is how the unit mistake is caught,
# while genuinely future-dated facts (valid_from next year) stay legal.
MIN_AT = 0.0
MAX_AT = 253_402_300_799.0


def validate_at(value: Any, *, field: str = "at") -> Optional[float]:
    """Return `value` as epoch seconds. None passes through (means "now").

    Raises TimestampError for NaN/inf (which freeze a fact pair: every later
    write then looks out-of-order), for millisecond epochs, for pre-epoch
    values, and for non-numbers.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TimestampError(f"{field} must be a number of epoch seconds, got {value!r}")
    at = float(value)
    if not math.isfinite(at):
        raise TimestampError(
            f"{field}={at} is not finite; pass epoch seconds (or omit it to mean now)"
        )
    if at > MAX_AT:
        raise TimestampError(
            f"{field}={at:.0f} is beyond year 9999 — epoch SECONDS expected; a value "
            "this large is milliseconds (divide by 1000)"
        )
    if at < MIN_AT:
        raise TimestampError(f"{field}={at} predates the epoch (1970-01-01)")
    return at


def validate_text(value: Any) -> str:
    """Return `value` if it can be a memory: text with something in it, at most
    MAX_TEXT_CHARS long. Stored as given; only checked."""
    if not isinstance(value, str):
        raise MemTreeError(f"a memory's text must be a string, got {type(value).__name__}")
    if not value.strip():
        raise MemTreeError("a memory's text is empty: there is nothing to remember")
    if len(value) > MAX_TEXT_CHARS:
        raise MemTreeError(
            f"a memory's text is {len(value):,} characters, over the {MAX_TEXT_CHARS:,} "
            "limit: split it into several memories"
        )
    return value
