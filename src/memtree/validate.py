"""Boundary validation for values arriving from a CLI flag, an MCP host's JSON,
or library code. Fail fast with a typed error and a remediation hint — never let
a bad value reach SQL, where it becomes a frozen timeline or a raw sqlite error.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Optional

from .errors import MemTreeError, TimestampError

# A memory is a note, not a document. bge-m3 as called here embeds the first 512
# tokens (about 2k characters) and keyword search sees the rest; this caps what one
# memory, fact or query may hold, so one call cannot store or scan megabytes.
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


def validate_text(value: Any, *, what: str = "a memory's text") -> str:
    """Return `value` if it is a string with something visible in it (a letter, digit,
    mark of punctuation or symbol: NUL, zero-width and combining-only text is not) that
    can be stored as UTF-8. Never trimmed: what is stored is what was given, masked."""
    if not isinstance(value, str):
        raise MemTreeError(f"{what} must be a string, got {type(value).__name__}")
    if not any(unicodedata.category(c)[0] in "LNPS" for c in value):
        raise MemTreeError(f"{what} has nothing visible in it")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise MemTreeError(f"{what} is not valid Unicode (it has a lone surrogate)") from None
    return value


def check_size(text: str, *, what: str = "a memory's text", hint: str = "split it") -> str:
    """Refuse `text` over MAX_TEXT_CHARS. Check it once secrets are masked: that is
    what is stored, and a note refused before masking could be split through a key."""
    if len(text) > MAX_TEXT_CHARS:
        raise MemTreeError(
            f"{what} is {len(text):,} characters, over the {MAX_TEXT_CHARS:,} limit: {hint}"
        )
    return text
