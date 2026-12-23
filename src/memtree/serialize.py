"""Prompt-time serialization. TOON for uniform result sets (token-cheap), else
minified JSON. Carries citations/provenance (id, source, valid_from). Never stored."""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime, timezone
from typing import List

from .store import Record

_FIELDS = ["id", "tier", "text", "valid_from", "source"]


# JSON leaves these raw, but str.splitlines() ends a line at each
_LINE_BREAKS = str.maketrans({"\u2028": "\\u2028", "\u2029": "\\u2029", "\x85": "\\u0085"})


def _esc(s: str) -> str:
    """A cell that could break its row or column, or lose its edge spaces, is quoted
    as a JSON string (TOON's own rule), so it reads back verbatim (rule R2). A quoted
    cell may hold ' | ', so a reader must decode it as JSON, not split the row."""
    if s.isprintable() and s == s.strip() and not any(c in s for c in '|"\\'):
        return s
    quoted = json.dumps(s, ensure_ascii=False)
    return quoted.translate(_LINE_BREAKS)


def _when(t: object) -> str:
    """Whole seconds, or the value as text where a store from before timestamps were
    validated holds something that is not a number."""
    return f"{t:.0f}" if isinstance(t, (int, float)) else _esc(str(t))


def to_toon(records: List[Record]) -> str:
    if not records:
        return "records[0]{}:"
    lines = [f"records[{len(records)}]{{{','.join(_FIELDS)}}}:"]
    for r in records:
        cells = [
            _esc(r.id),
            _esc(r.tier),
            _esc(r.text),
            _when(r.valid_from),
            _esc(r.source or ""),
        ]
        lines.append("  " + " | ".join(cells))
    return "\n".join(lines)


def to_json(records: List[Record]) -> str:
    return json.dumps(
        [
            {
                "id": r.id,
                "tier": r.tier,
                "text": r.text,
                "valid_from": r.valid_from,
                "source": r.source,
                "score": round(r.score, 4),
            }
            for r in records
        ],
        separators=(",", ":"),
    )


def serialize(records: List[Record], *, prefer_toon: bool = True) -> str:
    """Uniform (>=2 rows) -> TOON; else minified JSON. Records share a schema by
    construction, so uniformity is really 'enough rows to beat JSON overhead'."""
    if prefer_toon and len(records) >= 2:
        return to_toon(records)
    return to_json(records)


_CORE_HEADER = "Pinned project rules (memTREE core memory; forget a pin by its id):"


def format_core(records: List[Record], *, header: str = _CORE_HEADER) -> str:
    """Pins as the project's rules (decision 21): not framed as data, but each with its
    id, date and source, so a pin nobody meant to make is visible and can be forgotten.
    The same escaped lines list proposed pins for the user (decision 27)."""
    if not records:
        return "(no pinned memories)"
    lines = [header]
    for r in records:
        day = datetime.fromtimestamp(r.valid_from, tz=timezone.utc).date().isoformat()
        src = f", source {_shown(r.source)}" if r.source else ""
        text = "\n  ".join(_shown(line) for line in r.text.splitlines()) or '""'
        lines.append(f"- {text}  [id {r.id}, {day}{src}]")
    return "\n".join(lines)


_COMPACT_WIDTH = 160  # characters of a match's first line shown by `compact`
_COMPACT_SOURCE = 80  # and of its source: a preview, so 50 sources cannot fill a reply


def json_text(s: str) -> str:
    """`s` as one JSON string, with the line breaks JSON leaves raw (U+2028, U+2029,
    U+0085) escaped as well, so no character in it can start a new line (decision 28)."""
    return json.dumps(s, ensure_ascii=False).translate(_LINE_BREAKS)


def format_compact(records: List[Record]) -> str:
    """One line per match (decision 22): id, date, score and the first line of its text,
    so an agent can scan many matches cheaply and read the ones it needs by id."""
    lines = []
    for r in records:
        first = _shown(next((s for s in r.text.splitlines() if s.strip()), ""))
        if len(first) > _COMPACT_WIDTH:
            first = first[: _COMPACT_WIDTH - 1] + "…"
        src = r.source or "-"  # provenance stays (rule R4), cut like the text
        if len(src) > _COMPACT_SOURCE:
            src = src[: _COMPACT_SOURCE - 1] + "…"
        src = _shown(src)
        lines.append(f"{r.id}  {_day(r.valid_from)}  {r.score:.3f}  [{src}]  {first}")
    return "\n".join(lines)


def _day(t: object) -> str:
    """A UTC date, or the raw value for one a date cannot hold (stores from before times
    were validated can hold text there)."""
    if not isinstance(t, (int, float)):
        return repr(t)
    try:
        return datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()
    except (ValueError, OverflowError, OSError):
        return repr(t)


def _shown(s: str) -> str:
    """Control and format characters as escapes, so a pin's text or source cannot redraw
    the listing (a fake bullet, a terminal escape hiding what the model still reads)."""
    return "".join(
        (f"\\U{ord(c):08x}" if ord(c) > 0xFFFF else f"\\u{ord(c):04x}")
        if c != "\t" and unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")
        else c
        for c in s
    )
