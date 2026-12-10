"""Prompt-time serialization. TOON for uniform result sets (token-cheap), else
minified JSON. Carries citations/provenance (id, source, valid_from). Never stored."""

from __future__ import annotations

import json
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
