"""Prompt-time serialization. TOON for uniform result sets (token-cheap), else
minified JSON. Carries citations/provenance (id, source, valid_from). Never stored."""

from __future__ import annotations

import json
from typing import List

from .store import Record

_FIELDS = ["id", "tier", "text", "valid_from", "source"]


def _esc(s: str) -> str:
    """Keep TOON columns intact: no field may carry the row/column separators."""
    return s.replace("\n", " ").replace("|", "/")


def to_toon(records: List[Record]) -> str:
    if not records:
        return "records[0]{}:"
    lines = [f"records[{len(records)}]{{{','.join(_FIELDS)}}}:"]
    for r in records:
        cells = [
            _esc(r.id),
            _esc(r.tier),
            _esc(r.text),
            f"{r.valid_from:.0f}",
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
