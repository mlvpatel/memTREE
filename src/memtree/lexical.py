"""BM25 score normalization. Adapted from mem0/utils/scoring.py (Apache-2.0):
query-length-adaptive sigmoid normalization of raw FTS5 bm25 scores into [0,1]."""

from __future__ import annotations

import math
import re

_STOP = frozenset(
    "a an the this that these those and or but if then else of to in on at for from by with "
    "as is are was were be been being do does did have has had will would can could should may "
    "might must i me my mine you your he him his she her it its we us our they them their what "
    "which who whom whose where when why how not no yes so too very just also about into over "
    "than there here".split()
)


def content_tokens(query: str) -> list[str]:
    """Query tokens with stopwords and 1-char noise removed (order-preserving, deduped)."""
    toks = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) >= 2 and t not in _STOP]
    return list(dict.fromkeys(toks))


def fts_match_query(query: str) -> str | None:
    """FTS5 MATCH string that ORs content terms (any single hit contributes to recall),
    each term quoted so operator chars in the raw text are treated literally. None when
    the query carries no content tokens (e.g. all stopwords)."""
    toks = content_tokens(query)
    if not toks:
        return None
    return " OR ".join(f'"{t}"' for t in toks)


def get_bm25_params(query: str) -> tuple[float, float]:
    """(midpoint, steepness) tuned by CONTENT-term count — the same tokens the
    FTS MATCH actually runs on (stopwords never reach the index)."""
    n = len(content_tokens(query))
    if n <= 3:
        return (2.0, 1.0)
    if n <= 6:
        return (4.0, 0.8)
    if n <= 9:
        return (6.0, 0.6)
    return (9.0, 0.5)


def normalize_bm25(raw_score: float, midpoint: float, steepness: float) -> float:
    """Sigmoid normalize a positive bm25 score to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-steepness * (raw_score - midpoint)))
