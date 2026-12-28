"""Zero-LLM hybrid retrieval: over-fetch (vector + FTS5) -> fuse (semantic +
lexical + KG boost) -> grounding threshold/refusal -> optional cross-encoder
rerank of the best RERANK_MAX -> verbatim records with scores. A calibrated
reranker's probability becomes the score, and a best match below WEAK_SCORE
marks the result `weak` (refused only when MEMTREE_REFUSE_WEAK is set).

The memory layer NEVER generates and NEVER imports the LLM gateway (anti-hallucination
by construction).
"""

from __future__ import annotations

import heapq
import sys
from dataclasses import dataclass, replace
from typing import Callable, Optional

from .config import get_profile
from .embed import Embedder
from .errors import MemTreeError
from .fusion import fuse
from .lexical import get_bm25_params, normalize_bm25
from .redact import redact
from .schema import clock
from .store import Record, Store
from .validate import check_size, validate_at

# reranker: (query, records) -> reordered records
Reranker = Callable[[str, list[Record]], list[Record]]
# kg boost: (query) -> {memory_id: boost in [0,1]}
KGBoost = Callable[[str], dict]

RERANK_MAX = 12  # cross-encoder pairs per search: each one costs a model pass
# A calibrated reranker's probability under this: the best match likely does not answer.
WEAK_SCORE = 0.1


@dataclass(frozen=True)
class RetrievalResult:
    records: list[Record]
    refused: bool
    reason: Optional[str] = None
    weak: bool = False  # the best match scored under WEAK_SCORE on a calibrated reranker


def search(
    store: Store,
    embedder: Embedder,
    query: str,
    *,
    k: int = 8,
    tier: Optional[str] = None,
    at: Optional[float] = None,
    threshold: Optional[float] = None,
    over_fetch: int = 4,
    reranker: Optional[Reranker] = None,
    kg_boost: Optional[KGBoost] = None,
) -> RetrievalResult:
    if k <= 0:
        raise MemTreeError(f"k must be a positive integer, got {k}")
    check_size(query, what="a query", hint="shorten it")  # else it only costs time
    at = validate_at(at)  # a NaN/inf as-of filter would silently match nothing
    at = clock(store.con) if at is None else at  # current = true now, read once
    if threshold is None:
        threshold = get_profile().grounding_threshold

    query, _secrets = redact(query)
    of = max(k * over_fetch, k)
    qvec = embedder.embed([query])[0]

    cosines = store.vector_scores(qvec, tier=tier, at=at)
    shortlist = heapq.nlargest(of, cosines.items(), key=lambda x: x[1])
    semantic = {i: max(0.0, s) for i, s in shortlist}
    # After embedding (Ollama only knows its dim then) and after reading the vectors
    # (so a re-embed by another process cannot slip in between check and read).
    store.check_identity(embedder.model, embedder.dim)
    mid, steep = get_bm25_params(query)
    bm25 = {
        i: normalize_bm25(s, mid, steep)
        for i, s in store.fts_candidates(query, of, tier=tier, at=at)
    }
    for i in bm25:  # a lexical hit outside the vector shortlist still has its cosine
        if i not in semantic:
            semantic[i] = max(0.0, cosines.get(i, 0.0))
    boosts = kg_boost(query) if kg_boost else {}

    fused = fuse(semantic, bm25, boosts, top_k=of)
    if not fused:
        return RetrievalResult([], refused=True, reason="no memory above grounding threshold")

    # Validity/as-of/tier AND the grounding threshold are enforced HERE (single
    # choke-point): no candidate source can leak a superseded/off-tier row, and every
    # returned record is individually grounded (>= threshold), never just the top one.
    recs = store.records_by_ids([i for i, _, _ in fused])
    cand = [
        (i, sc)
        for i, sc, _ in fused
        if i in recs and sc >= threshold and _valid_at(recs[i], tier, at)
    ]
    if not cand:
        return RetrievalResult([], refused=True, reason="no memory above grounding threshold")

    ordered = [replace(recs[i], score=sc) for i, sc in cand[: RERANK_MAX if reranker else k]]
    scored = False  # the scores are a calibrated reranker's probabilities
    if reranker:
        try:
            head = reranker(query, ordered)
            scored = getattr(reranker, "calibrated", False)
        except Exception as e:  # noqa: BLE001 — a reranker failure must never break a search
            print(f"memTREE: reranker unavailable ({e}); using fused order.", file=sys.stderr)
            head = ordered
        # Past the window the rest keep their fused order and score.
        ordered = head + [replace(recs[i], score=sc) for i, sc in cand[RERANK_MAX:k]]
    ordered = ordered[:k]
    weak = scored and bool(ordered) and ordered[0].score < WEAK_SCORE
    if weak and get_profile().refuse_weak:
        best = ordered[0].score
        reason = f"best match is weak (reranker score {best:.3f} < {WEAK_SCORE})"
        return RetrievalResult([], refused=True, reason=reason, weak=True)
    return RetrievalResult(ordered, refused=False, weak=bool(weak))


def weak_note(res: RetrievalResult) -> str:
    """The line that heads a weak result, in the server's own words: the records are
    still the closest stored, but the reranker doubts any of them answers."""
    if not res.weak or not res.records:
        return ""
    best = res.records[0].score
    return f"(weak: the best match scores {best:.3f}, under {WEAK_SCORE}; it may not answer this)\n"


def _valid_at(r: Record, tier: Optional[str], at: float) -> bool:
    if tier and r.tier != tier:
        return False
    return not _after(r.valid_from, at) and (r.invalid_at is None or _after(r.invalid_at, at))


def _after(t: object, at: float) -> bool:
    """`t > at` as the SQL filter reads it: a store from before validation can hold text
    where a time goes, and SQLite sorts text after every number."""
    return not isinstance(t, (int, float)) or t > at
