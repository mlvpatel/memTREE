"""Cross-encoder reranker (accuracy-max) = bge-reranker-v2-m3 via FlagEmbedding
(optional extra `flag`). StubReranker (offline token-overlap proxy) runs only when
MEMTREE_RERANK=stub asks for it. Signature: (query, records) -> reordered records.
A reranker with `calibrated = True` sets each record's score to a probability."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from typing import List, Optional

from .embed import PULL_HINT, prepare_local_hf
from .store import Record


def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class StubReranker:
    name = "stub-reranker"

    def __call__(self, query: str, records: List[Record]) -> List[Record]:
        q = _toks(query)

        def score(r: Record) -> float:
            t = _toks(r.text)
            union = q | t
            return len(q & t) / len(union) if union else 0.0

        return sorted(records, key=lambda r: (score(r), r.id), reverse=True)


class FlagReranker:  # pragma: no cover - heavy/optional
    name = "bge-reranker-v2-m3"
    calibrated = True  # the score is the cross-encoder's sigmoid, in [0, 1]

    def __init__(self) -> None:
        prepare_local_hf("BAAI/bge-reranker-v2-m3")
        from FlagEmbedding import FlagReranker as _FR

        # Half precision on CUDA and MPS (scores within about 1e-3 of full precision,
        # about twice as fast on Apple Silicon); FlagEmbedding keeps CPU at full precision.
        self._m = _FR("BAAI/bge-reranker-v2-m3", use_fp16=True)

    def __call__(self, query: str, records: List[Record]) -> List[Record]:
        if not records:
            return records
        # A failure raises: `search` keeps the fused order and never reads it as a score.
        scores = self._m.compute_score([[query, r.text] for r in records], normalize=True)
        if not isinstance(scores, list):
            scores = [scores]
        scored = [replace(r, score=float(s)) for r, s in zip(records, scores)]
        return sorted(scored, key=lambda r: (r.score, r.id), reverse=True)


def get_reranker() -> Optional[FlagReranker]:
    """The cross-encoder, or None when it can't load: results then keep the fused
    order. The keyword stub never stands in — it can push the best match out."""
    try:
        return FlagReranker()
    except Exception as e:  # noqa: BLE001
        print(
            f"memTREE: reranker {FlagReranker.name!r} unavailable ({e}); results keep "
            f"the fused order. Install with `uv sync --extra flag`. {PULL_HINT}",
            file=sys.stderr,
        )
        return None
