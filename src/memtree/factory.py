"""Config-driven construction of embedder / llm / reranker.
Registry pattern adapted from mem0/utils/factory.py (Apache-2.0)."""

from __future__ import annotations

import os
from typing import Optional

from .embed import Embedder, get_embedder
from .llm import LLMProvider, get_provider


def make_embedder(name: Optional[str] = None) -> Embedder:
    return get_embedder(name)


def make_llm(name: Optional[str] = None) -> Optional[LLMProvider]:
    """None = retrieval-only (no consolidation). Configure with MEMTREE_LLM."""
    name = name or os.environ.get("MEMTREE_LLM", "")
    if not name or name == "none":
        return None
    return get_provider(name)


def make_reranker(enabled: Optional[bool] = None):
    """Cross-encoder reranker (Phase 5). None when disabled/unavailable.

    MEMTREE_RERANK overrides the profile: `off`/`0`/`none` disables it, `stub`
    forces the offline stub reranker (used by the test suite so results never
    depend on whether the heavy backend is pip-installed)."""
    mode = os.environ.get("MEMTREE_RERANK", "").lower()
    if mode in ("off", "0", "none", "false"):
        return None
    if mode == "stub":
        from .rerank import StubReranker

        return StubReranker()

    from .config import get_profile

    if enabled is None:
        enabled = get_profile().rerank
    if not enabled:
        return None
    try:
        from .rerank import get_reranker

        return get_reranker()
    except Exception:
        return None
