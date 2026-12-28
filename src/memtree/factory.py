"""Config-driven construction of embedder / llm / reranker.
Registry pattern adapted from mem0/utils/factory.py (Apache-2.0)."""

from __future__ import annotations

import os
from typing import Optional

from . import rerank
from .config import get_profile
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


def requested_reranker(enabled: Optional[bool] = None) -> Optional[str]:
    """The reranker the config asks for. MEMTREE_RERANK overrides the profile:
    `off`/`0`/`none` disables it, `stub` forces the offline stub reranker (used by
    the test suite so results never depend on whether the heavy backend is installed)."""
    mode = os.environ.get("MEMTREE_RERANK", "").lower()
    if mode in ("off", "0", "none", "false"):
        return None
    if mode == "stub":
        return rerank.StubReranker.name
    if enabled is None:
        enabled = get_profile().rerank
    return rerank.FlagReranker.name if enabled else None


def make_reranker(enabled: Optional[bool] = None):
    """Cross-encoder reranker (Phase 5). None when disabled, or unavailable (warned)."""
    name = requested_reranker(enabled)
    if name == rerank.StubReranker.name:
        return rerank.StubReranker()
    return rerank.get_reranker() if name else None
