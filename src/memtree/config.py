"""memTREE configuration — env-driven, local-first defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def home_dir() -> Path:
    """Root holding one <project>.db per project. Default ~/.memtree."""
    return Path(os.environ.get("MEMTREE_HOME", Path.home() / ".memtree")).expanduser()


@dataclass(frozen=True)
class Profile:
    name: str  # "accuracy-max" | "lean"
    embedder: str  # "bge-m3" | "bge-small" | "nomic" | "stub"
    rerank: bool
    grounding_threshold: float  # min fused score to answer; below => refuse
    refuse_weak: bool = False  # MEMTREE_REFUSE_WEAK: refuse a weak best match too


def get_profile() -> Profile:
    name = os.environ.get("MEMTREE_PROFILE", "accuracy-max").lower()
    embed = os.environ.get("MEMTREE_EMBED")
    # grounding_threshold is on the convex fused score and is embedder-specific.
    # accuracy-max/bge-m3: calibrated on-device — relevant hits cluster >=0.33,
    # unrelated queries <=0.27, so 0.30 refuses noise while keeping real matches.
    # Override per project with `search(..., threshold=...)` or MEMTREE_THRESHOLD.
    thr_env = os.environ.get("MEMTREE_THRESHOLD")
    thr = float(thr_env) if thr_env else None  # 0 is a threshold, not "unset"
    weak = os.environ.get("MEMTREE_REFUSE_WEAK", "").lower() in ("1", "true", "yes", "on")
    if name == "lean":
        lean = 0.12 if thr is None else thr
        return Profile("lean", embed or "bge-small", False, lean, refuse_weak=weak)
    accurate = 0.30 if thr is None else thr
    return Profile("accuracy-max", embed or "bge-m3", True, accurate, refuse_weak=weak)
