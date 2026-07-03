"""Tiny offline benchmark: recall@k, refusal accuracy, latency (p50/p95/max).

Uses whatever embedder is configured (the offline stub by default). Stub embeddings
are weak by design — for representative recall run with a real local embedder:
    MEMTREE_EMBED=nomic  uv run python scripts/bench.py     # Ollama
    MEMTREE_EMBED=bge-m3 uv run python scripts/bench.py     # needs `uv sync --extra flag`
"""

from __future__ import annotations

import os
import statistics
import tempfile
import time

os.environ.setdefault("MEMTREE_HOME", tempfile.mkdtemp(prefix="memtree-bench-"))

from memtree.core import MemTree  # noqa: E402

CORPUS = [
    ("py", "Python is my primary programming language for data work"),
    ("berlin", "I moved to Berlin in 2024 for a new job at a startup"),
    ("coffee", "I drink two cups of coffee every morning before work"),
    ("guitar", "I have been learning to play the guitar on weekends"),
    ("dog", "My dog Rex is a golden retriever who loves the park"),
    ("thesis", "My university thesis was about distributed consensus algorithms"),
]

# (query, expected source id) — expected None means the system SHOULD refuse.
QUERIES = [
    ("which programming language do I use", "py"),
    ("Berlin new job startup", "berlin"),
    ("golden retriever dog park", "dog"),
    ("learning guitar on weekends", "guitar"),
    ("what is the capital of Mongolia", None),
    ("distributed consensus thesis", "thesis"),
]


def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def main() -> None:
    mt = MemTree("bench")
    for sid, text in CORPUS:
        mt.add(text, source=sid)

    k = 3
    hits = answerable = refusals_ok = refusal_total = 0
    lat_ms: list[float] = []
    for query, expect in QUERIES:
        t0 = time.perf_counter()
        res = mt.search(query, k=k)
        lat_ms.append((time.perf_counter() - t0) * 1000)
        if expect is None:
            refusal_total += 1
            refusals_ok += int(res.refused)
        else:
            answerable += 1
            hits += int(expect in [r.source for r in res.records[:k]])

    lat_ms.sort()
    profile = os.environ.get("MEMTREE_PROFILE", "accuracy-max")
    embed = os.environ.get("MEMTREE_EMBED", "(profile default)")
    print(f"profile={profile}  embed={embed}  corpus={len(CORPUS)}  k={k}")
    print(f"recall@{k}    : {hits}/{answerable}")
    print(f"refusal-acc  : {refusals_ok}/{refusal_total}")
    print(
        f"latency ms   : p50={statistics.median(lat_ms):.1f}  p95={_pct(lat_ms, 0.95):.1f}  max={max(lat_ms):.1f}"
    )
    mt.close()


if __name__ == "__main__":
    main()
