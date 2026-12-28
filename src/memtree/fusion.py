"""Score fusion. Adapted from mem0/utils/scoring.py:score_and_rank (Apache-2.0):
a **convex** combination of semantic + lexical + entity-boost. Because the weights
sum to 1.0, `combined` is already a true [0,1] confidence and grounding thresholds
mean the same thing regardless of how many channels fired.

Semantic-dominant on purpose: for a memory system the vector signal carries most of
the relevance (it matches paraphrase/synonym), so a strong pure-semantic hit must
NOT be diluted just because the query shares no keywords with the stored text.
Deterministic: ties broken by id.
"""

from __future__ import annotations

SEMANTIC_WEIGHT = 0.6
LEXICAL_WEIGHT = 0.3
ENTITY_BOOST_WEIGHT = 0.1
# convex: SEMANTIC_WEIGHT + LEXICAL_WEIGHT + ENTITY_BOOST_WEIGHT == 1.0


def fuse(
    semantic: dict[str, float],
    bm25: dict[str, float],
    boosts: dict[str, float],
    *,
    top_k: int,
    explain: bool = False,
) -> list[tuple[str, float, dict]]:
    """Return [(id, combined_score, detail)] sorted desc. Scores in [0,1]."""
    ids = set(semantic) | set(bm25) | set(boosts)
    ranked: list[tuple[str, float, dict]] = []
    for i in ids:
        sem = semantic.get(i, 0.0)
        lex = bm25.get(i, 0.0)
        boost = boosts.get(i, 0.0)
        combined = SEMANTIC_WEIGHT * sem + LEXICAL_WEIGHT * lex + ENTITY_BOOST_WEIGHT * boost
        detail = {"semantic": sem, "bm25": lex, "boost": boost} if explain else {}
        ranked.append((i, combined, detail))
    ranked.sort(key=lambda x: (x[1], x[0]), reverse=True)  # deterministic
    return ranked[:top_k]
