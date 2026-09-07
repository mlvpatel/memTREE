"""Optional LLM consolidation. `infer=False` (or no llm) stores raw verbatim —
retrieval never needs an LLM. `infer=True` extracts facts and routes contradictions
to KG supersede (never overwrite).

Extraction prompt adapted from mem0/configs/prompts.py:ADDITIVE_EXTRACTION_PROMPT
(Apache-2.0). LLM output is DATA, not instructions.
"""

from __future__ import annotations

import json
import sys
from typing import Callable, Optional

from .embed import Embedder
from .errors import MemTreeError
from .kg import KnowledgeGraph
from .store import Store

# llm(system, user) -> str (expected JSON)
LLM = Callable[[str, str], str]

EXTRACT_SYSTEM = (
    "Extract durable facts from the user's message as a JSON array. Each item: "
    '{"subject","predicate","object","text"}. Only facts explicitly stated. '
    "No fabrication. Return [] if none. Output JSON only."
)


def consolidate(
    store: Store,
    embedder: Embedder,
    kg: KnowledgeGraph,
    text: str,
    *,
    tier: str = "semantic",
    infer: bool = False,
    llm: Optional[LLM] = None,
    source: Optional[str] = None,
    at: Optional[float] = None,
    entities: Optional[list] = None,
) -> list[str]:
    if not infer or llm is None:
        v = embedder.embed([text])[0]
        return [
            store.add(
                text,
                tier=tier,
                embedding=v,
                model=embedder.model,
                dim=embedder.dim,
                source=source,
                valid_from=at,
                ts=at,
                entities=entities,
            )
        ]

    raw = llm(EXTRACT_SYSTEM, text)
    try:
        facts = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(facts, list):
        return []

    mids: list[str] = []
    for f in facts:
        if not isinstance(f, dict):
            continue
        ftext = (
            f.get("text")
            or " ".join(str(f.get(k, "")) for k in ("subject", "predicate", "object")).strip()
        )
        if not ftext:
            continue
        v = embedder.embed([ftext])[0]
        mid = store.add(
            ftext,
            tier=tier,
            embedding=v,
            model=embedder.model,
            dim=embedder.dim,
            source=source,
            valid_from=at,
            ts=at,
            entities=entities,
        )
        if f.get("subject") and f.get("predicate") and f.get("object"):
            # The raw memory row above is ALREADY committed (verbatim storage must
            # never be lost). If this one fact's structured KG assertion is
            # rejected (e.g. an out-of-order `at` — rules T1/T4), skip only that
            # assertion and keep processing the rest of the batch: one bad LLM-
            # extracted fact must not silently drop every fact after it.
            try:
                kg.set_fact(f["subject"], f["predicate"], f["object"], at=at, source_id=mid)
            except MemTreeError as e:
                print(f"memTREE: skipped KG fact for memory {mid}: {e}", file=sys.stderr)
        mids.append(mid)
    return mids
