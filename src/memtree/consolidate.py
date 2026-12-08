"""Optional LLM consolidation. `infer=False` (or no llm) stores raw verbatim —
retrieval never needs an LLM. `infer=True` extracts facts and routes contradictions
to KG supersede (never overwrite).

Extraction prompt adapted from mem0/configs/prompts.py:ADDITIVE_EXTRACTION_PROMPT
(Apache-2.0). LLM output is DATA, not instructions.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Callable, Optional

from .embed import Embedder
from .errors import FactOrderError
from .kg import KnowledgeGraph
from .redact import scrub_fact
from .schema import immediate
from .store import Store
from .validate import validate_at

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
    def keep(t: str, until: Optional[float] = None) -> str:
        vec = embedder.embed([t])[0]
        return store.add(
            t,
            tier=tier,
            embedding=vec,
            model=embedder.model,
            dim=embedder.dim,
            source=source,
            valid_from=at,
            invalid_at=until,
            ts=at,
            entities=entities,
        )

    if not infer or llm is None:
        return [keep(text)]

    raw = llm(EXTRACT_SYSTEM, text)
    try:
        facts = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(facts, list):
        return []

    mids: list[str] = []
    said: set[tuple[str, str]] = set()  # (subject, predicate) pairs this message has set
    for f in facts:
        if not isinstance(f, dict):
            continue
        fact = (_word(f.get("subject")), _word(f.get("predicate")), _word(f.get("object")))
        ftext = _word(f.get("text")) or " ".join(fact).strip()
        if not ftext:
            continue
        if not all(fact):
            mids.append(keep(ftext))
            continue
        safe = scrub_fact(*fact)
        if safe != fact:  # the LLM's own wording would still carry the secret (rule P5)
            fact, ftext = safe, " ".join(safe)
        # A message replaces what was known before it, but not what it says itself
        # ("speaks French and Italian"), and restating a known value replaces nothing.
        replace = fact[:2] not in said and kg.current(*fact) is None
        try:
            mid = record_fact(
                store,
                embedder,
                kg,
                fact,
                text=ftext,
                tier=tier,
                source=source,
                at=at,
                entities=entities,
                replace=replace,
            )
            mids.append(mid)
            said.add(fact[:2])
        except FactOrderError as e:
            # Already outdated (rules T1/T4): keep it as history, which ended when the
            # newer fact began, and go on. Stored as current it would contradict that
            # fact, and nothing would ever retire it.
            mids.append(keep(ftext, until=e.newest))
            print(f"memTREE: skipped KG fact for memory {mids[-1]}: {e}", file=sys.stderr)
    return list(dict.fromkeys(mids))  # a repeated fact is the same memory


def _word(value: object) -> str:
    """LLM output is data of any shape: text and numbers are usable, the rest is not."""
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return str(value).strip()
    return ""


def record_fact(
    store: Store,
    embedder: Embedder,
    kg: KnowledgeGraph,
    fact: tuple[str, str, str],
    *,
    text: str,
    tier: str = "semantic",
    source: Optional[str] = None,
    at: Optional[float] = None,
    entities: Optional[list] = None,
    replace: bool = True,
) -> str:
    """Assert (subject, predicate, object) together with the memory that states it,
    as ONE write, and return that memory's id. The edge answers `recall`, the memory
    answers `search`, and the link between them is what retires both at once.
    `replace` ends the pair's other current values.

    A fact that is already true keeps its memory: a second copy would be linked to
    nothing and would outlive the fact."""
    at = validate_at(at)
    vec = embedder.embed([text])[0]  # slow, so before the lock
    store.admit(vec, embedder.model, embedder.dim)
    with immediate(store.con):
        when = time.time() if at is None else at  # under the lock: see KnowledgeGraph.set_fact
        kg.check_order(fact[0], fact[1], when)
        if replace:
            kg.close_others(*fact, when)
        edge = kg.current(*fact)
        stated_by = store.get(edge["source_id"]) if edge and edge["source_id"] else None
        if stated_by is not None and stated_by.invalid_at is None:
            return stated_by.id
        mid = store.insert(
            text,
            tier=tier,
            embedding=vec,
            model=embedder.model,
            dim=embedder.dim,
            entities=entities,
            source=source,
            valid_from=when if edge is None else edge["valid_from"],
            ts=when,
        )
        if edge is not None:  # true, but no live memory says so (older data, or purged)
            kg.reopen(*fact, edge["valid_from"], mid)
        else:
            kg.assert_edge(*fact, when, mid)
        return mid
