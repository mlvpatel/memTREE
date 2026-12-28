"""Optional LLM consolidation. `infer=False` (or no llm) stores raw verbatim —
retrieval never needs an LLM. `infer=True` extracts facts and routes contradictions
to KG supersede (never overwrite).

Extraction prompt adapted from mem0/configs/prompts.py:ADDITIVE_EXTRACTION_PROMPT
(Apache-2.0). LLM output is DATA, not instructions.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Callable, Optional

from .embed import Embedder
from .errors import FactOrderError, MemTreeError
from .kg import KnowledgeGraph
from .redact import redact, scrub_fact
from .schema import clock, immediate, tick
from .store import Store
from .validate import check_size, validate_at, validate_text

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
    refused: Optional[list[str]] = None,
    stated: Optional[list[str]] = None,
) -> list[str]:
    """Store a note, or with `infer` the facts an LLM reads in it. Each fact refused as
    out of order adds "<id of the note kept as history>: <reason>" to `refused`, and
    each fact recorded the id of the memory stating it to `stated`, when given."""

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

    facts = _facts_in(llm(EXTRACT_SYSTEM, text))
    stored = None if facts is None else _storable(facts)
    if stored is None:
        print("memTREE: unusable LLM reply; kept the note as written", file=sys.stderr)
        return [keep(text)]
    if not stored:
        return []  # the LLM read the note and found nothing lasting in it

    mids: list[str] = []
    said: set[tuple[str, str]] = set()  # (subject, predicate) pairs this message has set
    for fact, ftext in stored:
        if not ftext:
            continue
        if not all(fact):
            mids.append(keep(ftext))
            continue
        # A message replaces what was known before it, but not what it says itself
        # ("speaks French and Italian"), and restating a known value replaces nothing:
        # record_fact checks that under the write lock, where a value another process
        # set meanwhile is seen.
        replace = fact[:2] not in said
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
                unless_true=True,
            )
            mids.append(mid)
            if stated is not None:
                stated.append(mid)
            said.add(fact[:2])
        except FactOrderError as e:
            # Already outdated (rules T1/T4): keep it as history until the pair's next
            # value began, or for no time at all if a value held then, so as-of reads
            # never show it beside a value (not up to the refusal's bound, which can be
            # an end, or now). Stored as current it would contradict that value, and
            # nothing would ever retire it.
            now = clock(store.con)  # and never past now: no fact would ever retire it
            start = now if at is None else at
            until = min(kg.outdated_until(fact[0], fact[1], start), now)
            mids.append(keep(ftext, until=until))
            if refused is not None:
                refused.append(f"{mids[-1]}: {e}")  # which note, and why
            print(f"memTREE: skipped KG fact for memory {mids[-1]}: {e}", file=sys.stderr)
    return list(dict.fromkeys(mids))  # a repeated fact is the same memory


# A whole reply that says "no facts": `[]` or `{"facts": []}`, perhaps in a code fence.
_NO_FACTS = re.compile(r'\s*(?:```\w*\s*)?(?:\[\s*\]|\{\s*"\w+"\s*:\s*\[\s*\]\s*\})\s*(?:```)?\s*')
_JSON_START = re.compile(r'[\[{](?=\s*[\[{"\]}])')  # not a "[1]" or "[sic]" in prose


def _facts_in(reply: object) -> Optional[list[dict]]:
    """The facts in an LLM reply; [] if it says there are none; None if unclear."""
    answer = one_answer(reply)
    return answer if answer is None or answer == [] else _as_facts(answer)


def one_answer(reply: object) -> object:
    """The JSON answer in an LLM reply, however it wraps it (code fence, chat around it,
    reasoning before it); [] if it says there is nothing; None if it is anything but ONE
    clear answer. Two lists, or one that was cut off, count as unclear on purpose: using
    part of a reply would lose the rest unnoticed."""
    if not isinstance(reply, str):
        return None
    body = reply.rsplit("</think>", 1)[-1]
    if "<think>" in body:
        return None  # cut off while still reasoning
    if _NO_FACTS.fullmatch(body):
        return []
    answers, pos = [], 0
    while start := _JSON_START.search(body, pos):
        try:
            value, pos = json.JSONDecoder().raw_decode(body, start.start())
        except (ValueError, RecursionError):
            return None
        if value != []:  # an empty list beside an answer is only a mention
            answers.append(value)
    return answers[0] if len(answers) == 1 else None


def _as_facts(answer: object) -> Optional[list[dict]]:
    if isinstance(answer, dict) and len(answer) == 1:
        answer = next(iter(answer.values()))  # {"facts": [...]}
    items = answer if isinstance(answer, list) else [answer]
    facts = [f for f in items if isinstance(f, dict)]
    complete = [f for f in facts if all(_triple(f))]
    return facts if complete and len(facts) == len(items) else None


Stored = tuple[tuple[str, str, str], str]


def _storable(facts: list[dict]) -> Optional[list[Stored]]:
    """Each fact and its text as they would be stored, secrets masked (the LLM's own
    wording too: rule P5), or None if one could not be stored as a note could: only
    some providers cap a reply, and a fact with nothing visible, too long once masked,
    or not valid Unicode is not one clear answer. The note is then kept (decision 14)."""
    out: list[Stored] = []
    for f in facts:
        fact = _triple(f)
        text = _word(f.get("text")) or " ".join(fact).strip()
        try:
            for part in (*fact, text):
                if part:
                    validate_text(part)  # cheap: before any regex runs
            if all(fact) and (safe := scrub_fact(*fact)) != fact:
                fact, text = safe, " ".join(safe)  # its wording would carry the secret
            else:
                text = redact(text)[0]
            for part in (*fact, text, " ".join(fact)):  # the whole fact, as set_fact checks
                check_size(part)
        except MemTreeError:
            return None
        out.append((fact, text))
    return out


def _triple(f: dict) -> tuple[str, str, str]:
    return _word(f.get("subject")), _word(f.get("predicate")), _word(f.get("object"))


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
    unless_true: bool = False,
) -> str:
    """Assert (subject, predicate, object) together with the memory that states it,
    as ONE write, and return that memory's id. The edge answers `recall`, the memory
    answers `search`, and the link between them is what retires both at once.
    `replace` ends the pair's other current values; with `unless_true`, not when the
    fact is already true. Both are decided under the write lock. Set explicitly
    (`replace` without `unless_true`), a fact that holds loses any end planned for it.

    A fact that is already true keeps its memory: a second copy would be linked to
    nothing and would outlive the fact."""
    at = validate_at(at)
    vec = embedder.embed([text])[0]  # slow, so before the lock
    store.admit(vec, embedder.model, embedder.dim)
    with immediate(store.con):
        now = tick(store.con)  # under the lock: see KnowledgeGraph.set_fact
        when = now if at is None else at
        kg.check_order(fact[0], fact[1], when, now)
        if replace and not (unless_true and kg.current(*fact, when)):
            kg.close_others(*fact, when)
        edge = kg.current(*fact, when)  # holding at `when`, maybe due to end later
        if edge is not None and replace and not unless_true:
            kg.clear_end(edge)  # set explicitly: newer than any end planned for it
            edge = kg.current(*fact, when)
        stated_by = store.get(edge["source_id"]) if edge and edge["source_id"] else None
        if stated_by is not None and (stated_by.invalid_at is None or stated_by.invalid_at > when):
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
            invalid_at=None if edge is None else edge["invalid_at"],
            ts=when,
        )
        if edge is not None:  # true, but no memory says so (saved before facts had one)
            kg.link(edge, mid)
        else:
            kg.assert_edge(*fact, when, mid)
        return mid
