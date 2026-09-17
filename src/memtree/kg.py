"""Temporal knowledge graph over the per-project `edges` table (bi-temporal).
Adapted from mempalace/knowledge_graph.py (MIT): valid_from/invalid_at edges,
supersede via invalidate (never delete), as-of queries, timeline.

Temporal integrity (rules T1/T2/T4):
- add_triple never overwrites: re-asserting an existing (s,p,o,valid_from) is a
  no-op, so a superseded edge can never be silently resurrected.
- set_fact rejects writes older than the latest fact for (s,p) — history is
  explored with as-of *reads*, never rewritten by out-of-order writes.
- every edge mutation is audited in `history` (rule T3).
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from typing import Callable, Optional

from .errors import MemTreeError
from .schema import immediate
from .validate import validate_at


def _toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


class KnowledgeGraph:
    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def _audit(self, event: str, subject: str, predicate: str, detail: dict, ts: float) -> None:
        self.con.execute(
            "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
            (
                uuid.uuid4().hex,
                f"edge:{subject}:{predicate}",
                event,
                None,
                json.dumps(detail, separators=(",", ":")),
                ts,
            ),
        )

    def add_triple(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        valid_from: Optional[float] = None,
        confidence: float = 1.0,
        source_id: Optional[str] = None,
    ) -> bool:
        """Insert an edge. Returns False (and changes nothing) if the exact
        (subject,predicate,object,valid_from) already exists — never resurrects."""
        valid_from = validate_at(valid_from, field="valid_from")
        vf = time.time() if valid_from is None else valid_from
        with immediate(self.con):
            return self._insert_edge(subject, predicate, obj, vf, confidence, source_id)

    # ---- commit-free primitives: callers own the transaction ----
    def _insert_edge(
        self,
        subject: str,
        predicate: str,
        obj: str,
        vf: float,
        confidence: float,
        source_id: Optional[str],
    ) -> bool:
        cur = self.con.execute(
            "INSERT INTO edges"
            "(subject,predicate,object,valid_from,invalid_at,confidence,source_id)"
            " VALUES(?,?,?,?,?,?,?)"
            " ON CONFLICT(subject,predicate,object,valid_from) DO NOTHING",
            (subject, predicate, obj, vf, None, confidence, source_id),
        )
        inserted = bool(cur.rowcount)
        if inserted:
            self._audit("edge_add", subject, predicate, {"object": obj, "valid_from": vf}, vf)
        return inserted

    def _close_edges(self, subject: str, predicate: str, obj: Optional[str], at: float) -> int:
        if obj is None:
            cur = self.con.execute(
                "UPDATE edges SET invalid_at=? "
                "WHERE subject=? AND predicate=? AND invalid_at IS NULL",
                (at, subject, predicate),
            )
        else:
            cur = self.con.execute(
                "UPDATE edges SET invalid_at=? WHERE subject=? AND predicate=? AND object=? "
                "AND invalid_at IS NULL",
                (at, subject, predicate, obj),
            )
        if cur.rowcount:
            self._audit(
                "edge_invalidate",
                subject,
                predicate,
                {"object": obj, "at": at, "closed": cur.rowcount},
                at,
            )
        return int(cur.rowcount)

    def invalidate(
        self, subject: str, predicate: str, obj: Optional[str] = None, *, at: Optional[float] = None
    ) -> int:
        at = validate_at(at)
        at = time.time() if at is None else at
        with immediate(self.con):
            return self._close_edges(subject, predicate, obj, at)

    def invalidate_predicate(self, predicate: str, *, at: Optional[float] = None) -> int:
        """Soft-invalidate every currently-valid edge with this predicate."""
        at = validate_at(at)
        at = time.time() if at is None else at
        with immediate(self.con):
            cur = self.con.execute(
                "UPDATE edges SET invalid_at=? WHERE predicate=? AND invalid_at IS NULL",
                (at, predicate),
            )
            if cur.rowcount:
                self._audit(
                    "edge_invalidate",
                    "*",
                    predicate,
                    {"object": None, "at": at, "closed": cur.rowcount},
                    at,
                )
            return int(cur.rowcount)

    def set_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        at: Optional[float] = None,
        source_id: Optional[str] = None,
    ) -> None:
        """Supersede: close the current (subject,predicate) fact then assert `obj`
        as valid from `at` — both kept. Guarantees exactly one valid fact for the
        pair afterward (rule T1: the current fact is never lost or corrupted).

        Rejects `at` older than the newest fact (as-of READS explore history;
        out-of-order WRITES would corrupt the timeline). A no-op only when `obj`
        is ALREADY the current valid fact.

        Reads the current fact and then writes based on it, so the WHOLE sequence
        runs in one write transaction — concurrent writers that each closed "the
        current" fact and then inserted their own left the pair with several
        valid facts at once (rule T1)."""
        at = validate_at(at)
        at = time.time() if at is None else at
        with immediate(self.con):
            # Ordering guard against the newest edge for the pair (valid or not).
            newest = self.con.execute(
                "SELECT MAX(valid_from) AS v FROM edges WHERE subject=? AND predicate=?",
                (subject, predicate),
            ).fetchone()["v"]
            if newest is not None and at < newest:
                raise MemTreeError(
                    f"set_fact at={at} predates the latest fact for "
                    f"({subject!r}, {predicate!r}) at {newest}; "
                    "use query(at=...) to read history — never rewrite it"
                )

            # No-op only if obj is already the CURRENT (valid) fact — not merely
            # the newest row, which may be an already-invalidated edge.
            already_current = self.con.execute(
                "SELECT 1 FROM edges "
                "WHERE subject=? AND predicate=? AND object=? AND invalid_at IS NULL",
                (subject, predicate, obj),
            ).fetchone()
            if already_current is not None:
                return

            self._close_edges(subject, predicate, None, at)
            if not self._insert_edge(subject, predicate, obj, at, 1.0, source_id):
                # The exact (subject,predicate,obj,at) edge already exists
                # (invalidated): ON CONFLICT DO NOTHING would leave the pair with
                # ZERO valid facts, so REOPEN it — obj becomes current from `at`.
                self.con.execute(
                    "UPDATE edges SET invalid_at=NULL, source_id=? "
                    "WHERE subject=? AND predicate=? AND object=? AND valid_from=?",
                    (source_id, subject, predicate, obj, at),
                )
                self._audit(
                    "edge_reopen", subject, predicate, {"object": obj, "valid_from": at}, at
                )

    def query(
        self,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        at: Optional[float] = None,
    ) -> list[dict]:
        at = validate_at(at)
        clause = ["1=1"]
        params: list = []
        if subject:
            clause.append("subject=?")
            params.append(subject)
        if predicate:
            clause.append("predicate=?")
            params.append(predicate)
        if at is not None:
            clause.append("valid_from<=? AND (invalid_at IS NULL OR invalid_at>?)")
            params += [at, at]
        else:
            clause.append("invalid_at IS NULL")
        # clause = fixed fragments; newest-first with a stable rowid tie-break so
        # recall_facts()[0] is deterministic when valid_from values collide.
        sql = (
            "SELECT * FROM edges WHERE "
            + " AND ".join(clause)
            + " ORDER BY valid_from DESC, rowid DESC"
        )
        rows = self.con.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def timeline(self, subject: str) -> list[dict]:
        rows = self.con.execute(
            "SELECT * FROM edges WHERE subject=? ORDER BY valid_from, rowid", (subject,)
        ).fetchall()
        return [dict(r) for r in rows]


def kg_boost_fn(kg: KnowledgeGraph) -> Callable[[str], dict]:
    """Boost memories linked (source_id) to entities mentioned in the query."""

    def boost(query: str) -> dict:
        qt = _toks(query)
        out: dict[str, float] = {}
        for e in kg.query():  # currently-valid edges
            if not e.get("source_id"):
                continue
            if _toks(e["subject"]) & qt or _toks(e["object"]) & qt:
                out[e["source_id"]] = 1.0
        return out

    return boost
