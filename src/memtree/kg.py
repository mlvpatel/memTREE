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
import uuid
from typing import Callable, Optional

from .errors import FactOrderError
from .schema import clock, immediate, tick
from .store import cut_memory_short, extend_memory, retire_memory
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
        with immediate(self.con):
            now = tick(self.con)
            vf = now if valid_from is None else valid_from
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

    def _close(self, where: str, params: tuple, at: float, *, heal: bool = True) -> int:
        """Close the valid edges matching `where` (a fixed fragment), bring forward any
        end still ahead of `at` and now (a value due to end later is current too), and
        retire each memory that states nothing still open, at its latest fact's end:
        search reads memories, so one left behind would keep presenting the old fact as
        current. With `heal`, a future fact this voids gives back the end it set."""
        now = clock(self.con)
        match = " WHERE invalid_at IS NULL AND " + where
        sources = self.con.execute("SELECT DISTINCT source_id FROM edges" + match, params)
        stated_by = [r["source_id"] for r in sources if r["source_id"]]
        voided = self._voided(match, params, at, now) if heal else []
        closed = self.con.execute("UPDATE edges SET invalid_at=?" + match, (at, *params)).rowcount
        closed += self._cut_ends(where, params, at, ahead_of=now, heal=heal)
        for mid in stated_by:
            end = self._memory_end(mid, at)
            if end is not None:
                retire_memory(self.con, mid, end)
        for subject, predicate, start in voided:
            self._heal(subject, predicate, start, (where, params))
        return int(closed)

    def _voided(self, match: str, params: tuple, at: float, now: float) -> list[tuple]:
        """(subject, predicate, start) of the future-dated edges in `match` that ending
        at `at` would leave never having held."""
        rows = self.con.execute(
            "SELECT DISTINCT subject, predicate, valid_from FROM edges"
            + match
            + " AND valid_from >= ? AND valid_from > ?",
            (*params, at, now),
        )
        return [(r["subject"], r["predicate"], r["valid_from"]) for r in rows]

    def _heal(self, subject: str, predicate: str, start: float, exclude: tuple[str, tuple]) -> None:
        """A value due to begin at `start` turned out never to hold. While none does,
        each value a later one replaced there (`edge_succeeded` in history), newest
        first, gets back the end it had before, up to the pair's next start, and so does
        the memory stating it; one that holds from `start` again ends the rest there.
        An end set any other way stays, and so does a fact forgotten since (its end has
        moved). `exclude` (a fixed fragment) selects the edges the calling operation
        ends itself: those are never brought back. `start` is ahead, so no recorded
        history moves."""
        pair, held = (
            "subject=? AND predicate=?",
            " AND (invalid_at IS NULL OR invalid_at > valid_from)",
        )
        key = (subject, predicate, start)
        begins = "SELECT 1 FROM edges WHERE " + pair + " AND valid_from = ?" + held
        nxt = self.con.execute(
            "SELECT MIN(valid_from) AS v FROM edges WHERE " + pair + " AND valid_from > ?" + held,
            key,
        ).fetchone()["v"]
        succeeded = self.con.execute(
            "SELECT new_text FROM history WHERE mid=? AND event='edge_succeeded'"
            " ORDER BY rowid DESC",
            (f"edge:{subject}:{predicate}",),
        ).fetchall()
        for row in succeeded:
            if self.con.execute(begins, key).fetchone():
                return  # a value holds from `start`: it ends the rest there
            d = json.loads(row["new_text"] or "null")  # a purge leaves no body
            if not isinstance(d, dict) or d.get("at") != start:
                continue
            edge = self.con.execute(
                "SELECT rowid, source_id FROM edges WHERE "
                + pair
                + " AND object=? AND valid_from=? AND invalid_at=? AND NOT ("
                + exclude[0]
                + ")",
                (subject, predicate, d["object"], d["valid_from"], start, *exclude[1]),
            ).fetchone()
            if edge is None:  # ended again since, or ended by the caller
                continue
            ends = [e for e in (d["was"], nxt) if e is not None]
            end = min(ends) if ends else None
            self.con.execute("UPDATE edges SET invalid_at=? WHERE rowid=?", (end, edge["rowid"]))
            detail = {"object": d["object"], "was": start, "until": end}
            self._audit("edge_reopen", subject, predicate, detail, start)
            if edge["source_id"]:
                mend = self._memory_end(edge["source_id"], start)
                extend_memory(self.con, edge["source_id"], start, mend)

    def _memory_end(self, mid: str, at: float) -> Optional[float]:
        """When a memory stops being true: the latest end among the facts it states that
        held (`at` if none did), or None while one of them is still open."""
        return self.con.execute(
            "SELECT CASE WHEN COUNT(*) = COUNT(invalid_at) THEN"
            " COALESCE(MAX(CASE WHEN invalid_at > valid_from THEN invalid_at END), ?) END"
            " AS v FROM edges WHERE source_id=?",
            (at, mid),
        ).fetchone()["v"]

    def _close_edges(
        self, subject: str, predicate: str, obj: Optional[str], at: float, *, heal: bool = True
    ) -> int:
        if obj is None:
            closed = self._close("subject=? AND predicate=?", (subject, predicate), at, heal=heal)
        else:
            where = "subject=? AND predicate=? AND object=?"
            closed = self._close(where, (subject, predicate, obj), at, heal=heal)
        if closed:
            detail = {"object": obj, "at": at, "closed": closed}
            self._audit("edge_invalidate", subject, predicate, detail, at)
        return closed

    def check_order(self, subject: str, predicate: str, at: float, now: float) -> None:
        """Refuse a write that would overlap the pair's recorded history: one older than
        the newest fact that held, valid or not, or than the end of one, up to now. A fact
        closed before it began (forgotten while future-dated, or invalidated with an
        earlier date) never held, so it bounds nothing. An end still ahead is not history
        yet: `close_others` brings it forward instead. `now` is the clock reading the
        write's own time came from: read twice, a write at now would look older."""
        newest = self.con.execute(
            "SELECT MAX(MAX(valid_from, COALESCE(MIN(invalid_at, ?), valid_from))) AS v"
            " FROM edges WHERE subject=? AND predicate=?"
            " AND (invalid_at IS NULL OR invalid_at > valid_from)",
            (now, subject, predicate),
        ).fetchone()["v"]
        if newest is not None and at < newest:
            fix = (
                "it is dated in the future, so not current yet (the subject's timeline "
                "shows it, with its memory as source_id): if that is wrong, forget that "
                "memory (or invalidate the fact) first"
                if newest > now
                else "use query(at=...) to read history — never rewrite it"
            )
            raise FactOrderError(
                f"set_fact at={at} predates the recorded history of "
                f"({subject!r}, {predicate!r}), which runs to {newest}; {fix}",
                newest,
            )

    def current(self, subject: str, predicate: str, obj: str, at: float) -> Optional[sqlite3.Row]:
        """The edge for exactly this fact that holds at `at`, open or due to end later:
        a write at `at` keeps it as it is."""
        return self.con.execute(
            "SELECT * FROM edges WHERE subject=? AND predicate=? AND object=? "
            "AND valid_from <= ? AND (invalid_at IS NULL OR invalid_at > ?) "
            "ORDER BY valid_from DESC LIMIT 1",
            (subject, predicate, obj, at, at),
        ).fetchone()

    def link(self, edge: sqlite3.Row, source_id: str) -> None:
        """Point an edge that holds at the memory that states it, keeping its end."""
        self.con.execute(
            "UPDATE edges SET source_id=? "
            "WHERE subject=? AND predicate=? AND object=? AND valid_from=?",
            (source_id, edge["subject"], edge["predicate"], edge["object"], edge["valid_from"]),
        )
        detail = {"object": edge["object"], "valid_from": edge["valid_from"]}
        self._audit("edge_link", edge["subject"], edge["predicate"], detail, edge["valid_from"])

    def reopen(
        self, subject: str, predicate: str, obj: str, valid_from: float, source_id: Optional[str]
    ) -> None:
        """Make an existing edge valid and point it at the memory that states it."""
        self.con.execute(
            "UPDATE edges SET invalid_at=NULL, source_id=? "
            "WHERE subject=? AND predicate=? AND object=? AND valid_from=?",
            (source_id, subject, predicate, obj, valid_from),
        )
        detail = {"object": obj, "valid_from": valid_from}
        self._audit("edge_reopen", subject, predicate, detail, valid_from)

    def close_others(self, subject: str, predicate: str, obj: str, at: float) -> None:
        """End every current value of the pair except `obj`, and bring forward to `at`
        any other end still ahead of it: from `at` the pair has one value (rule T1).
        `obj` holding at `at` keeps its own planned end. Nothing is healed: the value
        written next starts at `at`."""
        if at > clock(self.con):  # a plan: say which values it ends, in case it is undone
            ending = self.con.execute(
                "SELECT object, valid_from, invalid_at FROM edges WHERE subject=? AND predicate=?"
                " AND valid_from <= ? AND NOT (object=? AND valid_from <= ?) AND ("
                " (invalid_at IS NULL AND object<>?) OR (invalid_at > ? AND invalid_at > valid_from))",
                (subject, predicate, at, obj, at, obj, at),
            ).fetchall()
            for e in ending:
                detail = {
                    "object": e["object"],
                    "valid_from": e["valid_from"],
                    "was": e["invalid_at"],
                    "by": obj,
                    "at": at,
                }
                self._audit("edge_succeeded", subject, predicate, detail, at)
        params = (subject, predicate, obj)
        closed = self._close("subject=? AND predicate=? AND object<>?", params, at, heal=False)
        if closed:
            detail = {"object": None, "at": at, "closed": closed}
            self._audit("edge_invalidate", subject, predicate, detail, at)
        self._cut_ends(
            "subject=? AND predicate=? AND NOT (object=? AND valid_from <= ?)",
            (subject, predicate, obj, at),
            at,
        )

    def _cut_ends(
        self,
        where: str,
        params: tuple,
        at: float,
        *,
        ahead_of: Optional[float] = None,
        heal: bool = False,
    ) -> int:
        """Bring forward to `at` every end later than `at` (and than `ahead_of`, so an
        end already past stays recorded) among the edges matching `where` (a fixed
        fragment) that held, and the end of each memory stating one. Returns how many.
        With `heal`, a future fact this voids gives back the end it set."""
        after = at if ahead_of is None else max(at, ahead_of)
        now = clock(self.con)
        due = self.con.execute(
            "SELECT rowid, subject, predicate, object, valid_from, invalid_at, source_id"
            " FROM edges WHERE " + where + " AND invalid_at > ? AND invalid_at > valid_from",
            (*params, after),
        ).fetchall()
        for e in due:
            self.con.execute("UPDATE edges SET invalid_at=? WHERE rowid=?", (at, e["rowid"]))
            detail = {"object": e["object"], "at": at, "was": e["invalid_at"]}
            self._audit("edge_invalidate", e["subject"], e["predicate"], detail, at)
            end = self._memory_end(e["source_id"], at) if e["source_id"] else None
            if end is not None:
                cut_memory_short(self.con, e["source_id"], end)
        if heal:
            for e in due:
                if e["valid_from"] >= at and e["valid_from"] > now:
                    self._heal(e["subject"], e["predicate"], e["valid_from"], (where, params))
        return len(due)

    def assert_edge(
        self, subject: str, predicate: str, obj: str, at: float, source_id: Optional[str]
    ) -> None:
        """Make `obj` true from `at`, alongside whatever else is current."""
        if not self._insert_edge(subject, predicate, obj, at, 1.0, source_id):
            # The exact (subject,predicate,obj,at) edge already exists (invalidated):
            # ON CONFLICT DO NOTHING would leave the fact out, so REOPEN it.
            self.reopen(subject, predicate, obj, at, source_id)

    def forget_memory(self, mid: str, *, at: Optional[float] = None) -> bool:
        """Retire a memory and close every fact it states, so `recall` stops too. One
        already due to end later ends now instead, and so do its facts."""
        at = validate_at(at)
        with immediate(self.con):
            now = tick(self.con)
            when = now if at is None else at
            if not (retire_memory(self.con, mid, when) or cut_memory_short(self.con, mid, when)):
                return False
            stated = self.con.execute(
                "SELECT * FROM edges WHERE source_id=? AND invalid_at IS NULL", (mid,)
            ).fetchall()
            for e in stated:
                self._close_edges(e["subject"], e["predicate"], e["object"], when, heal=False)
            self._cut_ends("source_id=?", (mid,), when, ahead_of=now)
            # Only now, with every fact it states ended: a value one of them was to
            # succeed runs on, but never one this memory states itself.
            voided = self.con.execute(
                "SELECT DISTINCT subject, predicate, valid_from FROM edges WHERE source_id=?"
                " AND valid_from > ? AND invalid_at <= valid_from",
                (mid, now),
            ).fetchall()
            for v in voided:
                self._heal(v[0], v[1], v[2], ("source_id=?", (mid,)))
            return True

    def outdated_until(self, subject: str, predicate: str, at: float) -> float:
        """How long a note dated `at`, refused as outdated, stays history: until the
        pair's next value began, and not at all if a value held at `at`. Either way it
        never shows beside a value."""
        held = self.con.execute(
            "SELECT 1 FROM edges WHERE subject=? AND predicate=? AND valid_from <= ?"
            " AND (invalid_at IS NULL OR invalid_at > ?) LIMIT 1",
            (subject, predicate, at, at),
        ).fetchone()
        if held is not None:
            return at
        row = self.con.execute(
            "SELECT MIN(valid_from) AS v FROM edges WHERE subject=? AND predicate=?"
            " AND valid_from > ? AND (invalid_at IS NULL OR invalid_at > valid_from)",
            (subject, predicate, at),
        ).fetchone()
        return at if row["v"] is None else float(row["v"])

    def invalidate(
        self, subject: str, predicate: str, obj: Optional[str] = None, *, at: Optional[float] = None
    ) -> int:
        at = validate_at(at)
        with immediate(self.con):
            now = tick(self.con)
            at = now if at is None else at
            return self._close_edges(subject, predicate, obj, at)

    def invalidate_predicate(self, predicate: str, *, at: Optional[float] = None) -> int:
        """Soft-invalidate every currently-valid edge with this predicate."""
        at = validate_at(at)
        with immediate(self.con):
            now = tick(self.con)
            at = now if at is None else at
            closed = self._close("predicate=?", (predicate,), at)
            if closed:
                detail = {"object": None, "at": at, "closed": closed}
                self._audit("edge_invalidate", "*", predicate, detail, at)
            return closed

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
        out-of-order WRITES would corrupt the timeline). If `obj` is ALREADY current
        it only ends the pair's other values.

        `source_id` is the memory that STATES this fact: it is retired when the last
        fact it states ends. To merely cite a memory, use `MemTree.set_fact(source=)`.

        Reads the current fact and then writes based on it, so the WHOLE sequence
        runs in one write transaction — concurrent writers that each closed "the
        current" fact and then inserted their own left the pair with several
        valid facts at once (rule T1)."""
        at = validate_at(at)
        with immediate(self.con):
            # "Now" is read under the lock: a writer that waited for it must not be
            # refused as older than the one it waited for.
            now = tick(self.con)
            when = now if at is None else at
            self.check_order(subject, predicate, when, now)
            self.close_others(subject, predicate, obj, when)
            if self.current(subject, predicate, obj, when) is None:
                self.assert_edge(subject, predicate, obj, when, source_id)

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
        at = clock(self.con) if at is None else at  # current = true now
        clause.append("valid_from<=? AND (invalid_at IS NULL OR invalid_at>?)")
        params += [at, at]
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
