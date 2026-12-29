"""Per-project SQLite store.

Invariants enforced here:
- one <project>.db per project (physical isolation)
- parameterized SQL only
- NO DELETE in write paths — `forget` sets invalid_at (supersede, don't overwrite);
  the sole exception is the audited `purge` admin path
- one (model, dim) per DB (embedder-identity guard)
Adapts the mempalace/backends/base.py (MIT) collection contract + check_embedder_identity,
and the mem0/memory/storage.py (Apache-2.0) history-table idea.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import sqlite3
import sys
import time
import uuid
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .errors import DimensionMismatchError, EmbedderIdentityMismatchError, MemTreeError
from .lexical import fts_match_query
from .project import dropped_log, project_db_path, restrict_db_files
from .schema import apply_schema, clock, immediate, tick
from .validate import validate_at

try:  # optional: extra `np`, and the bge-m3 / bge-small backends bring it
    import numpy as np
except ImportError:  # pragma: no cover - the dev group installs it
    np = None  # type: ignore[assignment]


def _encode(vec: Optional[list[float]]) -> Optional[bytes]:
    return array("f", vec).tobytes() if vec is not None else None


def _decode(blob: Optional[bytes]) -> Optional[list[float]]:
    if blob is None:
        return None
    a = array("f")
    try:
        a.frombytes(blob)
    except ValueError:
        return None  # truncated / corrupt BLOB — skip the row
    return list(a)


def _sized(blob: object, size: int) -> bool:
    """A float32 vector blob of exactly `size` bytes; text or a short blob is corrupt."""
    return isinstance(blob, bytes) and len(blob) == size


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


@dataclass(frozen=True)
class Record:
    id: str
    project: str
    tier: str
    text: str
    model: Optional[str]
    dim: Optional[int]
    entities: list
    valid_from: float
    invalid_at: Optional[float]
    source: Optional[str]
    ts: float
    score: float = 0.0


def _to_record(row: sqlite3.Row, score: float = 0.0) -> Record:
    return Record(
        id=row["id"],
        project=row["project"],
        tier=row["tier"],
        text=row["text"],
        model=row["model"],
        dim=row["dim"],
        entities=json.loads(row["entities"]) if row["entities"] else [],
        valid_from=row["valid_from"],
        invalid_at=row["invalid_at"],
        source=row["source"],
        ts=row["ts"],
        score=score,
    )


# `proposed`: a pin a model asked for over MCP; it loads nowhere until the user approves
# it with `memtree core --approve` (decision 27).
TIERS = ("episodic", "semantic", "procedural", "core", "observation", "proposed")
# Pinned (`core`) memories load into every session, so their current total is capped
# (decision 21): about 1k tokens.
CORE_LIMIT = 4_000
EMBED_BATCH = 32  # memories embedded per model call when filling missing vectors
_PURGED_FACT = "edge:purged"  # stands in for a purged fact's `edge:subject:predicate`

BUSY_TIMEOUT_S = 5.0  # how long a write waits for another process's write lock
_WAL_ATTEMPTS = 50
_WAL_RETRY_DELAY_S = 0.02  # 50 x 20ms = 1s budget, far longer than a first write


def _journal_mode(con: sqlite3.Connection) -> str:
    return str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower()


def _enable_wal(con: sqlite3.Connection) -> None:
    """Put the db in WAL mode, tolerating a concurrent first open.

    journal_mode belongs to the *database*, so only the first connection
    converts it — and that conversion needs an exclusive lock. While another
    connection holds a write lock SQLite answers SQLITE_BUSY **immediately**,
    skipping the busy handler (waiting could deadlock), so a plain
    `PRAGMA journal_mode=WAL` loses that race and fails the open. Retry briefly
    and accept WAL set by whichever connection won.
    """
    last: Optional[sqlite3.OperationalError] = None
    for _ in range(_WAL_ATTEMPTS):
        if _journal_mode(con) == "wal":
            return
        try:
            con.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError as e:
            last = e
            time.sleep(_WAL_RETRY_DELAY_S)
    if _journal_mode(con) != "wal" and last is not None:
        raise last


def retire_memory(con: sqlite3.Connection, mid: str, at: float) -> bool:
    """Supersede one memory, audited; False if it is unknown or already retired.
    Caller owns the transaction."""
    cur = con.execute(
        "UPDATE memories SET invalid_at=? WHERE id=? AND invalid_at IS NULL", (at, mid)
    )
    if not cur.rowcount:
        return False
    con.execute(
        "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
        (uuid.uuid4().hex, mid, "invalidate", None, None, at),
    )
    _end_observations(con, mid, at)
    return True


def cut_memory_short(con: sqlite3.Connection, mid: str, at: float) -> bool:
    """Bring a memory's end, if it is later than `at`, forward to `at`, audited with the
    old end; False if there was none. Caller owns the transaction."""
    row = con.execute("SELECT invalid_at FROM memories WHERE id=? AND invalid_at>?", (mid, at))
    was = row.fetchone()
    if was is None:
        return False
    con.execute("UPDATE memories SET invalid_at=? WHERE id=?", (at, mid))
    con.execute(
        "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
        (uuid.uuid4().hex, mid, "invalidate", None, json.dumps({"was": was["invalid_at"]}), at),
    )
    _end_observations(con, mid, at)
    return True


def _end_observations(con: sqlite3.Connection, mid: str, at: float) -> None:
    """A conclusion outlives none of its grounds: each observation the LLM wrote with
    `mid` in front of it, cited or not, ends at `at` too, if it held later (decision 24).
    Caller owns the transaction."""
    drawn = con.execute("SELECT obs_id FROM grounds WHERE source_id=?", (mid,)).fetchall()
    for (obs,) in drawn:
        if not retire_memory(con, obs, at):
            cut_memory_short(con, obs, at)


def extend_memory(con: sqlite3.Connection, mid: str, since: float, end: Optional[float]) -> None:
    """Move a memory's end later, to `end` (None: current again), audited with the old
    end, if it ended at or after `since`: one forgotten before then stays forgotten.
    Caller owns the transaction."""
    row = con.execute(
        "SELECT invalid_at FROM memories WHERE id=? AND invalid_at >= ?", (mid, since)
    ).fetchone()
    if row is None or (end is not None and end <= row["invalid_at"]):
        return
    con.execute("UPDATE memories SET invalid_at=? WHERE id=?", (end, mid))
    con.execute(
        "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
        (
            uuid.uuid4().hex,
            mid,
            "restore",
            None,
            json.dumps({"was": row["invalid_at"]}),
            clock(con),
        ),
    )


class Store:
    def __init__(self, project: str):
        self.project = project
        self.path: Path = project_db_path(project)
        self.con = sqlite3.connect(str(self.path), timeout=BUSY_TIMEOUT_S)
        self.con.row_factory = sqlite3.Row
        # WAL: readers don't block the writer (concurrent CLI + MCP host on one db)
        _enable_wal(self.con)
        apply_schema(self.con)
        restrict_db_files(self.path)  # memories are private to this user

    def checkpoint(self) -> None:
        """Fold the WAL back into the main .db file. WAL mode means recent writes
        can live ONLY in `<path>-wal` until this runs — a plain `cp <project>.db`
        without it can silently miss them. Call before any file-level backup.
        Raises if another process kept it from finishing: SQLite only reports that
        in the result, and the file is then NOT safe to copy."""
        busy = self.con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
        if busy:
            raise MemTreeError(
                "the store is in use by another process, so recent writes are not all in the "
                ".db file yet; close other memtree processes and try again"
            )

    def ensure_identity(self, model: Optional[str], dim: Optional[int]) -> None:
        if model is None or dim is None:
            return
        want = f"{model}:{dim}"
        row = self.con.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row is None:
            # Concurrent first-writes: one write transaction (never a read lock
            # upgraded mid-flight, which SQLite refuses immediately), so only one
            # INSERT wins; the rest no-op then re-read inside the same lock.
            # Same (model, dim) → ok; mismatch still raises.
            with immediate(self.con):
                self.con.execute(
                    "INSERT INTO meta(key,value) VALUES('embedder',?) ON CONFLICT(key) DO NOTHING",
                    (want,),
                )
                row = self.con.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if row is None:
            raise EmbedderIdentityMismatchError("embedder identity missing after insert")
        self.check_identity(model, dim)

    def check_identity(self, model: Optional[str], dim: Optional[int]) -> None:
        """Refuse an embedder this store was not built with (rule S1). Reads need
        this as much as writes: vectors from another model never match, so without
        it every search says "(no memory)" over a store that is full. Unlike
        `ensure_identity` it never sets the identity — a read must not lock one."""
        have, want = self.embedder_identity(), f"{model}:{dim}"
        if have is not None and have != want:
            raise EmbedderIdentityMismatchError(
                f"this store was embedded with {have}, but the running embedder is {want}, "
                "so it cannot be searched or added to. Its memories are intact: restore the "
                "original embedder, or run `memtree reembed` to switch the store on purpose"
            )

    # ---- writes ----
    def add(
        self,
        text: str,
        *,
        tier: str = "episodic",
        embedding: Optional[list[float]] = None,
        model: Optional[str] = None,
        dim: Optional[int] = None,
        entities: Optional[list] = None,
        source: Optional[str] = None,
        valid_from: Optional[float] = None,
        invalid_at: Optional[float] = None,
        ts: Optional[float] = None,
    ) -> str:
        """Store one memory. With `invalid_at` it is history from the start: only an
        as-of read finds it. A repeat that adds nothing returns the earliest copy's id:
        the same text, tier, source and entities, a vector if it has one, already true
        from no later and with no end, and not a fact's memory (forgetting the note would
        end the fact). Copies would crowd every other match out of a search. The id is
        then shared: forgetting it forgets the note for everyone who saved it."""
        # Validate BEFORE taking any lock: a bad value never reaches SQL, and a
        # refusal cannot leave a transaction open.
        valid_from = validate_at(valid_from, field="valid_from")
        invalid_at = validate_at(invalid_at, field="invalid_at")
        ts = validate_at(ts, field="ts")
        self.admit(embedding, model, dim)
        with immediate(self.con):
            if invalid_at is None:
                start = clock(self.con) if valid_from is None else valid_from
                # ponytail: compares text across the tier's rows under the write lock
                # (~46 ms an add at 50k rows); index a hash of the text if adds slow down.
                same = self.con.execute(
                    "SELECT id FROM memories m WHERE text=? AND tier=? AND source IS ?"
                    " AND entities=? AND (embedding IS NULL)=?"
                    " AND valid_from <= ? AND invalid_at IS NULL"
                    " AND NOT EXISTS (SELECT 1 FROM edges WHERE source_id=m.id)"
                    " ORDER BY valid_from, rowid LIMIT 1",
                    (text, tier, source, json.dumps(entities or []), embedding is None, start),
                ).fetchone()
                if same is not None:
                    return str(same["id"])
            return self.insert(
                text,
                tier=tier,
                embedding=embedding,
                model=model,
                dim=dim,
                entities=entities,
                source=source,
                valid_from=valid_from,
                invalid_at=invalid_at,
                ts=ts,
            )

    def admit(
        self, embedding: Optional[list[float]], model: Optional[str], dim: Optional[int]
    ) -> None:
        """What must hold before the write lock is taken: the vector has the size it
        claims, and the store accepts this embedder (the first write sets it)."""
        if embedding is not None and dim is not None and len(embedding) != dim:
            raise DimensionMismatchError(f"embedding length {len(embedding)} != declared dim {dim}")
        self.ensure_identity(model, dim)

    def insert(
        self,
        text: str,
        *,
        tier: str,
        embedding: Optional[list[float]],
        model: Optional[str],
        dim: Optional[int],
        entities: Optional[list],
        source: Optional[str],
        valid_from: Optional[float],
        ts: Optional[float],
        invalid_at: Optional[float] = None,
    ) -> str:
        """`add` for a caller that already holds the write transaction (after `admit`),
        so the memory lands together with whatever else that caller writes. Row, index
        entry and audit row are one fact about the world: all land or none do."""
        if model is not None and dim is not None:
            # Again, under the lock: another process may have re-embedded the
            # store since, and this vector could then never be found.
            self.check_identity(model, dim)
        mid = uuid.uuid4().hex
        now = tick(self.con)
        if tier == "core" and (invalid_at is None or invalid_at > now):
            self._check_core_room(len(text), now)
        vf = now if valid_from is None else valid_from
        t = now if ts is None else ts
        self.con.execute(
            "INSERT INTO memories"
            "(id,project,tier,text,embedding,model,dim,entities,valid_from,invalid_at,source,ts)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                mid,
                self.project,
                tier,
                text,
                _encode(embedding),
                model,
                dim,
                json.dumps(entities or []),
                vf,
                invalid_at,
                source,
                t,
            ),
        )
        self.con.execute("INSERT INTO memories_fts(mid,text) VALUES(?,?)", (mid, text))
        self.con.execute(
            "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
            (uuid.uuid4().hex, mid, "add", None, text, t),
        )
        return mid

    def _check_core_room(self, size: int, now: float) -> None:
        """Pins that hold now or later, plus this one, must fit CORE_LIMIT. Called under
        the write lock, so two concurrent pins cannot both get past it."""
        # Counted in Python: SQLite's LENGTH() stops at the first NUL.
        used = sum(
            len(t)
            for (t,) in self.con.execute(
                "SELECT text FROM memories"
                " WHERE tier='core' AND (invalid_at IS NULL OR invalid_at > ?)",
                (now,),
            )
        )
        if used + size > CORE_LIMIT:
            raise MemTreeError(
                f"pinned memories would hold {used + size:,} characters, over the "
                f"{CORE_LIMIT:,} limit; forget a pin first (memory_core lists them)"
            )

    def record_folder(self, folder: Path) -> None:
        """Note that an MCP server bound to this store was launched in `folder`: a capture
        hook trusts a project name from that folder's `.mcp.json` only then (decision 22)."""
        with immediate(self.con):
            self.con.execute(
                "INSERT INTO meta(key,value) VALUES(?,'1') ON CONFLICT(key) DO NOTHING",
                (f"folder:{folder}",),
            )

    def has_folder(self, folder: Path) -> bool:
        row = self.con.execute("SELECT 1 FROM meta WHERE key=?", (f"folder:{folder}",))
        return row.fetchone() is not None

    def grounds(self, mid: str) -> tuple[list[str], list[str]]:
        """The memories an observation cites, and the others the LLM was shown with them.
        Both empty for any other memory."""
        rows = self.con.execute(
            "SELECT source_id, cited FROM grounds WHERE obs_id=? ORDER BY rowid", (mid,)
        ).fetchall()
        cited = [r["source_id"] for r in rows if r["cited"]]
        return cited, [r["source_id"] for r in rows if not r["cited"]]

    def core(self) -> list[Record]:
        """The pins that hold now, oldest first (decision 21)."""
        return self._tier_now("core")

    def proposed(self) -> list[Record]:
        """The pins a model proposed that still await the user, oldest first."""
        return self._tier_now("proposed")

    def _tier_now(self, tier: str) -> list[Record]:
        clause, params = self._valid_clause(None)
        sql = f"SELECT * FROM memories WHERE tier=? AND {clause} ORDER BY valid_from, rowid"
        return [_to_record(r) for r in self.con.execute(sql, [tier, *params])]

    def approve_pin(self, mid: str) -> str:
        """Make a proposed pin a pin (decision 27): a new `core` memory with its text,
        source and vector, while the proposal ends. Supersede, not overwrite (rule T1):
        both are audited in one transaction, and the pin limit applies here as to any pin."""
        with immediate(self.con):
            row = self.con.execute(
                "SELECT * FROM memories WHERE id=? AND tier='proposed' AND invalid_at IS NULL",
                (mid,),
            ).fetchone()
            if row is None:
                raise MemTreeError(
                    f"{mid!r} is not a proposed pin awaiting approval (`memtree core` lists them)"
                )
            pin = self.insert(
                row["text"],
                tier="core",
                embedding=_decode(row["embedding"]),
                model=row["model"],
                dim=row["dim"],
                entities=json.loads(row["entities"] or "[]"),
                source=row["source"],
                valid_from=None,
                ts=None,
            )
            retire_memory(self.con, mid, clock(self.con))
        return pin

    def invalidate(self, mid: str, *, at: Optional[float] = None) -> bool:
        """Retire a memory that states no facts, or end it sooner if it was due to end
        later; False if it had already ended. One that states facts is forgotten with
        them (`MemTree.forget`): retired alone, search would drop what recall keeps."""
        at = validate_at(at)
        with immediate(self.con):
            now = tick(self.con)
            when = now if at is None else at
            # Ended as of now, whatever `at` says: a recorded end is history, never moved.
            # In SQL: a store from before validation can hold text there, read as later.
            row = self.con.execute(
                "SELECT invalid_at IS NULL OR invalid_at > ? AS open FROM memories WHERE id=?",
                (now, mid),
            ).fetchone()
            if row is None or not row["open"]:
                return False
            if self.con.execute("SELECT 1 FROM edges WHERE source_id=?", (mid,)).fetchone():
                raise MemTreeError(
                    f"memory {mid} states facts: forget it with MemTree.forget, which ends them too"
                )
            return retire_memory(self.con, mid, when) or cut_memory_short(self.con, mid, when)

    def purge(self, mid: str) -> bool:
        """Remove every copy of one memory's text — the ONE audited exception to
        "supersede, never delete" (rule T2).

        `forget` is the normal path: it supersedes and keeps the row readable
        forever. That is wrong for a secret that slipped past the redactor, and
        the text lives in more places than the row: the FTS index, the history
        bodies, the facts this memory states, and other memories with the same
        text or stating the same fact (one that was true twice has two, and search
        shows only the current one), and observations drawn from any of them, which may
        repeat it (decision 24). All of it goes, and citations of it are
        cleared; the audit trail stays as content-free tombstones (sha256), and
        checkpoint + VACUUM rewrite the file so the freed pages cannot be read
        back. Other facts about the same subject are untouched.

        Admin-only: the CLI requires --yes and MCP does not expose it, so a
        prompt-injected model can never destroy memory.
        """
        if not mid:
            raise MemTreeError("purge requires a memory id")
        with immediate(self.con):
            row = self.con.execute("SELECT text FROM memories WHERE id=?", (mid,)).fetchone()
            if row is None:
                unfinished = self.con.execute(
                    "SELECT 1 FROM history WHERE mid=? AND event='purge'", (mid,)
                ).fetchone()
        if row is None:
            if unfinished:
                self._erase_freed_pages()
            return unfinished is not None
        with immediate(self.con):
            facts = self.con.execute(
                "SELECT DISTINCT subject, predicate, object FROM edges "
                "WHERE source_id IN (SELECT id FROM memories WHERE text=?)",
                (row["text"],),
            ).fetchall()
            copies = self.con.execute("SELECT id, text FROM memories WHERE text=?", (row["text"],))
            doomed = {r["id"]: r["text"] for r in copies}
            for fact in facts:
                stating = self.con.execute(
                    "SELECT id, text FROM memories WHERE id IN (SELECT source_id FROM edges "
                    "WHERE subject=? AND predicate=? AND object=?)",
                    tuple(fact),
                )
                doomed = {**doomed, **{r["id"]: r["text"] for r in stating}}
            drawn = self.con.execute(  # they may repeat it (decision 24)
                "SELECT id, text FROM memories WHERE id IN (SELECT obs_id FROM grounds"
                " WHERE source_id IN (SELECT value FROM json_each(?)))",
                (json.dumps(list(doomed)),),
            )
            doomed = {**doomed, **{r["id"]: r["text"] for r in drawn}}
            for copy, text in doomed.items():
                self.con.execute("DELETE FROM memories WHERE id=?", (copy,))
                self.con.execute("DELETE FROM memories_fts WHERE mid=?", (copy,))
                self.con.execute("UPDATE edges SET source_id=NULL WHERE source_id=?", (copy,))
                self.con.execute("UPDATE memories SET source=NULL WHERE source=?", (copy,))
                self.con.execute("DELETE FROM grounds WHERE ? IN (obs_id, source_id)", (copy,))
                self.con.execute(
                    "UPDATE history SET old_text=NULL, new_text=NULL WHERE mid=?", (copy,)
                )
                self._tombstone(copy, text)
            for fact in facts:
                self.con.execute(
                    "DELETE FROM edges WHERE subject=? AND predicate=? AND object=?", tuple(fact)
                )
                self._blank_fact_history(*fact)
                self._tombstone(_PURGED_FACT, " ".join(fact))
            # A capture hook's pending prompt may hold what is being purged; blank them
            # all (decision 22): at worst a turn in flight loses its pairing.
            self.con.execute(
                "UPDATE meta SET value=? WHERE key LIKE 'pending:%'",
                (json.dumps({"prompt": None, "used": True}),),
            )
            # FTS5 keeps a deleted row's postings — the secret's own tokens — in
            # its segments until they are merged.
            self.con.execute("INSERT INTO memories_fts(memories_fts) VALUES('optimize')")
        self._erase_freed_pages()
        return True

    def _erase_freed_pages(self) -> None:
        """Outside the transaction: VACUUM cannot run inside one. Checkpoint first so no
        old page survives in the sidecar, then again AFTER the VACUUM — in WAL mode the
        rebuilt db lands in the WAL, so without the second fold the freed pages stay
        readable in the main file. Raises if a reader kept the old pages on disk."""
        try:
            self.checkpoint()
            self.con.execute("VACUUM")
            self.checkpoint()
        except (MemTreeError, sqlite3.OperationalError) as e:
            raise MemTreeError(
                "the memory is removed, but another process has the store open, so its old "
                "bytes are still on disk. Close other memtree processes and run the same "
                "purge again to erase them"
            ) from e
        restrict_db_files(self.path)  # VACUUM rewrites the file

    def _tombstone(self, mid: str, text: str) -> None:
        digest = hashlib.sha256(text.encode()).hexdigest()
        self.con.execute(
            "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
            (uuid.uuid4().hex, mid, "purge", None, f"sha256:{digest}", time.time()),
        )

    def _blank_fact_history(self, subject: str, predicate: str, obj: str) -> None:
        """Empty a purged fact's audit rows, keeping that they happened. Their `mid`
        spells out the subject and predicate, so it goes too, unless it also belongs to
        a fact that stays: same names, or others that spell the same key (`a:b`+`c` and
        `a`+`b:c`, or a subject `*`)."""
        blank = "UPDATE history SET mid=?, old_text=NULL, new_text=NULL WHERE mid=?"
        pair = f"edge:{subject}:{predicate}"
        self.con.execute(  # as the fact, or as the value planned to replace another
            blank + " AND ? IN (json_extract(new_text,'$.object'), json_extract(new_text,'$.by'))",
            (_PURGED_FACT, pair, obj),
        )
        for key in (pair, f"edge:*:{predicate}"):
            in_use = self.con.execute(
                "SELECT 1 FROM edges WHERE ? IN "
                "('edge:' || subject || ':' || predicate, 'edge:*:' || predicate)",
                (key,),
            ).fetchone()
            if in_use is None:
                self.con.execute(blank, (_PURGED_FACT, key))

    # ---- reads ----
    def get(self, mid: str) -> Optional[Record]:
        row = self.con.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
        return _to_record(row) if row else None

    def dropped_captures(self) -> int:
        """Turns a capture hook could not store because the store stayed busy."""
        try:
            return dropped_log(self.project).read_bytes().count(b"\n")
        except FileNotFoundError:
            return 0

    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]

    def _valid_clause(self, at: Optional[float]) -> tuple[str, list]:
        at = clock(self.con) if at is None else at  # current = true now
        return "valid_from<=? AND (invalid_at IS NULL OR invalid_at>?)", [at, at]

    def vector_candidates(
        self,
        query_vec: list[float],
        k: int,
        *,
        tier: Optional[str] = None,
        at: Optional[float] = None,
    ) -> list[tuple[str, float]]:
        scores = self.vector_scores(query_vec, tier=tier, at=at)
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])  # stable on ties

    def vector_scores(
        self,
        query_vec: list[float],
        *,
        tier: Optional[str] = None,
        at: Optional[float] = None,
    ) -> dict[str, float]:
        """Cosine of the query with every memory valid at `at`, in row order. A corrupt
        blob or one of another size is skipped, never aborting the scan (dim-lie)."""
        clause, params = self._valid_clause(at)
        sql = f"SELECT id, embedding FROM memories WHERE {clause} AND embedding IS NOT NULL"
        if tier:
            sql += " AND tier=?"
            params = params + [tier]
        size = 4 * len(query_vec)  # float32 bytes
        rows = [(r[0], r[1]) for r in self.con.execute(sql, params) if _sized(r[1], size)]
        if not rows:
            return {}
        if np is None:
            return {mid: cosine(query_vec, _decode(blob) or []) for mid, blob in rows}
        m = np.frombuffer(b"".join(b for _, b in rows), dtype=np.float32).reshape(len(rows), -1)
        q = np.asarray(query_vec, dtype=np.float32)
        # float32 like the blobs; a vector no embedder makes (inf, NaN, ~1e20 parts) scores
        # 0 here without a warning, where pure Python may give NaN. No interface takes one.
        with np.errstate(all="ignore"):
            norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
            sims = np.where(norms > 0, (m @ q) / norms, 0.0)  # cosine of unit vectors
        return dict(zip((mid for mid, _ in rows), sims.tolist()))

    def fts_candidates(
        self,
        query: str,
        k: int,
        *,
        tier: Optional[str] = None,
        at: Optional[float] = None,
    ) -> list[tuple[str, float]]:
        match = fts_match_query(query)  # OR of stopword-filtered content terms
        if not match:
            return []
        # Join memories so superseded/off-tier rows never consume the LIMIT window
        # (parity with vector_candidates — FTS rows are kept forever by design).
        clause, params = self._valid_clause(at)
        sql = (
            "SELECT memories_fts.mid AS mid, bm25(memories_fts) AS b FROM memories_fts "
            "JOIN memories ON memories.id = memories_fts.mid "
            f"WHERE memories_fts MATCH ? AND {clause}"
        )
        qparams: list = [match, *params]
        if tier:
            sql += " AND tier=?"
            qparams.append(tier)
        sql += " ORDER BY b LIMIT ?"
        qparams.append(k)
        try:
            rows = self.con.execute(sql, qparams).fetchall()
        except sqlite3.OperationalError:
            return []  # malformed FTS query -> no lexical hits (fail-closed)
        return [(r["mid"], -float(r["b"])) for r in rows]  # bm25 lower=better -> negate

    def reembed(self, embedder) -> int:
        """Migrate the whole DB to a new embedder: re-encode every memory's vector
        and update the (model, dim) identity. Text/validity/history are untouched
        (embeddings are an index artifact, not content — no supersede needed).

        Never onto a stub that merely stands in for a missing backend: that would
        downgrade the store because of an install problem, and MCP exposes this."""
        missing = getattr(embedder, "fallback_for", None)
        if missing:
            raise MemTreeError(
                f"refusing to re-embed onto the offline stub: {missing!r} is unavailable and "
                "the stub is only standing in for it. Install that backend, or set "
                "MEMTREE_EMBED=stub to choose the stub on purpose"
            )
        vecs: dict[str, list[float]] = {}  # memory id -> its new vector
        while True:
            # Running the model is slow, so it happens unlocked; go round again for
            # whatever other processes added in the meantime.
            todo = self._texts_except(vecs)
            if todo:
                new = embedder.embed(list(todo.values()))
                vecs = {**vecs, **dict(zip(todo, new, strict=True))}
                continue
            if not embedder.dim:  # lazy-dim backends (e.g. Ollama) on an empty DB
                embedder.embed(["memtree identity probe"])
            with immediate(self.con):
                if self._texts_except(vecs):
                    continue  # one slipped in before the lock: embed it, then try again
                self._write_vectors(vecs, embedder.model, embedder.dim)
            return len(vecs)

    def embed_missing(self, embedder, *, batch: int = EMBED_BATCH) -> int:
        """Give each memory stored without a vector (a hook's capture, decision 22) one
        from `embedder`, in batches, and return how many. A fused score needs the vector
        to pass the refusal threshold, so search runs this first. Never with a stub
        standing in for a missing backend: the store would be locked to the stub."""
        missing = getattr(embedder, "fallback_for", None)
        if missing:
            n = self.con.execute("SELECT COUNT(*) FROM memories WHERE embedding IS NULL")
            left = n.fetchone()[0]
            if left:
                print(
                    f"memTREE: {left} memories have no vector, so search cannot find them "
                    f"until {missing!r} is installed",
                    file=sys.stderr,
                )
            return 0
        if embedder.dim:  # before any text reaches the model (Ollama learns its dim late)
            self.check_identity(embedder.model, embedder.dim)
        # ponytail: scans for NULL vectors on every search; a partial index on
        # `embedding IS NULL` (schema v2) if stores grow large.
        done, after = 0, 0
        while True:
            rows = self.con.execute(
                "SELECT rowid, id, text FROM memories"
                " WHERE embedding IS NULL AND rowid > ? ORDER BY rowid LIMIT ?",
                (after, batch),
            ).fetchall()
            if not rows:
                return done
            after = rows[-1]["rowid"]
            vecs = embedder.embed([r["text"] for r in rows])  # slow, so before the lock
            if len(vecs) != len(rows):
                raise MemTreeError(f"the embedder returned {len(vecs)} vectors for {len(rows)}")
            for vec in vecs:  # every vector the size it claims; the first fill sets identity
                self.admit(vec, embedder.model, embedder.dim)
            with immediate(self.con):
                self.check_identity(embedder.model, embedder.dim)  # again, under the lock
                now = time.time()
                for r, vec in zip(rows, vecs, strict=True):
                    filled = self.con.execute(
                        "UPDATE memories SET embedding=?, model=?, dim=?"
                        " WHERE id=? AND embedding IS NULL",  # never over a newer vector
                        (_encode(vec), embedder.model, embedder.dim, r["id"]),
                    ).rowcount
                    if filled:  # audited like reembed (rule T3); content-free
                        self.con.execute(
                            "INSERT INTO history(id,mid,event,old_text,new_text,ts)"
                            " VALUES(?,?,?,?,?,?)",
                            (uuid.uuid4().hex, r["id"], "embed", None, None, now),
                        )
                        done += 1

    def _texts_except(self, done: dict[str, list[float]]) -> dict[str, str]:
        rows = self.con.execute("SELECT id, text FROM memories ORDER BY ts")
        return {r["id"]: r["text"] for r in rows if r["id"] not in done}

    def _write_vectors(self, vecs: dict[str, list[float]], model: str, dim: int) -> None:
        """Caller owns the transaction. All-or-nothing: a half-migrated db would mix
        two vector spaces while still claiming one (model, dim) identity."""
        now = time.time()
        for mid, vec in vecs.items():
            self.con.execute(
                "UPDATE memories SET embedding=?, model=?, dim=? WHERE id=?",
                (_encode(vec), model, dim, mid),
            )
            self.con.execute(
                "INSERT INTO history(id,mid,event,old_text,new_text,ts) VALUES(?,?,?,?,?,?)",
                (uuid.uuid4().hex, mid, "reembed", None, None, now),
            )
        self.con.execute(
            "INSERT INTO meta(key,value) VALUES('embedder',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (f"{model}:{dim}",),
        )

    def embedder_identity(self) -> Optional[str]:
        row = self.con.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        return row["value"] if row else None

    def records_by_ids(self, ids: list[str]) -> dict[str, Record]:
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))  # only '?' — ids bound as parameters
        sql = f"SELECT * FROM memories WHERE id IN ({placeholders})"
        rows = self.con.execute(sql, ids).fetchall()
        return {r["id"]: _to_record(r) for r in rows}

    def close(self) -> None:
        self.con.close()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
