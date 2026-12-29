"""SQLite schema (idempotent). Vectors as float32 BLOB; FTS5 for lexical.

Search does exact cosine over those BLOBs: one numpy matrix product when numpy is
installed (the bge-m3 and bge-small backends bring it), else pure Python. The optional `vec`
extra (sqlite-vec ANN / vec0 virtual table) is declared but not wired — do not
advertise it as the running store.
"""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Optional

from .errors import SchemaVersionError

SCHEMA_VERSION = 2

# A now the store recorded may run this far ahead of the wall clock and still win: an
# NTP step or a resumed VM. Further ahead, the clock was wrong when it was recorded.
CLOCK_STEP_BACK = 3600.0

# target_version -> migrator. Bump SCHEMA_VERSION only when DDL actually changes;
# an empty dict means older DBs without a matching step are refused.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    # `grounds` (decision 24): the DDL below has already created it. The bump is for older
    # code, whose forget and purge would leave observations behind: it refuses the store.
    2: lambda con: None,
}

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id         TEXT PRIMARY KEY,
    project    TEXT NOT NULL,
    tier       TEXT NOT NULL,            -- episodic | semantic | procedural | core | observation
    text       TEXT NOT NULL,
    embedding  BLOB,                     -- float32 vector
    model      TEXT,
    dim        INTEGER,
    entities   TEXT,                     -- json array
    valid_from REAL NOT NULL,
    invalid_at REAL,                     -- NULL = no end recorded
    source     TEXT,
    ts         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_project ON memories(project);
CREATE INDEX IF NOT EXISTS idx_mem_tier    ON memories(tier);
CREATE INDEX IF NOT EXISTS idx_mem_valid   ON memories(valid_from, invalid_at);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(mid UNINDEXED, text);
CREATE TABLE IF NOT EXISTS history (
    id       TEXT PRIMARY KEY,
    mid      TEXT NOT NULL,
    event    TEXT NOT NULL,              -- add | invalidate | restore | reembed | embed | purge | edge_add | edge_invalidate | edge_reopen | edge_link | derive
    old_text TEXT,
    new_text TEXT,
    ts       REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    subject    TEXT NOT NULL,
    predicate  TEXT NOT NULL,
    object     TEXT NOT NULL,
    valid_from REAL NOT NULL,
    invalid_at REAL,
    confidence REAL DEFAULT 1.0,
    source_id  TEXT,
    PRIMARY KEY (subject, predicate, object, valid_from)
);
-- An observation and every memory the LLM was shown when it wrote it (decision 24).
CREATE TABLE IF NOT EXISTS grounds (
    obs_id    TEXT NOT NULL,
    source_id TEXT NOT NULL,
    cited     INTEGER NOT NULL,          -- 1: the observation cites it; 0: only shown
    PRIMARY KEY (obs_id, source_id)
);
CREATE INDEX IF NOT EXISTS idx_grounds_source ON grounds(source_id);
"""


@contextmanager
def immediate(con: sqlite3.Connection) -> Iterator[None]:
    """Run a check-then-write sequence as ONE write transaction.

    Upgrading a read lock to a write lock mid-transaction returns SQLITE_BUSY
    immediately — SQLite skips the busy handler because waiting could deadlock —
    so anything that reads a row and then writes based on it must take the write
    lock up front with BEGIN IMMEDIATE. Rolls back on failure so a failed write
    never leaves the transaction (and the db) locked for other connections.
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        con.rollback()
        raise
    con.commit()


def apply_schema(con: sqlite3.Connection) -> None:
    """Create, repair or migrate the schema. Every DDL statement is IF NOT EXISTS, so on a
    whole store it writes nothing and takes no lock; only a missing object or a version
    step takes the write lock, and a writer busy elsewhere never stalls a plain open."""
    con.executescript(DDL)
    row = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    if row is None or row[0] != str(SCHEMA_VERSION):
        with immediate(con):
            _apply_version(con)


def _apply_version(con: sqlite3.Connection) -> None:
    row = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    if row is None:
        con.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        return
    try:
        stored = int(row["value"])
    except (TypeError, ValueError) as e:
        raise SchemaVersionError(f"invalid schema_version {row['value']!r}") from e
    if stored == SCHEMA_VERSION:
        return
    if stored > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"database schema_version {stored} is newer than this memTREE "
            f"({SCHEMA_VERSION}); upgrade the code"
        )
    for target in range(stored + 1, SCHEMA_VERSION + 1):
        step = MIGRATIONS.get(target)
        if step is None:
            raise SchemaVersionError(f"no migration from schema_version {target - 1} to {target}")
        step(con)
        con.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(target),))


def _recorded(con: sqlite3.Connection) -> Optional[float]:
    """The now the store last recorded; None if there is none, or it is unreadable."""
    row = con.execute("SELECT value FROM meta WHERE key='clock'").fetchone()
    try:
        last = float(row[0]) if row else None
    except ValueError:
        return None
    return last if last is not None and math.isfinite(last) else None


def clock(con: sqlite3.Connection) -> float:
    """Now, for this store: the wall clock, but not earlier than a now it recorded up
    to CLOCK_STEP_BACK ago. Current reads are as of now, so a clock stepped back would
    otherwise make the present look like the future."""
    wall = time.time()
    last = _recorded(con)
    return last if last is not None and wall < last <= wall + CLOCK_STEP_BACK else wall


def tick(con: sqlite3.Connection) -> float:
    """`clock` for a write, recorded as the store's latest now. While the wall clock
    trails a recorded now, each write still gets a later instant, so writes stay in
    order and none collapses to nothing. Call inside the write transaction."""
    wall = time.time()
    last = _recorded(con)
    if last is not None and wall <= last <= wall + CLOCK_STEP_BACK:
        now = math.nextafter(last, math.inf)
    else:
        now = wall
    con.execute(
        "INSERT INTO meta(key,value) VALUES('clock',?)"
        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (repr(now),),
    )
    return now
