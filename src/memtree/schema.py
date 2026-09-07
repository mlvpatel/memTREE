"""SQLite schema (idempotent). Vectors as float32 BLOB; FTS5 for lexical.

v0.1 does exact cosine in pure Python over those BLOBs. The optional `vec`
extra (sqlite-vec ANN / vec0 virtual table) is declared but not wired — do not
advertise it as the running store.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable

from .errors import SchemaVersionError

SCHEMA_VERSION = 1

# target_version -> migrator. Bump SCHEMA_VERSION only when DDL actually changes;
# an empty dict means older DBs without a matching step are refused.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}

DDL = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    id         TEXT PRIMARY KEY,
    project    TEXT NOT NULL,
    tier       TEXT NOT NULL,            -- episodic | semantic | procedural
    text       TEXT NOT NULL,
    embedding  BLOB,                     -- float32 vector
    model      TEXT,
    dim        INTEGER,
    entities   TEXT,                     -- json array
    valid_from REAL NOT NULL,
    invalid_at REAL,                     -- NULL = still valid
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
    event    TEXT NOT NULL,              -- add | invalidate | reembed | edge_add | edge_invalidate | edge_reopen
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
"""


def apply_schema(con: sqlite3.Connection) -> None:
    con.executescript(DDL)
    row = con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    if row is None:
        con.execute(
            "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        con.commit()
        return
    try:
        stored = int(row["value"])
    except (TypeError, ValueError) as e:
        raise SchemaVersionError(f"invalid schema_version {row['value']!r}") from e
    if stored == SCHEMA_VERSION:
        con.commit()
        return
    if stored > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"database schema_version {stored} is newer than this memTREE "
            f"({SCHEMA_VERSION}); upgrade the code"
        )
    for target in range(stored + 1, SCHEMA_VERSION + 1):
        step = MIGRATIONS.get(target)
        if step is None:
            raise SchemaVersionError(
                f"no migration from schema_version {target - 1} to {target}"
            )
        step(con)
        con.execute("UPDATE meta SET value=? WHERE key='schema_version'", (str(target),))
    con.commit()
