"""Hard removal — the one audited exception to "supersede, never delete".

`forget` is a soft supersede: the row stays readable forever, which is correct
for memory and wrong for a secret that slipped past the redactor. Purge is the
escape hatch: it removes every copy of the text (row, FTS index, history
bodies, citation links), keeps the audit trail as a content-free tombstone,
then checkpoints and VACUUMs so the bytes actually leave the file.

Admin-only: reachable from the CLI with an explicit --yes, never exposed as an
MCP tool, so a prompt-injected model cannot destroy memory.
"""

import hashlib

import pytest

from memtree.core import MemTree
from memtree.errors import MemTreeError
from memtree.store import Store

SECRET = "LEAKEDSECRET-hunter2hunter2"


def _fts_rows(store: Store, term: str) -> int:
    return store.con.execute(
        "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH ?", (term,)
    ).fetchone()[0]


def test_purge_removes_row_fts_and_history_body():
    mt = MemTree("purge_basic")
    try:
        (mid,) = mt.add(f"deploy key {SECRET} committed by mistake")
        assert mt.get(mid) is not None
        assert mt.purge(mid) is True

        assert mt.get(mid) is None
        assert mt.stats()["total"] == 0
        assert _fts_rows(mt.store, "leakedsecret") == 0
        bodies = mt.store.con.execute(
            "SELECT old_text, new_text FROM history WHERE mid=? AND event!='purge'", (mid,)
        ).fetchall()
        assert all(row["old_text"] is None and row["new_text"] is None for row in bodies)
    finally:
        mt.close()


def test_purge_leaves_an_audited_tombstone_with_a_hash_not_the_text():
    mt = MemTree("purge_audit")
    try:
        (mid,) = mt.add(f"token {SECRET}")
        stored = mt.get(mid).text
        mt.purge(mid)
        row = mt.store.con.execute(
            "SELECT event, old_text, new_text FROM history WHERE mid=? AND event='purge'", (mid,)
        ).fetchone()
        assert row is not None, "purge must be audited (rule T3)"
        assert row["old_text"] is None
        assert SECRET not in (row["new_text"] or "")
        assert row["new_text"] == "sha256:" + hashlib.sha256(stored.encode()).hexdigest()
    finally:
        mt.close()


def test_purge_erases_the_bytes_from_the_file():
    """The point of purge: afterwards the secret is not recoverable from the db
    file, its WAL, or free pages left behind by the delete."""
    mt = MemTree("purge_bytes")
    path = mt.store.path
    try:
        (mid,) = mt.add(f"api_secret_value {SECRET}")
        mt.checkpoint()
        assert SECRET.encode() in path.read_bytes(), "precondition: text is in the file"
        mt.purge(mid)
        blob = path.read_bytes()
        wal = path.parent / f"{path.name}-wal"
        if wal.exists():
            blob += wal.read_bytes()
        assert SECRET.encode() not in blob
        # the FTS index holds the tokens separately, and each one IS the secret
        assert b"hunter2hunter2" not in blob
        assert b"leakedsecret" not in blob.lower()
    finally:
        mt.close()


def test_purge_keeps_the_fact_but_drops_the_dangling_citation():
    mt = MemTree("purge_cite")
    try:
        (mid,) = mt.add("malav lives in Berlin")
        mt.set_fact("malav", "lives_in", "Berlin", source=mid)
        mt.purge(mid)
        facts = mt.recall_facts(subject="malav")
        assert len(facts) == 1 and facts[0]["object"] == "Berlin"
        stated_by = mt.get(facts[0]["source_id"])
        assert stated_by.source is None  # citation would point at nothing
    finally:
        mt.close()


def test_purge_unknown_id_returns_false():
    mt = MemTree("purge_missing")
    try:
        assert mt.purge("0" * 32) is False
    finally:
        mt.close()


def test_purge_requires_an_id():
    mt = MemTree("purge_noid")
    try:
        with pytest.raises(MemTreeError):
            mt.purge("")
    finally:
        mt.close()


def test_purge_is_not_an_mcp_tool():
    """Destructive operations stay out of the model's reach (CLI only)."""
    from memtree.mcp_server import handle

    tools = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    names = [t["name"] for t in tools["result"]["tools"]]
    assert not any("purge" in n for n in names)

    called = handle(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "memory_purge", "arguments": {"project": "p", "id": "x"}},
        }
    )
    assert called["result"].get("isError") is True


def test_cli_purge_needs_explicit_confirmation():
    from memtree.cli import main

    mt = MemTree("purge_cli")
    (mid,) = mt.add(f"secret {SECRET}")
    mt.close()

    assert main(["purge", "--project", "purge_cli", mid]) == 1  # no --yes
    mt = MemTree("purge_cli")
    assert mt.get(mid) is not None
    mt.close()

    assert main(["purge", "--project", "purge_cli", mid, "--yes"]) == 0
    mt = MemTree("purge_cli")
    assert mt.get(mid) is None
    mt.close()
