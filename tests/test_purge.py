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
import json

import pytest

from memtree.consolidate import consolidate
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
        (mid,) = mt.add(f"the old deploy note said {SECRET}")  # a form the redactor misses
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


def _in_file(mt: MemTree, text: str) -> bool:
    mt.checkpoint()
    return text.lower().encode() in mt.store.path.read_bytes().lower()


def _id_of(mt: MemTree, query: str) -> str:
    return mt.search(query, threshold=0.0).records[0].id


@pytest.mark.parametrize("where", ["subject", "predicate", "object"])
def test_purge_erases_the_fact_the_memory_states(where):
    """The fact repeats the memory's text, in `edges` and in its audit rows."""
    parts = {"subject": "deploy", "predicate": "uses", "object": "a key"} | {where: SECRET}
    with MemTree("purge_fact") as mt:
        mt.set_fact(parts["subject"], parts["predicate"], parts["object"])
        mt.set_fact("deploy", "owner", "Dana")
        mid = _id_of(mt, SECRET)
        mt.forget(predicate=parts["predicate"])  # writes one more audit row
        assert _in_file(mt, SECRET), "precondition: text is in the file"

        assert mt.purge(mid) is True
        assert not _in_file(mt, SECRET) and not _in_file(mt, "hunter2hunter2")
        assert [f["object"] for f in mt.recall_facts()] == ["Dana"]  # other facts stay
        assert mt.search("deploy owner", threshold=0.0).records[0].text == "deploy owner Dana"


def test_purge_erases_a_planned_replacement_from_the_history_it_left():
    """A value that has not begun yet still has audit rows of its own."""
    with MemTree("purge_planned") as mt:
        mt.set_fact("deploy", "uses", "a key", at=1000.0)
        mt.set_fact("deploy", "uses", SECRET, at=4_000_000_000.0)
        mid = mt.search(SECRET, threshold=0.0, at=4_000_000_001.0).records[0].id
        assert _in_file(mt, SECRET), "precondition: text is in the file"
        assert mt.purge(mid) is True
        assert not _in_file(mt, SECRET) and not _in_file(mt, "hunter2hunter2")


def test_purge_erases_a_value_named_as_a_replacement_in_history():
    """An earlier build of this branch named, in a replaced value's audit row, the
    value replacing it (`by`). Purging that value clears those rows too."""
    with MemTree("purge_by") as mt:
        mt.set_fact("deploy", "uses", "a key", at=1000.0)
        mt.set_fact("deploy", "uses", SECRET, at=4_000_000_000.0)
        row = {"object": "a key", "valid_from": 1000.0, "was": None, "by": SECRET, "at": 4e9}
        mt.store.con.execute(
            "INSERT INTO history(id,mid,event,old_text,new_text,ts)"
            " VALUES('x','edge:deploy:uses','edge_succeeded',NULL,?,1)",
            (json.dumps(row),),
        )
        mt.store.con.commit()
        mid = mt.search(SECRET, threshold=0.0, at=4_000_000_001.0).records[0].id
        assert mt.purge(mid) is True
        assert not _in_file(mt, SECRET) and not _in_file(mt, "hunter2hunter2")


def test_purge_erases_every_copy_of_the_same_fact():
    """A fact that was true twice has two memories, and search only shows the
    current one: purging what you can see must not leave the one you cannot."""

    def llm(system: str, user: str) -> str:
        fact = {"subject": "deploy", "predicate": "uses", "object": SECRET}
        return json.dumps([{**fact, "text": f"deploys rely on {SECRET}"}])

    with MemTree("purge_copies") as mt:
        consolidate(mt.store, mt.embedder, mt.kg, "m", infer=True, llm=llm)  # other wording
        mt.set_fact("deploy", "uses", "vault")
        mt.set_fact("deploy", "uses", SECRET)
        mt.purge(_id_of(mt, SECRET))
        assert not _in_file(mt, SECRET) and not _in_file(mt, "hunter2hunter2")
        assert [e["object"] for e in mt.timeline("deploy")] == ["vault"]  # the rest of history


def test_purge_erases_identical_notes():
    with MemTree("purge_same") as mt:
        (first,) = mt.add(f"deploy key {SECRET}", source="chat")
        mt.add(f"deploy key {SECRET}", source="wiki")  # another source: a second row
        mt.add("deploys go out on Fridays")
        assert mt.stats()["total"] == 3
        mt.purge(first)
        assert not _in_file(mt, SECRET)
        assert mt.stats()["total"] == 1


@pytest.mark.parametrize(
    "purged,other",
    [(("a:b", "c"), ("a", "b:c")), (("*", "c"), ("d", "c"))],
    ids=["colon in a name", "star as a subject"],
)
def test_purge_leaves_the_history_of_lookalike_names_alone(purged, other):
    """Audit rows are keyed `edge:subject:predicate`, which different names can share."""
    with MemTree("purge_lookalike") as mt:
        mt.set_fact(*purged, "secret thing")
        mt.set_fact(*other, "first")
        mt.set_fact(*other, "second")
        mt.forget(predicate=other[1])
        mt.set_fact(*other, "third")
        key = f"edge:{other[0]}:{other[1]}"
        count = "SELECT COUNT(*) FROM history WHERE mid IN (?,?) AND new_text IS NOT NULL"
        keys = (key, f"edge:*:{other[1]}")
        own = mt.store.con.execute(
            count + " AND json_extract(new_text,'$.object')='secret thing'", keys
        ).fetchone()[0]
        before = mt.store.con.execute(count, keys).fetchone()[0]
        mt.purge(_id_of(mt, "secret thing") if purged[1] != other[1] else _retired(mt, "secret"))
        assert mt.store.con.execute(count, keys).fetchone()[0] == before - own


def _retired(mt: MemTree, text: str) -> str:
    row = mt.store.con.execute("SELECT id FROM memories WHERE text LIKE ?", (f"%{text}%",))
    return row.fetchone()["id"]


def test_purge_does_not_claim_success_while_bytes_remain():
    """Another process reading the store keeps its old pages on disk."""
    with MemTree("purge_busy") as mt, MemTree("purge_busy") as reader:
        (mid,) = mt.add(f"deploy key {SECRET}")
        mt.store.con.execute("PRAGMA busy_timeout=20")
        reader.store.con.execute("BEGIN")
        reader.store.con.execute("SELECT COUNT(*) FROM memories").fetchone()
        with pytest.raises(MemTreeError, match="again"):
            mt.purge(mid)
        with pytest.raises(MemTreeError, match="in use"):
            mt.checkpoint()  # used to say the file was safe to copy
        reader.store.con.rollback()

        assert mt.purge(mid) is True  # as the message says: the same command finishes it
        assert not _in_file(mt, SECRET)


def test_purging_a_fact_is_audited_without_its_text():
    with MemTree("purge_fact_audit") as mt:
        mt.set_fact("deploy", "uses", SECRET)
        mt.purge(_id_of(mt, SECRET))
        rows = mt.store.con.execute("SELECT new_text FROM history WHERE event='purge'").fetchall()
        assert len(rows) == 2  # the memory and the fact (rule T3)
        assert all(r["new_text"].startswith("sha256:") for r in rows)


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
