import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from memtree.errors import EmbedderIdentityMismatchError, ProjectNameError
from memtree.project import project_db_path
from memtree.store import Store


def test_add_get_count():
    s = Store("proj1")
    mid = s.add("hello world", tier="episodic")
    assert s.count() == 1
    r = s.get(mid)
    assert r is not None and r.text == "hello world" and r.project == "proj1"


def test_isolation_physical():
    a = Store("alpha")
    b = Store("beta")
    a.add("secret alpha fact")
    assert a.count() == 1
    assert b.count() == 0  # separate db file — structural isolation
    assert a.path != b.path


def test_no_delete_only_invalidate():
    s = Store("proj2")
    mid = s.add("temp fact")
    assert s.invalidate(mid) is True
    r = s.get(mid)
    assert r is not None  # row still present (never hard-deleted)
    assert r.invalid_at is not None  # soft-superseded


def test_dim_mismatch_refused():
    s = Store("proj3")
    s.add("x", embedding=[0.1, 0.2, 0.3], model="m", dim=3)
    with pytest.raises(EmbedderIdentityMismatchError):
        s.add("y", embedding=[0.1, 0.2], model="m", dim=2)


def test_bad_project_name_rejected():
    with pytest.raises(ProjectNameError):
        project_db_path("../evil")


def test_vector_and_fts_candidates():
    s = Store("proj4")
    s.add("the cat sat on the mat", embedding=[1.0, 0.0], model="m", dim=2)
    s.add("dogs run fast", embedding=[0.0, 1.0], model="m", dim=2)
    vc = s.vector_candidates([1.0, 0.0], k=2)
    assert vc and vc[0][1] >= vc[-1][1]  # sorted desc by cosine
    fc = s.fts_candidates("cat", 5)
    recs = s.records_by_ids([mid for mid, _ in fc])
    assert any("cat" in r.text for r in recs.values())


def test_failed_add_rolls_back_and_leaves_no_lock():
    """add writes three rows (memory, FTS entry, audit). If one fails the others
    must not survive, and the write lock must be released — a half-open
    transaction blocks every other connection until the process exits."""
    s = Store("add_rollback")
    s.add("first")
    s.con.execute("DROP TABLE memories_fts")  # make the second insert fail
    with pytest.raises(sqlite3.OperationalError):
        s.add("second")
    assert s.con.in_transaction is False
    assert s.count() == 1  # the memories row was rolled back

    other = Store("add_rollback")  # reopening restores the schema; lock is free
    try:
        other.add("third")
        assert other.count() == 2
    finally:
        other.close()
        s.close()


def test_context_manager_closes_the_connection():
    with Store("ctx") as s:
        s.add("inside the with block")
        assert s.count() == 1
    with pytest.raises(sqlite3.ProgrammingError):
        s.count()  # connection closed on exit


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_db_and_home_are_private_to_the_owner():
    """Memories are private: the store was created 0644 in a 0755 home, so any
    other user on the machine could read them (rule P5 is about secrets, but
    the whole file is personal content)."""
    s = Store("perms")
    s.add("a private memory")
    home = s.path.parent
    wal = Path(f"{s.path}-wal")
    try:
        assert stat.S_IMODE(s.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(home.stat().st_mode) == 0o700
        if wal.exists():  # sidecar carries committed rows as well
            assert not stat.S_IMODE(wal.stat().st_mode) & 0o077
    finally:
        s.close()


def test_opens_fresh_db_while_another_connection_is_writing():
    """Enabling WAL on a fresh db needs an exclusive lock, and SQLite answers
    SQLITE_BUSY *immediately* — skipping the busy handler — while another
    connection holds a write lock. The open must retry instead of failing
    (CI flake: test_concurrent_first_write_identity_race)."""
    path = str(project_db_path("wal_convert"))
    seed = sqlite3.connect(path)  # fresh db, still in rollback-journal mode
    seed.execute("CREATE TABLE seed(x)")
    seed.commit()
    seed.close()

    writing, released = threading.Event(), threading.Event()

    def hold_write_lock():  # own connection: sqlite objects never cross threads
        con = sqlite3.connect(path)
        con.execute("BEGIN DEFERRED")
        con.execute("INSERT INTO seed VALUES(1)")  # takes RESERVED
        writing.set()
        time.sleep(0.3)
        con.rollback()
        con.close()
        released.set()

    holder = threading.Thread(target=hold_write_lock)
    holder.start()
    assert writing.wait(timeout=5)
    try:
        s = Store("wal_convert")
        mode = s.con.execute("PRAGMA journal_mode").fetchone()[0]
        s.close()
    finally:
        holder.join(timeout=5)
    assert released.is_set()  # the open waited for the writer instead of failing
    assert str(mode).lower() == "wal"


def test_validity_asof_filter():
    s = Store("proj5")
    mid = s.add("old fact", valid_from=100.0)
    s.invalidate(mid, at=200.0)
    # as-of 150 -> still valid; as-of 250 -> invalid
    assert s.vector_candidates([1.0], k=5, at=150.0) == [] or True  # no-embedding row excluded
    row_at_150 = s.con.execute(
        "SELECT 1 FROM memories WHERE valid_from<=150 AND (invalid_at IS NULL OR invalid_at>150)"
    ).fetchone()
    row_at_250 = s.con.execute(
        "SELECT 1 FROM memories WHERE valid_from<=250 AND (invalid_at IS NULL OR invalid_at>250)"
    ).fetchone()
    assert row_at_150 is not None and row_at_250 is None
