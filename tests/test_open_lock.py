"""A store opens without the write lock unless it must be created, repaired or migrated, so a
busy writer never stalls a read; a captured turn lost to a busy store is counted."""

import io
import json
import sqlite3
import sys
import time

import pytest

from memtree import store as store_mod
from memtree.cli import main
from memtree.core import MemTree
from memtree.project import dropped_log
from memtree.store import Store


def _hold_write_lock(project: str) -> sqlite3.Connection:
    holder = sqlite3.connect(str(Store(project).path))
    holder.execute("BEGIN IMMEDIATE")  # another process mid-write
    return holder


def test_a_store_opens_and_reads_while_another_process_writes():
    Store("busy").add("the staging server runs in Frankfurt")
    holder = _hold_write_lock("busy")
    t0 = time.perf_counter()
    with Store("busy") as s:
        assert s.count() == 1
    assert time.perf_counter() - t0 < 1.0  # used to wait out busy_timeout, then fail
    holder.rollback()


@pytest.fixture
def bound(monkeypatch):
    monkeypatch.setenv("MEMTREE_PROJECT", "cap")
    Store("cap").close()
    return "cap"


def _stop(monkeypatch, capsys, reply: str) -> str:
    payload = {"session_id": "s1", "last_assistant_message": reply}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(["hook", "Stop"]) == 0  # a capture never fails the turn
    return capsys.readouterr().err


def test_a_turn_lost_to_a_busy_store_is_counted(monkeypatch, capsys, bound):
    monkeypatch.setattr(store_mod, "BUSY_TIMEOUT_S", 0.05)
    holder = _hold_write_lock("cap")
    err = _stop(monkeypatch, capsys, "first reply")
    holder.rollback()
    assert "dropped" in err
    _stop(monkeypatch, capsys, "second reply")  # stored: the lock is gone
    with MemTree("cap") as mt:
        st = mt.stats()
    assert st["captures_dropped"] == 1
    assert st["by_tier"] == {"episodic": 1}
    log = dropped_log("cap")
    assert "reply" not in log.read_text()  # a time and an event name, never text
    if sys.platform != "win32":
        assert log.stat().st_mode & 0o777 == 0o600


def test_a_drop_the_log_cannot_take_still_never_fails_the_turn(monkeypatch, capsys, bound):
    monkeypatch.setattr(store_mod, "BUSY_TIMEOUT_S", 0.05)
    dropped_log("cap").mkdir()  # appending to it raises an OSError
    holder = _hold_write_lock("cap")
    err = _stop(monkeypatch, capsys, "lost reply")
    holder.rollback()
    assert "could not count the drop" in err


def test_stats_counts_no_drops_on_a_quiet_store():
    with MemTree("quiet") as mt:
        assert mt.stats()["captures_dropped"] == 0
