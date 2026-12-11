"""Timestamp validation at the boundaries (rules T1/T4).

`at` reaches memTREE from a CLI flag, an MCP host's JSON, or library code. A
non-finite or wrong-unit value must be refused at the edge: `inf` (or a
millisecond epoch) sets a fact's valid_from so far in the future that every
later write is rejected as out-of-order, permanently freezing that
(subject, predicate) pair, and `NaN` used to surface as a raw sqlite
IntegrityError instead of a memTREE error.
"""

import math
import time

import pytest

from memtree.cli import main
from memtree.core import MemTree
from memtree.errors import MemTreeError
from memtree.mcp_server import handle
from memtree.store import Store
from memtree.validate import MAX_TEXT_CHARS

MILLISECOND_EPOCH = 1789646316850.0  # time.time() * 1000 — the classic JS mistake
BAD_TIMESTAMPS = [
    math.inf,
    -math.inf,
    math.nan,
    MILLISECOND_EPOCH,
    -1.0,
]


@pytest.mark.parametrize("bad", BAD_TIMESTAMPS)
def test_set_fact_refuses_bad_timestamp(bad):
    mt = MemTree("ts_fact")
    try:
        with pytest.raises(MemTreeError):
            mt.set_fact("user", "lives_in", "Paris", at=bad)
        assert mt.recall_facts(subject="user") == []  # nothing written
    finally:
        mt.close()


@pytest.mark.parametrize("bad", BAD_TIMESTAMPS)
def test_add_refuses_bad_timestamp(bad):
    mt = MemTree("ts_add")
    try:
        with pytest.raises(MemTreeError):
            mt.add("a fact", at=bad)
        assert mt.stats()["total"] == 0
    finally:
        mt.close()


@pytest.mark.parametrize("bad", [math.inf, math.nan, MILLISECOND_EPOCH])
def test_search_refuses_bad_asof(bad):
    mt = MemTree("ts_search")
    try:
        mt.add("python is a language")
        with pytest.raises(MemTreeError):
            mt.search("python", at=bad, threshold=0.0)
    finally:
        mt.close()


def test_millisecond_hint_names_the_unit():
    mt = MemTree("ts_hint")
    try:
        with pytest.raises(MemTreeError, match="(?i)millisecond"):
            mt.set_fact("user", "lives_in", "Paris", at=MILLISECOND_EPOCH)
    finally:
        mt.close()


def test_rejected_write_leaves_the_db_usable():
    """A refused timestamp must not leave a transaction (and the write lock)
    open: the next writer on another connection has to succeed immediately."""
    mt = MemTree("ts_unlocked")
    try:
        with pytest.raises(MemTreeError):
            mt.set_fact("user", "lives_in", "Paris", at=math.nan)
        other = Store("ts_unlocked")
        try:
            other.add("written by a second connection")
            assert other.count() == 1
        finally:
            other.close()
    finally:
        mt.close()


def test_valid_timestamps_still_accepted():
    now = time.time()
    mt = MemTree("ts_ok")
    try:
        mt.add("epoch-dated fact", at=1.0)
        mt.set_fact("user", "lives_in", "Paris", at=now)
        mt.set_fact("user", "lives_in", "Berlin", at=now + 86_400 * 365)  # future is legal
        facts = mt.recall_facts(subject="user", predicate="lives_in", at=now + 86_400 * 400)
        assert [f["object"] for f in facts] == ["Berlin"]
        assert mt.stats()["total"] == 3  # the note, plus the memory each fact is stated by
    finally:
        mt.close()


BAD_TEXT = {
    "empty": "",
    "whitespace": " \n\t ",
    "too long": "x" * (MAX_TEXT_CHARS + 1),
    "not text": 42,
}


@pytest.mark.parametrize("text", BAD_TEXT.values(), ids=BAD_TEXT.keys())
def test_a_memory_needs_some_text_within_the_limit(monkeypatch, text):
    """Empty, whitespace-only and unbounded text were all stored, on every surface."""
    with MemTree("bad_text") as mt:
        with pytest.raises(MemTreeError):
            mt.add(text)
        with pytest.raises(MemTreeError):
            mt.reconcile(text)
    monkeypatch.setenv("MEMTREE_PROJECT", "bad_text")
    call = {"name": "memory_add", "arguments": {"text": text}}
    r = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call})
    assert r["result"]["isError"]
    if isinstance(text, str):
        assert main(["add", "--project", "bad_text", text]) == 1
    with MemTree("bad_text") as mt:
        assert mt.stats()["total"] == 0


def test_text_at_the_limit_is_kept():
    with MemTree("max_text") as mt:
        (mid,) = mt.add("x" * MAX_TEXT_CHARS)
        assert len(mt.get(mid).text) == MAX_TEXT_CHARS
