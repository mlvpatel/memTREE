"""Timestamp validation at the boundaries (rules T1/T4).

`at` reaches memTREE from a CLI flag, an MCP host's JSON, or library code. A
non-finite or wrong-unit value must be refused at the edge: `inf` (or a
millisecond epoch) sets a fact's valid_from so far in the future that every
later write is rejected as out-of-order, permanently freezing that
(subject, predicate) pair, and `NaN` used to surface as a raw sqlite
IntegrityError instead of a memTREE error.
"""

import json
import math
import time

import pytest

from memtree import core
from memtree.cli import main
from memtree.consolidate import consolidate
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


def test_a_note_that_fits_once_its_key_is_masked_is_kept_whole():
    """The size was checked before redaction: refused, and split as the error advised, a
    key cut in two was stored in the clear. Stored size is what counts."""
    key = "-----BEGIN RSA " + "PRIVATE KEY-----\n" + "A" * 3300 + "\n-----END RSA PRIVATE KEY-----"
    note = "x" * (MAX_TEXT_CHARS - 1000) + "\n" + key
    with MemTree("fits_masked") as mt:
        (mid,) = mt.add(note)
        stored = mt.get(mid).text
        assert "[REDACTED]" in stored and "AAAA" not in stored


def test_stored_text_never_exceeds_the_limit():
    """A mask is longer than what it hides, so redaction could store more than the limit."""
    with MemTree("grows") as mt, pytest.raises(MemTreeError):
        mt.add("pwd=abcd " * (MAX_TEXT_CHARS // 9))


@pytest.mark.parametrize(
    "text",
    ["\x00", "​​", "﻿", "́́", " 　\n"],
    ids=["nul", "zero width", "bom", "combining", "wide space"],
)
def test_text_with_nothing_visible_is_refused(text):
    with MemTree("invisible") as mt, pytest.raises(MemTreeError):
        mt.add(text)


def test_text_that_is_not_valid_unicode_is_refused():
    """A lone surrogate (invalid UTF-8 on the command line) raised UnicodeEncodeError."""
    with MemTree("surrogate") as mt, pytest.raises(MemTreeError):
        mt.add("note \ud800")
    assert main(["add", "--project", "surrogate", "note \udcff"]) == 1


@pytest.mark.parametrize(
    "fact",
    [("", "", ""), ("api", " ", "Fly"), ("doc", "body", "y" * (MAX_TEXT_CHARS + 1))],
    ids=["empty", "blank predicate", "too long"],
)
def test_a_fact_is_checked_like_a_note(monkeypatch, fact):
    """set_fact, MCP memory_fact and CLI fact stored blank and unbounded facts."""
    with MemTree("bad_fact") as mt, pytest.raises(MemTreeError):
        mt.set_fact(*fact)
    monkeypatch.setenv("MEMTREE_PROJECT", "bad_fact")
    args = dict(zip(("subject", "predicate", "object"), fact))
    call = {"name": "memory_fact", "arguments": args}
    r = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call})
    assert r["result"]["isError"] and len(r["result"]["content"][0]["text"]) < 300
    flags = ["--subject", fact[0], "--predicate", fact[1], "--object", fact[2]]
    assert main(["fact", "--project", "bad_fact", *flags]) == 1
    with MemTree("bad_fact") as mt:
        assert mt.stats()["total"] == 0


def test_a_query_over_the_limit_is_refused():
    """An 889k-character query took 8 s to refuse nothing."""
    with MemTree("long_query") as mt, pytest.raises(MemTreeError):
        mt.search("q " * MAX_TEXT_CHARS)


def test_an_oversized_fact_from_the_llm_keeps_the_note():
    """Only one provider caps the reply, so an extracted fact had no size limit; a reply
    that cannot be used keeps the note as written (decision 14)."""
    huge = json.dumps([{"subject": "api", "predicate": "notes", "object": "y" * MAX_TEXT_CHARS}])
    with MemTree("llm_huge") as mt:
        ids = consolidate(
            mt.store, mt.embedder, mt.kg, "the api moved", infer=True, llm=lambda system, user: huge
        )
        assert [mt.get(i).text for i in ids] == ["the api moved"]


def test_a_huge_note_is_refused_before_redaction(monkeypatch):
    """The size is checked on masked text, so redaction ran on text of any size first
    (103 s on 100k characters of `a-a-a-`); text that could never fit is refused before."""

    def must_not_run(text):
        raise AssertionError("redaction ran on text that could never fit")

    monkeypatch.setattr(core, "redact", must_not_run)
    with MemTree("huge_raw") as mt, pytest.raises(MemTreeError):
        mt.add("x" * (8 * MAX_TEXT_CHARS + 1))


BAD_LLM_FACTS = {
    "grows when masked": {"subject": "api", "predicate": "notes", "object": "pwd=abcd " * 3600},
    "nothing visible": {"subject": "api", "predicate": "notes", "object": "​"},
    "lone surrogate": {"subject": "api", "predicate": "notes", "object": "x\ud800"},
    "whole fact too long": {
        "subject": "x" * 12_000,
        "predicate": "is",
        "object": "y" * 24_000,
        "text": "short summary",
    },
}


@pytest.mark.parametrize("fact", BAD_LLM_FACTS.values(), ids=BAD_LLM_FACTS.keys())
def test_an_llm_fact_that_cannot_be_stored_keeps_the_note(fact):
    """Reconcile checked an LLM fact's size before masking, and not its text at all: a
    fact grew past the limit, an invisible one was stored, and a surrogate lost the note."""
    reply = json.dumps([fact])
    with MemTree("llm_bad") as mt:
        ids = consolidate(
            mt.store,
            mt.embedder,
            mt.kg,
            "the api moved",
            infer=True,
            llm=lambda system, user: reply,
        )
        assert [mt.get(i).text for i in ids] == ["the api moved"]


def test_the_llm_wording_of_a_fact_is_redacted():
    """The triple was scrubbed, but the LLM's own sentence was stored as written."""
    reply = json.dumps(
        [
            {
                "subject": "prod db",
                "predicate": "login",
                "object": "admin",
                "text": "the prod db password is Xy7kLm9qqZ",
            }
        ]
    )
    with MemTree("llm_text") as mt:
        ids = consolidate(
            mt.store,
            mt.embedder,
            mt.kg,
            "prod db login",
            infer=True,
            llm=lambda system, user: reply,
        )
        assert all("Xy7kLm9qqZ" not in mt.get(i).text for i in ids)


@pytest.mark.parametrize(
    "source",
    ["chat \udcff", "s" * (MAX_TEXT_CHARS + 1), 42],
    ids=["surrogate", "too long", "not text"],
)
def test_a_source_is_checked(source):
    """A source was stored at any size, and a lone surrogate in it crashed the CLI."""
    with MemTree("bad_source") as mt:
        with pytest.raises(MemTreeError):
            mt.add("a note", source=source)
        with pytest.raises(MemTreeError):
            mt.set_fact("api", "runs_on", "Fly", source=source)
        assert mt.stats()["total"] == 0
    if isinstance(source, str):
        assert main(["add", "--project", "bad_source", "a note", "--source", source]) == 1


def test_private_use_glyphs_are_visible_and_blank_fillers_are_not():
    with MemTree("glyphs") as mt:
        assert mt.add("")  # Nerd Font icons
        for blank in ("ㅤ", "⠀⠀"):  # Hangul filler, braille blank
            with pytest.raises(MemTreeError):
                mt.add(blank)
