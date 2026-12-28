"""Stress / property tests for isolation, WAL concurrency, retrieval edges,
and failure modes. Offline-only (stub embedder via conftest).

Collected automatically by pytest (pyproject.toml testpaths=["tests"]).
No src/ module imports this file. No existing tests/test_stress*.py.
DBs are ephemeral under the autouse tmp MEMTREE_HOME fixture.
"""

from __future__ import annotations

import importlib
import shutil
import sqlite3
import sys
import threading
import time
from array import array
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from memtree.consolidate import consolidate
from memtree.core import MemTree
from memtree.embed import StubEmbedder, get_embedder
from memtree.errors import (
    DimensionMismatchError,
    EmbedderIdentityMismatchError,
    MemTreeError,
    ProjectNameError,
)
from memtree.project import project_db_path, validate_project
from memtree.redact import redact
from memtree.retrieve import search as retrieve_search
from memtree.serialize import serialize, to_json, to_toon
from memtree.store import Record, Store
from memtree.validate import MAX_TEXT_CHARS


def _rec(rid: str, text: str, source: str | None = None) -> Record:
    return Record(
        id=rid,
        project="p",
        tier="episodic",
        text=text,
        model=None,
        dim=None,
        entities=[],
        valid_from=0.0,
        invalid_at=None,
        source=source,
        ts=0.0,
    )


# ---------------------------------------------------------------------------
# Concurrent writers + WAL (CLI + hypothetical MCP host)
# ---------------------------------------------------------------------------
def test_concurrent_writers_on_same_project():
    n_workers, n_each = 8, 25
    errors: list[BaseException] = []

    def worker(wid: int) -> list[str]:
        ids: list[str] = []
        mt = MemTree("concur_write")
        try:
            for i in range(n_each):
                ids.extend(mt.add(f"worker {wid} wrote fact {i} about python hiking"))
        except BaseException as e:  # noqa: BLE001 — collect then fail
            errors.append(e)
        finally:
            mt.close()
        return ids

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, w) for w in range(n_workers)]
        all_ids = [mid for f in as_completed(futs) for mid in f.result()]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    assert errors == [], f"concurrent writers raised: {errors!r}"
    expect = n_workers * n_each
    mt = MemTree("concur_write")
    st = mt.stats()
    mt.close()
    assert st["total"] == expect, f"lost writes: {st['total']} != {expect} ({elapsed_ms:.1f}ms)"
    assert len(set(all_ids)) == expect


def test_concurrent_add_and_search():
    stop = threading.Event()
    errors: list[BaseException] = []
    mt_seed = MemTree("concur_rw")
    mt_seed.add("python is a programming language used for data work")
    mt_seed.close()

    def writer() -> None:
        mt = MemTree("concur_rw")
        try:
            i = 0
            while not stop.is_set() and i < 40:
                mt.add(f"episodic note {i} hiking mountains coffee")
                i += 1
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            mt.close()

    def reader() -> None:
        mt = MemTree("concur_rw")
        try:
            for _ in range(40):
                res = mt.search("python programming", k=5, threshold=0.0)
                assert isinstance(res.refused, bool)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            mt.close()

    threads = [threading.Thread(target=writer)] + [
        threading.Thread(target=reader) for _ in range(4)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    stop.set()
    assert errors == [], f"add+search concurrency failed ({elapsed_ms:.1f}ms): {errors!r}"


def test_concurrent_first_write_identity_race():
    """Two connections inserting the first embedder identity must not crash."""
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker(i: int) -> None:
        mt = MemTree("identity_race")
        try:
            barrier.wait(timeout=5)
            mt.add(f"first-wave fact {i} sqlite wal")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            mt.close()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert errors == [], f"identity race: {errors!r}"
    mt = MemTree("identity_race")
    assert mt.stats()["total"] == 8
    mt.close()


# ---------------------------------------------------------------------------
# Per-project isolation
# ---------------------------------------------------------------------------
def test_isolation_under_concurrent_fills():
    def fill(project: str, token: str, n: int = 40) -> None:
        mt = MemTree(project)
        for i in range(n):
            mt.add(f"{token} exclusive memory {i} never crosses")
        mt.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(fill, "iso_alpha", "ALPHASECRET").result()
        pool.submit(fill, "iso_beta", "BETASECRET").result()

    a, b = MemTree("iso_alpha"), MemTree("iso_beta")
    try:
        assert a.stats()["db"] != b.stats()["db"]
        assert a.stats()["total"] == 40 and b.stats()["total"] == 40
        ra = a.search("BETASECRET exclusive", k=8, threshold=0.0)
        rb = b.search("ALPHASECRET exclusive", k=8, threshold=0.0)
        assert all("BETASECRET" not in r.text for r in ra.records)
        assert all("ALPHASECRET" not in r.text for r in rb.records)
        assert a.stats()["db"].endswith("iso_alpha.db")
        assert b.stats()["db"].endswith("iso_beta.db")
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize(
    "name",
    [
        "",
        "../evil",
        "..",
        "foo/bar",
        "foo\\bar",
        "/etc/passwd",
        "has space",
        "UpperCase",
        "name with\x00null",
        "a" * 80,
        ".",
        "-",
        "_hidden",
        "プロジェクト",
    ],
)
def test_path_traversal_and_invalid_project_names(name: str):
    with pytest.raises(ProjectNameError):
        validate_project(name)
    with pytest.raises(ProjectNameError):
        MemTree(name)


def test_valid_project_names_accepted():
    for name in ("a", "p1", "my.app", "foo_bar-2"):
        mt = MemTree(name)
        mt.add("ok")
        mt.close()


# ---------------------------------------------------------------------------
# Supersede, don't overwrite
# ---------------------------------------------------------------------------
def test_rapid_contradictory_kg_writes_keep_history():
    mt = MemTree("supersede_kg")
    n = 30
    for i in range(n):
        mt.set_fact("user", "lives_in", f"City{i}", at=1000.0 + i)
    now = mt.recall_facts(subject="user", predicate="lives_in")
    tl = mt.timeline("user")
    mt.close()
    assert len(now) == 1 and now[0]["object"] == f"City{n - 1}"
    assert len(tl) == n
    assert sum(1 for e in tl if e["invalid_at"] is None) == 1


def test_forget_then_search_does_not_return_row():
    mt = MemTree("forget_search")
    (mid,) = mt.add("I keep a pet axolotl named Pinky")
    hit = mt.search("axolotl Pinky", k=5, threshold=0.0)
    assert not hit.refused and any(r.id == mid for r in hit.records)
    assert mt.forget(mid) is True
    assert mt.get(mid) is not None  # row kept
    after = mt.search("axolotl Pinky", k=5, threshold=0.0)
    mt.close()
    assert all(r.id != mid for r in after.records)


def test_reconcile_without_llm_does_not_clobber():
    mt = MemTree("recon_raw")
    a = mt.reconcile("I live in Paris")
    b = mt.reconcile("I live in Berlin")
    assert len(a) == 1 and len(b) == 1 and a[0] != b[0]
    assert mt.stats()["total"] == 2
    assert mt.stats()["active"] == 2
    mt.close()


def test_reconcile_with_llm_supersedes_kg_on_conflict():
    mt = MemTree("recon_llm")

    def llm_paris(system, user):
        return (
            '[{"subject":"user","predicate":"lives_in","object":"Paris",'
            '"text":"user lives in Paris"}]'
        )

    def llm_berlin(system, user):
        return (
            '[{"subject":"user","predicate":"lives_in","object":"Berlin",'
            '"text":"user lives in Berlin"}]'
        )

    consolidate(
        mt.store, mt.embedder, mt.kg, "moved to Paris", infer=True, llm=llm_paris, at=1000.0
    )
    consolidate(
        mt.store, mt.embedder, mt.kg, "moved to Berlin", infer=True, llm=llm_berlin, at=2000.0
    )
    now = mt.recall_facts(subject="user", predicate="lives_in")
    tl = mt.timeline("user")
    mt.close()
    assert now[0]["object"] == "Berlin"
    assert {e["object"] for e in tl} == {"Paris", "Berlin"}


# ---------------------------------------------------------------------------
# FTS5 + vector hybrid: empty / huge / unicode / adversarial
# ---------------------------------------------------------------------------
def test_empty_query_refuses_at_default_threshold():
    mt = MemTree("empty_q")
    mt.add("python is great for data work")
    res = mt.search("", k=5)
    mt.close()
    assert res.refused and res.records == []


def test_whitespace_and_stopword_queries_do_not_crash():
    mt = MemTree("stop_q")
    mt.add("the cat sat on the mat near python")
    for q in ("   ", "the the the", "a an the", "???", "***"):
        res = mt.search(q, k=5, threshold=0.0)
        assert isinstance(res.refused, bool)
    mt.close()


def test_huge_query_does_not_crash():
    mt = MemTree("huge_q")
    mt.add("needle term python appears once")
    huge = " ".join(f"tok{i}" for i in range(4000))
    t0 = time.perf_counter()
    res = mt.search(huge, k=5, threshold=0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    mt.close()
    assert isinstance(res.refused, bool)
    assert elapsed_ms < 15_000, f"huge query too slow: {elapsed_ms:.0f}ms"


def test_fts_operator_chars_are_literal():
    mt = MemTree("fts_ops")
    mt.add("python AND sqlite OR wal NEAR memory")
    res = mt.search('python AND sqlite OR "wal" * ^', k=5, threshold=0.0)
    mt.close()
    assert isinstance(res.refused, bool)  # must not raise OperationalError


def test_null_byte_roundtrip():
    mt = MemTree("nullbyte")
    payload = "hello\x00world python"
    (mid,) = mt.add(payload)
    stored = mt.get(mid)
    mt.close()
    assert stored is not None
    assert stored.text == payload


def test_unicode_cjk_and_emoji_roundtrip():
    mt = MemTree("unicode")
    payload = "東京に引っ越した 🎉 and I drink 抹茶 every morning"
    (mid,) = mt.add(payload)
    got = mt.get(mid)
    assert got is not None and got.text == payload
    res = mt.search("東京 抹茶", k=5, threshold=0.0)
    mt.close()
    # retrieval may be weak (stub tokens are [a-z0-9]+ only) but must not crash
    assert isinstance(res.refused, bool)
    if not res.refused:
        assert any(r.id == mid for r in res.records)


def test_binaryish_and_control_chars_do_not_crash_search():
    mt = MemTree("ctrl")
    mt.add("python\tcontrol\nformfeed\x0c end")
    res = mt.search("python\x00\x01\x1f control", k=5, threshold=0.0)
    mt.close()
    assert isinstance(res.refused, bool)


def test_search_k_zero_and_negative():
    mt = MemTree("kedge")
    mt.add("python hiking coffee")
    with pytest.raises(MemTreeError):
        mt.search("python", k=0, threshold=0.0)
    with pytest.raises(MemTreeError):
        mt.search("python", k=-1, threshold=0.0)
    mt.close()


# ---------------------------------------------------------------------------
# Embedding dim lock-in
# ---------------------------------------------------------------------------
def test_dim_lock_in_detects_wrong_dim_and_model():
    s = Store("dimlock")
    s.add("x", embedding=[0.1, 0.2, 0.3], model="m", dim=3)
    with pytest.raises(EmbedderIdentityMismatchError):
        s.add("y", embedding=[0.1] * 8, model="m", dim=8)
    with pytest.raises(EmbedderIdentityMismatchError):
        s.add("z", embedding=[0.1, 0.2, 0.3], model="other", dim=3)
    s.close()


def test_declared_dim_lying_about_vector_length():
    s = Store("dimlie")
    s.add("x", embedding=[0.1, 0.2, 0.3], model="m", dim=3)
    with pytest.raises(DimensionMismatchError):
        s.add("y", embedding=[0.1, 0.2], model="m", dim=3)
    # a lying blob already on disk must be skipped on read, not crash search
    mid = s.add("z", embedding=[0.1, 0.2, 0.3], model="m", dim=3)
    s.con.execute(
        "UPDATE memories SET embedding=? WHERE id=?", (array("f", [0.1, 0.2]).tobytes(), mid)
    )
    s.con.commit()
    vc = s.vector_candidates([0.1, 0.2, 0.3], k=5)
    s.close()
    assert all(isinstance(score, float) for _, score in vc)


# ---------------------------------------------------------------------------
# Grounding-threshold refusal
# ---------------------------------------------------------------------------
def test_high_threshold_refuses_even_with_lexical_overlap():
    mt = MemTree("thr_high")
    mt.add("python is my favorite programming language")
    res = mt.search("python programming", k=5, threshold=0.99)
    mt.close()
    assert res.refused and res.records == []
    assert res.reason


def test_out_of_corpus_refuses_under_default_threshold():
    mt = MemTree("thr_ood")
    mt.add("I drink two cups of coffee every morning")
    res = mt.search("quantum chromodynamics lagrangian gauge", k=3)
    mt.close()
    assert res.refused and res.records == []


# ---------------------------------------------------------------------------
# Secret / PII write blocking
# ---------------------------------------------------------------------------
def test_bulk_secrets_never_persist():
    secrets = [
        "api_key=SUPERSECRETVALUE123",
        "token: gh" + "p_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "postgres://user:s3cr3tpass@localhost/db",
        "Bearer aaaabbbbccccddddeeeeffffgggghhhh",
        "AKIA" + "IOSFODNN7EXAMPLE leaked",
    ]
    mt = MemTree("secrets_bulk")
    ids = []
    for s in secrets:
        ids.extend(mt.add(s))
    for mid in ids:
        text = mt.get(mid).text
        assert "[REDACTED]" in text
        assert "SUPERSECRETVALUE123" not in text
        assert "s3cr3tpass" not in text
        assert "gh" + "p_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" not in text
    mt.close()


def test_redact_does_not_eat_ordinary_pii_names():
    clean, found = redact("Dana in Berlin emailed me about the roadmap")
    assert clean.endswith("roadmap") and found == []


# ---------------------------------------------------------------------------
# Large payload / many facts
# ---------------------------------------------------------------------------
def test_large_text_payload_roundtrip():
    blob = ("python " * 50) + ("x" * (MAX_TEXT_CHARS - 350))  # at the limit
    mt = MemTree("huge_payload")
    t0 = time.perf_counter()
    (mid,) = mt.add(blob)
    add_ms = (time.perf_counter() - t0) * 1000
    got = mt.get(mid)
    mt.close()
    assert got is not None and got.text == blob
    assert add_ms < 10_000, f"large add slow: {add_ms:.0f}ms"


def test_thousands_of_rows_search_latency():
    n = 1500
    mt = MemTree("scale")
    t_add = time.perf_counter()
    target = None
    for i in range(n):
        ids = mt.add(f"memory row {i} about miscellaneous hobbies and snacks")
        if i == 777:
            target = mt.add("UNIQUE_NEEDLE_TERM axolotl plays jazz harmonica")[0]
        else:
            _ = ids
    add_ms = (time.perf_counter() - t_add) * 1000

    t_search = time.perf_counter()
    res = mt.search("UNIQUE_NEEDLE_TERM axolotl harmonica", k=5, threshold=0.0)
    search_ms = (time.perf_counter() - t_search) * 1000
    st = mt.stats()
    mt.close()

    assert st["total"] == n + 1
    assert not res.refused
    assert any(r.id == target for r in res.records)
    assert add_ms < 60_000, f"1500 inserts too slow: {add_ms:.0f}ms"
    assert search_ms < 15_000, f"search over 1500 rows too slow: {search_ms:.0f}ms"


# ---------------------------------------------------------------------------
# Checkpoint / WAL leftover
# ---------------------------------------------------------------------------
def test_checkpoint_then_plain_copy_keeps_rows():
    mt = MemTree("wal_safe")
    mt.add("checkpoint-visible fact xyzzy")
    wal = Path(str(mt.store.path) + "-wal")
    mt.checkpoint()
    dest = mt.store.path.parent / "copied_safe.db"
    shutil.copy2(mt.store.path, dest)
    mt.close()
    con = sqlite3.connect(str(dest))
    try:
        n = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    finally:
        con.close()
    assert n == 1
    # TRUNCATE should leave an empty wal (or none)
    if wal.exists():
        assert wal.stat().st_size == 0


def test_copy_without_checkpoint_while_writer_open():
    """Document the WAL hazard: copying only .db while a writer is live."""
    mt = MemTree("wal_unsafe")
    mt.add("wal-only payload must not vanish after checkpoint")
    src = mt.store.path
    dest = src.parent / "copied_unsafe.db"
    shutil.copy2(src, dest)
    con = sqlite3.connect(f"file:{dest}?mode=ro", uri=True)
    try:
        try:
            n = con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        except sqlite3.DatabaseError:
            n = -1  # copy was unreadable without the WAL
    finally:
        con.close()
    mt.checkpoint()
    mt.close()
    # After checkpoint the live DB must still have the row (writer path is fine).
    mt2 = MemTree("wal_unsafe")
    assert mt2.stats()["total"] == 1
    mt2.close()
    # n==0 or n==-1 documents the backup hazard; n==1 means SQLite already flushed.
    assert n in (0, 1, -1)


# ---------------------------------------------------------------------------
# Missing optional backends
# ---------------------------------------------------------------------------
def test_sqlite_vec_absent_exact_cosine_still_works():
    with pytest.raises(ImportError):
        importlib.import_module("sqlite_vec")
    s, emb = Store("novec"), StubEmbedder()
    v = emb.embed(["python is great"])[0]
    s.add("python is great", embedding=v, model=emb.model, dim=emb.dim)
    s.add(
        "unrelated cats", embedding=emb.embed(["unrelated cats"])[0], model=emb.model, dim=emb.dim
    )
    res = retrieve_search(s, emb, "python", k=2, threshold=0.0)
    s.close()
    assert not res.refused
    assert "python" in res.records[0].text


def _hide_flag_backend(monkeypatch):
    """Make bge-m3 missing whether or not the `flag` extra is installed."""
    for backend in ("torch", "FlagEmbedding"):
        monkeypatch.setitem(sys.modules, backend, None)  # importing it now fails


def test_missing_heavy_embedder_falls_back_to_stub(monkeypatch, capsys):
    _hide_flag_backend(monkeypatch)
    monkeypatch.setenv("MEMTREE_EMBED", "bge-m3")
    monkeypatch.delenv("MEMTREE_STRICT_EMBED", raising=False)
    e = get_embedder("bge-m3")
    assert e.model == "stub"
    err = capsys.readouterr().err
    assert "unavailable" in err or "stub" in err.lower() or e.model == "stub"


def test_strict_embed_hard_fails(monkeypatch):
    _hide_flag_backend(monkeypatch)
    monkeypatch.setenv("MEMTREE_STRICT_EMBED", "1")
    with pytest.raises(MemTreeError):
        get_embedder("bge-m3")


# ---------------------------------------------------------------------------
# Corrupt / malformed DB, missing tables
# ---------------------------------------------------------------------------
def test_corrupt_db_raises_on_open(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMTREE_HOME", str(tmp_path))
    path = project_db_path("corrupt")
    path.write_bytes(b"this is not a sqlite database\x00\x01")
    with pytest.raises((sqlite3.DatabaseError, sqlite3.OperationalError)):
        Store("corrupt")


def test_missing_table_does_not_silently_succeed():
    s = Store("droptable")
    s.add("keep me")
    s.con.execute("DROP TABLE memories")
    s.con.commit()
    with pytest.raises(sqlite3.OperationalError):
        s.add("should fail")
    s.close()


def test_truncated_embedding_blob_does_not_crash_search():
    s, emb = Store("badblob"), StubEmbedder()
    v = emb.embed(["python"])[0]
    mid = s.add("python", embedding=v, model=emb.model, dim=emb.dim)
    s.con.execute("UPDATE memories SET embedding=? WHERE id=?", (b"\x00\x01", mid))
    s.con.commit()
    vc = s.vector_candidates(v, k=5)
    s.close()
    assert isinstance(vc, list)


# ---------------------------------------------------------------------------
# TOON vs JSON serialization edge cases
# ---------------------------------------------------------------------------
def test_serialize_empty_and_single_and_pair():
    assert serialize([]) == "[]" or serialize([]).startswith("[")
    one = serialize([_rec("a", "hello")])
    assert one.startswith("[")
    two = serialize([_rec("a", "hello"), _rec("b", "world")])
    assert two.startswith("records[2]{")


def test_toon_survives_unicode_pipes_newlines_empty_source():
    recs = [
        _rec("a", "line1\nline2 | piped 東京"),
        _rec("b", "", source=None),
    ]
    s = to_toon(recs)
    assert " | " in s
    assert "\n" in s
    assert '"line1\\nline2 | piped 東京"' in s  # quoted, so it reads back verbatim
    json_s = to_json(recs)
    assert "\\n" in json_s or "line1" in json_s


def test_toon_column_count_stable_with_huge_text():
    recs = [_rec("a", "x" * 5000), _rec("b", "y" * 5000)]
    lines = to_toon(recs).splitlines()
    assert lines[0].startswith("records[2]{")
    assert all(line.count(" | ") == 4 for line in lines[1:])


# ---------------------------------------------------------------------------
# Connection churn / close safety
# ---------------------------------------------------------------------------
def test_reopen_same_project_sees_prior_rows():
    mt = MemTree("reopen")
    (mid,) = mt.add("persisted across close")
    mt.close()
    mt2 = MemTree("reopen")
    assert mt2.get(mid) is not None
    assert mt2.stats()["total"] == 1
    mt2.close()


def test_ops_after_close_raise():
    mt = MemTree("closed")
    mt.add("x")
    mt.close()
    with pytest.raises(sqlite3.ProgrammingError):
        mt.add("y")
