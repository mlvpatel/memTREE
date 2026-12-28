"""Regression tests for the code-review findings (one section per finding)."""

import os
import pytest

from memtree.cli import main as cli_main
from memtree.core import MemTree
from memtree.embed import OllamaEmbedder, StubEmbedder
from memtree.errors import MemTreeError
from memtree.lexical import get_bm25_params
from memtree.mcp_server import handle
from memtree.serialize import to_toon
from memtree.store import Record, Store


def _call(n, a, i=1):
    a = dict(a)
    project = a.pop("project", None)
    if project:  # the host binds the project, never the model (see test_mcp.py)
        os.environ["MEMTREE_PROJECT"] = project
    return handle(
        {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": n, "arguments": a}}
    )


# --- #1: a bad tool call must never kill the MCP server ---------------------
def test_mcp_survives_bad_project_name():
    r = _call("memory_add", {"project": "Bad Name!", "text": "x"})
    assert r["result"].get("isError") is True
    assert "invalid project name" in r["result"]["content"][0]["text"]


def test_mcp_survives_bad_k_and_keeps_serving():
    r = _call("memory_search", {"project": "mcpsurvive", "query": "q", "k": "bogus"})
    assert r["result"].get("isError") is True
    # server still functional after the error
    _call("memory_add", {"project": "mcpsurvive", "text": "still alive and serving"})
    r = _call("memory_search", {"project": "mcpsurvive", "query": "alive serving", "k": 3})
    assert "alive" in r["result"]["content"][0]["text"]


# --- #2: FTS candidates respect validity / as-of / tier ---------------------
def test_fts_candidates_exclude_invalidated():
    s, emb = Store("ftsval"), StubEmbedder()
    v = emb.embed(["zanzibar spice market"])[0]
    mid = s.add("zanzibar spice market", embedding=v, model=emb.model, dim=emb.dim)
    assert any(m == mid for m, _ in s.fts_candidates("zanzibar", 5))
    s.invalidate(mid)
    assert all(m != mid for m, _ in s.fts_candidates("zanzibar", 5))
    s.close()


def test_fts_candidates_asof_and_tier():
    s, emb = Store("ftsasof"), StubEmbedder()
    v = emb.embed(["quokka island"])[0]
    mid = s.add(
        "quokka island",
        tier="semantic",
        embedding=v,
        model=emb.model,
        dim=emb.dim,
        valid_from=100.0,
    )
    s.invalidate(mid, at=200.0)
    assert any(m == mid for m, _ in s.fts_candidates("quokka", 5, at=150.0))
    assert all(m != mid for m, _ in s.fts_candidates("quokka", 5, at=250.0))
    assert all(m != mid for m, _ in s.fts_candidates("quokka", 5, at=150.0, tier="episodic"))
    s.close()


# --- #6: WAL + busy_timeout -------------------------------------------------
def test_wal_mode_enabled():
    s = Store("walcheck")
    assert s.con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert s.con.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    s.close()


# --- #3: external embedding endpoint requires explicit opt-in (P4) ----------
def test_ollama_embedder_gates_external_endpoint(monkeypatch):
    monkeypatch.delenv("MEMTREE_ALLOW_HOSTS", raising=False)
    with pytest.raises(MemTreeError):
        OllamaEmbedder(url="https://api.example.com")
    OllamaEmbedder(url="http://localhost:11434")  # local: fine, no network at init
    with pytest.raises(MemTreeError):  # the LAN needs an opt-in too (decision 25)
        OllamaEmbedder(url="http://192.168.1.7:11434")
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "api.example.com 192.168.1.7")
    OllamaEmbedder(url="http://192.168.1.7:11434")  # allowlisted private IP: http is fine
    OllamaEmbedder(url="https://api.example.com")  # explicit opt-in: allowed


# --- #4: superseded facts cannot be resurrected; timeline is append-only ----
def test_kg_rejects_out_of_order_writes_and_no_resurrect():
    mt = MemTree("kgguard")
    mt.set_fact("u", "lives_in", "Paris", at=1000.0)
    mt.set_fact("u", "lives_in", "Berlin", at=2000.0)
    with pytest.raises(MemTreeError):
        mt.set_fact("u", "lives_in", "Paris", at=1000.0)  # replaying history
    # direct re-assert of the identical old edge must NOT resurrect it
    assert mt.kg.add_triple("u", "lives_in", "Paris", valid_from=1000.0) is False
    tl = {r["object"]: r["invalid_at"] for r in mt.timeline("u")}
    assert tl["Paris"] is not None and tl["Berlin"] is None
    # identical current fact at the identical instant: idempotent no-op
    mt.set_fact("u", "lives_in", "Berlin", at=2000.0)
    assert len(mt.timeline("u")) == 2
    mt.close()


# --- #5: edge mutations are audited (rule T3) --------------------------------
def test_kg_mutations_audited():
    mt = MemTree("kgaudit")
    mt.set_fact("u", "likes", "tea", at=1000.0)
    mt.set_fact("u", "likes", "coffee", at=2000.0)
    events = [r["event"] for r in mt.store.con.execute("SELECT event FROM history")]
    assert "edge_add" in events and "edge_invalidate" in events
    mt.close()


# --- #7: reembed migrates the (model, dim) identity --------------------------
def test_reembed_migrates_identity():
    mt = MemTree("reemb", embedder=StubEmbedder(dim=16))
    mt.add("alpha beta")
    mt.add("gamma delta")
    assert mt.stats()["embedder"] == "stub:16"
    assert mt.store.reembed(StubEmbedder(dim=32)) == 2
    assert mt.stats()["embedder"] == "stub:32"
    mt.close()
    mt2 = MemTree("reemb", embedder=StubEmbedder(dim=32))  # new identity now accepted
    mt2.add("epsilon zeta")
    res = mt2.search("gamma delta", k=2, threshold=0.05)
    assert not res.refused and "gamma" in res.records[0].text
    mt2.close()


# --- #8: CLI prints friendly errors, exit 1 ----------------------------------
def test_cli_friendly_error_on_bad_project(capsys):
    rc = cli_main(["add", "--project", "Bad Name", "hello"])
    assert rc == 1
    assert "invalid project name" in capsys.readouterr().err


def test_cli_friendly_error_on_out_of_order_fact(capsys):
    base = ["--project", "cliooo", "--subject", "u", "--predicate", "lives_in"]
    assert cli_main(["fact", *base, "--object", "Berlin", "--at", "2000"]) == 0
    rc = cli_main(["fact", *base, "--object", "Paris", "--at", "1000"])
    assert rc == 1
    assert "predates" in capsys.readouterr().err


# --- #9: tier validated; TOON escapes every field ----------------------------
def test_tier_validated_at_core():
    mt = MemTree("tiers")
    with pytest.raises(MemTreeError):
        mt.add("x", tier="bogus")
    mt.close()


def test_toon_escapes_all_fields():
    def rec(text, source):
        return Record(
            id="aaaa",
            project="p",
            tier="episodic",
            text=text,
            model=None,
            dim=None,
            entities=[],
            valid_from=1.0,
            invalid_at=None,
            source=source,
            ts=1.0,
        )

    out = to_toon([rec("pipe|in|text", "src|x"), rec("plain", None)])
    row = out.splitlines()[1]
    assert '| "pipe|in|text" |' in row and row.endswith('| "src|x"')  # quoted, verbatim


# --- #11: bm25 params follow the tokens the MATCH actually uses --------------
def test_bm25_params_use_content_tokens():
    # 8 raw words but 3 content tokens -> same params as the bare 3-token query
    assert get_bm25_params("what is the best database for my needs") == get_bm25_params(
        "best database needs"
    )


# --- #12: MCP memory_search supports as-of + threshold ------------------------
def test_mcp_search_asof():
    _call("memory_add", {"project": "mcpasof", "text": "quokka island fact", "at": 100.0})
    r = _call(
        "memory_search",
        {"project": "mcpasof", "query": "quokka island", "at": 50.0, "threshold": 0.05},
    )
    assert "no memory" in r["result"]["content"][0]["text"]  # not yet valid at t=50
    r = _call(
        "memory_search",
        {"project": "mcpasof", "query": "quokka island", "at": 150.0, "threshold": 0.05},
    )
    assert "quokka" in r["result"]["content"][0]["text"]
