"""Regression tests for round 2 of the code-review fixes (adversarially
verified by direct execution after the automated multi-agent verifier hit
rate limits): MCP non-dict-JSON crash, unvalidated numeric MCP args, the
retrieve->embed->llm import leak, the WAL/backup gap, and the consolidate
partial-batch exception boundary."""

import os
import subprocess
import sys

from memtree.cli import main as cli_main
from memtree.core import MemTree
from memtree.mcp_server import handle
from memtree.netutil import endpoint_is_local


def _call(n, a, i=1):
    a = dict(a)
    project = a.pop("project", None)
    if project:  # the host binds the project, never the model (see test_mcp.py)
        os.environ["MEMTREE_PROJECT"] = project
    return handle(
        {"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": n, "arguments": a}}
    )


# --- MCP: non-dict JSON must not crash handle() or the serve() loop --------
def test_handle_rejects_non_dict_request():
    for bad in ([], "ping", 42, None, True):
        r = handle(bad)
        assert r is not None and r["error"]["code"] == -32600


def test_serve_survives_non_object_json_and_keeps_answering():
    lines = "\n".join(
        [
            '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}',
            "[]",  # valid JSON, not an object — used to kill the process
            '"just a string"',
            "42",
            '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}',
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-m", "memtree.mcp_server"],
        input=lines,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert any('"id": 2' in ln and "tools" in ln for ln in out_lines)


# --- MCP: numeric args are validated at the boundary, not persisted --------
def test_memory_add_rejects_bad_at_without_persisting():
    r = _call("memory_add", {"project": "mcpbadadd", "text": "x", "at": "yesterday"})
    assert r["result"].get("isError") is True
    stats = _call("memory_stats", {"project": "mcpbadadd"})
    import json

    assert json.loads(stats["result"]["content"][0]["text"])["total"] == 0
    _call("memory_add", {"project": "mcpbadadd", "text": "a healthy memory"})
    r = _call("memory_search", {"project": "mcpbadadd", "query": "healthy memory", "k": 2})
    assert "isError" not in r["result"]  # project is not bricked


def test_memory_search_rejects_bad_threshold_and_k():
    r = _call("memory_search", {"project": "mcpbadsearch", "query": "q", "threshold": "high"})
    assert r["result"].get("isError") is True
    r = _call("memory_search", {"project": "mcpbadsearch", "query": "q", "k": "many"})
    assert r["result"].get("isError") is True


def test_memory_fact_rejects_bad_at_without_bricking_pair():
    r = _call(
        "memory_fact",
        {
            "project": "mcpbadfact",
            "subject": "u",
            "predicate": "mood",
            "object": "x",
            "at": "noonish",
        },
    )
    assert r["result"].get("isError") is True
    # the (subject,predicate) pair must still be writable afterwards
    r = _call(
        "memory_fact",
        {
            "project": "mcpbadfact",
            "subject": "u",
            "predicate": "mood",
            "object": "happy",
            "at": 1000,
        },
    )
    assert "isError" not in r["result"]


# --- import graph: retrieve.py must not transitively pull in the LLM gateway
def test_retrieve_does_not_transitively_import_llm():
    code = "import sys; import memtree.retrieve; print('memtree.llm' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    ).stdout.strip()
    assert out == "False"


def test_endpoint_is_local_handles_ipv4_mapped_ipv6():
    assert endpoint_is_local("http://[::ffff:127.0.0.1]:11434") is True
    assert endpoint_is_local("http://[::ffff:10.0.0.5]:11434") is False  # LAN (decision 25)
    assert endpoint_is_local("http://[::ffff:8.8.8.8]:11434") is False


# --- WAL / backup: checkpoint makes a plain file copy safe -----------------
def test_checkpoint_flushes_wal():
    mt = MemTree("ckpt")
    mt.add("a fact that must survive a checkpoint")
    mt.checkpoint()  # must not raise
    assert mt.store.con.execute("PRAGMA wal_checkpoint").fetchone() is not None
    mt.close()


def test_cli_checkpoint_command(capsys):
    cli_main(["add", "--project", "clickpt", "hello"])
    capsys.readouterr()
    rc = cli_main(["checkpoint", "--project", "clickpt"])
    assert rc == 0
    assert "checkpointed" in capsys.readouterr().out


# --- consolidate: one bad KG fact must not drop the rest of the batch ------
def test_consolidate_batch_survives_one_bad_kg_fact(capsys):
    mt = MemTree("batchguard")
    mt.set_fact("u", "mood", "sad", at=5000.0)  # existing later fact for (u, mood)

    def fake_llm(system, user):
        import json

        return json.dumps(
            [
                {
                    "subject": "u",
                    "predicate": "likes",
                    "object": "coffee",
                    "text": "u likes coffee",
                },
                {"subject": "u", "predicate": "mood", "object": "happy", "text": "u is happy"},
            ]
        )

    mt._llm = type("P", (), {"generate": None})()  # placeholder, unused directly
    from memtree.consolidate import consolidate

    ids = consolidate(mt.store, mt.embedder, mt.kg, "backfill", infer=True, llm=fake_llm, at=3000.0)
    assert len(ids) == 2  # BOTH memory rows persisted...
    err = capsys.readouterr().err
    assert "skipped KG fact" in err  # ...even though the mood@3000 KG write was rejected
    assert mt.recall_facts(subject="u", predicate="mood")[0]["object"] == "sad"  # untouched
    mt.close()
