"""Temporal KG surfaces: core supersede/as-of + CLI + MCP parity (rules T1/T4)."""

import os
from memtree.cli import main
from memtree.core import MemTree
from memtree.mcp_server import handle


def test_core_supersede_and_asof():
    mt = MemTree("factcore")
    mt.set_fact("user", "lives_in", "Paris", at=1000.0)
    mt.set_fact("user", "lives_in", "Berlin", at=2000.0)
    now = mt.recall_facts(subject="user", predicate="lives_in")
    assert len(now) == 1 and now[0]["object"] == "Berlin"  # current
    past = mt.recall_facts(subject="user", predicate="lives_in", at=1500.0)
    assert len(past) == 1 and past[0]["object"] == "Paris"  # as-of
    assert {r["object"] for r in mt.timeline("user")} == {"Paris", "Berlin"}  # both kept
    mt.close()


def test_cli_fact_recall(capsys):
    base = ["--project", "factcli", "--subject", "user", "--predicate", "lives_in"]
    main(["fact", *base, "--object", "Paris"])
    main(["fact", *base, "--object", "Berlin"])
    main(["recall", "--project", "factcli", "--subject", "user"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "user lives_in Berlin"  # recall shows current only


def _call(n, a):
    a = dict(a)
    project = a.pop("project", None)
    if project:  # the host binds the project, never the model (see test_mcp.py)
        os.environ["MEMTREE_PROJECT"] = project
    return handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": n, "arguments": a}}
    )


def test_mcp_fact_tools():
    _call(
        "memory_fact",
        {"project": "fm", "subject": "u", "predicate": "lives_in", "object": "Paris", "at": 1000},
    )
    _call(
        "memory_fact",
        {"project": "fm", "subject": "u", "predicate": "lives_in", "object": "Berlin", "at": 2000},
    )
    r = _call("memory_recall", {"project": "fm", "subject": "u"})
    assert "Berlin" in r["result"]["content"][0]["text"]
    names = [
        t["name"]
        for t in handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})[
            "result"
        ]["tools"]
    ]
    assert {"memory_fact", "memory_recall", "memory_timeline"} <= set(names)
