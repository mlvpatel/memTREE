from memtree.mcp_server import handle


def _call(name: str, args: dict, i: int = 1) -> dict:
    return handle(
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )


def test_initialize_and_tools_list():
    r = handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert r["result"]["serverInfo"]["name"] == "memtree"
    tl = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = [t["name"] for t in tl["result"]["tools"]]
    assert "memory_add" in names and "memory_search" in names


def test_add_then_search_roundtrip():
    _call(
        "memory_add", {"project": "mcp1", "text": "the mitochondria is the powerhouse of the cell"}
    )
    _call("memory_add", {"project": "mcp1", "text": "cats sleep a lot"})
    r = _call("memory_search", {"project": "mcp1", "query": "powerhouse mitochondria", "k": 3})
    assert "mitochondria" in r["result"]["content"][0]["text"].lower()


def test_missing_project_errors():
    r = _call("memory_add", {"text": "no project"})
    assert r["result"].get("isError") is True


def test_bad_timestamps_are_tool_errors_not_writes():
    """An MCP host can send `at` as a string or in milliseconds. Both used to be
    accepted: the fact landed with a valid_from far in the future, after which
    every normal write was refused as out-of-order — the pair froze for good."""
    for at in ("inf", "nan", 1789646316850):
        r = _call(
            "memory_fact",
            {
                "project": "mcp_ts",
                "subject": "user",
                "predicate": "lives_in",
                "object": "Paris",
                "at": at,
            },
        )
        assert r["result"].get("isError") is True
        assert "Timestamp" in r["result"]["content"][0]["text"]

    r = _call("memory_add", {"project": "mcp_ts", "text": "note", "at": "inf"})
    assert r["result"].get("isError") is True

    # the pair is untouched, so an ordinary write still works
    ok = _call(
        "memory_fact",
        {"project": "mcp_ts", "subject": "user", "predicate": "lives_in", "object": "Berlin"},
    )
    assert ok["result"].get("isError") is None
    recall = _call("memory_recall", {"project": "mcp_ts", "subject": "user"})
    assert "Berlin" in recall["result"]["content"][0]["text"]


def test_unknown_method():
    r = handle({"jsonrpc": "2.0", "id": 9, "method": "bogus", "params": {}})
    assert r["error"]["code"] == -32601
