import dataclasses
import json

from memtree import mcp_server, rerank
from memtree.core import MemTree
from memtree.factory import make_reranker
from memtree.rerank import FlagReranker, StubReranker
from memtree.serialize import serialize, to_toon
from memtree.store import Record


def _rec(rid: str, text: str) -> Record:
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
        source=None,
        ts=0.0,
    )


def test_reranker_reorders_by_relevance():
    rr = StubReranker()
    recs = [
        _rec("1", "cats and dogs"),
        _rec("2", "python programming language"),
        _rec("3", "weather today"),
    ]
    out = rr("python language", recs)
    assert out[0].id == "2"  # most overlapping to the top


def test_reranker_deterministic():
    rr = StubReranker()
    recs = [_rec("a", "x y"), _rec("b", "y z")]
    assert [r.id for r in rr("y", recs)] == [r.id for r in rr("y", recs)]


def test_toon_for_uniform_set():
    recs = [_rec("a", "hello"), _rec("b", "world")]
    s = serialize(recs)
    assert s.startswith("records[2]{") and " | " in s


def test_json_for_single_record():
    s = serialize([_rec("a", "hello")])
    assert s.startswith("[") and '"id":"a"' in s


def _cells(row: str) -> list[str]:
    """Read one TOON row back: cells are split on ' | ', and a quoted cell is JSON."""
    rest, out = row[2:], []
    while True:
        if rest.startswith('"'):
            value, end = json.JSONDecoder().raw_decode(rest)
        else:
            end = rest.find(" | ")
            end = len(rest) if end < 0 else end
            value = rest[:end]
        out.append(value)
        if end == len(rest):
            return out
        assert rest[end : end + 3] == " | "
        rest = rest[end + 3 :]


def test_toon_returns_text_and_source_verbatim():
    """Rule R2: a saved command must come back as saved, not `ps aux / grep x`."""
    texts = [
        "ps aux | grep x",
        "line1\nline2\r\n\tindented",
        ' "quoted" C:\\path ',
        "東京 a\u2028b\u2029c\x85d",
        "plain",
    ]
    recs = [_rec(str(i), t) for i, t in enumerate(texts)]
    recs[0] = dataclasses.replace(recs[0], source="a|b")
    rows = to_toon(recs).splitlines()[1:]
    assert len(rows) == len(texts)  # no row is split by a line break in its text
    assert [_cells(r)[2] for r in rows] == texts
    assert _cells(rows[0])[4] == "a|b"
    assert " | plain | " in rows[4]  # plain text stays unquoted: cheap to read
    assert "東京" in rows[3]  # and readable, not \\u-escaped


def test_a_missing_reranker_keeps_the_fused_order_and_says_so(monkeypatch, capsys):
    """The keyword stub used to stand in silently and could push the best match out."""
    monkeypatch.delenv("MEMTREE_RERANK")
    monkeypatch.setenv("MEMTREE_PROFILE", "accuracy-max")

    class Missing:
        name = FlagReranker.name

        def __init__(self) -> None:
            raise ImportError("No module named 'FlagEmbedding'")

    monkeypatch.setattr(rerank, "FlagReranker", Missing)
    assert make_reranker() is None
    assert "reranker" in capsys.readouterr().err
    with MemTree("no_reranker") as mt:
        st = mt.stats()
    assert st["reranker_requested"] == "bge-reranker-v2-m3"
    assert st["reranker"] is None


def test_the_server_tries_a_missing_reranker_once(monkeypatch, capsys):
    """MemTree took reranker=None as 'not given' and built it again on every call."""
    monkeypatch.delenv("MEMTREE_RERANK")
    monkeypatch.setenv("MEMTREE_PROFILE", "accuracy-max")
    monkeypatch.setenv("MEMTREE_PROJECT", "once")
    monkeypatch.setattr(mcp_server, "_SHARED", {})
    tries = []

    class Missing:
        name = FlagReranker.name

        def __init__(self) -> None:
            tries.append(1)
            raise ImportError("No module named 'FlagEmbedding'")

    monkeypatch.setattr(rerank, "FlagReranker", Missing)
    for i in range(3):
        call = {"name": "memory_search", "arguments": {"query": "x"}}
        mcp_server.handle({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": call})
    assert len(tries) == 1
    assert capsys.readouterr().err.count("unavailable") == 1


def test_stats_names_the_reranker_in_use():
    with MemTree("stub_reranker") as mt:  # the suite asks for the stub
        st = mt.stats()
    assert st["reranker_requested"] == st["reranker"] == "stub-reranker"
    with MemTree("own_reranker", reranker=lambda q, recs: recs) as mt:
        assert mt.stats()["reranker"] == "function"  # one without a name still shows


def test_toon_survives_a_time_that_is_not_a_number():
    """Stores from before timestamps were validated can hold text where a time goes."""
    recs = [dataclasses.replace(_rec("a", "x"), valid_from="abc"), _rec("b", "y")]  # type: ignore[arg-type]
    assert _cells(to_toon(recs).splitlines()[1])[3] == "abc"
