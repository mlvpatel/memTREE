from memtree.rerank import StubReranker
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


def test_toon_escapes_pipe_and_newline():
    s = to_toon([_rec("a", "line1\nline2 | piped")])
    assert "\n  " in s  # row indent
    assert "line1 line2 / piped" in s  # newline->space, pipe->slash
