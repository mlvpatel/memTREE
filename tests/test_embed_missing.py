"""Memories stored without a vector (hook captures, decision 22) get one before search."""

import pytest

from memtree.cli import main
from memtree.core import MemTree
from memtree.embed import StubEmbedder
from memtree.errors import DimensionMismatchError, EmbedderIdentityMismatchError
from memtree.schema import immediate
from memtree.store import Store, _encode


class Counting(StubEmbedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def _captured(project: str, *texts: str) -> list[str]:
    with Store(project) as st:
        return [st.add(t, source="claude-code:s1") for t in texts]


def _unembedded(st: Store) -> int:
    return st.con.execute("SELECT COUNT(*) FROM memories WHERE embedding IS NULL").fetchone()[0]


def test_a_memory_without_a_vector_is_found_by_search():
    # Keyword evidence alone scores just under the refusal threshold (decision 22).
    (mid,) = _captured("fill", "the staging database moved to Frankfurt")
    with MemTree("fill") as mt:
        res = mt.search("the staging database moved to Frankfurt")
        assert not res.refused and mid in [r.id for r in res.records]
        assert mt.get(mid).model == "stub"


def test_vectors_are_filled_in_batches_and_existing_ones_kept():
    _captured("fill", *(f"captured turn number {i}" for i in range(70)))
    with MemTree("fill") as mt:
        kept = mt.add("a note embedded when it was added")[0]
        blob_sql = "SELECT embedding FROM memories WHERE id=?"
        blob = mt.store.con.execute(blob_sql, (kept,)).fetchone()[0]
        emb = Counting()
        assert mt.store.embed_missing(emb, batch=32) == 70
        assert emb.calls == 3
        assert _unembedded(mt.store) == 0
        assert mt.store.con.execute(blob_sql, (kept,)).fetchone()[0] == blob


def test_never_filled_by_a_stub_standing_in_for_a_missing_backend(capsys):
    _captured("fill", "a captured turn")
    with Store("fill") as st:
        assert st.embed_missing(StubEmbedder(fallback_for="BAAI/bge-m3")) == 0
        assert _unembedded(st) == 1
    assert "no vector" in capsys.readouterr().err


def test_a_mismatched_embedder_sends_no_text_to_the_model():
    with MemTree("fill") as mt:
        mt.add("embedded with the stub")  # locks the store to stub:64
    _captured("fill", "a captured turn")
    emb = Counting(dim=32)
    with Store("fill") as st:
        with pytest.raises(EmbedderIdentityMismatchError):
            st.embed_missing(emb)
    assert emb.calls == 0


def test_each_filled_vector_is_audited():
    ids = _captured("fill", "one note", "two notes")
    with Store("fill") as st:
        st.embed_missing(StubEmbedder())
        rows = st.con.execute("SELECT mid FROM history WHERE event='embed'").fetchall()
    assert sorted(r[0] for r in rows) == sorted(ids)


def test_a_vector_written_meanwhile_is_kept():
    first, second = _captured("fill", "one note", "two notes")
    other = [1.0] + [0.0] * 63

    class Racing(StubEmbedder):
        def embed(self, texts):
            with Store("fill") as elsewhere, immediate(elsewhere.con):
                elsewhere.con.execute(  # another process embeds `first` meanwhile
                    "UPDATE memories SET embedding=?, model='stub', dim=64 WHERE id=?",
                    (_encode(other), first),
                )
            return super().embed(texts)

    with Store("fill") as st:
        assert st.embed_missing(Racing()) == 1
        blob = st.con.execute("SELECT embedding FROM memories WHERE id=?", (first,))
        assert blob.fetchone()[0] == _encode(other)


def test_a_vector_of_the_wrong_size_is_refused():
    _captured("fill", "one note", "two notes")

    class Short(StubEmbedder):
        def embed(self, texts):
            vecs = super().embed(texts)
            return vecs[:1] + [v[:10] for v in vecs[1:]]

    with Store("fill") as st:
        with pytest.raises(DimensionMismatchError):
            st.embed_missing(Short())
        assert _unembedded(st) == 2


def test_a_failing_backend_does_not_break_search(capsys):
    with MemTree("fill") as mt:
        good = mt.add("the deploy target is a Raspberry Pi")[0]
    _captured("fill", "POISON turn the backend cannot embed")

    class Failing(StubEmbedder):
        def embed(self, texts):
            if any("POISON" in t for t in texts):
                raise RuntimeError("backend down")
            return super().embed(texts)

    with MemTree("fill", embedder=Failing()) as mt:
        res = mt.search("the deploy target is a Raspberry Pi")
        assert good in [r.id for r in res.records]
    assert "backend down" in capsys.readouterr().err


def test_cli_reembed_missing(capsys):
    _captured("fill", "one note", "two notes")
    assert main(["reembed", "--project", "fill", "--missing"]) == 0
    assert "2" in capsys.readouterr().out
    with Store("fill") as st:
        assert _unembedded(st) == 0


def test_cli_reembed_missing_refuses_a_stand_in_stub(monkeypatch, capsys):
    _captured("fill", "one note")
    monkeypatch.setattr(
        "memtree.core.make_embedder", lambda: StubEmbedder(fallback_for="BAAI/bge-m3")
    )
    assert main(["reembed", "--project", "fill", "--missing"]) == 1
    assert "stub" in capsys.readouterr().err
