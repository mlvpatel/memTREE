"""The dense scan: numpy over unit vectors when numpy is installed, the same scores in
pure Python when it is not; and a lexical hit outside the vector shortlist still gets
its cosine, so fusion weighs it like any other."""

import pytest

from memtree import store as store_mod
from memtree.retrieve import search
from memtree.store import Store, _encode

np = pytest.importorskip("numpy")


class Fixed:
    """An embedder that maps every text to the same vector, so tests set cosines."""

    model, dim = "fixed", 3

    def __init__(self, vec):
        self.vec = vec

    def embed(self, texts):
        return [list(self.vec) for _ in texts]


def _add(s: Store, text: str, vec: list[float]) -> str:
    return s.add(text, embedding=vec, model="fixed", dim=3)


def _fill(s: Store, n: int = 50) -> list[float]:
    import random

    rnd = random.Random(7)
    for i in range(n):
        _add(s, f"note {i}", [rnd.uniform(-1, 1) for _ in range(3)])
    return [0.3, -0.5, 0.8]


def test_numpy_and_pure_python_score_alike(monkeypatch):
    s = Store("alike")
    q = _fill(s)
    fast = s.vector_candidates(q, 10)
    monkeypatch.setattr(store_mod, "np", None)
    slow = s.vector_candidates(q, 10)
    assert [i for i, _ in fast] == [i for i, _ in slow]
    assert all(abs(a - b) < 1e-5 for (_, a), (_, b) in zip(fast, slow))


@pytest.mark.parametrize("numpy_on", [True, False])
def test_a_vector_that_is_not_unit_length_scores_as_its_cosine(monkeypatch, numpy_on):
    if not numpy_on:
        monkeypatch.setattr(store_mod, "np", None)
    s = Store("scaled")
    mid = _add(s, "scaled", [2.0, 0.0, 0.0])
    zero = _add(s, "zero", [0.0, 0.0, 0.0])
    scores = dict(s.vector_candidates([0.5, 0.0, 0.0], 5))
    assert abs(scores[mid] - 1.0) < 1e-6
    assert scores[zero] == 0.0


def test_a_corrupt_or_wrong_size_vector_is_skipped(monkeypatch):
    s = Store("corrupt")
    good = _add(s, "good", [1.0, 0.0, 0.0])
    bad = _add(s, "bad", [1.0, 0.0, 0.0])
    short = _add(s, "short", [1.0, 0.0, 0.0])
    with s.con:
        s.con.execute("UPDATE memories SET embedding=? WHERE id=?", (b"\x00\x01\x02", bad))
        s.con.execute("UPDATE memories SET embedding=? WHERE id=?", (_encode([1.0, 0.0]), short))
    assert [i for i, _ in s.vector_candidates([1.0, 0.0, 0.0], 5)] == [good]


def test_a_lexical_hit_outside_the_vector_shortlist_keeps_its_cosine():
    """With one vector slot, `alpha` (cosine 0.70) takes it; `staging server` (cosine
    0.69, and the only lexical match) used to fuse at 0.3 x bm25 alone and lose."""
    s = Store("ftsonly")
    q = [1.0, 0.0, 0.0]
    _add(s, "alpha", [0.70, (1 - 0.70**2) ** 0.5, 0.0])
    staging = _add(s, "staging server", [0.69, 0.0, (1 - 0.69**2) ** 0.5])
    res = search(s, Fixed(q), "staging server", k=1, over_fetch=1, threshold=0)
    assert [r.id for r in res.records] == [staging]
    assert res.records[0].score > 0.6 * 0.69  # its cosine counted, plus the lexical part
