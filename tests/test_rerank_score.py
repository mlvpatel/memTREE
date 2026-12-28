"""The cross-encoder's probability is the record score; a best match below 0.1 is `weak`
(refused only when MEMTREE_REFUSE_WEAK asks); at most 12 candidates are reranked."""

import sys
import types
from dataclasses import replace

from memtree import mcp_server, rerank
from memtree.core import MemTree
from memtree.embed import StubEmbedder
from memtree.retrieve import RERANK_MAX, WEAK_SCORE, search
from memtree.store import Store


class Calibrated:
    """A reranker whose score is a probability, like bge-reranker-v2-m3's sigmoid."""

    calibrated = True

    def __init__(self, score: float):
        self.score, self.seen = score, 0

    def __call__(self, query, records):
        self.seen = len(records)
        return [replace(r, score=self.score) for r in records]


def _records(s: Store) -> list:
    ids = [row["id"] for row in s.con.execute("SELECT id FROM memories ORDER BY ts")]
    return list(s.records_by_ids(ids).values())


def _store(name: str, n: int) -> tuple[Store, StubEmbedder]:
    s, emb = Store(name), StubEmbedder()
    for i in range(n):
        t = f"note {i} about the staging server"
        s.add(t, embedding=emb.embed([t])[0], model=emb.model, dim=emb.dim)
    return s, emb


def test_at_most_twelve_candidates_are_reranked():
    s, emb = _store("cap", 40)
    rr = Calibrated(0.9)
    res = search(s, emb, "staging server", k=10, threshold=0, reranker=rr)
    assert rr.seen == RERANK_MAX == 12
    assert len(res.records) == 10


def test_past_twelve_the_rest_follow_in_fused_order():
    s, emb = _store("tail", 30)
    res = search(s, emb, "staging server", k=20, threshold=0, reranker=Calibrated(0.9))
    assert len(res.records) == 20
    assert [r.score for r in res.records[:12]] == [0.9] * 12
    tail = [r.score for r in res.records[12:]]
    assert tail == sorted(tail, reverse=True)  # fused scores, still ranked


def test_a_calibrated_score_is_the_record_score():
    s, emb = _store("prob", 3)
    res = search(s, emb, "staging server", k=3, threshold=0, reranker=Calibrated(0.73))
    assert [r.score for r in res.records] == [0.73] * 3
    assert not res.weak


def test_a_best_match_below_the_line_is_weak_but_still_returned(monkeypatch):
    monkeypatch.delenv("MEMTREE_REFUSE_WEAK", raising=False)
    s, emb = _store("weak", 3)
    res = search(s, emb, "staging server", k=3, threshold=0, reranker=Calibrated(WEAK_SCORE / 2))
    assert res.weak and not res.refused
    assert len(res.records) == 3


def test_refusing_weak_matches_is_opt_in(monkeypatch):
    monkeypatch.setenv("MEMTREE_REFUSE_WEAK", "1")
    s, emb = _store("refuse", 3)
    res = search(s, emb, "staging server", k=3, threshold=0, reranker=Calibrated(0.01))
    assert res.refused and res.weak and res.records == []
    assert "weak" in res.reason


def test_a_reranker_without_probabilities_never_flags_weak():
    s, emb = _store("uncal", 3)
    res = search(s, emb, "staging server", k=3, threshold=0, reranker=lambda q, rs: rs)
    assert not res.weak


def test_the_mcp_reply_and_the_cli_say_a_match_is_weak(monkeypatch, capsys):
    from memtree import cli

    monkeypatch.setenv("MEMTREE_THRESHOLD", "0")
    monkeypatch.setenv("MEMTREE_PROJECT", "weakreply")
    with MemTree("weakreply") as mt:
        mt.add("the staging server runs in Frankfurt")
    shared = {"embedder": StubEmbedder(), "llm": None, "reranker": Calibrated(0.02)}
    monkeypatch.setattr(mcp_server, "_SHARED", shared)
    text = mcp_server._call("memory_search", {"query": "staging server"})["content"][0]["text"]
    assert text.startswith("(weak:") and "Frankfurt" in text
    monkeypatch.setattr(cli, "MemTree", lambda p: MemTree(p, reranker=Calibrated(0.02)))
    cli.main(["search", "--project", "weakreply", "staging server"])
    assert capsys.readouterr().out.startswith("(weak:")


def test_the_cross_encoder_runs_in_fp16_and_scores_with_a_sigmoid(monkeypatch):
    calls = {}

    class FakeFR:
        def __init__(self, name, use_fp16):
            calls["fp16"] = use_fp16

        def compute_score(self, pairs, normalize=False):
            calls["normalize"] = normalize
            return [0.2, 0.8][: len(pairs)]

    monkeypatch.setitem(sys.modules, "FlagEmbedding", types.SimpleNamespace(FlagReranker=FakeFR))
    monkeypatch.setattr(rerank, "prepare_local_hf", lambda name: None)
    s, _ = _store("flag", 2)
    rr = rerank.FlagReranker()
    out = rr("staging server", _records(s))
    assert calls == {"fp16": True, "normalize": True}  # FlagEmbedding turns fp16 off on CPU
    assert [r.score for r in out] == [0.8, 0.2] and rr.calibrated


def test_a_failing_reranker_keeps_the_fused_order_and_is_never_weak(monkeypatch, capsys):
    """A failed cross-encoder returned fused scores under `calibrated`, so a threshold
    under 0.1 read them as probabilities: weak, or refused with a score never made."""
    monkeypatch.setenv("MEMTREE_REFUSE_WEAK", "1")

    class Broken(Calibrated):
        def __call__(self, query, records):
            raise RuntimeError("MPS out of memory")

    s, emb = _store("broken", 3)
    fused = search(s, emb, "staging server", k=3, threshold=0)
    res = search(s, emb, "staging server", k=3, threshold=0, reranker=Broken(0.9))
    assert not res.refused and not res.weak
    assert [(r.id, r.score) for r in res.records] == [(r.id, r.score) for r in fused.records]
    assert "MPS out of memory" in capsys.readouterr().err
