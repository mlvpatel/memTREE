from memtree.embed import StubEmbedder
from memtree.retrieve import search
from memtree.store import Store


def _seed(store: Store, emb: StubEmbedder, texts: list[str], tier: str = "episodic") -> None:
    for t in texts:
        v = emb.embed([t])[0]
        store.add(t, tier=tier, embedding=v, model=emb.model, dim=emb.dim)


def test_stub_embedder_deterministic_and_normalized():
    emb = StubEmbedder()
    a = emb.embed(["python is great"])[0]
    b = emb.embed(["python is great"])[0]
    assert a == b  # deterministic
    assert len(a) == emb.dim
    assert abs(sum(x * x for x in a) ** 0.5 - 1.0) < 1e-6  # unit norm


def test_search_returns_relevant_on_top():
    s, emb = Store("r1"), StubEmbedder()
    _seed(
        s,
        emb,
        [
            "I love hiking in the mountains",
            "python is my favorite programming language",
            "the weather is cold today",
        ],
    )
    res = search(s, emb, "favorite programming language", k=3, threshold=0.05)
    assert not res.refused
    assert "python" in res.records[0].text.lower()


def test_out_of_corpus_refusal():
    s, emb = Store("r2"), StubEmbedder()
    _seed(s, emb, ["python is great", "hiking trails nearby"])
    res = search(s, emb, "quantum chromodynamics lagrangian gauge", k=3, threshold=0.15)
    assert res.refused and res.records == []


def test_determinism():
    s, emb = Store("r3"), StubEmbedder()
    _seed(s, emb, ["alpha beta", "beta gamma", "gamma delta"])
    r1 = [r.id for r in search(s, emb, "beta gamma", k=3, threshold=0.0).records]
    r2 = [r.id for r in search(s, emb, "beta gamma", k=3, threshold=0.0).records]
    assert r1 == r2 and r1


def test_pure_semantic_hit_survives_fusion_and_noise_filtered():
    # Strong semantic match must clear the DEFAULT grounding threshold even with
    # little lexical overlap (convex fusion must not dilute single-channel hits),
    # and low-score noise must be dropped (per-record threshold, not just the top).
    s, emb = Store("r5"), StubEmbedder()
    _seed(s, emb, ["favorite database sqlite", "commute bicycle office park"])
    res = search(s, emb, "database favorite")  # default profile threshold
    assert not res.refused
    assert "sqlite" in res.records[0].text
    assert all("bicycle" not in r.text for r in res.records)


def test_as_of_excludes_invalidated():
    s, emb = Store("r4"), StubEmbedder()
    v = emb.embed(["I live in Paris"])[0]
    mid = s.add("I live in Paris", embedding=v, model=emb.model, dim=emb.dim, valid_from=100.0)
    s.invalidate(mid, at=200.0)
    # as-of 150 the fact is valid and retrievable; as-of 250 it is gone
    assert not search(s, emb, "where do I live", k=3, at=150.0, threshold=0.0).refused
    assert search(s, emb, "where do I live", k=3, at=250.0, threshold=0.0).refused
