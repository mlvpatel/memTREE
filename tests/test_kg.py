import threading

from memtree.consolidate import consolidate
from memtree.embed import StubEmbedder
from memtree.errors import MemTreeError
from memtree.kg import KnowledgeGraph, kg_boost_fn
from memtree.retrieve import search
from memtree.store import Store


def test_kg_supersede_keeps_both():
    s = Store("kg1")
    kg = KnowledgeGraph(s.con)
    kg.set_fact("malav", "lives_in", "Paris", at=100.0)
    kg.set_fact("malav", "lives_in", "Berlin", at=200.0)
    now = kg.query(subject="malav", at=250.0)
    assert len(now) == 1 and now[0]["object"] == "Berlin"
    past = kg.query(subject="malav", at=150.0)
    assert past and past[0]["object"] == "Paris"
    assert len(kg.timeline("malav")) == 2  # both kept, never deleted


def test_concurrent_set_fact_keeps_exactly_one_valid_fact():
    """Rule T1: whichever writer wins, the pair keeps exactly ONE valid fact.
    set_fact reads the current fact and then writes based on it, so the whole
    sequence must hold the write lock — otherwise racing writers each close
    'the current' fact and insert their own, leaving several valid at once."""
    project = "kg_race"
    Store(project).close()  # create the db before the racers pile onto it
    most_valid = 0

    for round_no in range(20):
        subject = f"user{round_no}"
        barrier = threading.Barrier(8)
        errors: list[BaseException] = []

        def writer(i: int, subject: str = subject, barrier: threading.Barrier = barrier) -> None:
            s = Store(project)
            try:
                barrier.wait(timeout=5)
                KnowledgeGraph(s.con).set_fact(subject, "lives_in", f"City{i}")
            except MemTreeError:
                pass  # losing a race to a newer `at` is legitimate (ordering guard)
            except BaseException as e:  # noqa: BLE001 — collect, then fail the test
                errors.append(e)
            finally:
                s.close()

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        assert errors == [], f"concurrent set_fact raised: {errors!r}"
        s = Store(project)
        valid = KnowledgeGraph(s.con).query(subject=subject, predicate="lives_in")
        s.close()
        most_valid = max(most_valid, len(valid))

    assert most_valid == 1, f"T1 broken: {most_valid} valid facts for one (subject, predicate)"


def test_consolidate_infer_false_stores_raw_no_llm():
    s, emb, kg = Store("kg2"), StubEmbedder(), None
    kg = KnowledgeGraph(s.con)
    mids = consolidate(s, emb, kg, "just a raw note", infer=False)
    assert len(mids) == 1 and s.count() == 1


def test_consolidate_infer_supersedes_via_kg():
    s, emb = Store("kg3"), StubEmbedder()
    kg = KnowledgeGraph(s.con)

    def fake_llm(system: str, user: str) -> str:
        obj = "Berlin" if "Berlin" in user else "Paris"
        return f'[{{"subject":"malav","predicate":"lives_in","object":"{obj}","text":"malav lives in {obj}"}}]'

    consolidate(s, emb, kg, "I live in Paris", infer=True, llm=fake_llm, at=100.0)
    consolidate(s, emb, kg, "I moved to Berlin", infer=True, llm=fake_llm, at=200.0)
    now = kg.query(subject="malav", at=250.0)
    assert now and now[0]["object"] == "Berlin"
    assert len(kg.timeline("malav")) == 2


def test_kg_boost_lifts_linked_memory():
    s, emb = Store("kg4"), StubEmbedder()
    kg = KnowledgeGraph(s.con)
    v = emb.embed(["Berlin is a great city"])[0]
    mid = s.add("Berlin is a great city", embedding=v, model=emb.model, dim=emb.dim)
    kg.set_fact("malav", "lives_in", "Berlin", source_id=mid)
    boosts = kg_boost_fn(kg)("where does malav live in Berlin")
    assert boosts.get(mid) == 1.0
    # boost is honored by search
    res = search(s, emb, "malav Berlin", k=3, threshold=0.0, kg_boost=kg_boost_fn(kg))
    assert not res.refused
