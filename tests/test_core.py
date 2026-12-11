from memtree.core import MemTree


def test_add_search_get_forget_stats():
    mt = MemTree("core1")
    ids = mt.add("I enjoy hiking on weekends")
    mt.add("python is my main language")
    assert len(ids) == 1
    res = mt.search("main programming language", k=3, threshold=0.05)
    assert not res.refused and "python" in res.records[0].text.lower()
    r = mt.get(ids[0])
    assert r and "hiking" in r.text
    assert mt.forget(ids[0]) is True
    st = mt.stats()
    assert st["total"] == 2 and st["active"] == 1 and st["by_tier"]["episodic"] == 2
    mt.close()


def test_reconcile_without_llm_stores_raw():
    mt = MemTree("core2")
    ids = mt.reconcile("I moved to Berlin")  # no MEMTREE_LLM -> raw store
    assert len(ids) == 1
    mt.close()


def test_adding_the_same_note_again_returns_the_first():
    """Nothing deduplicated rows: eight copies of a note crowded every other match out
    of the top results."""
    with MemTree("dedupe") as mt:
        (first,) = mt.add("python is my main language")
        again = [mt.add("python is my main language")[0] for _ in range(7)]
        mt.add("I also write some rust for systems work")
        mt.add("my second language is go")
        assert set(again) == {first}
        texts = [r.text for r in mt.search("which language", k=3, threshold=0.0).records]
        assert len(texts) == len(set(texts)) == 3
        assert mt.stats()["total"] == 3


def test_a_repeat_is_kept_when_the_first_does_not_cover_it():
    """Only a repeat with nothing new is dropped: another source, an earlier start, a
    first copy that ended, or a fact's memory with the same words each keep their own."""
    with MemTree("dedupe_kept") as mt:
        (wiki,) = mt.add("deploys go through CI", source="wiki")
        assert mt.add("deploys go through CI", source="chat") != [wiki]
        (late,) = mt.add("standup is at 9:30")
        assert mt.add("standup is at 9:30", at=1000.0) != [late]
        (gone,) = mt.add("the cache is redis")
        mt.forget(gone)
        assert mt.add("the cache is redis") != [gone]
        mt.set_fact("api", "runs_on", "Fly")
        (note,) = mt.add("api runs_on Fly", tier="semantic")
        assert mt.forget(note)  # forgetting the note leaves the fact
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Fly"]


def test_a_repeat_with_other_entities_is_kept():
    with MemTree("dedupe_entities") as mt:
        (first,) = mt.add("met the design team")
        assert mt.add("met the design team", entities=["alice"]) != [first]


def test_a_repeat_returns_the_earliest_copy():
    """ "First copy" was whichever row SQLite read first."""
    with MemTree("dedupe_earliest") as mt:
        mt.add("standup moved to 10:00", at=2000.0)
        (early,) = mt.add("standup moved to 10:00", at=1000.0)
        assert mt.add("standup moved to 10:00") == [early]
