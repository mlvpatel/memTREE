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
