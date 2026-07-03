import pytest


@pytest.fixture(autouse=True)
def tmp_home(monkeypatch, tmp_path):
    """Every test gets an isolated MEMTREE_HOME."""
    monkeypatch.setenv("MEMTREE_HOME", str(tmp_path))
    monkeypatch.setenv("MEMTREE_EMBED", "stub")  # offline, deterministic default in tests
    monkeypatch.setenv("MEMTREE_RERANK", "stub")  # never load the heavy reranker in tests
    yield
