import pytest


@pytest.fixture(autouse=True)
def tmp_home(monkeypatch, tmp_path):
    """Every test gets an isolated MEMTREE_HOME."""
    monkeypatch.setenv("MEMTREE_HOME", str(tmp_path))
    monkeypatch.setenv("MEMTREE_EMBED", "stub")  # offline, deterministic default in tests
    monkeypatch.setenv("MEMTREE_RERANK", "stub")  # never load the heavy reranker in tests
    monkeypatch.delenv("MEMTREE_PROJECTS", raising=False)
    monkeypatch.delenv("MEMTREE_PROJECT", raising=False)  # each test binds its own
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)  # set when run from Claude Code
    monkeypatch.delenv("MEMTREE_ALLOW_HOSTS", raising=False)
    monkeypatch.delenv("MEMTREE_STRICT_EMBED", raising=False)
    monkeypatch.delenv("MEMTREE_LLM", raising=False)
    monkeypatch.delenv("MEMTREE_REFUSE_WEAK", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)  # set by model loads and `models pull`
    yield
