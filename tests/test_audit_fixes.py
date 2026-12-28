"""Audit-upgrade coverage: egress gate, allowlists, redaction, MCP/CLI parity."""

from __future__ import annotations

import os

import pytest

from memtree.cli import main as cli_main
from memtree.core import MemTree
from memtree.embed import OllamaEmbedder, StubEmbedder
from memtree.errors import CrossProjectAccessError, MemTreeError
from memtree.llm import get_provider
from memtree.mcp_server import handle
from memtree.netutil import endpoint_is_local
from memtree.redact import redact
from memtree.rerank import FlagReranker
from memtree.store import Record


def _call(name: str, args: dict, i: int = 1) -> dict:
    args = dict(args)
    project = args.pop("project", None)
    if project:  # the host binds the project, never the model (see test_mcp.py)
        os.environ["MEMTREE_PROJECT"] = project
    return handle(
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        }
    )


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


def test_imds_and_mdns_are_not_local():
    assert endpoint_is_local("http://169.254.169.254/latest/meta-data") is False
    assert endpoint_is_local("http://printer.local") is False
    assert endpoint_is_local("http://localhost:11434") is True
    assert (
        endpoint_is_local("http://10.0.0.5") is False
    )  # the LAN is not this machine (decision 25)


def test_llm_external_host_without_allowlist_fails(monkeypatch):
    monkeypatch.delenv("MEMTREE_ALLOW_HOSTS", raising=False)
    with pytest.raises(MemTreeError, match="not local"):
        get_provider("openai")


def test_llm_external_host_with_allowlist_proceeds(monkeypatch):
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "api.openai.com")
    p = get_provider("openai")
    assert p.is_external is True
    assert p.endpoint and "openai" in p.endpoint


def test_embed_url_alias_is_gated(monkeypatch):
    monkeypatch.setenv("MEMTREE_EMBED_URL", "https://embed.example.com")
    monkeypatch.delenv("MEMTREE_ALLOW_HOSTS", raising=False)

    with pytest.raises(MemTreeError, match="not local"):
        OllamaEmbedder()
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "embed.example.com")
    OllamaEmbedder()  # allowed; no network at init


def test_set_fact_redacts_sk_secret():
    mt = MemTree("factsecret")
    mt.set_fact("svc", "api_key", "sk-" + "ant-api03-abcdef_ghijklmnop12345")
    rows = mt.recall_facts(subject="svc", predicate="api_key")
    mt.close()
    assert rows
    assert "sk-ant" not in rows[0]["object"]
    assert "[REDACTED]" in rows[0]["object"]


def test_add_source_is_redacted():
    mt = MemTree("srcsecret")
    (mid,) = mt.add(
        "ordinary note about hiking", source="token gh" + "p_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"
    )
    rec = mt.get(mid)
    mt.close()
    assert rec is not None
    assert rec.source is not None
    assert "ghp_" not in rec.source
    assert "[REDACTED]" in rec.source


def test_search_query_redacted_before_embed():
    class Spy(StubEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[str] = []

        def embed(self, texts: list[str]) -> list[list[float]]:
            self.seen.extend(texts)
            return super().embed(texts)

    spy = Spy()
    mt = MemTree("qsecret", embedder=spy)
    mt.add("hiking in the alps")
    mt.search("key is sk-" + "ant-api03-abcdef_ghijklmnop12345 hiking", k=3, threshold=0.0)
    mt.close()
    assert spy.seen
    assert all("sk-ant" not in t for t in spy.seen)


@pytest.mark.parametrize(
    "text,leak",
    [
        ("pat github" + "_pat_11AAAAAAA_0123456789abcdefghij", "github_pat_11AAAAAAA"),
        ("stripe sk_" + "live_51AbCdEfGhIjKlMn", "sk_" + "live_51AbCdEfGhIjKlMn"),
        ("stripe sk_" + "test_51AbCdEfGhIjKlMn", "sk_" + "test_51AbCdEfGhIjKlMn"),
    ],
)
def test_redact_expanded_secret_patterns(text, leak):
    clean, found = redact(text)
    assert leak not in clean and found
    assert "[REDACTED]" in clean


def test_projects_allowlist_rejects_foreign(monkeypatch):
    monkeypatch.setenv("MEMTREE_PROJECTS", "alpha,beta")
    MemTree("alpha").close()
    with pytest.raises(CrossProjectAccessError):
        MemTree("gamma")


def test_projects_allowlist_unset_allows_any():
    mt = MemTree("anyproj")
    mt.add("ok")
    mt.close()


def test_mcp_projects_allowlist_rejects(monkeypatch):
    monkeypatch.setenv("MEMTREE_PROJECTS", "onlyme")
    r = _call("memory_add", {"project": "other", "text": "nope"})
    assert r["result"].get("isError") is True
    body = r["result"]["content"][0]["text"].lower()
    assert "allowlist" in body or "crossproject" in body


def test_mcp_tools_include_checkpoint_and_reembed():
    tl = handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = [t["name"] for t in tl["result"]["tools"]]
    assert "memory_checkpoint" in names and "memory_reembed" in names


def test_mcp_checkpoint_and_reembed_roundtrip():
    _call("memory_add", {"project": "mcpck", "text": "checkpoint me hiking"})
    r = _call("memory_checkpoint", {"project": "mcpck"})
    assert "checkpointed" in r["result"]["content"][0]["text"]
    r = _call("memory_reembed", {"project": "mcpck"})
    assert "re-embedded" in r["result"]["content"][0]["text"]


def test_mcp_rejects_nonpositive_k():
    r = _call("memory_search", {"project": "mcpk", "query": "q", "k": 0})
    assert r["result"].get("isError") is True
    r = _call("memory_search", {"project": "mcpk", "query": "q", "k": -1})
    assert r["result"].get("isError") is True


def test_cli_search_prints_provenance_and_threshold(capsys):
    cli_main(["add", "--project", "cliprov", "weekend hiking trails", "--source", "n1"])
    capsys.readouterr()
    rc = cli_main(
        ["search", "--project", "cliprov", "weekend hiking", "--k", "3", "--threshold", "0.0"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "hiking" in out
    assert "id=" in out and "source=n1" in out and "valid_from=" in out


def test_cli_rejects_nonpositive_k(capsys):
    cli_main(["add", "--project", "clik", "python hiking"])
    capsys.readouterr()
    rc = cli_main(["search", "--project", "clik", "python", "--k", "0"])
    assert rc == 1
    assert "positive" in capsys.readouterr().err


def test_forget_predicate():
    mt = MemTree("forgetpred")
    mt.set_fact("u", "lives_in", "Paris")
    mt.set_fact("u", "likes", "tea")
    assert mt.forget(predicate="lives_in") is True
    assert mt.recall_facts(subject="u", predicate="lives_in") == []
    assert mt.recall_facts(subject="u", predicate="likes")
    mt.close()


def test_entities_wired_through_add():
    mt = MemTree("ents")
    (mid,) = mt.add("note about sqlite", entities=["sqlite", "store"])
    rec = mt.get(mid)
    mt.close()
    assert rec is not None
    assert rec.entities == ["sqlite", "store"]


def test_stats_reports_stub_vs_requested():
    mt = MemTree("stubstat")
    st = mt.stats()
    mt.close()
    assert st["embedder_runtime"] == "stub"
    assert st["embedder_stub"] is True
    assert "embedder_requested" in st


def test_flag_reranker_tie_breaks_by_id():
    fr = FlagReranker.__new__(FlagReranker)

    class Fake:
        def compute_score(self, pairs, normalize=False):  # noqa: ARG002
            return [0.5] * len(pairs)

    fr._m = Fake()
    out = fr("q", [_rec("b", "x"), _rec("a", "x")])
    assert [r.id for r in out] == ["b", "a"]  # equal scores, reverse id sort


def test_mcp_memory_fact_does_not_echo_secret():
    r = _call(
        "memory_fact",
        {
            "project": "mcpfactsec",
            "subject": "svc",
            "predicate": "token",
            "object": "sk-" + "ant-api03-abcdef_ghijklmnop12345",
        },
    )
    text = r["result"]["content"][0]["text"]
    assert "sk-ant" not in text
