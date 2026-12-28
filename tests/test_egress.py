"""The network gate (rules P1, P4; decision 25): only loopback is trusted without an
opt-in, no proxy setting can reroute a call, and loading a model never contacts
Hugging Face. Every server here listens on loopback, so the suite stays offline."""

import http.server
import os
import threading
import urllib.request

import pytest

from memtree import embed, rerank
from memtree.cli import main
from memtree.errors import MemTreeError
from memtree.netutil import assert_endpoint_allowed, endpoint_is_local, urlopen_guarded


@pytest.mark.parametrize(
    "url",
    [
        None,
        "http://localhost:11434",
        "http://127.0.0.1:8080",
        "http://127.5.5.5",
        "http://[::1]:11434",
        "http://[::ffff:127.0.0.1]:11434",
    ],
)
def test_loopback_is_local(url):
    assert endpoint_is_local(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5",
        "http://192.168.1.9:11434",
        "http://172.16.0.1",
        "http://100.100.1.1",  # carrier CGNAT as well as Tailscale
        "http://[fc00::1]:11434",
        "http://[::ffff:10.0.0.5]:11434",
        "http://ollama-box:11434",
        "http://169.254.169.254",
    ],
)
def test_a_lan_or_named_host_is_not_local(url):
    """A LAN address used to count as this machine, so reflect sent memories to any
    host on the network over plain http, with no opt-in and no warning."""
    assert endpoint_is_local(url) is False
    with pytest.raises(MemTreeError, match="MEMTREE_ALLOW_HOSTS"):
        assert_endpoint_allowed(url, purpose="LLM")


def test_an_allowlisted_private_address_may_use_http(monkeypatch, capsys):
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "192.168.1.9")
    assert_endpoint_allowed("http://192.168.1.9:11434", purpose="embedding")
    assert "leaves this machine" in capsys.readouterr().err  # P4: allowed, still warned


@pytest.mark.parametrize("url", ["http://api.example.com/v1", "http://ollama-box:11434"])
def test_an_allowlisted_named_host_must_use_https(monkeypatch, url):
    """Plain http to a public host sends memories in the clear; a name cannot be
    checked as private without DNS, so only a private IP literal may use http."""
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "api.example.com ollama-box")
    with pytest.raises(MemTreeError, match="https"):
        assert_endpoint_allowed(url, purpose="LLM")
    assert_endpoint_allowed(url.replace("http://", "https://"), purpose="LLM")


@pytest.fixture
def local_server():
    class Hello(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 — the stdlib's name
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"direct")

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Hello)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("var", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_a_proxy_setting_cannot_reroute_a_call(monkeypatch, local_server, var):
    """urllib honours proxy variables by default: a call the gate passed as local
    went to whatever proxy the environment named. Here the proxy port is closed, so
    a call that used it would fail."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(var, "http://127.0.0.1:9")
    with urlopen_guarded(urllib.request.Request(local_server), timeout=5) as resp:
        assert resp.read() == b"direct"


def test_loading_a_model_never_contacts_hugging_face(monkeypatch):
    """Both models were cached, yet a start made ten lookups of huggingface.co."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    embed.prepare_local_hf("BAAI/bge-m3")
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_an_explicit_hf_setting_is_kept(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    embed.prepare_local_hf("BAAI/bge-m3")
    assert os.environ["HF_HUB_OFFLINE"] == "0"


def test_models_pull_is_the_one_command_that_downloads(monkeypatch, capsys):
    seen = []

    class FakeModel:
        def __init__(self, *args, **kwargs):
            seen.append((type(self).__name__, os.environ.get("HF_HUB_OFFLINE")))

    class FakeEmbedder(FakeModel):
        pass

    class FakeReranker(FakeModel):
        name = rerank.FlagReranker.name

    monkeypatch.setattr(embed, "_FlagEmbedEmbedder", FakeEmbedder)
    monkeypatch.setattr(rerank, "FlagReranker", FakeReranker)
    monkeypatch.setenv("MEMTREE_EMBED", "bge-m3")
    monkeypatch.delenv("MEMTREE_RERANK", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert main(["models", "pull"]) == 0
    assert seen == [("FakeEmbedder", "0"), ("FakeReranker", "0")]
    assert "bge-m3" in capsys.readouterr().out


def test_models_pull_fails_loudly_when_a_backend_is_missing(monkeypatch, capsys):
    def missing(*args, **kwargs):
        raise ImportError("No module named 'FlagEmbedding'")

    monkeypatch.setattr(embed, "_FlagEmbedEmbedder", missing)
    monkeypatch.setenv("MEMTREE_EMBED", "bge-m3")
    assert main(["models", "pull"]) == 1
    assert "FlagEmbedding" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, hint", [("stub", "nothing to download"), ("nomic", "ollama pull nomic-embed-text")]
)
def test_models_pull_names_what_it_cannot_fetch(monkeypatch, capsys, name, hint):
    monkeypatch.setenv("MEMTREE_EMBED", name)
    monkeypatch.setenv("MEMTREE_RERANK", "off")
    assert main(["models", "pull"]) == 0
    assert hint in capsys.readouterr().out
