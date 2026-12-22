import pytest

from memtree.errors import MemTreeError
from memtree.llm import (
    AnthropicProvider,
    OllamaProvider,
    OpenAICompatProvider,
    _endpoint_is_local,
    as_callable,
    get_provider,
)


def test_endpoint_is_local_classifier():
    assert _endpoint_is_local(None) is True
    assert _endpoint_is_local("http://localhost:11434") is True
    assert _endpoint_is_local("http://127.0.0.1:8080") is True
    # The LAN is another machine: it needs MEMTREE_ALLOW_HOSTS (decision 25)
    assert _endpoint_is_local("http://10.0.0.5") is False
    assert _endpoint_is_local("http://192.168.1.9") is False
    assert _endpoint_is_local("http://100.100.1.1") is False  # tailscale, and carrier CGNAT
    assert _endpoint_is_local("http://host.local") is False  # *.local not trusted without resolve
    assert _endpoint_is_local("http://169.254.169.254") is False  # IMDS
    assert _endpoint_is_local("https://api.openai.com/v1") is False
    assert _endpoint_is_local("http://8.8.8.8") is False


def test_provider_dispatch_and_external_flag(monkeypatch):
    assert isinstance(get_provider("ollama:llama3.1"), OllamaProvider)
    assert get_provider("ollama").is_external is False  # localhost
    monkeypatch.delenv("MEMTREE_ALLOW_HOSTS", raising=False)
    with pytest.raises(MemTreeError):
        get_provider("deepseek")
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "api.deepseek.com")
    ds = get_provider("deepseek")
    assert isinstance(ds, OpenAICompatProvider) and ds.is_external is True
    monkeypatch.setenv("MEMTREE_ALLOW_HOSTS", "api.anthropic.com")
    assert isinstance(get_provider("claude"), AnthropicProvider)


def test_unknown_provider_raises():
    with pytest.raises(MemTreeError):
        get_provider("nonesuch")


def test_as_callable_wraps_generate(monkeypatch):
    from memtree.llm import LLMResponse

    p = get_provider("local")
    monkeypatch.setattr(p, "generate", lambda s, u: LLMResponse("ok:" + u, p.model, p.name, {}))
    fn = as_callable(p)
    assert fn("sys", "hi") == "ok:hi"
