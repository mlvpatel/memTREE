"""SDK-free multi-LLM gateway (stdlib urllib only). Used ONLY for optional
consolidation/rerank — retrieval never calls it. Local-first: `_endpoint_is_local`
gates egress; default provider is local Ollama.

Lifted/adapted from mempalace/llm_client.py (MIT): provider-behind-one-interface,
_endpoint_is_local, LLMResponse. Extended to 8 providers via OpenAI-compat.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from .errors import MemTreeError
from .netutil import (
    assert_endpoint_allowed,
    endpoint_is_local as _endpoint_is_local,
    urlopen_guarded,
)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    raw: dict


def _post(url: str, body: dict, headers: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urlopen_guarded(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


class LLMProvider:
    name = "base"

    def __init__(self, model: str, endpoint: Optional[str] = None, api_key_env: str = ""):
        self.model = model
        self.endpoint = endpoint
        self.api_key_env = api_key_env

    @property
    def is_external(self) -> bool:
        return not _endpoint_is_local(self.endpoint)

    def _key(self) -> str:
        return os.environ.get(self.api_key_env, "") if self.api_key_env else ""

    def _endpoint(self) -> str:
        if not self.endpoint:
            raise MemTreeError(f"{self.name}: no endpoint configured")
        return self.endpoint

    def generate(self, system: str, user: str) -> LLMResponse:  # pragma: no cover - network
        raise NotImplementedError


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, model: str = "qwen2.5:7b-instruct", endpoint: Optional[str] = None):
        super().__init__(
            model,
            (
                endpoint
                or os.environ.get("MEMTREE_LLM_ENDPOINT")
                or os.environ.get("OLLAMA_URL")
                or "http://localhost:11434"
            ).rstrip("/"),
        )

    def generate(self, system: str, user: str) -> LLMResponse:  # pragma: no cover - network
        data = _post(
            self._endpoint() + "/api/chat",
            {
                "model": self.model,
                "stream": False,
                "think": False,  # a reasoning model would outlast the timeout
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {"Content-Type": "application/json"},
        )
        return LLMResponse(data["message"]["content"], self.model, self.name, data)


class OpenAICompatProvider(LLMProvider):
    name = "openai-compat"

    def generate(self, system: str, user: str) -> LLMResponse:  # pragma: no cover - network
        data = _post(
            self._endpoint() + "/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            {"Content-Type": "application/json", "Authorization": f"Bearer {self._key()}"},
        )
        return LLMResponse(data["choices"][0]["message"]["content"], self.model, self.name, data)


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = "claude-sonnet-4-6"):
        super().__init__(model, "https://api.anthropic.com", "ANTHROPIC_API_KEY")

    def generate(self, system: str, user: str) -> LLMResponse:  # pragma: no cover - network
        data = _post(
            self._endpoint() + "/v1/messages",
            {
                "model": self.model,
                "max_tokens": 700,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            {
                "content-type": "application/json",
                "x-api-key": self._key(),
                "anthropic-version": "2023-06-01",
            },
        )
        return LLMResponse(
            "".join(b.get("text", "") for b in data.get("content", [])), self.model, self.name, data
        )


# OpenAI-compatible presets: (base_url, default_model, api_key_env)
_OPENAI_COMPAT = {
    "openai": ("https://api.openai.com/v1", "gpt-4o", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat", "DEEPSEEK_API_KEY"),
    "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-max", "DASHSCOPE_API_KEY"),
    "glm": ("https://open.bigmodel.cn/api/paas/v4", "glm-4.5", "ZHIPUAI_API_KEY"),
    "kimi": ("https://api.moonshot.cn/v1", "moonshot-v1-32k", "MOONSHOT_API_KEY"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-2.0-flash",
        "GEMINI_API_KEY",
    ),
    "local": ("http://localhost:11434/v1", "qwen2.5:7b-instruct", ""),
}


def get_provider(name: str, model: Optional[str] = None) -> LLMProvider:
    p: LLMProvider
    if name == "ollama" or name.startswith("ollama:"):
        m = model or (name.split(":", 1)[1] if ":" in name else "qwen2.5:7b-instruct")
        p = OllamaProvider(m)
    elif name in ("anthropic", "claude"):
        p = AnthropicProvider(model or "claude-sonnet-4-6")
    elif name in _OPENAI_COMPAT:
        base, dm, env = _OPENAI_COMPAT[name]
        p = OpenAICompatProvider(model or dm, base, env)
    else:
        raise MemTreeError(
            f"unknown LLM provider {name!r}; choose from {['ollama', 'anthropic', *_OPENAI_COMPAT]}"
        )
    override = os.environ.get("MEMTREE_LLM_ENDPOINT")
    if override and not (name == "ollama" or name.startswith("ollama:")):
        # Alias maps onto the real provider endpoint (hooks/no-cloud-egress.sh).
        p.endpoint = override.rstrip("/")
    assert_endpoint_allowed(p.endpoint, purpose="LLM")
    return p


def as_callable(provider: LLMProvider) -> Callable[[str, str], str]:
    return lambda system, user: provider.generate(system, user).text
