"""Embedding backends behind one interface. Default = StubEmbedder (offline,
deterministic, dependency-free). Real local backends: Ollama (stdlib HTTP) now;
fastembed / FlagEmbedding (bge-m3, bge-small) as optional extras.

Adapts mempalace/embedding.py (MIT): the provider-behind-one-interface + identity
stamping (model, dim) idea.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import urllib.request
from typing import Optional, Protocol

from .errors import MemTreeError
from .lexical import content_tokens
from .netutil import assert_endpoint_allowed, urlopen_guarded


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class StubEmbedder:
    """Deterministic bag-of-words hash embedding. Zero deps, offline. Similar
    texts share tokens => higher cosine. For tests + zero-setup local default."""

    def __init__(self, dim: int = 64, *, fallback_for: Optional[str] = None):
        self.model = "stub"
        self.dim = dim
        self.fallback_for = fallback_for  # the missing backend this stands in for, if any

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in content_tokens(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v] if n else v


class OllamaEmbedder:
    """Local embeddings via Ollama HTTP (stdlib only). Default nomic-embed-text.

    P4 gate: every embed sends memory text to the endpoint, so a non-local endpoint
    requires explicit opt-in via MEMTREE_ALLOW_HOSTS (and still warns)."""

    def __init__(self, model: str = "nomic-embed-text", url: Optional[str] = None):
        self.model = model
        self.url = (
            url
            or os.environ.get("MEMTREE_EMBED_URL")
            or os.environ.get("OLLAMA_URL")
            or "http://localhost:11434"
        ).rstrip("/")
        self.dim = 0  # set after first embed
        assert_endpoint_allowed(self.url, purpose="embedding")

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            body = json.dumps({"model": self.model, "input": t}).encode()
            req = urllib.request.Request(
                self.url + "/api/embed", data=body, headers={"Content-Type": "application/json"}
            )
            with urlopen_guarded(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
            vec = data["embeddings"][0] if "embeddings" in data else data["embedding"]
            self.dim = len(vec)
            out.append(vec)
        return out


PULL_HINT = "Download the configured models once with `memtree models pull`."


def prepare_local_hf(model: str) -> None:
    """Load from the local cache only (rule P1, decision 25): Hugging Face libraries
    otherwise check the hub on every load, weights cached or not. Telemetry is off too.
    Either variable set already wins; `memtree models pull` sets it to download."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    print(f"memTREE: loading {model} from the local model cache", file=sys.stderr)


class _FastEmbedEmbedder:  # pragma: no cover - optional heavy backend
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        prepare_local_hf(model)
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model_name=model)
        self.model = model
        self.dim = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = [list(map(float, v)) for v in self._m.embed(texts)]
        if vecs:
            self.dim = len(vecs[0])
        return vecs


class _FlagEmbedEmbedder:  # pragma: no cover - optional heavy backend
    def __init__(self, model: str = "BAAI/bge-m3"):
        prepare_local_hf(model)
        import torch
        from FlagEmbedding import BGEM3FlagModel

        # fp16 only helps on CUDA; on CPU/MPS (Apple Silicon) it is slow/unsupported.
        self._m = BGEM3FlagModel(model, use_fp16=torch.cuda.is_available())
        self.model = model
        self.dim = 1024

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = self._m.encode(texts)["dense_vecs"]
        vecs = [list(map(float, v)) for v in out]
        if vecs:
            self.dim = len(vecs[0])
        return vecs


def _fallback(name: str, hint: str, exc: Exception) -> "StubEmbedder":
    if os.environ.get("MEMTREE_STRICT_EMBED"):
        raise MemTreeError(f"embedder {name!r} unavailable: {exc}. {hint}")
    print(f"memTREE: embedder {name!r} unavailable ({exc}); using stub. {hint}", file=sys.stderr)
    return StubEmbedder(fallback_for=name)


def get_embedder(name: Optional[str] = None) -> Embedder:
    """Resolve the configured embedder. Real backends (bge-*) fall back to the
    offline stub with a warning if their package is missing (set MEMTREE_STRICT_EMBED
    to make that a hard error instead)."""
    if name is None:
        from .config import get_profile

        name = get_profile().embedder
    if name == "stub":
        return StubEmbedder()
    if name == "nomic" or name.startswith("ollama:"):
        model = "nomic-embed-text" if name == "nomic" else name.split(":", 1)[1]
        return OllamaEmbedder(model)
    if name in ("bge-small", "bge-small-en-v1.5"):
        try:
            return _FastEmbedEmbedder()
        except Exception as e:  # noqa: BLE001
            return _fallback(name, f"Install with `uv sync --extra fast`. {PULL_HINT}", e)
    if name == "bge-m3":
        try:
            return _FlagEmbedEmbedder()
        except Exception as e:  # noqa: BLE001
            return _fallback(name, f"Install with `uv sync --extra flag`. {PULL_HINT}", e)
    raise MemTreeError(f"unknown embedder {name!r}")
