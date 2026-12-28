# memTREE — per-project memory. CPU-only, local-first, no ports published.
# The core has ZERO runtime deps; heavy backends are opt-in at build time:
#   docker build -t memtree -f docker/Dockerfile .                       # stub/Ollama
#   docker build --build-arg EXTRAS=flag -t memtree -f docker/Dockerfile .   # bge-m3 + reranker
#   docker build --build-arg EXTRAS=fast -t memtree -f docker/Dockerfile .   # bge-small (ONNX)
FROM python:3.12-slim

ARG EXTRAS=""
# HF_HUB_OFFLINE=0: this image fetches model weights on first use (decision 25: outside
# Docker only `memtree models pull` may). Keeping them on a volume is a later change.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MEMTREE_HOME=/data \
    MEMTREE_PROFILE=accuracy-max \
    HF_HUB_OFFLINE=0

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --upgrade pip \
 && if [ -n "$EXTRAS" ]; then pip install ".[$EXTRAS]"; else pip install .; fi \
 && mkdir -p /data

# Per-project DB lives here; mount a project-specific named volume onto it.
VOLUME ["/data"]

# Default surface = MCP over stdio. A host MCP client attaches stdin:
#   docker run -i --rm -v memtree_<project>:/data memtree
# (or `docker compose run --rm -i memtree` via the rendered per-project compose file).
ENTRYPOINT ["python", "-m", "memtree.mcp_server"]
