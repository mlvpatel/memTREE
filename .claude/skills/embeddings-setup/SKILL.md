---
name: embeddings-setup
description: Use when touching embed.py or factory.py, adding or switching an embedding backend (bge-m3, bge-small, Ollama nomic, stub), or dealing with model+dim lock-in, reembed, MEMTREE_STRICT_EMBED or the stub fallback.
user-invocable: false
---
# embeddings-setup

Backends behind one `embed(texts)->list[vec]` interface: **bge-m3** (FlagEmbedding, accuracy-max default, 1024d), bge-small (fastembed ONNX, lean), Ollama nomic-embed-text (768d), and the offline stub. Store model+dim with every row; refuse to mix dims in one DB. Missing extras fall back to stub unless `MEMTREE_STRICT_EMBED=1`. First FlagEmbedding/transformers use sets `HF_HUB_DISABLE_TELEMETRY=1` if unset and warns that weights may download.
