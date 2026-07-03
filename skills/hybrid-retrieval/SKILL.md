---
name: hybrid-retrieval
description: hybrid vector + FTS5 + KG-boost retrieval
---
# hybrid-retrieval

Rank = normalize(vec_cosine) + normalize(fts5 bm25) + entity/edge boost, honoring `invalid_at` (and optional as-of `at`). Over-fetch x4, fuse, return top-k. Zero-LLM. Optional cross-encoder rerank behind a flag.
