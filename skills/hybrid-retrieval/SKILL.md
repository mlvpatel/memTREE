---
name: hybrid-retrieval
description: hybrid vector + FTS5 + KG-boost retrieval
---
# hybrid-retrieval

Over-fetch vector cosine + FTS5 BM25, convex-fuse with KG entity boost (`0.6·sem + 0.3·lex + 0.1·kg`), honor `invalid_at` / as-of `at`, refuse below the grounding threshold, then optional cross-encoder rerank, then top-k. Zero-LLM.
