# Progress

- 2026-06-29 — Project scaffolded. Design locked in decisions.md.
- 2026-09 — **v0.1 shipped locally:** SQLite+FTS5 store, hybrid retrieval (vector cosine + BM25 + KG fuse → threshold → rerank), MCP stdio + CLI, optional LLM consolidation, secret redaction, WAL checkpoint.
- 2026-09-03 — Audit-gap upgrade: identity-race fix, unified egress gate, `MEMTREE_PROJECTS`, MCP checkpoint/reembed, schema_version compare, CI for `mlvpatel/memTHREE`. sqlite-vec ANN, JSONL episodic mirror, and LanceDB/qdrant backends remain **not in v0.1**.
- 2026-12-13 — **v0.2.0 released:** per-folder stores, facts found by search and ended with their memory, store clock and "current means now", duplicate notes merged, 32,768-character visible-text limit with linear redaction of split keys, one egress gate, and the `flag` extra on transformers 5 with the lock cleared of advisories.
