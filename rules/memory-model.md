# Memory model

- **Five tiers:** `episodic` (append-only events in SQLite) · `semantic` (consolidated facts) · `procedural` (learned prompt rules/preferences per project) · `core` (pinned project rules every session loads, at most 4,000 characters in all; decision 21) · `observation` (written only by `reflect`, each citing the memories it rests on and ending when any memory it was written from ends; decision 24). A JSONL episodic mirror is **not in v0.1**.
- **Bi-temporal:** every fact has `valid_from` and `invalid_at`. Contradiction → invalidate old, add new. **Never overwrite.** Queries can ask "as of <time>"; without a time they ask as of now, so "current" means true now. Each fact is an edge plus the one memory that states it (`edges.source_id`): `recall` reads the edge, `search` reads the memory, and both are retired together.
- **Reconciliation (optional LLM):** decide add / update / invalidate on write. `infer=false` stores raw. Retrieval never requires an LLM.
- **Light KG boost:** entity→entity edges (SQLite) nudge ranking; this is GraphRAG-lite, not full community-graph GraphRAG.
