# Memory model

- **Three tiers:** `episodic` (append-only events in SQLite) · `semantic` (consolidated facts) · `procedural` (learned prompt rules/preferences per project). A JSONL episodic mirror is **not in v0.1**.
- **Bi-temporal:** every fact has `valid_from` and `invalid_at`. Contradiction → invalidate old, add new. **Never overwrite.** Queries can ask "as of <time>".
- **Reconciliation (optional LLM):** decide add / update / invalidate on write. `infer=false` stores raw. Retrieval never requires an LLM.
- **Light KG boost:** entity→entity edges (SQLite) nudge ranking; this is GraphRAG-lite, not full community-graph GraphRAG.
