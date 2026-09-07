# Storage rules

- **One `<project>.db` per project** under `MEMTREE_HOME` (default `~/.memtree`). Physical isolation.
- All in one file: float32 BLOB vectors + metadata columns + **FTS5** virtual table. Backup = `cp file.db` after `checkpoint`. sqlite-vec ANN is **not in v0.1**.
- Store `model` + `dim` per row; on embedder change, detect and require re-embed (no silent mixing).
- **No cloud store by default.** LanceDB / qdrant / pgvector backends are **not in v0.1** (graduation path only).
- Docker: one named volume per project; never a shared volume.
