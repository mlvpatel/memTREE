# Storage rules

- **One `<project>.db` per project** under `MEMTREE_HOME` (default `~/.memtree`). Physical isolation.
- All in one file: `sqlite-vec` vectors + metadata columns + **FTS5** virtual table. Backup = `cp file.db`.
- Store `model` + `dim` per row; on embedder change, detect and require re-embed (no silent mixing).
- **No cloud store by default.** Graduation path only when a project outgrows it: sqlite-vec → LanceDB → qdrant/pgvector, behind the same backend interface.
- Docker: one named volume per project; never a shared volume.
