# API conventions

## Python API (the core)
- `mem = MemTree(project="myproj")`  → opens `~/.memtree/myproj.db`
- `mem.add(text, *, tier="episodic|semantic|procedural|core|proposed", source=None, entities=None) -> list[id]`
- `mem.search(query, *, k=8, tier=None, at=None, threshold=None) -> RetrievalResult`  (at = as-of timestamp; honors valid_from/invalid_at; `k` must be > 0)
- `mem.forget(id=None, *, predicate=None)`  → sets `invalid_at` (never hard-deletes by default)
- `mem.reconcile(observation)`  → optional LLM add/update/invalidate
- `mem.reflect()`  → LLM observations from memories added since the last run, each citing them (decision 24); needs `MEMTREE_LLM`
- `mem.checkpoint()` / `mem.reembed()`  → WAL flush / embedder migration

## Record schema (one row)
`id · project · tier · text · embedding · model · dim · entities(json) · valid_from · invalid_at · source · ts`

## MCP tools (server surface, stdio JSON-RPC only — no HTTP MCP)
`memory_add`, `memory_search`, `memory_get`, `memory_forget`, `memory_reconcile`, `memory_fact`, `memory_recall`, `memory_timeline`, `memory_core`, `memory_reflect`, `memory_stats`, `memory_checkpoint`, `memory_reembed`.
Arguments are checked against each tool's schema, `k` is at most 50, replies stay under 64,000 characters, and `memory_get` returns the text as one JSON string (decision 28). `memory_add` with `tier=core` stores a proposal the user approves with `memtree core --approve <id>` (decision 27).
The host binds the project (`MEMTREE_PROJECT`, else the launch folder's name plus a hash of its full path); a tool call that names a different `project` is refused. If `MEMTREE_PROJECTS` is set, a project outside it is rejected. Return retrieved rows serialized as **TOON** when uniform.
