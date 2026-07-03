# API conventions

## Python API (the core)
- `mem = MemTree(project="myproj")`  → opens `~/.memtree/myproj.db`
- `mem.add(text, *, tier="episodic|semantic|procedural", source=None, entities=None) -> id`
- `mem.search(query, *, k=8, tier=None, at=None) -> list[Record]`  (at = as-of timestamp; honors valid_from/invalid_at)
- `mem.forget(id | predicate)`  → sets `invalid_at` (never hard-deletes by default)
- `mem.reconcile(observation)`  → optional LLM add/update/invalidate

## Record schema (one row)
`id · project · tier · text · embedding · model · dim · entities(json) · valid_from · invalid_at · source · ts`

## MCP tools (server surface)
`memory_add`, `memory_search`, `memory_get`, `memory_forget`, `memory_reconcile`, `memory_stats`.
Every tool takes an explicit `project`. Return retrieved rows serialized as **TOON** when uniform.
