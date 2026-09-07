# Project context — memTREE

Local-first, per-project-isolated, cross-LLM long-term memory. One SQLite `.db` per project (FTS5 + float32 BLOBs; sqlite-vec ANN is not in v0.1).
Borrows the best parts of mem0 (scoring/reconciliation) and mempalace (SDK-free LLM client, temporal KG,
backend contract); adds physical per-project isolation neither has. Surfaces via MCP + CLI.

Full audited design & research: `runs/best-memory-plan.md` in the Skill Forge repo (produced by a
Skill Forge coordination run). Read that for the audit, the external-tool research, and the phased plan.
