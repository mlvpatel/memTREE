# Project context — memTREE

Local-first, per-project-isolated, cross-LLM long-term memory. One sqlite-vec `.db` per project.
Borrows the best parts of mem0 (scoring/reconciliation) and mempalace (SDK-free LLM client, temporal KG,
backend contract); adds physical per-project isolation neither has. Surfaces via MCP + CLI.

Full audited design & research: `runs/best-memory-plan.md` in the Skill Forge repo (produced by a
Skill Forge coordination run). Read that for the audit, the external-tool research, and the phased plan.
