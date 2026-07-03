# AGENTS.md — memTREE build roster

Claude reads this before delegating, to keep multi-agent sessions coordinated and non-overlapping.

| Agent | Owns | Hands off to |
|---|---|---|
| **storage-engineer** | sqlite-vec schema, per-project DB lifecycle, backends (sqlite-vec→LanceDB→qdrant/pgvector), backup | retrieval-engineer |
| **retrieval-engineer** | hybrid vector+FTS5, temporal-KG boost, reconciliation, TOON serialization | mcp-engineer |
| **mcp-engineer** | MCP server + CLI, the SDK-free multi-LLM gateway, embedding client (Ollama/fastembed) | test-writer |
| **security-reviewer** | no-egress / no-telemetry enforcement, PII redaction, license hygiene — **gate before merge** | (veto → back to owner) |
| **test-writer** | pytest (offline), property/fuzz, retrieval-quality bench | — |

**Handoff protocol:** each agent writes a typed result (files touched + what changed + acceptance) to memory/progress.md; security-reviewer gates; non-overlapping file ownership for parallel work.
