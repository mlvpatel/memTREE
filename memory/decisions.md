# Decisions (ADRs)

1. **Store = SQLite + sqlite-vec, one .db per project.** Physical isolation, `cp` backup, no server, runs everywhere. (3 research streams converged.)
2. **Embeddings local:** nomic-embed-text (Ollama) default; bge-small (fastembed) no-daemon option. Store model+dim.
3. **Cross-LLM via SDK-free gateway.** Memory layer never knows the model; swap per project by config.
4. **Memory model:** episodic/semantic/procedural + **bi-temporal supersede** (valid_from/invalid_at). Retrieval is zero-LLM.
5. **RAG posture:** GraphRAG-**lite** (light temporal KG), NOT heavy community-graph GraphRAG. Agentic RAG comes free via the MCP host; optional internal multi-hop later.
6. **Own a lean core** — don't fork mem0/mempalace; borrow their permissively-licensed parts (mem0 Apache-2.0, mempalace MIT).
7. **Language:** Python 3.12 + uv (fastest to ship, best lib fit). Optional Rust core later (single binary, like `forge`).
