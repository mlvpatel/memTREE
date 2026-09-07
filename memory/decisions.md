# Decisions (ADRs)

1. **Store = SQLite + FTS5, one .db per project.** Physical isolation, `cp` backup, no server. v0.1 exact cosine in Python; sqlite-vec ANN is not wired. LanceDB/qdrant/JSONL mirrors are **not in v0.1**.
2. **Embeddings local:** default profile **accuracy-max** = `bge-m3` (FlagEmbedding). Lean = bge-small (fastembed) or nomic (Ollama). Store model+dim. Missing extras fall back to the offline stub unless `MEMTREE_STRICT_EMBED=1`.
3. **Cross-LLM via SDK-free gateway.** Memory layer never knows the model; swap per project by config.
4. **Memory model:** episodic/semantic/procedural + **bi-temporal supersede** (valid_from/invalid_at). Retrieval is zero-LLM.
5. **RAG posture:** GraphRAG-**lite** (light temporal KG), NOT heavy community-graph GraphRAG. Agentic RAG comes free via the MCP host; optional internal multi-hop later.
6. **Own a lean core** — don't fork mem0/mempalace; borrow their permissively-licensed parts (mem0 Apache-2.0, mempalace MIT).
7. **Language:** Python 3.12 + uv (fastest to ship, best lib fit). Optional Rust core later (single binary, like `forge`).
