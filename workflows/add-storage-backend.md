# Workflow: add-storage-backend
LanceDB / qdrant / pgvector are **not in v0.1**. When a project outgrows exact cosine:
1. Implement the `Backend` contract (query/get/upsert/isolation-key).
2. Keep SQLite+FTS5 the default; new backend opt-in per project.
3. security-reviewer confirms external backends warn before egress. Test both. Bench parity.
