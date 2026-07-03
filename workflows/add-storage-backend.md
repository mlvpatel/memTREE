# Workflow: add-storage-backend
Add LanceDB / qdrant / pgvector behind the backend interface (only when a project outgrows sqlite-vec).
1. Implement the `Backend` contract (query/get/upsert/isolation-key).
2. Keep sqlite-vec the default; new backend opt-in per project.
3. security-reviewer confirms external backends warn before egress. Test both. Bench parity.
