---
name: sqlite-vec-schema
description: Use when changing schema.py or store.py — tables, FTS5, embedding BLOBs, the `edges` KG table, schema_version or history events. Read before adding any sqlite-vec / vec0 table (not in v0.1).
user-invocable: false
---
# sqlite-vec-schema

v0.1 schema is SQLite + FTS5 + float32 BLOB embeddings + `edges` (temporal KG). Exact cosine in Python. The optional `vec` extra / `vec0` virtual table is **not in v0.1** — do not add a vec0 table unless you are implementing that extra for real.

Idempotent `CREATE TABLE IF NOT EXISTS` DDL lives in `src/memtree/schema.py` with `schema_version` in `meta`. History events: `add`, `invalidate`, `restore`, `reembed`, `purge` (content-free `sha256:` tombstone, no text kept), `edge_add`, `edge_invalidate`, `edge_reopen`, `edge_link`.
