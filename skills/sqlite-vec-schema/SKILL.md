---
name: sqlite-vec-schema
description: sqlite-vec schema for memTREE
---
# sqlite-vec-schema

Create the per-project schema: a `vec0` virtual table for embeddings (float32, dim from config), a `memories` table (id, project, tier, text, model, dim, entities json, valid_from, invalid_at, source, ts), an `fts5` table over `text`, and an `edges` table (src, rel, dst, valid_from, invalid_at) for the light KG. All in one `.db`. Provide idempotent `CREATE TABLE IF NOT EXISTS` DDL and a `schema_version` pragma.
